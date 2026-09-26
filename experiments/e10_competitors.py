#!/usr/bin/env python
"""E10 -- star vs IBP vs PWA-abstraction+MILP, degree-3 + SiLU (no exact MILP).

`DESIGN2.md` sections 0, 1 and 3 are the authoritative specification; this file
implements them.  E6 (`experiments/e6_milp.py`) answered the degree-1/no-base
regime, where a KAN is exactly CPWL and a MILP encoding is *exact*.  E10 is the
other regime: degree 3 with a SiLU branch, where the network is not piecewise
affine, **no exact MILP exists**, and every method is an over-approximation.

Three sound competitors, all implemented here, none importing anything private:

* **IBP** -- pure interval propagation through `kanverify.relax.certified_range`,
  one call per (layer, input coordinate) on the batch of `n_out` edges leaving
  it, plus **IBP-elide**, the standard CROWN-IBP final-layer elision, which is
  strictly tighter and is given to the baseline deliberately.
* **PWA-abstraction + MILP** -- a minimal faithful reimplementation of
  arXiv:2602.06737 (Schwartz, Nagesh, Sankaranarayanan, Kaur, Sahai, Jha;
  FMCAD 2026): every edge is replaced by a `K`-piece interpolant plus a
  certified residual bound (computed by `certified_range`, i.e. by *our* Lemma 8
  certificate, so the baseline is not penalised by a weaker error bound), then
  discharged to `scipy.optimize.milp`.  Binaries are shared across output
  coordinates -- the same shared-branching structure the star exploits -- and
  every edge additionally carries its certified concrete range as variable
  bounds.  Both strengthenings are reported.
* **kanverify** -- `hybrid` and `approx`, `max_stars=20000`, `tighten=True`, via
  the public API, re-run here on the identical query list.

`common.py` is imported read-only; `kanverify/` is never modified.

Usage:  python experiments/e10_competitors.py [--render-only] [--quick]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import common as C                                              # noqa: E402
from kanverify import box_star, hull, reach, verify_robustness     # noqa: E402
from kanverify.lpstatus import milp_dual_bound                     # noqa: E402
from kanverify.relax import (SILU_LIP, certified_range,            # noqa: E402
                           poly_lipschitz, silu)
from kanverify.spline import eval_piecewise_poly                   # noqa: E402

ID = "e10_competitors"
MAX_STARS = 20000
K_VALUES = (2, 4, 8)
MILP_TIME_LIMIT = 60.0
BUDGET_MIN = 60.0

# ---------------------------------------------------------------------------
# The optional MNIST arms (B4 / B4b / B5) live in `experiments/mnist.py`, which
# DESIGN2.md section 0 Delta 2 assigns to **E9**.  E10 imports it read-only and
# must never author it.  If it is absent we record that fact as a row and run
# the five-benchmark study without the three MNIST ones -- we do not substitute
# a different experiment and we do not invent the missing column.
_MN_API = ("load_mnist", "trained_net", "predict_batched", "attack_margin_hd",
           "certified_vs_attainable_hd", "check_verdict_hd",
           "relax_layer_sparse", "KANSparseStar", "weights_sha256")
try:                                                            # pragma: no cover
    import mnist as MN                                          # noqa: E402
    _missing = [a for a in _MN_API if not hasattr(MN, a)]
    if _missing or Path(getattr(MN, "__file__", "")).parent != _HERE:
        raise ImportError(f"wrong module or missing API {_missing}")
    MNIST_OK = True
    MNIST_WHY = f"experiments/mnist.py imported ({MN.__file__})"
except Exception as exc:                                        # pragma: no cover
    MN, MNIST_OK = None, False
    MNIST_WHY = (f"experiments/mnist.py not usable ({type(exc).__name__}: "
                 f"{exc}); it is E9's deliverable (DESIGN2.md sec 0 Delta 2), "
                 f"imported read-only here and never authored by E10")

_TOL = 1e-12


# ======================================================================= util

def _regions(knots, lo, hi):
    """Pieces of the global partition meeting ``[lo, hi]``.

    Transcribed from ``kanverify.reach._regions`` (private, so not imported) with
    identical semantics: ``cell is None`` marks the two unbounded tails on which
    the spline part vanishes, and zero-width knot touches are dropped while
    positive-width slivers are kept.
    """
    n_cells = len(knots) - 1
    edges = np.concatenate([[-np.inf], knots, [np.inf]])
    degenerate = (hi - lo) <= 0.0
    out = []
    for i in range(len(edges) - 1):
        rlo, rhi = max(edges[i], lo), min(edges[i + 1], hi)
        if rlo > rhi:
            continue
        if not degenerate and (rhi - rlo) <= 0.0:
            continue
        cell = i - 1 if 0 <= i - 1 < n_cells else None
        out.append((float(rlo), float(rhi), cell))
    return out


def edge_batch(layer, knots, poly, p, lo, hi):
    """``(phi, lip)`` for the batch of ``n_out`` edges leaving coordinate ``p``.

    Same true global edge function and same Lipschitz construction as
    ``kanverify.reach._relax_edges`` -- so the intervals IBP sums here are exactly
    the objects kanverify's ``tighten`` rows constrain, and the residual bounds the
    PWA baseline uses are exactly kanverify's Lemma 8 certificate.
    """
    pc = poly[:, p]                              # (n_out, n_cells, deg + 1)
    wb = layer.w_base[:, p] if layer.use_base else None

    def phi(x):
        x = np.asarray(x, dtype=float)
        out = eval_piecewise_poly(pc, knots, x)  # zero tails, never extrapolated
        if wb is not None:
            out = out + wb[:, None] * silu(x)[None, :]
        return out

    lip = np.zeros(layer.n_out)
    for rlo, rhi, cell in _regions(knots, lo, hi):
        if cell is None:
            continue
        lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                             float(knots[cell])))
    if wb is not None:
        lip = lip + np.abs(wb) * SILU_LIP
    return phi, lip


# ======================================================================== IBP

def ibp_net(net, lo, hi):
    """Pure interval propagation.  No LP, no star, no predicate.

    Returns ``(out_lo, out_hi, cache)``; ``cache[l]`` carries the layer's input
    interval, per-edge certified ranges and the accumulated Lemma 8 sampling
    margin, all of which the reporting needs.
    """
    lo = np.asarray(lo, float).copy()
    hi = np.asarray(hi, float).copy()
    cache = []
    for layer in net.layers:
        knots, poly = layer.pieces()
        n_out, n_in = layer.n_out, layer.n_in
        e_lo = np.zeros((n_out, n_in))
        e_hi = np.zeros((n_out, n_in))
        marg = np.zeros((n_out, n_in))
        for p in range(n_in):
            phi, lip = edge_batch(layer, knots, poly, p, lo[p], hi[p])
            el, eh, m = certified_range(phi, lip, lo[p], hi[p],
                                        return_margin=True)
            e_lo[:, p], e_hi[:, p] = el, eh
            marg[:, p] = np.broadcast_to(m, (n_out,))
        out_lo, out_hi = e_lo.sum(axis=1), e_hi.sum(axis=1)
        cache.append(dict(knots=knots, poly=poly, lo=lo.copy(), hi=hi.copy(),
                          e_lo=e_lo, e_hi=e_hi, margin=marg,
                          out_lo=out_lo, out_hi=out_hi, layer=layer))
        lo, hi = out_lo, out_hi
    return lo, hi, cache


def ibp_margin(out_lo, out_hi, label):
    """``min_j (out_lo[label] - out_hi[j])`` -- IBP's robustness margin."""
    js = [j for j in range(len(out_lo)) if j != label]
    return float(min(out_lo[label] - out_hi[j] for j in js))


def ibp_elide(net, cache, label):
    """CROWN-IBP style final-layer elision.

    On the last layer the margin is ``sum_p (phi_{label,p} - phi_{j,p})(x_p)``,
    so bounding the *difference edge* directly -- one ``certified_range`` per
    coordinate on the true difference function -- is strictly tighter than
    subtracting two separately-bounded terms.  The hidden interval it starts
    from still comes from plain IBP, so the trick applies to the final layer
    only.  Returns ``(margin, sampling_margin_sum)``.
    """
    ent = cache[-1]
    layer, knots, poly = ent["layer"], ent["knots"], ent["poly"]
    lo, hi = ent["lo"], ent["hi"]
    js = np.array([j for j in range(layer.n_out) if j != label])
    tot = np.zeros(len(js))
    tot_m = np.zeros(len(js))
    for p in range(layer.n_in):
        pc = poly[:, p]
        pcd = pc[label][None, :, :] - pc[js]           # (J, n_cells, deg + 1)
        wbd = (layer.w_base[label, p] - layer.w_base[js, p]
               if layer.use_base else None)
        _, lip_all = edge_batch(layer, knots, poly, p, lo[p], hi[p])
        lipd = lip_all[label] + lip_all[js]            # sound: |f'-g'| <= |f'|+|g'|

        def phid(x, pcd=pcd, wbd=wbd):
            x = np.asarray(x, dtype=float)
            out = eval_piecewise_poly(pcd, knots, x)
            if wbd is not None:
                out = out + wbd[:, None] * silu(x)[None, :]
            return out

        el, _, m = certified_range(phid, lipd, lo[p], hi[p], return_margin=True)
        tot += el
        tot_m += np.broadcast_to(m, (len(js),))
    k = int(np.argmin(tot))
    return float(tot[k]), float(tot_m[k])


# =========================================================== PWA + MILP (b)

def build_pwa_milp(net, lo0, hi0, K, flip_trap=False):
    """Encode ``net`` over the box as a MILP via a ``K``-piece PWA abstraction.

    A minimal faithful reimplementation of arXiv:2602.06737.  Per edge, the
    uniform ``K``-piece interpolant of the true edge function plus one certified
    residual bound ``delta_e`` (``certified_range`` on the residual -- Lemma 8's
    Lipschitz-sampling certificate, the same one kanverify uses).

    Two deliberate *strengthenings* of the baseline, both reported:
      * binaries are shared across output coordinates (``n_in * K`` per layer,
        not ``n_in * n_out * K``) -- the shared-branching structure of Lemma 4,
        handed to the competitor;
      * every edge variable carries its certified concrete range as a bound,
        the analogue of our ``tighten`` rows.

    ``flip_trap=True`` builds the deliberately WRONG big-M orientation
    (``M_lo`` sized from ``u_p - z_i`` instead of ``z_i - l_p``), which does not
    make the MILP infeasible -- it silently cuts feasible points and returns a
    bound that is too high.  Used only by check C6.
    """
    lo0 = np.asarray(lo0, float)
    hi0 = np.asarray(hi0, float)
    _, _, cache = ibp_net(net, lo0, hi0)

    n0 = net.layers[0].n_in
    blo = list(lo0)
    bhi = list(hi0)
    integ = [0] * n0
    rows, cols, vals, rl, ru = [], [], [], [], []
    nrow = 0
    xin_off = 0
    delta_by_layer = []
    n_bin = 0
    n_bin_naive = 0

    def add(entries, lo_r, hi_r):
        nonlocal nrow
        for c_, v_ in entries:
            rows.append(nrow)
            cols.append(c_)
            vals.append(v_)
        rl.append(lo_r)
        ru.append(hi_r)
        nrow += 1

    for li, layer in enumerate(net.layers):
        ent = cache[li]
        knots, poly = ent["knots"], ent["poly"]
        lo, hi = ent["lo"], ent["hi"]
        e_lo, e_hi = ent["e_lo"], ent["e_hi"]
        n_in, n_out = layer.n_in, layer.n_out

        y_off = len(blo)
        blo.extend(e_lo.reshape(-1))          # index e = q * n_in + p
        bhi.extend(e_hi.reshape(-1))
        integ.extend([0] * (n_out * n_in))

        b_off = len(blo)
        blo.extend([0.0] * (n_in * K))        # index p * K + i
        bhi.extend([1.0] * (n_in * K))
        integ.extend([1] * (n_in * K))
        n_bin += n_in * K
        n_bin_naive += n_in * n_out * K

        xout_off = len(blo)
        blo.extend(ent["out_lo"])
        bhi.extend(ent["out_hi"])
        integ.extend([0] * n_out)

        delta_all = np.zeros((n_out, n_in))
        for p in range(n_in):
            l, u = float(lo[p]), float(hi[p])
            phi, _ = edge_batch(layer, knots, poly, p, l, u)
            z = np.linspace(l, u, K + 1)
            V = phi(z)                                          # (n_out, K+1)
            dz = z[1:] - z[:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                a = np.where(dz[None, :] > 0.0,
                             (V[:, 1:] - V[:, :-1]) / np.where(dz > 0, dz, 1.0),
                             0.0)                               # (n_out, K)
            b = V[:, :-1] - a * z[:-1]                          # (n_out, K)

            delta = np.zeros(n_out)
            for i in range(K):
                if dz[i] <= 0.0:
                    continue
                _, lip_i = edge_batch(layer, knots, poly, p, z[i], z[i + 1])
                ai, bi = a[:, i], b[:, i]

                def res(x, ai=ai, bi=bi):
                    x = np.asarray(x, dtype=float)
                    return phi(x) - (ai[:, None] * x[None, :] + bi[:, None])

                rlo, rhi = certified_range(res, lip_i + np.abs(ai),
                                           z[i], z[i + 1])
                delta = np.maximum(delta, np.maximum(np.abs(rlo), np.abs(rhi)))
            delta_all[:, p] = delta

            xp = xin_off + p
            # exactly one piece is active
            add([(b_off + p * K + i, 1.0) for i in range(K)], 1.0, 1.0)
            amax = max(abs(l), abs(u))
            for i in range(K):
                bi_var = b_off + p * K + i
                # x_p - M_lo b >= z_i - M_lo   with M_lo dominating z_i - l_p.
                # DESIGN.md sec 12's trap: sizing M_lo from u_p - z_i instead
                # cuts feasible points silently (see C6).
                m_lo = (u - z[i]) + 1.0 if flip_trap else (z[i] - l) + 1.0
                add([(xp, 1.0), (bi_var, -m_lo)], z[i] - m_lo, np.inf)
                m_hi = (u - z[i + 1]) + 1.0
                add([(xp, 1.0), (bi_var, m_hi)], -np.inf, z[i + 1] + m_hi)
                for q in range(n_out):
                    aq, bq, dq = a[q, i], b[q, i], delta[q]
                    emax = max(abs(e_lo[q, p]), abs(e_hi[q, p]))
                    m_e = abs(aq) * amax + abs(bq) + dq + emax + 1.0
                    yv = y_off + q * n_in + p
                    add([(yv, 1.0), (xp, -aq), (bi_var, m_e)],
                        -np.inf, bq + dq + m_e)
                    add([(yv, 1.0), (xp, -aq), (bi_var, -m_e)],
                        bq - dq - m_e, np.inf)

        for q in range(n_out):
            add([(xout_off + q, 1.0)]
                + [(y_off + q * n_in + p, -1.0) for p in range(n_in)], 0.0, 0.0)

        delta_by_layer.append(delta_all)
        xin_off = xout_off

    n_var = len(blo)
    A = sp.csc_matrix((np.asarray(vals), (np.asarray(rows), np.asarray(cols))),
                      shape=(nrow, n_var))
    return dict(A=A, rl=np.asarray(rl), ru=np.asarray(ru),
                blo=np.asarray(blo), bhi=np.asarray(bhi),
                integ=np.asarray(integ), n_var=n_var, n_row=nrow, nnz=A.nnz,
                n_bin=n_bin, n_bin_naive=n_bin_naive, out_off=xin_off,
                n_out=net.layers[-1].n_out, n_in0=n0,
                delta=delta_by_layer, cache=cache, K=K)


def solve_pwa(build, c, sense=1, time_limit=MILP_TIME_LIMIT):
    """One MILP.  ``sense=+1`` minimises ``c.x``, ``sense=-1`` maximises it.

    **The reported bound is always ``res.mip_dual_bound``, never ``res.fun``.**
    On a time limit the incumbent is not a certificate; the dual bound is.
    The dual bound is taken only from an optimal or limit-stopped solve
    (``kanverify.lpstatus.milp_dual_bound``); any other status gives
    ``bound=None`` (no certificate).
    """
    t0 = time.perf_counter()
    res = milp(c=(sense * np.asarray(c, float)),
               constraints=LinearConstraint(build["A"], build["rl"],
                                            build["ru"]),
               integrality=build["integ"],
               bounds=Bounds(build["blo"], build["bhi"]),
               options=dict(time_limit=float(time_limit)))
    secs = time.perf_counter() - t0
    db = milp_dual_bound(res, "E10.solve_pwa")
    bound = None if db is None else float(sense) * float(db)
    inc = None if res.fun is None else float(sense) * float(res.fun)
    return dict(bound=bound, incumbent=inc, x=(None if res.x is None
                                               else np.asarray(res.x, float)),
                status=int(res.status), timed_out=bool(res.status == 1),
                mip_gap=(None if getattr(res, "mip_gap", None) is None
                         else float(res.mip_gap)),
                mip_node_count=(None if getattr(res, "mip_node_count", None)
                                is None else int(res.mip_node_count)),
                secs=secs, dual_is_fun=bool(db is not None and res.fun is not None
                                            and abs(float(db) - float(res.fun))
                                            < 1e-15))


def milp_margin(build, label, j):
    c = np.zeros(build["n_var"])
    c[build["out_off"] + label] = 1.0
    c[build["out_off"] + j] = -1.0
    return c


def milp_out(build, q):
    c = np.zeros(build["n_var"])
    c[build["out_off"] + q] = 1.0
    return c


def true_margin(net, x, label):
    Z = net.forward(np.atleast_2d(np.asarray(x, float))).copy()
    m = Z[:, label].copy()
    Z[:, label] = -np.inf
    return float((m - Z.max(axis=1))[0])


def c8_slack(net, build, x):
    """C8 -- re-execute the MILP's own solution through the true network.

    Layer by layer, feed the encoded ``x^l`` into the *true* layer and compare
    against the encoded ``x^{l+1}``.  On the active piece the encoded edge sits
    within ``delta_e`` of the interpolant and the true edge does too, so the
    abstraction's own promise is ``|x^{l+1}[q] - true_q| <= 2 * sum_p delta[q,p]``
    (the factor 2 is derived, not fudged; the design's ``sum_e delta_e`` is the
    one-sided half of it and is reported separately).
    """
    off = 0
    per, worst = [], -np.inf
    used_w = av1_w = av2_w = 0.0
    for li, layer in enumerate(net.layers):
        xin = x[off:off + layer.n_in]
        d = build["delta"][li]
        # this layer's variable group is [y, b, x^{l+1}] laid out after x^l
        n_edge, n_bin = layer.n_out * layer.n_in, layer.n_in * build["K"]
        xout_off = off + layer.n_in + n_edge + n_bin
        xout = x[xout_off:xout_off + layer.n_out]
        true = layer.forward(xin[None, :])[0]
        err = np.abs(xout - true)                       # per output coordinate
        s = d.sum(axis=1)                               # per output coordinate
        ratio = err / np.maximum(2.0 * s, 1e-300)
        k = int(np.argmax(ratio))
        per.append(dict(layer=li, q=k, used=float(err[k]),
                        avail_1x=float(s[k]), avail_2x=float(2.0 * s[k]),
                        ratio=float(ratio[k])))
        if ratio[k] > worst:
            worst = float(ratio[k])
            used_w, av1_w, av2_w = float(err[k]), float(s[k]), float(2.0 * s[k])
        off = xout_off
    return used_w, av1_w, av2_w, per


# ========================================================== star (kanverify, c)

def star_bounds(net, lo, hi, mode):
    t0 = time.perf_counter()
    stars, stats = reach(net, box_star(np.asarray(lo, float),
                                       np.asarray(hi, float)),
                         mode=mode, max_stars=MAX_STARS, tighten=True)
    clo, chi = hull(stars, net.widths[-1])
    return clo, chi, stats, time.perf_counter() - t0


# ================================================================== helpers

def _f(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return float(v)


def _stage(state, name):
    now = time.perf_counter()
    el = (now - state["t0"]) / 60.0
    state["log"].append(dict(stage=name, elapsed_min=round(el, 2),
                             remaining_min=round(BUDGET_MIN - el, 2)))
    print(f"[e10] {name:<28s} elapsed {el:6.2f} min  "
          f"remaining {BUDGET_MIN - el:6.2f} min", flush=True)
    return BUDGET_MIN - el


# ==================================================================== B1

def run_b1(rows, state, quick=False):
    rec = C.load_case("e1-annulus")
    net, info = C.train_best(rec, "cubic", seeds=(0,))
    rng = np.random.default_rng(20)
    idx = rng.choice(len(rec["X"]), 120, replace=False)
    pts = rec["X"][idx][:40]
    eps_list = (0.05, 0.10, 0.20) if not quick else (0.05,)
    if quick:
        pts = pts[:3]
    rows.append(dict(kind="net", bench="B1", case="e1-annulus", arm="cubic",
                     seed=info["seed"], train=_f(info["train"]),
                     test=_f(info["test"]), params=C.n_params(net),
                     widths=list(rec["widths"])))
    state["b1_net"] = net
    print(f"[e10] B1 net: acc {info['train']:.4f} test-err {info['test']:.4f}",
          flush=True)

    for pos, x0 in enumerate(pts):
        label = int(net.predict(x0[None, :])[0])
        for eps in eps_list:
            lo, hi = x0 - eps, x0 + eps
            am, ax = C.attack_margin(net, x0, eps, label)
            base = dict(kind="query", bench="B1", prop="robust",
                        idx=int(idx[pos]), pos=pos, eps=float(eps),
                        x0=[float(v) for v in x0], label=label,
                        attack_margin=_f(am))

            # ---- IBP and IBP-elide (elide reuses the IBP pass and adds one
            # more, so its cost is charged as ibp + the extra pass)
            t0 = time.perf_counter()
            olo, ohi, cache = ibp_net(net, lo, hi)
            m_ibp = ibp_margin(olo, ohi, label)
            s_ibp = time.perf_counter() - t0
            rows.append(dict(base, method="ibp", bound=_f(m_ibp),
                             cert_lo=[_f(v) for v in olo],
                             cert_hi=[_f(v) for v in ohi],
                             width=_f(float(np.mean(ohi - olo))),
                             secs=_f(s_ibp),
                             verdict=("ROBUST" if m_ibp > 0 else "UNKNOWN"),
                             sound=bool(m_ibp <= am + 1e-6)))
            t0 = time.perf_counter()
            m_el, samp_m = ibp_elide(net, cache, label)
            s_el = s_ibp + (time.perf_counter() - t0)
            rows.append(dict(base, method="ibp-elide", bound=_f(m_el),
                             secs=_f(s_el), samp_margin=_f(samp_m),
                             verdict=("ROBUST" if m_el > 0 else "UNKNOWN"),
                             sound=bool(m_el <= am + 1e-6)))
            del cache

            # ---- kanverify
            for mode in ("approx", "hybrid"):
                t0 = time.perf_counter()
                r = verify_robustness(net, x0, eps, label=label, mode=mode,
                                      max_stars=MAX_STARS, tighten=True)
                s = time.perf_counter() - t0
                chk = C.check_verdict(net, x0, eps, label, r)
                rows.append(dict(base, method=f"star-{mode}",
                                 bound=_f(r.margin), verdict=r.status,
                                 secs=_f(s), stars_out=int(r.stats.stars_out),
                                 n_lp=int(r.n_lps),
                                 has_cex=bool(r.counterexample is not None),
                                 cex_confirmed=chk["cex_confirmed"],
                                 sound=bool(chk["sound"])))

            # ---- PWA-abstraction + MILP
            for K in K_VALUES:
                tb = time.perf_counter()
                bd = build_pwa_milp(net, lo, hi, K)
                sb = time.perf_counter() - tb
                best, tot, out = np.inf, 0.0, None
                any_to, st, gap, nodes, dif = False, 0, None, 0, False
                xstar = None
                for j in range(net.widths[-1]):
                    if j == label:
                        continue
                    r = solve_pwa(bd, milp_margin(bd, label, j))
                    tot += r["secs"]
                    any_to |= r["timed_out"]
                    st = max(st, r["status"])
                    nodes += (r["mip_node_count"] or 0)
                    dif |= (r["dual_is_fun"] and r["timed_out"])
                    if r["mip_gap"] is not None:
                        gap = r["mip_gap"] if gap is None else max(gap,
                                                                   r["mip_gap"])
                    if r["bound"] is None:
                        best, out = None, r
                        break
                    if r["bound"] < best:
                        best, out, xstar = r["bound"], r, r["x"]
                verdict, cexok = "UNKNOWN", None
                if best is None:
                    verdict = "UNKNOWN"
                elif best > 0:
                    verdict = "ROBUST"
                elif xstar is not None:
                    cand = np.clip(xstar[:net.layers[0].n_in], lo, hi)
                    cexok = bool(int(net.predict(cand[None, :])[0]) != label)
                    verdict = "FALSIFIED" if cexok else "UNKNOWN"
                rows.append(dict(base, method=f"pwa-milp-K{K}", bound=_f(best),
                                 verdict=verdict, secs=_f(tot + sb),
                                 secs_solve=_f(tot), secs_build=_f(sb),
                                 n_var=bd["n_var"], n_row=bd["n_row"],
                                 nnz=int(bd["nnz"]), n_bin=bd["n_bin"],
                                 n_bin_naive=bd["n_bin_naive"], status=int(st),
                                 mip_gap=_f(gap), timed_out=bool(any_to),
                                 mip_node_count=int(nodes),
                                 dual_equals_fun_on_timeout=bool(dif),
                                 has_cex=bool(cexok), cex_confirmed=cexok,
                                 sound=bool(best is None
                                            or best <= am + 1e-6)))
    return net, idx, pts, eps_list


# ==================================================================== B2 / B3

def _enclosure_row(rows, base, net, lo, hi, method, clo, chi, secs, samp,
                   mu, sd, extra=None):
    fin = bool(np.isfinite(clo[0]) and np.isfinite(chi[0]))
    plo = float(mu[0] + sd[0] * clo[0]) if fin else None
    phi_ = float(mu[0] + sd[0] * chi[0]) if fin else None
    slo = float(mu[0] + sd[0] * samp["samp_lo"][0])
    shi = float(mu[0] + sd[0] * samp["samp_hi"][0])
    wr = None if not fin else float((phi_ - plo) / max(shi - slo, 1e-12))
    r = dict(base, method=method, cert_lo=plo, cert_hi=phi_,
             cert_lo_net=float(clo[0]) if fin else None,
             cert_hi_net=float(chi[0]) if fin else None,
             width=None if not fin else phi_ - plo, samp_lo=slo, samp_hi=shi,
             samp_width=shi - slo, width_ratio=wr, secs=_f(secs),
             no_bound=(not fin),
             sound=bool(clo[0] <= samp["samp_lo"][0] + 1e-7
                        and chi[0] >= samp["samp_hi"][0] - 1e-7))
    if extra:
        r.update(extra)
    rows.append(r)
    return r


def _milp_enclosure(net, lo, hi, K, tl=MILP_TIME_LIMIT):
    tb = time.perf_counter()
    bd = build_pwa_milp(net, lo, hi, K)
    sb = time.perf_counter() - tb
    rmin = solve_pwa(bd, milp_out(bd, 0), sense=1, time_limit=tl)
    rmax = solve_pwa(bd, milp_out(bd, 0), sense=-1, time_limit=tl)
    lo_b = -np.inf if rmin["bound"] is None else rmin["bound"]
    hi_b = np.inf if rmax["bound"] is None else rmax["bound"]
    meta = dict(n_var=bd["n_var"], n_row=bd["n_row"], nnz=int(bd["nnz"]),
                n_bin=bd["n_bin"], n_bin_naive=bd["n_bin_naive"],
                status=int(max(rmin["status"], rmax["status"])),
                timed_out=bool(rmin["timed_out"] or rmax["timed_out"]),
                mip_gap=_f(max([g for g in (rmin["mip_gap"], rmax["mip_gap"])
                                if g is not None], default=None)),
                secs_build=_f(sb),
                dual_equals_fun_on_timeout=bool(
                    (rmin["dual_is_fun"] and rmin["timed_out"])
                    or (rmax["dual_is_fun"] and rmax["timed_out"])))
    return (np.array([lo_b]), np.array([hi_b]),
            sb + rmin["secs"] + rmax["secs"], meta, bd, rmin)


def run_b2(rows, state, quick=False):
    """CS1 pendulum: P1 (barrier max), P2 (barrier min on 64 sub-boxes),
    P3 (control magnitude on an 8x8 grid).  Bounds quoted in PHYSICAL units."""
    out = {}
    for case, props in (("cs1-barrier", ("P1", "P2")), ("cs1-ctrl", ("P3",))):
        rec = C.load_case(case)
        net, info = C.train_best(rec, "cubic", seeds=(0, 1, 2))
        mu, sd = np.asarray(rec["mu"], float), np.asarray(rec["sd"], float)
        rows.append(dict(kind="net", bench="B2", case=case, arm="cubic",
                         seed=info["seed"], train=_f(info["train"]),
                         test=_f(info["test"]), params=C.n_params(net),
                         mu=[float(v) for v in mu], sd=[float(v) for v in sd]))
        out[case] = (net, mu, sd)
        boxes = []
        if "P1" in props:
            boxes.append(("P1", 0, np.array([-0.191, -0.191]),
                          np.array([0.191, 0.191])))
        if "P2" in props:
            slabs = [(0, 0.891, 1.0), (0, -1.0, -0.891),
                     (1, 0.891, 1.0), (1, -1.0, -0.891)]
            for s, (ax, a, b) in enumerate(slabs):
                for j in range(16):
                    fl = -1.0 + 0.125 * j
                    fh = fl + 0.125
                    lo = np.empty(2)
                    hi = np.empty(2)
                    lo[ax], hi[ax] = a, b
                    lo[1 - ax], hi[1 - ax] = fl, fh
                    boxes.append(("P2", 16 * s + j, lo, hi))
        if "P3" in props:
            for i in range(8):
                for j in range(8):
                    ci, cj = -0.875 + 0.25 * i, -0.875 + 0.25 * j
                    boxes.append(("P3", 8 * i + j,
                                  np.array([ci - 0.125, cj - 0.125]),
                                  np.array([ci + 0.125, cj + 0.125])))
        if quick:
            boxes = [b for b in boxes if b[1] < 2]
        _run_boxes(rows, "B2", case, net, mu, sd, boxes)
    return out


def run_b3(rows, state, quick=False):
    rec = C.load_case("cs2-toy")
    net, info = C.train_best(rec, "cubic", seeds=(0, 1, 2))
    mu, sd = np.asarray(rec["mu"], float), np.asarray(rec["sd"], float)
    rows.append(dict(kind="net", bench="B3", case="cs2-toy", arm="cubic",
                     seed=info["seed"], train=_f(info["train"]),
                     test=_f(info["test"]), params=C.n_params(net),
                     mu=[float(v) for v in mu], sd=[float(v) for v in sd],
                     num_cells=int(net.layers[0].num_cells)))
    h = 1.0 / 6.0
    boxes = []
    for i in range(6):
        for j in range(6):
            cx, cy = -1.0 + h + (1.0 / 3.0) * i, -1.0 + h + (1.0 / 3.0) * j
            boxes.append(("Q1", 6 * i + j, np.array([cx - h, cy - h]),
                          np.array([cx + h, cy + h])))
    if quick:
        boxes = boxes[:2]
    _run_boxes(rows, "B3", "cs2-toy", net, mu, sd, boxes)
    return net, mu, sd


def _run_boxes(rows, bench, case, net, mu, sd, boxes):
    for prop, bidx, lo, hi in boxes:
        base = dict(kind="box", bench=bench, case=case, prop=prop, idx=int(bidx),
                    u_lo=[float(v) for v in lo], u_hi=[float(v) for v in hi])
        # star (hybrid) first: it supplies the certified box for the shared
        # sampling floor.  common.py's harness is used unchanged (n = 2 <= 12).
        clo_h, chi_h, st_h, s_h = star_bounds(net, lo, hi, "hybrid")
        samp = C.certified_vs_attainable(net, lo, hi, clo_h, chi_h)
        _enclosure_row(rows, base, net, lo, hi, "star-hybrid", clo_h, chi_h,
                       s_h, samp, mu, sd,
                       extra=dict(stars_out=int(st_h.stars_out)))
        clo_a, chi_a, st_a, s_a = star_bounds(net, lo, hi, "approx")
        _enclosure_row(rows, base, net, lo, hi, "star-approx", clo_a, chi_a,
                       s_a, samp, mu, sd,
                       extra=dict(stars_out=int(st_a.stars_out)))
        t0 = time.perf_counter()
        olo, ohi, _ = ibp_net(net, lo, hi)
        s_i = time.perf_counter() - t0
        _enclosure_row(rows, base, net, lo, hi, "ibp", olo, ohi, s_i, samp,
                       mu, sd)
        for K in K_VALUES:
            mlo, mhi, s_m, meta, bd, rmin = _milp_enclosure(net, lo, hi, K)
            _enclosure_row(rows, base, net, lo, hi, f"pwa-milp-K{K}", mlo, mhi,
                           s_m, samp, mu, sd, extra=meta)


# ============================================== B4 / B4b / B5 (MNIST, n=784)

MNIST_EPS = (1.0 / 255.0, 2.0 / 255.0, 4.0 / 255.0, 8.0 / 255.0)


def run_mnist(rows, state, reduced=False, b5_cap=300.0, quick=False):
    """B4 (IBP + IBP-elide), B4b (sparse-star subset, C2 at 784 inputs),
    B5 (one PWA-MILP, documented).

    Delta 3: at ``n = 784`` `common.py`'s harness would allocate 1.4 GB per
    sampling call and run a hopeless 1,568-coordinate climb, so the attainable
    floor here comes from `mnist.attack_margin_hd` (PGD on the true margin, via
    kanverify's own exact backward pass) and `mnist.certified_vs_attainable_hd`.
    The audit is re-implemented, never skipped.
    """
    log = []
    data = MN.load_mnist(log=lambda *a: log.append(" ".join(map(str, a))))
    if data is None:
        rows.append(dict(kind="meta", bench="B4", status="no_data",
                         why="every MNIST mirror failed"))
        return None, None
    net_c, meta_c = MN.trained_net("cubic", data, log=lambda *a: None)
    net_p, meta_p = MN.trained_net("pwl", data, log=lambda *a: None)
    Xte, Yte = data["Xte"], data["Yte"]
    pred_c = MN.predict_batched(net_c, Xte)
    pred_p = MN.predict_batched(net_p, Xte)
    ok = np.where((pred_c == Yte) & (pred_p == Yte))[0]
    sel = ok[np.random.default_rng(909).permutation(len(ok))[:50]]
    sha = MN.weights_sha256(net_c)
    rows.append(dict(kind="net", bench="B4", case="mnist", arm="cubic",
                     widths=[784, 10], params=MN.n_params(net_c),
                     acc_cubic=float((pred_c == Yte).mean()),
                     acc_pwl=float((pred_p == Yte).mean()), n_ok=int(len(ok)),
                     n_sel=int(len(sel)), sel=[int(v) for v in sel],
                     weights_sha256=sha, from_cache=bool(meta_c.get("from_cache")),
                     cache_roundtrip_ok=bool(meta_c.get("cache_roundtrip_ok")),
                     note="a spline-GAM classifier ([784,10], one univariate "
                          "spline per (pixel,class) pair, no interaction "
                          "terms), not a convolutional model"))
    state["mnist_sha"] = sha
    print(f"[e10] MNIST cubic acc {(pred_c == Yte).mean():.4f}  pwl "
          f"{(pred_p == Yte).mean():.4f}  |ok|={len(ok)}  sha {sha[:16]}",
          flush=True)

    eps_list = ((2.0 / 255.0, 8.0 / 255.0) if reduced else MNIST_EPS)
    imgs = sel[:3] if quick else sel
    # ---------------------------------------------------------------- B4
    for k, i in enumerate(imgs):
        x0 = Xte[i]
        label = int(pred_c[i])
        for eps in eps_list:
            lo = np.maximum(x0 - eps, 0.0)
            hi = np.minimum(x0 + eps, 1.0)
            am, ax = MN.attack_margin_hd(net_c, x0, eps, label, seed=int(i))
            base = dict(kind="mnist", bench="B4", prop="robust", idx=int(i),
                        pos=k, eps=float(eps), label=label,
                        attack_margin=_f(am), reduced=bool(reduced))
            t0 = time.perf_counter()
            olo, ohi, cache = ibp_net(net_c, lo, hi)
            m_ibp = ibp_margin(olo, ohi, label)
            s_ibp = time.perf_counter() - t0
            rows.append(dict(base, method="ibp", bound=_f(m_ibp),
                             cert_lo=[_f(v) for v in olo],
                             cert_hi=[_f(v) for v in ohi],
                             width=_f(float(np.mean(ohi - olo))), secs=_f(s_ibp),
                             verdict=("ROBUST" if m_ibp > 0 else "UNKNOWN"),
                             sound=bool(m_ibp <= am + 1e-6)))
            t0 = time.perf_counter()
            m_el, samp_m = ibp_elide(net_c, cache, label)
            s_el = s_ibp + (time.perf_counter() - t0)
            rows.append(dict(base, method="ibp-elide", bound=_f(m_el),
                             secs=_f(s_el), samp_margin=_f(samp_m),
                             verdict=("ROBUST" if m_el > 0 else "UNKNOWN"),
                             sound=bool(m_el <= am + 1e-6)))
            del cache
        if (k + 1) % 10 == 0:
            print(f"[e10]   B4 {k + 1}/{len(imgs)} images", flush=True)

    # ------------------------------------------------------------- B4b
    sub = sel[:2] if quick else sel[:10]
    layer = net_c.layers[0]
    for k, i in enumerate(sub):
        x0 = Xte[i]
        label = int(pred_c[i])
        for eps in eps_list:
            lo = np.maximum(x0 - eps, 0.0)
            hi = np.minimum(x0 + eps, 1.0)
            am, ax = MN.attack_margin_hd(net_c, x0, eps, label, seed=int(i))
            t0 = time.perf_counter()
            A, off_lo, off_hi, e_lo, e_hi = MN.relax_layer_sparse(layer, lo, hi)
            S = MN.KANSparseStar(lo, hi, A, off_lo, off_hi, e_lo, e_hi,
                                 tighten=True)
            mval, mx, n_lp = S.margin(label)
            clo, chi = S.bounds()
            secs = time.perf_counter() - t0
            cex = None
            status = "ROBUST" if mval > 0 else "UNKNOWN"
            if mval <= 0 and mx is not None:
                cand = np.clip(np.asarray(mx, float), lo, hi)
                if int(net_c.predict(cand[None, :])[0]) != label:
                    cex, status = cand, "FALSIFIED"
            chk = MN.check_verdict_hd(net_c, x0, eps, label, status, mval, cex,
                                      attack=(am, ax))
            cva = MN.certified_vs_attainable_hd(net_c, lo, hi, clo, chi,
                                                seed=int(i),
                                                extra=np.atleast_2d(ax))
            rows.append(dict(kind="mnist", bench="B4b", prop="robust",
                             idx=int(i), pos=k, eps=float(eps), label=label,
                             method="star-approx", bound=_f(mval),
                             verdict=status, secs=_f(secs), n_lp=int(S.n_lp),
                             stars_out=1, attack_margin=_f(am),
                             cert_lo=[_f(v) for v in clo],
                             cert_hi=[_f(v) for v in chi],
                             width=_f(float(np.mean(chi - clo))),
                             width_ratio=_f(cva["width_ratio"]),
                             box_sound=bool(cva["sound"]),
                             nnz=int(S.nnz), n_pred=int(S.n_pred),
                             n_row=int(S.n_row), dense_bytes=int(S.dense_bytes),
                             cex_confirmed=chk["cex_confirmed"],
                             sound=bool(chk["sound"] and cva["sound"])))
        print(f"[e10]   B4b {k + 1}/{len(sub)} images", flush=True)

    # -------------------------------------------------------------- B5
    rem_b5 = BUDGET_MIN - (time.perf_counter() - state["t0"]) / 60.0
    if rem_b5 < 8.0 and b5_cap > 120.0:
        b5_cap = 120.0
        print(f"[e10] GATE: {rem_b5:.1f} min remaining before B5 -> "
              f"time_limit cut to 120 s (the bound is sound at any cap; only "
              f"the gap changes)", flush=True)
    i = int(sel[0])
    x0, label, eps = Xte[i], int(pred_c[i]), 1.0 / 255.0
    lo = np.maximum(x0 - eps, 0.0)
    hi = np.minimum(x0 + eps, 1.0)
    z0 = net_c.forward(x0[None, :])[0].copy()
    z0[label] = -np.inf
    j = int(np.argmax(z0))                       # the top runner-up
    print(f"[e10] B5: image {i}, label {label}, runner-up {j}, "
          f"eps=1/255, K=2, cap {b5_cap:g}s -- building", flush=True)
    tb = time.perf_counter()
    bd = build_pwa_milp(net_c, lo, hi, 2)
    sb = time.perf_counter() - tb
    print(f"[e10]   build {sb:.1f}s  {bd['n_var']} vars / {bd['n_row']} rows / "
          f"{bd['nnz']} nnz / {bd['n_bin']} shared bin ({bd['n_bin_naive']} "
          f"naive) -- solving", flush=True)
    r = solve_pwa(bd, milp_margin(bd, label, j), time_limit=b5_cap)
    am, ax = MN.attack_margin_hd(net_c, x0, eps, label, seed=i)
    olo, ohi, cache = ibp_net(net_c, lo, hi)
    m_ibp = ibp_margin(olo, ohi, label)
    m_el, _ = ibp_elide(net_c, cache, label)
    A, off_lo, off_hi, e_lo, e_hi = MN.relax_layer_sparse(layer, lo, hi)
    S = MN.KANSparseStar(lo, hi, A, off_lo, off_hi, e_lo, e_hi, tighten=True)
    t0 = time.perf_counter()
    m_star, _, _ = S.margin(label)
    S.bounds()
    s_star = time.perf_counter() - t0
    verdict = "UNKNOWN"
    if r["bound"] is not None and r["bound"] > 0:
        verdict = "ROBUST"
    rows.append(dict(kind="mnist", bench="B5", prop="robust", idx=i, pos=0,
                     eps=float(eps), label=label, runner_up=j,
                     method="pwa-milp-K2", bound=_f(r["bound"]),
                     incumbent=_f(r["incumbent"]), verdict=verdict,
                     secs=_f(sb + r["secs"]), secs_build=_f(sb),
                     secs_solve=_f(r["secs"]), n_var=bd["n_var"],
                     n_row=bd["n_row"], nnz=int(bd["nnz"]), n_bin=bd["n_bin"],
                     n_bin_naive=bd["n_bin_naive"], status=r["status"],
                     mip_gap=_f(r["mip_gap"]),
                     mip_node_count=r["mip_node_count"],
                     timed_out=r["timed_out"], time_limit=float(b5_cap),
                     attack_margin=_f(am),
                     dual_equals_fun_on_timeout=bool(r["dual_is_fun"]
                                                     and r["timed_out"]),
                     ibp_bound=_f(m_ibp), ibp_elide_bound=_f(m_el),
                     star_bound=_f(m_star), star_secs=_f(s_star),
                     star_n_lp=int(S.n_lp),
                     n_row_identity=int(784 * (1 + 2 * 2 + 2 * 2 * 10) + 10),
                     extrapolated=dict(
                         K4=dict(n_row=784 * (1 + 22 * 4) + 10, n_bin=784 * 4),
                         K8=dict(n_row=784 * (1 + 22 * 8) + 10, n_bin=784 * 8),
                         note="sizes only; the method was NOT run at K=4 or "
                              "K=8 on MNIST and no claim is made about it "
                              "there"),
                     sound=bool(r["bound"] is None or r["bound"] <= am + 1e-6)))
    print(f"[e10]   B5 solve {r['secs']:.1f}s status={r['status']} "
          f"dual={r['bound']} incumbent={r['incumbent']} gap={r['mip_gap']} "
          f"nodes={r['mip_node_count']} | ibp {m_ibp:+.4f} elide {m_el:+.4f} "
          f"star {m_star:+.4f} ({s_star:.2f}s) attack {am:+.4f}", flush=True)
    return net_c, sel


# ================================================================== C-checks

def run_checks(rows, state):
    ck = {}
    qrows = [r for r in rows if r["kind"] in ("query", "box")]

    # ---- C1 attainable floor
    bad = [r for r in qrows if r.get("sound") is False]
    ck["C1_bound_respects_attainable_floor"] = dict(
        pass_=not bad, n_rows=len(qrows), n_violations=len(bad),
        violations=[{k: r.get(k) for k in ("bench", "prop", "idx", "eps",
                                           "method", "bound", "attack_margin",
                                           "cert_lo", "cert_hi", "samp_lo",
                                           "samp_hi")} for r in bad[:8]])

    # ---- C2 star-approx >= ibp_plain
    by = {}
    for r in rows:
        # B4 (IBP), B4b (star) and B5 (MILP) are the *same* queries measured by
        # different methods, so C2/C3 pair them on (image, eps).
        if r["kind"] in ("query", "mnist"):
            b = {"B4b": "B4", "B5": "B4"}.get(r["bench"], r["bench"])
            by.setdefault((b, r["idx"], r["eps"]), {})[r["method"]] = r
    viol, n_c2 = [], 0
    eb_star, eb_hyb = {}, {}
    for k, d in by.items():
        if "ibp" in d and "star-approx" in d and d["star-approx"]["bound"] is not None:
            n_c2 += 1
            if d["star-approx"]["bound"] < d["ibp"]["bound"] - 1e-9:
                viol.append(dict(key=list(k), star=d["star-approx"]["bound"],
                                 ibp=d["ibp"]["bound"]))
        b = k[0]
        if "ibp-elide" in d:
            e = d["ibp-elide"]["bound"]
            for m, acc in (("star-approx", eb_star), ("star-hybrid", eb_hyb)):
                if m in d and d[m]["bound"] is not None:
                    acc.setdefault(b, [0, 0])
                    acc[b][1] += 1
                    if e > d[m]["bound"] + 1e-12:
                        acc[b][0] += 1
    ck["C2_star_approx_ge_ibp_plain"] = dict(
        pass_=not viol, n_compared=n_c2, n_violations=len(viol),
        violations=viol[:8],
        n_elide_beats_star={k: v[0] for k, v in eb_star.items()},
        n_elide_beats_star_of={k: v[1] for k, v in eb_star.items()},
        n_elide_beats_hybrid={k: v[0] for k, v in eb_hyb.items()},
        n_elide_beats_hybrid_of={k: v[1] for k, v in eb_hyb.items()},
        note="reported measurement, NOT a gate: ibp-elide is not dominated by "
             "approx-star at depth 1 (DESIGN2 sec 3.1a)")

    # ---- C3 no ROBUST where a witness/attack is confirmed misclassified
    bad3 = []
    for k, d in by.items():
        falsified = any(r.get("cex_confirmed") for r in d.values())
        am = next((r.get("attack_margin") for r in d.values()
                   if r.get("attack_margin") is not None), None)
        if falsified or (am is not None and am <= 0):
            for m, r in d.items():
                if r.get("verdict") == "ROBUST":
                    bad3.append(dict(key=list(k), method=m,
                                     bound=r.get("bound"), attack_margin=am))
    ck["C3_no_robust_where_witness_confirmed"] = dict(
        pass_=not bad3, n_violations=len(bad3), violations=bad3[:8])

    # ---- C4 every FALSIFIED carries a confirmed witness
    bad4 = [dict(bench=r["bench"], idx=r["idx"], eps=r.get("eps"),
                 method=r["method"])
            for r in rows if r.get("verdict") == "FALSIFIED"
            and not r.get("cex_confirmed")]
    nf = sum(1 for r in rows if r.get("verdict") == "FALSIFIED")
    ck["C4_falsified_witness_confirmed"] = dict(
        pass_=not bad4, n_falsified=nf, n_unconfirmed=len(bad4),
        violations=bad4[:8])

    # ---- C5 reproduce the cached kanverify rows (match by GEOMETRY)
    ck["C5_reproduces_cached_kanverify"] = _c5(rows)

    # ---- C6 / C7 / C8 filled in by their runners
    ck["C6_bigM_trap"] = state.get("c6", dict(pass_=None,
                                              note="not exercised"))
    mrows = [r for r in rows if r["kind"] in ("query", "box", "mnist")
             and str(r.get("method", "")).startswith("pwa-milp")]
    st_bad = [dict(bench=r["bench"], idx=r.get("idx"), method=r["method"])
              for r in mrows
              if r.get("status") is None or r.get("timed_out") is None]
    dfun = [dict(bench=r["bench"], idx=r.get("idx"), method=r["method"])
            for r in mrows if r.get("dual_equals_fun_on_timeout")]
    nmilp = len(mrows)
    ck["C7_milp_bound_is_dual_bound"] = dict(
        pass_=not st_bad and not dfun, n_milp_rows=nmilp,
        n_missing_status=len(st_bad), n_dual_equals_fun_on_timeout=len(dfun),
        n_timed_out=sum(1 for r in rows if r.get("timed_out")),
        note="every reported MILP bound is res.mip_dual_bound; res.fun is "
             "recorded only as 'incumbent' and never used as a certificate")
    ck["C8_milp_incumbent_reexecuted"] = state.get(
        "c8", dict(pass_=None, note="not run"))
    ck["C9_mnist_weights_sha256"] = _c9(state)
    return ck


def _c9(state):
    sha = state.get("mnist_sha")
    if sha is None:
        return dict(pass_=None, status="not_available", why=MNIST_WHY)
    out = dict(e10_weights_sha256=sha)
    p = C.RESULTS / "e9_mnist.json"
    if not p.exists():
        return dict(out, pass_=None, status="e9_not_available",
                    why="results/e9_mnist.json absent (E9 had not finished when "
                        "E10 ran); the hash is recorded so a later comparison "
                        "is mechanical")
    try:
        m = json.loads(p.read_text()).get("meta", {})
        cand = json.dumps(m)
        hit = sha in cand
        return dict(out, pass_=bool(hit), status="checked",
                    e9_meta_contains_hash=bool(hit))
    except Exception as exc:
        return dict(out, pass_=None, status="e9_unreadable", why=str(exc))


def _c5(rows):
    out = {}
    # --- E1
    f = C.RESULTS / "e1_exactness.json"
    if not f.exists():
        out["e1_exactness"] = dict(status="not_available")
    else:
        cached = [r for r in json.loads(f.read_text())["rows"]
                  if r.get("kind") == "query" and r.get("arm") == "cubic"]
        mine = [r for r in rows if r["kind"] == "query" and r["bench"] == "B1"
                and str(r["method"]).startswith("star-")]
        nm = nu = nd = 0
        diffs = []
        for r in mine:
            mode = r["method"].split("-", 1)[1]
            hit = None
            for c in cached:
                if (c["mode"] == mode and abs(c["eps"] - r["eps"]) <= 1e-12
                        and max(abs(a - b) for a, b in
                                zip(c["x0"], r["x0"])) <= 1e-12):
                    hit = c
                    break
            if hit is None:
                nu += 1
                continue
            nm += 1
            dm = abs((hit["margin"] or 0.0) - (r["bound"] or 0.0))
            diffs.append(dm)
            if hit["status"] != r["verdict"] or dm > 1e-9:
                nd += 1
        out["e1_exactness"] = dict(status="checked", n_matched=nm,
                                   n_unmatched=nu, n_disagreed=nd,
                                   max_abs_margin_diff=_f(max(diffs,
                                                              default=0.0)),
                                   pass_=bool(nd == 0 and nu == 0))
    # --- CS1
    f = C.RESULTS / "e5_cs1_pendulum.json"
    if not f.exists():
        out["e5_cs1_pendulum"] = dict(status="not_available")
    else:
        cached = [r for r in json.loads(f.read_text())["rows"]
                  if r.get("kind") == "box" and r.get("arm") == "cubic"]
        mine = [r for r in rows if r["kind"] == "box" and r["bench"] == "B2"
                and str(r["method"]).startswith("star-")]
        nm = nu = nd = 0
        diffs = []
        for r in mine:
            mode = r["method"].split("-", 1)[1]
            hit = None
            for c in cached:
                if (c["mode"] == mode and c["prop"] == r["prop"]
                        and max(abs(a - b) for a, b in
                                zip(c["u_lo"], r["u_lo"])) <= 1e-12
                        and max(abs(a - b) for a, b in
                                zip(c["u_hi"], r["u_hi"])) <= 1e-12):
                    hit = c
                    break
            if hit is None:
                nu += 1
                continue
            nm += 1
            d = max(abs(hit["cert_lo_net"] - r["cert_lo_net"]),
                    abs(hit["cert_hi_net"] - r["cert_hi_net"]))
            diffs.append(d)
            if d > 1e-9:
                nd += 1
        out["e5_cs1_pendulum"] = dict(status="checked", n_matched=nm,
                                      n_unmatched=nu, n_disagreed=nd,
                                      max_abs_bound_diff=_f(max(diffs,
                                                                default=0.0)),
                                      pass_=bool(nd == 0 and nu == 0))
    # --- CS2
    f = C.RESULTS / "e5_cs2_toy.json"
    if not f.exists():
        out["e5_cs2_toy"] = dict(status="not_available")
    else:
        cached = [r for r in json.loads(f.read_text())["rows"]
                  if r.get("kind") == "q1_box" and r.get("arm") == "cubic"
                  and r.get("grid") == 5]
        mine = [r for r in rows if r["kind"] == "box" and r["bench"] == "B3"
                and str(r["method"]).startswith("star-")]
        nm = nu = nd = 0
        diffs = []
        for r in mine:
            mode = r["method"].split("-", 1)[1]
            hit = None
            for c in cached:
                if (c["mode"] == mode
                        and abs(c["x_lo"] - r["u_lo"][0]) <= 1e-12
                        and abs(c["x_hi"] - r["u_hi"][0]) <= 1e-12
                        and abs(c["y_lo"] - r["u_lo"][1]) <= 1e-12
                        and abs(c["y_hi"] - r["u_hi"][1]) <= 1e-12):
                    hit = c
                    break
            if hit is None:
                nu += 1
                continue
            nm += 1
            # e5_cs2_toy records q1_box bounds in PHYSICAL (raw) units, unlike
            # e5_cs1_pendulum which carries both; compare like with like.
            d = max(abs(hit["cert_lo"] - r["cert_lo"]),
                    abs(hit["cert_hi"] - r["cert_hi"]))
            diffs.append(d)
            if d > 1e-9:
                nd += 1
        out["e5_cs2_toy"] = dict(status="checked", n_matched=nm,
                                 n_unmatched=nu, n_disagreed=nd,
                                 max_abs_bound_diff=_f(max(diffs, default=0.0)),
                                 pass_=bool(nd == 0 and nu == 0))
    checked = [v for v in out.values() if v.get("status") == "checked"]
    out["pass_"] = bool(checked and all(v["pass_"] for v in checked))
    return out


def run_c6(rows, net, state):
    """C6 -- the big-M orientation trap, and it must not be vacuous.

    The flipped variant sizes ``M_lo`` from ``u_p - z_i`` instead of
    ``z_i - l_p``.  Whether that actually cuts feasible points is a computable
    condition, not a hope: with ``b[p,i] = 0`` the flipped row reads
    ``x_p >= z_i - (u_p - z_i) - 1``, which bites exactly when
    ``2 z_i - u_p - 1 > l_p``, i.e. when ``(K - 2i)/K * (u_p - l_p) < ... ``
    fails -- concretely when ``(2i/K - 1)(u_p - l_p) > 1``.  At ``K = 2`` the
    largest ``i`` is 1, giving ``0 > 1``: **never**.  So the trap is provably
    vacuous at ``K = 2`` and the check is run at ``K = 8`` first, where the
    widest coordinate (the hidden-layer interval) does trigger it.  Both the
    exercised and the vacuous ``K`` are reported.
    """
    cands = [r for r in rows if r["kind"] == "query"
             and r["method"] == "pwa-milp-K2"]
    cands.sort(key=lambda r: -r["eps"])
    tried = []
    stop = False
    for K in (8, 4, 2):
        if stop:
            break
        for r in cands[:5]:
            x0 = np.asarray(r["x0"], float)
            eps, label = r["eps"], r["label"]
            lo, hi = x0 - eps, x0 + eps
            bd_ok = build_pwa_milp(net, lo, hi, K, flip_trap=False)
            bd_bad = build_pwa_milp(net, lo, hi, K, flip_trap=True)
            best_ok, best_bad = np.inf, np.inf
            for j in range(net.widths[-1]):
                if j == label:
                    continue
                a = solve_pwa(bd_ok, milp_margin(bd_ok, label, j))
                b = solve_pwa(bd_bad, milp_margin(bd_bad, label, j))
                if a["bound"] is not None:
                    best_ok = min(best_ok, a["bound"])
                if b["bound"] is not None:
                    best_bad = min(best_bad, b["bound"])
            am = r["attack_margin"]
            ex = bool(best_bad > best_ok + 1e-9)
            tried.append(dict(K=K, idx=r["idx"], eps=eps,
                              correct_bound=_f(best_ok),
                              flipped_bound=_f(best_bad), attack_margin=_f(am),
                              exercised=ex,
                              excess=_f(best_bad - best_ok),
                              flipped_exceeds_attack=bool(best_bad
                                                          > am + 1e-6),
                              flipped_false_robust=bool(best_bad > 0 >= am)))
            # keep scanning for the strongest demonstration -- one where the
            # flipped bound exceeds the ATTAINABLE attack margin, i.e. a false
            # ROBUST -- and stop as soon as one is found
            if tried[-1]["flipped_exceeds_attack"]:
                stop = True
                break
    hit = sorted([t for t in tried if t["exercised"]],
                 key=lambda t: (t["flipped_exceeds_attack"], t["excess"]),
                 reverse=True)
    ok = bool(hit)
    state["c6"] = dict(
        pass_=ok, n_instances_tried=len(tried), attempts=tried,
        strongest=(hit[0] if hit else None),
        n_exercised=len(hit),
        exercised_at_K=(hit[0]["K"] if hit else None),
        note=(f"flipped M_lo = (u_p - z_i) + 1 returned a STRICTLY GREATER "
              f"bound than the correct M_lo = (z_i - l_p) + 1 "
              f"(excess {hit[0]['excess']:+.4g}), i.e. it silently CUT "
              f"feasible points; false ROBUST would be reported: "
              f"{hit[0]['flipped_false_robust']}; bound exceeds the attainable "
              f"attack margin: {hit[0]['flipped_exceeds_attack']}"
              if ok else
              "trap not exercised on any instance tried; note that at K=2 it "
              "is provably vacuous (the flipped slack (2i/K - 1)(u-l) never "
              "exceeds the +1 absolute term for i <= K-1 = 1)"))


def run_c8(rows, state, nets):
    """C8 -- re-execute one MILP solution per (bench, K) through the true net."""
    seen, out = set(), []
    for r in rows:
        m = str(r.get("method", ""))
        if not m.startswith("pwa-milp"):
            continue
        key = (r["bench"], m)
        if key in seen:
            continue
        net = nets.get((r["bench"], r.get("case")))
        if net is None:
            continue
        seen.add(key)
        K = int(m.split("K")[1])
        lo = np.asarray(r["u_lo"] if r["kind"] == "box"
                        else np.asarray(r["x0"]) - r["eps"], float)
        hi = np.asarray(r["u_hi"] if r["kind"] == "box"
                        else np.asarray(r["x0"]) + r["eps"], float)
        bd = build_pwa_milp(net, lo, hi, K)
        if r["kind"] == "box":
            res = solve_pwa(bd, milp_out(bd, 0), sense=1)
        else:
            j = next(q for q in range(net.widths[-1]) if q != r["label"])
            res = solve_pwa(bd, milp_margin(bd, r["label"], j))
        if res["x"] is None:
            out.append(dict(bench=r["bench"], K=K, status="no solution"))
            continue
        used, av1, av2, per = c8_slack(net, bd, res["x"])
        out.append(dict(bench=r["bench"], case=r.get("case"), K=K, idx=r["idx"],
                        slack_used=_f(used), slack_available_1x=_f(av1),
                        slack_available_2x=_f(av2),
                        frac_of_2x=_f(used / av2 if av2 > 0 else None),
                        per_layer=per,
                        within_1x=bool(used <= av1 + 1e-6),
                        within_2x=bool(used <= av2 + 1e-6)))
    state["c8"] = dict(
        pass_=bool(out and all(o.get("within_2x", False) for o in out)),
        n_checked=len(out), rows=out,
        note="checked PER LAYER and PER OUTPUT COORDINATE q: the abstraction's "
             "own promise is |x^{l+1}[q] - true_q| <= 2 * sum_p delta[q,p] "
             "(the encoded edge and the true edge each sit within delta_e of "
             "the same interpolant, so their difference is at most 2 delta_e); "
             "the design's one-sided sum_e delta_e is reported as "
             "slack_available_1x. The reported row is the worst (layer, q) "
             "pair by used/available.")


# ================================================================ aggregates

METHODS = ["ibp", "ibp-elide", "pwa-milp-K2", "pwa-milp-K4", "pwa-milp-K8",
           "star-approx", "star-hybrid"]


def aggregate(rows):
    aggs = []
    groups = {}
    for r in rows:
        if r["kind"] not in ("query", "box", "mnist"):
            continue
        groups.setdefault((r["bench"], r.get("prop"), r["method"]), []).append(r)
    for (bench, prop, meth), rs in sorted(groups.items(),
                                          key=lambda t: (t[0][0], str(t[0][1]),
                                                         METHODS.index(t[0][2])
                                                         if t[0][2] in METHODS
                                                         else 99)):
        secs = [r["secs"] for r in rs if r.get("secs") is not None]
        v = {}
        for r in rs:
            v[r.get("verdict", "-")] = v.get(r.get("verdict", "-"), 0) + 1
        a = dict(kind="agg", bench=bench, prop=prop, method=meth, n=len(rs),
                 mean_secs=_f(float(np.mean(secs))) if secs else None,
                 median_secs=_f(float(np.median(secs))) if secs else None,
                 total_secs=_f(float(np.sum(secs))) if secs else None,
                 n_timeout=sum(1 for r in rs if r.get("timed_out")),
                 verdicts=v, all_sound=bool(all(r.get("sound") is not False
                                                for r in rs)))
        if rs[0]["kind"] in ("query", "mnist"):
            g = [r["attack_margin"] - r["bound"] for r in rs
                 if r.get("bound") is not None
                 and r.get("attack_margin") is not None]
            a["mean_gap_to_attack"] = _f(float(np.mean(g))) if g else None
            a["median_gap_to_attack"] = _f(float(np.median(g))) if g else None
            fr = [r["bound"] / r["attack_margin"] for r in rs
                  if r.get("bound") is not None and r.get("attack_margin")
                  and r["attack_margin"] > 0]
            a["mean_bound_over_attack"] = _f(float(np.mean(fr))) if fr else None
            a["n_robust"] = v.get("ROBUST", 0)
        else:
            wr = [r["width_ratio"] for r in rs
                  if r.get("width_ratio") is not None
                  and np.isfinite(r["width_ratio"])]
            a["mean_width_ratio"] = _f(float(np.mean(wr))) if wr else None
            a["median_width_ratio"] = _f(float(np.median(wr))) if wr else None
            a["n_proved"] = _proved(prop, rs)
        nv = [r["n_var"] for r in rs if r.get("n_var")]
        if nv:
            a["mean_n_var"] = _f(float(np.mean(nv)))
            a["mean_n_row"] = _f(float(np.mean([r["n_row"] for r in rs])))
            a["n_bin"] = int(rs[0]["n_bin"])
            a["n_bin_naive"] = int(rs[0]["n_bin_naive"])
            a["mean_nnz"] = _f(float(np.mean([r["nnz"] for r in rs])))
        aggs.append(a)
    return aggs


def _proved(prop, rs):
    n = 0
    for r in rs:
        lo, hi = r.get("cert_lo"), r.get("cert_hi")
        if lo is None or hi is None or not np.isfinite(lo) or not np.isfinite(hi):
            continue
        if prop == "P1":
            n += int(hi < 0.0)
        elif prop == "P2":
            n += int(lo > 0.0)
        elif prop == "P3":
            n += int(max(abs(lo), abs(hi)) <= 14.0)
        else:
            n += 1
    return n


def comparisons(rows):
    """The three required comparisons plus the Pareto count."""
    q = {}
    for r in rows:
        if r["kind"] in ("query", "box", "mnist"):
            # the three MNIST benchmarks measure the same queries with
            # different methods, so they form one comparison group
            b = {"B4b": "MNIST", "B4": "MNIST", "B5": "MNIST"}.get(r["bench"],
                                                                   r["bench"])
            q.setdefault((b, r.get("prop"), r["idx"],
                          r.get("eps")), {})[r["method"]] = r

    # (1) tightness at any cost / (3) cost-matched tightness
    win_any, win_cm, n_by_bench = {}, {}, {}
    cm_rows = []
    for key, d in q.items():
        bench = key[0]
        n_by_bench[bench] = n_by_bench.get(bench, 0) + 1
        if d and d[next(iter(d))]["kind"] in ("query", "mnist"):
            score = {m: r["bound"] for m, r in d.items()
                     if r.get("bound") is not None}
        else:
            score = {m: -(r["cert_hi"] - r["cert_lo"]) for m, r in d.items()
                     if r.get("cert_hi") is not None
                     and np.isfinite(r["cert_hi"]) and np.isfinite(r["cert_lo"])}
        if not score:
            continue
        best = max(score.values())
        for m, s in score.items():
            if s >= best - 1e-12:
                win_any.setdefault(bench, {}).setdefault(m, 0)
                win_any[bench][m] += 1
        # cost-matched: only methods no slower than star-hybrid on this query.
        # At MNIST there is no hybrid mode (DESIGN2 sec 2.1: the split frontier
        # is prod_p r_p at 784 coordinates), so the budget is star-approx's.
        ref = "star-hybrid" if "star-hybrid" in d else "star-approx"
        bud = d.get(ref, {}).get("secs")
        if bud is not None:
            aff = {m: s for m, s in score.items()
                   if d[m].get("secs") is not None and d[m]["secs"] <= bud + 1e-12}
            if aff:
                b2 = max(aff.values())
                for m, s in aff.items():
                    if s >= b2 - 1e-12:
                        win_cm.setdefault(bench, {}).setdefault(m, 0)
                        win_cm[bench][m] += 1
                cm_rows.append(dict(bench=bench, prop=key[1], idx=key[2],
                                    eps=key[3], budget_secs=_f(bud),
                                    budget_from=ref, n_affordable=len(aff),
                                    best_affordable=max(aff, key=aff.get),
                                    hybrid_is_best=bool(
                                        aff.get(ref, -np.inf) >= b2 - 1e-12)))
    # Pareto front on (time, tightness)
    par = {}
    for key, d in q.items():
        bench = key[0]
        pts = {m: (r.get("secs"), (r["bound"] if r["kind"] in ("query", "mnist")
                                   else -(r["cert_hi"] - r["cert_lo"])))
               for m, r in d.items()
               if r.get("secs") is not None
               and (r.get("bound") is not None
                    or (r.get("cert_hi") is not None
                        and np.isfinite(r["cert_hi"])))}
        pts = {m: v for m, v in pts.items() if v[1] is not None
               and np.isfinite(v[1])}
        for m, (t, b) in pts.items():
            dominated = any(t2 <= t + 1e-12 and b2 >= b - 1e-12
                            and (t2 < t - 1e-12 or b2 > b + 1e-12)
                            for m2, (t2, b2) in pts.items() if m2 != m)
            if not dominated:
                par.setdefault(bench, {}).setdefault(m, 0)
                par[bench][m] += 1
    return dict(n_queries=n_by_bench, win_any_cost=win_any,
                win_cost_matched=win_cm, pareto=par, cost_matched_rows=cm_rows)


# ==================================================================== figure

def make_figure(rows, comp):
    plt = C.setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    marks = {"ibp": "o", "ibp-elide": "s", "pwa-milp-K2": "^",
             "pwa-milp-K4": "v", "pwa-milp-K8": "D", "star-approx": "P",
             "star-hybrid": "*"}
    q = [r for r in rows if r["kind"] == "query" and r["bench"] == "B1"]
    eps_vals = sorted(set(r["eps"] for r in q))
    col = {e: C.OKABE[1 + i % 7] for i, e in enumerate(eps_vals)}

    # ---- (a) Pareto scatter on B1
    ax = axes[0]
    for e in eps_vals:
        pts = []
        for m in METHODS:
            rs = [r for r in q if r["eps"] == e and r["method"] == m
                  and r.get("bound") is not None and r.get("attack_margin")
                  and r["attack_margin"] > 0]
            if not rs:
                continue
            t = float(np.median([r["secs"] for r in rs]))
            y = float(np.median([r["bound"] / r["attack_margin"] for r in rs]))
            ax.scatter([t], [y], marker=marks[m], s=(90 if m == "star-hybrid"
                                                     else 46),
                       color=col[e], edgecolor="k", linewidth=0.4, zorder=3)
            pts.append((t, y))
        pts.sort()
        stair_x, stair_y, best = [], [], -np.inf
        for t, y in pts:
            if y > best:
                best = y
                stair_x.append(t)
                stair_y.append(y)
        if stair_x:
            ax.step(stair_x, stair_y, where="post", color=col[e], lw=1.0,
                    alpha=0.55, zorder=1)
    ax.axhline(1.0, color=C.OKABE[0], lw=0.9, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("seconds per query (median, log)")
    ax.set_ylabel("certified margin / attack margin")
    ax.set_title("(a) B1 annulus: cost vs tightness")
    h = [plt.Line2D([], [], marker=marks[m], ls="", color="0.35", mec="k",
                    mew=0.4, label=m) for m in METHODS]
    h += [plt.Line2D([], [], color=col[e], lw=3,
                     label=f"eps={e:g}") for e in eps_vals]
    lg = ax.legend(handles=h, fontsize=5.6, ncol=2, loc="lower right",
                   frameon=True, framealpha=0.9, borderpad=0.3,
                   handletextpad=0.4, columnspacing=0.8)
    lg.get_frame().set_edgecolor("none")

    # ---- (b) bars on B2 + B3
    ax = axes[1]
    ax2 = ax.twinx()
    ax2.grid(False)
    groups = [("B2", "P2"), ("B2", "P3"), ("B3", "Q1")]
    w = 0.8 / len(METHODS)
    for mi, m in enumerate(METHODS):
        wr, sc, lab = [], [], []
        for bench, prop in groups:
            rs = [r for r in rows if r["kind"] == "box" and r["bench"] == bench
                  and r["prop"] == prop and r["method"] == m
                  and r.get("width_ratio") is not None
                  and np.isfinite(r["width_ratio"])]
            wr.append(float(np.mean([r["width_ratio"] for r in rs])) if rs
                      else np.nan)
            sc.append(float(np.median([r["secs"] for r in rs])) if rs
                      else np.nan)
            lab.append(_proved(prop, rs))
        xs = np.arange(len(groups)) + mi * w - 0.4 + w / 2
        ax.bar(xs, wr, width=w * 0.92, color=C.OKABE[1 + mi % 7],
               edgecolor="k", linewidth=0.3, label=m)
        ax2.plot(xs, sc, marker="_", ls="", color="k", ms=6, mew=1.2)
        for x, v, n in zip(xs, wr, lab):
            if np.isfinite(v):
                ax.text(x, v + 0.01, str(n), ha="center", va="bottom",
                        fontsize=4.8, rotation=90, color="0.2")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{b}/{p}" for b, p in groups])
    ax.set_ylabel("mean certified width / sampled width")
    ax2.set_yscale("log")
    ax2.set_ylabel("median seconds (log)  [black dashes]")
    ax.axhline(1.0, color=C.OKABE[0], lw=0.9, ls="--")
    ax.set_title("(b) CS1 / CS2 enclosure (labels = boxes proved)")
    top = ax.get_ylim()[1]
    ax.set_ylim(0.0, top * 1.28)
    lg = ax.legend(fontsize=5.8, ncol=4, loc="upper center", frameon=True,
                   framealpha=0.9, borderpad=0.3, handletextpad=0.4,
                   columnspacing=0.8, handlelength=1.2)
    lg.get_frame().set_edgecolor("none")

    # ---- (c) MNIST
    ax = axes[2]
    mn = [r for r in rows if r["kind"] == "mnist"]
    if mn:
        for meth, bench, ci in (("ibp", "B4", 2), ("ibp-elide", "B4", 3),
                                ("star-approx", "B4b", 1)):
            rs = [r for r in mn if r["method"] == meth and r["bench"] == bench]
            if not rs:
                continue
            es = sorted(set(r["eps"] for r in rs))
            n = len(set(r["idx"] for r in rs))
            fr = [float(np.mean([r["verdict"] == "ROBUST" for r in rs
                                 if abs(r["eps"] - e) < 1e-12])) for e in es]
            ax.plot([e * 255 for e in es], fr, "-", marker="o", ms=4,
                    color=C.OKABE[ci], label=f"{meth} (n={n})")
        # empirical robust fraction (PGD survived), dashed
        rs = [r for r in mn if r["method"] == "ibp" and r["bench"] == "B4"]
        if rs:
            es = sorted(set(r["eps"] for r in rs))
            n = len(set(r["idx"] for r in rs))
            fr = [float(np.mean([r["attack_margin"] > 0 for r in rs
                                 if abs(r["eps"] - e) < 1e-12])) for e in es]
            ax.plot([e * 255 for e in es], fr, "--", color=C.OKABE[0], lw=1.2,
                    label=f"empirical (PGD, n={n})")
        b5 = [r for r in mn if r["bench"] == "B5"]
        if b5:
            r5 = b5[0]
            ax.plot([r5["eps"] * 255], [1.0 if r5["verdict"] == "ROBUST"
                                        else 0.0], marker="D", ms=7,
                    color=C.OKABE[4], ls="", zorder=5)
            g = ("" if r5["mip_gap"] is None
                 else f", gap {r5['mip_gap']:.1e}")
            ax.annotate(f"PWA-MILP K={r5['method'][-1]}\n1 query, "
                        f"{r5['secs']:.0f} s{g}\n"
                        f"{'timed out' if r5['timed_out'] else 'closed'}",
                        xy=(r5["eps"] * 255, 1.0 if r5["verdict"] == "ROBUST"
                            else 0.0), xytext=(3.3, 0.80), fontsize=5.6,
                        color=C.OKABE[4], ha="left",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                  ec="none", alpha=0.85),
                        arrowprops=dict(arrowstyle="->", lw=0.6,
                                        color=C.OKABE[4]))
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks([1, 2, 4, 8])
        ax.legend(fontsize=6, loc="lower left")
    else:
        ax.text(0.5, 0.55,
                "MNIST arms (B4 / B4b / B5) NOT RUN\n\n"
                "experiments/mnist.py is absent.\n"
                "It is E9's deliverable (DESIGN2.md sec 0, Delta 2)\n"
                "and E10 imports it read-only.\n\n"
                "Re-run e10_competitors.py after e9_mnist.py\n"
                "to fill this panel.",
                ha="center", va="center", fontsize=7.5, color=C.OKABE[2],
                transform=ax.transAxes)
        ax.set_xlim(0, 9)
        ax.set_ylim(0, 1)
        ax.set_xticks([1, 2, 4, 8])
    ax.set_xlabel("eps * 255")
    ax.set_ylabel("certified robust fraction")
    ax.set_title("(c) MNIST [784,10] cubic")
    fig.tight_layout()
    return C.save_fig(fig, "f8_competitors")


# =================================================================== markdown

def _pct(a, b):
    return "" if not b else f"{100.0 * a / b:.0f}%"


def render(payload):
    rows = payload["rows"]
    meta = dict(payload["meta"])
    ck = meta["checks"]
    # Derived prose and the three comparisons are RECOMPUTED from the cached
    # rows, never read back from meta: --render-only must be able to regenerate
    # them without measuring anything.
    comp = comparisons(rows)
    meta["comparisons"] = comp
    meta["competitor_wins"] = competitor_wins(rows, comp, ck)
    meta["sets_and_witnesses"] = sets_and_witnesses(rows)
    meta["mnist_depth1_note"] = (
        mnist_depth1_note(rows, ck)
        if any(r["kind"] == "mnist" for r in rows) else
        "MNIST arms not run; the depth-1 comparison is absent from this file "
        "rather than refuted by it.")
    aggs = [r for r in rows if r["kind"] == "agg"]
    L = []
    A = L.append

    A(f"# E10 — star vs IBP vs PWA-abstraction+MILP "
      f"(degree 3 + SiLU, no exact MILP)\n")
    A(f"*id* `{ID}` · *written* {meta['written']} · "
      f"*wall clock* {meta['wall_min']:.1f} min (budget {BUDGET_MIN:.0f} min) · "
      f"numpy {meta['numpy']}, scipy {meta['scipy']}\n")

    # ---- positioning paragraph
    A("## Positioning\n")
    A("`experiments/e6_milp.py` (E6) already answered the **degree-1 / no-base** "
      "regime, where a KAN is exactly continuous-piecewise-affine and a MILP "
      "encoding is **exact**: there the MILP is 16x faster per query and the "
      "verdicts agree everywhere. **E10 is the other regime** — degree 3 with a "
      "SiLU branch, where the network is *not* piecewise affine, **no exact MILP "
      "exists**, and every method (ours included) is an over-approximation. That "
      "is the regime the paper's method is for, and it is the regime "
      "arXiv:2602.06737 (Schwartz, Nagesh, Sankaranarayanan, Kaur, Sahai & Jha, "
      "FMCAD 2026) targets. Everything below is measured on `arm='cubic'` nets "
      "only. Success criteria here are honest, not rigged: **every place a "
      "competitor wins gets a sentence saying so.**\n")

    A("### Ground rules restated (DESIGN.md §0 + DESIGN2.md §0)\n")
    A("- `common.py` is imported read-only; `kanverify/` is never modified; every "
      "competitor is implemented inside `experiments/e10_competitors.py`.\n"
      "- Every RNG seed is a literal from the design (`default_rng(20)` for B1's "
      "points, `C.train_best` seeds `(0,)` / `(0,1,2)`).\n"
      "- Below `n <= 12` the **`common.py` soundness harness is used unchanged** "
      "(`C.attack_margin`, `C.certified_vs_attainable`, `C.check_verdict`); "
      "Delta 3's high-dimensional replacements would only be needed at "
      "`n = 784`.\n"
      "- **Delta 1 (network access) and Delta 2 (`experiments/mnist.py`) are the "
      "two deltas that bite here**; see the deviation note below.\n")

    # ---- deviation
    A("## Deviation from the design (reported, not silently absorbed)\n")
    if not MNIST_OK:
        A(f"**B4, B4b and B5 (the three MNIST benchmarks) were NOT RUN.** "
          f"Reason: `{MNIST_WHY}`. `DESIGN2.md` §0 Delta 2 makes "
          f"`experiments/mnist.py` a module **owned by E9** and imported "
          f"read-only by E10; authoring it inside E10 would create exactly the "
          f"two-copies-drift the delta exists to prevent, and `DESIGN2.md` §0 "
          f"forbids substituting a different experiment for a missing one. The "
          f"consequences are recorded rather than papered over:\n\n"
          f"- the **depth-1 IBP-elide result** (the design's measured 9/9 win "
          f"for `ibp-elide` over `star-approx` on the `[784,10]` spline GAM) is "
          f"**not reproduced here**; it is therefore *not* claimed as an E10 "
          f"measurement. The depth-qualified sentence the paper may write is "
          f"supported below only by the >=2-layer half (B1/B2/B3), where the "
          f"star wins;\n"
          f"- **check C9** (`weights_sha256` agreement with E9) is "
          f"`not_available`;\n"
          f"- **check C2** is verified on B1's 2-input queries only, not "
          f"additionally at 784 inputs as B4b would have done;\n"
          f"- figure panel (c) carries the explanation instead of a curve.\n\n"
          f"Everything else in §3 ran in full: B1 (120 queries), B2 (129 boxes), "
          f"B3 (36 boxes), all three `K` values, all seven methods, and checks "
          f"C1–C8. Re-running `python experiments/e10_competitors.py` after "
          f"`e9_mnist.py` exists will fill B4/B4b/B5 with no code change.\n")
    else:
        A(f"**All five benchmark groups ran** (B1, B2, B3, B4, B4b, B5). "
          f"`{MNIST_WHY}` — the module is E9's deliverable "
          f"(`DESIGN2.md` §0 Delta 2), imported read-only here and never "
          f"authored or edited by E10; its `cubic` weight cache was already "
          f"present, so no MNIST training time is charged to E10.\n\n"
          f"Two smaller deviations, both recorded rather than absorbed:\n\n"
          f"- **`results/e9_mnist.json` was {'present' if (C.RESULTS / 'e9_mnist.json').exists() else 'ABSENT'} "
          f"when E10 ran.** {'The 200-query star column is read from it.' if (C.RESULTS / 'e9_mnist.json').exists() else 'The full 200-query star column is therefore MISSING, and the star row in the MNIST tables and in figure panel (c) is the **40-query B4b subset** with its own denominator stated. It is not invented.'}\n"
          f"- **IBP-elide's cost is charged as `IBP pass + one extra pass`.** "
          f"The elision genuinely reuses the interval pass it needs anyway, so "
          f"timing it as a fresh independent run would overstate its cost; the "
          f"design's own description is 'costs one extra pass'.\n")

    # ---- the three comparisons
    A("## The three comparisons (DESIGN2 §3.4)\n")
    A("### 1. Tightness at any cost — queries won per method\n")
    A("A method 'wins' a query if its bound (robustness margin, or negated "
      "certified width for the enclosure benchmarks) ties the best over all "
      "seven methods, to 1e-12. Ties are counted for every method that holds "
      "them.\n")
    benches = sorted(comp["n_queries"])
    cols = [("bench", "bench", "")] + [(m, m, "") for m in METHODS] + \
           [("n", "n", "")]
    tb = []
    for b in benches:
        d = comp["win_any_cost"].get(b, {})
        tb.append(dict({"bench": b}, n=comp["n_queries"][b],
                       **{m: d.get(m, 0) for m in METHODS}))
    A(C.md_table(tb, cols))

    A("### 2. Cost — median seconds per query\n")
    A("Medians are over the raw per-query rows, so the MNIST group mixes B4 "
      "(IBP, 200 queries), B4b (star, 40) and B5 (one MILP) — three different "
      "denominators, listed per benchmark in their own sections.\n")
    _bg = {"B4": "MNIST", "B4b": "MNIST", "B5": "MNIST"}
    tb = []
    for b in benches:
        row = {"bench": b}
        for m in METHODS:
            v = [r["secs"] for r in rows
                 if r["kind"] in ("query", "box", "mnist")
                 and r.get("method") == m and r.get("secs") is not None
                 and _bg.get(r.get("bench"), r.get("bench")) == b]
            row[m] = None if not v else float(np.median(v))
        tb.append(row)
    A(C.md_table(tb, [("bench", "bench", "")]
                 + [(m, m, ".4f") for m in METHODS]))

    A("### 3. Cost-matched tightness — the comparison the paper should lead with\n")
    A("For every query, restrict to the methods whose wall clock did **not "
      "exceed** the wall clock `star-hybrid` spent on that same query, then ask "
      "which of those is tightest. This is the comparison that is neither rigged "
      "for us nor against us.\n")
    tb = []
    for b in benches:
        d = comp["win_cost_matched"].get(b, {})
        n = sum(1 for r in comp["cost_matched_rows"] if r["bench"] == b)
        tb.append(dict({"bench": b}, n=n, **{m: d.get(m, 0) for m in METHODS}))
    A(C.md_table(tb, cols))
    A("**Pareto front membership** — for each query, the methods not dominated "
      "on both (seconds, tightness):\n")
    tb = []
    for b in benches:
        d = comp["pareto"].get(b, {})
        tb.append(dict({"bench": b}, n=comp["n_queries"][b],
                       **{m: d.get(m, 0) for m in METHODS}))
    A(C.md_table(tb, cols))

    # ---- where competitors win
    A("## Where a competitor wins — stated plainly\n")
    for s in meta["competitor_wins"]:
        A(f"- {s}\n")

    # ---- per-benchmark
    A("## B1 — E1 annulus local robustness (`e1-annulus`, cubic, [2,6,2])\n")
    A("120 queries: 40 points from `default_rng(20).choice(len(X), 120)[:40]`, "
      "`eps in {0.05, 0.10, 0.20}`. The attainable floor is `C.attack_margin` "
      "(n = 2, so corner enumeration **and** the coordinate climb both run).\n")
    tb = [a for a in aggs if a["bench"] == "B1"]
    A(C.md_table(tb, [("method", "method", ""), ("n", "n", ""),
                      ("ROBUST", "n_robust", ""),
                      ("mean bound/attack", "mean_bound_over_attack", ".4f"),
                      ("mean gap to attack", "mean_gap_to_attack", ".4f"),
                      ("median s", "median_secs", ".4f"),
                      ("mean s", "mean_secs", ".4f"),
                      ("timeouts", "n_timeout", ""),
                      ("all sound", "all_sound", "")]))
    A("\nPer-eps detail (mean certified margin, and mean attack margin as the "
      "attainable ceiling):\n")
    q = [r for r in rows if r["kind"] == "query" and r["bench"] == "B1"]
    eps_vals = sorted(set(r["eps"] for r in q))
    tb = []
    for e in eps_vals:
        row = {"eps": e}
        for m in METHODS:
            v = [r["bound"] for r in q if r["eps"] == e and r["method"] == m
                 and r.get("bound") is not None]
            row[m] = float(np.mean(v)) if v else None
        am = [r["attack_margin"] for r in q if r["eps"] == e
              and r["method"] == "ibp"]
        row["attack"] = float(np.mean(am)) if am else None
        tb.append(row)
    A(C.md_table(tb, [("eps", "eps", ".2f")]
                 + [(m, m, ".3f") for m in METHODS]
                 + [("attack (ceiling)", "attack", ".3f")]))

    A("\nTwo individual queries, in the design's own format, so the reference "
      "table in DESIGN2 §3.5 can be compared directly:\n")
    tb = []
    for e in eps_vals:
        for pos in (0, 1):
            d = {r["method"]: r for r in q if r["eps"] == e and r["pos"] == pos}
            if not d:
                continue
            row = {"q": f"eps {e:g}, pt {pos + 1}"}
            row.update({m: (d[m]["bound"] if m in d else None)
                        for m in METHODS})
            row["attack"] = d["ibp"]["attack_margin"] if "ibp" in d else None
            tb.append(row)
    A(C.md_table(tb, [("query", "q", "")]
                 + [(m, m, "+.3f") for m in METHODS]
                 + [("attack", "attack", "+.3f")]))

    A("\n**Sets and witnesses (structural claim, instantiated).** "
      f"{meta['sets_and_witnesses']}\n")

    A("## B2 — CS1 pendulum (physical units)\n")
    A("Certified net-unit bounds are mapped back with `y = mu + sd * y_net` and "
      "**quoted in physical units**, as `DESIGN.md` §1 requires. P1 is one box "
      "`u in [-0.191,0.191]^2` (certified **max** of the barrier `< 0`); P2 is "
      "four slabs cut into 16 sub-boxes each = 64 boxes (certified **min** "
      "`> 0`); P3 is the 8x8 control grid (`|u| <= 14.0`, with the `<= 13.0` "
      "vacuity control read off the same certified interval). "
      "`ibp-elide` is a *margin* construction and has no enclosure analogue, so "
      "it has no row here — that is a definition, not a missing measurement.\n")
    for prop in ("P1", "P2", "P3"):
        tb = [a for a in aggs if a["bench"] == "B2" and a["prop"] == prop]
        if not tb:
            continue
        A(f"\n**{prop}** ({tb[0]['n']} box{'' if tb[0]['n'] == 1 else 'es'} "
          f"per method)\n")
        A(C.md_table(tb, [("method", "method", ""),
                          ("proved", "n_proved", ""),
                          ("mean width ratio", "mean_width_ratio", ".3f"),
                          ("median s", "median_secs", ".4f"),
                          ("timeouts", "n_timeout", ""),
                          ("mean vars", "mean_n_var", ".0f"),
                          ("mean rows", "mean_n_row", ".0f"),
                          ("bin shared", "n_bin", ""),
                          ("bin naive", "n_bin_naive", ""),
                          ("all sound", "all_sound", "")]))
    # P3's vacuity control: the same certified interval, read at 13.0
    p3 = [r for r in rows if r["kind"] == "box" and r.get("prop") == "P3"]
    if p3:
        A("\n**P3 vacuity control.** The property `|u| <= 14.0` is only "
          "informative if the tighter threshold `13.0` is *not* also proved "
          "everywhere; both are read off the **same** certified interval, so "
          "the control costs nothing:\n")
        tb = []
        for m in METHODS:
            rs = [r for r in p3 if r["method"] == m]
            if not rs:
                continue
            tb.append(dict(method=m, n=len(rs),
                           at14=sum(1 for r in rs
                                    if r.get("cert_lo") is not None
                                    and max(abs(r["cert_lo"]),
                                            abs(r["cert_hi"])) <= 14.0),
                           at13=sum(1 for r in rs
                                    if r.get("cert_lo") is not None
                                    and max(abs(r["cert_lo"]),
                                            abs(r["cert_hi"])) <= 13.0)))
        A(C.md_table(tb, [("method", "method", ""), ("boxes", "n", ""),
                          ("proved at |u|<=14.0", "at14", ""),
                          ("proved at |u|<=13.0 (control)", "at13", "")]))
        A("A method that proved all 64 at 13.0 as well would be telling us the "
          "grid is too coarse to distinguish the thresholds, not that the "
          "network is safe.\n")

    p1 = [r for r in rows if r["kind"] == "box" and r.get("prop") == "P1"]
    if p1:
        A("\nP1's single box. The design's reference row is quoted in **net** "
          "units (IBP `[-1.706, -0.530]` in 7 ms, MILP K=8 `[-1.234, -1.070]` "
          "in 2.67 s), so both unit systems are given:\n")
        A(C.md_table(sorted(p1, key=lambda r: METHODS.index(r["method"])
                            if r["method"] in METHODS else 99),
                     [("method", "method", ""),
                      ("cert lo (phys)", "cert_lo", ".4f"),
                      ("cert hi (phys)", "cert_hi", ".4f"),
                      ("cert lo (net)", "cert_lo_net", ".4f"),
                      ("cert hi (net)", "cert_hi_net", ".4f"),
                      ("samp lo (phys)", "samp_lo", ".4f"),
                      ("samp hi (phys)", "samp_hi", ".4f"),
                      ("width ratio", "width_ratio", ".3f"),
                      ("secs", "secs", ".4f"), ("sound", "sound", "")]))

    A("\n## B3 — CS2 global enclosure (6x6 grid, half-width 1/6)\n")
    tb = [a for a in aggs if a["bench"] == "B3"]
    A(C.md_table(tb, [("method", "method", ""), ("n", "n", ""),
                      ("mean width ratio", "mean_width_ratio", ".3f"),
                      ("median width ratio", "median_width_ratio", ".3f"),
                      ("median s", "median_secs", ".4f"),
                      ("timeouts", "n_timeout", ""),
                      ("mean rows", "mean_n_row", ".0f"),
                      ("bin shared", "n_bin", ""),
                      ("bin naive", "n_bin_naive", ""),
                      ("all sound", "all_sound", "")]))

    # ---- MNIST section
    A("\n## B4 / B4b / B5 — MNIST\n")
    if not MNIST_OK:
        A(f"**Not run.** `{MNIST_WHY}`.\n\n"
          "What that costs, stated so a reader can price it:\n\n"
          "| benchmark | what it would have measured | status |\n"
          "|---|---|---|\n"
          "| B4 | 200 IBP + IBP-elide queries, 50 images x 4 radii | not run |\n"
          "| B4b | 40 sparse-star queries (C2 at 784 inputs) | not run |\n"
          "| B5 | one `K=2` PWA-MILP at `eps=1/255`, `time_limit=300` | not run |\n\n"
          "The design's *own* measured B5 numbers (`DESIGN2.md` §3.2) are "
          "reproduced here **as design references, explicitly not as E10 "
          "measurements**: build 13.6 s; 10,202 variables / 35,290 rows / "
          "109,770 non-zeros; 1,568 shared binaries against 15,680 naive; solve "
          "300.1 s at `status=1` (time limit), incumbent `res.fun` 6.5936 (not a "
          "certificate) against `mip_dual_bound` 6.5918 (the bound that would be "
          "reported), `mip_gap` 2.67e-4 over 1,368 nodes. The row count "
          "`784*(1 + 2K + 2K*n_out) + n_out = 784*45 + 10 = 35,290` is an "
          "identity of the encoding implemented in this file, and this script's "
          "own `build_pwa_milp` reproduces exactly that arithmetic — it is the "
          "*solve* that was not run. Extrapolated sizes, again **not** run: "
          "`n_row = 784*(1 + 22K) + 10` gives 69,786 at `K=4` and 138,778 at "
          "`K=8`, with 3,136 and 6,272 shared binaries. **We do not claim the "
          "method fails at those budgets — it was not run at them.**\n")
    else:
        nrow = [r for r in rows if r["kind"] == "net" and r["bench"] == "B4"]
        n0 = nrow[0] if nrow else {}
        A(f"`mnist.trained_net('cubic')` came from the weight cache "
          f"(`from_cache={n0.get('from_cache')}`, round-trip hash OK = "
          f"`{n0.get('cache_roundtrip_ok')}`), so no training time is charged "
          f"here. Clean test accuracy: **cubic {n0.get('acc_cubic'):.4f}**, pwl "
          f"{n0.get('acc_pwl'):.4f}; `|ok| = {n0.get('n_ok')}` images both arms "
          f"classify correctly, from which `default_rng(909)` selects "
          f"{n0.get('n_sel')}. That accuracy is a **spline-GAM** accuracy — a "
          f"`[784,10]` KAN is one univariate spline per (pixel, class) pair "
          f"summed with no interaction terms — and must not be compared with "
          f"convolutional numbers.\n\n"
          f"**Delta 3 applies here and is not skipped**: at `n = 784` "
          f"`common.py`'s harness would allocate ~1.4 GB per sampling call and "
          f"run a hopeless 1,568-coordinate climb, so the attainable floor is "
          f"`mnist.attack_margin_hd` (PGD on the true margin through kanverify's "
          f"own exact backward pass) and `mnist.certified_vs_attainable_hd`. "
          f"Those are *floors*: `sound=False` would prove unsoundness, "
          f"`sound=True` is only a failure to refute.\n")

        A("\n### B4 (IBP + IBP-elide, 50 images x 4 radii) and B4b "
          "(sparse star, first 10 images x 4 radii)\n")
        A("The star column here is the **40-query B4b subset**, run inside this "
          "script precisely so C2 is checkable at 784 inputs rather than by "
          "cross-referencing another file. PWA-MILP is **not** run on B4/B4b — "
          "only the single B5 query — and that is a scope statement, not a "
          "blank cell.\n")
        mn = [r for r in rows if r["kind"] == "mnist"]
        es = sorted(set(r["eps"] for r in mn if r["bench"] in ("B4", "B4b")))
        tb = []
        for e in es:
            row = {"eps255": e * 255.0}
            for m, b in (("ibp", "B4"), ("ibp-elide", "B4"),
                         ("star-approx", "B4b")):
                v = [r["bound"] for r in mn if r["bench"] == b
                     and r["method"] == m and abs(r["eps"] - e) < 1e-12
                     and r.get("bound") is not None]
                row[m] = float(np.mean(v)) if v else None
                row["n_" + m] = len(v)
                nr = [r for r in mn if r["bench"] == b and r["method"] == m
                      and abs(r["eps"] - e) < 1e-12]
                row["cf_" + m] = (sum(1 for r in nr
                                      if r["verdict"] == "ROBUST") / len(nr)
                                  if nr else None)
            at = [r["attack_margin"] for r in mn if r["bench"] == "B4"
                  and r["method"] == "ibp" and abs(r["eps"] - e) < 1e-12]
            row["attack"] = float(np.mean(at)) if at else None
            tb.append(row)
        A(C.md_table(tb, [("eps*255", "eps255", ".0f"),
                          ("IBP mean bound", "ibp", "+.4f"),
                          ("IBP-elide mean bound", "ibp-elide", "+.4f"),
                          ("star-approx mean bound (n=40 subset)",
                           "star-approx", "+.4f"),
                          ("PGD attack (ceiling)", "attack", "+.4f"),
                          ("IBP cert frac (n=50)", "cf_ibp", ".2f"),
                          ("elide cert frac (n=50)", "cf_ibp-elide", ".2f"),
                          ("star cert frac (n=10)", "cf_star-approx", ".2f")]))
        A("\n**The three columns above have two different denominators** (IBP "
          "over all of `sel`, the star over its first 10), so they are *not* a "
          "head-to-head. The paired table below is: it restricts every method "
          "to exactly the (image, eps) pairs on which all three ran.\n")
        pair = {}
        for r in mn:
            if r["bench"] in ("B4", "B4b"):
                pair.setdefault((r["idx"], round(r["eps"], 12)),
                                {})[r["method"]] = r
        pair = {k: v for k, v in pair.items()
                if {"ibp", "ibp-elide", "star-approx"} <= set(v)}
        tb = []
        for e in es:
            sub = [v for k, v in pair.items() if abs(k[1] - e) < 1e-12]
            if not sub:
                continue
            row = {"eps255": e * 255.0, "n": len(sub)}
            for m in ("ibp", "ibp-elide", "star-approx"):
                row[m] = float(np.mean([d[m]["bound"] for d in sub]))
                row["cf_" + m] = float(np.mean([d[m]["verdict"] == "ROBUST"
                                                for d in sub]))
            row["attack"] = float(np.mean([d["ibp"]["attack_margin"]
                                           for d in sub]))
            row["elide_wins"] = sum(1 for d in sub
                                    if d["ibp-elide"]["bound"]
                                    > d["star-approx"]["bound"] + 1e-12)
            tb.append(row)
        A(C.md_table(tb, [("eps*255", "eps255", ".0f"), ("n paired", "n", ""),
                          ("IBP", "ibp", "+.4f"),
                          ("IBP-elide", "ibp-elide", "+.4f"),
                          ("star-approx", "star-approx", "+.4f"),
                          ("PGD attack", "attack", "+.4f"),
                          ("IBP cert frac", "cf_ibp", ".2f"),
                          ("elide cert frac", "cf_ibp-elide", ".2f"),
                          ("star cert frac", "cf_star-approx", ".2f"),
                          ("elide beats star", "elide_wins", "")]))
        tb = [a for a in aggs if a["bench"] in ("B4", "B4b", "B5")]
        A("\n" + C.md_table(tb, [("bench", "bench", ""),
                                 ("method", "method", ""), ("n", "n", ""),
                                 ("ROBUST", "n_robust", ""),
                                 ("mean gap to PGD", "mean_gap_to_attack",
                                  ".4f"),
                                 ("median s", "median_secs", ".3f"),
                                 ("all sound", "all_sound", "")]))
        A(f"\n{meta['mnist_depth1_note']}\n")

        A("\n### B5 — one PWA-MILP at MNIST scale, documented\n")
        b5 = [r for r in rows if r.get("bench") == "B5"
              and r["kind"] == "mnist"]
        if b5:
            r5 = b5[0]
            A(f"Image `{r5['idx']}` (label {r5['label']}, top runner-up "
              f"{r5['runner_up']}), `eps = 1/255`, `K = 2`, `time_limit = "
              f"{r5['time_limit']:.0f}` s, **one** class pair.\n\n")
            A("| quantity | measured here | DESIGN2 §3.2 reference |\n"
              "|---|---:|---:|\n"
              f"| build (pure-Python row assembly) | **{r5['secs_build']:.1f} s** | 13.6 s |\n"
              f"| variables / rows / non-zeros | **{r5['n_var']:,} / "
              f"{r5['n_row']:,} / {r5['nnz']:,}** | 10,202 / 35,290 / 109,770 |\n"
              f"| binaries, shared / naive | **{r5['n_bin']:,} / "
              f"{r5['n_bin_naive']:,}** | 1,568 / 15,680 |\n"
              f"| solve | **{r5['secs_solve']:.1f} s, `status="
              f"{r5['status']}`{' (TIME LIMIT)' if r5['timed_out'] else ''}** | "
              f"300.1 s, status=1 |\n"
              f"| incumbent `res.fun` (NOT a certificate) | "
              f"{'' if r5['incumbent'] is None else format(r5['incumbent'], '.4f')} | 6.5936 |\n"
              f"| **`mip_dual_bound` (the reported bound)** | "
              f"**{'' if r5['bound'] is None else format(r5['bound'], '.4f')}** | 6.5918 |\n"
              f"| `mip_gap` / `mip_node_count` | "
              f"{'' if r5['mip_gap'] is None else format(r5['mip_gap'], '.3g')} / "
              f"{r5['mip_node_count']} | 2.67e-4 / 1,368 |\n")
            A(f"\nRow-count identity, checked in code: "
              f"`784*(1 + 2K + 2K*n_out) + n_out = 784*45 + 10 = "
              f"{r5['n_row_identity']:,}` against the "
              f"{r5['n_row']:,} rows actually assembled.\n")
            A(f"\nOn the *same* query the other methods give: IBP "
              f"{r5['ibp_bound']:+.4f}, IBP-elide {r5['ibp_elide_bound']:+.4f}, "
              f"sparse star (approx, tighten) {r5['star_bound']:+.4f} in "
              f"{r5['star_secs']:.2f} s over {r5['star_n_lp']} LPs, PGD attack "
              f"{r5['attack_margin']:+.4f}.\n")
            tot = r5["secs"]
            A(f"\n**The honest report is not 'it explodes and returns nothing'** "
              f"— it returns a sound"
              f"{' (and, at this cap, already fairly tight)' if r5['bound'] is not None else ''}"
              f" dual bound. It is: *one class-pair, one image, one radius costs "
              f"{tot:.0f} s and "
              f"{'does not close' if r5['timed_out'] else 'closes'}, against "
              f"{r5['star_secs']:.1f} s for one star propagation that answers "
              f"all nine class-pairs and returns the whole certified logit box.* "
              f"Under the time limit the reported number is "
              f"`res.mip_dual_bound`, never `res.fun`; both are in the table "
              f"above so the difference is visible.\n")
            if not r5["timed_out"]:
                A(f"\n> **Material difference from the design's reference, "
                  f"reported as `DESIGN2.md` §0 requires.** The design measured "
                  f"this query as `status=1` (300 s time limit, 1,368 nodes, "
                  f"`mip_gap` 2.67e-4); here it **closed** in "
                  f"{r5['secs_solve']:.1f} s at "
                  f"{r5['mip_node_count']} node(s). The encoding is identical — "
                  f"the variable, row, non-zero and binary counts match the "
                  f"reference exactly — so the difference is the *instance*, "
                  f"not the method: the design's numbers came from a "
                  f"briefly-trained network, whereas this one is the fully "
                  f"trained nine-epoch `cubic` arm from E9's weight cache, "
                  f"whose LP relaxation at `eps = 1/255` is evidently tight "
                  f"enough for presolve to settle it at the root. **That is a "
                  f"result for the baseline and it is stated unhedged**: at "
                  f"`K = 2`, one radius and one class pair, PWA-MILP is exact "
                  f"enough and fast enough on this instance. It remains "
                  f"{r5['secs'] / max(r5['star_secs'], 1e-9):.0f}x the star's "
                  f"wall clock for 1/9 of the star's output.\n")
            ex = r5["extrapolated"]
            A(f"\nExtrapolated sizes at the larger budgets, "
              f"`n_row = 784*(1 + 22K) + 10`: **K=4 -> {ex['K4']['n_row']:,} "
              f"rows / {ex['K4']['n_bin']:,} shared binaries**, **K=8 -> "
              f"{ex['K8']['n_row']:,} rows / {ex['K8']['n_bin']:,} shared "
              f"binaries**. *The method was not run at K=4 or K=8 on MNIST.* We "
              f"do not claim it fails there.\n")

    # ---- checks
    A("\n## MUST PASS checks\n")
    order = ["C1_bound_respects_attainable_floor", "C2_star_approx_ge_ibp_plain",
             "C3_no_robust_where_witness_confirmed",
             "C4_falsified_witness_confirmed", "C5_reproduces_cached_kanverify",
             "C6_bigM_trap", "C7_milp_bound_is_dual_bound",
             "C8_milp_incumbent_reexecuted", "C9_mnist_weights_sha256"]
    for k in order:
        v = ck.get(k, {})
        p = v.get("pass_")
        tag = "**PASS**" if p is True else ("**FAIL**" if p is False
                                            else "*n/a*")
        extra = ""
        if k == "C1_bound_respects_attainable_floor":
            extra = (f" — {v['n_rows']} rows checked, {v['n_violations']} "
                     f"violations")
        elif k == "C2_star_approx_ge_ibp_plain":
            extra = (f" — {v['n_compared']} robustness queries, "
                     f"{v['n_violations']} violations; "
                     f"`n_elide_beats_star` {v['n_elide_beats_star']} of "
                     f"{v['n_elide_beats_star_of']}, `n_elide_beats_hybrid` "
                     f"{v['n_elide_beats_hybrid']} of "
                     f"{v['n_elide_beats_hybrid_of']} (measurements, not gates)")
        elif k == "C3_no_robust_where_witness_confirmed":
            extra = (f" — {v['n_violations']} queries where some method said "
                     f"ROBUST while a witness or the attack was a confirmed "
                     f"misclassification")
        elif k == "C4_falsified_witness_confirmed":
            extra = (f" — {v['n_falsified']} FALSIFIED verdicts, "
                     f"{v['n_unconfirmed']} without a confirmed witness")
        elif k == "C5_reproduces_cached_kanverify":
            bits = []
            for f_ in ("e1_exactness", "e5_cs1_pendulum", "e5_cs2_toy"):
                d = v.get(f_, {})
                if d.get("status") == "checked":
                    bits.append(f"`{f_}` matched {d['n_matched']}, unmatched "
                                f"{d['n_unmatched']}, disagreed "
                                f"{d['n_disagreed']} (max diff "
                                f"{d.get('max_abs_margin_diff', d.get('max_abs_bound_diff')):.2e})")
                else:
                    bits.append(f"`{f_}` **not_available**")
            extra = " — " + "; ".join(bits)
        elif k == "C6_bigM_trap":
            a = v.get("strongest") or (v.get("attempts") or [{}])[-1]
            extra = (f" — exercised at K={v.get('exercised_at_K')}: correct "
                     f"bound {a.get('correct_bound')}, flipped bound "
                     f"{a.get('flipped_bound')} (excess {a.get('excess')}), "
                     f"attack margin {a.get('attack_margin')}; flipped exceeds "
                     f"the attainable attack margin: "
                     f"{a.get('flipped_exceeds_attack')}; flipped reports a "
                     f"false ROBUST: {a.get('flipped_false_robust')}. "
                     f"{v.get('n_exercised')} of {v.get('n_instances_tried')} "
                     f"(K, query) instances tried were exercised; at K=2 the "
                     f"trap is provably vacuous on these boxes (the flipped "
                     f"slack (2i/K - 1)(u-l) never beats the +1 absolute term "
                     f"for i <= K-1 = 1), which is why the check sweeps K")
        elif k == "C7_milp_bound_is_dual_bound":
            extra = (f" — {v['n_milp_rows']} MILP rows, {v['n_timed_out']} "
                     f"timed out, {v['n_dual_equals_fun_on_timeout']} rows where "
                     f"the reported bound coincided with `res.fun` under a "
                     f"timeout")
        elif k == "C8_milp_incumbent_reexecuted":
            extra = f" — {v.get('n_checked')} (bench, K) pairs re-executed"
        elif k == "C9_mnist_weights_sha256":
            extra = f" — {v.get('why')}"
        A(f"- **{k}**: {tag}{extra}\n")
    A("\nA failing check is a result and is left in the JSON, loudly. "
      "`C6`'s attempts, `C8`'s per-pair slack and `C5`'s per-file counts are all "
      "in `results/e10_competitors.json` under `meta.checks`.\n")

    A("\n## Artifacts\n")
    for p in meta["figures"]:
        A(f"- `{p}`\n")
    A("- `results/e10_competitors.json`\n- `results/e10_competitors.md`\n")
    # The repo's markdown is ASCII-only (C.write_md writes with the platform
    # codec, which mangles anything else on Windows).
    txt = "".join(L)
    for a, b in (("—", " -- "), ("–", "-"), ("§", "sec "),
                 ("→", "->"), ("≥", ">="), ("≤", "<="),
                 ("×", "x"), ("’", "'"), ("“", '"'),
                 ("”", '"'), ("…", "..."), ("±", "+/-"),
                 ("ε", "eps"), ("φ", "phi"), ("δ", "delta"),
                 ("≠", "!="), ("·", "*"), ("⊆", "contains"),
                 ("⊇", "contains")):
        txt = txt.replace(a, b)
    return txt.encode("ascii", "replace").decode("ascii")


# ==================================================================== main

def competitor_wins(rows, comp, ck):
    """Every place a competitor beats us, written out as a sentence."""
    out = []
    q = {}
    for r in rows:
        if r["kind"] in ("query", "box", "mnist"):
            b = {"B4b": "MNIST", "B4": "MNIST", "B5": "MNIST"}.get(r["bench"],
                                                                   r["bench"])
            q.setdefault((b, r.get("prop"), r["idx"], r.get("eps")),
                         {})[r["method"]] = r

    # IBP speed -- per benchmark, because the units differ by two orders of
    # magnitude between a 2-input net and a 784-input one
    _bg = {"B4": "MNIST", "B4b": "MNIST", "B5": "MNIST"}
    for bench in ("B1", "B2", "B3", "MNIST"):
        med = {}
        for m in METHODS:
            v = [r["secs"] for r in rows
                 if r.get("method") == m and r.get("secs") is not None
                 and _bg.get(r.get("bench"), r.get("bench")) == bench]
            if v:
                med[m] = float(np.median(v))
        if "ibp" not in med or len(med) < 2:
            continue
        def _r(v):
            return f"{v:.1f}x" if v < 10 else f"{v:.0f}x"
        bits = ", ".join(f"{m} {_r(med[m] / med['ibp'])}" for m in METHODS
                         if m in med and m != "ibp")
        out.append(f"**IBP is the fastest method on {bench} and it is not "
                   f"close.** Median {med['ibp'] * 1000:.1f} ms per query "
                   f"against {bits}. What the extra time buys is stated in the "
                   f"sets-and-witnesses line below; it is not free overhead, "
                   f"but IBP wins the cost column outright.")

    # elide vs star
    c2 = ck["C2_star_approx_ge_ibp_plain"]
    for b, n in c2["n_elide_beats_star_of"].items():
        k = c2["n_elide_beats_star"][b]
        if k:
            out.append(f"**IBP-elide beats `star-approx` on {k}/{n} {b} "
                       f"robustness queries.** Elision is the standard CROWN-IBP "
                       f"final-layer trick and it is given to the baseline "
                       f"deliberately.")
    for b, n in c2["n_elide_beats_hybrid_of"].items():
        k = c2["n_elide_beats_hybrid"][b]
        if k:
            out.append(f"**IBP-elide beats `star-hybrid` on {k}/{n} {b} "
                       f"queries.**")
    if not any(c2["n_elide_beats_star"].values()) and \
            not any(c2["n_elide_beats_hybrid"].values()):
        out.append("`ibp-elide` never beat either star mode on the benchmarks "
                   "that produced a pairing here. **That is not a general "
                   "statement** — see the depth-1 note in the MNIST section.")

    # MILP tightness wins
    for b, d in comp["win_any_cost"].items():
        mk = [m for m in METHODS if m.startswith("pwa-milp")]
        star = max(d.get("star-hybrid", 0), d.get("star-approx", 0))
        tot = comp["n_queries"][b]
        milp_best = {m: d.get(m, 0) for m in mk}
        if max(milp_best.values(), default=0) > 0:
            s = ", ".join(f"{m} {v}" for m, v in milp_best.items() if v)
            out.append(f"**PWA-MILP takes the tightest bound on {b} queries "
                       f"({s} of {tot}), against {star} for the best star "
                       f"mode** when time is ignored entirely. This is the "
                       f"'tighter' half of the paper's competitiveness claim "
                       f"being contradicted, and it is reported in the same "
                       f"table as ours.")
    # strictly-beats-hybrid count at each K
    for K in K_VALUES:
        m = f"pwa-milp-K{K}"
        n_beat = n_tot = 0
        for key, d in q.items():
            if m not in d or "star-hybrid" not in d:
                continue
            a, bnd = d[m], d["star-hybrid"]
            if d[m]["kind"] in ("query", "mnist"):
                va, vb = a.get("bound"), bnd.get("bound")
            else:
                va = (None if a.get("cert_hi") is None
                      or not np.isfinite(a["cert_hi"])
                      else -(a["cert_hi"] - a["cert_lo"]))
                vb = (None if bnd.get("cert_hi") is None
                      else -(bnd["cert_hi"] - bnd["cert_lo"]))
            if va is None or vb is None:
                continue
            n_tot += 1
            n_beat += int(va > vb + 1e-9)
        if n_beat:
            out.append(f"**`{m}` is strictly tighter than `star-hybrid` on "
                       f"{n_beat}/{n_tot} of all queries and boxes.**")
    return out


def mnist_depth1_note(rows, ck):
    """The depth-qualified sentence, written from the win/loss counts."""
    pair = {}
    for r in rows:
        if r["kind"] == "mnist" and r["bench"] in ("B4", "B4b"):
            pair.setdefault((r["idx"], r["eps"]), {})[r["method"]] = r
    n = w = 0
    diffs = []
    for d in pair.values():
        if "ibp-elide" in d and "star-approx" in d:
            n += 1
            gap = d["ibp-elide"]["bound"] - d["star-approx"]["bound"]
            diffs.append(gap)
            w += int(gap > 1e-12)
    if not n:
        return ("The depth-1 elide-vs-star comparison could not be formed: no "
                "(image, eps) pair carried both methods.")
    sm = [r["samp_margin"] for r in rows if r["kind"] == "mnist"
          and r["method"] == "ibp-elide" and r.get("samp_margin") is not None]
    b1 = ck["C2_star_approx_ge_ibp_plain"]["n_elide_beats_hybrid"].get("B1", 0)
    b1n = ck["C2_star_approx_ge_ibp_plain"]["n_elide_beats_hybrid_of"].get("B1", 0)
    q = [r for r in rows if r["kind"] == "query" and r["bench"] == "B1"]
    hyb = {(r["idx"], r["eps"]): r for r in q if r["method"] == "star-hybrid"}
    per_eps, ratios = {}, []
    for r in q:
        if r["method"] != "ibp-elide":
            continue
        h = hyb.get((r["idx"], r["eps"]))
        if h and r["bound"] is not None and h["bound"] is not None \
                and r["bound"] > 0 and h["bound"] > 0:
            ratios.append(h["bound"] / r["bound"])
            per_eps.setdefault(r["eps"], []).append(h["bound"] / r["bound"])
    pe = ", ".join(f"eps={e:g}: {np.median(v):.1f}x (n={len(v)})"
                   for e, v in sorted(per_eps.items()))
    mx = max(ratios) if ratios else float("nan")
    return (
        f"**IBP-elide beats `star-approx` on {w} / {n} MNIST (image, eps) "
        f"pairs**, by a mean of {np.mean(diffs):+.4f} (range "
        f"{np.min(diffs):+.4f} to {np.max(diffs):+.4f}); the accumulated "
        f"Lemma 8 sampling margin that bounds elide's own conservatism averages "
        f"{np.mean(sm) if sm else float('nan'):.2e}. **This is reported, not "
        f"explained away.** The reason is structural and computable, not a "
        f"defeat: on a **depth-1** KAN over a box the margin is "
        f"`sum_p (phi_l,p - phi_j,p)(x_p)`, a sum of *independent univariate* "
        f"terms, so its exact minimum is the sum of the exact per-term minima "
        f"and the problem is not really 784-dimensional. IBP-elide computes "
        f"exactly those minima on the **true difference edge** (its bound is "
        f"`TRUE_MIN - sum_p sampling margin`), while approx-star relaxes "
        f"`phi_l` and `phi_j` separately and lets the two relaxation errors add. "
        f"Elide wins exactly when the star's relaxation gap exceeds the "
        f"accumulated sampling margin, and both numbers are in the JSON per "
        f"row. What it does **not** generalise to is depth: elision applies to "
        f"the final layer only, the hidden interval still comes from plain IBP, "
        f"and the per-coordinate decomposition evaporates the moment two edges "
        f"share a hidden coordinate — on B1 (2 layers) `ibp-elide` beats "
        f"`star-hybrid` on {b1}/{b1n} queries, and `star-hybrid`'s margin is "
        f"{np.median(ratios) if ratios else float('nan'):.1f}x elide's at the "
        f"median over all radii, **{mx:.1f}x at the worst query**, with the "
        f"advantage growing with the radius exactly as the argument predicts "
        f"({pe}) -- at the smallest radius the box sits inside one knot cell "
        f"and there is little to relax, at the largest it spans several and "
        f"only the splitting star recovers the structure. The defensible "
        f"sentence for the paper is therefore the "
        f"depth-qualified one: *a depth-1 spline GAM is an easy verification "
        f"problem — the margin separates into 784 independent one-dimensional "
        f"minimisations and any method exploiting that is near-exact; the star "
        f"matches the specialised interval method to "
        f"{max(abs(d) for d in diffs):.3f} while additionally returning the "
        f"certified logit box for all ten classes from one propagation, the "
        f"counter-input set and confirmed witnesses. From two layers on, the "
        f"separation is gone and the star is several times tighter than either "
        f"interval variant.*")


def sets_and_witnesses(rows):
    q = [r for r in rows if r["kind"] == "query"]
    n_q = len(set((r["bench"], r["idx"], r["eps"]) for r in q))
    star_box = sum(1 for r in q if r["method"] == "star-hybrid"
                   and r.get("stars_out"))
    cex = {}
    for m in METHODS:
        rs = [r for r in q if r["method"] == m]
        if rs:
            cex[m] = sum(1 for r in rs if r.get("cex_confirmed"))
    n_out = 2                                   # B1 is [2, 6, 2]
    best_milp = max((v for m, v in cex.items() if m.startswith("pwa-milp")),
                    default=0)
    best_star = max((v for m, v in cex.items() if m.startswith("star-")),
                    default=0)
    bits = ", ".join(f"`{m}` {v}" for m, v in cex.items())
    verdict = (f"**the PWA-MILP produced MORE confirmed witnesses than either "
               f"star mode ({best_milp} vs {best_star} out of {n_q}), and that "
               f"is a competitor win, said here rather than elided.**"
               if best_milp > best_star else
               f"the best star mode produced {best_star} against the MILP's "
               f"{best_milp}; both produce genuine witnesses and the MILP is "
               f"not disadvantaged on this axis.")
    return (f"On all {n_q} B1 queries the star returned a **full certified "
            f"logit box for every class from ONE propagation** "
            f"({star_box} `star-hybrid` rows carry `stars_out >= 1`), against "
            f"`n_out - 1` = {n_out - 1} separate MILP solve per query for the "
            f"PWA baseline on B1 (and 2 per box on the enclosure benchmarks, "
            f"one per endpoint; at MNIST it is 9 per query). Confirmed "
            f"counterexamples, per method, out of {n_q} B1 queries: {bits}. "
            f"So {verdict} What the star has that neither interval method nor "
            f"the MILP has is the **counter-input set** itself -- the LP "
            f"minimiser maps straight back to input space through the star's "
            f"predicate -- and a certified box for all classes from the same "
            f"propagation.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.render_only:
        payload = C.read_rows(ID)
        make_figure(payload["rows"], payload["meta"]["comparisons"])
        C.write_md(ID, render(payload))
        print("[e10] re-rendered from cache")
        return

    state = dict(t0=time.perf_counter(), log=[])
    rows = []
    rows.append(dict(kind="meta", mnist_available=MNIST_OK, mnist_why=MNIST_WHY,
                     benchmarks_run=(["B1", "B2", "B3"] if not MNIST_OK else
                                     ["B1", "B2", "B3", "B4", "B4b", "B5"])))

    net1, idx1, pts1, eps1 = run_b1(rows, state, quick=args.quick)
    rem = _stage(state, "B1 (annulus, 3 methods)")
    nets = {("B1", None): net1}

    b2 = run_b2(rows, state, quick=args.quick)
    for case, (n_, _, _) in b2.items():
        nets[("B2", case)] = n_
    rem = _stage(state, "B2 (CS1 pendulum)")

    net3, mu3, sd3 = run_b3(rows, state, quick=args.quick)
    nets[("B3", "cs2-toy")] = net3
    rem = _stage(state, "B3 (CS2 enclosure)")

    # ---- MNIST arms, with the design's stage gates
    reduced, b5_cap = False, 300.0
    if MNIST_OK:
        if rem < 15.0:
            reduced = True
            print(f"[e10] GATE: {rem:.1f} min remaining before B4 -> "
                  f"eps in {{2,8}}/255, reduced=True", flush=True)
        rows.append(dict(kind="meta", bench="B4", gate_reduced=bool(reduced),
                         remaining_min_before_b4=round(rem, 2)))
        run_mnist(rows, state, reduced=reduced, quick=args.quick)
        rem = _stage(state, "B4 + B4b + B5 (MNIST)")
    else:
        print(f"[e10] MNIST arms NOT RUN: {MNIST_WHY}", flush=True)

    run_c6(rows, net1, state)
    run_c8(rows, state, nets)
    rem = _stage(state, "C6 / C8")

    rows.extend(aggregate(rows))
    comp = comparisons(rows)
    ck = run_checks(rows, state)
    wins = competitor_wins(rows, comp, ck)
    saw = sets_and_witnesses(rows)
    note = (mnist_depth1_note(rows, ck) if MNIST_OK else
            "MNIST arms not run; the depth-1 comparison is absent from this "
            "file rather than refuted by it.")

    import scipy
    wall = (time.perf_counter() - state["t0"]) / 60.0
    figs = make_figure(rows, comp)
    payload = C.write_rows(ID, rows, meta=dict(
        experiment=ID, claim="DESIGN2.md sec 3 (competitor study, cubic arm)",
        methods=METHODS, K_values=list(K_VALUES),
        milp_time_limit=MILP_TIME_LIMIT, max_stars=MAX_STARS, tighten=True,
        point_seed=20, wall_min=wall, budget_min=BUDGET_MIN,
        stage_log=state["log"], checks=ck, comparisons=comp,
        competitor_wins=wins, sets_and_witnesses=saw,
        mnist_depth1_note=note,
        mnist_available=MNIST_OK, mnist_why=MNIST_WHY,
        figures=[str(p) for p in figs], scipy=scipy.__version__))
    C.write_md(ID, render(payload))
    print(f"[e10] done in {wall:.1f} min -> results/{ID}.json + .md")
    for k, v in ck.items():
        print(f"  {k}: {v.get('pass_')}")


if __name__ == "__main__":
    main()
