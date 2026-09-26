#!/usr/bin/env python
"""E4 -- Zero-tail soundness: naive extrapolation certifies a false ROBUST.

Instantiates Proposition 1 (theory sec. 8.5).  A KAN edge is *identically zero*
outside ``[t_-k, t_G+k]``; ``kanverify`` represents those tails as explicit zero
pieces, so an input box that escapes the grid is handled soundly (Prop. 1(iii)).
A verifier that instead **extrapolates** the boundary cell's polynomial computes
bounds on a function the network does not realise (Prop. 1(i)).  This script
builds the deliberately-broken extrapolating propagator, runs both on the same
two hand-built instances, and shows the broken one certifying a property that a
concrete point of the box violates.

The broken propagator lives **here only**; ``kanverify/`` is never touched.  It is
a copy of the ``kanverify.reach`` / ``kanverify.spline`` path with **exactly one**
change: the two unbounded tails are replaced by the first / last bounded cell's
polynomial extended to +-inf.  Every diverging line is flagged ``THE BREAK`` or
``# kanverify: ...`` so the diff is auditable by eye.

The guard that makes the demonstration mean anything is the in-grid agreement
check: on a box that stays inside the grid the two propagators return bit-equal
certified intervals, so the divergence out of grid is the tail rule and nothing
else.

``--render-only`` re-renders ``results/e4_zero_tail.md`` and the figure from the
cached JSON and measures nothing (every number the figure needs is cached in
``meta["f2"]``; no reachability is re-run).

Budget: < 2 min (dominated by training the E1 pwl net for the trained-net check).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np                                             # noqa: E402

import common as C                                             # noqa: E402
from kanverify import (KAN, KANLayer, ReachStats, box_star, hull,   # noqa: E402
                     reach_layer, verify_from_stars)
from kanverify.relax import (SILU_LIP, parallel_relax,           # noqa: E402
                           poly_lipschitz, relax_cell, silu)
# `_lift_relaxed` is Theorem 2 verbatim and is *not* the thing being broken.
# Importing it rather than copying it makes it impossible for the broken
# propagator to differ from kanverify in anything except the tail rule -- which is
# precisely the claim the in-grid guard below has to be able to certify.
from kanverify.reach import _lift_relaxed                        # noqa: E402

ID = "e4_zero_tail"
_TOL = 1e-12


# =====================================================================
#  THE DELIBERATELY-BROKEN PROPAGATOR  (this file only; never kanverify/)
# =====================================================================

def _eval_extrap(poly, knots, x):
    """``kanverify.spline.eval_piecewise_poly`` **without the zero-tail mask**.

    kanverify clips the cell index to a real cell and then multiplies by
    ``inside``, so the value is 0 beyond the knot range.  Dropping the mask is
    exactly "extrapolate the boundary cell's polynomial".
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    t = np.asarray(knots, dtype=float)
    deg = poly.shape[-1] - 1
    g = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
    s = x - t[g]
    powers = np.vander(s, deg + 1, increasing=True)             # (n, deg+1)
    out = np.einsum("...nj,nj->...n", poly[..., g, :], powers)
    # kanverify: `return np.where(inside, out, 0.0)`              <-- THE BREAK
    return out


def _regions_extrap(knots, lo, hi):
    """``kanverify.reach._regions`` with the two tails folded into a real cell.

    Identical line for line except the ``cell`` assignment: kanverify reports
    ``None`` for ``(-inf, t_0)`` and ``(t_last, inf)`` -- the pieces on which the
    spline vanishes -- and here they report cell 0 / cell ``n_cells - 1``.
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
        # kanverify: `cell = i - 1 if 0 <= i - 1 < n_cells else None`  <-- THE BREAK
        cell = (i - 1 if 0 <= i - 1 < n_cells
                else (0 if i == 0 else n_cells - 1))
        out.append((float(rlo), float(rhi), cell))
    return out


def _relax_edges_extrap(layer, knots, poly, p, lo, hi):
    """``kanverify.reach._relax_edges`` over ``_regions_extrap``.

    Structurally identical; the only behavioural difference is inherited from
    ``_regions_extrap`` / ``_eval_extrap``.  kanverify's ``cell is None`` branches
    (return zeros / skip the tail in the Lipschitz max) are unreachable here
    because no region reports ``None`` any more -- kept as comments so the
    correspondence stays visible.
    """
    pc = poly[:, p]                                  # (n_out, n_cells, deg+1)
    wb = layer.w_base[:, p] if layer.use_base else None

    regs = _regions_extrap(knots, lo, hi)            # kanverify: _regions(...)
    if wb is None and len(regs) == 1:
        rlo, rhi, cell = regs[0]
        # kanverify: `if cell is None: return zeros(n_out) x 5`      <-- THE BREAK
        pcc = pc[:, cell, :]
        if pcc.shape[1] <= 2 or not pcc[:, 2:].any():
            slope = pcc[:, 1] if pcc.shape[1] > 1 else np.zeros(layer.n_out)
            intercept = pcc[:, 0] - slope * float(knots[cell])
            v1, v2 = slope * rlo + intercept, slope * rhi + intercept
            return (slope, intercept, intercept.copy(),
                    np.minimum(v1, v2), np.maximum(v1, v2))

    def phi(x):
        x = np.asarray(x, dtype=float)
        out = _eval_extrap(pc, knots, x)             # kanverify: eval_piecewise_poly
        if wb is not None:
            out = out + wb[:, None] * silu(x)[None, :]
        return out

    lip = np.zeros(layer.n_out)
    for rlo, rhi, cell in regs:
        # kanverify: `if cell is None: continue   # spline part is zero there`
        lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                             float(knots[cell])))
    if wb is not None:
        lip = lip + np.abs(wb) * SILU_LIP
    return parallel_relax(phi, lip, lo, hi)


def reach_layer_extrap(stars, layer, mode="hybrid", max_stars=4096,
                       tighten=True, stats=None):
    """``kanverify.reach.reach_layer`` with the extrapolating tail rule."""
    if mode not in ("hybrid", "exact", "approx"):
        raise ValueError(f"unknown mode {mode!r}")
    exact_ok = layer.degree == 1 and not layer.use_base
    if mode == "exact" and not exact_ok:
        raise ValueError("mode='exact' requires piecewise-affine edges")

    knots, poly = layer.pieces()
    stats = stats or ReachStats()
    out = []
    layer_exact = True

    for star in stars:
        # ---- phase 1: split the predicate on knot cells, one coordinate at a
        # time (the shared-branching loop: over n_in, never over n_out).
        frontier = [(star, [])]
        if mode != "approx":
            for p in range(layer.n_in):
                if len(frontier) >= max_stars:
                    if mode == "exact":
                        raise RuntimeError("mode='exact' needs the full split "
                                           f"frontier; max_stars={max_stars}")
                    stats.split_truncated = True
                    stats.truncated_coords += layer.n_in - p
                    break
                nxt = []
                for s, sel in frontier:
                    lo, hi = s.bounds(p)
                    regs = _regions_extrap(knots, lo, hi)   # kanverify: _regions
                    for rlo, rhi, cell in regs:
                        A, b = [], []
                        if len(regs) > 1 and np.isfinite(rhi) and rhi < hi - _TOL:
                            row = np.zeros(s.dim)
                            row[p] = 1.0
                            A.append(row)
                            b.append(rhi)
                        else:
                            rhi = hi
                        if len(regs) > 1 and np.isfinite(rlo) and rlo > lo + _TOL:
                            row = np.zeros(s.dim)
                            row[p] = -1.0
                            A.append(row)
                            b.append(-rlo)
                        else:
                            rlo = lo
                        if not A:
                            s2 = s
                        else:
                            s2 = s.add_constraints(np.array(A), np.array(b))
                            if s2.is_empty():
                                continue
                        nxt.append((s2, sel + [(float(rlo), float(rhi))]))
                frontier = nxt

        # ---- phase 2: relax and aggregate.
        for s, sel in frontier:
            ranges = list(sel)
            for p in range(len(sel), layer.n_in):
                ranges.append(tuple(float(v) for v in s.bounds(p)))

            A = np.zeros((layer.n_out, layer.n_in))
            off_lo = np.zeros((layer.n_out, layer.n_in))
            off_hi = np.zeros((layer.n_out, layer.n_in))
            e_lo = np.zeros((layer.n_out, layer.n_in))
            e_hi = np.zeros((layer.n_out, layer.n_in))
            for p, (rlo, rhi) in enumerate(ranges):
                sl, ol, oh, cl, ch = _relax_edges_extrap(layer, knots, poly, p,
                                                         rlo, rhi)
                A[:, p], off_lo[:, p], off_hi[:, p] = sl, ol, oh
                e_lo[:, p], e_hi[:, p] = cl, ch

            if np.array_equal(off_hi, off_lo):
                out.append(s.affine_map(A, off_lo.sum(axis=1)))
            else:
                layer_exact = False
                out.append(_lift_relaxed(s, A, off_lo, off_hi, e_lo, e_hi,
                                         tighten))

    stats.stars_out = len(out)
    stats.per_layer.append(len(out))
    stats.exact_layers.append(layer_exact)
    return out


def reach_extrap(net, star, mode="hybrid", max_stars=4096, tighten=True):
    """``kanverify.reach.reach`` with the extrapolating tail rule."""
    stats = ReachStats()
    stars = [star]
    for layer in net.layers:
        stars = reach_layer_extrap(stars, layer, mode=mode, max_stars=max_stars,
                                   tighten=tighten, stats=stats)
    stats.stars_out = len(stars)
    return stars, stats


# =====================================================================
#  instances
# =====================================================================

def _wrap(layer):
    """One-layer KAN around a hand-built KANLayer."""
    net = KAN.__new__(KAN)
    net.layers = [layer]
    return net


def instance1():
    """1-D minimal: knots [-0.5, 0, 0.5, 1.0, 1.5], coef [0.4, -0.2, -0.9]."""
    ly = KANLayer(1, 1, grid_min=0.0, grid_max=1.0, num_cells=2, degree=1,
                  use_base=False, seed=0)
    ly.coef[0, 0] = np.array([0.4, -0.2, -0.9])
    return _wrap(ly)


def instance2():
    """2-D headline: coordinate 1 in the right tail, coordinate 2 in grid."""
    ly = KANLayer(2, 1, grid_min=0.0, grid_max=1.0, num_cells=2, degree=1,
                  use_base=False, seed=0)
    ly.coef[0, 0] = np.array([0.4, -0.2, -0.9])
    ly.coef[0, 1] = np.array([7.0 / 60.0, -13.0 / 60.0, 0.0])
    return _wrap(ly)


# =====================================================================
#  measurement
# =====================================================================

def _hull1(stars):
    lo, hi = hull(stars, 1)
    return float(lo[0]), float(hi[0])


def _propagate(net, lo, hi, extrap, mode="exact", max_stars=20000):
    """One reachability pass; returns (stars, stats, input_star, secs)."""
    inp = box_star(lo, hi)
    with C.timed() as t:
        if extrap:
            stars, st = reach_extrap(net, inp, mode=mode, max_stars=max_stars)
        else:
            st = ReachStats()
            stars = [inp]
            for ly in net.layers:
                stars = reach_layer(stars, ly, mode=mode, max_stars=max_stars,
                                    stats=st)
            st.stars_out = len(stars)
    return stars, st, inp, t.secs


def _verdict(net, stars, inp, lo, hi, tau):
    """Property ``z >= tau`` on a 1-output net, from the certified stars.

    Returns the verdict plus, when the LP minimiser lands on a real input, the
    witness and the *true* network value there (confirmed by a forward pass).
    """
    clo, chi = _hull1(stars)
    best, best_alpha = np.inf, None
    for s in stars:
        val, _, alpha = s.minimise(np.array([1.0]))
        if val < best:
            best, best_alpha = val, alpha
    wit, wit_z = None, None
    if best_alpha is not None:
        cand = np.clip(inp.point(best_alpha[:inp.n_pred]), lo, hi)
        wit = cand.tolist()
        wit_z = float(net.forward(cand[None, :])[0, 0])
    if clo >= tau:
        verdict = "ROBUST"
    elif wit_z is not None and wit_z < tau:
        verdict = "VIOLATED"
    else:
        verdict = "UNKNOWN"
    return verdict, clo, chi, best, wit, wit_z


def _row(inst, prop, box_kind, net, lo, hi, tau, extrap, n_samp=20000, seed=0):
    stars, st, inp, secs = _propagate(net, lo, hi, extrap)
    verdict, clo, chi, lp_min, wit, wit_z = _verdict(net, stars, inp, lo, hi, tau)
    cva = C.certified_vs_attainable(net, lo, hi, [clo], [chi], n=n_samp, seed=seed)
    # The same draw *without* the corners C.certified_vs_attainable adds -- this
    # is the quantity the design document's reference numbers were measured with,
    # kept so the two can be compared directly.
    Zu = net.forward(lo + (hi - lo) * np.random.default_rng(seed)
                     .uniform(size=(n_samp, lo.shape[0])))
    return dict(
        kind="instance", instance=inst, propagator=prop, box_kind=box_kind,
        box=f"[{lo[0]:g}, {hi[0]:g}]" + ("" if len(lo) == 1 else
                                         f" x [{lo[1]:g}, {hi[1]:g}]"),
        box_lo=[float(v) for v in lo], box_hi=[float(v) for v in hi],
        tau=float(tau), cert_lo=clo, cert_hi=chi,
        samp_lo=float(cva["samp_lo"][0]), samp_hi=float(cva["samp_hi"][0]),
        samp_uniform_lo=float(Zu.min()), samp_uniform_hi=float(Zu.max()),
        sound=bool(cva["sound"]), width_ratio=float(cva["width_ratio"]),
        verdict=verdict, lp_min=float(lp_min),
        witness=wit, witness_z=wit_z,
        stars=int(st.stars_out), exact=bool(st.exact), secs=float(secs),
        split_truncated=bool(st.split_truncated))


def measure():
    rows = []

    # ---------------- instance 1 (1-D minimal), out-of-grid box -------------
    n1 = instance1()
    b1lo, b1hi = np.array([1.6]), np.array([2.1])
    tau1 = 0.1
    rows.append(_row("I1", "kanverify-exact", "out-of-grid", n1, b1lo, b1hi,
                     tau1, extrap=False))
    rows.append(_row("I1", "extrapolating", "out-of-grid", n1, b1lo, b1hi,
                     tau1, extrap=True))
    # in-grid control (additive evidence; the binding guard is instance 2)
    g1lo, g1hi = np.array([0.1]), np.array([0.4])
    rows.append(_row("I1", "kanverify-exact", "in-grid", n1, g1lo, g1hi,
                     tau1, extrap=False))
    rows.append(_row("I1", "extrapolating", "in-grid", n1, g1lo, g1hi,
                     tau1, extrap=True))

    # ---------------- instance 2 (2-D headline) -----------------------------
    n2 = instance2()
    b2lo, b2hi = np.array([1.7, 0.1]), np.array([2.2, 0.4])
    tau2 = 0.0
    rows.append(_row("I2", "kanverify-exact", "out-of-grid", n2, b2lo, b2hi,
                     tau2, extrap=False))
    rows.append(_row("I2", "extrapolating", "out-of-grid", n2, b2lo, b2hi,
                     tau2, extrap=True))
    g2lo, g2hi = np.array([0.1, 0.1]), np.array([0.4, 0.4])
    rows.append(_row("I2", "kanverify-exact", "in-grid", n2, g2lo, g2hi,
                     tau2, extrap=False))
    rows.append(_row("I2", "extrapolating", "in-grid", n2, g2lo, g2hi,
                     tau2, extrap=True))
    print(f"  instances done ({len(rows)} passes, "
          f"{sum(r['secs'] for r in rows):.3f}s)")

    def pick(inst, prop, bk):
        return next(r for r in rows if r["instance"] == inst
                    and r["propagator"] == prop and r["box_kind"] == bk)

    # ---------------- guards -------------------------------------------------
    def _slack(r):
        """How far the certified interval fails to contain the sampled one.

        <= 0 means certified ``contains`` sampled (sound); > 0 is the amount by
        which the certificate misses reachable behaviour."""
        return max(r["cert_lo"] - r["samp_lo"], r["samp_hi"] - r["cert_hi"])

    checks = []
    for inst in ("I1", "I2"):
        a, b = pick(inst, "kanverify-exact", "in-grid"), pick(inst, "extrapolating",
                                                            "in-grid")
        diff = max(abs(a["cert_lo"] - b["cert_lo"]), abs(a["cert_hi"] - b["cert_hi"]))
        checks.append(dict(kind="check", name=f"G-{inst} in-grid agreement",
                           detail=f"largest absolute disagreement between the two "
                                  f"propagators' certified endpoints on the "
                                  f"in-grid box {a['box']}; must be <= 1e-9",
                           value=float(diff), threshold=1e-9,
                           passed=bool(diff <= 1e-9),
                           binding=bool(inst == "I2")))
    for inst in ("I1", "I2"):
        r = pick(inst, "kanverify-exact", "out-of-grid")
        checks.append(dict(kind="check", name=f"S-{inst} kanverify sound",
                           detail="containment slack on the out-of-grid box "
                                  "(certified must enclose sampled, so this must "
                                  "be <= 0 up to the 1e-7 tolerance in "
                                  "C.certified_vs_attainable)",
                           value=float(_slack(r)), threshold=1e-7,
                           passed=bool(r["sound"]), binding=True))
    for inst in ("I1", "I2"):
        r = pick(inst, "extrapolating", "out-of-grid")
        checks.append(dict(kind="check", name=f"F-{inst} extrapolating UNSOUND",
                           detail="same containment slack for the extrapolating "
                                  "propagator; must be > 0, i.e. its certified "
                                  "interval does NOT contain the sampled one "
                                  "(this is the finding, not a failure)",
                           value=float(_slack(r)), threshold=0.0,
                           passed=bool(not r["sound"]), binding=True))
    for inst in ("I1", "I2"):
        k, e = pick(inst, "kanverify-exact", "out-of-grid"), pick(
            inst, "extrapolating", "out-of-grid")
        # The extrapolating propagator's own LP minimiser, evaluated on the real
        # network: the point its certificate is most exposed at.
        false_robust = bool(e["verdict"] == "ROBUST"
                            and e["witness_z"] is not None
                            and e["witness_z"] < e["tau"])
        checks.append(dict(kind="check", name=f"P-{inst} false ROBUST",
                           detail=f"extrapolating verdict is "
                                  f"{e['verdict']} with certified lower bound "
                                  f"{e['cert_lo']:+.5f} >= tau={e['tau']:g}, yet a "
                                  f"forward pass at its own LP minimiser gives "
                                  f"z={e['witness_z']:.5f} < tau; value is that z",
                           value=float(e["witness_z"]), threshold=float(e["tau"]),
                           passed=false_robust, binding=True))

    # ---------------- trained-net check (Prop. 1(iii)) ----------------------
    with C.timed() as tt:
        rec = C.load_case("e1-annulus")
        net, info = C.train_best(rec, "pwl", seeds=(0,))
    print(f"  trained E1 pwl net in {tt.secs:.1f}s "
          f"(train {info['train']:.4f}, test {info['test']:.4f})")

    x0, eps = np.array([1.5, 1.5]), 0.5
    lo_b, hi_b = x0 - eps, x0 + eps
    inp = box_star(lo_b, hi_b)
    with C.timed() as tr:
        st = ReachStats()
        stars = [inp]
        esc = []
        for li, ly in enumerate(net.layers):
            l_in, h_in = hull(stars, ly.n_in)
            kn = ly.knots
            esc.append(dict(
                layer=li,
                in_lo=[float(v) for v in l_in], in_hi=[float(v) for v in h_in],
                grid=[float(ly.grid_min), float(ly.grid_max)],
                support=[float(kn[0]), float(kn[-1])],
                n_out_of_grid=int(np.sum((l_in < ly.grid_min - 1e-12)
                                         | (h_in > ly.grid_max + 1e-12))),
                n_out_of_support=int(np.sum((l_in < kn[0] - 1e-12)
                                            | (h_in > kn[-1] + 1e-12)))))
            stars = reach_layer(stars, ly, mode="exact", max_stars=20000,
                                stats=st)
        st.stars_out = len(stars)
    label = int(net.predict(x0[None, :])[0])
    res = verify_from_stars(net, stars, st, inp, x0, eps, label)
    clo, chi = hull(stars, net.widths[-1])
    cva = C.certified_vs_attainable(net, lo_b, hi_b, clo, chi, n=20000, seed=0)
    cv = C.check_verdict(net, x0, eps, label, res)
    rows.append(dict(
        kind="trained", instance="E1-pwl", propagator="kanverify-exact",
        box=f"[{lo_b[0]:g}, {hi_b[0]:g}]^2", box_lo=lo_b.tolist(),
        box_hi=hi_b.tolist(), x0=x0.tolist(), eps=float(eps), label=label,
        status=res.status, margin=(None if res.margin is None
                                   else float(res.margin)),
        cert_lo=[float(v) for v in clo], cert_hi=[float(v) for v in chi],
        samp_lo=[float(v) for v in cva["samp_lo"]],
        samp_hi=[float(v) for v in cva["samp_hi"]],
        sound=bool(cva["sound"]), width_ratio=float(cva["width_ratio"]),
        attack_margin=float(cv["attack_margin"]),
        verdict_sound=bool(cv["sound"]), cex_confirmed=cv["cex_confirmed"],
        stars=int(st.stars_out), per_layer=list(st.per_layer),
        exact=bool(st.exact), split_truncated=bool(st.split_truncated),
        secs=float(tr.secs), train=float(info["train"]),
        test=float(info["test"]), seed=int(info["seed"]),
        layer_ranges=esc))
    checks.append(dict(kind="check", name="T trained-net sound",
                       detail="C.certified_vs_attainable on the E1 pwl net at "
                              "x0=[1.5,1.5], eps=0.5 (box escapes the grid); "
                              "value is the certified/sampled width ratio, "
                              "sound must be True",
                       value=float(cva["width_ratio"]), threshold=None,
                       passed=bool(cva["sound"]), binding=True))
    checks.append(dict(kind="check", name="T trained-net verdict sound",
                       detail="C.check_verdict: certified margin <= attack "
                              "margin, witness (if any) confirmed; value is the "
                              "attack margin",
                       value=float(cv["attack_margin"]), threshold=None,
                       passed=bool(cv["sound"]), binding=True))
    rows.extend(checks)

    # ---------------- figure geometry (cached, so --render-only measures 0) --
    ly1 = instance1().layers[0]
    kn, poly = ly1.pieces()
    pc = poly[0, 0]                                     # (n_cells, 2)
    cell = 2                                            # [0.5, 1.0]
    sl, ol, oh, rlo, rhi = relax_cell(pc[cell], float(kn[cell]), None,
                                      float(kn[cell]), float(kn[cell + 1]))
    f2 = dict(
        knots=[float(v) for v in kn],
        poly=[[float(v) for v in row] for row in pc],
        xlim=[-1.2, 2.6],
        relax=dict(cell=cell, l=float(kn[cell]), u=float(kn[cell + 1]),
                   slope=float(sl[0]), off_lo=float(ol[0]), off_hi=float(oh[0]),
                   gap=float(oh[0] - ol[0]), lo=float(rlo[0]), hi=float(rhi[0])),
        box=[float(b1lo[0]), float(b1hi[0])], tau=float(tau1),
        cert_kanverify=[pick("I1", "kanverify-exact", "out-of-grid")["cert_lo"],
                      pick("I1", "kanverify-exact", "out-of-grid")["cert_hi"]],
        cert_extrap=[pick("I1", "extrapolating", "out-of-grid")["cert_lo"],
                     pick("I1", "extrapolating", "out-of-grid")["cert_hi"]],
        samp=[pick("I1", "kanverify-exact", "out-of-grid")["samp_lo"],
              pick("I1", "kanverify-exact", "out-of-grid")["samp_hi"]])

    meta = dict(experiment=ID, claim="Proposition 1 (theory sec. 8.5)",
                mode="exact", max_stars=20000, n_samples=20000, sample_seed=0,
                e1_pwl=dict(seed=int(info["seed"]), train=float(info["train"]),
                            test=float(info["test"]),
                            all_test=[float(v) for v in info["all_test"]],
                            params=C.n_params(net)),
                f2=f2)
    return rows, meta


# =====================================================================
#  rendering
# =====================================================================

def figure(meta):
    plt = C.setup_mpl()
    f2 = meta["f2"]
    kn = np.array(f2["knots"], float)
    pc = np.array(f2["poly"], float)
    x0, x1 = f2["xlim"]
    n_cells = len(kn) - 1

    fig = plt.figure(figsize=(7.0, 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.27], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    ar = fig.add_subplot(gs[0, 1], sharey=ax)

    cell_col = [C.OKABE[1], C.OKABE[6], C.OKABE[3], C.OKABE[5]]
    tail_col = C.OKABE[0]
    ext_col = C.OKABE[2]
    rel_col = C.OKABE[4]
    tau = f2["tau"]
    bl, bh = f2["box"]
    rl = f2["relax"]

    ylo, yhi = -1.30, 2.20
    # ---- zero tails: shaded, and the function itself (identically 0)
    for a, b in ((x0, kn[0]), (kn[-1], x1)):
        ax.axvspan(a, b, color="0.90", zorder=0, lw=0)
    ax.plot([x0, kn[0]], [0.0, 0.0], color=tail_col, lw=2.6, zorder=4,
            solid_capstyle="butt")
    ax.plot([kn[-1], x1], [0.0, 0.0], color=tail_col, lw=2.6, zorder=4,
            solid_capstyle="butt",
            label=r"zero tails: $\varphi\equiv 0$ off the grid")

    # ---- query box [1.6, 2.1], entirely inside the right zero tail
    ax.axvspan(bl, bh, facecolor=C.OKABE[7], alpha=0.45, zorder=1, lw=0)
    ax.axvspan(bl, bh, facecolor="none", edgecolor=C.OKABE[5], lw=0.8,
               hatch="///", alpha=0.55, zorder=1)
    ax.annotate("query box [%.1f, %.1f]\n(entirely in the tail)" % (bl, bh),
                xy=(0.5 * (bl + bh), ylo + 0.08), ha="center", va="bottom",
                fontsize=7.2, color="0.20")

    # ---- the four bounded cells, one colour each
    for g in range(n_cells):
        xs = np.linspace(kn[g], kn[g + 1], 60)
        ax.plot(xs, pc[g, 0] + pc[g, 1] * (xs - kn[g]),
                color=cell_col[g % len(cell_col)], lw=2.6, zorder=5,
                label=f"cell {g}: $[{kn[g]:g},\\,{kn[g+1]:g}]$")

    # ---- knots as thin vertical lines
    for t in kn:
        ax.axvline(t, color="0.45", lw=0.7, ls=(0, (4, 3)), zorder=2)
    ax.annotate("knots $t_{-1}\\ldots t_{3}$", xy=(x0 + 0.06, yhi - 0.09),
                ha="left", va="top", fontsize=7.2, color="0.35")

    # ---- extrapolated continuation of the last cell (the unsound move)
    g = n_cells - 1
    xs = np.linspace(kn[-1], x1, 40)
    ax.plot(xs, pc[g, 0] + pc[g, 1] * (xs - kn[g]), color=ext_col, lw=2.2,
            ls=(0, (5, 2.5)), zorder=6,
            label="cell 3 extrapolated (the unsound move)")
    ax.annotate("extrapolating cell 3 past $t_3$:\nthe network is not this",
                xy=(2.42, pc[g, 0] + pc[g, 1] * (2.42 - kn[g])),
                xytext=(0.02, 2.02), fontsize=7.2, color=ext_col,
                ha="left", va="top",
                arrowprops=dict(arrowstyle="->", color=ext_col, lw=0.9,
                                shrinkA=3, shrinkB=2,
                                connectionstyle="arc3,rad=-0.18"))

    # ---- parallel relaxation on cell [0.5, 1.0]:  gap is exactly 0 here,
    # because a degree-1 edge is affine on every cell (Theorem 1).
    xs = np.linspace(rl["l"], rl["u"], 20)
    for off in (rl["off_hi"], rl["off_lo"]):
        ax.plot(xs, rl["slope"] * xs + off, color=rel_col, lw=7.0, alpha=0.40,
                zorder=3, solid_capstyle="butt")
    gap_s = "0 exactly" if rl["gap"] == 0.0 else f"{rl['gap']:.1e}"
    ax.annotate("parallel relaxation on cell 2:\n"
                r"$sx+o_{\rm lo}\leq\varphi\leq sx+o_{\rm hi}$"
                f",  gap = {gap_s}\n(degree-1 $\\Rightarrow$ affine per cell,"
                " so exact)",
                xy=(0.72, rl["slope"] * 0.72 + rl["off_lo"] - 0.04),
                xytext=(x0 + 0.06, -0.62), fontsize=7.2, color=rel_col,
                ha="left", va="top",
                arrowprops=dict(arrowstyle="->", color=rel_col, lw=0.9,
                                shrinkA=3, shrinkB=4))

    # ---- threshold
    for a in (ax, ar):
        a.axhline(tau, color=C.OKABE[0], lw=1.1, ls=(0, (1.6, 1.6)), zorder=7)
    ax.annotate(r"threshold $\tau=%.1f$" % tau, xy=(x0 + 0.06, tau + 0.05),
                fontsize=7.2, color=C.OKABE[0], ha="left", va="bottom")

    ax.set_xlim(x0, x1)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$\varphi(x)$")
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.tick_params(labelsize=7.5)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 3, 4, 0, 5]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(0.44, 0.045), ncol=3,
               fontsize=7.2, handlelength=1.8, columnspacing=1.4,
               handletextpad=0.6)

    # ---- right margin: the two certified intervals as bracketed bars
    slo, shi = f2["samp"]
    ar.plot([-0.55, 1.55], [slo, slo], color="0.45", lw=0.9,
            ls=(0, (1, 1.6)), zorder=3)
    bars = [(0.0, f2["cert_kanverify"], C.OKABE[1], "kanverify", "below"),
            (1.0, f2["cert_extrap"], ext_col, "extrapolating", "above")]
    for xb, (lo, hi), col, name, side in bars:
        ar.plot([xb, xb], [lo, hi], color=col, lw=3.2, solid_capstyle="butt",
                zorder=5)
        for y in (lo, hi):
            ar.plot([xb - 0.26, xb + 0.26], [y, y], color=col, lw=1.8, zorder=5)
        unsound = lo > shi or hi < slo
        txt = (f"{name}\n[{lo:.2f}, {hi:.2f}]"
               + ("\nUNSOUND" if unsound else "\n= attainable"))
        if side == "above":
            ar.annotate(txt, xy=(xb, hi + 0.09), ha="center", va="bottom",
                        fontsize=6.6, color=col, fontweight="bold")
        else:
            ar.annotate(txt, xy=(xb, lo - 0.13), ha="center", va="top",
                        fontsize=6.6, color=col)
    ar.set_xlim(-0.70, 1.70)
    ar.set_xticks([])
    ar.tick_params(left=False, labelleft=False, bottom=False)
    ar.set_title("certified $\\varphi$\non $[%.1f,\\,%.1f]$" % (bl, bh),
                 fontsize=7.2, pad=4)
    ar.grid(False)
    for sp in ("left", "bottom"):
        ar.spines[sp].set_visible(False)

    cap = (
        "F2  One KAN edge, end to end.  Degree-1 spline on grid [0,1] with "
        "G=2, so the extended knots are %s and the edge is identically zero "
        "outside them (grey).  The query box [%g, %g] lies entirely in the right "
        "zero tail.  kanverify propagates the explicit zero piece and certifies "
        "[%.2f, %.2f] (blue bar) -- containing the sampled range [%.2f, %.2f], "
        "so the property phi >= %.1f is correctly reported VIOLATED.  The "
        "extrapolating propagator continues the last cell's polynomial (dashed "
        "vermillion) and certifies [%.2f, %.2f] (vermillion bar): **the "
        "vermillion bar is the unsound one** -- it lies entirely above the "
        "threshold and does not even intersect the attainable range, so the "
        "broken verifier reports ROBUST for a property that every point of the "
        "box violates.  On cell 2 the parallel relaxation bounds coincide "
        "(gap = %s): a degree-1 edge is affine on each cell, which is why exact "
        "mode is exact (Thm. 1)."
    ) % ("[" + ", ".join(f"{v:g}" for v in kn) + "]", bl, bh,
         f2["cert_kanverify"][0], f2["cert_kanverify"][1], f2["samp"][0],
         f2["samp"][1], tau, f2["cert_extrap"][0], f2["cert_extrap"][1],
         gap_s)
    return fig, cap


def _wrap_text(s, width=96):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = w if not cur else cur + " " + w
    lines.append(cur)
    return "\n".join(lines)


def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    fig, cap = figure(meta)
    paths = C.save_fig(fig, "f2_edge_anatomy")

    ins = [r for r in rows if r["kind"] == "instance"]
    chk = [r for r in rows if r["kind"] == "check"]
    tr = next(r for r in rows if r["kind"] == "trained")

    def pick(inst, prop, bk):
        return next(r for r in ins if r["instance"] == inst
                    and r["propagator"] == prop and r["box_kind"] == bk)

    for r in ins:
        r["cert"] = f"[{r['cert_lo']:.5f}, {r['cert_hi']:.5f}]"
        r["samp"] = f"[{r['samp_lo']:.5f}, {r['samp_hi']:.5f}]"
        r["sound_s"] = "yes" if r["sound"] else "**NO**"
        r["wit"] = ("" if r["witness"] is None else
                    "(" + ", ".join(f"{v:.3f}" for v in r["witness"]) + ")")
        r["wz"] = r["witness_z"]

    cols = [("instance", "instance", ""), ("propagator", "propagator", ""),
            ("box", "box", ""), ("where", "box_kind", ""),
            ("certified", "cert", ""), ("sampled", "samp", ""),
            ("certified contains sampled?", "sound_s", ""), ("tau", "tau", "g"),
            ("verdict", "verdict", ""), ("LP argmin x", "wit", ""),
            ("true z there", "wz", ".5f"), ("stars", "stars", "d"),
            ("s", "secs", ".3f")]

    for c in chk:
        c["pass_s"] = "PASS" if c["passed"] else "**FAIL**"
        c["val_s"] = "" if c["value"] is None else f"{c['value']:.3e}"
    ccols = [("check", "name", ""), ("what it asserts", "detail", ""),
             ("value", "val_s", ""), ("result", "pass_s", "")]

    i1k = pick("I1", "kanverify-exact", "out-of-grid")
    i1e = pick("I1", "extrapolating", "out-of-grid")
    i2k = pick("I2", "kanverify-exact", "out-of-grid")
    i2e = pick("I2", "extrapolating", "out-of-grid")
    g2 = next(c for c in chk if c["name"].startswith("G-I2"))
    n_fail = sum(1 for c in chk if not c["passed"])
    tot = sum(r["secs"] for r in ins) + tr["secs"]

    lr = tr["layer_ranges"]
    esc_txt = "; ".join(
        f"layer {d['layer']}: input range "
        f"[{min(d['in_lo']):.3f}, {max(d['in_hi']):.3f}], grid "
        f"[{d['grid'][0]:g}, {d['grid'][1]:g}], support "
        f"[{d['support'][0]:g}, {d['support'][1]:g}], "
        f"{d['n_out_of_grid']}/{len(d['in_lo'])} coords out of grid, "
        f"{d['n_out_of_support']}/{len(d['in_lo'])} out of support"
        for d in lr)

    marg = "None" if tr["margin"] is None else f"{tr['margin']:.6f}"
    knots_s = "[" + ", ".join(f"{v:g}" for v in meta["f2"]["knots"]) + "]"
    wit_s = ", ".join(f"{v:.3f}" for v in i2k["witness"])
    ingrid2 = pick("I2", "kanverify-exact", "in-grid")["box"]

    txt = f"""# E4 -- Zero-tail soundness: naive extrapolation certifies a false ROBUST

**Claim** Proposition 1 (theory sec. 8.5) | **script**
`experiments/e4_zero_tail.py` | **id** `{ID}` | written {meta['written']} |
numpy {meta['numpy']}

A KAN edge is *identically zero* outside its extended knot range. `kanverify`
represents those tails as explicit zero pieces, so a box that escapes the grid is
handled soundly and completely (Prop. 1(iii)). A verifier that instead
**extrapolates** the boundary cell's polynomial bounds a function the network does
not realise (Prop. 1(i)). This experiment builds that broken propagator -- a copy of
the `kanverify.reach` / `kanverify.spline` path with **exactly one** change, the tail
rule -- and runs the two side by side on the same instances.

**Headline.** On the 2-D instance over the box {i2e['box']} the network truly attains
z in [{i2k['samp_lo']:.5f}, {i2k['samp_hi']:.5f}]. `kanverify` (mode `exact`,
{i2k['stars']} star) certifies [{i2k['cert_lo']:.5f}, {i2k['cert_hi']:.5f}] and
reports the property `z >= 0` **{i2k['verdict']}**, returning the witness
x = ({wit_s}) at which a forward pass gives z = {i2k['witness_z']:.5f}. The
extrapolating propagator certifies
[{i2e['cert_lo']:.5f}, {i2e['cert_hi']:.5f}] -- a **lower bound of
+{i2e['cert_lo']:.5f} on a region where the first coordinate's edge is identically
zero** -- and therefore reports **{i2e['verdict']}**. That is a false ROBUST: the
certified interval does not even intersect the attainable one.

## 1. The two instances

Both use `KANLayer(..., grid_min=0.0, grid_max=1.0, num_cells=2, degree=1,
use_base=False)`, whose extended knots are {knots_s}. A degree-1 spline equals
`coef[j]` at `t_j` (j = 0,1,2) and 0 at `t_-1` and `t_3`, so a **negative last
coefficient** makes the last bounded cell rise into the right tail: extrapolating it
yields *positive* values where the network is zero -- the optimistic direction
Prop. 1(i) needs.

- **I1 (1-D, minimal)** `coef[0,0] = [0.4, -0.2, -0.9]`; per cell
  `[-0.5,0]: 0.8x`, `[0,0.5]: 0.4-1.2x`, `[0.5,1]: -0.2-1.4(x-0.5)`,
  `[1,1.5]: -0.9+1.8(x-1)`. Box `[1.6, 2.1]` lies entirely in the right tail, where
  phi == 0 and the extrapolated edge is `1.8(x-1.5)`. Property `phi(x) >= 0.1`.
- **I2 (2-D, headline)** adds `coef[0,1] = [7/60, -13/60, 0]`. Box
  `[1.7, 2.2] x [0.1, 0.4]`: coordinate 1 in the right tail, coordinate 2 inside the
  grid where that edge is genuinely affine and decreasing (slope -2/3).
  Property `z >= 0`.

{C.md_table(ins, cols)}
`stars` is the star count out of the (single) layer; `s` is wall-clock seconds for
the reachability pass. `LP argmin x` is the input the propagator's own minimising LP
selects, and `true z there` is a **forward pass of the real network** at that input --
so on a `VIOLATED` row it is a confirmed counterexample, and on the two extrapolating
`ROBUST` rows it is the point that refutes the certificate. Sampled ranges use
{meta['n_samples']} uniform points **plus all box corners**, seed
{meta['sample_seed']} (`C.certified_vs_attainable`). The corners are why the sampled
endpoints land on the extrema exactly: dropping them, the same draw on the I2
out-of-grid box gives [{i2k['samp_uniform_lo']:.5f}, {i2k['samp_uniform_hi']:.5f}],
reproducing the design document's validated reference for this instance to all five
quoted digits.

## 2. Soundness checks

{C.md_table(chk, ccols)}
{n_fail} of {len(chk)} checks failed.

The **in-grid agreement guard** is what makes the demonstration mean anything: on the
in-grid box {ingrid2} the two propagators agree to {g2['value']:.3e} (threshold 1e-9)
on both certified endpoints. The divergence out of grid is therefore the tail rule and
nothing else -- not a different relaxation, not a different split, not a different LP.

## 3. Reading the table

On I1 the true function on the box is identically 0, so the sampled interval is
[{i1k['samp_lo']:.5f}, {i1k['samp_hi']:.5f}]. `kanverify` certifies exactly
[{i1k['cert_lo']:.5f}, {i1k['cert_hi']:.5f}] -- width
{i1k['cert_hi'] - i1k['cert_lo']:.5f}, i.e. the tail is not merely enclosed but
*represented*. Since {i1k['cert_lo']:.5f} < tau = {i1k['tau']:g}, every point of the
box witnesses the violation and the verdict is **{i1k['verdict']}**. The extrapolating
propagator instead evaluates the last cell's polynomial past `t_3 = 1.5`, giving
[{i1e['cert_lo']:.5f}, {i1e['cert_hi']:.5f}]; its lower bound
{i1e['cert_lo']:.5f} >= tau = {i1e['tau']:g}, so it answers **{i1e['verdict']}** --
for a property that is false at *every* point of the box.

This is not a tightness question. The extrapolating certified interval sits
{i1e['cert_lo'] - i1k['samp_hi']:.5f} above the attainable maximum on I1 and
{i2e['cert_lo'] - i2k['samp_hi']:.5f} above it on I2; a sound over-approximation may
be arbitrarily loose but can never be *disjoint* from the attainable set, which is
exactly what checks `F-I1` / `F-I2` record.

On I2 the LP minimiser is a genuine input because reachability was exact
(`exact = {i2k['exact']}`), so the witness comes back in input space with no
bookkeeping and is re-confirmed by a forward pass: z = {i2k['witness_z']:.5f} at
x2 = {i2k['witness'][1]:.3f} (any x1 in the box gives the same value, the first
edge being zero there). The extrapolating run reports no witness at all -- it
believes the property holds.

## 4. The broken propagator, precisely

`_eval_extrap` is `kanverify.spline.eval_piecewise_poly` with the final
`np.where(inside, out, 0.0)` deleted. `_regions_extrap` is
`kanverify.reach._regions` with the `(-inf, t_0)` piece reporting cell 0 and the
`(t_last, inf)` piece reporting cell `n_cells-1` instead of `None`.
`_relax_edges_extrap`, `reach_layer_extrap` and `reach_extrap` mirror their kanverify
originals line for line; every diverging line carries a `THE BREAK` comment naming
what kanverify does there, and kanverify's now-unreachable `cell is None` branches are
kept as comments so the correspondence stays visible. `_lift_relaxed` (Theorem 2) is
**imported** from `kanverify.reach` rather than copied, so the two paths cannot drift
apart anywhere except in the tail rule. Nothing in `kanverify/` was modified.

## 5. Trained-net check (Prop. 1(iii))

The E1 `pwl` net (`C.train_best(C.load_case("e1-annulus"), "pwl", seeds=(0,))`,
seed {tr['seed']}, train acc {tr['train']:.4f}, held-out acc {1 - tr['test']:.4f},
{meta['e1_pwl']['params']} parameters -- matching the design's reproducibility
reference) verified at x0 = [1.5, 1.5], eps = 0.5: a box that escapes the fitted grid
[-1.6, 1.6] on both coordinates.

- verdict **{tr['status']}**, certified margin {marg}, attack margin
  {tr['attack_margin']:.6f}
- certified output box
  [{tr['cert_lo'][0]:.5f}, {tr['cert_hi'][0]:.5f}] x [{tr['cert_lo'][1]:.5f}, {tr['cert_hi'][1]:.5f}]
- sampled output box
  [{tr['samp_lo'][0]:.5f}, {tr['samp_hi'][0]:.5f}] x [{tr['samp_lo'][1]:.5f}, {tr['samp_hi'][1]:.5f}]
- `C.certified_vs_attainable`: **sound = {tr['sound']}**, width ratio
  {tr['width_ratio']:.4f}
- {tr['stars']} output stars (per layer {tr['per_layer']}), exact = {tr['exact']},
  split_truncated = {tr['split_truncated']}, {tr['secs']:.2f} s
- `C.check_verdict` (certified margin <= attack margin, witness re-confirmed):
  sound = {tr['verdict_sound']}

Where the box sits relative to grid and support: {esc_txt}.

Read that honestly. At layer 0 all {lr[0]['n_out_of_grid']} input coordinates leave the
*fitted* grid but stay inside the spline *support*, so what they meet are the decaying
boundary cells, not the identically-zero unbounded tails. The unbounded tails are
reached one layer later: {lr[1]['n_out_of_support']} of {len(lr[1]['in_lo'])} hidden
coordinates run outside layer 1's support [{lr[1]['support'][0]:g},
{lr[1]['support'][1]:g}], so the zero pieces are genuinely exercised on a trained
network and not only on the hand-built instances. Prop. 1(iii) is that this needs no
special case: the box simply meets more pieces, some of them zero, and exact mode
stays exact ({tr['exact']}) and complete (the verdict comes with a confirmed
counterexample, `cex_confirmed = {tr['cex_confirmed']}`).

## 6. Figure

`results/figures/f2_edge_anatomy.pdf` / `.png`.

{_wrap_text(cap)}

## Cost

{tot:.2f} s of measurement in total ({sum(r['secs'] for r in ins):.3f} s for the eight
instance passes, {tr['secs']:.2f} s for the trained-net query; training the E1 pwl net
is the rest of the wall clock). Budget was < 2 min, and no reduction in point counts
was needed. `--render-only` re-renders this file and the figure from
`results/{ID}.json` and measures nothing: every number the figure needs is cached in
`meta["f2"]`.
"""
    C.write_md(ID, txt)
    return paths, n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-only", action="store_true")
    a = ap.parse_args()
    if a.render_only:
        payload = C.read_rows(ID)
        paths, n_fail = render(payload)
        print(f"re-rendered results/{ID}.md and {paths}")
        return
    with C.timed() as t:
        rows, meta = measure()
    payload = C.write_rows(ID, rows, meta)
    paths, n_fail = render(payload)
    print(f"\nwrote results/{ID}.json, results/{ID}.md, {paths}")
    print(f"total wall clock {t.secs:.1f}s; {n_fail} failed checks")
    for c in (r for r in rows if r["kind"] == "check"):
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
    if n_fail:
        raise SystemExit(f"{n_fail} soundness check(s) FAILED -- see the markdown")


if __name__ == "__main__":
    main()
