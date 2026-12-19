"""E22 -- a-posteriori validation of the final certificates in rigorous
arithmetic (rebuttal experiment on numerical soundness).

Every member behind Table 2 (``tab:bench``) and the native alpha/beta-CROWN
table (``tab:native-crown``) is re-run on every query and box with at most 30
inputs, plus a stated sample at 784 inputs, **with instrumentation in new code**
(nothing in ``kanverify/`` or in E1-E19 is changed).  The float64 run supplies
only *hints* -- slopes, split decisions, alpha/beta parameters, LP duals --
and the certificate is re-established by :mod:`e22_rigor`:

* star-set exact / hybrid / approx: the reach algorithm is re-executed with
  rigorous offsets and ranges, star data carried with an error radius, every
  coordinate bound and margin LP re-derived from the HiGHS dual by the
  Neumaier--Shcherbina safe bound, and every region star the float run dropped
  as empty accepted only with a rigorous Farkas certificate;
* IBP / IBP+elide / CROWN (plain, elided): the same slopes, rigorous offsets,
  rigorous backward substitution and concretisation;
* alpha-CROWN: the optimised slopes of the float run, rigorous offsets,
  rigorous bound;
* beta-CROWN: an instrumented copy of ``beta_crown_member.bab`` (identical
  logic) records every subdomain bound; each closing event and each
  infeasibility closure is re-certified rigorously;
* exact MILP and PWA-MILP: not re-certified (HiGHS's branch-and-bound tree is
  not exposed); their verdicts are validated through an independent rigorous
  certificate of the same query (star-set exact for the MILP; the best of
  star-set hybrid / beta-CROWN / alpha-CROWN for PWA-MILP);
* counterexamples: re-executed on the exact network in interval arithmetic.

Usage::

    python experiments/e22_validate.py run [--workers 3] [--quick]
    python experiments/e22_validate.py big [--workers 3]
    python experiments/e22_validate.py render
"""

import argparse
import heapq
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402
import e22_rigor as R                                            # noqa: E402

ID = "e22_validate"
RES = C.RESULTS
ROWS_SMALL = RES / "e22_validate_rows.jsonl"
ROWS_BIG = RES / "e22_validate_rows_784.jsonl"
SMALL = [n for n in BV.INSTANCES
         if BV.group_of(n) not in ("mnist-d1", "fashion", "mnist-d2")]
BIG = [n for n in BV.INSTANCES if n not in SMALL]
BAB_TIME = 60.0
ALPHA_ITERS = 100
BIG_STRIDE = {"mnist-d1-cubic": 20, "mnist-d1-pwl": 20,
              "fashion-fckan-cubic": 20, "mnist-depth2-cubic": 10}
BIG_DEEP_BOUND_STRIDE = 25       # alpha/beta at depth 2 (136 s per query)

# Registered before the run (BRIEF: checks are registered first) ----------
CHECKS = [
    dict(id="V1", what="sup|silu'| < 1.1 and sup|silu''| < 0.501 proved on R "
         "by arb branch and bound (constants of the rigorous enclosures)",
         pass_if="both proved"),
    dict(id="V2", what="the rigorous forward pass encloses the float64 "
         "forward pass of every benchmark network (1,000 points per network "
         "for <= 30 inputs, 50 at 784 inputs, on and beyond the query boxes)",
         pass_if="0 points outside"),
    dict(id="V3", what="reproduction: the re-run float64 verdict of every "
         "member equals the recorded E15/E19 verdict on every query",
         pass_if="0 verdict differences"),
    dict(id="V4", what="every recorded ROBUST/PROVED verdict and every "
         "certified enclosure of the members re-certified here is validated "
         "by the rigorous bound", pass_if="0 validation failures"),
    dict(id="V5", what="no validated lower bound exceeds the rigorously "
         "evaluated attack/sample value (rigorous soundness sanity check)",
         pass_if="0 violations"),
    dict(id="V6", what="every pooled counterexample of Table 2 re-executes "
         "as a violation in interval arithmetic", pass_if="0 unconfirmed"),
    dict(id="V7", what="the float64 bound never exceeds the validated bound "
         "by more than 1e-9 (float optimism beyond rounding)",
         pass_if="0 cases"),
    dict(id="V8", what="every region star dropped as empty by the float run "
         "has a rigorous Farkas emptiness certificate (else it is kept and "
         "propagated)", pass_if="reported (no pass/fail on the verdict)"),
    dict(id="V9", what="MILP / PWA-MILP proofs: each has an independent "
         "validated certificate of the same query", pass_if="0 without"),
]


def _f(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


_CACHE = {}


def _load(name):
    if name not in _CACHE:
        net, spec, arrays = BV.load(name)
        RN = [R.RLayer(ly) for ly in net.layers]
        _CACHE[name] = (net, spec, arrays, RN)
    return _CACHE[name]


# ======================================================== counterexamples

def cex_robust(RN, x, label, lo, hi):
    """``True`` iff ``x`` (clipped into the box) violates the strict margin
    property in interval arithmetic."""
    x = np.clip(np.asarray(x, float), lo, hi)
    z = R.r_forward(RN, x)
    for j in range(len(z[0])):
        if j == label:
            continue
        if R.up(z[1][label] - z[0][j]) <= 0.0:
            return True
    return False


def margin_hi(RN, x, label, lo, hi):
    """Rigorous upper bound of ``min_j (y_label - y_j)`` at ``x``."""
    x = np.clip(np.asarray(x, float), lo, hi)
    z = R.r_forward(RN, x)
    return float(min(R.up(z[1][label] - z[0][j]) for j in range(len(z[0]))
                     if j != label))


# ================================================================ stars

def _regions_i(knots, lo, hi):
    """``kanverify.reach._regions`` with the region index ``i`` attached."""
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
        out.append((float(rlo), float(rhi), cell, i))
    return out


_PIECES = {}


def _pieces(layer):
    k = id(layer)
    if k not in _PIECES:
        _PIECES[k] = (layer, layer.pieces())
    return _PIECES[k][1]


def r_reach(net, RN, lo, hi, mode, max_stars, st, tighten=True):
    """Rigorous re-execution of ``kanverify.reach.reach`` (same decisions)."""
    from kanverify.reach import _TOL, _relax_edges
    info = dict(region_float_empty=0, region_proved_empty=0,
                region_unproved_empty=0, region_unreached=0, truncated=False,
                max_off_float_minus_valid=-np.inf, n_fold=0, n_lift=0)
    stars = [R.rbox_star(lo, hi, st)]
    for layer, rl in zip(net.layers, RN):
        knots, poly = _pieces(layer)
        out = []
        for star in stars:
            frontier = [(star, [])]
            if mode != "approx":
                for p in range(layer.n_in):
                    if len(frontier) >= max_stars:
                        if mode == "exact":
                            raise RuntimeError("exact: split cap reached")
                        info["truncated"] = True
                        break
                    nxt = []
                    for s, sel in frontier:
                        (blo, bhi), (flo, fhi) = s.bounds()
                        if s._empty:
                            continue
                        lo_r, hi_r = float(blo[p]), float(bhi[p])
                        lo_f = float(flo[p]) if np.isfinite(flo[p]) else lo_r
                        hi_f = float(fhi[p]) if np.isfinite(fhi[p]) else hi_r
                        regs = _regions_i(knots, lo_f, hi_f)
                        for rlo, rhi, cell, i in regs:
                            rows, rhs = [], []
                            add_up = (len(regs) > 1 and np.isfinite(rhi)
                                      and rhi < hi_f - _TOL)
                            add_lo = (len(regs) > 1 and np.isfinite(rlo)
                                      and rlo > lo_f + _TOL)
                            L, H = lo_r, hi_r
                            if add_up:
                                assert rhi == knots[i]
                                tiv = (rl.TL[i], rl.TH[i])
                                rw, rh = s.split_row(p, tiv, True)
                                rows.append(rw)
                                rhs.append(rh)
                                H = min(hi_r, float(rl.TH[i]))
                            else:
                                rhi = hi_f
                            if add_lo:
                                assert rlo == knots[i - 1]
                                tiv = (rl.TL[i - 1], rl.TH[i - 1])
                                rw, rh = s.split_row(p, tiv, False)
                                rows.append(rw)
                                rhs.append(rh)
                                L = max(lo_r, float(rl.TL[i - 1]))
                            else:
                                rlo = lo_f
                            if L > H:
                                # no true point of the star has x_p in this
                                # piece: no true point is assigned to it
                                info["region_unreached"] += 1
                                continue
                            if rows:
                                s2 = s.add_rows(np.vstack(rows),
                                                np.concatenate(rhs))
                                emp, femp = s2.is_empty()
                                info["region_float_empty"] += int(femp)
                                if emp:
                                    info["region_proved_empty"] += 1
                                    continue
                                if femp:
                                    info["region_unproved_empty"] += 1
                            else:
                                s2 = s
                            nxt.append((s2, sel + [(L, H, float(rlo),
                                                    float(rhi))]))
                    frontier = nxt
            for s, sel in frontier:
                if len(sel) < layer.n_in:
                    (blo, bhi), (flo, fhi) = s.bounds()
                    if s._empty:
                        continue
                Q, P = layer.n_out, layer.n_in
                A = np.zeros((Q, P))
                OL, OH = np.zeros((Q, P)), np.zeros((Q, P))
                EL, EH = np.zeros((Q, P)), np.zeros((Q, P))
                exact = True
                for p in range(P):
                    if p < len(sel):
                        L, H, rf, hf = sel[p]
                    else:
                        L, H = float(blo[p]), float(bhi[p])
                        rf = float(flo[p]) if np.isfinite(flo[p]) else L
                        hf = float(fhi[p]) if np.isfinite(fhi[p]) else H
                    sl, ol, oh, cl, ch = _relax_edges(layer, knots, poly, p,
                                                      rf, hf)
                    exact = exact and bool(np.array_equal(ol, oh))
                    (fl, fh), rr = R.edge_ranges(rl.batch(p), L, H,
                                                 S=sl[None, :], stats=st.er)
                    A[:, p] = sl
                    OL[:, p], OH[:, p] = rr[0][0], rr[1][0]
                    EL[:, p], EH[:, p] = fl, fh
                    info["max_off_float_minus_valid"] = max(
                        info["max_off_float_minus_valid"],
                        float(np.max(ol - rr[0][0])), float(np.max(rr[1][0] - oh)))
                if exact:
                    out.append(s.fold(A, (OL, OH)))
                    info["n_fold"] += 1
                else:
                    out.append(s.lift(A, (OL, OH), (EL, EH), tighten))
                    info["n_lift"] += 1
        stars = out
    info["stars_out"] = len(stars)
    return stars, info


def r_star_margin(stars, n_in, n_out, label):
    worst_r, worst_f, ax = np.inf, np.inf, None
    for s in stars:
        for j in range(n_out):
            if j == label:
                continue
            w = np.zeros(n_out)
            w[label], w[j] = 1.0, -1.0
            lb, fv, a = s.lin_lb(w)
            worst_r = min(worst_r, lb)
            fv = lb if fv is None else fv
            if fv < worst_f:
                worst_f, ax = fv, (None if a is None else a[:n_in])
    return worst_r, worst_f, ax


def r_star_functional(stars, n_in, fn):
    """Rigorous (lo, hi) of ``au.u + az.z + cc`` over the output stars."""
    _, au, az, cc = fn
    lo_r, hi_r, lo_f, hi_f = np.inf, -np.inf, np.inf, -np.inf
    for s in stars:
        wp = np.zeros(s.m)
        wp[:n_in] = au
        lb, fv, _ = s.lin_lb(az, wp, cc)
        ub, fv2, _ = s.lin_lb(-az, -wp, -cc)
        lo_r, hi_r = min(lo_r, lb), max(hi_r, -ub)
        lo_f = min(lo_f, lb if fv is None else fv)
        hi_f = max(hi_f, -ub if fv2 is None else -fv2)
    return (lo_r, hi_r), (lo_f, hi_f)


class St:
    """Per-query statistics holder (LP and enclosure counters)."""

    def __init__(self):
        self.lp = R.LPStats()
        self.er = {}

    # RStar uses .n_lp etc. directly on its ``st``
    def __getattr__(self, k):
        return getattr(self.lp, k)

    def __setattr__(self, k, v):
        if k in ("lp", "er"):
            object.__setattr__(self, k, v)
        else:
            setattr(self.lp, k, v)


# ===================================================== IBP / CROWN (rigorous)

def r_relax(rl, lo_r, hi_r, A=None, comb=None, er=None):
    """Rigorous ranges (and residual ranges at slopes ``A``) of a layer."""
    P = rl.P
    K = rl.Q if comb is None else np.atleast_2d(comb).shape[0]
    EL, EH = np.zeros((K, P)), np.zeros((K, P))
    OL = OH = None
    if A is not None:
        OL, OH = np.zeros((K, P)), np.zeros((K, P))
    for p in range(P):
        eb = rl.batch(p, comb=comb)
        S = None if A is None else A[:, p][None, :]
        (fl, fh), rr = R.edge_ranges(eb, lo_r[p], hi_r[p], S=S, stats=er)
        EL[:, p], EH[:, p] = fl, fh
        if A is not None:
            OL[:, p], OH[:, p] = rr[0][0], rr[1][0]
    return (EL, EH), (None if A is None else (OL, OH))


def r_ibp(RN, lo, hi, er=None):
    boxes = [(np.asarray(lo, float), np.asarray(hi, float))]
    for rl in RN:
        (EL, EH), _ = r_relax(rl, boxes[-1][0], boxes[-1][1], er=er)
        boxes.append(R.isum((EL, EH), axis=1))
    return boxes


def r_ibp_elide(RN, boxes, label):
    rl = RN[-1]
    js = [j for j in range(rl.Q) if j != label]
    comb = np.zeros((len(js), rl.Q))
    for k, j in enumerate(js):
        comb[k, label], comb[k, j] = 1.0, -1.0
    (EL, EH), _ = r_relax(rl, boxes[-2][0], boxes[-2][1], comb=comb)
    return float(np.min(R.isum((EL, EH), axis=1)[0]))


def r_backward(ents, w, lo, hi):
    """Rigorous enclosure ``[lower, upper]`` of ``w . z`` over the box from a
    parallel-relaxation stack (``ents``: dicts with A, OL, OH)."""
    Lam = R.ipt(w)
    const = (0.0, 0.0)
    for ent in reversed(ents):
        prod = R.imul((Lam[0][:, None], Lam[1][:, None]), (ent["OL"], ent["OH"]))
        const = R.iadd(const, R.isum(R.isum(prod, axis=1), axis=0))
        Lam = R.imv(ent["A"].T, Lam)
    conc = R.isum(R.imul(Lam, (np.asarray(lo, float), np.asarray(hi, float))))
    return float(R.dn(conc[0] + const[0])), float(R.up(conc[1] + const[1]))


def r_crown(net, RN, lo, hi):
    """Rigorous version of ``crown_member.crown_stack(intermediates='crown')``
    with the float run's slopes.  Returns ``(ents, rboxes, stack_f, boxes_f)``."""
    import crown_member as CM
    stk, boxes_f, _ = CM.crown_stack(net, lo, hi, intermediates="crown")
    rboxes = [(np.asarray(lo, float), np.asarray(hi, float))]
    ents = []
    for li, rl in enumerate(RN):
        A = stk[li]["A"]
        (EL, EH), (OL, OH) = r_relax(rl, rboxes[li][0], rboxes[li][1], A=A)
        ents.append(dict(A=A, OL=OL, OH=OH))
        if li + 1 >= len(RN):
            break
        ib = R.isum((EL, EH), axis=1)
        nlo, nhi = np.empty(rl.Q), np.empty(rl.Q)
        for q in range(rl.Q):
            w = np.zeros(rl.Q)
            w[q] = 1.0
            nlo[q], nhi[q] = r_backward(ents, w, lo, hi)
        rboxes.append((np.maximum(nlo, ib[0]), np.minimum(nhi, ib[1])))
    return ents, rboxes, stk, boxes_f


def r_crown_margin(net, RN, ents, rboxes, stk, boxes_f, lo, hi, label,
                   elide):
    import crown_member as CM
    n_out = net.widths[-1]
    js = [j for j in range(n_out) if j != label]
    best = np.inf
    if elide:
        ent = CM._diff_layer(net.layers[-1], boxes_f[-1][0], boxes_f[-1][1],
                             label, js)
        comb = np.zeros((len(js), n_out))
        for k, j in enumerate(js):
            comb[k, label], comb[k, j] = 1.0, -1.0
        _, (OL, OH) = r_relax(RN[-1], rboxes[-1][0], rboxes[-1][1],
                              A=ent["A"], comb=comb)
        e2 = ents[:-1] + [dict(A=ent["A"], OL=OL, OH=OH)]
        for k in range(len(js)):
            w = np.zeros(len(js))
            w[k] = 1.0
            best = min(best, r_backward(e2, w, lo, hi)[0])
    else:
        for j in js:
            w = np.zeros(n_out)
            w[label], w[j] = 1.0, -1.0
            best = min(best, r_backward(ents, w, lo, hi)[0])
    return float(best)


def r_interval_of(fn, lo_u, hi_u, zlo, zhi):
    """Rigorous non-relational interval of ``au.u + az.z + cc``."""
    _, au, az, cc = fn
    a = R.imv(np.asarray(au, float)[None, :], (np.asarray(lo_u, float),
                                               np.asarray(hi_u, float)))
    b = R.imv(np.asarray(az, float)[None, :], (np.asarray(zlo, float),
                                               np.asarray(zhi, float)))
    t = R.iadd((a[0][0], a[1][0]), (b[0][0], b[1][0]))
    return float(R.dn(t[0] + cc)), float(R.up(t[1] + cc))


# ======================================================== alpha (rigorous)

def r_alpha_certify(pr, prm, RN, hsplit=None):
    """Rigorous version of ``KANAlpha.certify`` at parameters ``prm``.

    Returns ``(lb (K,), infeasible_proved)``.  If the float object is
    infeasible (it then holds no slopes) and infeasibility cannot be proved,
    the bound is computed at zero slopes (any slopes are sound)."""
    K = pr.K
    lo, hi = pr.lo, pr.hi
    L = pr.L
    rlT = RN[-1]
    if L == 2:
        rl0 = RN[0]
        (EL, EH), _ = r_relax(rl0, lo, hi)
        ib = R.isum((EL, EH), axis=1)
        tlo, thi = ib[0].copy(), ib[1].copy()
        slo = shi = None
        if hsplit is not None:
            slo, shi = (np.asarray(v, float) for v in hsplit)
            tlo, thi = np.maximum(tlo, slo), np.minimum(thi, shi)
            if np.any(tlo > thi):
                return np.full(K, np.inf), True
    else:
        tlo, thi = lo.copy(), hi.copy()
    P1 = tlo.size
    if pr.infeasible:                    # float closed it; rigor did not
        aT = np.zeros((K, P1))
        prm = None
    else:
        aT = pr.chT + pr.scT * prm["T"]
    const = np.zeros(K)
    for p in range(P1):
        eb = rlT.batch(p, comb=pr.C)
        _, rr = R.edge_ranges(eb, tlo[p], thi[p], S=aT[:, p][None, :])
        const_p = rr[0][0]
        const = R.dn(const + const_p)    # sequential, rounded down
    const = (const, const)
    Lam = R.ipt(aT)
    Lamf = aT.copy()
    if L == 2 and hsplit is not None and pr.splits is not None and prm is not None:
        dnf, upf, _, _ = pr.splits
        bu = np.maximum(prm["bu"], 0.0) * upf
        bd = np.maximum(prm["bd"], 0.0) * dnf
        Lamf = Lamf + bu - bd
        Lam = R.isub(R.iadd(Lam, R.ipt(bu)), R.ipt(bd))
        tu = np.where(upf, thi, 0.0)
        tl = np.where(dnf, tlo, 0.0)
        c1 = R.isum(R.imul(R.ipt(bu), R.ipt(tu[None, :])), axis=1)
        c2 = R.isum(R.imul(R.ipt(bd), R.ipt(tl[None, :])), axis=1)
        const = R.iadd(R.isub(const, c1), c2)
    if L == 2:
        rl0 = RN[0]
        H, P = rl0.Q, rl0.P
        if prm is None:
            alo = np.zeros((K, H, P))
            ahi = np.zeros((K, H, P))
        else:
            alo = pr.ch0 + pr.sc0 * prm["lo"]
            ahi = pr.ch0 + pr.sc0 * prm["hi"]
        pos = (Lamf >= 0.0)[..., None]
        Asel = np.where(pos, alo, ahi)                     # (K, H, P)
        Lam0 = (np.zeros((K, P)), np.zeros((K, P)))
        cacc = (np.zeros(K), np.zeros(K))
        for p in range(P):
            eb = rl0.batch(p)
            _, rr = R.edge_ranges(eb, lo[p], hi[p], S=Asel[:, :, p])  # (K, H)
            t = R.imul(Lam, rr)                                         # (K, H)
            cacc = R.iadd(cacc, R.isum(t, axis=1))
            la = R.imul(Lam, R.ipt(Asel[:, :, p]))
            s = R.isum(la, axis=1)
            Lam0[0][:, p], Lam0[1][:, p] = s
        const = R.iadd(const, cacc)
        Lam = Lam0
    Lam = R.iadd(Lam, R.ipt(pr.A))
    conc = R.isum(R.imul(Lam, (lo[None, :], hi[None, :])), axis=1)
    lb = R.dn(R.dn(conc[0] + const[0]) + pr.d)
    return lb, False


# =============================================== 784-input approx star

def r_approx784(net, RN, lo, hi, label):
    """Rigorous margin of the one-layer sparse approx star (E9/E12a's member).

    With a box input and one lifted layer the margin LP separates per input
    coordinate ``p``: ``min_x (A_l - A_j) x + d_l - d_j`` subject to the offset
    rows and the tighten rows of the two edges.  For any ``theta, mu`` in
    ``[0, 1]``, ``d_l >= theta OL_l + (1-theta)(EL_l - A_l x)`` and
    ``d_j <= mu OH_j + (1-mu)(EH_j - A_j x)``, an affine lower bound in ``x``
    whose minimum over ``[lo_p, hi_p]`` is rigorous; the maximum over the
    vertex set {box corners, zero-slope points} equals the LP optimum
    (minimax for the bilinear dual).  Returns ``(lb_r, lb_float)``."""
    import mnist as MN
    layer = net.layers[0]
    rl = RN[0]
    A, ol, oh, el, eh = MN.relax_layer_sparse(layer, lo, hi,
                                              pieces=layer.pieces())
    (EL, EH), (OL, OH) = r_relax(rl, lo, hi, A=A)
    best_r, best_f = np.inf, np.inf
    for j in range(rl.Q):
        if j == label:
            continue
        al, aj = A[label], A[j]
        cands = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(al != 0, aj / al, -1.0)
            m1 = np.where(aj != 0, al / aj, -1.0)
        th_list = [np.full(rl.P, a) for a, _ in cands]
        mu_list = [np.full(rl.P, b) for _, b in cands]
        th_list.append(np.where((t1 >= 0) & (t1 <= 1), t1, 0.0))
        mu_list.append(np.where((t1 >= 0) & (t1 <= 1), 1.0, 0.0))
        th_list.append(np.where((m1 >= 0) & (m1 <= 1), 1.0, 0.0))
        mu_list.append(np.where((m1 >= 0) & (m1 <= 1), m1, 0.0))
        per_p = np.full(rl.P, -np.inf)
        per_pf = np.full(rl.P, -np.inf)
        for th, mu in zip(th_list, mu_list):
            # exact convex weights: b = fl(1 - th), th = 1 - b is exact
            # (Sterbenz), so th + b == 1 exactly; the same for mu
            bth = 1.0 - th
            th = 1.0 - bth
            bmu = 1.0 - mu
            mu = 1.0 - bmu
            # coefficient theta A_l - mu A_j, constant theta OL + (1-theta) EL
            # - mu OH - (1-mu) EH (all rigorous)
            coef = R.isub(R.imul(R.ipt(th), R.ipt(al)), R.imul(R.ipt(mu), R.ipt(aj)))
            c1 = R.iadd(R.imul(R.ipt(th), (OL[label], OL[label])),
                        R.imul(R.ipt(bth),
                               (EL[label], EL[label])))
            c2 = R.iadd(R.imul(R.ipt(mu), (OH[j], OH[j])),
                        R.imul(R.ipt(bmu), (EH[j], EH[j])))
            const = R.isub(c1, c2)
            v = R.iadd(R.imul(coef, (lo, hi)), const)[0]
            per_p = np.maximum(per_p, v)
            # float value of the same bound on the float data (diagnostic)
            cf = th * al - mu * aj
            vf = (np.minimum(cf * lo, cf * hi) + th * ol[label]
                  + (1 - th) * el[label] - mu * oh[j] - (1 - mu) * eh[j])
            per_pf = np.maximum(per_pf, vf)
        best_r = min(best_r, float(R.rsum(per_p)[0]))
        best_f = min(best_f, float(np.sum(per_pf)))
    return best_r, best_f


# ================================================= beta (instrumented copy)

def r_bab(net, RN, lo, hi, Cm, Am, dm, strict, check, time_limit=60.0,
          root_iters=100, child_iters=20, falsifiable=True, t_start=None):
    """``beta_crown_member.bab``, line for line, plus a rigorous re-certification
    of every subdomain bound.  Returns the float result dict with
    ``rig`` = dict(per_obj (K,), n_events, n_fail, fails)."""
    import alpha_crown_member as AC
    import beta_crown_member as BC
    t0 = time.perf_counter() if t_start is None else t_start
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    Cm = np.atleast_2d(np.asarray(Cm, float))
    Am = np.atleast_2d(np.asarray(Am, float))
    dm = np.asarray(dm, float).reshape(-1)
    strict = np.asarray(strict, bool).reshape(-1)
    K = Cm.shape[0]
    L = len(net.layers)
    P1 = net.widths[-2]
    knX = AC.layer_parts(net.layers[0])[0]
    knT = AC.layer_parts(net.layers[-1])[0]
    closed_min = np.full(K, np.inf)
    closed_min_r = np.full(K, np.inf)
    rig = dict(n_events=0, n_fail=0, fails=[], n_infeasible=0,
               n_infeasible_unproved=0, rig_secs=0.0)
    stats = dict(n_domains=0, n_in_splits=0, n_h_splits=0, max_depth=0)
    counter = [0]

    def bound(dom, iters):
        idx = np.where(dom["active"])[0]
        hs = None
        if L == 2 and (np.any(np.isfinite(dom["slo"]))
                       or np.any(np.isfinite(dom["shi"]))):
            hs = (dom["slo"], dom["shi"])
        pr = AC.KANAlpha(net, dom["lo"], dom["hi"], Cm[idx], Am[idx], dm[idx],
                         hsplit=hs)
        beta0 = None
        if pr.splits is not None:
            beta0 = (dom["bu"][idx], dom["bd"][idx])
        r = pr.run(iters=iters, beta0=beta0)
        stats["n_domains"] += 1
        tr = time.perf_counter()
        lbr, infp = r_alpha_certify(pr, r["prm"], RN, hsplit=hs)
        rig["rig_secs"] += time.perf_counter() - tr
        r["lb_r"] = lbr
        r["inf_r"] = infp
        return pr, idx, r

    def settle(dom, pr, idx, r):
        if r["infeasible"]:
            rig["n_infeasible"] += 1
            if not r["inf_r"]:
                rig["n_infeasible_unproved"] += 1
                okr = np.where(strict[idx], r["lb_r"] > 0.0, r["lb_r"] >= 0.0)
                rig["n_events"] += len(idx)
                for kk, k in enumerate(idx):
                    closed_min_r[k] = min(closed_min_r[k], r["lb_r"][kk])
                    if not okr[kk]:
                        rig["n_fail"] += 1
                        rig["fails"].append(dict(kind="infeasible-unproved",
                                                 obj=int(k),
                                                 lb_r=_f(r["lb_r"][kk])))
            return "closed", None
        lb = r["lb"]
        if falsifiable:
            for kk in range(len(idx)):
                x = np.clip(r["x"][kk], dom["lo"], dom["hi"])
                if check(x):
                    return "cex", x
        ok = np.where(strict[idx], lb > 0.0, lb >= 0.0)
        okr = np.where(strict[idx], r["lb_r"] > 0.0, r["lb_r"] >= 0.0)
        for kk, k in enumerate(idx):
            if ok[kk]:
                closed_min[k] = min(closed_min[k], lb[kk])
                closed_min_r[k] = min(closed_min_r[k], r["lb_r"][kk])
                rig["n_events"] += 1
                if not okr[kk]:
                    rig["n_fail"] += 1
                    rig["fails"].append(dict(kind="closed", obj=int(k),
                                             lb=_f(lb[kk]),
                                             lb_r=_f(r["lb_r"][kk])))
        dom["lb"] = np.full(K, np.inf)
        dom["lb"][idx] = lb
        dom["lb_r"] = np.full(K, np.inf)
        dom["lb_r"][idx] = r["lb_r"]
        act = dom["active"].copy()
        act[idx[ok]] = False
        if not act.any():
            return "closed", None
        if r["prm"] is not None and pr.splits is not None:
            dom["bu"] = dom["bu"].copy()
            dom["bd"] = dom["bd"].copy()
            dom["bu"][idx] = r["prm"]["bu"]
            dom["bd"][idx] = r["prm"]["bd"]
        open_k = np.where(~ok)[0]
        kk = int(open_k[np.argmin(lb[open_k])])
        gT, g0 = BC._gaps(pr, r["prm"], r["lam_top"])
        cands = []
        if L == 2:
            for h in range(P1):
                if pr.thi[h] - pr.tlo[h] > 1e-12:
                    cands.append((float(gT[kk, h]), "h", h))
            for p in range(lo.size):
                if dom["hi"][p] - dom["lo"][p] > 1e-12:
                    cands.append((float(g0[kk, :, p].sum()), "x", p))
        else:
            for p in range(lo.size):
                if dom["hi"][p] - dom["lo"][p] > 1e-12:
                    cands.append((float(gT[kk, p]), "x", p))
        best = max(cands, key=lambda c: c[0]) if cands else None
        if best is None or best[0] <= 1e-12:
            w = dom["hi"] - dom["lo"]
            p = int(np.argmax(w))
            dom["split"] = ("x", p, float(0.5 * (dom["lo"][p] + dom["hi"][p])))
        elif best[1] == "h":
            h = best[2]
            t, _ = BC._split_point(knT, float(pr.tlo[h]), float(pr.thi[h]))
            dom["split"] = ("h", h, t)
        else:
            p = best[2]
            t, _ = BC._split_point(knX if L == 2 else knT, float(dom["lo"][p]),
                                   float(dom["hi"][p]))
            dom["split"] = ("x", p, t)
        dom["active"] = act
        return "open", float(np.min(lb[~ok]))

    def push(heap, dom, key):
        counter[0] += 1
        heapq.heappush(heap, (key, counter[0], dom))

    def done(d):
        d["rig"] = rig
        return d

    root = dict(lo=lo.copy(), hi=hi.copy(), slo=np.full(P1, -np.inf),
                shi=np.full(P1, np.inf), active=np.ones(K, bool),
                bu=np.zeros((K, P1)), bd=np.zeros((K, P1)), depth=0)
    pr, idx, r = bound(root, root_iters)
    root_lb = r["lb"].copy()
    root_lb_r = r["lb_r"].copy()
    if falsifiable:
        starts = [0.5 * (lo + hi)] + [np.clip(x, lo, hi) for x in r["x"]]
        for x in BC.pgd(net, lo, hi, Cm, Am, dm, starts):
            if x is not None and check(np.clip(x, lo, hi)):
                return done(dict(verdict="FALSIFIED", cex=np.clip(x, lo, hi),
                                 witness_source="bab-pgd", bound=None,
                                 per_obj=None, bound_root=root_lb,
                                 bound_root_r=root_lb_r, timed_out=False,
                                 **stats))
    st, key = settle(root, pr, idx, r)
    if st == "cex":
        return done(dict(verdict="FALSIFIED", cex=key, witness_source="bab-corner",
                         bound=None, per_obj=None, bound_root=root_lb,
                         bound_root_r=root_lb_r, timed_out=False, **stats))
    heap = []
    if st == "open":
        push(heap, root, key)
    timed_out = False
    while heap:
        if time.perf_counter() - t0 - rig["rig_secs"] > time_limit:
            timed_out = True
            break
        _, _, dom = heapq.heappop(heap)
        kind, i, t = dom["split"]
        kids = []
        for side in (0, 1):
            c = dict(lo=dom["lo"].copy(), hi=dom["hi"].copy(),
                     slo=dom["slo"].copy(), shi=dom["shi"].copy(),
                     active=dom["active"].copy(), bu=dom["bu"].copy(),
                     bd=dom["bd"].copy(), depth=dom["depth"] + 1)
            if kind == "x":
                if side == 0:
                    c["hi"][i] = t
                else:
                    c["lo"][i] = t
            else:
                if side == 0:
                    c["shi"][i] = min(c["shi"][i], t)
                else:
                    c["slo"][i] = max(c["slo"][i], t)
            kids.append(c)
        stats["n_in_splits" if kind == "x" else "n_h_splits"] += 1
        for c in kids:
            stats["max_depth"] = max(stats["max_depth"], c["depth"])
            pr, idx, r = bound(c, child_iters)
            st, key = settle(c, pr, idx, r)
            if st == "cex":
                return done(dict(verdict="FALSIFIED", cex=key,
                                 witness_source="bab-corner", bound=None,
                                 per_obj=None, bound_root=root_lb,
                                 bound_root_r=root_lb_r, timed_out=False,
                                 **stats))
            if st == "open":
                push(heap, c, key)
    per_obj = closed_min.copy()
    per_obj_r = closed_min_r.copy()
    for key, _, dom in heap:
        per_obj = np.minimum(per_obj, dom["lb"])
        per_obj_r = np.minimum(per_obj_r, dom["lb_r"])
    verdict = "PROVED" if not heap else "UNKNOWN"
    rig["per_obj"] = per_obj_r
    return done(dict(verdict=verdict, cex=None, witness_source=None,
                     bound=float(np.min(per_obj)), per_obj=per_obj,
                     bound_root=root_lb, bound_root_r=root_lb_r,
                     timed_out=timed_out, **stats))


# ============================================================ per query

def _rec(name):
    """Recorded rows of E15 and E19 indexed by (qid, member)."""
    key = ("rec", name)
    if key in _CACHE:
        return _CACHE[key]
    out = {}
    for path in (RES / "e15_matrix.json", RES / "e19_native_crown.json"):
        for r in json.loads(path.read_text())["rows"]:
            if r.get("instance") == name and r.get("kind") in ("query", "box"):
                out[(r["qid"], r["member"])] = r
    _CACHE[key] = out
    return out


def _row(base, member, verdict_rec, bound_rec, verdict_f, bound_f, bound_r,
         proves_f, proves_r, secs, **extra):
    d = dict(base, member=member, verdict_rec=verdict_rec,
             bound_rec=_f(bound_rec), verdict_f=verdict_f, bound_f=_f(bound_f),
             bound_r=_f(bound_r), proves_f=bool(proves_f),
             proves_r=bool(proves_r), secs=_f(secs))
    d.update({k: _f(v) if not isinstance(v, (dict, list)) else v
              for k, v in extra.items()})
    return d


def _verdict_bound(bound, cex_ok):
    if bound is not None and bound > 0:
        return "ROBUST"
    return "FALSIFIED" if cex_ok else "UNKNOWN"


def robust_query(name, qi, members, big=False):
    import alpha_crown_member as AC
    import crown_member as CM                                   # noqa: F401
    net, spec, arrays, RN = _load(name)
    tname, arm = BV.task_arm(name)
    allq = BV.robust_queries(spec, arrays)
    q = allq[qi]
    x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
    rec = _rec(name)
    base = dict(kind="query", instance=name, group=BV.group_of(name), arm=arm,
                qid=q["qid"], eps=float(eps), label=int(label))
    out = []
    # ---- the shared attack (E15/E19's), re-executed rigorously
    if big:
        import mnist as MN
        am, ax = MN.attack_margin_hd(net, x0, eps, label, seed=707 + q["idx"])
    else:
        am, ax = C.attack_margin(net, x0, eps, label)
    att_hi = margin_hi(RN, ax, label, lo, hi)
    att_cex = bool(am < 0 and cex_robust(RN, ax, label, lo, hi))
    cands = []                                   # candidate counterexamples
    if am < 0:
        cands.append(("attack", ax))

    def own_cex(x):
        return x is not None and cex_robust(RN, x, label, lo, hi)

    def add(member, bf, br, secs, cand=None, recm=None, **extra):
        rr = rec.get((q["qid"], recm or member), {})
        cex = False
        if bf is None or not bf > 0:
            if cand is not None and own_cex(cand):
                cex = True
                cands.append((member, cand))
            elif att_cex:
                cex = True
        vf = _verdict_bound(bf, cex)
        out.append(_row(base, member, rr.get("verdict"), rr.get("bound"), vf,
                        bf, br, bf is not None and bf > 0,
                        br is not None and br > 0, secs,
                        attack_margin=am, attack_margin_hi=att_hi, **extra))

    # ---- stars
    # "star-approx784" is handled by r_approx784, not as a star mode
    # (until 2026-11-08 it also fell into this loop and ran an unused
    # splitting reach under mode "approx784": hours per query)
    for mode in [m[5:] for m in members
                 if m.startswith("star-") and m != "star-approx784"]:
        t0 = time.perf_counter()
        st = St()
        stars, info = r_reach(net, RN, lo, hi, mode,
                              BV.MAX_STARS.get(tname, 4096), st)
        mr, mf, axs = r_star_margin(stars, net.widths[0], net.widths[-1], label)
        ub = None if axs is None else margin_hi(RN, axs, label, lo, hi)
        add(f"star-{mode}", mf, mr, time.perf_counter() - t0, cand=axs,
            lp=st.lp.as_dict(), enc=dict(st.er), true_min_ub_r=ub, **info)
    if "star-approx784" in members:
        t0 = time.perf_counter()
        mr, mf = r_approx784(net, RN, lo, hi, label)
        add("star-approx", mf, mr, time.perf_counter() - t0)
    # ---- IBP, IBP+elide
    if "ibp-elide" in members:
        t0 = time.perf_counter()
        import e13_crown as E13
        olo, ohi, bxf = E13.ibp_boxes(net, lo, hi)
        mf = E13.ibp_elide_margin(net, bxf, label)
        bx = r_ibp(RN, lo, hi)
        mr = r_ibp_elide(RN, bx, label)
        add("ibp-elide", mf, mr, time.perf_counter() - t0)
    # ---- CROWN plain and elided (best = max)
    if "crown" in members:
        import crown_member as CM
        t0 = time.perf_counter()
        ents, rbx, stk, bxf = r_crown(net, RN, lo, hi)
        stack = (stk, bxf, 0)
        mpf = CM.margin(net, lo, hi, label, stack=stack)
        mef = CM.margin(net, lo, hi, label, elide=True, stack=stack)
        mpr = r_crown_margin(net, RN, ents, rbx, stk, bxf, lo, hi, label, False)
        mer = r_crown_margin(net, RN, ents, rbx, stk, bxf, lo, hi, label, True)
        secs = time.perf_counter() - t0
        add("crown", mpf["bound"], mpr, secs, cand=mpf["x"])
        add("crown-elide", mef["bound"], mer, secs, cand=mef["x"])
        bestf = max(mpf["bound"], mef["bound"])
        add("crown-best", bestf, max(mpr, mer), secs,
            cand=(mpf["x"] if mpf["bound"] >= bestf else mef["x"]))
    # ---- alpha-CROWN
    if "alpha-crown" in members:
        t0 = time.perf_counter()
        js, Cm = AC.margin_objectives(net.widths[-1], label)
        pr = AC.KANAlpha(net, lo, hi, Cm)
        r = pr.run(iters=ALPHA_ITERS)
        k = int(np.argmin(r["lb"]))
        lbr, _ = r_alpha_certify(pr, r["prm"], RN)
        add("alpha-crown", float(r["lb"][k]), float(np.min(lbr)),
            time.perf_counter() - t0, cand=r["x"][k])
    # ---- beta-CROWN (BaB), instrumented
    if "bab-beta-crown" in members:
        t0 = time.perf_counter()
        rr = rec.get((q["qid"], "bab-beta-crown"), {})

        def check(x):
            x = np.clip(np.asarray(x, float), lo, hi)
            return int(net.predict(x[None, :])[0]) != int(label)
        if check(ax):
            res = dict(verdict="FALSIFIED", cex=np.clip(ax, lo, hi),
                       rig=dict(n_events=0, n_fail=0, fails=[]), bound=None)
        else:
            js, Cm = AC.margin_objectives(net.widths[-1], label)
            Kk = len(js)
            res = r_bab(net, RN, lo, hi, Cm, np.zeros((Kk, lo.size)),
                        np.zeros(Kk), np.ones(Kk, bool), check,
                        time_limit=BAB_TIME, t_start=t0)
        secs = time.perf_counter() - t0
        rig = res["rig"]
        vf = {"PROVED": "ROBUST"}.get(res["verdict"], res["verdict"])
        cex_ok = None
        if vf == "FALSIFIED":
            cex_ok = own_cex(res["cex"])
            if cex_ok:
                cands.append(("bab-beta-crown", res["cex"]))
        bf = res.get("bound")
        br = (None if "per_obj" not in rig else float(np.min(rig["per_obj"])))
        proves_r = bool(vf == "ROBUST" and rig["n_fail"] == 0
                        and br is not None and br > 0)
        out.append(_row(base, "bab-beta-crown", rr.get("verdict"),
                        rr.get("bound"), vf, bf, br, vf == "ROBUST", proves_r,
                        secs, attack_margin=am, attack_margin_hi=att_hi,
                        cex_confirmed_r=cex_ok, n_domains=res.get("n_domains"),
                        timed_out=res.get("timed_out"),
                        rig_events=rig["n_events"], rig_fail=rig["n_fail"],
                        rig_fails=rig["fails"][:5],
                        bound_root_r=(None if res.get("bound_root_r") is None
                                      else float(np.min(res["bound_root_r"])))))
    # ---- pooled counterexample (validated)
    conf = [src for src, x in cands if own_cex(x)]
    out.append(dict(base, member="pooled-cex", verdict_f=None,
                    cex_sources_r=sorted(set(conf)),
                    pooled_cex_r=bool(conf), attack_margin=am,
                    attack_margin_hi=att_hi))
    return out


def box_query(name, bi, members):
    import alpha_crown_member as AC
    import e13_crown as E13
    import e15_matrix as E15
    import crown_member as CM
    net, spec, arrays, RN = _load(name)
    tname, arm = BV.task_arm(name)
    boxes = BV.box_queries(spec)
    b = boxes[bi]
    lo, hi = b["lo"], b["hi"]
    funs = E15._functional(spec, b)
    n_in, n_out = net.widths[0], net.widths[-1]
    rec = _rec(name)
    base = dict(kind="box", instance=name, group=BV.group_of(name), arm=arm,
                qid=b["qid"], prop=b["prop"], rule=b["rule"])
    U = E13.sample_box(net, lo, hi, 20000, 7)
    Z = net.forward(U)
    samp, samp_r = {}, {}
    for fn in funs:
        v = U @ fn[1] + Z @ fn[2] + fn[3]
        samp[fn[0]] = (float(v.min()), float(v.max()))
        # rigorous value at the two extreme samples
        out_ = []
        for i in (int(np.argmin(v)), int(np.argmax(v))):
            z = R.r_forward(RN, U[i])
            a = R.imv(np.asarray(fn[1], float)[None, :], R.ipt(U[i]))
            bz = R.imv(np.asarray(fn[2], float)[None, :], z)
            t = R.iadd((a[0][0], a[1][0]), (bz[0][0], bz[1][0]))
            out_.append((float(R.dn(t[0] + fn[3])), float(R.up(t[1] + fn[3]))))
        samp_r[fn[0]] = (out_[0], out_[1])   # (lo-sample enclosure, hi-sample)
    rule, thr, tgt = b["rule"], b["threshold"], b["target"]
    out = []

    def emit(member, cert_f, cert_r, secs, recm=None, **extra):
        rr = rec.get((b["qid"], recm or member), {})
        vf, _ = E15._box_verdict(rule, thr, tgt, cert_f, samp)
        vr, _ = E15._box_verdict(rule, thr, tgt, cert_r, samp)
        # soundness sanity: rigorous enclosure must contain the rigorous
        # sample values (lower end <= upper end of the min sample, ...)
        sound_r = all(cert_r[k][0] <= samp_r[k][0][1] and
                      cert_r[k][1] >= samp_r[k][1][0] for k in cert_r)
        sound_f = all(cert_f[k][0] <= samp_r[k][0][1] and
                      cert_f[k][1] >= samp_r[k][1][0] for k in cert_f)
        wr_f = float(np.mean([(cert_f[k][1] - cert_f[k][0]) /
                              max(samp[k][1] - samp[k][0], 1e-12) for k in cert_f]))
        wr_r = float(np.mean([(cert_r[k][1] - cert_r[k][0]) /
                              max(samp[k][1] - samp[k][0], 1e-12) for k in cert_r]))
        diff = max(max(cert_r[k][0] - cert_f[k][0], cert_f[k][1] - cert_r[k][1])
                   for k in cert_f)
        bf = E15._box_bound(rule, thr, tgt, cert_f)
        br = E15._box_bound(rule, thr, tgt, cert_r)
        enc = rule == "enclosure"
        out.append(_row(base, member, rr.get("verdict"), rr.get("bound"),
                        vf or "UNKNOWN", bf, br,
                        (vf == "PROVED") or (enc and sound_f),
                        (vr == "PROVED") or (enc and sound_r), secs,
                        cert_f={k: list(v) for k, v in cert_f.items()},
                        cert_r={k: list(v) for k, v in cert_r.items()},
                        samp={k: list(v) for k, v in samp.items()},
                        samp_r={k: [list(v[0]), list(v[1])]
                                for k, v in samp_r.items()},
                        width_ratio_f=wr_f, width_ratio_r=wr_r,
                        width_ratio_rec=rr.get("width_ratio"),
                        box_sound_rec=rr.get("box_sound"),
                        sound_r=sound_r, sound_f_rigorous_samples=sound_f,
                        enc_valid_minus_float=diff, **extra))

    # "star-approx784" is handled by r_approx784, not as a star mode
    # (until 2026-11-08 it also fell into this loop and ran an unused
    # splitting reach under mode "approx784": hours per query)
    for mode in [m[5:] for m in members
                 if m.startswith("star-") and m != "star-approx784"]:
        t0 = time.perf_counter()
        st = St()
        stars, info = r_reach(net, RN, lo, hi, mode,
                              BV.MAX_STARS.get(tname, 4096), st)
        cf, cr = {}, {}
        for fn in funs:
            (a, b_), (fa, fb) = r_star_functional(stars, n_in, fn)
            cr[fn[0]], cf[fn[0]] = (a, b_), (fa, fb)
        emit(f"star-{mode}", cf, cr, time.perf_counter() - t0,
             lp=st.lp.as_dict(), **info)
    if "ibp" in members:
        t0 = time.perf_counter()
        zlo, zhi, _ = E13.ibp_boxes(net, lo, hi)
        bx = r_ibp(RN, lo, hi)
        cf = {fn[0]: E15._interval_of(fn, lo, hi, zlo, zhi) for fn in funs}
        cr = {fn[0]: r_interval_of(fn, lo, hi, bx[-1][0], bx[-1][1])
              for fn in funs}
        emit("ibp", cf, cr, time.perf_counter() - t0)
    if "crown" in members:
        t0 = time.perf_counter()
        zlo, zhi = CM.output_box(net, lo, hi, intermediates="crown")
        ents, rbx, stk, bxf = r_crown(net, RN, lo, hi)
        rz = np.array([r_backward(ents, np.eye(n_out)[q], lo, hi)
                       for q in range(n_out)])
        cf = {fn[0]: E15._interval_of(fn, lo, hi, zlo, zhi) for fn in funs}
        cr = {fn[0]: r_interval_of(fn, lo, hi, rz[:, 0], rz[:, 1])
              for fn in funs}
        emit("crown", cf, cr, time.perf_counter() - t0)
    if "alpha-crown" in members or "bab-beta-crown" in members:
        import e19_native_crown as E19
        Cs, As, ds = E19.box_objectives(funs)
    if "alpha-crown" in members:
        t0 = time.perf_counter()
        pr = AC.KANAlpha(net, lo, hi, Cs, As, ds)
        r = pr.run(iters=ALPHA_ITERS)
        lbr, _ = r_alpha_certify(pr, r["prm"], RN)
        cf = {fn[0]: (float(r["lb"][2 * i]), float(-r["lb"][2 * i + 1]))
              for i, fn in enumerate(funs)}
        cr = {fn[0]: (float(lbr[2 * i]), float(-lbr[2 * i + 1]))
              for i, fn in enumerate(funs)}
        emit("alpha-crown", cf, cr, time.perf_counter() - t0)
    if "bab-beta-crown" in members:
        t0 = time.perf_counter()
        cf, cr, extra = bab_box_r(net, RN, lo, hi, funs, b, samp, Cs, As, ds,
                                  t0)
        emit("bab-beta-crown", cf, cr, time.perf_counter() - t0, **extra)
    return out


def bab_box_r(net, RN, lo, hi, funs, b, samp, Cs, As, ds, t0):
    """``beta_crown_member.bab_box`` with rigorous re-certification."""
    import alpha_crown_member as AC
    import beta_crown_member as BC
    names = [fn[0] for fn in funs]
    pr = AC.KANAlpha(net, lo, hi, Cs, As, ds)
    root = pr.run(iters=100)
    lbr, _ = r_alpha_certify(pr, root["prm"], RN)
    cert = {nm: [float(root["lb"][2 * i]), float(-root["lb"][2 * i + 1])]
            for i, nm in enumerate(names)}
    cert_r = {nm: [float(lbr[2 * i]), float(-lbr[2 * i + 1])]
              for i, nm in enumerate(names)}
    rule, thr, tgt = b["rule"], b["threshold"], b["target"]
    fmap = {fn[0]: fn for fn in funs}
    obj = []
    if rule == "sup_y_lt":
        obj = [("y", -1, thr, True)]
    elif rule == "inf_y_gt":
        obj = [("y", +1, thr, True)]
    elif rule == "abs_y_le":
        obj = [("y", -1, thr, False), ("y", +1, -thr, False)]
    elif rule == "euler_prey_pos":
        obj = [("S0", +1, thr, True)]
    elif rule == "euler_in_T":
        for i in range(len(tgt["lo"])):
            obj += [(f"S{i}", +1, tgt["lo"][i], False),
                    (f"S{i}", -1, tgt["hi"][i], False)]
    elif rule == "enclosure":
        span = samp["y"][1] - samp["y"][0]
        tol = 1e-3 * span
        obj = [("y", +1, samp["y"][0] - tol, False),
               ("y", -1, samp["y"][1] + tol, False)]
    Cm = np.array([s * fmap[nm][2] for nm, s, _, _ in obj])
    Am = np.array([s * fmap[nm][1] for nm, s, _, _ in obj])
    dm = np.array([s * (fmap[nm][3] - sh) for nm, s, sh, _ in obj])
    strict = np.array([st for _, _, _, st in obj])

    def check(x):
        v = BC._obj_value(net, np.clip(x, lo, hi), Cm, Am, dm)[0]
        return bool(np.any(np.where(strict, v <= 0.0, v < 0.0)))
    r = r_bab(net, RN, lo, hi, Cm, Am, dm, strict, check, time_limit=BAB_TIME,
              falsifiable=(rule != "enclosure"), t_start=t0)
    rig = r["rig"]
    if r["per_obj"] is not None:
        por = rig.get("per_obj")
        for k, ((nm, s, sh, _), v) in enumerate(zip(obj, r["per_obj"])):
            vr = None if por is None else por[k]
            if np.isfinite(v):
                if s > 0:
                    cert[nm][0] = max(cert[nm][0], float(v + sh))
                else:
                    cert[nm][1] = min(cert[nm][1], float(sh - v))
            if vr is not None and np.isfinite(vr):
                if s > 0:
                    cert_r[nm][0] = max(cert_r[nm][0], float(R.dn(vr + sh)))
                else:
                    cert_r[nm][1] = min(cert_r[nm][1], float(R.up(sh - vr)))
    cf = {k: tuple(v) for k, v in cert.items()}
    cr = {k: tuple(v) for k, v in cert_r.items()}
    if rig["n_fail"]:
        # a closing event that did not re-certify: the rigorous enclosure falls
        # back to the root alpha bound only (already in cert_r) -- mark it
        pass
    return cf, cr, dict(bab_verdict=r["verdict"], timed_out=r["timed_out"],
                        n_domains=r["n_domains"], rig_events=rig["n_events"],
                        rig_fail=rig["n_fail"], rig_fails=rig["fails"][:5])


# ================================================================ driver

MEMBERS_ROB = {"pwl": ["star-exact", "star-approx", "ibp-elide", "crown",
                       "alpha-crown", "bab-beta-crown"],
               "cubic": ["star-hybrid", "star-approx", "ibp-elide", "crown",
                         "alpha-crown", "bab-beta-crown"]}
MEMBERS_BOX = {"pwl": ["star-exact", "star-approx", "ibp", "crown",
                       "alpha-crown", "bab-beta-crown"],
               "cubic": ["star-hybrid", "star-approx", "ibp", "crown",
                         "alpha-crown", "bab-beta-crown"]}
MEMBERS_BIG = ["ibp-elide", "crown", "alpha-crown", "bab-beta-crown"]


def _task(t):
    t0 = time.perf_counter()
    rows = []
    try:
        if t["kind"] == "query":
            rows = robust_query(t["name"], t["i"], t["members"], t.get("big", False))
        else:
            rows = box_query(t["name"], t["i"], t["members"])
    except Exception as exc:                                  # report, never hide
        import traceback
        rows = [dict(kind="error", instance=t["name"], i=t["i"],
                     error=repr(exc), tb=traceback.format_exc()[-2000:])]
    return t, rows, time.perf_counter() - t0


def tasks_small(quick=False):
    out = []
    for name in SMALL:
        net, spec, arrays = BV.load(name)
        arm = BV.task_arm(name)[1]
        if arrays is not None and any(p["kind"] == "robust"
                                      for p in spec["properties"]):
            nq = len(BV.robust_queries(spec, arrays))
            idx = range(0, nq, 37) if quick else range(nq)
            out += [dict(kind="query", name=name, i=i,
                         members=MEMBERS_ROB[arm]) for i in idx]
        nb = len(BV.box_queries(spec))
        idx = range(0, nb, 17) if quick else range(nb)
        out += [dict(kind="box", name=name, i=i, members=MEMBERS_BOX[arm])
                for i in idx]
    return out


def tasks_big():
    out = []
    for name in BIG:
        net, spec, arrays = BV.load(name)
        nq = len(BV.robust_queries(spec, arrays))
        deep = len(net.layers) > 1
        for i in range(0, nq, BIG_STRIDE[name]):
            mem = list(MEMBERS_BIG)
            if not deep:
                mem = ["star-approx784"] + mem
            if deep and i % BIG_DEEP_BOUND_STRIDE != 0:
                mem = ["ibp-elide", "crown"]
            out.append(dict(kind="query", name=name, i=i, members=mem, big=True))
    return out


ROWS_BIG_REST = RES / "e22_validate_rows_784_rest.jsonl"
# Table 2 member of E20 -> (validator member to run, validator row to check)
E20_TO_VAL = {"star-approx": ("star-approx", "star-approx"),
              "ibp-elide": ("ibp-elide", "ibp-elide"),
              "crown": ("crown", "crown"),
              "crown-best": ("crown", "crown-best"),
              "alpha-crown": ("alpha-crown", "alpha-crown"),
              "bab-beta-crown": ("bab-beta-crown", "bab-beta-crown")}


def needed_784():
    """Every proof (ROBUST verdict) of a Table 2 member on the 784-input rows
    in the E20 run, as (instance, qid, validator member, row to check).  The
    anytime beta-CROWN's proof is BaB's if BaB also proves, else the CROWN
    bound it returns first."""
    rob = {}
    for ln in open(RES / "e20_budget_runs.jsonl"):
        r = json.loads(ln)
        if r["instance"] in BIG and r["kind"] == "robust" \
                and r["verdict"] == "ROBUST":
            rob.setdefault((r["instance"], r["qi"], r.get("qid")),
                           set()).add(r["member"])
    out = []
    for (name, qi, qid), ms in sorted(rob.items(),
                                      key=lambda kv: (kv[0][0], kv[0][1])):
        need = set()
        for m in ms:
            if m == "bab-beta-crown-anytime":
                m = "bab-beta-crown" if "bab-beta-crown" in ms else "crown-best"
            if m in E20_TO_VAL:
                need.add(E20_TO_VAL[m])
        out += [(name, qi, qid, run_m, row_m) for run_m, row_m in sorted(need)]
    return out


def tasks_bigrest():
    """The proofs of ``needed_784`` that the 784-input sample did not already
    validate, grouped per query; depth-2 tasks (star-set approx: minutes per
    query) first."""
    have = set()
    for ln in ROWS_BIG.read_text().splitlines():
        r = json.loads(ln)
        if r.get("kind") == "query":
            have.add((r["instance"], r["qid"], r["member"]))
    per = {}
    qs = {}
    for name, qi, qid, run_m, row_m in needed_784():
        if name not in qs:
            net, spec, arrays = BV.load(name)
            qs[name] = (len(net.layers) > 1, BV.robust_queries(spec, arrays))
        vq = qs[name][1][qi]["qid"]
        if qid is not None and qid != vq:
            raise RuntimeError(f"E20 qi {qi} of {name}: qid {qid} != {vq}")
        if (name, vq, row_m) not in have:
            per.setdefault((name, qi), set()).add(run_m)
    out = []
    for (name, qi), ms in per.items():
        deep = qs[name][0]
        mem = sorted(ms)
        if "star-approx" in mem and not deep:
            mem = ["star-approx784"] + [m for m in mem if m != "star-approx"]
        out.append(dict(kind="query", name=name, i=qi, members=mem,
                        big=True))
    out.sort(key=lambda t: (not t["name"].startswith("mnist-depth2"),
                            t["name"], t["i"]))
    return out


def summary_784():
    """Match every proof of ``needed_784`` to a validator row (sample or
    rest) and report whether the rigorous bound proves it."""
    rows = {}
    for path in (ROWS_BIG, ROWS_BIG_REST,
                 RES / "e22_validate_rows_784_rest_d2.jsonl",
                 RES / "e22_validate_rows_784_rest_d1.jsonl",
                 RES / "e22_validate_rows_784_rest_d2r.jsonl"):
        if not path.exists():
            continue
        for ln in path.read_text().splitlines():
            r = json.loads(ln)
            if r.get("kind") == "query":
                rows[(r["instance"], r["qid"], r["member"])] = r
            elif r.get("kind") == "error":
                rows[("error", r["instance"], r["i"])] = r
    qid_of = {}
    per = {}
    n_missing = 0
    fails = []
    min_r = {}
    for name, qi, qid, run_m, row_m in needed_784():
        if name not in qid_of:
            net, spec, arrays = BV.load(name)
            qid_of[name] = [q["qid"] for q in BV.robust_queries(spec, arrays)]
        vq = qid_of[name][qi]
        r = rows.get((name, vq, row_m))
        k = (name, row_m)
        per.setdefault(k, [0, 0, 0])
        per[k][0] += 1
        if r is None:
            per[k][2] += 1
            n_missing += 1
            continue
        if r["proves_r"]:
            per[k][1] += 1
            br = r["bound_r"]
            if isinstance(br, (int, float)):
                min_r[name] = min(min_r.get(name, np.inf), float(br))
        else:
            fails.append(dict(instance=name, qid=vq, member=row_m,
                              bound_f=r["bound_f"], bound_r=r["bound_r"]))
    out = dict(n_proofs=sum(v[0] for v in per.values()),
               n_validated=sum(v[1] for v in per.values()),
               n_missing=n_missing, fails=fails,
               per={f"{a}|{b}": v for (a, b), v in sorted(per.items())},
               min_validated_bound=min_r,
               n_errors=sum(1 for k in rows if k[0] == "error"))
    (RES / "e22_validate_784_full.json").write_text(
        json.dumps(out, indent=1, default=_f))
    return out


ROWS_T9 = RES / "e22_validate_rows_784_t9.jsonl"


def needed_t9():
    """The proofs of Table 9 (native alpha- and beta-CROWN under their own
    limits, E19) on depth-2 MNIST, which the common budget does not keep
    (E20 stops both at the budget there)."""
    out = []
    for r in json.loads((RES / "e19_native_crown.json").read_text())["rows"]:
        if (r.get("instance") == "mnist-depth2-cubic" and r.get("kind") == "query"
                and r.get("member") in ("alpha-crown", "bab-beta-crown")
                and r.get("verdict") == "ROBUST"):
            out.append((r["instance"], r["qid"], r["member"]))
    return sorted(out)


def tasks_t9():
    have = set()
    for path in (ROWS_BIG, ROWS_T9):
        if path.exists():
            for ln in path.read_text().splitlines():
                r = json.loads(ln)
                if r.get("kind") == "query":
                    have.add((r["instance"], r["qid"], r["member"]))
    net, spec, arrays = BV.load("mnist-depth2-cubic")
    ix = {q["qid"]: i for i, q in enumerate(BV.robust_queries(spec, arrays))}
    per = {}
    for name, qid, m in needed_t9():
        if (name, qid, m) not in have:
            per.setdefault(qid, []).append(m)
    return [dict(kind="query", name="mnist-depth2-cubic", i=ix[q],
                 members=sorted(ms), big=True) for q, ms in sorted(per.items())]


def summary_t9():
    rows = {}
    for path in (ROWS_BIG, ROWS_T9):
        if path.exists():
            for ln in path.read_text().splitlines():
                r = json.loads(ln)
                if r.get("kind") == "query":
                    rows[(r["instance"], r["qid"], r["member"])] = r
    need = needed_t9()
    ok = [k for k in need if k in rows and rows[k]["proves_r"]]
    miss = [k for k in need if k not in rows]
    bad = [k for k in need if k in rows and not rows[k]["proves_r"]]
    mins = [float(rows[k]["bound_r"]) for k in ok
            if isinstance(rows[k]["bound_r"], (int, float))]
    out = dict(n_proofs=len(need), n_validated=len(ok), n_missing=len(miss),
               n_not_validated=len(bad), not_validated=bad,
               min_validated_bound=(min(mins) if mins else None))
    (RES / "e22_validate_784_t9.json").write_text(
        json.dumps(out, indent=1, default=_f))
    return out


def run(tasks, path, workers):
    done = set()
    if path.exists():
        for ln in path.read_text().splitlines():
            r = json.loads(ln)
            done.add((r.get("_task_name"), r.get("_task_kind"), r.get("_task_i")))
    todo = [t for t in tasks if (t["name"], t["kind"], t["i"]) not in done]
    print(f"[e22] {len(todo)} tasks ({len(tasks) - len(todo)} cached), "
          f"{workers} workers", flush=True)
    t0 = time.perf_counter()
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex, open(path, "a") as fh:
        futs = [ex.submit(_task, t) for t in todo]
        for fu in as_completed(futs):
            t, rows, secs = fu.result()
            for r in rows:
                r.update(_task_name=t["name"], _task_kind=t["kind"],
                         _task_i=t["i"], _task_secs=secs)
                fh.write(json.dumps(r, default=_f) + "\n")
            fh.flush()
            n += 1
            if n % 50 == 0 or n == len(todo):
                el = time.perf_counter() - t0
                print(f"[e22] {n}/{len(todo)}  {el:.0f}s  "
                      f"eta {el / n * (len(todo) - n):.0f}s", flush=True)


def preflight():
    """V1, V2: run before the validation stage; written to the JSON."""
    out = dict(silu=R.prove_silu_bounds())
    v2 = []
    for name in BV.INSTANCES:
        net, spec, arrays, RN = _load(name)
        rng = np.random.default_rng(22)
        d = net.widths[0]
        n = 1000 if d <= 30 else 50
        if d >= 784:
            X = rng.uniform(-0.1, 1.1, size=(n, d))
        else:
            ly = net.layers[0]
            span = ly.grid_max - ly.grid_min
            X = rng.uniform(ly.grid_min - 0.5 * span, ly.grid_max + 0.5 * span,
                            size=(n, d))
        F = net.forward(X)
        bad, wmax = 0, 0.0
        for x, f in zip(X, F):
            lo_, hi_ = R.r_forward(RN, x)
            bad += int(np.any(f < lo_) or np.any(f > hi_))
            wmax = max(wmax, float(np.max(hi_ - lo_)))
        kn, poly = net.layers[0].pieces()
        pd = max(float(np.max(np.abs(ly.pieces()[1] - rl.PL)))
                 for ly, rl in zip(net.layers, RN))
        v2.append(dict(instance=name, n=n, outside=bad, max_width=wmax,
                       max_float_piece_minus_exact=pd))
    out["forward"] = v2
    return out


def revisit_e2():
    """app:checks item (i): E2 Part A (random edge, inside knot cell 6) with
    the float certifier's floor next to the validator's second-order floor.
    Same edge (``KANLayer(1, 6, -1.6, 1.6, 5, 3, use_base=False, seed=3)``),
    same dyadic sweep j = 0..7, same chord slopes (from ``parallel_relax``)."""
    from kanverify.kan import KANLayer
    from kanverify.relax import certified_range, parallel_relax
    import e2_splitting as E2
    ly = KANLayer(1, 6, grid_min=-1.6, grid_max=1.6, num_cells=5, degree=3,
                  use_base=False, seed=3)
    kn, _ = ly.pieces()
    g = 6
    mid = 0.5 * (kn[g] + kn[g + 1])
    W = 0.9 * float(kn[g + 1] - kn[g])
    a0, b0 = mid - W / 2, mid + W / 2
    phi, lip = E2.edge_view(ly, 0)
    rl = R.RLayer(ly)
    eb = rl.batch(0)
    rows = []
    for j in range(E2.JMAX):
        k, h = 2 ** j, (b0 - a0) / 2 ** j
        gf, gr, ff, fr = [], [], [], []
        for i in range(k):
            l, u = a0 + i * h, a0 + (i + 1) * h
            L = lip(l, u)
            sl, ol, oh, _, _ = parallel_relax(phi, L, l, u)
            fl = phi(np.array([l]))[:, 0]
            resid = (lambda x, fl=fl, sl=sl, l=l:
                     phi(x) - (fl[:, None] + sl[:, None] * (x - l)[None, :]))
            _, _, mres = certified_range(resid, L + np.abs(sl), l, u,
                                         return_margin=True)
            stt = {}
            _, rr = R.edge_ranges(eb, l, u, S=sl[None, :], stats=stt)
            gf.append(float(np.max(oh - ol)))
            gr.append(float(np.max(rr[1][0] - rr[0][0])))
            ff.append(float(2 * np.max(mres)))
            fr.append(2 * stt["last_margin"])
        rows.append(dict(j=j, h=h, gap_float=max(gf), gap_rigorous=max(gr),
                         floor_float=max(ff), floor_rigorous=max(fr),
                         floor_ratio_float=max(ff) / max(gf),
                         floor_ratio_rigorous=max(fr) / max(gr)))
    js = range(E2.FIT_LO, E2.FIT_HI + 1)
    hh = np.log([rows[j]["h"] for j in js])
    sf = float(np.polyfit(hh, np.log([rows[j]["gap_float"] for j in js]), 1)[0])
    sr = float(np.polyfit(hh, np.log([rows[j]["gap_rigorous"] for j in js]),
                          1)[0])
    return dict(rows=rows, gate=E2.MARGIN_GATE,
                max_floor_ratio_float=max(rows[j]["floor_ratio_float"] for j in js),
                max_floor_ratio_rigorous=max(rows[j]["floor_ratio_rigorous"]
                                             for j in js),
                slope_float=sf, slope_rigorous=sr,
                note="part C's end-to-end slope (1.46 over G >= 4) is a "
                     "training-convergence effect, not a numerical one, and "
                     "is not revisited")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "run", "big", "bigrest",
                                      "bigrest_d2", "bigrest_d1",
                                      "bigrest_d2r", "t9", "t9summary",
                                      "bigsummary", "render", "revisit"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.stage == "preflight":
        reg = dict(id=ID, registered_checks=CHECKS,
                   registered_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   python=sys.version.split()[0], numpy=np.__version__,
                   flint=R.FLINT_VERSION)
        import scipy
        reg["scipy"] = scipy.__version__
        reg["preflight"] = preflight()
        (RES / "e22_validate_preflight.json").write_text(
            json.dumps(reg, indent=1, default=_f))
        print(json.dumps(reg["preflight"]["silu"]))
        print(max(r["outside"] for r in reg["preflight"]["forward"]))
    elif a.stage == "run":
        run(tasks_small(a.quick), ROWS_SMALL if not a.quick else
            RES / "e22_validate_rows_quick.jsonl", a.workers)
    elif a.stage == "big":
        run(tasks_big(), ROWS_BIG, a.workers)
    elif a.stage == "bigrest":
        run(tasks_bigrest(), ROWS_BIG_REST, a.workers)
    elif a.stage == "bigrest_d2r":
        # a second depth-2 job from the other end of the task list, so that
        # two jobs share the slow depth-2 tasks (duplicates are harmless)
        ts = [t for t in tasks_bigrest()
              if t["name"].startswith("mnist-depth2")][::-1]
        run(ts, RES / "e22_validate_rows_784_rest_d2r.jsonl", a.workers)
    elif a.stage in ("bigrest_d2", "bigrest_d1"):
        # the depth-2 tasks (rigorous star-set approx: up to ~10 GB each) and
        # the one-layer tasks run as two jobs with their own worker counts
        d2 = a.stage == "bigrest_d2"
        ts = [t for t in tasks_bigrest()
              if t["name"].startswith("mnist-depth2") == d2]
        run(ts, RES / f"e22_validate_rows_784_rest_{a.stage[-2:]}.jsonl",
            a.workers)
    elif a.stage == "t9":
        run(tasks_t9(), ROWS_T9, a.workers)
    elif a.stage == "t9summary":
        print(json.dumps(summary_t9(), indent=1, default=_f))
    elif a.stage == "bigsummary":
        s = summary_784()
        print(json.dumps({k: v for k, v in s.items() if k != "fails"},
                         indent=1, default=_f))
        print(f"{len(s['fails'])} not validated")
    elif a.stage == "revisit":
        (RES / "e22_validate_revisit.json").write_text(
            json.dumps(revisit_e2(), indent=1, default=_f))
    else:
        import e22_render
        e22_render.render()


if __name__ == "__main__":
    main()
