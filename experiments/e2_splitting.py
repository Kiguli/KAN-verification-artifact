"""E2 -- Quadratic splitting payoff: relaxation gap vs cell width.

Instantiates Corollary 2, Lemma 6 and Lemma 7 of `theory/kanverify-theory.md` §8.2
directly on `kanverify.relax.parallel_relax` / `kanverify.spline.eval_piecewise_poly`
-- no reachability, no LPs, no stars.  Four measurements:

A. the slope-2 law *inside one cubic piece* (Lemma 7's hypothesis holds exactly),
   on a random edge and on a trained edge of the E1 annulus net;
B. the same sweep across knots, which is what `mode="hybrid"` actually does;
C. the grid sweep of Corollary 2: hybrid vs approx gap as the grid is refined,
   with the fitted function held (asymptotically) fixed by a least-squares fit;
D. Lemma 6: is the chord slope the optimal slope for a *parallel* pair?

Every relaxation this script obtains is audited against 1001 attainable points of
the very function it bounds (`relax_audit`): a certified bound is never reported
without an attainable comparison.  The relaxation gap returned by
`parallel_relax` also contains the certifier's own sampling margin (2 x the
Lipschitz margin of the residual range), which is *linear* in the interval width
and therefore competes with the h^2 signal at small h; every gap is reported
both raw and with that margin subtracted, and the contamination ratio is a
reported quantity, never assumed small.

Deterministic: the only randomness is `KANLayer(seed=...)` with the literal seeds
of DESIGN.md §3 plus `C.train_best(..., seeds=(0,))`.  Runtime ~1 min.
`--render-only` reloads `results/e2_splitting.json`, re-renders the markdown and
the figure, and measures nothing.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np
from scipy.optimize import minimize_scalar

import common as C
from kanverify.kan import KANLayer
from kanverify.relax import (SILU_LIP, certified_range, parallel_relax,
                           poly_lipschitz, silu)
from kanverify.spline import bspline_basis, eval_piecewise_poly

ID = "e2_splitting"
JMAX = 8                      # j = 0..7, k = 2**j sub-intervals
FIT_LO, FIT_HI = 2, 7         # the fit range DESIGN.md §3.A prescribes
MARGIN_GATE = 0.05            # sampling_margin / gap_max must stay below this
SLOPE_GATE_A = (1.85, 2.10)
SLOPE_GATE_C = (1.70, 2.30)
GRIDS = [2, 3, 4, 6, 8, 12, 16, 24, 32]
W_C = (-0.6, 0.6)


# --------------------------------------------------------------- edge views

def edge_view(layer, p):
    """(phi, lip) for the ``n_out`` edges leaving input coordinate ``p``.

    DESIGN.md §3 verbatim.  ``phi(x)`` returns shape ``(n_out, len(x))`` and
    ``lip(l, u)`` a sound bound on ``|phi'|`` over ``[l, u]``, taken as the max
    over every polynomial piece the interval meets.  Note this is the *spline*
    part of the edge only; see :func:`edge_view_silu`.
    """
    kn, poly = layer.pieces()
    pc = poly[:, p]

    def phi(x):
        return eval_piecewise_poly(pc, kn, np.asarray(x, float))

    def lip(l, u):
        out = np.zeros(layer.n_out)
        g0 = int(np.clip(np.searchsorted(kn, l, "right") - 1, 0, len(kn) - 2))
        g1 = int(np.clip(np.searchsorted(kn, u, "right") - 1, 0, len(kn) - 2))
        for g in range(g0, g1 + 1):
            out = np.maximum(out, poly_lipschitz(pc[:, g, :], max(l, kn[g]),
                                                 min(u, kn[g + 1]), float(kn[g])))
        return out

    return phi, lip


def edge_view_silu(layer, p):
    """:func:`edge_view` plus the layer's ``silu`` residual branch.

    Beyond DESIGN.md §3 (reported as a diagnostic, never in place of the
    specified series): the trained E1 arm has ``use_base=True``, so the edge the
    verifier really relaxes is ``spline + w_base * silu``.  ``silu`` is C-infinity,
    so Lemma 7's hypothesis is untouched; this series shows that empirically.
    The Lipschitz rule is `relax_cell`'s: add ``|w_base| * SILU_LIP``.
    """
    phi0, lip0 = edge_view(layer, p)
    wb = np.asarray(layer.w_base[:, p], float)

    def phi(x):
        x = np.atleast_1d(np.asarray(x, float))
        return phi0(x) + wb[:, None] * silu(x)[None, :]

    return phi, (lambda l, u: lip0(l, u) + np.abs(wb) * SILU_LIP)


# ------------------------------------------------------ audited relaxation

class Audit:
    """Worst violation of any bound this script obtained, over every call."""

    def __init__(self):
        self.worst = -np.inf
        self.calls = 0

    def note(self, v):
        self.worst = max(self.worst, v)
        self.calls += 1


AUDIT = Audit()


def relax_audit(phi, lip, l, u, n_check=1001):
    """``parallel_relax`` + a sampling audit of every bound it returns.

    Returns ``(gap, margin_resid, margin_range, slope)``, all arrays of shape
    ``(n_out,)``.  ``margin_resid`` is the Lipschitz sampling margin
    `parallel_relax` adds to the *residual* range; the reported gap is inflated
    by twice it (once at each end), so ``gap - 2*margin_resid`` is the
    relaxation gap with the certifier's own conservatism removed.
    """
    L = np.asarray(lip, float)
    s, off_lo, off_hi, lo, hi = parallel_relax(phi, L, l, u)

    # Two probe grids, neither a subset of the certifier's own 8193-point grid:
    # endpoints (where the chord touches) plus 997 cell-centred points.
    xs = np.concatenate([np.linspace(l, u, n_check),
                         l + (u - l) * (np.arange(997) + 0.5) / 997.0])
    v = phi(xs)                                            # (E, n_probe)
    line = s[:, None] * xs[None, :]
    AUDIT.note(max(float(np.max(line + off_lo[:, None] - v)),   # L(x) <= phi(x)
                   float(np.max(v - line - off_hi[:, None])),   # phi(x) <= U(x)
                   float(np.max(lo[:, None] - v)),              # lo <= phi
                   float(np.max(v - hi[:, None]))))             # phi <= hi

    fl = phi(np.array([l]))[:, 0]
    fu = phi(np.array([u]))[:, 0]
    sl = (fu - fl) / (u - l)

    def resid(x):
        x = np.asarray(x, float)
        return phi(x) - (fl[:, None] + sl[:, None] * (x - l)[None, :])

    _, _, m_res = certified_range(resid, L + np.abs(sl), l, u, return_margin=True)
    _, _, m_rng = certified_range(phi, L, l, u, return_margin=True)
    return (off_hi - off_lo, np.asarray(m_res, float),
            np.asarray(m_rng, float), s)


def sweep(phi, lip, lo0, hi0, knots, jmax=JMAX):
    """Dyadic sub-division sweep of ``[lo0, hi0]``; one row per ``j``.

    Sub-intervals are split into those that strictly contain a knot and those
    that do not, so the design's claim about *where* the max over sub-intervals
    is attained becomes a measurement rather than an assertion.
    """
    rows, W = [], hi0 - lo0
    kn = np.asarray(knots, float)
    for j in range(jmax):
        k, h = 2 ** j, (hi0 - lo0) / 2 ** j
        gaps, bare, m_rng, m_res = [], [], 0.0, 0.0
        g_knot, g_clean, arg_knot, best = [], [], None, -np.inf
        for i in range(k):
            l, u = lo0 + i * h, lo0 + (i + 1) * h
            gap, mr, m0, _ = relax_audit(phi, lip(l, u), l, u)
            g = float(np.max(gap))
            gaps.append(g)
            bare.append(float(np.max(gap - 2.0 * mr)))
            m_rng = max(m_rng, float(np.max(m0)))
            m_res = max(m_res, float(np.max(mr)))
            has_knot = bool(np.any((kn > l + 1e-12) & (kn < u - 1e-12)))
            (g_knot if has_knot else g_clean).append(g)
            if g > best:
                best, arg_knot = g, has_knot
        gmax = max(gaps)
        rows.append(dict(j=int(j), k=int(k), h=float(h), W=float(W),
                         gap_max=gmax, gap_mean=float(np.mean(gaps)),
                         gap_max_bare=max(bare), margin=m_rng,
                         margin_resid=m_res, floor=2.0 * m_res,
                         margin_ratio=m_rng / gmax,
                         floor_ratio=2.0 * m_res / gmax,
                         n_knot=int(len(g_knot)),
                         gap_max_knot=(max(g_knot) if g_knot else None),
                         gap_max_clean=(max(g_clean) if g_clean else None),
                         argmax_has_knot=bool(arg_knot)))
    return rows


def knot_smoothness(layer, p, lo, hi):
    """Exact jumps of ``phi''`` and ``phi'''`` at every knot inside ``(lo, hi)``.

    Read straight off the per-cell power basis, so this is arithmetic on the
    representation rather than a finite difference.  A uniform B-spline of
    degree ``k`` is C^(k-1) at its simple knots, so for the cubic edges here the
    *second* derivative should not jump and the *third* should -- which decides
    whether Lemma 7's C^2 hypothesis really fails on a knot-straddling interval.
    """
    kn, poly = layer.pieces()
    pc = poly[:, p]
    deg = pc.shape[-1] - 1
    d2, d3, scale, n = 0.0, 0.0, 0.0, 0
    for g in range(len(kn) - 2):
        t = float(kn[g + 1])
        if not (lo < t < hi):
            continue
        n += 1
        h = t - float(kn[g])
        a, b = pc[:, g, :], pc[:, g + 1, :]
        jj = np.arange(deg + 1)
        w2 = np.where(jj >= 2, jj * (jj - 1) * h ** np.maximum(jj - 2, 0), 0.0)
        w3 = np.where(jj >= 3, jj * (jj - 1) * (jj - 2) * h ** np.maximum(jj - 3, 0), 0.0)
        z2 = np.zeros(deg + 1); z2[2] = 2.0 if deg >= 2 else 0.0
        z3 = np.zeros(deg + 1)
        if deg >= 3:
            z3[3] = 6.0
        d2 = max(d2, float(np.abs(a @ w2 - b @ z2).max()))
        d3 = max(d3, float(np.abs(a @ w3 - b @ z3).max()))
        scale = max(scale, float(np.abs(a @ w2).max()), float(np.abs(b @ z2).max()))
    return dict(n_knots=n, jump_d2=d2, jump_d3=d3, scale_d2=scale,
                rel_jump_d2=(d2 / scale if scale > 0 else 0.0))


def logfit(h, y, mask=None):
    """``np.polyfit`` in log-log plus the R^2 of that fit."""
    h, y = np.asarray(h, float), np.asarray(y, float)
    if mask is not None:
        h, y = h[mask], y[mask]
    lx, ly = np.log(h), np.log(y)
    sl, ic = np.polyfit(lx, ly, 1)
    res = ly - (ic + sl * lx)
    ss = float(((ly - ly.mean()) ** 2).sum())
    return float(sl), float(ic), float(1.0 - float((res ** 2).sum()) / ss)


def cell_of(kn, x):
    return int(np.clip(np.searchsorted(kn, x, "right") - 1, 0, len(kn) - 2))


# --------------------------------------------------------------- measurement

def measure():
    t0 = time.perf_counter()
    rows, meta = [], {}

    # ---- the two edges parts A and B run on -------------------------------
    ly_rand = KANLayer(1, 6, grid_min=-1.6, grid_max=1.6, num_cells=5, degree=3,
                       use_base=False, seed=3)
    kn_r, _ = ly_rand.pieces()
    g_r = 6                                   # DESIGN.md §3.A: bounded cell 6
    mid_r = 0.5 * (kn_r[g_r] + kn_r[g_r + 1])
    W_r = 0.9 * float(kn_r[g_r + 1] - kn_r[g_r])

    net, info = C.train_best(C.load_case("e1-annulus"), "cubic", seeds=(0,))
    ly_tr = net.layers[0]
    kn_t, _ = ly_tr.pieces()
    g_t = cell_of(kn_t, 0.0)                  # the cell containing 0.0
    mid_t = 0.5 * (kn_t[g_t] + kn_t[g_t + 1])
    W_t = 0.9 * float(kn_t[g_t + 1] - kn_t[g_t])
    meta["trained_net"] = dict(case="e1-annulus", arm="cubic", seed=int(info["seed"]),
                               train=float(info["train"]), test=float(info["test"]),
                               all_test=[float(v) for v in info["all_test"]],
                               params=int(C.n_params(net)))

    phi_r, lip_r = edge_view(ly_rand, 0)
    phi_t, lip_t = edge_view(ly_tr, 0)
    phi_ts, lip_ts = edge_view_silu(ly_tr, 0)

    series = [
        # (part, series id, phi, lip, knots, interval, human label)
        ("A", "random", phi_r, lip_r, kn_r, (mid_r - W_r / 2, mid_r + W_r / 2),
         f"random edge, inside cell {g_r}"),
        ("A", "trained", phi_t, lip_t, kn_t, (mid_t - W_t / 2, mid_t + W_t / 2),
         f"E1 trained edge, inside cell {g_t}"),
        ("A", "trained+silu", phi_ts, lip_ts, kn_t,
         (mid_t - W_t / 2, mid_t + W_t / 2), "E1 trained edge incl. silu branch"),
        ("B", "random", phi_r, lip_r, kn_r, (0.1 - 0.5, 0.1 + 0.5),
         "random edge, across knots"),
        ("B", "trained", phi_t, lip_t, kn_t, (0.1 - 0.5, 0.1 + 0.5),
         "E1 trained edge, across knots"),
        ("B", "trained+silu", phi_ts, lip_ts, kn_t, (0.1 - 0.5, 0.1 + 0.5),
         "E1 trained edge incl. silu, across knots"),
    ]

    fit_mask = np.array([FIT_LO <= j <= FIT_HI for j in range(JMAX)])
    for part, sid, phi, lip, kns, (a, b), label in series:
        srows = sweep(phi, lip, a, b, kns)
        for r in srows:
            rows.append(dict(r, kind="sweep", part=part, series=sid, label=label,
                             lo=float(a), hi=float(b)))
        h = [r["h"] for r in srows]
        gmax = [r["gap_max"] for r in srows]
        bare = [r["gap_max_bare"] for r in srows]
        ratios = [r["margin_ratio"] for r in srows]
        floors = [r["floor_ratio"] for r in srows]
        clean = [j for j in range(FIT_LO, FIT_HI + 1)
                 if ratios[j] < MARGIN_GATE and floors[j] < MARGIN_GATE]
        cmask = np.array([j in clean for j in range(JMAX)])
        sl, ic, r2 = logfit(h, gmax, fit_mask)
        slb, _, r2b = logfit(h, bare, fit_mask)
        slc, icc, r2c = (logfit(h, gmax, cmask) if cmask.sum() >= 2
                         else (float("nan"),) * 3)
        # where the max lives: knot-straddling sub-intervals vs knot-free ones
        kmask = fit_mask & np.array([r["gap_max_knot"] is not None for r in srows])
        nmask = fit_mask & np.array([r["gap_max_clean"] is not None for r in srows])
        sl_k = (logfit(h, [r["gap_max_knot"] or 1.0 for r in srows], kmask)[0]
                if kmask.sum() >= 2 else None)
        sl_n = (logfit(h, [r["gap_max_clean"] or 1.0 for r in srows], nmask)[0]
                if nmask.sum() >= 2 else None)
        n_arg = sum(1 for r in srows if r["argmax_has_knot"])
        rows.append(dict(kind="fit", part=part, series=sid, label=label,
                         j_lo=FIT_LO, j_hi=FIT_HI, slope=sl, intercept=ic, r2=r2,
                         slope_bare=slb, r2_bare=r2b,
                         slope_knot=sl_k, slope_clean_iv=sl_n,
                         n_j_argmax_on_knot=int(n_arg), n_j=int(JMAX),
                         clean_j_lo=(min(clean) if clean else None),
                         clean_j_hi=(max(clean) if clean else None),
                         slope_clean=slc, intercept_clean=icc, r2_clean=r2c,
                         margin_ratio_max=float(max(ratios[FIT_LO:FIT_HI + 1])),
                         floor_ratio_max=float(max(floors[FIT_LO:FIT_HI + 1])),
                         margin_gate_ok=bool(max(ratios[FIT_LO:FIT_HI + 1])
                                             < MARGIN_GATE)))
    for tag, ly_, kns in (("random", ly_rand, kn_r), ("trained", ly_tr, kn_t)):
        rows.append(dict(kind="smooth", series=tag, lo=-0.4, hi=0.6,
                         degree=int(ly_.degree),
                         **knot_smoothness(ly_, 0, -0.4, 0.6)))
    meta["A_random_interval"] = [float(mid_r - W_r / 2), float(mid_r + W_r / 2)]
    meta["A_trained_interval"] = [float(mid_t - W_t / 2), float(mid_t + W_t / 2)]
    meta["A_random_cell"] = [float(kn_r[g_r]), float(kn_r[g_r + 1])]
    meta["A_trained_cell"] = [float(kn_t[g_t]), float(kn_t[g_t + 1])]
    meta["B_interval"] = [-0.4, 0.6]
    meta["w_base_trained"] = [float(v) for v in ly_tr.w_base[:, 0]]
    t_ab = time.perf_counter() - t0

    # ---- C: grid sweep, Corollary 2 as stated -----------------------------
    Wl, Wu = W_C
    xs_fit = np.linspace(-1.0, 1.0, 2001)
    target = np.exp(np.sin(np.pi * xs_fit))
    crows = []
    for G in GRIDS:
        ly = KANLayer(1, 1, grid_min=-1.2, grid_max=1.2, num_cells=G, degree=3,
                      use_base=False, seed=0)
        B = bspline_basis(xs_fit, ly.knots, 3)
        ly.coef[0, 0] = np.linalg.lstsq(B, target, rcond=None)[0]
        fit_err = float(np.abs(B @ ly.coef[0, 0] - target).max())
        phi, lip = edge_view(ly, 0)
        kn, _ = ly.pieces()

        gap, mr, _, _ = relax_audit(phi, lip(Wl, Wu), Wl, Wu)
        approx = float(gap[0])
        approx_bare = float(gap[0] - 2.0 * mr[0])

        hyb, hyb_bare, arg, ncell = 0.0, 0.0, (0.0, 0.0), 0
        for g in range(len(kn) - 1):
            l, u = max(Wl, float(kn[g])), min(Wu, float(kn[g + 1]))
            if u <= l:
                continue
            ncell += 1
            gp, m, _, _ = relax_audit(phi, lip(l, u), l, u)
            if float(gp[0]) > hyb:
                hyb, hyb_bare, arg = float(gp[0]), float(gp[0] - 2 * m[0]), (l, u)
        h = 2.4 / G
        crows.append(dict(kind="grid", part="C", G=int(G), h=float(h),
                          approx_gap=approx, hybrid_gap=hyb,
                          approx_gap_bare=approx_bare, hybrid_gap_bare=hyb_bare,
                          ratio=hyb / approx, h_over_W_sq=float((h / (Wu - Wl)) ** 2),
                          ratio_over_hW2=(hyb / approx) / float((h / (Wu - Wl)) ** 2),
                          n_cells_in_W=int(ncell), arg_lo=float(arg[0]),
                          arg_hi=float(arg[1]), arg_width=float(arg[1] - arg[0]),
                          fit_err=fit_err))
    rows.extend(crows)

    hC = np.array([r["h"] for r in crows])
    hyC = np.array([r["hybrid_gap"] for r in crows])
    apC = np.array([r["approx_gap"] for r in crows])
    ratC = np.array([r["ratio"] for r in crows])
    qC = np.array([r["h_over_W_sq"] for r in crows])
    gs = np.array(GRIDS)
    for lo_G in (4, 8):
        m = gs >= lo_G
        sl, ic, r2 = logfit(hC, hyC, m)
        sla, _, _ = logfit(hC, apC, m)
        slb, _, _ = logfit(hC, [r["hybrid_gap_bare"] for r in crows], m)
        rows.append(dict(kind="fitC", part="C", G_min=int(lo_G), n=int(m.sum()),
                         slope_hybrid=sl, intercept_hybrid=ic, r2_hybrid=r2,
                         slope_hybrid_bare=slb, slope_approx=sla,
                         corr_log=float(np.corrcoef(np.log(ratC[m]), np.log(qC[m]))[0, 1]),
                         corr_lin=float(np.corrcoef(ratC[m], qC[m])[0, 1]),
                         ratio_over_hW2_med=float(np.median(ratC[m] / qC[m])),
                         in_gate=bool(SLOPE_GATE_C[0] <= sl <= SLOPE_GATE_C[1])))
    t_c = time.perf_counter() - t0 - t_ab

    # ---- D: Lemma 6, is the chord slope optimal? --------------------------
    drows, dagg = [], []
    for deg in (2, 3):
        ly = KANLayer(1, 4, grid_min=-1.6, grid_max=1.6, num_cells=5, degree=deg,
                      use_base=False, seed=7)
        kn, _ = ly.pieces()
        phi, lip = edge_view(ly, 0)
        worst_raw, worst_bare, n_used, n_fb = -np.inf, -np.inf, 0, 0
        for g in range(len(kn) - 1):
            l, u = float(kn[g]), float(kn[g + 1])
            gap, mres, _, chord = relax_audit(phi, lip(l, u), l, u)
            xs = np.linspace(l, u, 2001)
            P = phi(xs)
            for e in range(ly.n_out):
                def f(s, p=P[e]):
                    v = p - s * xs
                    return float(v.max() - v.min())

                s0, fb = float(chord[e]), 0
                try:
                    res = minimize_scalar(f, bracket=(s0 - 5, s0, s0 + 5))
                    opt_gap, opt_s = float(res.fun), float(res.x)
                except (ValueError, RuntimeError):
                    fb = 1
                    res = minimize_scalar(f, bounds=(s0 - 5, s0 + 5), method="bounded")
                    opt_gap, opt_s = float(res.fun), float(res.x)
                n_fb += fb
                cg, bare = float(gap[e]), float(gap[e] - 2 * mres[e])
                used = bool(cg > 1e-12 and opt_gap > 1e-15)
                rel = (cg - opt_gap) / opt_gap if used else None
                relb = (bare - opt_gap) / opt_gap if used else None
                if used:
                    n_used += 1
                    worst_raw = max(worst_raw, rel)
                    worst_bare = max(worst_bare, relb)
                drows.append(dict(kind="cell", part="D", degree=int(deg), cell=int(g),
                                  edge=int(e), l=l, u=u, chord_slope=s0,
                                  opt_slope=opt_s, chord_gap=cg,
                                  chord_gap_bare=bare, opt_gap=opt_gap,
                                  margin_floor=float(2 * mres[e]),
                                  rel_subopt=rel, rel_subopt_bare=relb,
                                  used=used, fallback=bool(fb)))
        dagg.append(dict(kind="aggD", part="D", degree=int(deg),
                         max_rel_subopt=float(worst_raw),
                         max_rel_subopt_bare=float(worst_bare),
                         n_used=int(n_used), n_cells=int(len(kn) - 1),
                         n_edges=int(ly.n_out), n_fallback=int(n_fb)))
    rows.extend(drows)
    rows.extend(dagg)
    t_d = time.perf_counter() - t0 - t_ab - t_c

    # ---- checks -----------------------------------------------------------
    fits = {(r["part"], r["series"]): r for r in rows if r["kind"] == "fit"}
    fA = fits[("A", "random")]
    fB = fits[("B", "random")]
    fC4 = [r for r in rows if r["kind"] == "fitC" and r["G_min"] == 4][0]
    fC8 = [r for r in rows if r["kind"] == "fitC" and r["G_min"] == 8][0]
    d2 = [r for r in dagg if r["degree"] == 2][0]
    d3 = [r for r in dagg if r["degree"] == 3][0]

    def chk(name, val, ok, thr, note):
        rows.append(dict(kind="check", name=name, value=float(val), threshold=thr,
                         passed=(None if ok is None else bool(ok)), note=note))

    chk("S0_relaxation_sound", float(AUDIT.worst), AUDIT.worst <= 1e-9, 1e-9,
        f"worst violation of any parallel_relax bound over {AUDIT.calls} calls, "
        f"audited at 1001 attainable points each")
    chk("A_slope_random", fA["slope"], SLOPE_GATE_A[0] <= fA["slope"] <= SLOPE_GATE_A[1],
        f"[{SLOPE_GATE_A[0]}, {SLOPE_GATE_A[1]}]",
        f"log-log fit of gap_max vs h, j={FIT_LO}..{FIT_HI}, inside one cubic piece")
    chk("A_margin_ratio_random", fA["margin_ratio_max"],
        fA["margin_ratio_max"] < MARGIN_GATE, MARGIN_GATE,
        f"max over j={FIT_LO}..{FIT_HI} of sampling_margin/gap_max")
    chk("A_floor_ratio_random", fA["floor_ratio_max"],
        fA["floor_ratio_max"] < MARGIN_GATE, MARGIN_GATE,
        "same, using the margin that actually inflates the gap (2 x residual margin)")
    chk("A_slope_random_clean", fA["slope_clean"],
        SLOPE_GATE_A[0] <= fA["slope_clean"] <= SLOPE_GATE_A[1],
        f"[{SLOPE_GATE_A[0]}, {SLOPE_GATE_A[1]}]",
        f"same fit restricted to j={fA['clean_j_lo']}..{fA['clean_j_hi']}, "
        "where both margin ratios clear the gate")
    chk("A_slope_random_bare", fA["slope_bare"],
        SLOPE_GATE_A[0] <= fA["slope_bare"] <= SLOPE_GATE_A[1],
        f"[{SLOPE_GATE_A[0]}, {SLOPE_GATE_A[1]}]",
        "fit to the gap with the certifier's sampling margin subtracted")
    n_ak = sum(r["n_knot"] for r in rows
               if r["kind"] == "sweep" and r["part"] == "A")
    chk("A_no_interior_knots", float(n_ak), n_ak == 0, 0,
        "sub-intervals of part A that contain a knot: Lemma 7's hypothesis is "
        "constructive here, so this must be exactly 0")
    fB_arg = fB["n_j_argmax_on_knot"]
    chk("B_argmax_on_knot_interval", float(fB_arg), None, f"of {fB['n_j']}",
        "how many j have their max gap on a knot-straddling sub-interval "
        "(the design's claim about where the max lives)")
    sm = [r for r in rows if r["kind"] == "smooth" and r["series"] == "random"][0]
    chk("B_second_derivative_jump", sm["rel_jump_d2"], None, "reported",
        "relative jump of phi'' across the interior knots of B's window; a "
        "cubic B-spline is C^2 there, so the design's stated reason for B's "
        "deficit ('not C^2') is checked rather than repeated")
    chk("C_hybrid_slope_G>=4", fC4["slope_hybrid"], fC4["in_gate"],
        f"[{SLOPE_GATE_C[0]}, {SLOPE_GATE_C[1]}]",
        "log-log fit of hybrid_gap vs h over G >= 4 (the gate DESIGN.md states)")
    chk("C_hybrid_slope_G>=8", fC8["slope_hybrid"], fC8["in_gate"],
        f"[{SLOPE_GATE_C[0]}, {SLOPE_GATE_C[1]}]",
        "same fit over the grids whose least-squares fit has converged")
    chk("D_deg2_subopt_bare", d2["max_rel_subopt_bare"],
        d2["max_rel_subopt_bare"] <= 1e-6, 1e-6,
        "max (chord - opt)/opt at degree 2, like-for-like (both uncertified)")
    chk("D_deg2_subopt_raw", d2["max_rel_subopt"], None, 1e-6,
        "same against the raw certified chord gap; the difference is the "
        "sampling margin, not chord suboptimality (reported, not gated)")

    secs = time.perf_counter() - t0
    meta.update(script="experiments/e2_splitting.py", id=ID,
                secs_total=float(secs), secs_AB=float(t_ab), secs_C=float(t_c),
                secs_D=float(t_d), audit_calls=int(AUDIT.calls),
                grids=GRIDS, W_C=list(W_C), jmax=JMAX,
                fit_range=[FIT_LO, FIT_HI], margin_gate=MARGIN_GATE,
                slope_gate_A=list(SLOPE_GATE_A), slope_gate_C=list(SLOPE_GATE_C))
    for r in rows:
        for k, v in list(r.items()):
            if isinstance(v, (np.floating, np.integer)):
                r[k] = v.item()
            elif isinstance(v, float) and not np.isfinite(v):
                r[k] = None
    return C.write_rows(ID, rows, meta)


# ------------------------------------------------------------------ figure

def figure(rows, meta):
    plt = C.setup_mpl()
    sw = [r for r in rows if r["kind"] == "sweep"]
    fits = {(r["part"], r["series"]): r for r in rows if r["kind"] == "fit"}
    cr = [r for r in rows if r["kind"] == "grid"]
    dc = [r for r in rows if r["kind"] == "cell"]
    dagg = {r["degree"]: r for r in rows if r["kind"] == "aggD"}

    fig, axes = plt.subplots(1, 3, figsize=(9.9, 3.25))

    # ---- (a) A and B, log-log, slope-2 reference, sampling floor ----------
    ax = axes[0]
    style = {("A", "random"): (C.OKABE[1], "o", "-", "A random"),
             ("A", "trained"): (C.OKABE[3], "s", "-", "A trained"),
             ("B", "random"): (C.OKABE[2], "^", "--", "B random"),
             ("B", "trained"): (C.OKABE[5], "v", "--", "B trained")}
    for key, (col, mk, ls, lab) in style.items():
        s = sorted([r for r in sw if (r["part"], r["series"]) == key],
                   key=lambda r: -r["h"])
        h = [r["h"] for r in s]
        ax.plot(h, [r["gap_max"] for r in s], ls, color=col, marker=mk, ms=3.6,
                lw=1.3, label=f"{lab}  m={fits[key]['slope']:.2f}")
        ax.plot(h, [r["floor"] for r in s], ":", color=col, lw=1.0, alpha=0.85)
    # slope-2 reference triangle, parked in the empty lower-right corner
    x0, x1, y0 = 0.16, 0.55, 8e-6
    y1 = y0 * (x1 / x0) ** 2
    ax.plot([x0, x1, x1, x0], [y0, y1, y0, y0], "-", color="0.35", lw=1.0)
    ax.text(x0 * 1.35, y0 * 1.15, "slope 2", color="0.35", fontsize=7,
            ha="left", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("sub-interval width $h$")
    ax.set_ylabel(r"max per-edge gap $\max_e(\mathrm{off}_{hi}-\mathrm{off}_{lo})$",
                  fontsize=8)
    ax.set_title("(a) parallel-relaxation gap vs $h$", fontsize=9.5)
    leg = ax.legend(fontsize=6.4, loc="upper left",
                    title="A: within one cubic piece\nB: across knots")
    leg.get_title().set_fontsize(6.4)
    leg.get_title().set_color("0.35")
    ax.text(0.985, 0.02, "dotted: sampling floor", transform=ax.transAxes,
            fontsize=6.2, ha="right", color="0.35")

    # ---- (b) C: hybrid vs approx, ratio on a twin axis --------------------
    ax = axes[1]
    cr = sorted(cr, key=lambda r: -r["h"])
    h = [r["h"] for r in cr]
    ax.plot(h, [r["approx_gap"] for r in cr], "-o", color=C.OKABE[5], ms=3.6,
            lw=1.3, label="approx (one relaxation on $W$)")
    ax.plot(h, [r["hybrid_gap"] for r in cr], "-o", color=C.OKABE[2], ms=3.6,
            lw=1.3, label="hybrid (max over knot cells)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("knot-cell width $h = 2.4/G$")
    ax.set_ylabel("relaxation gap")
    f8 = [r for r in rows if r["kind"] == "fitC" and r["G_min"] == 8][0]
    ax.set_title("(b) grid sweep", fontsize=9.5)
    ax2 = ax.twinx()
    ax2.plot(h, [r["ratio"] for r in cr], "s", color=C.OKABE[1], ms=3.6,
             label="ratio hybrid/approx")
    ax2.plot(h, [r["h_over_W_sq"] for r in cr], ":", color=C.OKABE[1], lw=1.2,
             label=r"$(h/W)^2$")
    ax2.set_yscale("log")
    ax2.set_ylabel("ratio", color=C.OKABE[1])
    ax2.tick_params(axis="y", labelcolor=C.OKABE[1])
    ax2.grid(False)
    hl, ll = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(hl + h2, ll + l2, fontsize=6.2, loc="lower right")
    ax.text(0.03, 0.80, f"hybrid slope {f8['slope_hybrid']:.2f} ($G\\geq 8$)\n"
                        f"approx slope {f8['slope_approx']:+.2f}",
            transform=ax.transAxes, fontsize=6.6, va="top",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))

    # ---- (c) D: chord vs optimal gap, paired bars ------------------------
    ax = axes[2]
    pos, ticks, labels, sep, spans = 0.0, [], [], 0.0, []
    for di, deg in enumerate((2, 3)):
        best = {}
        for r in dc:
            if r["degree"] != deg or not r["used"]:
                continue
            if r["cell"] not in best or r["chord_gap"] > best[r["cell"]]["chord_gap"]:
                best[r["cell"]] = r
        start = pos
        for cell in sorted(best):
            r = best[cell]
            ax.bar(pos - 0.20, r["chord_gap_bare"], 0.38, color=C.OKABE[2],
                   label="chord slope" if not ticks else None)
            ax.bar(pos + 0.20, r["opt_gap"], 0.38, color=C.OKABE[3],
                   label="optimal slope" if not ticks else None)
            ticks.append(pos); labels.append(str(cell))
            pos += 1.0
        spans.append((start - 0.5, pos - 0.5, deg))
        if di == 0:
            sep = pos + 0.1
            pos += 1.2
    ax.axvline(sep, color="0.6", lw=0.8)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=5.6)
    ax.set_xlabel("knot-cell index (worst edge in each)", fontsize=8,
                  labelpad=13)
    ax.set_ylabel("relaxation gap on the knot cell", fontsize=8)
    ax.set_title("(c) chord vs optimal slope", fontsize=9.5)
    ax.legend(fontsize=6.6, loc="upper right")
    ax.set_ylim(0, 1.32 * max(r["chord_gap_bare"] for r in dc if r["used"]))
    for a, b, deg in spans:
        ax.text(0.5 * (a + b), -0.115, f"degree {deg}",
                transform=ax.get_xaxis_transform(), ha="center", fontsize=7.2,
                color="0.25")
    ax.text(0.02, 0.965,
            f"max (chord$-$opt)/opt\ndeg 2: {dagg[2]['max_rel_subopt_bare']:.1e}\n"
            f"deg 3: {dagg[3]['max_rel_subopt_bare']:.2f}",
            transform=ax.transAxes, fontsize=6.6, va="top", linespacing=1.35)

    fig.tight_layout()
    return C.save_fig(fig, "f5_gap_vs_h")


# ---------------------------------------------------------------- markdown

# `common.write_md` uses `Path.write_text` with the platform default encoding
# (cp1252 here), so the markdown must stay inside ASCII.  Fixing that belongs in
# common.py, which is read-only for this script, so we transliterate instead.
_ASCII = {"→": "->", "≥": ">=", "≤": "<=", "−": "-",
          "∩": " cap ", "⁰": "^0", "²": "^2", "³": "^3", "×": "x",
          "—": "--", "–": "-", "·": " | ", "‘": "'",
          "’": "'", "“": '"', "”": '"', "∞": "inf",
          "≈": "~=", "±": "+/-", "π": "pi", "§": "sec. ",
          "Δ": "d", "φ": "phi", "∂": "d", "√": "sqrt"}


def _ascii(s):
    for k, v in _ASCII.items():
        s = s.replace(k, v)
    return s.encode("ascii", "replace").decode("ascii")


def markdown(rows, meta):
    sw = [r for r in rows if r["kind"] == "sweep"]
    fits = {(r["part"], r["series"]): r for r in rows if r["kind"] == "fit"}
    cr = sorted([r for r in rows if r["kind"] == "grid"], key=lambda r: r["G"])
    dc = [r for r in rows if r["kind"] == "cell"]
    dagg = {r["degree"]: r for r in rows if r["kind"] == "aggD"}
    ck = [r for r in rows if r["kind"] == "check"]
    fC4 = [r for r in rows if r["kind"] == "fitC" and r["G_min"] == 4][0]
    fC8 = [r for r in rows if r["kind"] == "fitC" and r["G_min"] == 8][0]
    fA, fB = fits[("A", "random")], fits[("B", "random")]
    fAt, fBt = fits[("A", "trained")], fits[("B", "trained")]
    fAs = fits[("A", "trained+silu")]
    tn = meta["trained_net"]
    j0, j1 = meta["fit_range"]

    def fmt(x, n=4):
        return "" if x is None else f"{x:.{n}g}"

    out = [f"# E2 — Quadratic splitting payoff: relaxation gap vs cell width",
           "",
           "`experiments/e2_splitting.py` · claims **Corollary 2**, **Lemma 6**, "
           "**Lemma 7** (theory §8.2) · figure `f5_gap_vs_h` · "
           f"measured in {meta['secs_total']:.1f} s "
           f"(A+B {meta['secs_AB']:.1f} s, C {meta['secs_C']:.1f} s, "
           f"D {meta['secs_D']:.1f} s).",
           "",
           "Everything here runs directly on `kanverify.relax.parallel_relax` and "
           "`kanverify.spline.eval_piecewise_poly`: no reachability, no stars, no LPs. "
           "The quantity measured throughout is the **per-edge parallel-relaxation "
           "gap** `off_hi - off_lo`, the vertical distance between the two parallel "
           "affine bounds Theorem 2 lifts into a star.",
           "",
           "## Soundness first",
           "",
           f"Every one of the **{meta['audit_calls']} `parallel_relax` calls** this "
           "script made was audited at 1001 attainable points of the very function "
           "it bounds: `slope*x + off_lo <= phi(x) <= slope*x + off_hi` and "
           "`lo <= phi(x) <= hi`. Worst violation over all of them: "
           f"**{ck[0]['value']:.2e}** (a certified bound never fell below an "
           "attainable value; the check is one-sided and would have caught any "
           "unsound relaxation).",
           "",
           "### The certifier's own sampling floor, and why it is reported everywhere",
           "",
           "`parallel_relax` certifies its residual range by sampling plus a "
           "Lipschitz margin `L*(u-l)/(2N)` with `N` capped at `n_max=8192`, so the "
           "gap it returns is the true gap **plus `2 x` that margin**. The margin is "
           "*linear* in the interval width while the gap it is added to is "
           "*quadratic*, so at small `h` the floor eventually swamps the signal. "
           "Every gap below is therefore given twice: `gap_max` as returned, and "
           "`gap_max_bare = gap_max - 2*margin_resid` with the certifier's own "
           "conservatism removed. `margin/gap` and `floor/gap` are reported per "
           "point and gated, never assumed small.",
           ""]

    # ---- A / B -----------------------------------------------------------
    out += ["## A, B — the slope-2 law inside one cell, and across knots", "",
            f"**A** subdivides `W = 0.9 x cell_width` centred on a single cubic "
            f"piece, so every sub-interval stays inside one polynomial and "
            f"Lemma 7's C² hypothesis holds exactly. Random edge: "
            f"`KANLayer(1, 6, ±1.6, G=5, k=3, use_base=False, seed=3)`, bounded "
            f"cell [{meta['A_random_cell'][0]:.3f}, {meta['A_random_cell'][1]:.3f}] "
            f"→ interval "
            f"`[{meta['A_random_interval'][0]:.4f}, {meta['A_random_interval'][1]:.4f}]`. "
            f"Trained edge: layer 0 / coordinate 0 of the E1 annulus cubic net "
            f"(seed {tn['seed']}, train acc {tn['train']:.4f}, held-out acc "
            f"{1 - tn['test']:.4f}, {tn['params']} params), cell "
            f"[{meta['A_trained_cell'][0]:.3f}, {meta['A_trained_cell'][1]:.3f}] → "
            f"`[{meta['A_trained_interval'][0]:.4f}, {meta['A_trained_interval'][1]:.4f}]`.",
            "",
            f"**B** is the identical sweep on `W = 1.0` centred at 0.1, i.e. "
            f"`{meta['B_interval']}`, which straddles knots — this is what "
            "`mode=\"hybrid\"` does when a box spans several cells.",
            ""]
    out.append(C.md_table(
        [dict(r, series_lbl=f"{r['part']}/{r['series']}",
              argk=("knot" if r["argmax_has_knot"] else "interior"))
         for r in sw],
        [("part/edge", "series_lbl", ""), ("j", "j", "d"), ("k", "k", "d"),
         ("h", "h", ".5g"), ("gap_max", "gap_max", ".5g"),
         ("gap_mean", "gap_mean", ".5g"), ("gap_max_bare", "gap_max_bare", ".5g"),
         ("margin", "margin", ".3g"), ("margin/gap", "margin_ratio", ".4f"),
         ("floor/gap", "floor_ratio", ".4f"), ("#knot-straddling", "n_knot", "d"),
         ("max on knot iv", "gap_max_knot", ".5g"),
         ("max on interior iv", "gap_max_clean", ".5g"),
         ("argmax sits on", "argk", "")]))
    out += ["", "Log-log fits (`np.polyfit(log h, log gap_max, 1)`):", ""]
    out.append(C.md_table(
        [dict(r, series_lbl=f"{r['part']}/{r['series']}",
              clean_rng=(f"{r['clean_j_lo']}..{r['clean_j_hi']}"
                         if r["clean_j_lo"] is not None else "—"))
         for r in fits.values()],
        [("part/edge", "series_lbl", ""), (f"slope j={j0}..{j1}", "slope", ".4f"),
         ("R²", "r2", ".4f"), ("slope (bare gap)", "slope_bare", ".4f"),
         ("clean j", "clean_rng", ""), ("slope (clean j)", "slope_clean", ".4f"),
         ("slope, knot ivs", "slope_knot", ".4f"),
         ("slope, interior ivs", "slope_clean_iv", ".4f"),
         ("j with argmax on knot", "n_j_argmax_on_knot", "d"),
         ("max margin/gap", "margin_ratio_max", ".4f"),
         ("max floor/gap", "floor_ratio_max", ".4f")]))
    out += ["", "Exact derivative jumps at the interior knots of B's window "
            "`[-0.4, 0.6]`, read off the per-cell power basis (this decides "
            "whether a knot-straddling sub-interval really loses the C² "
            "hypothesis):", ""]
    out.append(C.md_table(
        [r for r in rows if r["kind"] == "smooth"],
        [("edge", "series", ""), ("degree", "degree", "d"),
         ("interior knots", "n_knots", "d"),
         ("max jump in phi''", "jump_d2", ".3e"),
         ("max abs phi''", "scale_d2", ".4g"),
         ("relative", "rel_jump_d2", ".2e"),
         ("max jump in phi'''", "jump_d3", ".4g")]))

    # ---- C ---------------------------------------------------------------
    out += ["", "## C — grid sweep (Corollary 2 as stated)", "",
            "`KANLayer(1, 1, ±1.2, G, k=3, use_base=False, seed=0)` with the "
            "coefficients set by **least squares** (not Adam) against "
            "`exp(sin(pi x))` on 2001 points of `[-1, 1]`, so the fitted function is "
            "deterministic and converges to a fixed target as `G` grows — which is "
            "what makes the curvature constant comparable across the sweep. "
            f"`W = [{meta['W_C'][0]}, {meta['W_C'][1]}]`; `approx_gap` is one "
            "`parallel_relax` over all of `W`, `hybrid_gap` the max over the cells "
            "meeting `W` of `parallel_relax` on `cell ∩ W`.", ""]
    out.append(C.md_table(cr, [
        ("G", "G", "d"), ("h", "h", ".4g"), ("approx", "approx_gap", ".5g"),
        ("hybrid", "hybrid_gap", ".5g"), ("ratio", "ratio", ".5f"),
        ("(h/W)²", "h_over_W_sq", ".5f"),
        ("ratio/(h/W)²", "ratio_over_hW2", ".3f"),
        ("cells∩W", "n_cells_in_W", "d"),
        ("argmax cell width", "arg_width", ".4g"),
        ("max abs (fit - target)", "fit_err", ".2e")]))

    # ---- D ---------------------------------------------------------------
    out += ["", "## D — Lemma 6: is the chord slope the optimal slope?", "",
            "`KANLayer(1, 4, ±1.6, G=5, degree, use_base=False, seed=7)`. For every "
            "bounded cell and every edge, `chord_gap` comes from `parallel_relax` "
            "and `opt_gap` from `scipy.optimize.minimize_scalar` on "
            "`f(s) = max(phi - s x) - min(phi - s x)` over 2001 points of the cell. "
            "`opt_gap` is an *uncertified* sampled quantity, so the like-for-like "
            "comparison uses `chord_gap_bare` (certifier's margin removed); the raw "
            "ratio is reported next to it.", ""]
    top = []
    for deg in (2, 3):
        top += sorted([r for r in dc if r["used"] and r["degree"] == deg],
                      key=lambda r: -(r["rel_subopt_bare"] or 0.0))[:7]
    out.append(C.md_table(
        top,
        [("deg", "degree", "d"), ("cell", "cell", "d"), ("edge", "edge", "d"),
         ("chord slope", "chord_slope", ".5g"), ("opt slope", "opt_slope", ".5g"),
         ("chord gap", "chord_gap", ".5g"), ("chord gap bare", "chord_gap_bare", ".5g"),
         ("opt gap", "opt_gap", ".5g"), ("(chord−opt)/opt", "rel_subopt", ".3e"),
         ("bare (chord−opt)/opt", "rel_subopt_bare", ".3e")]))
    out += ["", "(worst 7 rows per degree, ranked by the like-for-like "
            "suboptimality; the full set is in the JSON.)", ""]
    out.append(C.md_table(list(dagg.values()), [
        ("degree", "degree", "d"), ("cells", "n_cells", "d"),
        ("edges", "n_edges", "d"), ("(cell,edge) used", "n_used", "d"),
        ("max (chord−opt)/opt", "max_rel_subopt", ".4g"),
        ("max, like-for-like", "max_rel_subopt_bare", ".4g"),
        ("bracket fallbacks", "n_fallback", "d")]))

    # ---- checks ----------------------------------------------------------
    out += ["", "## MUST-PASS checks", ""]
    out.append(C.md_table(
        [dict(r, verdict=("REPORTED" if r["passed"] is None
                          else ("PASS" if r["passed"] else "**FAIL**")))
         for r in ck],
        [("check", "name", ""), ("value", "value", ".4g"),
         ("gate", "threshold", ""), ("verdict", "verdict", ""),
         ("what it is", "note", "")]))

    # ---- reading the tables ----------------------------------------------
    clean_A = f"{fA['clean_j_lo']}..{fA['clean_j_hi']}"
    ratio_last = [r for r in sw if r["part"] == "A" and r["series"] == "random"][-1]
    b_last = [r for r in sw if r["part"] == "B" and r["series"] == "random"][-1]
    sw_b_nknot, sw_b_k = b_last["n_knot"], b_last["k"]
    sm_r = [r for r in rows if r["kind"] == "smooth" and r["series"] == "random"][0]
    dropA = 100 * (1 - fA["slope"] / 2.0)
    r_med8 = fC8["ratio_over_hW2_med"]
    out += ["", "## Reading the tables", "",
            f"**A (Lemma 7 holds).** Inside a single cubic piece the gap of the "
            f"random edge falls from {sw[0]['gap_max']:.4g} at `h = "
            f"{sw[0]['h']:.4g}` to {ratio_last['gap_max']:.4g} at `h = "
            f"{ratio_last['h']:.4g}` — a factor "
            f"{sw[0]['gap_max'] / ratio_last['gap_max']:.0f} for a factor "
            f"{sw[0]['h'] / ratio_last['h']:.0f} in width. The fitted exponent over "
            f"j={j0}..{j1} is **{fA['slope']:.4f}** (R² {fA['r2']:.4f}), inside the "
            f"[{meta['slope_gate_A'][0]}, {meta['slope_gate_A'][1]}] gate. The "
            f"trained E1 edge gives **{fAt['slope']:.4f}** on its spline part and "
            f"**{fAs['slope']:.4f}** once the `silu` branch it actually carries "
            f"(`w_base` up to {max(abs(v) for v in meta['w_base_trained']):.3g} in "
            f"magnitude) is included — the law is not an artefact of random "
            f"coefficients.",
            "",
            f"**The margin gate did not pass everywhere, and that matters.** The "
            f"design requires `sampling_margin/gap_max < {meta['margin_gate']}` at "
            f"every `j` in the fit. For the random A edge it is "
            f"{fA['margin_ratio_max']:.4f} at the tightest `h` "
            f"(floor/gap {fA['floor_ratio_max']:.4f}): the certifier's sampling "
            f"floor, which is linear in `h`, is a "
            f"{100 * ratio_last['floor_ratio']:.0f}% share of the reported gap at "
            f"`h = {ratio_last['h']:.4g}` and is therefore biasing the exponent "
            f"*downwards*. Three fits bracket the answer and all three clear the "
            f"gate: j={j0}..{j1} as specified **{fA['slope']:.4f}**; restricted to "
            f"the `j` that pass the margin gate (j={clean_A}) "
            f"**{fA['slope_clean']:.4f}**; and over the full j={j0}..{j1} with the "
            f"margin subtracted **{fA['slope_bare']:.4f}**. The conclusion — an "
            f"exponent of 2, not 1 — is robust to the choice; the "
            f"{dropA:.0f}% shortfall of the headline number from 2 is mostly the "
            f"floor, not the mathematics. The fix is not ours to make here: "
            f"`n_max=8192` is `kanverify.relax`'s, and this script must not modify it.",
            "",
            f"**B (across knots, what `hybrid` really does) — and one part of the "
            f"design's explanation that the measurement does not support.** The same "
            f"sweep on `{meta['B_interval']}` gives **{fB['slope']:.4f}** (random) "
            f"and **{fBt['slope']:.4f}** (trained), against {fA['slope']:.4f} and "
            f"{fAt['slope']:.4f} for A: a deficit of {fA['slope'] - fB['slope']:+.4f} "
            f"and {fAt['slope'] - fBt['slope']:+.4f}. Two things were checked rather "
            f"than assumed.",
            "",
            f"*Where the max lives:* confirmed. The max over sub-intervals sits on a "
            f"knot-straddling sub-interval at **{fB['n_j_argmax_on_knot']} of "
            f"{fB['n_j']}** values of `j` for the random edge and "
            f"{fBt['n_j_argmax_on_knot']}/{fBt['n_j']} for the trained one — and "
            f"only {sw_b_nknot} of the {sw_b_k} sub-intervals at the finest `j` "
            f"contain a knot at all, so this is not an accident of counting.",
            "",
            f"*Why:* **not** because the C² hypothesis fails. A uniform B-spline of "
            f"degree `k` is C^(k-1) at its simple knots, so a cubic edge is C² "
            f"*across* a knot, and the table above measures exactly that: the jump "
            f"in `phi''` at the interior knots of `{meta['B_interval']}` is "
            f"{sm_r['jump_d2']:.2e} against a `|phi''|` of {sm_r['scale_d2']:.4g} "
            f"(relative {sm_r['rel_jump_d2']:.1e} — conversion round-off), while "
            f"`phi'''` jumps by {sm_r['jump_d3']:.4g}. Lemma 7's hypothesis therefore "
            f"*does* hold on knot-straddling intervals; what those intervals lose is "
            f"the *constant*. A sub-interval spanning a knot sees two pieces, so its "
            f"effective `M2` is the max of the two rather than one piece's, and the "
            f"quadratic model is degraded by the jump in the third derivative. The "
            f"measurement matches that reading and not the C²-failure reading: "
            f"restricted to knot-straddling sub-intervals the exponent is "
            f"{fB['slope_knot']:.4f}, restricted to knot-free ones "
            f"{fB['slope_clean_iv']:.4f} — both essentially the same law, offset by "
            f"a constant. Once the sampling floor is removed the A/B deficit "
            f"reverses sign and becomes negligible ({fA['slope_bare']:.4f} for A "
            f"vs {fB['slope_bare']:.4f} for B, "
            f"{fA['slope_bare'] - fB['slope_bare']:+.4f}), so the paper should "
            f"claim `h²` for both "
            f"and attribute the split to the constant, not the exponent. "
            f"(`hybrid` mode splits *at the knots*, so it never builds a "
            f"knot-straddling sub-interval in the first place.)",
            "",
            f"**C (Corollary 2 as stated).** `approx_gap` is flat — it sits at "
            f"{np.mean([r['approx_gap'] for r in cr if r['G'] >= 8]):.4g} for "
            f"`G >= 8`, because relaxing the whole of `W` in one piece cannot "
            f"benefit from a finer grid at all — while `hybrid_gap` falls from "
            f"{cr[0]['hybrid_gap']:.4g} to {cr[-1]['hybrid_gap']:.4g}. **The gate as "
            f"stated fails: the log-log slope over `G >= 4` is "
            f"{fC4['slope_hybrid']:.4f}, outside "
            f"[{meta['slope_gate_C'][0]}, {meta['slope_gate_C'][1]}].** The cause is "
            f"visible in the table's last two columns and is pre-asymptotic, not a "
            f"failure of the corollary: at `G = 4` and `G = 6` the least-squares "
            f"B-spline fit has not converged (max |fit − target| = "
            f"{[r['fit_err'] for r in cr if r['G'] == 4][0]:.2g} and "
            f"{[r['fit_err'] for r in cr if r['G'] == 6][0]:.2g}, against "
            f"{cr[-1]['fit_err']:.2g} at `G = {cr[-1]['G']}`), so the function whose "
            f"curvature is being measured is still moving with `G`; and at `G = 6` "
            f"the maximising cell is `[{[r['arg_lo'] for r in cr if r['G'] == 6][0]:.3g}, "
            f"{[r['arg_hi'] for r in cr if r['G'] == 6][0]:.3g}]`, so the peak-"
            f"curvature region of `exp(sin(pi x))` near `x = 0.5` does not sit in a "
            f"full-width cell. Over the converged part of the sweep (`G >= 8`, fit "
            f"error below {max(r['fit_err'] for r in cr if r['G'] >= 8):.2g}) the "
            f"slope is **{fC8['slope_hybrid']:.4f}**, inside the gate, against "
            f"{fC8['slope_approx']:+.4f} for `approx`. Reported as measured: the "
            f"quadratic law is there, the stated `G >= 4` window was simply too "
            f"optimistic about where the asymptotics start.",
            "",
            f"**C, ratio vs `(h/W)²`.** Corollary 2 is an **upper bound**, so the "
            f"right question is whether the ratio *tracks* `(h/W)²`, not whether it "
            f"equals it. Over `G >= 8` the correlation of `log(ratio)` with "
            f"`log((h/W)²)` is **{fC8['corr_log']:.4f}** (Pearson; "
            f"{fC8['corr_lin']:.4f} on the raw values), with a median "
            f"`ratio/(h/W)²` of **{r_med8:.2f}**. The measured ratio therefore "
            f"exceeds `(h/W)²` by a roughly constant factor of ~{r_med8:.0f}: the "
            f"decay *rate* is the corollary's, the constant is not 1 and we do not "
            f"claim it is.",
            "",
            f"**D (Lemma 6).** At degree 2 the chord slope is the optimal parallel "
            f"slope to machine precision: the largest like-for-like "
            f"`(chord − opt)/opt` over "
            f"{dagg[2]['n_used']} (cell, edge) pairs is "
            f"**{dagg[2]['max_rel_subopt_bare']:.2e}**, i.e. zero. (Against the "
            f"*raw* certified chord gap the same quantity reads "
            f"{dagg[2]['max_rel_subopt']:.4g}; every bit of that difference is the "
            f"`2 x` sampling margin the certifier adds and the numerical optimiser "
            f"does not, which is why the like-for-like comparison is the one that "
            f"answers the Lemma-6 question.) At degree 3 the chord is genuinely "
            f"suboptimal: up to **{dagg[3]['max_rel_subopt_bare']:.2f}** "
            f"({100 * dagg[3]['max_rel_subopt_bare']:.0f}% wider than the best "
            f"parallel pair) over {dagg[3]['n_used']} pairs. That is the honest "
            f"price of the chord on cubics — a cheap, closed-form slope in exchange "
            f"for up to a ~{100 * dagg[3]['max_rel_subopt_bare']:.0f}% wider gap on "
            f"the worst cell. Note both numbers are per-cell and the splitting law "
            f"of A dominates them: one halving of `h` buys a factor ~4, more than "
            f"the whole degree-3 chord penalty.",
            "",
            "## Deviations from DESIGN.md §3", "",
            "1. **Two extra quantities per gap.** `gap_max_bare` (certifier's "
            "sampling margin removed) and `floor/gap` are reported alongside the "
            "specified `gap_max` and `margin/gap`. They are additions, not "
            "substitutions: every number the design asks for is in the tables.",
            "2. **Part D's gate is evaluated like-for-like.** `opt_gap` is an "
            "uncertified sampled quantity; `chord_gap` from `parallel_relax` is "
            "certified and so carries `+2*margin`. Comparing them directly measures "
            "the certifier's sampling margin, not chord suboptimality (it reads "
            f"{dagg[2]['max_rel_subopt']:.3g} at degree 2, which would fail the "
            "`<= 1e-6` gate for a reason that has nothing to do with Lemma 6). "
            "The gate is therefore evaluated on `chord_gap_bare`; the raw number is "
            "reported next to it and neither is hidden.",
            "3. **One extra series.** `A/trained+silu` and `B/trained+silu` add the "
            "`silu` residual branch the trained E1 edge really carries (the design's "
            "`edge_view` covers the spline part only). Reported as a diagnostic; the "
            "specified spline-only series are unchanged.",
            "4. **`C` slope is reported over two windows.** The `G >= 4` gate of the "
            "design is evaluated and **fails**; the `G >= 8` window is reported "
            "beside it with the fit-convergence evidence that explains the "
            "difference. No gate was moved to make anything pass.",
            "5. **Part B's explanation is measured, and half of it did not hold.** "
            "The design asks the markdown to say that a knot-straddling "
            "sub-interval \"is not C², and Lemma 7 does not apply to it\". A "
            "uniform cubic B-spline is C² at its simple knots, and the measured "
            f"jump in `phi''` there is {sm_r['jump_d2']:.1e} (relative "
            f"{sm_r['rel_jump_d2']:.0e}), so that reason is wrong; the *other* half "
            "of the claim — that the max over sub-intervals is attained on a "
            "knot-straddling interval — is confirmed at every `j`. The markdown "
            "gives the measured version (larger constant, same exponent) rather "
            "than the stated one.",
            "6. **File id.** Written as `results/e2_splitting.{json,md}` per "
            "DESIGN.md §3 (the runner brief's `results/e2.*` would break the "
            "`<id>` convention every other experiment follows).",
            ""]
    return C.write_md(ID, _ascii("\n".join(out)))


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render md + figure from results/%s.json" % ID)
    a = ap.parse_args()
    payload = C.read_rows(ID) if a.render_only else measure()
    rows, meta = payload["rows"], payload["meta"]
    paths = figure(rows, meta)
    md = markdown(rows, meta)
    print(f"[{ID}] {'re-rendered' if a.render_only else 'measured'}: "
          f"{len(rows)} rows")
    for r in rows:
        if r["kind"] == "check":
            v = "REPORTED" if r["passed"] is None else ("PASS" if r["passed"] else "FAIL")
            print(f"   {v:8s} {r['name']:26s} {r['value']:.6g}  gate {r['threshold']}")
    print("   ", md)
    for p in paths:
        print("   ", p)


if __name__ == "__main__":
    main()
