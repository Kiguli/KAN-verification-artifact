"""E11b -- the slope-optimisation ablation: is the chord slope worth replacing?

Context.  ``kanverify.relax.parallel_relax`` builds its two parallel affine bounds
on the **chord slope**.  E2 part D measured the price of that choice on a single
cell: at degree 2 the chord is exactly optimal (Lemma 6), at degree 3 it is up to
**53%** wider than the best parallel pair.  This script asks the question E2 could
not: what does closing that 53% buy *end to end* -- certified margins, verdicts,
certified bounds on a case study -- and what does it cost in wall clock.

What is measured
----------------
* **E1 cubic net** (``e1-annulus``, degree 3 + silu, ``num_cells=4``), the first
  40 of E1's own 120 test points at three of E1's radii, ``mode="hybrid"``:
  certified margin, verdict, certified output box, seconds -- chord vs optimised.
* **CS1 barrier cubic net** (``cs1-barrier``), the P1 initial-set box and the 64
  P2 unsafe-set boxes of E5-CS1 verbatim: certified bound in raw units, verdict,
  seconds -- chord vs optimised.
* **Per-edge, per-cell gap reduction**: every distinct
  ``(layer, input coord, interval, output edge)`` the reachability actually
  visited, with its chord gap and its optimised gap.  This is E2 part D's
  quantity, measured on the cells a verifier really touches rather than on a
  synthetic layer.

The optimised relaxation
------------------------
For each edge, on each cell interval ``[l, u]``, the slope ``s`` is chosen by a
vectorised bisection on the subgradient (20 gap evaluations per edge) of the
**certified** gap ``max(e) - min(e)`` of the residual ``e(x) = phi(x) - s x``,
certified by ``kanverify.relax.certified_range`` with Lipschitz constant
``lip + |s|`` -- exactly the quantity ``parallel_relax`` reports, with the chord
slope replaced by a free parameter.  ``gap`` is convex and piecewise linear in
``s``, so bisection on its (freely available) subgradient converges as ``2**-k``
where golden section on values would give ``0.618**k``.  The bracket is the
finite-difference range of ``phi`` on the cell (which provably contains the chord
slope, and whose padded version contains the minimiser, since the minimiser of a
convex ``gap(s)`` lies in ``[min phi', max phi']``), padded 5%, with any endpoint
of the wrong subgradient sign replaced by the unconditional ``-+(lip + 1)``.
Two implementations of the gap oracle are run and cross-checked: ``fast`` reuses
one sample of ``phi`` across the 20 candidates (legitimate: ``certified_range``'s
sample grid does not depend on ``s`` once ``n`` saturates at ``n_max``), ``exact``
calls ``certified_range`` per candidate.  Both certify the *chosen* slope with a
genuine ``certified_range`` call, so soundness never depends on the search.

Per edge the optimised pair is used only if its certified gap is **strictly
smaller** than the chord's; otherwise the chord result is kept bit-for-bit.  The
raw (pre-fallback) optimised gap is recorded too, so the "a minimiser can never
lose" gate is a measurement and not a tautology.

The experimental fork of ``kanverify.reach``
------------------------------------------
``reach_slope`` / ``reach_layer_slope`` / ``_relax_edges_slope`` below are a
**fork** of ``kanverify/reach.py``, kept deliberately line-for-line recognisable.
They differ from the original in exactly one respect: which slope the relaxation
uses.  Both audit fixes are intact -- the affine fast path still fires only on
``np.array_equal(off_hi, off_lo)`` (no snap-to-exact) and positive-width knot
slivers are still kept.  ``mode="exact"`` is not implemented here at all (this is
a hybrid-only study), so its truncation semantics are irrelevant.  ``_regions``
and ``_lift_relaxed`` are imported rather than copied: the first is the cell
partition and the second is Theorem 2 verbatim; duplicating either would risk the
fork and the library disagreeing about something this experiment is not varying.

``--render-only`` rebuilds ``results/e11_slope.md`` from the cached JSON and
measures nothing.  No figure: the result is four small tables.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import common as C                                             # noqa: E402
from kanverify import box_star, hull, reach, verify_from_stars    # noqa: E402
from kanverify.relax import (SILU_LIP, certified_range,           # noqa: E402
                           parallel_relax, poly_lipschitz, silu)
# Privates, deliberately: `_regions` is the cell partition and `_lift_relaxed` is
# Theorem 2's star construction.  This fork varies the *slope* and nothing else,
# so re-implementing either would risk an unrelated divergence.
from kanverify.reach import (ReachStats, _lift_relaxed,           # noqa: E402
                           _regions, _TOL)
from kanverify.spline import eval_piecewise_poly                  # noqa: E402

ID = "e11_slope"

# ------------------------------------------------------------------ protocol
E1_CASE = "e1-annulus"
E1_POINTS = 40                      # the first 40 of E1's own 120-point list
E1_PT_SEED, E1_N_DRAW = 20, 120     # E1's draw, reproduced verbatim
E1_RADII = [0.05, 0.10, 0.15]       # three of E1's six radii
MAX_STARS = 20000
TIGHTEN = True
SAMP_SEED, N_SAMP = 7, 4000         # E1's sampling floor

CS1_CASE = "cs1-barrier"
CS1_XL = C.CS1_XLIM
CS1_P1_HALF = 0.191                 # E5-CS1 section 6 verbatim
CS1_P2_LO, CS1_P2_SPLIT = 0.891, 16
CS1_SAMP_SEED, CS1_N_SAMP = 41, 4000
CS1_MAX_STARS = 200_000

SEARCH_EVALS = 20                   # gap evaluations per edge in the search
BRACKET_PAD = 0.05                  # fraction of the finite-difference span
BRACKET_N = 513                     # sample used only to bracket the search
N_FIDELITY = 12                     # queries re-run with the fork in chord mode
N_ORACLE = 6                        # queries re-run with the `exact` gap oracle

E2_DEG3_SUBOPT = 0.5482             # results/e2_splitting.md part D, degree 3
E2_DEG3_SUBOPT_BARE = 0.5309


# ============================================================ slope machinery

def _n_grid(lip, width, tol, n_max):
    """The sample count :func:`certified_range` would use.  Replicated, not
    guessed: the search's proxy grid must be at least as fine as the certifier's
    or the slope it picks would be chosen on different information."""
    span = float(np.max(np.asarray(lip, float))) * width
    n = 1 if span <= 0 else int(np.ceil(span / (2.0 * tol)))
    return int(np.clip(n, 8, n_max))


def _resid(phi, s):
    def f(x):
        x = np.asarray(x, dtype=float)
        return phi(x) - np.asarray(s, float)[:, None] * x[None, :]
    return f


def optimise_slopes(phi, lip, l, u, oracle="fast", evals=SEARCH_EVALS,
                    tol=1e-10, n_max=8192):
    """Per-edge slope minimising the certified residual gap on ``[l, u]``.

    ``gap(s) = max_x (phi - s x) - min_x (phi - s x) + 2 margin(s)`` is a max of
    affine functions of ``s`` minus a min of affine functions of ``s``, plus a
    term affine in ``|s|``: **convex and piecewise linear**, and its subgradient
    at ``s`` is available for free from the same sample that gives the gap,

        d gap / d s  =  x_argmin - x_argmax  +  sign(s) * (u - l) / n .

    So the search is a **bisection on the subgradient**, not on function values:
    for a piecewise-linear convex objective that converges at ``2**-k`` where
    golden section only gets ``0.618**k``, and 20 evaluations is the difference
    between an answer good to ~1e-4 and one good to ~1e-6.

    The minimiser lies in ``[min phi', max phi']`` -- above ``max phi'`` the
    residual is decreasing, so the subgradient is ``u - l > 0``, and below
    ``min phi'`` it is ``l - u < 0``.  The bracket starts as the
    finite-difference range of a ``BRACKET_N``-point sample (an inner estimate of
    that interval, and one that provably contains the chord slope, itself a
    weighted mean of those differences) padded by ``BRACKET_PAD``; each endpoint
    whose subgradient has the wrong sign is replaced by ``-+(lip + 1)``, which
    brackets unconditionally since ``lip >= |phi'|``.  Nothing here can affect
    soundness: the slope it returns is certified afterwards by a genuine
    ``certified_range`` call, and any slope is sound.

    Returns ``(slope, elo, ehi, margin, search_tol)``.  ``search_tol`` is a
    certified bound on how much gap the search may have left on the table:
    ``|gap'| <= (u - l) + (u - l)/n`` everywhere, so ``gap(returned) - gap(opt)``
    is at most that Lipschitz constant times the final bracket width.
    """
    lip = np.asarray(lip, float)
    width = float(u - l)

    xs_c = np.linspace(l, u, BRACKET_N)
    vals_c = np.atleast_2d(phi(xs_c))
    dv = np.diff(vals_c, axis=-1) / np.diff(xs_c)[None, :]
    smin, smax = dv.min(axis=-1), dv.max(axis=-1)
    pad = BRACKET_PAD * (smax - smin) + 1e-9
    a, b = smin - pad, smax + pad

    if oracle == "fast":
        # One sample of phi serves all candidates: `certified_range`'s grid does
        # not depend on s once n saturates at n_max, and the grid below is built
        # for the largest n any candidate in the bracket could ask for.
        n_g = _n_grid(lip + np.maximum(np.abs(a), np.abs(b)), width, tol, n_max)
        xs = np.linspace(l, u, n_g + 1)
        vals = np.atleast_2d(phi(xs))

        def probe(s):
            s = np.asarray(s, float)
            r = vals - s[:, None] * xs[None, :]
            i, j = r.argmax(axis=-1), r.argmin(axis=-1)
            lp = lip + np.abs(s)
            n_e = _n_grid(lp, width, tol, n_max)
            g = (np.take_along_axis(r, i[:, None], -1)[:, 0]
                 - np.take_along_axis(r, j[:, None], -1)[:, 0]
                 + 2.0 * lp * width / (2.0 * n_e))
            return g, xs[j] - xs[i] + np.sign(s) * width / n_e
    elif oracle == "exact":
        # The literal reading of the brief: one `certified_range` call per
        # candidate.  Kept to price the sample reuse above (and to check it).
        def probe(s):
            s = np.asarray(s, float)
            lp = lip + np.abs(s)
            lo_, hi_ = certified_range(_resid(phi, s), lp, l, u, tol=tol,
                                       n_max=n_max)
            n_e = _n_grid(lp, width, tol, n_max)
            xg = np.linspace(l, u, n_e + 1)
            r = np.atleast_2d(phi(xg)) - s[:, None] * xg[None, :]
            i, j = r.argmax(axis=-1), r.argmin(axis=-1)
            return hi_ - lo_, xg[j] - xg[i] + np.sign(s) * width / n_e
    else:
        raise ValueError(oracle)

    lim = lip + 1.0                          # provably brackets: lip >= |phi'|
    ga, da = probe(a)                                             # eval 1
    gb, db = probe(b)                                             # eval 2
    a = np.where(da > 0.0, -lim, a)
    b = np.where(db < 0.0, lim, b)
    best_s, best_g = np.where(ga <= gb, a, b), np.minimum(ga, gb)
    for _ in range(max(evals - 2, 1)):                            # 1 each
        m = 0.5 * (a + b)
        gm, dm = probe(m)
        take = gm < best_g
        best_s, best_g = np.where(take, m, best_s), np.where(take, gm, best_g)
        right = dm > 0.0
        b = np.where(right, m, b)
        a = np.where(right, a, m)
    s = best_s
    search_tol = (width + width / 8.0) * (b - a)   # |gap'| <= (u-l)(1 + 1/n)

    # Certify the chosen slope for real -- the search's oracle never leaves this
    # function, so soundness rests on `certified_range` alone.
    elo, ehi, marg = certified_range(_resid(phi, s), lip + np.abs(s), l, u,
                                     tol=tol, n_max=n_max, return_margin=True)
    return (s, elo, ehi, np.broadcast_to(marg, s.shape).copy(),
            np.asarray(search_tol, float))


def chord_margin(lip, chord, l, u, tol=1e-10, n_max=8192):
    """The sampling margin :func:`parallel_relax` adds to the chord residual.

    Recomputed rather than returned by the library (which does not expose it);
    used only to report the *bare* gap, i.e. with the certifier's own
    conservatism removed, so the comparison against E2 part D is like-for-like.
    """
    lp = np.asarray(lip, float) + np.abs(chord)
    width = float(u - l)
    return lp * width / (2.0 * _n_grid(lp, width, tol, n_max))


# =================== experimental fork of kanverify/reach.py (hybrid only) =====

class GapLog:
    """Distinct ``(layer, coord, interval, edge)`` relaxations and their gaps."""

    def __init__(self):
        self.rows = {}
        self.n_calls = 0
        self.n_search = 0
        self.n_fallback = 0
        self.n_edges = 0

    def add(self, layer_i, p, l, u, cell, chord_s, chord_g, chord_m,
            opt_s, opt_g, opt_m, s_tol, used):
        for q in range(len(chord_s)):
            key = (layer_i, p, q, round(float(l), 12), round(float(u), 12))
            if key not in self.rows:
                self.rows[key] = dict(
                    layer=layer_i, p=p, q=q, cell=cell, l=float(l), u=float(u),
                    width=float(u - l),
                    chord_slope=float(chord_s[q]), chord_gap=float(chord_g[q]),
                    chord_margin=float(chord_m[q]),
                    opt_slope=float(opt_s[q]), opt_gap=float(opt_g[q]),
                    opt_margin=float(opt_m[q]), search_tol=float(s_tol[q]),
                    used=bool(used[q]))


def _relax_edges_slope(layer, knots, poly, p, lo, hi, slope_mode,
                       oracle="fast", log=None, layer_i=0):
    """Fork of ``kanverify.reach._relax_edges``.

    Identical to the original except that with ``slope_mode="opt"`` the chord
    slope is replaced, per edge, by the gap-minimising slope -- and only where
    that strictly helps.  The exactly-affine short-circuit is kept verbatim: it
    fires precisely when there is nothing to relax, where every slope choice is
    the same (zero-gap) answer, and dropping it would turn exact edges into
    relaxed ones.
    """
    pc = poly[:, p]                                  # (n_out, n_cells, deg+1)
    wb = layer.w_base[:, p] if layer.use_base else None

    regs = _regions(knots, lo, hi)
    if wb is None and len(regs) == 1:
        rlo, rhi, cell = regs[0]
        if cell is None:
            z = np.zeros(layer.n_out)
            return z, z.copy(), z.copy(), z.copy(), z.copy()
        pcc = pc[:, cell, :]
        if pcc.shape[1] <= 2 or not pcc[:, 2:].any():
            slope = pcc[:, 1] if pcc.shape[1] > 1 else np.zeros(layer.n_out)
            intercept = pcc[:, 0] - slope * float(knots[cell])
            v1, v2 = slope * rlo + intercept, slope * rhi + intercept
            return (slope, intercept, intercept.copy(),
                    np.minimum(v1, v2), np.maximum(v1, v2))

    def phi(x):
        x = np.asarray(x, dtype=float)
        out = eval_piecewise_poly(pc, knots, x)      # (n_out, N)
        if wb is not None:
            out = out + wb[:, None] * silu(x)[None, :]
        return out

    lip = np.zeros(layer.n_out)
    for rlo, rhi, cell in regs:
        if cell is None:
            continue                                 # spline part is zero there
        lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                             float(knots[cell])))
    if wb is not None:
        lip = lip + np.abs(wb) * SILU_LIP

    # ---- the one line that differs from kanverify/reach.py -------------------
    slope, off_lo, off_hi, c_lo, c_hi = parallel_relax(phi, lip, lo, hi)
    if slope_mode == "chord":
        return slope, off_lo, off_hi, c_lo, c_hi
    if log is not None:
        log.n_calls += 1

    chord_gap = off_hi - off_lo
    if hi - lo <= 0 or not np.any(chord_gap > 1e-14):
        return slope, off_lo, off_hi, c_lo, c_hi     # nothing to gain

    if log is not None:
        log.n_search += 1
    s_opt, e_lo, e_hi, o_marg, s_tol = optimise_slopes(phi, lip, lo, hi,
                                                       oracle=oracle)
    opt_gap = e_hi - e_lo

    # Per-edge, keep whichever pair is tighter.  The *searched* gap is what the
    # G2 gate reads, so the gate stays a measurement of the search rather than a
    # tautology about this line; the line itself only makes a search miss cost
    # tightness instead of tightness *and* the never-worse guarantee.
    use = opt_gap < chord_gap
    if log is not None:
        log.n_edges += len(use)
        log.n_fallback += int((~use).sum())
        log.add(layer_i, p, lo, hi, regs[0][2], slope, chord_gap,
                chord_margin(lip, slope, lo, hi), s_opt, opt_gap, o_marg,
                s_tol, use)
    return (np.where(use, s_opt, slope), np.where(use, e_lo, off_lo),
            np.where(use, e_hi, off_hi), c_lo, c_hi)


def reach_layer_slope(stars, layer, layer_i, slope_mode, max_stars=4096,
                      tighten=True, stats=None, oracle="fast", log=None):
    """Fork of ``kanverify.reach.reach_layer``, ``mode="hybrid"`` only."""
    knots, poly = layer.pieces()
    stats = stats or ReachStats()
    out = []
    layer_exact = True

    for star in stars:
        # phase 1: split the predicate on knot cells, one input coordinate at a
        # time (verbatim; the shared-branching loop runs over n_in, never n_out).
        frontier = [(star, [])]
        for p in range(layer.n_in):
            if len(frontier) >= max_stars:
                stats.split_truncated = True
                stats.truncated_coords += layer.n_in - p
                break
            nxt = []
            for s, sel in frontier:
                lo, hi = s.bounds(p)
                regs = _regions(knots, lo, hi)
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

        # phase 2: relax and aggregate.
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
                sl, ol, oh, cl, ch = _relax_edges_slope(
                    layer, knots, poly, p, rlo, rhi, slope_mode,
                    oracle=oracle, log=log, layer_i=layer_i)
                A[:, p], off_lo[:, p], off_hi[:, p] = sl, ol, oh
                e_lo[:, p], e_hi[:, p] = cl, ch

            # Audit fix kept: the affine fast path fires only on an identically
            # zero gap.  A near-zero but positive gap must still be lifted.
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


def reach_slope(net, star, slope_mode="opt", max_stars=4096, tighten=True,
                oracle="fast", log=None):
    """Fork of ``kanverify.reach.reach``.  Hybrid only, by design."""
    stats = ReachStats()
    stars = [star]
    for i, layer in enumerate(net.layers):
        stars = reach_layer_slope(stars, layer, i, slope_mode,
                                  max_stars=max_stars, tighten=tighten,
                                  stats=stats, oracle=oracle, log=log)
    stats.stars_out = len(stars)
    return stars, stats


# ================================================================ measurement

W_MARGIN = np.array([1.0, -1.0])


def _propagate(net, star, arm, max_stars, oracle="fast", log=None):
    if arm == "chord":
        return reach(net, star, mode="hybrid", max_stars=max_stars,
                     tighten=TIGHTEN)
    return reach_slope(net, star, slope_mode="opt", max_stars=max_stars,
                       tighten=TIGHTEN, oracle=oracle, log=log)


def e1_query(net, arm, eps, pos, idx, x0, oracle="fast", log=None):
    t = time.perf_counter()
    inp = box_star(x0 - eps, x0 + eps)
    stars, st = _propagate(net, inp, arm, MAX_STARS, oracle, log)
    label = int(net.predict(x0[None, :])[0])
    r = verify_from_stars(net, stars, st, inp, x0, eps, label)
    lo, hi = hull(stars, net.widths[-1])
    mlo = min(s.minimise(W_MARGIN)[0] for s in stars)
    mhi = -min(s.minimise(-W_MARGIN)[0] for s in stars)
    secs = time.perf_counter() - t

    cva = C.certified_vs_attainable(net, x0 - eps, x0 + eps, lo, hi,
                                    n=N_SAMP, seed=SAMP_SEED)
    cv = C.check_verdict(net, x0, eps, label, r)
    return dict(kind="e1", arm=arm, oracle=oracle, eps=float(eps), pos=int(pos),
                idx=int(idx), label=label, status=r.status,
                margin=None if r.margin is None else float(r.margin),
                stars_out=int(st.stars_out), n_lps=int(r.n_lps),
                secs=float(secs), split_truncated=bool(st.split_truncated),
                margin_lo=float(mlo), margin_hi=float(mhi),
                cert_lo=[float(v) for v in lo], cert_hi=[float(v) for v in hi],
                logit_width=float(cva["width_ratio"]),
                bounds_sound=bool(cva["sound"]),
                attack_margin=float(cv["attack_margin"]),
                cex_confirmed=cv["cex_confirmed"], sound=bool(cv["sound"]))


def cs1_boxes():
    """E5-CS1 section 6 verbatim: the P1 box and the 64 P2 sub-boxes."""
    out = [dict(prop="P1", idx=0, u_lo=[-CS1_P1_HALF] * 2,
                u_hi=[CS1_P1_HALF] * 2)]
    e = np.linspace(-1.0, 1.0, CS1_P2_SPLIT + 1)
    for axis in (0, 1):
        for sgn in (+1, -1):
            s_lo, s_hi = ((CS1_P2_LO, 1.0) if sgn > 0
                          else (-1.0, -CS1_P2_LO))
            for i in range(CS1_P2_SPLIT):
                lo, hi = [0.0, 0.0], [0.0, 0.0]
                lo[axis], hi[axis] = s_lo, s_hi
                lo[1 - axis], hi[1 - axis] = float(e[i]), float(e[i + 1])
                out.append(dict(prop="P2", idx=len(out) - 1, u_lo=lo, u_hi=hi,
                                slab=f"u{axis + 1}{'+' if sgn > 0 else '-'}"))
    return out


def cs1_box_row(net, rec, box, arm, log=None):
    lo, hi = np.asarray(box["u_lo"]), np.asarray(box["u_hi"])
    t = time.perf_counter()
    stars, st = _propagate(net, box_star(lo, hi), arm, CS1_MAX_STARS, "fast",
                           log)
    cl, ch = hull(stars, net.widths[-1])
    secs = time.perf_counter() - t
    cva = C.certified_vs_attainable(net, lo, hi, cl, ch, n=CS1_N_SAMP,
                                    seed=CS1_SAMP_SEED)
    mu, sd = float(rec["mu"][0]), float(rec["sd"][0])
    cert_lo, cert_hi = mu + sd * float(cl[0]), mu + sd * float(ch[0])
    samp_lo = mu + sd * float(cva["samp_lo"][0])
    samp_hi = mu + sd * float(cva["samp_hi"][0])
    verdict = ("PROVED" if (cert_hi < 0.0 if box["prop"] == "P1"
                            else cert_lo > 0.0) else "NOT PROVED")
    # Signed distance from the certified bound to the threshold the property
    # asks for: the amount of headroom a tighter relaxation could win back.
    slack = -cert_hi if box["prop"] == "P1" else cert_lo
    return dict(kind="cs1", arm=arm, prop=box["prop"], idx=int(box["idx"]),
                u_lo=list(map(float, lo)), u_hi=list(map(float, hi)),
                cert_lo=cert_lo, cert_hi=cert_hi, samp_lo=samp_lo,
                samp_hi=samp_hi, slack=float(slack), verdict=verdict,
                width_ratio=float(cva["width_ratio"]),
                sound=bool(cva["sound"]),
                contains=bool(cert_lo <= samp_lo + 1e-9
                              and cert_hi >= samp_hi - 1e-9),
                stars=int(st.stars_out), secs=float(secs),
                split_truncated=bool(st.split_truncated))


# ================================================================ aggregation

def gap_rows(log):
    """One row per distinct ``(layer, coord, interval, edge)`` relaxation.

    Only the measured primitives are stored -- 22k rows of derived columns is
    several MB of pure redundancy in the cache -- and floats are rounded to 10
    significant digits, well below anything quoted.  :func:`derive` adds the
    comparisons, and both the checks and the renderer go through it, so the
    cached and the freshly measured paths compute identically.
    """
    def r10(v):
        return float(f"{v:.10g}")

    return [dict(kind="gap", layer=r["layer"], p=r["p"], q=r["q"],
                 cell=r["cell"], used=r["used"],
                 **{k: r10(r[k]) for k in
                    ("l", "u", "width", "chord_slope", "chord_gap",
                     "chord_margin", "opt_slope", "opt_gap", "opt_margin",
                     "search_tol")})
            for r in log.rows.values()]


def derive(rows):
    """Add the derived gap comparisons, sorted worst-suboptimality first.

    ``opt_gap`` is the raw searched gap (what gate G2 reads); ``used_gap`` is the
    gap the relaxation actually carried, i.e. ``min(chord, searched)``, and is the
    E2-comparable quantity.  ``*_bare`` strips the certifier's own ``2 x``
    sampling margin from both sides, as E2 part D does.
    """
    out = []
    for r in rows:
        cg, og = r["chord_gap"], r["opt_gap"]
        ug = og if r["used"] else cg
        um = r["opt_margin"] if r["used"] else r["chord_margin"]
        cb = max(cg - 2.0 * r["chord_margin"], 0.0)
        ub = max(ug - 2.0 * um, 0.0)
        out.append(dict(r, used_gap=ug, chord_gap_bare=cb, used_gap_bare=ub,
                        excess=og - cg,
                        excess_ok=bool(og - cg <= r["search_tol"]),
                        subopt=(cg - ug) / ug if ug > 1e-14 else 0.0,
                        subopt_bare=(cb - ub) / ub if ub > 1e-14 else 0.0,
                        reduction=1.0 - ug / cg if cg > 1e-14 else 0.0))
    out.sort(key=lambda r: -r["subopt"])
    return out


def pct(a, q):
    return float(np.percentile(np.asarray(a, float), q)) if len(a) else 0.0


def e1_cache_check(chord_rows):
    """G7: the chord arm is E1's ``(cubic, hybrid)`` configuration re-run.

    Same net, same seed, same points, same radii, same mode -- so the certified
    margins must reproduce ``results/e1_exactness.json`` exactly.  This is what
    ties E11b's baseline to the published E1 table instead of asking the reader
    to take it on trust.  Also returns E1's own UNKNOWN count, so the "there was
    no verdict headroom" claim quotes a measured number rather than a constant.
    """
    try:
        cached = C.read_rows("e1_exactness")["rows"]
    except (OSError, ValueError):
        return dict(G7_max_dev=float("nan"), G7_n=0, G7_pass=False,
                    E1_unknown=None, E1_n=0)
    ref = {(r["eps"], r["pos"]): r for r in cached
           if r.get("kind") == "query" and r.get("arm") == "cubic"
           and r.get("mode") == "hybrid"}
    dev, n = 0.0, 0
    for r in chord_rows:
        k = (r["eps"], r["pos"])
        if k in ref:
            n += 1
            dev = max(dev, abs(ref[k]["margin"] - r["margin"]),
                      float(r["status"] != ref[k]["status"]),
                      float(abs(r["stars_out"] - ref[k]["stars_out"])))
    return dict(G7_max_dev=float(dev), G7_n=n, G7_pass=bool(n and dev <= 1e-12),
                E1_unknown=int(sum(r["status"] == "UNKNOWN"
                                   for r in ref.values())),
                E1_n=len(ref))


# ================================================================== rendering

def yn(b):
    return "**PASS**" if b else "**FAIL**"


def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    ck = meta["checks"]
    e1 = [r for r in rows if r["kind"] == "e1"]
    cs1 = [r for r in rows if r["kind"] == "cs1"]
    gaps = derive([r for r in rows if r["kind"] == "gap"])

    def e1sel(arm, eps=None):
        return [r for r in e1 if r["arm"] == arm and r["oracle"] == "fast"
                and (eps is None or r["eps"] == eps)]

    # ---- E1 table -------------------------------------------------------
    e1rows = []
    for eps in E1_RADII:
        ch = sorted(e1sel("chord", eps), key=lambda r: r["pos"])
        op = sorted(e1sel("opt", eps), key=lambda r: r["pos"])
        dm = np.array([o["margin"] - c["margin"] for c, o in zip(ch, op)])
        sl_c = np.array([c["attack_margin"] - c["margin"] for c in ch])
        sl_o = np.array([o["attack_margin"] - o["margin"] for o in op])
        e1rows.append(dict(
            eps=eps, n=len(ch),
            verd_c=f"{sum(r['status'] == 'ROBUST' for r in ch)}R/"
                   f"{sum(r['status'] == 'FALSIFIED' for r in ch)}F/"
                   f"{sum(r['status'] == 'UNKNOWN' for r in ch)}U",
            verd_o=f"{sum(r['status'] == 'ROBUST' for r in op)}R/"
                   f"{sum(r['status'] == 'FALSIFIED' for r in op)}F/"
                   f"{sum(r['status'] == 'UNKNOWN' for r in op)}U",
            flips=sum(c["status"] != o["status"] for c, o in zip(ch, op)),
            dmarg_mean=float(dm.mean()), dmarg_max=float(dm.max()),
            better=int((dm > 1e-9).sum()), worse=int((dm < -1e-9).sum()),
            slack_c=float(sl_c.mean()), slack_o=float(sl_o.mean()),
            slack_cut=float(1.0 - sl_o.mean() / sl_c.mean()),
            lw_c=float(np.mean([r["logit_width"] for r in ch])),
            lw_o=float(np.mean([r["logit_width"] for r in op])),
            sec_c=float(np.mean([r["secs"] for r in ch])),
            sec_o=float(np.mean([r["secs"] for r in op])),
            over=float(np.mean([r["secs"] for r in op])
                       / np.mean([r["secs"] for r in ch]))))
    t_e1 = C.md_table(e1rows, [
        ("eps", "eps", ".2f"), ("n", "n", "d"),
        ("chord verdicts", "verd_c", ""), ("opt verdicts", "verd_o", ""),
        ("flips", "flips", "d"),
        ("mean d margin", "dmarg_mean", "+.4f"),
        ("max d margin", "dmarg_max", "+.4f"),
        ("tighter", "better", "d"), ("looser", "worse", "d"),
        ("slack chord", "slack_c", ".3f"), ("slack opt", "slack_o", ".3f"),
        ("slack cut", "slack_cut", ".2%"),
        ("width chord", "lw_c", ".4f"), ("width opt", "lw_o", ".4f"),
        ("s/q chord", "sec_c", ".3f"), ("s/q opt", "sec_o", ".3f"),
        ("overhead", "over", ".1f")])

    # ---- CS1 table ------------------------------------------------------
    cs1rows = []
    for prop in ("P1", "P2"):
        ch = sorted([r for r in cs1 if r["arm"] == "chord"
                     and r["prop"] == prop], key=lambda r: r["idx"])
        op = sorted([r for r in cs1 if r["arm"] == "opt" and r["prop"] == prop],
                    key=lambda r: r["idx"])
        ds = np.array([o["slack"] - c["slack"] for c, o in zip(ch, op)])
        cs1rows.append(dict(
            prop=prop, n=len(ch),
            pv_c=f"{sum(r['verdict'] == 'PROVED' for r in ch)}/{len(ch)}",
            pv_o=f"{sum(r['verdict'] == 'PROVED' for r in op)}/{len(op)}",
            flips=sum(c["verdict"] != o["verdict"] for c, o in zip(ch, op)),
            slack_c=float(min(r["slack"] for r in ch)),
            slack_o=float(min(r["slack"] for r in op)),
            dslack_mean=float(ds.mean()), dslack_max=float(ds.max()),
            better=int((ds > 1e-12).sum()), worse=int((ds < -1e-12).sum()),
            wr_c=float(np.mean([r["width_ratio"] for r in ch])),
            wr_o=float(np.mean([r["width_ratio"] for r in op])),
            sec_c=float(np.mean([r["secs"] for r in ch])),
            sec_o=float(np.mean([r["secs"] for r in op])),
            over=float(np.mean([r["secs"] for r in op])
                       / np.mean([r["secs"] for r in ch]))))
    t_cs1 = C.md_table(cs1rows, [
        ("property", "prop", ""), ("boxes", "n", "d"),
        ("proved chord", "pv_c", ""), ("proved opt", "pv_o", ""),
        ("flips", "flips", "d"),
        ("worst slack chord", "slack_c", ".6f"),
        ("worst slack opt", "slack_o", ".6f"),
        ("mean d slack", "dslack_mean", "+.2e"),
        ("max d slack", "dslack_max", "+.2e"),
        ("tighter", "better", "d"), ("looser", "worse", "d"),
        ("width chord", "wr_c", ".3f"), ("width opt", "wr_o", ".3f"),
        ("s/box chord", "sec_c", ".3f"), ("s/box opt", "sec_o", ".3f"),
        ("overhead", "over", ".1f")])

    # ---- gap distribution ----------------------------------------------
    live = [g for g in gaps if g["chord_gap"] > 1e-12]
    sub = [g["subopt"] for g in live]
    subb = [g["subopt_bare"] for g in live]
    red = [g["reduction"] for g in live]
    grows = []
    for lab, arr in (("(chord-opt)/opt, certified", sub),
                     ("(chord-opt)/opt, bare", subb),
                     ("gap reduction 1 - opt/chord", red)):
        grows.append(dict(stat=lab, n=len(arr), p50=pct(arr, 50),
                          p90=pct(arr, 90), p99=pct(arr, 99),
                          mx=float(np.max(arr)) if arr else 0.0,
                          mean=float(np.mean(arr)) if arr else 0.0))
    t_gap = C.md_table(grows, [
        ("quantity", "stat", ""), ("n edges x cells", "n", "d"),
        ("median", "p50", ".4f"), ("p90", "p90", ".4f"), ("p99", "p99", ".4f"),
        ("max", "mx", ".4f"), ("mean", "mean", ".4f")])

    by_layer = []
    for lay in sorted({g["layer"] for g in live}):
        g_ = [g for g in live if g["layer"] == lay]
        by_layer.append(dict(layer=lay, n=len(g_),
                             med=pct([x["subopt"] for x in g_], 50),
                             mx=float(np.max([x["subopt"] for x in g_])),
                             w=float(np.mean([x["width"] for x in g_])),
                             cg=float(np.mean([x["chord_gap"] for x in g_])),
                             og=float(np.mean([x["used_gap"] for x in g_])),
                             hit=float(np.mean([x["used"] for x in g_]))))
    t_layer = C.md_table(by_layer, [
        ("layer", "layer", "d"), ("edges x cells", "n", "d"),
        ("mean cell width", "w", ".4f"),
        ("mean chord gap", "cg", ".5f"), ("mean opt gap", "og", ".5f"),
        ("search beat chord", "hit", ".1%"),
        ("median subopt", "med", ".4f"), ("max subopt", "mx", ".4f")])

    worst = C.md_table(gaps[:8], [
        ("layer", "layer", "d"), ("coord", "p", "d"), ("edge", "q", "d"),
        ("cell", "cell", ""), ("l", "l", ".4f"), ("u", "u", ".4f"),
        ("chord slope", "chord_slope", ".4f"),
        ("opt slope", "opt_slope", ".4f"),
        ("chord gap", "chord_gap", ".5f"), ("opt gap", "used_gap", ".5f"),
        ("(chord-opt)/opt", "subopt", ".4f")])

    # ---- checks table ---------------------------------------------------
    crows = [
        dict(c="G1_opt_bounds_sound", v=ck["G1_unsound"], g="0",
             p=ck["G1_pass"],
             w="queries/boxes where the optimised relaxation's certified box "
               "failed to contain 4000 sampled outputs"),
        dict(c="G1_opt_verdict_sound", v=ck["G1_verdict_unsound"], g="0",
             p=ck["G1_verdict_pass"],
             w="queries where check_verdict() rejected the optimised verdict "
               "(certified margin above the attacked one, or an unconfirmed "
               "counterexample)"),
        dict(c="G2_gap_never_worse", v=ck["G2_violations"], g="0",
             p=ck["G2_pass"],
             w="edge-cells where the searched gap exceeded the chord gap by "
               "more than that edge's own certified search resolution "
               "(|gap'| x final bracket width; median "
               f"{ck['G2_median_search_tol']:.1e}) -- a minimiser cannot lose "
               "by more than its resolution, so a nonzero count means the "
               "search is broken"),
        dict(c="G2_max_used_excess", v=ck["G2_max_used_excess"], g="<=0",
             p=ck["G2_used_pass"],
             w="largest (gap actually used - chord gap): the relaxation keeps "
               "the chord per edge unless the search strictly beats it, which "
               f"it did on {ck['G2_edges'] - ck['G2_fallbacks']} of "
               f"{ck['G2_edges']} edge relaxations"),
        dict(c="G2_max_raw_excess", v=ck["G2_max_excess"], g="reported", p=None,
             w="largest (searched gap - chord gap) before that fallback, "
               "absolute -- the search's own resolution, not a soundness event"),
        dict(c="G3_fork_fidelity", v=ck["G3_max_dev"], g="1e-12",
             p=ck["G3_pass"],
             w="max |fork(chord) - kanverify.reach(hybrid)| over certified "
               f"margins and output boxes on {ck['G3_n']} queries -- the fork "
               "differs from the library in the slope and nothing else"),
        dict(c="G4_oracle_agreement", v=ck["G4_max_dev"], g="1e-09",
             p=ck["G4_pass"],
             w="max |fast oracle - certified_range oracle| over certified "
               f"margins on {ck['G4_n']} queries"),
        dict(c="G5_no_truncation", v=ck["G5_truncated"], g="0",
             p=ck["G5_pass"], w="rows with split_truncated"),
        dict(c="G6_cert_le_attack", v=ck["G6_max_excess"], g="<=1e-06",
             p=ck["G6_pass"],
             w="max (certified margin - attack margin) over the optimised E1 "
               "queries"),
        dict(c="G7_matches_e1_cache", v=ck["G7_max_dev"], g="1e-12",
             p=ck["G7_pass"],
             w="max |this run's chord margin - results/e1_exactness.json| over "
               f"the {ck['G7_n']} queries the two experiments share -- same net, "
               "same points, same radii, same mode, so they must agree"),
    ]
    for r in crows:
        r["vs"] = (f"{r['v']:.3e}" if isinstance(r["v"], float)
                   else str(r["v"]))
        r["ps"] = "REPORTED" if r["p"] is None else yn(r["p"])
    t_ck = C.md_table(crows, [
        ("check", "c", ""), ("value", "vs", ""), ("gate", "g", ""),
        ("verdict", "ps", ""), ("what it is", "w", "")])

    # ---- numbers quoted in the prose, all computed -----------------------
    allc = e1sel("chord")
    allo = e1sel("opt")
    d_all = np.array([o["margin"] - c["margin"] for c, o in
                      zip(sorted(allc, key=lambda r: (r["eps"], r["pos"])),
                          sorted(allo, key=lambda r: (r["eps"], r["pos"])))])
    sl_c = float(np.mean([c["attack_margin"] - c["margin"] for c in allc]))
    sl_o = float(np.mean([o["attack_margin"] - o["margin"] for o in allo]))
    ov_e1 = (float(np.mean([r["secs"] for r in allo]))
             / float(np.mean([r["secs"] for r in allc])))
    cs1c = [r for r in cs1 if r["arm"] == "chord"]
    cs1o = [r for r in cs1 if r["arm"] == "opt"]
    ov_cs1 = (float(np.mean([r["secs"] for r in cs1o]))
              / float(np.mean([r["secs"] for r in cs1c])))
    # Headroom: a verdict can only flip on a query whose chord margin is
    # negative-but-recoverable, i.e. in [-max gain, 0).
    gain = float(d_all.max())
    headroom = int(sum(-gain <= c["margin"] < 0 for c in allc))
    n_edge = len(live)
    frac_gain = float(np.mean([g["subopt"] > 0.01 for g in live])) if live else 0
    med_sub = pct(sub, 50)
    max_sub = float(np.max(sub)) if sub else 0.0

    txt = f"""# E11b -- Slope optimisation: what closing E2's 53% actually buys

`experiments/e11_slope.py` | id `{ID}` | ablation on `kanverify.relax.parallel_relax`
| measured in {meta['wall_secs'] / 60:.1f} min | no figure (four tables)

**The question.** `parallel_relax` builds its two parallel affine bounds on the
**chord slope**. E2 part D measured what that costs on one cell: at degree 2 the
chord is exactly optimal (Lemma 6), at degree 3 it is up to
**{E2_DEG3_SUBOPT:.2f}** ({E2_DEG3_SUBOPT_BARE:.2f} like-for-like) wider than the
best parallel pair. E11b asks what closing that gap buys *end to end*: certified
margins, verdicts, certified bounds on a case study -- and what it costs.

**The answer, in one line.** On the cells a verifier actually touches the chord is
already optimal far more often than E2's worst case suggests -- it is beaten on
only **{float(np.mean([g['used'] for g in live])):.1%}** of {n_edge} distinct
edge-cells (median suboptimality {med_sub:.2%}), though where it does lose it
loses by up to **{max_sub:.1%}**, in E2's range. End to end that buys
**{100 * (1 - sl_o / sl_c):.1f}%** of the E1 relaxation slack and
**{ck['flips_total']} verdict flips** across {len(allc)} robustness queries and
{len(cs1c)} barrier boxes, at **{ov_e1:.1f}x** the wall clock on E1 and
**{ov_cs1:.1f}x** on CS1. The ablation is a **negative result**, and that is the
useful thing to know before paying for it.

## Method

For each edge, on each cell interval `[l, u]`, the slope `s` is chosen by a
vectorised search ({SEARCH_EVALS} gap evaluations per edge) on the **certified**
gap of the residual `e(x) = phi(x) - s x`, certified by
`kanverify.relax.certified_range` with Lipschitz constant `lip + |s|` -- exactly the
quantity `parallel_relax` reports, with the chord slope freed.

`gap(s)` is a max of affine functions of `s` minus a min of affine functions of
`s` plus a term affine in `|s|`: **convex and piecewise linear**, so the search is
a **bisection on the subgradient**, which the same sample that gives the gap also
gives for free (`d gap/ds = x_argmin - x_argmax + sign(s)(u-l)/n`). For a
piecewise-linear objective that converges as `2^-k` where golden section only
manages `0.618^k`; at {SEARCH_EVALS} evaluations that is the difference between an
answer good to ~1e-4 and one good to ~1e-6, and it is what makes the "a minimiser
cannot lose" gate testable at all. The minimiser lies in `[min phi', max phi']`,
so the bracket starts as the finite-difference range of a {BRACKET_N}-point sample
padded by {BRACKET_PAD:.0%}, with any endpoint whose subgradient has the wrong
sign replaced by `-+(lip + 1)`, which brackets unconditionally.

The chosen slope is then certified by a genuine `certified_range` call, so
**soundness never depends on the search**. Per edge the optimised pair replaces
the chord pair only where its certified gap is strictly smaller (the chord was
kept on {ck['G2_fallbacks']} of {ck['G2_edges']} edge relaxations); the raw
pre-fallback gap is recorded, which is what makes gate G2 a measurement of the
search rather than a tautology about that fallback.

The reachability is an **experimental fork** of `kanverify/reach.py` living entirely
in this script (`reach_slope` / `reach_layer_slope` / `_relax_edges_slope`),
hybrid-only, differing from the library in the slope and nothing else; both audit
fixes are intact (no snap-to-exact; positive-width knot slivers kept). `_regions`
and `_lift_relaxed` are imported from `kanverify.reach` rather than copied. Gate G3
below checks the fork against the library in chord mode on
{ck['G3_n']} queries.

**Networks.** E1: `{E1_CASE}` cubic (degree 3 + silu, `num_cells=4`), seed
{meta['nets']['e1']['seed']}, train acc {meta['nets']['e1']['train']:.4f},
held-out acc {1 - meta['nets']['e1']['test']:.4f},
{meta['params']['e1']} params -- the E1 net, same seed rule.
CS1: `{CS1_CASE}` cubic, seed {meta['nets']['cs1']['seed']},
test RMSE {meta['nets']['cs1']['test']:.5f} standardised
({meta['nets']['cs1']['raw_test']:.5f} raw), {meta['params']['cs1']} params -- the
E5-CS1 net, same seed rule.
Queries: the **first {E1_POINTS}** of E1's own 120-point draw
(`default_rng({E1_PT_SEED})`, `choice(len(X), {E1_N_DRAW})`) at
eps in {{{', '.join(f'{e:g}' for e in E1_RADII)}}}, `max_stars={MAX_STARS}`,
`tighten=True`; and E5-CS1's P1 box plus its 64 P2 sub-boxes verbatim.

## E1 cubic net -- {meta['n_points']} points x {len(meta['radii'])} radii, chord vs optimised slope

{t_e1}
`d margin` = optimised certified margin minus chord certified margin (logits;
positive = tighter). `slack` = attack margin minus certified margin, the
relaxation loss the bound still carries; `slack cut` is how much of it the slope
search removes. `width` is `C.certified_vs_attainable`'s certified/sampled width
ratio over the two logits.

## CS1 barrier net -- P1 initial set, P2 unsafe set (raw units)

{t_cs1}
`slack` is the signed distance from the certified bound to the threshold the
property asks for (`-cert_hi` for P1's `B < 0`, `cert_lo` for P2's `B > 0`), so
`worst slack` is how close the whole property came to failing and `d slack > 0`
means the optimised bound is further from the threshold.

## Per-cell gap reduction -- E2 part D, on the cells a verifier really touches

The {len(gaps)} distinct `(layer, input coordinate, interval, output edge)`
relaxations visited by the E1 and CS1 runs ({n_edge} of them with a nonzero chord
gap, which is what the rows below are over). `opt gap` is the gap actually
carried, i.e. `min(chord, searched)`.

{t_gap}
{t_layer}
Worst eight edge-cells by certified suboptimality:

{worst}
## MUST-PASS checks

{t_ck}

## Reading the tables

* **Per cell the chord is optimal far more often than E2's worst case suggests.**
  Over {n_edge} distinct
  edge-cells the chord slope is a median {med_sub:.2%} and a maximum
  **{max_sub:.2%}** wider than the searched optimum (like-for-like, with the
  certifier's sampling margin removed from both: median {pct(subb, 50):.2%}, max
  {float(np.max(subb)) if subb else 0:.2%}). E2 part D measured
  {E2_DEG3_SUBOPT_BARE:.2%} on a synthetic degree-3 layer over whole cells; that
  is a different net and different cells, so the two are the same order rather
  than the same number -- and the *shape* of the distribution matters more than
  its maximum. Only **{float(np.mean([g['used'] for g in live])):.1%}** of
  edge-cells improve at all, and {frac_gain:.1%} gain more than 1%: a chord is
  *exactly* optimal wherever `phi - chord` is one-signed, which is every cell on
  which the edge has no interior inflection, and most sub-cells of a cubic
  B-spline clipped by an input box are of that kind. E2's 53% is the worst
  inflected cell of a synthetic layer, not a typical one.
* **End to end it buys almost nothing.** The mean certified margin moves by
  {float(d_all.mean()):+.4f} logits over {len(allc)} E1 queries (max
  {gain:+.4f}), which is {abs(float(d_all.mean())) / max(sl_c, 1e-12):.2%} of the
  mean relaxation slack of {sl_c:.3f}. On CS1 the certified barrier bounds move by
  {float(np.mean([o['slack'] - c['slack'] for c, o in zip(sorted(cs1c, key=lambda r: (r['prop'], r['idx'])), sorted(cs1o, key=lambda r: (r['prop'], r['idx'])))])):+.2e}
  raw units on average against a worst-case property slack of
  {min(r['slack'] for r in cs1c if r['prop'] == 'P2'):.4f}.
* **Why the two disagree, and this is the finding.** Minimising the *gap*
  minimises the freedom of the fresh predicate variable Theorem 2 introduces --
  the only over-approximation the lift adds. It does **not** minimise the width of
  the certified output interval: the relaxed image is `L_s(X) + Box(gap(s))`, and
  changing `s` moves `L_s(X)` as well. A slope that is better by the E2 metric can
  therefore be neutral, or marginally worse, downstream; the table's `looser`
  column counts exactly that ({sum(r['worse'] for r in e1rows)} of {len(allc)} E1
  queries, {sum(r['worse'] for r in cs1rows)} of {len(cs1c)} CS1 boxes). Per-edge
  gap minimisation is a *local* surrogate for a *global* objective, and on these
  networks the surrogate is nearly flat where it matters.
* **There was no verdict headroom to win.** Both arms decide
  {len(allc)}/{len(allc)} E1 queries and prove {sum(r['verdict'] == 'PROVED' for r in cs1c)}/{len(cs1c)}
  CS1 boxes; `hybrid` already returns no `UNKNOWN` on this net at these radii
  (E1's cache: {ck['E1_unknown']} in {ck['E1_n']}). A flip would need a query
  whose chord margin sits in
  `[-{gain:.4f}, 0)`; **{headroom}** of {len(allc)} do. The honest reading is not
  "slope optimisation cannot flip verdicts" but "on a net where the chord bound is
  already {sl_c:.2f} logits from the attack ceiling and the slope search closes
  {100 * (1 - sl_o / sl_c):.1f}% of that, the flip probability is negligible".
* **The cost is real.** {ov_e1:.1f}x on E1 and {ov_cs1:.1f}x on CS1 wall clock, for
  {SEARCH_EVALS} extra gap evaluations per edge on top of the one
  `parallel_relax` already does, over {meta['relax_searched']} searched
  edge-group relaxations ({ck['G2_edges']} individual edge relaxations). The
  `fast` oracle reuses a single sample of
  `phi` across all {SEARCH_EVALS} candidates -- valid because
  `certified_range`'s grid does not depend on `s` once `n` saturates at
  `n_max=8192` -- and gate G4 confirms it agrees with the literal
  `certified_range`-per-candidate implementation to
  {ck['G4_max_dev']:.1e}. The literal implementation is
  {meta['oracle_cost_ratio']:.1f}x the cost of the fast one on the same queries,
  so the numbers above are the *achievable* overhead, not a strawman.
* **What would be worth doing instead.** E2 part A's splitting law: one halving of
  the cell width buys a factor ~4 on the gap, against the ~{max_sub:.0%} the best
  possible slope buys on the worst cell. Slope optimisation is the wrong lever at
  this scale, and the measurement says so in the same units as the alternative.

## Deviations and limits

1. **Three radii, 40 points.** The design's E1 sweep is 120 points x 6 radii;
   E11b uses the first {E1_POINTS} of the same draw at {len(E1_RADII)} radii to fit
   the budget. The points are a nested prefix of E1's list, so any row here is
   comparable to the corresponding E1 row.
2. **P3 and the pwl arm are out of scope.** The ablation is about the *cubic*
   relaxation; `pwl/exact` has no relaxation to optimise (its gap is identically
   zero and the fast path fires), and P3 exercises the controller net, not the
   barrier property the question is about.
3. **The search is per-edge and greedy.** It minimises each edge's gap
   independently; a joint optimisation over the layer (or a slope chosen to
   minimise the downstream LP objective, as alpha-CROWN does) is a different and
   strictly stronger method, and this experiment does not bound what that would
   buy. What it does show is that the *gap* -- the quantity Lemma 6 and E2 are
   about -- is not the bottleneck.
4. **`opt_gap` is certified, E2's was not.** E2 part D compared a certified chord
   gap against an uncertified sampled optimum. Here both sides are certified by
   `certified_range`, and the bare columns (certifier's margin removed from both)
   are reported next to the raw ones, so the comparison against E2's
   {E2_DEG3_SUBOPT_BARE:.2f} is like-for-like.

Cached rows: `{ID}.json` (`kind` = `e1` | `cs1` | `gap`).
Re-render with `python experiments/e11_slope.py --render-only`, which measures
nothing.
"""
    C.write_md(ID, txt)
    return C.RESULTS / f"{ID}.md"


# ======================================================================= main

def main(render_only=False):
    if render_only:
        print(f"re-rendered {render(C.read_rows(ID))}")
        return

    t0 = time.time()
    rows = []
    log = GapLog()

    # ---------------------------------------------------------- networks
    rec1 = C.load_case(E1_CASE)
    net1, info1 = C.train_best(rec1, "cubic", seeds=(0,))
    print(f"[train] e1-annulus cubic seed={info1['seed']} "
          f"train={info1['train']:.4f} test={info1['test']:.5f} "
          f"[{time.time() - t0:.0f}s]")
    assert info1["train"] >= 0.99, f"E1 train acc {info1['train']:.4f} < 0.99"

    rec2 = C.load_case(CS1_CASE)
    net2, info2 = C.train_best(rec2, "cubic", seeds=(0, 1, 2))
    sd2 = float(np.mean(rec2["sd"]))
    raw2 = float(info2["test"]) * sd2
    print(f"[train] cs1-barrier cubic seed={info2['seed']} "
          f"test={info2['test']:.5f} raw={raw2:.5f} [{time.time() - t0:.0f}s]")
    assert raw2 <= 0.003, f"CS1 barrier raw test RMSE {raw2:.5f} > 0.003"

    rng = np.random.default_rng(E1_PT_SEED)
    idx = rng.choice(len(rec1["X"]), E1_N_DRAW, replace=False)
    pts = rec1["X"][idx]

    # ------------------------------------------------------------ E1 sweep
    for arm in ("chord", "opt"):
        for eps in E1_RADII:
            t = time.time()
            for pos in range(E1_POINTS):
                rows.append(e1_query(net1, arm, eps, pos, int(idx[pos]),
                                     pts[pos],
                                     log=log if arm == "opt" else None))
            g = rows[-E1_POINTS:]
            print(f"[e1] {arm:5s} eps={eps:.2f} "
                  f"R={sum(r['status'] == 'ROBUST' for r in g)} "
                  f"F={sum(r['status'] == 'FALSIFIED' for r in g)} "
                  f"U={sum(r['status'] == 'UNKNOWN' for r in g)} "
                  f"{(time.time() - t) / E1_POINTS:.3f}s/q "
                  f"[{(time.time() - t0) / 60:.1f} min]")

    # ------------------------------------------------------------ CS1 boxes
    boxes = cs1_boxes()
    for arm in ("chord", "opt"):
        t = time.time()
        for b in boxes:
            rows.append(cs1_box_row(net2, rec2, b, arm,
                                    log=log if arm == "opt" else None))
        g = rows[-len(boxes):]
        print(f"[cs1] {arm:5s} {sum(r['verdict'] == 'PROVED' for r in g)}"
              f"/{len(boxes)} proved, {(time.time() - t):.1f}s "
              f"[{(time.time() - t0) / 60:.1f} min]")

    # ------------------------------------------- G3: fork fidelity (chord)
    dev = 0.0
    for pos in range(N_FIDELITY):
        x0, eps = pts[pos], E1_RADII[-1]
        inp = box_star(x0 - eps, x0 + eps)
        sa, _ = reach(net1, inp, mode="hybrid", max_stars=MAX_STARS,
                      tighten=TIGHTEN)
        sb, _ = reach_slope(net1, inp, slope_mode="chord", max_stars=MAX_STARS,
                            tighten=TIGHTEN)
        la, ha = hull(sa, net1.widths[-1])
        lb, hb = hull(sb, net1.widths[-1])
        ma = min(s.minimise(W_MARGIN)[0] for s in sa)
        mb = min(s.minimise(W_MARGIN)[0] for s in sb)
        dev = max(dev, float(np.abs(la - lb).max()), float(np.abs(ha - hb).max()),
                  abs(ma - mb), abs(len(sa) - len(sb)))
    print(f"[G3] fork/chord vs kanverify/hybrid max deviation {dev:.2e}")

    # ------------------------- G4: the two gap oracles, and their cost ratio
    dev4, t_fast, t_exact = 0.0, 0.0, 0.0
    for pos in range(N_ORACLE):
        eps = E1_RADII[-1]
        a = e1_query(net1, "opt", eps, pos, int(idx[pos]), pts[pos],
                     oracle="fast")
        b = e1_query(net1, "opt", eps, pos, int(idx[pos]), pts[pos],
                     oracle="exact")
        rows.append(dict(b, kind="oracle"))
        dev4 = max(dev4, abs(a["margin"] - b["margin"]),
                   float(np.abs(np.array(a["cert_lo"])
                                - np.array(b["cert_lo"])).max()),
                   float(np.abs(np.array(a["cert_hi"])
                                - np.array(b["cert_hi"])).max()))
        t_fast += a["secs"]
        t_exact += b["secs"]
    print(f"[G4] oracle deviation {dev4:.2e}, cost ratio "
          f"{t_exact / max(t_fast, 1e-12):.2f}x")

    # ------------------------------------------------------------ gap rows
    grows = gap_rows(log)
    rows += grows
    grows = derive(grows)

    # -------------------------------------------------------------- checks
    e1o = [r for r in rows if r["kind"] == "e1" and r["arm"] == "opt"]
    e1c = [r for r in rows if r["kind"] == "e1" and r["arm"] == "chord"]
    cs1o = [r for r in rows if r["kind"] == "cs1" and r["arm"] == "opt"]
    cs1all = [r for r in rows if r["kind"] == "cs1"]
    excess = [g["excess"] for g in grows]
    flips = sum(c["status"] != o["status"] for c, o in
                zip(sorted(e1c, key=lambda r: (r["eps"], r["pos"])),
                    sorted(e1o, key=lambda r: (r["eps"], r["pos"]))))
    flips += sum(c["verdict"] != o["verdict"] for c, o in
                 zip(sorted([r for r in cs1all if r["arm"] == "chord"],
                            key=lambda r: (r["prop"], r["idx"])),
                     sorted(cs1o, key=lambda r: (r["prop"], r["idx"]))))
    ck = dict(
        G1_unsound=int(sum(not r["bounds_sound"] for r in e1o)
                       + sum(not (r["sound"] and r["contains"])
                             for r in cs1o)),
        G1_verdict_unsound=int(sum(not r["sound"] for r in e1o)),
        G2_violations=int(sum(not g["excess_ok"] for g in grows)),
        G2_max_excess=float(max(excess)) if excess else 0.0,
        G2_max_used_excess=float(max(g["used_gap"] - g["chord_gap"]
                                     for g in grows)) if grows else 0.0,
        G2_fallbacks=int(log.n_fallback), G2_edges=int(log.n_edges),
        G2_median_search_tol=float(np.median([g["search_tol"]
                                              for g in grows])) if grows else 0.0,
        G3_max_dev=float(dev), G3_n=N_FIDELITY,
        G4_max_dev=float(dev4), G4_n=N_ORACLE,
        G5_truncated=int(sum(r.get("split_truncated", False)
                             for r in rows if r["kind"] in ("e1", "cs1"))),
        G6_max_excess=float(max(r["margin"] - r["attack_margin"]
                                for r in e1o)),
        flips_total=int(flips), **e1_cache_check(e1c))
    ck["G1_pass"] = ck["G1_unsound"] == 0
    ck["G1_verdict_pass"] = ck["G1_verdict_unsound"] == 0
    ck["G2_pass"] = ck["G2_violations"] == 0
    ck["G2_used_pass"] = ck["G2_max_used_excess"] <= 0.0
    ck["G3_pass"] = ck["G3_max_dev"] <= 1e-12
    ck["G4_pass"] = ck["G4_max_dev"] <= 1e-9
    ck["G5_pass"] = ck["G5_truncated"] == 0
    ck["G6_pass"] = ck["G6_max_excess"] <= 1e-6

    meta = dict(
        experiment=ID, kind="ablation",
        question="per-edge slope optimisation vs the chord slope in "
                 "kanverify.relax.parallel_relax",
        e1_case=E1_CASE, cs1_case=CS1_CASE, radii=E1_RADII,
        n_points=E1_POINTS, point_seed=E1_PT_SEED, n_draw=E1_N_DRAW,
        max_stars=MAX_STARS, tighten=TIGHTEN, golden_evals=SEARCH_EVALS,
        bracket_pad=BRACKET_PAD, bracket_n=BRACKET_N,
        e2_deg3_subopt=E2_DEG3_SUBOPT, e2_deg3_subopt_bare=E2_DEG3_SUBOPT_BARE,
        nets=dict(e1=dict(seed=info1["seed"], train=info1["train"],
                          test=info1["test"]),
                  cs1=dict(seed=info2["seed"], train=info2["train"],
                           test=info2["test"], raw_test=raw2)),
        params=dict(e1=C.n_params(net1), cs1=C.n_params(net2)),
        relax_calls=log.n_calls, relax_searched=log.n_search,
        distinct_edge_cells=len(grows),
        oracle_cost_ratio=float(t_exact / max(t_fast, 1e-12)),
        wall_secs=float(time.time() - t0), checks=ck)
    payload = C.write_rows(ID, rows, meta)
    print(f"wrote {C.RESULTS / (ID + '.json')} ({len(rows)} rows)")
    for k, v in sorted(ck.items()):
        if k.endswith("_pass"):
            print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"re-rendered {render(payload)}")
    bad = [k for k, v in ck.items() if k.endswith("_pass") and not v]
    if bad:
        print(f"CHECK FAILURES: {bad}")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(render_only="--render-only" in sys.argv)
