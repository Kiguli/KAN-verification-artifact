"""Star-set reachability for KAN layers.

The MLP recipe and why it does not port
---------------------------------------
For ``ReLU(Wx + b)`` the star algorithm is: apply the affine map exactly, then
for each of the ``n_out`` post-affine coordinates split the predicate on the
sign of that coordinate.  Nonlinearity count = layer *width*; each split is one
halfspace; the splitting directions are arbitrary rows of ``WV``.

A KAN layer ``z_q = sum_p phi_{q,p}(x_p)`` inverts all three:

1. the nonlinearity comes **first** and there are ``n_in * n_out`` of them, one
   per edge -- quadratically many in the layer's width, not linearly;
2. each ``phi`` is piecewise polynomial with ``G + 2k`` pieces, so a case split
   is ``(G + 2k + 2)``-way (counting the two zero tails) and each case is a
   *two-sided* box constraint, not a halfspace;
3. the aggregation is a fixed 0/1 sum, exactly representable, so it is free.

Point 1 looks fatal.  It is not, and the reason is the one structural gift the
architecture gives back:

    **Lemma (shared branching).**  All ``n_out`` edge functions leaving input
    coordinate ``p`` are functions of the *same scalar* ``x_p``.  The piecewise
    structure of the whole layer is therefore the product of ``n_in``
    one-dimensional knot partitions -- it does **not** depend on ``n_out``.

So the branching factor of exact reachability is ``prod_p (G_p + 2k + 2)``,
driven by the layer's *input* width and grid resolution only; a wider output
costs nothing in case splits.  Contrast a ReLU layer, whose ``2**n_out`` splits
are driven by its output width.  Concretely: this module splits over ``p`` in
``range(n_in)`` and never over ``q``.

The partition is also **axis-aligned in the layer's input space** and known
*before* looking at the weights -- the knots are a fixed hyperparameter.  A
ReLU network's partition boundaries are learned and must be discovered.

Modes
-----
``exact``
    Split on knot cells and apply the resulting affine map.  Sound **and
    complete**, valid only when every edge is affine on every cell, i.e.
    ``degree == 1`` and ``use_base == False``.
``hybrid`` (default)
    Split on knot cells, then relax each edge inside its cell.  Degenerates to
    ``exact`` automatically when the relaxation turns out to be exact, with no
    special-casing.
``approx``
    No splitting: relax each edge over the whole reachable range of its input
    coordinate, spanning many cells.  One star out per star in; the cheap
    baseline.
"""

import numpy as np

from .relax import SILU_LIP, parallel_relax, poly_lipschitz, silu
from .spline import eval_piecewise_poly
from .star import Star

__all__ = ["ReachStats", "reach_layer", "reach"]

_TOL = 1e-12


class ReachStats:
    """Bookkeeping for one reachability run, including anything truncated."""

    def __init__(self):
        self.stars_out = 0
        self.split_truncated = False
        self.truncated_coords = 0
        self.per_layer = []
        self.exact_layers = []

    @property
    def exact(self):
        """True iff every layer was propagated without any relaxation."""
        return bool(self.exact_layers) and all(self.exact_layers)

    def __repr__(self):
        s = (f"ReachStats(stars_out={self.stars_out}, "
             f"per_layer={self.per_layer}, exact={self.exact}")
        if self.split_truncated:
            s += (f", TRUNCATED: {self.truncated_coords} coordinate splits "
                  f"replaced by whole-range relaxation")
        return s + ")"


def _regions(knots, lo, hi):
    """Pieces of the global partition that meet ``[lo, hi]``.

    Yields ``(rlo, rhi, cell)`` where ``cell`` indexes ``knots`` cells, or
    ``None`` for the two unbounded tails on which the spline part vanishes.
    """
    n_cells = len(knots) - 1
    edges = np.concatenate([[-np.inf], knots, [np.inf]])
    degenerate = (hi - lo) <= 0.0
    out = []
    for i in range(len(edges) - 1):
        rlo, rhi = max(edges[i], lo), min(edges[i + 1], hi)
        if rlo > rhi:
            continue
        # A range that ends exactly on a knot also "meets" the next piece in a
        # single *point*.  Only such zero-width touches are dropped: the point
        # lies in the adjacent closed cell and the spline is continuous there,
        # so the dropped piece contributes nothing to the image.  Positive-width
        # slivers, however small, are kept -- assigning them to the neighbouring
        # cell's polynomial would apply the wrong affine map on the sliver and
        # silently break the exactness contract (audit finding: cover-vs-
        # partition at knot boundaries).
        if not degenerate and (rhi - rlo) <= 0.0:
            continue
        cell = i - 1 if 0 <= i - 1 < n_cells else None
        out.append((float(rlo), float(rhi), cell))
    return out


def _relax_edges(layer, knots, poly, p, lo, hi):
    """Relax all ``n_out`` edges leaving input coordinate ``p`` over ``[lo, hi]``.

    Works whether ``[lo, hi]`` sits inside one knot cell (the ``hybrid``/
    ``exact`` path, where a degree-1 spline gives an exact affine result) or
    spans several (the ``approx`` path).  In both cases the true global edge
    function is used, so the spline's zero tails outside the grid are handled
    correctly rather than extrapolated.
    """
    pc = poly[:, p]                                  # (n_out, n_cells, deg+1)
    wb = layer.w_base[:, p] if layer.use_base else None

    regs = _regions(knots, lo, hi)
    if wb is None and len(regs) == 1:
        # The range sits inside one piece.  If that piece is affine -- which is
        # the whole of the degree-1 case, and also the zero tails -- there is
        # nothing to relax and no sampling to do: read the coefficients off.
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
    return parallel_relax(phi, lip, lo, hi)


def reach_layer(stars, layer, mode="hybrid", max_stars=4096,
                tighten=True, stats=None):
    """Reachable set of ``layer`` from a list of input stars.

    Parameters
    ----------
    stars : list[Star]
    layer : KANLayer
    mode : {"hybrid", "exact", "approx"}
    max_stars : int
        Cap on the split frontier.  When it is reached, the remaining input
        coordinates are handled by whole-range relaxation instead of splitting
        -- still sound, just looser.  Recorded in ``stats``; never silent.
    tighten : bool
        Also constrain each relaxed edge by its certified concrete range.
        Strictly tighter, at two extra LP rows per edge.

    Returns
    -------
    list[Star]
    """
    if mode not in ("hybrid", "exact", "approx"):
        raise ValueError(f"unknown mode {mode!r}")
    exact_ok = layer.degree == 1 and not layer.use_base
    if mode == "exact" and not exact_ok:
        raise ValueError(
            "mode='exact' requires piecewise-affine edges: degree == 1 and "
            f"use_base == False (got degree={layer.degree}, "
            f"use_base={layer.use_base}). Use mode='hybrid'.")

    knots, poly = layer.pieces()
    stats = stats or ReachStats()
    out = []
    layer_exact = True

    for star in stars:
        # ---- phase 1: split the predicate on knot cells, one input coordinate
        # at a time.  This is where the shared-branching lemma pays off: the
        # loop runs over n_in and never over n_out.
        frontier = [(star, [])]
        if mode != "approx":
            for p in range(layer.n_in):
                if len(frontier) >= max_stars:
                    if mode == "exact":
                        # Truncation silently downgrades to relaxation, which
                        # would break the exactness/completeness contract of
                        # mode='exact' (Theorem 1).  Refuse instead.
                        raise RuntimeError(
                            f"mode='exact' needs the full split frontier but "
                            f"max_stars={max_stars} was reached at coordinate "
                            f"{p}/{layer.n_in}. Raise max_stars or use "
                            f"mode='hybrid' (sound, may return UNKNOWN).")
                    stats.split_truncated = True
                    stats.truncated_coords += layer.n_in - p
                    break
                nxt = []
                for s, sel in frontier:
                    lo, hi = s.bounds(p)
                    regs = _regions(knots, lo, hi)
                    for rlo, rhi, cell in regs:
                        # A constraint within _TOL of the star's own bound is
                        # dropped as redundant; the range recorded for phase 2
                        # then has to fall back to that bound, not to the
                        # cell edge, or the relaxation interval could end up a
                        # hair narrower than what is actually reachable.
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

        # ---- phase 2: relax (a no-op for a degree-1 spline inside one cell)
        # and aggregate.  Coordinates left unsplit by `approx` or by the
        # max_stars cap are relaxed over their whole reachable range.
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
                sl, ol, oh, cl, ch = _relax_edges(layer, knots, poly, p,
                                                  rlo, rhi)
                A[:, p], off_lo[:, p], off_hi[:, p] = sl, ol, oh
                e_lo[:, p], e_hi[:, p] = cl, ch

            # The affine fast path fires only when every edge's relaxation is
            # *identically* exact (the degree-1 / zero-tail short-circuits
            # return off_hi == off_lo bit-for-bit).  A near-zero but positive
            # gap must still take the lifted-star path: collapsing it onto the
            # lower offsets both drops soundness (by up to the gap per edge)
            # and mislabels a relaxed layer as exact, which the FALSIFIED-
            # without-witness branch in verify.py dispatches on (audit
            # finding: snap-to-exact).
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


def _lift_relaxed(s, A, off_lo, off_hi, e_lo, e_hi, tighten):
    """Build the output star with one fresh predicate variable per edge.

    ``z_q = sum_p (A[q,p] x_p + delta[q,p])`` with ``delta[q,p]`` free in
    ``[off_lo[q,p], off_hi[q,p]]``.  Sound because the parallel relaxation
    guarantees ``phi_{q,p}(x_p) - A[q,p] x_p`` lies in that interval for every
    reachable ``x_p``.

    This is the KAN analogue of NNV's ``approx-star`` rule for sigmoid/tanh,
    with one difference that is worth naming: an MLP adds one variable per
    *neuron*, a KAN adds one per *edge*, so the predicate grows by
    ``n_in * n_out`` rather than ``n_out`` per layer.  Splitting first
    (``hybrid``) is what keeps that growth from mattering, since inside a cell
    a low-degree spline needs little or no relaxation.
    """
    n_out, n_in = A.shape
    E = n_out * n_in
    m = s.n_pred

    S = np.zeros((n_out, E))
    for q in range(n_out):
        S[q, q * n_in:(q + 1) * n_in] = 1.0

    c = A @ s.c                     # every offset lives in delta
    V = np.hstack([A @ s.V, S])

    C = np.vstack([
        np.hstack([s.C, np.zeros((s.C.shape[0], E))]),
        np.hstack([np.zeros((E, m)), np.eye(E)]),
        np.hstack([np.zeros((E, m)), -np.eye(E)]),
    ])
    d = np.concatenate([s.d, off_hi.reshape(-1), -off_lo.reshape(-1)])

    if tighten:
        # A[q,p] * x_p + delta[q,p] in [e_lo[q,p], e_hi[q,p]]
        rows = np.zeros((E, m + E))
        rhs_hi = np.empty(E)
        rhs_lo = np.empty(E)
        for q in range(n_out):
            for p in range(n_in):
                e = q * n_in + p
                rows[e, :m] = A[q, p] * s.V[p]
                rows[e, m + e] = 1.0
                base = A[q, p] * s.c[p]
                rhs_hi[e] = e_hi[q, p] - base
                rhs_lo[e] = e_lo[q, p] - base
        C = np.vstack([C, rows, -rows])
        d = np.concatenate([d, rhs_hi, -rhs_lo])

    return Star(c, V, C, d)


def reach(net, star, mode="hybrid", max_stars=4096, tighten=True):
    """Propagate one input star through a whole :class:`~kanverify.kan.KAN`.

    Returns ``(output_stars, stats)``.
    """
    stats = ReachStats()
    stars = [star]
    for layer in net.layers:
        stars = reach_layer(stars, layer, mode=mode, max_stars=max_stars,
                            tighten=tighten, stats=stats)
    stats.stars_out = len(stars)
    return stars, stats
