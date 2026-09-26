"""Uniform B-splines: evaluation, derivatives, and exact per-cell power basis.

This is the numerical substrate of a KAN edge.  Everything downstream
(reachability, relaxation) consumes the *per-cell power basis* produced by
`to_piecewise_poly`, never the B-spline coefficients directly, so that the
verifier only ever has to reason about "a polynomial of degree k on an
interval" -- a single, uniform object.

Convention (matches `efficient-kan`, the de-facto reference implementation)
-------------------------------------------------------------------------
A grid of ``G`` cells on ``[a, b]`` with step ``h = (b - a) / G`` is extended
by ``k`` knots on each side::

    t_i = a + i * h,        i = -k, ..., G + k

The basis is ``{B_{i,k}}`` for ``i = -k, ..., G-1`` (so ``G + k`` functions),
where ``B_{i,k}`` is supported on ``[t_i, t_{i+k+1}]``.  On ``[a, b]`` these
form a partition of unity; the spline is a genuine (partial, decaying)
polynomial on ``[a - k h, a]`` and ``[b, b + k h]``, and is *identically zero*
outside ``[a - k h, b + k h]``.

That last fact matters for verification and has no MLP analogue: a KAN's
learned edge function has bounded support, so an input box that escapes the
grid silently leaves the region the network was fit on.  We do not clamp or
extrapolate -- we represent the true global function, zero tails included, so
that reachability over an out-of-grid box is sound rather than optimistic.
"""

import numpy as np

__all__ = [
    "knot_vector",
    "bspline_basis",
    "bspline_basis_derivative",
    "cell_edges",
    "to_piecewise_poly",
    "eval_piecewise_poly",
]


def knot_vector(grid_min, grid_max, num_cells, degree):
    """Extended uniform knot vector ``t_{-k} .. t_{G+k}`` (length G + 2k + 1)."""
    h = (grid_max - grid_min) / num_cells
    idx = np.arange(-degree, num_cells + degree + 1)
    return grid_min + idx * h


def bspline_basis(x, knots, degree):
    """Cox--de Boor evaluation.

    Parameters
    ----------
    x : array_like, shape (...,)
    knots : array, shape (G + 2k + 1,)
    degree : int

    Returns
    -------
    array, shape (..., G + k) -- ``B_{i,degree}(x)`` for the ``G + k``
    basis functions whose support lies inside the extended knot vector.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    # order-0: indicator of [t_i, t_{i+1}), with the last cell closed so that
    # x == t[-1] is not silently dropped.
    b = ((x[..., None] >= t[:-1]) & (x[..., None] < t[1:])).astype(float)
    b[..., -1] = np.where(x == t[-1], 1.0, b[..., -1])
    for k in range(1, degree + 1):
        left_den = t[k:-1] - t[: -k - 1]
        right_den = t[k + 1:] - t[1:-k]
        left = (x[..., None] - t[: -k - 1]) / left_den * b[..., :-1]
        right = (t[k + 1:] - x[..., None]) / right_den * b[..., 1:]
        b = left + right
    return b


def bspline_basis_derivative(x, knots, degree):
    """``d/dx B_{i,degree}(x)``; same shape as :func:`bspline_basis`."""
    if degree == 0:
        return np.zeros(np.shape(x) + (len(knots) - 1,))
    t = np.asarray(knots, dtype=float)
    lower = bspline_basis(x, t, degree - 1)          # (..., G + k + 1)
    left_den = t[degree:-1] - t[: -degree - 1]
    right_den = t[degree + 1:] - t[1:-degree]
    return degree * (lower[..., :-1] / left_den - lower[..., 1:] / right_den)


def cell_edges(grid_min, grid_max, num_cells, degree):
    """Breakpoints of the global piecewise-polynomial form of any spline.

    Returns the ``G + 2k + 1`` extended knots.  On each of the ``G + 2k``
    intervals between consecutive knots the spline is a single polynomial of
    degree ``k``; outside the first and last knot it is identically zero.
    """
    return knot_vector(grid_min, grid_max, num_cells, degree)


def to_piecewise_poly(coef, knots, degree, residual_tol=1e-8):
    """Convert spline coefficients to a per-cell power basis, exactly.

    On cell ``g = [t_g, t_{g+1}]`` the spline is a degree-``k`` polynomial, so
    it is determined by its values at ``k + 1`` distinct points.  We sample at
    Chebyshev nodes in the *local* variable ``s = (x - t_g) / h`` (conditioning:
    a Vandermonde system in ``s in [0, 1]`` rather than in raw ``x``) and solve.

    The conversion is exact in exact arithmetic; we verify it numerically at
    extra points and raise if the residual exceeds ``residual_tol``, so a silent
    loss of soundness here is not possible.

    Parameters
    ----------
    coef : array, shape (..., G + k)
        Spline coefficients, leading dims arbitrary (e.g. ``(n_out, n_in)``).
    knots : array, shape (G + 2k + 1,)
    degree : int

    Returns
    -------
    poly : array, shape (..., n_cells, degree + 1)
        ``poly[..., g, j]`` is the coefficient of ``s**j`` where
        ``s = x - knots[g]`` (note: *not* normalised -- absolute offset, so
        that downstream affine algebra needs no rescaling).
    """
    coef = np.asarray(coef, dtype=float)
    t = np.asarray(knots, dtype=float)
    n_cells = len(t) - 1
    lead = coef.shape[:-1]

    # Chebyshev nodes on [0, 1], plus extra points for the residual check.
    m = degree + 1
    j = np.arange(m)
    s_fit = 0.5 - 0.5 * np.cos((2 * j + 1) * np.pi / (2 * m))
    s_chk = np.linspace(0.05, 0.95, 2 * m + 3)

    flat = coef.reshape(-1, coef.shape[-1])                        # (N, G+k)
    poly = np.zeros((flat.shape[0], n_cells, degree + 1))
    max_res = 0.0
    for g in range(n_cells):
        lo, h = t[g], t[g + 1] - t[g]

        # Fit: solve V c = vals, V[m, j] = (s_fit[m] * h) ** j, vals (m, N).
        vals = bspline_basis(lo + s_fit * h, t, degree) @ flat.T    # (m, N)
        V = np.vander(s_fit * h, degree + 1, increasing=True)
        poly[:, g, :] = np.linalg.solve(V, vals).T

        # Verify at points that were not fitted.
        want = bspline_basis(lo + s_chk * h, t, degree) @ flat.T    # (m', N)
        got = np.vander(s_chk * h, degree + 1, increasing=True) @ poly[:, g, :].T
        scale = max(1.0, float(np.abs(want).max(initial=0.0)))
        max_res = max(max_res, float(np.abs(got - want).max(initial=0.0)) / scale)
    poly = poly.reshape(lead + (n_cells, degree + 1))

    if max_res > residual_tol:
        raise RuntimeError(
            f"piecewise-polynomial conversion residual {max_res:.3e} exceeds "
            f"tolerance {residual_tol:.3e}; the per-cell degree assumption or "
            f"the knot vector is wrong")
    return poly


def eval_piecewise_poly(poly, knots, x):
    """Evaluate the global piecewise polynomial (zero outside the knot range).

    Parameters
    ----------
    poly : array, shape (..., n_cells, deg + 1)
    knots : array, shape (n_cells + 1,)
    x : array, shape (n,)
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    t = np.asarray(knots, dtype=float)
    deg = poly.shape[-1] - 1
    g = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
    inside = (x >= t[0]) & (x <= t[-1])
    s = x - t[g]
    powers = np.vander(s, deg + 1, increasing=True)                # (n, deg+1)
    out = np.einsum("...nj,nj->...n", poly[..., g, :], powers)
    return np.where(inside, out, 0.0)
