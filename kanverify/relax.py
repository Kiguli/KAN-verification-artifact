"""Certified affine relaxation of a KAN edge function on one knot cell.

Inside a single knot cell a KAN edge is

    phi(x) = w_base * silu(x) + p(x),        p a polynomial of degree k

and we need sound affine bounds ``L(x) <= phi(x) <= U(x)`` valid on ``[l, u]``,
plus a sound concrete range ``[phi_lo, phi_hi]``.

Why not the textbook ReLU trick
-------------------------------
ReLU's relaxation is free because ReLU is convex and its two pieces are known
in closed form: the tight lower bound is a line through the origin and the
tight upper bound is the chord.  A spline piece is neither convex nor concave
nor monotone -- a cubic can carry an inflection *inside* the cell -- so there
is no closed-form "the" relaxation, and the sign of the second derivative is
not known ahead of time.  We therefore use the **parallel (same-slope)
relaxation**: take the chord slope ``m``, and offset it down/up by the certified
extrema of the residual ``e(x) = phi(x) - chord(x)``.  Among all pairs of
*parallel* affine bounds this pair is exactly optimal (it is the pair whose gap
equals the total variation of ``e``), and it degenerates to the exact function
when ``phi`` is affine on the cell -- which is precisely the degree-1 case, so
the approximate algorithm collapses into the exact one with no special-casing.

Soundness
---------
Every bound here is certified by *sampling plus a Lipschitz margin*, never by
root finding.  Root finding on a numerically-obtained polynomial can silently
drop a root and lose soundness; a Lipschitz margin cannot.  For ``f`` with
``|f'| <= L`` on ``[l, u]``, sampling ``N + 1`` uniform points gives

    min f  >=  min_i f(x_i) - L * (u - l) / (2N)

and dually for the max.  ``N`` is chosen to drive the margin below ``tol`` but
is capped at ``n_max``, so the guarantee actually delivered is

    margin  =  L * (u - l) / (2 * N),   N = clip(ceil(L(u-l)/2tol), 8, n_max)

which for the cell widths and edge curvatures a small KAN produces lands
around 1e-5..1e-4 absolute.  That is deliberately *not* claimed to be tight:
it is two to three orders of magnitude below the genuine relaxation gap of the
parallel bounds, so it is not what limits the verifier.  Sharpening it (interval
Newton on the derivative, exact for the polynomial part) is a clean upgrade that
would only matter once the relaxation itself is improved.

Cases where the answer *is* exact are short-circuited rather than sampled: an
edge whose polynomial has no coefficient of order >= 2 and no ``silu`` branch is
affine, and is read straight off the coefficients.  That is the entire
degree-1 case, which is why exact reachability comes out exact and not
exact-to-within-a-margin.

Floating-point rounding in the evaluation itself is the usual unmodelled
residual, shared with every floating-point verifier (auto_LiRPA,
alpha-beta-CROWN); directed rounding is future work.
"""

import numpy as np

__all__ = ["SILU_LIP", "silu", "certified_range", "parallel_relax", "relax_cell",
           "poly_lipschitz"]

# max |d/dx silu(x)| = max sigma(x)(1 + x(1 - sigma(x))) ~= 1.0998 at x ~= 2.399
SILU_LIP = 1.1


def silu(x):
    return x / (1.0 + np.exp(-x))


def poly_lipschitz(coefs, l, u, origin):
    """Sound bound on ``|p'(x)|`` for ``x in [l, u]``, ``p`` in powers of ``x - origin``.

    Interval arithmetic on the derivative polynomial: with ``s = x - origin``
    ranging over ``[l - origin, u - origin]`` and ``smax = max |s|``,
    ``|p'(s)| <= sum_j j * |a_j| * smax**(j-1)``.

    Parameters
    ----------
    coefs : array, shape (..., deg + 1)
    """
    coefs = np.asarray(coefs, dtype=float)
    deg = coefs.shape[-1] - 1
    smax = max(abs(l - origin), abs(u - origin))
    j = np.arange(deg + 1)
    weights = np.where(j >= 1, j * smax ** np.maximum(j - 1, 0), 0.0)
    return np.abs(coefs) @ weights


def certified_range(f, lip, l, u, tol=1e-10, n_max=8192, return_margin=False):
    """Sound ``(lo, hi)`` enclosing ``f`` on ``[l, u]``.

    ``f`` must be vectorised over its last axis and may return a batch:
    ``f(x)`` with ``x`` of shape ``(N,)`` returns shape ``(..., N)``.
    ``lip`` is a per-batch-element upper bound on ``|f'|``, broadcastable
    against the leading dims.  ``f`` must be continuous on ``[l, u]``.

    With ``return_margin=True`` also returns the conservatism actually added,
    so callers can audit how much of a reported gap is method error rather than
    real.
    """
    lip = np.asarray(lip, dtype=float)
    width = float(u - l)
    if width <= 0:
        v = f(np.array([l]))[..., 0]
        z = np.zeros_like(v)
        return (v, v, z) if return_margin else (v, v)
    span = float(np.max(lip)) * width
    n = 1 if span <= 0 else int(np.ceil(span / (2.0 * tol)))
    n = int(np.clip(n, 8, n_max))
    xs = np.linspace(l, u, n + 1)
    vals = f(xs)
    margin = lip * width / (2.0 * n)
    lo, hi = vals.min(axis=-1) - margin, vals.max(axis=-1) + margin
    return (lo, hi, margin) if return_margin else (lo, hi)


def parallel_relax(phi, lip, l, u, tol=1e-10):
    """Parallel (same-slope) affine relaxation of a batch of scalar functions.

    Parameters
    ----------
    phi : callable
        ``phi(x)`` for ``x`` of shape ``(N,)`` returns shape ``(E, N)``.
        Must be continuous on ``[l, u]``.
    lip : array, shape (E,)
        Upper bound on ``|phi_e'|`` over ``[l, u]``.
    l, u : float

    Returns
    -------
    slope, off_lo, off_hi : array, shape (E,)
        ``slope * x + off_lo <= phi(x) <= slope * x + off_hi`` on ``[l, u]``.
    lo, hi : array, shape (E,)
        Sound concrete range of ``phi`` on ``[l, u]``.
    """
    lip = np.asarray(lip, dtype=float)
    lo, hi = certified_range(phi, lip, l, u, tol=tol)
    if u - l <= 0:
        return np.zeros_like(lo), lo, hi, lo, hi

    fl = phi(np.array([l]))[:, 0]
    fu = phi(np.array([u]))[:, 0]
    slope = (fu - fl) / (u - l)

    def resid(x):
        x = np.asarray(x, dtype=float)
        return phi(x) - (fl[:, None] + slope[:, None] * (x - l)[None, :])

    elo, ehi = certified_range(resid, lip + np.abs(slope), l, u, tol=tol)
    base = fl - slope * l
    # The relaxation can never be usefully wider than the concrete range.
    return slope, base + elo, base + ehi, lo, hi


def relax_cell(poly, origin, w_base, l, u, tol=1e-10):
    """:func:`parallel_relax` for a batch of polynomials (+ optional silu branch).

    Parameters
    ----------
    poly : array, shape (E, deg + 1)
        Polynomial part of each of ``E`` edges, in powers of ``x - origin``.
    origin : float
        Expansion point of the polynomials (the cell's left knot).
    w_base : array, shape (E,) or None
        Weight of the ``silu`` residual branch on each edge.
    """
    poly = np.atleast_2d(np.asarray(poly, dtype=float))
    E, deg1 = poly.shape
    wb = None if w_base is None else np.asarray(w_base, dtype=float).reshape(E)

    if wb is None and (deg1 <= 2 or not poly[:, 2:].any()):
        # Exactly affine: no sampling, no margin, no relaxation gap.
        slope = poly[:, 1] if deg1 > 1 else np.zeros(E)
        intercept = poly[:, 0] - slope * origin
        v1, v2 = slope * l + intercept, slope * u + intercept
        return (slope, intercept, intercept.copy(),
                np.minimum(v1, v2), np.maximum(v1, v2))

    def phi(x):
        x = np.asarray(x, dtype=float)
        s = np.vander(x - origin, deg1, increasing=True)
        out = poly @ s.T                                  # (E, N)
        if wb is not None:
            out = out + wb[:, None] * silu(x)[None, :]
        return out

    lip = poly_lipschitz(poly, l, u, origin)
    if wb is not None:
        lip = lip + np.abs(wb) * SILU_LIP
    return parallel_relax(phi, lip, l, u, tol=tol)
