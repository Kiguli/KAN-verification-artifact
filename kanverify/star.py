"""Generalised star sets.

A star is the image of a polytope of *predicate variables* under an affine map::

    S = { c + V a  :  C a <= d }        c in R^n,  V in R^{n x m},  a in R^m

This is the representation used by NNV (Tran et al., "Star-Based Reachability
Analysis of Deep Neural Networks", FM 2019).  Two properties make it the right
carrier for KAN reachability:

* affine maps are **exact and free** -- ``c -> Wc + b``, ``V -> WV``, predicate
  untouched.  A KAN layer's aggregation step is a fixed 0/1 summation matrix,
  so it costs one matmul and loses nothing;
* a *case split* on where an input coordinate lands is just extra rows on
  ``(C, d)``, because every intermediate coordinate is an affine function of
  ``a``.  For a KAN the case split is "which knot cell is ``x_p`` in", a
  two-sided box constraint rather than the single halfspace a ReLU sign split
  produces.

Bounds are computed by linear programming and cached per star.  Emptiness
checks are LPs as well; a zonotope/interval pre-filter in the style of
Tran et al. 2021 would cut most of them and is future work, not implemented.

Solver outcomes are read fail-closed (:mod:`kanverify.lpstatus`): only an LP
that HiGHS proves infeasible makes a star empty (or a minimum ``+inf``);
an iteration/time limit, an unbounded LP or numerical trouble raises
:class:`~kanverify.lpstatus.LPFailure` instead of silently dropping the star.
"""

import numpy as np
from scipy.optimize import linprog

from .lpstatus import LPFailure, classify, lp_outcome

__all__ = ["Star", "box_star"]

_LP_OPTS = {"presolve": True}


class Star:
    """``{ c + V a : C a <= d }``.

    Parameters
    ----------
    c : array, shape (n,)
    V : array, shape (n, m)
    C : array, shape (p, m)
    d : array, shape (p,)
    """

    __slots__ = ("c", "V", "C", "d", "_box", "_empty")

    def __init__(self, c, V, C, d, _box=None, _empty=None):
        self.c = np.asarray(c, dtype=float).reshape(-1)
        self.V = np.asarray(V, dtype=float).reshape(self.c.shape[0], -1)
        self.C = np.asarray(C, dtype=float).reshape(-1, self.V.shape[1])
        self.d = np.asarray(d, dtype=float).reshape(-1)
        self._box = _box          # cached outer box on the *output* coords
        self._empty = _empty      # cached emptiness verdict

    # ---------------------------------------------------------------- shape

    @property
    def dim(self):
        """Ambient dimension ``n``."""
        return self.c.shape[0]

    @property
    def n_pred(self):
        """Number of predicate variables ``m``."""
        return self.V.shape[1]

    def __repr__(self):
        return (f"Star(dim={self.dim}, n_pred={self.n_pred}, "
                f"n_constraints={self.C.shape[0]})")

    # ------------------------------------------------------------ transform

    def affine_map(self, W, b=None):
        """``{ W x + b : x in S }`` -- exact, no predicate growth."""
        W = np.asarray(W, dtype=float)
        c = W @ self.c
        if b is not None:
            c = c + np.asarray(b, dtype=float).reshape(-1)
        return Star(c, W @ self.V, self.C, self.d, _empty=self._empty)

    def add_constraints(self, A, b):
        """Intersect with ``{ x = c + Va : A x <= b }`` (halfspaces on **x**)."""
        A = np.atleast_2d(np.asarray(A, dtype=float))
        b = np.atleast_1d(np.asarray(b, dtype=float))
        C = np.vstack([self.C, A @ self.V])
        d = np.concatenate([self.d, b - A @ self.c])
        return Star(self.c, self.V, C, d)

    def lift(self, n_new, new_lb, new_ub):
        """Append ``n_new`` fresh predicate variables bounded by ``[lb, ub]``.

        Used by the over-approximate reachability rule, where each relaxed
        nonlinear edge gets its own variable.  Existing generators are padded
        with zeros, so the represented set is unchanged in the old coordinates.
        """
        m = self.n_pred
        V = np.hstack([self.V, np.zeros((self.dim, n_new))])
        C = np.hstack([self.C, np.zeros((self.C.shape[0], n_new))])
        eye = np.eye(n_new)
        pad = np.zeros((n_new, m))
        C = np.vstack([C,
                       np.hstack([pad, eye]),
                       np.hstack([pad, -eye])])
        d = np.concatenate([self.d,
                            np.asarray(new_ub, dtype=float).reshape(-1),
                            -np.asarray(new_lb, dtype=float).reshape(-1)])
        return Star(self.c, V, C, d)

    # --------------------------------------------------------------- queries

    def _lp(self, obj):
        """min ``obj . a`` over the predicate; returns (status, value, a)."""
        r = linprog(obj, A_ub=self.C, b_ub=self.d,
                    bounds=(None, None), method="highs", options=_LP_OPTS)
        return r

    def is_empty(self):
        """``True`` iff HiGHS proves the predicate polytope infeasible.

        Raises :class:`~kanverify.lpstatus.LPFailure` when the LP ends in any
        other non-optimal status: an undecided emptiness check must not drop
        the star from the reachable set.
        """
        if self._empty is None:
            r = self._lp(np.zeros(self.n_pred))
            self._empty = lp_outcome(r, "Star.is_empty") == "infeasible"
        return self._empty

    def bounds(self, index=None):
        """Exact interval hull of coordinate(s) via LP.

        With ``index=None`` returns ``(lo, ub)`` arrays over all coordinates.
        Results are cached: reachability queries the same coordinates
        repeatedly (once to prefilter cells, once to relax).  An infeasible
        LP marks the star empty (``nan`` box); any other non-optimal LP
        raises :class:`~kanverify.lpstatus.LPFailure`.
        """
        if self._box is None:
            lo = np.empty(self.dim)
            hi = np.empty(self.dim)
            for i in range(self.dim):
                rl = self._lp(self.V[i])
                ru = self._lp(-self.V[i])
                kl = classify(rl, "Star.bounds")
                ku = classify(ru, "Star.bounds")
                if "failure" in (kl, ku):
                    bad = rl if kl == "failure" else ru
                    raise LPFailure(bad.status, bad.message, "Star.bounds")
                if "infeasible" in (kl, ku):
                    self._empty = True
                    lo[:] = np.nan
                    hi[:] = np.nan
                    break
                lo[i] = rl.fun + self.c[i]
                hi[i] = -ru.fun + self.c[i]
            else:
                self._empty = False
            self._box = (lo, hi)
        lo, hi = self._box
        if index is None:
            return lo, hi
        return lo[index], hi[index]

    def minimise(self, w, offset=0.0):
        """min over the star of ``w . x + offset``; returns ``(value, x*, a*)``.

        ``value`` is ``+inf`` when the star is empty (the LP is proved
        infeasible); any other non-optimal LP raises
        :class:`~kanverify.lpstatus.LPFailure` rather than returning ``+inf``.
        ``x*`` is a genuine member of the set and ``a*`` the predicate
        assignment realising it -- when reachability was exact, ``a*`` is what
        carries the witness back to input space, since :func:`box_star` makes
        the predicate variables *be* the input coordinates.
        """
        w = np.asarray(w, dtype=float).reshape(-1)
        r = self._lp(w @ self.V)
        if lp_outcome(r, "Star.minimise") == "infeasible":
            self._empty = True
            return np.inf, None, None
        return (r.fun + float(w @ self.c) + offset,
                self.c + self.V @ r.x, r.x)

    def point(self, alpha):
        """Concretise a predicate assignment."""
        return self.c + self.V @ np.asarray(alpha, dtype=float)

    def contains(self, x, tol=1e-9):
        """Membership test (LP feasibility of ``Va = x - c``, ``Ca <= d``).

        Raises :class:`~kanverify.lpstatus.LPFailure` when the LP neither solves
        nor is proved infeasible.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        r = linprog(np.zeros(self.n_pred),
                    A_ub=self.C, b_ub=self.d + tol,
                    A_eq=self.V, b_eq=x - self.c,
                    bounds=(None, None), method="highs", options=_LP_OPTS)
        return lp_outcome(r, "Star.contains") == "optimal"


def box_star(lo, hi):
    """The star representing the box ``[lo, hi]``, with ``a`` its own coords.

    The generator matrix is the identity, so predicate variable ``i`` *is*
    input coordinate ``i``.  Counterexamples therefore come back in input
    space with no bookkeeping.
    """
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    n = lo.shape[0]
    eye = np.eye(n)
    return Star(np.zeros(n), eye,
                np.vstack([eye, -eye]), np.concatenate([hi, -lo]))
