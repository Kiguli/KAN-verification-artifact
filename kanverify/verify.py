"""Robustness properties on top of :mod:`kanverify.reach`.

The property is the standard local classification one: for an input box
``B = [x0 - eps, x0 + eps]`` and a label ``c``,

    for all x in B, for all j != c:   f_c(x) - f_j(x) > 0.

Given the reachable output stars, each conjunct is one LP per star (minimise a
linear functional over a polytope), so the whole check costs
``n_stars * (n_classes - 1)`` LPs.

Three outcomes, and the distinction is load-bearing:

``ROBUST``
    every LP is strictly positive.  Sound in all modes.
``FALSIFIED``
    some LP is non-positive *and* the reachability was exact, so the LP's
    minimiser is a real input.  We re-run the network on it and confirm before
    reporting, so a ``FALSIFIED`` verdict is backed by a concrete
    misclassified point -- except in one exactly-documented boundary case:
    with exact reachability and a certified minimum of 0, the *strict*
    property fails with no misclassified witness (``counterexample=None``);
    the margin can sit at exactly 0 even on a positive-measure set, e.g. a
    box outside the grid support of a no-base KAN.
``UNKNOWN``
    some LP is non-positive but the reachability was over-approximate, so the
    witness may live in the relaxation gap.  We still try to falsify by search;
    if that succeeds the verdict becomes ``FALSIFIED``.

    Also returned, with ``margin = -inf`` and a ``note``, whenever an LP of the
    run ends in a status other than optimal or proved-infeasible
    (:class:`~kanverify.lpstatus.LPFailure`): the verifier fails closed and never
    turns an undecided LP into ``ROBUST`` or ``FALSIFIED``.
"""

import numpy as np

from .lpstatus import LPFailure
from .reach import ReachStats, reach
from .star import box_star

__all__ = ["Result", "verify_robustness", "verify_from_stars", "falsify",
           "hull", "output_bounds", "empirical_output_bounds"]


class Result:
    """Verdict of one robustness query.

    ``note`` is ``None`` except on an ``UNKNOWN`` caused by an LP solver
    failure, where it names the failing call and its status.
    """

    def __init__(self, status, margin, counterexample=None, stats=None,
                 n_lps=0, note=None):
        self.status = status
        self.margin = margin
        self.counterexample = counterexample
        self.stats = stats
        self.n_lps = n_lps
        self.note = note

    @property
    def robust(self):
        return self.status == "ROBUST"

    def __repr__(self):
        m = "None" if self.margin is None else f"{self.margin:+.6g}"
        n = None if self.stats is None else self.stats.stars_out
        s = f"Result({self.status}, margin={m}, stars={n})"
        if self.counterexample is not None:
            s += f", cex={np.round(self.counterexample, 6).tolist()}"
        if self.note is not None:
            s += f", note={self.note!r}"
        return s


def _lp_failure_result(exc, stats=None, n_lps=0):
    """The fail-closed verdict for a run in which an LP did not solve."""
    return Result("UNKNOWN", -np.inf, None,
                  stats if stats is not None else ReachStats(), n_lps,
                  note=f"LP solver failure: {exc}")


def verify_robustness(net, x0, eps, label=None, mode="hybrid", max_stars=4096,
                      tighten=True, falsify_tries=2000, seed=0):
    """Verify local robustness of ``net`` at ``x0`` for radius ``eps``.

    Parameters
    ----------
    net : KAN
    x0 : array, shape (n_in,)
    eps : float
        L-infinity radius.
    label : int, optional
        Defaults to the network's own prediction at ``x0``.
    mode : {"hybrid", "exact", "approx"}
    """
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    if label is None:
        label = int(net.predict(x0[None, :])[0])

    star = box_star(x0 - eps, x0 + eps)
    try:
        stars, stats = reach(net, star, mode=mode, max_stars=max_stars,
                             tighten=tighten)
    except LPFailure as exc:
        return _lp_failure_result(exc)
    return verify_from_stars(net, stars, stats, star, x0, eps, label,
                             falsify_tries=falsify_tries, seed=seed)


def verify_from_stars(net, stars, stats, input_star, x0, eps, label,
                      falsify_tries=2000, seed=0):
    """The property check, given an already-computed reachable set.

    Split out so a caller that wants both a verdict and the certified output
    box pays for reachability once.  An LP that neither solves nor is proved
    infeasible makes the verdict ``UNKNOWN`` (margin ``-inf``, with a note).
    """
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    n_out = net.widths[-1]
    worst = np.inf
    worst_alpha = None
    n_lps = 0
    try:
        for s in stars:
            for j in range(n_out):
                if j == label:
                    continue
                w = np.zeros(n_out)
                w[label], w[j] = 1.0, -1.0
                n_lps += 1
                val, _, alpha = s.minimise(w)
                if val < worst:
                    worst, worst_alpha = val, alpha
    except LPFailure as exc:
        return _lp_failure_result(exc, stats, n_lps)

    if worst > 0:
        return Result("ROBUST", worst, None, stats, n_lps)

    # A witness exists in the (possibly relaxed) output set.  Try to realise it:
    # the first `input_star.n_pred` predicate variables are the input
    # coordinates, so the LP's minimiser maps straight back to input space.
    cex = None
    if worst_alpha is not None:
        cand = input_star.point(worst_alpha[:input_star.n_pred])
        cand = np.clip(cand, x0 - eps, x0 + eps)
        if int(net.predict(cand[None, :])[0]) != label:
            cex = cand
    if cex is None:
        cex = falsify(net, x0, eps, label, tries=falsify_tries, seed=seed)

    if cex is not None:
        return Result("FALSIFIED", worst, cex, stats, n_lps)
    if stats.exact:
        # Exact reachability with a non-positive minimum but no concrete
        # misclassified point: consistent with the minimum being attained at
        # margin 0 (a decision-boundary touch, possibly on a positive-measure
        # set -- e.g. a box outside the grid support, where every logit
        # vanishes), which the *strict* property rejects.  FALSIFIED with
        # counterexample=None marks exactly this boundary case; the LP value
        # is exact only up to solver tolerance.
        return Result("FALSIFIED", worst, None, stats, n_lps)
    return Result("UNKNOWN", worst, None, stats, n_lps)


def falsify(net, x0, eps, label, tries=2000, seed=0):
    """Search the input box for a genuine misclassification.

    Corners first (the L-infinity optimum of an affine functional always sits
    at a corner, and KANs are locally close to affine), then uniform samples,
    then a short coordinate-wise hill climb on the true margin.
    """
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    n = x0.shape[0]
    rng = np.random.default_rng(seed)

    cands = [x0]
    if n <= 12:
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).reshape(n, -1).T
        cands.append(x0 + eps * signs)
    cands.append(x0 + eps * rng.uniform(-1, 1, size=(tries, n)))
    X = np.vstack([np.atleast_2d(c) for c in cands])

    def margin(P):
        Z = net.forward(P)
        m = Z[:, label].copy()
        Z = Z.copy()
        Z[:, label] = -np.inf
        return m - Z.max(axis=1)

    m = margin(X)
    i = int(np.argmin(m))
    # Strictly negative margin only: a margin-0 point is a decision-boundary
    # touch, not a misclassification, and reporting one as a counterexample
    # would break the FALSIFIED witness contract (audit finding: the margin
    # can be identically 0 on a positive-measure set, e.g. any box outside
    # the grid support of a no-base KAN).
    if m[i] < 0:
        return X[i]

    x = X[i].copy()
    for _ in range(50):
        step = eps / 4.0
        improved = False
        for p in range(n):
            for s in (-1.0, 1.0):
                y = x.copy()
                y[p] = np.clip(y[p] + s * step, x0[p] - eps, x0[p] + eps)
                if margin(y[None, :])[0] < margin(x[None, :])[0]:
                    x, improved = y, True
        if margin(x[None, :])[0] < 0:
            return x
        if not improved:
            break
    return None


def hull(stars, dim):
    """Interval hull of a union of stars.

    Raises :class:`~kanverify.lpstatus.LPFailure` if a bound LP neither solves
    nor is proved infeasible (no bound is returned rather than an unsound one).
    """
    lo = np.full(dim, np.inf)
    hi = np.full(dim, -np.inf)
    for s in stars:
        l, u = s.bounds()
        lo = np.minimum(lo, l)
        hi = np.maximum(hi, u)
    return lo, hi


def output_bounds(net, x0, eps, mode="hybrid", max_stars=4096, tighten=True):
    """Certified interval hull of ``net`` over the box, plus the run's stats."""
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    stars, stats = reach(net, box_star(x0 - eps, x0 + eps), mode=mode,
                         max_stars=max_stars, tighten=tighten)
    lo, hi = hull(stars, net.widths[-1])
    return lo, hi, stats


def empirical_output_bounds(net, x0, eps, n=20000, seed=0):
    """Attainable output range by sampling -- the floor any sound bound must clear.

    Reported alongside the certified bounds so that tightness claims are made
    against something achievable rather than against nothing.
    """
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    rng = np.random.default_rng(seed)
    d = x0.shape[0]
    X = x0 + eps * rng.uniform(-1, 1, size=(n, d))
    corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * d)).reshape(d, -1).T \
        if d <= 12 else np.zeros((0, d))
    if len(corners):
        X = np.vstack([X, x0 + eps * corners])
    Z = net.forward(X)
    return Z.min(axis=0), Z.max(axis=0)
