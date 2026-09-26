"""Solver-status bookkeeping and the fail-closed rule for every LP and MILP.

scipy's HiGHS wrappers (``linprog(method="highs")`` and ``milp``) report

====  =====================================================================
0     optimal
1     iteration or time limit reached
2     infeasible (and, in scipy's mapping, also HiGHS "model error")
3     unbounded
4     anything else: numerical difficulties, "unbounded or infeasible", a
      MILP node/solution limit ("HiGHS Status 16"), ...
====  =====================================================================

The verifier may act on exactly two of these.  Status 0 is a solved LP.
Status 2 with HiGHS model status *Infeasible* is a certificate that the
polytope is empty, which is what lets a star drop out of the reachable set.
**Every other outcome is a solver failure**: treating it as "empty" or as a
``+inf`` minimum would remove reachable points and let the verifier report
``ROBUST`` for a property it never checked (fail-open).  So
:func:`lp_outcome` raises :class:`LPFailure` instead, and the verification
entry points in :mod:`kanverify.verify` turn that into ``UNKNOWN``.

For a MILP, a non-optimal stop is not a failure if it stopped on a limit:
HiGHS's MIP dual bound is then still a valid lower bound on the minimum.
:func:`milp_dual_bound` returns that bound for status 0, status 1, and the
node/solution-limit stop (status 4 with HiGHS model status 16), and ``None``
(no certificate) for anything else, including infeasibility of an encoding
that is feasible by construction.

Every call is counted, per process, in a module-level counter keyed by
``(kind, status)``; :func:`lp_status_counts`, :func:`n_nonoptimal` and
:func:`lp_failures` read it, :func:`reset_lp_status_counts` clears it.  That is
what lets an experiment state "0 non-optimal LPs" as a measurement.
"""

import re
from collections import Counter

__all__ = ["LPFailure", "STATUS_NAMES", "lp_outcome", "classify",
           "milp_dual_bound", "record", "lp_status_counts",
           "reset_lp_status_counts", "lp_failures", "n_nonoptimal",
           "highs_model_status"]

STATUS_NAMES = {0: "optimal", 1: "iteration/time limit", 2: "infeasible",
                3: "unbounded", 4: "other (numerical, unbounded-or-infeasible,"
                                   " node limit)"}

# HiGHS HighsModelStatus values that scipy folds into its 0-4 codes.
_HIGHS_MODEL_ERROR = 2
_HIGHS_INFEASIBLE = 8
_HIGHS_SOLUTION_LIMIT = 16            # MILP node / solution limit
_HIGHS_RE = re.compile(r"HiGHS Status (\d+)")

_COUNTS = Counter()                   # (kind, scipy status) -> n
_BAD = Counter()                      # kind -> n outcomes not in {0, genuine 2}
_FAILURES = []                        # details of those outcomes (capped)
_MAX_LOG = 1000


class LPFailure(RuntimeError):
    """An LP ended in a status the verifier must not act on.

    Carries the scipy ``status``, the solver ``message`` and ``where`` (the
    call site).  Raised instead of reading the LP as "empty" or "+inf".
    """

    def __init__(self, status, message="", where=""):
        self.status = None if status is None else int(status)
        self.message = str(message)
        self.where = str(where)
        name = STATUS_NAMES.get(self.status, "unknown")
        super().__init__(f"LP status {self.status} ({name}) in {self.where}: "
                         f"{self.message}")


def highs_model_status(res):
    """The raw HiGHS model status parsed from ``res.message``, or ``None``."""
    m = _HIGHS_RE.search(str(getattr(res, "message", "") or ""))
    return int(m.group(1)) if m else None


def _genuinely_infeasible(res):
    # scipy maps both HiGHS "Infeasible" and HiGHS "Model error" to status 2.
    # Only the former is a certificate; a message that names the latter is
    # excluded.  A result with no HiGHS status in its message keeps the plain
    # status-2 reading.
    return highs_model_status(res) != _HIGHS_MODEL_ERROR


def record(res, kind="lp", where=""):
    """Count ``res``'s status; log it if it is neither 0 nor a genuine 2.

    Returns ``(status, bad)``.
    """
    st = getattr(res, "status", None)
    st = None if st is None else int(st)
    _COUNTS[(kind, st)] += 1
    bad = not (st == 0 or (st == 2 and _genuinely_infeasible(res)))
    if bad:
        _BAD[kind] += 1
        if len(_FAILURES) < _MAX_LOG:
            _FAILURES.append(dict(kind=kind, status=st,
                                  highs_status=highs_model_status(res),
                                  where=str(where),
                                  message=str(getattr(res, "message", ""))))
    return st, bad


def classify(res, where="", kind="lp"):
    """``"optimal"``, ``"infeasible"`` or ``"failure"``; counts the call."""
    st, bad = record(res, kind=kind, where=where)
    if bad:
        return "failure"
    return "optimal" if st == 0 else "infeasible"


def lp_outcome(res, where="", kind="lp"):
    """``"optimal"`` or ``"infeasible"``; raises :class:`LPFailure` otherwise."""
    out = classify(res, where=where, kind=kind)
    if out == "failure":
        raise LPFailure(getattr(res, "status", None),
                        getattr(res, "message", ""), where)
    return out


def milp_dual_bound(res, where="", kind="milp"):
    """The sound MIP dual bound of ``res`` (in the solver's minimisation
    sense), or ``None`` when the solve gives no certificate.

    Accepted: status 0, status 1 (time/iteration limit) and the node/solution
    limit (status 4 with HiGHS model status 16), each only with a finite dual
    bound.  Everything else -- infeasible, unbounded, numerical trouble -- is
    ``None``, which callers must read as "not proved".
    """
    st, _ = record(res, kind=kind, where=where)
    ok = st in (0, 1) or (st == 4 and highs_model_status(res)
                          == _HIGHS_SOLUTION_LIMIT)
    if not ok:
        return None
    db = getattr(res, "mip_dual_bound", None)
    if db is None:
        return None
    db = float(db)
    if db != db or db in (float("inf"), float("-inf")):
        return None
    return db


def lp_status_counts():
    """``{kind: {status: n}}`` for every solve recorded in this process."""
    out = {}
    for (kind, st), n in sorted(_COUNTS.items(), key=lambda kv: (
            kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        out.setdefault(kind, {})[st] = int(n)
    return out


def n_nonoptimal(kind=None):
    """Solves that ended neither optimal nor genuinely infeasible."""
    if kind is None:
        return int(sum(_BAD.values()))
    return int(_BAD.get(kind, 0))


def lp_failures():
    """Details of the first 1000 non-optimal, non-infeasible outcomes."""
    return list(_FAILURES)


def reset_lp_status_counts():
    _COUNTS.clear()
    _BAD.clear()
    _FAILURES.clear()
