"""The verifier fails closed on every LP status it must not act on.

scipy's HiGHS ``linprog`` reports 0 optimal, 1 iteration/time limit,
2 infeasible, 3 unbounded, 4 other (numerical trouble, "unbounded or
infeasible").  Before the fix, ``Star`` read *any* non-success status as
"empty" / ``+inf``, so a failed margin LP dropped its star and the query
could come back ``ROBUST``.  Here ``linprog`` is replaced by a stub that
returns statuses 1, 3 and 4, and every entry point must answer ``UNKNOWN``
or raise ``LPFailure`` -- never ``ROBUST`` (or ``FALSIFIED``).
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

import kanverify.star as KSTAR
from kanverify import (KAN, LPFailure, Star, box_star, lp_failures,
                     lp_status_counts, n_nonoptimal, output_bounds, reach,
                     reset_lp_status_counts, verify_from_stars,
                     verify_robustness)
from kanverify.lpstatus import milp_dual_bound

BAD = {1: "Iteration limit reached. (HiGHS Status 14: model_status is "
          "Iteration limit reached; primal_status is Feasible)",
       3: "The problem is unbounded. (HiGHS Status 10: model_status is "
          "Unbounded; primal_status is Feasible)",
       4: "The problem is unbounded or infeasible. (HiGHS Status 9: "
          "model_status is Primal infeasible or unbounded)"}
INFEASIBLE = ("The problem is infeasible. (HiGHS Status 8: model_status is "
              "Infeasible; primal_status is None)")


def _fake(status, message):
    def lp(c, *a, **k):
        n = len(np.atleast_1d(c))
        # a failing solve may still carry an iterate; give it one so that a
        # verifier which ignores the status would happily use it
        return OptimizeResult(status=status, success=(status == 0),
                              fun=1.0e6, x=np.zeros(n), message=message)
    return lp


def _nets():
    pwl = KAN([2, 4, 2], seed=13, degree=1, num_cells=5, use_base=False,
              grid_min=-1.5, grid_max=1.5)
    cub = KAN([2, 4, 2], seed=17, degree=3, num_cells=5, use_base=True,
              grid_min=-1.5, grid_max=1.5)
    return [(pwl, "exact"), (pwl, "approx"), (cub, "hybrid"), (cub, "approx")]


def _robust_query(net, mode):
    """A query the real solver proves ROBUST (so a wrong answer is visible)."""
    rng = np.random.default_rng(5)
    for x0 in rng.uniform(-0.6, 0.6, size=(40, 2)):
        r = verify_robustness(net, x0, 0.02, mode=mode)
        if r.status == "ROBUST":
            return x0, 0.02
    raise AssertionError("no robust query found")


@pytest.mark.parametrize("status", [1, 3, 4])
@pytest.mark.parametrize("which", range(4))
def test_verify_robustness_unknown_on_every_lp_failing(monkeypatch, status,
                                                       which):
    net, mode = _nets()[which]
    x0, eps = _robust_query(net, mode)
    monkeypatch.setattr(KSTAR, "linprog", _fake(status, BAD[status]))
    r = verify_robustness(net, x0, eps, mode=mode)
    assert r.status == "UNKNOWN"
    assert r.margin == -np.inf
    assert r.counterexample is None
    assert f"LP status {status}" in r.note
    repr(r)                                  # must not crash on a failure


@pytest.mark.parametrize("status", [1, 3, 4])
@pytest.mark.parametrize("which", range(4))
def test_margin_lp_failure_is_not_robust(monkeypatch, status, which):
    """The exact bug: reachability succeeds, every margin LP fails.  The old
    code read each failure as +inf, so worst = +inf > 0 and ROBUST."""
    net, mode = _nets()[which]
    x0, eps = _robust_query(net, mode)
    label = int(net.predict(x0[None, :])[0])
    inp = box_star(x0 - eps, x0 + eps)
    stars, st = reach(net, inp, mode=mode)
    monkeypatch.setattr(KSTAR, "linprog", _fake(status, BAD[status]))
    r = verify_from_stars(net, stars, st, inp, x0, eps, label)
    assert r.status == "UNKNOWN"
    assert r.status not in ("ROBUST", "FALSIFIED")
    assert r.margin == -np.inf and r.note is not None


def test_one_failing_margin_lp_among_good_ones(monkeypatch):
    """A single failure is enough: the minimum over the other LPs is not a
    certificate for the star whose LP failed."""
    net, mode = _nets()[2]
    x0, eps = _robust_query(net, mode)
    label = int(net.predict(x0[None, :])[0])
    inp = box_star(x0 - eps, x0 + eps)
    stars, st = reach(net, inp, mode=mode)
    real = KSTAR.linprog
    calls = {"n": 0}

    def lp(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return _fake(4, BAD[4])(*a, **k)
        return real(*a, **k)
    monkeypatch.setattr(KSTAR, "linprog", lp)
    r = verify_from_stars(net, stars, st, inp, x0, eps, label)
    assert r.status == "UNKNOWN"


@pytest.mark.parametrize("status", [1, 3, 4])
def test_star_queries_raise(monkeypatch, status):
    s = box_star([-1.0, -1.0], [1.0, 1.0])
    monkeypatch.setattr(KSTAR, "linprog", _fake(status, BAD[status]))
    for call in (lambda: Star(s.c, s.V, s.C, s.d).is_empty(),
                 lambda: Star(s.c, s.V, s.C, s.d).bounds(),
                 lambda: Star(s.c, s.V, s.C, s.d).minimise(np.ones(2)),
                 lambda: Star(s.c, s.V, s.C, s.d).contains(np.zeros(2))):
        with pytest.raises(LPFailure) as ei:
            call()
        assert ei.value.status == status


@pytest.mark.parametrize("status", [1, 3, 4])
def test_output_bounds_raise(monkeypatch, status):
    net, mode = _nets()[2]
    monkeypatch.setattr(KSTAR, "linprog", _fake(status, BAD[status]))
    with pytest.raises(LPFailure):
        output_bounds(net, np.zeros(2), 0.1, mode=mode)


def test_status_2_still_means_empty(monkeypatch):
    """Behaviour on a proved-infeasible LP is unchanged."""
    s = box_star([-1.0, -1.0], [1.0, 1.0])
    monkeypatch.setattr(KSTAR, "linprog", _fake(2, INFEASIBLE))
    assert Star(s.c, s.V, s.C, s.d).is_empty()
    assert Star(s.c, s.V, s.C, s.d).minimise(np.ones(2))[0] == np.inf
    t = Star(s.c, s.V, s.C, s.d)
    lo, hi = t.bounds()
    assert np.isnan(lo).all() and np.isnan(hi).all() and t.is_empty()
    assert not Star(s.c, s.V, s.C, s.d).contains(np.zeros(2))


def test_status_2_model_error_is_a_failure(monkeypatch):
    """scipy folds HiGHS 'model error' into status 2; that is not a proof of
    emptiness."""
    s = box_star([-1.0, -1.0], [1.0, 1.0])
    monkeypatch.setattr(KSTAR, "linprog", _fake(
        2, "(HiGHS Status 2: model_status is Model error; primal_status is "
           "None)"))
    with pytest.raises(LPFailure):
        Star(s.c, s.V, s.C, s.d).is_empty()


def test_real_infeasible_star_is_empty():
    s = box_star([0.0, 0.0], [1.0, 1.0])
    t = s.add_constraints(np.array([[1.0, 1.0]]), np.array([-1.0]))
    assert t.is_empty()
    assert t.minimise(np.ones(2))[0] == np.inf


def test_status_counter(monkeypatch):
    net, mode = _nets()[0]
    reset_lp_status_counts()
    r = verify_robustness(net, np.array([0.1, 0.2]), 0.3, mode=mode)
    assert r.status in ("ROBUST", "FALSIFIED")
    c = lp_status_counts()["lp"]
    assert set(c) <= {0, 2} and c[0] > 0
    assert n_nonoptimal() == 0 and lp_failures() == []
    monkeypatch.setattr(KSTAR, "linprog", _fake(4, BAD[4]))
    r = verify_robustness(net, np.array([0.1, 0.2]), 0.3, mode=mode)
    assert r.status == "UNKNOWN"
    # the first LPs of the run are one Star.bounds pair: both are counted
    assert n_nonoptimal() == lp_status_counts()["lp"][4] == 2
    f = lp_failures()[0]
    assert f["status"] == 4 and f["where"].startswith("Star.")
    reset_lp_status_counts()
    assert lp_status_counts() == {} and n_nonoptimal() == 0


# ------------------------------------------------------------------ MILP

def _mres(status, db, msg=""):
    return OptimizeResult(status=status, success=(status == 0), fun=0.0,
                          x=None, mip_dual_bound=db, message=msg)


def test_milp_dual_bound_rules():
    assert milp_dual_bound(_mres(0, 1.5)) == 1.5
    assert milp_dual_bound(_mres(1, 0.5, "Time limit reached.")) == 0.5
    assert milp_dual_bound(_mres(
        4, 0.25, "The HiGHS status code was not recognized. (HiGHS Status "
                 "16: Solution limit reached)")) == 0.25
    for st, msg in ((4, "(HiGHS Status 4: Solve error)"),
                    (2, INFEASIBLE), (3, BAD[3])):
        assert milp_dual_bound(_mres(st, 1.0, msg)) is None
    assert milp_dual_bound(_mres(0, np.inf)) is None
    assert milp_dual_bound(_mres(0, None)) is None


# ------------------------------------------------- experiment LP helpers

_EXP = Path(__file__).resolve().parents[1] / "experiments"


@pytest.fixture
def exp_path(monkeypatch):
    monkeypatch.syspath_prepend(str(_EXP))


@pytest.mark.parametrize("status", [1, 3, 4])
def test_sparse_784_star_raises(monkeypatch, exp_path, status):
    MN = pytest.importorskip("mnist")
    net = KAN([6, 3], seed=0, num_cells=5, grid_min=0.0, grid_max=1.0,
              degree=3, use_base=True)
    lo, hi = np.full(6, 0.4), np.full(6, 0.5)
    A, ol, oh, el, eh = MN.relax_layer_sparse(net.layers[0], lo, hi)
    S = MN.KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=True)
    monkeypatch.setattr(MN, "linprog", _fake(status, BAD[status]))
    with pytest.raises(LPFailure):
        S.margin(0)


@pytest.mark.parametrize("status,msg", [(4, "(HiGHS Status 4: Solve error)"),
                                        (3, BAD[3])])
def test_pwa_milp_failure_gives_no_bound(monkeypatch, exp_path, status, msg):
    E10 = pytest.importorskip("e10_competitors")

    def fake_milp(*a, **k):
        return _mres(status, 5.0, msg)
    monkeypatch.setattr(E10, "milp", fake_milp)
    net = KAN([2, 3, 2], seed=0, degree=1, num_cells=4, use_base=False,
              grid_min=-1.5, grid_max=1.5)
    bd = E10.build_pwa_milp(net, np.array([-0.1, -0.1]),
                            np.array([0.1, 0.1]), 2)
    r = E10.solve_pwa(bd, E10.milp_margin(bd, 0, 1))
    assert r["bound"] is None
