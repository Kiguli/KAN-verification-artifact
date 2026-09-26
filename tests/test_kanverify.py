"""Soundness, exactness and consistency tests.

The tests that matter are the *soundness* ones: every certified enclosure is
checked against a large sample of genuinely attainable outputs, and every
`ROBUST` verdict is checked against an adversarial search.  A bug that makes
the verifier optimistic shows up there; a bug that makes it merely loose does
not, which is why the exactness tests exist separately.
"""

import numpy as np
import pytest

from kanverify import (KAN, KANLayer, box_star, bspline_basis,
                     certified_range, empirical_output_bounds,
                     eval_piecewise_poly, falsify, knot_vector, output_bounds,
                     reach, relax_cell, to_piecewise_poly, verify_robustness)

DEGREES = [1, 2, 3]


# ------------------------------------------------------------------ splines

@pytest.mark.parametrize("degree", DEGREES)
def test_piecewise_poly_matches_bspline(degree):
    kn = knot_vector(-1.0, 1.0, 5, degree)
    coef = np.random.default_rng(degree).normal(size=(4, 3, 5 + degree))
    poly = to_piecewise_poly(coef, kn, degree)
    x = np.linspace(-4, 4, 601)
    want = np.einsum("qpi,ni->qpn", coef, bspline_basis(x, kn, degree))
    assert np.abs(want - eval_piecewise_poly(poly, kn, x)).max() < 1e-12


@pytest.mark.parametrize("degree", DEGREES)
def test_partition_of_unity(degree):
    kn = knot_vector(-1.0, 1.0, 7, degree)
    x = np.linspace(-1.0, 1.0, 200)
    assert np.abs(bspline_basis(x, kn, degree).sum(-1) - 1.0).max() < 1e-12


def test_spline_vanishes_outside_support():
    """Escaping the grid must give zero, not an extrapolated value."""
    degree, G = 3, 5
    kn = knot_vector(-1.0, 1.0, G, degree)
    coef = np.random.default_rng(0).normal(size=(2, 2, G + degree))
    poly = to_piecewise_poly(coef, kn, degree)
    far = np.array([-10.0, -3.0, 3.0, 10.0])
    assert np.abs(eval_piecewise_poly(poly, kn, far)).max() == 0.0


# ----------------------------------------------------------------- relaxation

@pytest.mark.parametrize("degree", DEGREES)
@pytest.mark.parametrize("use_base", [False, True])
def test_relaxation_is_sound(degree, use_base):
    rng = np.random.default_rng(degree + 10 * use_base)
    poly = rng.normal(size=(6, degree + 1))
    wb = rng.normal(size=6) if use_base else None
    l, u = -0.4, 0.9
    slope, olo, ohi, lo, hi = relax_cell(poly, 0.0, wb, l, u)

    x = np.linspace(l, u, 5000)
    vals = poly @ np.vander(x, degree + 1, increasing=True).T
    if use_base:
        vals = vals + wb[:, None] * (x / (1 + np.exp(-x)))[None, :]

    lower = slope[:, None] * x[None, :] + olo[:, None]
    upper = slope[:, None] * x[None, :] + ohi[:, None]
    assert (vals >= lower - 1e-9).all()
    assert (vals <= upper + 1e-9).all()
    assert (vals >= lo[:, None] - 1e-9).all()
    assert (vals <= hi[:, None] + 1e-9).all()


def test_relaxation_exact_on_affine():
    slope, olo, ohi, _, _ = relax_cell(np.array([[0.5, -2.0]]), 0.0, None,
                                       -1.0, 1.0)
    assert abs(slope[0] + 2.0) < 1e-12
    assert ohi[0] - olo[0] < 1e-9


def test_certified_range_brackets_truth():
    f = lambda x: np.sin(3 * np.asarray(x))[None, :]
    lo, hi = certified_range(f, np.array([3.0]), -2.0, 2.0)
    assert lo[0] <= -1.0 and hi[0] >= 1.0
    assert lo[0] > -1.001 and hi[0] < 1.001


# ----------------------------------------------------------------- star sets

def test_star_box_and_affine():
    s = box_star([-1, 0], [2, 3])
    lo, hi = s.bounds()
    assert np.allclose(lo, [-1, 0]) and np.allclose(hi, [2, 3])
    t = s.affine_map(np.array([[1.0, 1.0]]), np.array([0.5]))
    lo, hi = t.bounds()
    assert np.allclose([lo[0], hi[0]], [-0.5, 5.5])


def test_star_constraint_and_emptiness():
    s = box_star([0, 0], [1, 1])
    assert not s.add_constraints(np.array([[1.0, 1.0]]), np.array([0.5])).is_empty()
    assert s.add_constraints(np.array([[1.0, 1.0]]), np.array([-1.0])).is_empty()


def test_star_lift_leaves_old_coords_alone():
    s = box_star([-1.0], [1.0]).lift(2, [-0.5, 0.0], [0.5, 3.0])
    lo, hi = s.bounds()
    assert np.allclose([lo[0], hi[0]], [-1.0, 1.0])
    assert s.n_pred == 3


# --------------------------------------------------------------- reachability

def _sound_check(net, x0, eps, mode, n=60000):
    lo, hi, stats = output_bounds(net, x0, eps, mode=mode)
    elo, ehi = empirical_output_bounds(net, x0, eps, n=n)
    assert (lo <= elo + 1e-9).all(), f"{mode}: lower bound above attainable"
    assert (hi >= ehi - 1e-9).all(), f"{mode}: upper bound below attainable"
    return lo, hi, elo, ehi, stats


@pytest.mark.parametrize("mode", ["hybrid", "approx"])
@pytest.mark.parametrize("degree,use_base", [(1, False), (1, True), (3, True)])
def test_reachability_is_sound(mode, degree, use_base):
    net = KAN([2, 3, 2], seed=3, degree=degree, num_cells=5,
              use_base=use_base, grid_min=-1.5, grid_max=1.5)
    _sound_check(net, np.array([0.2, -0.3]), 0.35, mode)


def test_exact_mode_is_tight():
    """Degree-1, no base: the certified box must coincide with the true image."""
    net = KAN([2, 3, 2], seed=1, degree=1, num_cells=5, use_base=False,
              grid_min=-1.5, grid_max=1.5)
    lo, hi, elo, ehi, stats = _sound_check(net, np.array([0.2, -0.3]), 0.4,
                                           "exact", n=400000)
    assert stats.exact
    assert np.abs(lo - elo).max() < 5e-3
    assert np.abs(hi - ehi).max() < 5e-3


def test_exact_mode_rejects_nonaffine_layer():
    net = KAN([2, 2, 2], seed=0, degree=3, use_base=False)
    with pytest.raises(ValueError, match="piecewise-affine"):
        reach(net, box_star([-0.1, -0.1], [0.1, 0.1]), mode="exact")


def test_hybrid_is_tighter_than_approx():
    net = KAN([2, 3, 2], seed=5, degree=3, num_cells=5, use_base=True,
              grid_min=-1.5, grid_max=1.5)
    x0, eps = np.array([0.1, 0.1]), 0.4
    hlo, hhi, _ = output_bounds(net, x0, eps, mode="hybrid")
    alo, ahi, _ = output_bounds(net, x0, eps, mode="approx")
    assert ((hhi - hlo) <= (ahi - alo) + 1e-9).all()
    assert (hhi - hlo).sum() < (ahi - alo).sum()


def test_out_of_grid_box_is_still_sound():
    """A box straddling the grid edge is the KAN-specific soundness trap."""
    net = KAN([2, 3, 2], seed=7, degree=3, num_cells=5, use_base=True,
              grid_min=-1.0, grid_max=1.0)
    _sound_check(net, np.array([1.0, -1.0]), 0.6, "hybrid")


def test_max_stars_truncation_is_reported_and_still_sound():
    net = KAN([2, 3, 2], seed=9, degree=1, num_cells=8, use_base=False,
              grid_min=-1.5, grid_max=1.5)
    lo, hi, stats = output_bounds(net, np.array([0.0, 0.0]), 0.9, mode="hybrid",
                                  max_stars=2)
    elo, ehi = empirical_output_bounds(net, np.array([0.0, 0.0]), 0.9, n=60000)
    assert stats.split_truncated and stats.truncated_coords > 0
    assert (lo <= elo + 1e-9).all() and (hi >= ehi - 1e-9).all()


def test_zero_radius_recovers_the_point():
    net = KAN([2, 3, 2], seed=2, degree=3, num_cells=5, use_base=True)
    x0 = np.array([0.15, -0.25])
    lo, hi, _ = output_bounds(net, x0, 0.0, mode="hybrid")
    z = net.forward(x0[None, :])[0]
    assert np.abs(lo - z).max() < 1e-6 and np.abs(hi - z).max() < 1e-6


# --------------------------------------------------------------- verification

def test_robust_verdicts_survive_attack():
    """No ROBUST verdict may be contradicted by an adversarial search."""
    net = KAN([2, 4, 2], seed=11, degree=1, num_cells=5, use_base=False,
              grid_min=-1.5, grid_max=1.5)
    rng = np.random.default_rng(0)
    checked = 0
    for x0 in rng.uniform(-0.8, 0.8, size=(6, 2)):
        for eps in (0.05, 0.2, 0.5):
            r = verify_robustness(net, x0, eps, mode="hybrid")
            if r.status == "ROBUST":
                label = int(net.predict(x0[None, :])[0])
                assert falsify(net, x0, eps, label, tries=4000) is None
                checked += 1
            elif r.status == "FALSIFIED" and r.counterexample is not None:
                label = int(net.predict(x0[None, :])[0])
                assert int(net.predict(r.counterexample[None, :])[0]) != label
                assert np.abs(r.counterexample - x0).max() <= eps + 1e-9
    assert checked > 0


def test_exact_mode_is_complete():
    """With exact reachability there is no UNKNOWN."""
    net = KAN([2, 4, 2], seed=13, degree=1, num_cells=5, use_base=False,
              grid_min=-1.5, grid_max=1.5)
    rng = np.random.default_rng(1)
    for x0 in rng.uniform(-0.8, 0.8, size=(5, 2)):
        for eps in (0.1, 0.4):
            assert verify_robustness(net, x0, eps, mode="exact").status != "UNKNOWN"


def test_tiny_radius_is_robust_away_from_boundary():
    net = KAN([2, 4, 2], seed=17, degree=3, num_cells=5, use_base=True,
              grid_min=-1.5, grid_max=1.5)
    rng = np.random.default_rng(2)
    for x0 in rng.uniform(-0.5, 0.5, size=(5, 2)):
        z = net.forward(x0[None, :])[0]
        if abs(z[0] - z[1]) < 0.3:
            continue                                   # too near the boundary
        assert verify_robustness(net, x0, 1e-4, mode="hybrid").status == "ROBUST"


# --------------------------------------------------------------------- model

def test_layer_forward_matches_edge_definition():
    ly = KANLayer(3, 2, num_cells=4, degree=3, use_base=True, seed=0)
    x = np.array([[0.3, -0.6, 0.9]])
    kn, poly = ly.pieces()
    want = np.zeros(2)
    for q in range(2):
        for p in range(3):
            want[q] += eval_piecewise_poly(poly[q, p], kn, x[0, p:p + 1])[0]
            want[q] += ly.w_base[q, p] * (x[0, p] / (1 + np.exp(-x[0, p])))
    assert np.abs(ly.forward(x)[0] - want).max() < 1e-10


def test_training_reduces_loss():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 2))
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 0.5).astype(int)
    net = KAN([2, 6, 2], seed=0, degree=3, num_cells=5, use_base=True,
              grid_min=-1.2, grid_max=1.2)
    before = (net.predict(X) == y).mean()
    net.fit(X, y, epochs=150, lr=0.05)
    assert (net.predict(X) == y).mean() > max(0.9, before)


def test_save_load_roundtrip(tmp_path):
    net = KAN([2, 3, 2], seed=4, degree=3, num_cells=5, use_base=True)
    p = tmp_path / "m.npz"
    net.save(p)
    X = np.random.default_rng(0).uniform(-1, 1, size=(20, 2))
    assert np.abs(KAN.load(p).forward(X) - net.forward(X)).max() < 1e-12


# ------------------------------------------- audit regressions (2026-08-07)

def test_exact_mode_refuses_to_truncate():
    """Truncation in exact mode would silently break completeness; it must
    raise instead (audit finding on Theorem 1 / Corollary 1)."""
    net = KAN([5, 3], seed=0, degree=1, num_cells=5, use_base=False,
              grid_min=-1.5, grid_max=1.5)
    with pytest.raises(RuntimeError, match="max_stars"):
        reach(net, box_star([-1.5] * 5, [1.5] * 5), mode="exact", max_stars=2)


def test_margin_zero_box_outside_grid_has_no_bogus_witness():
    """Outside the grid a no-base KAN is identically zero, so the margin is 0
    on the whole box: the strict property fails, but there is no misclassified
    point, and none may be reported (audit finding on Corollary 1)."""
    net = KAN([2, 2], seed=0, degree=1, use_base=False,
              grid_min=-1.0, grid_max=1.0)
    r = verify_robustness(net, np.array([5.0, 5.0]), 0.5, mode="exact")
    assert r.status == "FALSIFIED"
    assert r.counterexample is None
    assert abs(r.margin) < 1e-9


def test_relaxed_layer_never_reports_exact():
    """A degree-3 + silu layer relaxes at every radius, however tiny; the
    exact flag must never be set for it (audit finding: the snap-to-exact
    branch mislabeled relaxed layers and could produce FALSIFIED without a
    witness on robust queries)."""
    net = KAN([2, 2, 2], seed=0, degree=3, num_cells=5, use_base=True,
              grid_min=-1.5, grid_max=1.5)
    for eps in (1e-8, 1e-4):
        _, _, stats = output_bounds(net, np.array([0.1, -0.2]), eps,
                                    mode="hybrid")
        assert not stats.exact


def test_degree_zero_layer_rejected():
    """Piecewise-constant edges are discontinuous and outside the soundness
    contract of the Lipschitz certificates (audit finding)."""
    with pytest.raises(ValueError, match="degree"):
        KANLayer(2, 2, degree=0)
