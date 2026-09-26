"""Soundness tests for the native alpha-CROWN and BaB (beta-CROWN-style)
members of E19 (``experiments/alpha_crown_member.py``,
``experiments/beta_crown_member.py``)."""

import sys
from pathlib import Path

import numpy as np
import pytest

_EXP = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(_EXP))

from kanverify import KAN                                          # noqa: E402

import alpha_crown_member as AC                                  # noqa: E402
import beta_crown_member as BC                                   # noqa: E402
import crown_member as CM                                        # noqa: E402

ARMS = {"pwl": dict(degree=1, use_base=False, num_cells=6),
        "cubic": dict(degree=3, use_base=True, num_cells=5)}


def _net(arm, widths, seed):
    return KAN(widths, seed=seed, grid_min=-1.5, grid_max=1.5, **ARMS[arm])


def _samples(lo, hi, n, seed):
    rng = np.random.default_rng(seed)
    d = lo.size
    X = lo + (hi - lo) * rng.random((n, d))
    corn = np.array(np.meshgrid(*[[0.0, 1.0]] * d)).reshape(d, -1).T
    return np.vstack([X, lo + (hi - lo) * corn])


def _boxes(d, seed, n=6):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = rng.uniform(-1.8, 1.8, size=d)            # includes out-of-grid tails
        e = rng.uniform(0.02, 0.9)
        out.append((c - e, c + e))
    return out


@pytest.mark.parametrize("arm", ["pwl", "cubic"])
@pytest.mark.parametrize("widths", [[2, 5, 3], [3, 4, 2], [4, 3]])
def test_alpha_objectives_sound(arm, widths):
    """Certified lower (and, by negation, upper) bounds of random linear
    objectives never exceed the sampled minimum (never undercut the max)."""
    for s in range(3):
        net = _net(arm, widths, seed=10 * s + len(widths))
        rng = np.random.default_rng(s)
        n_out, n_in = widths[-1], widths[0]
        for lo, hi in _boxes(n_in, s):
            Cm = rng.normal(size=(3, n_out))
            Am = rng.normal(size=(3, n_in)) * 0.3
            dm = rng.normal(size=3)
            r = AC.alpha_objectives(net, lo, hi, Cm, Am, dm, iters=30)
            X = _samples(lo, hi, 20000, s)
            V = net.forward(X) @ Cm.T + X @ Am.T + dm[None, :]
            assert np.all(r["lb"] <= V.min(0) + 1e-9), (r["lb"], V.min(0))
            assert np.all(r["lb_init"] <= V.min(0) + 1e-9)
            assert np.all(r["lb"] >= r["lb_init"])          # keep-best
            # the reported corner is inside the box
            assert np.all(r["x"] >= lo - 1e-12) and np.all(r["x"] <= hi + 1e-12)


@pytest.mark.parametrize("arm", ["pwl", "cubic"])
def test_alpha_margin_sound_and_never_below_crown(arm):
    """Robustness margin: alpha <= sampled min margin, and alpha >= E13's
    CROWN-style member (elided) up to rounding."""
    for s in range(4):
        net = _net(arm, [2, 6, 3], seed=100 + s)
        rng = np.random.default_rng(s)
        for _ in range(5):
            x0 = rng.uniform(-1.2, 1.2, size=2)
            eps = float(rng.uniform(0.02, 0.4))
            lo, hi = x0 - eps, x0 + eps
            label = int(net.predict(x0[None, :])[0])
            r = AC.alpha_margin(net, lo, hi, label, iters=40)
            X = _samples(lo, hi, 20000, s)
            Z = net.forward(X)
            m = Z[:, label][:, None] - np.delete(Z, label, axis=1)
            assert r["bound"] <= m.min() + 1e-9
            st = CM.crown_stack(net, lo, hi, intermediates="crown")
            ce = CM.margin(net, lo, hi, label, elide=True, stack=st)["bound"]
            cp = CM.margin(net, lo, hi, label, elide=False, stack=st)["bound"]
            assert r["bound"] >= max(ce, cp) - 1e-9
            assert r["bound"] >= r["bound_init"]


@pytest.mark.parametrize("arm", ["pwl", "cubic"])
def test_coord_offsets_certified(arm):
    """Certified offsets bound phi(x) - a x on a dense grid, for arbitrary
    slopes, multi-cell ranges and zero tails."""
    net = _net(arm, [3, 4], seed=7)
    kn, pc, wb = AC.layer_parts(net.layers[0])
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = int(rng.integers(3))
        lo = float(rng.uniform(-2.5, 1.5))
        hi = lo + float(rng.uniform(0.0, 1.5))
        S_lo = rng.normal(size=(3, 4)) * 2
        S_hi = rng.normal(size=(3, 4)) * 2
        olo, ohi = AC.coord_offsets(pc[:, p], None if wb is None else wb[:, p],
                                    kn, lo, hi, S_lo, S_hi)
        xs = np.linspace(lo, hi, 50001)
        phi = AC._phi_fn(pc[:, p], None if wb is None else wb[:, p], kn)(xs)
        vlo = (phi[None] - S_lo[..., None] * xs).min(-1)
        vhi = (phi[None] - S_hi[..., None] * xs).max(-1)
        assert np.all(olo <= vlo + 1e-12)
        assert np.all(ohi >= vhi - 1e-12)


@pytest.mark.parametrize("arm", ["pwl", "cubic"])
def test_beta_split_bounds_sound(arm):
    """With hidden split constraints and arbitrary betas >= 0 the bound is a
    lower bound of the objective over the constrained subdomain."""
    net = _net(arm, [2, 5, 2], seed=3)
    rng = np.random.default_rng(1)
    for _ in range(8):
        x0 = rng.uniform(-1, 1, size=2)
        eps = float(rng.uniform(0.1, 0.5))
        lo, hi = x0 - eps, x0 + eps
        X = _samples(lo, hi, 40000, 0)
        H = net.layers[0].forward(X)
        h = int(rng.integers(5))
        t = float(np.median(H[:, h]))
        Cm = np.array([[1.0, -1.0], [-1.0, 1.0]])
        for side in (0, 1):
            slo, shi = np.full(5, -np.inf), np.full(5, np.inf)
            if side == 0:
                shi[h] = t
                mask = H[:, h] <= t
            else:
                slo[h] = t
                mask = H[:, h] >= t
            pr = AC.KANAlpha(net, lo, hi, Cm, hsplit=(slo, shi))
            beta = (rng.uniform(0, 3, size=(2, 5)), rng.uniform(0, 3, size=(2, 5)))
            r = pr.run(iters=30, beta0=beta)
            V = net.forward(X[mask]) @ Cm.T
            assert np.all(r["lb"] <= V.min(0) + 1e-9)


@pytest.mark.parametrize("arm", ["pwl", "cubic"])
def test_bab_sound(arm):
    """BaB: ROBUST only when no sampled point is misclassified, the bound
    never exceeds the sampled margin, FALSIFIED carries a re-executed
    counterexample."""
    net = _net(arm, [2, 6, 3], seed=11)
    rng = np.random.default_rng(5)
    for _ in range(8):
        x0 = rng.uniform(-1.2, 1.2, size=2)
        eps = float(rng.uniform(0.05, 0.4))
        lo, hi = x0 - eps, x0 + eps
        label = int(net.predict(x0[None, :])[0])
        r = BC.bab_margin(net, lo, hi, label, time_limit=5.0)
        X = _samples(lo, hi, 20000, 1)
        Z = net.forward(X)
        m = Z[:, label][:, None] - np.delete(Z, label, axis=1)
        if r["verdict"] == "ROBUST":
            assert m.min() > 0
        if r["verdict"] == "FALSIFIED":
            c = r["cex"]
            assert np.all(c >= lo - 1e-12) and np.all(c <= hi + 1e-12)
            assert int(net.predict(c[None, :])[0]) != label
        if r["bound"] is not None:
            assert r["bound"] <= m.min() + 1e-9


def test_pwl_bab_complete_small():
    """Degree-1 no-base: BaB decides every query of a small net quickly."""
    net = _net("pwl", [2, 4, 2], seed=21)
    rng = np.random.default_rng(9)
    for _ in range(6):
        x0 = rng.uniform(-1, 1, size=2)
        eps = float(rng.uniform(0.05, 0.3))
        label = int(net.predict(x0[None, :])[0])
        r = BC.bab_margin(net, x0 - eps, x0 + eps, label, time_limit=30.0)
        assert r["verdict"] in ("ROBUST", "FALSIFIED")
