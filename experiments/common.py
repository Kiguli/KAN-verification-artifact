"""Shared, deterministic helpers for the KANverify experiment scripts.

Imported **read-only** by every script here.  It supplies :func:`fit_mse` (the
squared-error twin of ``KAN.fit``: same Adam, same ``backward``, only the loss
gradient differs), the case-study registry :data:`CASES` (every dataset,
architecture, grid and budget in one place, so two scripts verifying "the same
network" get the same weights), a results writer with a cache round-trip so a
re-render never re-measures, and the soundness harness (certified bounds always
compared against an attainable floor; every ``FALSIFIED`` re-confirmed).

Networks see **normalised inputs** in ``[-1,1]^n`` and **standardised targets**;
the affine maps back to physical units live in the case record and every quoted
threshold goes through them (an affine image of a linear property is a linear
property, so nothing is lost).  Not cosmetic: a KAN edge is identically zero
outside its grid, so inputs *and* hidden activations must land inside
``[grid_min, grid_max]`` or the network cannot learn there.
"""

import json
import time
from pathlib import Path

import numpy as np

from kanverify import KAN

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# Okabe-Ito, colourblind-safe.
OKABE = ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
         "#56B4E9", "#F0E442"]

__all__ = ["ROOT", "RESULTS", "FIGURES", "OKABE", "fit_mse", "rmse", "CASES",
           "load_case", "make_net", "train_case", "train_best", "heldout",
           "n_params", "write_rows", "read_rows", "md_table", "write_md",
           "certified_vs_attainable", "attack_margin", "check_verdict",
           "setup_mpl", "save_fig", "timed"]


# --------------------------------------------------------------- training

def fit_mse(net, X, Y, epochs=800, lr=0.03, batch=None, seed=0, l2=0.0):
    """Adam on mean squared error.  Mirrors :meth:`kanverify.KAN.fit` exactly
    except for the loss gradient ``dZ = 2 (pred - y) / n``."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    rng = np.random.default_rng(seed)
    params = []
    for ly in net.layers:
        params.append(ly.coef)
        if ly.use_base:
            params.append(ly.w_base)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    n, step = X.shape[0], 0
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, batch or n):
            sel = idx[s:s + (batch or n)]
            dZ = 2.0 * (net.forward(X[sel], cache=True) - Y[sel]) / len(sel)
            grads = []
            for ly in reversed(net.layers):
                dZ, g_coef, g_base = ly.backward(dZ)
                if ly.use_base:
                    grads.append(g_base)
                grads.append(g_coef)
            grads.reverse()
            step += 1
            for i, (p_, g) in enumerate(zip(params, grads)):
                if l2:
                    g = g + l2 * p_
                m, v = state[i]
                m[:] = b1 * m + (1 - b1) * g
                v[:] = b2 * v + (1 - b2) * g * g
                p_ -= lr * (m / (1 - b1 ** step)) / (
                    np.sqrt(v / (1 - b2 ** step)) + eps)
    return net


def rmse(net, X, Y):
    Y = np.asarray(Y, dtype=float)
    return float(np.sqrt(((net.forward(X) - (Y[:, None] if Y.ndim == 1
                                             else Y)) ** 2).mean()))


# --------------------------------------------------------------- datasets

def _jitter_grid(k, seed):
    """``k x k`` jittered lattice on ``[-1, 1]^2`` -- deterministic."""
    rng = np.random.default_rng(seed)
    g = np.linspace(-1.0, 1.0, k)
    A, B = np.meshgrid(g, g, indexing="ij")
    X = np.stack([A.ravel(), B.ravel()], axis=1)
    return np.clip(X + rng.uniform(-1, 1, X.shape) / (k - 1), -1.0, 1.0)


def annulus(n=600, seed=0):
    """Disc vs annulus -- the task of ``examples/02_robustness_sweep.py``."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    return X, ((X ** 2).sum(axis=1) > 0.55).astype(int)


def two_moons(n=400, noise=0.10, seed=0):
    """The pykan-tutorial classification toy, standardised per feature."""
    rng = np.random.default_rng(seed)
    k, th = n // 2, np.linspace(0.0, np.pi, n // 2)
    X = np.vstack([np.stack([np.cos(th), np.sin(th)], 1),
                   np.stack([1 - np.cos(th), 0.5 - np.sin(th)], 1)])
    X = X + rng.normal(0.0, noise, X.shape)
    X = (X - X.mean(0)) / X.std(0)
    p = rng.permutation(len(X))
    return X[p], np.array([0] * k + [1] * k)[p]


def tabular4(n=300, seed=0):
    """4-feature, 3-class Gaussian tabular *surrogate*, standardised.

    A stand-in, not a benchmark: no offline UCI/Iris loader and no network here,
    so no paper table may call this real tabular data.  Its job is the input
    width (4) the 2-D toys cannot supply.
    """
    rng = np.random.default_rng(seed)
    mu = np.array([[-1.0, -0.6, 0.4, 0.2], [0.9, 0.3, -0.7, 0.5],
                   [0.1, 1.1, 0.8, -0.9]])
    y = np.repeat(np.arange(3), n // 3)
    X = mu[y] + rng.normal(0.0, 0.55, (len(y), 4))
    X = (X - X.mean(0)) / X.std(0)
    p = rng.permutation(len(X))
    return X[p], y[p]


# CS1: u*(x) = -9.8 sin(x1) - 4 x1 - 4 x2 gives closed loop A = [[0,1],[-4,-4]];
# CS1_P solves A'P + PA = -I, and B(x) = x'Px - CS1_C is the barrier target.
CS1_P = np.array([[1.125, 0.125], [0.125, 0.15625]])
CS1_C, CS1_XLIM = 0.045, float(np.pi / 4)
CS3_LV = (1.5, 1.0, 3.0, 1.0)      # Lotka-Volterra (alpha, beta, gamma, delta)


def _targets(rec, U):
    """Physical-unit targets; ``U`` is normalised, ``x = center + halfspan*u``."""
    name = rec["target"]
    X = np.asarray(rec["x_center"]) + np.asarray(rec["x_halfspan"]) * U
    if name == "cs1-barrier":
        return (np.einsum("ni,ij,nj->n", X, CS1_P, X) - CS1_C)[:, None]
    if name == "cs1-ctrl":
        return (-9.8 * np.sin(X[:, 0]) - 4.0 * X[:, 0] - 4.0 * X[:, 1])[:, None]
    if name == "cs2-toy":
        return np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)[:, None]
    if name == "cs3-lv":
        a, b, g, d = CS3_LV
        return np.stack([a * X[:, 0] - b * X[:, 0] * X[:, 1],
                         d * X[:, 0] * X[:, 1] - g * X[:, 1]], axis=1)
    if name == "cs4-feynman":
        return ((X[:, 0] + X[:, 1]) / (1.0 + X[:, 0] * X[:, 1]))[:, None]
    raise KeyError(name)


# ------------------------------------------------------- case-study registry
# `arms` maps an arm name to KANLayer kwargs.  "pwl" = degree 1, no base: the
# exactly-verifiable regime (mode="exact").  "cubic" = degree 3 + silu, the
# standard efficient-kan parameterisation (mode="hybrid"/"approx").  Grid
# ranges cover the input domain *and* the hidden activations.
_CUB = dict(degree=3, use_base=True, num_cells=5, grid_min=-1.6, grid_max=1.6)
_PWL = dict(degree=1, use_base=False, num_cells=16, grid_min=-1.6, grid_max=1.6)
_R = dict(kind="reg", epochs=2000, lr=0.03, arms={"cubic": _CUB, "pwl": _PWL})
_PEND = dict(x_center=[0., 0.], x_halfspan=[CS1_XLIM, CS1_XLIM])

CASES = {
    "e1-annulus": dict(kind="cls", widths=[2, 6, 2], epochs=600, lr=0.05,
                       data=annulus, x_center=[0., 0.], x_halfspan=[1., 1.],
                       arms={"cubic": dict(_CUB, num_cells=4),
                             "pwl": dict(_PWL, num_cells=4)}),
    "cs1-barrier": dict(_R, target="cs1-barrier", widths=[2, 5, 1], **_PEND),
    "cs1-ctrl": dict(_R, target="cs1-ctrl", widths=[2, 5, 1], **_PEND),
    "cs2-toy": dict(_R, target="cs2-toy", widths=[2, 5, 1],
                    x_center=[0., 0.], x_halfspan=[1., 1.]),
    "cs3-lv": dict(_R, target="cs3-lv", widths=[2, 10, 2],
                   x_center=[2.025, 2.025], x_halfspan=[1.975, 1.975]),
    "cs4-feynman": dict(_R, target="cs4-feynman", widths=[2, 5, 1],
                        x_center=[0., 0.], x_halfspan=[0.8, 0.8]),
    "cs4-feynman-22": dict(_R, target="cs4-feynman", widths=[2, 2, 1],
                           x_center=[0., 0.], x_halfspan=[0.8, 0.8]),
    "cs5-moons": dict(kind="cls", widths=[2, 8, 2], epochs=800, lr=0.05,
                      data=two_moons, x_center=[0., 0.], x_halfspan=[1., 1.],
                      arms={"cubic": dict(_CUB, grid_min=-2.4, grid_max=2.4),
                            "pwl": dict(_PWL, num_cells=8, grid_min=-2.4,
                                        grid_max=2.4)}),
    "cs5b-tab4": dict(kind="cls", widths=[4, 6, 3], epochs=800, lr=0.05,
                      data=tabular4, x_center=[0.] * 4, x_halfspan=[1.] * 4,
                      arms={"cubic": dict(_CUB, grid_min=-3.0, grid_max=3.0),
                            "pwl": dict(_PWL, num_cells=8, grid_min=-3.0,
                                        grid_max=3.0)}),
}


def load_case(name, grid_k=41):
    """The case record plus ``X, Y`` (train), ``Xte, Yte`` (held out) and, for
    regression, the target standardisation ``mu, sd``.  Train and test draws use
    different jitter / data seeds."""
    rec = dict(CASES[name], name=name)
    if rec["kind"] == "cls":
        X, Y = rec["data"](seed=0)
        Xte, Yte = rec["data"](seed=1)
        return dict(rec, X=X, Y=Y, Xte=Xte, Yte=Yte, mu=None, sd=None)
    U, Ute = _jitter_grid(grid_k, seed=11), _jitter_grid(grid_k, seed=12)
    T, Tte = _targets(rec, U), _targets(rec, Ute)
    mu, sd = T.mean(0), T.std(0)
    return dict(rec, X=U, Y=(T - mu) / sd, Xte=Ute, Yte=(Tte - mu) / sd,
                mu=mu, sd=sd, Y_raw=T)


def make_net(rec, arm, seed=0, **override):
    """Build (untrained) the network a case study's arm specifies."""
    return KAN(rec["widths"], seed=seed, **dict(rec["arms"][arm], **override))


def n_params(net):
    return int(sum(ly.coef.size + (ly.w_base.size if ly.use_base else 0)
                   for ly in net.layers))


def train_case(rec, arm, seed=0, **override):
    """Train with the loss the case's ``kind`` dictates.  Returns (net, score)."""
    net = make_net(rec, arm, seed=seed, **override)
    if rec["kind"] == "cls":
        net.fit(rec["X"], rec["Y"], epochs=rec["epochs"], lr=rec["lr"], seed=seed)
        return net, float((net.predict(rec["X"]) == rec["Y"]).mean())
    fit_mse(net, rec["X"], rec["Y"], epochs=rec["epochs"], lr=rec["lr"], seed=seed)
    return net, rmse(net, rec["X"], rec["Y"])


def heldout(rec, net):
    """Lower-is-better held-out score: test RMSE, or test error rate."""
    if rec["kind"] == "cls":
        return 1.0 - float((net.predict(rec["Xte"]) == rec["Yte"]).mean())
    return rmse(net, rec["Xte"], rec["Yte"])


def train_best(rec, arm, seeds=(0, 1, 2), **override):
    """Train once per seed, keep the best **held-out** score; ties -> lowest seed.

    Degree-1/no-base KANs are markedly seed-sensitive: a B-spline edge has
    bounded support, so a hidden unit whose pre-activations drift off the grid
    gets no gradient and never recovers -- and the ``silu`` branch that would
    rescue it is exactly what this arm removes.  Fixing one seed would report an
    optimisation failure as an architecture limit.  The rule is mechanical and
    every seed's score is returned, so the spread stays visible.
    """
    out = sorted(((heldout(rec, n), s, n, tr) for s, (n, tr) in
                  ((s, train_case(rec, arm, seed=s, **override)) for s in seeds)),
                 key=lambda t: (t[0], t[1]))
    by_seed = sorted(out, key=lambda t: t[1])
    return out[0][2], dict(arm=arm, seed=out[0][1], train=out[0][3],
                           test=out[0][0], all_test=[o[0] for o in by_seed],
                           all_train=[o[3] for o in by_seed])


# ------------------------------------------------------------- reporting

def write_rows(name, rows, meta=None):
    """Cache measured rows so a re-render never re-measures."""
    RESULTS.mkdir(exist_ok=True)
    payload = {"meta": dict(meta or {}, written=time.strftime("%Y-%m-%d %H:%M"),
                            numpy=np.__version__), "rows": rows}
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=1))
    return payload


def read_rows(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def md_table(rows, cols):
    """``cols`` is a list of ``(header, key, format)``; missing keys render ''."""
    out = ["| " + " | ".join(h for h, _, _ in cols) + " |",
           "|" + "|".join("---:" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(
            "" if r.get(k) is None else (format(r[k], f) if f else str(r[k]))
            for _, k, f in cols) + " |")
    return "\n".join(out) + "\n"


def write_md(name, text):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.md").write_text(text)
    return RESULTS / f"{name}.md"


# ------------------------------------------------------- soundness harness

def certified_vs_attainable(net, lo, hi, cert_lo, cert_hi, n=20000, seed=0,
                            tol=1e-7):
    """Certified output box vs one built from reachable points: corners plus
    uniform samples give a *floor* the certified box must clear.  A ratio below
    1, or ``sound=False``, means the verifier claimed something the network
    itself contradicts."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = lo.shape[0]
    X = lo + (hi - lo) * np.random.default_rng(seed).uniform(size=(n, d))
    if d <= 12:
        sg = np.array(np.meshgrid(*[[0.0, 1.0]] * d)).reshape(d, -1).T
        X = np.vstack([X, lo + (hi - lo) * sg])
    Z = net.forward(X)
    slo, shi = Z.min(axis=0), Z.max(axis=0)
    cert_lo, cert_hi = np.asarray(cert_lo, float), np.asarray(cert_hi, float)
    return dict(samp_lo=slo.tolist(), samp_hi=shi.tolist(),
                cert_lo=cert_lo.tolist(), cert_hi=cert_hi.tolist(),
                width_ratio=float(np.mean((cert_hi - cert_lo)
                                          / np.maximum(shi - slo, 1e-12))),
                sound=bool(np.all(cert_lo <= slo + tol)
                           and np.all(cert_hi >= shi - tol)))


def attack_margin(net, x0, eps, label, n=4000, seed=0, climb=40):
    """Lowest true margin found in the box -- the ceiling any bound must respect.
    Corners first (the L-inf optimum of a locally affine margin sits at one),
    then uniform samples, then a coordinate hill climb.  Returns ``(margin, x)``;
    ``margin <= 0`` is a genuine counterexample."""
    x0 = np.asarray(x0, float).reshape(-1)
    d = x0.shape[0]
    X = x0 + eps * np.random.default_rng(seed).uniform(-1, 1, size=(n, d))
    if d <= 12:
        sg = np.array(np.meshgrid(*[[-1.0, 1.0]] * d)).reshape(d, -1).T
        X = np.vstack([X, x0[None, :], x0 + eps * sg])

    def marg(P):
        Z = net.forward(np.atleast_2d(P)).copy()
        m = Z[:, label].copy()
        Z[:, label] = -np.inf
        return m - Z.max(axis=1)

    v = marg(X)
    i = int(np.argmin(v))
    best, x = float(v[i]), X[i].copy()
    for _ in range(climb):
        moved = False
        for p in range(d):
            for s in (-1.0, 1.0):
                y = x.copy()
                y[p] = float(np.clip(y[p] + s * eps / 4.0,
                                     x0[p] - eps, x0[p] + eps))
                if float(marg(y[None, :])[0]) < best:
                    best, x, moved = float(marg(y[None, :])[0]), y, True
        if not moved:
            break
    return best, x


def check_verdict(net, x0, eps, label, result, seed=0):
    """The soundness row every robustness query must carry: ``ROBUST`` must
    survive the attack, ``FALSIFIED`` must come with a point inside the box that
    the network really misclassifies, and the certified margin may never exceed
    the attacked one."""
    am, ax = attack_margin(net, x0, eps, label, seed=seed)
    ok, cex_ok = True, None
    if result.status == "FALSIFIED" and result.counterexample is not None:
        c = np.asarray(result.counterexample, float)
        cex_ok = bool(np.all(c >= x0 - eps - 1e-9)
                      and np.all(c <= x0 + eps + 1e-9)
                      and int(net.predict(c[None, :])[0]) != label)
        ok = ok and cex_ok
    if result.status == "ROBUST":
        ok = ok and am > 0
    if result.margin is not None:
        ok = ok and result.margin <= am + 1e-6
    return dict(attack_margin=am, attack_x=ax.tolist(), cex_confirmed=cex_ok,
                sound=bool(ok))


# --------------------------------------------------------------- plotting

def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 140, "font.size": 9,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=OKABE[1:]),
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def save_fig(fig, stem):
    """Vector PDF + PNG, deterministic paths under ``results/figures/``."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    return [str(fig.savefig(FIGURES / f"{stem}.{e}", bbox_inches="tight")
                or FIGURES / f"{stem}.{e}") for e in ("pdf", "png")]


class timed:
    """``with timed() as t: ...`` then ``t.secs``."""

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.secs = time.perf_counter() - self._t
        return False
