"""E23 -- training the deeper KANs of the depth study.

Three families, each at depth D in {2, 3, 4}, both arms (``cubic`` = degree 3
+ SiLU, ``pwl`` = degree 1, no base):

``mnist``    [784,32,10], [784,32,16,10], [784,32,32,16,10] (same first layer,
             comparable parameter count), MNIST, softmax cross-entropy.
``cartpole`` [4,16,1], [4,8,8,1], [4,8,8,8,1]: a KAN controller for the
             4-state nonlinear cart-pole, trained by imitation of a saturated
             LQR controller ``u = U tanh(-K s / U)``.
``lorenz``   [3,16,3], [3,8,8,3], [3,8,8,8,3]: a KAN-ODE vector field of the
             Lorenz-63 system (sigma 10, rho 28, beta 8/3).

The zero-tail trap of E9/E12b (hidden activations escaping the next layer's
spline support, where every edge is identically zero and receives no gradient)
is avoided by E12b's fix applied to **every** hidden layer: the grid of layer
``l >= 1`` is placed on the measured distribution of its inputs at
initialisation (``e12b_depth2.pct_grid``) and re-placed after every epoch by
E12b's function-preserving least-squares re-grid (``e12b_depth2.regrid_layer``),
each re-grid gated (held-out metric change <= tolerance, else reverted).

Training runs in PyTorch (float32, at most ``THREADS`` threads) on a module
that evaluates exactly kanverify's B-spline basis (Cox--de Boor on
``kanverify.spline.knot_vector``, last cell closed, zero outside the extended
knots); every reported metric is measured on the **kanverify** network (float64)
after the coefficients are copied back, and gate T-EQ checks the two forwards
agree.

Outputs: ``data/e23/<name>.npz`` (+ ``.meta.json``), the release-format files
``benchmarks/nets/<name>.npz``, ``benchmarks/props/<name>.json`` and
``<name>_queries.npz`` (written by ``export``), and ``results/e23_train.json``.

Usage::

    python experiments/e23_train.py mnist [--arms cubic,pwl] [--depths 2,3,4]
    python experiments/e23_train.py cartpole
    python experiments/e23_train.py lorenz
    python experiments/e23_train.py export
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("E23_THREADS", "5"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = str(THREADS)

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

torch.set_num_threads(THREADS)

import common as C                                               # noqa: E402
import e12b_depth2 as E12B                                       # noqa: E402
import mnist as M                                                # noqa: E402
from kanverify import KAN                                          # noqa: E402
from kanverify.kan import KANLayer                                 # noqa: E402

ID = "e23_train"
DATA = C.ROOT / "data" / "e23"
BENCH = C.ROOT / "benchmarks"
SCHEMA_V2 = "kan-benchmark/v2"

ARCH = {
    "mnist": {2: [784, 32, 10], 3: [784, 32, 16, 10], 4: [784, 32, 32, 16, 10]},
    "cartpole": {2: [4, 16, 1], 3: [4, 8, 8, 1], 4: [4, 8, 8, 8, 1]},
    "lorenz": {2: [3, 16, 3], 3: [3, 8, 8, 3], 4: [3, 8, 8, 8, 3]},
}
ARM_KW = {
    "mnist": {"cubic": dict(num_cells=5, degree=3, use_base=True),
              "pwl": dict(num_cells=5, degree=1, use_base=False)},
    "cartpole": {"cubic": dict(num_cells=5, degree=3, use_base=True),
                 "pwl": dict(num_cells=8, degree=1, use_base=False)},
    "lorenz": {"cubic": dict(num_cells=5, degree=3, use_base=True),
               "pwl": dict(num_cells=8, degree=1, use_base=False)},
}
GRID0 = {"mnist": (0.0, 1.0), "cartpole": (-1.0, 1.0), "lorenz": (-1.0, 1.0)}
NET_SEED = 0
# (lr, epochs, seed).  Recipe B (all six MNIST nets): recipe A (lr 0.01, a
# re-grid per epoch; kept in data/e23/recipeA) trained D2/D3 but diverged at
# D4 in epoch 1 (layer-3 inputs left their support within the epoch).
MNIST_PLAN = [(0.003, 3, 0), (0.001, 3, 1), (0.0003, 2, 2)]
MNIST_BATCH = 128
MNIST_CLIP = 1.0                # gradient-norm clipping
DENSE_EPOCHS = 2                # epochs with a re-grid every quarter epoch
SEGMENTS = 4
N_FIT = 55000                   # training images; the last 5000 are held out
                                # for the re-grid gate (never the test set)
REG_PLAN = [(0.01, 6, 0), (0.003, 6, 1), (0.001, 4, 2)]     # epochs of N_TRAIN
REG_BATCH = 256
REGRID_TOL_ACC = 0.005          # E12b's D-C2
REGRID_TOL_REL = 0.05           # regression: relative RMSE may grow <= 5 %
N_H = 5000                      # fixed prefix the re-grid is measured on
ACC_GATE = 0.90                 # an MNIST arm enters E23 iff held-out >= 0.90


def _name(fam, D, arm):
    return f"{fam}-e23-d{D}-{arm}"


def _j(o):
    return E12B._j(o)


def weights_sha256(net):
    return M.weights_sha256(net)


def n_params(net):
    return M.n_params(net)


# ====================================================================
#                 torch twin of a kanverify KAN (training only)
# ====================================================================

def _basis_t(x, t, k):
    """kanverify.spline.bspline_basis, in torch (identical recursion)."""
    b = ((x[..., None] >= t[:-1]) & (x[..., None] < t[1:])).to(x.dtype)
    last = (x == t[-1]).to(x.dtype)
    b = torch.cat([b[..., :-1], torch.maximum(b[..., -1:], last[..., None])],
                  -1)
    for kk in range(1, k + 1):
        ld = t[kk:-1] - t[:-kk - 1]
        rd = t[kk + 1:] - t[1:-kk]
        left = (x[..., None] - t[:-kk - 1]) / ld * b[..., :-1]
        right = (t[kk + 1:] - x[..., None]) / rd * b[..., 1:]
        b = left + right
    return b


class TKAN(torch.nn.Module):
    def __init__(self, net, dtype=torch.float32):
        super().__init__()
        self.spec = []
        self.coef = torch.nn.ParameterList()
        self.base = torch.nn.ParameterList()
        self.knots = []
        for ly in net.layers:
            self.spec.append((ly.degree, ly.use_base))
            self.coef.append(torch.nn.Parameter(
                torch.tensor(ly.coef, dtype=dtype)))
            self.base.append(torch.nn.Parameter(
                torch.tensor(ly.w_base if ly.use_base else
                             np.zeros((ly.n_out, ly.n_in)), dtype=dtype),
                requires_grad=bool(ly.use_base)))
            self.knots.append(torch.tensor(ly.knots, dtype=dtype))
        self.dtype = dtype

    def forward(self, x):
        for i, (k, ub) in enumerate(self.spec):
            B = _basis_t(x, self.knots[i], k)
            z = torch.einsum("npi,qpi->nq", B, self.coef[i])
            if ub:
                z = z + torch.nn.functional.silu(x) @ self.base[i].T
            x = z
        return x

    def copy_to(self, net):
        for i, ly in enumerate(net.layers):
            ly.coef = self.coef[i].detach().double().numpy().copy()
            if ly.use_base:
                ly.w_base = self.base[i].detach().double().numpy().copy()


def init_net(widths, kw, g0, seed=NET_SEED):
    """KAN.__init__'s per-layer seed rule (E12b's construction); layer 0 on
    ``g0``, hidden grids placeholders (placed by :func:`place_grids`)."""
    rng = np.random.default_rng(seed)
    seeds = [int(rng.integers(1 << 30)) for _ in range(len(widths) - 1)]
    net = KAN.__new__(KAN)
    net.layers = [KANLayer(widths[i], widths[i + 1], g0[0], g0[1],
                           kw["num_cells"], kw["degree"], kw["use_base"],
                           seed=seeds[i]) for i in range(len(widths) - 1)]
    return net


def hidden_inputs(net, X, l, bs=2000):
    """Inputs of layer ``l`` on ``X`` (batched)."""
    out = []
    for i in range(0, len(X), bs):
        H = X[i:i + bs]
        for ly in net.layers[:l]:
            H = ly.forward(H)
        out.append(H)
    return np.vstack(out)


def place_grids(net, Xh):
    """E12b's pct-init, layer by layer: layer l's grid on the percentile grid
    of its inputs as computed by the (already placed) layers before it.  The
    coefficients are left as initialised (a grid placement, not a refit)."""
    g = []
    for l in range(1, len(net.layers)):
        H = hidden_inputs(net, Xh, l)
        lo, hi = E12B.pct_grid(H)
        old = net.layers[l]
        new = KANLayer(old.n_in, old.n_out, lo, hi, old.num_cells, old.degree,
                       old.use_base, seed=0)
        new.coef = old.coef.copy()
        if old.use_base:
            new.w_base = old.w_base.copy()
        net.layers[l] = new
        g.append([float(lo), float(hi)])
    return g


def inside_fracs(net, Xh):
    out = []
    for l in range(1, len(net.layers)):
        H = hidden_inputs(net, Xh, l)
        out.append(float(E12B.inside_frac(H, net.layers[l])))
    return out


def regrid_all(net, Xh, metric, tol, better="high"):
    """E12b's function-preserving re-grid of every hidden layer, in layer
    order, each gated by ``|delta metric| <= tol`` (else reverted)."""
    log = []
    m0 = metric(net)
    for l in range(1, len(net.layers)):
        H = hidden_inputs(net, Xh, l)
        g = E12B.pct_grid(H)
        old = net.layers[l]
        new, resid = E12B.regrid_layer(old, H, g)
        net.layers[l] = new
        m1 = metric(net)
        ok = abs(m1 - m0) <= tol(m0)
        mb = m0
        if not ok:
            net.layers[l] = old
        else:
            m0 = m1
        log.append(dict(layer=l, g=[float(g[0]), float(g[1])],
                        metric_before=float(mb),
                        metric_after=float(m1), accepted=bool(ok),
                        lstsq_residual=float(resid)))
    return log


# ====================================================================
#                                MNIST
# ====================================================================

def mnist_data():
    dat = M.load_mnist(M.DATA, log=lambda *a, **k: None)
    return dat


def _acc(net, X, Y):
    return float((M.predict_batched(net, X) == Y).mean())


def train_mnist(D, arm, dat, log=print):
    name = _name("mnist", D, arm)
    npz, mp = DATA / f"{name}.npz", DATA / f"{name}.meta.json"
    if npz.exists() and mp.exists():
        net = KAN.load(npz)
        meta = json.loads(mp.read_text())
        meta["from_cache"] = True
        meta["cache_roundtrip_ok"] = bool(weights_sha256(net)
                                          == meta["weights_sha256"])
        return net, meta
    widths = ARCH["mnist"][D]
    kw = ARM_KW["mnist"][arm]
    net = init_net(widths, kw, GRID0["mnist"])
    Xtr, Ytr, Xte, Yte = dat["Xtr"], dat["Ytr"], dat["Xte"], dat["Yte"]
    Xfit, Yfit = Xtr[:N_FIT], Ytr[:N_FIT]
    Xval, Yval = Xtr[N_FIT:], Ytr[N_FIT:]
    Xh = Xtr[:N_H]
    t_all = time.perf_counter()
    g_init = place_grids(net, Xh)
    ins0 = inside_fracs(net, Xh)
    log(f"  {name}: init grids {g_init} inside {ins0}")
    Xt = torch.tensor(Xfit, dtype=torch.float32)
    Yt = torch.tensor(Yfit, dtype=torch.long)
    epochs, regrids = [], []
    ep_i = 0
    for lr, ne, sd in MNIST_PLAN:
        for e in range(ne):
            t0 = time.perf_counter()
            perm = np.random.default_rng(1000 * sd + e).permutation(len(Xfit))
            nseg = SEGMENTS if ep_i < DENSE_EPOCHS else 1
            cuts = np.linspace(0, len(perm), nseg + 1).astype(int)
            tot, rgs = 0.0, []
            for g in range(nseg):
                tk = TKAN(net)
                opt = torch.optim.Adam(tk.parameters(), lr=lr)
                seg = perm[cuts[g]:cuts[g + 1]]
                for s in range(0, len(seg), MNIST_BATCH):
                    idx = torch.as_tensor(seg[s:s + MNIST_BATCH])
                    loss = torch.nn.functional.cross_entropy(tk(Xt[idx]),
                                                             Yt[idx])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(tk.parameters(), MNIST_CLIP)
                    opt.step()
                    tot += float(loss.detach()) * len(idx)
                tk.copy_to(net)
                rgs.append(regrid_all(net, Xh, lambda n: _acc(n, Xval, Yval),
                                      lambda m: REGRID_TOL_ACC))
            acc = _acc(net, Xte, Yte)
            vacc = _acc(net, Xval, Yval)
            ins = inside_fracs(net, Xh)
            epochs.append(dict(epoch=ep_i, lr=lr, seed=sd, segments=nseg,
                               loss=tot / len(perm), test_acc=acc,
                               val_acc=vacc, inside_support=ins,
                               secs=time.perf_counter() - t0))
            regrids.append(rgs)
            log(f"  {name}: ep {ep_i} lr {lr} loss {tot / len(perm):.4f} "
                f"val {vacc:.4f} test {acc:.4f} re-grids "
                f"{[[r['accepted'] for r in rg] for rg in rgs]} inside "
                f"{np.round(ins, 3)} ({time.perf_counter() - t0:.0f} s)",
                flush=True)
            ep_i += 1
    # T-EQ: torch twin (float64) == kanverify forward
    tk64 = TKAN(net, dtype=torch.float64)
    with torch.no_grad():
        zt = tk64(torch.tensor(Xte[:500])).numpy()
    zk = net.forward(Xte[:500])
    teq = float(np.max(np.abs(zt - zk)))
    test_acc = _acc(net, Xte, Yte)
    train_acc = _acc(net, Xtr, Ytr)
    DATA.mkdir(parents=True, exist_ok=True)
    net.save(npz)
    sha = weights_sha256(net)
    meta = dict(name=name, family="mnist", depth=D, arm=arm,
                widths=list(net.widths), layer_kw=kw, n_params=n_params(net),
                n_edges=int(M.n_edges(net)), plan=[list(p) for p in MNIST_PLAN],
                batch=MNIST_BATCH, clip=MNIST_CLIP, dense_epochs=DENSE_EPOCHS,
                segments=SEGMENTS, n_fit=N_FIT, recipe="B",
                init_grids=g_init, inside_init=ins0,
                epochs=epochs, regrids=regrids,
                grids=[[float(ly.grid_min), float(ly.grid_max)]
                       for ly in net.layers],
                inside_support_test=inside_fracs(net, Xte),
                test_acc=test_acc, train_acc=train_acc,
                teq_max_abs=teq, wall_secs=time.perf_counter() - t_all,
                weights_sha256=sha, threads=THREADS,
                torch=torch.__version__, from_cache=False)
    meta["cache_roundtrip_ok"] = bool(weights_sha256(KAN.load(npz)) == sha)
    mp.write_text(json.dumps(_j(meta), indent=1))
    log(f"  {name}: test {test_acc:.4f} train {train_acc:.4f} "
        f"params {meta['n_params']:,} T-EQ {teq:.2e} "
        f"in {meta['wall_secs']:.0f} s")
    return net, meta


# ====================================================================
#                   cart-pole and Lorenz (regression)
# ====================================================================

# Barto, Sutton & Anderson (1983) cart-pole; s = (x, xdot, theta, thetadot)
CP = dict(g=9.8, mc=1.0, mp=0.1, l=0.5, U=10.0, dt=0.02)
CP_HALF = np.array([0.75, 1.0, 0.2, 1.0])         # operating box D = [-h, h]
CP_Q = np.diag([1.0, 1.0, 10.0, 1.0])
CP_R = np.array([[0.1]])


def cp_f(S, u):
    """Nonlinear cart-pole vector field, vectorised: ``S (N, 4)``, ``u (N,)``."""
    g, mc, mp, l = CP["g"], CP["mc"], CP["mp"], CP["l"]
    mt = mc + mp
    x, xd, th, thd = S.T
    st, ct = np.sin(th), np.cos(th)
    temp = (u + mp * l * thd ** 2 * st) / mt
    tha = (g * st - ct * temp) / (l * (4.0 / 3.0 - mp * ct ** 2 / mt))
    xa = temp - mp * l * tha * ct / mt
    return np.stack([xd, xa, thd, tha], 1)


def cp_linear():
    """Jacobians of the field at the upright equilibrium (central differences
    of :func:`cp_f`; the field is smooth) and the continuous-time LQR gain."""
    from scipy.linalg import solve_continuous_are
    h = 1e-6
    Ac = np.zeros((4, 4))
    for j in range(4):
        e = np.zeros((1, 4))
        e[0, j] = h
        Ac[:, j] = (cp_f(e, np.zeros(1)) - cp_f(-e, np.zeros(1)))[0] / (2 * h)
    Bc = ((cp_f(np.zeros((1, 4)), np.array([h]))
           - cp_f(np.zeros((1, 4)), np.array([-h])))[0] / (2 * h))[:, None]
    P = solve_continuous_are(Ac, Bc, CP_Q, CP_R)
    K = np.linalg.solve(CP_R, Bc.T @ P)               # u = -K s
    return Ac, Bc, K


def cp_expert(S, K):
    return CP["U"] * np.tanh(-(S @ K.T)[:, 0] / CP["U"])


LZ = dict(sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.01)
LZ_CENTER = np.array([0.0, 0.0, 25.0])
LZ_HALF = np.array([20.0, 25.0, 20.0])            # x, y in +-20/25, z in [5, 45]


def lz_f(S):
    x, y, z = S.T
    return np.stack([LZ["sigma"] * (y - x), x * (LZ["rho"] - z) - y,
                     x * y - LZ["beta"] * z], 1)


def reg_data(fam, n, seed):
    rng = np.random.default_rng(seed)
    if fam == "cartpole":
        U = rng.uniform(-1, 1, size=(n, 4))
        S = U * CP_HALF
        _, _, K = cp_linear()
        Y = cp_expert(S, K)[:, None]
    else:
        U = rng.uniform(-1, 1, size=(n, 3))
        S = LZ_CENTER + U * LZ_HALF
        Y = lz_f(S)
    return U, Y


N_TRAIN = {"cartpole": 40000, "lorenz": 40000}
N_TEST = 10000
SEED_TRAIN, SEED_TEST = 2301, 2302


def _rmse_z(net, U, Z):
    return float(np.sqrt(np.mean((net.forward(U) - Z) ** 2)))


def train_reg(fam, D, arm, log=print):
    name = _name(fam, D, arm)
    npz, mp = DATA / f"{name}.npz", DATA / f"{name}.meta.json"
    if npz.exists() and mp.exists():
        net = KAN.load(npz)
        meta = json.loads(mp.read_text())
        meta["from_cache"] = True
        meta["cache_roundtrip_ok"] = bool(weights_sha256(net)
                                          == meta["weights_sha256"])
        return net, meta
    Utr, Ytr = reg_data(fam, N_TRAIN[fam], SEED_TRAIN)
    Ute, Yte = reg_data(fam, N_TEST, SEED_TEST)
    mu, sd = Ytr.mean(0), Ytr.std(0)
    Ztr, Zte = (Ytr - mu) / sd, (Yte - mu) / sd
    widths = ARCH[fam][D]
    kw = ARM_KW[fam][arm]
    net = init_net(widths, kw, GRID0[fam])
    Xh = Utr[:N_H]
    t_all = time.perf_counter()
    g_init = place_grids(net, Xh)
    ins0 = inside_fracs(net, Xh)
    Ut = torch.tensor(Utr, dtype=torch.float32)
    Zt = torch.tensor(Ztr, dtype=torch.float32)
    epochs, regrids, ep_i = [], [], 0
    for lr, ne, sd_ in REG_PLAN:
        for e in range(ne):
            t0 = time.perf_counter()
            tk = TKAN(net)
            opt = torch.optim.Adam(tk.parameters(), lr=lr)
            perm = np.random.default_rng(1000 * sd_ + e).permutation(len(Utr))
            tot = 0.0
            for s in range(0, len(perm), REG_BATCH):
                idx = torch.as_tensor(perm[s:s + REG_BATCH])
                loss = ((tk(Ut[idx]) - Zt[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            tk.copy_to(net)
            r0 = _rmse_z(net, Ute, Zte)
            rg = regrid_all(net, Xh, lambda n: _rmse_z(n, Ute, Zte),
                            lambda m: REGRID_TOL_REL * m)
            r1 = _rmse_z(net, Ute, Zte)
            epochs.append(dict(epoch=ep_i, lr=lr, loss=tot / len(perm),
                               test_rmse_z=r0, test_rmse_z_after_regrid=r1,
                               inside_support=inside_fracs(net, Xh),
                               secs=time.perf_counter() - t0))
            regrids.append(rg)
            ep_i += 1
        log(f"  {name}: stage lr {lr}: test rmse(z) {r1:.4f} "
            f"re-grids {[r['accepted'] for r in rg]}", flush=True)
    tk64 = TKAN(net, dtype=torch.float64)
    with torch.no_grad():
        zt = tk64(torch.tensor(Ute[:2000])).numpy()
    teq = float(np.max(np.abs(zt - net.forward(Ute[:2000]))))
    Yhat = mu + sd * net.forward(Ute)
    rmse = np.sqrt(np.mean((Yhat - Yte) ** 2, 0))
    rel = rmse / Yte.std(0)
    DATA.mkdir(parents=True, exist_ok=True)
    net.save(npz)
    sha = weights_sha256(net)
    meta = dict(name=name, family=fam, depth=D, arm=arm,
                widths=list(net.widths), layer_kw=kw, n_params=n_params(net),
                n_edges=int(M.n_edges(net)), plan=[list(p) for p in REG_PLAN],
                batch=REG_BATCH, n_train=int(len(Utr)), n_test=int(len(Ute)),
                seeds=[SEED_TRAIN, SEED_TEST], init_grids=g_init,
                inside_init=ins0, epochs=epochs, regrids=regrids,
                grids=[[float(ly.grid_min), float(ly.grid_max)]
                       for ly in net.layers],
                out_mu=mu.tolist(), out_sd=sd.tolist(),
                test_rmse=rmse.tolist(), test_rel_rmse=rel.tolist(),
                test_rmse_z=_rmse_z(net, Ute, Zte),
                test_max_abs_err=np.abs(Yhat - Yte).max(0).tolist(),
                teq_max_abs=teq, wall_secs=time.perf_counter() - t_all,
                weights_sha256=sha, threads=THREADS, torch=torch.__version__,
                from_cache=False)
    meta["cache_roundtrip_ok"] = bool(weights_sha256(KAN.load(npz)) == sha)
    mp.write_text(json.dumps(_j(meta), indent=1))
    log(f"  {name}: rel rmse {np.round(rel, 4)} params {meta['n_params']} "
        f"T-EQ {teq:.2e} in {meta['wall_secs']:.0f} s")
    return net, meta


# ====================================================================
#                                driver
# ====================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["mnist", "cartpole", "lorenz", "export",
                                     "all"])
    ap.add_argument("--arms", default="cubic,pwl")
    ap.add_argument("--depths", default="2,3,4")
    a = ap.parse_args()
    arms = a.arms.split(",")
    depths = [int(v) for v in a.depths.split(",")]
    DATA.mkdir(parents=True, exist_ok=True)
    if a.what in ("mnist", "all"):
        dat = mnist_data()
        for arm in arms:
            for D in depths:
                train_mnist(D, arm, dat)
    if a.what in ("cartpole", "all"):
        for arm in arms:
            for D in depths:
                train_reg("cartpole", D, arm)
    if a.what in ("lorenz", "all"):
        for arm in arms:
            for D in depths:
                train_reg("lorenz", D, arm)
    if a.what in ("export", "all"):
        import e23_export as EX
        EX.export_all()


if __name__ == "__main__":
    main()
