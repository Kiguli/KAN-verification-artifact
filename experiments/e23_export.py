"""E23 -- release-format export of the depth-study networks and their
property files (benchmarks/nets, benchmarks/props; schema v2 + one new rule).

Everything a verifier needs is fixed here, **before** any verification run:

MNIST (``mnist-e23-d{2,3,4}-{cubic,pwl}``)
    local robustness of the clean prediction at ``eps in EPS255 / 255``
    (clipped to [0,1]) on the same 50 test images for every network: a
    permutation of the test set (seed ``SEL_SEED``) scanned in order, keeping
    images that **every** included network classifies correctly.

cart-pole (``cartpole-e23-d{2,3,4}-{cubic,pwl}``)
    a 3^4 cover of the operating box ``D = [-h, h]``; two properties per box:

    ``C1``  actuator bound ``|u(s)| <= U_PROP`` (rule ``linear_in_T``);
    ``C2``  one-step closed-loop velocity reach: the Euler successor
            ``s' = s + dt f(s, u(s))`` of the **nonlinear** cart-pole keeps
            ``|xdot'| <= V_T[0]`` and ``|thetadot'| <= V_T[1]``.  ``f`` is
            written as its linearisation at the upright equilibrium plus a
            remainder, ``f(s,u) = A_c s + B_c u + r(s,u)``; ``r`` is bounded on
            the box by interval arithmetic (``CP_SUB`` x ``CP_SUB`` subdivision
            of the two coordinates it depends on, with ``u`` in the native IBP
            range of the network on the box, which is sound), and the property
            becomes a **linear** functional of the network input and output
            ``(I + dt A_c) s + dt B_c u`` that must lie in the target shrunk by
            ``dt r`` -- the same linear specification for every verifier.

Lorenz-63 KAN-ODE (``lorenz-e23-d{2,3,4}-{cubic,pwl}``)
    a 4^3 cover of the box; property ``E1``: the explicit Euler step
    ``S(x) = x + dt N(x)`` of the learned field maps the box into ``T_B`` =
    the exact hull of the true Euler map on the box (the Lorenz field is
    multilinear on a box, so the hull is attained at the 8 corners) enlarged
    by ``dt * TAU_LZ * sd_i`` (``sd_i`` the training std of field component i).

Rule ``linear_in_T`` (new): every box lists functionals
``{name, a_u, a_z, c, t_lo, t_hi}``; the property holds iff
``t_lo <= a_u . u + a_z . z + c <= t_hi`` on the whole box (``u`` the network
input, ``z`` its raw output); a ``null`` end is unconstrained.
"""

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import common as C                                               # noqa: E402
import e23_train as T                                            # noqa: E402
import mnist as M                                                # noqa: E402
from kanverify import KAN                                          # noqa: E402

BENCH = C.ROOT / "benchmarks"
NETS = BENCH / "nets"
PROPS = BENCH / "props"
SCHEMA = "kan-benchmark/v2"

EPS255 = [1, 2]
N_IMAGES = 50
SEL_SEED = 2323
U_PROP = 10.5                     # C1 threshold, N (expert saturates at 10)
# C2 targets |xdot'|, |thetadot'| in units of the half-spans h: the EXPERT's
# sampled one-step velocity envelope over D (400,000 uniform points + corners:
# 1.1912 h and 1.0776 h) times 1.05, rounded up to 0.01.  First registered as
# (1.1, 1.1); replaced before any verification because the expert itself
# violated 1.1 h on 44 of the 81 boxes (the property then measured the plant).
V_T = (1.25, 1.13)
CP_SUB = 32
CP_COVER = 3
LZ_COVER = 4
TAU_LZ = 0.10


def _j(o):
    return T._j(o)


def included(fam):
    """Instances of a family whose training passed its gate."""
    out = []
    for arm in ("cubic", "pwl"):
        for D in (2, 3, 4):
            name = T._name(fam, D, arm)
            mp = T.DATA / f"{name}.meta.json"
            if not mp.exists():
                continue
            meta = json.loads(mp.read_text())
            ok = (meta["test_acc"] >= T.ACC_GATE if fam == "mnist" else True)
            out.append((name, D, arm, meta, ok))
    return out


def _layers_meta(net):
    return [dict(n_in=ly.n_in, n_out=ly.n_out, grid_min=float(ly.grid_min),
                 grid_max=float(ly.grid_max), num_cells=int(ly.num_cells),
                 degree=int(ly.degree), use_base=bool(ly.use_base))
            for ly in net.layers]


def _write(name, net, spec, arrays=None):
    NETS.mkdir(parents=True, exist_ok=True)
    PROPS.mkdir(parents=True, exist_ok=True)
    net.save(NETS / f"{name}.npz")
    back = KAN.load(NETS / f"{name}.npz")
    assert M.weights_sha256(back) == M.weights_sha256(net)
    (PROPS / f"{name}.json").write_text(json.dumps(_j(spec), indent=1))
    if arrays is not None:
        np.savez(PROPS / f"{name}_queries.npz", **arrays)


def _training_block(meta):
    keep = ("family", "depth", "arm", "widths", "layer_kw", "n_params",
            "n_edges", "plan", "batch", "test_acc", "train_acc",
            "test_rmse", "test_rel_rmse", "test_max_abs_err", "out_mu",
            "out_sd", "grids", "inside_support_test", "teq_max_abs",
            "wall_secs", "weights_sha256", "torch", "threads", "n_train",
            "n_test", "seeds")
    b = {k: meta[k] for k in keep if k in meta}
    b["recipe"] = ("PyTorch twin of kanverify's B-spline layers (float32), Adam; "
                   "E12b's percentile grid placed on every hidden layer at "
                   "initialisation and a gated function-preserving re-grid "
                   "of every hidden layer after every epoch; metrics measured "
                   "on the kanverify network (float64)")
    return b


# ================================================================ MNIST

def mnist_points(nets, dat):
    Xte, Yte = dat["Xte"], dat["Yte"]
    perm = np.random.default_rng(SEL_SEED).permutation(len(Xte))
    pred = {n: M.predict_batched(net, Xte) for n, net in nets.items()}
    pts = []
    for i in perm:
        if all(pred[n][i] == Yte[i] for n in nets):
            pts.append(int(i))
        if len(pts) == N_IMAGES:
            break
    return np.array(pts, int)


def export_mnist():
    dat = T.mnist_data()
    inc = included("mnist")
    nets = {n: KAN.load(T.DATA / f"{n}.npz") for n, _, _, _, ok in inc if ok}
    idx = mnist_points(nets, dat)
    X8 = np.round(dat["Xte"][idx] * 255.0).astype(np.uint8)
    assert np.array_equal(X8.astype(float) / 255.0, dat["Xte"][idx])
    out = []
    for name, D, arm, meta, ok in inc:
        if not ok:
            out.append(dict(name=name, included=False,
                            reason=f"held-out accuracy {meta['test_acc']:.4f} "
                                   f"< gate {T.ACC_GATE}"))
            continue
        net = nets[name]
        lab = net.predict(dat["Xte"][idx])
        assert np.array_equal(lab, dat["Yte"][idx])
        q_point = np.repeat(np.arange(len(idx)), len(EPS255))
        q_eps255 = np.tile(np.array(EPS255), len(idx))
        arrays = dict(x0_uint8=X8, true_label=dat["Yte"][idx].astype(np.int64),
                      label=lab.astype(np.int64), idx=idx.astype(np.int64),
                      q_point=q_point.astype(np.int64),
                      q_eps255=q_eps255.astype(np.int64),
                      q_eps=q_eps255 / 255.0)
        spec = dict(
            schema=SCHEMA, task=name.rsplit("-", 1)[0], group="e23-mnist",
            arm=arm, type="cls", input_dim=784, output_dim=10,
            domain=[[0.0, 1.0]] * 784,
            normalisation=dict(input=dict(x_center=None, x_halfspan=None,
                                          formula="x = uint8 / 255.0"),
                               output=dict(mu=None, sd=None, formula="logits")),
            notes=("E23 depth sweep.  Every hidden layer has its own grid, "
                   "placed on the measured distribution of its inputs "
                   "(E12b's fix, applied to every layer); load the weights "
                   "without the per-layer grid metadata and the network is a "
                   "different function."),
            properties=[dict(
                id="local-robustness", kind="robust",
                description=("argmax f = label on every x with ||x - x0||_inf "
                             "<= eps, intersected with [0,1]^784"),
                n_points=int(len(idx)), n_queries=int(len(q_eps255)),
                radii=[e / 255.0 for e in EPS255], input_clip=[0.0, 1.0],
                label_rule="label = argmax f(x0) = true label (selected so)",
                point_selection=(f"test images in the order of "
                                 f"default_rng({SEL_SEED}).permutation(10000), "
                                 f"keeping the first {N_IMAGES} that every "
                                 f"included E23 MNIST network classifies "
                                 f"correctly"),
                queries_file=f"{name}_queries.npz")],
            training=_training_block(meta), layers=_layers_meta(net),
            source=dict(experiment="E23", net_cache=f"data/e23/{name}.npz",
                        weights_sha256=M.weights_sha256(net)))
        _write(name, net, spec, arrays)
        out.append(dict(name=name, included=True, widths=net.widths,
                        params=M.n_params(net), arm=arm, depth=D,
                        n_queries=int(len(q_eps255)), test=meta["test_acc"],
                        weights_sha256=M.weights_sha256(net)))
    return out


# ============================================================== boxes

def cover(n_in, k):
    edges = np.linspace(-1.0, 1.0, k + 1)
    out = []
    for cell in np.ndindex(*([k] * n_in)):
        c = np.array(cell)
        out.append((edges[c], edges[c + 1]))
    return out


class Iv:
    """Minimal interval arithmetic (vectorised).  Rounding is not directed
    (the usual unmodelled floating-point residual, as everywhere else)."""

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)

    def __add__(self, o):
        o = _iv(o)
        return Iv(self.lo + o.lo, self.hi + o.hi)

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-_iv(o))

    def __rsub__(self, o):
        return _iv(o) - self

    def __mul__(self, o):
        o = _iv(o)
        P = np.stack([self.lo * o.lo, self.lo * o.hi, self.hi * o.lo,
                      self.hi * o.hi])
        return Iv(P.min(0), P.max(0))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _iv(o)
        assert np.all(o.lo > 0) or np.all(o.hi < 0)
        return self * Iv(1.0 / o.hi, 1.0 / o.lo)

    def sq(self):
        a, b = self.lo ** 2, self.hi ** 2
        lo = np.where((self.lo <= 0) & (self.hi >= 0), 0.0, np.minimum(a, b))
        return Iv(lo, np.maximum(a, b))


def _iv(o):
    return o if isinstance(o, Iv) else Iv(o, o)


def iv_sin(t):
    """sin on intervals inside [-pi/2, pi/2] (monotone there)."""
    assert np.all(t.lo >= -np.pi / 2) and np.all(t.hi <= np.pi / 2)
    return Iv(np.sin(t.lo), np.sin(t.hi))


def iv_cos(t):
    """cos on intervals inside [-pi/2, pi/2]."""
    assert np.all(t.lo >= -np.pi / 2) and np.all(t.hi <= np.pi / 2)
    a, b = np.cos(t.lo), np.cos(t.hi)
    hi = np.where((t.lo <= 0) & (t.hi >= 0), 1.0, np.maximum(a, b))
    return Iv(np.minimum(a, b), hi)


def cp_affine_in_u(th, thd):
    """``thetaacc = a3 + b3 u``, ``xacc = a1 + b1 u`` on intervals of
    ``theta``, ``thetadot`` (the field is affine in ``u``)."""
    g, mc, mp, l = T.CP["g"], T.CP["mc"], T.CP["mp"], T.CP["l"]
    mt = mc + mp
    s, c = iv_sin(th), iv_cos(th)
    den = l * (4.0 / 3.0 - (mp / mt) * c.sq())
    q = (mp * l / mt) * (thd.sq() * s)
    a3 = (g * s - c * q) / den
    b3 = -(c / (mt * den))
    a1 = q - (mp * l / mt) * (c * a3)
    b1 = (1.0 / mt) - (mp * l / mt) * (c * b3)
    return a1, b1, a3, b3


def cp_remainder(lo_s, hi_s, ulo, uhi, Ac, Bc, n=CP_SUB):
    """Sound enclosure of ``r_i = f_i(s,u) - (A_c s + B_c u)_i`` for the two
    acceleration rows on the box, ``u in [ulo, uhi]``: ``CP_SUB^2`` sub-boxes
    of ``(theta, thetadot)`` (the only coordinates ``r`` depends on), natural
    interval extension on each, hull."""
    t = np.linspace(lo_s[2], hi_s[2], n + 1)
    w = np.linspace(lo_s[3], hi_s[3], n + 1)
    TL, WL = np.meshgrid(t[:-1], w[:-1], indexing="ij")
    TH, WH = np.meshgrid(t[1:], w[1:], indexing="ij")
    th, thd = Iv(TL.ravel(), TH.ravel()), Iv(WL.ravel(), WH.ravel())
    a1, b1, a3, b3 = cp_affine_in_u(th, thd)
    U = Iv(np.full(th.lo.shape, ulo), np.full(th.lo.shape, uhi))
    out = {}
    for i, a, b in ((1, a1, b1), (3, a3, b3)):
        # r = (a - Ac[i,2] theta) + (b - Bc[i]) u ; Ac[i] has only a theta term
        assert np.allclose(np.delete(Ac[i], 2), 0.0)
        r = (a - Ac[i, 2] * th) + (b - Bc[i, 0]) * U
        out[i] = (float(r.lo.min()), float(r.hi.max()))
    return out


def export_cartpole():
    import e13_crown as E13
    Ac, Bc, K = T.cp_linear()
    h, dt, U = T.CP_HALF, T.CP["dt"], T.CP["U"]
    boxes = cover(4, CP_COVER)
    res = []
    for name, D, arm, meta, ok in included("cartpole"):
        net = KAN.load(T.DATA / f"{name}.npz")
        mu, sd = float(meta["out_mu"][0]), float(meta["out_sd"][0])
        c1, c2 = [], []
        n_exp_viol = 0
        for bi, (lo, hi) in enumerate(boxes):
            c1.append(dict(idx=bi, lo=lo.tolist(), hi=hi.tolist(), functionals=[
                dict(name="u", a_u=[0.0] * 4, a_z=[sd], c=mu, t_lo=-U_PROP,
                     t_hi=U_PROP)]))
            zlo, zhi, _ = E13.ibp_boxes(net, lo, hi)          # sound u range
            ulo, uhi = mu + sd * zlo[0], mu + sd * zhi[0]
            if sd < 0:
                ulo, uhi = uhi, ulo
            rem = cp_remainder(lo * h, hi * h, ulo, uhi, Ac, Bc)
            fl = []
            for i, vt in ((1, V_T[0]), (3, V_T[1])):
                Arow = (np.eye(4) + dt * Ac)[i] * h
                fl.append(dict(name=f"S{i}", a_u=Arow.tolist(),
                               a_z=[float(dt * Bc[i, 0] * sd)],
                               c=float(dt * Bc[i, 0] * mu),
                               t_lo=float(-vt * h[i] - dt * rem[i][0]),
                               t_hi=float(vt * h[i] - dt * rem[i][1]),
                               remainder=list(rem[i]),
                               u_range_ibp=[float(ulo), float(uhi)]))
            c2.append(dict(idx=bi, lo=lo.tolist(), hi=hi.tolist(),
                           functionals=fl))
            # the expert's own closed loop on the box (information only)
            Sx = E13.sample_box(net, lo, hi, 4000, 11) * h
            sn = Sx + dt * T.cp_f(Sx, T.cp_expert(Sx, K))
            if (np.abs(sn[:, 1]) > V_T[0] * h[1]).any() or \
                    (np.abs(sn[:, 3]) > V_T[1] * h[3]).any():
                n_exp_viol += 1
        spec = dict(
            schema=SCHEMA, task=name.rsplit("-", 1)[0], group="e23-cartpole",
            arm=arm, type="reg", input_dim=4, output_dim=1,
            domain=np.stack([-h, h], 1).tolist(),
            normalisation=dict(
                input=dict(x_center=[0.0] * 4, x_halfspan=h.tolist(),
                           formula="u = x / x_halfspan; the network reads u; "
                                   "x = (cart pos, cart vel, pole angle, "
                                   "pole ang. vel)"),
                output=dict(mu=[mu], sd=[sd], formula="force = mu + sd * z")),
            notes=(f"KAN controller for the Barto-Sutton-Anderson cart-pole "
                   f"({T.CP}), imitating u = {U} tanh(-K s / {U}) with the "
                   f"continuous-time LQR gain K = {np.round(K, 4).tolist()} "
                   f"(Q = diag(1,1,10,1), R = 0.1).  The expert stabilises "
                   f"every corner of D and 2000 random starts."),
            plant=dict(A_c=Ac.tolist(), B_c=Bc.tolist(), K=K.tolist(),
                       dt=dt, params=T.CP),
            properties=[
                dict(id="C1", kind="box", rule="linear_in_T",
                     description=f"actuator bound |u| <= {U_PROP} N on the box",
                     n_boxes=len(c1), box_units="normalised network input u",
                     boxes=c1),
                dict(id="C2", kind="box", rule="linear_in_T",
                     description=(f"one-step closed-loop velocity reach of the "
                                  f"nonlinear plant (explicit Euler, dt={dt}): "
                                  f"|xdot'| <= {V_T[0] * h[1]}, |thetadot'| <= "
                                  f"{V_T[1] * h[3]}; linear part relational, "
                                  f"plant remainder r bounded by interval "
                                  f"arithmetic ({CP_SUB}^2 sub-boxes, u in the "
                                  f"native IBP range) and moved into the "
                                  f"target"),
                     n_boxes=len(c2), box_units="normalised network input u",
                     expert_boxes_violating_sampled=int(n_exp_viol),
                     boxes=c2)],
            training=_training_block(meta), layers=_layers_meta(net),
            source=dict(experiment="E23", net_cache=f"data/e23/{name}.npz",
                        weights_sha256=M.weights_sha256(net)))
        _write(name, net, spec)
        res.append(dict(name=name, included=True, widths=net.widths,
                        params=M.n_params(net), arm=arm, depth=D,
                        n_queries=len(c1) + len(c2),
                        test_rel_rmse=meta["test_rel_rmse"],
                        expert_c2_violating_boxes=int(n_exp_viol),
                        weights_sha256=M.weights_sha256(net)))
    return res


def lz_true_hull(lo_u, hi_u):
    """Exact hull of the true Euler map on a box (multilinear field: corners)."""
    c, h, dt = T.LZ_CENTER, T.LZ_HALF, T.LZ["dt"]
    corn = np.array(np.meshgrid(*[[0.0, 1.0]] * 3)).reshape(3, -1).T
    S = c + h * (lo_u + (hi_u - lo_u) * corn)
    E = S + dt * T.lz_f(S)
    return E.min(0), E.max(0)


def export_lorenz():
    c, h, dt = T.LZ_CENTER, T.LZ_HALF, T.LZ["dt"]
    boxes = cover(3, LZ_COVER)
    res = []
    for name, D, arm, meta, ok in included("lorenz"):
        net = KAN.load(T.DATA / f"{name}.npz")
        mu, sd = np.asarray(meta["out_mu"]), np.asarray(meta["out_sd"])
        bl = []
        for bi, (lo, hi) in enumerate(boxes):
            tlo, thi = lz_true_hull(lo, hi)
            dl = dt * TAU_LZ * sd
            fl = []
            for i in range(3):
                au = np.zeros(3)
                au[i] = h[i]
                az = np.zeros(3)
                az[i] = dt * sd[i]
                fl.append(dict(name=f"S{i}", a_u=au.tolist(), a_z=az.tolist(),
                               c=float(c[i] + dt * mu[i]),
                               t_lo=float(tlo[i] - dl[i]),
                               t_hi=float(thi[i] + dl[i])))
            bl.append(dict(idx=bi, lo=lo.tolist(), hi=hi.tolist(),
                           functionals=fl))
        spec = dict(
            schema=SCHEMA, task=name.rsplit("-", 1)[0], group="e23-lorenz",
            arm=arm, type="reg", input_dim=3, output_dim=3,
            domain=np.stack([c - h, c + h], 1).tolist(),
            normalisation=dict(
                input=dict(x_center=c.tolist(), x_halfspan=h.tolist(),
                           formula="u = (x - x_center) / x_halfspan"),
                output=dict(mu=mu.tolist(), sd=sd.tolist(),
                            formula="N(x) = mu + sd * z")),
            notes=(f"KAN-ODE vector field of Lorenz-63 {T.LZ}; the property "
                   f"compares the learned Euler step with the true one"),
            properties=[dict(
                id="E1", kind="box", rule="linear_in_T",
                description=(f"Euler step S(x) = x + dt N(x), dt = {dt}, maps "
                             f"the box into the exact hull of the TRUE Euler "
                             f"map on the box enlarged by dt * {TAU_LZ} * "
                             f"sd_i per component"),
                n_boxes=len(bl), box_units="normalised network input u",
                boxes=bl)],
            training=_training_block(meta), layers=_layers_meta(net),
            source=dict(experiment="E23", net_cache=f"data/e23/{name}.npz",
                        weights_sha256=M.weights_sha256(net)))
        _write(name, net, spec)
        res.append(dict(name=name, included=True, widths=net.widths,
                        params=M.n_params(net), arm=arm, depth=D,
                        n_queries=len(bl), test_rel_rmse=meta["test_rel_rmse"],
                        weights_sha256=M.weights_sha256(net)))
    return res


def export_all(fams=("mnist", "cartpole", "lorenz")):
    idx_p = BENCH / "e23_index.json"
    cur = json.loads(idx_p.read_text()) if idx_p.exists() else dict(
        schema="kan-benchmark/v2-e23", instances=[])
    keep = [r for r in cur["instances"]
            if not any(r["name"].startswith(f + "-") for f in fams)]
    new = []
    if "mnist" in fams:
        new += export_mnist()
    if "cartpole" in fams:
        new += export_cartpole()
    if "lorenz" in fams:
        new += export_lorenz()
    cur["instances"] = keep + new
    cur["note"] = ("E23 depth-study instances (experiments/e23_export.py); "
                   "kept separate from index.json, which E23 does not modify")
    idx_p.write_text(json.dumps(_j(cur), indent=1))
    for r in new:
        print(r)
    return cur


if __name__ == "__main__":
    fams = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else (
        "mnist", "cartpole", "lorenz")
    export_all(fams)
