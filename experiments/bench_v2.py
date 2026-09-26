"""Benchmark release v2: the concrete query sets of every released instance.

Imported **read-only** by ``benchmarks/export.py --v2`` (which writes the
released property files) and by ``experiments/e15_matrix.py`` /
``experiments/e16_relu.py`` (which read them back **from the released files
alone**).  One module owns the definition so that the property file a reader
downloads and the query set the paper's Table 2 counts cannot drift apart.

Every query set below is transcribed from the experiment that owns it, and the
exporter checks each transcription against that experiment's JSON rows
(``check_against_source``) before anything is written:

=====================  =======================================================
instance               query set (owner)
=====================  =======================================================
e1-annulus-*           E1: 120 training points (``default_rng(20)``) at
                       eps in {0.02,0.05,0.10,0.15,0.20}, the first 60 at 0.30
cs5-moons-*            CS5: 100 held-out points (``default_rng(50)``) x 5 radii
cs5b-tab4-*            CS5: 40 held-out points (``default_rng(51)``) x 3 radii
magic/drybean/wdbc-*   E12c's 80 released points at the ladder rungs 0.01, 0.02
mnist-d1-*             E9: 50 test images (seed 909) x eps in {1,2,4,8}/255
fashion-fckan-cubic    E12a: 50 test images (seed 1212) x {1,2,4,8}/255
mnist-depth2-cubic     E12b: 25 test images (seed 1616) x {1,2}/255
cs1-barrier-*          CS1: P1 (1 box, sup B < 0), P2 (64 boxes, inf B > 0)
cs1-ctrl-*             CS1: P3 (64 boxes, max |u| <= 14)
cs2-toy-*              CS2: 36 boxes, output enclosure (width ratio)
cs3-lv-*               CS3: R1 (Euler image of 1 box inside T) + R2 (20
                       boxes, Euler step keeps prey > 0)
cs4-feynman-*          CS4: 64 boxes, max |f| <= 1
=====================  =======================================================

The robustness label is the network's own clean prediction at ``x0`` (what
every experiment verified); the ground-truth label ships alongside.
"""

import json
from pathlib import Path

import numpy as np

import common as C

ROOT = C.ROOT
BENCH = ROOT / "benchmarks"
NETS = BENCH / "nets"
PROPS = BENCH / "props"
SCHEMA_V2 = "kan-benchmark/v2"

INSTANCES = [
    "e1-annulus-pwl", "e1-annulus-cubic",
    "cs1-barrier-pwl", "cs1-barrier-cubic",
    "cs1-ctrl-pwl", "cs1-ctrl-cubic",
    "cs2-toy-pwl", "cs2-toy-cubic",
    "cs3-lv-pwl", "cs3-lv-cubic",
    "cs4-feynman-pwl", "cs4-feynman-cubic",
    "cs5-moons-pwl", "cs5-moons-cubic",
    "cs5b-tab4-pwl", "cs5b-tab4-cubic",
    "mnist-d1-cubic", "mnist-d1-pwl",
    "fashion-fckan-cubic", "mnist-depth2-cubic",
    "magic-pwl", "magic-cubic", "drybean-pwl", "drybean-cubic",
    "wdbc-pwl", "wdbc-cubic",
]

# Table 2 row ("group") of every instance.
GROUP = {
    "e1-annulus": "annulus", "cs5-moons": "moons", "cs5b-tab4": "gauss4",
    "magic": "uci", "drybean": "uci", "wdbc": "uci",
    "mnist-d1": "mnist-d1", "fashion-fckan": "fashion",
    "mnist-depth2": "mnist-d2", "cs1-barrier": "pendulum",
    "cs1-ctrl": "pendulum", "cs3-lv": "lv", "cs4-feynman": "feynman",
    "cs2-toy": "pykan",
}

# The star mode each owning experiment ran as its reference member and the
# ``max_stars`` it used (the split cap was never reached in any of them).
MAX_STARS = {"e1-annulus": 20000, "cs5-moons": 20000, "cs5b-tab4": 20000,
             "magic": 4096, "drybean": 4096, "wdbc": 4096,
             "cs1-barrier": 200000, "cs1-ctrl": 200000, "cs2-toy": 200000,
             "cs3-lv": 200000, "cs4-feynman": 20000}

E1_RADII, E1_BIG, E1_NBIG = (0.02, 0.05, 0.10, 0.15, 0.20), 0.30, 60
UCI_RUNGS = (0.01, 0.02)           # ladder rungs 0.0025*2**(4/2), 0.0025*2**(6/2)
CS1_LIMIT = 14.0
CS3_DT = 0.01
CS3_T = ([0.85, 0.85], [1.15, 1.15])
CS3_R1 = ([0.9, 0.9], [1.1, 1.1])
CS3_R2 = ([0.05, 0.1], [0.15, 4.0])


def task_arm(name):
    task, arm = name.rsplit("-", 1)
    return task, arm


def group_of(name):
    return GROUP[task_arm(name)[0]]


def is_pwl_name(name):
    return task_arm(name)[1] == "pwl"


# ============================================================ construction

def _case_norm(task):
    """The affine maps of a case study: u = (x - c)/h in, y = mu + sd z out."""
    rec = C.load_case(task)
    d = int(rec["widths"][0])
    c = np.asarray(rec["x_center"], float).reshape(-1)
    h = np.asarray(rec["x_halfspan"], float).reshape(-1)
    c = np.full(d, float(c[0])) if c.size == 1 else c
    h = np.full(d, float(h[0])) if h.size == 1 else h
    out = {"input": {"x_center": c.tolist(), "x_halfspan": h.tolist(),
                     "formula": "u = (x - x_center) / x_halfspan; the network "
                                "reads u"}}
    if rec["kind"] == "reg":
        out["output"] = {"mu": np.asarray(rec["mu"], float).reshape(-1).tolist(),
                         "sd": np.asarray(rec["sd"], float).reshape(-1).tolist(),
                         "formula": "y = mu + sd * z; z is the network output, "
                                    "y the physical quantity every threshold "
                                    "below is stated in"}
    else:
        out["output"] = {"mu": None, "sd": None,
                         "formula": "logits, no output map"}
    return rec, out


def _robust_points(task, net):
    """(x0, true_label, idx, q_point, q_eps) for the 2-D / 4-D classifiers."""
    rec = C.load_case(task)
    if task == "e1-annulus":
        rng = np.random.default_rng(20)
        idx = rng.choice(len(rec["X"]), 120, replace=False)
        x0, y = rec["X"][idx], rec["Y"][idx]
        qp, qe = [], []
        for e in E1_RADII:
            qp += list(range(120))
            qe += [e] * 120
        qp += list(range(E1_NBIG))
        qe += [E1_BIG] * E1_NBIG
        src = ("E1 (experiments/e1_exactness.py): default_rng(20).choice(600, "
               "120) of the training split; the first 60 also at eps=0.30")
    elif task == "cs5-moons":
        idx = np.random.default_rng(50).choice(len(rec["Xte"]), 100,
                                               replace=False)
        x0, y = rec["Xte"][idx], rec["Yte"][idx]
        radii = (0.02, 0.05, 0.10, 0.15, 0.20)
        qp = [p for _ in radii for p in range(100)]
        qe = [e for e in radii for _ in range(100)]
        src = ("CS5 (experiments/e5_cs5_tabular.py): default_rng(50).choice"
               "(400, 100) of the held-out split")
    elif task == "cs5b-tab4":
        idx = np.random.default_rng(51).choice(len(rec["Xte"]), 40,
                                               replace=False)
        x0, y = rec["Xte"][idx], rec["Yte"][idx]
        radii = (0.01, 0.02, 0.05)
        qp = [p for _ in radii for p in range(40)]
        qe = [e for e in radii for _ in range(40)]
        src = ("CS5 (experiments/e5_cs5_tabular.py): default_rng(51).choice"
               "(300, 40) of the held-out split")
    else:
        raise KeyError(task)
    x0 = np.asarray(x0, float)
    pred = net.predict(x0).astype(np.int64)
    return dict(x0=x0, true_label=np.asarray(y, np.int64), label=pred,
                idx=np.asarray(idx, np.int64), q_point=np.asarray(qp, np.int64),
                q_eps=np.asarray(qe, float)), src


def _uci_points(name, net):
    z = np.load(PROPS / f"{name}_points.npz", allow_pickle=False)
    x0 = np.asarray(z["x0"], float)
    pred = net.predict(x0).astype(np.int64)
    assert np.array_equal(pred, z["pred"])
    P = len(x0)
    qp = [p for _ in UCI_RUNGS for p in range(P)]
    qe = [e for e in UCI_RUNGS for _ in range(P)]
    return dict(x0=x0, true_label=np.asarray(z["label"], np.int64), label=pred,
                idx=np.asarray(z["idx"], np.int64),
                q_point=np.asarray(qp, np.int64), q_eps=np.asarray(qe, float),
                mu=np.asarray(z["mu"], float), sd=np.asarray(z["sd"], float)), (
        "E12c (experiments/e12c_tabular.py): the 80 released search points "
        "(default_rng(2424)) at the two ladder rungs 0.0025*2**(j/2) nearest "
        "0.01 and 0.02 training standard deviations (j = 4, 6)")


def _image_points(name, net):
    """E9 / E12a / E12b images: uint8 pixels, radii in 1/255 units, [0,1] clip."""
    if name.startswith("mnist-d1"):
        arm = task_arm(name)[1]
        blob = json.loads((C.RESULTS / "e9_mnist.json").read_text())
        tp = [r for r in blob["rows"] if r["kind"] == "testpoints"][0]
        sel = list(tp["sel"])
        q = {(r["idx"], r["eps255"]): r for r in blob["rows"]
             if r["kind"] == "query" and r["arm"] == arm and r["tighten"]}
        z = np.load(ROOT / "data" / "mnist" / "decoded.npz")
        X = z["Xte"][sel]
        lab = np.asarray([q[(i, 1)]["label"] for i in sel], np.int64)
        truth = np.asarray(z["Yte"][sel], np.int64)
        e255 = [1, 2, 4, 8]
        src = ("E9 (experiments/e9_mnist.py): 50 test images correctly "
               "classified by both [784,10] arms, seed 909")
    else:
        z = np.load(PROPS / f"{name}_points.npz", allow_pickle=False)
        x8 = z["x0_uint8"]
        X = x8.astype(np.float64) / 255.0
        lab = np.asarray(z["pred"], np.int64)
        truth = np.asarray(z["label"], np.int64)
        sel = list(z["idx"])
        e255 = [int(v) for v in z["eps255"]]
        src = ("E12a (experiments/e12a_fashion.py): 50 test images, seed 1212"
               if name.startswith("fashion") else
               "E12b (experiments/e12b_depth2.py): 25 test images, seed 1616")
    x8 = np.rint(np.asarray(X) * 255.0).astype(np.uint8)
    assert np.array_equal(x8.astype(np.float64) / 255.0, X)
    pred = np.argmax(net.forward(x8.astype(np.float64) / 255.0), axis=1)
    assert np.array_equal(pred, lab), name
    P = len(sel)
    qp = [p for _ in e255 for p in range(P)]
    qe255 = [e for e in e255 for _ in range(P)]
    return dict(x0_uint8=x8, true_label=truth, label=lab,
                idx=np.asarray(sel, np.int64), q_point=np.asarray(qp, np.int64),
                q_eps255=np.asarray(qe255, np.int64),
                q_eps=np.asarray(qe255, float) / 255.0), src


def _box(prop, idx, lo, hi, **extra):
    return dict(id=f"{prop}-{idx}", prop=prop, idx=int(idx),
                lo=[float(v) for v in lo], hi=[float(v) for v in hi], **extra)


def _boxes(task):
    """Box queries in the network's normalised input coordinates ``u``."""
    rec = C.load_case(task)
    c = np.asarray(rec["x_center"], float)
    h = np.asarray(rec["x_halfspan"], float)
    out = []
    if task == "cs1-barrier":
        out.append(_box("P1", 0, [-0.191, -0.191], [0.191, 0.191]))
        e = np.linspace(-1.0, 1.0, 17)
        for axis in (0, 1):
            for sgn in (+1, -1):
                s_lo, s_hi = (0.891, 1.0) if sgn > 0 else (-1.0, -0.891)
                for i in range(16):
                    lo, hi = [0.0, 0.0], [0.0, 0.0]
                    lo[axis], hi[axis] = s_lo, s_hi
                    lo[1 - axis], hi[1 - axis] = float(e[i]), float(e[i + 1])
                    out.append(_box("P2", len(out) - 1, lo, hi))
    elif task == "cs1-ctrl":
        e = np.linspace(-1.0, 1.0, 9)
        for i in range(8):
            for j in range(8):
                out.append(_box("P3", 8 * i + j, [e[i], e[j]],
                                [e[i + 1], e[j + 1]]))
    elif task == "cs2-toy":
        hq = 1.0 / 6.0
        ctr = -1.0 + (2 * np.arange(6) + 1) * hq
        for ix in range(6):
            for iy in range(6):
                cc = np.array([ctr[ix], ctr[iy]])
                out.append(_box("Q1", 6 * ix + iy, cc - hq, cc + hq))
    elif task == "cs3-lv":
        out.append(_box("R1", 0, (np.asarray(CS3_R1[0]) - c) / h,
                        (np.asarray(CS3_R1[1]) - c) / h))
        ys = np.linspace(CS3_R2[0][1], CS3_R2[1][1], 21)
        for j in range(20):
            lo = np.array([CS3_R2[0][0], ys[j]])
            hi = np.array([CS3_R2[1][0], ys[j + 1]])
            out.append(_box("R2", j, (lo - c) / h, (hi - c) / h))
    elif task == "cs4-feynman":
        e = np.linspace(-0.8, 0.8, 9)
        for i in range(8):
            for j in range(8):
                lo = (np.array([e[i], e[j]]) - c) / h
                hi = (np.array([e[i + 1], e[j + 1]]) - c) / h
                out.append(_box("V1", 8 * i + j, lo, hi))
    else:
        raise KeyError(task)
    return out


PROP_TEXT = {
    "P1": dict(rule="sup_y_lt", threshold=0.0, output=0,
               description="Barrier sign on the initial set: sup B_net < 0 on "
                           "the box circumscribing X_I = {||x||_2 <= 0.15} "
                           "(KAN4CBC pendulum)."),
    "P2": dict(rule="inf_y_gt", threshold=0.0, output=0,
               description="Barrier sign on the unsafe set: inf B_net > 0 on "
                           "each of 64 boxes whose union covers X_U = X \\ "
                           "(-0.7, 0.7)^2."),
    "P3": dict(rule="abs_y_le", threshold=CS1_LIMIT, output=0,
               description="Actuator range: max |u_net| <= 14 on each box of "
                           "an 8x8 cover of X = [-pi/4, pi/4]^2."),
    "V1": dict(rule="abs_y_le", threshold=1.0, output=0,
               description="Physical bound |f_net| <= 1 (the speed of light) "
                           "on each box of an 8x8 cover of [-0.8, 0.8]^2 "
                           "(Feynman I.16.6)."),
    "Q1": dict(rule="enclosure", threshold=None, output=0,
               description="Certified output enclosure of exp(sin(pi x) + "
                           "y^2) on each box of a 6x6 cover of [-1,1]^2; the "
                           "figure of merit is the certified / sampled width "
                           "ratio (1 = tight)."),
    "R1": dict(rule="euler_in_T", threshold=None, output=None,
               description="One explicit Euler step S(x) = x + dt N(x), "
                           "dt = 0.01, of the learned Lotka-Volterra field "
                           "maps the box [0.9,1.1]^2 into T = [0.85,1.15]^2 "
                           "(physical units)."),
    "R2": dict(rule="euler_prey_pos", threshold=0.0, output=0,
               description="The Euler step keeps the prey population "
                           "positive: inf S_0(x) > 0 on each of 20 boxes "
                           "splitting [0.05,0.15] x [0.1,4.0] along y."),
}


def build(name, net):
    """``(spec, arrays)`` for instance ``name``: the v2 property file content
    (JSON-ready) and the vector sidecar written to ``<name>_queries.npz``."""
    task, arm = task_arm(name)
    spec = {"schema": SCHEMA_V2, "task": task, "group": GROUP[task],
            "arm": arm, "input_dim": int(net.widths[0]),
            "output_dim": int(net.widths[-1])}
    if task in ("e1-annulus", "cs5-moons", "cs5b-tab4"):
        rec, norm = _case_norm(task)
        arrays, src = _robust_points(task, net)
        spec["type"] = "cls"
        spec["normalisation"] = norm
        spec["properties"] = [_robust_prop(name, arrays, src, clip=None,
                                           units="normalised input units u")]
    elif task in ("magic", "drybean", "wdbc"):
        arrays, src = _uci_points(name, net)
        spec["type"] = "cls"
        spec["normalisation"] = {
            "input": {"x_center": [0.0] * net.widths[0],
                      "x_halfspan": [1.0] * net.widths[0],
                      "formula": "the network reads standardised features "
                                 "x_std = (x_phys - mu) / sd (see "
                                 "'feature_standardisation')"},
            "feature_standardisation": {
                "mu": "array 'mu' of the queries sidecar",
                "sd": "array 'sd' of the queries sidecar",
                "formula": "x_std = (x_phys - mu) / sd, fitted on the "
                           "training split only; a radius r is r * sd[j] on "
                           "feature j"},
            "output": {"mu": None, "sd": None, "formula": "logits"}}
        spec["properties"] = [_robust_prop(name, arrays, src, clip=None,
                                           units="training standard "
                                                 "deviations per feature")]
    elif task in ("mnist-d1", "fashion-fckan", "mnist-depth2"):
        arrays, src = _image_points(name, net)
        spec["type"] = "cls"
        spec["normalisation"] = {
            "input": {"x_center": None, "x_halfspan": None,
                      "formula": "x = uint8 / 255.0; no mean/std "
                                 "normalisation"},
            "output": {"mu": None, "sd": None, "formula": "logits"}}
        spec["properties"] = [_robust_prop(name, arrays, src, clip=[0.0, 1.0],
                                           units="pixel intensity in [0,1]; "
                                                 "radii are k/255")]
    else:
        rec, norm = _case_norm(task)
        spec["type"] = "reg"
        spec["normalisation"] = norm
        boxes = _boxes(task)
        props = {}
        for b in boxes:
            props.setdefault(b["prop"], []).append(b)
        spec["properties"] = []
        for p, bs in props.items():
            ent = dict(id=p, kind="box", **PROP_TEXT[p], n_boxes=len(bs),
                       box_units="normalised network input u (see "
                                 "normalisation.input)",
                       boxes=[{"idx": b["idx"], "lo": b["lo"], "hi": b["hi"]}
                              for b in bs])
            if p in ("R1", "R2"):
                ent["dt"] = CS3_DT
                ent["euler"] = ("S(x) = x + dt * (mu + sd * z(u)), x = "
                                "x_center + x_halfspan * u (physical)")
            if p == "R1":
                ent["target_T"] = {"lo": CS3_T[0], "hi": CS3_T[1]}
            spec["properties"].append(ent)
        arrays = None
    return spec, arrays


def _robust_prop(name, arrays, src, clip, units):
    n_pts = int(len(arrays["label"]))
    radii = sorted(set(float(e) for e in arrays["q_eps"]))
    return {
        "id": "local-robustness", "kind": "robust",
        "description": "For each query (x0 = points[q_point], eps = q_eps): "
                       "argmax f is the clean prediction 'label' on every "
                       "x with ||x - x0||_inf <= eps"
                       + ("" if clip is None else
                          ", intersected with [0,1]^n (the image domain)")
                       + ".",
        "n_points": n_pts, "n_queries": int(len(arrays["q_eps"])),
        "radii": radii, "units": units, "input_clip": clip,
        "label_rule": "label = argmax f(x0) (the network's clean prediction; "
                      "every experiment verified the prediction); the ground "
                      "truth is 'true_label'",
        "point_selection": src,
        "queries_file": f"{name}_queries.npz",
        "queries_arrays": {k: _ARR_DOC[k] for k in arrays if k in _ARR_DOC},
    }


_ARR_DOC = {
    "x0": "(P, n) float64 query centres (network input coordinates)",
    "x0_uint8": "(P, 784) uint8; the network input is x0_uint8 / 255.0",
    "label": "(P,) int64 property label = clean prediction",
    "true_label": "(P,) int64 ground-truth class",
    "idx": "(P,) int64 index into the source split",
    "q_point": "(Q,) int64 point of each query",
    "q_eps": "(Q,) float64 L-inf radius of each query",
    "q_eps255": "(Q,) int64 radius numerator over 255",
    "mu": "(n,) training mean of each raw feature",
    "sd": "(n,) training std (+1e-12) of each raw feature",
}


def approx784_margin(net, lo, hi, label):
    """E9 / E12a / E12b's sparse approx star (``tighten=True``), transcribed
    call for call from their query functions: the reference member of the
    784-input instances."""
    import mnist as MN
    if len(net.layers) == 1:
        layer = net.layers[0]
        A, ol, oh, el, eh = MN.relax_layer_sparse(layer, lo, hi,
                                                  pieces=layer.pieces())
        S = MN.KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=True)
    else:
        l1, l2 = net.layers
        A, ol, oh, el, eh = MN.relax_layer_sparse(l1, lo, hi,
                                                  pieces=l1.pieces())
        S1 = MN.KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=True)
        h_lo, h_hi = S1.bounds()
        A2, ol2, oh2, el2, eh2 = MN.relax_layer_sparse(l2, h_lo, h_hi,
                                                       pieces=l2.pieces())
        S = MN.KANSparseStarDeep(S1, A2, ol2, oh2, el2, eh2, tighten=True)
    m, _, _ = S.margin(int(label))
    return float(m)


# ============================================================== loading

def load(name):
    """``(net, spec, arrays)`` from the **released files alone**."""
    from kanverify import KAN
    net = KAN.load(NETS / f"{name}.npz")
    spec = json.loads((PROPS / f"{name}.json").read_text())
    arrays = None
    p = PROPS / f"{name}_queries.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False)
        arrays = {k: z[k] for k in z.files}
    return net, spec, arrays


def robust_queries(spec, arrays):
    """Flat query list: ``qid`` is ``p<point>@<eps>`` (eps as repr)."""
    prop = [p for p in spec["properties"] if p["kind"] == "robust"][0]
    if "x0_uint8" in arrays:
        X = arrays["x0_uint8"].astype(np.float64) / 255.0
    else:
        X = np.asarray(arrays["x0"], float)
    out = []
    clip = prop.get("input_clip")
    for q, (p, e) in enumerate(zip(arrays["q_point"], arrays["q_eps"])):
        x0 = X[int(p)]
        lo, hi = x0 - e, x0 + e
        if clip is not None:
            lo, hi = np.maximum(lo, clip[0]), np.minimum(hi, clip[1])
        out.append(dict(q=q, qid=f"p{int(p)}@{float(e)!r}", pos=int(p),
                        idx=int(arrays["idx"][int(p)]), eps=float(e),
                        eps255=(int(arrays["q_eps255"][q])
                                if "q_eps255" in arrays else None),
                        x0=x0, lo=lo, hi=hi,
                        label=int(arrays["label"][int(p)]),
                        true_label=int(arrays["true_label"][int(p)])))
    return out


def box_queries(spec):
    out = []
    for p in spec["properties"]:
        if p["kind"] != "box":
            continue
        for b in p["boxes"]:
            out.append(dict(qid=f"{p['id']}-{b['idx']}", prop=p["id"],
                            idx=int(b["idx"]), lo=np.asarray(b["lo"], float),
                            hi=np.asarray(b["hi"], float), rule=p["rule"],
                            threshold=p.get("threshold"),
                            dt=p.get("dt"), target=p.get("target_T")))
    return out
