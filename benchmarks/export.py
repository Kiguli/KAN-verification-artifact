"""Export the paper's KANs + properties as a verification benchmark.

No KAN benchmark exists in any VNN-COMP edition (2021-2025). This script
writes, per instance:

  benchmarks/nets/<name>.npz          the network (kanverify.KAN.save format:
                                      coefficients + per-layer grid metadata --
                                      a KAN checkpoint is NOT fully specified
                                      by its weights alone)
  benchmarks/props/<name>.json        property specifications: input boxes and
                                      linear output properties, in a small
                                      self-describing JSON schema (VNN-LIB is
                                      ReLU/ONNX-centric and has no spline-edge
                                      operator; the JSON carries the same
                                      logical content and documents itself)
  benchmarks/props/<name>_points.npz  the property points (and the recorded
                                      reference results) for instances whose
                                      properties are anchored at concrete
                                      inputs.  Vectors live here, never in the
                                      JSON.

Two families of instance, produced by two paths:

* the **case studies** (`CASES`) are rebuilt deterministically through
  `experiments/common.py` with the paper's seeds, so the exported bytes are the
  paper's networks;
* the **literature instances** (`LIT`) are the networks of E12a/E12b/E12c --
  Fashion-MNIST at 784 inputs, a depth-2 [784,16,10] MNIST net, and three real
  UCI tabular KANs.  Those took 30+ minutes each to train, so they are *not*
  retrained: they are read from the caches under `data/` that the experiments
  wrote, and every one is round-trip checked against the accuracy and the
  per-point predictions recorded in `results/`.  A net that does not reproduce
  its recorded behaviour is reported and **not shipped**.

Run:  python benchmarks/export.py                 everything (~2-4 min of
                                                  deterministic retraining for
                                                  the case studies)
      python benchmarks/export.py --from-cache    literature instances only,
                                                  no training at all
      python benchmarks/export.py --cases-only    case studies only
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import common as C  # noqa: E402
import mnist as M  # noqa: E402  (read-only: weights_sha256 / predict_batched)
from kanverify import KAN  # noqa: E402

NETS = ROOT / "benchmarks" / "nets"
PROPS = ROOT / "benchmarks" / "props"
RESULTS = ROOT / "results"
DATA = ROOT / "data"

# (case key in common.py, arm) -> benchmark instances. Every entry retrains
# with the paper's seeds through C.train_best, so the exported bytes are the
# paper's networks.
CASES = [
    ("e1-annulus", "pwl"), ("e1-annulus", "cubic"),
    ("cs1-barrier", "pwl"), ("cs1-barrier", "cubic"),
    ("cs1-ctrl", "pwl"), ("cs1-ctrl", "cubic"),
    ("cs2-toy", "pwl"), ("cs2-toy", "cubic"),
    ("cs3-lv", "pwl"), ("cs3-lv", "cubic"),
    ("cs4-feynman", "pwl"), ("cs4-feynman", "cubic"),
    ("cs5-moons", "pwl"), ("cs5-moons", "cubic"),
    ("cs5b-tab4", "pwl"), ("cs5b-tab4", "cubic"),
]

# The literature instances, in index order.  Names are <task>-<arm>, as for the
# case studies.  The tabular tags are NOT hard-coded: which seed's net E12c
# selected is read out of results/e12c_tabular.json, so this list only fixes the
# (dataset, arm) pairs.
LIT_TABULAR = [("magic", "pwl"), ("magic", "cubic"),
               ("drybean", "pwl"), ("drybean", "cubic"),
               ("wdbc", "pwl"), ("wdbc", "cubic")]
LIT = ["fashion-fckan-cubic", "mnist-depth2-cubic"] + \
      [f"{d}-{a}" for d, a in LIT_TABULAR]

SCHEMA = "kan-benchmark/v1"

# Every props JSON must carry these; `validate_props` enforces it on the whole
# directory (old instances included) at the end of every run.
REQUIRED = ("schema", "task", "type", "input_dim", "output_dim", "domain",
            "notes", "properties", "training")

ALTER = ("Alter, Lapid & Sipper, 'Robustness of Kolmogorov-Arnold Networks', "
         "arXiv:2408.13809 (TMLR 2025)")
POETA = ("Poeta, Giobergia, Pastor, Cerquitelli & Baralis, 'A Benchmarking "
         "Study of Kolmogorov-Arnold Networks on Tabular Data', "
         "arXiv:2406.14529")


def props_for(case, net, rec):
    """Property specs mirroring the paper's experiments for this case.

    v1 bug (fixed in v2): the registry in ``experiments/common.py`` spells the
    classification kind ``"cls"``, and this function tested
    ``kind == "classification"``, so every classifier was exported with the
    regression property.  The concrete v2 property files are written by
    :func:`export_v2`; this v1 writer is kept for ``--cases-only`` and now tests
    the registry's own spelling.
    """
    kind = rec.get("kind", "cls")
    c = np.asarray(rec.get("x_center", np.zeros(net.widths[0]))).reshape(-1)
    h = np.asarray(rec.get("x_halfspan", np.ones(net.widths[0]))).reshape(-1)
    if c.size == 1:
        c = np.full(net.widths[0], float(c))
    if h.size == 1:
        h = np.full(net.widths[0], float(h))
    dom = [[float(lo), float(hi)] for lo, hi in zip(c - h, c + h)]
    out = {
        "schema": "kan-benchmark/v1",
        "task": case,
        "type": kind,
        "input_dim": net.widths[0],
        "output_dim": net.widths[-1],
        "domain": dom,
        "notes": "Radii/boxes match the paper's experiments; see results/.",
        "properties": [],
    }
    if kind == "cls":
        out["properties"].append({
            "id": "local-robustness",
            "description": "For x0 drawn from the released eval set: the "
                           "predicted label is invariant on the L-inf ball.",
            "eps": rec.get("bench_eps", [0.02, 0.05, 0.1]),
        })
    else:
        out["properties"].append({
            "id": "output-range",
            "description": "Certified enclosure of the scalar output over "
                           "each box of a uniform cover of the domain; "
                           "threshold properties per the paper (e.g. |f|<=1 "
                           "for cs4-feynman, sign conditions for cs1-*).",
            "cover": rec.get("bench_cover", 8),
        })
    return out


# ------------------------------------------------------------------ helpers

def n_params(net):
    return int(sum(l.coef.size + (l.w_base.size if l.use_base else 0)
                   for l in net.layers))


def layer_meta(net):
    """The grid metadata, echoed into the props JSON.

    It is already inside the .npz (that is the point of `KAN.save`), but a
    reader of the property file should not have to open the weights to learn
    what function space the net lives in -- and for `mnist-depth2-cubic`
    layer 2's grid is nothing like layer 1's.
    """
    return [{"n_in": int(l.n_in), "n_out": int(l.n_out),
             "grid_min": float(l.grid_min), "grid_max": float(l.grid_max),
             "num_cells": int(l.num_cells), "degree": int(l.degree),
             "use_base": bool(l.use_base)} for l in net.layers]


def _rows(blob, kind):
    return [r for r in blob["rows"] if r.get("kind") == kind]


def validate_props(path):
    """Machine-readable + self-describing on the shared schema.  Returns []."""
    bad = []
    spec = json.loads(Path(path).read_text())
    for k in REQUIRED:
        if k not in spec:
            bad.append(f"missing key '{k}'")
    if spec.get("schema") != SCHEMA:
        bad.append(f"schema {spec.get('schema')!r} != {SCHEMA!r}")
    dom = spec.get("domain", [])
    if len(dom) != spec.get("input_dim"):
        bad.append(f"len(domain)={len(dom)} != input_dim={spec.get('input_dim')}")
    if any(len(b) != 2 or not (b[0] <= b[1]) for b in dom):
        bad.append("domain entries are not ordered [lo, hi] pairs")
    props = spec.get("properties", [])
    if not props:
        bad.append("no properties")
    for i, p in enumerate(props):
        for k in ("id", "description"):
            if k not in p:
                bad.append(f"properties[{i}] missing '{k}'")
    return bad


def _skeleton(task, net, domain, notes, source):
    return {
        "schema": SCHEMA,
        "task": task,
        "type": "cls",
        "input_dim": int(net.widths[0]),
        "output_dim": int(net.widths[-1]),
        "domain": [[float(lo), float(hi)] for lo, hi in domain],
        "notes": notes,
        "properties": [],
        # additive, same shape on every literature instance
        "layers": layer_meta(net),
        "source": source,
    }


def _ship(name, net, spec, arrays, group="literature"):
    """Write the net, the props JSON and the vector sidecar; index entry back."""
    net.save(NETS / f"{name}.npz")
    if arrays is not None:
        np.savez_compressed(PROPS / f"{name}_points.npz", **arrays)
    (PROPS / f"{name}.json").write_text(json.dumps(spec, indent=1))
    print(f"exported {name}: widths={net.widths} params={n_params(net)}")
    return {"name": name, "widths": [int(w) for w in net.widths],
            "params": n_params(net), "group": group}


# ------------------------------------------------- E12a: Fashion-MNIST FCKAN

def export_fashion(fails):
    name, blob = "fashion-fckan-cubic", json.loads(
        (RESULTS / "e12a_fashion.json").read_text())
    meta = blob["meta"]
    cache = DATA / "fashion" / "kan_cubic.npz"
    net = KAN.load(cache)

    z = np.load(DATA / "fashion" / "decoded.npz")   # uint8/255.0, nothing else
    Xte, Yte = z["Xte"], z["Yte"]
    acc = float((M.predict_batched(net, Xte) == Yte).mean())
    sha = M.weights_sha256(net)
    q = _rows(blob, "query")
    sel = _rows(blob, "testpoints")[0]["sel"]
    eps255 = list(meta["eps255"])
    by = {(r["idx"], r["eps255"]): r for r in q}
    pred = {i: int(np.argmax(net.forward(Xte[i][None, :])[0])) for i in sel}
    n_match = sum(1 for r in q if pred[r["idx"]] == r["pred"])

    ok = (abs(acc - meta["clean_acc_full_test"]) < 1e-12
          and sha == meta["weights_sha256"] and n_match == len(q))
    print(f"  {name}: KAN.load -> acc {acc:.4f} (recorded "
          f"{meta['clean_acc_full_test']:.4f}), {n_match}/{len(q)} recorded "
          f"query predictions reproduced, weights sha256 "
          f"{'==' if sha == meta['weights_sha256'] else '!='} recorded")
    if not ok:
        fails.append(f"{name}: round trip FAILED (acc {acc} vs "
                     f"{meta['clean_acc_full_test']}, preds {n_match}/{len(q)},"
                     f" sha {sha} vs {meta['weights_sha256']}) -- NOT SHIPPED")
        return None

    x8 = np.rint(Xte[sel] * 255.0).astype(np.uint8)
    assert np.array_equal(x8.astype(np.float64) / 255.0, Xte[sel])
    arrays = {
        "idx": np.asarray(sel, dtype=np.int64),
        "x0_uint8": x8,
        "label": Yte[sel].astype(np.int64),
        "pred": np.array([pred[i] for i in sel], dtype=np.int64),
        "eps255": np.asarray(eps255, dtype=np.int64),
        "ref_status": np.array([[by[(i, e)]["status"] for e in eps255]
                                for i in sel], dtype="U8"),
        "ref_margin": np.array([[by[(i, e)]["margin"] for e in eps255]
                                for i in sel], dtype=np.float64),
    }
    spec = _skeleton(
        "fashion-fckan", net, [(0.0, 1.0)] * 784,
        "Fashion-MNIST pixels in [0,1] (uint8/255). Every property box is "
        "intersected with this domain: the L-inf ball is CLIPPED to [0,1]^784, "
        "exactly as E12a verifies it.",
        {"family": "depth-1 member of the FCKAN family of " + ALTER,
         "scope": "same edge parameterisation (G=5 knots, spline order k=3, "
                  "SiLU base branch) and the same grayscale dataset family; "
                  "this is our own network trained in kanverify's "
                  "parameterisation, NOT a checkpoint of Alter et al., which "
                  "we do not have",
         "experiment": "E12a", "results": "results/e12a_fashion.json",
         "net_cache": str(cache.relative_to(ROOT)).replace("\\", "/"),
         "weights_sha256": sha, "n_edges": int(meta["n_edges"]),
         "clean_acc_full_test": float(acc)})
    spec["dataset"] = {
        "name": "fashion-mnist", "split": "test", "n_test": int(len(Yte)),
        "input_scale": "uint8 / 255.0, no mean/std normalisation",
        "sha256": meta["sha256"]}
    spec["properties"].append({
        "id": "local-robustness",
        "description": "For each released point x0: argmax f is constant on "
                       "{x : ||x - x0||_inf <= eps} intersect [0,1]^784. "
                       "E12a's own verdicts at these radii are in ref_status.",
        "eps": [float(e) / 255.0 for e in eps255],
        "eps255": [int(e) for e in eps255],
        "input_clip": [0.0, 1.0],
        "n_points": int(len(sel)),
        "points_file": f"{name}_points.npz",
        "points_arrays": {
            "idx": "index into the Fashion-MNIST test split",
            "x0_uint8": "(n, 784) uint8; the network input is x0_uint8/255.0",
            "label": "ground-truth class", "pred": "clean prediction of this net",
            "eps255": "the radii, numerator over 255",
            "ref_status": "(n, n_eps) E12a verdict, reference only",
            "ref_margin": "(n, n_eps) E12a certified margin, reference only"},
        "point_selection": "E12a draws 50 correctly-classified test images "
                           "with seed 1212; the same 50, in the same order.",
    })
    spec["properties"].append({
        "id": "attack-only-budget",
        "description": "Alter et al.'s own grayscale budget is 32/255. E12a "
                       "attacks there and certifies nothing: at 32/255 PGD "
                       "broke 50/50 points. Recorded so that a verifier is "
                       "not measured against a radius the paper does not "
                       "claim.",
        "eps": [float(meta["eps_attack255"]) / 255.0],
        "eps255": [int(meta["eps_attack255"])],
        "certified": False,
    })
    spec["training"] = {"seed": int(meta["seeds"]["net"]),
                        "train": float(_rows(blob, "arm")[0]["train_acc"]),
                        "test": float(acc), "metric": "accuracy",
                        "plan": meta["plan"], "note": "not retrained here; "
                        "loaded from the E12a cache (523 s of training)"}
    return _ship(name, net, spec, arrays)


# -------------------------------------------------- E12b: depth-2 MNIST KAN

def export_mnist_depth2(fails):
    name, blob = "mnist-depth2-cubic", json.loads(
        (RESULTS / "e12b_depth2.json").read_text())
    meta = blob["meta"]
    sel_arm = meta["selected"]
    cache = DATA / "mnist" / f"kan_cubic16fix_{sel_arm}.npz"
    net = KAN.load(cache)

    z = np.load(DATA / "mnist" / "decoded.npz")
    Xte, Yte = z["Xte"], z["Yte"]
    acc = float((M.predict_batched(net, Xte) == Yte).mean())
    sha = M.weights_sha256(net)
    rec_sha = meta["weights_sha256"][sel_arm]
    q = _rows(blob, "query")
    sel = _rows(blob, "testpoints")[0]["sel"]
    eps255 = list(meta["eps255"])
    by = {(r["idx"], r["eps255"]): r for r in q}
    pred = {i: int(np.argmax(net.forward(Xte[i][None, :])[0])) for i in sel}
    n_match = sum(1 for r in q if pred[r["idx"]] == r["pred"])

    ok = (abs(acc - meta["selected_acc"]) < 1e-12 and sha == rec_sha
          and n_match == len(q))
    print(f"  {name}: KAN.load -> acc {acc:.4f} (recorded "
          f"{meta['selected_acc']:.4f}), {n_match}/{len(q)} recorded query "
          f"predictions reproduced, weights sha256 "
          f"{'==' if sha == rec_sha else '!='} recorded")
    if not ok:
        fails.append(f"{name}: round trip FAILED (acc {acc} vs "
                     f"{meta['selected_acc']}, preds {n_match}/{len(q)}, "
                     f"sha {sha} vs {rec_sha}) -- NOT SHIPPED")
        return None

    x8 = np.rint(Xte[sel] * 255.0).astype(np.uint8)
    assert np.array_equal(x8.astype(np.float64) / 255.0, Xte[sel])
    arrays = {
        "idx": np.asarray(sel, dtype=np.int64),
        "x0_uint8": x8,
        "label": Yte[sel].astype(np.int64),
        "pred": np.array([pred[i] for i in sel], dtype=np.int64),
        "eps255": np.asarray(eps255, dtype=np.int64),
        "ref_status": np.array([[by[(i, e)]["status"] for e in eps255]
                                for i in sel], dtype="U8"),
        "ref_margin": np.array([[by[(i, e)]["margin"] for e in eps255]
                                for i in sel], dtype=np.float64),
    }
    g2 = net.layers[1]
    spec = _skeleton(
        "mnist-depth2", net, [(0.0, 1.0)] * 784,
        "MNIST pixels in [0,1] (uint8/255); property boxes are clipped to "
        "[0,1]^784. THIS IS THE INSTANCE THE GRID METADATA EXISTS FOR: layer "
        f"1's grid is [0,1] and layer 2's is [{g2.grid_min:.4f}, "
        f"{g2.grid_max:.4f}], placed on the measured distribution of layer-1 "
        "outputs. Load the weights without the per-layer grid and the network "
        "is a different function (E9's [784,16,10] arm, whose layer-2 grid was "
        "left at [0,1], scored 0.0369 -- below chance -- because every hidden "
        "activation fell outside the spline support, where the spline part is "
        "identically zero).",
        {"family": "the repaired depth-2 MNIST KAN of E12b",
         "scope": "E9 recorded a depth-2 training collapse; E12b re-places "
                  "layer 2's grid (two floats) and re-trains. Strategy "
                  f"'{sel_arm}' = " + ("pct-init + re-grid" if sel_arm == "B"
                                       else "pct-init") + ".",
         "experiment": "E12b", "results": "results/e12b_depth2.json",
         "net_cache": str(cache.relative_to(ROOT)).replace("\\", "/"),
         "weights_sha256": sha, "n_edges": 12704,
         "clean_acc_full_test": float(acc)})
    spec["dataset"] = {
        "name": "mnist", "split": "test", "n_test": int(len(Yte)),
        "input_scale": "uint8 / 255.0, no mean/std normalisation",
        "sha256": meta.get("data_sha256")}
    spec["properties"].append({
        "id": "local-robustness",
        "description": "For each released point x0: argmax f is constant on "
                       "{x : ||x - x0||_inf <= eps} intersect [0,1]^784. "
                       "E12b's own verdicts are in ref_status.",
        "eps": [float(e) / 255.0 for e in eps255],
        "eps255": [int(e) for e in eps255],
        "input_clip": [0.0, 1.0],
        "n_points": int(len(sel)),
        "points_file": f"{name}_points.npz",
        "points_arrays": {
            "idx": "index into the MNIST test split",
            "x0_uint8": "(n, 784) uint8; the network input is x0_uint8/255.0",
            "label": "ground-truth class", "pred": "clean prediction of this net",
            "eps255": "the radii, numerator over 255",
            "ref_status": "(n, n_eps) E12b verdict, reference only",
            "ref_margin": "(n, n_eps) E12b certified margin, reference only"},
        "point_selection": "E12b draws 25 correctly-classified test images "
                           "with seed 1616; the same 25, in the same order.",
    })
    cand = [r for r in _rows(blob, "candidate") if r["strategy"] == sel_arm][0]
    spec["training"] = {"seed": int(meta["net_seed"]),
                        "train": float(cand["train_acc"]),
                        "test": float(acc), "metric": "accuracy",
                        "plan": meta["plan"], "note": "not retrained here; "
                        "loaded from the E12b cache (611 s of training)"}
    return _ship(name, net, spec, arrays)


# ------------------------------------------------------ E12c: tabular KANs

TAB_TITLE = {"magic": "MAGIC Gamma Telescope", "drybean": "Dry Bean",
             "wdbc": "Breast Cancer (WDBC)"}


def export_tabular(fails):
    import e12c_tabular as T                                   # read-only
    blob = json.loads((RESULTS / "e12c_tabular.json").read_text())
    meta = blob["meta"]
    trains = {(r["dataset"], r["arm"]): r for r in _rows(blob, "train")}
    pts = _rows(blob, "point")
    vec = np.load(RESULTS / "e12c_tabular_vectors.npz")
    out = []
    for ds in ("magic", "drybean", "wdbc"):
        data, dmeta = T.load_tabular(ds, log=lambda *a, **k: None)
        for arm in ("pwl", "cubic"):
            if (ds, arm) not in trains:
                continue
            rec = trains[(ds, arm)]
            name = f"{ds}-{arm}"
            cache = DATA / "tabular" / "nets" / f"{rec['tag']}.npz"
            net = KAN.load(cache)
            tr = float((net.predict(data["Xtr"]) == data["ytr"]).mean())
            te = float((net.predict(data["Xte"]) == data["yte"]).mean())
            sha = M.weights_sha256(net)
            rec_sha = meta["weights_sha256"][f"{ds}/{arm}"]

            rows = sorted([r for r in pts
                           if r["dataset"] == ds and r["arm"] == arm],
                          key=lambda r: r["pos"])
            idx = np.asarray([r["idx"] for r in rows], dtype=np.int64)
            x0 = data["Xte"][idx]
            p = net.predict(x0)
            n_match = int(sum(int(p[i]) == rows[i]["pred"]
                              for i in range(len(rows))))
            ok = (abs(tr - rec["train_acc"]) < 1e-12
                  and abs(te - rec["test_acc"]) < 1e-12
                  and sha == rec_sha and n_match == len(rows)
                  and np.array_equal(x0, vec[f"{ds}_{arm}_x0"]))
            print(f"  {name}: KAN.load -> train {tr:.4f}/test {te:.4f} "
                  f"(recorded {rec['train_acc']:.4f}/{rec['test_acc']:.4f}), "
                  f"{n_match}/{len(rows)} recorded search-point predictions "
                  f"reproduced, weights sha256 "
                  f"{'==' if sha == rec_sha else '!='} recorded")
            if not ok:
                fails.append(
                    f"{name}: round trip FAILED (train {tr} vs "
                    f"{rec['train_acc']}, test {te} vs {rec['test_acc']}, "
                    f"preds {n_match}/{len(rows)}, sha {sha} vs {rec_sha}) "
                    "-- NOT SHIPPED")
                continue

            rungs = [float(r) for r in meta["rungs"][f"{ds}/{arm}"]]
            arrays = {
                "idx": idx,
                "x0": x0,
                "label": data["yte"][idx].astype(np.int64),
                "pred": p.astype(np.int64),
                "eps": np.asarray(rungs, dtype=np.float64),
                "mu": np.asarray(data["mu"], dtype=np.float64),
                "sd": np.asarray(data["sd"], dtype=np.float64),
                "feature_names": np.asarray(data["feature_names"]),
                "classes": np.asarray(data["classes"]),
                "ref_r_cert": np.asarray(
                    [np.nan if r["r_cert"] is None else r["r_cert"]
                     for r in rows], float),
                "ref_r_break": np.asarray(
                    [np.nan if r["r_break"] is None else r["r_break"]
                     for r in rows], float),
                "ref_censored": np.asarray([bool(r["censored"]) for r in rows]),
            }
            pad = max(rungs)
            dom = list(zip(x0.min(0) - pad, x0.max(0) + pad))
            spec = _skeleton(
                ds, net, dom,
                "Inputs are STANDARDISED features, not physical units: "
                "x_std = (x_phys - mu) / (sd + 1e-12) with mu, sd taken from "
                "the TRAINING split only. Every radius below is an L-inf "
                "radius in those units, i.e. in training standard deviations "
                "per feature; mu and sd ship in the sidecar so the physical "
                "radius per feature is r * sd. The domain is the bounding box "
                "of the released search points widened by the largest radius, "
                "so every property box is inside it.",
                {"family": f"{TAB_TITLE[ds]} in the [n_features, k, n_classes] "
                           "shape of " + POETA,
                 "scope": "same datasets and same layer shape as that "
                          "benchmarking study; the networks are our own, "
                          "trained in kanverify's parameterisation, and the "
                          "certified radii are E12c's contribution, not "
                          "Poeta et al.'s",
                 "experiment": "E12c", "results": "results/e12c_tabular.json",
                 "net_cache": str(cache.relative_to(ROOT)).replace("\\", "/"),
                 "weights_sha256": sha, "e12c_tag": rec["tag"],
                 "k": int(rec["k"]), "mode": rec["mode"],
                 "test_acc": float(te)})
            spec["dataset"] = {
                "name": ds, "title": TAB_TITLE[ds], "source": "UCI",
                "file": dmeta["file"], "url": dmeta["url"],
                "sha256": dmeta["sha256"],
                "n_rows": int(dmeta["n_rows"]),
                "n_features": int(dmeta["n_features"]),
                "classes": list(data["classes"]),
                "split": {"seed": 1234, "rule": "np.random.default_rng(1234)."
                          "permutation(n); first n_train rows train, next "
                          "n_test rows test",
                          "n_train": int(dmeta["n_train"]),
                          "n_test": int(dmeta["n_test"])}}
            spec["standardization"] = {
                "kind": "z-score, per feature",
                "formula": "x_std = (x_phys - mu) / sd",
                "fitted_on": "training split only",
                "sd": "sd = X_train.std(0) + 1e-12",
                "epsilon": 1e-12,
                "radius_units": "one training standard deviation per feature; "
                                "physical radius on feature j is r * sd[j]",
                "arrays": {"mu": "(n_features,) in the sidecar",
                           "sd": "(n_features,) in the sidecar"},
                "off_grid_test_fraction": float(dmeta["outside3_test"]),
            }
            spec["properties"].append({
                "id": "certified-radius",
                "description": "For each released search point x0, the largest "
                               "ladder rung r with argmax f constant on "
                               "{x : ||x - x0||_inf <= r}, searched over the "
                               "rungs in 'eps'. E12c's own r_cert (and the "
                               "radius r_break at which a re-executed witness "
                               "misclassifies) are in the sidecar.",
                "eps": rungs,
                "ladder": "0.0025 * 2**(j/2), j = 0, 1, ...; r_max for this "
                          "dataset is %.5f" % meta["r_max"][ds],
                "units": "L-inf, standardised feature units (see "
                         "'standardization')",
                "n_points": int(len(rows)),
                "points_file": f"{name}_points.npz",
                "points_arrays": {
                    "idx": "index into the standardised test split",
                    "x0": "(n, n_features) standardised search points",
                    "label": "ground-truth class",
                    "pred": "clean prediction of this net",
                    "eps": "the ladder rungs E12c searched for this arm",
                    "mu": "(n_features,) training mean, physical units",
                    "sd": "(n_features,) training std + 1e-12",
                    "feature_names": "(n_features,) UCI names",
                    "classes": "output class names, in label order",
                    "ref_r_cert": "(n,) E12c certified radius, reference only",
                    "ref_r_break": "(n,) E12c witness radius, NaN if none was "
                                   "found up to the top rung",
                    "ref_censored": "(n,) True if no witness was found"},
                "point_selection": "E12c draws 80 test points with seed 2424; "
                                   "the same 80, in the same order.",
            })
            spec["training"] = {"seed": int(rec["seed"]), "train": tr,
                                "test": te, "metric": "accuracy",
                                "epochs": 300, "lr": 0.05, "batch": 256,
                                "note": "not retrained here; loaded from the "
                                        "E12c cache"}
            out.append(_ship(name, net, spec, arrays))
    return out


# ---------------------------------------------------------------- driver

# The seeds the verifying experiments trained with, where they differ from
# ``train_best``'s (0, 1, 2) default.  CS5, E6 and E13 verified the seed-0 tab4
# cubic net; v1 shipped the seed-1 net ``train_best`` prefers (v2 fix).
SEEDS = {("cs5b-tab4", "cubic"): (0,)}


def export_cases():
    index = []
    for case, arm in CASES:
        rec = C.load_case(case)
        net, info = C.train_best(rec, arm, seeds=SEEDS.get((case, arm),
                                                            (0, 1, 2)))
        name = f"{case}-{arm}"
        net.save(NETS / f"{name}.npz")
        spec = props_for(case, net, rec)
        spec["training"] = {k: info[k] for k in ("seed", "train", "test")
                           if k in info}
        (PROPS / f"{name}.json").write_text(json.dumps(spec, indent=1))
        index.append({"name": name, "widths": net.widths,
                      "params": int(sum(l.coef.size +
                                        (l.w_base.size if l.use_base else 0)
                                        for l in net.layers)),
                      "group": "case-study"})
        print(f"exported {name}: widths={net.widths}")
    return index


def export_literature(fails):
    index = []
    for entry in (export_fashion(fails), export_mnist_depth2(fails)):
        if entry is not None:
            index.append(entry)
    index += export_tabular(fails)
    return index


def write_index(new_entries):
    """Merge into the released inventory, in the canonical order.

    `--from-cache` must not drop the case studies it did not rebuild, so the
    existing index is read and updated by name rather than overwritten.
    """
    path = ROOT / "benchmarks" / "index.json"
    by = {}
    if path.exists():
        cur = json.loads(path.read_text())
        if isinstance(cur, dict):              # v2 index: {"instances": [...]}
            cur = cur["instances"]
        for e in cur:
            e.setdefault("group", "case-study")
            by[e["name"]] = e
    for e in new_entries:
        by[e["name"]] = e
    order = [f"{c}-{a}" for c, a in CASES] + LIT
    out = [by[n] for n in order if n in by]
    out += [by[n] for n in sorted(by) if n not in order]
    path.write_text(json.dumps(out, indent=1))
    return out


# =========================================================== release v2
#
# `python benchmarks/export.py --v2` builds release v2 from the v1 files plus
# two new networks, trains nothing but the seed-0 tab4 cubic net (1 s), and
# runs the S0 gates.  `--add-reference` is the second pass after E15.

V2_ID = "s0_bench_v2"
V2_TOL = 1e-9


def _res(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def _recorded_identity():
    """name -> the identity the verifying experiment recorded for its net:
    ``sha`` (+ the row it came from) where one was recorded, else the seed and
    held-out score, which the gate backs with a retrain at that seed."""
    out = {}
    e13 = [r for r in _res("e13_crown")["rows"] if r["kind"] == "net"]
    for r in e13:
        if r["query_set"] == "E1":
            out[f"e1-annulus-{r['arm']}"] = dict(
                sha=r["weights_sha256"], src="e13_crown.json kind=net "
                f"query_set=E1 arm={r['arm']}", seed=r["seed"])
        elif r["query_set"] in ("B2", "B3"):
            out[f"{r['case']}-{r['arm']}"] = dict(
                sha=r["weights_sha256"], src=f"e13_crown.json kind=net "
                f"query_set={r['query_set']} case={r['case']}", seed=r["seed"])
    for r in _res("e14_reachtube")["rows"]:
        if r["kind"] == "net":
            out[f"cs3-lv-{r['arm']}"] = dict(
                sha=r["weights_sha256"], seed=r["seed"],
                src=f"e14_reachtube.json kind=net arm={r['arm']}")
    for r in _res("e9_mnist")["rows"]:
        if r["kind"] == "arm" and r["arm"] in ("cubic", "pwl"):
            out[f"mnist-d1-{r['arm']}"] = dict(
                sha=r["weights_sha256"], seed=r["seed"],
                test_acc=r["test_acc"],
                src=f"e9_mnist.json kind=arm arm={r['arm']}")
    a = [r for r in _res("e12a_fashion")["rows"] if r["kind"] == "arm"][0]
    out["fashion-fckan-cubic"] = dict(sha=a["weights_sha256"], seed=a["seed"],
                                      src="e12a_fashion.json kind=arm")
    m = _res("e12b_depth2")["meta"]
    out["mnist-depth2-cubic"] = dict(
        sha=m["weights_sha256"][m["selected"]], seed=m["net_seed"],
        src=f"e12b_depth2.json meta.weights_sha256[{m['selected']}]")
    m = _res("e12c_tabular")["meta"]
    for k, v in m["weights_sha256"].items():
        ds, arm = k.split("/")
        out[f"{ds}-{arm}"] = dict(sha=v, src=f"e12c_tabular.json "
                                  f"meta.weights_sha256[{k}]")
    # no sha recorded: seed + held-out score of the verifying experiment
    cs1 = _res("e5_cs1_pendulum")["meta"]["nets"]
    for case in ("cs1-barrier", "cs1-ctrl"):
        v = cs1[f"{case}/pwl"]
        out[f"{case}-pwl"] = dict(seed=v["seed"], test=v["test"],
                                  src=f"e5_cs1_pendulum.json meta.nets"
                                      f"[{case}/pwl]")
    v = _res("e5_cs2_toy")["meta"]["nets"]["pwl G=16"]
    out["cs2-toy-pwl"] = dict(seed=v["seed"], test=v["test"],
                              src="e5_cs2_toy.json meta.nets[pwl G=16]")
    cs4 = _res("e5_cs4_feynman")["meta"]["nets"]
    for arm in ("pwl", "cubic"):
        v = cs4[f"cs4-feynman/{arm}"]
        out[f"cs4-feynman-{arm}"] = dict(
            seed=v["seed"], test=v["test"],
            src=f"e5_cs4_feynman.json meta.nets[cs4-feynman/{arm}]")
    cs5 = _res("e5_cs5_tabular")["meta"]["nets"]
    for key, task in (("moons", "cs5-moons"), ("tab4", "cs5b-tab4")):
        for arm in ("pwl", "cubic"):
            v = cs5[f"{key}/{arm}"]
            out[f"{task}-{arm}"] = dict(
                seed=v["seed"], test=v["info_test"],
                src=f"e5_cs5_tabular.json meta.nets[{key}/{arm}]")
    return out


def _retrain_sha(args):
    """Worker: retrain one case-study arm at one seed, return its sha."""
    name, seed = args
    import common as C_
    from mnist import weights_sha256 as sha_
    task, arm = name.rsplit("-", 1)
    rec = C_.load_case(task)
    net, _ = C_.train_case(rec, arm, seed=seed)
    return name, sha_(net), C_.heldout(rec, net)


def _approx784_margin(net, lo, hi, label):
    """E9/E12a/E12b's sparse approx star (one definition, in bench_v2)."""
    import bench_v2 as BV
    return BV.approx784_margin(net, lo, hi, label)


def _source_rows_robust(name):
    """(qid -> recorded reference bound, qid -> recorded label, source text,
    reference mode) for a robustness instance, from its owner's JSON rows."""
    import bench_v2 as BV
    task, arm = BV.task_arm(name)
    ref, lab, pos_idx = {}, {}, {}
    if task == "e1-annulus":
        mode = "exact" if arm == "pwl" else "hybrid"
        for r in _res("e1_exactness")["rows"]:
            if r["kind"] == "query" and r["arm"] == arm:
                q = f"p{r['pos']}@{float(r['eps'])!r}"
                pos_idx[r["pos"]] = (r["idx"], r["x0"])
                lab[q] = r["label"]
                if r["mode"] == mode:
                    ref[q] = r["margin"]
        return ref, lab, pos_idx, f"e1_exactness.json kind=query arm={arm} " \
            f"mode={mode}", mode
    if task in ("cs5-moons", "cs5b-tab4"):
        key = "moons" if task == "cs5-moons" else "tab4"
        mode = "exact" if arm == "pwl" else "hybrid"
        for r in _res("e5_cs5_tabular")["rows"]:
            if r["kind"] == "query" and r["net"] == key and r["arm"] == arm:
                q = f"p{r['k']}@{float(r['eps'])!r}"
                pos_idx[r["k"]] = (r["point"], r["x0"])
                lab[q] = r["pred_label"]
                if r["mode"] == mode:
                    ref[q] = r["margin"]
        return ref, lab, pos_idx, f"e5_cs5_tabular.json kind=query net={key}" \
            f" arm={arm} mode={mode}", mode
    if task in ("magic", "drybean", "wdbc"):
        mode = "exact" if arm == "pwl" else "hybrid"
        for r in _res("e12c_tabular")["rows"]:
            if r["kind"] == "point" and r["dataset"] == task and \
                    r["arm"] == arm:
                pos_idx[r["pos"]] = (r["idx"], None)
                for e in BV.UCI_RUNGS:
                    q = f"p{r['pos']}@{float(e)!r}"
                    lab[q] = r["pred"]
                    rc = r.get("r_cert_pred")
                    if rc is not None and abs(rc - e) <= 1e-12 and \
                            r.get("margin_at_cert") is not None:
                        ref[q] = r["margin_at_cert"]
        return ref, lab, pos_idx, f"e12c_tabular.json kind=point dataset=" \
            f"{task} arm={arm} (margin_at_cert where r_cert_pred is the " \
            "query radius)", mode
    if task in ("mnist-d1", "fashion-fckan", "mnist-depth2"):
        src = {"mnist-d1": "e9_mnist", "fashion-fckan": "e12a_fashion",
               "mnist-depth2": "e12b_depth2"}[task]
        rows = [r for r in _res(src)["rows"] if r["kind"] == "query"
                and r.get("tighten", True)
                and (task != "mnist-d1" or r["arm"] == arm)]
        return ({(r["idx"], r["eps255"]): r["margin"] for r in rows},
                {(r["idx"], r["eps255"]): r["label"] for r in rows}, None,
                f"{src}.json kind=query" + (f" arm={arm} tighten=True"
                                            if task == "mnist-d1" else ""),
                "approx")
    raise KeyError(task)


def _source_rows_box(name):
    """qid -> (lo, hi) certified by the owner's reference member (physical
    units), plus the owner's box geometry for the transcription check."""
    import bench_v2 as BV
    task, arm = BV.task_arm(name)
    mode = "exact" if arm == "pwl" else "hybrid"
    ref, geo = {}, {}
    if task in ("cs1-barrier", "cs1-ctrl"):
        for r in _res("e5_cs1_pendulum")["rows"]:
            if r["kind"] == "box" and r["case"] == task and r["arm"] == arm \
                    and r["mode"] == mode:
                q = f"{r['prop']}-{r['idx']}"
                ref[q] = (r["cert_lo"], r["cert_hi"])
                geo[q] = (r["u_lo"], r["u_hi"])
        return ref, geo, f"e5_cs1_pendulum.json kind=box arm={arm} " \
            f"mode={mode}", mode, None
    if task == "cs2-toy":
        cfg = "pwl G=16 / exact" if arm == "pwl" else "cubic G=5 / hybrid"
        for r in _res("e5_cs2_toy")["rows"]:
            if r["kind"] == "q1_box" and r["config"] == cfg:
                q = f"Q1-{6 * r['ix'] + r['iy']}"
                ref[q] = (r["cert_lo"], r["cert_hi"])
                geo[q] = ([r["x_lo"], r["y_lo"]], [r["x_hi"], r["y_hi"]])
        return ref, geo, f"e5_cs2_toy.json kind=q1_box config={cfg}", mode, \
            None
    if task == "cs3-lv":
        rec = C.load_case(task)
        c = np.asarray(rec["x_center"], float)
        h = np.asarray(rec["x_halfspan"], float)
        for r in _res("e5_cs3_lv")["rows"]:
            if r.get("arm") != arm or r.get("mode") != mode:
                continue
            if r["kind"] == "r1":
                ref["R1-0"] = (r["s_cert_lo"], r["s_cert_hi"])
                geo["R1-0"] = ((np.array(BV.CS3_R1[0]) - c) / h,
                               (np.array(BV.CS3_R1[1]) - c) / h)
            elif r["kind"] == "r2":
                q = f"R2-{r['box']}"
                ref[q] = (r["cert_S0_lo"], None)
                geo[q] = ((np.array([r["x_lo"], r["y_lo"]]) - c) / h,
                          (np.array([r["x_hi"], r["y_hi"]]) - c) / h)
        return ref, geo, f"e5_cs3_lv.json kind=r1/r2 arm={arm} mode={mode} " \
            "(serialised outward-rounded to 6 decimals)", mode, 6
    if task == "cs4-feynman":
        for r in _res("e5_cs4_feynman")["rows"]:
            if r["kind"] == "v1_box" and r["case"] == "cs4-feynman" and \
                    r["arm"] == arm and r["mode"] == mode:
                q = f"V1-{8 * r['i'] + r['j']}"
                ref[q] = (r["cert_lo"], r["cert_hi"])
                geo[q] = (np.array([r["u_lo"], r["v_lo"]]) / 0.8,
                          np.array([r["u_hi"], r["v_hi"]]) / 0.8)
        return ref, geo, f"e5_cs4_feynman.json kind=v1_box widths=[2,5,1] " \
            f"arm={arm} mode={mode}", mode, None
    raise KeyError(task)


def _box_reference(net, spec, b, mode, max_stars):
    """Owner's reference member on one released box -> physical (lo, hi)."""
    from kanverify import box_star, hull, reach, Star
    norm = spec["normalisation"]
    mu = np.asarray(norm["output"]["mu"], float)
    sd = np.asarray(norm["output"]["sd"], float)
    stars, _ = reach(net, box_star(b["lo"], b["hi"]), mode=mode,
                     max_stars=max_stars, tighten=True)
    if b["prop"] in ("R1", "R2"):
        c = np.asarray(norm["input"]["x_center"], float)
        h = np.asarray(norm["input"]["x_halfspan"], float)
        n_in = len(c)
        es = []
        for s in stars:
            E = np.zeros((s.dim, s.n_pred))
            E[:, :n_in] = np.eye(n_in)
            dt = float(b["dt"])
            es.append(Star(c + dt * mu + dt * sd * s.c,
                           dt * sd[:, None] * s.V + h[:, None] * E, s.C, s.d))
        lo, hi = hull(es, len(c))
        return lo, hi
    lo, hi = hull(stars, net.widths[-1])
    return mu + sd * lo, mu + sd * hi


def export_v2():
    """Release v2 and the S0 gates.  Returns the number of failed gates."""
    import time as _time
    from concurrent.futures import ProcessPoolExecutor
    import bench_v2 as BV
    from kanverify import box_star, reach, verify_from_stars
    from kanverify.verify import verify_robustness

    t0 = _time.perf_counter()
    rows, gates = [], {}
    ident = _recorded_identity()

    # ---- (3) the seed-0 tab4 cubic net CS5 / E6 / E13 verified
    rec = C.load_case("cs5b-tab4")
    net, info = C.train_best(rec, "cubic", seeds=SEEDS[("cs5b-tab4", "cubic")])
    net.save(NETS / "cs5b-tab4-cubic.npz")
    rows.append(dict(kind="reexport", name="cs5b-tab4-cubic",
                     seed=int(info["seed"]), test=float(info["test"]),
                     note="v1 shipped the seed-1 net train_best(0,1,2) "
                          "prefers; CS5 verified seed 0"))
    print(f"re-exported cs5b-tab4-cubic at seed {info['seed']} "
          f"(held-out error {info['test']:.6f})")

    # ---- (4) the two [784,10] MNIST KANs of E9
    for arm in ("cubic", "pwl"):
        n = f"mnist-d1-{arm}"
        net = KAN.load(DATA / "mnist" / f"kan_{arm}.npz")
        net.save(NETS / f"{n}.npz")
        print(f"exported {n}: widths={net.widths} params={n_params(net)}")

    # ---- per-instance v2 property files
    z = np.load(DATA / "mnist" / "decoded.npz")
    index = []
    for name in BV.INSTANCES:
        net = KAN.load(NETS / f"{name}.npz")
        spec, arrays = BV.build(name, net)
        old_p = PROPS / f"{name}.json"
        old = json.loads(old_p.read_text()) if old_p.exists() else {}
        out = {k: v for k, v in old.items()
               if k in ("domain", "training", "layers", "source", "dataset",
                        "standardization")}
        out.update(spec)
        out["layers"] = layer_meta(net)
        if "domain" not in out:
            out["domain"] = [[0.0, 1.0]] * int(net.widths[0])
        if name.startswith("mnist-d1"):
            e9 = _res("e9_mnist")
            arow = [r for r in e9["rows"] if r["kind"] == "arm"
                    and r["arm"] == BV.task_arm(name)[1]][0]
            acc = float((M.predict_batched(net, z["Xte"]) == z["Yte"]).mean())
            out["training"] = {"seed": int(arow["seed"]),
                               "train": float(arow["train_acc"]),
                               "test": acc, "metric": "accuracy",
                               "plan": e9["meta"]["plan"],
                               "note": "not retrained here; loaded from the "
                                       "E9 cache"}
            out["source"] = {"family": "the [784,10] MNIST KAN of E9, the "
                             "depth-1 FCKAN member of " + ALTER,
                             "experiment": "E9", "results": "results/"
                             "e9_mnist.json", "net_cache": f"data/mnist/"
                             f"kan_{BV.task_arm(name)[1]}.npz",
                             "weights_sha256": M.weights_sha256(net),
                             "clean_acc_full_test": acc}
            out["dataset"] = {"name": "mnist", "split": "test",
                              "n_test": int(len(z["Yte"])),
                              "input_scale": "uint8 / 255.0"}
        if name == "cs5b-tab4-cubic":
            out["training"] = {"seed": int(info["seed"]),
                               "train": float(info["train"]),
                               "test": float(info["test"])}
        keep = [p for p in old.get("properties", [])
                if p.get("id") in ("attack-only-budget", "certified-radius")]
        for p in keep:
            p = dict(p)
            p["kind"] = ("attack-only" if p["id"] == "attack-only-budget"
                         else "ladder")
            out["properties"].append(p)
        out["notes"] = (
            "Release v2: every property carries its concrete query set -- the "
            "exact points, labels and radii (classification) or boxes, "
            "thresholds and output maps (regression) behind the paper's "
            "Table 2 -- and the input/output normalisation. "
            + old.get("notes", "") if old.get("notes", "").startswith(
                ("Inputs", "Fashion", "MNIST")) else
            "Release v2: every property carries its concrete query set -- the "
            "exact points, labels and radii (classification) or boxes, "
            "thresholds and output maps (regression) behind the paper's "
            "Table 2 -- and the input/output normalisation.")
        out["reference"] = {"status": "pending: written by export.py "
                            "--add-reference from results/e15_matrix.json"}
        order = ["schema", "task", "group", "arm", "type", "input_dim",
                 "output_dim", "domain", "normalisation", "notes",
                 "properties", "reference", "training", "layers", "source",
                 "dataset", "standardization"]
        out = {k: out[k] for k in order if k in out} | \
            {k: v for k, v in out.items() if k not in order}
        (PROPS / f"{name}.json").write_text(json.dumps(out, indent=1))
        if arrays is not None:
            np.savez_compressed(PROPS / f"{name}_queries.npz", **arrays)
        nq = (len(arrays["q_eps"]) if arrays is not None else
              sum(p.get("n_boxes", 0) for p in out["properties"]))
        index.append({"name": name, "widths": [int(w) for w in net.widths],
                      "params": n_params(net),
                      "group": ("literature" if BV.group_of(name) in
                                ("uci", "mnist-d1", "fashion", "mnist-d2")
                                else "case-study"),
                      "table_group": BV.group_of(name),
                      "arm": BV.task_arm(name)[1],
                      "n_queries": int(nq),
                      "weights_sha256": M.weights_sha256(net)})
    (ROOT / "benchmarks" / "index.json").write_text(json.dumps(
        {"schema": BV.SCHEMA_V2, "version": 2, "n_instances": len(index),
         "instances": index}, indent=1))
    print(f"wrote {len(index)} v2 property files + index.json")

    # ---- gate S0-a: weights sha256 against the verifying experiment's rows
    retrain = [(n, ident[n]["seed"]) for n in BV.INSTANCES
               if "sha" not in ident.get(n, {})]
    with ProcessPoolExecutor(max_workers=min(12, len(retrain))) as ex:
        rt = {n: (s, h) for n, s, h in ex.map(_retrain_sha, retrain)}
    ok_a = True
    for name in BV.INSTANCES:
        net = KAN.load(NETS / f"{name}.npz")
        sha = M.weights_sha256(net)
        idn = ident[name]
        if "sha" in idn:
            ok = sha == idn["sha"]
            how = "recorded weights_sha256"
            extra = {}
        else:
            rsha, rtest = rt[name]
            task, arm = name.rsplit("-", 1)
            ok = bool(sha == rsha and abs(rtest - idn["test"]) <= 1e-12)
            how = ("no sha recorded: retrained at the recorded seed; sha of "
                   "the retrain and its held-out score vs the recorded score")
            extra = dict(retrain_sha256=rsha, retrain_heldout=rtest,
                         recorded_heldout=idn["test"])
        ok_a &= ok
        rows.append(dict(kind="net", name=name, weights_sha256=sha,
                         recorded_sha256=idn.get("sha"), seed=idn.get("seed"),
                         source=idn["src"], method=how, passed=bool(ok),
                         **extra))
    gates["S0-a sha256"] = dict(
        passed=bool(ok_a), n=len(BV.INSTANCES),
        n_recorded=sum("sha" in ident[n] for n in BV.INSTANCES),
        n_retrain=len(retrain),
        failures=[r["name"] for r in rows if r.get("kind") == "net"
                  and not r["passed"]])
    print(f"S0-a sha256: {'PASS' if ok_a else 'FAIL'}")

    # ---- gate S0-b: schema; S0-c: classification carries concrete queries;
    # S0-d: transcription equals the owner's rows
    bad_b, bad_c, bad_d = {}, [], {}
    for name in BV.INSTANCES:
        net, spec, arrays = BV.load(name)
        pr = [k for k in REQUIRED if k not in spec]
        if spec.get("schema") != BV.SCHEMA_V2:
            pr.append("schema")
        for k in ("normalisation", "group", "arm"):
            if k not in spec:
                pr.append(f"missing {k}")
        for p in spec.get("properties", []):
            if p.get("kind") == "robust":
                for k in ("queries_file", "radii", "n_queries", "label_rule"):
                    if k not in p:
                        pr.append(f"robust property missing {k}")
            if p.get("kind") == "box":
                if len(p.get("boxes", [])) != p.get("n_boxes"):
                    pr.append(f"{p['id']} box count")
                for b in p.get("boxes", []):
                    if len(b["lo"]) != spec["input_dim"] or \
                            any(a > c for a, c in zip(b["lo"], b["hi"])):
                        pr.append(f"{p['id']} box geometry")
                        break
        if pr:
            bad_b[name] = pr
        if spec["type"] == "cls":
            q = BV.robust_queries(spec, arrays)
            if not q or not all(np.all(np.isfinite(x["x0"])) and x["eps"] > 0
                                for x in q):
                bad_c.append(name)
            ref, lab, pos_idx, src, _ = _source_rows_robust(name)
            mism = 0
            for x in q:
                if BV.group_of(name) in ("mnist-d1", "fashion", "mnist-d2"):
                    k = (x["idx"], x["eps255"])
                    mism += int(k not in lab or lab[k] != x["label"])
                else:
                    mism += int(x["qid"] not in lab or lab[x["qid"]]
                                != x["label"])
                    pi = pos_idx.get(x["pos"])
                    if pi is None or pi[0] != x["idx"] or (
                            pi[1] is not None and not np.array_equal(
                                np.asarray(pi[1], float), x["x0"])):
                        mism += 1
            if mism:
                bad_d[name] = f"{mism} queries differ from {src}"
            rows.append(dict(kind="transcription", name=name, source=src,
                             n_queries=len(q), n_mismatch=int(mism)))
        else:
            ref, geo, src, _, _ = _source_rows_box(name)
            q = BV.box_queries(spec)
            mism = sum(int(b["qid"] not in geo or not (
                np.allclose(geo[b["qid"]][0], b["lo"], atol=1e-12, rtol=0)
                and np.allclose(geo[b["qid"]][1], b["hi"], atol=1e-12,
                                rtol=0))) for b in q)
            if mism:
                bad_d[name] = f"{mism} boxes differ from {src}"
            rows.append(dict(kind="transcription", name=name, source=src,
                             n_queries=len(q), n_mismatch=int(mism)))
    gates["S0-b schema"] = dict(passed=not bad_b, failures=bad_b)
    gates["S0-c classification carries concrete queries"] = dict(
        passed=not bad_c, failures=bad_c,
        n_cls=sum(1 for n in BV.INSTANCES
                  if BV.load(n)[1]["type"] == "cls"))
    gates["S0-d transcription equals owner rows"] = dict(passed=not bad_d,
                                                        failures=bad_d)
    print(f"S0-b/c/d: {not bad_b} {not bad_c} {not bad_d}")

    # ---- gate S0-e: reference member on 3 released queries per instance
    worst, bad_e = 0.0, []
    for name in BV.INSTANCES:
        net, spec, arrays = BV.load(name)
        task, arm = BV.task_arm(name)
        if spec["type"] == "cls":
            ref, lab, _, src, mode = _source_rows_robust(name)
            q = BV.robust_queries(spec, arrays)
            if BV.group_of(name) in ("mnist-d1", "fashion", "mnist-d2"):
                key = lambda x: (x["idx"], x["eps255"])    # noqa: E731
            else:
                key = lambda x: x["qid"]                   # noqa: E731
            elig = [x for x in q if key(x) in ref]
            if BV.group_of(name) == "uci":
                pick = elig[:3]
            else:
                pick = [elig[0], elig[len(elig) // 2], elig[-1]]
            for x in pick:
                if mode == "approx":
                    got = _approx784_margin(net, x["lo"], x["hi"], x["label"])
                elif BV.group_of(name) == "uci":
                    r = verify_robustness(net, x["x0"], x["eps"],
                                          label=x["label"], mode=mode,
                                          max_stars=BV.MAX_STARS[task], seed=0)
                    got = float(r.margin)
                else:
                    inp = box_star(x["x0"] - x["eps"], x["x0"] + x["eps"])
                    stars, st = reach(net, inp, mode=mode,
                                      max_stars=BV.MAX_STARS[task],
                                      tighten=True)
                    got = float(verify_from_stars(net, stars, st, inp,
                                                  x["x0"], x["eps"],
                                                  x["label"]).margin)
                d = abs(got - float(ref[key(x)]))
                worst = max(worst, d)
                ok = d <= V2_TOL
                if not ok:
                    bad_e.append(f"{name} {x['qid']}: |{got!r} - "
                                 f"{ref[key(x)]!r}| = {d:.3e}")
                rows.append(dict(kind="reference_rerun", name=name,
                                 qid=x["qid"], mode=mode, source=src,
                                 recorded=float(ref[key(x)]), rerun=got,
                                 absdiff=d, passed=bool(ok)))
        else:
            ref, _, src, mode, rnd = _source_rows_box(name)
            q = BV.box_queries(spec)
            for b in [q[0], q[len(q) // 2], q[-1]]:
                lo, hi = _box_reference(net, spec, b, mode,
                                        BV.MAX_STARS[task])
                rl, rh = ref[b["qid"]]
                if rnd is not None:            # CS3 stores outward-rounded
                    s = 10.0 ** rnd
                    lo = np.floor(np.asarray(lo) * s) / s
                    hi = np.ceil(np.asarray(hi) * s) / s
                if b["prop"] == "R2":
                    got, rec_ = [float(np.asarray(lo)[0])], [float(rl)]
                else:
                    got = list(np.atleast_1d(lo)) + list(np.atleast_1d(hi))
                    rec_ = list(np.atleast_1d(rl)) + list(np.atleast_1d(rh))
                d = float(np.max(np.abs(np.asarray(got, float)
                                        - np.asarray(rec_, float))))
                worst = max(worst, d)
                ok = d <= V2_TOL
                if not ok:
                    bad_e.append(f"{name} {b['qid']}: max diff {d:.3e}")
                rows.append(dict(kind="reference_rerun", name=name,
                                 qid=b["qid"], mode=mode, source=src,
                                 recorded=[float(v) for v in rec_],
                                 rerun=[float(v) for v in got], absdiff=d,
                                 rounding=(None if rnd is None else
                                           f"outward to {rnd} decimals, as "
                                           "the owner serialised it"),
                                 passed=bool(ok)))
        print(f"  reference re-run {name}: worst so far {worst:.2e}",
              flush=True)
    gates["S0-e reference re-run from released files"] = dict(
        passed=not bad_e, tol=V2_TOL, worst_absdiff=worst,
        n=sum(1 for r in rows if r["kind"] == "reference_rerun"),
        failures=bad_e)
    print(f"S0-e: {'PASS' if not bad_e else 'FAIL'} worst {worst:.3e}")

    n_fail = sum(not g["passed"] for g in gates.values())
    C.write_rows(V2_ID, rows, dict(
        id=V2_ID, schema=BV.SCHEMA_V2, n_instances=len(BV.INSTANCES),
        gates=gates, wall_secs=_time.perf_counter() - t0,
        command="python benchmarks/export.py --v2"))
    _render_v2()
    return n_fail


def _render_v2():
    blob = C.read_rows(V2_ID)
    m, rows = blob["meta"], blob["rows"]
    L = ["# S0 -- benchmark release v2\n",
         f"Written {m['written']}; `{m['command']}`; wall "
         f"{m['wall_secs']:.1f} s; {m['n_instances']} instances.\n",
         "## Gates\n"]
    for k, g in m["gates"].items():
        L.append(f"- **{k}**: {'PASS' if g['passed'] else 'FAIL'} -- "
                 + ", ".join(f"{a}={b}" for a, b in g.items()
                             if a not in ("passed",)))
    L.append("\n## Network identity\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "net"],
                        [("instance", "name", None),
                         ("sha256", "weights_sha256", None),
                         ("recorded", "recorded_sha256", None),
                         ("seed", "seed", None), ("source", "source", None),
                         ("pass", "passed", None)]))
    L.append("\n## Transcription of the query sets\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "transcription"],
                        [("instance", "name", None), ("N", "n_queries", "d"),
                         ("mismatch", "n_mismatch", "d"),
                         ("source", "source", None)]))
    L.append("\n## Reference member re-run from the released files\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "reference_rerun"],
                        [("instance", "name", None), ("query", "qid", None),
                         ("mode", "mode", None), ("|diff|", "absdiff", ".2e"),
                         ("pass", "passed", None)]))
    C.write_md(V2_ID, "\n".join(L) + "\n")


def add_reference():
    """Second pass: every member's reference verdicts from E15 into v2."""
    import bench_v2 as BV
    blob = C.read_rows("e15_matrix")
    q = [r for r in blob["rows"] if r["kind"] in ("query", "box")]
    by = {}
    for r in q:
        by.setdefault(r["instance"], []).append(r)
    for name in BV.INSTANCES:
        net, spec, arrays = BV.load(name)
        rs = by.get(name, [])
        members = sorted({r["member"] for r in rs} - {"attack"})
        qids = ([x["qid"] for x in BV.robust_queries(spec, arrays)]
                if spec["type"] == "cls" else
                [b["qid"] for b in BV.box_queries(spec)])
        pos = {k: i for i, k in enumerate(qids)}
        summ = {}
        arr = {} if arrays is None else dict(arrays)
        for mb in members:
            v = np.full(len(qids), "", dtype="U9")
            bnd = np.full(len(qids), np.nan)
            for r in rs:
                if r["member"] == mb and r["qid"] in pos:
                    v[pos[r["qid"]]] = r["verdict"]
                    if r.get("bound") is not None:
                        bnd[pos[r["qid"]]] = r["bound"]
            summ[mb] = {k: int((v == k).sum())
                        for k in ("ROBUST", "PROVED", "FALSIFIED", "UNKNOWN")
                        if (v == k).any()}
            summ[mb]["n"] = int((v != "").sum())
            key = mb.replace("-", "_")
            arr[f"ref_{key}_verdict"] = v
            arr[f"ref_{key}_bound"] = bnd
        spec["reference"] = {
            "source": "results/e15_matrix.json kind=query|box",
            "written": blob["meta"]["written"],
            "members": summ,
            "arrays": "ref_<member>_verdict / ref_<member>_bound in "
                      f"{name}_queries.npz, aligned with the query order "
                      "(robustness) or the box order (box properties); "
                      "bound = certified margin (robustness) or the "
                      "certified value of the property's functional",
            "semantics": "ROBUST/PROVED: certified; FALSIFIED: a "
                         "counterexample re-executed on the network; "
                         "UNKNOWN: neither"}
        if arrays is None:
            spec["reference"]["arrays"] = spec["reference"]["arrays"].replace(
                f"{name}_queries.npz", f"{name}_queries.npz (box instances: "
                "written here too)")
        (PROPS / f"{name}.json").write_text(json.dumps(spec, indent=1))
        np.savez_compressed(PROPS / f"{name}_queries.npz", **arr)
        print(f"reference verdicts -> {name}: {', '.join(members)}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-cache", action="store_true",
                    help="literature instances only; no training")
    ap.add_argument("--cases-only", action="store_true",
                    help="retrained case studies only")
    ap.add_argument("--v2", action="store_true",
                    help="release v2 (concrete query sets) + the S0 gates")
    ap.add_argument("--add-reference", action="store_true",
                    help="v2 second pass: E15 reference verdicts")
    args = ap.parse_args()
    NETS.mkdir(parents=True, exist_ok=True)
    PROPS.mkdir(parents=True, exist_ok=True)
    if args.v2:
        return 1 if export_v2() else 0
    if args.add_reference:
        return add_reference()

    fails, entries = [], []
    if not args.from_cache:
        entries += export_cases()
    if not args.cases_only:
        print("\nliterature instances (loaded from cache, never retrained):")
        entries += export_literature(fails)
    index = write_index(entries)

    # MUST-PASS: every props file in the release parses and carries the schema.
    print("\nprops schema validation:")
    bad = {}
    for p in sorted(PROPS.glob("*.json")):
        problems = validate_props(p)
        if problems:
            bad[p.name] = problems
    if bad:
        for k, v in bad.items():
            print(f"  FAIL {k}: {'; '.join(v)}")
        fails.append(f"props schema validation FAILED for {len(bad)} file(s)")
    else:
        print(f"  PASS {len(list(PROPS.glob('*.json')))} files carry "
              f"{', '.join(REQUIRED)}")

    if fails:
        print("\nFAILURES:")
        for f in fails:
            print(f"  {f}")
    print(f"\n{len(index)} instances -> benchmarks/")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
