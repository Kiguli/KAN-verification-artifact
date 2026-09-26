"""E19 -- native alpha-CROWN and BaB (beta-CROWN-style) members for KANs, on
the E15 (Table 2) query set.

Members (new files only; nothing existing is modified):

``alpha-crown``
    :mod:`alpha_crown_member` -- per-edge lower/upper lines with separate
    slopes, sign-dependent backward substitution, slopes optimised per
    objective by Adam on the sampled bound, every reported offset recomputed
    by :func:`kanverify.relax.certified_range` at the final slopes, best of the
    chord initialisation (= E13's CROWN-style member, elided) and the
    optimised bound kept per objective.
``bab-beta-crown``
    :mod:`beta_crown_member` -- branch and bound on input and hidden node
    ranges (split at a knot of the edges reading the node, midpoint
    fallback), each subdomain bounded by the member above with beta
    multipliers for the hidden split constraints; 60 s per query.

Stages: ``alpha`` (every E15 query, both arms, 784-input rows included) and
``bab`` (the <= 30-input rows and the case-study boxes).  Rows are appended
to ``results/e19_native_crown_<stage>.jsonl`` as tasks finish (so a stopped
run keeps its partial results); ``render`` aggregates them into
``results/e19_native_crown.{json,md}`` with the soundness gates.

Usage::

    python experiments/e19_native_crown.py alpha [--workers 18] [--quick]
    python experiments/e19_native_crown.py bab   [--workers 18] [--quick]
    python experiments/e19_native_crown.py render
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402

ID = "e19_native_crown"
RES = C.RESULTS
TOL = 1e-9
N_SAMP_BOX = 20000
SAMP_SEED = 7
ATTACK_SEED_784 = 707
ALPHA_ITERS = 100
BAB_TIME = 60.0

SMALL = [n for n in BV.INSTANCES
         if BV.group_of(n) not in ("mnist-d1", "fashion", "mnist-d2")]
BIG = [n for n in BV.INSTANCES if n not in SMALL]

_CACHE = {}


def _f(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


def _load(name):
    if name not in _CACHE:
        _CACHE[name] = BV.load(name)
    return _CACHE[name]


def _init_worker():
    import torch
    torch.set_num_threads(1)


def _misclassified(net, x, label):
    return int(net.predict(np.asarray(x, float)[None, :])[0]) != int(label)


def _robust_verdict(net, bound, own_x, lo, hi, label, am, ax, own_src):
    """E13/E15's rule: ROBUST iff bound > 0; else the member's own candidate,
    then the shared attack point -- only a re-executed misclassification is
    FALSIFIED."""
    if bound is not None and bound > 0:
        return "ROBUST", None, None
    if own_x is not None:
        x = np.clip(np.asarray(own_x, float), lo, hi)
        if _misclassified(net, x, label):
            return "FALSIFIED", own_src, True
    if am is not None and am < 0 and ax is not None:
        x = np.clip(np.asarray(ax, float), lo, hi)
        if _misclassified(net, x, label):
            return "FALSIFIED", "attack", True
    return "UNKNOWN", None, None


def _attack(net, name, q):
    """The E15 attack of this query (same function, same seed)."""
    if net.widths[0] >= 784:
        import mnist as MN
        return MN.attack_margin_hd(net, q["x0"], q["eps"], q["label"],
                                   seed=ATTACK_SEED_784 + q["idx"])
    return C.attack_margin(net, q["x0"], q["eps"], q["label"])


# ============================================================ box helpers

def _functional(spec, b):
    import e15_matrix as E15
    return E15._functional(spec, b)


def _box_verdict(rule, thr, target, cert, samp):
    import e15_matrix as E15
    return E15._box_verdict(rule, thr, target, cert, samp)


def _box_bound(rule, thr, target, cert):
    import e15_matrix as E15
    return E15._box_bound(rule, thr, target, cert)


def _box_samples(net, lo, hi, funs):
    import e13_crown as E13
    U = E13.sample_box(net, lo, hi, N_SAMP_BOX, SAMP_SEED)
    Z = net.forward(U)
    samp = {}
    for fn in funs:
        v = U @ fn[1] + Z @ fn[2] + fn[3]
        samp[fn[0]] = (float(v.min()), float(v.max()))
    return samp


def box_objectives(funs):
    """min and max of every functional as lower-bound objectives."""
    Cs, As, ds = [], [], []
    for _, au, az, cc in funs:
        Cs += [az, -az]
        As += [au, -au]
        ds += [cc, -cc]
    return np.array(Cs, float), np.array(As, float), np.array(ds, float)


def _box_row(base, member, b, cert, samp, s_verdict, secs, extra=None):
    v, _ = _box_verdict(b["rule"], b["threshold"], b["target"], cert, samp)
    src, ok = None, None
    if v is None:
        if s_verdict:
            v, src, ok = "FALSIFIED", "sample", True
        else:
            v = "UNKNOWN"
    cs = all(cert[k][0] <= samp[k][0] + TOL and cert[k][1] >= samp[k][1] - TOL
             for k in cert)
    wr = float(np.mean([(cert[k][1] - cert[k][0])
                        / max(samp[k][1] - samp[k][0], 1e-12) for k in cert]))
    r = dict(base, member=member, verdict=v,
             bound=_f(_box_bound(b["rule"], b["threshold"], b["target"], cert)),
             cert={k: [float(a), float(c)] for k, (a, c) in cert.items()},
             samp={k: [float(a), float(c)] for k, (a, c) in samp.items()},
             width_ratio=wr, box_sound=bool(cs), witness_source=src,
             cex_confirmed=ok, secs=_f(secs))
    if extra:
        r.update(extra)
    return r


# ============================================================ alpha stage

def alpha_robust(name, qis, iters=ALPHA_ITERS):
    import alpha_crown_member as AC
    net, spec, arrays = _load(name)
    arm = BV.task_arm(name)[1]
    allq = BV.robust_queries(spec, arrays)
    out = []
    for qi in qis:
        q = allq[qi]
        lo, hi, label = q["lo"], q["hi"], q["label"]
        am, ax = _attack(net, name, q)
        t0 = time.perf_counter()
        r = AC.alpha_margin(net, lo, hi, label, iters=iters)
        secs = time.perf_counter() - t0
        v, src, ok = _robust_verdict(net, r["bound"], r["x"], lo, hi, label,
                                     am, ax, "alpha-argmin")
        out.append(dict(
            kind="query", instance=name, group=BV.group_of(name), arm=arm,
            qid=q["qid"], pos=q["pos"], idx=q["idx"], eps=float(q["eps"]),
            label=int(label), member="alpha-crown", bound=_f(r["bound"]),
            bound_init=_f(r["bound_init"]), bound_opt=_f(r["bound_opt"]),
            bound_sampled=_f(r["bound_sampled"]),
            n_obj_opt_worse=int(r["n_opt_worse"]), verdict=v,
            witness_source=src, cex_confirmed=ok, secs=_f(secs),
            attack_margin=_f(am),
            attack_witness=bool(am < 0 and _misclassified(
                net, np.clip(ax, lo, hi), label)),
            iters=int(iters)))
    return out


def alpha_boxes(name, bis, iters=ALPHA_ITERS):
    import alpha_crown_member as AC
    net, spec, arrays = _load(name)
    arm = BV.task_arm(name)[1]
    boxes = BV.box_queries(spec)
    out = []
    for bi in bis:
        b = boxes[bi]
        lo, hi = b["lo"], b["hi"]
        funs = _functional(spec, b)
        samp = _box_samples(net, lo, hi, funs)
        s_verdict = _box_verdict(b["rule"], b["threshold"], b["target"],
                                 samp, samp)[1]
        base = dict(kind="box", instance=name, group=BV.group_of(name),
                    arm=arm, qid=b["qid"], prop=b["prop"], rule=b["rule"])
        t0 = time.perf_counter()
        Cm, Am, dm = box_objectives(funs)
        r = AC.alpha_objectives(net, lo, hi, Cm, Am, dm, iters=iters)
        secs = time.perf_counter() - t0
        cert = {fn[0]: (float(r["lb"][2 * i]), float(-r["lb"][2 * i + 1]))
                for i, fn in enumerate(funs)}
        cert0 = {fn[0]: (float(r["lb_init"][2 * i]),
                         float(-r["lb_init"][2 * i + 1]))
                 for i, fn in enumerate(funs)}
        out.append(_box_row(base, "alpha-crown", b, cert, samp, s_verdict, secs,
                            extra=dict(
                                cert_init={k: list(v) for k, v in cert0.items()},
                                bound_init=_f(_box_bound(
                                    b["rule"], b["threshold"], b["target"],
                                    cert0)),
                                n_obj_opt_worse=int(np.sum(
                                    r["lb_opt"] < r["lb_init"])),
                                iters=int(iters))))
    return out


# ============================================================== bab stage

def bab_robust(name, qis, time_limit=BAB_TIME):
    import beta_crown_member as BC
    net, spec, arrays = _load(name)
    arm = BV.task_arm(name)[1]
    allq = BV.robust_queries(spec, arrays)
    out = []
    for qi in qis:
        q = allq[qi]
        lo, hi, label = q["lo"], q["hi"], q["label"]
        am, ax = _attack(net, name, q)
        t0 = time.perf_counter()
        r = BC.bab_margin(net, lo, hi, label, time_limit=time_limit,
                          attack_x=ax)
        secs = time.perf_counter() - t0
        cex = r.get("cex")
        ok = None
        if r["verdict"] == "FALSIFIED":
            ok = bool(cex is not None and np.all(cex >= lo - 1e-12)
                      and np.all(cex <= hi + 1e-12)
                      and _misclassified(net, cex, label))
            if not ok:                         # never report an unconfirmed F
                r["verdict"] = "UNKNOWN"
        out.append(dict(
            kind="query", instance=name, group=BV.group_of(name), arm=arm,
            qid=q["qid"], pos=q["pos"], idx=q["idx"], eps=float(q["eps"]),
            label=int(label), member="bab-beta-crown", bound=_f(r["bound"]),
            bound_root=_f(r["bound_root"]), verdict=r["verdict"],
            witness_source=r.get("witness_source"), cex_confirmed=ok,
            cex=(None if cex is None else [float(v) for v in cex]),
            secs=_f(secs), timed_out=bool(r["timed_out"]),
            n_domains=int(r["n_domains"]), n_splits_input=int(r["n_in_splits"]),
            n_splits_hidden=int(r["n_h_splits"]), max_depth=int(r["max_depth"]),
            attack_margin=_f(am), time_limit=float(time_limit)))
    return out


def bab_boxes(name, bis, time_limit=BAB_TIME):
    import beta_crown_member as BC
    net, spec, arrays = _load(name)
    arm = BV.task_arm(name)[1]
    boxes = BV.box_queries(spec)
    out = []
    for bi in bis:
        b = boxes[bi]
        lo, hi = b["lo"], b["hi"]
        funs = _functional(spec, b)
        samp = _box_samples(net, lo, hi, funs)
        s_verdict = _box_verdict(b["rule"], b["threshold"], b["target"],
                                 samp, samp)[1]
        base = dict(kind="box", instance=name, group=BV.group_of(name),
                    arm=arm, qid=b["qid"], prop=b["prop"], rule=b["rule"])
        t0 = time.perf_counter()
        r = BC.bab_box(net, lo, hi, funs, b, samp, time_limit=time_limit)
        secs = time.perf_counter() - t0
        bab_cex = bool(r["verdict"] == "FALSIFIED" and r.get("cex") is not None)
        row = _box_row(base, "bab-beta-crown", b, r["cert"], samp,
                       s_verdict or bab_cex, secs, extra=dict(
                           timed_out=bool(r["timed_out"]),
                           n_domains=int(r["n_domains"]),
                           bab_verdict=r["verdict"],
                           time_limit=float(time_limit),
                           cex=r.get("cex")))
        if row["verdict"] == "FALSIFIED" and not s_verdict:
            row["witness_source"] = "bab-reexecuted"
        out.append(row)
    return out


# ================================================================ driver

def _dispatch(task):
    t0 = time.perf_counter()
    fn = {"alpha-robust": alpha_robust, "alpha-boxes": alpha_boxes,
          "bab-robust": bab_robust, "bab-boxes": bab_boxes}[task["fn"]]
    rows = fn(task["name"], task["q"])
    return task, rows, time.perf_counter() - t0


def _chunks(seq, k):
    return [seq[i:i + k] for i in range(0, len(seq), k)]


def tasks_for(stage, names, quick=False):
    out = []
    for name in names:
        net, spec, arrays = _load(name)
        big = net.widths[0] >= 784
        if spec["type"] == "cls":
            n = len(arrays["q_eps"])
            idx = list(range(n))
            if quick:
                idx = idx[::max(1, n // 4)][:4]
            k = 2 if big else (4 if stage == "bab" else 20)
            for ch in _chunks(idx, k):
                out.append(dict(fn=f"{stage}-robust", name=name, q=ch,
                                big=big))
        else:
            n = len(BV.box_queries(spec))
            idx = list(range(n))
            if quick:
                idx = idx[::max(1, n // 3)][:3]
            k = 2 if stage == "bab" else 8
            for ch in _chunks(idx, k):
                out.append(dict(fn=f"{stage}-boxes", name=name, q=ch, big=big))
    # big tasks first (they are the long ones), then the rest
    out.sort(key=lambda t: (not t["big"],))
    return out


def run(stage, names, workers, quick=False):
    path = RES / f"{ID}_{stage}{'_quick' if quick else ''}.jsonl"
    done_keys = set()
    if path.exists() and not quick:
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["instance"], r["qid"]))
    tasks = tasks_for(stage, names, quick)
    todo = []
    for t in tasks:
        net, spec, arrays = _load(t["name"])
        if spec["type"] == "cls":
            allq = BV.robust_queries(spec, arrays)
            qids = [allq[i]["qid"] for i in t["q"]]
        else:
            bx = BV.box_queries(spec)
            qids = [bx[i]["qid"] for i in t["q"]]
        if all((t["name"], qq) in done_keys for qq in qids):
            continue
        todo.append(t)
    print(f"[e19] {stage}: {len(todo)}/{len(tasks)} tasks to run, "
          f"{workers} workers -> {path.name}", flush=True)
    t0 = time.perf_counter()
    core = 0.0
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_init_worker) as ex, \
            open(path, "a") as fh:
        futs = [ex.submit(_dispatch, t) for t in todo]
        for i, f in enumerate(as_completed(futs)):
            task, rows, secs = f.result()
            core += secs
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if (i + 1) % max(1, len(todo) // 40) == 0 or i + 1 == len(todo):
                print(f"[e19] {stage}: {i + 1}/{len(todo)} tasks "
                      f"({time.perf_counter() - t0:7.1f} s wall, "
                      f"{core:8.1f} core-s) last={task['name']}", flush=True)
    wall = time.perf_counter() - t0
    with open(RES / f"{ID}_{stage}{'_quick' if quick else ''}_runs.jsonl",
              "a") as fh:
        fh.write(json.dumps(dict(stage=stage, n_tasks=len(todo),
                                 workers=workers, wall_secs=wall,
                                 core_secs=core, quick=quick,
                                 finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                                 instances=names)) + "\n")
    return wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["alpha", "bab", "render"])
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--instances", default=None)
    ap.add_argument("--small-only", action="store_true")
    ap.add_argument("--big-only", action="store_true")
    a = ap.parse_args()
    if a.stage == "render":
        import e19_render as R
        R.render()
        return
    names = list(BV.INSTANCES)
    if a.instances:
        names = a.instances.split(",")
    if a.small_only:
        names = [n for n in names if n in SMALL]
    if a.big_only:
        names = [n for n in names if n in BIG]
    run(a.stage, names, a.workers, a.quick)


if __name__ == "__main__":
    main()
