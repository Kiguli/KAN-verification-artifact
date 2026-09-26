"""LP-status re-check of the recorded experiments (fail-closed LP fix).

Background.  Before the fail-closed LP fix, ``kanverify.Star`` read *every* non-success
status of scipy's HiGHS ``linprog`` as "the star is empty" (``is_empty``,
``bounds``) or as a ``+inf`` minimum (``minimise``).  Only status 2
(infeasible) justifies that; status 1 (iteration/time limit), 3 (unbounded)
and 4 (numerical trouble, "unbounded or infeasible") do not, and reading them
as "empty" drops reachable points -- a margin LP that failed on every star
would have produced ``ROBUST``.  The fix (``kanverify/lpstatus.py``) raises
``LPFailure`` on those statuses, turns it into ``UNKNOWN`` in
``kanverify.verify``, gates every MILP dual bound on the solve's status, and
counts every solve by status.

This script answers the question that matters for the paper: **did any LP
in the recorded experiments ever end in a status other than optimal or
infeasible?**  It re-runs, with the fixed code and the status counter,

* E1 -- all 660 released annulus queries x {pwl: exact, approx; cubic:
  hybrid, approx} (2,640 queries), from ``benchmarks/nets`` + the released
  query sidecars, through ``e1_exactness.query_row``;
* E3, E4, E5 (CS1, CS2, CS3, CS4, CS4b, CS5) and E11c (incl. its
  certification tree) -- each experiment's own ``main()`` in its own process,
  with ``common.RESULTS`` / ``common.FIGURES`` redirected to a scratch
  directory (nothing under ``results/`` is written by these runs);
* E15 / E18 KAN-native **star** members on a deterministic subset: every
  <= 30-input instance on E18's own query subset (40 evenly spaced released
  queries, or all when fewer), through ``e18_relu_compare.kan_robust`` /
  ``kan_box`` restricted to the star members (so E18's LP counters run too);
  the four 784-input instances on 4 queries each (every 5th query of E18's
  16-query subset: the released query indices 0, 66, 133, 199), approx star
  via ``bench_v2.approx784_margin``; on ``mnist-d1-pwl`` also the exact star
  under E18's 60 s limit on those 4 plus the two E18 queries on which it
  finished (``p13``/``p27`` at eps = 1/255).

and compares every row with the stored JSON: verdict-like fields exactly,
numbers to ``|a - b| <= 1e-9 max(1, |a|, |b|)``, timing fields skipped (incl.
the LP count of a run stopped by a wall-clock limit).  It
also reports, from the stored results only, the smallest certified ROBUST
margin per star mode and per MILP member.

Writes ``results/lpcheck.json`` and ``results/lpcheck.md`` only; child runs
write to ``--scratch`` (default: a fresh temp directory).  A sha256 snapshot
of ``results/`` and ``benchmarks/`` before and after is part of the report.

Usage: ``python experiments/lpcheck.py [--workers 20] [--scratch DIR]
[--only e1,mains,matrix] [--render-only]``
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import common as C                                               # noqa: E402
import kanverify.lpstatus as LPS                                   # noqa: E402

ID = "lpcheck"
ROOT = C.ROOT
RES = ROOT / "results"
TOL = 1e-9
HIGHS_PRIMAL_FEAS_TOL = 1e-7        # HiGHS default primal_feasibility_tolerance
WORKERS = 20

# experiment -> stored result files its main() reads (copied into scratch)
MAINS = [("e5_cs5_tabular", []), ("e5_cs3_lv", []), ("e3_structure", []),
         ("e5_cs2_toy", []), ("e5_cs1_pendulum", []), ("e5_cs4_feynman", []),
         ("e11c_lie_deep", ["e11_lie.json"]), ("e4_zero_tail", []),
         ("e5_cs4b_rbf", ["e5_cs4_feynman.json"])]

E1_CONFIGS = [("pwl", "exact"), ("pwl", "approx"), ("cubic", "hybrid"),
              ("cubic", "approx")]
BIG_PICK = (0, 5, 10, 15)           # positions in E18's 16-query subset
BIG_EXACT_EXTRA = ("p13@0.00392156862745098", "p27@0.00392156862745098")

# keys whose values depend on wall-clock time, process identity or the run
# order, never on an LP: skipped by the comparison
_SKIP_SUB = ("secs", "time", "wall", "written", "elapsed", "speed")
_SKIP_KEYS = {"pid", "order", "numpy", "over_budget", "timings", "side",
              "vs_ref", "ref_ratio", "slowdown"}


def _skip(key):
    k = str(key).lower()
    return k in _SKIP_KEYS or any(s in k for s in _SKIP_SUB)


def _is_verdict_key(key):
    k = str(key).lower()
    return "verdict" in k or "status" in k or k in ("proved", "sound")


# ================================================================ compare

def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare(a, b, path="", out=None, stats=None):
    """Recursive comparison of a stored value ``a`` with a fresh value ``b``.

    Appends ``(path, stored, fresh, kind)`` for every difference: ``kind`` is
    ``verdict`` (a string/bool field), ``numeric`` (beyond tolerance) or
    ``shape``.  ``stats`` accumulates the number of compared leaves and the
    largest scaled numeric difference.
    """
    out = [] if out is None else out
    stats = {"n": 0, "max_rel": 0.0} if stats is None else stats
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if _skip(k):
                continue
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<absent>"),
                            b.get(k, "<absent>"), "shape"))
                continue
            compare(a[k], b[k], f"{path}.{k}", out, stats)
        return out, stats
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append((path, f"len {len(a)}", f"len {len(b)}", "shape"))
            return out, stats
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", out, stats)
        return out, stats
    stats["n"] += 1
    if _num(a) and _num(b):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return out, stats
        if math.isinf(fa) or math.isinf(fb):
            if fa != fb:
                out.append((path, a, b, "numeric"))
            return out, stats
        d = abs(fa - fb) / max(1.0, abs(fa), abs(fb))
        stats["max_rel"] = max(stats["max_rel"], d)
        if d > TOL:
            out.append((path, a, b, "numeric"))
        return out, stats
    if a != b:
        leaf = path.rsplit(".", 1)[-1]
        kind = ("verdict" if (_is_verdict_key(leaf) or isinstance(a, (str, bool))
                              or isinstance(b, (str, bool))) else "numeric")
        out.append((path, a, b, kind))
    return out, stats


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def _roundtrip(o):
    """What the experiment's JSON writer would have stored for ``o``."""
    return json.loads(json.dumps(_jsonable(o)))


# ================================================================= workers

def _stats_snapshot():
    return dict(counts=LPS.lp_status_counts(), n_bad=LPS.n_nonoptimal(),
                failures=LPS.lp_failures())


def _merge_counts(tot, counts):
    for kind, d in counts.items():
        for st, n in d.items():
            key = str(st)
            tot.setdefault(kind, {})
            tot[kind][key] = tot[kind].get(key, 0) + int(n)
    return tot


_NET = {}


def _bench(name):
    if name not in _NET:
        import bench_v2 as BV
        _NET[name] = BV.load(name)
    return _NET[name]


def _run_one(fn, qid):
    """Run one query with a fresh counter; LPFailure is caught and located."""
    LPS.reset_lp_status_counts()
    t0 = time.perf_counter()
    err = None
    rows = []
    try:
        rows = fn()
    except Exception as exc:                                  # noqa: BLE001
        err = dict(type=type(exc).__name__, msg=str(exc)[:500],
                   lp_failure=isinstance(exc, LPS.LPFailure),
                   tb=traceback.format_exc()[-2000:])
    snap = _stats_snapshot()
    return dict(qid=qid, rows=_roundtrip(rows), counts=snap["counts"],
                n_bad=snap["n_bad"], failures=snap["failures"], error=err,
                secs=time.perf_counter() - t0)


def task_e1(task):
    import e1_exactness as E1
    arm, mode = task["arm"], task["mode"]
    net = _bench(f"e1-annulus-{arm}")[0]
    out = []
    for q in task["q"]:
        x0 = np.asarray(q["x0"], float)
        out.append(_run_one(
            lambda: [E1.query_row(net, arm, mode, q["eps"], q["pos"],
                                  q["idx"], x0)],
            f"{arm}/{mode}/{q['qid']}"))
    return dict(task=dict(kind="e1", arm=arm, mode=mode), results=out)


_ORIG_MEMBERS = []


def _star_only():
    import e18_relu_compare as E18
    if not _ORIG_MEMBERS:
        _ORIG_MEMBERS.append(E18.kan_members)
        orig = E18.kan_members
        E18.kan_members = lambda name, kind: [
            m for m in orig(name, kind) if m.startswith("star-")]
    return E18


def task_small(task):
    E18 = _star_only()
    name, kind = task["name"], task["qkind"]
    out = []
    for qi in task["q"]:
        if kind == "robust":
            fn = (lambda qi=qi: E18.kan_robust(name, qi)[0])
        else:
            fn = (lambda qi=qi: E18.kan_box(name, qi))
        out.append(_run_one(fn, f"{name}/{kind}/{qi}"))
    return dict(task=dict(kind="small", name=name, qkind=kind), results=out)


def _big_rows(name, qi, exact):
    """E18.kan_784's star part (E15.run_784's attack, E15's verdict rule),
    without the bound family and without the ReLU conversion."""
    import bench_v2 as BV
    import e15_matrix as E15
    import mnist as MN
    from kanverify import box_star, reach, verify_from_stars
    E18 = _star_only()
    E18._install_taps()
    E18._reset_taps()
    net, spec, arrays, _ = E15._load(name)
    q = BV.robust_queries(spec, arrays)[qi]
    x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
    am, ax = MN.attack_margin_hd(net, x0, eps, label,
                                 seed=E15.ATTACK_SEED_784 + q["idx"])
    aw = bool(am < 0 and E15._misclassified(net, np.clip(ax, lo, hi), label))
    base = dict(kind="query", instance=name, group=BV.group_of(name),
                arm=BV.task_arm(name)[1], qid=q["qid"], pos=q["pos"],
                idx=q["idx"], eps=float(eps), eps255=q["eps255"],
                label=int(label), attack_margin=float(am), attack_witness=aw)
    rows = []
    t0 = time.perf_counter()
    m = BV.approx784_margin(net, lo, hi, label)
    v, src, ok = E15._robust_verdict(net, m, None, lo, hi, label, am, ax, None)
    rows.append(dict(base, member="star-approx", bound=float(m), verdict=v,
                     witness_source=src, cex_confirmed=ok,
                     secs=time.perf_counter() - t0))
    if exact:
        fr = E18.frontier_log10(net.layers[0], lo, hi)
        t0 = time.perf_counter()
        E18._Tap.lp = 0
        E18._Tap.deadline = t0 + E18.T_LIM
        try:
            inp = box_star(lo, hi)
            stars, st = reach(net, inp, mode="exact",
                              max_stars=E18.MAX_STARS_784, tighten=True)
            r = verify_from_stars(net, stars, st, inp, x0, eps, label)
            cex_ok = (None if r.counterexample is None else bool(
                E15._misclassified(net, r.counterexample, label)))
            rows.append(dict(base, member="star-exact", bound=r.margin,
                             verdict=r.status, secs=time.perf_counter() - t0,
                             stars_out=int(st.stars_out), lps=int(E18._Tap.lp),
                             cex_confirmed=cex_ok,
                             witness_source=("star" if cex_ok else None),
                             frontier_log10_layer1=fr, note=r.note))
        except (RuntimeError, E18.Timeout) as exc:
            if isinstance(exc, LPS.LPFailure):
                raise
            rows.append(dict(base, member="star-exact", bound=None,
                             verdict="TIMEOUT", timeout=True,
                             capped=(str(exc)[:200] if isinstance(
                                 exc, RuntimeError) else "time limit"),
                             secs=time.perf_counter() - t0,
                             lps=int(E18._Tap.lp), frontier_log10_layer1=fr))
        finally:
            E18._Tap.deadline = None
    return rows


def task_big(task):
    name, qi, exact = task["name"], task["qi"], task["exact"]
    res = _run_one(lambda: _big_rows(name, qi, exact),
                   f"{name}/784/{qi}{'/exact' if exact else ''}")
    return dict(task=dict(kind="big", name=name, qi=qi, exact=exact),
                results=[res])


def dispatch(task):
    return {"e1": task_e1, "small": task_small, "big": task_big}[
        task["kind"]](task)


# ============================================================ task lists

def e1_tasks():
    import bench_v2 as BV
    out = []
    for arm, mode in E1_CONFIGS:
        net, spec, arrays = BV.load(f"e1-annulus-{arm}")
        qs = BV.robust_queries(spec, arrays)
        slim = [dict(qid=q["qid"], eps=q["eps"], pos=q["pos"], idx=q["idx"],
                     x0=np.asarray(q["x0"], float).tolist()) for q in qs]
        for i in range(0, len(slim), 30):
            out.append(dict(kind="e1", arm=arm, mode=mode, q=slim[i:i + 30]))
    return out


def matrix_tasks():
    import bench_v2 as BV
    import e15_matrix as E15
    import e18_relu_compare as E18
    small, big = [], []
    for name in E15.SMALL:
        _, spec, _ = BV.load(name)
        kind = "robust" if spec["type"] == "cls" else "box"
        idx, _ = E18.query_subset(name)
        for i in range(0, len(idx), 8):
            small.append(dict(kind="small", name=name, qkind=kind,
                              q=idx[i:i + 8]))
    for name in E15.BIG:
        net, spec, arrays = BV.load(name)
        qs = BV.robust_queries(spec, arrays)
        sub, _ = E18.query_subset(name)
        pick = [sub[i] for i in BIG_PICK]
        pwl = BV.is_pwl_name(name)
        for qi in pick:
            big.append(dict(kind="big", name=name, qi=qi, exact=pwl))
        if pwl:
            for qi, q in enumerate(qs):
                if q["qid"] in BIG_EXACT_EXTRA and qi not in pick:
                    big.append(dict(kind="big", name=name, qi=qi, exact=True))
    return big, small


# ======================================================== main children

def child_main(name, scratch):
    """Run one experiment's ``main()`` with its outputs redirected."""
    out = Path(scratch) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    C.RESULTS = out
    C.FIGURES = out / "figures"
    for f in dict(MAINS)[name]:
        shutil.copy2(RES / f, out / f)
    LPS.reset_lp_status_counts()
    sys.argv = [f"{name}.py"]
    t0 = time.perf_counter()
    err, rc = None, None
    try:
        mod = importlib.import_module(name)
        rc = mod.main()
    except SystemExit as exc:
        rc = exc.code
    except Exception as exc:                                  # noqa: BLE001
        err = dict(type=type(exc).__name__, msg=str(exc)[:500],
                   lp_failure=isinstance(exc, LPS.LPFailure),
                   tb=traceback.format_exc()[-3000:])
    snap = _stats_snapshot()
    (out / "lpstats.json").write_text(json.dumps(dict(
        name=name, rc=None if rc is None else str(rc), error=err,
        secs=time.perf_counter() - t0, **snap), indent=1, default=str))


def launch_children(scratch, names):
    procs = {}
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = "1"
    for name in names:
        log = open(Path(scratch) / f"{name}.log", "w")
        procs[name] = (subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--child", name,
             "--scratch", str(scratch)], stdout=log, stderr=subprocess.STDOUT,
            cwd=str(ROOT), env=env), log)
    return procs


def compare_main(name, scratch):
    out = Path(scratch) / name
    st = json.loads((out / "lpstats.json").read_text())
    fresh_p = out / f"{name}.json"
    res = dict(run=name, counts=st["counts"], n_bad=st["n_bad"],
               failures=st["failures"], error=st["error"],
               child_secs=st["secs"])
    if not fresh_p.exists():
        res.update(compared=False, reason="no fresh JSON written")
        return res
    old = json.loads((RES / f"{name}.json").read_text())
    new = json.loads(fresh_p.read_text())
    diffs, stats = compare(old["rows"], new["rows"], "rows")
    mdiffs, mstats = compare(old.get("meta", {}), new.get("meta", {}), "meta")
    res.update(compared=True, n_rows=len(old["rows"]),
               n_rows_fresh=len(new["rows"]), n_leaves=stats["n"],
               max_rel=stats["max_rel"], diffs=diffs[:200],
               n_diffs=len(diffs), meta_diffs=mdiffs[:100],
               n_meta_diffs=len(mdiffs), meta_max_rel=mstats["max_rel"])
    return res


# ========================================================= comparisons

def compare_e1(results):
    old = C.read_rows("e1_exactness")["rows"]
    key = {(r["arm"], r["mode"], float(r["eps"]), int(r["pos"])): r
           for r in old if r["kind"] == "query"}
    diffs, n_leaves, max_rel, n_rows = [], 0, 0.0, 0
    for res in results:
        for row in res["rows"]:
            k = (row["arm"], row["mode"], float(row["eps"]), int(row["pos"]))
            if k not in key:
                diffs.append((str(k), "<absent>", "row", "shape"))
                continue
            d, s = compare(key[k], row, str(k))
            diffs += d
            n_leaves += s["n"]
            max_rel = max(max_rel, s["max_rel"])
            n_rows += 1
    return dict(n_rows=n_rows, n_stored=len(key), n_leaves=n_leaves,
                max_rel=max_rel, diffs=diffs[:200], n_diffs=len(diffs))


def compare_matrix(results):
    e15 = C.read_rows("e15_matrix")["rows"]
    e18 = C.read_rows("e18_relu_compare")["rows"]
    k15 = {(r["kind"], r["instance"], r["qid"], r["member"]): r for r in e15
           if r.get("kind") in ("query", "box") and "member" in r}
    k18 = {(r["kind"], r["instance"], r["qid"], r["member"]): r for r in e18
           if r.get("side") == "kan" and r.get("kind") in ("query", "box")
           and "member" in r}
    out = {}
    for tag, ref in (("e15", k15), ("e18", k18)):
        diffs, n_leaves, max_rel, n_rows, missing = [], 0, 0.0, 0, 0
        timing = []
        for res in results:
            for row in res["rows"]:
                if not str(row.get("member", "")).startswith("star-"):
                    continue
                k = (row["kind"], row["instance"], row["qid"], row["member"])
                old = ref.get(k)
                if old is None:
                    missing += 1
                    continue
                if tag == "e15" and row["instance"] in _BIG_NAMES:
                    # E15 records the 784 approx star from its owner
                    # (E9/E12a/E12b; every 10th query re-run): compare the
                    # verdict and the bound only
                    a = {kk: old.get(kk) for kk in ("verdict", "bound")}
                    b = {kk: row.get(kk) for kk in ("verdict", "bound")}
                else:
                    shared = (set(old) & set(row)) - {"note"}
                    if old.get("verdict") == "TIMEOUT" or old.get("timeout"):
                        # a wall-clock-limited run: how many LPs finished
                        # before the limit is a timing field, not a bound
                        shared.discard("lps")
                        if old.get("lps") != row.get("lps"):
                            timing.append((f"{k}.lps", old.get("lps"),
                                           row.get("lps"), "timing"))
                    a = {kk: old[kk] for kk in shared}
                    b = {kk: row[kk] for kk in shared}
                d, s = compare(a, b, str(k))
                diffs += d
                n_leaves += s["n"]
                max_rel = max(max_rel, s["max_rel"])
                n_rows += 1
        out[tag] = dict(n_rows=n_rows, n_missing=missing, n_leaves=n_leaves,
                        max_rel=max_rel, diffs=diffs[:200],
                        n_diffs=len(diffs), timing_diffs=timing)
    return out


_BIG_NAMES = ("mnist-d1-cubic", "mnist-d1-pwl", "fashion-fckan-cubic",
              "mnist-depth2-cubic")


# ============================================ minimum certified margins

_MILP = ("exact-milp", "pwa-milp", "relu-milp")


def _mode_of(member):
    m = str(member)
    for mode in ("exact", "hybrid", "approx"):
        if m.startswith(f"star-{mode}"):
            return f"star-{mode}" + ("-nt" if m.endswith("-nt") else "")
    for p in _MILP:
        if m.startswith(p):
            return p
    if m.startswith("relu-star"):
        return "relu-star"
    return None


# script-level modes of the rows that carry neither `member` nor `mode`
_FILE_MODE = {"e9_mnist": "approx", "e12a_fashion": "approx",
              "e12b_depth2": "approx", "e12d_gallery": "exact",
              "e17_splitcap": "hybrid"}


def min_margins():
    """Smallest certified ROBUST margin in the stored results, per mode.

    Excluded on purpose: E4's ROBUST rows (the deliberately unsound
    "extrapolating" propagator E4 exists to refute) and bound-only members
    (IBP, CROWN), which are not LP-based.  E11-slope's rows come from a
    slope-oracle variant of the relaxation and are listed separately.
    """
    best, count = {}, {}

    def put(group, val, src, row):
        if val is None or not _num(val) or not math.isfinite(float(val)):
            return
        count[group] = count.get(group, 0) + 1
        cur = best.get(group)
        if cur is None or float(val) < cur["min"]:
            best[group] = dict(min=float(val), source=src,
                               where={k: row.get(k) for k in (
                                   "kind", "instance", "net", "dataset",
                                   "bench", "arm", "mode", "member", "method",
                                   "qid", "eps", "pos", "point", "idx")
                                   if row.get(k) is not None},
                               by_source=(cur or {}).get("by_source", {}))
        best[group]["n"] = count[group]
        bs = best[group]["by_source"].setdefault(src, [0, float(val)])
        bs[0] += 1
        bs[1] = min(bs[1], float(val))

    for f in sorted(RES.glob("*.json")):
        if f.stem in (ID, "SUMMARY", "tab_section6", "sweep_rows",
                      "s0_bench_v2"):
            continue
        try:
            rows = json.loads(f.read_text()).get("rows") or []
        except Exception:                                     # noqa: BLE001
            continue
        for r in rows:
            if not isinstance(r, dict):
                continue
            mem = r.get("member") or r.get("method")
            # member/method rows: E10, E13, E15, E17, E18
            if mem is not None and r.get("verdict") == "ROBUST":
                g = _mode_of(mem)
                if g is not None:
                    put(g, r.get("bound", r.get("margin")), f.stem, r)
            # mode rows: E1, E5-CS5, E9, E12a, E12b, E12d
            elif (r.get("status") == "ROBUST" and r.get("margin") is not None
                  and f.stem != "e11_slope"):
                mode = r.get("mode") or _FILE_MODE.get(f.stem)
                if mode in ("exact", "hybrid", "approx"):
                    put(f"star-{mode}", r["margin"], f.stem, r)
            # E17: split-capped hybrid star
            elif (f.stem == "e17_splitcap" and r.get("verdict") == "ROBUST"):
                put("star-hybrid", r.get("margin"), f.stem, r)
            # E11-slope: its own relaxation-slope variant
            if f.stem == "e11_slope" and r.get("status") == "ROBUST":
                put("star (E11-slope variant)", r.get("margin"), f.stem, r)
            # E12c: the margin at the certified rung of the radius ladder
            if (f.stem == "e12c_tabular" and r.get("kind") == "point"
                    and r.get("r_cert") and r.get("mode") in (
                        "exact", "hybrid", "approx")):
                put(f"star-{r['mode']}", r.get("margin_at_cert"), f.stem, r)
            # E6: exact star vs its MILP (res.fun, status 0)
            if f.stem == "e6_milp" and r.get("kind") == "query":
                if r.get("star_verdict") == "ROBUST":
                    put("star-exact", r.get("star_margin"), f.stem, r)
                if r.get("milp_verdict") == "ROBUST":
                    put("exact-milp (E6 res.fun)", r.get("milp_margin"),
                        f.stem, r)
            # E16: exact star, KAN MILP dual, ReLU MILP dual, ReLU star
            if f.stem == "e16_relu" and r.get("kind") == "query":
                if r.get("kan_star_status") == "ROBUST":
                    put("star-exact", r.get("kan_star"), f.stem, r)
                if r.get("relu_milp_verdict") == "ROBUST":
                    put("relu-milp", r.get("relu_milp_dual"), f.stem, r)
                if r.get("relu_star_verdict") == "ROBUST":
                    put("relu-star", r.get("relu_star"), f.stem, r)
                if (r.get("kan_milp_dual") is not None
                        and r.get("kan_verdict") == "ROBUST"
                        and _num(r.get("kan_milp_dual"))
                        and r["kan_milp_dual"] > 0):
                    put("exact-milp", r.get("kan_milp_dual"), f.stem, r)
    return best


# ============================================================== snapshot

def snapshot():
    h = {}
    for base in (RES, ROOT / "benchmarks"):
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.startswith(ID + "."):
                h[str(p.relative_to(ROOT))] = hashlib.sha256(
                    p.read_bytes()).hexdigest()
    return h


# ================================================================== run

def run(workers, scratch, only):
    t_all = time.perf_counter()
    snap0 = snapshot()
    scratch = Path(scratch or tempfile.mkdtemp(prefix="lpcheck_"))
    scratch.mkdir(parents=True, exist_ok=True)
    print(f"[lpcheck] scratch {scratch}", flush=True)

    names = [n for n, _ in MAINS] if "mains" in only else []
    n_child = min(len(names), max(1, workers // 2))
    queue = list(names)
    procs = launch_children(scratch, queue[:n_child])
    queue = queue[n_child:]
    pool_w = max(1, workers - len(procs))

    tasks = []
    if "matrix" in only:
        big, small = matrix_tasks()
        tasks += big + small
    if "e1" in only:
        tasks += e1_tasks()
    print(f"[lpcheck] {len(procs)} main children (+{len(queue)} queued), "
          f"{len(tasks)} pool tasks on {pool_w} workers", flush=True)

    done = []
    with ProcessPoolExecutor(max_workers=pool_w) as ex:
        futs = [ex.submit(dispatch, t) for t in tasks]
        for i, f in enumerate(as_completed(futs)):
            done.append(f.result())
            if (i + 1) % 20 == 0 or i + 1 == len(futs):
                print(f"  pool {i + 1}/{len(futs)}  "
                      f"[{(time.perf_counter() - t_all) / 60:.1f} min]",
                      flush=True)
            # keep <= `workers` processes busy: start queued children as
            # the pool drains
            while queue and sum(p.poll() is None for p, _ in procs.values()) \
                    + min(pool_w, len(futs) - i - 1) < workers:
                n = queue.pop(0)
                procs.update(launch_children(scratch, [n]))
    while queue or any(p.poll() is None for p, _ in procs.values()):
        while queue and sum(p.poll() is None for p, _ in procs.values()) \
                < workers:
            n = queue.pop(0)
            procs.update(launch_children(scratch, [n]))
        time.sleep(5)
    for p, log in procs.values():
        log.close()

    # ---------------------------------------------------------- collect
    runs = []
    e1_res = [r for d in done if d["task"]["kind"] == "e1"
              for r in d["results"]]
    mx_res = [r for d in done if d["task"]["kind"] in ("small", "big")
              for r in d["results"]]
    for tag, res in (("E1", e1_res), ("E15/E18 star subset", mx_res)):
        if not res:
            continue
        tot = {}
        for r in res:
            _merge_counts(tot, r["counts"])
        fails = [dict(query=r["qid"], **f) for r in res for f in r["failures"]]
        errs = [dict(query=r["qid"], **r["error"]) for r in res if r["error"]]
        run_ = dict(run=tag, n_queries=len(res), counts=tot,
                    n_bad=int(sum(r["n_bad"] for r in res)),
                    failures=fails[:200], errors=errs[:50],
                    n_errors=len(errs))
        keep = ("kind", "instance", "qid", "arm", "mode", "eps", "pos",
                "member", "status", "verdict", "margin", "bound", "stars_out",
                "lps", "n_lps")
        run_["fresh_rows"] = [{k: row[k] for k in keep if k in row}
                              for r in res for row in r["rows"]
                              if tag == "E1" or str(row.get(
                                  "member", "")).startswith("star-")]
        if tag == "E1":
            run_["per_config"] = {}
            for arm, mode in E1_CONFIGS:
                t = {}
                for r in res:
                    if r["qid"].startswith(f"{arm}/{mode}/"):
                        _merge_counts(t, r["counts"])
                run_["per_config"][f"{arm}/{mode}"] = t
            run_["comparison"] = dict(e1_exactness=compare_e1(res))
        else:
            per = {}
            for r in res:
                inst = r["qid"].split("/")[0]
                _merge_counts(per.setdefault(inst, {}), r["counts"])
            run_["per_instance"] = per
            run_["comparison"] = compare_matrix(res)
            run_["verdicts"] = _verdict_tally(res)
        runs.append(run_)
    for name in names:
        runs.append(compare_main(name, scratch))

    snap1 = snapshot()
    changed = sorted(k for k in set(snap0) | set(snap1)
                     if snap0.get(k) != snap1.get(k))
    payload = dict(
        meta=dict(experiment=ID, written=time.strftime("%Y-%m-%d %H:%M"),
                  workers=workers, scratch=str(scratch),
                  wall_secs=time.perf_counter() - t_all, tol=TOL,
                  highs_primal_feasibility_tol=HIGHS_PRIMAL_FEAS_TOL,
                  scipy=_scipy_version(), numpy=np.__version__,
                  protected_files_changed=changed,
                  n_protected_files=len(snap0)),
        runs=runs, min_margins=min_margins())
    payload["meta"]["totals"] = _totals(runs)
    payload["meta"]["gates"] = _gates(payload)
    return payload


def _verdict_tally(res):
    t = {}
    for r in res:
        for row in r["rows"]:
            if str(row.get("member", "")).startswith("star-"):
                k = f"{row['member']}:{row.get('verdict')}"
                t[k] = t.get(k, 0) + 1
    return dict(sorted(t.items()))


def _scipy_version():
    import scipy
    return scipy.__version__


def _totals(runs):
    tot = {}
    for r in runs:
        _merge_counts(tot, r.get("counts") or {})
    n_bad = int(sum(r.get("n_bad") or 0 for r in runs))
    return dict(counts=tot, n_bad=n_bad,
                n_lp=int(sum(tot.get("lp", {}).values())),
                n_milp=int(sum(tot.get("milp", {}).values())))


def _gates(p):
    runs = p["runs"]
    verdict_diffs, numeric_diffs, shape_diffs = 0, 0, 0
    for r in runs:
        blocks = []
        if "comparison" in r:
            blocks = list(r["comparison"].values())
        elif r.get("compared"):
            blocks = [dict(diffs=r["diffs"] + r["meta_diffs"])]
        for b in blocks:
            for d in b["diffs"]:
                if d[3] == "verdict":
                    verdict_diffs += 1
                elif d[3] == "numeric":
                    numeric_diffs += 1
                else:
                    shape_diffs += 1
    errors = [r["run"] for r in runs if r.get("error") or r.get("n_errors")]
    return dict(
        zero_nonoptimal=bool(p["meta"]["totals"]["n_bad"] == 0),
        no_verdict_change=bool(verdict_diffs == 0),
        bounds_within_tol=bool(numeric_diffs == 0),
        no_shape_change=bool(shape_diffs == 0),
        all_runs_completed=bool(not errors), runs_with_errors=errors,
        protected_files_unchanged=bool(
            not p["meta"]["protected_files_changed"]),
        n_verdict_diffs=verdict_diffs, n_numeric_diffs=numeric_diffs,
        n_shape_diffs=shape_diffs)


# =============================================================== render

def _fmt_counts(c):
    if not c:
        return "-"
    parts = []
    for kind in sorted(c):
        s = ", ".join(f"{st}: {n:,}" for st, n in sorted(
            c[kind].items(), key=lambda kv: (kv[0] == "None", kv[0])))
        parts.append(f"{kind} {{{s}}}")
    return "; ".join(parts)


def render(p):
    m, g, t = p["meta"], p["meta"]["gates"], p["meta"]["totals"]
    L = [f"# LP-status re-check (fail-closed fix) -- `{ID}`", "",
         f"Written {m['written']}; scipy {m['scipy']} (HiGHS), numpy "
         f"{m['numpy']}; {m['workers']} worker processes; wall "
         f"{m['wall_secs'] / 60:.1f} min.  Script: "
         "`experiments/lpcheck.py` (the docstring states the subsets).", "",
         "## Gates", "",
         "| gate | result |", "|---|---|",
         f"| every LP/MILP optimal or proved infeasible (non-optimal = 0) | "
         f"{'PASS' if g['zero_nonoptimal'] else 'FAIL'} ({t['n_bad']}) |",
         f"| no verdict change vs stored JSON | "
         f"{'PASS' if g['no_verdict_change'] else 'FAIL'} "
         f"({g['n_verdict_diffs']}) |",
         f"| every bound within 1e-9 (relative, floor 1) | "
         f"{'PASS' if g['bounds_within_tol'] else 'FAIL'} "
         f"({g['n_numeric_diffs']}) |",
         f"| same rows / fields | "
         f"{'PASS' if g['no_shape_change'] else 'FAIL'} "
         f"({g['n_shape_diffs']}) |",
         f"| every run completed | "
         f"{'PASS' if g['all_runs_completed'] else 'FAIL'} "
         f"{g['runs_with_errors'] or ''} |",
         f"| `results/`, `benchmarks/` untouched ({m['n_protected_files']} "
         f"files hashed) | "
         f"{'PASS' if g['protected_files_unchanged'] else 'FAIL'} "
         f"{m['protected_files_changed'] or ''} |", "",
         f"**Solves counted:** {t['n_lp']:,} LPs and {t['n_milp']:,} MILPs; "
         f"by status: {_fmt_counts(t['counts'])}.  Status 0 = optimal, "
         "2 = infeasible (HiGHS model status *Infeasible*).", "",
         "## Runs", "",
         "| run | queries / rows | LP status counts | non-optimal | "
         "compared leaves | max scaled diff | diffs |",
         "|---|---:|---|---:|---:|---:|---:|"]
    for r in p["runs"]:
        if "comparison" in r:
            leaves = sum(b["n_leaves"] for b in r["comparison"].values())
            mr = max(b["max_rel"] for b in r["comparison"].values())
            nd = sum(b["n_diffs"] for b in r["comparison"].values())
            nq = r["n_queries"]
        else:
            leaves = r.get("n_leaves", 0)
            mr = max(r.get("max_rel", 0.0), r.get("meta_max_rel", 0.0))
            nd = r.get("n_diffs", 0) + r.get("n_meta_diffs", 0)
            nq = r.get("n_rows", "-")
        L.append(f"| {r['run']} | {nq} | {_fmt_counts(r.get('counts'))} | "
                 f"{r.get('n_bad', 0)} | {leaves:,} | {mr:.2e} | {nd} |")
    L += ["", "Comparison rule: verdict-like and string fields exactly; "
          "numbers to |a - b| <= 1e-9 max(1, |a|, |b|); keys naming a time, "
          "a process or the run order are skipped "
          f"(substrings {', '.join(_SKIP_SUB)}; keys "
          f"{', '.join(sorted(_SKIP_KEYS))}).", ""]
    for r in p["runs"]:
        if r["run"] == "E1" and "per_config" in r:
            L += ["### E1 per configuration", "",
                  "| arm / mode | LP status counts |", "|---|---|"]
            for k, c in r["per_config"].items():
                L.append(f"| {k} | {_fmt_counts(c)} |")
            L.append("")
        if r["run"].startswith("E15/E18"):
            L += ["### E15 / E18 star subset", "",
                  "Compared against `e15_matrix.json` (all rows; the 784-input "
                  "approx star against its recorded owner value) and the "
                  "KAN-native rows of `e18_relu_compare.json` (incl. E18's "
                  "per-mode LP counts `lps`).", "",
                  "| reference | rows compared | missing | leaves | "
                  "max scaled diff | diffs |", "|---|---:|---:|---:|---:|---:|"]
            for k, b in r["comparison"].items():
                L.append(f"| {k} | {b['n_rows']} | {b['n_missing']} | "
                         f"{b['n_leaves']:,} | {b['max_rel']:.2e} | "
                         f"{b['n_diffs']} |")
            L += ["", "`missing` for E15: the 784-input exact star is not an "
                  "E15 member (E18 runs it), so those rows compare against "
                  "E18 only."]
            tim = [d for b in r["comparison"].values()
                   for d in b.get("timing_diffs", [])]
            if tim:
                L += ["", "Timing-limited fields (not gated): the number of "
                      "LPs an exact-star run finished before E18's 60 s wall "
                      "limit, on rows whose stored and fresh verdict are both "
                      "TIMEOUT:", ""]
                L += [f"- `{d[0]}`: stored {d[1]}, fresh {d[2]}" for d in tim]
            L += ["", "Verdicts re-derived: " + ", ".join(
                f"{k} {v}" for k, v in r["verdicts"].items()), "",
                  "| instance | LP status counts |", "|---|---|"]
            for k, c in sorted(r["per_instance"].items()):
                L.append(f"| {k} | {_fmt_counts(c)} |")
            L.append("")
    bad = [(r["run"], d) for r in p["runs"]
           for d in (sum((b["diffs"] for b in r["comparison"].values()), [])
                     if "comparison" in r else
                     (r.get("diffs", []) + r.get("meta_diffs", [])))]
    if bad:
        L += ["## Differences (first 60)", "",
              "| run | field | stored | fresh | kind |", "|---|---|---|---|---|"]
        for run_, d in bad[:60]:
            L.append(f"| {run_} | `{d[0][:90]}` | {str(d[1])[:40]} | "
                     f"{str(d[2])[:40]} | {d[3]} |")
        L.append("")
    fails = [(r["run"], f) for r in p["runs"] for f in r.get("failures", [])]
    errs = [(r["run"], e) for r in p["runs"] for e in (r.get("errors") or [])
            + ([r["error"]] if r.get("error") else [])]
    L += ["## Non-optimal solves and errors", ""]
    if not fails and not errs:
        L += ["None: no LP or MILP ended in a status other than 0 or a genuine "
              "2, no `LPFailure` was raised, and every run completed.", ""]
    for run_, f in fails[:50]:
        L.append(f"- {run_}: {f}")
    for run_, e in errs[:20]:
        L.append(f"- {run_} ERROR: {e.get('type')}: {e.get('msg')}")
    L += ["", "## Smallest certified ROBUST margin in the stored results", "",
          "Classification robustness rows with verdict ROBUST, over every "
          "`results/*.json` (member/method rows of E10, E13, E15, E17, E18; "
          "mode rows of E1, E5-CS5, E9, E11-slope, E12*; E6 and E16 by their "
          f"own fields).  HiGHS primal feasibility tolerance "
          f"{HIGHS_PRIMAL_FEAS_TOL:g}.", "",
          "| mode / member | ROBUST rows | smallest margin | / 1e-7 | where |",
          "|---|---:|---:|---:|---|"]
    for k, v in sorted(p["min_margins"].items()):
        L.append(f"| {k} | {v['n']:,} | {v['min']:.6g} | "
                 f"{v['min'] / HIGHS_PRIMAL_FEAS_TOL:.3g} | {v['source']} "
                 f"{json.dumps(v['where'])} |")
    L += ["", "Per source file (ROBUST rows, smallest margin):", "",
          "| mode / member | source | rows | smallest margin |",
          "|---|---|---:|---:|"]
    for k, v in sorted(p["min_margins"].items()):
        for src, (n, mn) in sorted(v.get("by_source", {}).items(),
                                   key=lambda kv: kv[1][1]):
            L.append(f"| {k} | {src} | {n:,} | {mn:.6g} |")
    L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--only", default="e1,mains,matrix")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        child_main(a.child, a.scratch)
        return
    if a.render_only:
        p = json.loads((RES / f"{ID}.json").read_text())
        p["min_margins"] = _roundtrip(min_margins())      # read-only scan
        (RES / f"{ID}.json").write_text(json.dumps(p, indent=1))
    else:
        p = _roundtrip(run(a.workers, a.scratch, set(a.only.split(","))))
        (RES / f"{ID}.json").write_text(json.dumps(p, indent=1))
    (RES / f"{ID}.md").write_text(render(p), encoding="utf-8")
    g = p["meta"]["gates"]
    print(json.dumps(g, indent=1))
    print(f"totals: {p['meta']['totals']}")


if __name__ == "__main__":
    main()
