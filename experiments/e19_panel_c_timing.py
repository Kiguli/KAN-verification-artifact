"""Single-process timing of E19's alpha-CROWN and beta-CROWN members on the
120 degree-3 annulus queries of Figure 2 panel (c).

Why: panel (c) plots proved queries against the median time per query, and
its other points (IBP, CROWN, PWA-MILP, approx, hybrid) were timed one query
at a time in a single process (E10 bench B1; E13 query_set E10-B1).  E19's own
``secs`` were measured with 16-18 worker processes running at once, so they
are not comparable.  This script re-runs the SAME member code (E19's
``alpha_robust`` / ``bab_robust``, unchanged, same iterations and 60 s limit)
on exactly those 120 queries in ONE process with one thread per solver, and
checks every verdict against the E19 row of the same query.

The 120 queries are the ones fig_section6.data_c() plots: E10's bench B1
(``e10_competitors`` rows kind=query bench=B1, the same 120 for every method)
= E13's ``query_set=E10-B1``; each is matched to the released
``e1-annulus-cubic`` query of the same (point, eps), with idx, x0, label and the
shared attack margin checked equal.

Only the member call is timed (as in E19 and E10): the shared attack is run
before the timer starts.  beta-CROWN checks the shared attack point first, so a
query the attack falsifies closes before its root bound at almost no cost; the
median over the queries with ``witness_source != attack`` is reported too
(``median_secs_na``), as in the E19 appendix table.

Writes ``results/e19_panel_c_timing.json``.

Usage: python experiments/e19_panel_c_timing.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json                                                      # noqa: E402
import platform                                                  # noqa: E402
import subprocess                                                # noqa: E402
import sys                                                       # noqa: E402
import time                                                      # noqa: E402
from pathlib import Path                                         # noqa: E402

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

torch.set_num_threads(1)

import bench_v2 as BV                                            # noqa: E402
import e19_native_crown as E19                                   # noqa: E402
import s6_data as D                                              # noqa: E402

ID = "e19_panel_c_timing"
INSTANCE = "e1-annulus-cubic"
MEMBERS = (("alpha-crown", E19.alpha_robust), ("bab-beta-crown", E19.bab_robust))


def b1_queries():
    """E10 bench B1 queries, in E10's row order, checked against E13's E10-B1."""
    by_m = {}
    for r in D.rows("e10_competitors", kind="query", bench="B1"):
        by_m.setdefault(r["method"], []).append(r)
    keys = {m: [(r["idx"], r["pos"], r["eps"]) for r in rr] for m, rr in by_m.items()}
    ref = keys["star-hybrid"]
    assert len(ref) == len(set(ref)) == 120, len(ref)
    assert all(sorted(k) == sorted(ref) for k in keys.values()), "B1 differs by method"
    agg = D.one("e10_competitors", kind="agg", bench="B1", method="star-hybrid")
    assert agg["n"] == 120
    e13 = sorted((r["idx"], r["pos"], r["eps"]) for r in D.rows(
        "e13_crown", kind="query", query_set="E10-B1", method="crown"))
    assert e13 == sorted(ref), "E13 E10-B1 differs from E10 B1"
    return by_m["star-hybrid"]


def match(b1):
    """E10 row -> index into BV.robust_queries of the released instance."""
    net, spec, arrays = BV.load(INSTANCE)
    allq = BV.robust_queries(spec, arrays)
    at = {(q["pos"], q["eps"]): i for i, q in enumerate(allq)}
    out = []
    for r in b1:
        i = at[(r["pos"], r["eps"])]
        q = allq[i]
        assert q["idx"] == r["idx"] and q["label"] == r["label"], (q["qid"], r)
        assert np.array_equal(q["x0"], np.asarray(r["x0"], float)), q["qid"]
        out.append(i)
    return out, allq


def machine():
    info = dict(platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, torch=torch.__version__,
                torch_threads=torch.get_num_threads(), cpu_count=os.cpu_count(),
                env_threads={v: os.environ.get(v) for v in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    try:
        cpu = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        info["cpu"] = cpu or platform.processor()
    except Exception:  # pragma: no cover
        info["cpu"] = platform.processor()
    return info


def cpu_load():
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage "
             "-Average).Average"], capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:  # pragma: no cover
        return None


def main():
    b1 = b1_queries()
    qis, allq = match(b1)
    e19 = {(r["member"], r["qid"]): r for r in D.rows(
        "e19_native_crown", kind="query", instance=INSTANCE)}
    load_before = cpu_load()
    t_all = time.perf_counter()
    rows, stages = [], []
    for member, fn in MEMBERS:
        fn(INSTANCE, qis[:1])                 # warm-up (imports, torch init); discarded
        t0 = time.perf_counter()
        got = fn(INSTANCE, qis)               # one process, queries in E10's order
        wall = time.perf_counter() - t0
        stages.append(dict(member=member, n=len(got), wall_secs=wall))
        for r, b in zip(got, b1):
            ref = e19[(member, r["qid"])]
            assert r["idx"] == b["idx"] and r["eps"] == b["eps"]
            assert r["attack_margin"] == b["attack_margin"] == ref["attack_margin"]
            bd = (None if r["bound"] is None or ref["bound"] is None
                  else abs(r["bound"] - ref["bound"]))
            rows.append(dict(
                kind="query", instance=INSTANCE, member=member, qid=r["qid"],
                idx=r["idx"], pos=r["pos"], eps=r["eps"], label=r["label"],
                verdict=r["verdict"], witness_source=r["witness_source"],
                bound=r["bound"], secs=r["secs"],
                e19_verdict=ref["verdict"], e19_witness_source=ref["witness_source"],
                e19_bound=ref["bound"], e19_secs_parallel=ref["secs"],
                bound_abs_diff=bd,
                verdict_agrees=r["verdict"] == ref["verdict"],
                witness_agrees=r["witness_source"] == ref["witness_source"]))
    wall_all = time.perf_counter() - t_all
    load_after = cpu_load()
    aggs = []
    for member, _ in MEMBERS:
        rr = [r for r in rows if r["member"] == member]
        na = [r["secs"] for r in rr if r["witness_source"] != "attack"]
        vs = {v: sum(r["verdict"] == v for r in rr)
              for v in ("ROBUST", "FALSIFIED", "UNKNOWN")}
        diffs = [r["bound_abs_diff"] for r in rr if r["bound_abs_diff"] is not None]
        aggs.append(dict(
            kind="agg", instance=INSTANCE, member=member, n=len(rr),
            n_robust=vs["ROBUST"], verdicts=vs,
            n_witness_attack=sum(r["witness_source"] == "attack" for r in rr),
            median_secs=D.median([r["secs"] for r in rr]),
            median_secs_na=D.median(na), n_na=len(na),
            mean_secs=float(np.mean([r["secs"] for r in rr])),
            max_secs=max(r["secs"] for r in rr),
            e19_median_secs_parallel=D.median([r["e19_secs_parallel"] for r in rr]),
            e19_median_secs_na_parallel=D.median(
                [r["e19_secs_parallel"] for r in rr
                 if r["e19_witness_source"] != "attack"]),
            n_verdict_agree=sum(r["verdict_agrees"] for r in rr),
            n_witness_agree=sum(r["witness_agrees"] for r in rr),
            max_bound_abs_diff=max(diffs) if diffs else None,
            e19_n_robust=sum(r["e19_verdict"] == "ROBUST" for r in rr)))
    meta = dict(
        id=ID, written=time.strftime("%Y-%m-%d %H:%M:%S"),
        command="python experiments/e19_panel_c_timing.py",
        purpose="single-process times of E19's alpha-CROWN and beta-CROWN on the "
                "120 queries of Figure 2 panel (c); E19's own secs were measured "
                "under 16-18-way parallel load",
        queries="E10 bench B1 (results/e10_competitors.json rows[kind=query, "
                "bench=B1], 120 per method, = e13_crown query_set=E10-B1), matched "
                "to the released e1-annulus-cubic queries by (pos, eps); idx, x0, "
                "label and attack margin checked equal",
        members="experiments/e19_native_crown.py alpha_robust (alpha_crown_member, "
                f"{E19.ALPHA_ITERS} steps) and bab_robust (beta_crown_member, "
                f"{E19.BAB_TIME:.0f} s limit), unchanged",
        timing="per query: the member call only (time.perf_counter around "
               "alpha_margin / bab_margin, as in E19); the shared attack runs "
               "before the timer; one warm-up query per member run first and "
               "discarded; queries in E10's row order",
        processes="one process, no worker pool; torch.set_num_threads(1); "
                  "OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1",
        machine=machine(), cpu_load_percent_before=load_before,
        cpu_load_percent_after=load_after,
        wall_secs_total=wall_all, stages=stages)
    path = D.RESULTS / f"{ID}.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(meta=meta, rows=rows + aggs), f, indent=1)
        f.write("\n")
    for a in aggs:
        print(f"{a['member']:15s} proved {a['n_robust']}/{a['n']}  median "
              f"{a['median_secs']:.4f} s (na {a['median_secs_na']:.4f} s, n={a['n_na']})"
              f"  E19 parallel {a['e19_median_secs_parallel']:.4f} s  verdicts "
              f"agree {a['n_verdict_agree']}/{a['n']}  witness agree "
              f"{a['n_witness_agree']}/{a['n']}  max |bound diff| "
              f"{a['max_bound_abs_diff']}")
    print(f"wall {wall_all:.1f} s; load before {load_before} after {load_after}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
