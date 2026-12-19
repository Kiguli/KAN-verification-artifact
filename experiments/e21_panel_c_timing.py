"""Single-process timing of the optimized-allocation PWA-MILP (E21 variant
dp-opt-relu) at K = 2, 4, 8 on the 120 degree-3 annulus queries of Figure 3
panel (c).

Why: the main paper reports PWA-MILP in the optimized allocation of Schwartz
et al. (Table 2), so panel (c) plots that variant.  Its other points were
timed one query at a time in a single process (E10 bench B1; E19 re-timing in
results/e19_panel_c_timing.json); E21's own times were taken with three
worker processes.  This script runs E21's ``run_robust`` unchanged (build =
Bellman DP, knapsack allocation, certification, ReLU-sum MILP; HiGHS core,
presolve off, the encoding's MIP tolerance, E15's limits) on exactly those
120 queries in ONE process with one thread, and checks every verdict against
the E21 row of the same query, variant and K.

Timing: E21's per-query ``secs`` (abstraction + certification + every
class-pair MILP; the shared attack margin is read from the recorded rows, as
in E21).  One warm-up query per K is run first and discarded.

Writes ``results/e21_panel_c_timing.json``.

Usage: python experiments/e21_panel_c_timing.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json                                                      # noqa: E402
import sys                                                       # noqa: E402
import time                                                      # noqa: E402
from pathlib import Path                                         # noqa: E402

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import torch                                                     # noqa: E402

torch.set_num_threads(1)

import e19_panel_c_timing as T19                                 # noqa: E402
import e21_pwa_opt as E21                                        # noqa: E402
import s6_data as D                                              # noqa: E402

ID = "e21_panel_c_timing"
INSTANCE = "e1-annulus-cubic"
VARIANT = "dp-opt-relu"
KS = (2, 4, 8)


def main():
    b1 = T19.b1_queries()
    qis, allq = T19.match(b1)
    rec = {}
    for line in open(E21.ROWS_PATH, encoding="utf8"):
        r = json.loads(line)
        for row in r.get("rows", []):
            if row.get("instance") == INSTANCE and row.get("variant") == VARIANT:
                rec[(row["K"], row["qid"])] = row
    load_before = T19.cpu_load()
    rows, stages = [], []
    t_all = time.perf_counter()
    for K in KS:
        E21.run_robust(dict(name=INSTANCE, q=qis[:1], variant=VARIANT, K=K))
        t0 = time.perf_counter()
        got = E21.run_robust(dict(name=INSTANCE, q=qis, variant=VARIANT, K=K))
        stages.append(dict(K=K, n=len(got), wall_secs=time.perf_counter() - t0))
        for r in got:
            ref = rec[(K, r["qid"])]
            bd = (None if r["bound"] is None or ref["bound"] is None
                  else abs(r["bound"] - ref["bound"]))
            rows.append(dict(kind="query", instance=INSTANCE,
                             member=f"pwa-opt-K{K}", K=K, qid=r["qid"],
                             verdict=r["verdict"], witness_source=r["witness_source"],
                             bound=r["bound"], secs=r["secs"],
                             e21_verdict=ref["verdict"], e21_secs=ref["secs"],
                             bound_abs_diff=bd,
                             verdict_agrees=r["verdict"] == ref["verdict"]))
    wall_all = time.perf_counter() - t_all
    aggs = []
    for K in KS:
        rr = [r for r in rows if r["K"] == K]
        vs = {v: sum(r["verdict"] == v for r in rr)
              for v in ("ROBUST", "FALSIFIED", "UNKNOWN")}
        diffs = [r["bound_abs_diff"] for r in rr if r["bound_abs_diff"] is not None]
        aggs.append(dict(kind="agg", instance=INSTANCE, member=f"pwa-opt-K{K}",
                         K=K, n=len(rr), n_robust=vs["ROBUST"], verdicts=vs,
                         median_secs=D.median([r["secs"] for r in rr]),
                         e21_median_secs=D.median([r["e21_secs"] for r in rr]),
                         n_verdict_agree=sum(r["verdict_agrees"] for r in rr),
                         max_bound_abs_diff=max(diffs) if diffs else None))
    meta = dict(id=ID, written=time.strftime("%Y-%m-%d %H:%M:%S"),
                command="python experiments/e21_panel_c_timing.py",
                purpose="single-process times of the optimized-allocation "
                        "PWA-MILP (E21 dp-opt-relu) at K=2,4,8 on the 120 "
                        "queries of Figure 3 panel (c)",
                queries="E10 bench B1, matched as in e19_panel_c_timing.py",
                member="experiments/e21_pwa_opt.py run_robust, unchanged",
                processes="one process, no worker pool; torch.set_num_threads(1); "
                          "OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1",
                machine=T19.machine(), cpu_load_percent_before=load_before,
                cpu_load_percent_after=T19.cpu_load(),
                wall_secs_total=wall_all, stages=stages)
    path = D.RESULTS / f"{ID}.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(meta=meta, rows=rows + aggs), f, indent=1)
    for a in aggs:
        print(a["member"], a["n_robust"], a["verdicts"], "median", round(a["median_secs"], 3),
              "agree", a["n_verdict_agree"], "/", a["n"], "max bound diff", a["max_bound_abs_diff"])
    print("wrote", path)


if __name__ == "__main__":
    main()
