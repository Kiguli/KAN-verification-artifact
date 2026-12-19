"""E23 at a doubled budget: does the native family still lead without the
60 s timeouts?

Re-runs, with a 120 s end-to-end budget per (query, member) and otherwise
E23's exact code and protocol (``e23_depth.Pool``, ``run_task``,
``verdict_row``), every (query, member) of Table 3's comparison that E23 left
undecided (UNKNOWN, TIMEOUT or ERROR):

* ``bab`` (native beta-CROWN, the best native member on 16 of 18 networks),
  on all 18 networks;
* the released alpha,beta-CROWN on the ReLU conversion (``abcrown@1``,
  ``abcrown@4`` on degree 3, ``abcrown@exact`` on degree 1), on all 18;
* ``star-hybrid`` and ``star-exact`` on the three-input Lorenz-63 networks
  (the best native member on the degree-1 networks at depth 3 and 4).

A query decided within 60 s keeps its verdict (the members are deterministic
and a proof or re-executed counterexample does not depend on the budget), so
only the undecided ones are re-run.  The star-set modes on the cart-pole
networks time out on every box at 60 s and are never the best member there;
they are not re-run.  E23's attack rows are reused for the falsification
fallback.  Rows go to ``results/e23_depth_t120.jsonl``; E23's own rows are
untouched.

Usage::

    python experiments/e23_t120.py run [--workers 8]
    python experiments/e23_t120.py report
"""

import argparse
import collections
import json
import os
import sys
import time

os.environ.setdefault("E23_T_LIM", "120")

from pathlib import Path                                         # noqa: E402

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import e23_depth as E                                            # noqa: E402

SRC = E.RES / "e23_depth_run.jsonl"
OUT = E.RES / "e23_depth_t120.jsonl"          # part files: e23_depth_t120_p<i>.jsonl
PRIORITY = {"bab": 0, "abcrown@4": 1, "abcrown@exact": 1, "star-hybrid": 2,
            "star-exact": 2, "abcrown@1": 3}
UNDECIDED = ("UNKNOWN", "TIMEOUT", "ERROR")
CONVERTED = ("abcrown@1", "abcrown@4", "abcrown@exact")


def selected(r):
    m, inst = r["method"], r["instance"]
    if m == "bab" or m in CONVERTED:
        return True
    return m in ("star-hybrid", "star-exact") and inst.startswith("lorenz")


def plan():
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    att = {(r["instance"], r["qid"]): r for r in rows if r["method"] == "attack"}
    todo = sorted({(r["instance"], r["qid"], r["method"]) for r in rows
                   if r["method"] != "attack" and selected(r)
                   and r.get("verdict") in UNDECIDED})
    return rows, att, todo


def _outs():
    return sorted(E.RES.glob("e23_depth_t120*.jsonl"))


def run(workers, part=0, nparts=1):
    assert E.T_LIM == 120.0, E.T_LIM
    _, att, todo = plan()
    todo = [k for i, k in enumerate(todo) if i % nparts == part]
    out = E.RES / f"e23_depth_t120_p{part}.jsonl"
    done = set()
    for path in _outs():
        for ln in path.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done.add((r["instance"], r["qid"], r["method"]))
    meta, tasks = {}, []
    for inst, qid, m in todo:
        if (inst, qid, m) in done:
            continue
        if inst not in meta:
            net, spec, arrays = E.load(inst)
            qs = E.queries(inst, spec, arrays)
            meta[inst] = (net, qs, {q["qid"]: i for i, q in enumerate(qs)})
        tasks.append(dict(name=inst, qi=meta[inst][2][qid], method=m))
    # most important members first (Table 3's members, then the coarser
    # s=1 conversion); within a priority, interleave networks
    tasks.sort(key=lambda t: (PRIORITY[t["method"]], t["qi"], t["name"],
                              t["method"]))
    print(f"[t120] {len(tasks)} tasks ({len(done)} cached), {workers} workers, "
          f"T_LIM {E.T_LIM} s -> {out.name}", flush=True)
    if not tasks:
        return
    pool = E.Pool(workers)
    fh = open(out, "a")
    t0 = time.perf_counter()
    n = [0]

    def on_res(task, tag_, r, secs):
        net, qs, _ = meta[task["name"]]
        q = qs[task["qi"]]
        row = E.verdict_row(task, tag_, r, secs, net, q,
                            att.get((task["name"], q["qid"])))
        row["t_lim"] = E.T_LIM
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        n[0] += 1
        if n[0] % 25 == 0 or n[0] == len(tasks):
            el = time.perf_counter() - t0
            print(f"[t120] {n[0]}/{len(tasks)} ({el:.0f} s, eta "
                  f"{el / n[0] * (len(tasks) - n[0]):.0f} s)", flush=True)

    try:
        pool.run(tasks, on_res)
    finally:
        pool.close()
        fh.close()


def report():
    rows, _, todo = plan()
    new = {}
    for path in _outs():
        for ln in path.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                new[(r["instance"], r["qid"], r["method"])] = r
    proved60 = collections.Counter()
    proved120 = collections.Counter()
    for r in rows:
        if r["method"] == "attack":
            continue
        k = (r["instance"], r["qid"], r["method"])
        p60 = r.get("verdict") == "PROVED"
        p120 = p60 or (k in new and new[k].get("verdict") == "PROVED")
        proved60[(r["instance"], r["method"])] += int(p60)
        proved120[(r["instance"], r["method"])] += int(p120)
    missing = [k for k in todo if k not in new]
    insts = sorted({r["instance"] for r in rows})
    nat_m = ["bab", "star-hybrid", "star-exact"]
    lines = ["# E23 at 120 s: best native member against the released "
             "alpha,beta-CROWN", "",
             f"Re-run tasks: {len(todo)}; done: {len(todo) - len(missing)}.", "",
             "| network | ceiling | best native, 60 s | best native, 120 s | "
             "converted, 60 s | converted, 120 s | leader at 120 s |",
             "|---|---|---|---|---|---|---|"]
    for inst in insts:
        Rq = [r for r in rows if r["instance"] == inst and r["method"] == "attack"]
        nq = len({r["qid"] for r in rows if r["instance"] == inst})
        # ceiling: queries minus those with a re-executed counterexample (any method)
        fal = {r["qid"] for r in rows if r["instance"] == inst
               and (r.get("verdict") == "FALSIFIED"
                    or (r["method"] == "attack" and r.get("violated")))}
        fal |= {k[1] for k, r in new.items() if k[0] == inst
                and r.get("verdict") == "FALSIFIED"}
        ceil = nq - len(fal)
        n60 = max((proved60[(inst, m)], m) for m in nat_m)
        n120 = max((proved120[(inst, m)], m) for m in nat_m)
        c60 = max((proved60[(inst, m)], m) for m in CONVERTED)
        c120 = max((proved120[(inst, m)], m) for m in CONVERTED)
        lead = ("native" if n120[0] > c120[0] else
                "converted" if c120[0] > n120[0] else "tie")
        lines.append(f"| {inst} | {ceil} | {n60[0]} ({n60[1]}) | {n120[0]} ({n120[1]}) "
                     f"| {c60[0]} ({c60[1]}) | {c120[0]} ({c120[1]}) | {lead} |")
    (E.RES / "e23_depth_t120.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "report", "plan"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "run":
        run(a.workers, a.part, a.nparts)
    elif a.stage == "plan":
        _, _, todo = plan()
        c = collections.Counter((k[0].split("-e23-")[0], k[2]) for k in todo)
        print(len(todo), sorted(c.items()))
    else:
        report()


if __name__ == "__main__":
    main()
