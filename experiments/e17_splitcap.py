"""E17 (optional, appendix only) -- the split cap S_max of hybrid mode.

``kanverify.reach(..., mode="hybrid", max_stars=S)`` splits the predicate on knot
cells one input coordinate at a time until the frontier reaches ``S`` stars;
the remaining coordinates of that layer fall back to the whole-range relaxation
(``ReachStats.split_truncated``, ``truncated_coords``).  Every hybrid and exact
row of the paper records ``split_truncated=False``; this sweep shows what the
cap does when it *is* reached.

Queries (released v2 files, deterministic):

* annulus cubic: the first 40 E1 points at eps in {0.10, 0.15, 0.20} (120
  queries; the same points as E10's B1);
* MAGIC cubic: the first 20 released points (by position) with a positive
  E12c certified radius r_cert, at the ladder rung one above r_cert (for the
  points certified up to E12c's top rung 0.0141 that rung, 0.02, lies outside
  E12c's search and carries no E12c verdict).

S_max in {1, 16, 256, 4096}.  Recorded per query and cap: verdict, margin,
stars, whether the cap was reached and how many coordinate splits fell back to
relaxation, and time.  Gates: every margin <= the attack margin + 1e-9;
S_max = 4096 reproduces E1's hybrid margins (E1 used 20000 and never reached
it) to 1e-9 and E12c's implied verdicts; non-monotone margins are listed.

Usage: ``python experiments/e17_splitcap.py [--render-only]``
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                                # noqa: E402

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402
from kanverify import box_star, reach, verify_from_stars           # noqa: E402

ID = "e17_splitcap"
CAPS = (1, 16, 256, 4096)
WORKERS = 8
TOL = 1e-9


def queries():
    out = []
    net, spec, arr = BV.load("e1-annulus-cubic")
    for q in BV.robust_queries(spec, arr):
        if q["pos"] < 40 and q["eps"] in (0.10, 0.15, 0.20):
            out.append(("e1-annulus-cubic", q["q"]))
    blob = C.read_rows("e12c_tabular")
    rungs = blob["meta"]["rungs"]["magic/cubic"]
    ladder = blob["meta"]["ladder"]
    pts = sorted([r for r in blob["rows"] if r["kind"] == "point"
                  and r["dataset"] == "magic" and r["arm"] == "cubic"],
                 key=lambda r: r["pos"])
    n = 0
    for r in pts:
        rc = r.get("r_cert_pred")
        if rc is None or rc <= 0:
            continue
        j = int(np.argmin([abs(v - rc) for v in ladder]))
        # censored at the top searched rung: the next ladder rung is outside
        # E12c's search (no E12c verdict there; E17-b checks only the others)
        out.append(("magic-cubic", (r["pos"], float(ladder[j + 1]),
                                    bool(rc < max(rungs) - 1e-12))))
        n += 1
        if n == 20:
            break
    return out


def run(args):
    name, q = args
    net, spec, arr = BV.load(name)
    in_ladder = None
    if name == "magic-cubic":
        pos, eps, in_ladder = q
        x0 = np.asarray(arr["x0"][pos], float)
        label = int(arr["label"][pos])
        qid = f"p{pos}@{eps!r}"
    else:
        qq = BV.robust_queries(spec, arr)[q]
        x0, eps, label, qid = qq["x0"], qq["eps"], qq["label"], qq["qid"]
    am, _ = C.attack_margin(net, x0, eps, label)
    rows = []
    for S in CAPS:
        t0 = time.perf_counter()
        inp = box_star(x0 - eps, x0 + eps)
        stars, st = reach(net, inp, mode="hybrid", max_stars=S, tighten=True)
        r = verify_from_stars(net, stars, st, inp, x0, eps, label)
        rows.append(dict(kind="query", instance=name, qid=qid, eps=float(eps),
                         label=label, s_max=S, verdict=r.status,
                         margin=float(r.margin), stars_out=int(st.stars_out),
                         split_truncated=bool(st.split_truncated),
                         truncated_coords=int(st.truncated_coords),
                         secs=time.perf_counter() - t0,
                         attack_margin=float(am), e12c_in_ladder=in_ladder,
                         sound=bool(r.margin <= am + TOL)))
    return rows


def main(render_only=False):
    if render_only:
        render(C.read_rows(ID))
        return 0
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for rs in ex.map(run, queries()):
            rows.extend(rs)
    agg = []
    for name in ("e1-annulus-cubic", "magic-cubic"):
        for S in CAPS:
            g = [r for r in rows if r["instance"] == name and r["s_max"] == S]
            agg.append(dict(
                kind="agg", instance=name, s_max=S, n=len(g),
                n_robust=sum(r["verdict"] == "ROBUST" for r in g),
                n_falsified=sum(r["verdict"] == "FALSIFIED" for r in g),
                n_unknown=sum(r["verdict"] == "UNKNOWN" for r in g),
                n_capped=sum(r["split_truncated"] for r in g),
                fallback_coords=int(sum(r["truncated_coords"] for r in g)),
                mean_margin=float(np.mean([r["margin"] for r in g])),
                median_secs=float(np.median([r["secs"] for r in g])),
                median_stars=float(np.median([r["stars_out"] for r in g]))))
    ck = []
    bad = [f"{r['instance']} {r['qid']} S={r['s_max']}" for r in rows
           if not r["sound"]]
    ck.append(dict(kind="check", name="E17-a every margin <= attack + 1e-9",
                   passed=not bad, failures=bad[:20], n=len(rows)))
    e1 = {(f"p{r['pos']}@{float(r['eps'])!r}"): r["margin"]
          for r in C.read_rows("e1_exactness")["rows"]
          if r["kind"] == "query" and r["arm"] == "cubic"
          and r["mode"] == "hybrid"}
    d = [abs(r["margin"] - e1[r["qid"]]) for r in rows
         if r["instance"] == "e1-annulus-cubic" and r["s_max"] == 4096]
    nr = [r for r in rows if r["instance"] == "magic-cubic"
          and r["s_max"] == 4096 and r["verdict"] == "ROBUST"
          and r["e12c_in_ladder"]]
    ck.append(dict(kind="check", name="E17-b S_max=4096 reproduces E1 hybrid "
                   "margins (1e-9) and E12c (not ROBUST one rung above "
                   "r_cert)", passed=bool(max(d) <= TOL and not nr),
                   e1_n=len(d), e1_max_abs=float(max(d)),
                   magic_n_in_ladder=sum(1 for r in rows
                                         if r["instance"] == "magic-cubic"
                                         and r["s_max"] == 4096
                                         and r["e12c_in_ladder"]),
                   magic_n_robust_above_rcert=len(nr)))
    nm = []
    byq = {}
    for r in rows:
        byq.setdefault((r["instance"], r["qid"]), []).append(r)
    for k, rs in byq.items():
        rs = sorted(rs, key=lambda r: r["s_max"])
        for a, b in zip(rs, rs[1:]):
            if b["margin"] < a["margin"] - TOL:
                nm.append(f"{k[0]} {k[1]}: S={a['s_max']} {a['margin']:.6g}"
                          f" -> S={b['s_max']} {b['margin']:.6g}")
    ck.append(dict(kind="check", name="E17-c non-monotone margins (listed, "
                   "not a pass/fail)", passed=True, n_non_monotone=len(nm),
                   list=nm))
    C.write_rows(ID, rows + agg + ck, dict(
        id=ID, caps=list(CAPS), wall_secs=time.perf_counter() - t0,
        workers=WORKERS, command="python experiments/e17_splitcap.py"))
    render(C.read_rows(ID))
    print("[e17] " + ", ".join(f"{c['name'].split(' ')[0]}="
                               f"{'PASS' if c['passed'] else 'FAIL'}"
                               for c in ck), flush=True)
    return 0


def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    L = ["# E17 -- the hybrid split cap S_max (appendix only)\n",
         f"Written {meta['written']}; `{meta['command']}`; wall "
         f"{meta['wall_secs']:.1f} s ({meta['workers']} workers).\n",
         "## Gates\n"]
    for c in [r for r in rows if r["kind"] == "check"]:
        ex = {k: v for k, v in c.items() if k not in ("kind", "name",
                                                       "passed", "list",
                                                       "failures")}
        L.append(f"- **{c['name']}**: {'PASS' if c['passed'] else 'FAIL'} -- "
                 f"{ex}")
        for f in (c.get("list") or c.get("failures") or [])[:20]:
            L.append(f"    - {f}")
    L.append("\n## Per cap\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "agg"], [
        ("instance", "instance", None), ("S_max", "s_max", "d"),
        ("n", "n", "d"), ("robust", "n_robust", "d"),
        ("falsified", "n_falsified", "d"), ("unknown", "n_unknown", "d"),
        ("cap reached", "n_capped", "d"),
        ("fallback coords", "fallback_coords", "d"),
        ("mean margin", "mean_margin", ".4f"),
        ("median s", "median_secs", ".3g"),
        ("median stars", "median_stars", ".0f")]))
    C.write_md(ID, "\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-only", action="store_true")
    sys.exit(main(render_only=ap.parse_args().render_only))
