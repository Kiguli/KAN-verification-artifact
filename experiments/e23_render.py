"""E23 render: ``results/e23_depth_run.jsonl`` -> ``results/e23_depth.{json,md}``.

Per (family, arm, depth, member): N, proved, ceiling (N minus queries with a
re-executed counterexample from any source), timeouts, median end-to-end
seconds (parent-measured, timeouts counted at 60 s), median certified-vs-
attained gap (attained slack minus certified slack; bound members, non-timeout
rows).  Soundness gates are registered in ``GATES`` below (fixed before the
run) and reported pass/fail as measured.
"""

import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import common as C                                               # noqa: E402

ID = "e23_depth"
TOL = 1e-7
T_LIM = 60.0

GATES = {
    "G1_certified_le_attained": "every certified slack <= attained slack + 1e-7 "
                                "(attained: heavy attack / samples+PGD, and every "
                                "re-executed counterexample)",
    "G2_no_proof_with_counterexample": "no PROVED row on a query with a "
                                       "re-executed counterexample",
    "G3_falsified_reexecuted": "every FALSIFIED row carries a re-executed "
                               "violation (own candidate or the attack's)",
    "G4_pwl_le_exact": "degree-1 no-base nets: every native certified slack <= "
                       "the exact star slack + 1e-7 (where star-exact finished "
                       "untruncated)",
    "G5_alpha_ge_crown_info": "alpha / alpha-int certified slack >= crown - 1e-6 "
                              "(informational: both start from the same chord)",
    "G6_no_errors": "no member raised (ERROR rows)",
}

ORDER = ["ibp", "ibp-elide", "crown", "alpha", "alpha-int", "bab",
         "star-approx", "star-hybrid", "star-exact", "lirpa-alpha@exact",
         "lirpa-alpha@4", "abcrown@exact", "abcrown@1", "abcrown@4"]
CONVERTED = ("lirpa", "abcrown")
FAM_LABEL = {"mnist": "MNIST", "cartpole": "cart-pole controller",
             "lorenz": "Lorenz-63 KAN-ODE"}


def _read(tag="run"):
    p = C.RESULTS / f"{ID}_{tag}.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    # last row wins per key (a re-run replaces an earlier one)
    d = {}
    for r in rows:
        d[(r["instance"], r["qid"], r["method"])] = r
    return list(d.values())


def _med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def aggregate(rows):
    att = {(r["instance"], r["qid"]): r for r in rows if r["method"] == "attack"}
    mem = [r for r in rows if r["method"] != "attack"]
    cex = {}
    for k, a in att.items():
        if a.get("violated"):
            cex[k] = "attack"
    for r in mem:
        if r.get("verdict") == "FALSIFIED":
            cex.setdefault((r["instance"], r["qid"]), r["method"])
    nets = {}
    for r in mem:
        nets.setdefault(r["instance"], dict(family=r["family"], arm=r["arm"],
                                            depth=r["depth"]))
    agg = []
    for inst, nm in sorted(nets.items(), key=lambda t: (t[1]["family"],
                                                        t[1]["arm"],
                                                        t[1]["depth"])):
        R = [r for r in mem if r["instance"] == inst]
        qids = sorted({r["qid"] for r in R})
        N = len(qids)
        n_cex = sum((inst, q) in cex for q in qids)
        for m in [x for x in ORDER if any(r["method"] == x for r in R)]:
            M = [r for r in R if r["method"] == m]
            secs = [min(r["secs"], T_LIM) if r["verdict"] != "TIMEOUT"
                    else T_LIM for r in M]
            gaps = []
            for r in M:
                a = att.get((inst, r["qid"]))
                if r.get("slack") is None or a is None or a.get("attained") is None:
                    continue
                if r["verdict"] in ("TIMEOUT", "ERROR"):
                    continue
                gaps.append(a["attained"] - r["slack"])
            props = sorted({r.get("prop") for r in M if r.get("prop")})
            agg.append(dict(
                instance=inst, family=nm["family"], arm=nm["arm"],
                depth=nm["depth"], method=m, n=len(M), n_queries=N,
                ceiling=N - n_cex,
                proved=sum(r["verdict"] == "PROVED" for r in M),
                falsified=sum(r["verdict"] == "FALSIFIED" for r in M),
                unknown=sum(r["verdict"] == "UNKNOWN" for r in M),
                timeout=sum(r["verdict"] == "TIMEOUT" for r in M),
                error=sum(r["verdict"] == "ERROR" for r in M),
                median_secs=_med(secs),
                p90_secs=(float(np.percentile(secs, 90)) if secs else None),
                median_gap=_med(gaps), n_gap=len(gaps),
                median_conv_secs=_med([r.get("conv_secs") for r in M]),
                props=props,
                per_prop={p: dict(
                    n=sum(r.get("prop") == p for r in M),
                    proved=sum(r.get("prop") == p and r["verdict"] == "PROVED"
                               for r in M),
                    ceiling=sum(1 for q in qids if q.startswith(p + "-")
                                and (inst, q) not in cex))
                    for p in props}))
    return agg, att, cex


def gates(rows, att, cex):
    mem = [r for r in rows if r["method"] != "attack"]
    g = {}
    # G1
    bad, n = [], 0
    best_att = {}
    for k, a in att.items():
        if a.get("attained") is not None:
            best_att[k] = a["attained"]
    for r in mem:
        if r.get("slack") is None or r["verdict"] in ("TIMEOUT", "ERROR"):
            continue
        a = best_att.get((r["instance"], r["qid"]))
        if a is None:
            continue
        n += 1
        if r["slack"] > a + TOL:
            bad.append((r["instance"], r["qid"], r["method"], r["slack"], a))
    g["G1_certified_le_attained"] = dict(n_checked=n, n_fail=len(bad),
                                         fails=bad[:10], passed=not bad)
    # G2
    bad = [(r["instance"], r["qid"], r["method"]) for r in mem
           if r["verdict"] == "PROVED" and (r["instance"], r["qid"]) in cex]
    g["G2_no_proof_with_counterexample"] = dict(
        n_proved=sum(r["verdict"] == "PROVED" for r in mem),
        n_cex_queries=len(cex), n_fail=len(bad), fails=bad[:10],
        passed=not bad)
    # G3
    bad = []
    for r in mem:
        if r["verdict"] != "FALSIFIED":
            continue
        src = r.get("witness_source")
        a = att.get((r["instance"], r["qid"]))
        ok = src == "own" or (src == "attack" and a is not None
                              and a.get("violated"))
        if not ok:
            bad.append((r["instance"], r["qid"], r["method"]))
    g["G3_falsified_reexecuted"] = dict(
        n_falsified=sum(r["verdict"] == "FALSIFIED" for r in mem),
        n_fail=len(bad), passed=not bad)
    # G4
    ex = {(r["instance"], r["qid"]): r for r in mem
          if r["method"] == "star-exact" and r["verdict"] != "TIMEOUT"
          and r.get("slack") is not None and not r.get("split_truncated")}
    bad, n = [], 0
    for r in mem:
        k = (r["instance"], r["qid"])
        if k not in ex or r["method"].startswith(CONVERTED) or \
                r["method"] == "star-exact":
            continue
        if r.get("slack") is None or r["verdict"] in ("TIMEOUT", "ERROR"):
            continue
        n += 1
        if r["slack"] > ex[k]["slack"] + TOL:
            bad.append((r["instance"], r["qid"], r["method"], r["slack"],
                        ex[k]["slack"]))
    g["G4_pwl_le_exact"] = dict(n_checked=n, n_exact=len(ex), n_fail=len(bad),
                                fails=bad[:10], passed=not bad)
    # G5
    cr = {(r["instance"], r["qid"]): r["slack"] for r in mem
          if r["method"] == "crown" and r.get("slack") is not None
          and r["verdict"] != "TIMEOUT"}
    worse = []
    for r in mem:
        if r["method"] not in ("alpha", "alpha-int"):
            continue
        k = (r["instance"], r["qid"])
        if k in cr and r.get("slack") is not None and r["verdict"] != "TIMEOUT":
            if r["slack"] < cr[k] - 1e-6:
                worse.append((r["instance"], r["qid"], r["method"],
                              r["slack"] - cr[k]))
    g["G5_alpha_ge_crown_info"] = dict(n_worse=len(worse), worst=sorted(
        worse, key=lambda t: t[3])[:5], passed=None)
    err = [(r["instance"], r["qid"], r["method"], r.get("error"))
           for r in mem if r["verdict"] == "ERROR"]
    g["G6_no_errors"] = dict(n_error=len(err), first=err[:5],
                             passed=not err)
    return g


def _fmt(v, f="{:.2f}"):
    return "--" if v is None else f.format(v)


def scaling(agg):
    """Per family/arm/method: proved fraction of the ceiling, median secs and
    median gap at every depth (the depth-scaling view)."""
    out = []
    keys = sorted({(a["family"], a["arm"], a["method"]) for a in agg})
    for fam, arm, m in keys:
        A = sorted([a for a in agg if (a["family"], a["arm"], a["method"])
                    == (fam, arm, m)], key=lambda a: a["depth"])
        out.append(dict(family=fam, arm=arm, method=m,
                        depths=[a["depth"] for a in A],
                        frac_of_ceiling=[a["proved"] / max(a["ceiling"], 1)
                                         for a in A],
                        median_secs=[a["median_secs"] for a in A],
                        median_gap=[a["median_gap"] for a in A],
                        timeouts=[a["timeout"] for a in A]))
    return out


def render(tag="run"):
    rows = _read(tag)
    agg, att, cex = aggregate(rows)
    g = gates(rows, att, cex)
    sc = scaling(agg)
    meta = dict(id=ID, written=time.strftime("%Y-%m-%d %H:%M:%S"),
                n_rows=len(rows), t_limit=T_LIM, gates_registered=GATES)
    runs_p = C.RESULTS / f"{ID}_{tag}_runs.jsonl"
    if runs_p.exists():
        meta["runs"] = [json.loads(l) for l in runs_p.read_text().splitlines()
                        if l.strip()]
    for extra in ("e23_index", "e23_train"):
        pass
    idx = json.loads((C.ROOT / "benchmarks" / "e23_index.json").read_text())
    payload = dict(meta=meta, gates=g, aggregates=agg, scaling=sc,
                   instances=idx["instances"])
    (C.RESULTS / f"{ID}.json").write_text(json.dumps(payload, indent=1,
                                                     default=float))
    C.write_md(ID, markdown(payload))
    return payload


def markdown(P):
    agg, g = P["aggregates"], P["gates"]
    L = ["# E23 -- depth scaling: native vs converted verification of deep KANs",
         "", f"Written {P['meta']['written']}; {P['meta']['n_rows']} rows.  "
         "`experiments/e23_depth.py` (driver), `experiments/crown_deep.py` "
         "(deep CROWN / alpha-CROWN / beta-CROWN members), "
         "`experiments/e23_train.py` (training), `experiments/e23_export.py` "
         "(release files), `experiments/e23_validate.py` (member validation).",
         "", "Budget: hard **60 s end-to-end** per (query, member), enforced by "
         "the parent process (network load, conversion, initialisation, the "
         "member's own attack and verification all inside the window; a "
         "worker over the limit is killed).  TIMEOUT = not proved.  Every "
         "process uses one thread.", "", "## Networks", "",
         "| instance | widths | params | arm | held-out | queries |",
         "|---|---|---|---|---|---|"]
    for r in P["instances"]:
        if not r.get("included", True):
            L.append(f"| {r['name']} | -- | -- | -- | excluded: {r['reason']} | -- |")
            continue
        ho = (f"acc {r['test']:.4f}" if "test" in r else
              "rel. RMSE " + ", ".join(f"{v:.4f}" for v in r["test_rel_rmse"]))
        L.append(f"| {r['name']} | {r['widths']} | {r['params']:,} | "
                 f"{r['arm']} | {ho} | {r['n_queries']} |")
    L += ["", "## Soundness gates (registered before the run)", ""]
    for k, v in g.items():
        ok = v.get("passed")
        s = "PASS" if ok else ("info" if ok is None else "**FAIL**")
        L.append(f"* **{k}**: {s} -- {GATES[k]}.  " + ", ".join(
            f"{a}={b}" for a, b in v.items() if a != "passed"))
    for fam in ("mnist", "cartpole", "lorenz"):
        A = [a for a in agg if a["family"] == fam]
        if not A:
            continue
        L += ["", f"## {FAM_LABEL[fam]}", "",
              "Cell: proved / ceiling (timeouts); median end-to-end s; median "
              "gap = attained - certified slack (bound members).", ""]
        for arm in ("cubic", "pwl"):
            B = [a for a in A if a["arm"] == arm]
            if not B:
                continue
            depths = sorted({a["depth"] for a in B})
            L += ["", f"### {arm}", "",
                  "| member | " + " | ".join(f"D={d}" for d in depths) + " |",
                  "|---|" + "---|" * len(depths)]
            ms = [m for m in ORDER if any(a["method"] == m for a in B)]
            for m in ms:
                cells = []
                for d in depths:
                    a = [x for x in B if x["depth"] == d and x["method"] == m]
                    if not a:
                        cells.append("--")
                        continue
                    a = a[0]
                    cells.append(f"{a['proved']}/{a['ceiling']} "
                                 f"({a['timeout']}); {_fmt(a['median_secs'], '{:.1f}')}"
                                 f" s; {_fmt(a['median_gap'], '{:.3g}')}")
                L.append(f"| {m} | " + " | ".join(cells) + " |")
            L.append("")
            L.append("(cell = proved/ceiling (timeouts); median s; "
                     "median gap)")
            if fam != "mnist":
                L += ["", "Per property (proved / ceiling):", "",
                      "| member | " + " | ".join(
                          f"D={d} {p}" for d in depths
                          for p in B[0]["props"]) + " |",
                      "|---|" + "---|" * (len(depths) * len(B[0]["props"]))]
                for m in ms:
                    cells = []
                    for d in depths:
                        a = [x for x in B if x["depth"] == d
                             and x["method"] == m]
                        for p in B[0]["props"]:
                            if not a or p not in a[0]["per_prop"]:
                                cells.append("--")
                            else:
                                pp = a[0]["per_prop"][p]
                                cells.append(f"{pp['proved']}/{pp['ceiling']}")
                    L.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    render(sys.argv[1] if len(sys.argv) > 1 else "run")
