"""E19 render: aggregate the alpha-CROWN / BaB rows, run the soundness gates
against E15, and write ``results/e19_native_crown.{json,md}``.

Reads only: ``results/e19_native_crown_{alpha,bab}.jsonl`` (+ ``_runs``) and
``results/e15_matrix.json``; the networks are loaded from ``benchmarks/`` to
re-execute every stored counterexample once more.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402

ID = "e19_native_crown"
RES = C.RESULTS
TOL = 1e-9
PROVED = ("ROBUST", "PROVED")
GROUPS = [("annulus", "annulus"), ("moons", "moons"), ("gauss4", "gauss4"),
          ("uci", "UCI (wdbc, magic, drybean)"), ("mnist-d1", "MNIST [784,10]"),
          ("fashion", "Fashion [784,10]"), ("mnist-d2", "MNIST [784,16,10]"),
          ("pendulum", "CS1 barrier + controller"), ("lv", "CS3 KAN-ODE"),
          ("feynman", "CS4 Feynman"), ("pykan", "CS2 pykan enclosure")]


def _read_jsonl(p):
    if not p.exists():
        return []
    rows = {}
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r["instance"], r["qid"], r["member"])] = r
    return list(rows.values())


def _runs(stage):
    p = RES / f"{ID}_{stage}_runs.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def e15_index():
    d = json.loads((RES / "e15_matrix.json").read_text())
    q, agg, pooled = {}, {}, {}
    for r in d["rows"]:
        if r["kind"] in ("query", "box"):
            q[(r["instance"], r["qid"], r["member"])] = r
        elif r["kind"] == "agg":
            agg[(r["instance"], r["member"])] = r
        elif r["kind"] == "pooled_f":
            pooled[r["instance"]] = r
    return q, agg, pooled


def aggregate(rows):
    by = {}
    for r in rows:
        by.setdefault((r["instance"], r["member"]), []).append(r)
    out = []
    for (inst, mb), rs in sorted(by.items()):
        secs = [r["secs"] for r in rs if r.get("secs") is not None]
        a = dict(kind="agg", instance=inst, group=rs[0]["group"],
                 arm=rs[0]["arm"], member=mb, n=len(rs),
                 n_proved=sum(r["verdict"] in PROVED for r in rs),
                 n_falsified=sum(r["verdict"] == "FALSIFIED" for r in rs),
                 n_unknown=sum(r["verdict"] == "UNKNOWN" for r in rs),
                 n_enclosed=sum(r["verdict"] == "ENCLOSED" for r in rs),
                 median_secs=float(np.median(secs)) if secs else None,
                 mean_secs=float(np.mean(secs)) if secs else None,
                 max_secs=float(np.max(secs)) if secs else None,
                 total_secs=float(np.sum(secs)) if secs else None,
                 timing="E19, parallel load")
        wr = [r["width_ratio"] for r in rs if r.get("width_ratio") is not None]
        if wr:
            a["mean_width_ratio"] = float(np.mean(wr))
        if any("timed_out" in r for r in rs):
            a["n_timed_out"] = int(sum(bool(r.get("timed_out")) for r in rs))
            a["timed_out_qids"] = [r["qid"] for r in rs if r.get("timed_out")]
        if rs[0]["kind"] == "query":
            g = [r["attack_margin"] - r["bound"] for r in rs
                 if r.get("bound") is not None and r.get("attack_margin")
                 is not None]
            a["median_gap_to_attack"] = float(np.median(g)) if g else None
        out.append(a)
    return out


def gates(rows, e15q):
    nets = {}

    def net_of(name):
        if name not in nets:
            nets[name] = BV.load(name)
        return nets[name]

    G = {}
    # (a) no certified bound above the attack / sampled value
    fa, na = [], 0
    for r in rows:
        if r["kind"] == "query":
            if r.get("bound") is None:
                continue
            na += 1
            e = e15q.get((r["instance"], r["qid"], "attack"))
            am_e15 = None if e is None else e.get("attack_margin")
            lim = r["attack_margin"] if am_e15 is None else min(
                r["attack_margin"], am_e15)
            if r["bound"] > lim + TOL:
                fa.append(dict(instance=r["instance"], qid=r["qid"],
                               member=r["member"], bound=r["bound"],
                               attack=lim))
        else:
            na += 1
            if not r["box_sound"]:
                fa.append(dict(instance=r["instance"], qid=r["qid"],
                               member=r["member"], cert=r["cert"],
                               samp=r["samp"]))
            e = e15q.get((r["instance"], r["qid"], "attack"))
            if e is not None:
                for k, (slo, shi) in e["samp"].items():
                    clo, chi = r["cert"][k]
                    if clo > slo + TOL or chi < shi - TOL:
                        fa.append(dict(instance=r["instance"], qid=r["qid"],
                                       member=r["member"], vs="e15 samples",
                                       cert=r["cert"], samp=e["samp"]))
    G["a_bound_le_attack_or_samples"] = dict(n_checked=na, n_fail=len(fa),
                                             failures=fa[:50],
                                             passed=not fa)
    # (b) no ROBUST/PROVED where an exact member (or any E15 member) holds a
    # re-executed counterexample on the same query
    fb, nb, nb_exact = [], 0, 0
    for r in rows:
        if r["verdict"] not in PROVED:
            continue
        nb += 1
        cexs = []
        for m in ("star-exact", "exact-milp", "star-hybrid", "star-approx",
                  "crown-best", "ibp-elide", "attack", "pwa-milp-K4"):
            e = e15q.get((r["instance"], r["qid"], m))
            if e is not None and e["verdict"] == "FALSIFIED" and \
                    e.get("cex_confirmed"):
                cexs.append(m)
        if r["arm"] == "pwl":
            nb_exact += 1
        if cexs:
            fb.append(dict(instance=r["instance"], qid=r["qid"],
                           member=r["member"], e15_cex_members=cexs))
    G["b_no_proof_against_e15_counterexample"] = dict(
        n_proved_checked=nb, n_pwl_checked=nb_exact, n_fail=len(fb),
        failures=fb[:50], passed=not fb)
    # (c) alpha >= chord CROWN (E15 crown-best / crown) per query
    fc, nc, n_ow = [], 0, 0
    for r in rows:
        if r["member"] != "alpha-crown":
            continue
        n_ow += int(r.get("n_obj_opt_worse", 0) > 0)
        if r["kind"] == "query":
            e = e15q.get((r["instance"], r["qid"], "crown-best"))
            if e is None or e.get("bound") is None:
                continue
            nc += 1
            if r["bound"] < e["bound"] - TOL:
                fc.append(dict(instance=r["instance"], qid=r["qid"],
                               alpha=r["bound"], crown_best=e["bound"]))
        else:
            e = e15q.get((r["instance"], r["qid"], "crown"))
            if e is None:
                continue
            nc += 1
            if r["rule"] == "enclosure":
                bad = r["bound"] > e["bound"] + TOL        # bound = width
            else:
                bad = r["bound"] < e["bound"] - TOL
            if bad:
                fc.append(dict(instance=r["instance"], qid=r["qid"],
                               alpha=r["bound"], crown=e["bound"]))
    G["c_alpha_ge_crown"] = dict(n_checked=nc, n_fail=len(fc),
                                 failures=fc[:50], passed=not fc,
                                 n_queries_optimised_below_chord_before_keep_best=n_ow)
    # BaB never below alpha in verdict
    alpha_v = {(r["instance"], r["qid"]): r["verdict"] for r in rows
               if r["member"] == "alpha-crown"}
    fcb = [dict(instance=r["instance"], qid=r["qid"], bab=r["verdict"],
                alpha=alpha_v.get((r["instance"], r["qid"])))
           for r in rows if r["member"] == "bab-beta-crown"
           and alpha_v.get((r["instance"], r["qid"])) in PROVED
           and r["verdict"] not in PROVED]
    G["c2_bab_proves_every_alpha_proof"] = dict(n_fail=len(fcb),
                                                failures=fcb[:50],
                                                passed=not fcb)
    # (d) every FALSIFIED carries a counterexample re-executed on the network
    fd, nd, n_rex = [], 0, 0
    for r in rows:
        if r["verdict"] != "FALSIFIED":
            continue
        nd += 1
        if not r.get("cex_confirmed"):
            fd.append(dict(instance=r["instance"], qid=r["qid"],
                           member=r["member"], why="cex_confirmed not True"))
            continue
        if r.get("cex") is not None and r["kind"] == "query":
            net, spec, arrays = net_of(r["instance"])
            q = [qq for qq in BV.robust_queries(spec, arrays)
                 if qq["qid"] == r["qid"]][0]
            x = np.asarray(r["cex"], float)
            ok = bool(np.all(x >= q["lo"] - 1e-12) and np.all(x <= q["hi"] + 1e-12)
                      and int(net.predict(x[None, :])[0]) != q["label"])
            n_rex += 1
            if not ok:
                fd.append(dict(instance=r["instance"], qid=r["qid"],
                               member=r["member"], why="re-execution failed"))
    G["d_falsified_have_reexecuted_cex"] = dict(
        n_falsified=nd, n_reexecuted_at_render=n_rex, n_fail=len(fd),
        failures=fd[:50], passed=not fd)
    return G


def table(aggs, e15agg, e15pooled):
    A = {(a["instance"], a["member"]): a for a in aggs}
    out = []
    for g, gname in GROUPS:
        insts = [n for n in BV.INSTANCES if BV.group_of(n) == g]
        for arm in ("pwl", "cubic"):
            ii = [n for n in insts if BV.task_arm(n)[1] == arm]
            if not ii:
                continue
            enc = g == "pykan"
            row = dict(kind="table", group=g, group_name=gname, arm=arm,
                       instances=ii)
            N = sum(e15pooled[n]["n"] for n in ii)
            row["N"] = N
            if not enc:
                row["pooled_F_e15"] = sum(e15pooled[n]["pooled_f"] for n in ii)
                row["ceiling"] = N - row["pooled_F_e15"]
            cols = [("star-exact", "star-exact"), ("star-hybrid", "star-hybrid"),
                    ("star-approx", "star-approx"), ("exact-milp", "exact-milp")]
            crown = "crown" if enc or g in ("pendulum", "lv", "feynman") \
                else "crown-best"
            cols.append(("crown-best", crown))
            for key, mb in cols:
                ag = [e15agg.get((n, mb)) for n in ii]
                if any(a is None for a in ag):
                    row[key] = None
                    continue
                row[key] = (float(np.mean([a["mean_width_ratio"] for a in ag]))
                            if enc else sum(a["n_proved"] for a in ag))
                row[key + "_median_secs"] = float(np.median(
                    [a["median_secs"] for a in ag if a.get("median_secs")
                     is not None])) if not enc or True else None
            for key in ("alpha-crown", "bab-beta-crown"):
                ag = [A.get((n, key)) for n in ii]
                if any(a is None for a in ag):
                    row[key] = None
                    row[key + "_n_done"] = sum(a["n"] for a in ag if a)
                    continue
                if enc:
                    row[key] = float(np.mean([a["mean_width_ratio"] for a in ag]))
                else:
                    row[key] = sum(a["n_proved"] for a in ag)
                    row[key + "_F"] = sum(a["n_falsified"] for a in ag)
                    row[key + "_U"] = sum(a["n_unknown"] for a in ag)
                row[key + "_n_done"] = sum(a["n"] for a in ag)
                row[key + "_median_secs"] = float(np.median(
                    [a["median_secs"] for a in ag]))
                row[key + "_max_secs"] = float(np.max(
                    [a["max_secs"] for a in ag]))
                if key == "bab-beta-crown":
                    row[key + "_timed_out"] = sum(a.get("n_timed_out", 0)
                                                  for a in ag)
            out.append(row)
    return out


def _fmt(v, enc=False):
    if v is None:
        return "--"
    if enc:
        return f"{v:.3f}"
    return str(v)


def render():
    e15q, e15agg, e15pooled = e15_index()
    rows = (_read_jsonl(RES / f"{ID}_alpha.jsonl")
            + _read_jsonl(RES / f"{ID}_bab.jsonl"))
    aggs = aggregate(rows)
    G = gates(rows, e15q)
    ap = RES / f"{ID}_audit.json"
    if ap.exists():
        au = json.loads(ap.read_text())
        G["e_exact_agreement_pwl"] = au["exact_agreement"]
        G["f_heavy_attack_on_new_proofs"] = au["heavy_attack_new_proofs"]
        G["g_smallest_certified_margin"] = dict(
            passed=all(v["n_below_1e_9"] == 0
                       for v in au["smallest_certified_margin"].values()),
            **{k.replace("-", "_"): v for k, v in
               au["smallest_certified_margin"].items()})
    T = table(aggs, e15agg, e15pooled)
    runs = dict(alpha=_runs("alpha"), bab=_runs("bab"))
    meta = dict(id=ID, written=time.strftime("%Y-%m-%d %H:%M:%S"),
                members={
                    "alpha-crown": "experiments/alpha_crown_member.py: native "
                    "alpha-CROWN for KANs (separate lower/upper slopes per "
                    "edge, sign-dependent backward substitution, Adam on the "
                    "sampled bound, 100 steps, lr 0.1, decay 0.98; every "
                    "reported offset recomputed by kanverify.relax."
                    "certified_range at the final slopes; best of chord-init "
                    "and optimised certified bound per objective; final layer "
                    "via combined (elided) edges; intermediate = per-edge IBP "
                    "box, exact at depth <= 2)",
                    "bab-beta-crown": "experiments/beta_crown_member.py: "
                    "best-first BaB on input and hidden node ranges (knot "
                    "split points, midpoint fallback), each subdomain bounded "
                    "by alpha-crown (20 steps, 100 at the root) with beta "
                    "multipliers >= 0 on hidden split constraints; intermediate "
                    "bounds not re-optimised under splits; 60 s per query"},
                runs=runs, gates={k: v["passed"] for k, v in G.items()})
    payload = dict(meta=meta, rows=rows + aggs + T
                   + [dict(kind="gate", name=k, **v) for k, v in G.items()])
    (RES / f"{ID}.json").write_text(json.dumps(payload, indent=1))
    # ---------------------------------------------------------------- md
    L = [f"# E19 -- native alpha-CROWN and BaB (beta-CROWN-style) for KANs",
         "", f"Written {meta['written']}.  Rows: "
         f"{sum(1 for r in rows if r['member'] == 'alpha-crown')} alpha-crown, "
         f"{sum(1 for r in rows if r['member'] == 'bab-beta-crown')} "
         "bab-beta-crown.", ""]
    L += ["## Members", ""]
    for k, v in meta["members"].items():
        L.append(f"* `{k}` -- {v}")
    L += ["", "## Soundness gates", ""]
    for k, v in G.items():
        extra = {kk: vv for kk, vv in v.items() if kk not in ("failures",)}
        L.append(f"* **{k}**: {'PASS' if v['passed'] else 'FAIL'} -- "
                 + ", ".join(f"{kk}={vv}" for kk, vv in extra.items()
                             if kk != "passed"))
        for f in v.get("failures", [])[:10]:
            L.append(f"    * {f}")
    L += ["", "## Table 2 comparison (proved counts; CS2 = mean certified/"
          "sampled width ratio)", "",
          "| row | arm | N | ceiling (N - pooled F) | star exact/hybrid | "
          "star approx | CROWN-best (E15) | alpha-CROWN | BaB+beta | "
          "BaB unknown (timeouts) | alpha med s | BaB med s | BaB max s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T:
        enc = r["group"] == "pykan"
        ex = r.get("star-exact") if r["arm"] == "pwl" else r.get("star-hybrid")
        L.append(
            f"| {r['group_name']} | {r['arm']} | {r['N']} | "
            f"{_fmt(r.get('ceiling'))} | {_fmt(ex, enc)} | "
            f"{_fmt(r.get('star-approx'), enc)} | "
            f"{_fmt(r.get('crown-best'), enc)} | "
            f"{_fmt(r.get('alpha-crown'), enc)} | "
            f"{_fmt(r.get('bab-beta-crown'), enc)}"
            f"{'' if r.get('bab-beta-crown') is not None or not r.get('bab-beta-crown_n_done') else ' (partial ' + str(r['bab-beta-crown_n_done']) + ')'} | "
            f"{_fmt(r.get('bab-beta-crown_U'))} "
            f"({_fmt(r.get('bab-beta-crown_timed_out'))}) | "
            f"{_fmt(None if r.get('alpha-crown_median_secs') is None else round(r['alpha-crown_median_secs'], 3))} | "
            f"{_fmt(None if r.get('bab-beta-crown_median_secs') is None else round(r['bab-beta-crown_median_secs'], 3))} | "
            f"{_fmt(None if r.get('bab-beta-crown_max_secs') is None else round(r['bab-beta-crown_max_secs'], 1))} |")
    L += ["", "## Per-instance aggregates", "",
          "| instance | member | n | proved | falsified | unknown | "
          "median s | max s | timeouts | width ratio |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in aggs:
        L.append(f"| {a['instance']} | {a['member']} | {a['n']} | "
                 f"{a['n_proved']} | {a['n_falsified']} | {a['n_unknown']} | "
                 f"{a['median_secs']:.3f} | {a['max_secs']:.2f} | "
                 f"{a.get('n_timed_out', '--')} | "
                 f"{a.get('mean_width_ratio', float('nan')):.4f} |")
    L += ["", "## Runs", ""]
    for st, rs in runs.items():
        for r in rs:
            L.append(f"* {st}: {r['n_tasks']} tasks, {r['workers']} workers, "
                     f"wall {r['wall_secs']:.0f} s, core {r['core_secs']:.0f} s, "
                     f"finished {r['finished']}, quick={r['quick']}")
    (RES / f"{ID}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:80]))


if __name__ == "__main__":
    render()
