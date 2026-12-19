"""E20 render: results/e20_budget_runs.jsonl -> results/e20_budget.{json,md}.

Reads only recorded rows (E20 runs, E15/E18/E19 published rows, benchmark
property files); never re-measures.
"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import bench_v2 as BV                                            # noqa: E402
import e20_budget as E20                                         # noqa: E402

RES = E20.RES
BUDGET = E20.BUDGET
PROVED = ("ROBUST", "PROVED")
TOL_BOUND = 1e-9
SMALL_PWL = ["e1-annulus-pwl", "cs5-moons-pwl", "cs5b-tab4-pwl", "magic-pwl",
             "drybean-pwl", "wdbc-pwl", "cs1-barrier-pwl", "cs1-ctrl-pwl",
             "cs3-lv-pwl", "cs4-feynman-pwl"]
SMALL_CUB = [n.replace("-pwl", "-cubic") for n in SMALL_PWL]
BIG_CUB = ["mnist-d1-cubic", "fashion-fckan-cubic", "mnist-depth2-cubic"]

ROWS = [("annulus", "Annulus"), ("moons", "Two-moons"), ("gauss4", "Gaussian-4"),
        ("uci", "UCI x3"), ("mnist-d1", "MNIST"), ("fashion", "Fashion-MNIST"),
        ("mnist-d2", "MNIST, depth 2"), ("pendulum", "CS1 barrier"),
        ("pykan", "CS2 enclosure"), ("lv", "CS3 Euler step"),
        ("feynman", "CS4 range")]
ROBUST_ROWS = {"annulus", "moons", "gauss4", "uci", "mnist-d1", "fashion",
               "mnist-d2"}

LABEL = {"star-exact": "star-set exact", "star-hybrid": "star-set hybrid",
         "star-approx": "star-set approx", "ibp": "IBP",
         "ibp-elide": "IBP+elide", "crown": "CROWN (plain)",
         "crown-best": "CROWN (best of plain/elided)",
         "exact-milp": "exact MILP", "pwa-milp-K4": "PWA-MILP K=4",
         "pwa-opt-K4": "PWA-MILP K=4, optimized allocation (E21 dp-opt-relu; "
                       "added 2026-11-10)",
         "alpha-crown": "alpha-CROWN (native)",
         "bab-beta-crown": "beta-CROWN (native, i: as published)",
         "bab-beta-crown-anytime": "beta-CROWN (native, ii: anytime, NEW)",
         "relu-ibp": "conv. IBP", "relu-crown": "conv. CROWN",
         "relu-astar": "ReLU triangle star", "relu-star": "ReLU exact star",
         "relu-milp": "conv. big-M MILP", "lirpa-crown": "auto_LiRPA CROWN",
         "lirpa-alpha": "alpha-CROWN (released)",
         "abcrown": "alpha,beta-CROWN (released)",
         "abcrown-anytime": "alpha,beta-CROWN (released, bab/timeout = "
                            "remaining budget)"}
SHORT = {"star-exact": "exact", "star-hybrid": "hybrid",
         "star-approx": "approx", "ibp": "IBP", "ibp-elide": "IBP+el",
         "crown": "CROWN", "crown-best": "CR.best", "exact-milp": "MILP",
         "pwa-milp-K4": "PWA4", "pwa-opt-K4": "PWA4opt",
         "alpha-crown": "alpha", "bab-beta-crown":
         "beta(i)", "bab-beta-crown-anytime": "beta(ii)"}


def _f(v):
    return E20._f(v)


def _jl(path):
    out = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


# ============================================================ inputs

def load_inputs():
    runs = _jl(E20.RUNS)
    last = {}
    for r in runs:
        last[(r["instance"], r["qi"], r["member"], r.get("s"))] = r
    e15 = json.loads((RES / "e15_matrix.json").read_text())["rows"]
    e19 = json.loads((RES / "e19_native_crown.json").read_text())["rows"]
    e18 = json.loads((RES / "e18_relu_compare.json").read_text())
    meta18 = e18["meta"]
    e18 = e18["rows"]
    inst = {}
    for name in BV.INSTANCES:
        net, spec, arrays = BV.load(name)
        if spec["type"] == "cls":
            qs = BV.robust_queries(spec, arrays)
            inst[name] = dict(kind="robust", qids=[q["qid"] for q in qs],
                              label=[q["label"] for q in qs],
                              true=[q["true_label"] for q in qs])
        else:
            bs = BV.box_queries(spec)
            inst[name] = dict(kind="box", qids=[b["qid"] for b in bs],
                              rule=[b["rule"] for b in bs])
    return dict(runs=runs, last=last, e15=e15, e19=e19, e18=e18,
                meta18=meta18, inst=inst)


def published_maps(I):
    pub = {}            # (instance, qid, member) -> row  (native, Table 2)
    for r in I["e15"]:
        if r["kind"] in ("query", "box") and r["member"] != "attack":
            pub[(r["instance"], r["qid"], r["member"])] = r
    for r in I["e19"]:
        if r["kind"] in ("query", "box"):
            pub[(r["instance"], r["qid"], r["member"])] = r
    pub18 = {}          # (instance, qid, member-with-@s) -> row
    for r in I["e18"]:
        if r["kind"] in ("query", "box"):
            pub18[(r["instance"], r["qid"], r.get("side"), r["member"])] = r
    att, samp, fq = {}, {}, set()
    for r in I["e15"]:
        if r["kind"] == "query" and r["member"] == "attack":
            att[(r["instance"], r["qid"])] = r["attack_margin"]
        if r["kind"] == "box" and r.get("samp") and \
                (r["instance"], r["qid"]) not in samp:
            samp[(r["instance"], r["qid"])] = r["samp"]
        if r["kind"] in ("query", "box") and r["verdict"] == "FALSIFIED" and \
                r.get("cex_confirmed"):
            fq.add((r["instance"], r["qid"]))
    pooled = {r["instance"]: r["pooled_f"] for r in I["e15"]
              if r["kind"] == "pooled_f"}
    return pub, pub18, att, samp, fq, pooled


# ============================================================ scoring

def depth2_literal_prefix(I):
    """Measured literal conversion time per s on depth-2 MNIST."""
    lit = defaultdict(list)
    for r in I["runs"]:
        if r["instance"] == "mnist-depth2-cubic" and r["env"] == "relu" and \
                r.get("conv") == "literal" and r.get("prefix_secs") is not None:
            lit[r["s"]].append(float(r["prefix_secs"]))
    return {s: min(v) for s, v in lit.items()}


def score(r, lit2):
    """Strict and amortised outcome of one E20 row."""
    v = r.get("verdict")
    own = r.get("own_secs")
    pre = r.get("prefix_secs")
    if r.get("env") == "relu" and r["instance"] == "mnist-depth2-cubic" and \
            r.get("conv") == "cached":
        charged = max(float(pre or 0.0), lit2.get(r["s"], np.inf))
    else:
        charged = pre
    strict = None if (own is None or charged is None) else charged + own
    killed = bool(r.get("killed"))
    s_ok = (not killed) and strict is not None and strict <= BUDGET
    a_ok = (not killed) and own is not None and own <= BUDGET
    n = max(1, int(r.get("n_net") or 1))
    amort = None if own is None else own + float(charged or 0.0) / n
    return dict(strict_secs=strict, charged_prefix=charged,
                strict_verdict=(v if s_ok else "TIMEOUT"),
                amort_verdict=(v if a_ok else "TIMEOUT"), amort_secs=amort,
                strict_proved=bool(s_ok and v in PROVED),
                amort_proved=bool(a_ok and v in PROVED),
                timeout=not s_ok, killed=killed)


def width_ratio(cert, samp):
    if not cert or not samp:
        return None
    return float(np.mean([(cert[k][1] - cert[k][0])
                          / max(samp[k][1] - samp[k][0], 1e-12)
                          for k in cert]))


# ============================================================ tables

def table2_members(arm, robust):
    if arm == "pwl":
        core = ["star-exact", "star-approx", "ibp-elide" if robust else "ibp",
                "bab-beta-crown", "exact-milp"]
    else:
        core = ["star-hybrid", "star-approx", "ibp-elide" if robust else "ibp",
                "bab-beta-crown", "pwa-milp-K4"]
    extra = (["ibp"] if robust else []) + ["crown"] + \
        (["crown-best"] if robust else []) + \
        ["alpha-crown", "bab-beta-crown-anytime"] + \
        (["pwa-opt-K4"] if arm != "pwl" else [])
    return core, extra


def group_instances(group, arm):
    return [n for n in BV.INSTANCES if BV.group_of(n) == group and
            BV.task_arm(n)[1] == arm]


def aggregate(I, pubm):
    pub, pub18, att, samp, fq, pooled = pubm
    lit2 = depth2_literal_prefix(I)
    last = I["last"]
    cells = []
    for g, gname in ROWS:
        for arm in ("pwl", "cubic"):
            names = group_instances(g, arm)
            if not names:
                continue
            robust = g in ROBUST_ROWS
            core, extra = table2_members(arm, robust)
            n_tot = sum(len(I["inst"][n]["qids"]) for n in names)
            F = sum(pooled.get(n, 0) for n in names)
            for m in core + extra:
                if names[0] in ("mnist-d1-pwl", "mnist-d1-cubic",
                                "fashion-fckan-cubic", "mnist-depth2-cubic") \
                        and m in ("star-exact", "star-hybrid", "exact-milp",
                                  "pwa-milp-K4", "pwa-opt-K4"):
                    continue
                c = dict(row=g, row_name=gname, arm=arm, member=m,
                         n=n_tot, F=F, ceiling=(None if g == "pykan"
                                                 else n_tot - F),
                         core=m in core)
                pub_p = 0
                pub_n = 0
                st_p = am_p = n_run = n_to = n_kill = n_err = 0
                secs, asecs, wr_pub, wr_st = [], [], [], []
                br = defaultdict(list)
                for n in names:
                    for qi, qid in enumerate(I["inst"][n]["qids"]):
                        pr = pub.get((n, qid, m))
                        if pr is not None:
                            pub_n += 1
                            pub_p += pr["verdict"] in PROVED
                            if g == "pykan":
                                wr_pub.append(pr.get("width_ratio"))
                        r = last.get((n, qi, m, None))
                        if r is None:
                            continue
                        n_run += 1
                        sc = score(r, lit2)
                        if r.get("verdict") == "ERROR":
                            n_err += 1
                        st_p += sc["strict_proved"]
                        am_p += sc["amort_proved"]
                        n_to += sc["timeout"]
                        n_kill += sc["killed"]
                        if sc["strict_secs"] is not None:
                            secs.append(sc["strict_secs"])
                        if sc["amort_secs"] is not None:
                            asecs.append(sc["amort_secs"])
                        for k, v in (r.get("stages") or {}).items():
                            br[k].append(v)
                        br["load+build"].append(r.get("prefix_secs") or 0.0)
                        if g == "pykan" and not sc["timeout"]:
                            w = width_ratio(r.get("cert"),
                                            samp.get((n, qid)))
                            if w is not None:
                                wr_st.append(w)
                c.update(pub_proved=(pub_p if pub_n else None),
                         pub_n=pub_n, n_run=n_run, strict_proved=st_p,
                         amort_proved=am_p, n_timeout=n_to, n_killed=n_kill,
                         n_error=n_err,
                         median_strict_secs=_f(np.median(secs)) if secs
                         else None,
                         max_strict_secs=_f(np.max(secs)) if secs else None,
                         median_amort_secs=_f(np.median(asecs)) if asecs
                         else None,
                         breakdown_median={k: _f(np.median(v))
                                           for k, v in br.items()},
                         breakdown_mean={k: _f(np.mean(v))
                                         for k, v in br.items()})
                if g == "pykan":
                    wp = [w for w in wr_pub if w is not None]
                    c.update(pub_mean_wr=_f(np.mean(wp)) if wp else None,
                             strict_mean_wr=_f(np.mean(wr_st)) if wr_st
                             else None, strict_n_wr=len(wr_st))
                cells.append(c)
    return cells


def certified_accuracy(I, pubm):
    """Per robustness row and member: certified robustness of the prediction
    (proved) and certified accuracy (proved AND prediction == true label),
    from the published verdicts and from the E20 strict verdicts."""
    pub = pubm[0]
    fq = pubm[4]
    lit2 = depth2_literal_prefix(I)
    out = []
    for g, gname in ROWS:
        if g not in ROBUST_ROWS:
            continue
        for arm in ("pwl", "cubic"):
            names = group_instances(g, arm)
            if not names:
                continue
            core, extra = table2_members(arm, True)
            n_tot = n_corr = ceil_rob = ceil_acc = 0
            for n in names:
                d = I["inst"][n]
                for qi, qid in enumerate(d["qids"]):
                    n_tot += 1
                    corr = d["label"][qi] == d["true"][qi]
                    n_corr += corr
                    if (n, qid) not in fq:
                        ceil_rob += 1
                        ceil_acc += corr
            for m in core + extra:
                if names[0] in ("mnist-d1-pwl", "mnist-d1-cubic",
                                "fashion-fckan-cubic", "mnist-depth2-cubic") \
                        and m in ("star-exact", "star-hybrid", "exact-milp",
                                  "pwa-milp-K4", "pwa-opt-K4"):
                    continue
                pr = pa = sr = sa = 0
                have_pub = False
                for n in names:
                    d = I["inst"][n]
                    for qi, qid in enumerate(d["qids"]):
                        corr = d["label"][qi] == d["true"][qi]
                        p = pub.get((n, qid, m))
                        if p is not None:
                            have_pub = True
                            if p["verdict"] in PROVED:
                                pr += 1
                                pa += corr
                        r = I["last"].get((n, qi, m, None))
                        if r is not None and score(r, lit2)["strict_proved"]:
                            sr += 1
                            sa += corr
                out.append(dict(row=g, row_name=gname, arm=arm, member=m,
                                n=n_tot, n_correct=n_corr,
                                ceiling_robust=ceil_rob,
                                ceiling_accuracy=ceil_acc,
                                pub_cert_robust=pr if have_pub else None,
                                pub_cert_acc=pa if have_pub else None,
                                strict_cert_robust=sr, strict_cert_acc=sa))
    return out


def relu_paired(I, pubm):
    """The E18 comparison on its 898 paired queries: native members (E20
    runs on the paired queries) and converted methods, published vs strict."""
    pub, pub18 = pubm[0], pubm[1]
    lit2 = depth2_literal_prefix(I)
    subsets = I["meta18"]["subsets"]
    groups = [("deg1 <=30", SMALL_PWL), ("deg3 <=30", SMALL_CUB),
              ("MNIST pwl", ["mnist-d1-pwl"]), ("MNIST", ["mnist-d1-cubic"]),
              ("Fashion", ["fashion-fckan-cubic"]),
              ("MNIST d2", ["mnist-depth2-cubic"])]
    nat_members = {"pwl": ["ibp", "crown", "star-approx", "star-exact",
                           "exact-milp", "alpha-crown", "bab-beta-crown",
                           "bab-beta-crown-anytime"],
                   "cubic": ["ibp", "crown", "star-approx", "star-hybrid",
                             "pwa-milp-K4", "alpha-crown", "bab-beta-crown",
                             "bab-beta-crown-anytime"]}
    relu_m = ["relu-ibp", "relu-crown", "relu-astar", "relu-star",
              "relu-milp", "lirpa-crown", "lirpa-alpha", "abcrown",
              "abcrown-anytime"]
    out = []
    for gname, names in groups:
        arm = BV.task_arm(names[0])[1]
        big = names[0] in ("mnist-d1-pwl",) + tuple(BIG_CUB)
        qset = []
        for n in names:
            for qi in subsets[n]["selected"]:
                qset.append((n, qi, I["inst"][n]["qids"][qi]))
        nq = len(qset)
        res = dict(group=gname, arm=arm, n=nq, native={}, relu={})
        union = dict(pub_nat=set(), st_nat=set(), pub_rel=set(), st_rel=set())
        nm = list(nat_members[arm])
        if big:
            nm = ["ibp", "crown", "star-approx", "alpha-crown",
                  "bab-beta-crown", "bab-beta-crown-anytime"] + \
                (["star-exact-784"] if arm == "pwl" else [])
        for m in nm:
            pp = sp = n_to = 0
            have = False
            for n, qi, qid in qset:
                pm = m
                if m == "star-exact-784":
                    p = pub18.get((n, qid, "kan", "star-exact"))
                else:
                    p = pub.get((n, qid, pm))
                if p is not None:
                    have = True
                    if p["verdict"] in PROVED:
                        pp += 1
                        if "anytime" not in m:
                            union["pub_nat"].add((n, qid))
                r = I["last"].get((n, qi, m, None))
                if r is not None:
                    sc = score(r, lit2)
                    sp += sc["strict_proved"]
                    n_to += sc["timeout"]
                    if sc["strict_proved"] and "anytime" not in m:
                        union["st_nat"].add((n, qid))
            res["native"][m] = dict(pub=pp if have else None, strict=sp,
                                    n_timeout=n_to)
        for m in relu_m:
            s_vals = [None] if arm == "pwl" else ([1, 4] if big else
                                                  [1, 2, 4, 8])
            per_s = {}
            for s in s_vals:
                tag = m if s is None else f"{m}@s{s}"
                pp = sp = ap = n_to = n_run = 0
                have = False
                for n, qi, qid in qset:
                    p = pub18.get((n, qid, "relu", tag))
                    if p is not None:
                        have = True
                        if p["verdict"] in PROVED:
                            pp += 1
                            if "anytime" not in m:
                                union["pub_rel"].add((n, qid))
                    r = I["last"].get((n, qi, m, s))
                    if r is not None:
                        n_run += 1
                        sc = score(r, lit2)
                        sp += sc["strict_proved"]
                        ap += sc["amort_proved"]
                        n_to += sc["timeout"]
                        if sc["strict_proved"] and "anytime" not in m:
                            union["st_rel"].add((n, qid))
                if n_run or have:
                    per_s[str(s)] = dict(pub=pp if have else None, strict=sp,
                                         amort=ap, n_timeout=n_to,
                                         n_run=n_run)
            if per_s:
                best_pub = max([v["pub"] for v in per_s.values()
                                if v["pub"] is not None], default=None)
                best_st = max(v["strict"] for v in per_s.values())
                best_am = max(v["amort"] for v in per_s.values())
                res["relu"][m] = dict(per_s=per_s, best_pub=best_pub,
                                      best_strict=best_st, best_amort=best_am)
        res["union"] = {k: len(v) for k, v in union.items()}
        out.append(res)
    return out


# ============================================================ checks

def checks(I, pubm, cells, cacc):
    pub, pub18, att, samp, fq, pooled = pubm
    lit2 = depth2_literal_prefix(I)
    last = I["last"]
    out = []
    # C1 budget
    bad, late = [], []
    for r in last.values():
        sc = score(r, lit2)
        if sc["strict_verdict"] != "TIMEOUT" and \
                (sc["strict_secs"] is None or sc["strict_secs"] > BUDGET):
            bad.append((r["instance"], r["qi"], r["member"], r.get("s")))
        if r.get("killed") and r.get("kill_late") is not None and \
                r["kill_late"] > 2.0:
            late.append((r["instance"], r["qi"], r["member"], r.get("s"),
                         r["kill_late"]))
    kl = [r["kill_late"] for r in last.values()
          if r.get("killed") and r.get("kill_late") is not None]
    out.append(dict(id="C1 budget", passed=not bad and not late,
                    n_over_scored=len(bad), n_late_kill=len(late),
                    max_kill_late=_f(max(kl)) if kl else None,
                    n_killed=len(kl), examples=bad[:5] + late[:5]))
    # C2 reproduction
    diffs, bdiffs, n_cmp, n_bcmp = [], [], 0, 0
    clock_dep = {"bab-beta-crown", "relu-star", "relu-milp", "relu-astar",
                 "abcrown", "pwa-milp-K4"}
    vmap = {"TIMEOUT-INTERNAL": "TIMEOUT"}
    for (n, qi, m, s), r in last.items():
        if r.get("killed") or r.get("verdict") in (None, "ERROR"):
            continue
        if "anytime" in m:
            continue
        qid = I["inst"][n]["qids"][qi]
        if r["env"] == "relu":
            tag = m if s is None else f"{m}@s{s}"
            p = pub18.get((n, qid, "relu", tag))
        elif m == "star-exact-784":
            p = pub18.get((n, qid, "kan", "star-exact"))
        else:
            p = pub.get((n, qid, m))
        if p is None:
            continue
        n_cmp += 1
        v1 = vmap.get(r["verdict"], r["verdict"])
        v0 = vmap.get(p["verdict"], p["verdict"])
        if v1 != v0:
            diffs.append(dict(instance=n, qid=qid, member=m, s=s, e20=v1,
                              published=v0,
                              pub_secs=_f(p.get("secs")),
                              pub_timed_out=p.get("timed_out"),
                              e20_own=_f(r.get("own_secs")),
                              e20_internal=r.get("timed_out_internal")))
        b1, b0 = r.get("bound"), p.get("bound")
        if b1 is not None and b0 is not None:
            n_bcmp += 1
            d = abs(float(b1) - float(b0)) / max(1.0, abs(float(b0)))
            if d > TOL_BOUND:
                bdiffs.append(dict(instance=n, qid=qid, member=m, s=s,
                                   rel=d, clock_dependent=m in clock_dep))
    det_b = [d for d in bdiffs if not d["clock_dependent"]]
    det_v = [d for d in diffs if d["member"] not in clock_dep]
    out.append(dict(id="C2 reproduction", passed=not det_v and not det_b,
                    n_verdicts_compared=n_cmp, n_verdict_diffs=len(diffs),
                    n_verdict_diffs_deterministic=len(det_v),
                    n_bounds_compared=n_bcmp, n_bound_diffs=len(bdiffs),
                    n_bound_diffs_deterministic=len(det_b),
                    verdict_diffs=diffs[:60],
                    bound_diffs_by_member=dict(Counter(d["member"]
                                                       for d in bdiffs)),
                    max_bound_diff_deterministic=_f(max(
                        [d["rel"] for d in det_b], default=0.0)),
                    bound_diffs_deterministic=det_b[:20]))
    # C3 soundness
    unsound = []
    n_b = 0
    for (n, qi, m, s), r in last.items():
        qid = I["inst"][n]["qids"][qi]
        if I["inst"][n]["kind"] == "robust":
            b = r.get("bound")
            a = att.get((n, qid))
            if b is not None and a is not None:
                n_b += 1
                if float(b) > float(a) + 1e-6:
                    unsound.append(dict(instance=n, qid=qid, member=m, s=s,
                                        bound=b, attack=a))
        else:
            cert, sp = r.get("cert"), samp.get((n, qid))
            if cert and sp:
                n_b += 1
                for k in cert:
                    if cert[k][0] > sp[k][0] + 1e-7 or \
                            cert[k][1] < sp[k][1] - 1e-7:
                        unsound.append(dict(instance=n, qid=qid, member=m,
                                            s=s, cert=cert[k], samp=sp[k]))
                        break
    out.append(dict(id="C3 soundness", passed=not unsound, n_bounds=n_b,
                    n_unsound=len(unsound), unsound=unsound[:20]))
    # C4 counterexamples
    unconf = [(k, r.get("witness_source")) for k, r in last.items()
              if r.get("verdict") == "FALSIFIED" and not r.get("cex_confirmed")]
    n_f = sum(r.get("verdict") == "FALSIFIED" for r in last.values())
    out.append(dict(id="C4 counterexamples", passed=not unconf, n_falsified=n_f,
                    n_unconfirmed=len(unconf), examples=unconf[:10]))
    # C5 consistency (E20 rows and the published rows)
    st = defaultdict(set)
    for (n, qi, m, s), r in last.items():
        v = r.get("verdict")
        if v in PROVED:
            st[(n, qi)].add("P")
        elif v == "FALSIFIED" and r.get("cex_confirmed"):
            st[(n, qi)].add("F")
    for n, d in I["inst"].items():
        for qi, qid in enumerate(d["qids"]):
            if (n, qid) in fq:
                st[(n, qi)].add("F")
    conf = [k for k, v in st.items() if v == {"P", "F"}]
    out.append(dict(id="C5 consistency", passed=not conf, n_conflicts=len(conf),
                    examples=conf[:10]))
    # C6 workers
    wl = _jl(E20.WLOG)
    ready = [w for w in wl if w.get("ev") == "ready"]
    thr_ok = all(w.get("torch_threads") == 1 and w.get("omp") == "1" and
                 w.get("mkl") == "1" and w.get("openblas") == "1"
                 for w in ready)
    ld = _jl(E20.LOAD)
    mx = max([x.get("n_e20_workers", 0) for x in ld], default=None)
    runs_w = [w.get("workers") for w in wl if w.get("ev") == "run"]
    out.append(dict(id="C6 workers",
                    passed=bool(thr_ok and (mx is None or mx <= 8) and
                                all(x <= 8 for x in runs_w)),
                    n_worker_starts=len(ready), one_thread_each=thr_ok,
                    max_workers_seen_by_sampler=mx, run_workers=runs_w))
    # C7 amortised >= strict
    bad7 = [(c["row"], c["arm"], c["member"]) for c in cells
            if c["amort_proved"] < c["strict_proved"]]
    out.append(dict(id="C7 amortised", passed=not bad7, violations=bad7))
    # C8 certified accuracy
    bad8 = []
    for c in cacc:
        for a, b in (("pub_cert_acc", "pub_cert_robust"),
                     ("strict_cert_acc", "strict_cert_robust")):
            if c[a] is None:
                continue
            if c[a] > c[b]:
                bad8.append((c["row"], c["arm"], c["member"], a))
            if c["row"] in ("mnist-d1", "fashion", "mnist-d2") and c[a] != c[b]:
                bad8.append((c["row"], c["arm"], c["member"], a, "neq"))
    out.append(dict(id="C8 certified accuracy", passed=not bad8,
                    violations=bad8))
    # C9 coverage
    planned = set()
    for j in E20.plan():
        for m in j["members"]:
            planned.add((j["name"], j["qi"], m, j.get("s")))
    have = set(last)
    missing = planned - have
    errs = [dict(key=k, error=(r.get("error") or "")[:200])
            for k, r in last.items() if r.get("verdict") == "ERROR"]
    by_phase = Counter()
    jp = {}
    for j in E20.plan():
        for m in j["members"]:
            jp[(j["name"], j["qi"], m, j.get("s"))] = j["phase"]
    for k in missing:
        by_phase[jp[k]] += 1
    out.append(dict(id="C9 coverage", passed=not missing and not errs,
                    n_planned=len(planned), n_scored=len(planned & have),
                    n_missing=len(missing),
                    missing_by_phase=dict(by_phase), n_error=len(errs),
                    errors=errs[:20]))
    # C10 load
    fr = [x for x in ld if x.get("n_foreign_python", 0) > 0]
    out.append(dict(id="C10 machine load", passed=bool(ld), n_samples=len(ld),
                    frac_samples_foreign=_f(len(fr) / len(ld)) if ld else None,
                    note="informational: foreign processes are disclosed"))
    return out


def load_summary():
    ld = _jl(E20.LOAD)
    if not ld:
        return None
    cpu = [x["cpu_percent"] for x in ld if "cpu_percent" in x]
    fo = [x.get("n_foreign_python", 0) for x in ld]
    mine = [x.get("n_e20_workers", 0) for x in ld]
    names = Counter()
    for x in ld:
        for f in x.get("foreign", []):
            names[f.split("\\")[-1][:60]] += 1
    return dict(n_samples=len(ld), first=ld[0]["t"], last=ld[-1]["t"],
                cpu_percent_mean=_f(np.mean(cpu)), cpu_percent_max=_f(max(cpu)),
                cpu_percent_median=_f(np.median(cpu)),
                load_cores_mean=_f(np.mean([x.get("load_cores", 0)
                                            for x in ld])),
                foreign_python_mean=_f(np.mean(fo)),
                foreign_python_max=int(max(fo)),
                frac_samples_with_foreign=_f(np.mean([f > 0 for f in fo])),
                e20_workers_max=int(max(mine)),
                e20_workers_mean=_f(np.mean(mine)),
                foreign_cmd_top=names.most_common(8))


def compute_summary(I):
    wl = _jl(E20.WLOG)
    runs = [w for w in wl if w.get("ev") == "run"]
    ready = [w for w in wl if w.get("ev") == "ready"]
    # core-seconds: every job's prefix once + every method's own time
    jobs = {}
    own = 0.0
    for r in I["runs"]:
        if r.get("own_secs") is not None:
            own += float(r["own_secs"])
        key = (r["pid"], r["wall_start"])
        if r.get("prefix_secs") is not None:
            jobs[key] = float(r["prefix_secs"])
    pre = sum(jobs.values())
    return dict(wall_secs_runs=_f(sum(w["wall_secs"] for w in runs)),
                n_runs=len(runs), core_secs_methods=_f(own),
                core_secs_prefixes=_f(pre), core_secs_total=_f(own + pre),
                n_worker_starts=len(ready),
                worker_import_secs_median={
                    e: _f(np.median([w["import_secs"] for w in ready
                                     if w["env"] == e]))
                    for e in ("native", "relu")
                    if any(w["env"] == e for w in ready)},
                worker_warmup_secs_median={
                    e: _f(np.median([w["warmup_secs"] for w in ready
                                     if w["env"] == e]))
                    for e in ("native", "relu")
                    if any(w["env"] == e for w in ready)},
                n_rows=len(I["runs"]), n_scored=len(I["last"]),
                n_killed=sum(bool(r.get("killed")) for r in I["last"].values()))


def panel_c(I, pubm):
    """Fig. 2(c): the 120 degree-3 annulus queries (E10 / E19 panel c) --
    median per-query time and proved count, published vs E20 strict."""
    pub = pubm[0]
    lit2 = depth2_literal_prefix(I)
    pc = json.loads((RES / "e19_panel_c_timing.json").read_text())["rows"]
    qids = sorted({r["qid"] for r in pc if r["kind"] == "query"})
    pcs = {(r["member"], r["qid"]): r["secs"] for r in pc
           if r["kind"] == "query"}
    n = "e1-annulus-cubic"
    qi_of = {q: i for i, q in enumerate(I["inst"][n]["qids"])}
    out = {}
    for m in ("star-hybrid", "star-approx", "ibp", "crown", "alpha-crown",
              "bab-beta-crown", "bab-beta-crown-anytime"):
        st, pr, sp, ps = [], 0, 0, []
        for q in qids:
            r = I["last"].get((n, qi_of[q], m, None))
            if r is not None:
                sc = score(r, lit2)
                if sc["strict_secs"] is not None:
                    st.append(sc["strict_secs"])
                sp += sc["strict_proved"]
            p = pub.get((n, q, m))
            if p is not None:
                pr += p["verdict"] in PROVED
            if (m, q) in pcs:
                ps.append(pcs[(m, q)])
        out[m] = dict(n=len(qids), pub_proved=pr, strict_proved=sp,
                      median_strict_ms=_f(1e3 * np.median(st)) if st else None,
                      median_panel_c_ms=_f(1e3 * np.median(ps)) if ps
                      else None)
    return out


# ============================================================ ranking

def rankings(cells):
    out = []
    for g, gname in ROWS:
        if g == "pykan":
            continue
        for arm in ("pwl", "cubic"):
            cs = [c for c in cells if c["row"] == g and c["arm"] == arm and
                  c["member"] not in ("crown",) or
                  (c["row"] == g and c["arm"] == arm and
                   c["member"] == "crown" and g not in ROBUST_ROWS)]
            cs = [c for c in cs if c["row"] == g and c["arm"] == arm]
            if not cs:
                continue
            ceil = cs[0]["ceiling"]

            def order(key):
                vals = [(c[key], c["member"]) for c in cs
                        if c[key] is not None and
                        c["member"] != "bab-beta-crown-anytime"
                        or (key == "strict_proved" and c[key] is not None)]
                vals = sorted(vals, key=lambda t: (-t[0], t[1]))
                return [dict(member=m, proved=v) for v, m in vals]
            pub_o = order("pub_proved")
            st_o = order("strict_proved")
            out.append(dict(
                row=g, row_name=gname, arm=arm, ceiling=ceil,
                pub_order=pub_o, strict_order=st_o,
                pub_at_ceiling=[x["member"] for x in pub_o
                                if x["proved"] == ceil],
                strict_at_ceiling=[x["member"] for x in st_o
                                   if x["proved"] == ceil],
                pub_best=[x["member"] for x in pub_o
                          if pub_o and x["proved"] == pub_o[0]["proved"]],
                strict_best=[x["member"] for x in st_o
                             if st_o and x["proved"] == st_o[0]["proved"]]))
    return out


# ============================================================ render

def _cell(c):
    if c["row"] == "pykan":
        p = c.get("pub_mean_wr")
        s = c.get("strict_mean_wr")
        to = c["n_timeout"]
        return (f"{p:.2f}" if p is not None else "-") + " -> " + \
            (f"{s:.2f}" if s is not None else "-") + \
            (f" ({to} TO)" if to else "")
    p = c["pub_proved"]
    s = c["strict_proved"] if c["n_run"] else None
    txt = f"{p if p is not None else '-'} -> " + \
        (f"{s}" if s is not None else "not run")
    if c["n_run"] and c["n_run"] < c["n"]:
        txt += f" [{c['n_run']}/{c['n']} run]"
    if c["n_timeout"]:
        txt += f" ({c['n_timeout']} TO)"
    if c["ceiling"] is not None and s is not None and s == c["ceiling"]:
        txt = f"**{txt}**"
    return txt


def render():
    I = load_inputs()
    pubm = published_maps(I)
    cells = aggregate(I, pubm)
    cacc = certified_accuracy(I, pubm)
    paired = relu_paired(I, pubm)
    ranks = rankings(cells)
    pc = panel_c(I, pubm)
    chk = checks(I, pubm, cells, cacc)
    load = load_summary()
    comp = compute_summary(I)
    lit2 = depth2_literal_prefix(I)
    reg = json.loads(E20.REG.read_text()) if E20.REG.exists() else None
    payload = dict(meta=dict(
        id=E20.ID, budget_secs=BUDGET, registered=reg,
        written=__import__("time").strftime("%Y-%m-%d %H:%M"),
        depth2_literal_conversion_secs={str(k): v for k, v in lit2.items()},
        load=load, compute=comp,
        protocol=("strict: prefix (load [+ conversion]) + own run <= 60 s on "
                  "the parent's clock, killed from outside; amortised: own "
                  "run <= 60 s, time = own + prefix / #queries of the "
                  "network")),
        cells=cells, certified_accuracy=cacc, paired=paired, rankings=ranks,
        panel_c=pc,
        checks=chk)
    outdir = Path(os.environ["E20_PILOT"]) if os.environ.get("E20_PILOT")         else RES
    (outdir / f"{E20.ID}.json").write_text(json.dumps(payload, indent=1,
                                                      default=_f))
    (outdir / f"{E20.ID}.md").write_text(render_md(payload),
                                         encoding="utf-8")
    print(f"wrote results/{E20.ID}.json and .md")
    for c in chk:
        print(c["id"], "PASS" if c["passed"] else "FAIL")
    return payload


def render_md(P):
    L = []
    m = P["meta"]
    L.append("# E20 -- one strict end-to-end budget for every method\n")
    L.append("Budget: **60 s per (method, query), end to end** (load of the "
             "released files, conversion, model build, attack, alpha-CROWN "
             "initialisation, verification), on the parent's clock, worker "
             "killed from outside. Over-limit = TIMEOUT = not proved, native "
             "and converted alike. Cells: `published -> E20 strict` "
             "(TO: strict timeouts); bold: at the ceiling (# - F) under the "
             "strict budget.\n")
    L.append("## Table 2 under the strict budget\n")
    L.append("| Row | arm | # | ceiling | " + " | ".join(
        ["exact/hybrid", "approx", "IBP(+el.)", "beta-CROWN (i)",
         "MILP/PWA", "CROWN", "CR.best", "alpha-CROWN",
         "beta-CROWN (ii, NEW)", "PWA opt. (added)"]) + " |")
    L.append("|" + "---|" * 14)
    for g, gname in ROWS:
        for arm in ("pwl", "cubic"):
            cs = {c["member"]: c for c in P["cells"]
                  if c["row"] == g and c["arm"] == arm}
            if not cs:
                continue
            c0 = next(iter(cs.values()))
            ib = "ibp-elide" if g in ROBUST_ROWS else "ibp"
            cols = [("star-exact" if arm == "pwl" else "star-hybrid"),
                    "star-approx", ib, "bab-beta-crown",
                    ("exact-milp" if arm == "pwl" else "pwa-milp-K4"),
                    "crown", "crown-best", "alpha-crown",
                    "bab-beta-crown-anytime", "pwa-opt-K4"]
            L.append(f"| {gname} | {arm} | {c0['n']} | "
                     f"{c0['ceiling'] if c0['ceiling'] is not None else '-'} "
                     "| " + " | ".join(_cell(cs[k]) if k in cs else "x"
                                       for k in cols) + " |")
    L.append("")
    L.append("## Ranking and ceiling-reaching members per row\n")
    for r in P["rankings"]:
        def fmt(o):
            return ", ".join(f"{SHORT.get(x['member'], x['member'])} "
                             f"{x['proved']}" for x in o)
        L.append(f"- **{r['row_name']} ({r['arm']}, ceiling "
                 f"{r['ceiling']})** published: {fmt(r['pub_order'])}; "
                 f"strict: {fmt(r['strict_order'])}. At ceiling: published "
                 f"{[SHORT.get(x, x) for x in r['pub_at_ceiling']]}, strict "
                 f"{[SHORT.get(x, x) for x in r['strict_at_ceiling']]}.")
    L.append("")
    L.append("## Time breakdown (medians, s) on the 784-input rows\n")
    L.append("| row | member | strict median | max | load+build | attack/"
             "sample | crown | bab | verify | TO |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in P["cells"]:
        if c["row"] not in ("mnist-d1", "fashion", "mnist-d2"):
            continue
        b = c["breakdown_median"]

        def g_(k):
            v = b.get(k)
            return "-" if v is None else f"{v:.2f}"
        ms = c["median_strict_secs"]
        mx = c["max_strict_secs"]
        L.append(f"| {c['row_name']} {c['arm']} | {SHORT.get(c['member'])} | "
                 f"{'-' if ms is None else f'{ms:.2f}'} | "
                 f"{'-' if mx is None else f'{mx:.1f}'} | {g_('load+build')} | "
                 f"{g_('attack') if 'attack' in b else g_('sample')} | "
                 f"{g_('crown')} | {g_('bab')} | {g_('verify')} | "
                 f"{c['n_timeout']} |")
    L.append("")
    L.append("## E18 paired comparison (proved; published -> strict)\n")
    for p in P["paired"]:
        L.append(f"**{p['group']}** ({p['n']} queries)  ")
        nat = "; ".join(f"{SHORT.get(k, k)} {v['pub']}->{v['strict']}"
                        + (f" ({v['n_timeout']} TO)" if v['n_timeout'] else "")
                        for k, v in p["native"].items())
        L.append(f"native: {nat}  ")
        rel = "; ".join(
            f"{k} best-s {v['best_pub']}->{v['best_strict']} (amort. "
            f"{v['best_amort']})" for k, v in p["relu"].items())
        L.append(f"converted: {rel}  ")
        u = p["union"]
        L.append(f"union native {u['pub_nat']}->{u['st_nat']}, converted "
                 f"{u['pub_rel']}->{u['st_rel']}\n")
    L.append("## Fig. 2(c) query set (120 degree-3 annulus queries)\n")
    for k, v in P["panel_c"].items():
        L.append(f"- {SHORT.get(k, k)}: proved {v['pub_proved']} -> "
                 f"{v['strict_proved']}; median {v['median_panel_c_ms']} ms "
                 f"(E19 panel-c re-run, member call only) vs "
                 f"{v['median_strict_ms']} ms end to end (E20)")
    L.append("")
    L.append("## Certified robustness of the prediction vs certified "
             "accuracy\n")
    L.append("cert. rob. = proved; cert. acc. = proved and prediction = true "
             "label (labels from the property files).\n")
    L.append("| row | arm | # | correct | member | published rob. / acc. | "
             "strict rob. / acc. | ceiling rob. / acc. |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in P["certified_accuracy"]:
        L.append(f"| {c['row_name']} | {c['arm']} | {c['n']} | "
                 f"{c['n_correct']} | {SHORT.get(c['member'])} | "
                 f"{c['pub_cert_robust']} / {c['pub_cert_acc']} | "
                 f"{c['strict_cert_robust']} / {c['strict_cert_acc']} | "
                 f"{c['ceiling_robust']} / {c['ceiling_accuracy']} |")
    L.append("")
    L.append("## Checks (registered before the run)\n")
    for c in P["checks"]:
        d = {k: v for k, v in c.items() if k not in ("id", "passed")}
        L.append(f"- **{c['id']}: {'PASS' if c['passed'] else 'FAIL'}** "
                 f"`{json.dumps(d, default=_f)[:900]}`")
    L.append("")
    L.append("## Machine load and compute\n")
    L.append(f"load: `{json.dumps(m['load'], default=_f)}`\n")
    L.append(f"compute: `{json.dumps(m['compute'], default=_f)}`\n")
    L.append(f"depth-2 literal conversion seconds per s: "
             f"`{m['depth2_literal_conversion_secs']}`\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    render()
