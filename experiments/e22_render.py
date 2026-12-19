"""E22 -- aggregation and rendering of the rigorous validation
(``results/e22_validate.json`` and ``results/e22_validate.md``).

Reads only cached rows: ``results/e22_validate_rows.jsonl`` (<= 30 inputs),
``results/e22_validate_rows_784.jsonl`` (784-input sample),
``results/e22_validate_preflight.json`` (V1, V2),
``results/e22_validate_revisit.json`` (E2 floor revisit), and the recorded
E15/E19 rows for the MILP / PWA-MILP verdicts and the recorded enclosures.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import bench_v2 as BV
import common as C

RES = C.RESULTS
ID = "e22_validate"

GROUP_ORDER = ["annulus", "moons", "gauss4", "uci", "mnist-d1", "fashion",
               "mnist-d2", "pendulum", "pykan", "lv", "feynman"]
GROUP_NAME = {"annulus": "Annulus", "moons": "Two-moons", "gauss4": "Gaussian-4",
              "uci": "UCI x3", "mnist-d1": "MNIST", "fashion": "Fashion-MNIST",
              "mnist-d2": "MNIST, depth 2", "pendulum": "CS1 barrier",
              "pykan": "CS2 enclosure", "lv": "CS3 Euler step",
              "feynman": "CS4 range"}
COLS_T2 = {"pwl": [("exact", "star-exact"), ("approx", "star-approx"),
                   ("IBP", "ibp*"), ("CROWN(beta)", "bab-beta-crown"),
                   ("MILP", "exact-milp")],
           "cubic": [("hybrid", "star-hybrid"), ("approx", "star-approx"),
                     ("IBP", "ibp*"), ("CROWN(beta)", "bab-beta-crown"),
                     ("PWA-MILP", "pwa-milp-K4")]}
COLS_NC = [("CROWN", "crown*"), ("alpha-CROWN", "alpha-crown"),
           ("beta-CROWN", "bab-beta-crown")]
PROVED = ("ROBUST", "PROVED")

# ------------------------------------------------------------------ audit
AUDIT = [
    dict(item="Robust verdict, star-set modes",
         rule="ROBUST iff the minimum over output stars and rival classes of the "
              "HiGHS LP value is > 0 (strict, no tolerance)",
         where="kanverify/verify.py:139"),
    dict(item="Robust verdict, IBP / CROWN / alpha / PWA-MILP (E13/E15/E19)",
         rule="ROBUST iff float bound > 0 (strict, no tolerance)",
         where="experiments/e15_matrix.py:162; e13_crown.py:252; "
               "e19_native_crown.py:99"),
    dict(item="Robust verdict, exact MILP",
         rule="ROBUST iff the HiGHS MIP dual bound > 0 for every rival class",
         where="experiments/e15_matrix.py:244"),
    dict(item="beta-CROWN leaf closure",
         rule="objective closed iff certified float bound > 0 (strict rules) "
              "or >= 0 (non-strict rules); an empty IBP-intersect-split hidden "
              "box closes the leaf as infeasible (float comparison)",
         where="experiments/beta_crown_member.py:179; "
               "alpha_crown_member.py:272"),
    dict(item="Box properties",
         rule="P1 sup y < thr and R2 inf S0 > thr strict; P2 inf y > thr strict; "
              "P3/V1 |y| <= thr non-strict; R1 S in T non-strict; "
              "Q1 enclosure reported, no verdict",
         where="experiments/e15_matrix.py:340-362"),
    dict(item="Falsified",
         rule="a candidate counts only if net.predict (float argmax) differs "
              "from the label, i.e. a float margin <= 0 (ties count)",
         where="experiments/e15_matrix.py:132; kanverify/kan.py:154"),
    dict(item="Lipschitz sampling",
         rule="n = clip(ceil(L (u-l) / (2 tol)), 8, 8192) samples, tol = 1e-10; "
              "margin L (u-l) / (2n) added in float64; the clip binds on wide "
              "intervals, so the margin is then up to ~1e-4",
         where="kanverify/relax.py:89-114"),
    dict(item="SiLU Lipschitz constant",
         rule="SILU_LIP = 1.1 (> sup|silu'| ~ 1.09984), asserted, not proved",
         where="kanverify/relax.py:63"),
    dict(item="Per-cell power basis",
         rule="Vandermonde solve at Chebyshev nodes, accepted if the relative "
              "residual at check points <= 1e-8; the residual is not added to "
              "any bound",
         where="kanverify/spline.py:98-158"),
    dict(item="Exact affine short-circuit",
         rule="a degree-1 no-base edge on one piece uses the float coefficients "
              "with zero margin (off_lo == off_hi bit for bit)",
         where="kanverify/reach.py:139; kanverify/relax.py:171"),
    dict(item="Knot-boundary snapping",
         rule="a split constraint within 1e-12 of the star's own bound is "
              "dropped and the relaxation range falls back to the star bound",
         where="kanverify/reach.py:61, 229-243"),
    dict(item="Region emptiness",
         rule="a region star is dropped iff HiGHS reports the LP infeasible "
              "(status 2, model status Infeasible); no Farkas certificate",
         where="kanverify/reach.py:248; kanverify/star.py:132; lpstatus.py:82"),
    dict(item="LP solver",
         rule="scipy linprog(method='highs', presolve=True), HiGHS default "
              "tolerances (primal/dual feasibility 1e-7); the LP value is "
              "used as the bound with no safe-bound correction",
         where="kanverify/star.py:37, 117-121"),
    dict(item="MILP solver",
         rule="scipy milp (HiGHS) defaults: mip_rel_gap 1e-4, "
              "mip_feasibility_tolerance 1e-6; big-M encoding with SLACK 1e-6 "
              "and BIG_Y 1e4; box properties widened by 1e-12",
         where="experiments/e6_milp.py:77-78, 256; e15_matrix.py:86"),
    dict(item="PWA-MILP",
         rule="node limit 1,000 (10-30 inputs) or 60 s; a capped solve reports "
              "the HiGHS dual bound; per-edge errors by certified_range",
         where="experiments/e15_matrix.py:83-84, 136-155; "
               "e10_competitors.py:310"),
    dict(item="alpha/beta-CROWN",
         rule="slopes optimised in PyTorch float64 on 48-point grids "
              "(heuristic only); the reported bound recomputes every offset by "
              "certified_range; beta >= 0 projected",
         where="experiments/alpha_crown_member.py:74, 380-424"),
    dict(item="beta-CROWN branching",
         rule="knot split point must lie 1e-9*w inside the range; ranges "
              "narrower than 1e-12 are not split",
         where="experiments/beta_crown_member.py:66, 201-211"),
    dict(item="Floating point in the bounds",
         rule="every sum, product, Horner evaluation, exp and the margin "
              "itself is round-to-nearest float64; no directed rounding",
         where="kanverify/relax.py:52-54 (documented)"),
]


def _load_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _rec_rows():
    out = {}
    for path in (RES / "e15_matrix.json", RES / "e19_native_crown.json"):
        for r in json.loads(path.read_text())["rows"]:
            if r.get("kind") in ("query", "box"):
                out[(r["instance"], r["qid"], r["member"])] = r
    return out


def _mem(member, kind):
    if member == "ibp*":
        return "ibp-elide" if kind == "query" else "ibp"
    if member == "crown*":
        return "crown-best" if kind == "query" else "crown"
    return member


def _cert_opt(cf, cr):
    """Float optimism of an enclosure: how far the float ends lie inside the
    rigorous ends (> 0: float too tight)."""
    return max(max(cf[k][0] - cr[k][0], cr[k][1] - cf[k][1]) for k in cr)


def _contains(outer, inner):
    return all(outer[k][0] <= inner[k][0] and outer[k][1] >= inner[k][1]
               for k in inner)


def render():
    rows = [r for r in _load_jsonl(RES / "e22_validate_rows.jsonl")]
    big = [r for r in _load_jsonl(RES / "e22_validate_rows_784.jsonl")]
    pre = json.loads((RES / "e22_validate_preflight.json").read_text())
    rev_p = RES / "e22_validate_revisit.json"
    rev = json.loads(rev_p.read_text()) if rev_p.exists() else None
    rec = _rec_rows()
    errors = [r for r in rows + big if r.get("kind") == "error"]
    allr = [r for r in rows + big if r.get("kind") in ("query", "box")]
    by = {(r["instance"], r["qid"], r["member"]): r for r in allr}

    # ------------------------------------------ per member and Table-2 row
    summ = defaultdict(lambda: dict(n=0, n_proved_rec=0, n_validated=0,
                                    n_new_r=0, min_valid_margin=None,
                                    max_abs_diff=0.0, max_float_opt=-np.inf,
                                    fails=[], secs=0.0, secs_rec=0.0))
    for r in allr:
        m = r["member"]
        if m == "pooled-cex":
            continue
        key = (r["group"], r["arm"], m, "784" if r in big else "<=30")
        s = summ[key]
        s["n"] += 1
        enc = r.get("rule") == "enclosure"
        rr = rec.get((r["instance"], r["qid"], m), {})
        prec = (r.get("verdict_rec") in PROVED) or (enc and rr.get("box_sound",
                                                                   True))
        s["n_proved_rec"] += int(prec)
        if r.get("secs") is not None:
            s["secs"] += r["secs"]
        if rr.get("secs") is not None:
            s["secs_rec"] += rr["secs"]
        ok = bool(prec and r["proves_r"])
        s["n_validated"] += int(ok)
        s["n_new_r"] += int((not prec) and r["proves_r"])
        if prec and not r["proves_r"]:
            s["fails"].append(dict(instance=r["instance"], qid=r["qid"],
                                   bound_rec=r.get("bound_rec"),
                                   bound_r=r.get("bound_r"),
                                   rig_fails=r.get("rig_fails")))
        if r["kind"] == "query":
            br, bf = r.get("bound_r"), r.get("bound_rec")
            if ok and br is not None:
                s["min_valid_margin"] = (br if s["min_valid_margin"] is None
                                         else min(s["min_valid_margin"], br))
            if br is not None and bf is not None and np.isfinite(br) \
                    and np.isfinite(bf) and (prec or bf > -1e300):
                s["max_abs_diff"] = max(s["max_abs_diff"], abs(bf - br))
                s["max_float_opt"] = max(s["max_float_opt"], bf - br)
        else:
            if enc:
                s.setdefault("wr_r", []).append(r["width_ratio_r"])
                s.setdefault("wr_rec", []).append(rr.get("width_ratio",
                                                         np.nan))
            cf = rr.get("cert")
            cr = r.get("cert_r")
            if cf and cr:
                d = max(max(abs(cf[k][0] - cr[k][0]), abs(cf[k][1] - cr[k][1]))
                        for k in cr)
                s["max_abs_diff"] = max(s["max_abs_diff"], d)
                s["max_float_opt"] = max(s["max_float_opt"], _cert_opt(cf, cr))
            if ok and r.get("bound_r") is not None and not enc:
                s["min_valid_margin"] = (r["bound_r"] if s["min_valid_margin"]
                                         is None else min(s["min_valid_margin"],
                                                          r["bound_r"]))

    # ------------------------------------------- MILP / PWA via independent
    milp_v = defaultdict(lambda: dict(n=0, n_proved_rec=0, n_validated=0,
                                      fails=[], corrected=[]))
    indep = {"exact-milp": ["star-exact"],
             "pwa-milp-K4": ["star-hybrid", "bab-beta-crown", "alpha-crown"]}
    insts = sorted({r["instance"] for r in rows})
    for (inst, qid, m), rr in rec.items():
        if m not in indep or inst not in insts:
            continue
        g = BV.group_of(inst)
        arm = BV.task_arm(inst)[1]
        s = milp_v[(g, arm, m)]
        s["n"] += 1
        enc = rr.get("rule") == "enclosure"
        if enc:
            prec = True
            ok = False
            cands = [by.get((inst, qid, o)) for o in indep[m]]
            cands = [c for c in cands if c is not None]
            for c in cands:
                if _contains(rr["cert"], c["cert_r"]):
                    ok = True
            if not ok and cands:
                c = cands[0]
                hull = {k: [min(rr["cert"][k][0], c["cert_r"][k][0]),
                            max(rr["cert"][k][1], c["cert_r"][k][1])]
                        for k in rr["cert"]}
                s["corrected"].append(dict(qid=qid, cert=rr["cert"],
                                           cert_r_indep=c["cert_r"],
                                           corrected=hull))
        else:
            prec = rr.get("verdict") in PROVED
            ok = prec and any(by.get((inst, qid, o), {}).get("proves_r")
                              for o in indep[m])
        s["n_proved_rec"] += int(prec)
        s["n_validated"] += int(ok)
        if prec and not ok and not enc:
            s["fails"].append(dict(instance=inst, qid=qid,
                                   bound=rr.get("bound")))
        if rr.get("kind") == "box" and not enc and prec and not ok:
            pass
        # boxes: also check that the MILP enclosure contains the independent
        # rigorous enclosure (the LV box of app:checks item (iv))
        if rr.get("kind") == "box" and not enc and m == "exact-milp":
            c = by.get((inst, qid, "star-exact"))
            if c is not None and not _contains(rr["cert"], c["cert_r"]):
                hull = {k: [min(rr["cert"][k][0], c["cert_r"][k][0]),
                            max(rr["cert"][k][1], c["cert_r"][k][1])]
                        for k in rr["cert"]}
                s["corrected"].append(dict(qid=qid, instance=inst,
                                           cert=rr["cert"],
                                           cert_r_star_exact=c["cert_r"],
                                           samp_r=c.get("samp_r"),
                                           corrected=hull,
                                           verdict_corrected_proves=bool(
                                               c.get("proves_r"))))

    # ------------------------------------------------ pooled F (validated)
    pooled_rec = defaultdict(bool)
    for (inst, qid, m), rr in rec.items():
        if rr.get("kind") == "query" and rr.get("verdict") == "FALSIFIED":
            pooled_rec[(inst, qid)] = True
    fcount = defaultdict(lambda: dict(n=0, f_rec=0, f_r=0, unconfirmed=[]))
    for r in rows + big:
        if r.get("member") != "pooled-cex":
            continue
        key = (r["group"], r["arm"], "784" if r in big else "<=30")
        s = fcount[key]
        s["n"] += 1
        fr = pooled_rec[(r["instance"], r["qid"])]
        s["f_rec"] += int(fr)
        s["f_r"] += int(r["pooled_cex_r"])
        if fr and not r["pooled_cex_r"]:
            s["unconfirmed"].append(dict(instance=r["instance"], qid=r["qid"],
                                         attack_margin=r.get("attack_margin"),
                                         attack_margin_hi=r.get(
                                             "attack_margin_hi")))
    # box F: Table 2 has F = 0 on every case-study row
    # ---------------------------------------------------- Table 2 (validated)
    t2 = []
    for g in GROUP_ORDER:
        for arm in ("pwl", "cubic"):
            cell = dict(group=g, arm=arm, cols={})
            scope = "784" if g in ("mnist-d1", "fashion", "mnist-d2") else "<=30"
            fk = fcount.get((g, arm, scope))
            cell["F_rec"] = None if fk is None else fk["f_rec"]
            cell["F_r"] = None if fk is None else fk["f_r"]
            cell["n_sample"] = None if fk is None else fk["n"]
            for lab, m in COLS_T2[arm]:
                kind = "query" if g not in ("pendulum", "pykan", "lv",
                                            "feynman") else "box"
                mm = _mem(m, kind)
                if mm in indep:
                    s = milp_v.get((g, arm, mm))
                else:
                    s = summ.get((g, arm, mm, scope))
                if s is None:
                    continue
                c = dict(n=s["n"], proved_rec=s["n_proved_rec"],
                         validated=s["n_validated"],
                         new_r=s.get("n_new_r", 0))
                if g == "pykan":
                    if "wr_r" in s:
                        c["wr_rec"] = float(np.nanmean(s["wr_rec"]))
                        c["wr_r"] = float(np.mean(s["wr_r"]))
                    if mm in indep:
                        c["n_corrected"] = len(s["corrected"])
                cell["cols"][lab] = c
            t2.append(cell)
    nc = []
    for g in GROUP_ORDER:
        for arm in ("pwl", "cubic"):
            scope = "784" if g in ("mnist-d1", "fashion", "mnist-d2") else "<=30"
            cell = dict(group=g, arm=arm, cols={})
            kind = "query" if g not in ("pendulum", "pykan", "lv",
                                        "feynman") else "box"
            for lab, m in COLS_NC:
                s = summ.get((g, arm, _mem(m, kind), scope))
                if s is None:
                    continue
                cell["cols"][lab] = dict(n=s["n"], proved_rec=s["n_proved_rec"],
                                         validated=s["n_validated"],
                                         new_r=s["n_new_r"])
            nc.append(cell)

    # --------------------------------------------------------------- checks
    chk = []
    sil = pre["preflight"]["silu"]
    chk.append(dict(id="V1", passed=all(v["proved"] for v in sil.values()),
                    detail=sil))
    fw = pre["preflight"]["forward"]
    chk.append(dict(id="V2", passed=all(f["outside"] == 0 for f in fw),
                    n_points=sum(f["n"] for f in fw),
                    n_outside=sum(f["outside"] for f in fw),
                    max_enclosure_width=max(f["max_width"] for f in fw),
                    max_float_piece_minus_exact=max(
                        f["max_float_piece_minus_exact"] for f in fw)))
    rep = [r for r in allr if r["member"] not in ("pooled-cex",)
           and not r["member"].startswith("star")]
    ndiff = [dict(instance=r["instance"], qid=r["qid"], member=r["member"],
                  rec=r.get("verdict_rec"), rerun=r.get("verdict_f"))
             for r in rep if r.get("verdict_rec") is not None
             and r.get("verdict_rec") not in ("ENCLOSED",)
             and r["verdict_f"] != r["verdict_rec"]]
    bd = [abs(r["bound_f"] - r["bound_rec"]) for r in rep
          if r.get("bound_f") is not None and r.get("bound_rec") is not None
          and np.isfinite(r["bound_f"]) and np.isfinite(r["bound_rec"])]
    chk.append(dict(id="V3", passed=len(ndiff) == 0, n_compared=len(rep),
                    n_verdict_diff=len(ndiff), diffs=ndiff[:20],
                    max_abs_bound_diff=float(max(bd)) if bd else None,
                    note="float re-run of IBP/CROWN/alpha/beta (the star float "
                         "run is not repeated; its reproduction is E15 G6)"))
    fails = [dict(member=k[2], group=k[0], arm=k[1], scope=k[3], **f)
             for k, s in summ.items() for f in s["fails"]]
    chk.append(dict(id="V4", passed=len(fails) == 0, n_fail=len(fails),
                    fails=fails[:50]))
    v5 = []
    for r in allr:
        if r["member"] == "pooled-cex":
            continue
        if r["kind"] == "query":
            br, ah = r.get("bound_r"), r.get("attack_margin_hi")
            if br is not None and ah is not None and br > ah:
                v5.append(dict(instance=r["instance"], qid=r["qid"],
                               member=r["member"], bound_r=br, attack_hi=ah))
        elif not r.get("sound_r", True):
            v5.append(dict(instance=r["instance"], qid=r["qid"],
                           member=r["member"], cert_r=r.get("cert_r"),
                           samp_r=r.get("samp_r")))
    chk.append(dict(id="V5", passed=len(v5) == 0, n_violations=len(v5),
                    violations=v5[:20]))
    unc = [u for s in fcount.values() for u in s["unconfirmed"]]
    chk.append(dict(id="V6", passed=len(unc) == 0,
                    n_pooled_rec=sum(s["f_rec"] for s in fcount.values()),
                    n_confirmed_r=sum(s["f_r"] for s in fcount.values()),
                    unconfirmed=unc[:20]))
    opt = []
    for k, s in summ.items():
        if s["max_float_opt"] > 1e-9:
            opt.append(dict(member=k[2], group=k[0], arm=k[1], scope=k[3],
                            max_float_opt=s["max_float_opt"]))
    chk.append(dict(id="V7", passed=len(opt) == 0, cells=opt))
    reg = defaultdict(int)
    lp = defaultdict(float)
    for r in allr:
        for k in ("region_float_empty", "region_proved_empty",
                  "region_unproved_empty", "region_unreached"):
            reg[k] += int(r.get(k) or 0)
        for k, v in (r.get("lp") or {}).items():
            if k == "max_ns_gap":
                lp[k] = max(lp[k], v)
            else:
                lp[k] += v
    chk.append(dict(id="V8", passed=reg["region_unproved_empty"] == 0,
                    **reg, lp=dict(lp)))
    v9 = [dict(member=k[2], group=k[0], arm=k[1], **f)
          for k, s in milp_v.items() for f in s["fails"]]
    chk.append(dict(id="V9", passed=len(v9) == 0, n_without=len(v9),
                    cases=v9[:30]))

    # ------------------------------------------ app:checks revisit
    revisit = {}
    # (ii) exact MILP vs the rigorous star-exact bracket
    e6 = dict(n=0, n_dual_above_true_ub=0, max_dual_minus_true_ub=-np.inf,
              max_fun_minus_rig=0.0, max_bracket=0.0, worst=None)
    for (inst, qid, m), rr in rec.items():
        if m != "exact-milp" or rr.get("kind") != "query":
            continue
        s = by.get((inst, qid, "star-exact"))
        if s is None or s.get("true_min_ub_r") is None:
            continue
        e6["n"] += 1
        lb, ub = s["bound_r"], s["true_min_ub_r"]
        e6["max_bracket"] = max(e6["max_bracket"], ub - lb)
        if rr.get("bound") is not None:
            d = rr["bound"] - ub
            if d > e6["max_dual_minus_true_ub"]:
                e6["max_dual_minus_true_ub"] = d
                e6["worst"] = dict(instance=inst, qid=qid, dual=rr["bound"],
                                   true_lb_r=lb, true_ub_r=ub,
                                   milp_fun=rr.get("margin_fun"))
            e6["n_dual_above_true_ub"] += int(d > 0)
        if rr.get("margin_fun") is not None:
            e6["max_fun_minus_rig"] = max(e6["max_fun_minus_rig"],
                                          abs(rr["margin_fun"] - lb))
    revisit["ii_milp_vs_rigorous"] = e6
    # (iv) the Lotka-Volterra positivity box
    lv = by.get(("cs3-lv-pwl", "R2-3", "star-exact"))
    lvm = rec.get(("cs3-lv-pwl", "R2-3", "exact-milp"))
    if lv is not None and lvm is not None:
        cr = lv["cert_r"]["S0"]
        cm = lvm["cert"]["S0"]
        revisit["iv_lv_box"] = dict(
            milp_cert=cm, samp_float=lvm["samp"]["S0"],
            samp_r=lv["samp_r"]["S0"], star_exact_cert_r=cr,
            corrected_cert=[min(cm[0], cr[0]), max(cm[1], cr[1])],
            milp_upper_minus_rigorous_upper=cm[1] - cr[1],
            property_end_unaffected=bool(cr[0] > lvm.get("bound", 0) - 1)
            if False else None,
            verdict_rigorous=lv.get("proves_r"))
    # (v) the converted big-M MILP controller box (E16)
    cb = by.get(("cs1-ctrl-pwl", "P3-55", "star-exact"))
    if cb is not None:
        revisit["v_ctrl_box"] = dict(star_exact_cert_r=cb["cert_r"]["y"],
                                     samp_r=cb["samp_r"]["y"],
                                     relu_milp_upper=-8.012873394723679,
                                     relu_milp_presolve_off_upper=-7.6670423009798245,
                                     kan_star_float=[-10.947854521598646,
                                                     -7.6670423009797934])
    if rev is not None:
        revisit["i_e2_floor"] = rev

    # ---------------------------------------------------------- payload
    def ser(d):
        return {"|".join(k): v for k, v in d.items()}
    payload = dict(
        meta=dict(id=ID, registered=pre.get("registered_checks"),
                  registered_at=pre.get("registered_at"),
                  versions=dict(python=pre.get("python"), numpy=pre.get("numpy"),
                                scipy=pre.get("scipy"),
                                python_flint=pre.get("flint")),
                  n_rows_small=len(rows), n_rows_784=len(big),
                  n_errors=len(errors), errors=errors[:10]),
        audit=AUDIT, checks=chk, summary=ser(summ),
        milp_independent=ser(milp_v), pooled_f=ser(fcount),
        table2_validated=t2, native_crown_validated=nc, revisit=revisit)
    (RES / f"{ID}.json").write_text(json.dumps(payload, indent=1,
                                               default=_jd))
    (RES / f"{ID}.md").write_text(markdown(payload))
    print(f"[e22] wrote results/{ID}.json and .md; "
          f"{sum(c['passed'] is True for c in chk)}/{len(chk)} checks pass")


def _jd(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def _e(v, f="{:.2e}"):
    if v is None:
        return "-"
    if isinstance(v, float) and not np.isfinite(v):
        return "-"
    return f.format(v)


def markdown(P):
    L = []
    A = L.append
    A("# E22 -- a-posteriori validation of the final certificates in "
      "rigorous arithmetic\n")
    A("Every member behind Table 2 and the native alpha/beta-CROWN table is "
      "re-run with instrumentation in new code (`experiments/e22_validate.py`, "
      "`experiments/e22_rigor.py`); the float64 run supplies slopes, splits, "
      "multipliers and LP duals as hints, and each final certificate is "
      "re-established in outward-rounded interval arithmetic on the exact "
      "network (rational knots and coefficients, cardinal B-spline pieces, "
      "zero tails, a rigorous SiLU). LP bounds are Neumaier--Shcherbina safe "
      "bounds from the HiGHS dual; region stars dropped as empty need a "
      "rigorous Farkas certificate. MILP and PWA-MILP verdicts are validated "
      "through an independent rigorous certificate of the same query.\n")
    m = P["meta"]
    A(f"Versions: {m['versions']}. Rows: {m['n_rows_small']} (<= 30 inputs), "
      f"{m['n_rows_784']} (784-input sample). Errors: {m['n_errors']}.\n")
    A("## Registered checks\n")
    A("| id | check | passed | detail |")
    A("|---|---|---|---|")
    reg = {c["id"]: c for c in (m.get("registered") or [])}
    for c in P["checks"]:
        det = {k: v for k, v in c.items() if k not in ("id", "passed")}
        s = json.dumps(det, default=_jd)
        A(f"| {c['id']} | {reg.get(c['id'], {}).get('what', '')} | "
          f"{c['passed']} | {s[:300]} |")
    A("\n## Audit: acceptance rules, tolerances and where rounding enters\n")
    A("| item | rule | file:line |")
    A("|---|---|---|")
    for a in P["audit"]:
        A(f"| {a['item']} | {a['rule']} | `{a['where']}` |")
    A("\n## Validation per member and row\n")
    A("validated / proved (float), smallest validated margin (robustness), "
      "largest |float - validated|, largest float optimism (float - "
      "validated; > 0 means the float bound was tighter than the rigorous "
      "one), newly proved by the rigorous run, seconds (validation / "
      "recorded float).\n")
    A("| row | regime | scope | member | validated/proved | n | min valid "
      "margin | max abs diff | max float opt. | new | secs val/float |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(P["summary"], key=lambda s: (
            GROUP_ORDER.index(s.split("|")[0]), s)):
        s = P["summary"][k]
        g, arm, mem, sc = k.split("|")
        A(f"| {GROUP_NAME[g]} | {arm} | {sc} | {mem} | {s['n_validated']}/"
          f"{s['n_proved_rec']} | {s['n']} | {_e(s['min_valid_margin'])} | "
          f"{_e(s['max_abs_diff'])} | {_e(s['max_float_opt'])} | "
          f"{s['n_new_r']} | {s['secs']:.0f}/{s['secs_rec']:.0f} |")
    A("\n## MILP and PWA-MILP through an independent rigorous certificate\n")
    A("| row | regime | member | validated/proved | n | corrected enclosures |")
    A("|---|---|---|---|---|---|")
    for k, s in P["milp_independent"].items():
        g, arm, mem = k.split("|")
        A(f"| {GROUP_NAME[g]} | {arm} | {mem} | {s['n_validated']}/"
          f"{s['n_proved_rec']} | {s['n']} | {len(s['corrected'])} |")
    A("\n## Table 2 under validated mode\n")
    A("Each entry: validated (float). For 784-input rows the counts are on the "
      "validated sample (n stated). CS2: mean width ratio validated "
      "(recorded).\n")
    for arm in ("pwl", "cubic"):
        cols = [c for c, _ in COLS_T2[arm]]
        A(f"\n**{'degree 1, no base' if arm == 'pwl' else 'degree 3 + SiLU'}**\n")
        A("| task | # | F val (rec) | " + " | ".join(cols) + " |")
        A("|---|---|---|" + "---|" * len(cols))
        for c in P["table2_validated"]:
            if c["arm"] != arm or not c["cols"]:
                continue
            ent = []
            n = None
            for cn in cols:
                v = c["cols"].get(cn)
                if v is None:
                    ent.append("x")
                    continue
                n = v["n"]
                if c["group"] == "pykan" and "wr_r" in v:
                    ent.append(f"{v['wr_r']:.2f} ({v['wr_rec']:.2f})")
                elif c["group"] == "pykan":
                    ent.append(f"{v['validated']}/{v['n']} contain "
                               f"({v.get('n_corrected', 0)} corrected)")
                else:
                    ent.append(f"{v['validated']} ({v['proved_rec']})"
                               + (f" +{v['new_r']}" if v.get("new_r") else ""))
            fr = ("-" if c["F_r"] is None else f"{c['F_r']} ({c['F_rec']})")
            A(f"| {GROUP_NAME[c['group']]} | {n} | {fr} | " + " | ".join(ent)
              + " |")
    A("\n## Native CROWN table under validated mode\n")
    A("| task | regime | " + " | ".join(c for c, _ in COLS_NC) + " |")
    A("|---|---|" + "---|" * len(COLS_NC))
    for c in P["native_crown_validated"]:
        if not c["cols"]:
            continue
        ent = []
        for cn, _ in COLS_NC:
            v = c["cols"].get(cn)
            ent.append("x" if v is None else
                       f"{v['validated']}/{v['proved_rec']} of {v['n']}"
                       + (f" +{v['new_r']}" if v.get("new_r") else ""))
        A(f"| {GROUP_NAME[c['group']]} | {c['arm']} | " + " | ".join(ent) + " |")
    A("\n## Disclosed failed checks (app:checks) revisited\n")
    A("```json")
    A(json.dumps(P["revisit"], indent=1, default=_jd)[:6000])
    A("```")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    render()
