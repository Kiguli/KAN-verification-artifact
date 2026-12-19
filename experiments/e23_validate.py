"""E23 validation of the deep native members (``crown_deep``), registered
before the E23 run.  Writes ``results/e23_validate.{json,md}``.

V1  reproduction of the published depth-1/2 bounds on a sample:
    (a) deep alpha-CROWN with E19's settings (100 Adam steps, every layer
        optimised) vs E19's ``alpha-crown`` rows: deep >= published - 1e-9 on
        every sampled robustness query, and on every sampled box functional
        end (lower end >=, upper end <=);
    (b) deep alpha-CROWN with E23's default settings (60 steps, a 784-input
        first layer kept at its parallel relaxation) -- the difference is
        reported, it is not a gate;
    (c) deep CROWN-elide vs E15's ``crown-elide`` rows: deep >= published - 1e-9;
    (d) deep BaB vs E19's ``bab-beta-crown`` verdicts on the small instances:
        no PROVED/FALSIFIED contradiction.
V2  degree-1 no-base exactness on the E18 depth ladders (untrained E3 nets of
    depth 1-6, trained pwl ladder depth 1-4): exact star (``kanverify.reach``
    exact) gives the true minimum margin; every native bound must be <= it
    (+1e-7), and the BaB verdict, when decided, must agree.
V3  soundness on the trained cubic ladder (E13, depth 1-4): every native
    bound <= the attack margin (+1e-7).
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import common as C                                               # noqa: E402

ID = "e23_validate"
TOL = 1e-9
TOL_EX = 1e-7
N_PER_SMALL = 8
N_PER_784 = 3
BAB_T = 30.0


def _init():
    import torch
    torch.set_num_threads(1)


def _read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def _pick(rows, k):
    if len(rows) <= k:
        return rows
    ii = np.linspace(0, len(rows) - 1, k).round().astype(int)
    return [rows[i] for i in ii]


def sample_v1():
    """The sampled E19 rows (deterministic: evenly spaced per instance)."""
    al = [r for r in _read_jsonl(C.RESULTS / "e19_native_crown_alpha.jsonl")
          if r["member"] == "alpha-crown"]
    by = {}
    for r in al:
        by.setdefault(r["instance"], []).append(r)
    out = []
    for name, rows in sorted(by.items()):
        rows = sorted(rows, key=lambda r: r["qid"])
        big = name.startswith(("mnist", "fashion"))
        out += _pick(rows, N_PER_784 if big else N_PER_SMALL)
    return out


def v1_task(row):
    import alpha_crown_member as AC
    import bench_v2 as BV
    import crown_deep as CD
    import e15_matrix as E15
    import e19_native_crown as E19
    name = row["instance"]
    net, spec, arrays = BV.load(name)
    res = dict(kind="v1", instance=name, qid=row["qid"], depth=len(net.layers),
               qkind=row["kind"])
    if row["kind"] == "query":
        q = [x for x in BV.robust_queries(spec, arrays)
             if x["qid"] == row["qid"]][0]
        t0 = time.perf_counter()
        a = CD.alpha_margin(net, q["lo"], q["hi"], q["label"], iters=100,
                            opt_max_in=10 ** 9)
        t1 = time.perf_counter()
        b = CD.alpha_margin(net, q["lo"], q["hi"], q["label"], iters=60)
        t2 = time.perf_counter()
        c = CD.crown_margin(net, q["lo"], q["hi"], q["label"])
        res.update(e19_bound=row["bound"], deep_e19set=a["bound"],
                   deep_default=b["bound"], deep_crown=c["bound"],
                   secs_e19set=t1 - t0, secs_default=t2 - t1,
                   e19_secs=row.get("secs"),
                   pass_alpha=bool(a["bound"] >= row["bound"] - TOL),
                   diff_alpha=a["bound"] - row["bound"],
                   diff_default=b["bound"] - row["bound"])
        return res
    b = [x for x in BV.box_queries(spec) if x["qid"] == row["qid"]][0]
    funs = E15._functional(spec, b)
    Cm, Am, dm = E19.box_objectives(funs)
    t0 = time.perf_counter()
    r = CD.alpha_objectives(net, b["lo"], b["hi"], Cm, Am, dm, iters=100,
                            opt_max_in=10 ** 9)
    t1 = time.perf_counter()
    r2 = CD.alpha_objectives(net, b["lo"], b["hi"], Cm, Am, dm, iters=60)
    cert = {fn[0]: (float(r["lb"][2 * i]), float(-r["lb"][2 * i + 1]))
            for i, fn in enumerate(funs)}
    cert2 = {fn[0]: (float(r2["lb"][2 * i]), float(-r2["lb"][2 * i + 1]))
             for i, fn in enumerate(funs)}
    ok = all(cert[k][0] >= row["cert"][k][0] - TOL
             and cert[k][1] <= row["cert"][k][1] + TOL for k in cert)
    dmax = max(max(row["cert"][k][0] - cert[k][0], cert[k][1]
                   - row["cert"][k][1]) for k in cert)
    res.update(e19_cert=row["cert"], deep_cert=cert, deep_default_cert=cert2,
               pass_alpha=bool(ok), worst_loss=float(dmax),
               secs_e19set=t1 - t0, e19_secs=row.get("secs"))
    return res


def sample_v1c():
    d = json.loads((C.RESULTS / "e15_matrix.json").read_text())
    rows = [r for r in d["rows"] if r.get("member") == "crown-elide"
            and r.get("kind") == "query" and r.get("bound") is not None]
    by = {}
    for r in rows:
        by.setdefault(r["instance"], []).append(r)
    out = []
    for name, rr in sorted(by.items()):
        big = name.startswith(("mnist", "fashion"))
        out += _pick(sorted(rr, key=lambda r: r["qid"]),
                     N_PER_784 if big else N_PER_SMALL)
    return out


def v1c_task(row):
    import bench_v2 as BV
    import crown_deep as CD
    net, spec, arrays = BV.load(row["instance"])
    q = [x for x in BV.robust_queries(spec, arrays) if x["qid"] == row["qid"]][0]
    c = CD.crown_margin(net, q["lo"], q["hi"], q["label"])
    return dict(kind="v1c", instance=row["instance"], qid=row["qid"],
                e15_bound=row["bound"], deep_crown=c["bound"],
                pass_crown=bool(c["bound"] >= row["bound"] - TOL),
                diff=c["bound"] - row["bound"])


def sample_v1d():
    rows = [r for r in _read_jsonl(C.RESULTS / "e19_native_crown_bab.jsonl")
            if r["kind"] == "query"
            and not r["instance"].startswith(("mnist", "fashion"))]
    by = {}
    for r in rows:
        by.setdefault(r["instance"], []).append(r)
    out = []
    for name, rr in sorted(by.items()):
        out += _pick(sorted(rr, key=lambda r: r["qid"]), N_PER_SMALL)
    return out


def v1d_task(row):
    import bench_v2 as BV
    import crown_deep as CD
    net, spec, arrays = BV.load(row["instance"])
    q = [x for x in BV.robust_queries(spec, arrays) if x["qid"] == row["qid"]][0]
    t0 = time.perf_counter()
    r = CD.bab_margin(net, q["lo"], q["hi"], q["label"], time_limit=BAB_T)
    secs = time.perf_counter() - t0
    v = r["verdict"]
    if v == "FALSIFIED":
        x = np.clip(np.asarray(r["cex"], float), q["lo"], q["hi"])
        if int(net.predict(x[None])[0]) == q["label"]:
            v = "UNKNOWN"
    ev = row["verdict"]
    contra = ((v == "ROBUST" and ev == "FALSIFIED")
              or (v == "FALSIFIED" and ev == "ROBUST"))
    return dict(kind="v1d", instance=row["instance"], qid=row["qid"],
                e19_verdict=ev, deep_verdict=v, contradiction=bool(contra),
                deep_bound=r.get("bound"), e19_bound=row.get("bound"),
                secs=secs, e19_secs=row.get("secs"),
                n_domains=int(r["n_domains"]))


def v23_task(tag):
    """One E18 depth-ladder network, all its 24 queries."""
    import crown_deep as CD
    import e18_relu_compare as E18
    from kanverify import box_star, reach, verify_from_stars
    net, info = E18._depth_net(tag)
    pwl = net.layers[0].degree == 1 and not net.layers[0].use_base
    out = []
    for i, x0 in enumerate(E18.DEPTH_PTS):
        for eps in E18.DEPTH_EPS:
            lo, hi = x0 - eps, x0 + eps
            label = int(net.predict(x0[None, :])[0])
            row = dict(kind="v2" if pwl else "v3", net=tag,
                       depth=len(net.layers), point=i, eps=eps, label=label)
            am, _ = C.attack_margin(net, x0, eps, label)
            row["attack"] = float(am)
            ref = am
            if pwl:
                stars, st = reach(net, box_star(lo, hi), mode="exact",
                                  max_stars=200000)
                r = verify_from_stars(net, stars, st, box_star(lo, hi), x0,
                                      eps, label)
                row.update(exact=float(r.margin), exact_status=r.status,
                           exact_truncated=bool(st.split_truncated))
                ref = min(ref, float(r.margin)) if st.split_truncated else \
                    float(r.margin)
            cache = CD.RelaxCache(net.layers)
            row["crown"] = CD.crown_margin(net, lo, hi, label, cache)["bound"]
            row["alpha"] = CD.alpha_margin(net, lo, hi, label, iters=60,
                                           cache=cache)["bound"]
            row["alpha_int"] = CD.alpha_margin(net, lo, hi, label, iters=60,
                                               inter_alpha=True,
                                               cache=cache)["bound"]
            b = CD.bab_margin(net, lo, hi, label, time_limit=BAB_T)
            bv = b["verdict"]
            if bv == "FALSIFIED":
                x = np.clip(np.asarray(b["cex"], float), lo, hi)
                if int(net.predict(x[None])[0]) == label:
                    bv = "UNKNOWN"
            row.update(bab=b.get("bound"), bab_verdict=bv,
                       bab_domains=int(b["n_domains"]))
            vals = [row["crown"], row["alpha"], row["alpha_int"]]
            if b.get("bound") is not None:
                vals.append(b["bound"])
            row["ref"] = ref
            row["sound"] = bool(all(v <= ref + TOL_EX for v in vals))
            if pwl and not row["exact_truncated"]:
                truth = "ROBUST" if r.margin > 0 else "FALSIFIED"
                row["bab_agree"] = (None if bv == "UNKNOWN" else
                                    bool(bv == truth))
            out.append(row)
    return out


def main(workers=6):
    t0 = time.perf_counter()
    rows = []
    jobs = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        tags = ([f"e3-D{D}" for D in range(1, 7)]
                + [f"ladder-pwl-d{d}" for d in (1, 2, 3, 4)]
                + [f"ladder-cubic-d{d}" for d in (1, 2, 3, 4)])
        for tg in tags:
            jobs.append(ex.submit(v23_task, tg))
        for r in sample_v1():
            jobs.append(ex.submit(v1_task, r))
        for r in sample_v1c():
            jobs.append(ex.submit(v1c_task, r))
        for r in sample_v1d():
            jobs.append(ex.submit(v1d_task, r))
        for i, f in enumerate(as_completed(jobs)):
            r = f.result()
            rows += r if isinstance(r, list) else [r]
            if (i + 1) % 20 == 0:
                print(f"[e23-validate] {i + 1}/{len(jobs)} "
                      f"({time.perf_counter() - t0:.0f} s)", flush=True)
    gates = gates_of(rows)
    payload = dict(meta=dict(id=ID, wall=time.perf_counter() - t0,
                             written=time.strftime("%Y-%m-%d %H:%M:%S"),
                             tol=TOL, tol_exact=TOL_EX, bab_time=BAB_T),
                   gates=gates, rows=rows)
    (C.RESULTS / f"{ID}.json").write_text(json.dumps(payload, indent=1,
                                                     default=float))
    render(payload)
    return payload


def gates_of(rows):
    g = {}
    v1 = [r for r in rows if r["kind"] == "v1"]
    g["V1a_alpha_reproduces_e19"] = dict(
        n=len(v1), n_fail=sum(not r["pass_alpha"] for r in v1),
        max_loss=max([-(r.get("diff_alpha", -r.get("worst_loss", 0.0)))
                      for r in v1] + [0.0]),
        passed=all(r["pass_alpha"] for r in v1))
    rq = [r for r in v1 if r["qkind"] == "query"]
    g["V1b_default_vs_e19_info"] = dict(
        n=len(rq), min_diff=min([r["diff_default"] for r in rq] + [0.0]),
        median_diff=float(np.median([r["diff_default"] for r in rq]))
        if rq else None, n_below=sum(r["diff_default"] < -TOL for r in rq))
    v1c = [r for r in rows if r["kind"] == "v1c"]
    g["V1c_crown_ge_e15"] = dict(n=len(v1c),
                                 n_fail=sum(not r["pass_crown"] for r in v1c),
                                 passed=all(r["pass_crown"] for r in v1c))
    v1d = [r for r in rows if r["kind"] == "v1d"]
    g["V1d_bab_no_contradiction"] = dict(
        n=len(v1d), n_contra=sum(r["contradiction"] for r in v1d),
        n_same=sum(r["deep_verdict"] == r["e19_verdict"] for r in v1d),
        passed=not any(r["contradiction"] for r in v1d))
    v2 = [r for r in rows if r["kind"] == "v2"]
    g["V2_pwl_never_exceeds_exact"] = dict(
        n=len(v2), n_fail=sum(not r["sound"] for r in v2),
        n_truncated=sum(r["exact_truncated"] for r in v2),
        bab_agree=sum(r.get("bab_agree") is True for r in v2),
        bab_disagree=sum(r.get("bab_agree") is False for r in v2),
        bab_unknown=sum(r.get("bab_agree") is None for r in v2),
        passed=all(r["sound"] for r in v2)
        and not any(r.get("bab_agree") is False for r in v2))
    v3 = [r for r in rows if r["kind"] == "v3"]
    g["V3_cubic_le_attack"] = dict(n=len(v3), n_fail=sum(not r["sound"]
                                                         for r in v3),
                                   passed=all(r["sound"] for r in v3))
    return g


def render(payload):
    rows, g = payload["rows"], payload["gates"]
    L = ["# E23 validation of the deep native members", "",
         f"Written {payload['meta']['written']}; wall "
         f"{payload['meta']['wall'] / 60:.1f} min.  "
         "`experiments/e23_validate.py`, members in `experiments/crown_deep.py`.",
         "", "## Gates", ""]
    for k, v in g.items():
        ok = v.get("passed")
        L.append(f"* **{k}**: {'PASS' if ok else ('info' if ok is None else 'FAIL')}"
                 f" -- " + ", ".join(f"{a}={b}" for a, b in v.items()
                                      if a != "passed"))
    L += ["", "## V1 sample (deep alpha with E19 settings vs E19)", "",
          "| instance | qid | depth | E19 | deep (E19 settings) | deep (E23 default) | E19 s | deep s |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted([r for r in rows if r["kind"] == "v1"],
                    key=lambda r: (r["instance"], r["qid"])):
        if r["qkind"] == "query":
            L.append(f"| {r['instance']} | {r['qid']} | {r['depth']} | "
                     f"{r['e19_bound']:.6f} | {r['deep_e19set']:.6f} | "
                     f"{r['deep_default']:.6f} | {r['e19_secs']:.1f} | "
                     f"{r['secs_e19set']:.1f} |")
        else:
            k = list(r["e19_cert"])[0]
            L.append(f"| {r['instance']} | {r['qid']} | {r['depth']} | "
                     f"[{r['e19_cert'][k][0]:.5f}, {r['e19_cert'][k][1]:.5f}] | "
                     f"[{r['deep_cert'][k][0]:.5f}, {r['deep_cert'][k][1]:.5f}] |"
                     f" [{r['deep_default_cert'][k][0]:.5f}, "
                     f"{r['deep_default_cert'][k][1]:.5f}] | "
                     f"{r['e19_secs']:.2f} | {r['secs_e19set']:.2f} |")
    L += ["", "## V2/V3 depth ladders (per network: min over queries of "
          "bound - reference; must be <= 0)", "",
          "| net | depth | n | max(crown-ref) | max(alpha-ref) | "
          "max(alpha-int-ref) | max(bab-ref) | BaB agree/unknown |",
          "|---|---|---|---|---|---|---|---|"]
    nets = sorted({(r["net"], r["depth"]) for r in rows
                   if r["kind"] in ("v2", "v3")}, key=lambda t: t)
    for nt, D in nets:
        R = [r for r in rows if r.get("net") == nt]

        def mx(k):
            v = [r[k] - r["ref"] for r in R if r.get(k) is not None]
            return f"{max(v):+.2e}" if v else "--"
        ag = sum(r.get("bab_agree") is True for r in R)
        un = sum(r.get("bab_agree") is None for r in R)
        L.append(f"| {nt} | {D} | {len(R)} | {mx('crown')} | {mx('alpha')} | "
                 f"{mx('alpha_int')} | {mx('bab')} | "
                 f"{ag if R[0]['kind'] == 'v2' else '--'}/"
                 f"{un if R[0]['kind'] == 'v2' else '--'} |")
    C.write_md(ID, "\n".join(L) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
