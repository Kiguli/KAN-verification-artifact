"""E23 rigorous validation -- the proofs behind Table 3 (``tab:depth``)
re-established in outward-rounded arithmetic, as E22 does for Table 2.

Scope: every query that the best native member of Table 3 proves in E23
(``results/e23_depth_run.jsonl``): deep beta-CROWN (``bab``) on every network,
and star-set hybrid and exact on the degree-1 Lorenz-63 networks at depth 3
and 4, where Table 3 reports the star-set member.

Deep beta-CROWN.  ``crown_deep.bab`` is re-run on the query (same code, same
settings; a longer wall-clock limit, which changes only whether the search
finishes) with a hook on ``DeepAlpha`` that records, for every bounded
subdomain, its input box, its split intervals, the float run's intermediate
slopes and the backward coefficients ``mu^j`` on every hidden layer
``z^j`` (``DeepAlpha.certify``'s ``lam``, beta terms included).  Every
objective the search closes on a subdomain is then re-established by the
telescoping identity, valid for *any* real ``mu`` (``mu^L = c``)::

    c.z^L + a.x + d = sum_{j=1}^{L-1} sum_p [sum_q mu^{j+1}_q phi^j_{qp}(z^j_p)
                                             - mu^j_p z^j_p]
                      + sum_p [sum_q mu^1_q phi^0_{qp}(x_p) + a_p x_p] + d

with each univariate term bounded below over the rigorous box ``B^j_p`` of
``z^j_p`` on the subdomain (clipped by its split) by
:func:`e22_rigor.edge_ranges` on the combined edge; the split constraints
enter exactly through the clipped boxes.  At 784 inputs the first layer
uses its parallel relaxation instead (float slopes, rigorous offsets),
exactly as the float run does.  The boxes ``B^j`` are rigorous CROWN boxes
from the float run's slopes, intersected with rigorous IBP and the split
interval; a subdomain the float run closed as infeasible is accepted only if
these rigorous boxes are empty.

Star-set hybrid / exact.  :func:`e22_validate.r_reach` (E22's rigorous
re-execution of ``kanverify.reach.reach``) and
:func:`e22_validate.r_star_functional` on every functional of the box.

Usage::

    python experiments/e23_rigor.py run [--workers 8]
    python experiments/e23_rigor.py render
"""

import argparse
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
import e22_rigor as R                                            # noqa: E402

RES = C.RESULTS
ROWS = RES / "e23_rigor_rows.jsonl"
SRC = RES / "e23_depth_run.jsonl"
BAB_TIME = 600.0           # wall-clock limit of the re-run (E23: 60 s)
STAR_NETS = ("lorenz-e23-d3-pwl", "lorenz-e23-d4-pwl")
OPT_MAX_IN = 64


def _f(v):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return v if np.isfinite(v) else (None if np.isnan(v) else
                                     ("inf" if v > 0 else "-inf"))


# =================================================================== tasks

def tasks():
    """Every PROVED verdict of Table 3's best native member in E23."""
    out = []
    for ln in open(SRC):
        r = json.loads(ln)
        if r.get("verdict") != "PROVED":
            continue
        m = r["method"]
        if m == "bab" or (m in ("star-hybrid", "star-exact")
                          and r["instance"] in STAR_NETS):
            out.append(dict(name=r["instance"], qid=r["qid"], method=m,
                            slack_e23=r.get("slack")))
    out.sort(key=lambda t: (not t["name"].startswith("mnist"), t["name"],
                            t["method"], t["qid"]))
    return out


_CACHE = {}


def _load(name):
    if name not in _CACHE:
        import bench_v2 as BV
        import e23_depth as E
        net, spec, arrays = BV.load(name)
        RN = [R.RLayer(ly) for ly in net.layers]
        qs = {q["qid"]: q for q in E.queries(name, spec, arrays)}
        _CACHE[name] = (net, RN, qs)
    return _CACHE[name]


# ============================================================= recording

_ACTIVE = [None]           # the recorder of the current task (one per process)
_INSTALLED = [False]


class Recorder:
    """Hook on ``crown_deep.DeepAlpha``: one record per ``run``.  The hook is
    installed once per process (a worker runs many tasks; wrapping the
    methods again would nest the wrappers) and records into the recorder
    of the current task."""

    def __init__(self):
        self.recs = []

    def install(self):
        _ACTIVE[0] = self
        if _INSTALLED[0]:
            return
        _INSTALLED[0] = True
        import crown_deep as CD
        orig_certify = CD.DeepAlpha.certify
        orig_run = CD.DeepAlpha.run

        def certify(this, prm):
            out = orig_certify(this, prm)
            this._certs.append((np.asarray(out[0], float).copy(), out[2]))
            return out

        def run(this, *a, **k):
            this._certs = []
            r = orig_run(this, *a, **k)
            d = dict(lo=this.lo.copy(), hi=this.hi.copy(),
                     C=this.C.copy(), A=this.A.copy(), d=this.d.copy(),
                     infeasible=bool(r["infeasible"]))
            d["hs"] = getattr(this, "_hs", None)
            if not r["infeasible"]:
                lb = np.asarray(r["lb"], float)
                K = lb.size
                mus = {}
                # per objective: the certify call that gave the kept bound
                pick = np.zeros(K, int)
                if len(this._certs) == 2:
                    pick = np.where(this._certs[1][0] >= this._certs[0][0], 1, 0)
                for l in range(this.L - 1):
                    m = np.empty((K, this.layers[l].n_out))
                    for k in range(K):
                        m[k] = this._certs[pick[k]][1]["lam"][l][k]
                    mus[l] = m
                d.update(lb=lb, mus=mus,
                         stackA=[np.asarray(s["A"], float).copy()
                                 for s in this.stack],
                         boxes_f=[(np.asarray(b[0], float).copy(),
                                   np.asarray(b[1], float).copy())
                                  for b in this.boxes])
            _ACTIVE[0].recs.append(d)
            return r

        orig_init = CD.DeepAlpha.__init__

        def init(this, layers, lo, hi, C_, A=None, d=None, hs=None, **kw):
            this._hs = (None if hs is None else
                        [None if h is None else (np.asarray(h[0], float).copy(),
                                                 np.asarray(h[1], float).copy())
                         for h in hs])
            orig_init(this, layers, lo, hi, C_, A, d, hs=hs, **kw)

        CD.DeepAlpha.certify = certify
        CD.DeepAlpha.run = run
        CD.DeepAlpha.__init__ = init


# ================================================== rigorous evaluation

def _r_relax(rl, lo, hi, A=None, comb=None):
    import e22_validate as V
    return V.r_relax(rl, lo, hi, A=A, comb=comb)


def r_boxes(RN, rec, l0cache):
    """Rigorous boxes ``B^0..B^{L-1}`` of the subdomain.  Returns
    ``(boxes, ents, empty)``; ``ents[j]`` is layer ``j``'s parallel
    relaxation at the float slopes with rigorous offsets."""
    import e22_validate as V
    lo, hi, hs = rec["lo"], rec["hi"], rec["hs"]
    L = len(RN)
    boxes = [(lo.copy(), hi.copy())]
    ents = []
    for l in range(L - 1):
        blo, bhi = boxes[l]
        key = None
        if l == 0:
            key = (lo.tobytes(), hi.tobytes())
        if key is not None and key in l0cache:
            (EL, EH), (OL, OH) = l0cache[key]
        else:
            (EL, EH), (OL, OH) = _r_relax(RN[l], blo, bhi, A=rec["stackA"][l])
            if key is not None:
                l0cache[key] = ((EL, EH), (OL, OH))
        ents.append(dict(A=rec["stackA"][l], OL=OL, OH=OH))
        ib = R.isum((EL, EH), axis=1)
        nlo, nhi = ib[0].copy(), ib[1].copy()
        if l >= 1:
            n = RN[l].Q
            for q in range(n):
                w = np.zeros(n)
                w[q] = 1.0
                a, b = V.r_backward(ents, w, lo, hi)
                nlo[q], nhi[q] = max(nlo[q], a), min(nhi[q], b)
        if hs is not None and l + 1 < len(hs) and hs[l + 1] is not None:
            nlo = np.maximum(nlo, hs[l + 1][0])
            nhi = np.minimum(nhi, hs[l + 1][1])
        if np.any(nlo > nhi):
            return boxes, ents, True
        boxes.append((nlo, nhi))
    return boxes, ents, False


def _term(rl, comb, S, blo, bhi):
    """Rigorous lower bounds (K,) of ``sum_p min_{t in B_p}
    [sum_q comb[k,q] phi_{qp}(t) - S[k,p] t]``."""
    K = comb.shape[0]
    acc = np.zeros(K)
    for p in range(rl.P):
        eb = rl.batch(p, comb=comb)
        _, rr = R.edge_ranges(eb, blo[p], bhi[p], S=S[:, p][None, :])
        acc = R.dn(acc + rr[0][0])
    return acc


def r_telescope(RN, rec, boxes, ents, n_in):
    """Rigorous lower bounds of every objective of the record."""
    L = len(RN)
    Cm, Am, dm, mus = rec["C"], rec["A"], rec["d"], rec["mus"]
    K = Cm.shape[0]
    mu = {L: Cm}
    for j in range(1, L):
        mu[j] = mus[j - 1]
    total = np.zeros(K)
    for j in range(L - 1, 0, -1):
        t = _term(RN[j], mu[j + 1], mu[j], boxes[j][0], boxes[j][1])
        total = R.dn(total + t)
    lo, hi = boxes[0]
    if n_in <= OPT_MAX_IN:
        t = _term(RN[0], mu[1], -Am, lo, hi)
        total = R.dn(total + t)
    else:
        e0 = ents[0]
        for k in range(K):
            w = R.ipt(mu[1][k])
            prod = R.imul((w[0][:, None], w[1][:, None]), (e0["OL"], e0["OH"]))
            const = R.isum(R.isum(prod, axis=1), axis=0)
            lam0 = R.imv(e0["A"].T, w)
            lam0 = R.iadd(lam0, R.ipt(Am[k]))
            conc = R.isum(R.imul(lam0, (lo, hi)))
            total[k] = R.dn(total[k] + R.dn(conc[0] + const[0]))
    return R.dn(total + dm)


# ================================================================ members

def bab_task(t):
    import crown_deep as CD
    import e23_depth as E
    net, RN, qs = _load(t["name"])
    q = qs[t["qid"]]
    lo, hi = np.asarray(q["lo"], float), np.asarray(q["hi"], float)
    n_in = net.widths[0]
    rec = Recorder()
    rec.install()
    t0 = time.perf_counter()
    if q["kind"] == "robust":
        r = CD.bab_margin(net, lo, hi, q["label"], time_limit=BAB_TIME)
        strict = True
        verdict = r["verdict"]
    else:
        Cp, Ap, dp, _ = E.prop_objectives(q)
        r = CD.bab_objectives(net, lo, hi, Cp, Ap, dp,
                              np.zeros(len(dp), bool), time_limit=BAB_TIME)
        strict = False
        verdict = {"PROVED": "ROBUST"}.get(r["verdict"], r["verdict"])
    secs_bab = time.perf_counter() - t0
    t1 = time.perf_counter()
    l0cache = {}
    n_closed = n_inf = n_inf_unproved = n_fail = 0
    min_r = np.inf
    min_f = np.inf
    for d in rec.recs:
        boxes, ents, empty = r_boxes(RN, d, l0cache) if not d["infeasible"] \
            else (None, None, None)
        if d["infeasible"]:
            n_inf += 1
            d2 = dict(d)
            # the float run holds no slopes for an infeasible subdomain:
            # recompute them (float) to build the rigorous boxes
            import crown_deep as CD2
            cache = CD2.RelaxCache(net.layers)
            stack, _, inf_f, _ = CD2.crown_boxes(cache, d["lo"], d["hi"],
                                                 d["hs"])
            d2["stackA"] = [np.asarray(s["A"], float) for s in stack]
            # pad slopes for layers the float pass did not reach
            if len(d2["stackA"]) < len(RN):
                d2["stackA"] += [np.zeros((rl.Q, rl.P))
                                 for rl in RN[len(d2["stackA"]):]]
            _, _, empty = r_boxes(RN, d2, l0cache)
            if not empty:
                n_inf_unproved += 1
            continue
        lb = d["lb"]
        ok = (lb > 0.0) if strict else (lb >= 0.0)
        if not ok.any():
            continue
        if empty:                                   # rigor closes it anyway
            n_closed += int(ok.sum())
            continue
        lbr = r_telescope(RN, d, boxes, ents, n_in)
        okr = (lbr > 0.0) if strict else (lbr >= 0.0)
        n_closed += int(ok.sum())
        n_fail += int(np.sum(ok & ~okr))
        min_r = min(min_r, float(np.min(lbr[ok])))
        min_f = min(min_f, float(np.min(lb[ok])))
    secs_val = time.perf_counter() - t1
    valid = (verdict == "ROBUST" and n_fail == 0 and n_inf_unproved == 0)
    return dict(name=t["name"], qid=t["qid"], method="bab",
                verdict_rerun=verdict, slack_e23=t["slack_e23"],
                bound_rerun=_f(r.get("bound")), n_records=len(rec.recs),
                n_closed=n_closed, n_fail=n_fail, n_infeasible=n_inf,
                n_infeasible_unproved=n_inf_unproved,
                min_closed_float=_f(min_f), min_closed_rigorous=_f(min_r),
                n_domains=int(r.get("n_domains", 0)),
                secs_bab=secs_bab, secs_validate=secs_val, valid=bool(valid))


def star_task(t):
    import e22_validate as V
    import e23_depth as E
    net, RN, qs = _load(t["name"])
    q = qs[t["qid"]]
    lo, hi = np.asarray(q["lo"], float), np.asarray(q["hi"], float)
    mode = t["method"][5:]
    t0 = time.perf_counter()
    st = V.St()
    stars, info = V.r_reach(net, RN, lo, hi, mode, 200000, st)
    rg_r, rg_f = {}, {}
    for fn in q["funs"]:
        f = (fn["name"], np.asarray(fn["a_u"], float),
             np.asarray(fn["a_z"], float), float(fn["c"]))
        rr, ff = V.r_star_functional(stars, net.widths[0], f)
        rg_r[fn["name"]], rg_f[fn["name"]] = rr, ff
    slack_r = E.slack_of_ranges(q, rg_r)
    slack_f = E.slack_of_ranges(q, rg_f)
    return dict(name=t["name"], qid=t["qid"], method=t["method"],
                slack_e23=t["slack_e23"], slack_float=_f(slack_f),
                slack_rigorous=_f(slack_r), n_stars=len(stars),
                region_unproved_empty=int(info.get("region_unproved_empty", 0)),
                truncated=bool(info.get("truncated", False)),
                secs=time.perf_counter() - t0,
                valid=bool(slack_r >= 0.0
                           and info.get("region_unproved_empty", 0) == 0
                           and not info.get("truncated", False)))


def _task(t):
    t0 = time.perf_counter()
    try:
        row = bab_task(t) if t["method"] == "bab" else star_task(t)
    except Exception as exc:                                  # report, never hide
        import traceback
        row = dict(name=t["name"], qid=t["qid"], method=t["method"],
                   error=repr(exc), tb=traceback.format_exc()[-2000:],
                   valid=False)
    row["_secs"] = time.perf_counter() - t0
    return t, row


def run(ts, workers):
    done = set()
    if ROWS.exists():
        for ln in ROWS.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["name"], r["qid"], r["method"]))
    todo = [t for t in ts if (t["name"], t["qid"], t["method"]) not in done]
    print(f"[e23r] {len(todo)} tasks ({len(ts) - len(todo)} cached), "
          f"{workers} workers", flush=True)
    t0 = time.perf_counter()
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as ex, open(ROWS, "a") as fh:
        futs = [ex.submit(_task, t) for t in todo]
        for fu in as_completed(futs):
            t, row = fu.result()
            fh.write(json.dumps(row, default=_f) + "\n")
            fh.flush()
            n += 1
            if n % 25 == 0 or n == len(todo):
                el = time.perf_counter() - t0
                print(f"[e23r] {n}/{len(todo)}  {el:.0f}s  "
                      f"eta {el / n * (len(todo) - n):.0f}s", flush=True)


def render():
    import collections
    rows = [json.loads(ln) for ln in ROWS.read_text().splitlines()]
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = (r["name"], r["method"])
        by[k][0] += 1
        by[k][1] += int(bool(r.get("valid")))
        by[k][2] += int("error" in r)
    lines = ["# E23 rigorous validation (Table 3)", "",
             "| network | member | proofs | validated | errors |",
             "|---|---|---|---|---|"]
    for (n, m), (a, b, e) in sorted(by.items()):
        lines.append(f"| {n} | {m} | {a} | {b} | {e} |")
    tot = sum(v[0] for v in by.values())
    val = sum(v[1] for v in by.values())
    lines += ["", f"Total: {val} of {tot} proofs validated."]
    bab = [r for r in rows if r.get("method") == "bab" and "error" not in r]
    st = [r for r in rows if r.get("method", "").startswith("star-")
          and "error" not in r]
    if bab:
        mins = [r["min_closed_rigorous"] for r in bab
                if isinstance(r.get("min_closed_rigorous"), float)]
        dif = [abs(r["bound_rerun"] - r["slack_e23"]) for r in bab
               if isinstance(r.get("bound_rerun"), float)
               and isinstance(r.get("slack_e23"), float)]
        lines += ["", "Deep beta-CROWN: "
                  f"{sum(r['n_closed'] for r in bab)} closed objectives on "
                  "subdomains re-established by the rigorous telescoping bound, "
                  f"{sum(r['n_infeasible'] for r in bab)} infeasible subdomains "
                  "shown empty by the rigorous boxes "
                  f"({sum(r['n_infeasible_unproved'] for r in bab)} not shown); "
                  f"re-run bound equals E23's slack to {max(dif):.2g}; "
                  f"smallest rigorous closing bound {min(mins):.3g}."]
    if st:
        lines += ["", "Star-set hybrid/exact: smallest rigorous slack "
                  f"{min(r['slack_rigorous'] for r in st):.3g}; largest "
                  "float-rigorous difference "
                  f"{max(abs(r['slack_float'] - r['slack_rigorous']) for r in st):.2g}."]
    (RES / "e23_rigor.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "render", "one"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name")
    ap.add_argument("--qid")
    ap.add_argument("--method", default="bab")
    a = ap.parse_args()
    if a.stage == "run":
        run(tasks(), a.workers)
    elif a.stage == "one":
        ts = [t for t in tasks() if t["name"] == a.name and t["method"] == a.method
              and (a.qid is None or t["qid"] == a.qid)]
        t, row = _task(ts[0])
        print(json.dumps(row, default=_f, indent=1))
    else:
        render()


if __name__ == "__main__":
    main()
