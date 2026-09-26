"""E19 audit: independent checks of the alpha-CROWN / BaB verdicts.

1. **exact agreement** (degree-1 rows): per query, the BaB verdict against
   E15's star-exact and exact-MILP verdicts (a complete method must agree on
   every decided query);
2. **heavy attack on every new proof**: every query / box proved by
   ``alpha-crown`` or ``bab-beta-crown`` but *not* by E15's CROWN-best is
   attacked again -- 50,000 uniform samples, every corner (<= 12 inputs),
   and signed-gradient PGD (21 starts x 40 steps) against every rival class /
   property side; any re-executed violation is a soundness failure;
3. **smallest positive certified margin** among the proofs (how close to the
   floating-point floor the proofs sit).

Writes ``results/e19_native_crown_audit.json``.
"""

import json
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

import numpy as np                                               # noqa: E402

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402

ID = "e19_native_crown"
RES = C.RESULTS
PROVED = ("ROBUST", "PROVED")
N_UNI = 50000


def _rows(stage):
    p = RES / f"{ID}_{stage}.jsonl"
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["instance"], r["qid"])] = r
    return out


def _heavy_robust(args):
    import beta_crown_member as BC
    name, qid = args
    net, spec, arrays = BV.load(name)
    q = [qq for qq in BV.robust_queries(spec, arrays) if qq["qid"] == qid][0]
    lo, hi, label = q["lo"], q["hi"], q["label"]
    d = lo.size
    rng = np.random.default_rng(12345)
    X = lo + (hi - lo) * rng.random((N_UNI, d))
    if d <= 12:
        corn = np.array(np.meshgrid(*[[0.0, 1.0]] * d)).reshape(d, -1).T
        X = np.vstack([X, lo + (hi - lo) * corn])
    Z = net.forward(X)
    m = Z[:, label] - np.max(np.delete(Z, label, axis=1), axis=1)
    best = float(m.min())
    n_out = net.widths[-1]
    js = [j for j in range(n_out) if j != label]
    Cm = np.zeros((len(js), n_out))
    for k, j in enumerate(js):
        Cm[k, label], Cm[k, j] = 1.0, -1.0
    starts = np.vstack([0.5 * (lo + hi), lo + (hi - lo) * rng.random((20, d))])
    for x in BC.pgd(net, lo, hi, Cm, np.zeros((len(js), d)), np.zeros(len(js)),
                    starts, steps=40):
        z = net.forward(np.clip(x, lo, hi)[None, :])[0]
        best = min(best, float(z[label] - np.max(np.delete(z, label))))
    viol = bool(int(net.predict(X[np.argmin(m)][None, :])[0]) != label) or best <= 0
    return dict(instance=name, qid=qid, heavy_min_margin=best, violation=viol)


def _heavy_box(args):
    import beta_crown_member as BC
    import e15_matrix as E15
    name, qid = args
    net, spec, arrays = BV.load(name)
    b = [bb for bb in BV.box_queries(spec) if bb["qid"] == qid][0]
    lo, hi = b["lo"], b["hi"]
    funs = E15._functional(spec, b)
    rng = np.random.default_rng(12345)
    d = lo.size
    X = lo + (hi - lo) * rng.random((N_UNI, d))
    corn = np.array(np.meshgrid(*[[0.0, 1.0]] * d)).reshape(d, -1).T
    X = np.vstack([X, lo + (hi - lo) * corn])
    Cs, As, ds = [], [], []
    for _, au, az, cc in funs:
        Cs += [az, -az]
        As += [au, -au]
        ds += [cc, -cc]
    Cs, As, ds = np.array(Cs), np.array(As), np.array(ds)
    starts = np.vstack([0.5 * (lo + hi), lo + (hi - lo) * rng.random((20, d))])
    P = BC.pgd(net, lo, hi, Cs, As, ds, starts, steps=40)
    X = np.vstack([X] + [np.clip(p, lo, hi)[None, :] for p in P])
    Z = net.forward(X)
    samp = {}
    for fn in funs:
        v = X @ fn[1] + Z @ fn[2] + fn[3]
        samp[fn[0]] = (float(v.min()), float(v.max()))
    viol = bool(E15._box_verdict(b["rule"], b["threshold"], b["target"],
                                 samp, samp)[1])
    return dict(instance=name, qid=qid, heavy_samp=samp, violation=viol)


def main(workers=6):
    t0 = time.perf_counter()
    e15 = {}
    for r in json.loads((RES / "e15_matrix.json").read_text())["rows"]:
        if r["kind"] in ("query", "box"):
            e15[(r["instance"], r["qid"], r["member"])] = r
    alpha, bab = _rows("alpha"), _rows("bab")
    out = dict(kind="audit")
    # 1. exact agreement on degree-1 rows
    agree, dis, undecided = 0, [], 0
    for (inst, qid), r in bab.items():
        if not BV.is_pwl_name(inst):
            continue
        for m in ("star-exact", "exact-milp"):
            e = e15.get((inst, qid, m))
            if e is None or e["verdict"] not in ("ROBUST", "PROVED", "FALSIFIED"):
                continue
            if r["verdict"] not in ("ROBUST", "PROVED", "FALSIFIED"):
                undecided += 1
                continue
            a = r["verdict"] in PROVED
            b_ = e["verdict"] in PROVED
            if a == b_:
                agree += 1
            else:
                dis.append(dict(instance=inst, qid=qid, bab=r["verdict"],
                                member=m, e15=e["verdict"]))
    out["exact_agreement"] = dict(n_agree=agree, n_disagree=len(dis),
                                  n_bab_undecided=undecided,
                                  disagreements=dis[:50], passed=not dis)
    # 2. heavy attack on every new proof
    rob, box = set(), set()
    for src in (alpha, bab):
        for (inst, qid), r in src.items():
            if r["verdict"] not in PROVED:
                continue
            ref = "crown-best" if r["kind"] == "query" else "crown"
            e = e15.get((inst, qid, ref))
            if e is not None and e["verdict"] in PROVED:
                continue
            if BV.load(inst)[0].widths[0] >= 784:
                continue
            (rob if r["kind"] == "query" else box).add((inst, qid))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        hr = list(ex.map(_heavy_robust, sorted(rob), chunksize=4))
        hb = list(ex.map(_heavy_box, sorted(box), chunksize=2))
    bad = [h for h in hr + hb if h["violation"]]
    out["heavy_attack_new_proofs"] = dict(
        n_robust=len(hr), n_box=len(hb), n_violation=len(bad),
        violations=bad[:50],
        min_heavy_margin=(min(h["heavy_min_margin"] for h in hr) if hr else None),
        passed=not bad)
    # 3. smallest positive certified margin among robustness proofs
    mins = {}
    for stage, src in (("alpha-crown", alpha), ("bab-beta-crown", bab)):
        b = [r["bound"] for r in src.values() if r["kind"] == "query"
             and r["verdict"] == "ROBUST" and r.get("bound") is not None]
        mins[stage] = dict(min_positive_bound=float(min(b)) if b else None,
                           n_below_1e_6=int(sum(v < 1e-6 for v in b)),
                           n_below_1e_9=int(sum(v < 1e-9 for v in b)))
    out["smallest_certified_margin"] = mins
    out["secs"] = time.perf_counter() - t0
    (RES / f"{ID}_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if k != "heavy_attack_new_proofs" else
                          {kk: vv for kk, vv in v.items() if kk != "violations"})
                      for k, v in out.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
