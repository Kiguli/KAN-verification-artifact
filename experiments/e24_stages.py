"""E24 stages other than ``run`` / ``child`` (dispatched by e24_genbab.py).

``gates``   E24-a (encoding exactness) and E24-b (operator relaxation
            soundness) for every instance in INSTANCES -> results/e24_genbab_gates.json
``audit``   E24-e outside the time limit -> results/e24_genbab_audit.jsonl
            (resumable: one fresh process per query, one line per query,
            finished queries are skipped; a process tree above
            E24_AUDIT_MEM_GB (8) or E24_AUDIT_TLIM (1800 s) is killed and the
            query recorded as failed with the reason)
``rerun``   E24-i: two queries per instance and main method re-run through
            ``e24_genbab.run(..., out=RERUN, tasks=...)``
``render``  results/e24_genbab.json + results/e24_genbab.md from ROWS (+ GATES,
            AUDIT, RERUN when present); works on a partial ROWS file.

Everything is built from e24_genbab / e24_ops (encodings, objectives,
children); nothing here re-implements an encoding.  The ground truth of every
gate is the KAN's own forward pass (kanverify B-spline basis, Cox--de Boor),
never the power-basis form the encodings are built from.

``gates`` and ``audit`` need auto_LiRPA; if the current interpreter lacks it,
the stage re-executes itself under e24_genbab.PY (the alpha,beta-CROWN venv).
"""

import json
import os
import subprocess
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import e24_genbab as G                                           # noqa: E402

DECIDED = ("PROVED", "FALSIFIED")

# ---------------------------------------------------------------- E24-a
TOL_A = 1e-9                 # max |N_enc - N_KAN| <= TOL_A * max(1, max|N_KAN|)
N_A = 10_000                 # points per instance (and per layer)
SEED_A = 2401
# ---------------------------------------------------------------- E24-b
# a sampled edge value phi(t) may undercut the certified lower line by at most
# TOL_B * (1 + |phi| + |a t| + |offset|) (floating-point evaluation only);
# raw violations > 0 are reported as well
TOL_B = 1e-12
SEED_B = 2402
N_TEST_B = 48                # random test points per interval (+ ends, knots)
# ---------------------------------------------------------------- E24-e
TOL_E = 1e-6                 # robustness: bound <= attack margin + 1e-6
TOL_E_BOX = 1e-9             # boxes: relative enclosure slack (E19's TOL)
AUDIT_MODELS = os.environ.get(
    "E24_AUDIT_MODELS", "gb-bs,gb-bs-op,gb-bs-comb,gb-gen-c,gb-gen-1").split(",")
AUDIT_ITERS = 100
AUDIT_MEM_GB = float(os.environ.get("E24_AUDIT_MEM_GB", "8"))
AUDIT_TLIM = float(os.environ.get("E24_AUDIT_TLIM", "1800"))
AUDIT_BIG_GENERIC = os.environ.get("E24_AUDIT_BIG_GENERIC", "crown")
# the run's GenBaB config has general/sparse_alpha and general/sparse_interm
# off; plain auto_LiRPA defaults (sparse on) fail on the generic model's
# Pow/ReLU nodes, so the audit uses the run's (dense) setting
AUDIT_OPTS = {"sparse_intermediate_bounds": False,
              "sparse_conv_intermediate_bounds": False,
              "sparse_intermediate_bounds_with_ibp": False,
              "sparse_features_alpha": False, "sparse_spec_alpha": False}
N_ROBUST_SAMPLES = 2000      # extra points for the attainable values (robust)
SEED_E = 2405


def _f(v):
    return G._f(v)


def _jdump(o):
    return json.dumps(o, default=_jsonable)


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, set):
        return sorted(v)
    return str(v)


# ====================================================================
#                      interpreter / loading helpers
# ====================================================================

def _have_lirpa():
    try:
        import auto_LiRPA                                         # noqa: F401
        return True
    except Exception:
        return False


def _ensure_lirpa():
    """Return True if the stage can run here; otherwise re-execute the same
    command under G.PY and return False."""
    if _have_lirpa():
        return True
    if os.environ.get("E24_STAGE_REEXEC"):
        raise RuntimeError(f"auto_LiRPA is not importable in {sys.executable}")
    print(f"[e24] auto_LiRPA missing in {sys.executable}; re-executing under "
          f"{G.PY}", flush=True)
    env = dict(os.environ, E24_STAGE_REEXEC="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONWARNINGS="ignore")
    rc = subprocess.call([G.PY, "-W", "ignore", str(_HERE / "e24_genbab.py")]
                         + sys.argv[1:], env=env, cwd=str(G.ROOT))
    if rc:
        sys.exit(rc)
    return False


_LOAD = {}


def _load(name):
    if name not in _LOAD:
        _LOAD[name] = G._bv().load(name)
    return _LOAD[name]


def _queries(name):
    """Every query of the instance (BV order), each as a dict with
    ``box``, ``lo``, ``hi``, ``qid`` and the raw BV query (``q``)."""
    BV = G._bv()
    net, spec, arrays = _load(name)
    if spec["type"] != "cls":
        return [dict(box=True, lo=b["lo"], hi=b["hi"], qid=b["qid"], q=b)
                for b in BV.box_queries(spec)]
    return [dict(box=False, lo=q["lo"], hi=q["hi"], qid=q["qid"], q=q)
            for q in BV.robust_queries(spec, arrays)]


def _planned():
    """(instance, qi) -> qid for the registered query set."""
    out = {}
    for name in G.INSTANCES:
        qis, _ = G.query_subset(name)
        allq = _queries(name)
        for qi in qis:
            out[(name, qi)] = allq[qi]["qid"]
    return out


def _read_jsonl(path):
    """Rows of a JSONL file that may still be written (a torn last line is
    skipped); later rows with the same key replace earlier ones."""
    rows = []
    if path is None or not Path(path).exists():
        return rows
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _last_by_key(rows):
    d = {}
    for r in rows:
        d[(r["method"], r["instance"], int(r["qi"]))] = r
    return d


def _objectives(net, name, qi, query, need_samples=True):
    """GenBaB's objectives (C, A, d, strict) of the query exactly as the
    child builds them, plus (for boxes) the functionals and the samples."""
    import e19_native_crown as E19
    _, spec, _ = _load(name)
    if query["box"]:
        b = query["q"]
        funs = E19._functional(spec, b)
        samp = E19._box_samples(net, b["lo"], b["hi"], funs) \
            if need_samples else None
        Cm, Am, dm, strict = G._objectives_box(b, funs, samp)
        return dict(Cm=Cm, Am=Am, dm=dm, strict=strict, funs=funs, samp=samp)
    _, Cm = G.AC_margin(net, query["q"]["label"])
    K = Cm.shape[0]
    return dict(Cm=Cm, Am=np.zeros((K, net.widths[0])), dm=np.zeros(K),
                strict=np.ones(K, bool), funs=None, samp=None)


# ====================================================================
#                          gates: E24-a, E24-b
# ====================================================================

def _single(ly):
    """A one-layer KAN view (what the e24_ops builders read)."""
    return types.SimpleNamespace(layers=[ly], widths=[ly.n_in, ly.n_out])


def _torch_eval(model, X, chunk):
    import e24_ops as O
    torch = O.torch_setup()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            out.append(model(torch.as_tensor(np.ascontiguousarray(
                X[i:i + chunk]), dtype=torch.float64)).numpy())
    return np.concatenate(out, 0)


def _cmp(ref, enc):
    scale = max(1.0, float(np.abs(ref).max()))
    e = float(np.abs(np.asarray(enc) - np.asarray(ref)).max())
    return dict(max_abs_err=e, scale=scale, rel_err=e / scale,
                passed=bool(np.isfinite(e) and e <= TOL_A * scale))


def _combine_for(name, net):
    """Linear functionals used to test the combined-last-layer encodings:
    the box functionals of the first box (both signs, E19.box_objectives) or
    the margin rows of the first subset query."""
    import e19_native_crown as E19
    _, spec, _ = _load(name)
    allq = _queries(name)
    qis, _ = G.query_subset(name)
    q0 = allq[qis[0]]
    if q0["box"]:
        funs = E19._functional(spec, q0["q"])
        return E19.box_objectives(funs)
    _, Cm = G.AC_margin(net, q0["q"]["label"])
    return Cm, np.zeros((Cm.shape[0], net.widths[0])), np.zeros(Cm.shape[0])


def _gate_points(boxes, rng, n):
    """40% uniform inside random query boxes, 10% random corners of random
    query boxes, 50% uniform in the query hull enlarged by half its width
    on every side (exceeding every query box)."""
    LO = np.array([b[0] for b in boxes], float)
    HI = np.array([b[1] for b in boxes], float)
    D = LO.shape[1]
    k_in, k_c = int(0.4 * n), int(0.1 * n)
    k_out = n - k_in - k_c
    i1 = rng.integers(len(boxes), size=k_in)
    P1 = LO[i1] + (HI - LO)[i1] * rng.random((k_in, D))
    i2 = rng.integers(len(boxes), size=k_c)
    P2 = np.where(rng.random((k_c, D)) < 0.5, LO[i2], HI[i2])
    hl, hh = LO.min(0), HI.max(0)
    w = np.maximum(hh - hl, 1e-3)
    P3 = (hl - 0.5 * w) + (2.0 * w) * rng.random((k_out, D))
    return np.vstack([P1, P2, P3]), dict(hull_lo=[float(hl.min()),
                                                 float(hl.max())],
                                         hull_hi=[float(hh.min()),
                                                  float(hh.max())])


def _layer_points(ly, rng, n):
    """Per-layer inputs beyond the grid: a third over [t0 - S, tN + S], a
    third in the right tail (tN, tN + S] (generic right-tail cancellation),
    a third in the left tail [t0 - S, t0)."""
    kn = ly.knots
    t0, tN = float(kn[0]), float(kn[-1])
    S = tN - t0
    P = ly.n_in
    k = n // 3
    A = (t0 - S) + 3 * S * rng.random((n - 2 * k, P))
    R = tN + S * (1.0 - rng.random((k, P)))           # (tN, tN + S]
    L = (t0 - S) + S * rng.random((k, P))            # [t0 - S, t0)
    return np.vstack([A, R, L]), (n - 2 * k, k, k), (t0, tN)


def gate_a(name):
    import e24_ops as O
    O.register()
    net, spec, arrays = _load(name)
    rng = np.random.default_rng(SEED_A + G.INSTANCES.index(name))
    qis, _ = G.query_subset(name)
    allq = _queries(name)
    boxes = [(np.asarray(allq[qi]["lo"], float),
              np.asarray(allq[qi]["hi"], float)) for qi in qis]
    X, hull = _gate_points(boxes, rng, N_A)
    big = net.widths[0] >= 784
    chunk = 500 if big else 5000
    ref = net.forward(X)
    Cc, Ac, dc = _combine_for(name, net)
    ref_comb = ref @ Cc.T + X @ Ac.T + dc[None, :]
    out = dict(instance=name, n_points=len(X), hull=hull, encodings={},
               layers=[])
    # beyond-grid fraction of the layer inputs reached by these points
    H = X
    reach = []
    for ly in net.layers:
        kn = ly.knots
        reach.append(dict(frac_left=float(np.mean(H < kn[0])),
                          frac_right=float(np.mean(H > kn[-1])),
                          min=float(H.min()), max=float(H.max()),
                          t0=float(kn[0]), tN=float(kn[-1])))
        H = ly.forward(H)
    out["layer_input_reach"] = reach
    encs = {
        "bspline-share": (lambda: O.bspline_model(net, True), ref),
        "bspline-op": (lambda: O.bspline_model(net, False), ref),
        "bspline-comb": (lambda: O.bspline_model(
            net, True, combine=(Cc, Ac, dc)), ref_comb),
        "generic-centered": (lambda: O.generic_model(net, "centered"), ref),
        "generic-onesided": (lambda: O.generic_model(net, "onesided"), ref),
        "generic-centered-comb": (lambda: O.generic_model(
            net, "centered", combine=(Cc, Ac, dc)), ref_comb),
    }
    if np.any(Ac != 0):
        encs["bspline-relational"] = (
            lambda: O.relational(O.bspline_model(net, True), net.widths[0]),
            np.concatenate([ref, X], 1))
    for k, (mk, r) in encs.items():
        t = time.time()
        try:
            enc = _torch_eval(mk(), X, chunk)
            out["encodings"][k] = dict(_cmp(r, enc), secs=time.time() - t)
        except Exception as e:                                # reported
            out["encodings"][k] = dict(passed=False, error=repr(e))
    # per layer: beyond the grid on both sides, right tail separately
    for li, ly in enumerate(net.layers):
        sn = _single(ly)
        Xl, (na, nr, nl), (t0, tN) = _layer_points(ly, rng, N_A)
        refl = ly.forward(Xl)
        lay = dict(layer=li, n_in=ly.n_in, n_out=ly.n_out, t0=t0, tN=tN,
                   n_points=len(Xl), encodings={})
        for k, mk in (("bspline-share", lambda: O.bspline_model(sn, True)),
                      ("bspline-op", lambda: O.bspline_model(sn, False)),
                      ("generic-centered",
                       lambda: O.generic_model(sn, "centered")),
                      ("generic-onesided",
                       lambda: O.generic_model(sn, "onesided"))):
            try:
                enc = _torch_eval(mk(), Xl, chunk)
                d = _cmp(refl, enc)
                sl = slice(na, na + nr)
                d["right_tail"] = _cmp(refl[sl], enc[sl])
                lay["encodings"][k] = d
            except Exception as e:
                lay["encodings"][k] = dict(passed=False, error=repr(e))
        out["layers"].append(lay)
    oks = [v.get("passed", False) for v in out["encodings"].values()]
    for lay in out["layers"]:
        oks += [v.get("passed", False) for v in lay["encodings"].values()]
        oks += [v["right_tail"]["passed"] for v in lay["encodings"].values()
                if "right_tail" in v]
    out["passed"] = bool(all(oks))
    errs = [v["rel_err"] for v in out["encodings"].values() if "rel_err" in v]
    for lay in out["layers"]:
        errs += [v["rel_err"] for v in lay["encodings"].values()
                 if "rel_err" in v]
    out["worst_rel_err"] = max(errs) if errs else None
    return out


def _edge_truth(coef, wb, knots, degree, T):
    """phi_{q,p}(T[b, p, m]) from the KAN's own B-spline basis (Cox--de Boor):
    returns (B, Q, P, M)."""
    from kanverify.spline import bspline_basis
    from kanverify.relax import silu
    B, P, M = T.shape
    Tm = np.transpose(T, (0, 2, 1)).reshape(B * M, P)
    Bs = bspline_basis(Tm, knots, degree)                 # (BM, P, nb)
    V = np.einsum("qpi,npi->nqp", coef, Bs)
    if wb is not None:
        V = V + wb[None, :, :] * silu(Tm)[:, None, :]
    return np.transpose(V.reshape(B, M, *V.shape[1:]), (0, 2, 3, 1))


def _intervals(kind, rng, B, P, t0, tN):
    S = tN - t0
    if kind == "inside":
        c = t0 + S * rng.random((B, P))
        w = S * 10.0 ** rng.uniform(-6, 0, (B, P))
        lo, hi = np.maximum(t0, c - w / 2), np.minimum(tN, c + w / 2)
    elif kind == "straddling":
        typ = rng.integers(3, size=(B, P))
        inl = t0 + S * rng.random((B, P))
        inr = t0 + S * rng.random((B, P))
        outl = t0 - 0.5 * S * rng.random((B, P)) - 1e-9 * S
        outr = tN + 0.5 * S * rng.random((B, P)) + 1e-9 * S
        lo = np.where(typ == 0, outl, np.where(typ == 1, inl, outl))
        hi = np.where(typ == 0, inr, np.where(typ == 1, outr, outr))
    else:                                                 # beyond
        side = rng.random((B, P)) < 0.5
        a_ = rng.random((B, P))
        b_ = rng.random((B, P))
        l_ = np.minimum(a_, b_)
        u_ = np.maximum(a_, b_)
        lo = np.where(side, t0 - S * (1 - l_) - 1e-9 * S, tN + S * l_ + 1e-9 * S)
        hi = np.where(side, t0 - S * (1 - u_) - 1e-9 * S, tN + S * u_ + 1e-9 * S)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return lo, hi


def _check_edgeset(es, coef, wb, knots, degree, rng, B, n_slopes, label):
    """E24-b on one EdgeSet: every category, every slope draw."""
    import e24_ops as O
    torch = O.torch_setup()
    t0, tN = float(es.knots_np[0]), float(es.knots_np[-1])
    res = dict(edges=label, Q=es.Q, P=es.P, cert=es.cert, categories={})
    for kind in ("inside", "straddling", "beyond"):
        lo_np, hi_np = _intervals(kind, rng, B, es.P, t0, tN)
        l = torch.as_tensor(lo_np)
        u = torch.as_tensor(hi_np)
        with torch.no_grad():
            X, Phi, marg, chord, scale = es.relax_base(l, u)
            rlo, rhi = es.range(l, u)
        rlo = rlo.numpy().reshape(B, es.Q, es.P)
        rhi = rhi.numpy().reshape(B, es.Q, es.P)
        # test points: random, both ends, every knot inside the interval
        R = rng.random((B, es.P, N_TEST_B))
        T = lo_np[..., None] + (hi_np - lo_np)[..., None] * R
        kn = np.clip(es.knots_np[None, None, :], lo_np[..., None],
                     hi_np[..., None])
        T = np.concatenate([lo_np[..., None], hi_np[..., None], T, kn], -1)
        V = _edge_truth(coef, wb, knots, degree, T)        # (B, Q, P, M)
        Tq = T[:, None, :, :]
        # signed: the largest (bound - value) seen; < 0 = every value strictly
        # inside, the magnitude is the closest approach
        worst = dict(lower=-np.inf, upper=-np.inf, range_lo=-np.inf,
                     range_hi=-np.inf)
        worst_n = dict(worst)
        n_viol = Counter()
        n_raw = Counter()
        n_checked = 0
        ch = chord.numpy()
        sc = scale.numpy()
        for s in range(n_slopes):
            if s == 0:
                aL = aU = ch                               # chord (init)
            elif s == n_slopes - 1:
                aL = rng.normal(0.0, 3.0, ch.shape) * (1 + np.abs(ch))
                aU = rng.normal(0.0, 3.0, ch.shape) * (1 + np.abs(ch))
            else:
                k = (1.0, 10.0)[(s - 1) % 2]
                aL = ch + sc * rng.normal(0.0, k, ch.shape)
                aU = ch + sc * rng.normal(0.0, k, ch.shape)
            with torch.no_grad():
                oL = es.offsets(X, Phi, marg, torch.as_tensor(aL), -1,
                                l, u).numpy()
                oU = es.offsets(X, Phi, marg, torch.as_tensor(aU), +1,
                                l, u).numpy()
            lineL = aL[..., None] * Tq + oL[..., None]
            lineU = aU[..., None] * Tq + oU[..., None]
            scL = 1 + np.abs(V) + np.abs(aL[..., None] * Tq) + \
                np.abs(oL)[..., None]
            scU = 1 + np.abs(V) + np.abs(aU[..., None] * Tq) + \
                np.abs(oU)[..., None]
            for key, viol, scl in (("lower", lineL - V, scL),
                                   ("upper", V - lineU, scU)):
                worst[key] = max(worst[key], float(viol.max()))
                worst_n[key] = max(worst_n[key], float((viol / scl).max()))
                n_raw[key] += int((viol > 0).sum())
                n_viol[key] += int((viol > TOL_B * scl).sum())
            n_checked += V.size
        scR = 1 + np.abs(V)
        for key, viol in (("range_lo", rlo[..., None] - V),
                          ("range_hi", V - rhi[..., None])):
            worst[key] = max(worst[key], float(viol.max()))
            worst_n[key] = max(worst_n[key], float((viol / scR).max()))
            n_raw[key] += int((viol > 0).sum())
            n_viol[key] += int((viol > TOL_B * scR).sum())
        res["categories"][kind] = dict(
            n_intervals=int(B * es.P), n_values_checked=int(n_checked),
            worst_violation=worst, worst_violation_normalised=worst_n,
            n_violations=dict(n_viol), n_raw_violations_gt0=dict(n_raw),
            passed=bool(sum(n_viol.values()) == 0))
    res["passed"] = bool(all(c["passed"] for c in res["categories"].values()))
    return res


def gate_b(name, with_lip1=True):
    import e24_ops as O
    O.torch_setup()
    net, spec, arrays = _load(name)
    rng = np.random.default_rng(SEED_B + G.INSTANCES.index(name))
    Cc, _, _ = _combine_for(name, net)
    out = dict(instance=name, edge_sets=[])
    L = len(net.layers)
    for li, ly in enumerate(net.layers):
        kn, poly, wb = O._layer_parts(ly)
        big = ly.n_in * ly.n_out > 2000
        B = 4 if big else 32
        sets = [("layer%d" % li, poly, wb, ly.coef, wb, "c2")]
        if li == L - 1:
            pc = np.einsum("kq,qpcd->kpcd", Cc, poly)
            wc = None if wb is None else Cc @ wb
            cc = np.einsum("kq,qpi->kpi", Cc, ly.coef)
            sets.append(("layer%d-combined" % li, pc, wc, cc, wc, "c2"))
        if with_lip1 and G.INSTANCES.index(name) < len(G.INSTANCES) and \
                name not in G.BIG:
            sets.append(("layer%d" % li, poly, wb, ly.coef, wb, "lip1"))
        for lab, p_, w_, coef, wbt, cert in sets:
            t = time.time()
            es = O.EdgeSet(kn, p_, w_, cert=cert)
            try:
                r = _check_edgeset(es, coef, wbt, ly.knots, ly.degree, rng,
                                   (2 if cert == "lip1" else B),
                                   (2 if cert == "lip1" else 4), lab)
            except Exception as e:
                r = dict(edges=lab, cert=cert, passed=False, error=repr(e))
            r["secs"] = time.time() - t
            out["edge_sets"].append(r)
    out["passed"] = bool(all(r["passed"] for r in out["edge_sets"]))
    return out


def _gate_task(name):
    t = time.time()
    a = gate_a(name)
    ta = time.time() - t
    t = time.time()
    b = gate_b(name)
    tb = time.time() - t
    return dict(instance=name, a=a, b=b, secs_a=ta, secs_b=tb)


def _pool(workers):
    import concurrent.futures as cf
    import multiprocessing as mp
    return cf.ProcessPoolExecutor(max_workers=max(1, workers),
                                  mp_context=mp.get_context("spawn"))


def gates(a):
    if not _ensure_lirpa():
        return
    t0 = time.time()
    inst = G.INSTANCES if a.instances is None else a.instances.split(",")
    res = {}
    if a.workers <= 1:
        for name in inst:
            res[name] = _gate_task(name)
            print(f"[e24 gates] {name}: a={res[name]['a']['passed']} "
                  f"b={res[name]['b']['passed']} ({res[name]['secs_a']:.0f}+"
                  f"{res[name]['secs_b']:.0f} s)", flush=True)
    else:
        import concurrent.futures as cf
        with _pool(a.workers) as ex:
            fut = {ex.submit(_gate_task, n): n for n in inst}
            for f in cf.as_completed(fut):
                n = fut[f]
                try:
                    res[n] = f.result()
                except Exception as e:                        # reported
                    res[n] = dict(instance=n, error=repr(e),
                                  a=dict(passed=False, error=repr(e)),
                                  b=dict(passed=False, error=repr(e)))
                print(f"[e24 gates] {n}: a={res[n]['a'].get('passed')} "
                      f"b={res[n]['b'].get('passed')} "
                      f"({res[n].get('secs_a', 0):.0f}+"
                      f"{res[n].get('secs_b', 0):.0f} s)", flush=True)
    res = {n: res[n] for n in inst if n in res}
    pa = all(r["a"].get("passed", False) for r in res.values())
    pb = all(r["b"].get("passed", False) for r in res.values())
    wa = max([r["a"].get("worst_rel_err") or 0.0 for r in res.values()],
             default=None)
    wb_ = {}
    for r in res.values():
        for es in r["b"].get("edge_sets", []):
            for c in es.get("categories", {}).values():
                for k, v in c["worst_violation_normalised"].items():
                    wb_[k] = max(wb_.get(k, -np.inf), v)
    wb_raw = {}
    for r in res.values():
        for es in r["b"].get("edge_sets", []):
            for c in es.get("categories", {}).values():
                for k, v in c["worst_violation"].items():
                    wb_raw[k] = max(wb_raw.get(k, -np.inf), v)
    doc = dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S"),
        interpreter=sys.executable.replace(str(Path.home()), "<directory>"),
        secs=time.time() - t0,
        instances=list(res), complete=set(inst) == set(G.INSTANCES),
        E24_a=dict(passed=bool(pa), tol=f"{TOL_A} * max(1, max|N_KAN|)",
                   n_points=N_A, worst_rel_err=wa,
                   protocol="10^4 points per instance: 40% in random query "
                            "boxes, 10% random box corners, 50% in the query "
                            "hull enlarged by half its width per side; per "
                            "layer 10^4 points over [t0-S, tN+S] (one third "
                            "right tail (tN, tN+S], one third left tail); "
                            "reference = kanverify KAN.forward (Cox-de Boor)"),
        E24_b=dict(passed=bool(pb), tol=f"{TOL_B} * (1+|phi|+|a t|+|o|)",
                   n_values_checked=sum(
                       c["n_values_checked"] for r in res.values()
                       for es in r["b"].get("edge_sets", [])
                       for c in es.get("categories", {}).values()),
                   n_raw_violations_gt0=sum(
                       sum(c["n_raw_violations_gt0"].values())
                       for r in res.values()
                       for es in r["b"].get("edge_sets", [])
                       for c in es.get("categories", {}).values()),
                   worst_violation_normalised=wb_,
                   worst_violation_raw=wb_raw,
                   protocol="per edge set (each layer; last layer also "
                            "through the combined edges; lip1 certificate on "
                            "the small networks) intervals inside / "
                            "straddling / beyond the grid, slopes chord, "
                            "chord + scale*N(0,1), chord + scale*N(0,10), "
                            "N(0,3)(1+|chord|); test points 48 random + ends "
                            "+ knots per interval; truth = Cox-de Boor + "
                            "w_base silu"),
        per_instance=res)
    G.GATES.write_text(json.dumps(doc, indent=1, default=_jsonable))
    print(f"[e24 gates] E24-a {'PASS' if pa else 'FAIL'} (worst rel err "
          f"{wa}), E24-b {'PASS' if pb else 'FAIL'} (worst normalised "
          f"{wb_}); {time.time() - t0:.0f} s -> {G.GATES.name}", flush=True)


# ====================================================================
#                               audit: E24-e
# ====================================================================

def _audit_method(cfg, name):
    """alpha-CROWN for every audited model, except the generic model on the
    784-input networks: dense alpha-CROWN there (the run's sparse_alpha /
    sparse_interm off, the only setting that works on its Pow/ReLU nodes)
    exceeded 8 GB within 30 s and ~40 GB later in a test, so its root bound
    is CROWN unless E24_AUDIT_BIG_GENERIC=alpha (recorded per model; dense
    CROWN also exceeded 8 GB in a test on mnist-d1 query 199)."""
    if cfg["model"] == "generic" and name in G.BIG and \
            AUDIT_BIG_GENERIC != "alpha":
        return "CROWN"
    return "CROWN-Optimized"


def _audit_one(name, qi, models, progress=None):
    """One query of E24-e.  ``progress(row)`` is called before and after
    every model (the parent keeps the partial row if it has to kill)."""
    import e24_ops as O
    import e19_native_crown as E19
    import e13_crown as E13
    O.register()
    t_q = time.time()
    net, spec, arrays = _load(name)
    query = _queries(name)[qi]
    lo = np.asarray(query["lo"], float)
    hi = np.asarray(query["hi"], float)
    ob = _objectives(net, name, qi, query)
    Cg, Ag, dg = ob["Cm"], ob["Am"], ob["dm"]
    row = dict(instance=name, qi=int(qi), qid=query["qid"],
               kind="box" if query["box"] else "robust", models={})
    xa = None
    if query["box"]:
        b = query["q"]
        funs = ob["funs"]
        U = E13.sample_box(net, lo, hi, E19.N_SAMP_BOX, E19.SAMP_SEED)
        Z = net.forward(U)
        samp = {fn[0]: [float((U @ fn[1] + Z @ fn[2] + fn[3]).min()),
                        float((U @ fn[1] + Z @ fn[2] + fn[3]).max())]
                for fn in funs}
        row.update(rule=b["rule"], samp=samp, n_samples=len(U))
        Cs, As, ds = E19.box_objectives(funs)
        PTS = U
    else:
        q = query["q"]
        am, ax = E19._attack(net, name, q)
        row["attack_margin"] = float(am)
        rng = np.random.default_rng(SEED_E)
        S = lo + (hi - lo) * rng.random((N_ROBUST_SAMPLES, len(lo)))
        pts = [0.5 * (lo + hi)[None], S]
        if ax is not None:
            xa = np.clip(np.asarray(ax, float), lo, hi)
            pts.insert(0, xa[None])
            row["attack_row_values"] = (net.forward(xa[None]) @ Cg.T)[0]
        PTS = np.vstack(pts)
    # attainable values of GenBaB's objectives (rows @ out - rhs = C z + A u
    # + d): min over the samples / attack point; a sound lower bound of row j
    # is <= att[j]
    Zp = net.forward(PTS)
    V = Zp @ Cg.T + PTS @ Ag.T + dg[None, :]
    row["attainable"] = V.min(0)
    row["attainable_dm"] = dg
    row["n_points_attainable"] = len(PTS)
    for m in models:
        cfg = G.METHODS[m]
        method = _audit_method(cfg, name)
        row["in_progress"] = m
        if progress:
            progress(row)
        t = time.time()
        rec = dict(method=method)
        try:
            if query["box"]:
                mod, rows, rhs = G.build_genbab_model(cfg, net, Cs, As, ds)
            else:
                mod, rows, rhs = G.build_genbab_model(cfg, net, Cg, Ag, dg)
            lb, _, _ = O.lirpa_bounds(mod, lo, hi, method=method,
                                      iters=AUDIT_ITERS, C=rows,
                                      opts=AUDIT_OPTS)
            fl = np.asarray(lb, float) - np.asarray(rhs, float)
            rec["lb_functional"] = fl
            if query["box"]:
                cert = {fn[0]: [float(fl[2 * i]), float(-fl[2 * i + 1])]
                        for i, fn in enumerate(funs)}
                slack = []
                ok = True
                for k, (c0, c1) in cert.items():
                    s0, s1 = samp[k]
                    tl0 = TOL_E_BOX * max(1.0, abs(s0))
                    tl1 = TOL_E_BOX * max(1.0, abs(s1))
                    slack += [s0 - c0, c1 - s1]
                    ok = ok and (c0 <= s0 + tl0) and (c1 >= s1 - tl1)
                rec.update(cert=cert, min_slack=float(min(slack)),
                           passed=bool(ok))
            else:
                ok = float(fl.min()) <= row["attack_margin"] + TOL_E
                per = None
                if xa is not None:
                    per = bool(np.all(fl <= row["attack_row_values"] + TOL_E))
                    ok = ok and per
                rec.update(bound=float(fl.min()), passed=bool(ok),
                           per_row_le_attack_point=per,
                           gap_to_attack=float(row["attack_margin"]
                                               - fl.min()))
        except Exception as e:                                # reported
            import traceback
            rec.update(passed=False, error=repr(e),
                       traceback=traceback.format_exc()[-2000:])
        rec["secs"] = time.time() - t
        row["models"][m] = rec
        row.pop("in_progress", None)
        if progress:
            progress(row)
    row["passed"] = bool(all(r["passed"] for r in row["models"].values()))
    row["secs"] = time.time() - t_q
    row["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return row


def _atomic_write(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(_jdump(obj))
    os.replace(tmp, path)


def audit_child(a):
    """``e24_genbab.py audit_child <instance> <qi> <out.json>`` (spawned by
    :func:`audit`): one query, the partial row rewritten around every model."""
    name, qi, op = a.rest[0], int(a.rest[1]), a.rest[2]
    import e24_ops as O
    O.torch_setup()
    try:
        row = _audit_one(name, qi, AUDIT_MODELS,
                         progress=lambda r: _atomic_write(op, r))
    except Exception as e:
        import traceback
        row = dict(instance=name, qi=qi, passed=False, error=repr(e),
                   traceback=traceback.format_exc()[-3000:], models={})
    _atomic_write(op, row)


def _tree_rss_gb(pp):
    tot = 0
    try:
        procs = [pp] + pp.children(recursive=True)
    except Exception:
        return 0.0
    for p in procs:
        try:
            tot += p.memory_info().rss
        except Exception:
            pass
    return tot / 2 ** 30


def audit(a, out=None, tasks=None):
    """E24-e, resumable: one fresh process per query (at most ``--workers``
    at a time), killed when its process tree exceeds AUDIT_MEM_GB or
    AUDIT_TLIM; a killed query keeps the models it finished and records the
    one it was in as failed (reported; retried on the next call)."""
    if not _ensure_lirpa():
        return
    import psutil
    out = Path(out) if out is not None else G.AUDIT
    done = set()
    for r in _read_jsonl(out):
        if "error" not in r and not r.get("killed"):
            done.add((r["instance"], int(r["qi"])))
    if tasks is None:
        inst = None if a.instances is None else set(a.instances.split(","))
        tasks = [(n, qi) for n, qi in G.all_queries()
                 if inst is None or n in inst]
    tasks = [(n, qi) for n, qi in tasks if (n, qi) not in done]
    models = AUDIT_MODELS
    print(f"[e24 audit] {len(tasks)} queries x {len(models)} models, "
          f"{a.workers} workers, {AUDIT_MEM_GB} GB / {AUDIT_TLIM:.0f} s per "
          f"query -> {out}", flush=True)
    G.SCRATCH.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore",
               E24_AUDIT_MODELS=",".join(models))
    t0 = time.time()
    n_fail = n_done = 0
    running = []
    with open(out, "a") as fh:
        while tasks or running:
            while tasks and len(running) < max(1, a.workers):
                n, qi = tasks.pop(0)
                op = G.SCRATCH / f"audit__{n}__{qi}__{os.getpid()}.json"
                if op.exists():
                    op.unlink()
                ep = Path(str(op) + ".err")
                with open(ep, "w") as ef:
                    p = subprocess.Popen(
                        [G.PY, "-W", "ignore", str(_HERE / "e24_genbab.py"),
                         "audit_child", n, str(qi), str(op)],
                        stdout=subprocess.DEVNULL, stderr=ef, env=env,
                        cwd=str(G.ROOT))
                running.append(dict(p=p, pp=psutil.Process(p.pid), n=n,
                                    qi=qi, op=op, ep=ep, t=time.time(),
                                    peak=0.0))
            time.sleep(0.5)
            still = []
            for it in running:
                rss = _tree_rss_gb(it["pp"])
                it["peak"] = max(it["peak"], rss)
                rc = it["p"].poll()
                why = None
                if rc is None:
                    if rss > AUDIT_MEM_GB:
                        why = (f"killed: memory {rss:.1f} GB > "
                               f"{AUDIT_MEM_GB} GB")
                    elif time.time() - it["t"] > AUDIT_TLIM:
                        why = f"killed: time > {AUDIT_TLIM:.0f} s"
                    if why is None:
                        still.append(it)
                        continue
                    it["p"].kill()
                    it["p"].wait()
                row = None
                if it["op"].exists():
                    try:
                        row = json.loads(it["op"].read_text())
                    except Exception:
                        row = None
                if row is None:
                    err = ""
                    try:
                        err = it["ep"].read_text()[-2000:]
                    except Exception:
                        pass
                    row = dict(instance=it["n"], qi=int(it["qi"]),
                               passed=False, models={},
                               error=why or f"child exited {rc}: {err}")
                if why is not None:
                    row["killed"] = why
                    m = row.pop("in_progress", None)
                    if m is not None:
                        row["models"][m] = dict(
                            passed=False, error=why,
                            method=_audit_method(G.METHODS[m], it["n"]))
                    for m2 in models:
                        if m2 not in row["models"]:
                            row["models"][m2] = dict(
                                passed=False,
                                error="not reached (" + why + ")",
                                method=_audit_method(G.METHODS[m2], it["n"]))
                    row["passed"] = False
                elif "passed" not in row:
                    row.update(passed=False,
                               error=f"incomplete row, exit code {rc}")
                row["peak_gb"] = it["peak"]
                row["wall"] = time.time() - it["t"]
                fh.write(_jdump(row) + "\n")
                fh.flush()
                n_done += 1
                n_fail += int(not row.get("passed", False))
                for f_ in (it["op"], it["ep"]):
                    try:
                        f_.unlink()
                    except Exception:
                        pass
                print(f"[e24 audit] {n_done} done, {len(tasks)} left: "
                      f"{it['n']} {it['qi']} passed={row.get('passed')} "
                      f"({row['wall']:.0f} s, peak {it['peak']:.1f} GB"
                      + (f", {why}" if why else "") + f"; fails {n_fail}, "
                      f"{time.time() - t0:.0f} s)", flush=True)
            running = still
    print(f"[e24 audit] done in {time.time() - t0:.0f} s, {n_fail} failing "
          f"queries", flush=True)


# ====================================================================
#                               rerun: E24-i
# ====================================================================

def rerun_tasks(rows_path=None, rerun_path=None):
    """Two queries per instance: keep the queries an earlier (partial) rerun
    already chose; otherwise prefer queries where every main method has a
    row and some method ran its verifier (not all decided by the shared
    attack / sampler), first and middle of that list; fallback: first and
    middle of the subset."""
    rows = _last_by_key(_read_jsonl(rows_path or G.ROWS))
    prev = defaultdict(set)
    for r in _read_jsonl(rerun_path or G.RERUN):
        prev[r["instance"]].add(int(r["qi"]))
    out = []
    for name in G.INSTANCES:
        qis, _ = G.query_subset(name)
        if len(prev[name]) >= 2:
            pick = sorted(prev[name])[:2]
        else:
            cand = []
            for qi in qis:
                rs = [rows.get((m, name, qi)) for m in G.MAIN]
                if any(r is None for r in rs):
                    continue
                if all(r.get("source") in ("attack", "sample") for r in rs):
                    continue
                cand.append(qi)
            base = cand if len(cand) >= 2 else qis
            pick = sorted({base[0], base[len(base) // 2]})
            if len(pick) < 2 and len(qis) >= 2:
                pick = sorted({qis[0], qis[len(qis) // 2]} | set(pick))[:2]
        for qi in pick:
            for m in G.MAIN:
                out.append((m, name, qi))
    return out


def compare_rerun(rows, rerun):
    """E24-i: decided verdicts reproduced (pairs with a TIMEOUT excluded)."""
    orig = _last_by_key(rows)
    rr = _last_by_key(rerun)
    n_pairs = n_cmp = 0
    diffs, excl = [], 0
    for k, r2 in rr.items():
        r1 = orig.get(k)
        if r1 is None:
            continue
        n_pairs += 1
        v1, v2 = r1.get("verdict"), r2.get("verdict")
        if "TIMEOUT" in (v1, v2):
            excl += 1
            continue
        if v1 not in DECIDED and v2 not in DECIDED:
            continue
        n_cmp += 1
        if v1 != v2:
            diffs.append(dict(method=k[0], instance=k[1], qi=k[2],
                              original=v1, rerun=v2,
                              wall_original=r1.get("wall"),
                              wall_rerun=r2.get("wall")))
    return dict(n_rerun_rows=len(rr), n_pairs=n_pairs,
                n_decided_compared=n_cmp, n_timeout_excluded=excl,
                n_diffs=len(diffs), diffs=diffs)


def rerun(a, out=None, rows_path=None):
    out = Path(out) if out is not None else G.RERUN
    tasks = rerun_tasks(rows_path, out)
    done = G._done_keys(out)
    tasks = [t for t in tasks if t not in done]
    if tasks:
        G.run(G.MAIN, None, a.workers, out=out, tasks=tasks)
    c = compare_rerun(_read_jsonl(rows_path or G.ROWS), _read_jsonl(out))
    print(f"[e24 rerun] {c['n_decided_compared']} decided pairs compared, "
          f"{c['n_diffs']} differ, {c['n_timeout_excluded']} with a TIMEOUT "
          f"excluded", flush=True)
    for d in c["diffs"]:
        print("  DIFF", d, flush=True)


# ====================================================================
#                                 render
# ====================================================================

GROUPS = [("robust small", G.ROBUST_SMALL), ("boxes", G.BOXES),
          ("784-input", G.BIG)]
VERDICTS = ("PROVED", "FALSIFIED", "UNKNOWN", "TIMEOUT", "ERROR")


def _recorded_cex():
    """(instance, qid) with a re-executed counterexample in E15 or E19, and
    E19's native verdicts keyed (instance, qid, member)."""
    F = defaultdict(set)
    e19 = {}
    for fn, tag in (("e15_matrix.json", "E15"), ("e19_native_crown.json",
                                                 "E19")):
        p = G.RES / fn
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for r in d["rows"]:
            if r.get("kind") not in ("query", "box"):
                continue
            if r.get("verdict") == "FALSIFIED" and r.get("cex_confirmed"):
                F[(r["instance"], r["qid"])].add(
                    f"{tag}:{r.get('member')}")
            if tag == "E19" and r.get("member"):
                e19[(r["instance"], r["qid"], r["member"])] = r
    return F, e19


def _e19_decided(r):
    v = r.get("verdict")
    if v in ("ROBUST", "PROVED"):
        return "PROVED"
    if v == "FALSIFIED" and r.get("cex_confirmed"):
        return "FALSIFIED"
    if v == "ENCLOSED" and r.get("rule") == "enclosure" and r.get("cert") \
            and r.get("samp"):
        # the E24 enclosure rule applied to E19's certificate and samples
        return "PROVED" if G._enc_proved(r["cert"], r["samp"]) else None
    return None


def _stats(rs, n_planned=None):
    c = Counter(r.get("verdict") for r in rs)
    walls = [r["wall"] for r in rs if r.get("wall") is not None]
    d = dict(n_rows=len(rs), n_planned=n_planned,
             **{v.lower(): int(c.get(v, 0)) for v in VERDICTS},
             other=int(sum(n for v, n in c.items() if v not in VERDICTS)),
             median_wall=_f(np.median(walls)) if walls else None,
             max_wall=_f(max(walls)) if walls else None)
    d["falsified_sources"] = dict(Counter(r.get("source") for r in rs
                                          if r.get("verdict") == "FALSIFIED"))
    d["n_cex_unconfirmed"] = sum(bool(r.get("cex_unconfirmed")) for r in rs)
    d["n_all_node_split"] = sum(bool(r.get("all_node_split")) for r in rs)
    d["n_internal_timeout"] = sum(bool(r.get("internal_timeout")) for r in rs)
    return d


def _check(name, passed, complete, coverage, **kw):
    if passed is None:
        status = "NOT RUN"
    elif passed:
        status = "PASS" if complete else "PASS (partial)"
    else:
        status = "FAIL"
    return dict(id=name, status=status, passed=passed, complete=complete,
                coverage=coverage, **kw)


def _audit_rows_check(rows, audit_rows):
    """E24-e part 2: bounds GenBaB reported in ROWS vs attainable values.

    ``root_crown`` = abcrown's 'initial CROWN bounds (first 10 items)', raw
    lower bounds of ``rows @ out`` in spec order (before pruning): per row
    ``<= att_j - d_j`` (combined models output the functional, ``d`` inside).
    ``root_alpha`` is printed after the specs verified by CROWN are pruned,
    so it is checked per row only when it has every spec, otherwise each entry
    against the largest attainable value.  ``bab_lb`` (stats['bab'][-1]) is
    ``lb - threshold`` of the last BaB'ed spec, checked against the largest
    attainable value of the functional."""
    aud = {(r["instance"], int(r["qi"])): r for r in audit_rows
           if "attainable" in r}
    viol, n_rows, n_vals, n_weak = [], 0, 0, 0
    for r in rows:
        if G.METHODS.get(r.get("method"), {}).get("side") != "genbab":
            continue
        A = aud.get((r["instance"], int(r["qi"])))
        if A is None:
            continue
        att = np.asarray(A["attainable"], float)
        dm = np.asarray(A["attainable_dm"], float)
        comb = G.METHODS[r["method"]]["combine"]
        att_raw = att if comb else att - dm
        had = False
        for key in ("root_crown", "root_alpha"):
            v = r.get(key)
            if not v:
                continue
            had = True
            v = np.asarray(v, float)
            strong = key == "root_crown" or len(v) == len(att_raw)
            if strong:
                k = min(len(v), len(att_raw))
                bad = np.flatnonzero(v[:k] > att_raw[:k] + TOL_E)
                n_vals += k
                for j in bad:
                    viol.append(dict(method=r["method"], instance=r["instance"],
                                     qi=r["qi"], what=f"{key}[{int(j)}]",
                                     bound=float(v[j]),
                                     attainable=float(att_raw[j])))
            else:
                n_weak += len(v)
                n_vals += len(v)
                for j in np.flatnonzero(v > att_raw.max() + TOL_E):
                    viol.append(dict(method=r["method"], instance=r["instance"],
                                     qi=r["qi"], what=f"{key}[{int(j)}] "
                                     "(pruned list, vs max attainable)",
                                     bound=float(v[j]),
                                     attainable=float(att_raw.max())))
        if r.get("bab_lb") is not None:
            had = True
            n_vals += 1
            if float(r["bab_lb"]) > att.max() + TOL_E:
                viol.append(dict(method=r["method"], instance=r["instance"],
                                 qi=r["qi"], what="bab_lb (vs max attainable)",
                                 bound=float(r["bab_lb"]),
                                 attainable=float(att.max())))
        n_rows += had
    return dict(n_rows_with_bounds=n_rows, n_values=n_vals,
                n_weak_values=n_weak, n_violations=len(viol), violations=viol)


def render(a=None, out_dir=None):
    t0 = time.time()
    planned = _planned()
    qid_of = planned
    rows_all = _read_jsonl(G.ROWS)
    last = _last_by_key(rows_all)
    rows = list(last.values())
    for r in rows:                        # parent-made rows lack qid/kind
        r.setdefault("qid", qid_of.get((r["instance"], int(r["qi"]))))
    rerun_rows = _read_jsonl(G.RERUN)
    for r in rerun_rows:
        r.setdefault("qid", qid_of.get((r["instance"], int(r["qi"]))))
    audit_rows = _read_jsonl(G.AUDIT)
    gates_doc = json.loads(G.GATES.read_text()) if G.GATES.exists() else None
    F_rec, e19 = _recorded_cex()

    # ---------------------------------------- counterexample pool (ceiling)
    cex = defaultdict(set)
    for (inst, qid), src in F_rec.items():
        cex[(inst, qid)] |= src
    for r in rows + rerun_rows:
        if r.get("verdict") == "FALSIFIED" and r.get("cex_reexec"):
            cex[(r["instance"], r["qid"])].add(
                f"E24:{r['method']}:{r.get('source')}")
    methods_present = sorted({r["method"] for r in rows},
                             key=lambda m: list(G.METHODS).index(m)
                             if m in G.METHODS else 99)
    main_m = [m for m in G.MAIN]
    abl_m = [m for m in G.ABLATIONS if m in methods_present]

    def n_planned_for(m, insts):
        return sum(1 for (n, qi) in planned if n in insts
                   and not (m in G.SMALL_ONLY and n in G.BIG))

    def block(insts):
        qset = [(n, qi) for (n, qi) in planned if n in insts]
        n_q = len(qset)
        n_f = sum(1 for (n, qi) in qset if (n, planned[(n, qi)]) in cex)
        d = dict(n_queries=n_q, n_cex=n_f, ceiling=n_q - n_f,
                 n_queries_covered=len({(r["instance"], r["qi"]) for r in rows
                                        if r["instance"] in insts
                                        and r["method"] in main_m}),
                 methods={})
        for m in methods_present:
            rs = [r for r in rows if r["method"] == m and r["instance"] in insts]
            if not rs and m not in main_m:
                continue
            st = _stats(rs, n_planned_for(m, insts))
            st["proved_over_ceiling"] = f"{st['proved']}/{n_q - n_f}"
            d["methods"][m] = st
        return d

    per_inst = {n: block({n}) for n in G.INSTANCES}
    groups = {g: block(set(ins)) for g, ins in GROUPS}
    groups["all"] = block(set(G.INSTANCES))

    # ---------------------------------------------------------- ablations
    abl = []
    base = {(r["instance"], r["qi"]): r for r in rows if r["method"] == "gb-bs"}
    for m in abl_m:
        rs = [r for r in rows if r["method"] == m]
        paired = [(r, base[(r["instance"], r["qi"])]) for r in rs
                  if (r["instance"], r["qi"]) in base]
        pv = sum(r["verdict"] == "PROVED" for r, _ in paired)
        pb = sum(b["verdict"] == "PROVED" for _, b in paired)
        gained = [(r["instance"], r["qi"]) for r, b in paired
                  if r["verdict"] == "PROVED" and b["verdict"] != "PROVED"]
        lost = [(r["instance"], r["qi"]) for r, b in paired
                if r["verdict"] != "PROVED" and b["verdict"] == "PROVED"]
        walls = [r["wall"] for r, _ in paired if r.get("wall") is not None]
        by_group = {}
        for g, ins in GROUPS:
            pg = [(r, b) for r, b in paired if r["instance"] in ins]
            if pg:
                by_group[g] = dict(
                    n=len(pg), proved=sum(r["verdict"] == "PROVED"
                                          for r, _ in pg),
                    proved_gb_bs=sum(b["verdict"] == "PROVED" for _, b in pg))
                by_group[g]["delta"] = by_group[g]["proved"] - \
                    by_group[g]["proved_gb_bs"]
        abl.append(dict(method=m, n_rows=len(rs),
                        n_planned=n_planned_for(m, set(G.INSTANCES)),
                        n_paired=len(paired), proved=pv, proved_gb_bs=pb,
                        delta=pv - pb, n_gained=len(gained),
                        n_lost=len(lost), gained=gained, lost=lost,
                        timeouts=sum(r["verdict"] == "TIMEOUT"
                                     for r, _ in paired),
                        errors=sum(r["verdict"] == "ERROR" for r, _ in paired),
                        median_wall=_f(np.median(walls)) if walls else None,
                        by_group=by_group))

    # ------------------------------------------------------------- checks
    n_main_rows = sum(1 for r in rows if r["method"] in main_m)
    n_main_planned = len(planned) * len(main_m)
    complete_rows = n_main_rows >= n_main_planned
    cov_rows = f"{len(rows)} rows ({n_main_rows}/{n_main_planned} main runs)"
    checks = []
    # E24-a / E24-b
    if gates_doc is None:
        checks.append(_check("E24-a", None, False, "gates not run"))
        checks.append(_check("E24-b", None, False, "gates not run"))
    else:
        cov = f"{len(gates_doc['instances'])}/{len(G.INSTANCES)} instances"
        fa = {n: dict(worst_rel_err=r["a"].get("worst_rel_err"),
                      failing=[k for k, v in r["a"].get("encodings", {}).items()
                               if not v.get("passed")] +
                      [f"layer{l_['layer']}:{k}"
                       for l_ in r["a"].get("layers", [])
                       for k, v in l_["encodings"].items()
                       if not v.get("passed") or not v.get(
                           "right_tail", {}).get("passed", True)],
                      error=r["a"].get("error"))
              for n, r in gates_doc["per_instance"].items()
              if not r["a"].get("passed")}
        rt = [v["right_tail"]["rel_err"]
              for r in gates_doc["per_instance"].values()
              for l_ in r["a"].get("layers", [])
              for v in l_["encodings"].values() if "right_tail" in v]
        checks.append(_check(
            "E24-a", gates_doc["E24_a"]["passed"], gates_doc["complete"], cov,
            worst_rel_err=gates_doc["E24_a"]["worst_rel_err"],
            worst_right_tail_rel_err=max(rt) if rt else None,
            tol=gates_doc["E24_a"]["tol"], failures=fa,
            written=gates_doc["written"]))
        fb = {}
        for n, r in gates_doc["per_instance"].items():
            for es in r["b"].get("edge_sets", []):
                if not es.get("passed"):
                    fb.setdefault(n, []).append(dict(
                        edges=es.get("edges"), cert=es.get("cert"),
                        error=es.get("error"),
                        categories={k: dict(n_violations=c["n_violations"],
                                            worst=c["worst_violation"])
                                    for k, c in es.get("categories",
                                                       {}).items()
                                    if not c["passed"]}))
            if r["b"].get("error"):
                fb.setdefault(n, []).append(dict(error=r["b"]["error"]))
        n_chk = n_raw = 0
        raw_cat = Counter()
        for r in gates_doc["per_instance"].values():
            for es in r["b"].get("edge_sets", []):
                for kc, c in es.get("categories", {}).items():
                    n_chk += c["n_values_checked"]
                    n_raw += sum(c["n_raw_violations_gt0"].values())
                    raw_cat[kc] += sum(c["n_raw_violations_gt0"].values())
        checks.append(_check(
            "E24-b", gates_doc["E24_b"]["passed"], gates_doc["complete"], cov,
            n_values_checked=n_chk,
            n_raw_violations_gt0=n_raw,
            n_raw_violations_by_category=dict(raw_cat),
            note_raw=("values beyond a certified line by a positive amount "
                      "below the tolerance (floating-point level; the c2 "
                      "margin M2 h^2/8 has no rounding allowance and drops "
                      "below the power-basis vs Cox-de Boor evaluation "
                      "difference on very narrow intervals: interval "
                      "widths go down to 1e-6 of the grid span)")
            if n_raw else None,
            worst_violation_normalised=gates_doc["E24_b"][
                "worst_violation_normalised"],
            worst_violation_raw=gates_doc["E24_b"]["worst_violation_raw"],
            tol=gates_doc["E24_b"]["tol"], failures=fb,
            written=gates_doc["written"]))
    # E24-c
    vc = [dict(method=r["method"], instance=r["instance"], qi=r["qi"],
               qid=r["qid"], cex_from=sorted(cex[(r["instance"], r["qid"])]))
          for r in rows + rerun_rows
          if r.get("verdict") == "PROVED" and (r["instance"], r["qid"]) in cex]
    checks.append(_check("E24-c", not vc, complete_rows, cov_rows,
                         n_queries_with_cex=sum(1 for k in planned.items()
                                                if (k[0][0], k[1]) in cex),
                         n_violations=len(vc), violations=vc))
    # E24-d
    vd = [dict(method=r["method"], instance=r["instance"], qi=r["qi"],
               source=r.get("source"))
          for r in rows + rerun_rows
          if r.get("verdict") == "FALSIFIED" and not r.get("cex_reexec")]
    checks.append(_check("E24-d", not vd, complete_rows, cov_rows,
                         n_falsified=sum(r.get("verdict") == "FALSIFIED"
                                         for r in rows),
                         n_violations=len(vd), violations=vd))
    # E24-e
    if not audit_rows:
        checks.append(_check("E24-e", None, False, "audit not run"))
    else:
        aq = {(r["instance"], int(r["qi"])): r for r in audit_rows}
        fails = []
        worst_gap = None
        for (n, qi), r in sorted(aq.items()):
            if r.get("error"):
                fails.append(dict(instance=n, qi=qi, error=r["error"],
                                  traceback=r.get("traceback")))
                continue
            for m, rec in r["models"].items():
                if not rec.get("passed"):
                    fails.append(dict(instance=n, qi=qi, model=m,
                                      **{k: rec.get(k) for k in (
                                          "bound", "gap_to_attack",
                                          "per_row_le_attack_point",
                                          "min_slack", "error")}))
                g_ = rec.get("gap_to_attack", rec.get("min_slack"))
                if g_ is not None:
                    worst_gap = g_ if worst_gap is None else min(worst_gap, g_)
        rc = _audit_rows_check(rows, audit_rows)
        cov = (f"{len(aq)}/{len(planned)} queries audited x "
               f"{len(AUDIT_MODELS)} models; {rc['n_rows_with_bounds']} "
               f"GenBaB rows with reported bounds checked")
        checks.append(_check(
            "E24-e", not fails and rc["n_violations"] == 0,
            len(aq) >= len(planned) and complete_rows, cov,
            models=AUDIT_MODELS,
            root_bound_method=dict(Counter(
                f"{m}: {rec.get('method')}" for r in aq.values()
                for m, rec in r.get("models", {}).items())),
            n_killed=sum(bool(r.get("killed")) for r in aq.values()),
            n_root_failures=len(fails),
            root_failures=fails,
            worst_root_slack=worst_gap,
            reported_bounds=rc))
    # E24-f
    vf = [dict(method=r["method"], instance=r["instance"], qi=r["qi"],
               verdict=r.get("verdict"), wall=r.get("wall"),
               t_child=r.get("t_child_end_since_launch"))
          for r in rows + rerun_rows
          if r.get("verdict") != "TIMEOUT" and (
              (r.get("wall") or 0) > G.T_LIM or
              (r.get("t_child_end_since_launch") or 0) > G.T_LIM)]
    checks.append(_check("E24-f", not vf, complete_rows, cov_rows,
                         n_timeout=sum(r.get("verdict") == "TIMEOUT"
                                       for r in rows),
                         n_relabelled_timeout=sum(
                             "verdict_before_limit" in r for r in rows),
                         max_wall_non_timeout=max(
                             [r["wall"] for r in rows if r.get("wall")
                              is not None and r.get("verdict") != "TIMEOUT"],
                             default=None),
                         n_violations=len(vf), violations=vf))
    # E24-g
    vg, n_g = [], 0
    for r in rows:
        mem = {"nat-alpha": "alpha-crown", "nat-beta": "bab-beta-crown"}.get(
            r["method"])
        if mem is None:
            continue
        o = e19.get((r["instance"], r["qid"], mem))
        if o is None:
            continue
        v19 = _e19_decided(o)
        v24 = r.get("verdict") if r.get("verdict") in DECIDED else None
        if v19 is None or v24 is None:
            continue
        n_g += 1
        if v19 != v24:
            vg.append(dict(method=r["method"], instance=r["instance"],
                           qi=r["qi"], qid=r["qid"], e24=v24, e19=v19,
                           e19_raw=o.get("verdict"), wall=r.get("wall")))
    checks.append(_check("E24-g", not vg, complete_rows, cov_rows,
                         n_compared=n_g, n_violations=len(vg),
                         violations=vg))
    # E24-h
    vh = [dict(method=r["method"], instance=r["instance"], qi=r["qi"],
               verdict=r.get("verdict"), returncode=r.get("returncode"),
               error=(r.get("error") or "")[-1500:])
          for r in rows + rerun_rows
          if r.get("verdict") == "ERROR" or (
              not r.get("killed") and r.get("returncode") not in (0, None))]
    checks.append(_check("E24-h", not vh, complete_rows, cov_rows,
                         n_crashes=len(vh), crashes=vh))
    # E24-i
    if not rerun_rows:
        checks.append(_check("E24-i", None, False, "rerun not run"))
    else:
        ci = compare_rerun(rows_all, rerun_rows)
        n_tasks = len(rerun_tasks())
        checks.append(_check("E24-i", ci["n_diffs"] == 0,
                             ci["n_rerun_rows"] >= n_tasks and complete_rows,
                             f"{ci['n_rerun_rows']}/{n_tasks} re-runs",
                             **ci))

    doc = dict(
        id=G.ID, rendered=time.strftime("%Y-%m-%d %H:%M:%S"),
        coverage=dict(rows=len(rows), rows_raw_lines=len(rows_all),
                      main_rows=n_main_rows, main_planned=n_main_planned,
                      complete=complete_rows,
                      per_method={m: f"{sum(r['method'] == m for r in rows)}/"
                                     f"{n_planned_for(m, set(G.INSTANCES))}"
                                  for m in methods_present},
                      audit=len({(r['instance'], r['qi'])
                                 for r in audit_rows}),
                      rerun=len(rerun_rows),
                      gates=gates_doc is not None),
        t_lim=G.T_LIM, methods=G.METHODS, main=G.MAIN,
        ceiling_rule="queries minus those with a re-executed counterexample "
                     "from any E24 method, the shared attack, the sampler, "
                     "or the E15/E19 recorded results",
        groups=groups, per_instance=per_inst, ablations=abl, checks=checks)
    out_dir = Path(out_dir) if out_dir is not None else G.RES
    out_json = out_dir / f"{G.OUT_ID}.json"
    out_json.write_text(json.dumps(doc, indent=1, default=_jsonable))
    md = _render_md(doc)
    (out_dir / f"{G.OUT_ID}.md").write_text(md, encoding="utf-8")
    print(f"[e24 render] {len(rows)} rows ({n_main_rows}/{n_main_planned} "
          f"main) -> {out_json.name}, {G.ID}.md ({time.time() - t0:.1f} s)",
          flush=True)
    for c in checks:
        print(f"  {c['id']}: {c['status']} [{c['coverage']}]", flush=True)
    return doc


def _cell(st):
    if st is None:
        return "-"
    return f"{st['proved']} [{st['n_rows']}/{st['n_planned']}]"


def _cell2(st):
    if st is None or not st["n_rows"]:
        return "-"
    med = "-" if st["median_wall"] is None else f"{st['median_wall']:.1f}"
    return (f"{st['falsified']}/{st['unknown']}/{st['timeout']}/"
            f"{st['error']} · {med}")


def _render_md(doc):
    cv = doc["coverage"]
    L = ["# E24: GenBaB vs the native KAN members (degree 3 + SiLU)\n"]
    L.append(f"Rendered {doc['rendered']}. Coverage: {cv['rows']} rows, main "
             f"runs {cv['main_rows']}/{cv['main_planned']}"
             + (" (complete)" if cv["complete"] else " (PARTIAL: the run is "
                "in progress; counts are over the rows present)")
             + f"; audit {cv['audit']} queries; rerun {cv['rerun']} rows; "
             f"gates {'present' if cv['gates'] else 'not run'}.\n")
    L.append("Per method rows / planned: " + ", ".join(
        f"`{m}` {v}" for m, v in cv["per_method"].items()) + ".\n")
    L.append(f"{doc['t_lim']:.0f} s end-to-end per (query, method), fresh "
             "process, killed from outside; over-limit = TIMEOUT = not "
             "proved. Ceiling = " + doc["ceiling_rule"] + " (computed over "
             "every planned query, run or not).\n")
    mm = [m for m in doc["main"]]
    L.append("## Proved (cells: proved [rows/planned]) against the ceiling\n")
    L.append("| instance / group | # | ceiling | " + " | ".join(
        f"`{m}`" for m in mm) + " |")
    L.append("|---|---|---|" + "---|" * len(mm))

    def line(lab, d, bold=False):
        b = "**" if bold else ""
        L.append(f"| {b}{lab}{b} | {d['n_queries']} | {d['ceiling']} | "
                 + " | ".join(_cell(d["methods"].get(m)) for m in mm) + " |")

    for g, ins in GROUPS:
        for n in ins:
            line(n, doc["per_instance"][n])
        line(g, doc["groups"][g], True)
    line("all", doc["groups"]["all"], True)
    L.append("")
    L.append("## FALSIFIED / UNKNOWN / TIMEOUT / ERROR · median end-to-end "
             "s\n")
    L.append("| instance / group | " + " | ".join(f"`{m}`" for m in mm) + " |")
    L.append("|---|" + "---|" * len(mm))
    for g, ins in GROUPS:
        for n in ins:
            d = doc["per_instance"][n]
            L.append(f"| {n} | " + " | ".join(_cell2(d["methods"].get(m))
                                               for m in mm) + " |")
        d = doc["groups"][g]
        L.append(f"| **{g}** | " + " | ".join(_cell2(d["methods"].get(m))
                                              for m in mm) + " |")
    d = doc["groups"]["all"]
    L.append("| **all** | " + " | ".join(_cell2(d["methods"].get(m))
                                         for m in mm) + " |")
    L.append("")
    other = [m for m in doc["groups"]["all"]["methods"] if m not in mm]
    if other:
        L.append("Other methods present (all instances): " + "; ".join(
            f"`{m}` proved {doc['groups']['all']['methods'][m]['proved']} "
            f"[{doc['groups']['all']['methods'][m]['n_rows']}/"
            f"{doc['groups']['all']['methods'][m]['n_planned']}]"
            for m in other) + ".\n")
    da = doc["groups"]["all"]["methods"]
    notes = []
    for m in mm:
        s = da.get(m)
        if s and (s["n_cex_unconfirmed"] or s["n_all_node_split"]
                  or s["n_internal_timeout"]):
            notes.append(f"`{m}`: {s['n_cex_unconfirmed']} unconfirmed "
                         f"counterexamples (counted UNKNOWN), "
                         f"{s['n_all_node_split']} 'all nodes are split', "
                         f"{s['n_internal_timeout']} internal BaB timeouts")
    if notes:
        L.append("Notes: " + "; ".join(notes) + ".\n")
    if doc["ablations"]:
        L.append("## Ablations (paired with `gb-bs` on the same queries)\n")
        L.append("| variant | rows/planned | paired | proved | proved "
                 "`gb-bs` | Δ proved | gained / lost | TO | ERR | median s |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in doc["ablations"]:
            med = "-" if r["median_wall"] is None else f"{r['median_wall']:.1f}"
            L.append(f"| `{r['method']}` | {r['n_rows']}/{r['n_planned']} | "
                     f"{r['n_paired']} | {r['proved']} | {r['proved_gb_bs']} "
                     f"| {r['delta']:+d} | {r['n_gained']} / {r['n_lost']} | "
                     f"{r['timeouts']} | {r['errors']} | {med} |")
        L.append("")
    L.append("## Registered checks (verbatim results)\n")
    for c in doc["checks"]:
        L.append(f"- **{c['id']}: {c['status']}** [{c['coverage']}]")
        kw = {k: v for k, v in c.items() if k not in (
            "id", "status", "passed", "complete", "coverage")}
        for k, v in kw.items():
            if isinstance(v, (list, dict)) and v:
                s = json.dumps(v, default=_jsonable)
                if len(s) > 4000:
                    s = s[:4000] + f" ... (truncated; full list in {G.ID}.json)"
                L.append(f"    - {k}: `{s}`")
            elif not isinstance(v, (list, dict)):
                L.append(f"    - {k}: {v}")
    L.append("")
    return "\n".join(L)
