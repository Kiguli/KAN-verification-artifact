"""E15 -- the member x benchmark matrix (Table 2, Table B.2, Fig. 2(b)).

Every member of the method family on every instance of benchmark release v2,
**loaded from the released files alone** (``benchmarks/nets`` +
``benchmarks/props``, via :mod:`bench_v2`):

=================  ==========================================================
member             implementation (all imported read-only)
=================  ==========================================================
ibp, ibp-elide     ``e13_crown.ibp_boxes`` / ``ibp_elide_margin``
crown-ibp, crown,  ``e13_crown.robust_rows`` (backward substitution,
crown-elide,       ``crown_member``); ``crown-best`` = max(crown, crown-elide)
crown-best
star-exact /       ``kanverify.reach`` + ``verify_from_stars`` (pwl: exact,
star-approx /      approx; cubic: hybrid, approx), the owner's ``max_stars``
star-hybrid
exact-milp         E6's big-M encoding (``e6_milp.build_milp``); robustness =
                   one MILP per rival class; boxes = min/max of the property
                   functional (CS3: the linear functional of (u, z) that is the
                   Euler step)
pwa-milp-K4        E10's uniform K=4 PWA abstraction (``build_pwa_milp``);
                   HiGHS node_limit=1000 per solve on 10-30 inputs, 60 s on
                   2-4 inputs; a capped solve reports the **dual bound**
=================  ==========================================================

Bound-only members (IBP, CROWN-style, PWA-MILP) certify CS3's Euler step by the
interval Euler step ``x + dt [N_lo, N_hi]`` (non-relational); the stars and the
exact MILP certify the relational step.

Stages (each caps work **per task**; there is no global timeout):

1. all instances with <= 30 inputs, every member, every released query;
2. ``fig_a``: the returned objects of every member on the degree-1 annulus
   query of ``fig:reach`` (x0 = [0.55, 0.35], eps = 0.15);
3. the 784-input instances: IBP, IBP-elide, CROWN-style (+elide, +best; plus
   crown-ibp at depth 2) on every released query, with <= 12 workers; the
   approx star is **read** from E9/E12a/E12b and every 10th query re-run.

Reuse rule, as run: on <= 30 inputs every member is re-run on every query (a
superset of the plan's deterministic 10 % re-run; it costs minutes), so the
reproduction gate G6 compares on every query the owning experiments measured;
Table 2 keeps quoting the owners' rows for the cells they own.  E15 times are
measured **under parallel load** and are for appendix Table B.2 only.

Gates G1-G9 (registered in ``experiments/DESIGN`` via the S0/E15 plan) are
recorded with pass/fail and every failure verbatim.

Usage: ``python experiments/e15_matrix.py [--quick] [--render-only]``
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp         # noqa: E402

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402
import crown_member as CM                                        # noqa: E402
import e10_competitors as E10                                    # noqa: E402
import e13_crown as E13                                          # noqa: E402
import e6_milp as E6                                             # noqa: E402
import mnist as MN                                               # noqa: E402
from kanverify import Star, box_star, hull, reach, verify_from_stars  # noqa: E402
from kanverify.lpstatus import milp_dual_bound                      # noqa: E402

ID = "e15_matrix"
TOL = 1e-9                   # G1/G4/G6
TOL_G3 = 1e-4                # |exact MILP - star exact| margin
K_PWA = 4
PWA_NODE_LIMIT = 1000        # 10-30 inputs, per solve
PWA_TIME_SMALL = 60.0        # 2-4 inputs, per solve (E10's setting)
PWA_TIME_SAFETY = 120.0      # 10-30 inputs: a per-solve wall safety net
MILP_BOX_WIDEN = 1e-12       # E6 builds [x0-eps, x0+eps]; boxes are widened
N_SAMP_BOX = 20000
SAMP_SEED = 7
ATTACK_SEED_784 = 707        # E9 / E12a / E12b: seed = 707 + test index
W_SMALL, W_784 = 22, 12

FIG_X0 = np.array([0.55, 0.35])
FIG_EPS = 0.15
FIG_M = np.array([[1.0, -1.0], [1.0, 1.0]])   # (y0 - y1, y0 + y1)

SMALL = [n for n in BV.INSTANCES
         if BV.group_of(n) not in ("mnist-d1", "fashion", "mnist-d2")]
BIG = [n for n in BV.INSTANCES if n not in SMALL]


def _f(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    return v


# ================================================================ workers

_CACHE = {}


def _load(name):
    if name not in _CACHE:
        net, spec, arrays = BV.load(name)
        geo = ([E6.region_affine(ly) for ly in net.layers]
               if BV.is_pwl_name(name) else None)
        _CACHE[name] = (net, spec, arrays, geo)
    return _CACHE[name]


def _in_box(x, lo, hi, tol=1e-9):
    x = np.asarray(x, float)
    return bool(np.all(x >= lo - tol) and np.all(x <= hi + tol))


def _misclassified(net, x, label):
    return int(net.predict(np.asarray(x, float)[None, :])[0]) != int(label)


def _pwa_solve(bd, c, sense, n_in):
    """One PWA-MILP; the bound is always the dual bound (sound when capped).

    Only an optimal or limit-stopped solve yields a bound
    (``kanverify.lpstatus.milp_dual_bound``); any other status yields ``None``,
    i.e. no certificate."""
    opts = ({"node_limit": PWA_NODE_LIMIT, "time_limit": PWA_TIME_SAFETY}
            if n_in >= 10 else {"time_limit": PWA_TIME_SMALL})
    t0 = time.perf_counter()
    res = milp(c=sense * np.asarray(c, float),
               constraints=LinearConstraint(bd["A"], bd["rl"], bd["ru"]),
               integrality=bd["integ"], bounds=Bounds(bd["blo"], bd["bhi"]),
               options=opts)
    db = milp_dual_bound(res, "E15.pwa")
    ok = db is not None and np.isfinite(db)
    return dict(bound=(float(sense) * float(db)) if ok else None,
                x=None if res.x is None else np.asarray(res.x, float),
                status=int(res.status), capped=bool(res.status != 0),
                nodes=getattr(res, "mip_node_count", None),
                secs=time.perf_counter() - t0)


def _robust_verdict(net, bound, own_x, lo, hi, label, am, ax, own_src):
    """E13's D6 rule: ROBUST iff bound > 0; else the member's own candidate,
    then the shared attack point -- only a re-executed misclassification is
    FALSIFIED."""
    if bound is not None and bound > 0:
        return "ROBUST", None, None
    if own_x is not None:
        x = np.clip(np.asarray(own_x, float), lo, hi)
        if _misclassified(net, x, label):
            return "FALSIFIED", own_src, True
    if am is not None and am < 0 and ax is not None:
        x = np.clip(np.asarray(ax, float), lo, hi)
        if _misclassified(net, x, label):
            return "FALSIFIED", "attack", True
    return "UNKNOWN", None, None


def run_robust_small(task):
    """Every member on a chunk of robustness queries of one <=30-input net."""
    name, qs, members = task["name"], task["q"], task["members"]
    net, spec, arrays, geo = _load(name)
    tname, arm = BV.task_arm(name)
    ms = BV.MAX_STARS[tname]
    allq = BV.robust_queries(spec, arrays)
    out = []
    for qi in qs:
        q = allq[qi]
        x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
        base = dict(kind="query", instance=name, group=BV.group_of(name),
                    arm=arm, qid=q["qid"], pos=q["pos"], idx=q["idx"],
                    eps=float(eps), label=int(label))
        # ---- IBP + CROWN family (E13's function; it runs the shared attack
        # C.attack_margin and the shared 20,000-sample floor)
        rr, am, ax, (slo, shi) = E13.robust_rows(net, x0, eps, label,
                                                 dict(base), name)
        attack = dict(attack_margin=float(am),
                      attack_witness=bool(am < 0 and _misclassified(
                          net, np.clip(ax, lo, hi), label)))
        if "bound-family" in members:
            for r in rr:
                out.append(dict(
                    base, member=r["method"], bound=_f(r["bound"]),
                    verdict=r["verdict"], witness_source=r["witness_source"],
                    cex_confirmed=r["cex_confirmed"], secs=_f(r["secs"]),
                    width_ratio=_f(r.get("width_ratio")),
                    box_sound=r.get("box_sound"), **attack))
        # ---- stars
        for mode in [m[5:] for m in members if m.startswith("star-")]:
            t0 = time.perf_counter()
            inp = box_star(lo, hi)
            stars, st = reach(net, inp, mode=mode, max_stars=ms, tighten=True)
            r = verify_from_stars(net, stars, st, inp, x0, eps, label)
            secs = time.perf_counter() - t0
            clo, chi = hull(stars, net.widths[-1])
            cex = r.counterexample
            cex_ok = (None if cex is None else bool(
                _in_box(cex, lo, hi) and _misclassified(net, cex, label)))
            v, src = r.status, None
            if v == "FALSIFIED":
                src = "star" if cex_ok else None
            out.append(dict(
                base, member=f"star-{mode}", bound=_f(r.margin), verdict=v,
                witness_source=src, cex_confirmed=cex_ok, secs=_f(secs),
                stars_out=int(st.stars_out),
                split_truncated=bool(st.split_truncated),
                width_ratio=_f(E13.wr(clo, chi, slo, shi)),
                box_sound=E13.box_sound(clo, chi, slo, shi, tol=TOL),
                **attack))
        # ---- exact MILP (E6's encoding, E6's solver settings)
        if "exact-milp" in members:
            t0 = time.perf_counter()
            prob = E6.build_milp(net, geo, x0, eps)
            fun, dual, bx, st_ = np.inf, np.inf, None, 0
            for j in range(net.widths[-1]):
                if j == label:
                    continue
                res, _ = E6.solve_margin(prob, label, j)
                st_ = max(st_, int(res.status))
                db = milp_dual_bound(res, "E15.exact-milp")
                if db is None or not np.isfinite(db):
                    dual = None                      # no certificate
                elif dual is not None:
                    dual = min(dual, float(db))
                if res.fun is not None and float(res.fun) < fun:
                    fun, bx = float(res.fun), res.x[prob["x_in"]].copy()
            secs = time.perf_counter() - t0
            if dual is not None and dual > 0:
                v, src, ok = "ROBUST", None, None
            else:
                v, src, ok = _robust_verdict(net, None, bx, lo, hi, label,
                                             None, None, "milp-argmin")
            out.append(dict(
                base, member="exact-milp", bound=_f(dual), margin_fun=_f(fun),
                verdict=v, verdict_e6=("UNKNOWN" if st_ != 0 else
                                       "ROBUST" if fun > 0 else "FALSIFIED"),
                witness_source=src, cex_confirmed=ok, secs=_f(secs),
                milp_status=st_, n_bin=int(prob["n_bin"]),
                n_var=int(prob["nvar"]), **attack))
        # ---- PWA-MILP, K = 4
        if "pwa-milp-K4" in members:
            t0 = time.perf_counter()
            bd = E10.build_pwa_milp(net, lo, hi, K_PWA)
            best, bx, capped, nodes, n_solve, nofin = np.inf, None, 0, 0, 0, 0
            for j in range(net.widths[-1]):
                if j == label:
                    continue
                r = _pwa_solve(bd, E10.milp_margin(bd, label, j), 1,
                               net.widths[0])
                n_solve += 1
                capped += int(r["capped"])
                nodes += int(r["nodes"] or 0)
                if r["bound"] is None:
                    nofin += 1
                    best = None
                    break
                if r["bound"] < best:
                    best = r["bound"]
                    bx = None if r["x"] is None else r["x"][:net.widths[0]]
            secs = time.perf_counter() - t0
            v, src, ok = _robust_verdict(net, best, bx, lo, hi, label, am, ax,
                                         "pwa-argmin")
            out.append(dict(
                base, member="pwa-milp-K4", bound=_f(best), verdict=v,
                witness_source=src, cex_confirmed=ok, secs=_f(secs),
                n_solves=n_solve, n_capped=capped, n_no_dual=nofin,
                mip_nodes=nodes, n_bin=int(bd["n_bin"]),
                n_var=int(bd["n_var"]),
                node_limit=(PWA_NODE_LIMIT if net.widths[0] >= 10 else None),
                time_limit=(PWA_TIME_SAFETY if net.widths[0] >= 10
                            else PWA_TIME_SMALL), **attack))
        # the attack itself, as a pseudo-member (pooled F source); emitted by
        # the task that owns the bound family, so exactly once per query
        if "bound-family" not in members:
            continue
        out.append(dict(base, member="attack", bound=float(am),
                        verdict=("FALSIFIED" if attack["attack_witness"]
                                 else "UNKNOWN"),
                        witness_source=("attack" if attack["attack_witness"]
                                        else None),
                        cex_confirmed=(True if attack["attack_witness"]
                                       else None), secs=None, **attack))
    return out


# ---------------------------------------------------------------- boxes

def _functional(spec, b):
    """The property's physical functional(s) of (u, z): returns a list of
    ``(name, a_u, a_z, const)`` with value = a_u . u + a_z . z + const."""
    norm = spec["normalisation"]
    mu = np.asarray(norm["output"]["mu"], float)
    sd = np.asarray(norm["output"]["sd"], float)
    n_out = len(mu)
    n_in = len(b["lo"])
    if b["rule"] in ("euler_in_T", "euler_prey_pos"):
        c = np.asarray(norm["input"]["x_center"], float)
        h = np.asarray(norm["input"]["x_halfspan"], float)
        dt = float(b["dt"])
        out = []
        for i in range(n_out if b["rule"] == "euler_in_T" else 1):
            au = np.zeros(n_in)
            au[i] = h[i]
            az = np.zeros(n_out)
            az[i] = dt * sd[i]
            out.append((f"S{i}", au, az, float(c[i] + dt * mu[i])))
        return out
    az = np.zeros(n_out)
    az[0] = sd[0]
    return [("y", np.zeros(n_in), az, float(mu[0]))]


def _interval_of(fun, lo_u, hi_u, zlo, zhi):
    """Interval of a_u.u + a_z.z + c given independent u and z intervals
    (the non-relational interval Euler step of the bound-only members)."""
    _, au, az, c = fun
    lo = c + np.sum(np.where(au >= 0, au * lo_u, au * hi_u)) + \
        np.sum(np.where(az >= 0, az * zlo, az * zhi))
    hi = c + np.sum(np.where(au >= 0, au * hi_u, au * lo_u)) + \
        np.sum(np.where(az >= 0, az * zhi, az * zlo))
    return float(lo), float(hi)


def _box_verdict(rule, thr, target, cert, samp):
    """cert/samp: dict functional-name -> (lo, hi).  Returns (verdict,
    sample_violates)."""
    if rule == "enclosure":
        return "ENCLOSED", False
    if rule == "sup_y_lt":
        return ("PROVED" if cert["y"][1] < thr else None), samp["y"][1] >= thr
    if rule == "inf_y_gt":
        return ("PROVED" if cert["y"][0] > thr else None), samp["y"][0] <= thr
    if rule == "abs_y_le":
        m = max(abs(cert["y"][0]), abs(cert["y"][1]))
        s = max(abs(samp["y"][0]), abs(samp["y"][1]))
        return ("PROVED" if m <= thr else None), s > thr
    if rule == "euler_prey_pos":
        return ("PROVED" if cert["S0"][0] > thr else None), samp["S0"][0] <= thr
    if rule == "euler_in_T":
        tl, th = target["lo"], target["hi"]
        ok = all(cert[f"S{i}"][0] >= tl[i] and cert[f"S{i}"][1] <= th[i]
                 for i in range(len(tl)))
        bad = any(samp[f"S{i}"][0] < tl[i] or samp[f"S{i}"][1] > th[i]
                  for i in range(len(tl)))
        return ("PROVED" if ok else None), bad
    raise KeyError(rule)


def _box_bound(rule, thr, target, cert):
    """A scalar 'certified value of the property functional' for the row:
    positive = property holds with that slack (enclosure: the width)."""
    if rule == "enclosure":
        return cert["y"][1] - cert["y"][0]
    if rule == "sup_y_lt":
        return thr - cert["y"][1]
    if rule == "inf_y_gt":
        return cert["y"][0] - thr
    if rule == "abs_y_le":
        return thr - max(abs(cert["y"][0]), abs(cert["y"][1]))
    if rule == "euler_prey_pos":
        return cert["S0"][0] - thr
    if rule == "euler_in_T":
        tl, th = target["lo"], target["hi"]
        return min(min(cert[f"S{i}"][0] - tl[i], th[i] - cert[f"S{i}"][1])
                   for i in range(len(tl)))
    raise KeyError(rule)


def run_boxes(task):
    """Every member on a chunk of box queries of one 2-input regression net."""
    name, qs, members = task["name"], task["q"], task["members"]
    net, spec, arrays, geo = _load(name)
    tname, arm = BV.task_arm(name)
    ms = BV.MAX_STARS[tname]
    boxes = BV.box_queries(spec)
    n_in, n_out = net.widths[0], net.widths[-1]
    out = []
    for bi in qs:
        b = boxes[bi]
        lo, hi = b["lo"], b["hi"]
        funs = _functional(spec, b)
        base = dict(kind="box", instance=name, group=BV.group_of(name),
                    arm=arm, qid=b["qid"], prop=b["prop"], rule=b["rule"])
        # attainable: uniform + every corner + face centres (E13's sampler)
        U = E13.sample_box(net, lo, hi, N_SAMP_BOX, SAMP_SEED)
        Z = net.forward(U)
        samp, s_arg = {}, {}
        for fn in funs:
            v = U @ fn[1] + Z @ fn[2] + fn[3]
            samp[fn[0]] = (float(v.min()), float(v.max()))
            s_arg[fn[0]] = (U[int(np.argmin(v))], U[int(np.argmax(v))])
        s_verdict = _box_verdict(b["rule"], b["threshold"], b["target"],
                                 samp, samp)[1]

        def emit(member, cert, secs, exact=False, extra=None, wit=None):
            v, _ = _box_verdict(b["rule"], b["threshold"], b["target"], cert,
                                samp)
            src, ok = None, None
            if v is None:
                if s_verdict:
                    v, src, ok = "FALSIFIED", "sample", True
                elif exact and wit is not None:
                    v, src, ok = "FALSIFIED", "milp-argmin", True
                else:
                    v = "UNKNOWN"
            cs = all(cert[k][0] <= samp[k][0] + TOL and
                     cert[k][1] >= samp[k][1] - TOL for k in cert)
            cs7 = all(cert[k][0] <= samp[k][0] + 1e-7 and
                      cert[k][1] >= samp[k][1] - 1e-7 for k in cert)
            wr = float(np.mean([(cert[k][1] - cert[k][0])
                                / max(samp[k][1] - samp[k][0], 1e-12)
                                for k in cert]))
            r = dict(base, member=member, verdict=v,
                     bound=_f(_box_bound(b["rule"], b["threshold"],
                                         b["target"], cert)),
                     cert={k: [float(a), float(c)] for k, (a, c) in cert.items()},
                     samp={k: [float(a), float(c)] for k, (a, c) in samp.items()},
                     width_ratio=wr, box_sound=bool(cs), box_sound_1e7=bool(cs7),
                     witness_source=src, cex_confirmed=ok, secs=_f(secs))
            if extra:
                r.update(extra)
            out.append(r)

        # ---- IBP
        if "ibp" in members:
            t0 = time.perf_counter()
            zlo, zhi, _ = E13.ibp_boxes(net, lo, hi)
            secs = time.perf_counter() - t0
            emit("ibp", {fn[0]: _interval_of(fn, lo, hi, zlo, zhi)
                         for fn in funs}, secs)
        # ---- CROWN-style (E13's box policy "crown")
        if "crown" in members:
            t0 = time.perf_counter()
            zlo, zhi = CM.output_box(net, lo, hi, intermediates="crown")
            secs = time.perf_counter() - t0
            emit("crown", {fn[0]: _interval_of(fn, lo, hi, zlo, zhi)
                           for fn in funs}, secs)
        # ---- stars: relational (CS3: the Euler map applied to each star)
        for mode in [m[5:] for m in members if m.startswith("star-")]:
            t0 = time.perf_counter()
            stars, st = reach(net, box_star(lo, hi), mode=mode, max_stars=ms,
                              tighten=True)
            cert = {}
            if all(not np.any(fn[1]) for fn in funs):
                # a functional of z alone: the owners' path (hull of the
                # output stars, then the output map) -- the same LPs E5/E10 ran
                zlo, zhi = hull(stars, n_out)
                cert = {fn[0]: _interval_of(fn, lo, hi, zlo, zhi)
                        for fn in funs}
                funs_rel = []
            else:
                funs_rel = funs
            for fn in funs_rel:
                _, au, az, cc = fn
                vals_lo, vals_hi = [], []
                for s in stars:
                    E = np.zeros(s.n_pred)
                    E[:n_in] = au
                    w = az @ s.V + E              # functional on the predicate
                    ss = Star(np.array([az @ s.c + cc]), w[None, :], s.C, s.d)
                    l_, h_ = ss.bounds()
                    vals_lo.append(float(l_[0]))
                    vals_hi.append(float(h_[0]))
                cert[fn[0]] = (min(vals_lo), max(vals_hi))
            secs = time.perf_counter() - t0
            emit(f"star-{mode}", cert, secs, exact=False,
                 extra=dict(stars_out=int(st.stars_out),
                            split_truncated=bool(st.split_truncated)))
        # ---- exact MILP on the widened box (E6's encoding)
        if "exact-milp" in members:
            t0 = time.perf_counter()
            x0 = (lo + hi) / 2.0
            ev = (hi - lo) / 2.0 + MILP_BOX_WIDEN
            prob = E6.build_milp(net, geo, x0, ev)
            con = LinearConstraint(prob["A"], prob["clb"], prob["cub"])
            bnd = Bounds(prob["v_lb"], prob["v_ub"])
            cert, wit, st_, nodual = {}, None, 0, 0
            reexec = {k: list(v) for k, v in samp.items()}
            for fn in funs:
                _, au, az, cc = fn
                c = np.zeros(prob["nvar"])
                c[prob["x_in"]] += au
                c[prob["x_out"]] += az
                ends = []
                for sense in (1.0, -1.0):
                    res = milp(sense * c, constraints=con,
                               integrality=prob["integ"], bounds=bnd)
                    st_ = max(st_, int(res.status))
                    db = milp_dual_bound(res, "E15.exact-milp-box")
                    if db is None or not np.isfinite(db):
                        nodual += 1
                        ends.append(-sense * np.inf)
                    else:
                        ends.append(sense * float(db) + cc)
                    if res.x is not None:
                        # the exact optimiser, re-executed on the network
                        xs = np.clip(res.x[prob["x_in"]], lo, hi)
                        zz = net.forward(xs[None, :])[0]
                        val = float(au @ xs + az @ zz + cc)
                        reexec[fn[0]][0] = min(reexec[fn[0]][0], val)
                        reexec[fn[0]][1] = max(reexec[fn[0]][1], val)
                        rx = {k: tuple(v) for k, v in reexec.items()}
                        if wit is None and _box_verdict(
                                b["rule"], b["threshold"], b["target"], rx,
                                rx)[1]:
                            wit = xs
                cert[fn[0]] = (ends[0], ends[1])
            secs = time.perf_counter() - t0
            emit("exact-milp", cert, secs, exact=True, wit=wit,
                 extra=dict(milp_status=st_, n_bin=int(prob["n_bin"]),
                            n_no_dual=nodual, box_widened=MILP_BOX_WIDEN))
        # ---- PWA-MILP K = 4, min/max of every output coordinate
        if "pwa-milp-K4" in members:
            t0 = time.perf_counter()
            bd = E10.build_pwa_milp(net, lo, hi, K_PWA)
            zlo, zhi = np.full(n_out, -np.inf), np.full(n_out, np.inf)
            capped, nofin = 0, 0
            for qq in range(n_out):
                for sense in (1, -1):
                    r = _pwa_solve(bd, E10.milp_out(bd, qq), sense, n_in)
                    capped += int(r["capped"])
                    if r["bound"] is None:
                        nofin += 1
                        continue
                    if sense == 1:
                        zlo[qq] = r["bound"]
                    else:
                        zhi[qq] = r["bound"]
            secs = time.perf_counter() - t0
            emit("pwa-milp-K4", {fn[0]: _interval_of(fn, lo, hi, zlo, zhi)
                                 for fn in funs}, secs,
                 extra=dict(n_capped=capped, n_no_dual=nofin,
                            n_solves=2 * n_out, time_limit=PWA_TIME_SMALL))
        # sampled attainability as the pooled-F pseudo-member
        out.append(dict(base, member="attack",
                        verdict=("FALSIFIED" if s_verdict else "UNKNOWN"),
                        witness_source=("sample" if s_verdict else None),
                        cex_confirmed=(True if s_verdict else None),
                        samp={k: [float(a), float(c)] for k, (a, c)
                              in samp.items()}, secs=None, bound=None))
    return out


# ------------------------------------------------------------ 784 inputs

def run_784(task):
    """IBP + CROWN family on a chunk of 784-input queries; every 10th query
    also re-runs the approx star of the owning experiment."""
    name, qs, recorded = task["name"], task["q"], task["recorded"]
    net, spec, arrays, _ = _load(name)
    arm = BV.task_arm(name)[1]
    allq = BV.robust_queries(spec, arrays)
    deep = len(net.layers) > 1
    out = []
    for qi in qs:
        q = allq[qi]
        x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
        base = dict(kind="query", instance=name, group=BV.group_of(name),
                    arm=arm, qid=q["qid"], pos=q["pos"], idx=q["idx"],
                    eps=float(eps), eps255=q["eps255"], label=int(label))
        t0 = time.perf_counter()
        am, ax = MN.attack_margin_hd(net, x0, eps, label,
                                     seed=ATTACK_SEED_784 + q["idx"])
        s_att = time.perf_counter() - t0
        aw = bool(am < 0 and _misclassified(net, np.clip(ax, lo, hi), label))
        attack = dict(attack_margin=float(am), attack_witness=aw)
        # IBP / IBP-elide
        t0 = time.perf_counter()
        olo, ohi, boxes = E13.ibp_boxes(net, lo, hi)
        m_ibp = E13.ibp_margin(olo, ohi, label)
        s_ibp = time.perf_counter() - t0
        t1 = time.perf_counter()
        m_el = E13.ibp_elide_margin(net, boxes, label)
        s_el = s_ibp + time.perf_counter() - t1
        for mb, m, s in (("ibp", m_ibp, s_ibp), ("ibp-elide", m_el, s_el)):
            v, src, ok = _robust_verdict(net, m, None, lo, hi, label, am, ax,
                                         None)
            out.append(dict(base, member=mb, bound=float(m), verdict=v,
                            witness_source=src, cex_confirmed=ok,
                            secs=float(s), **attack))
        # CROWN family
        pols = [("crown", "crown")] + ([("crown-ibp", "ibp")] if deep else [])
        packs = {}
        for mb, pol in pols:
            t0 = time.perf_counter()
            stk = CM.crown_stack(net, lo, hi, intermediates=pol)
            m = CM.margin(net, lo, hi, label, stack=stk)
            packs[mb] = (m, time.perf_counter() - t0, stk)
        t0 = time.perf_counter()
        me = CM.margin(net, lo, hi, label, elide=True,
                       stack=packs["crown"][2])
        packs["crown-elide"] = (me, packs["crown"][1]
                                + time.perf_counter() - t0, None)
        best = max(packs["crown"][0]["bound"], me["bound"])
        packs["crown-best"] = ((packs["crown"][0] if packs["crown"][0]["bound"]
                                >= best else me), packs["crown-elide"][1], None)
        for mb in [p[0] for p in pols] + ["crown-elide", "crown-best"]:
            m, s, _ = packs[mb]
            v, src, ok = _robust_verdict(net, m["bound"], m["x"], lo, hi,
                                         label, am, ax, "crown-argmin")
            out.append(dict(base, member=mb, bound=float(m["bound"]),
                            verdict=v, witness_source=src, cex_confirmed=ok,
                            secs=float(s), **attack))
        # the owner's approx star: read, and re-run on every 10th query
        rec = recorded.get(q["qid"])
        if rec is not None:
            row = dict(base, member="star-approx", bound=rec["margin"],
                       verdict=rec["status"],
                       witness_source=(rec.get("witness_source") or
                                       ("star" if rec["status"] == "FALSIFIED"
                                        else None)),
                       cex_confirmed=rec.get("cex_confirmed"),
                       secs=rec.get("secs"), source=rec["source"],
                       recorded_attack_margin=rec.get("attack_margin"),
                       **attack)
            if qi % 10 == 0:
                t0 = time.perf_counter()
                row["rerun_margin"] = BV.approx784_margin(net, lo, hi, label)
                row["rerun_secs"] = time.perf_counter() - t0
            out.append(row)
        out.append(dict(base, member="attack", bound=float(am),
                        verdict="FALSIFIED" if aw else "UNKNOWN",
                        witness_source="attack" if aw else None,
                        cex_confirmed=True if aw else None,
                        secs=float(s_att), **attack))
    return out


# ================================================================= fig_a

def fig_a_rows():
    """The returned objects on the degree-1 annulus query of fig:reach."""
    import e1_exactness as E1
    name = "e1-annulus-pwl"
    net, spec, arrays, geo = _load(name)
    x0, eps = FIG_X0.copy(), FIG_EPS
    lo, hi = x0 - eps, x0 + eps
    label = int(net.predict(x0[None, :])[0])
    rows = []
    S = x0 + eps * np.random.default_rng(0).uniform(-1, 1, size=(20000, 2))
    Z = net.forward(S) @ FIG_M.T
    rows.append(dict(kind="fig_a", item="meta", instance=name,
                     x0=x0.tolist(), eps=eps, label=label,
                     coords="(u, v) = (y0 - y1, y0 + y1); the decision "
                            "boundary is u = 0",
                     n_samples=20000, samples_seed=0))
    sub = np.random.default_rng(1).choice(20000, 3000, replace=False)
    rows.append(dict(kind="fig_a", item="samples", instance=name,
                     n=3000, of=20000, u=np.round(Z[sub, 0], 6).tolist(),
                     v=np.round(Z[sub, 1], 6).tolist(),
                     u_min=float(Z[:, 0].min()), u_max=float(Z[:, 0].max()),
                     v_min=float(Z[:, 1].min()), v_max=float(Z[:, 1].max())))

    def uv_of_box(ylo, yhi):
        corners = np.array([[a, b] for a in (ylo[0], yhi[0])
                            for b in (ylo[1], yhi[1])])
        P = corners @ FIG_M.T
        return P[[0, 1, 3, 2]].tolist()

    olo, ohi, _ = E13.ibp_boxes(net, lo, hi)
    rows.append(dict(kind="fig_a", item="ibp", instance=name,
                     y_lo=olo.tolist(), y_hi=ohi.tolist(),
                     uv_polygon=uv_of_box(olo, ohi),
                     u_lo=float(olo[0] - ohi[1]), u_hi=float(ohi[0] - olo[1]),
                     v_lo=float(olo[0] + olo[1]), v_hi=float(ohi[0] + ohi[1])))
    stk = CM.crown_stack(net, lo, hi, intermediates="crown")
    clo, chi = CM.output_box(net, lo, hi, stack=stk)
    uvb = {}
    for k, w in (("u", FIG_M[0]), ("v", FIG_M[1])):
        Lam, llo, lhi = CM.backward(stk[0], w, lo, hi)
        uvb[f"{k}_lo"] = CM.concretise(Lam, llo, lo, hi, -1)[0]
        uvb[f"{k}_hi"] = CM.concretise(Lam, lhi, lo, hi, +1)[0]
    rows.append(dict(kind="fig_a", item="crown", instance=name,
                     y_lo=clo.tolist(), y_hi=chi.tolist(),
                     uv_polygon=uv_of_box(clo, chi), **uvb))
    for mode in ("approx", "exact"):
        stars, st = reach(net, box_star(lo, hi), mode=mode, max_stars=20000,
                          tighten=True)
        polys = [np.round(E1.polygon(s, FIG_M), 8).tolist() for s in stars]
        raw = [E1.polygon(s, FIG_M).tolist() for s in stars]
        rows.append(dict(kind="fig_a", item=f"star-{mode}", instance=name,
                         stars_out=int(st.stars_out),
                         polys=[p for p in polys if len(p)],
                         polys_unrounded=[p for p in raw if len(p)]))
    # exact MILP: min and max of u = y0 - y1 (one number each)
    prob = E6.build_milp(net, geo, x0, eps)
    con = LinearConstraint(prob["A"], prob["clb"], prob["cub"])
    bnd = Bounds(prob["v_lb"], prob["v_ub"])
    c = np.zeros(prob["nvar"])
    c[prob["x_out"][0]], c[prob["x_out"][1]] = 1.0, -1.0
    ends = {}
    for tag, sense in (("min", 1.0), ("max", -1.0)):
        res = milp(sense * c, constraints=con, integrality=prob["integ"],
                   bounds=bnd)
        db = milp_dual_bound(res, "E15.fig_a")
        xs = np.clip(res.x[prob["x_in"]], lo, hi)
        zz = net.forward(xs[None, :])[0]
        ends[tag] = dict(fun=float(sense * res.fun),
                         dual=float(sense * (db if db is not None
                                             else -np.inf)),
                         argopt=xs.tolist(),
                         reexecuted_u=float(zz[0] - zz[1]))
    rows.append(dict(kind="fig_a", item="exact-milp", instance=name,
                     u_min=ends["min"], u_max=ends["max"],
                     label=label,
                     margin_min=(ends["min"]["dual"] if label == 0
                                 else -ends["max"]["dual"]),
                     note="the MILP returns one number per objective (the "
                          "certified minimum margin) and its argmin; no set"))
    # G9: exact polygons vs E1's f1_poly (pwl, exact), same support-function
    # outline, same 8-decimal rounding
    e1 = C.read_rows("e1_exactness")
    ref = [r for r in e1["rows"] if r["kind"] == "f1_poly"
           and r["arm"] == "pwl" and r["mode"] == "exact"][0]
    mine = [r for r in rows if r.get("item") == "star-exact"][0]
    same_n = len(ref["polys"]) == len(mine["polys"])
    d = 0.0
    if same_n:
        for a, b in zip(ref["polys"], mine["polys"]):
            if len(a) != len(b):
                same_n = False
                break
            d = max(d, float(np.max(np.abs(np.asarray(a) - np.asarray(b)))))
    rows.append(dict(kind="check", name="G9 fig_a exact polygons = e1 f1_poly",
                     n_ref=len(ref["polys"]), n_mine=len(mine["polys"]),
                     max_abs_diff=d, passed=bool(same_n and d <= TOL)))
    return rows


# ============================================================ task lists

def _members(name, kind):
    pwl = BV.is_pwl_name(name)
    if kind == "robust":
        return (["bound-family", "star-exact", "star-approx", "exact-milp"]
                if pwl else ["bound-family", "star-hybrid", "star-approx"])
    return (["ibp", "crown", "star-exact", "star-approx", "exact-milp"]
            if pwl else ["ibp", "crown", "star-hybrid", "star-approx",
                         "pwa-milp-K4"])


def _chunks(seq, k):
    return [seq[i:i + k] for i in range(0, len(seq), k)]


def small_tasks(quick=False):
    """Stage 1.  PWA-MILP runs in its own small tasks (it is the slow member
    on 10-30 inputs) and those are submitted first."""
    slow, fast = [], []
    for name in SMALL:
        net, spec, arrays, _ = _load(name)
        if spec["type"] == "cls":
            n = len(arrays["q_eps"])
            idx = list(range(n))
            if quick:
                idx = idx[::max(1, n // 6)][:6]
            for ch in _chunks(idx, 20):
                fast.append(dict(fn="robust", name=name, q=ch,
                                 members=_members(name, "robust")))
            if not BV.is_pwl_name(name):
                k = 3 if net.widths[0] >= 10 else 20
                for ch in _chunks(idx, k):
                    slow.append(dict(fn="robust", name=name, q=ch,
                                     members=["pwa-milp-K4"]))
        else:
            n = len(BV.box_queries(spec))
            idx = list(range(n))
            if quick:
                idx = idx[::max(1, n // 3)][:3]
            for ch in _chunks(idx, 4):
                fast.append(dict(fn="boxes", name=name, q=ch,
                                 members=_members(name, "box")))
    return slow + fast


def _recorded_784(name):
    """qid -> the owner's approx-star row (E9 / E12a / E12b)."""
    net, spec, arrays, _ = _load(name)
    pos_of = {int(i): p for p, i in enumerate(arrays["idx"])}
    task, arm = BV.task_arm(name)
    if task == "mnist-d1":
        src = "e9_mnist"
        rows = [r for r in C.read_rows(src)["rows"] if r["kind"] == "query"
                and r["arm"] == arm and r["tighten"]]
    elif task == "fashion-fckan":
        src = "e12a_fashion"
        rows = [r for r in C.read_rows(src)["rows"] if r["kind"] == "query"]
    else:
        src = "e12b_depth2"
        rows = [r for r in C.read_rows(src)["rows"] if r["kind"] == "query"]
    out = {}
    for r in rows:
        qid = f"p{pos_of[int(r['idx'])]}@{float(r['eps255']) / 255.0!r}"
        secs = sum(float(r.get(k) or 0.0) for k in
                   ("secs_relax", "secs_hidden_bounds", "secs_relax2",
                    "secs_lp"))
        out[qid] = dict(margin=r["margin"], status=r["status"],
                        cex_confirmed=r.get("cex_confirmed"),
                        witness_source=(("star-" + r["witness_source"])
                                        if r.get("witness_source") else None),
                        secs=secs, attack_margin=r.get("attack_margin"),
                        source=f"{src}.json kind=query idx={r['idx']} "
                               f"eps255={r['eps255']}")
    return out


def big_tasks(quick=False):
    tasks = []
    for name in BIG:
        net, spec, arrays, _ = _load(name)
        rec = _recorded_784(name)
        allq = BV.robust_queries(spec, arrays)
        n = len(allq)
        idx = list(range(n))
        if quick:
            idx = [0, 10]
        for ch in _chunks(idx, 5):
            qids = {allq[i]["qid"] for i in ch}
            tasks.append(dict(fn="784", name=name, q=ch,
                              recorded={k: v for k, v in rec.items()
                                        if k in qids}))
    return tasks


def _dispatch(task):
    t0 = time.perf_counter()
    fn = {"robust": run_robust_small, "boxes": run_boxes,
          "784": run_784}[task["fn"]]
    rows = fn(task)
    return task["name"], task["fn"], len(task["q"]), rows, \
        time.perf_counter() - t0


def run_stage(tasks, workers, label, stage_rows):
    t0 = time.perf_counter()
    out, done, core = [], 0, 0.0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_dispatch, t) for t in tasks]
        for f in as_completed(futs):
            name, fn, nq, rows, secs = f.result()
            out.extend(rows)
            done += 1
            core += secs
            if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
                print(f"[e15] {label}: {done}/{len(tasks)} tasks "
                      f"({time.perf_counter() - t0:6.1f} s wall, "
                      f"{core:7.1f} core-s)", flush=True)
    wall = time.perf_counter() - t0
    stage_rows.append(dict(kind="stage", stage=label, n_tasks=len(tasks),
                           workers=workers, wall_secs=wall, core_secs=core))
    return out


# ============================================================ aggregation

PROVED = ("ROBUST", "PROVED")


def aggregate(qrows):
    """agg rows per (instance, member) and pooled_f rows per instance."""
    by = {}
    for r in qrows:
        by.setdefault((r["instance"], r["member"]), []).append(r)
    aggs = []
    for (inst, mb), rs in sorted(by.items()):
        n = len(rs)
        nr = sum(r["verdict"] in PROVED for r in rs)
        nf = sum(r["verdict"] == "FALSIFIED" for r in rs)
        nu = sum(r["verdict"] == "UNKNOWN" for r in rs)
        ne = sum(r["verdict"] == "ENCLOSED" for r in rs)
        secs = [r["secs"] for r in rs if r.get("secs") is not None]
        a = dict(kind="agg", instance=inst, group=rs[0]["group"],
                 arm=rs[0]["arm"], member=mb, n=n, n_proved=nr,
                 n_falsified=nf, n_unknown=nu, n_enclosed=ne,
                 median_secs=_f(np.median(secs)) if secs else None,
                 mean_secs=_f(np.mean(secs)) if secs else None,
                 total_secs=_f(np.sum(secs)) if secs else None,
                 timing=("owner's single-process rows" if
                         any(r.get("source") for r in rs) else
                         "E15, parallel load (appendix only)"))
        if ne == 0:
            lo, hi = MN.wilson(nr, n)
            a.update(wilson_lo=_f(lo), wilson_hi=_f(hi))
        if rs[0]["kind"] == "query" and mb != "attack":
            g = [r["attack_margin"] - r["bound"] for r in rs
                 if r.get("bound") is not None]
            a["median_gap_to_attack"] = _f(np.median(g)) if g else None
            a["mean_gap_to_attack"] = _f(np.mean(g)) if g else None
        wr = [r["width_ratio"] for r in rs if r.get("width_ratio") is not None
              and np.isfinite(r["width_ratio"])]
        if wr:
            a["mean_width_ratio"] = _f(np.mean(wr))
            a["median_width_ratio"] = _f(np.median(wr))
        cap = [r.get("n_capped", 0) for r in rs if "n_capped" in r]
        if cap:
            a["n_capped_solves"] = int(sum(cap))
            a["n_queries_capped"] = int(sum(c > 0 for c in cap))
            a["n_no_dual"] = int(sum(r.get("n_no_dual", 0) for r in rs))
        st = [r.get("split_truncated") for r in rs if "split_truncated" in r]
        if st:
            a["n_split_truncated"] = int(sum(bool(v) for v in st))
        aggs.append(a)

    pooled = []
    byq = {}
    for r in qrows:
        byq.setdefault((r["instance"], r["qid"]), []).append(r)
    insts = sorted({r["instance"] for r in qrows})
    for inst in insts:
        qs = {k: v for k, v in byq.items() if k[0] == inst}
        fq = [k for k, v in qs.items()
              if any(r["verdict"] == "FALSIFIED" and r.get("cex_confirmed")
                     for r in v)]
        src = {}
        for k in fq:
            for r in qs[k]:
                if r["verdict"] == "FALSIFIED" and r.get("cex_confirmed"):
                    s = r.get("witness_source") or r["member"]
                    src[s] = src.get(s, 0) + 1
        only_attack = sum(1 for k in fq if all(
            r["member"] == "attack" or r["verdict"] != "FALSIFIED"
            or r.get("witness_source") in ("attack", "sample")
            for r in qs[k]))
        first = qs[next(iter(qs))][0]
        pooled.append(dict(kind="pooled_f", instance=inst,
                           group=first["group"], arm=first["arm"],
                           n=len(qs), pooled_f=len(fq), witness_sources=src,
                           n_attack_only=only_attack,
                           definition="queries (boxes) falsified by a "
                                      "counterexample re-executed on the "
                                      "network, from any member or the "
                                      "attack/sampler"))
    return aggs, pooled


# ===================================================== reproduction (G6)

def _qid(pos, eps):
    return f"p{int(pos)}@{float(eps)!r}"


def owner_records():
    """(source, instance, member, qid, verdict, value, mode) from the owning
    experiments' rows.  ``mode`` says how verdicts are compared: 'full',
    'robust' (the ROBUST bit only: the owner never falsified), 'e6' (E6's own
    fun > 0 rule), 'implied' (E12c's bracket), 'proved', 'none'."""
    out = []
    for r in C.read_rows("e1_exactness")["rows"]:
        if r["kind"] == "query":
            out.append(("e1_exactness", f"e1-annulus-{r['arm']}",
                        f"star-{r['mode']}", _qid(r["pos"], r["eps"]),
                        r["status"], r["margin"], "full"))
    for r in C.read_rows("e13_crown")["rows"]:
        if r["kind"] == "query" and r["query_set"] == "E1" and \
                not r["method"].startswith("star"):
            out.append(("e13_crown", f"e1-annulus-{r['arm']}", r["method"],
                        _qid(r["pos"], r["eps"]), r["verdict"], r["bound"],
                        "full"))
        if r["kind"] == "box" and r["query_set"] in ("B2", "B3") and \
                r["method"] in ("crown", "ibp"):
            out.append(("e13_crown", f"{r['case']}-cubic", r["method"],
                        f"{r['prop']}-{r['idx']}", None,
                        (r["cert_lo"], r["cert_hi"]), "none"))
    for r in C.read_rows("e6_milp")["rows"]:
        if r["kind"] == "query":
            case = {"e1": "e1-annulus", "moons": "cs5-moons",
                    "tab4": "cs5b-tab4"}[r["net"]]
            out.append(("e6_milp", f"{case}-pwl", "exact-milp",
                        _qid(r["point"], r["eps"]), r["milp_verdict"],
                        r["milp_margin"], "e6"))
    for r in C.read_rows("e10_competitors")["rows"]:
        if r["kind"] == "query" and r["method"] in (
                "pwa-milp-K4", "ibp", "ibp-elide", "star-hybrid",
                "star-approx"):
            out.append(("e10_competitors", "e1-annulus-cubic", r["method"],
                        _qid(r["pos"], r["eps"]), r["verdict"], r["bound"],
                        "robust"))
        if r["kind"] == "box" and r["method"] in (
                "ibp", "pwa-milp-K4", "star-hybrid", "star-approx"):
            out.append(("e10_competitors", f"{r['case']}-cubic", r["method"],
                        f"{r['prop']}-{r['idx']}", None,
                        (r["cert_lo"], r["cert_hi"]), "none"))
    for r in C.read_rows("e5_cs5_tabular")["rows"]:
        if r["kind"] == "query":
            case = {"moons": "cs5-moons", "tab4": "cs5b-tab4"}[r["net"]]
            out.append(("e5_cs5_tabular", f"{case}-{r['arm']}",
                        f"star-{r['mode']}", _qid(r["k"], r["eps"]),
                        r["status"], r["margin"], "full"))
    blob = C.read_rows("e12c_tabular")
    rungs = blob["meta"]["rungs"]
    for r in blob["rows"]:
        if r["kind"] != "point":
            continue
        top = max(rungs[f"{r['dataset']}/{r['arm']}"])
        for e in BV.UCI_RUNGS:
            if e > top + 1e-12:
                continue
            rc, rb = r.get("r_cert_pred"), r.get("r_break")
            if rc is not None and e <= rc + 1e-12:
                v = "ROBUST"
            elif rb is not None and e >= rb - 1e-12:
                v = "FALSIFIED"
            else:
                continue
            out.append(("e12c_tabular", f"{r['dataset']}-{r['arm']}",
                        f"star-{r['mode']}", _qid(r["pos"], e), v, None,
                        "implied"))
    for r in C.read_rows("e5_cs1_pendulum")["rows"]:
        if r["kind"] == "box":
            out.append(("e5_cs1_pendulum", f"{r['case']}-{r['arm']}",
                        f"star-{r['mode']}", f"{r['prop']}-{r['idx']}",
                        r["verdict"], (r["cert_lo"], r["cert_hi"]), "proved"))
    for r in C.read_rows("e5_cs2_toy")["rows"]:
        if r["kind"] == "q1_box" and r["config"] in (
                "pwl G=16 / exact", "cubic G=5 / hybrid",
                "cubic G=5 / approx"):
            out.append(("e5_cs2_toy", f"cs2-toy-{r['arm']}",
                        f"star-{r['mode']}", f"Q1-{6 * r['ix'] + r['iy']}",
                        None, (r["cert_lo"], r["cert_hi"]), "none"))
    for r in C.read_rows("e5_cs3_lv")["rows"]:
        if r["kind"] == "r1":
            out.append(("e5_cs3_lv", f"cs3-lv-{r['arm']}", f"star-{r['mode']}",
                        "R1-0", "PROVED" if r["s_in_T"] else "NOT PROVED",
                        ("round6", r["s_cert_lo"], r["s_cert_hi"]), "proved"))
        if r["kind"] == "r2":
            out.append(("e5_cs3_lv", f"cs3-lv-{r['arm']}", f"star-{r['mode']}",
                        f"R2-{r['box']}",
                        "PROVED" if r["proved"] else "NOT PROVED",
                        ("round6", [r["cert_S0_lo"]], None), "proved"))
    for r in C.read_rows("e5_cs4_feynman")["rows"]:
        if r["kind"] == "v1_box" and r["case"] == "cs4-feynman":
            out.append(("e5_cs4_feynman", f"cs4-feynman-{r['arm']}",
                        f"star-{r['mode']}", f"V1-{8 * r['i'] + r['j']}",
                        "PROVED" if r["proved_1"] else "NOT PROVED",
                        (r["cert_lo"], r["cert_hi"]), "proved"))
    return out


def _value_diff(r, val, mode):
    if r["kind"] == "query":
        got = r.get("margin_fun") if mode == "e6" else r.get("bound")
        return np.inf if got is None else abs(float(got) - float(val))
    cert = r["cert"]
    if isinstance(val, tuple) and val and val[0] == "round6":
        _, vlo, vhi = val
        if vhi is None:                                    # R2: S0 lower end
            return abs(np.floor(cert["S0"][0] * 1e6) / 1e6 - float(vlo[0]))
        lo = np.floor(np.array([cert["S0"][0], cert["S1"][0]]) * 1e6) / 1e6
        hi = np.ceil(np.array([cert["S0"][1], cert["S1"][1]]) * 1e6) / 1e6
        return float(np.max(np.abs(np.r_[lo - np.asarray(vlo),
                                         hi - np.asarray(vhi)])))
    return max(abs(cert["y"][0] - float(val[0])),
               abs(cert["y"][1] - float(val[1])))


def reproduction(qrows, owners):
    """G6: every owner record against the E15 row for the same cell."""
    idx = {(r["instance"], r["member"], r["qid"]): r for r in qrows}
    stats = {}
    for src, inst, mb, qid, v, val, mode in owners:
        s = stats.setdefault((src, inst, mb), dict(
            n=0, n_missing=0, n_verdict=0, max_abs=0.0, worst=None,
            verdict_examples=[]))
        r = idx.get((inst, mb, qid))
        if r is None:
            s["n_missing"] += 1
            continue
        s["n"] += 1
        if val is not None:
            d = _value_diff(r, val, mode)
            if d > s["max_abs"]:
                s["max_abs"], s["worst"] = float(d), qid
        bad = False
        if mode == "full":
            bad = r["verdict"] != v
        elif mode == "e6":
            bad = r.get("verdict_e6") != v
        elif mode == "robust":
            bad = (r["verdict"] == "ROBUST") != (v == "ROBUST")
        elif mode == "implied":
            bad = ((v == "ROBUST" and r["verdict"] != "ROBUST")
                   or (v == "FALSIFIED" and r["verdict"] == "ROBUST"))
        elif mode == "proved":
            bad = (r["verdict"] == "PROVED") != (v == "PROVED")
        if bad:
            s["n_verdict"] += 1
            if len(s["verdict_examples"]) < 5:
                s["verdict_examples"].append(
                    f"{qid}: owner {v} / E15 {r['verdict']}")
    out = []
    for (src, inst, mb), s in sorted(stats.items()):
        out.append(dict(kind="repro", name="G6 reproduction", source=src,
                        instance=inst, member=mb, **s,
                        passed=bool(s["n_verdict"] == 0 and s["max_abs"] <= TOL
                                    and s["n_missing"] == 0)))
    return out


def g6_summary(repro):
    """One check row over every G6 cell (per-cell rows are kind=repro)."""
    bad = [r for r in repro if not r["passed"]]
    return dict(kind="check", name="G6 reproduction of the owners' rows "
                "(all cells)", passed=not bad, n_cells=len(repro),
                n_records=int(sum(r["n"] for r in repro)),
                n_missing=int(sum(r["n_missing"] for r in repro)),
                n_verdict=int(sum(r["n_verdict"] for r in repro)),
                max_abs=_f(max([r["max_abs"] for r in repro
                                if r.get("max_abs") is not None] or [0.0])),
                n_failing=len(bad),
                failures=[f"{r['source']} / {r['instance']} / {r['member']}: "
                          f"n={r['n']} missing={r['n_missing']} verdict="
                          f"{r['n_verdict']} max|diff|={r['max_abs']}"
                          + (f" e.g. {r['verdict_examples']}"
                             if r.get("verdict_examples") else "")
                          for r in bad])


def g6_diagnose(repro):
    """For a failing G6 cell on E10's PWA-MILP box rows: re-solve on E10's own
    box (read from the E10 row) and compare with E10's recorded bound, and
    count how many of E10's boxes differ from the released ones (E10 builds
    its pykan boxes with different float arithmetic from E5, whose boxes the
    release transcribes).  A diagnosis row, not a gate."""
    out = []
    for c in repro:
        if c["passed"] or c["source"] != "e10_competitors" or \
                c["member"] != "pwa-milp-K4" or c["instance"] == "e1-annulus-cubic":
            continue
        net, spec, arrays, _ = _load(c["instance"])
        mu = float(spec["normalisation"]["output"]["mu"][0])
        sd = float(spec["normalisation"]["output"]["sd"][0])
        rel = {b["qid"]: b for b in BV.box_queries(spec)}
        e10 = [r for r in C.read_rows("e10_competitors")["rows"]
               if r["kind"] == "box" and r["method"] == "pwa-milp-K4"
               and f"{r['case']}-cubic" == c["instance"]]
        n_diff_box, dmax = 0, 0.0
        for r in e10:
            b = rel[f"{r['prop']}-{r['idx']}"]
            lo, hi = np.asarray(r["u_lo"], float), np.asarray(r["u_hi"], float)
            n_diff_box += int(not (np.array_equal(lo, b["lo"])
                                   and np.array_equal(hi, b["hi"])))
            bd = E10.build_pwa_milp(net, lo, hi, K_PWA)
            a = E10.solve_pwa(bd, E10.milp_out(bd, 0), sense=1)
            z = E10.solve_pwa(bd, E10.milp_out(bd, 0), sense=-1)
            dmax = max(dmax, abs(mu + sd * a["bound"] - r["cert_lo"]),
                       abs(mu + sd * z["bound"] - r["cert_hi"]))
        out.append(dict(kind="repro_diag", source=c["source"],
                        instance=c["instance"], member=c["member"],
                        n=len(e10), n_e10_boxes_differing_from_release=
                        n_diff_box,
                        max_abs_diff_resolved_on_e10_boxes=_f(dmax),
                        cell_max_abs_diff=c["max_abs"],
                        diagnosis=("the released boxes are E5's; E10 built "
                                   "the same boxes with different float "
                                   "arithmetic (1-ulp differences), and the "
                                   "MILP, stopping at HiGHS's default 1e-4 "
                                   "relative gap, returns a different sound "
                                   "dual bound on the shifted box; re-solved "
                                   "on E10's own boxes it reproduces E10's "
                                   "rows to max_abs_diff_resolved_on_e10_"
                                   "boxes")))
    return out


def repro_784(qrows):
    """G6 on 784 inputs: attack margins, the recorded IBP bounds (E10 B4 on
    MNIST cubic, E12b's own IBP), and the 10 % approx re-run."""
    out = []
    att = [r for r in qrows if r["member"] == "star-approx"
           and r.get("recorded_attack_margin") is not None]
    d = [abs(r["attack_margin"] - r["recorded_attack_margin"]) for r in att]
    out.append(dict(kind="repro", name="G6 reproduction",
                    source="e9/e12a/e12b attack_margin", instance="784-input",
                    member="attack", n=len(d), n_missing=0, n_verdict=0,
                    max_abs=_f(max(d) if d else 0.0), worst=None,
                    passed=bool(d and max(d) <= TOL)))
    rr = [r for r in qrows if r.get("rerun_margin") is not None]
    d = [abs(r["rerun_margin"] - r["bound"]) for r in rr]
    out.append(dict(kind="repro", name="G6 reproduction",
                    source="e9/e12a/e12b approx (every 10th query re-run)",
                    instance="784-input", member="star-approx", n=len(d),
                    n_missing=0, n_verdict=0,
                    max_abs=_f(max(d) if d else 0.0), worst=None,
                    passed=bool(d and max(d) <= TOL)))
    idx = {(r["instance"], r["member"], r["qid"]): r for r in qrows}
    _, _, arrays, _ = _load("mnist-d1-cubic")
    pos_of = {int(i): p for p, i in enumerate(arrays["idx"])}
    for mb in ("ibp", "ibp-elide"):
        dd, nv, miss = [], 0, 0
        for r in C.read_rows("e10_competitors")["rows"]:
            if r["kind"] == "mnist" and r["bench"] == "B4" and \
                    r["method"] == mb:
                e = idx.get(("mnist-d1-cubic", mb,
                             _qid(pos_of[int(r["idx"])], r["eps"])))
                if e is None:
                    miss += 1
                    continue
                dd.append(abs(e["bound"] - r["bound"]))
                nv += int((e["verdict"] == "ROBUST")
                          != (r["verdict"] == "ROBUST"))
        out.append(dict(kind="repro", name="G6 reproduction",
                        source="e10_competitors B4",
                        instance="mnist-d1-cubic", member=mb, n=len(dd),
                        n_missing=miss, n_verdict=nv,
                        max_abs=_f(max(dd) if dd else None), worst=None,
                        passed=bool(dd and max(dd) <= TOL and nv == 0
                                    and miss == 0)))
    _, _, arrays, _ = _load("mnist-depth2-cubic")
    pos_of = {int(i): p for p, i in enumerate(arrays["idx"])}
    for mb, key, st in (("ibp", "ibp_margin", "ibp_status"),
                        ("ibp-elide", "ibp_elide_margin", "ibp_elide_status")):
        dd, nv = [], 0
        for r in C.read_rows("e12b_depth2")["rows"]:
            if r["kind"] != "query" or r.get(key) is None:
                continue
            e = idx.get(("mnist-depth2-cubic", mb,
                         _qid(pos_of[int(r["idx"])], r["eps255"] / 255.0)))
            if e is None:
                continue
            dd.append(abs(e["bound"] - r[key]))
            nv += int((e["verdict"] == "ROBUST") != (r[st] == "ROBUST"))
        out.append(dict(kind="repro", name="G6 reproduction",
                        source="e12b_depth2", instance="mnist-depth2-cubic",
                        member=mb, n=len(dd), n_missing=0, n_verdict=nv,
                        max_abs=_f(max(dd) if dd else None), worst=None,
                        passed=bool(dd and max(dd) <= TOL and nv == 0)))
    return out


# ================================================================= gates

BOUND_MEMBERS = ("ibp", "ibp-elide", "crown-ibp", "crown", "crown-elide",
                 "crown-best", "star-exact", "star-approx", "star-hybrid",
                 "exact-milp", "pwa-milp-K4")


def gates(qrows, aggs, pooled):
    ck = []

    def add(name, passed, **kw):
        ck.append(dict(kind="check", name=name, passed=bool(passed), **kw))

    # G1 -- bound <= attainable + TOL; every enclosure contains its samples
    viol, worst, n = [], -np.inf, 0
    for r in qrows:
        if r["kind"] != "query" or r["member"] not in BOUND_MEMBERS \
                or r.get("bound") is None:
            continue
        n += 1
        ex = r["bound"] - r["attack_margin"]
        worst = max(worst, ex)
        if ex > TOL:
            viol.append(f"{r['instance']} {r['qid']} {r['member']}: "
                        f"bound {r['bound']!r} > attack {r['attack_margin']!r}"
                        f" (+{ex:.3e})")
    enc = [r for r in qrows if r.get("box_sound") is not None]
    ebad = [f"{r['instance']} {r['qid']} {r['member']}" for r in enc
            if not r["box_sound"]]
    ebad7 = [r for r in enc if r["kind"] == "box"
             and not r.get("box_sound_1e7", True)]
    add("G1 bound <= attainable + 1e-9; enclosures contain samples",
        not viol and not ebad, n_bounds=n, n_bound_violations=len(viol),
        worst_excess=_f(worst), n_enclosures=len(enc),
        n_enclosure_violations=len(ebad),
        n_box_enclosure_violations_at_1e7=len(ebad7),
        failures=(viol + ebad)[:40])

    # G2 -- degree-1 exact mode is complete and never truncated
    ex = [r for r in qrows if r["member"] == "star-exact"]
    unk = [f"{r['instance']} {r['qid']}" for r in ex
           if r["verdict"] == "UNKNOWN"]
    tr = [f"{r['instance']} {r['qid']}" for r in ex if r.get("split_truncated")]
    add("G2 pwl star exact: 0 Unknown, 0 split_truncated",
        not unk and not tr, n=len(ex), n_unknown=len(unk),
        n_split_truncated=len(tr), failures=(unk + tr)[:40])

    # G3 -- exact MILP and exact star agree
    idx = {(r["instance"], r["member"], r["qid"]): r for r in qrows}
    mism, dmax, dmax_dual, n3, wq = [], 0.0, 0.0, 0, None
    dbox, wb = 0.0, None
    for r in qrows:
        if r["member"] != "exact-milp":
            continue
        s = idx.get((r["instance"], "star-exact", r["qid"]))
        if s is None:
            continue
        n3 += 1
        if r["verdict"] != s["verdict"]:
            mism.append(f"{r['instance']} {r['qid']}: milp {r['verdict']} "
                        f"star {s['verdict']}")
        if r["kind"] == "query":
            d = abs(r["margin_fun"] - s["bound"])
            if d > dmax:
                dmax, wq = d, f"{r['instance']} {r['qid']}"
            if r.get("bound") is not None:
                dmax_dual = max(dmax_dual, abs(r["bound"] - s["bound"]))
        else:
            for k in r["cert"]:
                db = max(abs(r["cert"][k][0] - s["cert"][k][0]),
                         abs(r["cert"][k][1] - s["cert"][k][1]))
                if db > dbox:
                    dbox, wb = db, r["instance"] + " " + r["qid"]
    rel = [abs(r["margin_fun"] - idx[(r["instance"], "star-exact",
                                         r["qid"])]["bound"])
           / max(1.0, abs(idx[(r["instance"], "star-exact", r["qid"])]
                          ["bound"]))
           for r in qrows if r["member"] == "exact-milp"
           and r["kind"] == "query"
           and (r["instance"], "star-exact", r["qid"]) in idx]
    over = [r for r in qrows if r["member"] == "exact-milp"
            and r["kind"] == "query"
            and (r["instance"], "star-exact", r["qid"]) in idx
            and abs(r["margin_fun"] - idx[(r["instance"], "star-exact",
                                           r["qid"])]["bound"]) > TOL_G3]
    add("G3 exact MILP = star exact (verdict; |margin diff| <= 1e-4)",
        not mism and dmax <= TOL_G3, n=n3, n_verdict_mismatch=len(mism),
        max_abs_margin_diff=_f(dmax), worst=wq,
        n_queries_over_1e4=len(over),
        max_rel_margin_diff=_f(max(rel) if rel else None),
        rel_definition="|milp res.fun - star| / max(1, |star|) (E6's)",
        max_abs_dual_bound_diff=_f(dmax_dual),
        boxes_max_abs_enclosure_diff=_f(dbox), boxes_worst=wb,
        scope="the registered G3 quantity is the robustness margin on every "
              "degree-1 query; the box-enclosure differences (MILP dual "
              "bounds vs the exact star hull) are reported, not gated",
        note="HiGHS stops at its default relative MIP gap 1e-4, so res.fun "
             "and the dual bound sit within ~1e-4 x |margin| of the optimum",
        failures=mism[:40] + [f"{r['instance']} {r['qid']}: |diff| "
                              f"{abs(r['margin_fun'] - idx[(r['instance'], 'star-exact', r['qid'])]['bound']):.2e}"
                              for r in over][:40])

    # G4 -- no relaxed bound beats the exact one on degree-1 rows
    bad4, w4 = [], -np.inf
    for r in qrows:
        if r["arm"] != "pwl" or r["member"] not in (
                "ibp", "ibp-elide", "crown-ibp", "crown", "crown-elide",
                "crown-best", "star-approx"):
            continue
        s = idx.get((r["instance"], "star-exact", r["qid"]))
        if s is None:
            continue
        if r["kind"] == "query":
            d = r["bound"] - s["bound"]
        else:
            d = max(max(r["cert"][k][0] - s["cert"][k][0],
                        s["cert"][k][1] - r["cert"][k][1]) for k in r["cert"])
        w4 = max(w4, d)
        if d > TOL:
            bad4.append(f"{r['instance']} {r['qid']} {r['member']} +{d:.3e}")
    add("G4 no relaxed bound exceeds exact + 1e-9 (pwl)", not bad4,
        n_violations=len(bad4), worst_excess=_f(w4), failures=bad4[:40])

    # G5 -- every FALSIFIED carries a re-executed witness and its source
    f5 = [r for r in qrows if r["verdict"] == "FALSIFIED"]
    bad5 = [f"{r['instance']} {r['qid']} {r['member']}" for r in f5
            if not r.get("cex_confirmed") or not r.get("witness_source")]
    srcs = {}
    for r in f5:
        srcs[str(r.get("witness_source"))] = \
            srcs.get(str(r.get("witness_source")), 0) + 1
    add("G5 every Falsified re-executes, witness_source recorded", not bad5,
        n_falsified=len(f5), n_bad=len(bad5), witness_sources=srcs,
        failures=bad5[:40])

    # G7 -- capped PWA solves report a finite dual bound
    pw = [r for r in qrows if r["member"] == "pwa-milp-K4"]
    nc = sum(r.get("n_capped", 0) for r in pw)
    nq = sum(r.get("n_capped", 0) > 0 for r in pw)
    nd = sum(r.get("n_no_dual", 0) for r in pw)
    add("G7 capped PWA solves report a finite dual bound", nd == 0,
        n_rows=len(pw), n_capped_solves=int(nc), n_rows_capped=int(nq),
        n_no_dual=int(nd),
        by_instance={a["instance"]: a.get("n_capped_solves", 0) for a in aggs
                     if a["member"] == "pwa-milp-K4"})

    # G8 -- counts add up; pooled F dominates; pwl pooled F = exact F; and no
    # query is both proved and falsified
    bad8 = []
    for a in aggs:
        if a["n_proved"] + a["n_falsified"] + a["n_unknown"] + \
                a["n_enclosed"] != a["n"]:
            bad8.append(f"R+F+U != N: {a['instance']} {a['member']}")
    pf = {p["instance"]: p["pooled_f"] for p in pooled}
    for a in aggs:
        if a["n_falsified"] > pf.get(a["instance"], 0):
            bad8.append(f"own F > pooled F: {a['instance']} {a['member']}")
    for a in aggs:
        if a["member"] == "star-exact" and a["n_falsified"] != \
                pf.get(a["instance"]):
            bad8.append(f"pwl pooled F {pf.get(a['instance'])} != exact F "
                        f"{a['n_falsified']}: {a['instance']}")
    byq = {}
    for r in qrows:
        byq.setdefault((r["instance"], r["qid"]), []).append(r)
    for k, rs in byq.items():
        if any(r["verdict"] in PROVED for r in rs) and any(
                r["verdict"] == "FALSIFIED" and r.get("cex_confirmed")
                for r in rs):
            bad8.append(f"proved AND falsified: {k[0]} {k[1]}")
    add("G8 R+F+U=N; pooled F >= own F; pwl pooled F = exact F; no query "
        "both proved and falsified", not bad8, n_cells=len(aggs),
        failures=bad8[:40])
    return ck


def net_rows():
    out = []
    for name in BV.INSTANCES:
        net, spec, arrays, _ = _load(name)
        nq = (len(arrays["q_eps"]) if arrays is not None and "q_eps" in arrays
              else len(BV.box_queries(spec)))
        out.append(dict(kind="net", instance=name, group=BV.group_of(name),
                        arm=BV.task_arm(name)[1], widths=list(net.widths),
                        params=C.n_params(net), n_queries=int(nq),
                        weights_sha256=MN.weights_sha256(net),
                        source="benchmarks/nets + benchmarks/props (v2)"))
    return out


# ================================================================= render

TABLE_MEMBERS = ["ibp", "ibp-elide", "crown", "crown-elide", "crown-best",
                 "star-approx", "star-hybrid", "star-exact", "exact-milp",
                 "pwa-milp-K4"]


def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    aggs = [r for r in rows if r["kind"] == "agg"]
    pooled = {r["instance"]: r for r in rows if r["kind"] == "pooled_f"}
    L = ["# E15 -- the member x benchmark matrix\n",
         f"Written {meta['written']}.  Command: `{meta['command']}`.  "
         f"Wall {meta['wall_secs'] / 60:.1f} min "
         f"({meta['core_secs'] / 3600:.2f} core-hours).  Every network and "
         "query was loaded from benchmark release v2 (`benchmarks/nets`, "
         "`benchmarks/props`).  Times are measured under parallel load "
         "(appendix only); the main text quotes the owners' single-process "
         "rows.\n",
         "## Gates (verbatim)\n"]
    for c in [r for r in rows if r["kind"] == "check"]:
        extra = {k: v for k, v in c.items()
                 if k not in ("kind", "name", "passed", "failures")}
        L.append(f"- **{c['name']}**: {'PASS' if c['passed'] else 'FAIL'} -- "
                 + json.dumps(extra, default=str))
        for f in c.get("failures", [])[:10]:
            L.append(f"    - {f}")
    g6 = [r for r in rows if r["kind"] == "repro"]
    for d in [r for r in rows if r["kind"] == "repro_diag"]:
        L.append(f"- G6 diagnosis, {d['source']} / {d['instance']} / "
                 f"{d['member']}: {d['n_e10_boxes_differing_from_release']}"
                 f"/{d['n']} of E10's boxes differ from the released ones; "
                 f"re-solved on E10's own boxes the max |diff| to E10's rows "
                 f"is {d['max_abs_diff_resolved_on_e10_boxes']:.2e}. "
                 + d["diagnosis"])
    L.append("\n### G6 per (source, instance, member) cell\n")
    L.append(C.md_table(g6, [("source", "source", None),
                             ("instance", "instance", None),
                             ("member", "member", None), ("n", "n", "d"),
                             ("missing", "n_missing", "d"),
                             ("verdict diff", "n_verdict", "d"),
                             ("max abs diff", "max_abs", ".2e"),
                             ("pass", "passed", None)]))
    L.append("\n## Proved / falsified / unknown per instance and member\n")
    L.append("Cells: proved/falsified/unknown (own verdicts).  `pooled F`: "
             "queries with a re-executed counterexample from any member or "
             "the attack.  Enclosure rows (cs2-toy) print the mean width "
             "ratio.\n")
    hdr = ["instance", "N", "pooled F"] + TABLE_MEMBERS
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "|".join("---:" for _ in hdr) + "|")
    for name in BV.INSTANCES:
        cells = []
        for mb in TABLE_MEMBERS:
            a = [x for x in aggs if x["instance"] == name and x["member"] == mb]
            if not a:
                cells.append("")
            elif a[0]["n_enclosed"]:
                cells.append(f"{a[0]['mean_width_ratio']:.3f}")
            else:
                a = a[0]
                cells.append(f"{a['n_proved']}/{a['n_falsified']}/"
                             f"{a['n_unknown']}")
        p = pooled.get(name, {})
        L.append(f"| {name} | {p.get('n', '')} | {p.get('pooled_f', '')} | "
                 + " | ".join(cells) + " |")
    L.append("\n## Median seconds per query (E15, parallel load)\n")
    L.append("| " + " | ".join(["instance"] + TABLE_MEMBERS) + " |")
    L.append("|" + "|".join("---:" for _ in range(len(TABLE_MEMBERS) + 1))
             + "|")
    for name in BV.INSTANCES:
        cells = []
        for mb in TABLE_MEMBERS:
            a = [x for x in aggs if x["instance"] == name and x["member"] == mb]
            cells.append("" if not a or a[0]["median_secs"] is None
                         else f"{a[0]['median_secs']:.3g}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L.append("\n## PWA-MILP caps\n")
    L.append(C.md_table([a for a in aggs if a["member"] == "pwa-milp-K4"],
                        [("instance", "instance", None), ("n", "n", "d"),
                         ("capped solves", "n_capped_solves", "d"),
                         ("queries capped", "n_queries_capped", "d"),
                         ("no dual", "n_no_dual", "d")]))
    L.append("\n## Stages\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "stage"],
                        [("stage", "stage", None), ("tasks", "n_tasks", "d"),
                         ("workers", "workers", "d"),
                         ("wall s", "wall_secs", ".1f"),
                         ("core s", "core_secs", ".1f")]))
    fa = [r for r in rows if r["kind"] == "fig_a" and r["item"] in
          ("ibp", "crown", "exact-milp")]
    if fa:
        L.append("\n## fig_a (degree-1 annulus, x0=[0.55,0.35], eps=0.15)\n")
        for r in fa:
            L.append(f"- {r['item']}: " + json.dumps(
                {k: v for k, v in r.items() if k in (
                    "u_lo", "u_hi", "v_lo", "v_hi", "margin_min")},
                default=str))
    C.write_md(ID, "\n".join(L) + "\n")


# ================================================================== main

def reaggregate():
    """Recompute every derived row (agg, pooled_f, checks, repro) from the
    measured rows already in results/e15_matrix.json.  Calls no verifier."""
    old = C.read_rows(ID)
    rows = [r for r in old["rows"] if r["kind"] in ("query", "box")]
    stage_rows = [r for r in old["rows"] if r["kind"] == "stage"]
    fa = [r for r in old["rows"] if r["kind"] == "fig_a"]
    fa_checks = [r for r in old["rows"] if r["kind"] == "check"
                 and str(r.get("name", "")).startswith("G9")]
    m = old["meta"]
    return finish(rows, stage_rows, fa, fa_checks, m["wall_secs"],
                  m.get("quick", False), False,
                  reaggregated=dict(
                      measured_written=m.get("measured_written",
                                             m["written"]),
                      reaggregated=True,
                      **{k: m[k] for k in ("box_stars_rerun", "command")
                         if k in m}))


def rerun_box_stars():
    """Re-run the star members on the box instances whose property is a
    functional of the output alone (pendulum, pykan, Feynman), now on the
    owners' hull path, and merge them into the measured rows.  Everything
    else on disk is kept as measured."""
    old = C.read_rows(ID)
    names = [n for n in SMALL if BV.group_of(n) in ("pendulum", "pykan",
                                                     "feynman")]
    tasks = []
    for name in names:
        net, spec, arrays, _ = _load(name)
        idx = list(range(len(BV.box_queries(spec))))
        mem = ["star-exact", "star-approx"] if BV.is_pwl_name(name) else             ["star-hybrid", "star-approx"]
        for ch in _chunks(idx, 4):
            tasks.append(dict(fn="boxes", name=name, q=ch, members=mem))
    stage_rows = [r for r in old["rows"] if r["kind"] == "stage"]
    new_rows = run_stage(tasks, W_SMALL, "1b box stars re-run on the owners' "
                         "hull path (pendulum, pykan, feynman)", stage_rows)
    new_rows = [r for r in new_rows if r["member"] != "attack"]
    keyset = {(r["instance"], r["member"], r["qid"]) for r in new_rows}
    rows = [r for r in old["rows"] if r["kind"] in ("query", "box")
            and (r["instance"], r["member"], r["qid"]) not in keyset]
    rows += new_rows
    fa = [r for r in old["rows"] if r["kind"] == "fig_a"]
    fa_checks = [r for r in old["rows"] if r["kind"] == "check"
                 and str(r.get("name", "")).startswith("G9")]
    m = old["meta"]
    return finish(rows, stage_rows, fa, fa_checks, m["wall_secs"]
                  + stage_rows[-1]["wall_secs"], False, False,
                  reaggregated=dict(measured_written=m.get(
                      "measured_written", m["written"]),
                      box_stars_rerun=len(new_rows),
                      command="python experiments/e15_matrix.py; then python "
                              "experiments/e15_matrix.py --rerun-box-stars"))


def main(quick=False, render_only=False, skip_big=False):
    if render_only:
        render(C.read_rows(ID))
        return 0
    t_all = time.perf_counter()
    stage_rows = []
    rows = []
    tasks = small_tasks(quick)
    print(f"[e15] stage 1: {len(tasks)} tasks on {len(SMALL)} instances",
          flush=True)
    rows += run_stage(tasks, W_SMALL, "1 <=30 inputs, every member",
                      stage_rows)
    t0 = time.perf_counter()
    fa = fig_a_rows()
    stage_rows.append(dict(kind="stage", stage="2 fig_a", n_tasks=1,
                           workers=1, wall_secs=time.perf_counter() - t0,
                           core_secs=time.perf_counter() - t0))
    if not skip_big:
        tasks = big_tasks(quick)
        print(f"[e15] stage 3: {len(tasks)} tasks on {len(BIG)} instances",
              flush=True)
        rows += run_stage(tasks, W_784, "3 784 inputs, IBP + CROWN-style",
                          stage_rows)
    fa_checks = [r for r in fa if r["kind"] == "check"]
    fa = [r for r in fa if r["kind"] != "check"]
    wall = time.perf_counter() - t_all
    return finish(rows, stage_rows, fa, fa_checks, wall, quick, skip_big)


def finish(rows, stage_rows, fa, fa_checks, wall, quick, skip_big,
           reaggregated=None):
    qrows = [r for r in rows if r["kind"] in ("query", "box")]
    aggs, pooled = aggregate(qrows)
    checks = gates(qrows, aggs, pooled)
    repro = reproduction(qrows, owner_records())
    if not skip_big:
        repro += repro_784(qrows)
    checks.append(g6_summary(repro))
    repro += g6_diagnose(repro)
    checks += fa_checks
    core = sum(r["core_secs"] for r in stage_rows)
    out_rows = (net_rows() + stage_rows + qrows + aggs + pooled + fa + checks
                + repro)
    gsum = {}
    for c in checks:
        k = c["name"]
        gsum[k] = gsum.get(k, True) and c["passed"]
    meta = dict(id=ID, quick=quick, command="python experiments/e15_matrix.py"
                + (" --quick" if quick else ""),
                wall_secs=wall, core_secs=core, tol=TOL, tol_g3=TOL_G3,
                k_pwa=K_PWA, pwa_node_limit_10_30=PWA_NODE_LIMIT,
                pwa_time_limit_2_4=PWA_TIME_SMALL,
                pwa_time_safety_10_30=PWA_TIME_SAFETY,
                workers=dict(small=W_SMALL, big=W_784),
                reuse_rule=("<=30 inputs: every member re-run on every query "
                            "(superset of the 10% reproduction subset); 784 "
                            "inputs: approx star read from E9/E12a/E12b, every "
                            "10th query re-run; IBP/CROWN-style run on all"),
                gates=gsum, instances=BV.INSTANCES)
    if reaggregated:
        meta.update(reaggregated)
    C.write_rows(ID, out_rows, meta)
    render(C.read_rows(ID))
    print(f"[e15] done in {wall / 60:.1f} min; gates: "
          + ", ".join(f"{k.split(' ')[0]}={'PASS' if v else 'FAIL'}"
                      for k, v in gsum.items()), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--skip-big", action="store_true")
    ap.add_argument("--reaggregate", action="store_true",
                    help="recompute derived rows from the measured rows")
    ap.add_argument("--rerun-box-stars", action="store_true",
                    help="re-run box star members on the hull path, merge")
    a = ap.parse_args()
    if a.reaggregate:
        sys.exit(reaggregate())
    if a.rerun_box_stars:
        sys.exit(rerun_box_stars())
    sys.exit(main(quick=a.quick, render_only=a.render_only,
                  skip_big=a.skip_big))
