"""E23 -- depth scaling of native and converted verification of KANs.

Networks: ``benchmarks/e23_index.json`` (written by ``e23_export.py``):
MNIST depth sweep D in {2,3,4} and two deeper control/scientific applications
(a KAN controller for the nonlinear cart-pole, a Lorenz-63 KAN-ODE), both arms.

Members (``METHODS``)
---------------------
native:  ``ibp``, ``ibp-elide``, ``crown`` (deep CROWN-style, final layer
         elided), ``alpha`` (deep alpha-CROWN on the final objective),
         ``alpha-int`` (also alpha-optimised intermediate bounds), ``bab``
         (deep beta-CROWN-style BaB), ``star-approx`` (kanverify approx star;
         at 784 inputs the same relaxation as an LP with explicit node
         variables, see ``LPStar``), ``star-hybrid`` / ``star-exact`` (<= 4
         inputs; exact = pwl only) -- all from ``crown_deep`` / ``kanverify``;
converted: ``abcrown@s`` (released alpha,beta-CROWN 0.7.0 on the ReLU
         conversion of E18: exact for pwl, the sound PWL conversion with
         certified error inputs for cubic at ``s`` sub-breakpoints per cell)
         and ``lirpa-alpha@s`` (auto_LiRPA 0.7.2 alpha-CROWN on the same).

Budget: a hard **60 s end-to-end** wall-clock limit per (query, member),
enforced by the parent: a task is dispatched to a warm worker process (one
thread; libraries imported at worker start-up, recorded once) and timed by the
parent from dispatch to result; the worker loads the network from the
released files, builds the query, converts (converted members), initialises,
attacks (members that attack) and verifies inside the window.  A worker that
has not answered after 60 s is killed and replaced; its row is ``TIMEOUT``.
Any result whose parent-measured time exceeds 60 s is ``TIMEOUT`` too.
Timeout = not proved, for native and converted members alike.

Attained values (``attack`` task per query, not a member): robustness -- the
E9 PGD (784 inputs) or E1 corner/sample/climb attack (small inputs) plus a
heavier PGD; box properties -- 20,000 samples + every corner + face centres,
then PGD from the extreme samples on every functional end.

Usage::

    <abcrown venv python> experiments/e23_depth.py validate [--workers 6]
    <abcrown venv python> experiments/e23_depth.py run [--workers 6]
                         [--only NAME,...] [--methods m,...] [--quick]
    <abcrown venv python> experiments/e23_depth.py render
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

import common as C                                               # noqa: E402

ID = "e23_depth"
RES = C.RESULTS
BENCH = C.ROOT / "benchmarks"
T_LIM = float(os.environ.get("E23_T_LIM", "60"))   # E23: 60 s; e23_t120.py: 120 s
SLACK = 2.0               # members stop their own loops this early
ALPHA_ITERS = 60
N_SAMP = 20000
SAMP_SEED = 23
ATTACK_SEED_784 = 2307
HEAVY_RESTARTS = 16
TOL = 1e-7
WORKERS = 6

NATIVE = ["ibp", "ibp-elide", "crown", "alpha", "alpha-int", "bab",
          "star-approx", "star-hybrid", "star-exact"]


def _f(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else (None if np.isnan(v) else
                                                (1e300 if v > 0 else -1e300))
    return v


def _jd(o):
    if isinstance(o, dict):
        return {str(k): _jd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jd(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jd(v) for v in o.tolist()]
    return _f(o)


# ====================================================================
#                          instances and queries
# ====================================================================

def index():
    return json.loads((BENCH / "e23_index.json").read_text())["instances"]


def family(name):
    return name.split("-e23-")[0] if "-e23-" in name else name.rsplit("-", 1)[0]


def arm_of(name):
    return name.rsplit("-", 1)[1]


def load(name):
    import bench_v2 as BV
    return BV.load(name)


def queries(name, spec, arrays):
    """Uniform query list.  Every query is a set of lower-bound objectives
    ``C z + A u + d`` that must be positive (robust, strict) or non-negative
    (box), plus, for box queries, the functional ranges to certify."""
    import bench_v2 as BV
    out = []
    if spec["type"] == "cls":
        for q in BV.robust_queries(spec, arrays):
            out.append(dict(kind="robust", qid=q["qid"], lo=q["lo"],
                            hi=q["hi"], x0=q["x0"], eps=q["eps"],
                            label=q["label"], idx=q["idx"],
                            eps255=q["eps255"]))
        return out
    for p in spec["properties"]:
        for b in p["boxes"]:
            out.append(dict(kind="box", qid=f"{p['id']}-{b['idx']}",
                            prop=p["id"], lo=np.asarray(b["lo"], float),
                            hi=np.asarray(b["hi"], float),
                            funs=b["functionals"]))
    return out


def range_objectives(q, n_out, n_in):
    """min and max of every functional: rows (2i) lower, (2i+1) -upper."""
    Cs, As, ds = [], [], []
    for fn in q["funs"]:
        az, au, c = (np.asarray(fn["a_z"], float), np.asarray(fn["a_u"], float),
                     float(fn["c"]))
        Cs += [az, -az]
        As += [au, -au]
        ds += [c, -c]
    return np.array(Cs), np.array(As), np.array(ds)


def prop_objectives(q):
    """The property's own objectives: ``F - t_lo >= 0``, ``t_hi - F >= 0``."""
    Cs, As, ds, names = [], [], [], []
    for fn in q["funs"]:
        az, au, c = (np.asarray(fn["a_z"], float), np.asarray(fn["a_u"], float),
                     float(fn["c"]))
        if fn["t_lo"] is not None:
            Cs.append(az)
            As.append(au)
            ds.append(c - fn["t_lo"])
            names.append((fn["name"], "lo"))
        if fn["t_hi"] is not None:
            Cs.append(-az)
            As.append(-au)
            ds.append(fn["t_hi"] - c)
            names.append((fn["name"], "hi"))
    return np.array(Cs), np.array(As), np.array(ds), names


def slack_of_ranges(q, ranges):
    """Property slack from certified (or attained) functional ranges."""
    s = np.inf
    for fn in q["funs"]:
        lo, hi = ranges[fn["name"]]
        if fn["t_lo"] is not None:
            s = min(s, lo - fn["t_lo"])
        if fn["t_hi"] is not None:
            s = min(s, fn["t_hi"] - hi)
    return float(s)


def margin_objectives(n_out, label):
    js = [j for j in range(n_out) if j != label]
    Cm = np.zeros((len(js), n_out))
    for k, j in enumerate(js):
        Cm[k, label], Cm[k, j] = 1.0, -1.0
    return js, Cm


def misclassified(net, x, label):
    return int(net.predict(np.asarray(x, float)[None, :])[0]) != int(label)


def box_violation(net, q, x):
    """Re-executed: does ``x`` violate the box property?"""
    x = np.clip(np.asarray(x, float), q["lo"], q["hi"])
    z = net.forward(x[None, :])[0]
    for fn in q["funs"]:
        v = float(np.dot(fn["a_u"], x) + np.dot(fn["a_z"], z) + fn["c"])
        if fn["t_lo"] is not None and v < fn["t_lo"]:
            return True
        if fn["t_hi"] is not None and v > fn["t_hi"]:
            return True
    return False


# ====================================================================
#                 sparse LP form of the deep approx star (784)
# ====================================================================

class LPStar:
    """kanverify's approx star with ``tighten=True`` for a deep KAN, as an LP
    with explicit node variables.

    The star of ``reach(..., mode="approx", tighten=True)`` has predicate
    ``[x, delta^0, ..., delta^{L-1}]`` with ``x`` in the box, ``delta^l`` in
    ``[off_lo, off_hi]`` and the tighten rows ``e_lo <= A z^l_p + delta <=
    e_hi``, where ``z^{l+1}_q = sum_p (A^l_{qp} z^l_p + delta^l_{qp})`` is an
    affine image of the predicate.  Adding ``z^1..z^L`` as variables tied by
    those equalities leaves the projection on the predicate -- hence every
    LP value -- unchanged, and keeps every row sparse (the generator form of
    E12b's ``KANSparseStarDeep`` puts a dense ``V^{l}`` row into every tighten
    row from layer 3 on).  Layer ``l``'s edges are relaxed (kanverify's rule,
    ``crown_deep.RelaxCache``) on the LP bounds of ``z^l``, exactly as
    ``reach_layer`` relaxes on ``Star.bounds``.
    """

    def __init__(self, net, lo, hi, deadline=None):
        import scipy.sparse as sp
        from scipy.optimize import linprog
        from kanverify.lpstatus import lp_outcome
        import crown_deep as CD
        self.sp, self.linprog, self.lp_outcome = sp, linprog, lp_outcome
        self.net = net
        self.cache = CD.RelaxCache(net.layers)
        self.deadline = deadline
        lo = np.asarray(lo, float)
        hi = np.asarray(hi, float)
        self.n_lp = 0
        self.nv = lo.size
        self.bounds = [(float(a), float(b)) for a, b in zip(lo, hi)]
        self.eq_r, self.eq_c, self.eq_v = [], [], []
        self.ub_r, self.ub_c, self.ub_v, self.ub_b = [], [], [], []
        self.n_eq = 0
        self.n_ub = 0
        zidx = np.arange(lo.size)            # variable index of z^0 = x
        blo, bhi = lo, hi
        self.boxes = [(lo, hi)]
        for l, ly in enumerate(net.layers):
            ent = self.cache.layer(l, blo, bhi)
            Q, P = ly.n_out, ly.n_in
            d0 = self.nv
            self.nv += Q * P
            self.bounds += [(float(a), float(b)) for a, b in
                            zip(ent["ol"].reshape(-1), ent["oh"].reshape(-1))]
            z0 = self.nv
            self.nv += Q
            self.bounds += [(None, None)] * Q
            qq, pp = np.divmod(np.arange(Q * P), P)
            dvar = d0 + np.arange(Q * P)
            # equality rows: z_q - sum_p A_qp z_p - sum_p delta_qp = 0
            for q in range(Q):
                r = self.n_eq + q
                self.eq_r += [r] * (2 * P + 1)
                self.eq_c += [z0 + q] + list(zidx) + list(d0 + q * P
                                                          + np.arange(P))
                self.eq_v += [1.0] + list(-ent["A"][q]) + [-1.0] * P
            self.n_eq += Q
            # tighten rows: A z_p + delta <= e_hi ; -(A z_p + delta) <= -e_lo
            A = ent["A"].reshape(-1)
            for sgn, rhs in ((1.0, ent["eh"].reshape(-1)),
                             (-1.0, -ent["el"].reshape(-1))):
                rows = self.n_ub + np.arange(Q * P)
                self.ub_r += list(np.repeat(rows, 2))
                cc = np.empty(2 * Q * P, int)
                cc[0::2] = zidx[pp]
                cc[1::2] = dvar
                vv = np.empty(2 * Q * P)
                vv[0::2] = sgn * A
                vv[1::2] = sgn
                self.ub_c += list(cc)
                self.ub_v += list(vv)
                self.ub_b += list(rhs)
                self.n_ub += Q * P
            zidx = z0 + np.arange(Q)
            if l == len(net.layers) - 1:
                break
            blo, bhi = self._box(zidx)
            self.boxes.append((blo, bhi))
        self.zout = zidx

    def _mats(self):
        sp = self.sp
        Aeq = sp.csr_matrix((self.eq_v, (self.eq_r, self.eq_c)),
                            shape=(self.n_eq, self.nv))
        Aub = sp.csr_matrix((self.ub_v, (self.ub_r, self.ub_c)),
                            shape=(self.n_ub, self.nv))
        bounds = self.bounds + [(None, None)] * (self.nv - len(self.bounds))
        return Aeq, Aub, np.asarray(self.ub_b, float), bounds

    def _solve(self, cvec, mats):
        Aeq, Aub, bub, bounds = mats
        r = self.linprog(cvec, A_ub=Aub, b_ub=bub, A_eq=Aeq,
                         b_eq=np.zeros(Aeq.shape[0]), bounds=bounds,
                         method="highs")
        self.n_lp += 1
        if self.lp_outcome(r, "E23.LPStar") == "infeasible":
            return np.inf, None
        return float(r.fun), r.x

    def _box(self, zidx):
        mats = self._mats()
        lo = np.empty(len(zidx))
        hi = np.empty(len(zidx))
        for i, v in enumerate(zidx):
            if self.deadline is not None and time.perf_counter() > self.deadline:
                raise TimeoutError("LPStar: deadline in intermediate bounds")
            c = np.zeros(self.nv)
            c[v] = 1.0
            lo[i] = self._solve(c, mats)[0]
            hi[i] = -self._solve(-c, mats)[0]
        return lo, hi

    def minimise(self, w_out, w_in=None):
        mats = self._mats()
        c = np.zeros(self.nv)
        c[self.zout] = w_out
        n0 = self.boxes[0][0].size
        if w_in is not None:
            c[:n0] += w_in
        v, x = self._solve(c, mats)
        return v, (None if x is None else x[:n0].copy())


# ====================================================================
#                         the members (worker side)
# ====================================================================

def _ibp_boxes(net, lo, hi, cache):
    boxes = [(np.asarray(lo, float), np.asarray(hi, float))]
    for l in range(len(net.layers)):
        ent = cache.layer(l, *boxes[-1])
        boxes.append((ent["el"].sum(1), ent["eh"].sum(1)))
    return boxes


def _interval_fun(fn, lo, hi, zlo, zhi):
    au, az, c = (np.asarray(fn["a_u"], float), np.asarray(fn["a_z"], float),
                 float(fn["c"]))
    a = c + np.sum(np.minimum(au * lo, au * hi)) + np.sum(np.minimum(az * zlo,
                                                                     az * zhi))
    b = c + np.sum(np.maximum(au * lo, au * hi)) + np.sum(np.maximum(az * zlo,
                                                                     az * zhi))
    return float(a), float(b)


def _ranges_from_lb(q, lb):
    return {fn["name"]: (float(lb[2 * i]), float(-lb[2 * i + 1]))
            for i, fn in enumerate(q["funs"])}


def native(method, net, q, deadline):
    """Run one native member.  Returns a dict with ``slack`` (certified
    property slack: margin for robustness), ``cand`` (a candidate input to
    re-execute, or None), ``ranges`` (box: certified functional ranges) and
    member-specific extras."""
    import crown_deep as CD
    lo, hi = np.asarray(q["lo"], float), np.asarray(q["hi"], float)
    n_out, n_in = net.widths[-1], net.widths[0]
    cache = CD.RelaxCache(net.layers)
    rob = q["kind"] == "robust"
    if rob:
        js, Cm = margin_objectives(n_out, q["label"])
        Am, dm = np.zeros((len(js), n_in)), np.zeros(len(js))
    else:
        Cm, Am, dm = range_objectives(q, n_out, n_in)
    out = {}
    if method in ("ibp", "ibp-elide"):
        boxes = _ibp_boxes(net, lo, hi, cache)
        zlo, zhi = boxes[-1]
        if method == "ibp":
            if rob:
                lab = q["label"]
                slack = float(min(zlo[lab] - zhi[j] for j in js))
                return dict(slack=slack, cand=None)
            rg = {fn["name"]: _interval_fun(fn, lo, hi, zlo, zhi)
                  for fn in q["funs"]}
            return dict(slack=slack_of_ranges(q, rg), ranges=rg, cand=None)
        tl, th = boxes[-2]
        el = CD._top_parallel(net.layers[-1], Cm, tl, th)[3]
        lbz = el.sum(1)                              # C z lower bounds
        a = np.minimum(Am * lo, Am * hi).sum(1)      # interval of A u
        lb = lbz + a + dm
        if rob:
            return dict(slack=float(lb.min()), cand=None)
        rg = _ranges_from_lb(q, lb)
        return dict(slack=slack_of_ranges(q, rg), ranges=rg, cand=None)
    if method == "crown":
        lb, xs, _ = CD.crown_objectives(cache, lo, hi, Cm, Am, dm)
    elif method in ("alpha", "alpha-int"):
        r = CD.alpha_objectives(net, lo, hi, Cm, Am, dm, iters=ALPHA_ITERS,
                                inter_alpha=(method == "alpha-int"),
                                cache=cache, t_deadline=deadline)
        lb, xs = r["lb"], r["x"]
        out.update(n_opt_worse=int(np.sum(r["lb_opt"] < r["lb_init"])),
                   lb_init_min=_f(float(np.min(r["lb_init"]))),
                   n_inter_alpha=int(r["info"].get("n_inter_alpha", 0)))
    elif method == "bab":
        t_left = deadline - time.perf_counter()
        if rob:
            r = CD.bab_margin(net, lo, hi, q["label"], time_limit=t_left)
            slack = r["bound"] if r["verdict"] != "FALSIFIED" else None
        else:
            Cp, Ap, dp, _ = prop_objectives(q)
            r = CD.bab_objectives(net, lo, hi, Cp, Ap, dp,
                                  np.zeros(len(dp), bool), time_limit=t_left)
            slack = r["bound"] if r["verdict"] != "FALSIFIED" else None
        out.update(bab_verdict=r["verdict"], cand=r.get("cex"),
                   n_domains=int(r["n_domains"]),
                   n_splits_input=int(r["n_in_splits"]),
                   n_splits_hidden=int(r["n_h_splits"]),
                   max_depth=int(r["max_depth"]),
                   bab_timed_out=bool(r.get("timed_out", False)),
                   bound_root=_jd(r.get("bound_root")))
        out["slack"] = slack
        if out["cand"] is not None:
            out["cand"] = np.asarray(out["cand"], float)
        return out
    elif method.startswith("star-"):
        return star(method[5:], net, q, deadline)
    else:
        raise KeyError(method)
    if rob:
        k = int(np.argmin(lb))
        out.update(slack=float(lb[k]), cand=xs[k])
        return out
    rg = _ranges_from_lb(q, lb)
    out.update(slack=slack_of_ranges(q, rg), ranges=rg,
               cand=xs[int(np.argmin(lb))])
    return out


def star(mode, net, q, deadline):
    from kanverify import Star, box_star, reach
    lo, hi = np.asarray(q["lo"], float), np.asarray(q["hi"], float)
    n_out, n_in = net.widths[-1], net.widths[0]
    rob = q["kind"] == "robust"
    if n_in > 64:
        if mode != "approx":
            raise NotImplementedError("star-%s at %d inputs" % (mode, n_in))
        S = LPStar(net, lo, hi, deadline=deadline)
        js, _ = margin_objectives(n_out, q["label"])
        best, bx = np.inf, None
        for j in js:
            w = np.zeros(n_out)
            w[q["label"]], w[j] = 1.0, -1.0
            v, x = S.minimise(w)
            if v < best:
                best, bx = v, x
        return dict(slack=float(best), cand=bx, n_lp=int(S.n_lp))
    stars, st = reach(net, box_star(lo, hi), mode=mode, max_stars=200000,
                      tighten=True)
    extra = dict(stars_out=int(st.stars_out),
                 split_truncated=bool(st.split_truncated))
    if rob:
        js, _ = margin_objectives(n_out, q["label"])
        best, bx = np.inf, None
        for s in stars:
            for j in js:
                w = np.zeros(n_out)
                w[q["label"]], w[j] = 1.0, -1.0
                v, _, a = s.minimise(w)
                if v < best:
                    best, bx = v, (None if a is None else a[:n_in])
        return dict(slack=float(best), cand=bx, **extra)
    rg, cand, cbest = {}, None, np.inf
    for fn in q["funs"]:
        au, az, c = (np.asarray(fn["a_u"], float), np.asarray(fn["a_z"], float),
                     float(fn["c"]))
        vlo, vhi = np.inf, -np.inf
        for s in stars:
            E = np.zeros(s.n_pred)
            E[:n_in] = au
            w = az @ s.V + E
            ss = Star(np.array([az @ s.c + c]), w[None, :], s.C, s.d)
            v1, _, a1 = ss.minimise(np.ones(1))
            v2, _, a2 = ss.minimise(-np.ones(1))
            if v1 < vlo:
                vlo = v1
            if -v2 > vhi:
                vhi = -v2
            for v_, a_, t_, sg in ((v1, a1, fn["t_lo"], 1.0),
                                   (-v2, a2, fn["t_hi"], -1.0)):
                if t_ is not None and a_ is not None:
                    sl = sg * (v_ - t_)
                    if sl < cbest:
                        cbest, cand = sl, a_[:n_in]
        rg[fn["name"]] = (float(vlo), float(vhi))
    return dict(slack=slack_of_ranges(q, rg), ranges=rg, cand=cand, **extra)


# ---------------------------------------------------------------- converted

def _conv_ranges(net, lo, hi):
    """Per-query conversion ranges: sound per-coordinate ranges of every KAN
    layer's input (KAN IBP, the same interval object E18 used, computed with
    the grouped relaxation)."""
    import crown_deep as CD
    boxes = _ibp_boxes(net, lo, hi, CD.RelaxCache(net.layers))
    return [boxes[l] for l in range(len(net.layers))]


def converted(method, net, q, deadline):
    import e18_relu_compare as E18
    E18._torch_import()
    torch = E18._TORCH["torch"]
    lo, hi = np.asarray(q["lo"], float), np.asarray(q["hi"], float)
    n_out, n_in = net.widths[-1], net.widths[0]
    rob = q["kind"] == "robust"
    base, s = method.split("@")
    s = None if s == "exact" else int(s)
    t0 = time.perf_counter()
    if s is None:
        rn = E18.convert_pwl(net)
    else:
        rn = E18.convert_cubic(net, _conv_ranges(net, lo, hi), s)
    vlo, vhi, _ = E18.input_box(rn, net, lo, hi, local=True)
    t_conv = time.perf_counter() - t0
    if rob:
        js, Cm = margin_objectives(n_out, q["label"])
        rows, rhs = Cm, np.zeros(len(js))
        model = E18.torch_model(rn, relational=False)
    else:
        Cp, Ap, dp, _ = prop_objectives(q)
        rows = np.hstack([Cp, Ap])              # rows @ [z; u] + d >= 0
        rhs = -dp
        model = E18.torch_model(rn, relational=True)
    info = dict(conv_secs=t_conv, relu_D=int(rn.D),
                relu_units=int(sum(W.shape[0] for W, _ in rn.maps[:-1])),
                err_margin_max=_f(rn.meta.get("err_margin_max")))
    if base == "lirpa-alpha":
        with E18._quiet():
            bm = E18._TORCH["BM"](model, torch.zeros(1, rn.D,
                                                     dtype=torch.float64),
                                  device="cpu", bound_opts={
                                      "optimize_bound_args": {"iteration": 20}})
        lb, _ = E18.lirpa_bounds(bm, vlo, vhi, rows, "alpha-CROWN")
        slack = float(np.min(lb - rhs))
        return dict(slack=slack, cand=None, **info)
    if base == "abcrown":
        E18._abc_import()
        T = max(deadline - time.perf_counter(), 1.0)
        status, secs, doms, cex = E18.abcrown_verify(model, vlo, vhi, rows,
                                                     rhs, T)
        kind = E18.abc_status(status)
        info.update(abc_status=str(status), abc_secs=secs, bab_domains=doms)
        cand = None if cex is None else np.asarray(cex, float)[:n_in]
        return dict(slack=None, cand=cand,
                    abc_kind=kind, complete_proof=(kind == "PROVED"), **info)
    raise KeyError(method)


def run_task(task):
    """Worker-side body of one (query, member) or attack task.  Loads the
    network from the released files -- inside the timed window."""
    t0 = time.perf_counter()
    deadline = task["t_dispatch_local"] + T_LIM - SLACK
    name = task["name"]
    net, spec, arrays = load(name)
    q = queries(name, spec, arrays)[task["qi"]]
    t_load = time.perf_counter() - t0
    m = task["method"]
    if m == "attack":
        r = attack(net, q, heavy=task.get("heavy", False))
    elif m in NATIVE:
        r = native(m, net, q, deadline)
    else:
        r = converted(m, net, q, deadline)
    r["load_secs"] = t_load
    r["worker_secs"] = time.perf_counter() - t0
    return r


# ---------------------------------------------------------------- attack

def attack(net, q, heavy=False):
    """Attained values.  Robust: lowest margin found (+ point).  Box: the
    attained functional ranges (samples + PGD) and the most violating point."""
    import beta_crown_member as BC
    import e13_crown as E13
    import mnist as MN
    lo, hi = np.asarray(q["lo"], float), np.asarray(q["hi"], float)
    n_out, n_in = net.widths[-1], net.widths[0]
    if q["kind"] == "robust":
        lab = q["label"]
        if n_in >= 784:
            am, ax = MN.attack_margin_hd(
                net, q["x0"], q["eps"], lab,
                restarts=(HEAVY_RESTARTS if heavy else 4),
                steps=(60 if heavy else 25),
                seed=ATTACK_SEED_784 + q["idx"] + (1000 if heavy else 0))
        else:
            am, ax = C.attack_margin(net, q["x0"], q["eps"], lab)
        return dict(attained=float(am), cand=np.asarray(ax, float),
                    violated=bool(am <= 0 and misclassified(
                        net, np.clip(ax, lo, hi), lab)))
    U = E13.sample_box(net, lo, hi, N_SAMP, SAMP_SEED + (1 if heavy else 0))
    Z = net.forward(U)
    Cm, Am, dm = range_objectives(q, n_out, n_in)
    V = Z @ Cm.T + U @ Am.T + dm[None, :]
    starts = [U[int(np.argmin(V[:, k]))] for k in range(V.shape[1])]
    pts = BC.pgd(net, lo, hi, Cm, Am, dm, starts,
                 steps=(60 if heavy else 30))
    P = np.vstack([U, np.array([p for p in pts if p is not None])])
    ZP = net.forward(P)
    VP = ZP @ Cm.T + P @ Am.T + dm[None, :]
    rg = {fn["name"]: (float(VP[:, 2 * i].min()), float(-VP[:, 2 * i + 1].min()))
          for i, fn in enumerate(q["funs"])}
    # the most violating attained point
    Cp, Ap, dp, _ = prop_objectives(q)
    S = ZP @ Cp.T + P @ Ap.T + dp[None, :]
    i = int(np.argmin(S.min(1)))
    att = float(S.min())
    return dict(attained=att, ranges=rg, cand=P[i],
                violated=bool(att < 0 and box_violation(net, q, P[i])))


# ====================================================================
#                         parent: dispatch with a hard limit
# ====================================================================

def _worker_main(conn):
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    t0 = time.perf_counter()
    imp = {}
    try:
        import crown_deep  # noqa: F401
        import e18_relu_compare as E18
        imp["torch"] = bool(E18._torch_import())
        imp["abcrown"] = bool(E18._abc_import())
    except Exception as exc:                                  # noqa: BLE001
        imp["error"] = f"{type(exc).__name__}: {exc}"
    imp["import_secs"] = time.perf_counter() - t0
    conn.send(("ready", imp))
    while True:
        task = conn.recv()
        if task is None:
            break
        task["t_dispatch_local"] = time.perf_counter()
        try:
            r = run_task(task)
            r["worker_secs"] = time.perf_counter() - task["t_dispatch_local"]
            r = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                 for k, v in r.items()}
            conn.send(("ok", r))
        except Exception as exc:                              # noqa: BLE001
            conn.send(("err", dict(error=f"{type(exc).__name__}: {exc}"[:600],
                                   tb=traceback.format_exc()[-1500:])))


class Pool:
    """Warm single-thread workers; the parent kills a task at 60 s by its own
    clock.  A task's reported time is the worker's own end-to-end clock
    (receipt of the task to sending the result: network load, conversion,
    initialisation, attack, verification), so a parent busy elsewhere (e.g.
    starting a replacement worker) cannot inflate it; a task killed by the
    parent is a TIMEOUT whatever its clock says."""

    def __init__(self, n):
        import multiprocessing as mp
        self.ctx = mp.get_context("spawn")
        self.n = n
        self.workers = [self._spawn() for _ in range(n)]
        self.import_info = []

    def _spawn(self):
        a, b = self.ctx.Pipe()
        p = self.ctx.Process(target=_worker_main, args=(b,), daemon=True)
        p.start()
        return dict(p=p, conn=a, task=None, t=None, info=None, ready=False)

    def run(self, tasks, on_result):
        from multiprocessing.connection import wait
        todo = list(tasks)
        busy = 0
        while todo or busy:
            for w in self.workers:
                if w["ready"] and w["task"] is None and todo:
                    t = todo.pop(0)
                    w["task"], w["t"] = t, time.perf_counter()
                    w["conn"].send(dict(t))
                    busy += 1
            act = [w for w in self.workers if w["task"] is not None]
            warm = [w for w in self.workers if not w["ready"]]
            now = time.perf_counter()
            tmo = min([w["t"] + T_LIM - now for w in act] + [5.0])
            ready = wait([w["conn"] for w in act + warm],
                         timeout=max(0.01, tmo))
            now = time.perf_counter()
            for i, w in enumerate(self.workers):
                if not w["ready"]:
                    if w["conn"] in ready:
                        try:
                            tag, info = w["conn"].recv()
                            w["ready"], w["info"] = True, info
                            self.import_info.append(info)
                        except EOFError:
                            self.workers[i] = self._spawn()
                    continue
                if w["task"] is None:
                    continue
                if w["conn"] in ready:
                    try:
                        tag, r = w["conn"].recv()
                    except EOFError:
                        tag, r = "err", dict(error="worker died")
                    secs = (r.get("worker_secs", now - w["t"])
                            if isinstance(r, dict) else now - w["t"])
                    if tag == "ok" and now - w["t"] > T_LIM + 1.0:
                        tag = "timeout"          # parent clock: over the limit
                    on_result(w["task"], tag, r, secs)
                    w["task"] = None
                    busy -= 1
                    if tag == "err" and not w["p"].is_alive():
                        self.workers[i] = self._spawn()
                elif now - w["t"] >= T_LIM:
                    w["p"].kill()
                    w["p"].join(5)
                    on_result(w["task"], "timeout", {}, now - w["t"])
                    busy -= 1
                    self.workers[i] = self._spawn()

    def close(self):
        for w in self.workers:
            try:
                w["conn"].send(None)
            except Exception:                                 # noqa: BLE001
                pass
        for w in self.workers:
            w["p"].join(10)
            if w["p"].is_alive():
                w["p"].kill()


# ====================================================================
#                             task lists, rows
# ====================================================================

def methods_for(name, n_in):
    arm = arm_of(name)
    m = ["ibp", "ibp-elide", "crown", "alpha", "alpha-int", "bab",
         "star-approx"]
    if n_in <= 8:
        m.append("star-hybrid")
        if arm == "pwl":
            m.append("star-exact")
    if arm == "pwl":
        m += ["lirpa-alpha@exact", "abcrown@exact"]
    else:
        m += ["lirpa-alpha@4", "abcrown@1", "abcrown@4"]
    return m


def verdict_row(task, tag, r, secs, net, q, att):
    """Classify one result.  PROVED requires a positive (robust) / non-negative
    (box) certified slack, or a complete-verifier proof, within 60 s
    end-to-end; FALSIFIED requires a re-executed violation."""
    row = dict(kind="query", instance=task["name"], family=family(task["name"]),
               depth=len(net.layers), arm=arm_of(task["name"]),
               qid=q["qid"], qkind=q["kind"], method=task["method"],
               secs=float(secs), status=tag)
    if q["kind"] == "robust":
        row.update(eps=float(q["eps"]), eps255=q.get("eps255"))
    else:
        row.update(prop=q["prop"])
    if tag == "timeout" or secs > T_LIM:
        row.update(verdict="TIMEOUT", slack=None)
        return row
    if tag == "err":
        row.update(verdict="ERROR", slack=None, error=r.get("error"),
                   tb=r.get("tb"))
        return row
    slack = r.get("slack")
    for k, v in r.items():
        if k not in ("slack", "cand", "ranges"):
            row[k] = _jd(v)
    if "ranges" in r and r["ranges"] is not None:
        row["ranges"] = _jd(r["ranges"])
    row["slack"] = _f(slack)
    rob = q["kind"] == "robust"
    proved = slack is not None and ((slack > 0) if rob else (slack >= 0))
    if task["method"].startswith("abcrown"):
        proved = bool(r.get("complete_proof"))
    if proved:
        row["verdict"] = "PROVED"
        return row
    cand = r.get("cand")
    if cand is not None:
        x = np.clip(np.asarray(cand, float), q["lo"], q["hi"])
        bad = (misclassified(net, x, q["label"]) if rob
               else box_violation(net, q, x))
        if bad:
            row.update(verdict="FALSIFIED", witness_source="own",
                       cex=x.tolist() if x.size <= 16 else None)
            return row
    if att is not None and att.get("violated"):
        row.update(verdict="FALSIFIED", witness_source="attack")
        return row
    if task["method"] == "bab" and r.get("bab_verdict") == "FALSIFIED":
        row["verdict"] = "UNKNOWN"
        row["note"] = "bab reported a counterexample that did not re-execute"
        return row
    row["verdict"] = "UNKNOWN"
    return row


def _key(r):
    return (r["instance"], r["qid"], r["method"])


def run(names, methods_only=None, workers=WORKERS, quick=False, tag="run"):
    path = RES / f"{ID}_{tag}.jsonl"
    done = set()
    att = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add(_key(r))
                if r["method"] == "attack":
                    att[(r["instance"], r["qid"])] = r
    tasks_att, tasks = [], []
    meta = {}
    for name in names:
        net, spec, arrays = load(name)
        qs = queries(name, spec, arrays)
        sel = list(range(len(qs)))
        if quick:
            sel = sel[::max(1, len(sel) // 3)][:3]
        meta[name] = (net, qs)
        ms = methods_for(name, net.widths[0])
        if methods_only:
            ms = [m for m in ms if m in methods_only or
                  m.split("@")[0] in methods_only]
        for qi in sel:
            q = qs[qi]
            if (name, q["qid"], "attack") not in done:
                tasks_att.append(dict(name=name, qi=qi, method="attack",
                                       heavy=True))
            for m in ms:
                if (name, q["qid"], m) not in done:
                    tasks.append(dict(name=name, qi=qi, method=m))
    # interleave instances so slow ones spread over the workers
    tasks.sort(key=lambda t: (t["qi"], t["name"], t["method"]))
    print(f"[e23] {len(tasks_att)} attack + {len(tasks)} member tasks, "
          f"{workers} workers -> {path.name}", flush=True)
    pool = Pool(workers)
    fh = open(path, "a")
    t0 = time.perf_counter()
    n = [0]
    total = len(tasks_att) + len(tasks)

    def on_att(task, tag_, r, secs):
        net, qs = meta[task["name"]]
        q = qs[task["qi"]]
        row = dict(kind="query", instance=task["name"], qid=q["qid"],
                   method="attack", qkind=q["kind"], secs=float(secs),
                   status=tag_)
        if tag_ == "ok":
            row.update(attained=_f(r["attained"]), violated=bool(r["violated"]),
                       ranges=_jd(r.get("ranges")),
                       cex=(None if not r["violated"] or len(r["cand"]) > 16
                            else _jd(r["cand"])))
            att[(task["name"], q["qid"])] = row
        else:
            row.update(error=r.get("error"))
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        n[0] += 1

    def on_res(task, tag_, r, secs):
        net, qs = meta[task["name"]]
        q = qs[task["qi"]]
        row = verdict_row(task, tag_, r, secs, net, q,
                          att.get((task["name"], q["qid"])))
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        n[0] += 1
        if n[0] % 50 == 0 or n[0] == total:
            print(f"[e23] {n[0]}/{total} ({time.perf_counter() - t0:7.0f} s) "
                  f"last {task['name']} {q['qid']} {task['method']} "
                  f"{row['verdict']} {secs:.1f}s", flush=True)

    try:
        pool.run(tasks_att, on_att)
        pool.run(tasks, on_res)
    finally:
        info = pool.import_info
        pool.close()
        fh.close()
    with open(RES / f"{ID}_{tag}_runs.jsonl", "a") as f2:
        f2.write(json.dumps(dict(names=names, n_tasks=total, workers=workers,
                                 wall=time.perf_counter() - t0,
                                 worker_import=info, quick=quick,
                                 finished=time.strftime("%Y-%m-%d %H:%M:%S")))
                 + "\n")


def versions():
    import platform
    import scipy
    out = dict(python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__)
    try:
        import torch
        out["torch"] = torch.__version__
        import auto_LiRPA
        out["auto_LiRPA"] = auto_LiRPA.__version__
    except Exception as exc:                                  # noqa: BLE001
        out["torch_error"] = str(exc)
    out["executable"] = sys.executable
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "validate", "render"])
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--only", default=None)
    ap.add_argument("--methods", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    if a.stage == "render":
        import e23_render as R
        R.render()
        return
    if a.stage == "validate":
        import e23_validate as V
        V.main(workers=a.workers)
        return
    names = [r["name"] for r in index() if r.get("included", True)]
    if a.only:
        names = [n for n in names if any(n.startswith(o)
                                         for o in a.only.split(","))]
    run(names, a.methods.split(",") if a.methods else None, a.workers,
        a.quick, tag=a.tag + ("_quick" if a.quick else ""))


if __name__ == "__main__":
    main()
