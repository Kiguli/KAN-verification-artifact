"""E16 -- the degree-1 convert-to-ReLU baseline (Table 3 row 8, App. B.7).

A degree-1, no-base KAN is continuous piecewise affine, so it **is** a ReLU
network.  Per KAN layer and input coordinate p, with knots t_0 < ... < t_M
(M + 1 = G + 3 for k = 1) and per-cell slopes s_g (the two tails have slope 0:
the spline part vanishes outside the extended grid),

    phi_{q,p}(x) = sum_g (s_{q,p,g} - s_{q,p,g-1}) ReLU(x - t_g),

and all n_out edges leaving p **share** the M + 1 hidden units ReLU(x_p - t_g)
(knots are per layer, not per edge).  The converted network has n_in (G + 3)
ReLUs per KAN layer (shared) instead of n_in n_out (G + 3) (one hinge set per
edge, unshared); both counts are reported.

On the converted network we run the four standard ReLU verifiers, implemented
here in the minimal faithful form of their papers (no library is installed):

* ``relu-ibp``   interval bound propagation;
* ``relu-crown`` CROWN (backward linear bounds, adaptive lower slope,
  intermediate bounds by backward substitution intersected with IBP);
* ``relu-star``  NNV-style exact star reachability (Tran et al., FM 2019):
  split every neuron whose LP range straddles 0, after an IBP pre-filter;
* ``relu-milp``  big-M MILP (Tjeng et al., ICLR 2019): one binary per unstable
  ReLU, big-M from IBP bounds;

and against them, **in the same process on the same queries**, the KAN-native
members: ``kan-star`` (exact mode), ``kan-milp`` (E6's encoding), ``kan-ibp``
(plain, and elided), ``kan-crown`` (crown-best).  Networks and queries are
loaded from benchmark release v2; 40 queries (boxes) per network, spread evenly
over the released list.  At most 4 worker processes (one network each), so the
time ratios are measured without heavy contention.

Usage: ``python experiments/e16_relu.py [--quick] [--render-only] [--diagnose]``
"""

import argparse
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

import numpy as np                                                # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, linprog, milp  # noqa: E402

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402
import crown_member as CM                                        # noqa: E402
import e13_crown as E13                                          # noqa: E402
import e6_milp as E6                                             # noqa: E402
from kanverify import box_star, hull, reach, verify_from_stars      # noqa: E402
from kanverify.lpstatus import lp_outcome, milp_dual_bound         # noqa: E402

ID = "e16_relu"
NETS = ["e1-annulus-pwl", "cs5-moons-pwl", "cs5b-tab4-pwl", "cs1-ctrl-pwl",
        "magic-pwl", "drybean-pwl", "wdbc-pwl"]
N_Q = 40
WORKERS = 4
EQ_N, EQ_SEED, EQ_TOL = 10000, 16, 1e-9
LP_TOL, MILP_TOL = 1e-6, 1e-4
STAR_CAP = 200000
ATT_TOL = 1e-6


# ============================================================ conversion

def convert(net):
    """``[(W, b), ...]`` affine maps with ReLU between consecutive ones."""
    aff = []
    for ly in net.layers:
        assert ly.degree == 1 and not ly.use_base
        kn, poly = ly.pieces()                     # (M+1,), (q, p, M, 2)
        T = len(kn)
        n_in, n_out = ly.n_in, ly.n_out
        s = poly[:, :, :, 1]                       # (q, p, M) cell slopes
        s_ext = np.concatenate([np.zeros((n_out, n_in, 1)), s,
                                np.zeros((n_out, n_in, 1))], axis=2)
        coef = np.diff(s_ext, axis=2)              # (q, p, T) slope jumps
        W1 = np.kron(np.eye(n_in), np.ones((T, 1)))    # (n_in*T, n_in)
        b1 = -np.tile(kn, n_in)
        W2 = coef.reshape(n_out, n_in * T)
        aff.append((W1, b1))
        aff.append((W2, np.zeros(n_out)))
    out = [aff[0]]
    i = 1
    while i < len(aff):                            # merge out_l with in_{l+1}
        W2, b2 = aff[i]
        if i + 1 < len(aff):
            W1n, b1n = aff[i + 1]
            out.append((W1n @ W2, W1n @ b2 + b1n))
            i += 2
        else:
            out.append((W2, b2))
            i += 1
    return out


def forward(aff, X):
    H = np.atleast_2d(np.asarray(X, float))
    for k, (W, b) in enumerate(aff):
        H = H @ W.T + b
        if k < len(aff) - 1:
            H = np.maximum(H, 0.0)
    return H


def sizes(net, aff):
    """Shared (as built) and unshared (one hinge set per edge) counts."""
    relus = sum(W.shape[0] for W, _ in aff[:-1])
    params = sum(W.size + b.size for W, b in aff)
    nnz = sum(int((W != 0).sum()) + int((b != 0).sum()) for W, b in aff)
    un_relus, un_par = 0, 0
    for ly in net.layers:
        T = len(ly.pieces()[0])
        un_relus += ly.n_in * ly.n_out * T
        un_par += 3 * ly.n_in * ly.n_out * T      # in-weight, bias, out-weight
    sh_relus_per_layer = [ly.n_in * len(ly.pieces()[0]) for ly in net.layers]
    return dict(relu_widths=[aff[0][0].shape[1]] + [W.shape[0] for W, _ in aff],
                relus_shared=int(relus),
                relus_shared_per_kan_layer=[int(v) for v in sh_relus_per_layer],
                params_shared_dense=int(params), params_shared_nnz=int(nnz),
                relus_unshared=int(un_relus), params_unshared=int(un_par),
                kan_params=int(C.n_params(net)),
                knots_per_layer=[int(len(ly.pieces()[0])) for ly in net.layers],
                grid_G=[int(ly.num_cells) for ly in net.layers])


# ================================================================== IBP

def ibp(aff, lo, hi):
    pre = []
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    for k, (W, b) in enumerate(aff):
        Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)
        l2 = Wp @ lo + Wn @ hi + b
        h2 = Wp @ hi + Wn @ lo + b
        pre.append((l2, h2))
        if k < len(aff) - 1:
            lo, hi = np.maximum(l2, 0), np.maximum(h2, 0)
        else:
            lo, hi = l2, h2
    return lo, hi, pre


# ================================================================ CROWN

def _relax(l, u):
    """ReLU linear bounds: upper chord, adaptive lower slope (CROWN)."""
    au = np.where(u <= 0, 0.0, np.where(l >= 0, 1.0,
                                        u / np.maximum(u - l, 1e-300)))
    bu = np.where((l < 0) & (u > 0), -au * l, 0.0)
    al = np.where(u <= 0, 0.0, np.where(l >= 0, 1.0,
                                        (u > -l).astype(float)))
    return al, au, bu


def _backward(aff, pre, k, Cm, lo0, hi0):
    """Lower bound of ``Cm @ z_k`` (pre-activation of map k) over the box."""
    Lam = Cm.copy()
    off = np.zeros(Cm.shape[0])
    for j in range(k, -1, -1):
        W, b = aff[j]
        off += Lam @ b
        Lam = Lam @ W
        if j > 0:
            l, u = pre[j - 1]
            al, au, bu = _relax(l, u)
            pos, neg = np.maximum(Lam, 0), np.minimum(Lam, 0)
            off += neg @ bu
            Lam = pos * al + neg * au
    return np.minimum(Lam, 0) @ hi0 + np.maximum(Lam, 0) @ lo0 + off


def crown_pre(aff, lo, hi):
    pre = []
    for k in range(len(aff)):
        n = aff[k][0].shape[0]
        Id = np.eye(n)
        lk = _backward(aff, pre, k, Id, lo, hi)
        uk = -_backward(aff, pre, k, -Id, lo, hi)
        il, ih, _ = ibp(aff[:k + 1], lo, hi)
        pre.append((np.maximum(lk, il), np.minimum(uk, ih)))
    return pre


def crown_margin(aff, lo, hi, label):
    pre = crown_pre(aff, lo, hi)
    n_out = aff[-1][0].shape[0]
    best = np.inf
    for j in range(n_out):
        if j == label:
            continue
        c = np.zeros((1, n_out))
        c[0, label], c[0, j] = 1.0, -1.0
        best = min(best, float(_backward(aff, pre[:-1], len(aff) - 1, c,
                                         lo, hi)[0]))
    return best, pre


# ===================================================== exact star (Tran)

class LPCount:
    n = 0


def _lp_min(s, w):
    """min w . (c + V a) over the star; returns (value, predicate point).

    ``+inf`` only for a proved-infeasible LP; any other non-optimal status
    raises ``kanverify.LPFailure`` (a RuntimeError: recorded as capped)."""
    r = linprog(w @ s.V, A_ub=s.C, b_ub=s.d, bounds=(None, None),
                method="highs")
    LPCount.n += 1
    if lp_outcome(r, "E16._lp_min") == "infeasible":
        return np.inf, None
    return r.fun + float(w @ s.c), r.x


def exact_star(aff, lo, hi, cap=STAR_CAP):
    """NNV-style exact-star ReLU reachability: a neuron is split only if its
    IBP interval straddles 0 **and** its LP range on the current star does."""
    stars = [box_star(lo, hi)]
    _, _, pre = ibp(aff, lo, hi)
    for k, (W, b) in enumerate(aff):
        stars = [s.affine_map(W, b) for s in stars]
        if k == len(aff) - 1:
            break
        l_ibp, u_ibp = pre[k]
        n = W.shape[0]
        for i in range(n):
            if l_ibp[i] >= 0:
                continue
            D = np.eye(n)
            D[i, i] = 0.0
            if u_ibp[i] <= 0:
                stars = [s.affine_map(D) for s in stars]
                continue
            new = []
            e = np.zeros(n)
            e[i] = 1.0
            for s in stars:
                lo_i = _lp_min(s, e)[0]
                if lo_i >= 0:
                    new.append(s)
                    continue
                hi_i = -_lp_min(s, -e)[0]
                if hi_i <= 0:
                    new.append(s.affine_map(D))
                    continue
                new.append(s.add_constraints(-e[None, :], np.array([0.0])))
                new.append(s.add_constraints(e[None, :], np.array([0.0]))
                           .affine_map(D))
            stars = new
            if len(stars) > cap:
                raise RuntimeError(f"star cap {cap}")
    return stars


def star_min(stars, w):
    """min over the star union of w . y, with the input attaining it."""
    best, arg = np.inf, None
    for s in stars:
        v, a = _lp_min(s, w)
        if v < best:
            best, arg = v, a
    return best, arg


# ================================================ big-M MILP (Tjeng et al.)

def relu_milp_model(aff, lo, hi):
    """Big-M model: one binary per unstable ReLU, big-M from IBP bounds."""
    _, _, pre = ibp(aff, lo, hi)
    blo, bhi, integ = list(lo), list(hi), [0] * len(lo)
    rows, rl, ru = [], [], []
    prev = list(range(len(lo)))
    n_bin, out = 0, None
    for k, (W, b) in enumerate(aff):
        n = W.shape[0]
        l, u = pre[k]
        z0 = len(blo)
        blo += list(l)
        bhi += list(u)
        integ += [0] * n
        for i in range(n):
            ent = [(z0 + i, 1.0)] + [(prev[j], -W[i, j])
                                     for j in np.flatnonzero(W[i])]
            rows.append(ent)
            rl.append(b[i])
            ru.append(b[i])
        if k == len(aff) - 1:
            out = list(range(z0, z0 + n))
            break
        a0 = len(blo)
        blo += list(np.maximum(l, 0))
        bhi += list(np.maximum(u, 0))
        integ += [0] * n
        cur = []
        for i in range(n):
            zi, ai = z0 + i, a0 + i
            if l[i] >= 0:
                rows.append([(ai, 1.0), (zi, -1.0)])
                rl.append(0.0)
                ru.append(0.0)
            elif u[i] <= 0:
                blo[ai] = bhi[ai] = 0.0
            else:
                di = len(blo)
                blo.append(0.0)
                bhi.append(1.0)
                integ.append(1)
                n_bin += 1
                rows.append([(ai, 1.0), (zi, -1.0)])       # a >= z
                rl.append(0.0)
                ru.append(np.inf)
                rows.append([(ai, 1.0), (zi, -1.0), (di, -l[i])])
                rl.append(-np.inf)                        # a <= z - l(1-d)
                ru.append(-l[i])
                rows.append([(ai, 1.0), (di, -u[i])])      # a <= u d
                rl.append(-np.inf)
                ru.append(0.0)
            cur.append(ai)
        prev = cur
    nv = len(blo)
    A = np.zeros((len(rows), nv))
    for r, ent in enumerate(rows):
        for c_, v_ in ent:
            A[r, c_] += v_
    return dict(con=LinearConstraint(A, rl, ru), bnd=Bounds(blo, bhi),
                integ=np.array(integ), nv=nv, out=out, n_in=len(lo),
                n_bin=n_bin)


def relu_milp_min(m, w_out):
    c = np.zeros(m["nv"])
    for q, wq in enumerate(w_out):
        c[m["out"][q]] += wq
    res = milp(c, constraints=m["con"], integrality=m["integ"],
               bounds=m["bnd"])
    # no certificate (-inf) unless the solve was optimal or limit-stopped
    db = milp_dual_bound(res, "E16.relu_milp_min")
    return (None if res.fun is None else float(res.fun),
            -np.inf if db is None else float(db),
            None if res.x is None else res.x[:m["n_in"]].copy(),
            int(res.status))


# =============================================================== worker

def _pick(n):
    return sorted(set(int(v) for v in np.linspace(0, n - 1, N_Q).round()))


def run_net(args):
    name, quick = args
    net, spec, arrays = BV.load(name)
    t_conv = time.perf_counter()
    aff = convert(net)
    t_conv = time.perf_counter() - t_conv
    geo = [E6.region_affine(ly) for ly in net.layers]
    d = net.widths[0]
    lays = net.layers
    # ---- equivalence on 10^4 points, on and off the grid (every layer's
    # grid is widened by 2 on both sides), plus the query centres
    rng = np.random.default_rng(EQ_SEED)
    g0, g1 = lays[0].grid_min - 2.0, lays[0].grid_max + 2.0
    X = rng.uniform(g0, g1, size=(EQ_N, d))
    err = float(np.max(np.abs(forward(aff, X) - net.forward(X))))
    h = lays[0].forward(X)
    off_grid_hidden = float(np.mean((h < lays[1].grid_min)
                                    | (h > lays[1].grid_max))) \
        if len(lays) > 1 else 0.0
    off_grid_in = float(np.mean((X < lays[0].grid_min)
                                | (X > lays[0].grid_max)))
    net_row = dict(kind="net", instance=name, widths=list(net.widths),
                   **sizes(net, aff), equiv_n=EQ_N, equiv_max_abs=err,
                   equiv_frac_input_off_grid=off_grid_in,
                   equiv_frac_hidden_off_grid=off_grid_hidden,
                   convert_secs=t_conv)
    rows = [net_row]
    if spec["type"] == "cls":
        allq = BV.robust_queries(spec, arrays)
        sel = _pick(len(allq))[:3 if quick else None]
        for qi in sel:
            rows.append(_robust_row(name, net, aff, geo, allq[qi]))
    else:
        mu = float(spec["normalisation"]["output"]["mu"][0])
        sd = float(spec["normalisation"]["output"]["sd"][0])
        boxes = BV.box_queries(spec)
        sel = _pick(len(boxes))[:3 if quick else None]
        for bi in sel:
            rows.append(_box_row(name, net, aff, geo, boxes[bi], mu, sd))
    return rows


def _t(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def _robust_row(name, net, aff, geo, q):
    x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
    n_out = net.widths[-1]
    r = dict(kind="query", instance=name, qid=q["qid"], eps=eps, label=label)
    am, ax = C.attack_margin(net, x0, eps, label)
    r["attack_margin"] = float(am)
    # ---- KAN-native
    def kstar():
        inp = box_star(lo, hi)
        stars, st = reach(net, inp, mode="exact", max_stars=20000,
                          tighten=True)
        v = verify_from_stars(net, stars, st, inp, x0, eps, label)
        return float(v.margin), int(st.stars_out), v.status
    (m, ns, stt), s = _t(kstar)
    r.update(kan_star=m, kan_star_stars=ns, kan_star_status=stt,
             kan_star_secs=s)

    def kmilp():
        prob = E6.build_milp(net, geo, x0, eps)
        fun, dual = np.inf, np.inf
        for j in range(n_out):
            if j == label:
                continue
            res, _ = E6.solve_margin(prob, label, j)
            fun = min(fun, float(res.fun))
            db = milp_dual_bound(res, "E16.kmilp")
            dual = min(dual, -np.inf if db is None else db)
        return fun, dual, int(prob["n_bin"])
    (fun, dual, nb), s = _t(kmilp)
    r.update(kan_milp=fun, kan_milp_dual=dual, kan_milp_nbin=nb,
             kan_milp_secs=s)

    def kibp():
        olo, ohi, boxes = E13.ibp_boxes(net, lo, hi)
        return E13.ibp_margin(olo, ohi, label), \
            E13.ibp_elide_margin(net, boxes, label)
    (mi, me), s = _t(kibp)
    r.update(kan_ibp=mi, kan_ibp_elide=me, kan_ibp_secs=s)

    def kcrown():
        stk = CM.crown_stack(net, lo, hi, intermediates="crown")
        a = CM.margin(net, lo, hi, label, stack=stk)["bound"]
        b = CM.margin(net, lo, hi, label, elide=True, stack=stk)["bound"]
        return max(a, b)
    mc, s = _t(kcrown)
    r.update(kan_crown=mc, kan_crown_secs=s)
    # ---- converted ReLU network
    def ribp():
        l_, h_, _ = ibp(aff, lo, hi)
        return float(min(l_[label] - h_[j] for j in range(n_out)
                         if j != label))
    v, s = _t(ribp)
    r.update(relu_ibp=v, relu_ibp_secs=s)
    (v, _), s = _t(crown_margin, aff, lo, hi, label)
    r.update(relu_crown=v, relu_crown_secs=s)
    LPCount.n = 0
    t0 = time.perf_counter()
    try:
        stars = exact_star(aff, lo, hi)
        best, arg = np.inf, None
        for j in range(n_out):
            if j == label:
                continue
            w = np.zeros(n_out)
            w[label], w[j] = 1.0, -1.0
            v, a = star_min(stars, w)
            if v < best:
                best, arg = v, a
        r.update(relu_star=float(best), relu_star_stars=len(stars),
                 relu_star_capped=False)
        wit = None if arg is None else np.clip(arg[:len(x0)], lo, hi)
        r["relu_star_witness_misclassifies_kan"] = (
            None if best > 0 or wit is None else
            bool(int(net.predict(wit[None, :])[0]) != label))
    except RuntimeError as exc:
        r.update(relu_star=None, relu_star_stars=None,
                 relu_star_capped=True, relu_star_error=str(exc))
    r.update(relu_star_secs=time.perf_counter() - t0,
             relu_star_lps=int(LPCount.n))

    def rmilp():
        m = relu_milp_model(aff, lo, hi)
        fun, dual, wit, st = np.inf, np.inf, None, 0
        for j in range(n_out):
            if j == label:
                continue
            w = np.zeros(n_out)
            w[label], w[j] = 1.0, -1.0
            f, db, x, s_ = relu_milp_min(m, w)
            st = max(st, s_)
            dual = min(dual, db)
            if f < fun:
                fun, wit = f, x
        return fun, dual, wit, m["n_bin"], st
    (fun, dual, wit, nb, st), s = _t(rmilp)
    r.update(relu_milp=fun, relu_milp_dual=dual, relu_milp_nbin=nb,
             relu_milp_status=st, relu_milp_secs=s)
    r["relu_milp_witness_misclassifies_kan"] = (
        None if dual > 0 else bool(int(net.predict(
            np.clip(wit, lo, hi)[None, :])[0]) != label))
    # verdicts: an exact method is complete (margin <= 0 -> FALSIFIED)
    r["kan_verdict"] = ("UNKNOWN" if r["kan_star_status"] == "UNKNOWN" else
                        "ROBUST" if r["kan_star"] > 0 else "FALSIFIED")
    r["relu_star_verdict"] = (None if r["relu_star"] is None else
                              "ROBUST" if r["relu_star"] > 0 else "FALSIFIED")
    r["relu_milp_verdict"] = "ROBUST" if r["relu_milp_dual"] > 0 else (
        "FALSIFIED" if r["relu_milp"] <= 0 else "UNDECIDED-GAP")
    return r


def _box_row(name, net, aff, geo, b, mu, sd):
    """P3 of CS1: max |u_net| <= 14 on the box (physical units)."""
    lo, hi = b["lo"], b["hi"]
    thr = float(b["threshold"])
    r = dict(kind="box", instance=name, qid=b["qid"], threshold=thr)
    U = E13.sample_box(net, lo, hi, 20000, 7)
    y = mu + sd * net.forward(U)[:, 0]
    r.update(samp_lo=float(y.min()), samp_hi=float(y.max()))

    def phys(a, c):
        return mu + sd * float(a), mu + sd * float(c)

    def kstar():
        stars, st = reach(net, box_star(lo, hi), mode="exact",
                          max_stars=200000, tighten=True)
        cl, ch = hull(stars, 1)
        return phys(cl[0], ch[0]), int(st.stars_out)
    ((a, c), ns), s = _t(kstar)
    r.update(kan_star=[a, c], kan_star_stars=ns, kan_star_secs=s)

    def kmilp():
        x0 = (lo + hi) / 2.0
        prob = E6.build_milp(net, geo, x0, (hi - lo) / 2.0 + 1e-12)
        con = LinearConstraint(prob["A"], prob["clb"], prob["cub"])
        bnd = Bounds(prob["v_lb"], prob["v_ub"])
        cc = np.zeros(prob["nvar"])
        cc[prob["x_out"][0]] = 1.0
        v = []
        for sense in (1.0, -1.0):
            res = milp(sense * cc, constraints=con,
                       integrality=prob["integ"], bounds=bnd)
            db = milp_dual_bound(res, "E16.kmilp-box")
            v.append((sense * float(res.fun),
                      sense * (-np.inf if db is None else db)))
        return v, int(prob["n_bin"])
    (v, nb), s = _t(kmilp)
    r.update(kan_milp=list(phys(v[0][0], v[1][0])),
             kan_milp_dual=list(phys(v[0][1], v[1][1])), kan_milp_nbin=nb,
             kan_milp_secs=s)
    (zz, s) = _t(E13.ibp_boxes, net, lo, hi)
    r.update(kan_ibp=list(phys(zz[0][0], zz[1][0])), kan_ibp_secs=s)
    (zz, s) = _t(CM.output_box, net, lo, hi, "crown")
    r.update(kan_crown=list(phys(zz[0][0], zz[1][0])), kan_crown_secs=s)
    (zz, s) = _t(ibp, aff, lo, hi)
    r.update(relu_ibp=list(phys(zz[0][0], zz[1][0])), relu_ibp_secs=s)
    (pre, s) = _t(crown_pre, aff, lo, hi)
    r.update(relu_crown=list(phys(pre[-1][0][0], pre[-1][1][0])),
             relu_crown_secs=s)
    LPCount.n = 0
    t0 = time.perf_counter()
    try:
        stars = exact_star(aff, lo, hi)
        a = star_min(stars, np.array([1.0]))[0]
        c = -star_min(stars, np.array([-1.0]))[0]
        r.update(relu_star=list(phys(a, c)), relu_star_stars=len(stars),
                 relu_star_capped=False)
    except RuntimeError as exc:
        r.update(relu_star=None, relu_star_capped=True,
                 relu_star_error=str(exc))
    r.update(relu_star_secs=time.perf_counter() - t0,
             relu_star_lps=int(LPCount.n))

    def rmilp():
        m = relu_milp_model(aff, lo, hi)
        f1, d1, _, s1 = relu_milp_min(m, [1.0])
        f2, d2, _, s2 = relu_milp_min(m, [-1.0])
        return (f1, -f2), (d1, -d2), m["n_bin"], max(s1, s2)
    (f, dd, nb, st), s = _t(rmilp)
    r.update(relu_milp=list(phys(*f)), relu_milp_dual=list(phys(*dd)),
             relu_milp_nbin=nb, relu_milp_status=st, relu_milp_secs=s)

    def verdict(iv):
        return None if iv is None else (
            "PROVED" if max(abs(iv[0]), abs(iv[1])) <= thr else "NOT PROVED")
    for k in ("kan_star", "kan_milp_dual", "kan_ibp", "kan_crown",
              "relu_ibp", "relu_crown", "relu_star", "relu_milp_dual"):
        r[f"{k}_verdict"] = verdict(r.get(k))
    r["kan_verdict"] = r["kan_star_verdict"]
    r["relu_star_verdict"] = r["relu_star_verdict"]
    r["relu_milp_verdict"] = r["relu_milp_dual_verdict"]
    return r


# ========================================================= aggregation

def _med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def aggregate(rows):
    out = []
    for name in NETS:
        rs = [r for r in rows if r.get("instance") == name
              and r["kind"] in ("query", "box")]
        if not rs:
            continue
        a = dict(kind="agg", instance=name, n=len(rs))
        for k in ("kan_star", "kan_milp", "kan_ibp", "kan_crown", "relu_ibp",
                  "relu_crown", "relu_star", "relu_milp"):
            a[f"median_secs_{k}"] = _med([r.get(f"{k}_secs") for r in rs])
        a["ratio_star_secs"] = (a["median_secs_relu_star"]
                                / a["median_secs_kan_star"])
        a["ratio_milp_secs"] = (a["median_secs_relu_milp"]
                                / a["median_secs_kan_milp"])
        a["median_ratio_star_secs_per_query"] = _med(
            [r["relu_star_secs"] / r["kan_star_secs"] for r in rs])
        a["median_ratio_milp_secs_per_query"] = _med(
            [r["relu_milp_secs"] / r["kan_milp_secs"] for r in rs])
        a["median_relu_star_stars"] = _med([r.get("relu_star_stars")
                                            for r in rs])
        a["median_kan_star_stars"] = _med([r.get("kan_star_stars")
                                           for r in rs])
        a["median_relu_star_lps"] = _med([r.get("relu_star_lps") for r in rs])
        a["median_relu_milp_nbin"] = _med([r.get("relu_milp_nbin")
                                           for r in rs])
        a["median_kan_milp_nbin"] = _med([r.get("kan_milp_nbin") for r in rs])
        a["n_relu_star_capped"] = int(sum(bool(r.get("relu_star_capped"))
                                          for r in rs))
        if rs[0]["kind"] == "query":
            ex = [r for r in rs if r["kan_verdict"] == "ROBUST"]
            for k in ("kan_ibp", "kan_ibp_elide", "kan_crown", "relu_ibp",
                      "relu_crown"):
                a[f"n_proved_{k}"] = int(sum(r[k] > 0 for r in rs))
                a[f"median_{k}_margin"] = _med([r[k] for r in rs])
            a["n_proved_exact"] = len(ex)
            a["median_exact_margin"] = _med([r["kan_star"] for r in rs])
        else:
            for k in ("kan_ibp", "kan_crown", "relu_ibp", "relu_crown",
                      "kan_star", "relu_star"):
                a[f"n_proved_{k}"] = int(sum(r.get(f"{k}_verdict") == "PROVED"
                                             for r in rs))
                a[f"mean_width_ratio_{k}"] = float(np.mean(
                    [(r[k][1] - r[k][0]) / max(r["samp_hi"] - r["samp_lo"],
                                               1e-12) for r in rs
                     if r.get(k) is not None]))
        out.append(a)
    return out


def gates(rows):
    nets = [r for r in rows if r["kind"] == "net"]
    q = [r for r in rows if r["kind"] in ("query", "box")]
    ck = []
    worst = max(r["equiv_max_abs"] for r in nets)
    ck.append(dict(kind="check", name="E16-a equivalence <= 1e-9 on 10^4 "
                   "points (on and off the grid)", passed=bool(worst <= EQ_TOL),
                   worst=worst, per_net={r["instance"]: r["equiv_max_abs"]
                                         for r in nets}))
    bad_s = [r["qid"] + " " + r["instance"] for r in q
             if r.get("relu_star_verdict") != r["kan_verdict"]]
    bad_m = [r["qid"] + " " + r["instance"] for r in q
             if r.get("relu_milp_verdict") != r["kan_verdict"]]
    ck.append(dict(kind="check", name="E16-b exact ReLU star and ReLU MILP "
                   "verdicts = KAN exact on 100% of queries",
                   passed=not bad_s and not bad_m, n=len(q),
                   n_star_mismatch=len(bad_s), n_milp_mismatch=len(bad_m),
                   failures=(bad_s + bad_m)[:20]))
    dl, dm, dmd = 0.0, 0.0, 0.0
    for r in q:
        if r.get("relu_star") is None:
            continue
        if r["kind"] == "query":
            dl = max(dl, abs(r["relu_star"] - r["kan_star"]))
            dm = max(dm, abs(r["relu_milp"] - r["kan_star"]))
            dmd = max(dmd, abs(r["relu_milp_dual"] - r["kan_star"]))
        else:
            dl = max(dl, *(abs(a - b) for a, b in zip(r["relu_star"],
                                                      r["kan_star"])))
            dm = max(dm, *(abs(a - b) for a, b in zip(r["relu_milp"],
                                                      r["kan_star"])))
            dmd = max(dmd, *(abs(a - b) for a, b in zip(r["relu_milp_dual"],
                                                        r["kan_star"])))
    ck.append(dict(kind="check", name="E16-c LP margins within 1e-6, MILP "
                   "within 1e-4 (of the KAN exact star)",
                   passed=bool(dl <= LP_TOL and dm <= MILP_TOL),
                   max_lp_diff=dl, max_milp_diff=dm,
                   max_milp_dual_diff=dmd))
    bad = []
    for r in q:
        if r["kind"] == "query":
            for k in ("relu_ibp", "relu_crown"):
                if r[k] > r["attack_margin"] + ATT_TOL:
                    bad.append(f"{r['instance']} {r['qid']} {k}")
        else:
            for k in ("relu_ibp", "relu_crown"):
                if r[k][0] > r["samp_lo"] + ATT_TOL or \
                        r[k][1] < r["samp_hi"] - ATT_TOL:
                    bad.append(f"{r['instance']} {r['qid']} {k}")
    ck.append(dict(kind="check", name="E16-d IBP and CROWN on the converted "
                   "net are sound against the attack / samples",
                   passed=not bad, n_violations=len(bad), failures=bad[:20]))
    return ck


# ======================================================= MILP diagnostics

def milp_diagnostics(rows):
    """Every ReLU-MILP value more than MILP_TOL from the KAN exact star is
    re-solved on the same model with HiGHS presolve switched off (a
    diagnostic, not a replacement: the gated value stays the default solve),
    and the ReLU-MILP enclosures of the box queries are checked against the
    sampled outputs -- an extra, unregistered check reported with the gates."""
    out = []
    by = {}
    for r in rows:
        if r["kind"] in ("query", "box"):
            by.setdefault(r["instance"], []).append(r)
    for name, rs in by.items():
        net, spec, arrays = BV.load(name)
        aff = convert(net)
        for r in rs:
            if r["kind"] == "query":
                d = abs(r["relu_milp"] - r["kan_star"])
            else:
                d = max(abs(a - c) for a, c in zip(r["relu_milp"],
                                                     r["kan_star"]))
            if d <= MILP_TOL:
                continue
            if r["kind"] == "query":
                q = [x for x in BV.robust_queries(spec, arrays)
                     if x["qid"] == r["qid"]][0]
                lo, hi, lab = q["lo"], q["hi"], q["label"]
                m = relu_milp_model(aff, lo, hi)
                vals = {}
                for opt in ({}, {"presolve": False}):
                    best = np.inf
                    for j in range(net.widths[-1]):
                        if j == lab:
                            continue
                        c = np.zeros(m["nv"])
                        c[m["out"][lab]], c[m["out"][j]] = 1.0, -1.0
                        res = milp(c, constraints=m["con"],
                                   integrality=m["integ"], bounds=m["bnd"],
                                   options=opt)
                        best = min(best, float(res.fun))
                    vals["presolve_off" if opt else "default"] = best
            else:
                b = [x for x in BV.box_queries(spec) if x["qid"] == r["qid"]][0]
                mu = float(spec["normalisation"]["output"]["mu"][0])
                sd = float(spec["normalisation"]["output"]["sd"][0])
                m = relu_milp_model(aff, b["lo"], b["hi"])
                vals = {}
                for opt in ({}, {"presolve": False}):
                    ends = []
                    for sense in (1.0, -1.0):
                        c = np.zeros(m["nv"])
                        c[m["out"][0]] = sense
                        res = milp(c, constraints=m["con"],
                                   integrality=m["integ"], bounds=m["bnd"],
                                   options=opt)
                        ends.append(mu + sd * sense * float(res.fun))
                    vals["presolve_off" if opt else "default"] = ends
            out.append(dict(kind="milp_diag", instance=name, qid=r["qid"],
                            kan_star=r["kan_star"], relu_milp=r["relu_milp"],
                            abs_diff=d, relu_milp_status=r["relu_milp_status"],
                            resolve_default=vals["default"],
                            resolve_presolve_off=vals["presolve_off"],
                            max_ibp_bound=float(max(abs(v) for v in (
                                r["relu_ibp"] if isinstance(r["relu_ibp"],
                                                            list)
                                else [r["relu_ibp"]])))))
    bad = []
    n = 0
    for r in rows:
        if r["kind"] != "box":
            continue
        n += 1
        lo_, hi_ = r["relu_milp"]
        if lo_ > r["samp_lo"] + ATT_TOL or hi_ < r["samp_hi"] - ATT_TOL:
            bad.append(f"{r['instance']} {r['qid']}: ReLU MILP "
                       f"[{lo_:.6g}, {hi_:.6g}] vs sampled "
                       f"[{r['samp_lo']:.6g}, {r['samp_hi']:.6g}]")
    ck = dict(kind="check", name="E16-e (extra, not registered) big-M ReLU "
              "MILP enclosures contain the sampled outputs", passed=not bad,
              n=n, n_violations=len(bad), failures=bad)
    return out, ck


def diagnose_existing():
    blob = C.read_rows(ID)
    rows = [r for r in blob["rows"] if r["kind"] not in ("milp_diag",)
            and not (r["kind"] == "check" and r["name"].startswith("E16-e"))]
    diag, ck = milp_diagnostics(rows)
    meta = dict(blob["meta"])
    meta["gates"] = dict(meta["gates"], **{ck["name"]: ck["passed"]})
    meta["diagnosed"] = True
    C.write_rows(ID, rows + diag + [ck], meta)
    render(C.read_rows(ID))
    print(f"[e16] {len(diag)} MILP diagnostics; {ck['name']}: "
          f"{'PASS' if ck['passed'] else 'FAIL'}")
    return 0


# =============================================================== render

def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    L = ["# E16 -- the degree-1 convert-to-ReLU baseline\n",
         f"Written {meta['written']}; `{meta['command']}`; wall "
         f"{meta['wall_secs']:.1f} s with {meta['workers']} workers (one "
         "network per worker; every method of a query runs in the same "
         "process).\n", "## Gates (verbatim)\n"]
    for c in [r for r in rows if r["kind"] == "check"]:
        ex = {k: v for k, v in c.items() if k not in ("kind", "name",
                                                       "passed", "failures")}
        L.append(f"- **{c['name']}**: {'PASS' if c['passed'] else 'FAIL'} -- "
                 f"{ex}")
        for f in c.get("failures", [])[:10]:
            L.append(f"    - {f}")
    dg = [r for r in rows if r["kind"] == "milp_diag"]
    if dg:
        L.append("\n## ReLU-MILP values more than 1e-4 from the exact star, "
                 "re-solved (diagnostic)\n")
        L.append(C.md_table(dg, [
            ("instance", "instance", None), ("query", "qid", None),
            ("KAN exact", "kan_star", None), ("ReLU MILP", "relu_milp", None),
            ("|diff|", "abs_diff", ".3g"),
            ("re-solve default", "resolve_default", None),
            ("re-solve presolve off", "resolve_presolve_off", None),
            ("max abs IBP bound", "max_ibp_bound", ".4g")]))
    L.append("\n## Sizes\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "net"], [
        ("instance", "instance", None), ("KAN params", "kan_params", "d"),
        ("G", "grid_G", None), ("ReLU widths", "relu_widths", None),
        ("ReLUs (shared)", "relus_shared", "d"),
        ("per KAN layer", "relus_shared_per_kan_layer", None),
        ("params dense", "params_shared_dense", "d"),
        ("params nnz", "params_shared_nnz", "d"),
        ("ReLUs (unshared)", "relus_unshared", "d"),
        ("params (unshared)", "params_unshared", "d"),
        ("equiv max |diff|", "equiv_max_abs", ".1e")]))
    L.append("\n## Per network (median seconds per query; same process)\n")
    ag = [r for r in rows if r["kind"] == "agg"]
    L.append(C.md_table(ag, [
        ("instance", "instance", None), ("n", "n", "d"),
        ("KAN star s", "median_secs_kan_star", ".3g"),
        ("ReLU star s", "median_secs_relu_star", ".3g"),
        ("star ratio", "ratio_star_secs", ".2f"),
        ("KAN MILP s", "median_secs_kan_milp", ".3g"),
        ("ReLU MILP s", "median_secs_relu_milp", ".3g"),
        ("MILP ratio", "ratio_milp_secs", ".2f"),
        ("KAN stars", "median_kan_star_stars", ".0f"),
        ("ReLU stars", "median_relu_star_stars", ".0f"),
        ("ReLU LPs", "median_relu_star_lps", ".0f"),
        ("KAN bin", "median_kan_milp_nbin", ".0f"),
        ("ReLU bin", "median_relu_milp_nbin", ".0f")]))
    L.append("\n## Bound quality (robustness: proved of n; median margin)\n")
    L.append(C.md_table([a for a in ag if "n_proved_exact" in a], [
        ("instance", "instance", None), ("exact", "n_proved_exact", "d"),
        ("KAN IBP", "n_proved_kan_ibp", "d"),
        ("KAN IBP-elide", "n_proved_kan_ibp_elide", "d"),
        ("KAN CROWN", "n_proved_kan_crown", "d"),
        ("ReLU IBP", "n_proved_relu_ibp", "d"),
        ("ReLU CROWN", "n_proved_relu_crown", "d"),
        ("exact margin", "median_exact_margin", ".3g"),
        ("KAN IBP", "median_kan_ibp_margin", ".3g"),
        ("ReLU IBP", "median_relu_ibp_margin", ".3g"),
        ("KAN CROWN", "median_kan_crown_margin", ".3g"),
        ("ReLU CROWN", "median_relu_crown_margin", ".3g")]))
    bx = [a for a in ag if "n_proved_exact" not in a]
    if bx:
        L.append("\n## CS1 controller P3 (|u| <= 14): proved of n; mean "
                 "width ratio\n")
        L.append(C.md_table(bx, [
            ("instance", "instance", None), ("n", "n", "d"),
            ("KAN star", "n_proved_kan_star", "d"),
            ("KAN IBP", "n_proved_kan_ibp", "d"),
            ("KAN CROWN", "n_proved_kan_crown", "d"),
            ("ReLU IBP", "n_proved_relu_ibp", "d"),
            ("ReLU CROWN", "n_proved_relu_crown", "d"),
            ("wr KAN IBP", "mean_width_ratio_kan_ibp", ".3f"),
            ("wr ReLU IBP", "mean_width_ratio_relu_ibp", ".3f"),
            ("wr KAN CROWN", "mean_width_ratio_kan_crown", ".3f"),
            ("wr ReLU CROWN", "mean_width_ratio_relu_crown", ".3f")]))
    C.write_md(ID, "\n".join(L) + "\n")


def main(quick=False, render_only=False):
    if render_only:
        render(C.read_rows(ID))
        return 0
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for rs in ex.map(run_net, [(n, quick) for n in NETS]):
            rows.extend(rs)
            print(f"[e16] {rs[0]['instance']}: {len(rs) - 1} queries "
                  f"({time.perf_counter() - t0:.1f} s)", flush=True)
    ag = aggregate(rows)
    ck = gates(rows)
    diag, ck_e = milp_diagnostics(rows)
    ck.append(ck_e)
    rows += diag
    meta = dict(id=ID, command="python experiments/e16_relu.py"
                + (" --quick" if quick else ""),
                wall_secs=time.perf_counter() - t0, workers=WORKERS,
                n_q=N_Q, nets=NETS, equiv=dict(n=EQ_N, seed=EQ_SEED,
                                               tol=EQ_TOL),
                gates={c["name"]: c["passed"] for c in ck},
                query_selection="np.linspace(0, N-1, 40).round() over the "
                                "released query (box) order")
    C.write_rows(ID, rows + ag + ck, meta)
    render(C.read_rows(ID))
    print("[e16] gates: " + ", ".join(f"{c['name'].split(' ')[0]}="
                                      f"{'PASS' if c['passed'] else 'FAIL'}"
                                      for c in ck), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--diagnose", action="store_true",
                    help="add the MILP diagnostics to the existing JSON")
    a = ap.parse_args()
    if a.diagnose:
        sys.exit(diagnose_existing())
    sys.exit(main(quick=a.quick, render_only=a.render_only))
