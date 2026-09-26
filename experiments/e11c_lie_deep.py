"""E11c -- deep refinement of the Lie-derivative discharge, cubic CS1 barrier.

Follow-up to ``experiments/e11_lie.py`` (id ``e11_lie``; theory Section 5b,
Lemma 10 + Proposition 2; paper ``prop:lie``).  E11 certified
``sup L_f B <= 0`` on 27 of the 34 band boxes of the **cubic/hybrid** CS1
barrier and left 22 terminal leaves FAILED at its refinement depth 2 -- every
one of them relaxation slack (the largest sampled ``L`` anywhere on the cubic
band is negative).  This script asks whether the condition can be discharged
*completely* for that barrier.  It changes nothing about what is certified and
only two things about how:

1. **Depth.**  Failing band leaves keep being split 2x2, breadth first, up to
   ``MAX_DEPTH = 6`` (and inside a node and a wall-clock budget), until every
   leaf is PROVED or OFF_BAND.
2. **An optional second enclosure (variant ``int``).**  Next to E11's natural
   interval enclosure of ``L`` (variant ``nat``), every band node also gets the
   *mean-value form* (Moore's centred form)

       L(X)  subset  L(c) + sum_r [dL/du_r](X) * [-h_r, h_r],

   sound by the mean value theorem because the cubic barrier is ``C^2`` and the
   cubic controller ``C^1`` (both are degree-3 B-splines on simple knots plus
   ``silu``).  ``[dL/du_r](X)`` needs the barrier's Hessian (second-derivative
   edges: Lemma 10 applied twice, degree-1 splines plus ``w silu''``) and the
   controller's gradient (Lemma 10 on the controller net).  Variant ``int``
   certifies with the intersection of the two enclosures, which is sound
   because each one is.

E11's code is **imported, not copied**: the grid sweep, the band test,
``certify_node`` (every E11 per-node gate included) and the natural enclosure
are E11's own functions, so variant ``nat`` *is* E11 run deeper.  Gate: this
script's depth-<=2 tree reproduces E11's cubic tree box for box and bound for
bound.  ``e11_lie.py`` and ``results/e11_lie.*`` are not touched.

Networks: ``C.train_best(C.load_case(case), "cubic", seeds=(0,1,2))`` exactly as
E11 trains them, checked against E11's recorded training scores and against the
SHA-256 recorded for the released benchmark instances
(``benchmarks/index.json``; the released ``.npz`` is also re-hashed).  The
determinism pass re-certifies every node from those released ``.npz`` files.

Resources: single process, BLAS pinned to one thread (another timing-sensitive
experiment shares the machine).  ``--render-only`` re-renders the markdown from
``results/e11c_lie_deep.json`` and measures nothing.
"""

import os

# One BLAS thread: this run must not disturb the timing-sensitive experiment
# sharing the machine.  Set before numpy is imported (by anything).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                  # noqa: E402
import hashlib                                                   # noqa: E402
import json                                                      # noqa: E402
import sys                                                       # noqa: E402
import time                                                      # noqa: E402
from pathlib import Path                                         # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common, e11

import numpy as np                                               # noqa: E402

import common as C                                               # noqa: E402
import e11_lie as E                                              # noqa: E402
import mnist as M        # noqa: E402  (read-only: weights_sha256, as in export.py)
from kanverify import (KAN, ReachStats, box_star, certified_range,  # noqa: E402
                     eval_piecewise_poly, hull, reach_layer, to_piecewise_poly)
# Same deliberate private imports as E11, for the same reason: the second-
# derivative enclosures must split on exactly the pieces kanverify.reach splits on
# and use exactly the Lipschitz rule kanverify.relax uses.
from kanverify.reach import _regions                               # noqa: E402
from kanverify.relax import poly_lipschitz                         # noqa: E402

ID = "e11c_lie_deep"
ARM, MODE = "cubic", "hybrid"
XL = E.XL
N0 = E.N0                         # 16: the same grid as E11
MAX_DEPTH = 6                     # E11: 2
NODE_BUDGET = 12_000              # nodes certified in the main pass
TIME_BUDGET_S = 20 * 60           # wall clock for the main refinement pass
DET_MAX = 4_000                   # determinism pass re-certifies up to this many
VARIANTS = ("nat", "int")
TERMINAL = ("PROVED", "OFF_BAND", "FAILED", "UNRESOLVED")

# sup |silu'''| <= 1.  Derivation (s = sigma(x), g = s(1-s) = 1/(4 cosh^2(x/2))):
#   silu''' = 3 g (1-2s) + x g (1 - 6s + 6s^2),
# with 0 < g <= 1/4, |1-2s| <= 1, and 1 - 6s + 6s^2 in [-1/2, 1] on s in [0,1];
# and |x| g = |x| / (4 cosh^2(x/2)) <= |x| / (4 + x^2) <= 1/4, using
# cosh^2(y) >= 1 + y^2 and 4 + x^2 >= 4|x|.  Hence |silu'''| <= 3/4 + 1/4 = 1.
# The script verifies it numerically (and the closed form against a finite
# difference of silu'') before any enclosure uses it.
SILU_D3 = 1.0

E11_JSON = C.RESULTS / "e11_lie.json"
BENCH = C.ROOT / "benchmarks"
PT_TOL = E.PT_TOL
LS_LINES, LS_SCAN = 200, 2001     # zero-level point search: lines x scan points
REPRO_TOL = 1e-12


# ------------------------------------------------------------ silu''' bound

def d3silu(x):
    x = np.asarray(x, float)
    s = 1.0 / (1.0 + np.exp(-x))
    g = s * (1.0 - s)
    return 3.0 * g * (1.0 - 2.0 * s) + x * g * (1.0 - 6.0 * s + 6.0 * s * s)


def silu3_check():
    xs = np.linspace(-40.0, 40.0, 2_000_001)
    d3 = d3silu(xs)
    fd = (E.d2silu(xs + 1e-5) - E.d2silu(xs - 1e-5)) / 2e-5
    return dict(kind="silu3", d3_max=float(np.abs(d3).max()),
                d3_argmax=float(xs[int(np.argmax(np.abs(d3)))]),
                d3_fd_err=float(np.abs(d3 - fd).max()), const_used=SILU_D3,
                bound_ok=bool(np.abs(d3).max() <= SILU_D3),
                closed_form_ok=bool(np.abs(d3 - fd).max() <= 1e-8))


# ------------------------------------------ Lemma 10 twice: second derivative

class D2Layer:
    """Second-derivative edges ``phi''_{q,p} = (spline)'' + w silu''``.

    The spline part is Lemma 10's recurrence applied twice on the *same* knot
    vector (``E.deriv_coef`` at degree ``k``, then at ``k-1``), so for the cubic
    arm it is a continuous piecewise-*linear* function, held in the same
    per-cell power basis as everything else.
    """

    def __init__(self, layer):
        if layer.degree < 2:
            raise ValueError("second derivative needs degree >= 2")
        self.layer = layer
        self.knots = layer.knots
        d1 = E.deriv_coef(layer.coef, self.knots, layer.degree)
        self.coef2 = E.deriv_coef(d1, self.knots, layer.degree - 1)
        self.d_degree = layer.degree - 2
        self.poly = to_piecewise_poly(self.coef2, self.knots, self.d_degree)
        self.w = layer.w_base if layer.use_base else None

    def eval(self, p, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = eval_piecewise_poly(self.poly[:, p], self.knots, x)
        if self.w is not None:
            out = out + self.w[:, p][:, None] * E.d2silu(x)[None, :]
        return out

    def rng(self, p, l, u):
        """Certified range over ``[l, u]``, region by region (as E11's
        ``DerivLayer.rng``): ``|phi'''|`` is bounded by the cell polynomial's
        Lipschitz constant plus ``|w| sup|silu'''|``."""
        n_out = self.layer.n_out
        l, u = float(min(l, u)), float(max(l, u))
        lo = np.full(n_out, np.inf)
        hi = np.full(n_out, -np.inf)
        for rlo, rhi, cell in _regions(self.knots, l, u):
            lip = np.zeros(n_out)
            if cell is not None:
                lip = lip + poly_lipschitz(self.poly[:, p, cell, :], rlo, rhi,
                                           float(self.knots[cell]))
            if self.w is not None:
                lip = lip + np.abs(self.w[:, p]) * SILU_D3
            a, b = certified_range(lambda x: self.eval(p, x), lip, rlo, rhi)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        return lo, hi


def validate_d2(layer, dl, d2, tag):
    """Gate A2: second-derivative edges vs central FD of E11's (gate-A
    validated) first-derivative edges, on a dense grid off the knots."""
    kn = layer.knots
    span = float(kn[-1] - kn[0])
    xs = np.linspace(kn[0] - 0.15 * span, kn[-1] + 0.15 * span, E.N_DERIV_PTS)
    keep = np.min(np.abs(xs[:, None] - kn[None, :]), axis=1) > E.KNOT_MARGIN
    xs = xs[keep]
    err, scale = 0.0, 1.0
    for p in range(layer.n_in):
        ana = d2.eval(p, xs)
        fd = (dl.eval(p, xs + E.FD_H) - dl.eval(p, xs - E.FD_H)) / (2.0 * E.FD_H)
        err = max(err, float(np.abs(ana - fd).max()))
        scale = max(scale, float(np.abs(ana).max()))
    # continuity of the degree-1 second derivative across every knot (C^2 claim)
    jump = 0.0
    for p in range(layer.n_in):
        a = d2.eval(p, kn - 1e-12)
        b = d2.eval(p, kn + 1e-12)
        jump = max(jump, float(np.abs(a - b).max()))
    return dict(kind="deriv2", tag=tag, degree=int(layer.degree),
                d_degree=int(d2.d_degree), use_base=bool(layer.use_base),
                n_pts=int(xs.size), n_edges=int(layer.n_in * layer.n_out),
                max_abs_err=err, scale=scale, rel_err=err / scale,
                knot_jump=jump, gate=E.DERIV_GATE,
                gate_pass=bool(err / scale <= E.DERIV_GATE and jump <= 1e-9))


# ------------------------------------------------------- interval helpers

def _isq(lo, hi):
    """Interval square (tight: never negative)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    a, b = lo * lo, hi * hi
    return (np.where((lo <= 0.0) & (hi >= 0.0), 0.0, np.minimum(a, b)),
            np.maximum(a, b))


def _iadd(*ts):
    return (float(sum(t[0] for t in ts)), float(sum(t[1] for t in ts)))


def _cos_range(xl, xh):
    """``cos`` on ``[xl, xh]`` inside ``[-pi/2, pi/2]``: even, decreasing in |x|."""
    a, b = abs(xl), abs(xh)
    lo = float(np.cos(max(a, b)))
    hi = 1.0 if xl <= 0.0 <= xh else float(np.cos(min(a, b)))
    return lo, hi


# ------------------------------------------------- point (attainable) values

def point_grad(net, dl1, dl2, U):
    """Analytic ``grad_u`` of a ``[2, H, 1]`` net at points, via Lemma 10."""
    U = np.atleast_2d(U)
    Z = net.layers[0].forward(U)
    H = Z.shape[1]
    phi = np.stack([dl2.eval(q, Z[:, q])[0] for q in range(H)], axis=1)
    return np.stack([np.sum(phi * dl1.eval(p, U[:, p]).T, axis=1)
                     for p in range(2)], axis=1)


def point_lie(bnet, cnet, dls, scale, U):
    """Analytic ``L(u) = (sd_b/XL) [G_1 XL u_2 + G_2 F_2]`` at points."""
    mu_b, sd_b, mu_c, sd_c = scale
    U = np.atleast_2d(U)
    G = point_grad(bnet, dls[0], dls[1], U)
    F2 = 9.8 * np.sin(XL * U[:, 0]) + mu_c + sd_c * cnet.forward(U)[:, 0]
    return (sd_b / XL) * (G[:, 0] * XL * U[:, 1] + G[:, 1] * F2)


def fd_jac(fn, U, h):
    """Central-difference Jacobian of a vector-valued point map: (N, m, 2)."""
    cols = []
    for r in range(2):
        e = np.zeros(2)
        e[r] = h
        cols.append((fn(U + e) - fn(U - e)) / (2.0 * h))
    return np.stack(cols, axis=-1)


# ------------------------------------------------------ mean-value form

def mvf_node(nets, dls, d2ls, cdls, scale, row, u_lo, u_hi, key):
    """Mean-value-form enclosure of ``L`` on one band box, plus its gates.

    ``dL/du_r = (sd_b/XL) [ H_1r XL u_2 + delta_r2 XL G_1 + H_2r F_2
                           + G_2 dF_2/du_r ]``,
    ``dF_2/du_1 = 9.8 XL cos(XL u_1) + sd_c Gc_1``, ``dF_2/du_2 = sd_c Gc_2``,
    ``H_pr = sum_q phi''_q psi'_qp psi'_qr + delta_pr sum_q phi'_q psi''_qp``.
    ``[G]`` and ``[F_2]`` are E11's own (the natural enclosure's) intervals.
    """
    bnet, cnet = nets
    dl1, dl2 = dls
    d21, d22 = d2ls
    dc1, dc2 = cdls
    mu_b, sd_b, mu_c, sd_c = scale
    u_lo = np.asarray(u_lo, float)
    u_hi = np.asarray(u_hi, float)
    t0 = time.perf_counter()

    z_lo, z_hi = np.asarray(row["z_lo"]), np.asarray(row["z_hi"])
    Hn = len(z_lo)
    r1 = [dl2.rng(q, z_lo[q], z_hi[q]) for q in range(Hn)]
    r2 = [d22.rng(q, z_lo[q], z_hi[q]) for q in range(Hn)]
    p1 = np.array([[v[i][0] for v in r1] for i in (0, 1)])  # phi'_q  : (2, H)
    p2 = np.array([[v[i][0] for v in r2] for i in (0, 1)])  # phi''_q : (2, H)
    s1 = [dl1.rng(p, u_lo[p], u_hi[p]) for p in range(2)]  # psi'_{q,p}  (H,)
    s2 = [d21.rng(p, u_lo[p], u_hi[p]) for p in range(2)]  # psi''_{q,p} (H,)

    H_lo = np.zeros((2, 2))
    H_hi = np.zeros((2, 2))
    for p in range(2):
        for r in range(2):
            a = (_isq(*s1[p]) if p == r
                 else E._imul(s1[p][0], s1[p][1], s1[r][0], s1[r][1]))
            lo, hi = E._imul(p2[0], p2[1], a[0], a[1])
            H_lo[p, r], H_hi[p, r] = lo.sum(), hi.sum()
            if p == r:
                lo, hi = E._imul(p1[0], p1[1], s2[p][0], s2[p][1])
                H_lo[p, r] += lo.sum()
                H_hi[p, r] += hi.sum()

    # controller gradient: Lemma 10 on the controller, [zc] from its own star
    st = ReachStats()
    s1c = reach_layer([box_star(u_lo, u_hi)], cnet.layers[0], mode=MODE,
                      max_stars=E.MAX_STARS, stats=st)
    zc_lo, zc_hi = hull(s1c, cnet.widths[1])
    gc_lo, gc_hi, *_ = E.grad_enclosure(dc1, dc2, zc_lo, zc_hi, u_lo, u_hi)

    G = [(row["g_lo_net"][p], row["g_hi_net"][p]) for p in range(2)]
    F2 = (row["f2_lo"], row["f2_hi"])
    u2 = (float(u_lo[1]), float(u_hi[1]))
    cl, ch = _cos_range(u_lo[0] * XL, u_hi[0] * XL)
    dF2 = [(9.8 * XL * cl + sd_c * gc_lo[0], 9.8 * XL * ch + sd_c * gc_hi[0]),
           (sd_c * gc_lo[1], sd_c * gc_hi[1])]
    s = sd_b / XL
    dL_lo, dL_hi = np.zeros(2), np.zeros(2)
    for r in range(2):
        t1 = E._imul(H_lo[0, r], H_hi[0, r], XL * u2[0], XL * u2[1])
        t2 = (XL * G[0][0], XL * G[0][1]) if r == 1 else (0.0, 0.0)
        t3 = E._imul(H_lo[1, r], H_hi[1, r], F2[0], F2[1])
        t4 = E._imul(G[1][0], G[1][1], dF2[r][0], dF2[r][1])
        lo, hi = _iadd(t1, t2, t3, t4)
        dL_lo[r], dL_hi[r] = s * lo, s * hi

    c = 0.5 * (u_lo + u_hi)
    h = 0.5 * (u_hi - u_lo)
    Lc = float(point_lie(bnet, cnet, dls, scale, c[None, :])[0])
    rad = float(np.sum(np.maximum(np.abs(dL_lo), np.abs(dL_hi)) * h))
    L_lo_m, L_hi_m = Lc - rad, Lc + rad
    L_lo_i = max(row["L_lo"], L_lo_m)
    L_hi_i = min(row["L_hi"], L_hi_m)
    secs = float(time.perf_counter() - t0)

    # ---- gates on the same interior points E11's certify_node sampled
    U = E.sample_points(u_lo, u_hi, [E.PT_SEED, key])
    Ls, _, _ = E.sampled_lie(bnet, cnet, scale, U)          # E11's FD sampler
    La = point_lie(bnet, cnet, dls, scale, U)               # analytic
    sl = max(1.0, float(np.abs(Ls).max()))
    lie_analytic_ok = bool(np.abs(La - Ls).max() <= PT_TOL * sl)
    hh = min(1e-6, 0.5e-3 * float(np.min(u_hi - u_lo)))    # stencil stays inside
    Hfd = fd_jac(lambda V: point_grad(bnet, dl1, dl2, V), U, hh)    # (N, 2, 2)
    sh = max(1.0, float(np.abs(Hfd).max()))
    hess_ok = bool(np.all(Hfd >= H_lo[None] - PT_TOL * sh)
                   and np.all(Hfd <= H_hi[None] + PT_TOL * sh))
    gc_fd = fd_jac(lambda V: cnet.forward(V), U, hh)[:, 0, :]      # (N, 2)
    sg = max(1.0, float(np.abs(gc_fd).max()))
    cgrad_ok = bool(np.all(gc_fd >= gc_lo[None] - PT_TOL * sg)
                    and np.all(gc_fd <= gc_hi[None] + PT_TOL * sg))
    dLfd = fd_jac(lambda V: point_lie(bnet, cnet, dls, scale, V)[:, None],
                  U, hh)[:, 0, :]
    sd = max(1.0, float(np.abs(dLfd).max()))
    dL_ok = bool(np.all(dLfd >= dL_lo[None] - PT_TOL * sd)
                 and np.all(dLfd <= dL_hi[None] + PT_TOL * sd))
    mvf_ok = bool(np.all(Ls >= L_lo_m - PT_TOL * sl)
                  and np.all(Ls <= L_hi_m + PT_TOL * sl))
    int_ok = bool(np.all(Ls >= L_lo_i - PT_TOL * sl)
                  and np.all(Ls <= L_hi_i + PT_TOL * sl))
    center_ok = bool(row["L_lo"] - PT_TOL * sl <= Lc <= row["L_hi"] + PT_TOL * sl)
    return dict(L_c=Lc, L_rad_mvf=rad, L_lo_mvf=L_lo_m, L_hi_mvf=L_hi_m,
                L_lo_int=L_lo_i, L_hi_int=L_hi_i,
                dL_lo=dL_lo.tolist(), dL_hi=dL_hi.tolist(),
                H_lo=H_lo.ravel().tolist(), H_hi=H_hi.ravel().tolist(),
                gc_lo=[float(v) for v in gc_lo], gc_hi=[float(v) for v in gc_hi],
                samp_dL=[float(dLfd[:, 0].min()), float(dLfd[:, 0].max()),
                         float(dLfd[:, 1].min()), float(dLfd[:, 1].max())],
                lie_analytic_ok=lie_analytic_ok,
                lie_analytic_err=float(np.abs(La - Ls).max()),
                hess_contains=hess_ok, cgrad_contains=cgrad_ok,
                dL_contains=dL_ok, mvf_contains=mvf_ok, int_contains=int_ok,
                center_in_nat=center_ok, secs_mvf=secs)


# ------------------------------------------------------------ the networks

def load_nets():
    """Train exactly as E11 does, then check the provenance chain."""
    e11 = json.loads(E11_JSON.read_text())
    idx = {e["name"]: e for e in
           json.loads((BENCH / "index.json").read_text())["instances"]}
    nets, scales, rows = {}, {}, []
    for case in ("cs1-barrier", "cs1-ctrl"):
        rec = C.load_case(case)
        with C.timed() as t:
            net, info = C.train_best(rec, ARM, seeds=(0, 1, 2))
        sha = M.weights_sha256(net)
        name = f"{case}-{ARM}"
        cached = KAN.load(BENCH / "nets" / f"{name}.npz")
        sha_npz = M.weights_sha256(cached)
        ref = next(r for r in e11["rows"] if r["kind"] == "net"
                   and r["case"] == case and r["arm"] == ARM)
        same_e11 = bool(int(info["seed"]) == ref["seed"]
                        and float(info["train"]) == ref["train"]
                        and float(info["test"]) == ref["test"]
                        and [float(v) for v in info["all_test"]] == ref["all_test"])
        r = dict(kind="net", case=case, arm=ARM, seed=int(info["seed"]),
                 train=float(info["train"]), test=float(info["test"]),
                 all_test=[float(v) for v in info["all_test"]],
                 raw_test=float(info["test"]) * float(np.mean(rec["sd"])),
                 params=C.n_params(net), mu=float(rec["mu"][0]),
                 sd=float(rec["sd"][0]), weights_sha256=sha,
                 sha_benchmark_index=idx[name]["weights_sha256"],
                 sha_benchmark_npz=sha_npz,
                 sha_matches_index=bool(sha == idx[name]["weights_sha256"]),
                 sha_matches_npz=bool(sha == sha_npz),
                 matches_e11_record=same_e11,
                 mu_sd_match_e11=bool(float(rec["mu"][0]) == ref["mu"]
                                      and float(rec["sd"][0]) == ref["sd"]),
                 secs=float(t.secs))
        rows.append(r)
        print(f"[net] {case:12s} seed={r['seed']} test={r['test']:.5f} "
              f"sha {sha[:16]}... index {'==' if r['sha_matches_index'] else '!='}"
              f" npz {'==' if r['sha_matches_npz'] else '!='} "
              f"E11 record {'==' if same_e11 else '!='} ({t.secs:.0f}s)")
        nets[case] = net
        nets[case + "/npz"] = cached
        scales[case] = (float(rec["mu"][0]), float(rec["sd"][0]))
    scale = (scales["cs1-barrier"][0], scales["cs1-barrier"][1],
             scales["cs1-ctrl"][0], scales["cs1-ctrl"][1])
    return nets, scale, rows


def build_derivs(bnet, cnet):
    dls = (E.DerivLayer(bnet.layers[0]), E.DerivLayer(bnet.layers[1]))
    d2ls = (D2Layer(bnet.layers[0]), D2Layer(bnet.layers[1]))
    cdls = (E.DerivLayer(cnet.layers[0]), E.DerivLayer(cnet.layers[1]))
    return dls, d2ls, cdls


# ------------------------------------------------------------- the tree

def node_key(root, depth, i, j):
    """Traversal-independent integer id; seeds the node's sample points."""
    return ((root * 10 + depth) * 100 + i) * 100 + j


def children_ij(nd):
    out = []
    for (cl, ch), (a, b) in zip(E.children(nd["u_lo"], nd["u_hi"]),
                                ((0, 0), (0, 1), (1, 0), (1, 1))):
        out.append(dict(root=nd["root"], depth=nd["depth"] + 1,
                        i=2 * nd["i"] + a, j=2 * nd["j"] + b,
                        u_lo=cl, u_hi=ch, known=None))
    return out


def status_of(row, L_hi_key, depth):
    if not row["band"]:
        return "OFF_BAND"
    if row[L_hi_key] <= 0.0:
        return "PROVED"
    return "SPLIT" if depth < MAX_DEPTH else "FAILED"


KEEP = ("u_lo", "u_hi", "x_lo", "x_hi", "b_lo", "b_hi", "band", "z_lo", "z_hi",
        "stars_b", "secs_b", "split_truncated", "lvl_L", "lvl_violation",
        "g_lo_net", "g_hi_net", "u_lo_raw", "u_hi_raw", "f1_lo", "f1_hi",
        "f2_lo", "f2_hi", "L_lo", "L_hi", "tgt_sup_L", "n_pts", "samp_L_max",
        "samp_L_min", "grad_contains", "lie_contains", "ctrl_contains",
        "b_contains_pts", "stars_u", "secs_l")


def certify(nets, derivs, scale, nd, with_mvf=True):
    """E11's ``certify_node`` verbatim, then the mean-value form on band boxes."""
    dls, d2ls, cdls = derivs
    key = node_key(nd["root"], nd["depth"], nd["i"], nd["j"])
    row = E.certify_node(nets, dls, ARM, MODE, scale, nd["u_lo"], nd["u_hi"],
                         key, known=nd["known"])
    row = {k: row[k] for k in KEEP if k in row}
    if row["band"] and with_mvf:
        row.update(mvf_node(nets, dls, d2ls, cdls, scale, row, nd["u_lo"],
                            nd["u_hi"], key))
    row.update(kind="node", root=nd["root"], depth=nd["depth"], i=nd["i"],
               j=nd["j"], key=key)
    return row


def run_tree(nets, derivs, scale, roots, t_start):
    """Breadth-first refinement driven by the **nat** verdict (E11's rule)."""
    level = roots
    rows = []
    stop = None
    for depth in range(MAX_DEPTH + 1):
        if not level:
            break
        nxt = []
        t_d = time.perf_counter()
        for nd in level:
            over = (len(rows) >= NODE_BUDGET
                    or time.perf_counter() - t_start > TIME_BUDGET_S)
            if over:
                stop = stop or ("node budget" if len(rows) >= NODE_BUDGET
                                else "time budget")
                rows.append(dict(kind="node", root=nd["root"], depth=depth,
                                 i=nd["i"], j=nd["j"], u_lo=list(nd["u_lo"]),
                                 u_hi=list(nd["u_hi"]), band=None,
                                 status_nat="UNRESOLVED",
                                 key=node_key(nd["root"], depth, nd["i"],
                                              nd["j"])))
                continue
            row = certify(nets, derivs, scale, nd)
            row["status_nat"] = status_of(row, "L_hi", depth)
            rows.append(row)
            if row["status_nat"] == "SPLIT":
                nxt += children_ij(nd)
        lv = [r for r in rows if r["depth"] == depth]
        print(f"  depth {depth}: {len(lv)} nodes, "
              f"{sum(r['status_nat'] == 'PROVED' for r in lv)} proved, "
              f"{sum(r['status_nat'] == 'OFF_BAND' for r in lv)} off-band, "
              f"{sum(r['status_nat'] == 'SPLIT' for r in lv)} split, "
              f"{sum(r['status_nat'] == 'FAILED' for r in lv)} failed "
              f"({time.perf_counter() - t_d:.1f}s, total "
              f"{time.perf_counter() - t_start:.0f}s)")
        level = nxt
    return rows, stop


def derive_int_tree(rows):
    """The tree the *intersection* verdict would have built.

    It is a sub-tree of the nat tree: ``L_hi_int <= L_hi`` so every node the
    int rule splits, the nat rule split too, and its children were certified.
    """
    by = {(r["root"], r["depth"], r["i"], r["j"]): r for r in rows}
    for r in rows:
        r["in_int_tree"] = False
        r["status_int"] = None
    frontier = [r for r in rows if r["depth"] == 0]
    while frontier:
        nxt = []
        for r in frontier:
            r["in_int_tree"] = True
            if r["status_nat"] == "UNRESOLVED":
                r["status_int"] = "UNRESOLVED"
                continue
            r["status_int"] = status_of(r, "L_hi_int", r["depth"])
            if r["status_int"] == "SPLIT":
                for a in (0, 1):
                    for b in (0, 1):
                        nxt.append(by[(r["root"], r["depth"] + 1,
                                       2 * r["i"] + a, 2 * r["j"] + b)])
        frontier = nxt


# ------------------------------------------------------ level-set coverage

def zero_level_points(bnet, scale):
    """Points on ``{B_net = 0}`` (raw units) found by bisection on sign changes
    along ``LS_LINES`` horizontal and ``LS_LINES`` vertical scan lines."""
    mu_b, sd_b = scale[0], scale[1]

    def B(U):
        return mu_b + sd_b * bnet.forward(U)[:, 0]

    s = np.linspace(-1.0, 1.0, LS_SCAN)
    lines = np.linspace(-1.0, 1.0, LS_LINES + 2)[1:-1]
    out = []
    for axis in (0, 1):
        for cv in lines:
            U = np.empty((LS_SCAN, 2))
            U[:, axis] = s
            U[:, 1 - axis] = cv
            b = B(U)
            idx = np.flatnonzero(np.sign(b[:-1]) * np.sign(b[1:]) < 0)
            if idx.size == 0:
                continue
            a, c, fa = U[idx].copy(), U[idx + 1].copy(), b[idx].copy()
            for _ in range(E.BISECT):
                m = 0.5 * (a + c)
                fm = B(m)
                same = (fm > 0.0) == (fa > 0.0)
                a[same], fa[same] = m[same], fm[same]
                c[~same] = m[~same]
            out.append(0.5 * (a + c))
    P = np.vstack(out)
    return P, B(P)


def coverage(rows, grid_rows, P, BP, LP, tree):
    """Every zero-level point must lie in a *band* terminal leaf of the tree
    (the cover), every terminal leaf containing it must have a certified B range
    containing ``B(P)`` (soundness), and -- for the discharge -- some containing
    leaf must be PROVED with ``L(P) <= `` its certified sup."""
    st_key = "status_nat" if tree == "nat" else "status_int"
    term = [r for r in rows if (tree == "nat" or r.get("in_int_tree"))
            and r[st_key] in TERMINAL]
    lo = np.array([r["u_lo"] for r in term])
    hi = np.array([r["u_hi"] for r in term])
    st = np.array([r[st_key] for r in term])
    blo = np.array([r.get("b_lo", -np.inf) for r in term], dtype=float)
    bhi = np.array([r.get("b_hi", np.inf) for r in term], dtype=float)
    Lk = "L_hi" if tree == "nat" else "L_hi_int"
    Lhi = np.array([r.get(Lk, np.inf) if r.get(Lk) is not None else np.inf
                    for r in term], dtype=float)
    inside = np.all((lo[None] <= P[:, None]) & (P[:, None] <= hi[None]), axis=2)
    band_leaf = np.isin(st, ("PROVED", "FAILED", "UNRESOLVED"))
    covered = np.any(inside & band_leaf[None], axis=1)
    b_ok = np.all(~inside | ((blo[None] - PT_TOL <= BP[:, None])
                             & (BP[:, None] <= bhi[None] + PT_TOL)), axis=1)
    proved = np.any(inside & (st == "PROVED")[None], axis=1)
    L_ok = np.all(~inside | ~(st == "PROVED")[None]
                  | (LP[:, None] <= Lhi[None] + PT_TOL), axis=1)
    glo = np.array([g["u_lo"] for g in grid_rows])
    ghi = np.array([g["u_hi"] for g in grid_rows])
    gband = np.array([g["band"] for g in grid_rows])
    gin = np.all((glo[None] <= P[:, None]) & (P[:, None] <= ghi[None]), axis=2)
    in_band_grid = np.any(gin & gband[None], axis=1)
    return dict(kind="levelset", tree=tree, n_points=int(P.shape[0]),
                max_abs_B=float(np.abs(BP).max()),
                n_in_band_grid_box=int(in_band_grid.sum()),
                n_covered=int(covered.sum()), n_B_sound=int(b_ok.sum()),
                n_in_proved_leaf=int(proved.sum()), n_L_below_cert=int(L_ok.sum()),
                L_max=float(LP.max()), L_min=float(LP.min()),
                argmax_x=(P[int(np.argmax(LP))] * XL).tolist(),
                cover_ok=bool(covered.all() and in_band_grid.all()),
                B_sound_ok=bool(b_ok.all()), L_ok=bool(L_ok.all()),
                all_proved=bool(proved.all()))


# --------------------------------------------------------------- measure

DIGEST_KEYS = ("b_lo", "b_hi", "band", "z_lo", "z_hi", "g_lo_net", "g_hi_net",
               "u_lo_raw", "u_hi_raw", "L_lo", "L_hi", "L_c", "L_lo_mvf",
               "L_hi_mvf", "dL_lo", "dL_hi", "H_lo", "H_hi", "gc_lo", "gc_hi",
               "samp_L_max", "samp_L_min")


def row_digest(r):
    return json.dumps([r.get(k) for k in DIGEST_KEYS], sort_keys=True)


def measure():
    t0 = time.perf_counter()
    rows = []
    sil = E.silu_constant_check()
    sil3 = silu3_check()
    rows += [sil, sil3]
    print(f"[silu] max|silu''| {sil['d2_max']:.6f} <= {E.SILU_D2}: "
          f"{sil['bound_ok']}; max|silu'''| {sil3['d3_max']:.6f} <= {SILU_D3}: "
          f"{sil3['bound_ok']} (closed form vs FD {sil3['d3_fd_err']:.1e})")

    nets, scale, net_rows = load_nets()
    rows += net_rows
    bnet, cnet = nets["cs1-barrier"], nets["cs1-ctrl"]
    derivs = build_derivs(bnet, cnet)
    for case, net, dl_pair in (("cs1-barrier", bnet, derivs[0]),
                               ("cs1-ctrl", cnet, derivs[2])):
        for li, layer in enumerate(net.layers):
            r = E.validate_derivative(layer, dl_pair[li], f"{case}/{ARM}/L{li + 1}")
            rows.append(dict(r, case=case, arm=ARM, layer=li + 1))
            print(f"[deriv ] {r['tag']:24s} rel {r['rel_err']:.2e} "
                  f"{'PASS' if r['gate_pass'] else 'FAIL'}")
    for li, layer in enumerate(bnet.layers):
        r = validate_d2(layer, derivs[0][li], derivs[1][li],
                        f"cs1-barrier/{ARM}/L{li + 1}")
        rows.append(dict(r, case="cs1-barrier", arm=ARM, layer=li + 1))
        print(f"[deriv2] {r['tag']:24s} rel {r['rel_err']:.2e} knot jump "
              f"{r['knot_jump']:.1e} {'PASS' if r['gate_pass'] else 'FAIL'}")

    # ---- the 16x16 grid and its band, exactly as E11's run_arm does it
    t_g = time.perf_counter()
    mu_b, sd_b = scale[0], scale[1]
    grid_rows, roots = [], []
    for gb in E.grid_boxes(N0):
        u_lo, u_hi = np.asarray(gb["u_lo"]), np.asarray(gb["u_hi"])
        b = E.barrier_box(bnet, derivs[0][0], derivs[0][1], MODE, u_lo, u_hi)
        cva = C.certified_vs_attainable(bnet, u_lo, u_hi, [b["b_lo"]],
                                        [b["b_hi"]], n=E.SAMP_N, seed=E.SAMP_SEED)
        r = dict(kind="grid_box", **gb, b_lo=mu_b + sd_b * b["b_lo"],
                 b_hi=mu_b + sd_b * b["b_hi"],
                 samp_lo=mu_b + sd_b * float(cva["samp_lo"][0]),
                 samp_hi=mu_b + sd_b * float(cva["samp_hi"][0]),
                 width_ratio=float(cva["width_ratio"]), sound=bool(cva["sound"]),
                 stars=int(b["stars"]), secs=float(b["secs"]),
                 split_truncated=bool(b["split_truncated"]))
        r["band"] = bool(r["b_lo"] <= 0.0 <= r["b_hi"])
        r["contains"] = bool(r["b_lo"] <= r["samp_lo"] + PT_TOL
                             and r["b_hi"] >= r["samp_hi"] - PT_TOL)
        grid_rows.append(r)
        if r["band"]:
            roots.append(dict(root=gb["idx"], depth=0, i=0, j=0,
                              u_lo=gb["u_lo"], u_hi=gb["u_hi"], known=b))
    rows += grid_rows
    grid_secs = time.perf_counter() - t_g
    print(f"[grid] {N0}x{N0}: {len(roots)} band boxes ({grid_secs:.0f}s)")

    # ---- main pass
    t_m = time.perf_counter()
    nodes, stop = run_tree((bnet, cnet), derivs, scale, roots, t_m)
    tree_secs = time.perf_counter() - t_m
    derive_int_tree(nodes)
    rows += nodes

    # ---- level-set coverage
    P, BP = zero_level_points(bnet, scale)
    LP = point_lie(bnet, cnet, derivs[0], scale, P)
    for tree in VARIANTS:
        rows.append(coverage(nodes, grid_rows, P, BP, LP, tree))
    print(f"[levelset] {P.shape[0]} zero-level points, max L on them "
          f"{LP.max():+.5f}")

    # ---- E11 reproduction (depth <= 2 of the nat tree == E11's cubic tree)
    rows.append(e11_reproduction(nodes, grid_rows))

    # ---- determinism: re-certify from the released .npz nets, fresh objects
    t_d = time.perf_counter()
    bnet2, cnet2 = nets["cs1-barrier/npz"], nets["cs1-ctrl/npz"]
    derivs2 = build_derivs(bnet2, cnet2)
    done = [r for r in nodes if r["status_nat"] != "UNRESOLVED"]
    sub = done if len(done) <= DET_MAX else done[::int(np.ceil(len(done) / DET_MAX))]
    n_same, bad = 0, []
    for r in sub:
        nd = dict(root=r["root"], depth=r["depth"], i=r["i"], j=r["j"],
                  u_lo=r["u_lo"], u_hi=r["u_hi"], known=None)
        r2 = certify((bnet2, cnet2), derivs2, scale, nd)
        if row_digest(r2) == row_digest(r):
            n_same += 1
        elif len(bad) < 10:
            bad.append(r["key"])
    det_secs = time.perf_counter() - t_d
    h1 = hashlib.sha256("".join(row_digest(r) for r in done).encode()).hexdigest()
    rows.append(dict(kind="determinism", n_checked=len(sub), n_total=len(done),
                     n_identical=n_same, first_mismatch_keys=bad,
                     source="benchmarks/nets/*.npz (fresh DerivLayer/D2Layer)",
                     digest_sha256=h1, ok=bool(n_same == len(sub)),
                     secs=float(det_secs)))
    print(f"[determinism] {n_same}/{len(sub)} nodes bit-identical "
          f"({det_secs:.0f}s)")

    rows += aggregates(rows)
    checks = run_checks(rows)
    wall = time.perf_counter() - t0
    meta = dict(design="E11 follow-up: deeper refinement + mean-value form, "
                       "cubic/hybrid CS1 barrier only",
                claims="Proposition 2 (paper prop:lie), cubic arm",
                follows="results/e11_lie.json", wall_secs=round(wall, 1),
                grid_secs=round(grid_secs, 1), tree_secs=round(tree_secs, 1),
                det_secs=round(det_secs, 1), grid=N0, max_depth=MAX_DEPTH,
                node_budget=NODE_BUDGET, time_budget_s=TIME_BUDGET_S,
                stopped_by=stop, max_stars=E.MAX_STARS, n_pts=E.N_PTS,
                samp_n=E.SAMP_N, samp_seed=E.SAMP_SEED, pt_seed=E.PT_SEED,
                pt_tol=PT_TOL, silu_d2=E.SILU_D2, silu_d3=SILU_D3,
                ls_lines=LS_LINES, ls_scan=LS_SCAN, arm=ARM, mode=MODE,
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                processes=1, checks=checks,
                nets={f"{r['case']}/{r['arm']}":
                      dict(seed=r["seed"], test=r["test"],
                           weights_sha256=r["weights_sha256"])
                      for r in rows if r["kind"] == "net"})
    print(f"[wall] {wall:.1f}s")
    return C.write_rows(ID, rows, meta)


def e11_reproduction(nodes, grid_rows):
    e11 = json.loads(E11_JSON.read_text())
    ref = [r for r in e11["rows"] if r["kind"] == "leaf" and r["arm"] == ARM]
    refg = {r["idx"]: r for r in e11["rows"]
            if r["kind"] == "grid_box" and r["arm"] == ARM}
    mine = {(r["depth"], tuple(r["u_lo"]), tuple(r["u_hi"])): r
            for r in nodes if r["depth"] <= 2}
    theirs = {(r["depth"], tuple(r["u_lo"]), tuple(r["u_hi"])): r for r in ref}
    same_boxes = set(mine) == set(theirs)
    dmax, st_ok = 0.0, True
    for k in set(mine) & set(theirs):
        a, b = mine[k], theirs[k]
        want = b["status"]
        if want == "FAILED" and k[0] == 2:
            want = "SPLIT"                # E11 stopped at depth 2; we go on
        st_ok = st_ok and a["status_nat"] == want
        for f in ("b_lo", "b_hi", "L_lo", "L_hi"):
            if f in b:
                dmax = max(dmax, abs(a[f] - b[f]))
    gmax = max(max(abs(g["b_lo"] - refg[g["idx"]]["b_lo"]),
                   abs(g["b_hi"] - refg[g["idx"]]["b_hi"])) for g in grid_rows)
    gband = all(g["band"] == refg[g["idx"]]["band"] for g in grid_rows)
    return dict(kind="e11_repro", n_e11=len(theirs), n_mine=len(mine),
                same_boxes=bool(same_boxes), statuses_match=bool(st_ok),
                max_abs_diff_leaf=dmax, max_abs_diff_grid=gmax,
                band_flags_match=bool(gband),
                ok=bool(same_boxes and st_ok and gband and dmax <= REPRO_TOL
                        and gmax <= REPRO_TOL))


# ------------------------------------------------------------ aggregates

def aggregates(rows):
    nodes = [r for r in rows if r["kind"] == "node"]
    out = []
    for v in VARIANTS:
        sk = "status_nat" if v == "nat" else "status_int"
        Lk = "L_hi" if v == "nat" else "L_hi_int"
        tree = [r for r in nodes if v == "nat" or r.get("in_int_tree")]
        term = [r for r in tree if r[sk] in TERMINAL]
        band_term = [r for r in term if r[sk] in ("PROVED", "FAILED")]
        bad_roots = {r["root"] for r in term if r[sk] in ("FAILED", "UNRESOLVED")}
        roots = sorted({r["root"] for r in tree if r["depth"] == 0})
        depth_needed = {}
        for r in term:
            depth_needed[r["root"]] = max(depth_needed.get(r["root"], 0),
                                          r["depth"])
        for d in range(MAX_DEPTH + 1):
            lv = [r for r in tree if r["depth"] == d]
            if not lv:
                continue
            ev = [r for r in lv if r.get(Lk) is not None]
            out.append(dict(kind="depth", variant=v, depth=d, n_nodes=len(lv),
                            n_proved=sum(r[sk] == "PROVED" for r in lv),
                            n_off_band=sum(r[sk] == "OFF_BAND" for r in lv),
                            n_split=sum(r[sk] == "SPLIT" for r in lv),
                            n_failed=sum(r[sk] == "FAILED" for r in lv),
                            n_unresolved=sum(r[sk] == "UNRESOLVED" for r in lv),
                            worst_L_hi=(float(max(r[Lk] for r in ev))
                                        if ev else None),
                            max_samp_L=(float(max(r["samp_L_max"] for r in ev))
                                        if ev else None),
                            half_width_x=float((lv[0]["u_hi"][0]
                                                - lv[0]["u_lo"][0]) * XL / 2)))
        worst = max(band_term, key=lambda r: r[Lk]) if band_term else None
        hist = {}
        for rt in roots:
            if rt not in bad_roots:
                d = depth_needed.get(rt, 0)
                hist[str(d)] = hist.get(str(d), 0) + 1
        out.append(dict(
            kind="agg", variant=v, n_band=len(roots), n_nodes=len(tree),
            n_terminal=len(term),
            n_proved=sum(r[sk] == "PROVED" for r in term),
            n_off_band=sum(r[sk] == "OFF_BAND" for r in term),
            n_failed=sum(r[sk] == "FAILED" for r in term),
            n_unresolved=sum(r[sk] == "UNRESOLVED" for r in term),
            n_roots_discharged=len(roots) - len(bad_roots),
            discharged=bool(not bad_roots and roots),
            depth_used=int(max((r["depth"] for r in tree), default=0)),
            depth_needed=int(max((r["depth"] for r in term), default=0)),
            roots_by_depth_needed=hist,
            worst_sup_L=float(worst[Lk]) if worst else None,
            worst_root=int(worst["root"]) if worst else None,
            worst_depth=int(worst["depth"]) if worst else None,
            worst_x=(worst["x_lo"] + worst["x_hi"]) if worst else None,
            worst_samp_L=float(worst["samp_L_max"]) if worst else None,
            samp_L_max=(float(max(r["samp_L_max"] for r in band_term))
                        if band_term else None),
            secs=float(sum(r.get("secs_b", 0.0) + r.get("secs_l", 0.0)
                           + (r.get("secs_mvf", 0.0) if v == "int" else 0.0)
                           for r in tree))))
    # which enclosure proves what, on every band node of the nat tree
    band = [r for r in nodes if r.get("band") and "L_hi_mvf" in r]
    for d in [None] + list(range(MAX_DEPTH + 1)):
        s = [r for r in band if d is None or r["depth"] == d]
        if not s:
            continue
        n_ = [r["L_hi"] <= 0.0 for r in s]
        m_ = [r["L_hi_mvf"] <= 0.0 for r in s]
        i_ = [r["L_hi_int"] <= 0.0 for r in s]
        ratio = [(r["L_hi_mvf"] - r["L_lo_mvf"]) / (r["L_hi"] - r["L_lo"])
                 for r in s if r["L_hi"] > r["L_lo"]]
        out.append(dict(kind="xtab", depth=d, n=len(s),
                        nat=sum(n_), mvf=sum(m_), int=sum(i_),
                        both=sum(a and b for a, b in zip(n_, m_)),
                        nat_only=sum(a and not b for a, b in zip(n_, m_)),
                        mvf_only=sum(b and not a for a, b in zip(n_, m_)),
                        neither=sum(not a and not b for a, b in zip(n_, m_)),
                        mvf_tighter=sum(r["L_hi_mvf"] < r["L_hi"] for r in s),
                        med_width_ratio=(float(np.median(ratio))
                                         if ratio else None)))
    out.append(dict(kind="inside", **inside_fact(rows)))
    return out


def run_checks(rows):
    ck = {}
    sil = next(r for r in rows if r["kind"] == "silu")
    sil3 = next(r for r in rows if r["kind"] == "silu3")
    ck["silu_d2_bound_verified"] = bool(sil["bound_ok"] and sil["env_ok"])
    ck["silu_d3_bound_verified"] = bool(sil3["bound_ok"] and sil3["closed_form_ok"])
    for r in (r for r in rows if r["kind"] == "net"):
        c = r["case"]
        ck[f"net_{c}_matches_e11_record"] = bool(r["matches_e11_record"]
                                                  and r["mu_sd_match_e11"])
        ck[f"net_{c}_sha256_matches_benchmark"] = bool(r["sha_matches_index"]
                                                        and r["sha_matches_npz"])
    for r in (r for r in rows if r["kind"] == "deriv"):
        ck[f"deriv_fd_{r['tag'].replace('/', '_')}"] = bool(r["gate_pass"])
    for r in (r for r in rows if r["kind"] == "deriv2"):
        ck[f"deriv2_fd_{r['tag'].replace('/', '_')}"] = bool(r["gate_pass"])
    gb = [r for r in rows if r["kind"] == "grid_box"]
    nd = [r for r in rows if r["kind"] == "node" and r["status_nat"] != "UNRESOLVED"]
    bn = [r for r in nd if r["band"]]
    ck["B_certified_contains_sampled_grid"] = bool(all(r["sound"] and r["contains"]
                                                       for r in gb))
    ck["grad_interval_contains_samples"] = bool(all(r["grad_contains"] for r in bn))
    ck["lie_interval_contains_samples"] = bool(all(r["lie_contains"] for r in bn))
    ck["ctrl_interval_contains_samples"] = bool(all(r["ctrl_contains"] for r in bn))
    ck["band_B_contains_samples"] = bool(all(r["b_contains_pts"] for r in bn))
    ck["min_20_points_per_band_node"] = bool(all(r["n_pts"] >= 20 for r in bn))
    ck["no_split_truncated"] = bool(not any(r["split_truncated"] for r in gb)
                                    and not any(r["split_truncated"] for r in nd))
    ck["mvf_hessian_contains_fd"] = bool(all(r["hess_contains"] for r in bn))
    ck["mvf_ctrl_grad_contains_fd"] = bool(all(r["cgrad_contains"] for r in bn))
    ck["mvf_dL_contains_fd"] = bool(all(r["dL_contains"] for r in bn))
    ck["mvf_analytic_L_matches_fd_L"] = bool(all(r["lie_analytic_ok"] for r in bn))
    ck["mvf_interval_contains_samples"] = bool(all(r["mvf_contains"] for r in bn))
    ck["int_interval_contains_samples"] = bool(all(r["int_contains"] for r in bn))
    ck["mvf_center_value_in_nat"] = bool(all(r["center_in_nat"] for r in bn))
    for r in (r for r in rows if r["kind"] == "levelset"):
        ck[f"levelset_covered_by_band_{r['tree']}"] = bool(r["cover_ok"])
        ck[f"levelset_B_sound_{r['tree']}"] = bool(r["B_sound_ok"])
        ck[f"levelset_L_below_certified_{r['tree']}"] = bool(r["L_ok"])
    rep = next(r for r in rows if r["kind"] == "e11_repro")
    ck["e11_depth_le2_reproduced"] = bool(rep["ok"])
    det = next(r for r in rows if r["kind"] == "determinism")
    ck["determinism_npz_recertify_bitwise"] = bool(det["ok"])
    bad = [k for k, v in ck.items() if not v]
    print("[checks] " + ("ALL PASS" if not bad else "FAILED: " + ", ".join(bad)))
    return ck


# -------------------------------------------------------------- markdown

def _bx(r):
    return (f"[{r['x_lo'][0]:+.4f},{r['x_hi'][0]:+.4f}]x"
            f"[{r['x_lo'][1]:+.4f},{r['x_hi'][1]:+.4f}]")


def _up(v, sig=3):
    """``v`` rounded *toward +inf* to ``sig`` significant digits, so a quoted
    upper bound is never tighter than the certified one."""
    import math
    if v == 0.0:
        return "0"
    e = math.floor(math.log10(abs(v))) - (sig - 1)
    return f"{math.ceil(v / 10.0 ** e) * 10.0 ** e:.{sig - 1}e}"


def inside_fact(rows):
    """Is ``{B_net <= 0}`` strictly inside ``X``?  Every grid box on the border
    of ``X`` must have a certified ``B_net`` range entirely above 0."""
    gb = [r for r in rows if r["kind"] == "grid_box"]
    bd = [r for r in gb if r["row"] in (0, N0 - 1) or r["col"] in (0, N0 - 1)]
    return dict(n=len(bd), min_b_lo=float(min(r["b_lo"] for r in bd)),
                n_band=sum(r["band"] for r in bd),
                ok=bool(all(r["b_lo"] > 0.0 for r in bd)))


def render_md(payload):
    rows, meta = payload["rows"], payload["meta"]
    ck = meta["checks"]
    nets = [r for r in rows if r["kind"] == "net"]
    dv = [r for r in rows if r["kind"] == "deriv"]
    d2 = [r for r in rows if r["kind"] == "deriv2"]
    sil3 = next(r for r in rows if r["kind"] == "silu3")
    agg = {r["variant"]: r for r in rows if r["kind"] == "agg"}
    dep = [r for r in rows if r["kind"] == "depth"]
    xt = [r for r in rows if r["kind"] == "xtab"]
    ls = {r["tree"]: r for r in rows if r["kind"] == "levelset"}
    rep = next(r for r in rows if r["kind"] == "e11_repro")
    det = next(r for r in rows if r["kind"] == "determinism")
    nodes = [r for r in rows if r["kind"] == "node"]
    a, b = agg["nat"], agg["int"]
    ins = next(r for r in rows if r["kind"] == "inside")
    e11 = json.loads(E11_JSON.read_text())
    e11a = next(r for r in e11["rows"] if r["kind"] == "agg" and r["arm"] == ARM)

    L = ["# E11c -- deep refinement of the Lie-derivative discharge "
         "(cubic CS1 pendulum barrier)", "",
         f"`results/{ID}.json` | follows `results/e11_lie.md` | theory: Section 5b "
         f"(Lemma 10, Proposition 2) | paper: `prop:lie` | wall clock "
         f"{meta['wall_secs']:.0f} s (grid {meta['grid_secs']:.0f} s, refinement "
         f"{meta['tree_secs']:.0f} s, determinism pass {meta['det_secs']:.0f} s) "
         f"| 1 process, BLAS threads {meta['blas_threads']} | numpy "
         f"{meta['numpy']} | written {meta['written']}", ""]

    L += ["## Result in one paragraph", "", headline(meta, a, b, ls, e11a, ins),
          ""]

    L += ["## What changed relative to E11, and what did not", "",
          f"Same networks, same {N0}x{N0} grid over `X = [-pi/4, pi/4]^2`, same "
          f"band (boxes whose *certified* `B_net` range straddles 0), same "
          f"per-node certification and gates -- E11's `certify_node` is imported "
          f"and called verbatim. Two things change. (1) Failing band leaves are "
          f"split 2x2 **breadth first up to depth {meta['max_depth']}** (E11: 2), "
          f"within a budget of {meta['node_budget']} nodes / "
          f"{meta['time_budget_s'] // 60} min "
          f"(stopped by: {meta['stopped_by'] or 'nothing -- the tree closed'}). "
          f"(2) Every band node additionally gets a **mean-value-form** enclosure "
          f"of `L`, and variant `int` certifies with its intersection with E11's "
          f"natural enclosure. The refinement tree is driven by the natural "
          f"(E11) verdict; the `int` tree is the sub-tree the intersection verdict "
          f"would have built (it is a sub-tree because `L_hi_int <= L_hi_nat`). "
          f"The pwl/exact arm is left out: it has genuine, exhibited zero-level "
          f"violations (E11), so no amount of refinement can discharge it.", "",
          "Scope is E11's: this certifies the derivative condition "
          "`L_f B = grad B . f(x, u_net(x)) <= 0` on a cover of the zero level "
          "set of the trained barrier under the trained controller, in continuous "
          "time. It is not a closed-loop invariance proof beyond what the three "
          "barrier conditions give together, and floating-point rounding is not "
          "modelled (as in every other experiment here); the margins below are "
          "many orders of magnitude above double-precision rounding.", ""]

    L += ["## The two enclosures", "",
          "**`nat` (E11, natural interval extension).** "
          "`[dB/du_p] = sum_q [phi'_q]([z_q]) [psi'_{q,p}]([u_p])`, then "
          "`[L] = [grad B] . [f]` by sign-aware interval products. Its excess "
          "width is first order in the box width: the product decouples `z_q` "
          "from `u`, and `[grad B]` from `[f]`.", "",
          "**`mvf` (mean-value form).** With `c` the box centre and `h` its "
          "half-widths (normalised `u = x / (pi/4)`),", "",
          "    L(X)  subset  L(c) + sum_r [dL/du_r](X) * [-h_r, h_r]", "",
          "by the mean value theorem, since `L` is `C^1` on the (convex) box: "
          "the barrier is `C^2` and the controller `C^1` (degree-3 B-splines on "
          "simple knots plus `silu`). `L(c)` is a point evaluation of the analytic "
          "formula; the derivative enclosure is", "",
          "    dL/du_r = (sd_B/XL) [ H_1r XL u_2 + d_r2 XL G_1 + H_2r F_2 "
          "+ G_2 dF_2/du_r ]", "",
          "with `G = grad_u B_net` and `F_2 = 9.8 sin x_1 + u_net` taken from the "
          "natural enclosure, `dF_2/du_1 = 9.8 XL cos(x_1) + sd_u Gc_1`, "
          "`dF_2/du_2 = sd_u Gc_2` (`Gc` = the controller's gradient, Lemma 10 on "
          "the controller, `[zc]` from its own layer-1 star), and the barrier "
          "Hessian", "",
          "    H_pr = sum_q phi''_q(z_q) psi'_qp(u_p) psi'_qr(u_r) "
          "+ d_pr sum_q phi'_q(z_q) psi''_qp(u_p).", "",
          "The second-derivative edges are Lemma 10's recurrence applied twice "
          "on the same knots (for `k=3`: continuous piecewise-linear) plus "
          "`w silu''`; their per-region ranges use `kanverify.relax.certified_range` "
          f"with Lipschitz constant `|slope| + |w| sup|silu'''|`, "
          f"`sup|silu'''| <= {meta['silu_d3']:g}` (proof in the script header; "
          f"measured max {sil3['d3_max']:.6f} at x = {sil3['d3_argmax']:+.4f}, "
          f"closed form vs FD of `silu''` {sil3['d3_fd_err']:.1e}). The excess "
          "width of the mean-value form is second order in the box width, which "
          "is why it overtakes the natural enclosure as boxes shrink.", "",
          "**`int`** certifies `L_hi = min(L_hi_nat, L_hi_mvf)`: the "
          "intersection of two sound enclosures is sound.", ""]

    L += ["## Networks and provenance", "",
          "`C.train_best(C.load_case(case), 'cubic', seeds=(0,1,2))`, exactly as "
          "E11. Each net is checked three ways: its training record "
          "(seed, train/test RMSE, all three seeds' test RMSEs, target scaling) "
          "must equal E11's recorded one bit for bit, and its weight SHA-256 "
          "(`mnist.weights_sha256`, as `benchmarks/export.py` computes it) must "
          "equal both the hash recorded in `benchmarks/index.json` and the hash "
          "of the released `benchmarks/nets/<name>.npz`. (E11's JSON records "
          "training scores, not hashes; the benchmark release, which retrains "
          "with the same `train_best` call, is where the hash lives.)", "",
          C.md_table([dict(r, sha=r["weights_sha256"][:16] + "...",
                           e11="yes" if r["matches_e11_record"] else "**NO**",
                           idx="yes" if r["sha_matches_index"] else "**NO**",
                           npz="yes" if r["sha_matches_npz"] else "**NO**")
                      for r in nets], [
              ("case", "case", ""), ("arm", "arm", ""), ("seed", "seed", "d"),
              ("params", "params", "d"), ("test RMSE", "test", ".5f"),
              ("raw test RMSE", "raw_test", ".5f"), ("weights sha256", "sha", ""),
              ("= E11 record", "e11", ""), ("= index.json", "idx", ""),
              ("= released .npz", "npz", ""), ("train s", "secs", ".0f")]), ""]

    L += ["## Derivative edges (gate A, first and second order)", "",
          C.md_table([dict(r, verdict="PASS" if r["gate_pass"] else "**FAIL**",
                           order="1")
                      for r in dv] +
                     [dict(r, verdict="PASS" if r["gate_pass"] else "**FAIL**",
                           order="2") for r in d2], [
              ("net / layer", "tag", ""), ("order", "order", ""),
              ("k", "degree", "d"), ("edges", "n_edges", "d"),
              ("points", "n_pts", "d"),
              ("max abs(analytic - FD)", "max_abs_err", ".3e"),
              ("relative", "rel_err", ".3e"), ("gate <=", "gate", ".0e"),
              ("knot jump", "knot_jump", ".1e"), ("result", "verdict", "")]), "",
          "Order 1 is E11's gate (Lemma 10 edges vs central FD of kanverify's "
          "forward pass), re-run on these nets. Order 2 checks the twice-"
          "differentiated edges against central FD of the order-1 edges, and "
          "that they do not jump across any knot (the `C^2` premise of the "
          "mean value theorem).", ""]

    L += ["## Refinement: per depth", "",
          "Nodes certified at each depth, and the verdict each variant gives "
          "them. `half-width` is the box half-width in raw units (the same for "
          "`x_1` in rad and `x_2` in rad/s, since `X` is a square). "
          "`worst L_hi` is the "
          "largest certified `sup L` among band nodes at that depth; "
          "`max sampled L` the largest sampled `L` among the same nodes.", ""]
    for v in VARIANTS:
        L += [f"**Variant `{v}`**" + (" (E11's enclosure, deeper)" if v == "nat"
                                      else " (natural enclosure intersected with "
                                           "the mean-value form)"), "",
              C.md_table([r for r in dep if r["variant"] == v], [
                  ("depth", "depth", "d"), ("half-width", "half_width_x", ".5f"),
                  ("nodes", "n_nodes", "d"), ("PROVED", "n_proved", "d"),
                  ("OFF_BAND", "n_off_band", "d"), ("SPLIT", "n_split", "d"),
                  ("FAILED", "n_failed", "d"), ("UNRESOLVED", "n_unresolved", "d"),
                  ("worst L_hi", "worst_L_hi", "+.5f"),
                  ("max sampled L", "max_samp_L", "+.5f")]), ""]

    for r in agg.values():
        r["disc"] = "YES" if r["discharged"] else "no"
        r["hist"] = ", ".join(f"d{k}: {v}" for k, v in
                              sorted(r["roots_by_depth_needed"].items()))
    L += ["## Refinement: summary", "",
          C.md_table(list(agg.values()), [
              ("variant", "variant", ""), ("band boxes", "n_band", "d"),
              ("nodes", "n_nodes", "d"), ("terminal leaves", "n_terminal", "d"),
              ("PROVED", "n_proved", "d"), ("OFF_BAND", "n_off_band", "d"),
              ("FAILED", "n_failed", "d"), ("UNRESOLVED", "n_unresolved", "d"),
              ("band boxes discharged", "n_roots_discharged", "d"),
              ("fully discharged", "disc", ""),
              ("deepest leaf", "depth_needed", "d"),
              ("worst certified sup L (terminal leaves)", "worst_sup_L", "+.4e"),
              ("max sampled L (same leaves)", "samp_L_max", "+.5f"),
              ("certification s", "secs", ".1f")]), "",
          "Band boxes by the depth their last leaf needed: "
          + "; ".join(f"`{v}` {agg[v]['hist']}" for v in VARIANTS) + ".", "",
          f"E11 for comparison (same band, depth <= 2, variant `nat`): "
          f"{e11a['n_roots_discharged']}/{e11a['n_band']} band boxes, "
          f"{e11a['n_failed']} FAILED leaves, worst certified sup L "
          f"{e11a['worst_sup_L']:+.5f}.", "",
          "A leaf stops as soon as its certified `sup L` is `<= 0`, so the worst "
          "certified value is set by the stopping rule, not by how tight the "
          f"enclosure can get: the worst leaf (root {a['worst_root']}, depth "
          f"{a['worst_depth']}, certified `sup L` <= {_up(a['worst_sup_L'])}, "
          f"largest sampled `L` in it {a['worst_samp_L']:+.5f}) is proved with "
          "a small margin and so is never refined further. A larger certified "
          "margin would only need a stricter stopping threshold.", ""]

    L += ["## Which enclosure proves what", "",
          "Over every band node the refinement certified (all depths, then per "
          "depth): how many each enclosure proves on its own. `width ratio` is "
          "the median of `width(mvf) / width(nat)` for the `L` interval.", "",
          C.md_table([dict(r, d="all" if r["depth"] is None else r["depth"])
                      for r in xt], [
              ("depth", "d", ""), ("band nodes", "n", "d"),
              ("nat proves", "nat", "d"), ("mvf proves", "mvf", "d"),
              ("int proves", "int", "d"), ("both", "both", "d"),
              ("nat only", "nat_only", "d"), ("mvf only", "mvf_only", "d"),
              ("neither", "neither", "d"), ("mvf sup tighter", "mvf_tighter", "d"),
              ("width ratio", "med_width_ratio", ".3f")]), ""]

    # worst terminal leaves under each variant
    for v in VARIANTS:
        sk = "status_nat" if v == "nat" else "status_int"
        Lk = "L_hi" if v == "nat" else "L_hi_int"
        term = [r for r in nodes if (v == "nat" or r.get("in_int_tree"))
                and r[sk] in ("PROVED", "FAILED")]
        show = sorted(term, key=lambda r: -r[Lk])[:8]
        for r in show:
            r["bx"] = _bx(r)
            r["st"] = r[sk]
            r["Lv"] = r[Lk]
        L += [f"**The 8 tightest terminal band leaves, variant `{v}`** "
              f"(largest certified `sup L` first)", "",
              C.md_table(show, [
                  ("root", "root", "d"), ("depth", "depth", "d"),
                  ("raw box", "bx", ""), ("status", "st", ""),
                  ("certified B lo", "b_lo", "+.5f"),
                  ("certified B hi", "b_hi", "+.5f"),
                  ("certified sup L", "Lv", "+.6f"),
                  ("nat sup L", "L_hi", "+.6f"), ("mvf sup L", "L_hi_mvf", "+.6f"),
                  ("max sampled L", "samp_L_max", "+.5f"),
                  ("sup L_f B*", "tgt_sup_L", "+.5f")]), ""]

    L += ["## The band covers the level set", "",
          f"Independent of the grid: {ls['nat']['n_points']} points **on** "
          f"`{{B_net = 0}}` were found by bisection ({E.BISECT} steps) on every "
          f"sign change of `B_net` along {meta['ls_lines']} horizontal and "
          f"{meta['ls_lines']} vertical scan lines of {meta['ls_scan']} points "
          f"(largest `|B_net|` at a found point "
          f"{ls['nat']['max_abs_B']:.1e}). For each tree, every such point must "
          "lie in a band grid box and in a band terminal leaf (cover), every "
          "terminal leaf containing it -- OFF_BAND ones included -- must have a "
          "certified `B_net` range containing `B_net(point)` (soundness), and its "
          "analytic `L` must not exceed the certified `sup L` of any PROVED leaf "
          "containing it.", "",
          C.md_table([dict(r, ok="PASS" if (r["cover_ok"] and r["B_sound_ok"]
                                            and r["L_ok"]) else "**FAIL**",
                           allp="yes" if r["all_proved"] else "no")
                      for r in ls.values()], [
              ("tree", "tree", ""), ("points", "n_points", "d"),
              ("in a band grid box", "n_in_band_grid_box", "d"),
              ("in a band leaf", "n_covered", "d"),
              ("B range sound", "n_B_sound", "d"),
              ("in a PROVED leaf", "n_in_proved_leaf", "d"),
              ("all in PROVED leaves", "allp", ""),
              ("L <= certified sup", "n_L_below_cert", "d"),
              ("max L on {B=0}", "L_max", "+.5f"),
              ("min L on {B=0}", "L_min", "+.5f"), ("gates", "ok", "")]), "",
          f"The largest `L_f B` found anywhere on the zero level set is "
          f"{ls['nat']['L_max']:+.5f}, at x = ({ls['nat']['argmax_x'][0]:+.5f}, "
          f"{ls['nat']['argmax_x'][1]:+.5f}): the attainable value the certified "
          f"worst case has to be compared with.", "",
          f"The level set stays strictly inside `X`: "
          + (f"all {ins['n']} grid boxes on the border of `X` have a certified "
             f"`B_net` range entirely above 0 (smallest certified lower bound "
             f"{ins['min_b_lo']:+.5f}; {ins['n_band']} of them in the band), so "
             f"`{{B_net <= 0}}` meets no point of the border and the certified "
             f"cover is a cover of the whole zero level set, not of its "
             f"intersection with `X` only."
             if ins["ok"] else
             f"**no** -- not every border box is certified positive "
             f"({ins['n_band']} in the band, smallest certified lower bound "
             f"{ins['min_b_lo']:+.5f}); the cover is a cover of "
             f"`{{B_net = 0}}` intersected with `X` only."), ""]

    L += ["## Soundness, reproduction and determinism checks (MUST PASS)", "",
          C.md_table([dict(check=k, result="PASS" if v else "**FAIL**")
                      for k, v in ck.items()],
                     [("check", "check", ""), ("result", "result", "")]), "",
          f"Per-node gates (every certified band node, "
          f"{meta['n_pts']} interior points each, seeded "
          f"`default_rng([{meta['pt_seed']}, key])` with a traversal-independent "
          f"`key` from (root, depth, i, j); relative tolerance "
          f"{meta['pt_tol']:g}): E11's four -- certified `grad B_net` box "
          f"contains the central-FD gradient, `[L_lo, L_hi]` contains the sampled "
          f"`L`, the certified `u_net` range contains the sampled controller "
          f"output, the certified `B_net` range contains the sampled barrier "
          f"value -- plus, for the mean-value form: the certified Hessian box "
          f"contains the FD Hessian (FD of the analytic gradient, step "
          f"`min(1e-6, 5e-4 * width)` so the stencil stays in the box), the "
          f"certified controller-gradient box contains its FD gradient, the "
          f"certified `[dL/du_r]` contains the FD derivative of the analytic `L`, "
          f"the analytic `L` equals E11's FD-sampled `L`, the centre value `L(c)` "
          f"lies in the natural enclosure, and both the `mvf` and the `int` "
          f"intervals contain every sampled `L`. Gate C on every grid box: "
          f"`C.certified_vs_attainable` with {meta['samp_n']} samples plus "
          f"corners (seed {meta['samp_seed']}).", "",
          f"**E11 reproduction.** The depth <= 2 part of this run's `nat` tree "
          f"has {rep['n_mine']} nodes against E11's {rep['n_e11']} cubic leaves; "
          f"same boxes: {rep['same_boxes']}; same verdicts (E11's depth-2 FAILED "
          f"= SPLIT here): {rep['statuses_match']}; largest difference in any "
          f"certified `B` or `L` bound {rep['max_abs_diff_leaf']:.1e} (leaves), "
          f"{rep['max_abs_diff_grid']:.1e} (grid), band flags identical: "
          f"{rep['band_flags_match']}.", "",
          f"**Determinism.** {det['n_checked']} of {det['n_total']} certified "
          f"nodes were re-certified from scratch in a second pass that loads the "
          f"networks from the released `.npz` files and rebuilds every "
          f"derivative object; {det['n_identical']} reproduce every certified "
          f"and sampled number bit for bit (`B` and `z` ranges, gradient, "
          f"Hessian, controller-gradient and `dL/du` boxes, all three `L` "
          f"intervals, sampled extremes). Digest of the certified numbers: "
          f"`{det['digest_sha256'][:24]}...`.", ""]

    L += ["## Reading", ""] + reading(meta, a, b, xt, ls, e11a, dep, ins) + [""]
    return "\n".join(L)


def headline(meta, a, b, ls, e11a, ins):
    gates = ("Every gate passes." if all(meta["checks"].values()) else
             "Not every gate passes -- see the checks table.")
    if a["discharged"] or b["discharged"]:
        return (f"The Lie-derivative condition is **fully discharged** for the "
                f"trained cubic CS1 barrier under the trained cubic controller: "
                f"every leaf of the refined band cover is PROVED or OFF_BAND. "
                f"Plain splitting of E11's enclosure (`nat`) "
                + (f"closes all {a['n_band']} band boxes at depth "
                   f"{a['depth_needed']} with {a['n_nodes']} certified nodes, "
                   f"worst certified `sup L` <= {_up(a['worst_sup_L'])}"
                   if a["discharged"] else
                   f"closes {a['n_roots_discharged']}/{a['n_band']} band boxes")
                + "; with the mean-value form intersected in (`int`) it "
                + (f"closes at depth {b['depth_needed']} with {b['n_nodes']} "
                   f"nodes, worst certified `sup L` <= {_up(b['worst_sup_L'])}"
                   if b["discharged"] else
                   f"closes {b['n_roots_discharged']}/{b['n_band']}")
                + f". The largest `L_f B` found on the zero level set itself is "
                f"{ls['nat']['L_max']:+.5f}"
                + (", and the level set lies strictly inside `X`" if ins["ok"]
                   else "")
                + f". E11 (depth 2) had closed "
                f"{e11a['n_roots_discharged']}/{e11a['n_band']} band boxes, with "
                f"worst certified `sup L` {e11a['worst_sup_L']:+.5f}. " + gates)
    return (f"The condition is **not** fully discharged within depth "
            f"{meta['max_depth']} and the budget: `nat` closes "
            f"{a['n_roots_discharged']}/{a['n_band']} band boxes "
            f"({a['n_failed']} FAILED, {a['n_unresolved']} UNRESOLVED leaves, "
            f"worst certified `sup L` {a['worst_sup_L']:+.6f}), `int` closes "
            f"{b['n_roots_discharged']}/{b['n_band']} ({b['n_failed']} FAILED, "
            f"worst {b['worst_sup_L']:+.6f}); the largest `L_f B` found on the "
            f"zero level set is {ls['nat']['L_max']:+.5f}. " + gates)


def reading(meta, a, b, xt, ls, e11a, dep, ins):
    out = []
    xa = next(r for r in xt if r["depth"] is None)
    dn = [r for r in dep if r["variant"] == "nat" and r["worst_L_hi"] is not None]
    gap = [r["worst_L_hi"] - r["max_samp_L"] for r in dn]
    fac = [g0 / g1 for g0, g1 in zip(gap, gap[1:]) if g1 > 0]
    out.append(
        f"1. **Splitting alone.** Variant `nat` is E11's enclosure, unchanged, "
        f"run deeper. It certifies {a['n_nodes']} nodes over depths 0.."
        f"{a['depth_used']} and ends with {a['n_proved']} PROVED, "
        f"{a['n_off_band']} OFF_BAND, {a['n_failed']} FAILED and "
        f"{a['n_unresolved']} UNRESOLVED terminal leaves: "
        f"{a['n_roots_discharged']}/{a['n_band']} band boxes discharged "
        f"(E11 at depth 2: {e11a['n_roots_discharged']}/{e11a['n_band']}). By "
        f"depth, the worst certified `sup L` is "
        + " -> ".join(f"{r['worst_L_hi']:+.4f}" for r in dn)
        + " and its distance to the largest sampled `L` at the same depth is "
        + " -> ".join(f"{g:.4f}" for g in gap)
        + (f", shrinking by a factor {min(fac):.1f}-{max(fac):.1f} per halving "
           f"of the box width, at least as fast as a first-order enclosure's "
           f"excess must." if fac else "."))
    out.append(
        f"2. **The mean-value form.** Over all {xa['n']} band nodes, `nat` "
        f"proves {xa['nat']}, `mvf` alone {xa['mvf']}, their intersection "
        f"{xa['int']} ({xa['mvf_only']} nodes only `mvf` proves, "
        f"{xa['nat_only']} only `nat` proves). The `mvf` bound on `sup L` is the "
        f"tighter one on {xa['mvf_tighter']}/{xa['n']} nodes. The `int` tree "
        f"needs {b['n_nodes']} nodes (deepest leaf at depth {b['depth_needed']}) "
        f"against `nat`'s {a['n_nodes']} (depth {a['depth_needed']}).")
    per = [r for r in xt if r["depth"] is not None
           and r["med_width_ratio"] is not None]
    if per:
        out.append(
            f"{len(out) + 1}. **Why the crossover.** The median width ratio "
            "`width(mvf)/width(nat)` by depth is "
            + ", ".join(f"d{r['depth']}: {r['med_width_ratio']:.2f}" for r in per)
            + ". The natural enclosure's excess is first order in the box width "
              "(interval products decouple `z_q` from `x`, and `grad B` from "
              "`f`); the mean-value form's is second order, so it wins more "
              "clearly the smaller the boxes get, while on the largest boxes "
              "its loose Hessian enclosure keeps it close to the natural one. "
              "The intersection is sound whichever of the two is tighter.")
    out.append(
        f"{len(out) + 1}. **Certified vs attainable.** The worst certified "
        f"`sup L` over terminal band leaves is {a['worst_sup_L']:+.4e} (`nat`) "
        f"and {b['worst_sup_L']:+.4e} (`int`); the largest `L_f B` at any of the "
        f"{ls['nat']['n_points']} zero-level points the script found is "
        f"{ls['nat']['L_max']:+.5f}, and the largest sampled `L` in any terminal "
        f"band leaf is {a['samp_L_max']:+.5f}. The certified worst case sits "
        f"{a['worst_sup_L'] - ls['nat']['L_max']:.4f} above the attainable "
        f"value on the level set. Most of that gap comes from stopping each "
        f"leaf at the first certified `sup L <= 0` (see the note under the "
        f"summary table): where the rule did refine, to depth "
        f"{dn[-1]['depth']}, the worst certified `sup L` is "
        f"{dn[-1]['worst_L_hi']:+.4f} against a largest sampled `L` of "
        f"{dn[-1]['max_samp_L']:+.4f} on the same nodes.")
    out.append(
        f"{len(out) + 1}. **What the paper can say.** "
        + paper_sentence(a, b, ls, ins))
    return out


def paper_sentence(a, b, ls, ins):
    if a["discharged"] or b["discharged"]:
        v = a if a["discharged"] else b
        extra = ("" if not (a["discharged"] and b["discharged"]) else
                 f"; {b['n_nodes']} boxes, depth {b['depth_needed']}, when a "
                 f"mean-value-form enclosure is intersected in")
        where = ("the zero level set of the trained barrier" if ins["ok"] else
                 "the zero level set of the trained barrier within X")
        return (f"*\"Refining the band cover of the cubic pendulum barrier to "
                f"depth {v['depth_needed']} ({v['n_nodes']} certified boxes"
                f"{extra}) proves `sup L_f B <= {_up(v['worst_sup_L'])} < 0` on "
                f"every box that can meet {where}, under the trained "
                f"controller; together with the initial-set and unsafe-set "
                f"conditions certified in CS1, the trained cubic barrier and "
                f"controller are certified on all three barrier conditions.\"*")
    return ("*\"Deeper refinement narrows but does not close the gap; the "
            "remaining failures are relaxation slack.\"*")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render the markdown from the cached JSON")
    args = ap.parse_args()
    if args.render_only:
        old = C.read_rows(ID)
        rows = [r for r in old["rows"]
                if r["kind"] not in ("agg", "depth", "xtab", "inside")]
        rows += aggregates(rows)
        meta = dict(old["meta"], checks=run_checks(rows))
        meta.pop("written", None)
        meta.pop("numpy", None)
        payload = C.write_rows(ID, rows, meta)
    else:
        payload = measure()
    C.write_md(ID, render_md(payload))
    print(f"[write] results/{ID}.json, results/{ID}.md")
    bad = [k for k, v in payload["meta"]["checks"].items() if not v]
    if bad:
        print("[FAIL] " + ", ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
