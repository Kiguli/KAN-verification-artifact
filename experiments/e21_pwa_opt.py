#!/usr/bin/env python
"""E21 -- PWA-MILP with *optimized* piece allocation vs the uniform baseline.

Rebuttal experiment.  Our PWA-MILP column (E10, E15) reimplements
Schwartz, Nagesh, Sankaranarayanan, Kaur, Sahai, Jha, "Optimized Piecewise
Affine Abstractions of Neural Networks with Learnable Activation Functions",
FMCAD 2026, pp. 678-693 (arXiv:2602.06737v2), but with a *uniform* K-piece
interpolant per edge.  E21 adds their optimization next to it and reruns the
published queries at equal piece budgets.

What the paper's optimization is (FMCAD page numbers, p.678 = page 1):

* per unit (for a KAN: per edge spline) the domain [l, u] comes from an
  initial interval bound propagation (Sec. III Lemma 1, p.681; Sec. VII p.685);
* Bellman's DP (Sec. IV Eq. 2, p.682) places the breakpoints of a k-piece
  continuous interpolant on a uniform grid of the domain so that the max grid
  error is minimal; one run up to k_max = max(16, 2k) gives the whole
  trade-off table e(1..k_max) (Sec. IV c, p.682; Sec. VII step 1, p.685);
* sensitivities S from the layer-wise error propagation of Lemmas 2-3 and
  Theorem 1 (p.683): |x^{l+1} - x^^{l+1}| <= Lambda (|W| |x^l - x^^l|) + e;
* a multiple-choice knapsack (Problem 3, p.684; Sec. VII step 3, p.685)
  min sum_u S_u e_u(p_u)  s.t.  sum_u p_u <= B = k |S|, one item per unit,
  solved as a 0-1 integer program;
* MILP (Sec. VI Thm. 4, p.684; App. C, p.692): each PWA as a sum of ReLUs,
  one binary per ReLU term, big-M L_{i,j}, plus one error variable per unit
  with -e <= eps <= e;
* their "Vanilla" baseline (p.685) uses k DP-optimal pieces on *every* unit,
  i.e. it already has optimized breakpoints; only the allocation is uniform.

Variants run here (all certified independently, see `certify_groups`):

  uniform    E10's ``build_pwa_milp`` -- equally spaced breakpoints, K pieces
             per edge, binaries shared by the edges leaving one coordinate.
             Called unchanged.
  dp-van     their Vanilla: DP breakpoints per edge, K pieces per edge.
  dp-opt     their Optimized: DP breakpoints + knapsack, budget K * |edges|.
  dp-opt-relu  dp-opt with their App. C ReLU-sum MILP encoding: the
             faithful reimplementation.
  uniform-relu equally spaced breakpoints in the ReLU-sum encoding.
  dp-opt-sh  ours, beyond the paper: breakpoints shared by the edges leaving
             a coordinate (weighted min-max DP) + knapsack over coordinates,
             so its binaries equal uniform's (equal-binary comparison).

Amendment (2026-11-09, after the tolerance-1e-9 rerun failed R1 on the
ReLU-sum encoding):

* MIP feasibility tolerance per encoding: 1e-9 for the piece-selection
  big-M encoding (uniform, dp-van, dp-opt, dp-opt-sh), 1e-6 (HiGHS default)
  for the ReLU-sum encoding (uniform-relu, dp-opt-relu).  At 1e-9 HiGHS
  (SciPy's 1.8 build and highspy 1.14 alike) returned "optimal" bounds on
  ReLU-sum MILPs above lifted feasible points, already at the root (63 query
  and 6 box R1 violations, e.g. annulus p37@0.2 dp-opt-relu-K8: 43.00 with a
  feasible -43.30); at 1e-6 the same rows are sound, while the big-M encoding
  needs 1e-9 (cs5b-tab4 p39@0.02 dp-opt-K4).
* MNIST timing guard: a class-pair solve is skipped only if the time left is
  <= 0.5 s + the largest overrun of an earlier solve beyond its own time
  limit (was: <= the previous solve's duration, which skipped the last pair
  whenever every solve used its full slice).
* Rows: shared-binary variants on e10/t2/uci/boxes and the R4 equivalence
  rows come from the tolerance-1e-9 run; every ReLU-sum row and every
  MNIST row comes from the rerun with this amendment (both in
  results/e21_pwa_opt_rows.jsonl).

Usage:
  python experiments/e21_pwa_opt.py --stage prereg|smoke|e10|t2|uci|mnist|all
  python experiments/e21_pwa_opt.py --render-only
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
import scipy.sparse as sp                                        # noqa: E402
import scipy.optimize._highspy._core as _HC                      # noqa: E402
from scipy.optimize import (Bounds, LinearConstraint,              # noqa: E402
                            OptimizeResult, milp)
from scipy.optimize._linprog_highs import (                       # noqa: E402
    _highs_to_scipy_status_message)

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402
import e10_competitors as E10                                    # noqa: E402
import e15_matrix as E15                                         # noqa: E402
from kanverify.lpstatus import milp_dual_bound                      # noqa: E402
from kanverify.relax import (SILU_LIP, certified_range,             # noqa: E402
                           poly_lipschitz, silu)
from kanverify.spline import eval_piecewise_poly                    # noqa: E402

ID = "e21_pwa_opt"
RES = C.ROOT / "results"
ROWS_PATH = RES / f"{ID}_rows.jsonl"
PREREG_PATH = RES / f"{ID}_prereg.json"
WORKERS = 3
G_SMALL = 128            # DP grid intervals, <= 30-input networks
G_784 = 32               # DP grid intervals, 784-input network
K_VALUES = (2, 4, 8)
MNIST_E2E = 60.0         # end-to-end seconds per MNIST query
# internal safety margin (s) subtracted from the solver budget, the same rule
# as E20's anytime beta-CROWN (remaining budget - 3 s); 0 = as registered
MNIST_MARGIN = float(os.environ.get("E21_MNIST_MARGIN", "0"))
MNIST_SUFFIX = f"-m{MNIST_MARGIN:g}" if MNIST_MARGIN > 0 else ""
MNIST_N = 16
VARIANTS = ("uniform", "uniform-relu", "dp-van", "dp-opt", "dp-opt-sh",
            "dp-opt-relu")
TOL_SOUND = 1e-6         # bound <= attack margin + tol (E10's C1)
TOL_BOX = 1e-9           # E15's G1
_ORIG_BUILD = E10.build_pwa_milp     # E10's uniform builder, never modified

E10_SETS = {"e1-annulus-cubic": "B1", "cs1-barrier-cubic": "B2",
            "cs1-ctrl-cubic": "B2", "cs2-toy-cubic": "B3"}
T2_ROBUST = ["e1-annulus-cubic", "cs5-moons-cubic", "cs5b-tab4-cubic"]
T2_UCI = ["magic-cubic", "drybean-cubic", "wdbc-cubic"]
T2_BOX = ["cs1-barrier-cubic", "cs1-ctrl-cubic", "cs2-toy-cubic",
          "cs3-lv-cubic", "cs4-feynman-cubic"]
T2_VARIANTS = ("uniform", "uniform-relu", "dp-van", "dp-opt", "dp-opt-sh",
               "dp-opt-relu")
UCI_SUB = 5              # uniform/dp-opt/dp-opt-sh on every 5th UCI query

PREREG = {
    "registered": "before the first E21 run (this file is written once)",
    "checks": {
        "R1_sound_vs_attainable": "every robustness bound <= attack margin + "
            "1e-6; every box enclosure contains the 20,000-sample floor "
            "(E15's tolerance 1e-9; 1e-7 reported too)",
        "R2_band_dense": "every certified per-edge band delta_e holds on a "
            "dense re-sampling (20,001 points per edge on its domain, which "
            "covers the zero tails and the SiLU branch whenever the domain "
            "reaches them), on every build of the E10 query sets",
        "R3_grid_le_band": "the DP's grid error never exceeds the certified "
            "band of the same edge",
        "R4_builder_equiv": "the general group builder with equally spaced "
            "breakpoints and shared groups reproduces E10.build_pwa_milp's "
            "bound to 1e-9 (12 annulus queries, 6 pendulum boxes, K=4)",
        "R5_uniform_repro": "uniform re-run reproduces E15's recorded "
            "pwa-milp-K4 verdicts with 0 differences and uncapped bounds "
            "within 1e-6",
        "R6_budget": "dp-van, dp-opt, dp-opt-relu and uniform-relu use <= "
            "K*|edges| pieces and binaries; dp-opt-sh uses <= K*sum(n_in) "
            "binaries = uniform's",
        "R7_alloc": "knapsack surrogate sum S*e_grid of dp-opt <= that of "
            "dp-van on every build; ILP optimum within 1e-4 (rel.) of the "
            "exact MCK DP on every E10-set build",
        "R8_dual": "capped solves return a finite dual bound (count reported)",
        "R9_witness": "every FALSIFIED verdict carries a re-executed "
            "counterexample",
        "R10_mnist_e2e": "every MNIST query finishes within 60 s + 5 s",
    },
}


# ===================================================================== util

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


def edge_rows(layer, knots, poly, p, qs, lo, hi):
    """``(phi, lip)`` for the edges ``qs`` leaving coordinate ``p``.

    Identical construction to ``E10.edge_batch`` (zero tails through
    ``eval_piecewise_poly``, SiLU branch, Lemma-8 Lipschitz bound over the
    pieces of the extended grid meeting ``[lo, hi]``) restricted to rows qs.
    """
    qs = np.asarray(qs, int)
    pc = poly[qs, p]
    wb = layer.w_base[qs, p] if layer.use_base else None

    def phi(x):
        x = np.asarray(x, dtype=float)
        out = eval_piecewise_poly(pc, knots, x)
        if wb is not None:
            out = out + wb[:, None] * silu(x)[None, :]
        return out

    lip = np.zeros(len(qs))
    for rlo, rhi, cell in E10._regions(knots, lo, hi):
        if cell is None:
            continue
        lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                             float(knots[cell])))
    if wb is not None:
        lip = lip + np.abs(wb) * SILU_LIP
    return phi, lip


# ============================================================ Bellman's DP

def spe_matrix(F, z):
    """Single-piece grid errors: ``P[e, j1, j2]`` = max over grid points in
    ``[z_j1, z_j2]`` of ``|F_e - chord_e(j1, j2)|`` (Sec. IV, p.682)."""
    E, n = F.shape
    P = np.zeros((E, n, n))
    for j1 in range(n - 1):
        m = n - 1 - j1
        dz = z[j1 + 1:] - z[j1]
        s = (F[:, j1 + 1:] - F[:, j1:j1 + 1]) / dz              # (E, m)
        zz = z[j1:] - z[j1]                                     # (m + 1,)
        R = np.abs(F[:, None, j1:] - F[:, j1, None, None]
                   - s[:, :, None] * zz[None, None, :])         # (E, m, m+1)
        mask = np.arange(m + 1)[None, :] <= (np.arange(m)[:, None] + 1)
        P[:, j1, j1 + 1:] = np.where(mask[None], R, 0.0).max(axis=2)
    return P


def bellman(P, Q):
    """Eq. (2): ``D[q, e, j]`` = least max grid error covering
    ``[z_j, z_G]`` with at most q chords; ``arg`` the first piece's end."""
    E, n, _ = P.shape
    G = n - 1
    D = np.full((Q + 1, E, n), np.inf)
    D[:, :, G] = 0.0
    arg = np.full((Q + 1, E, n), G, dtype=np.int32)
    up = np.triu(np.ones((n, n), bool), 1)
    for q in range(1, Q + 1):
        M = np.maximum(P, D[q - 1][:, None, :])
        M = np.where(up[None], M, np.inf)
        arg[q] = M.argmin(axis=2)
        D[q] = M.min(axis=2)
        D[q][:, G] = 0.0
    return D, arg


def backtrack(arg, e, q, G):
    idx, j = [0], 0
    while j < G and q > 0:
        j = int(arg[q, e, j])
        idx.append(j)
        q -= 1
    if idx[-1] != G:                      # cannot happen (q >= 1 covers G)
        idx.append(G)
    return idx


def grid_err(F, z, idx):
    """Max grid error of the chord interpolant through grid indices idx."""
    zb = z[idx]
    out = np.zeros(F.shape[0])
    for e in range(F.shape[0]):
        out[e] = np.max(np.abs(F[e] - np.interp(z, zb, F[e, idx])))
    return out


# ================================================================ knapsack

def mck_ilp(costs, weights, B):
    """Problem 3 as a 0-1 ILP (their Sec. VII step 3), HiGHS.

    costs, weights: (N, Q).  Returns (choice index per option, objective)."""
    N, Q = costs.shape
    nv = N * Q
    c = costs.reshape(-1)
    rows, cols, vals = [], [], []
    for i in range(N):
        for q in range(Q):
            rows.append(i)
            cols.append(i * Q + q)
            vals.append(1.0)
    for i in range(N):
        for q in range(Q):
            rows.append(N)
            cols.append(i * Q + q)
            vals.append(float(weights[i, q]))
    A = sp.csc_matrix((vals, (rows, cols)), shape=(N + 1, nv))
    lb = np.r_[np.ones(N), -np.inf]
    ub = np.r_[np.ones(N), float(B)]
    res = milp(c=c, constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(nv), bounds=Bounds(0, 1),
               options=dict(time_limit=30.0))
    if res.x is None:
        raise RuntimeError(f"MCK ILP failed: status {res.status}")
    X = np.asarray(res.x).reshape(N, Q)
    ch = X.argmax(axis=1)
    return ch, float(costs[np.arange(N), ch].sum()), int(res.status)


def mck_dp(costs, weights, B):
    """Exact MCK DP (Theorem 3), for cross-checking the ILP (R7)."""
    N, Q = costs.shape
    V = np.full(B + 1, np.inf)
    V[0] = 0.0
    for i in range(N):
        new = np.full(B + 1, np.inf)
        for q in range(Q):
            w = int(weights[i, q])
            if w > B:
                continue
            cand = np.full(B + 1, np.inf)
            cand[w:] = V[:B + 1 - w] + costs[i, q]
            new = np.minimum(new, cand)
        V = new
    return float(V.min())


# ============================================ abstraction (per variant)

def _layer_domains(net, lo0, hi0):
    _, _, cache = E10.ibp_net(net, np.asarray(lo0, float),
                              np.asarray(hi0, float))
    return cache


def abstraction(net, cache, K, variant, G, check_dp=False):
    """Breakpoint groups per (layer, coordinate) for ``variant``.

    Returns ``groups[li][p]`` = list of dict(qs, idx-or-z) and meta."""
    t0 = time.perf_counter()
    L = len(net.layers)
    lam, grids, Fs, Ds, args, Ps = [], [], [], [], [], []
    Q = max(16, 2 * K)
    for li, layer in enumerate(net.layers):
        ent = cache[li]
        knots, poly = ent["knots"], ent["poly"]
        n_in, n_out = layer.n_in, layer.n_out
        lam_l = np.zeros((n_out, n_in))
        gl, fl, dl, al, pl = [], [], [], [], []
        for p in range(n_in):
            l, u = float(ent["lo"][p]), float(ent["hi"][p])
            phi, lip = edge_rows(layer, knots, poly, p, np.arange(n_out), l, u)
            lam_l[:, p] = lip
            z = np.linspace(l, u, G + 1)
            F = phi(z)
            gl.append(z)
            fl.append(F)
            if u - l <= 0:
                dl.append(None)
                al.append(None)
                pl.append(None)
                continue
            if variant == "uniform-relu":
                dl.append(None)
                al.append(None)
                pl.append(None)
                continue
            P = spe_matrix(F, z)
            pl.append(P)
            if variant in ("dp-van", "dp-opt", "dp-opt-relu"):
                D, a = bellman(P, Q if variant != "dp-van" else K)
                dl.append(D)
                al.append(a)
            else:
                dl.append(None)
                al.append(None)
        lam.append(lam_l)
        grids.append(gl)
        Fs.append(fl)
        Ds.append(dl)
        args.append(al)
        Ps.append(pl)
    # ---- sensitivities (Lemma 3 / Theorem 1), output weight vector = ones
    s_next = np.ones(net.layers[-1].n_out)
    S = [None] * L
    for li in range(L - 1, -1, -1):
        n_out, n_in = lam[li].shape
        S[li] = np.repeat(s_next[:, None], n_in, axis=1)      # S[l][q, p]
        s_next = (s_next[:, None] * lam[li]).sum(axis=0)
    t_dp = time.perf_counter() - t0

    groups = [[None] * ly.n_in for ly in net.layers]
    meta = dict(G=G, Q=Q, variant=variant, K=K, t_dp=t_dp)
    n_edges = sum(ly.n_in * ly.n_out for ly in net.layers)
    meta["n_edges"] = n_edges
    t1 = time.perf_counter()
    surrogate_van = None
    if variant == "uniform-relu":
        for li, ly in enumerate(net.layers):
            for p in range(ly.n_in):
                z = grids[li][p]
                if z[-1] <= z[0]:
                    groups[li][p] = [dict(qs=np.arange(ly.n_out),
                                          z=np.array([z[0]] * 2))]
                    continue
                zu = np.linspace(z[0], z[-1], K + 1)
                groups[li][p] = [dict(qs=np.array([q]), z=zu)
                                 for q in range(ly.n_out)]
    elif variant == "dp-van":
        sur = 0.0
        for li, ly in enumerate(net.layers):
            for p in range(ly.n_in):
                G_ = G
                if Ds[li][p] is None:
                    groups[li][p] = [dict(qs=np.arange(ly.n_out),
                                          z=np.array([grids[li][p][0]] * 2))]
                    continue
                gs = []
                for q in range(ly.n_out):
                    idx = backtrack(args[li][p], q, K, G_)
                    gs.append(dict(qs=np.array([q]), z=grids[li][p][idx],
                                   e_grid=float(Ds[li][p][K, q, 0])))
                    sur += S[li][q, p] * Ds[li][p][K, q, 0]
                groups[li][p] = gs
        meta["surrogate"] = sur
    elif variant in ("dp-opt", "dp-opt-relu"):
        opts, costs = [], []
        for li, ly in enumerate(net.layers):
            for p in range(ly.n_in):
                for q in range(ly.n_out):
                    opts.append((li, p, q))
                    if Ds[li][p] is None:
                        costs.append(np.r_[0.0, np.full(Q - 1, 1e6)])
                    else:
                        costs.append(S[li][q, p] * Ds[li][p][1:, q, 0])
        costs = np.asarray(costs)
        weights = np.tile(np.arange(1, Q + 1, dtype=float), (len(opts), 1))
        B = K * n_edges
        ch, obj, st = mck_ilp(costs, weights, B)
        meta.update(budget=B, ilp_obj=obj, ilp_status=st)
        if check_dp:
            meta["dp_obj"] = mck_dp(costs, weights.astype(int), B)
        # dp-van's surrogate at the same breakpoints table
        sv = 0.0
        for (li, p, q) in opts:
            if Ds[li][p] is not None and K <= Q:
                sv += S[li][q, p] * Ds[li][p][K, q, 0]
        surrogate_van = sv
        meta["surrogate"] = obj
        meta["surrogate_van"] = surrogate_van
        for li, ly in enumerate(net.layers):
            for p in range(ly.n_in):
                groups[li][p] = []
        for (li, p, q), k in zip(opts, ch):
            k = int(k) + 1
            if Ds[li][p] is None:
                groups[li][p].append(dict(qs=np.array([q]),
                                          z=np.array([grids[li][p][0]] * 2)))
                continue
            idx = backtrack(args[li][p], q, k, G)
            groups[li][p].append(dict(qs=np.array([q]), z=grids[li][p][idx],
                                      e_grid=float(Ds[li][p][k, q, 0])))
    elif variant == "dp-opt-sh":
        # shared breakpoints per coordinate: weighted min-max DP
        opts, costs, tabs = [], [], []
        for li, ly in enumerate(net.layers):
            for p in range(ly.n_in):
                opts.append((li, p))
                if Ps[li][p] is None:
                    costs.append(np.r_[0.0, np.full(Q - 1, 1e6)])
                    tabs.append(None)
                    continue
                w = S[li][:, p]
                Psh = (w[:, None, None] * Ps[li][p]).max(axis=0)[None]
                D, a = bellman(Psh, Q)
                z, F = grids[li][p], Fs[li][p]
                cq, tq = [], []
                for k in range(1, Q + 1):
                    idx = backtrack(a, 0, k, G)
                    eg = grid_err(F, z, idx)
                    cq.append(float((w * eg).sum()))
                    tq.append((idx, eg))
                costs.append(np.asarray(cq))
                tabs.append(tq)
        costs = np.asarray(costs)
        weights = np.tile(np.arange(1, Q + 1, dtype=float), (len(opts), 1))
        B = K * sum(ly.n_in for ly in net.layers)
        ch, obj, st = mck_ilp(costs, weights, B)
        meta.update(budget=B, ilp_obj=obj, ilp_status=st, surrogate=obj)
        if check_dp:
            meta["dp_obj"] = mck_dp(costs, weights.astype(int), B)
        for (li, p), k, tq in zip(opts, ch, tabs):
            ly = net.layers[li]
            if tq is None:
                groups[li][p] = [dict(qs=np.arange(ly.n_out),
                                      z=np.array([grids[li][p][0]] * 2))]
                continue
            idx, eg = tq[int(k)]
            groups[li][p] = [dict(qs=np.arange(ly.n_out),
                                  z=grids[li][p][idx], e_grid_vec=eg)]
    else:
        raise KeyError(variant)
    meta["t_alloc"] = time.perf_counter() - t1
    return groups, meta, S


def uniform_groups(net, cache, K):
    """E10's uniform abstraction expressed as groups (for R4 only)."""
    groups = []
    for li, ly in enumerate(net.layers):
        ent = cache[li]
        gl = []
        for p in range(ly.n_in):
            l, u = float(ent["lo"][p]), float(ent["hi"][p])
            gl.append([dict(qs=np.arange(ly.n_out),
                            z=np.linspace(l, u, K + 1))])
        groups.append(gl)
    return groups


# ========================================================== certification

def certify_groups(net, cache, groups):
    """Chord interpolant + certified per-edge band delta (max over pieces).

    Every piece's residual is bounded by ``certified_range`` (the Lemma-8
    Lipschitz-sampling certificate kanverify uses) on the true edge function,
    which includes the zero tails beyond the extended grid and the SiLU
    branch; the Lipschitz constant of the residual is the edge's bound on the
    piece plus |slope|."""
    for li, ly in enumerate(net.layers):
        ent = cache[li]
        knots, poly = ent["knots"], ent["poly"]
        for p in range(ly.n_in):
            l, u = float(ent["lo"][p]), float(ent["hi"][p])
            for g in groups[li][p]:
                qs, z = g["qs"], np.asarray(g["z"], float)
                phi, _ = edge_rows(ly, knots, poly, p, qs, l, u)
                V = phi(z)
                dz = z[1:] - z[:-1]
                with np.errstate(divide="ignore", invalid="ignore"):
                    a = np.where(dz[None, :] > 0.0,
                                 (V[:, 1:] - V[:, :-1])
                                 / np.where(dz > 0, dz, 1.0), 0.0)
                b = V[:, :-1] - a * z[:-1]
                delta = np.zeros(len(qs))
                for i in range(len(z) - 1):
                    if dz[i] <= 0.0:
                        if len(z) == 2:          # degenerate domain
                            delta = np.zeros(len(qs))
                        continue
                    _, lip_i = edge_rows(ly, knots, poly, p, qs, z[i],
                                         z[i + 1])
                    ai, bi = a[:, i], b[:, i]

                    def res(x, ai=ai, bi=bi):
                        x = np.asarray(x, dtype=float)
                        return phi(x) - (ai[:, None] * x[None, :]
                                         + bi[:, None])

                    rlo, rhi = certified_range(res, lip_i + np.abs(ai),
                                               z[i], z[i + 1])
                    delta = np.maximum(delta,
                                       np.maximum(np.abs(rlo), np.abs(rhi)))
                g.update(a=a, b=b, delta=delta, V=V)
    return groups


# ================================================================ MILP

def build_groups_milp(net, cache, groups, enc="select"):
    """MILP over the certified groups.  ``enc='select'`` is E10's piece-
    selection big-M encoding (one binary per piece, exactly one active);
    ``enc='relu'`` is Schwartz et al.'s App. C ReLU-sum encoding (one binary
    per ReLU term, one bounded error variable per edge, eliminated)."""
    lo0, hi0 = cache[0]["lo"], cache[0]["hi"]
    n0 = net.layers[0].n_in
    blo, bhi = list(lo0), list(hi0)
    integ = [0] * n0
    rows, cols, vals, rl, ru = [], [], [], [], []
    nrow = 0
    xin_off = 0
    n_bin = 0
    n_pieces = 0
    deltas = []

    def add(entries, lo_r, hi_r):
        nonlocal nrow
        for c_, v_ in entries:
            rows.append(nrow)
            cols.append(c_)
            vals.append(v_)
        rl.append(lo_r)
        ru.append(hi_r)
        nrow += 1

    def newvars(lo_list, hi_list, is_int):
        off = len(blo)
        blo.extend(lo_list)
        bhi.extend(hi_list)
        integ.extend([1 if is_int else 0] * len(lo_list))
        return off

    for li, ly in enumerate(net.layers):
        ent = cache[li]
        lo, hi = ent["lo"], ent["hi"]
        e_lo, e_hi = ent["e_lo"], ent["e_hi"]
        n_in, n_out = ly.n_in, ly.n_out
        y_off = newvars(list(e_lo.reshape(-1)), list(e_hi.reshape(-1)), False)
        # binaries are allocated group by group (E10 layout for shared groups)
        bin_offs = {}
        if enc == "select":
            for p in range(n_in):
                for gi, g in enumerate(groups[li][p]):
                    k = len(g["z"]) - 1
                    if k >= 2:
                        bin_offs[(p, gi)] = newvars([0.0] * k, [1.0] * k, True)
                        n_bin += k
        xout_off = newvars(list(ent["out_lo"]), list(ent["out_hi"]), False)
        delta_all = np.zeros((n_out, n_in))
        for p in range(n_in):
            l, u = float(lo[p]), float(hi[p])
            xp = xin_off + p
            amax = max(abs(l), abs(u))
            for gi, g in enumerate(groups[li][p]):
                qs, z, a, b, dl = g["qs"], g["z"], g["a"], g["b"], g["delta"]
                delta_all[qs, p] = dl
                k = len(z) - 1
                n_pieces += k * len(qs)
                if enc == "select" and k >= 2:
                    boff = bin_offs[(p, gi)]
                    add([(boff + i, 1.0) for i in range(k)], 1.0, 1.0)
                    for i in range(k):
                        bv = boff + i
                        m_lo = (z[i] - l) + 1.0
                        add([(xp, 1.0), (bv, -m_lo)], z[i] - m_lo, np.inf)
                        m_hi = (u - z[i + 1]) + 1.0
                        add([(xp, 1.0), (bv, m_hi)], -np.inf, z[i + 1] + m_hi)
                        for r, q in enumerate(qs):
                            aq, bq, dq = a[r, i], b[r, i], dl[r]
                            emax = max(abs(e_lo[q, p]), abs(e_hi[q, p]))
                            m_e = abs(aq) * amax + abs(bq) + dq + emax + 1.0
                            yv = y_off + q * n_in + p
                            add([(yv, 1.0), (xp, -aq), (bv, m_e)],
                                -np.inf, bq + dq + m_e)
                            add([(yv, 1.0), (xp, -aq), (bv, -m_e)],
                                bq - dq - m_e, np.inf)
                elif k <= 1:
                    # one affine piece (or a degenerate domain)
                    for r, q in enumerate(qs):
                        yv = y_off + q * n_in + p
                        if k >= 1 and z[-1] > z[0]:
                            add([(yv, 1.0), (xp, -a[r, 0])],
                                b[r, 0] - dl[r], b[r, 0] + dl[r])
                        else:
                            v0 = float(g["V"][r, 0])
                            add([(yv, 1.0)], v0 - dl[r], v0 + dl[r])
                else:                                   # enc == 'relu'
                    # Theorem 4: psi(x) = y1 - m0 RLu(z1-x) + m1 RLu(x-z1)
                    #                     + sum_{j>=2} (m_j - m_{j-1}) RLu(x-z_j)
                    assert len(qs) == 1
                    r, q = 0, int(qs[0])
                    zz = z[1:-1]                        # k-1 interior bps
                    m = a[r]                            # k slopes
                    y1 = float(g["V"][r, 1])            # value at z_1
                    terms = []                          # (sign s=+-1, z, coef)
                    terms.append((-1.0, zz[0], -m[0]))  # RLu(z1 - x)
                    terms.append((+1.0, zz[0], m[1]))
                    for j in range(1, k - 1):
                        terms.append((+1.0, zz[j], m[j + 1] - m[j]))
                    t_off = len(blo)
                    s_rng = []
                    for (sg, zj, _) in terms:
                        s_lo = (zj - u) if sg < 0 else (l - zj)
                        s_hi = (zj - l) if sg < 0 else (u - zj)
                        s_rng.append((s_lo, s_hi))
                    newvars([0.0] * len(terms),
                            [max(sh, 0.0) for (_, sh) in s_rng], False)
                    w_off = newvars([0.0] * len(terms), [1.0] * len(terms),
                                    True)
                    n_bin += len(terms)
                    for ti, ((sg, zj, _), (s_lo, s_hi)) in enumerate(
                            zip(terms, s_rng)):
                        tv, wv = t_off + ti, w_off + ti
                        # s = sg * (x - zj)
                        # t >= s
                        add([(tv, 1.0), (xp, -sg)], -sg * zj, np.inf)
                        # t <= s - s_lo (1 - w)
                        add([(tv, 1.0), (xp, -sg), (wv, -s_lo)],
                            -np.inf, -sg * zj - s_lo)
                        # t <= s_hi w
                        add([(tv, 1.0), (wv, -s_hi)], -np.inf, 0.0)
                    yv = y_off + q * n_in + p
                    ent_ = [(yv, 1.0)] + [(t_off + ti, -cf)
                                          for ti, (_, _, cf) in
                                          enumerate(terms)]
                    add(ent_, y1 - dl[r], y1 + dl[r])
        for q in range(n_out):
            add([(xout_off + q, 1.0)]
                + [(y_off + q * n_in + p, -1.0) for p in range(n_in)],
                0.0, 0.0)
        deltas.append(delta_all)
        xin_off = xout_off
    A = sp.csc_matrix((np.asarray(vals), (np.asarray(rows), np.asarray(cols))),
                      shape=(nrow, len(blo)))
    return dict(A=A, rl=np.asarray(rl), ru=np.asarray(ru),
                blo=np.asarray(blo), bhi=np.asarray(bhi),
                integ=np.asarray(integ), n_var=len(blo), n_row=nrow,
                nnz=A.nnz, n_bin=n_bin, n_pieces=n_pieces, out_off=xin_off,
                n_out=net.layers[-1].n_out, n_in0=n0, delta=deltas,
                cache=cache)


# ============================================================ the builder

_LAST = {}


def band_stats(net, deltas, S=None):
    d = np.concatenate([x.reshape(-1) for x in deltas])
    out = dict(delta_mean=float(d.mean()), delta_max=float(d.max()),
               delta_median=float(np.median(d)))
    if S is not None:
        out["band_surrogate"] = float(sum((s * x).sum()
                                          for s, x in zip(S, deltas)))
    return out


def build(net, lo, hi, K, variant, G=G_SMALL, check=False):
    """Any variant -> MILP dict in E10's format; meta in ``_LAST``."""
    t0 = time.perf_counter()
    if variant == "uniform":
        bd = _ORIG_BUILD(net, lo, hi, K)
        n_edges = sum(ly.n_in * ly.n_out for ly in net.layers)
        meta = dict(variant="uniform", K=K, n_bin=int(bd["n_bin"]),
                    n_pieces=int(K * n_edges), n_edges=n_edges,
                    n_bin_naive=int(bd["n_bin_naive"]))
        S = None
    else:
        cache = _layer_domains(net, lo, hi)
        groups, meta, S = abstraction(net, cache, K, variant, G,
                                      check_dp=check)
        t1 = time.perf_counter()
        certify_groups(net, cache, groups)
        meta["t_cert"] = time.perf_counter() - t1
        enc = "relu" if variant.endswith("-relu") else "select"
        bd = build_groups_milp(net, cache, groups, enc=enc)
        bd["groups"] = groups
        bd["enc"] = enc                     # selects the MIP tolerance
        meta.update(n_bin=int(bd["n_bin"]), n_pieces=int(bd["n_pieces"]))
        # R3: grid error <= certified band
        worst = 0.0
        for li, ly in enumerate(net.layers):
            for p in range(ly.n_in):
                for g in groups[li][p]:
                    if "e_grid" in g:
                        worst = max(worst, g["e_grid"] - float(g["delta"][0]))
                    if "e_grid_vec" in g:
                        worst = max(worst, float(np.max(g["e_grid_vec"]
                                                        - g["delta"])))
        meta["grid_minus_band_max"] = worst
    meta.update(band_stats(net, bd["delta"], S))
    if S is None:
        # uniform: evaluate its band surrogate with the same sensitivities
        cache = bd["cache"]
        _, _, S_u = _sens_only(net, cache)
        meta["band_surrogate"] = float(sum((s * x).sum()
                                           for s, x in zip(S_u, bd["delta"])))
    meta["t_build"] = time.perf_counter() - t0
    meta["n_var"], meta["n_row"] = int(bd["n_var"]), int(bd["n_row"])
    _LAST.clear()
    _LAST.update(meta=meta, bd=bd)
    return bd


def _sens_only(net, cache):
    lam = []
    for li, ly in enumerate(net.layers):
        ent = cache[li]
        lam_l = np.zeros((ly.n_out, ly.n_in))
        for p in range(ly.n_in):
            _, lip = edge_rows(ly, ent["knots"], ent["poly"], p,
                               np.arange(ly.n_out), float(ent["lo"][p]),
                               float(ent["hi"][p]))
            lam_l[:, p] = lip
        lam.append(lam_l)
    s_next = np.ones(net.layers[-1].n_out)
    S = [None] * len(lam)
    for li in range(len(lam) - 1, -1, -1):
        S[li] = np.repeat(s_next[:, None], lam[li].shape[1], axis=1)
        s_next = (s_next[:, None] * lam[li]).sum(axis=0)
    return None, None, S


def dense_band_check(net, bd, n=20001):
    """R2: re-sample every edge densely on its domain; worst excess."""
    worst, n_tail = -np.inf, 0
    cache = bd["cache"]
    for li, ly in enumerate(net.layers):
        ent = cache[li]
        knots, poly = ent["knots"], ent["poly"]
        for p in range(ly.n_in):
            l, u = float(ent["lo"][p]), float(ent["hi"][p])
            if l < knots[0] or u > knots[-1]:
                n_tail += 1
            x = np.linspace(l, u, n)
            for g in bd["groups"][li][p]:
                z = np.asarray(g["z"])
                phi, _ = edge_rows(ly, knots, poly, p, g["qs"], l, u)
                Y = phi(x)
                for r in range(len(g["qs"])):
                    if z[-1] <= z[0]:
                        ps = np.full_like(x, g["V"][r, 0])
                    else:
                        ps = np.interp(x, z, g["V"][r])
                    worst = max(worst, float(np.max(np.abs(Y[r] - ps)
                                                    - g["delta"][r])))
    return worst, n_tail


# ============================================================ query runs

_REC = {}


def _recorded():
    """E15 / E19 rows keyed by (instance, qid, member)."""
    if _REC:
        return _REC
    d = json.loads((RES / "e15_matrix.json").read_text())
    for r in d["rows"]:
        if r["kind"] in ("query", "box"):
            _REC[(r["instance"], r["qid"], r["member"])] = r
    d = json.loads((RES / "e19_native_crown.json").read_text())
    for r in d["rows"]:
        if r["kind"] in ("query", "box") and r.get("member"):
            _REC[(r["instance"], r["qid"], "e19:" + r["member"])] = r
    return _REC


def _meta(meta):
    return {k: _f(v) for k, v in meta.items()
            if k not in ("K", "variant") and not isinstance(v, (list, dict,
                                                               str))}


# Every E21 verification MILP runs with HiGHS presolve OFF and its MIP
# feasibility tolerance at 1e-9 (default 1e-6).  HiGHS 1.8 returned
# "optimal" bounds above feasible values (a) with presolve on: free-column
# substitution on near-constant edges (wdbc p28@0.01 dp-opt-relu-K4,
# 11.2709 > attained 11.1786; at tolerance 1e-9 five other wdbc
# dp-opt-relu queries fail instead), and (b) with presolve off at 1e-6:
# branch-and-bound pruning through big-M rows with slopes ~1e-3 on narrow
# DP pieces (cs5b-tab4 p39@0.02 dp-opt-K4, 20.5007 > attained 20.3153).
# Presolve off at 1e-9 is sound on all of them.  scipy.optimize.milp also
# drops the MIP dual bound when the node limit stops a solve before any
# incumbent (R8); calling SciPy's own HiGHS build through its core keeps it.
# Amendment 2026-11-09: on the ReLU-sum encoding 1e-9 is itself unsound
# (bounds above lifted feasible points, from the root on; annulus p37@0.2
# dp-opt-relu-K8 43.00 vs feasible -43.30), 1e-6 is sound there, so the
# tolerance is chosen per encoding (bd["enc"], set by ``build``).
PRESOLVE = "off"
MIP_FEASTOL = 1e-9         # piece-selection big-M encoding
MIP_FEASTOL_RELU = 1e-6    # ReLU-sum encoding (HiGHS default)


def _highs_milp(c, bd, node_limit=None, time_limit=None):
    """min c.x over ``bd`` with SciPy's bundled HiGHS (the build milp runs),
    MIP feasibility tolerance MIP_FEASTOL (MIP_FEASTOL_RELU for the ReLU-sum
    encoding, bd["enc"] == "relu").  Returns the fields kanverify's
    milp_dual_bound and the callers read; the MIP dual bound is kept on
    every stop."""
    A = sp.csc_matrix(bd["A"])
    m, n = A.shape
    lp = _HC.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
    lp.a_matrix_.format_ = _HC.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_ = A.indptr, A.indices
    lp.a_matrix_.value_ = A.data
    lp.col_cost_ = np.asarray(c, float)
    lp.col_lower_, lp.col_upper_ = bd["blo"], bd["bhi"]
    lp.row_lower_, lp.row_upper_ = bd["rl"], bd["ru"]
    lp.integrality_ = [_HC.HighsVarType(int(v)) for v in bd["integ"]]
    h, o = _HC._Highs(), _HC.HighsOptions()
    o.output_flag, o.presolve = False, PRESOLVE
    o.mip_feasibility_tolerance = (MIP_FEASTOL_RELU if bd.get("enc") == "relu"
                                   else MIP_FEASTOL)
    if node_limit is not None:
        o.mip_max_nodes = int(node_limit)
    if time_limit is not None:
        o.time_limit = float(time_limit)
    h.passOptions(o)
    h.passModel(lp)
    h.run()
    ms, info = h.getModelStatus(), h.getInfo()
    st, msg = _highs_to_scipy_status_message(ms, h.modelStatusToString(ms))
    feas = int(info.primal_solution_status) == 2         # a feasible point
    return OptimizeResult(
        status=st, message=msg, success=(st == 0),
        x=np.asarray(h.getSolution().col_value) if feas else None,
        fun=float(info.objective_function_value) if feas else None,
        mip_dual_bound=float(info.mip_dual_bound),
        mip_node_count=int(info.mip_node_count))


def _solve_small(bd, c, sense, n_in):
    """E15._pwa_solve (same limits, same fail-closed dual-bound rule) on
    ``_highs_milp``."""
    t0 = time.perf_counter()
    lim = (dict(node_limit=E15.PWA_NODE_LIMIT, time_limit=E15.PWA_TIME_SAFETY)
           if n_in >= 10 else dict(time_limit=E15.PWA_TIME_SMALL))
    res = _highs_milp(sense * np.asarray(c, float), bd, **lim)
    db = milp_dual_bound(res, "E21.pwa")
    ok = db is not None and np.isfinite(db)
    return dict(bound=(float(sense) * float(db)) if ok else None,
                x=res.x, status=int(res.status), capped=bool(res.status != 0),
                nodes=res.mip_node_count, secs=time.perf_counter() - t0)


def _pwa_solve(bd, c, sense, n_in, time_limit=None):
    if time_limit is None:
        return _solve_small(bd, c, sense, n_in)
    t0 = time.perf_counter()
    res = _highs_milp(sense * np.asarray(c, float), bd,
                      time_limit=max(float(time_limit), 0.5))
    db = milp_dual_bound(res, "E21.pwa784")
    ok = db is not None and np.isfinite(db)
    return dict(bound=(float(sense) * float(db)) if ok else None,
                x=None if res.x is None else np.asarray(res.x, float),
                status=int(res.status), capped=bool(res.status != 0),
                nodes=getattr(res, "mip_node_count", None),
                secs=time.perf_counter() - t0)


def run_robust(task):
    name, qis, variant, K = task["name"], task["q"], task["variant"], task["K"]
    net, spec, arrays, _ = E15._load(name)
    allq = BV.robust_queries(spec, arrays)
    rec = _recorded()
    out = []
    for qi in qis:
        q = allq[qi]
        x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
        att = rec[(name, q["qid"], "attack")]
        am = float(att["attack_margin"])
        t0 = time.perf_counter()
        bd = build(net, lo, hi, K, variant, check=task.get("check", False))
        meta = dict(_LAST["meta"])
        best, bx, capped, nodes, n_solve, nofin = np.inf, None, 0, 0, 0, 0
        for j in range(net.widths[-1]):
            if j == label:
                continue
            r = _solve_small(bd, E10.milp_margin(bd, label, j), 1,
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
        v, src, ok = E15._robust_verdict(net, best, bx, lo, hi, label, None,
                                         None, "pwa-argmin")
        if v == "UNKNOWN" and att.get("attack_witness"):
            v, src, ok = "FALSIFIED", "attack", True
        row = dict(kind="query", instance=name, group=BV.group_of(name),
                   qid=q["qid"], pos=q["pos"], eps=float(eps), label=int(label),
                   variant=variant, K=K, member=f"{variant}-K{K}",
                   bound=_f(best), verdict=v, witness_source=src,
                   cex_confirmed=ok, secs=_f(secs), n_solves=n_solve,
                   n_capped=capped, n_no_dual=nofin, mip_nodes=nodes,
                   attack_margin=am, attack_witness=bool(att["attack_witness"]),
                   sound=bool(best is None or best <= am + TOL_SOUND),
                   node_limit=(E15.PWA_NODE_LIMIT if net.widths[0] >= 10
                               else None),
                   e10_set=(name in E10_SETS and q["eps"] in (0.05, 0.1, 0.2)
                            and q["pos"] < 40),
                   **_meta(meta))
        if task.get("dense"):
            w, nt = dense_band_check(net, bd) if variant != "uniform" else \
                (None, None)
            row.update(dense_excess=_f(w), n_coord_in_tail=nt)
        out.append(row)
    return out


def run_box(task):
    name, qis, variant, K = task["name"], task["q"], task["variant"], task["K"]
    out = []
    E15.K_PWA = K
    e15_solve, E15._pwa_solve = E15._pwa_solve, _solve_small
    E10.build_pwa_milp = (lambda net, lo, hi, K_, _v=variant:
                          build(net, lo, hi, K_, _v,
                                check=task.get("check", False)))
    try:
        net = E15._load(name)[0]
        for bi in qis:
            rows = E15.run_boxes(dict(name=name, q=[bi],
                                      members=["pwa-milp-K4"]))
            meta = dict(_LAST["meta"])
            for r in rows:
                if r["member"] != "pwa-milp-K4":
                    continue
                r = dict(r, variant=variant, K=K, member=f"{variant}-K{K}",
                         e10_set=(name in E10_SETS),
                         **_meta(meta))
                if task.get("dense") and variant != "uniform":
                    w, nt = dense_band_check(net, _LAST["bd"])
                    r.update(dense_excess=_f(w), n_coord_in_tail=nt)
                out.append(r)
    finally:
        E10.build_pwa_milp = _ORIG_BUILD
        E15.K_PWA = 4
        E15._pwa_solve = e15_solve
    return out


def run_equiv(task):
    """R4: group builder with uniform breakpoints == E10's builder."""
    out = []
    for name, kind, qis in task["items"]:
        net, spec, arrays, _ = E15._load(name)
        if kind == "robust":
            qq = BV.robust_queries(spec, arrays)
            items = [(qq[i]["qid"], qq[i]["lo"], qq[i]["hi"], qq[i]["label"])
                     for i in qis]
        else:
            bx = BV.box_queries(spec)
            items = [(bx[i]["qid"], bx[i]["lo"], bx[i]["hi"], None)
                     for i in qis]
        for qid, lo, hi, label in items:
            bu = _ORIG_BUILD(net, lo, hi, 4)
            cache = _layer_domains(net, lo, hi)
            gr = certify_groups(net, cache, uniform_groups(net, cache, 4))
            bg = build_groups_milp(net, cache, gr)
            c_u = (E10.milp_margin(bu, label, 1 - label) if label is not None
                   else E10.milp_out(bu, 0))
            c_g = (E10.milp_margin(bg, label, 1 - label) if label is not None
                   else E10.milp_out(bg, 0))
            ru = E10.solve_pwa(bu, c_u)
            rg = E10.solve_pwa(bg, c_g)
            same_A = (bu["A"].shape == bg["A"].shape
                      and abs(bu["A"] - bg["A"]).max() == 0.0)
            out.append(dict(kind="equiv", instance=name, qid=qid,
                            bound_e10=ru["bound"], bound_groups=rg["bound"],
                            diff=abs(ru["bound"] - rg["bound"]),
                            same_matrix=bool(same_A)))
    return out


def run_mnist(task):
    """784-input degree-3 network, 60 s end-to-end per query."""
    name, qis, variant, K = task["name"], task["q"], task["variant"], task["K"]
    net, spec, arrays, _ = E15._load(name)
    allq = BV.robust_queries(spec, arrays)
    rec = _recorded()
    out = []
    for qi in qis:
        q = allq[qi]
        lo, hi, label = q["lo"], q["hi"], q["label"]
        att = rec[(name, q["qid"], "attack")]
        am = float(att["attack_margin"])
        t0 = time.perf_counter()
        bd = build(net, lo, hi, K, variant, G=G_784)
        meta = dict(_LAST["meta"])
        t_build = time.perf_counter() - t0
        z0 = net.forward(q["x0"][None, :])[0].copy()
        z0[label] = np.inf
        rivals = [int(j) for j in np.argsort(-z0) if j != label]
        best, bx, n_done, capped, why = np.inf, None, 0, 0, None
        over = 0.0      # largest overrun of an earlier solve past its limit
        for k_, j in enumerate(rivals):
            rem = MNIST_E2E - MNIST_MARGIN - (time.perf_counter() - t0)
            # with presolve off HiGHS does not stop before the root of the
            # 784-input MILP is processed (~8-24 s, whatever the time
            # limit), so a solve can overrun its limit; start the next one
            # only if the time left exceeds 0.5 s + the largest overrun so
            # far (amendment 2026-11-09; the previous rule, rem <= duration
            # of the last solve, skipped the last pair whenever every solve
            # used its full slice)
            if rem <= 0.5 + over:
                why = "e2e limit reached before all class pairs"
                break
            tl = rem / (len(rivals) - k_)
            ts = time.perf_counter()
            r = _pwa_solve(bd, E10.milp_margin(bd, label, j), 1, 784,
                           time_limit=tl)
            over = max(over, time.perf_counter() - ts - max(tl, 0.5))
            n_done += 1
            capped += int(r["capped"])
            if r["bound"] is None:
                why = "a solve returned no finite dual bound"
                best = None
                break
            if r["bound"] < best:
                best = r["bound"]
                bx = None if r["x"] is None else r["x"][:784]
            if best <= 0:
                break
        secs = time.perf_counter() - t0
        complete = n_done == len(rivals) and best is not None
        bnd = best if complete else (best if (best is not None and best <= 0)
                                      else None)
        v, src, ok = E15._robust_verdict(net, bnd if complete else
                                         (bnd if bnd is not None else None),
                                         bx, lo, hi, label, None, None,
                                         "pwa-argmin")
        if v == "ROBUST" and not complete:
            v = "UNKNOWN"
        if v == "UNKNOWN" and att.get("attack_witness"):
            v, src, ok = "FALSIFIED", "attack", True
        out.append(dict(kind="query", instance=name, group="mnist-d1",
                        qid=q["qid"], pos=q["pos"], eps=float(q["eps"]),
                        eps255=q["eps255"], label=int(label), variant=variant,
                        K=K, member=f"{variant}-K{K}{MNIST_SUFFIX}",
                        bound=_f(bnd), partial_min_bound=_f(best),
                        verdict=v, witness_source=src, cex_confirmed=ok,
                        secs=_f(secs), secs_build=_f(t_build),
                        n_pairs_done=n_done, n_pairs=len(rivals),
                        n_capped=capped, incomplete_reason=why,
                        attack_margin=am,
                        attack_witness=bool(att["attack_witness"]),
                        sound=bool(bnd is None or bnd <= am + TOL_SOUND),
                        e2e_limit=MNIST_E2E, internal_margin=MNIST_MARGIN,
                        **_meta(meta)))
    return out


def _dispatch(task):
    fn = dict(robust=run_robust, box=run_box, equiv=run_equiv,
              mnist=run_mnist)[task["kind"]]
    t0 = time.perf_counter()
    rows = fn(task)
    return task["key"], rows, time.perf_counter() - t0


# ============================================================== stages

def _chunks(seq, k):
    return [list(seq[i:i + k]) for i in range(0, len(seq), k)]


def _n_robust(name):
    net, spec, arrays, _ = E15._load(name)
    return BV.robust_queries(spec, arrays)


def _n_box(name):
    net, spec, arrays, _ = E15._load(name)
    return BV.box_queries(spec)


def e10_qis(name):
    """Indices into the released query list of E10's B1/B2/B3 queries."""
    if name == "e1-annulus-cubic":
        qq = _n_robust(name)
        return [i for i, q in enumerate(qq)
                if q["pos"] < 40 and q["eps"] in (0.05, 0.1, 0.2)]
    return list(range(len(_n_box(name))))


def tasks_e10():
    T = []
    for name in E10_SETS:
        kind = "robust" if name == "e1-annulus-cubic" else "box"
        qis = e10_qis(name)
        for K in K_VALUES:
            for v in VARIANTS:
                for ch in _chunks(qis, 20 if kind == "robust" else 36):
                    T.append(dict(kind=kind, name=name, q=ch, variant=v, K=K,
                                  check=True, dense=True,
                                  key=f"e10|{name}|{v}|K{K}|{ch[0]}"))
    return T


def tasks_t2():
    T = []
    e10 = {n: set(e10_qis(n)) for n in E10_SETS}
    for name in T2_ROBUST:
        qq = _n_robust(name)
        qis = [i for i in range(len(qq)) if i not in e10.get(name, set())]
        for v in T2_VARIANTS:
            for ch in _chunks(qis, 25):
                T.append(dict(kind="robust", name=name, q=ch, variant=v, K=4,
                              dense=True,
                              key=f"t2|{name}|{v}|K4|{ch[0]}"))
    for name in T2_BOX:
        if name in E10_SETS:
            continue
        qis = list(range(len(_n_box(name))))
        for v in T2_VARIANTS:
            T.append(dict(kind="box", name=name, q=qis, variant=v, K=4,
                          dense=True,
                          key=f"t2|{name}|{v}|K4|0"))
    return T


def tasks_uci():
    T = []
    for name in T2_UCI:
        qq = _n_robust(name)
        allq = list(range(len(qq)))
        sub = allq[::UCI_SUB]
        # uniform on all queries (2026-11-09) so that Table 2's PWA-MILP
        # UCI entry can be regenerated with the fixed solver interface
        for v, qis in (("dp-opt-relu", allq), ("uniform-relu", allq),
                       ("uniform", allq), ("dp-opt-sh", sub), ("dp-opt", sub)):
            for ch in _chunks(qis, 8):
                T.append(dict(kind="robust", name=name, q=ch, variant=v, K=4,
                              dense=True,
                              key=f"uci|{name}|{v}|K4|{ch[0]}"))
    # longest first: drybean, then wdbc, magic
    order = {"drybean-cubic": 0, "wdbc-cubic": 1, "magic-cubic": 2}
    T.sort(key=lambda t: order[t["name"]])
    return T


def mnist_qis():
    qq = _n_robust("mnist-d1-cubic")
    # 16 queries: 4 images x the 4 radii, images at positions spread evenly
    pos = sorted({q["pos"] for q in qq})
    pick = set(pos[::max(1, len(pos) // 4)][:4])
    return [i for i, q in enumerate(qq) if q["pos"] in pick][:MNIST_N]


def tasks_mnist():
    T = []
    qis = mnist_qis()
    for K in (2, 4):
        for v in ("uniform", "uniform-relu", "dp-opt-relu"):
            for ch in _chunks(qis, 4):
                T.append(dict(kind="mnist", name="mnist-d1-cubic", q=ch,
                              variant=v, K=K,
                              key=f"mnist{MNIST_SUFFIX}|{v}|K{K}|{ch[0]}"))
    return T


def tasks_equiv():
    return [dict(kind="equiv", key="equiv|0",
                 items=[("e1-annulus-cubic", "robust", e10_qis(
                     "e1-annulus-cubic")[:12]),
                        ("cs1-barrier-cubic", "box", list(range(6)))])]


def _done_keys():
    if not ROWS_PATH.exists():
        return set()
    keys = set()
    for line in ROWS_PATH.read_text().splitlines():
        if line.strip():
            keys.add(json.loads(line)["task_key"])
    return keys


def run_tasks(tasks, label):
    done = _done_keys()
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[e21] {label}: {len(todo)} of {len(tasks)} tasks to run",
          flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(_dispatch, t): t for t in todo}
        n = 0
        for fu in as_completed(futs):
            key, rows, secs = fu.result()
            n += 1
            with ROWS_PATH.open("a") as fh:
                fh.write(json.dumps(dict(task_key=key, secs=secs,
                                         rows=rows)) + "\n")
            print(f"[e21] {label} {n}/{len(todo)} {key} {secs:.1f}s "
                  f"(wall {(time.perf_counter() - t0) / 60:.1f} min)",
                  flush=True)


def write_prereg():
    if PREREG_PATH.exists():
        return
    PREREG_PATH.write_text(json.dumps(dict(PREREG, written=time.strftime(
        "%Y-%m-%d %H:%M:%S")), indent=1))


# ============================================================ aggregate

def load_rows():
    rows = []
    for line in ROWS_PATH.read_text().splitlines():
        if line.strip():
            rows.extend(json.loads(line)["rows"])
    return rows


PROVED = ("ROBUST", "PROVED")


def ceilings():
    """# and pooled F per instance from E15 (+ E19 witnesses)."""
    rec = _recorded()
    F = {}
    for (inst, qid, mem), r in rec.items():
        if r.get("verdict") == "FALSIFIED" and r.get("cex_confirmed"):
            F.setdefault(inst, set()).add(qid)
    return F


def agg(rows, inst_filter, qid_filter=None):
    """Per (member) counts and stats on the filtered rows."""
    out = {}
    for r in rows:
        if r.get("kind") not in ("query", "box"):
            continue
        if not inst_filter(r["instance"]):
            continue
        if qid_filter is not None and not qid_filter(r):
            continue
        out.setdefault(r["member"], []).append(r)
    res = {}
    for m, rs in out.items():
        secs = [x["secs"] for x in rs if x.get("secs") is not None]
        wr = [x["width_ratio"] for x in rs if x.get("width_ratio") is not None
              and np.isfinite(x["width_ratio"])]
        gaps = [x["attack_margin"] - x["bound"] for x in rs
                if x.get("bound") is not None and x.get("attack_margin")
                is not None and x["kind"] == "query"]
        res[m] = dict(
            n=len(rs), proved=sum(x["verdict"] in PROVED for x in rs),
            falsified=sum(x["verdict"] == "FALSIFIED" for x in rs),
            unknown=sum(x["verdict"] == "UNKNOWN" for x in rs),
            enclosed=sum(x["verdict"] == "ENCLOSED" for x in rs),
            median_secs=_f(np.median(secs)) if secs else None,
            mean_width_ratio=_f(np.mean(wr)) if wr else None,
            median_gap_to_attack=_f(np.median(gaps)) if gaps else None,
            mean_gap_to_attack=_f(np.mean(gaps)) if gaps else None,
            delta_mean=_f(np.mean([x["delta_mean"] for x in rs
                                   if x.get("delta_mean") is not None]))
            if any(x.get("delta_mean") is not None for x in rs) else None,
            delta_max=_f(np.max([x["delta_max"] for x in rs
                                 if x.get("delta_max") is not None]))
            if any(x.get("delta_max") is not None for x in rs) else None,
            band_surrogate_median=_f(np.median(
                [x["band_surrogate"] for x in rs
                 if x.get("band_surrogate") is not None]))
            if any(x.get("band_surrogate") is not None for x in rs) else None,
            n_bin_median=_f(np.median([x["n_bin"] for x in rs
                                       if x.get("n_bin") is not None]))
            if any(x.get("n_bin") is not None for x in rs) else None,
            n_pieces_median=_f(np.median([x["n_pieces"] for x in rs
                                          if x.get("n_pieces") is not None]))
            if any(x.get("n_pieces") is not None for x in rs) else None,
            n_capped_queries=sum(int((x.get("n_capped") or 0) > 0)
                                 for x in rs),
            n_capped_solves=sum(int(x.get("n_capped") or 0) for x in rs),
            n_no_dual=sum(int(x.get("n_no_dual") or 0) for x in rs),
            t_dp_median=_f(np.median([x["t_dp"] for x in rs
                                      if x.get("t_dp") is not None]))
            if any(x.get("t_dp") is not None for x in rs) else None,
            qids=sorted({x["qid"] for x in rs}))
    return res


def recorded_members(inst, qids, members):
    rec = _recorded()
    res = {}
    for m in members:
        rs = [rec.get((inst, q, m)) for q in qids]
        rs = [r for r in rs if r is not None]
        if not rs:
            continue
        wr = [r["width_ratio"] for r in rs if r.get("width_ratio") is not None]
        secs = [r["secs"] for r in rs if r.get("secs") is not None]
        res[m] = dict(n=len(rs), proved=sum(r["verdict"] in PROVED
                                            for r in rs),
                      falsified=sum(r["verdict"] == "FALSIFIED" for r in rs),
                      unknown=sum(r["verdict"] == "UNKNOWN" for r in rs),
                      mean_width_ratio=_f(np.mean(wr)) if wr else None,
                      median_secs=_f(np.median(secs)) if secs else None)
    return res


def run_checks(rows):
    ck = {}
    qrows = [r for r in rows if r.get("kind") in ("query", "box")]
    rec = _recorded()

    def add(name, ok, **kw):
        ck[name] = dict(pass_=bool(ok), **kw)

    bad = [r for r in qrows if r["kind"] == "query" and not r.get("sound")]
    badb = [r for r in qrows if r["kind"] == "box" and r.get("box_sound")
            is False]
    badb7 = [r for r in qrows if r["kind"] == "box" and r.get("box_sound_1e7")
             is False]
    add("R1_sound_vs_attainable", not bad and not badb,
        n_rows=len(qrows), n_query_violations=len(bad),
        n_box_violations_1e9=len(badb), n_box_violations_1e7=len(badb7),
        violations=[{k: r.get(k) for k in ("instance", "qid", "member",
                                           "bound", "attack_margin", "cert",
                                           "samp")}
                    for r in (bad + badb)[:20]])
    dn = [r for r in qrows if r.get("dense_excess") is not None]
    worst = max([r["dense_excess"] for r in dn], default=None)
    add("R2_band_dense", bool(dn) and worst <= 0.0, n_builds=len(dn),
        worst_excess=worst,
        n_builds_reaching_tail=sum(int((r.get("n_coord_in_tail") or 0) > 0)
                                   for r in dn))
    g3 = [r["grid_minus_band_max"] for r in qrows
          if r.get("grid_minus_band_max") is not None]
    add("R3_grid_le_band", bool(g3) and max(g3) <= 0.0, n_builds=len(g3),
        worst=max(g3, default=None))
    eq = [r for r in rows if r.get("kind") == "equiv"]
    add("R4_builder_equiv", bool(eq) and all(r["diff"] <= 1e-9 for r in eq),
        n=len(eq), max_diff=max([r["diff"] for r in eq], default=None),
        n_same_matrix=sum(r["same_matrix"] for r in eq))
    # R5: uniform K=4 vs E15 recorded pwa-milp-K4
    ur = [r for r in qrows if r["member"] == "uniform-K4"]
    vd, bdiff, n_cmp = [], 0.0, 0
    for r in ur:
        o = rec.get((r["instance"], r["qid"], "pwa-milp-K4"))
        if o is None:
            continue
        n_cmp += 1
        if o["verdict"] != r["verdict"]:
            vd.append(dict(instance=r["instance"], qid=r["qid"],
                           e15=o["verdict"], e21=r["verdict"]))
        if (r["kind"] == "query" and not r.get("n_capped")
                and o.get("bound") is not None and r.get("bound") is not None):
            bdiff = max(bdiff, abs(o["bound"] - r["bound"]))
        if r["kind"] == "box":
            for k in o["cert"]:
                bdiff = max(bdiff, max(abs(o["cert"][k][0] - r["cert"][k][0]),
                                       abs(o["cert"][k][1] - r["cert"][k][1])))
    add("R5_uniform_repro", n_cmp > 0 and not vd and bdiff <= 1e-6,
        n_compared=n_cmp, n_verdict_diffs=len(vd), verdict_diffs=vd[:20],
        max_bound_diff=bdiff)
    b6 = []
    for r in qrows:
        v, K, ne = r.get("variant"), r.get("K"), r.get("n_edges")
        if v in ("dp-van", "dp-opt", "dp-opt-relu", "uniform-relu") and ne:
            if r["n_pieces"] > K * ne or r["n_bin"] > K * ne:
                b6.append((r["instance"], r["qid"], r["member"]))
        if v == "dp-opt-sh" and r.get("budget") is not None:
            if r["n_bin"] > r["budget"]:
                b6.append((r["instance"], r["qid"], r["member"]))
    add("R6_budget", not b6, n_violations=len(b6), violations=b6[:20])
    b7, b7dp = [], []
    for r in qrows:
        if (r.get("variant") in ("dp-opt", "dp-opt-relu")
                and r.get("surrogate_van") is not None):
            if r["surrogate"] > r["surrogate_van"] * (1 + 1e-9) + 1e-15:
                b7.append((r["instance"], r["qid"], r["member"]))
        if r.get("dp_obj") is not None and r.get("ilp_obj") is not None:
            rel = (r["ilp_obj"] - r["dp_obj"]) / max(abs(r["dp_obj"]), 1e-300)
            if rel > 1e-4:
                b7dp.append((r["instance"], r["qid"], r["member"], rel))
    add("R7_alloc", not b7 and not b7dp, n_surrogate_violations=len(b7),
        n_ilp_vs_dp_violations=len(b7dp), examples=(b7 + b7dp)[:20],
        n_dp_checked=sum(r.get("dp_obj") is not None for r in qrows))
    nd = sum(int(r.get("n_no_dual") or 0) for r in qrows)
    add("R8_dual", nd == 0, n_no_dual=nd,
        rows=[(r["instance"], r["qid"], r["member"]) for r in qrows
              if r.get("n_no_dual")][:30])
    bw = [r for r in qrows if r["verdict"] == "FALSIFIED"
          and not r.get("cex_confirmed")]
    add("R9_witness", not bw, n_violations=len(bw))
    mn = [r for r in qrows if r["instance"].startswith("mnist")]
    add("R10_mnist_e2e", bool(mn) and all(r["secs"] <= MNIST_E2E + 5.0
                                          for r in mn),
        n=len(mn), max_secs=max([r["secs"] for r in mn], default=None))
    return ck


# ================================================================ render

def head_to_head(rows):
    """Per benchmark slice: variants (E21) + star-hybrid, beta-CROWN."""
    F = ceilings()
    rec = _recorded()
    slices = []

    def add_slice(title, insts, qfilt, Ks):
        qr = [r for r in rows if r.get("kind") in ("query", "box")
              and r["instance"] in insts and qfilt(r)]
        if not qr:
            return
        qids = {(r["instance"], r["qid"]) for r in qr}
        n = len(qids)
        f = sum(1 for (i, q) in qids if q in F.get(i, set()))
        a = agg(qr, lambda i: True)
        mem = {}
        for m in sorted(a):
            if int(m.split("-K")[-1].split("-")[0]) in Ks:   # "-m3" suffix
                mem[m] = a[m]
        # recorded members on the same qids
        for m, lab in (("star-hybrid", "star-hybrid"),
                       ("e19:bab-beta-crown", "beta-CROWN"),
                       ("pwa-milp-K4", "uniform-K4 (E15 record)")):
            rs = [rec.get((i, q, m)) for (i, q) in qids]
            rs = [x for x in rs if x is not None]
            if not rs:
                continue
            wr = [x["width_ratio"] for x in rs
                  if x.get("width_ratio") is not None]
            secs = [x["secs"] for x in rs if x.get("secs") is not None]
            mem[lab] = dict(n=len(rs),
                            proved=sum(x["verdict"] in PROVED for x in rs),
                            falsified=sum(x["verdict"] == "FALSIFIED"
                                          for x in rs),
                            unknown=sum(x["verdict"] == "UNKNOWN" for x in rs),
                            mean_width_ratio=_f(np.mean(wr)) if wr else None,
                            median_secs=_f(np.median(secs)) if secs else None,
                            recorded=True)
        slices.append(dict(title=title, n=n, F=f, ceiling=n - f, members=mem))

    is_e10 = lambda r: bool(r.get("e10_set"))                  # noqa: E731
    add_slice("E10: annulus deg-3, 120 robustness queries",
              {"e1-annulus-cubic"}, is_e10, K_VALUES)
    add_slice("E10: pendulum (CS1), 129 boxes",
              {"cs1-barrier-cubic", "cs1-ctrl-cubic"}, is_e10, K_VALUES)
    add_slice("E10: pykan (CS2) enclosure, 36 boxes", {"cs2-toy-cubic"},
              is_e10, K_VALUES)
    allq = lambda r: r.get("K") == 4                           # noqa: E731
    add_slice("Table 2: annulus, 660", {"e1-annulus-cubic"}, allq, (4,))
    add_slice("Table 2: two-moons, 500", {"cs5-moons-cubic"}, allq, (4,))
    add_slice("Table 2: Gaussian-4, 120", {"cs5b-tab4-cubic"}, allq, (4,))
    add_slice("Table 2: UCIx3, 480 (dp-opt, dp-opt-sh: every 5th)",
              set(T2_UCI), allq, (4,))
    sub = lambda r: r.get("K") == 4 and (r["pos"] % 1 == 0)    # noqa: E731
    add_slice("Table 2: CS1 barrier+ctrl, 129", {"cs1-barrier-cubic",
                                                 "cs1-ctrl-cubic"}, allq, (4,))
    add_slice("Table 2: CS2 enclosure, 36", {"cs2-toy-cubic"}, allq, (4,))
    add_slice("Table 2: CS3 Euler step, 21", {"cs3-lv-cubic"}, allq, (4,))
    add_slice("Table 2: CS4 range, 64", {"cs4-feynman-cubic"}, allq, (4,))
    add_slice("MNIST deg-3 (784 inputs), 16 queries, 60 s end-to-end",
              {"mnist-d1-cubic"}, lambda r: True, (2, 4))
    del sub
    return slices


def uci_matched(rows):
    """UCI: dp-opt vs uniform on the matched every-5th subset."""
    out = {}
    for inst in T2_UCI:
        rs = [r for r in rows if r.get("instance") == inst and r.get("K") == 4]
        sub = {r["qid"] for r in rs if r["variant"] == "dp-opt"}  # every 5th
        a = agg([r for r in rs if r["qid"] in sub], lambda i: True)
        out[inst] = {m: {k: v for k, v in s.items() if k != "qids"}
                     for m, s in a.items()}
    return out


def mdtab(header, rows_):
    L = ["| " + " | ".join(header) + " |",
         "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows_:
        L.append("| " + " | ".join("" if c is None else str(c) for c in r)
                 + " |")
    return "\n".join(L)


def _fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        if abs(x) >= 100:
            return f"{x:.0f}"
        return f"{x:.{nd}g}"
    return str(x)


SUMMARY_MD = """\
## What Schwartz et al. optimize (FMCAD 2026, pp. 678-693; arXiv:2602.06737v2)

Page numbers are FMCAD pages (p. 678 is page 1 of the paper).

* **Unit and domain.** Every unit activation is abstracted separately; for a
  KAN a unit is one edge spline (|S| = "the total number of splines", Sec. VII,
  p. 685). Its domain [-L_ij, L_ij] comes from "an initial interval bound
  propagation" (Lemma 1, p. 681; Sec. VII, p. 685).
* **Breakpoints (per unit).** The domain is discretized into a uniform grid
  (j_max intervals; the implementation uses "1000 uniformly spaced grid
  points", p. 685). Bellman's dynamic program (Eq. 2, p. 682) chooses grid
  breakpoints of a continuous k-piece interpolant (values y_i = psi(z_i),
  Def. 2 / Problem 2, pp. 681-682) that minimize the maximum error *on the grid
  points*, in O(j_max^3 k). One run with k_max yields the trade-off table
  e(1), ..., e(k_max) (Sec. IV-c, p. 682); k_max = max(S_max = 16, 2k)
  (Sec. VII step 1, p. 685).
* **Error band.** The band of a unit is its max grid error e_ij; the
  grid-to-continuum correction of App. A (Lemma 4 / Thm. 5, p. 692,
  e + (c_max + psi'_max) Delta) "was not implemented", as it was "negligible
  for the cases that we examined manually" (Sec. VII, p. 685). Their band is
  therefore not certified on the continuum.
* **Allocation across units.** Theorem 1 (p. 683) bounds the output error by
  sum_ij S_ij e_ij with sensitivities S from the layer-wise propagation
  |z_{i+1} - z^_{i+1}| <= Lambda_i (|W_i| |z_i - z^_i|) + e_i (Lemma 3),
  Lambda_ij = max |psi'_ij| on the unit's domain (Lemma 2). A multiple-choice
  knapsack (Problem 3, p. 684) picks p_ij in [1, k_max] per unit to minimize
  sum S_ij e_ij(p_ij) subject to sum p_ij <= B = k |S|; it is NP-complete
  (Thm. 2) and has an O(W N k) DP (Thm. 3, p. 684); the implementation solves
  it "as an 0-1 integer program" with Gurobi (Sec. VII step 3, p. 685). Single
  output; "alternatively ... a weight vector" over outputs (Sec. V-A, p. 683).
* **MILP.** Each PWA is a sum of ReLUs (Thm. 4, p. 684); App. C (p. 692)
  encodes each ReLU term with one binary and big-M L_ij, adds one error
  variable per unit with -e_ij <= eps_ij <= e_ij, and min/maximizes each
  output. Gurobi (GPU), 1000 s per MILP (p. 686).
* **Their baseline.** "Vanilla ... uses a fixed number of segments k for each
  unit and uses Bellman's algorithm to compute PWA at each node" (p. 685), so
  the uniform *allocation* they compare against already has DP-optimal
  breakpoints. Equally spaced breakpoints (our E10/E15 PWA-MILP) are weaker
  than both of their methods.
* **Code.** The paper gives no code or artifact link (checked the FMCAD/arXiv
  v2 PDF, the arXiv abstract page and a web/GitHub search, 2026-11-06), so the
  method is reimplemented below.

## Our implementation and every deviation

Variants (all run through the identical E15 query protocol, verdict rule,
attack/sampling floor and HiGHS limits):

* `uniform` -- E10's `build_pwa_milp`, called unchanged (equally spaced
  breakpoints, K pieces per edge, binaries shared by the edges leaving one
  coordinate: n_in*K per layer).
* `dp-van` -- their Vanilla: Bellman DP breakpoints per edge, K pieces each.
* `dp-opt` -- their Optimized: Bellman DP trade-off table per edge +
  multiple-choice knapsack (0-1 ILP, HiGHS), budget B = K * |edges|.
* `dp-opt-relu` -- **the faithful reimplementation**: `dp-opt`'s abstraction
  with their App. C ReLU-sum MILP encoding (one binary per ReLU term, one
  bounded error variable per edge).
* `uniform-relu` -- equally spaced breakpoints, K per edge, in the ReLU-sum
  encoding (E10 query sets; with `uniform`, `dp-opt` and `dp-opt-relu` it
  separates the effect of the abstraction from that of the encoding).
* `dp-opt-sh` -- *ours, not in the paper*: breakpoints shared by all edges
  leaving a coordinate (Bellman DP on the weighted max error
  max_q S_q err_q), knapsack over coordinates with budget K * sum n_in, so it
  has exactly uniform's number of binaries.

Deviations from Schwartz et al.:

1. **Certified bands (strengthening of soundness).** Every piece's error is
   certified on the continuum by kanverify's Lipschitz-sampling certificate on
   the true edge function (zero tails beyond the extended grid and the SiLU
   branch included); the per-edge band is the max over its pieces (one band
   per unit, as in App. C). The knapsack uses grid errors, as they do.
2. **Grid size.** j_max = 128 intervals (784-input network: 32) instead of
   1000 points, to keep the per-query DP affordable (their abstraction is
   computed once per input domain; every robustness query here has its own
   domain, so the DP is per query and its time is charged to the query).
3. **Sensitivities** use our sound edge Lipschitz bounds (Lemma 8) for
   Lambda; KAN form of Lemma 3: S(l,q,p) = s^{l+1}_q with
   s^l_p = sum_q s^{l+1}_q Lambda(l,q,p) and s^L = 1 (output weight vector of
   ones, i.e. the sum of output errors; the paper allows a weight vector).
4. **Knapsack solver:** HiGHS 0-1 ILP (theirs: Gurobi), cross-checked
   against the exact MCK DP on every E10-set build (R7).
5. **MILP encoding.** `dp-opt-relu` and `uniform-relu` use their encoding;
   `dp-van`, `dp-opt`, `dp-opt-sh` use the same piece-
   selection big-M encoding as `uniform` (one binary per piece, exactly one
   active), so the comparison isolates the abstraction. In the ReLU-sum
   encoding each term gets its own tight big-M (s_lo, s_hi) instead of one
   L_ij per unit (a strengthening). Like `uniform`, every variant also carries each
   edge's certified range as variable bounds. Their p = 1 option is kept
   (a single chord needs no binary, so binaries can be below the piece count).
6. **Solver/limits:** HiGHS (SciPy's build) with the published limits (node
   limit 1,000 per class-pair solve on the 10-30-input networks, 60 s per
   solve elsewhere; 60 s end-to-end per MNIST query), not Gurobi with 1000 s.
   Every verification MILP runs with HiGHS presolve off (default: on): its
   presolve cuts feasible points on near-constant edges.  The MIP
   feasibility tolerance is set per encoding: 1e-9 for the piece-selection
   big-M encoding (at the default 1e-6 its branch and bound cut feasible
   points through small-slope big-M rows on narrow pieces) and the default
   1e-6 for the ReLU-sum encoding (at 1e-9 HiGHS returned bounds above
   feasible points on it, from the root on: 63 query and 6 box violations
   of R1 in a full run at 1e-9, e.g. annulus p37@0.2 dp-opt-relu-K8, 43.00
   against a feasible -43.30). An MNIST query starts a class-pair solve only
   if the time left exceeds 0.5 s + the largest overrun of an earlier solve
   beyond its own time limit (HiGHS cannot stop before the root is
   processed).
   *Amendment and provenance (2026-11-09).* The per-encoding tolerance and
   this MNIST rule replaced a single tolerance 1e-9 and a rule "less time
   left than the previous solve took" (which skipped the last class pair
   whenever every solve used its full slice, so MNIST proved 0/16). Rows of
   `uniform`, `dp-van`, `dp-opt`, `dp-opt-sh` (E10 sets, t2, UCI, boxes) and
   the R4 rows come from the full run at 1e-9 (unchanged by the amendment);
   every `uniform-relu` and
   `dp-opt-relu` row and every MNIST row comes from the rerun with the
   amendment.
7. **Not in the paper:** `dp-opt-sh` (equal binaries to `uniform`).
"""


def render(payload):
    ck = payload["checks"]
    L = [f"# E21 — PWA-MILP with optimized piece allocation "
         f"(Schwartz et al.) vs uniform pieces\n",
         f"Generated by `experiments/e21_pwa_opt.py` from "
         f"`results/{ID}_rows.jsonl`; checks registered in "
         f"`results/{ID}_prereg.json` before the run. Workers: "
         f"{WORKERS}, one thread each.\n", SUMMARY_MD]
    L.append("\n## Results\n")
    L.append("Proved counts are against the ceiling (# minus the pooled "
             "re-executed counterexamples of E15/E19). Width ratio = "
             "certified/attained width (boxes). Gap = attack margin minus "
             "certified margin (robustness). delta = certified per-edge band "
             "(mean over edges, then over queries; max over all). Times: "
             "median seconds per query/box, end-to-end (DP + certification + "
             "MILP), this run, 3 concurrent workers. Rows marked (rec.) are "
             "recorded verdicts from `e15_matrix.json` / "
             "`e19_native_crown.json` on the same queries.\n")
    for s in payload["slices"]:
        L.append(f"\n### {s['title']}\n")
        L.append(f"#: {s['n']}, pooled F: {s['F']}, ceiling: "
                 f"{s['ceiling']}\n")
        hdr = ["member", "n", "proved", "F", "U", "width ratio",
               "median gap", "median s", "delta mean", "delta max",
               "binaries", "pieces", "capped q.", "no dual"]
        T = []
        for m, a in s["members"].items():
            T.append([m + (" (rec.)" if a.get("recorded") else ""), a["n"],
                      a["proved"], a["falsified"], a["unknown"],
                      _fmt(a.get("mean_width_ratio"), 4),
                      _fmt(a.get("median_gap_to_attack")),
                      _fmt(a.get("median_secs")),
                      _fmt(a.get("delta_mean")), _fmt(a.get("delta_max")),
                      _fmt(a.get("n_bin_median")),
                      _fmt(a.get("n_pieces_median")),
                      a.get("n_capped_queries", ""), a.get("n_no_dual", "")])
        L.append(mdtab(hdr, T))
    L.append("\n### UCI, matched subset (every 5th query; uniform, dp-opt, "
             "dp-opt-sh re-run only there)\n")
    T = []
    for inst, mm in payload["uci_matched"].items():
        for m, a in mm.items():
            T.append([inst, m, a["n"], a["proved"], a["falsified"],
                      a["unknown"], _fmt(a["median_gap_to_attack"]),
                      _fmt(a["median_secs"]), a["n_capped_queries"],
                      _fmt(a.get("delta_mean"))])
    L.append(mdtab(["instance", "member", "n", "proved", "F", "U",
                    "median gap", "median s", "capped q.", "delta mean"], T))
    L.append("\n## Registered checks\n")
    T = [[k, "PASS" if v["pass_"] else "**FAIL**",
          json.dumps({kk: vv for kk, vv in v.items() if kk != "pass_"})[:400]]
         for k, v in ck.items()]
    L.append(mdtab(["check", "result", "details"], T))
    L.append("\n## Paper claims about PWA-MILP and how E21 bears on them\n")
    L.append(payload.get("claims_md", "(see report)"))
    return "\n".join(L) + "\n"


def finalize():
    rows = load_rows()
    ck = run_checks(rows)
    payload = dict(meta=dict(id=ID, workers=WORKERS, g_small=G_SMALL,
                             g_784=G_784, k_values=list(K_VALUES),
                             mnist_e2e=MNIST_E2E,
                             node_limit_10_30=E15.PWA_NODE_LIMIT,
                             time_limit_2_4=E15.PWA_TIME_SMALL,
                             numpy=np.__version__,
                             written=time.strftime("%Y-%m-%d %H:%M:%S"),
                             prereg=str(PREREG_PATH.name)),
                   checks=ck, slices=head_to_head(rows),
                   uci_matched=uci_matched(rows))
    cm = RES / f"{ID}_claims.md"
    if cm.exists():
        payload["claims_md"] = cm.read_text()
    for s in payload["slices"]:
        for m in s["members"].values():
            m.pop("qids", None)
    (RES / f"{ID}.json").write_text(json.dumps(payload, indent=1))
    (RES / f"{ID}.md").write_text(render(payload), encoding="utf-8")
    print(f"[e21] wrote results/{ID}.json and .md", flush=True)
    for k, v in ck.items():
        print(f"  {k}: {'PASS' if v['pass_'] else 'FAIL'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--render-only", action="store_true")
    a = ap.parse_args()
    if a.render_only:
        finalize()
        return
    write_prereg()
    st = a.stage
    if st in ("smoke",):
        T = tasks_e10()
        T = [dict(t, q=t["q"][:2], key="smoke|" + t["key"]) for t in T
             if t["K"] == 4][:10]
        for t in T:
            k, rows, s = _dispatch(t)
            for r in rows:
                print(k, r["member"], r["verdict"], r.get("bound"),
                      round(r["secs"], 3), r.get("n_bin"), r.get("n_pieces"),
                      r.get("delta_mean"), r.get("dense_excess"))
        return
    if st in ("equiv", "all", "e10"):
        run_tasks(tasks_equiv(), "equiv")
    if st in ("e10", "all"):
        run_tasks(tasks_e10(), "e10")
    if st in ("t2", "all"):
        run_tasks(tasks_t2(), "t2")
    if st in ("uci", "all"):
        run_tasks(tasks_uci(), "uci")
    if st in ("mnist", "all"):
        run_tasks(tasks_mnist(), "mnist")
    finalize()


if __name__ == "__main__":
    main()
