"""E18 -- KAN-native verification vs verifying an equivalent ReLU network.

Supersedes E16 in scope: **every** instance of benchmark release v2 (26
instances, both arms, the 784-input nets included), the released query sets,
and the mainstream ReLU verifier (alpha,beta-CROWN / auto_LiRPA) next to the
textbook ones.

Conversion
----------
* **pwl** (degree 1, no base): exact.  Per KAN layer and input coordinate p,
  with the G + 3 extended knots t_g and cell slopes s_g (zero tails),
  ``phi_{q,p}(x) = sum_g (s_g - s_{g-1}) ReLU(x - t_g)`` and all ``n_out``
  edges leaving p share the hinges ``ReLU(x_p - t_g)`` (shared-hinge
  conversion, ``n_in (G+3)`` ReLUs per KAN layer).  The per-edge (unshared)
  conversion a generic converter produces has ``n_in n_out (G+3)``; its size is
  reported.  Gate: ``max |N_KAN - N_ReLU| <= 1e-9`` on 10^4 points spanning
  and exceeding the query boxes.
* **cubic** (degree 3 + SiLU): no exact ReLU equivalent.  Per KAN layer and
  input coordinate a shared breakpoint set -- the extended knots refined by
  ``s`` uniform sub-breakpoints per knot cell, restricted to the union of the
  sound reachable ranges of that coordinate over **all** released queries of
  the instance (layer 1: the query boxes; deeper: KAN interval bounds) -- a
  piecewise-linear interpolant of every edge on it (shared hinges again), and a
  **certified** error interval per edge and sub-interval (kanverify's
  sampling-plus-Lipschitz certificate, ``kanverify.relax`` Lemma 8, vectorised).
  The per-node error sum enters the next pre-activation as an extra bounded
  network input ``e^l_q``, carried through earlier ReLU layers by stable
  pass-through units, so **any** sound ReLU verifier on the augmented network
  bounds the KAN.  The error box of a query is *local*: the certified error of
  the sub-intervals the query's own sound ranges meet (layer 1: its box;
  deeper: the converted net's own IBP/CROWN bounds, clipped to the conversion
  range).  The global (instance-wide) error box is the ablation.

Verifiers on the converted network
----------------------------------
``relu-ibp``, ``relu-crown`` (own NumPy; CROWN = DeepPoly-style back-
substitution, adaptive lower slope, IBP-intersected intermediates),
``relu-star`` (exact star a la Tran et al. FM 2019, LP pre-filter by the
IBP/CROWN intermediates), ``relu-milp`` (big-M MILP a la Tjeng et al. ICLR
2019, one binary per unstable ReLU, big-M from IBP/CROWN bounds, HiGHS via
``scipy.optimize.milp``), ``lirpa-crown`` / ``lirpa-alpha`` (auto_LiRPA
CROWN / alpha-CROWN), ``abcrown`` (alpha,beta-CROWN's complete pipeline: PGD,
alpha-CROWN, beta-CROWN BaB; python API, CPU, float64).

KAN-native side: the E15 harness functions (``e15_matrix.run_robust_small``,
``run_boxes``, ``run_784``) called **per query** in the same worker, before or
after the ReLU side (alternating), with LP and B&B-node counters wrapped around
the solver calls they make.

Run with the isolated alpha,beta-CROWN venv interpreter (Python 3.11; kanverify is
pure NumPy/SciPy and runs unchanged there):

``<abcrown-venv>/Scripts/python.exe experiments/e18_relu_compare.py``

Usage: ``[--quick] [--render-only] [--only NAME[,NAME]] [--workers K]``
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                                # noqa: E402
import scipy                                                      # noqa: E402
import scipy.sparse as sp                                         # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, linprog, milp  # noqa: E402

import bench_v2 as BV                                            # noqa: E402
import common as C                                               # noqa: E402
import e13_crown as E13                                          # noqa: E402
import e15_matrix as E15                                         # noqa: E402
import e6_milp as E6                                             # noqa: E402
import mnist as MN                                               # noqa: E402
import kanverify.star as KSTAR                                     # noqa: E402
from kanverify.lpstatus import lp_outcome, milp_dual_bound         # noqa: E402
from kanverify import Star, box_star                               # noqa: E402
from kanverify.reach import _regions as kan_regions                # noqa: E402
from kanverify.relax import SILU_LIP, poly_lipschitz, silu         # noqa: E402
from kanverify.spline import eval_piecewise_poly                   # noqa: E402

ID = "e18_relu_compare"
ABCROWN_DIR = os.environ.get(
    "E18_ABCROWN_DIR", str(Path.home() / "envs" / "abcrown_src" / "complete_verifier"))

# ------------------------------------------------------------------ budget
T_LIM = 60.0             # per (query, method) wall limit, both sides
T_SLACK = 5.0            # a hard-limited solver may overrun by this much
S_BOUND = (1, 2, 4, 8)   # cubic: sub-breakpoints per knot cell, bound methods
S_COMPLETE = (1, 4)      # cubic: s for the star / MILP / alpha,beta-CROWN
S_784 = (1, 4)           # 784-input cubic: s for every ReLU-side method
N_SUB = 40               # queries per <=30-input instance (evenly spaced)
N_SUB_784 = 16           # queries per 784-input instance
ERR_N = 8192             # samples per sub-interval of the error certificate
EQ_N, EQ_SEED, EQ_TOL = 10000, 18, 1e-9
STAR_CAP = 100000
ATT_TOL = 1e-6
BOX_TOL = 1e-7
AGREE_TOL = 1e-4
WORKERS = 16
CACHE = Path(os.environ.get("E18_CACHE", str(
    Path(os.environ.get("TEMP", ".")) / "kanverify_scratch" / "e18" /
    "cache")))
MAX_STARS_784 = 4096     # KAN star-exact cap on 784 inputs (refusal = timeout)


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


class Timeout(Exception):
    pass


class Clock:
    def __init__(self, limit):
        self.t0 = time.perf_counter()
        self.limit = limit

    def left(self):
        return self.limit - (time.perf_counter() - self.t0)

    def check(self):
        if self.left() <= 0:
            raise Timeout()

    def secs(self):
        return time.perf_counter() - self.t0


# ====================================================================
#                              conversion
# ====================================================================

def _edge_fn(layer, knots, poly, p):
    """The true global edge functions leaving coordinate ``p`` (zero tails
    represented, never extrapolated) -- kanverify.reach._relax_edges' phi."""
    pc = poly[:, p]
    wb = layer.w_base[:, p] if layer.use_base else None

    def phi(x):
        x = np.asarray(x, dtype=float)
        out = eval_piecewise_poly(pc, knots, x)
        if wb is not None:
            out = out + wb[:, None] * silu(x)[None, :]
        return out
    return phi


def _edge_lip(layer, knots, poly, p, l, u):
    """kanverify's Lipschitz bound of every edge leaving ``p`` over ``[l, u]``."""
    pc = poly[:, p]
    lip = np.zeros(layer.n_out)
    for rlo, rhi, cell in kan_regions(knots, l, u):
        if cell is None:
            continue
        lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                             float(knots[cell])))
    if layer.use_base:
        lip = lip + np.abs(layer.w_base[:, p]) * SILU_LIP
    return lip


def cubic_breakpoints(layer, a, b, s):
    """Knots (exact values) plus the uniform refinement with step h/s, clipped
    to ``[a, b]`` (a and b included)."""
    h = (layer.grid_max - layer.grid_min) / layer.num_cells
    step = h / s
    if b - a <= 0:
        return np.array([a])
    kn = layer.knots
    j0 = int(np.floor((a - layer.grid_min) / step)) - 1
    j1 = int(np.ceil((b - layer.grid_min) / step)) + 1
    lat = layer.grid_min + np.arange(j0, j1 + 1) * step
    pts = [a, b] + [t for t in kn if a < t < b]
    base = np.array(sorted(pts))
    tol = 1e-12 * (1.0 + np.abs(base).max())
    extra = [t for t in lat if a < t < b
             and np.min(np.abs(base - t)) > max(tol, 1e-9 * step)]
    out = np.array(sorted(list(base) + extra))
    return out


def hinge_block(layer, bps, terminate):
    """Shared-hinge form of one KAN layer on per-coordinate breakpoints.

    Returns ``Win (H, n_in), bin (H,), Wout (n_out, H), cout (n_out,)`` and the
    per-coordinate interpolation data: on ``x_p >= bps[p][0]`` (and, with
    ``terminate``, on all of R with a flat right tail) the layer's interpolant
    is ``Wout ReLU(Win x + bin) + cout``.
    """
    knots, poly = layer.pieces()
    rows_p, rows_t, cols = [], [], []
    cout = np.zeros(layer.n_out)
    interp = []
    for p in range(layer.n_in):
        bp = np.asarray(bps[p], float)
        v = _edge_fn(layer, knots, poly, p)(bp)            # (n_out, m+1)
        cout += v[:, 0]
        if len(bp) == 1:
            interp.append(dict(bp=bp, v=v, slope=np.zeros((layer.n_out, 0))))
            continue
        sl = np.diff(v, axis=1) / np.diff(bp)[None, :]     # (n_out, m)
        coef = sl.copy()
        coef[:, 1:] -= sl[:, :-1]
        ts = list(bp[:-1])
        cc = [coef[:, i] for i in range(len(ts))]
        if terminate:
            ts.append(bp[-1])
            cc.append(-sl[:, -1])
        for t, c in zip(ts, cc):
            rows_p.append(p)
            rows_t.append(float(t))
            cols.append(c)
        interp.append(dict(bp=bp, v=v, slope=sl))
    H = len(rows_p)
    Win = np.zeros((H, layer.n_in))
    Win[np.arange(H), rows_p] = 1.0
    bin_ = -np.asarray(rows_t, float)
    Wout = np.stack(cols, axis=1) if H else np.zeros((layer.n_out, 0))
    return dict(Win=Win, bin=bin_, Wout=Wout, cout=cout, H=H,
                hinge_p=np.asarray(rows_p, int), hinge_t=bin_ * -1.0,
                interp=interp)


def error_table(layer, blk, n_samp=ERR_N):
    """Certified ``phi - interp`` interval of every edge on every sub-interval.

    kanverify.relax.certified_range, vectorised over the sub-intervals of one
    coordinate: ``n_samp + 1`` uniform samples, Lipschitz margin
    ``L w / (2 n_samp)`` with ``L`` = kanverify's edge Lipschitz bound on the
    sub-interval plus ``|interpolant slope|``.  Returns per coordinate
    ``(emin, emax)`` of shape ``(n_out, m)`` and the largest margin added.
    """
    knots, poly = layer.pieces()
    out, worst_margin = [], 0.0
    u01 = np.linspace(0.0, 1.0, n_samp + 1)
    for p in range(layer.n_in):
        it = blk["interp"][p]
        bp, v, sl = it["bp"], it["v"], it["slope"]
        m = len(bp) - 1
        if m == 0:
            out.append((np.zeros((layer.n_out, 0)), np.zeros((layer.n_out, 0))))
            continue
        w = np.diff(bp)
        X = bp[:-1, None] + w[:, None] * u01[None, :]           # (m, N+1)
        phi = _edge_fn(layer, knots, poly, p)(X.reshape(-1))
        phi = phi.reshape(layer.n_out, m, n_samp + 1)
        lin = v[:, :-1, None] + sl[:, :, None] * (X - bp[:-1, None])[None]
        r = phi - lin
        lip = np.stack([_edge_lip(layer, knots, poly, p, bp[i], bp[i + 1])
                        for i in range(m)], axis=1) + np.abs(sl)
        margin = lip * w[None, :] / (2.0 * n_samp)
        worst_margin = max(worst_margin, float(margin.max()))
        out.append((r.min(axis=2) - margin, r.max(axis=2) + margin))
    return out, worst_margin


class RNet:
    """A plain feed-forward ReLU network ``maps = [(W, b), ...]`` (ReLU between
    consecutive maps) on the input ``v = [x; e^1; ...; e^L]``."""

    def __init__(self, maps, n_x, e_start, e_dims, e_lb, blocks, meta):
        self.maps = maps
        self.n_x = n_x
        self.e_start = e_start
        self.e_dims = e_dims
        self.e_lb = e_lb
        self.blocks = blocks
        self.meta = meta

    @property
    def D(self):
        return self.maps[0][0].shape[1]

    def forward(self, V):
        H = np.atleast_2d(np.asarray(V, float))
        for k, (W, b) in enumerate(self.maps):
            H = H @ W.T + b
            if k < len(self.maps) - 1:
                H = np.maximum(H, 0.0)
        return H


def assemble(blocks, widths, e_glob_lo=None):
    """Merge the hinge blocks into one ReLU MLP (pass-through units carry the
    error inputs of the cubic arm to the layer they enter)."""
    L = len(blocks)
    n0 = widths[0]
    cub = e_glob_lo is not None
    e_dims = list(widths[1:]) if cub else [0] * L
    e_start = [n0 + int(sum(e_dims[:l])) for l in range(L)]
    D = n0 + int(sum(e_dims))
    maps = []
    # ReLU layer 0: hinges of block 0 on x; pass-through of every e^l
    b0 = blocks[0]
    W = [np.hstack([b0["Win"], np.zeros((b0["H"], D - n0))])]
    bb = [b0["bin"]]
    for l in range(L):
        if e_dims[l]:
            R = np.zeros((e_dims[l], D))
            R[:, e_start[l]:e_start[l] + e_dims[l]] = np.eye(e_dims[l])
            W.append(R)
            bb.append(-np.asarray(e_glob_lo[l], float))
    maps.append((np.vstack(W), np.concatenate(bb)))
    # layout of ReLU layer j's output: [h_j ; pass e^j ... e^{L-1}]
    for j in range(1, L + 1):
        prev = blocks[j - 1]
        Hp = prev["H"]
        pass_dims = e_dims[j - 1:]
        width_in = Hp + int(sum(pass_dims))
        # z^{j-1} = Wout h + cout + pass_{e^{j-1}} + e_lb^{j-1}
        Zw = np.zeros((widths[j], width_in))
        Zw[:, :Hp] = prev["Wout"]
        zb = prev["cout"].copy()
        if e_dims[j - 1]:
            Zw[:, Hp:Hp + e_dims[j - 1]] = np.eye(e_dims[j - 1])
            zb = zb + np.asarray(e_glob_lo[j - 1], float)
        if j == L:
            maps.append((Zw, zb))
            break
        nb = blocks[j]
        rows_W = [nb["Win"] @ Zw]
        rows_b = [nb["Win"] @ zb + nb["bin"]]
        off = Hp + e_dims[j - 1]
        for l in range(j, L):
            if e_dims[l]:
                R = np.zeros((e_dims[l], width_in))
                R[:, off:off + e_dims[l]] = np.eye(e_dims[l])
                rows_W.append(R)
                rows_b.append(np.zeros(e_dims[l]))
                off += e_dims[l]
        maps.append((np.vstack(rows_W), np.concatenate(rows_b)))
    return maps, e_start, e_dims


def convert_pwl(net):
    blocks = []
    for ly in net.layers:
        assert ly.degree == 1 and not ly.use_base
        kn = ly.knots
        blocks.append(hinge_block(ly, [kn] * ly.n_in, terminate=True))
    maps, e_start, e_dims = assemble(blocks, net.widths)
    return RNet(maps, net.widths[0], e_start, e_dims, None, blocks,
                dict(arm="pwl", s=None))


def convert_cubic(net, ranges, s):
    """``ranges[l] = (a, b)``: per-coordinate sound range of KAN layer l's
    input over every released query."""
    blocks, tabs, margins = [], [], []
    for l, ly in enumerate(net.layers):
        a, b = ranges[l]
        s_l = s[l] if isinstance(s, (tuple, list)) else s
        bps = [cubic_breakpoints(ly, float(a[p]), float(b[p]), s_l)
               for p in range(ly.n_in)]
        blk = hinge_block(ly, bps, terminate=False)
        tab, wm = error_table(ly, blk)
        blk["ranges"] = (np.asarray(a, float), np.asarray(b, float))
        blocks.append(blk)
        tabs.append(tab)
        margins.append(wm)
    glob = [global_ebox(tabs[l], net.layers[l].n_out)
            for l in range(len(net.layers))]
    maps, e_start, e_dims = assemble(blocks, net.widths,
                                     e_glob_lo=[g[0] for g in glob])
    rn = RNet(maps, net.widths[0], e_start, e_dims, [g[0] for g in glob],
              blocks, dict(arm="cubic", s=s, err_margin_max=max(margins)))
    rn.tabs = tabs
    rn.glob = glob
    return rn


def global_ebox(tab, n_out):
    lo = np.zeros(n_out)
    hi = np.zeros(n_out)
    for emin, emax in tab:
        if emin.shape[1]:
            lo += emin.min(axis=1)
            hi += emax.max(axis=1)
    return lo, hi


def local_ebox(blk, tab, n_out, rlo, rhi):
    """Error interval of every node given sound ranges ``[rlo, rhi]`` of the
    layer's inputs: only the sub-intervals those ranges meet."""
    a, b = blk["ranges"]
    lo = np.zeros(n_out)
    hi = np.zeros(n_out)
    for p, (emin, emax) in enumerate(tab):
        m = emin.shape[1]
        if m == 0:
            continue
        bp = blk["interp"][p]["bp"]
        l_, u_ = max(rlo[p], a[p]), min(rhi[p], b[p])
        if l_ > u_:                       # cannot happen for a sound range
            l_, u_ = a[p], b[p]
        sel = (bp[1:] >= l_) & (bp[:-1] <= u_)
        if not sel.any():
            sel[:] = True
        lo += emin[:, sel].min(axis=1)
        hi += emax[:, sel].max(axis=1)
    return lo, hi


def input_box(rn, net, lo, hi, local=True):
    """The verifier's input box ``[x box ; e boxes]`` for one query, plus the
    seconds spent (charged to the ReLU side as pre-processing)."""
    t0 = time.perf_counter()
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    if rn.meta["arm"] == "pwl":
        return lo.copy(), hi.copy(), time.perf_counter() - t0
    L = len(net.layers)
    vlo = np.concatenate([lo] + [g[0] for g in rn.glob])
    vhi = np.concatenate([hi] + [g[1] for g in rn.glob])
    if not local:
        return vlo, vhi, time.perf_counter() - t0
    rlo, rhi = lo, hi
    for l in range(L):
        elo, ehi = local_ebox(rn.blocks[l], rn.tabs[l], net.layers[l].n_out,
                              rlo, rhi)
        s0 = rn.e_start[l]
        vlo[s0:s0 + len(elo)] = elo
        vhi[s0:s0 + len(ehi)] = ehi
        if l == L - 1:
            break
        # range of z^l = input of KAN layer l+1: from the converted net's own
        # IBP/CROWN bounds on ReLU layer l+1's hinge pre-activations
        pre = crown_pre(rn.maps[:l + 2], vlo, vhi, upto=l + 1)
        pl, pu = pre[l + 1]
        nb = rn.blocks[l + 1]
        n_in = net.layers[l + 1].n_in
        zl = np.full(n_in, -np.inf)
        zu = np.full(n_in, np.inf)
        for r in range(nb["H"]):
            p = nb["hinge_p"][r]
            t = nb["hinge_t"][r]
            zl[p] = max(zl[p], pl[r] + t)
            zu[p] = min(zu[p], pu[r] + t)
        a, b = nb["ranges"]
        rlo, rhi = np.maximum(zl, a), np.minimum(zu, b)
    return vlo, vhi, time.perf_counter() - t0


def size_row(net, rn):
    """Network sizes: KAN vs shared conversion vs unshared (per-edge)."""
    hinges = sum(b["H"] for b in rn.blocks)
    relus = sum(W.shape[0] for W, _ in rn.maps[:-1])
    params = sum(W.size + b.size for W, b in rn.maps)
    nnz = sum(int(np.count_nonzero(W)) + int(np.count_nonzero(b))
              for W, b in rn.maps)
    un_relus = sum(ly.n_out * b["H"] for ly, b in zip(net.layers, rn.blocks))
    un_par = 3 * un_relus + sum(ly.n_out for ly in net.layers)
    kan_edges = sum(ly.n_in * ly.n_out for ly in net.layers)
    return dict(kan_params=int(C.n_params(net)), kan_edges=int(kan_edges),
                kan_nodes=int(sum(net.widths[1:])),
                grid_G=[int(ly.num_cells) for ly in net.layers],
                degree=int(net.layers[0].degree),
                relu_widths=[rn.D] + [W.shape[0] for W, _ in rn.maps],
                relu_hinges=int(hinges), relu_units=int(relus),
                relu_passthrough=int(relus - hinges),
                relu_params_dense=int(params), relu_params_nnz=int(nnz),
                relu_unshared_hinges=int(un_relus),
                relu_unshared_params=int(un_par),
                hinges_per_kan_layer=[int(b["H"]) for b in rn.blocks],
                n_error_inputs=int(sum(rn.e_dims)))


# ====================================================================
#                   ReLU verifiers (own NumPy implementations)
# ====================================================================

def ibp(maps, lo, hi):
    pre = []
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    for k, (W, b) in enumerate(maps):
        Wp, Wn = np.maximum(W, 0), np.minimum(W, 0)
        l2 = Wp @ lo + Wn @ hi + b
        h2 = Wp @ hi + Wn @ lo + b
        pre.append((l2, h2))
        lo, hi = (np.maximum(l2, 0), np.maximum(h2, 0)) \
            if k < len(maps) - 1 else (l2, h2)
    return pre


def _relax(l, u):
    """CROWN/DeepPoly ReLU relaxation: chord upper, adaptive lower slope."""
    unst = (l < 0) & (u > 0)
    au = np.where(u <= 0, 0.0, np.where(l >= 0, 1.0,
                                        u / np.maximum(u - l, 1e-300)))
    bu = np.where(unst, -au * l, 0.0)
    al = np.where(u <= 0, 0.0, np.where(l >= 0, 1.0,
                                        (u > -l).astype(float)))
    return al, au, bu


def backward(maps, pre, k, Cm, lo0, hi0):
    """Lower bound of ``Cm @ z_k`` (z_k: output of affine map k) over the box
    by back-substitution through maps k..0 with the relaxations of ``pre``."""
    Lam = np.asarray(Cm, float).copy()
    off = np.zeros(Lam.shape[0])
    for j in range(k, -1, -1):
        W, b = maps[j]
        off += Lam @ b
        Lam = Lam @ W
        if j > 0:
            l, u = pre[j - 1]
            al, au, bu = _relax(l, u)
            pos, neg = np.maximum(Lam, 0), np.minimum(Lam, 0)
            off += neg @ bu
            Lam = pos * al + neg * au
    return np.minimum(Lam, 0) @ hi0 + np.maximum(Lam, 0) @ lo0 + off, Lam


def crown_pre(maps, lo, hi, upto=None):
    """IBP-intersected CROWN bounds on the pre-activations of maps 0..upto
    (default: every hidden map).  Only IBP-unstable neurons are back-
    substituted (a stable neuron's relaxation does not depend on its bounds)."""
    upto = len(maps) - 2 if upto is None else upto
    ib = ibp(maps[:upto + 1], lo, hi)
    pre = [ib[0]]
    for k in range(1, upto + 1):
        l, u = ib[k][0].copy(), ib[k][1].copy()
        idx = np.flatnonzero((l < 0) & (u > 0))
        if idx.size:
            W = maps[k][0]
            E = np.zeros((idx.size, W.shape[0]))
            E[np.arange(idx.size), idx] = 1.0
            lk, _ = backward(maps, pre, k, E, lo, hi)
            uk, _ = backward(maps, pre, k, -E, lo, hi)
            l[idx] = np.maximum(l[idx], lk)
            u[idx] = np.minimum(u[idx], -uk)
        pre.append((l, u))
    return pre


def n_unstable(pre):
    return int(sum(int(((l < 0) & (u > 0)).sum()) for l, u in pre))


# ------------------------------------------------------------ exact star

class LPC:
    n = 0


def _lp_min(s, obj_pred, clock):
    clock.check()
    r = linprog(obj_pred, A_ub=s.C, b_ub=s.d, bounds=(None, None),
                method="highs")
    LPC.n += 1
    # +inf only for a proved-infeasible LP; any other non-optimal status
    # raises kanverify.LPFailure (a RuntimeError: recorded as capped)
    if lp_outcome(r, "E18._lp_min") == "infeasible":
        return np.inf, None
    return float(r.fun), r.x


def relu_exact_star(maps, lo, hi, pre, clock, cap=STAR_CAP):
    """NNV-style exact star (Tran et al. 2019): a neuron is split only if its
    IBP/CROWN interval straddles 0 **and** its LP range on the current star
    does.  Raises Timeout / RuntimeError (cap)."""
    def zero_rows(s, idx):
        """``diag(mask) s`` without forming the n x n mask (exact)."""
        c, V = s.c.copy(), s.V.copy()
        c[idx] = 0.0
        V[idx, :] = 0.0
        return Star(c, V, s.C, s.d)

    def halfspace(s, i, sign):
        """``s`` intersected with ``sign * x_i <= 0``."""
        return Star(s.c, s.V, np.vstack([s.C, sign * s.V[i][None, :]]),
                    np.concatenate([s.d, [-sign * s.c[i]]]))

    stars = [box_star(lo, hi)]
    peak = 1
    for k, (W, b) in enumerate(maps):
        stars = [s.affine_map(W, b) for s in stars]
        if k == len(maps) - 1:
            break
        l_, u_ = pre[k]
        dead = np.flatnonzero(u_ <= 0)
        if dead.size:
            stars = [zero_rows(s, dead) for s in stars]
        for i in np.flatnonzero((l_ < 0) & (u_ > 0)):
            new = []
            for s in stars:
                lo_i, _ = _lp_min(s, s.V[i], clock)
                lo_i += s.c[i]
                if lo_i >= 0:
                    new.append(s)
                    continue
                hi_i, _ = _lp_min(s, -s.V[i], clock)
                hi_i = -hi_i + s.c[i]
                if hi_i <= 0:
                    new.append(zero_rows(s, [i]))
                    continue
                new.append(halfspace(s, i, -1.0))           # x_i >= 0
                new.append(zero_rows(halfspace(s, i, 1.0), [i]))  # x_i <= 0
            stars = new
            peak = max(peak, len(stars))
            if len(stars) > cap:
                raise RuntimeError(f"star cap {cap}")
    return stars, peak


def star_min(stars, w_out, w_in, n_in, clock):
    """min over the star union of ``w_out . y + w_in . x`` (x = the first
    ``n_in`` predicate coordinates) and the predicate point attaining it."""
    best, arg = np.inf, None
    for s in stars:
        obj = w_out @ s.V
        obj[:n_in] += w_in
        v, a = _lp_min(s, obj, clock)
        v += float(w_out @ s.c)
        if v < best:
            best, arg = v, a
    return best, arg


def relu_approx_star(maps, lo, hi, pre, clock):
    """Tran et al. (FM 2019) approx-star: one star, one fresh predicate
    variable per unstable neuron with the triangle constraints
    ``b >= 0, b >= x, b <= u (x - l) / (u - l)``, ``l, u`` by LP on the current
    star (only for neurons the IBP/CROWN intermediates call unstable).
    Returns ``(star, n_new_vars)``."""
    s = box_star(lo, hi)
    n_new = 0
    for k, (W, b) in enumerate(maps):
        s = s.affine_map(W, b)
        if k == len(maps) - 1:
            break
        l_, u_ = pre[k]
        n = W.shape[0]
        dead = np.flatnonzero(u_ <= 0)
        unst = np.flatnonzero((l_ < 0) & (u_ > 0))
        lp_l, lp_u = {}, {}
        keep_lin, zero = [], list(dead)
        for i in unst:
            lo_i, _ = _lp_min(s, s.V[i], clock)
            hi_i, _ = _lp_min(s, -s.V[i], clock)
            lo_i, hi_i = lo_i + s.c[i], -hi_i + s.c[i]
            if lo_i >= 0:
                keep_lin.append(i)
            elif hi_i <= 0:
                zero.append(i)
            else:
                lp_l[int(i)], lp_u[int(i)] = lo_i, hi_i
        tri = sorted(lp_l)
        m = s.n_pred
        E = len(tri)
        c = s.c.copy()
        V = np.hstack([s.V, np.zeros((n, E))])
        c[zero] = 0.0
        V[zero, :] = 0.0
        rows, rhs = [], []
        Cold = np.hstack([s.C, np.zeros((s.C.shape[0], E))])
        for j, i in enumerate(tri):
            xi = np.concatenate([s.V[i], np.zeros(E)])      # x_i = c_i + xi.a
            bj = np.zeros(m + E)
            bj[m + j] = 1.0
            l, u = lp_l[i], lp_u[i]
            rows.append(-bj)                                  # b >= 0
            rhs.append(0.0)
            rows.append(xi - bj)                              # b >= x
            rhs.append(-s.c[i])
            lam = u / (u - l)
            rows.append(bj - lam * xi)                        # b <= lam (x - l)
            rhs.append(lam * (s.c[i] - l))
            c[i] = 0.0
            V[i, :] = bj
        C_ = np.vstack([Cold] + ([np.array(rows)] if rows else []))
        d_ = np.concatenate([s.d, np.array(rhs, float)])
        s = Star(c, V, C_, d_)
        n_new += E
    return s, n_new


# ------------------------------------------------------------- big-M MILP

def relu_milp_model(maps, lo, hi, pre, out_bounds):
    """Tjeng et al.: z = W a + b; a = ReLU(z) with one binary per unstable
    neuron; big-M from the IBP/CROWN bounds ``pre``.  Sparse."""
    D = len(lo)
    vlo, vhi, integ = [np.asarray(lo, float)], [np.asarray(hi, float)], \
        [np.zeros(D)]
    rows, cols, vals, rl, ru = [], [], [], [], []
    nv, r = D, 0
    prev = np.arange(D)
    n_bin = 0

    def add_row(cs, vs, lb, ub):
        nonlocal r
        rows.extend([r] * len(cs))
        cols.extend(cs)
        vals.extend(vs)
        rl.append(lb)
        ru.append(ub)
        r += 1

    out_idx = None
    for k, (W, b) in enumerate(maps):
        n = W.shape[0]
        l, u = (pre[k] if k < len(maps) - 1 else out_bounds)
        z0 = nv
        nv += n
        vlo.append(np.asarray(l, float))
        vhi.append(np.asarray(u, float))
        integ.append(np.zeros(n))
        Ws = sp.csr_matrix(W)
        for i in range(n):
            st, en = Ws.indptr[i], Ws.indptr[i + 1]
            add_row([z0 + i] + list(prev[Ws.indices[st:en]]),
                    [1.0] + list(-Ws.data[st:en]), float(b[i]), float(b[i]))
        if k == len(maps) - 1:
            out_idx = np.arange(z0, z0 + n)
            break
        a0 = nv
        nv += n
        vlo.append(np.maximum(l, 0.0))
        vhi.append(np.maximum(u, 0.0))
        integ.append(np.zeros(n))
        unst = np.flatnonzero((l < 0) & (u > 0))
        d0 = nv
        nv += unst.size
        vlo.append(np.zeros(unst.size))
        vhi.append(np.ones(unst.size))
        integ.append(np.ones(unst.size))
        n_bin += unst.size
        dmap = {int(i): d0 + j for j, i in enumerate(unst)}
        for i in range(n):
            zi, ai = z0 + i, a0 + i
            if l[i] >= 0:
                add_row([ai, zi], [1.0, -1.0], 0.0, 0.0)
            elif u[i] <= 0:
                vlo[-2][i] = vhi[-2][i] = 0.0
            else:
                di = dmap[i]
                add_row([ai, zi], [1.0, -1.0], 0.0, np.inf)          # a >= z
                add_row([ai, zi, di], [1.0, -1.0, -float(l[i])],
                        -np.inf, -float(l[i]))                       # a <= z - l(1-d)
                add_row([ai, di], [1.0, -float(u[i])], -np.inf, 0.0)  # a <= u d
        prev = np.arange(a0, a0 + n)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    return dict(con=LinearConstraint(A, rl, ru),
                bnd=Bounds(np.concatenate(vlo), np.concatenate(vhi)),
                integ=np.concatenate(integ), nv=nv, out=out_idx, n_in=D,
                n_bin=int(n_bin), n_row=int(r))


def relu_milp_min(m, w_out, w_in, n_x, clock):
    """One MILP: min w_out . y + w_in . x.  Returns (primal, dual bound, x*,
    status, nodes)."""
    c = np.zeros(m["nv"])
    c[m["out"]] += w_out
    c[:n_x] += w_in
    left = clock.left()
    if left <= 0:
        raise Timeout()
    res = milp(c, constraints=m["con"], integrality=m["integ"],
               bounds=m["bnd"], options={"time_limit": max(left, 0.01)})
    # the dual bound only from an optimal or limit-stopped solve
    db = milp_dual_bound(res, "E18.relu_milp_min")
    if db is None and int(res.status) == 0 and res.fun is not None:
        # HiGHS reports no MIP dual bound when presolve leaves no integer
        # variable (an LP) -- the optimum is then exact; with integers left
        # it stopped at mip_rel_gap = 1e-4 / mip_abs_gap = 1e-6, so this
        # lower bound is sound either way.
        f_ = float(res.fun)
        db = f_ - 1e-4 * abs(f_) - 1e-6
    return (None if res.fun is None else float(res.fun), db,
            None if res.x is None else res.x[:m["n_in"]].copy(),
            int(res.status), int(getattr(res, "mip_node_count", 0) or 0))


# ====================================================================
#                  auto_LiRPA and alpha,beta-CROWN
# ====================================================================

_TORCH = {}


def _torch_import():
    if "ok" in _TORCH:
        return _TORCH["ok"]
    try:
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.set_default_dtype(torch.float64)
        from auto_LiRPA import BoundedModule, BoundedTensor
        from auto_LiRPA.perturbations import PerturbationLpNorm
        _TORCH.update(torch=torch, BM=BoundedModule, BT=BoundedTensor,
                      PLN=PerturbationLpNorm)
        _TORCH["ok"] = True
    except Exception as exc:                                  # pragma: no cover
        _TORCH["ok"] = False
        _TORCH["error"] = f"{type(exc).__name__}: {exc}"
    return _TORCH["ok"]


def _abc_import():
    if "abc_ok" in _TORCH:
        return _TORCH["abc_ok"]
    try:
        # the Windows application-control policy blocks a scikit-learn DLL
        # that skl2onnx drags in; alpha,beta-CROWN only uses skl2onnx for
        # sklearn models, so stub the three helpers it imports.
        for m in ("skl2onnx", "skl2onnx.helpers",
                  "skl2onnx.helpers.onnx_helper"):
            sys.modules.setdefault(m, types.ModuleType(m))
        for a in ("select_model_inputs_outputs", "save_onnx_model",
                  "enumerate_model_node_outputs"):
            setattr(sys.modules["skl2onnx.helpers.onnx_helper"], a, None)
        if ABCROWN_DIR not in sys.path:
            sys.path.insert(0, ABCROWN_DIR)
        with _quiet():
            from api import (ABCrownSolver, ConfigBuilder, IOConstraints,
                             input_vars, output_vars)
        _TORCH.update(ABC=ABCrownSolver, CB=ConfigBuilder, IOC=IOConstraints,
                      iv=input_vars, ov=output_vars)
        _TORCH["abc_ok"] = True
    except Exception as exc:                                  # pragma: no cover
        _TORCH["abc_ok"] = False
        _TORCH["abc_error"] = f"{type(exc).__name__}: {exc}"
    return _TORCH["abc_ok"]


@contextlib.contextmanager
def _quiet():
    buf_o, buf_e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_o), contextlib.redirect_stderr(buf_e):
        yield


def torch_model(rn, relational=False):
    torch = _TORCH["torch"]
    nn = torch.nn
    layers = []
    for k, (W, b) in enumerate(rn.maps):
        lin = nn.Linear(W.shape[1], W.shape[0]).double()
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(np.ascontiguousarray(W)))
            lin.bias.copy_(torch.from_numpy(np.ascontiguousarray(b)))
        layers.append(lin)
        if k < len(rn.maps) - 1:
            layers.append(nn.ReLU())
    seq = nn.Sequential(*layers)
    if not relational:
        return seq.eval()
    n_x = rn.n_x

    class Rel(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq = seq

        def forward(self, v):
            return torch.cat([self.seq(v), v[:, :n_x]], dim=1)
    return Rel().eval()


def lirpa_bounds(bm, lo, hi, Cm, method):
    """auto_LiRPA lower bounds of ``Cm @ out`` over the box (and upper)."""
    torch = _TORCH["torch"]
    lo_t = torch.from_numpy(np.asarray(lo, float))[None]
    hi_t = torch.from_numpy(np.asarray(hi, float))[None]
    ptb = _TORCH["PLN"](norm=np.inf, x_L=lo_t, x_U=hi_t)
    bx = _TORCH["BT"]((lo_t + hi_t) / 2.0, ptb)
    Ct = torch.from_numpy(np.asarray(Cm, float))[None]
    with torch.no_grad() if method in ("IBP", "CROWN") else \
            contextlib.nullcontext():
        with _quiet():
            lb, ub = bm.compute_bounds(x=(bx,), C=Ct, method=method)
    return lb.detach().numpy()[0].astype(float), \
        ub.detach().numpy()[0].astype(float)


def abcrown_verify(model, lo, hi, rows, rhs, T):
    """alpha,beta-CROWN: prove ``rows @ out > rhs`` (all rows).  Returns
    (status, secs, domains visited, counterexample or None)."""
    torch = _TORCH["torch"]
    D = len(lo)
    n_out = rows.shape[1]
    x = _TORCH["iv"]((D,))
    y = _TORCH["ov"](n_out)
    lo_t = torch.from_numpy(np.asarray(lo, float))
    hi_t = torch.from_numpy(np.asarray(hi, float))
    ic = (x >= lo_t) & (x <= hi_t)
    oc = None
    for r_, c_ in zip(rows, rhs):
        expr = None
        for j in np.flatnonzero(r_):
            term = float(r_[j]) * y[int(j)]
            expr = term if expr is None else expr + term
        cl = expr > float(c_)
        oc = cl if oc is None else (oc & cl)
    cfg = (_TORCH["CB"].from_defaults()
           .set("general/device", "cpu")
           .set("general/double_fp", True)
           .set("general/complete_verifier", "bab")
           .set("bab/timeout", float(T))
           .set("general/seed", 100))
    t0 = time.perf_counter()
    with _quiet():
        cons = _TORCH["IOC"](input_vars=x, output_vars=y, input_constraint=ic,
                             output_constraint=oc)
        solver = _TORCH["ABC"](model, x, y, config=cfg)
        res = solver.verify(constraints=cons)
    secs = time.perf_counter() - t0
    st = res.stats or {}
    doms = None
    try:
        doms = int(sum(int(b[2]) for b in (st.get("bab") or [])))
    except Exception:
        doms = None
    cex = None
    ae = st.get("attack_examples")
    if ae is not None:
        try:
            cex = np.asarray(ae.detach().cpu().numpy(), float).reshape(-1)[:D]
        except Exception:
            cex = None
    return str(res.status), secs, doms, cex


def abc_status(s):
    s = s.lower()
    if s in ("safe", "verified", "safe-incomplete") or s.startswith("safe"):
        return "PROVED"
    if "unsafe" in s or "falsified" in s:
        return "CEX"
    if "timeout" in s:
        return "TIMEOUT"
    return "UNKNOWN"


# ====================================================================
#                       per-instance setup (worker)
# ====================================================================

_INST = {}


def _is784(name):
    return BV.group_of(name) in ("mnist-d1", "fashion", "mnist-d2")


def s_list(name):
    if BV.is_pwl_name(name):
        return [None]
    return list(S_784) if _is784(name) else list(S_BOUND)


def all_query_boxes(name, spec, arrays):
    if spec["type"] == "cls":
        return [(q["lo"], q["hi"]) for q in BV.robust_queries(spec, arrays)]
    return [(b["lo"], b["hi"]) for b in BV.box_queries(spec)]


def conversion_ranges(net, boxes):
    """Union over every released query of sound per-coordinate ranges of
    each KAN layer's input (layer 1: the boxes; deeper: KAN IBP)."""
    L = len(net.layers)
    a = [np.full(ly.n_in, np.inf) for ly in net.layers]
    b = [np.full(ly.n_in, -np.inf) for ly in net.layers]
    for lo, hi in boxes:
        if L > 1:
            _, _, bx = E13.ibp_boxes(net, lo, hi)
        else:
            bx = [(np.asarray(lo, float), np.asarray(hi, float))]
        for l in range(L):
            a[l] = np.minimum(a[l], bx[l][0])
            b[l] = np.maximum(b[l], bx[l][1])
    return [(a[l], b[l]) for l in range(L)]


def setup(name):
    """Load the instance, convert once per s (cached per worker)."""
    if name in _INST:
        return _INST[name]
    net, spec, arrays = BV.load(name)
    t0 = time.perf_counter()
    boxes = all_query_boxes(name, spec, arrays)
    convs = {}
    info = {}
    import pickle
    cp = CACHE / f"{name}_ERR{ERR_N}_s{'-'.join(map(str, s_list(name)))}.pkl"
    if cp.exists():
        convs, info = pickle.loads(cp.read_bytes())
        _INST[name] = dict(net=net, spec=spec, arrays=arrays, convs=convs,
                           info=info, boxes=boxes, torch={})
        return _INST[name]
    if BV.is_pwl_name(name):
        rn = convert_pwl(net)
        convs[None] = rn
        info[None] = dict(convert_secs=time.perf_counter() - t0)
    else:
        rng = conversion_ranges(net, boxes)
        t_rng = time.perf_counter() - t0
        for s in s_list(name):
            t1 = time.perf_counter()
            rn = convert_cubic(net, rng, s)
            convs[s] = rn
            info[s] = dict(convert_secs=time.perf_counter() - t1 + t_rng,
                           ranges_secs=t_rng)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps((convs, info)))
    os.replace(tmp, cp)
    _INST[name] = dict(net=net, spec=spec, arrays=arrays, convs=convs,
                       info=info, boxes=boxes, torch={})
    return _INST[name]


def bounded_module(name, s, relational):
    ins = setup(name)
    key = (s, relational)
    if key not in ins["torch"]:
        torch = _TORCH["torch"]
        model = torch_model(ins["convs"][s], relational)
        D = ins["convs"][s].D
        with _quiet():
            bm = _TORCH["BM"](model, torch.zeros(1, D, dtype=torch.float64),
                              device="cpu",
                              bound_opts={"optimize_bound_args":
                                          {"iteration": 20}})
        ins["torch"][key] = (model, bm)
    return ins["torch"][key]


# ====================================================================
#            conversion gates (run once per instance in a worker)
# ====================================================================

def conversion_gate(name):
    ins = setup(name)
    net = ins["net"]
    rows = []
    rng = np.random.default_rng(EQ_SEED)
    boxes = ins["boxes"]
    lo_all = np.min([b[0] for b in boxes], axis=0)
    hi_all = np.max([b[1] for b in boxes], axis=0)
    for s, rn in ins["convs"].items():
        r = dict(kind="net", instance=name, arm=BV.task_arm(name)[1],
                 s=s, **size_row(net, rn), **ins["info"][s])
        if rn.meta["arm"] == "pwl":
            # spanning and exceeding the query boxes: every layer's grid
            # widened by 2 on both sides, plus the query boxes themselves
            ly = net.layers[0]
            g0 = min(ly.grid_min - 2.0, float(lo_all.min()) - 0.5)
            g1 = max(ly.grid_max + 2.0, float(hi_all.max()) + 0.5)
            d = net.widths[0]
            n_half = EQ_N // 2
            X = np.vstack([rng.uniform(g0, g1, size=(n_half, d)),
                           np.vstack([lo + (hi - lo) * rng.uniform(
                               size=(max(1, (EQ_N - n_half) // len(boxes)),
                                     d)) for lo, hi in boxes])])
            err = float(np.max(np.abs(rn.forward(X) - net.forward(X))))
            r.update(equiv_n=int(len(X)), equiv_max_abs=err,
                     equiv_span=[g0, g1])
        else:
            # N_aug(x, e(x)) == KAN(x) with e(x) the true per-node errors,
            # and e(x) inside the certified local error box of its query
            nq = min(len(boxes), 40)
            pick = np.linspace(0, len(boxes) - 1, nq).round().astype(int)
            worst_eq, worst_out = 0.0, 0.0
            for bi in pick:
                lo, hi = boxes[bi]
                vlo, vhi, _ = input_box(rn, net, lo, hi, local=True)
                X = lo + (hi - lo) * rng.uniform(size=(250, len(lo)))
                Hs = X
                E = []
                for l, ly in enumerate(net.layers):
                    blk = rn.blocks[l]
                    z_true = ly.forward(Hs)
                    hin = np.maximum(Hs @ blk["Win"].T + blk["bin"], 0.0)
                    z_int = hin @ blk["Wout"].T + blk["cout"]
                    E.append(z_true - z_int)
                    Hs = z_true
                V = np.hstack([X] + E)
                worst_eq = max(worst_eq, float(np.max(np.abs(
                    rn.forward(V) - net.forward(X)))))
                out = np.maximum(vlo[None, :] - V, V - vhi[None, :])
                worst_out = max(worst_out, float(out.max()))
            r.update(aug_equiv_max_abs=worst_eq,
                     err_outside_local_box=worst_out, aug_n_boxes=int(nq),
                     err_glob_width=[float(np.mean(g[1] - g[0]))
                                     for g in rn.glob],
                     err_margin_max=rn.meta["err_margin_max"])
        rows.append(r)
    return rows


# ====================================================================
#                             ReLU side
# ====================================================================

def _robust_spec(n_out, label):
    js = [j for j in range(n_out) if j != label]
    Cm = np.zeros((len(js), n_out))
    for i, j in enumerate(js):
        Cm[i, label], Cm[i, j] = 1.0, -1.0
    return Cm, js


def relu_robust(name, q, am, ax, methods):
    """Every ReLU-side method on one robustness query."""
    ins = setup(name)
    net = ins["net"]
    x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
    n_out = net.widths[-1]
    Cm, js = _robust_spec(n_out, label)
    out = []
    for s in s_list(name):
        rn = ins["convs"][s]
        tag = "" if s is None else f"@s{s}"
        variants = [("", True)]
        if s is not None and "relu-crown" in methods:
            variants.append(("-glob", False))
        for vtag, local in variants:
            vlo, vhi, s_prep = input_box(rn, net, lo, hi, local=local)
            base = dict(kind="query", side="relu", instance=name,
                        arm=BV.task_arm(name)[1], qid=q["qid"],
                        eps=float(eps), label=int(label), s=s,
                        frontier_log10_layer1=frontier_log10(net.layers[0],
                                                             lo, hi),
                        ebox=("local" if local else "global")
                        if s is not None else None,
                        prep_secs=float(s_prep), attack_margin=float(am),
                        n_x=int(rn.n_x), D=int(rn.D))
            n_x = rn.n_x

            def emit(member, bound, own_x, secs, **extra):
                mb = member + vtag + tag
                if bound is None or extra.get("timeout"):
                    v, src, ok = "UNKNOWN", None, None
                    if extra.get("timeout"):
                        v = "TIMEOUT"
                else:
                    ox = None if own_x is None else np.asarray(own_x)[:n_x]
                    v, src, ok = E15._robust_verdict(net, bound, ox, lo, hi,
                                                     label, am, ax,
                                                     member + "-argmin")
                out.append(dict(base, member=mb, method=member, bound=_f(bound),
                                verdict=v, witness_source=src,
                                cex_confirmed=ok, secs=_f(secs), **extra))

            # ---- own IBP / CROWN
            t0 = time.perf_counter()
            pre_i = ibp(rn.maps, vlo, vhi)
            ol, oh = pre_i[-1]
            m_ibp = float(min(ol[label] - oh[j] for j in js))
            emit("relu-ibp", m_ibp, None, time.perf_counter() - t0 + s_prep,
                 unstable=n_unstable(pre_i[:-1]), cert_lo=ol.tolist(),
                 cert_hi=oh.tolist())
            if vtag == "-glob":
                t0 = time.perf_counter()
                pre_c = crown_pre(rn.maps, vlo, vhi)
                lb, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, Cm, vlo, vhi)
                emit("relu-crown", float(lb.min()), None,
                     time.perf_counter() - t0 + s_prep,
                     unstable=n_unstable(pre_c))
                continue
            t0 = time.perf_counter()
            pre_c = crown_pre(rn.maps, vlo, vhi)
            lb, Lam = backward(rn.maps, pre_c, len(rn.maps) - 1, Cm, vlo, vhi)
            jmin = int(np.argmin(lb))
            xs = np.where(Lam[jmin] >= 0, vlo, vhi)       # concretisation argmin
            s_crown = time.perf_counter() - t0
            nI = np.eye(n_out)
            olo, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, nI, vlo, vhi)
            ohi, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, -nI, vlo, vhi)
            emit("relu-crown", float(lb.min()), xs, s_crown + s_prep,
                 unstable=n_unstable(pre_c), cert_lo=olo.tolist(),
                 cert_hi=(-ohi).tolist())
            unst = n_unstable(pre_c)
            # ---- approx star (triangle), Tran et al.
            if "relu-astar" in methods:
                clock = Clock(T_LIM - s_prep)
                LPC.n = 0
                try:
                    st_, nnew = relu_approx_star(rn.maps, vlo, vhi, pre_c,
                                                 clock)
                    best, arg = np.inf, None
                    for j in js:
                        w = np.zeros(n_out)
                        w[label], w[j] = 1.0, -1.0
                        v_, a_ = star_min([st_], w, np.zeros(n_x), n_x, clock)
                        if v_ < best:
                            best, arg = v_, a_
                    secs = clock.secs() + s_prep
                    lps = int(LPC.n)
                    olo_s, ohi_s = st_.bounds()           # hull, not timed
                    emit("relu-astar", float(best),
                         None if arg is None else arg[:n_x], secs, lps=lps,
                         n_new_vars=int(nnew), unstable=unst,
                         cert_lo=olo_s.tolist(), cert_hi=ohi_s.tolist())
                except Timeout:
                    emit("relu-astar", None, None, clock.secs() + s_prep,
                         timeout=True, lps=int(LPC.n), unstable=unst)
            # ---- auto_LiRPA
            if _torch_import() and any(m.startswith("lirpa") for m in methods):
                model, bm = bounded_module(name, s, False)
                for mth, mb in (("CROWN", "lirpa-crown"),
                                ("alpha-CROWN", "lirpa-alpha")):
                    if mb not in methods:
                        continue
                    t0 = time.perf_counter()
                    try:
                        lbt, _ = lirpa_bounds(bm, vlo, vhi, Cm, mth)
                        emit(mb, float(lbt.min()), None,
                             time.perf_counter() - t0 + s_prep)
                    except Exception as exc:
                        emit(mb, None, None, time.perf_counter() - t0,
                             error=f"{type(exc).__name__}: {exc}"[:300])
            complete = s is None or s in S_COMPLETE or _is784(name)
            if not complete:
                continue
            # ---- exact star
            if "relu-star" in methods:
                clock = Clock(T_LIM - s_prep)
                LPC.n = 0
                try:
                    stars, peak = relu_exact_star(rn.maps, vlo, vhi, pre_c,
                                                  clock)
                    best, arg = np.inf, None
                    for j in js:
                        w = np.zeros(n_out)
                        w[label], w[j] = 1.0, -1.0
                        v_, a_ = star_min(stars, w, np.zeros(n_x), n_x, clock)
                        if v_ < best:
                            best, arg = v_, a_
                    emit("relu-star", float(best), arg, clock.secs() + s_prep,
                         stars_out=len(stars), stars_peak=int(peak),
                         lps=int(LPC.n), unstable=unst)
                except Timeout:
                    emit("relu-star", None, None, clock.secs() + s_prep,
                         timeout=True, lps=int(LPC.n), unstable=unst)
                except RuntimeError as exc:
                    emit("relu-star", None, None, clock.secs() + s_prep,
                         timeout=True, capped=str(exc), lps=int(LPC.n),
                         unstable=unst)
            # ---- big-M MILP
            if "relu-milp" in methods:
                clock = Clock(T_LIM - s_prep)
                m = relu_milp_model(rn.maps, vlo, vhi, pre_c, (olo, -ohi))
                dual, prim, wit, st_all, nodes = np.inf, np.inf, None, 0, 0
                n_done = 0
                try:
                    for j in js:
                        w = np.zeros(n_out)
                        w[label], w[j] = 1.0, -1.0
                        f_, db, x_, st_, nd = relu_milp_min(
                            m, w, np.zeros(n_x), n_x, clock)
                        nodes += nd
                        st_all = max(st_all, st_)
                        # a time-limited solve still certifies its rival when
                        # its dual bound is positive
                        dual = min(dual, db if db is not None else -np.inf)
                        if st_ == 0 or (db is not None and db > 0):
                            n_done += 1
                        if f_ is not None and f_ < prim:
                            prim, wit = f_, x_
                        if st_ != 0 and not (db is not None and db > 0):
                            break
                except Timeout:
                    pass
                secs = clock.secs() + s_prep
                to = n_done < len(js)
                if to or (st_all != 0 and not dual > 0):
                    # the time limit hit before a certificate: a re-executed
                    # MILP incumbent still falsifies
                    v_, src, ok = E15._robust_verdict(
                        net, None, None if wit is None else wit[:n_x], lo, hi,
                        label, None, None, "relu-milp-argmin")
                    out.append(dict(base, member="relu-milp" + tag,
                                    method="relu-milp",
                                    bound=_f(dual if np.isfinite(dual) else None),
                                    verdict=("FALSIFIED" if v_ == "FALSIFIED"
                                             else "TIMEOUT"),
                                    witness_source=src, cex_confirmed=ok,
                                    secs=_f(secs), timeout=True, n_bin=m["n_bin"],
                                    n_var=m["nv"], n_row=m["n_row"],
                                    mip_nodes=nodes, milp_status=st_all,
                                    unstable=unst))
                else:
                    emit("relu-milp", float(dual), wit, secs, n_bin=m["n_bin"],
                         n_var=m["nv"], n_row=m["n_row"], mip_nodes=nodes,
                         milp_status=st_all, margin_fun=_f(prim),
                         unstable=unst)
            # ---- alpha,beta-CROWN
            if "abcrown" in methods and _torch_import() and _abc_import():
                model, _ = bounded_module(name, s, False)
                T = max(T_LIM - s_prep, 1.0)
                try:
                    status, secs, doms, cex = abcrown_verify(
                        model, vlo, vhi, Cm, np.zeros(len(js)), T)
                    kind = abc_status(status)
                    secs += s_prep
                    if kind == "PROVED":
                        out.append(dict(base, member="abcrown" + tag,
                                        method="abcrown", bound=None,
                                        verdict="ROBUST", abc_status=status,
                                        secs=_f(secs), bab_domains=doms,
                                        unstable=unst, witness_source=None,
                                        cex_confirmed=None))
                    else:
                        v_, src, ok = E15._robust_verdict(
                            net, None, None if cex is None else cex[:n_x], lo,
                            hi, label, am, ax, "abcrown-cex")
                        if v_ != "FALSIFIED":
                            v_ = "TIMEOUT" if (kind == "TIMEOUT" or
                                               secs >= T_LIM) else "UNKNOWN"
                        out.append(dict(base, member="abcrown" + tag,
                                        method="abcrown", bound=None,
                                        verdict=v_, abc_status=status,
                                        secs=_f(secs), bab_domains=doms,
                                        unstable=unst, witness_source=src,
                                        cex_confirmed=ok,
                                        timeout=bool(v_ == "TIMEOUT")))
                except Exception as exc:
                    out.append(dict(base, member="abcrown" + tag,
                                    method="abcrown", bound=None,
                                    verdict="ERROR", secs=None,
                                    error=f"{type(exc).__name__}: {exc}"[:400]))
    return out


def relu_box(name, b, samp, s_verdict, funs, methods):
    """Every ReLU-side method on one box (regression) query."""
    ins = setup(name)
    net = ins["net"]
    lo, hi = b["lo"], b["hi"]
    n_out = net.widths[-1]
    out = []
    for s in s_list(name):
        rn = ins["convs"][s]
        tag = "" if s is None else f"@s{s}"
        variants = [("", True)] + ([("-glob", False)] if s is not None else [])
        for vtag, local in variants:
            vlo, vhi, s_prep = input_box(rn, net, lo, hi, local=local)
            n_x = rn.n_x
            base = dict(kind="box", side="relu", instance=name,
                        arm=BV.task_arm(name)[1], qid=b["qid"],
                        prop=b["prop"], rule=b["rule"], s=s,
                        ebox=("local" if local else "global")
                        if s is not None else None,
                        prep_secs=float(s_prep), n_x=int(n_x), D=int(rn.D))

            def emit(member, cert, secs, exact=False, wit=None, **extra):
                if cert is None:
                    out.append(dict(base, member=member + vtag + tag,
                                    method=member, verdict=("TIMEOUT" if
                                                            extra.get("timeout")
                                                            else "UNKNOWN"),
                                    bound=None, secs=_f(secs), **extra))
                    return
                v, _ = E15._box_verdict(b["rule"], b["threshold"], b["target"],
                                        cert, samp)
                src, ok = None, None
                if v is None:
                    if s_verdict:
                        v, src, ok = "FALSIFIED", "sample", True
                    elif exact and wit is not None:
                        v, src, ok = "FALSIFIED", "argmin", True
                    else:
                        v = "UNKNOWN"
                cs = all(cert[k][0] <= samp[k][0] + BOX_TOL and
                         cert[k][1] >= samp[k][1] - BOX_TOL for k in cert)
                wr = float(np.mean([(cert[k][1] - cert[k][0])
                                    / max(samp[k][1] - samp[k][0], 1e-12)
                                    for k in cert]))
                out.append(dict(base, member=member + vtag + tag,
                                method=member, verdict=v,
                                bound=_f(E15._box_bound(b["rule"], b["threshold"],
                                                        b["target"], cert)),
                                cert={k: [float(a), float(c)]
                                      for k, (a, c) in cert.items()},
                                width_ratio=wr, box_sound=bool(cs),
                                witness_source=src, cex_confirmed=ok,
                                secs=_f(secs), **extra))

            def interval(zlo, zhi):
                return {fn[0]: E15._interval_of(fn, lo, hi, zlo, zhi)
                        for fn in funs}

            t0 = time.perf_counter()
            pre_i = ibp(rn.maps, vlo, vhi)
            emit("relu-ibp", interval(*pre_i[-1]),
                 time.perf_counter() - t0 + s_prep,
                 unstable=n_unstable(pre_i[:-1]))
            t0 = time.perf_counter()
            pre_c = crown_pre(rn.maps, vlo, vhi)
            nI = np.eye(n_out)
            zlo, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, nI, vlo, vhi)
            zhi, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, -nI, vlo, vhi)
            zhi = -zhi
            emit("relu-crown", interval(zlo, zhi),
                 time.perf_counter() - t0 + s_prep, unstable=n_unstable(pre_c))
            unst = n_unstable(pre_c)
            if vtag == "-glob":
                continue
            if "relu-astar" in methods:
                clock = Clock(T_LIM - s_prep)
                LPC.n = 0
                try:
                    st_, nnew = relu_approx_star(rn.maps, vlo, vhi, pre_c,
                                                 clock)
                    cert = {}
                    for fn in funs:
                        _, au, az, cc = fn
                        mn, _ = star_min([st_], az, au, n_x, clock)
                        mx, _ = star_min([st_], -az, -au, n_x, clock)
                        cert[fn[0]] = (mn + cc, -mx + cc)
                    emit("relu-astar", cert, clock.secs() + s_prep,
                         lps=int(LPC.n), n_new_vars=int(nnew), unstable=unst)
                except Timeout:
                    emit("relu-astar", None, clock.secs() + s_prep,
                         timeout=True, lps=int(LPC.n), unstable=unst)
            if _torch_import() and any(m.startswith("lirpa") for m in methods):
                model, bm = bounded_module(name, s, False)
                for mth, mb in (("CROWN", "lirpa-crown"),
                                ("alpha-CROWN", "lirpa-alpha")):
                    if mb not in methods:
                        continue
                    t0 = time.perf_counter()
                    try:
                        Cb = np.vstack([np.eye(n_out), -np.eye(n_out)])
                        lbt, _ = lirpa_bounds(bm, vlo, vhi, Cb, mth)
                        emit(mb, interval(lbt[:n_out], -lbt[n_out:]),
                             time.perf_counter() - t0 + s_prep)
                    except Exception as exc:
                        emit(mb, None, time.perf_counter() - t0,
                             error=f"{type(exc).__name__}: {exc}"[:300])
            if not (s is None or s in S_COMPLETE):
                continue
            # ---- exact star, relational functional of (u, z)
            if "relu-star" in methods:
                clock = Clock(T_LIM - s_prep)
                LPC.n = 0
                try:
                    stars, peak = relu_exact_star(rn.maps, vlo, vhi, pre_c,
                                                  clock)
                    cert = {}
                    for fn in funs:
                        _, au, az, cc = fn
                        mn, _ = star_min(stars, az, au, n_x, clock)
                        mx, _ = star_min(stars, -az, -au, n_x, clock)
                        cert[fn[0]] = (mn + cc, -mx + cc)
                    emit("relu-star", cert, clock.secs() + s_prep,
                         stars_out=len(stars), stars_peak=int(peak),
                         lps=int(LPC.n), unstable=unst)
                except (Timeout, RuntimeError) as exc:
                    emit("relu-star", None, clock.secs() + s_prep, timeout=True,
                         lps=int(LPC.n), unstable=unst,
                         capped=(str(exc) if isinstance(exc, RuntimeError)
                                 else None))
            # ---- big-M MILP, relational
            if "relu-milp" in methods:
                clock = Clock(T_LIM - s_prep)
                m = relu_milp_model(rn.maps, vlo, vhi, pre_c, (zlo, zhi))
                cert, nodes, st_all, wit = {}, 0, 0, None
                reexec = {k: list(v) for k, v in samp.items()}
                try:
                    for fn in funs:
                        _, au, az, cc = fn
                        ends = []
                        for sense in (1.0, -1.0):
                            f_, db, x_, st_, nd = relu_milp_min(
                                m, sense * az, sense * au, n_x, clock)
                            nodes += nd
                            st_all = max(st_all, st_)
                            if st_ != 0:
                                raise Timeout()
                            ends.append(sense * db + cc)
                            if x_ is not None:
                                xs = np.clip(x_[:n_x], lo, hi)
                                zz = net.forward(xs[None, :])[0]
                                val = float(au @ xs + az @ zz + cc)
                                reexec[fn[0]][0] = min(reexec[fn[0]][0], val)
                                reexec[fn[0]][1] = max(reexec[fn[0]][1], val)
                                rx = {k: tuple(v) for k, v in reexec.items()}
                                if wit is None and E15._box_verdict(
                                        b["rule"], b["threshold"], b["target"],
                                        rx, rx)[1]:
                                    wit = xs
                        cert[fn[0]] = (ends[0], ends[1])
                    emit("relu-milp", cert, clock.secs() + s_prep, exact=True,
                         wit=wit, n_bin=m["n_bin"], n_var=m["nv"],
                         n_row=m["n_row"], mip_nodes=nodes, milp_status=st_all,
                         unstable=unst)
                except Timeout:
                    emit("relu-milp", None, clock.secs() + s_prep, timeout=True,
                         n_bin=m["n_bin"], n_var=m["nv"], mip_nodes=nodes,
                         unstable=unst)
            # ---- alpha,beta-CROWN (relational model [z; u])
            if "abcrown" in methods and b["rule"] != "enclosure" and \
                    _torch_import() and _abc_import():
                model, _ = bounded_module(name, s, True)
                rows_, rhs_ = box_linear_spec(b, funs, n_out, n_x)
                T = max(T_LIM - s_prep, 1.0)
                try:
                    status, secs, doms, _ = abcrown_verify(model, vlo, vhi,
                                                           rows_, rhs_, T)
                    kind = abc_status(status)
                    v_ = "PROVED" if kind == "PROVED" else (
                        "FALSIFIED" if s_verdict else
                        ("TIMEOUT" if (kind == "TIMEOUT" or secs >= T_LIM)
                         else "UNKNOWN"))
                    out.append(dict(base, member="abcrown" + tag,
                                    method="abcrown", bound=None, verdict=v_,
                                    abc_status=status, secs=_f(secs + s_prep),
                                    bab_domains=doms, unstable=unst,
                                    witness_source=("sample" if v_ ==
                                                    "FALSIFIED" else None),
                                    cex_confirmed=(True if v_ == "FALSIFIED"
                                                   else None),
                                    timeout=bool(v_ == "TIMEOUT")))
                except Exception as exc:
                    out.append(dict(base, member="abcrown" + tag,
                                    method="abcrown", verdict="ERROR",
                                    bound=None, secs=None,
                                    error=f"{type(exc).__name__}: {exc}"[:400]))
    return out


def box_linear_spec(b, funs, n_out, n_x):
    """The box property as ``rows @ [z; u] > rhs`` (relational functionals
    ``a_z . z + a_u . u + c`` of E15's ``_functional``)."""
    rule, thr = b["rule"], b["threshold"]
    rows, rhs = [], []

    def vec(fn, sign):
        _, au, az, cc = fn
        return sign * np.concatenate([az, au]), cc

    f = {fn[0]: fn for fn in funs}
    if rule == "sup_y_lt":             # y < thr  <=>  -y > -thr
        r_, cc = vec(f["y"], -1.0)
        rows.append(r_)
        rhs.append(-thr + cc)
    elif rule == "inf_y_gt":
        r_, cc = vec(f["y"], 1.0)
        rows.append(r_)
        rhs.append(thr - cc)
    elif rule == "abs_y_le":
        r_, cc = vec(f["y"], -1.0)
        rows.append(r_)
        rhs.append(-thr + cc)
        r_, cc = vec(f["y"], 1.0)
        rows.append(r_)
        rhs.append(-thr - cc)
    elif rule == "euler_prey_pos":
        r_, cc = vec(f["S0"], 1.0)
        rows.append(r_)
        rhs.append(thr - cc)
    elif rule == "euler_in_T":
        tl, th = b["target"]["lo"], b["target"]["hi"]
        for i in range(len(tl)):
            fn = f[f"S{i}"]
            r_, cc = vec(fn, 1.0)
            rows.append(r_)
            rhs.append(tl[i] - cc)
            r_, cc = vec(fn, -1.0)
            rows.append(r_)
            rhs.append(-th[i] + cc)
    else:
        raise KeyError(rule)
    return np.array(rows), np.array(rhs, float)


# ====================================================================
#                   KAN-native side (the E15 harness)
# ====================================================================

class _Tap:
    """Counters wrapped around the solver calls the E15 harness makes."""
    deadline = None
    lp = 0
    marks = {}
    nodes = {}
    captured = {}


def _install_taps():
    if getattr(_Tap, "installed", False):
        return
    orig_lp = KSTAR.linprog

    def lp(*a, **k):
        # a hard wall-clock limit for KAN-native calls made outside the E15
        # harness (the 784-input exact star): same limit as the ReLU side
        if _Tap.deadline is not None and time.perf_counter() > _Tap.deadline:
            raise Timeout()
        _Tap.lp += 1
        return orig_lp(*a, **k)
    KSTAR.linprog = lp

    orig_reach = E15.reach

    def reach(net, star, mode="hybrid", **k):
        _finalize_mode()
        _Tap.marks["mode"] = mode
        _Tap.marks["lp0"] = _Tap.lp
        return orig_reach(net, star, mode=mode, **k)
    E15.reach = reach

    orig_vfs = E15.verify_from_stars

    def vfs(*a, **k):
        r = orig_vfs(*a, **k)
        _finalize_mode()
        return r
    E15.verify_from_stars = vfs

    def wrap_milp(mod, key):
        orig = mod.milp

        def m(*a, **k):
            r = orig(*a, **k)
            _Tap.nodes.setdefault(key, 0)
            _Tap.nodes[key] += int(getattr(r, "mip_node_count", 0) or 0)
            return r
        mod.milp = m
    wrap_milp(E6, "e6")
    wrap_milp(E15, "e15")

    orig_rr = E13.robust_rows

    def rr(*a, **k):
        res = orig_rr(*a, **k)
        _Tap.captured["attack"] = (res[1], res[2])
        return res
    E13.robust_rows = rr

    orig_hd = MN.attack_margin_hd

    def hd(*a, **k):
        res = orig_hd(*a, **k)
        _Tap.captured["attack"] = res
        return res
    MN.attack_margin_hd = hd
    _Tap.installed = True


def _finalize_mode():
    """Attribute the LPs since the last ``reach`` to its mode (robust rows:
    reach + verify_from_stars; box rows: reach + the functional's LPs, both
    inside E15's timed region)."""
    m = _Tap.marks.pop("mode", None)
    if m is not None:
        _Tap.marks.setdefault("lps", {})[m] = \
            _Tap.lp - _Tap.marks.get("lp0", _Tap.lp)


def _reset_taps():
    _Tap.lp = 0
    _Tap.marks = {}
    _Tap.nodes = {}
    _Tap.captured = {}


def kan_members(name, kind):
    ms = E15._members(name, kind)
    if kind == "robust" and not BV.is_pwl_name(name):
        ms = ms + ["pwa-milp-K4"]
    return ms


def kan_robust(name, qi):
    _install_taps()
    _reset_taps()
    rows = E15.run_robust_small(dict(name=name, q=[qi],
                                     members=kan_members(name, "robust")))
    lps = _Tap.marks.get("lps", {})
    for r in rows:
        r["side"] = "kan"
        m = r["member"]
        if m.startswith("star-"):
            r["lps"] = int(lps.get(m[5:], 0))
        if m == "exact-milp":
            r["mip_nodes"] = int(_Tap.nodes.get("e6", 0))
        if m == "pwa-milp-K4":
            r["mip_nodes"] = int(_Tap.nodes.get("e15", 0))
    am, ax = _Tap.captured["attack"]
    return rows, float(am), np.asarray(ax, float)


def kan_box(name, bi):
    _install_taps()
    _reset_taps()
    rows = E15.run_boxes(dict(name=name, q=[bi],
                              members=kan_members(name, "box")))
    _finalize_mode()
    lps = _Tap.marks.get("lps", {})
    for r in rows:
        r["side"] = "kan"
        if r["member"].startswith("star-"):
            r["lps"] = int(lps.get(r["member"][5:], 0))
        if r["member"] == "exact-milp" or r["member"] == "pwa-milp-K4":
            r["mip_nodes"] = int(_Tap.nodes.get("e15", 0))
    return rows


def kan_784(name, qi):
    _install_taps()
    _reset_taps()
    ins = setup(name)
    net = ins["net"]
    rows = E15.run_784(dict(name=name, q=[qi], recorded={}))
    am, ax = _Tap.captured["attack"]
    q = BV.robust_queries(ins["spec"], ins["arrays"])[qi]
    lo, hi, label = q["lo"], q["hi"], q["label"]
    base = {k: v for k, v in rows[0].items()
            if k in ("kind", "instance", "group", "arm", "qid", "pos", "idx",
                     "eps", "eps255", "label", "attack_margin",
                     "attack_witness")}
    t0 = time.perf_counter()
    m = BV.approx784_margin(net, lo, hi, label)
    secs = time.perf_counter() - t0
    v, src, ok = E15._robust_verdict(net, m, None, lo, hi, label, am, ax, None)
    rows.append(dict(base, member="star-approx", bound=float(m), verdict=v,
                     witness_source=src, cex_confirmed=ok, secs=float(secs)))
    if BV.is_pwl_name(name):
        # exact star on 784 inputs: split frontier is prod_p (cells met);
        # capped at MAX_STARS_784 -> refusal recorded as a timeout
        from kanverify import reach, verify_from_stars
        fr = frontier_log10(net.layers[0], lo, hi)
        t0 = time.perf_counter()
        _Tap.lp = 0
        _Tap.deadline = t0 + T_LIM
        try:
            inp = box_star(lo, hi)
            stars, st = reach(net, inp, mode="exact", max_stars=MAX_STARS_784,
                              tighten=True)
            r = verify_from_stars(net, stars, st, inp, q["x0"], q["eps"], label)
            cex_ok = (None if r.counterexample is None else bool(
                E15._misclassified(net, r.counterexample, label)))
            rows.append(dict(base, member="star-exact", bound=_f(r.margin),
                             verdict=r.status, secs=time.perf_counter() - t0,
                             stars_out=int(st.stars_out), lps=int(_Tap.lp),
                             cex_confirmed=cex_ok,
                             witness_source=("star" if cex_ok else None),
                             frontier_log10_layer1=fr))
        except (RuntimeError, Timeout) as exc:
            rows.append(dict(base, member="star-exact", bound=None,
                             verdict="TIMEOUT", timeout=True,
                             capped=(str(exc)[:200] if isinstance(
                                 exc, RuntimeError) else "time limit"),
                             secs=time.perf_counter() - t0, lps=int(_Tap.lp),
                             frontier_log10_layer1=fr))
        finally:
            _Tap.deadline = None
    for r in rows:
        r["side"] = "kan"
    return rows, float(am), np.asarray(ax, float)


# ====================================================================
#     per-edge tightness: one univariate function vs its hinge terms
# ====================================================================
#
# A degree-1 edge is phi(x) = sum_g a_g ReLU(x - t_g) on one scalar x in
# [l, u].  Native: the exact range, and the parallel pair (chord slope, as
# kanverify uses; and the optimal slope).  Hinge-wise, as a ReLU verifier sees
# the conversion: IBP (sum of per-hinge intervals), DeepZ-style parallel
# (per-hinge slope u/(u-l)), and the CROWN/DeepPoly triangle (chord upper,
# adaptive 0/1 lower slope).  Ranges: layer 1 from the query box, deeper
# layers from the *native* IBP boxes, identical for both sides.

EDGE_SAMPLES = 65


def _pwl_vals(x, t, a, c0):
    """``c0 + sum_g a_g ReLU(x - t_g)``; x (N,), t (k,), a (Q, k) -> (Q, N)."""
    return c0[:, None] + a @ np.maximum(x[None, :] - t[:, None], 0.0)


def _hull_area(x, y):
    """Area of conv{(x_i, y_i)} (monotone chain; 0 when degenerate)."""
    P = sorted(set(zip(np.round(x, 15).tolist(), np.round(y, 15).tolist())))
    if len(P) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    H = lower[:-1] + upper[:-1]
    xs = np.array([h[0] for h in H])
    ys = np.array([h[1] for h in H])
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def edge_metrics(l, u, t, a, c0, phi_true, native=None, err=None):
    """Per-edge metrics for the ``Q`` edges leaving one coordinate.

    ``t, a, c0``: the hinge form the ReLU verifier sees (``a`` (Q, k)).
    ``phi_true``: the true edge functions (callable, (N,) -> (Q, N)).
    ``native``: None (pwl: computed exactly from breakpoints) or kanverify's
    certified ``(slope, off_lo, off_hi, e_lo, e_hi)`` (cubic).
    ``err``: None or the certified conversion error ``(emin, emax)`` per edge
    (cubic), added to every hinge-wise quantity.
    Returns a dict of (Q,) arrays and the containment checks.
    """
    Q = a.shape[0]
    w = u - l
    inside = (t > l) & (t < u)
    pts = np.unique(np.concatenate([[l, u], t[inside]]))
    lg, ug = l - t, u - t
    # ---- hinge-wise IBP
    r_l, r_u = np.maximum(lg, 0.0), np.maximum(ug, 0.0)
    ibp_lo = c0 + np.minimum(a * r_l, a * r_u).sum(axis=1)
    ibp_hi = c0 + np.maximum(a * r_l, a * r_u).sum(axis=1)
    # ---- hinge-wise DeepZ parallel and CROWN triangle (unstable hinges)
    ui = np.flatnonzero(inside)
    lam = np.zeros_like(t)
    lam[ui] = ug[ui] / (ug[ui] - lg[ui])
    alpha = np.where(ug > -lg, 1.0, 0.0)
    act = t <= l
    au = np.abs(a[:, ui])
    dz_gap = (au * (lam[ui] * (-lg[ui]))[None, :]).sum(axis=1)
    m_dz = a[:, act].sum(axis=1) + (a[:, ui] * lam[ui][None, :]).sum(axis=1)
    tri_wl = (au * (alpha[ui] * (-lg[ui]))[None, :]).sum(axis=1)
    tri_wu = (au * ((1.0 - alpha[ui]) * ug[ui])[None, :]).sum(axis=1)
    tri_max = np.maximum(tri_wl, tri_wu)
    tri_area = w * (tri_wl + tri_wu) / 2.0
    n_unst = int(ui.size)
    pos = (a[:, ui] > 1e-12 * max(1.0, float(np.abs(a).max(initial=0.0))))
    neg = (a[:, ui] < -1e-12 * max(1.0, float(np.abs(a).max(initial=0.0))))
    opp = pos.any(axis=1) & neg.any(axis=1)
    n_unst_eff = (pos | neg).sum(axis=1)
    # ---- the hinge-form values at the breakpoints (exact for the hinge form)
    V = _pwl_vals(pts, t, a, c0)
    out = dict(n_unstable=np.full(Q, n_unst), n_unstable_eff=n_unst_eff,
               opposite=opp, width=np.full(Q, w),
               ibp_w=ibp_hi - ibp_lo, dz_gap=dz_gap, tri_max=tri_max,
               tri_area=tri_area)

    def gap_at(m):
        r = V - m[:, None] * pts[None, :]
        return r.max(axis=1) - r.min(axis=1)
    out["gap_phi_at_dz_slope"] = gap_at(m_dz)
    # ---- native
    if native is None:
        vt = phi_true(pts)
        m_ch = (vt[:, -1] - vt[:, 0]) / w if w > 0 else np.zeros(Q)
        r = vt - m_ch[:, None] * pts[None, :]
        out["nat_range_w"] = vt.max(axis=1) - vt.min(axis=1)
        out["nat_gap_chord"] = r.max(axis=1) - r.min(axis=1)
        # optimal slope: the minimax strip is attained at a pairwise slope
        if len(pts) >= 3:
            ii, jj = np.triu_indices(len(pts), 1)
            ms = (vt[:, jj] - vt[:, ii]) / (pts[jj] - pts[ii])[None, :]
            R = vt[:, None, :] - ms[:, :, None] * pts[None, None, :]
            out["nat_gap_opt"] = (R.max(axis=2) - R.min(axis=2)).min(axis=1)
        else:
            out["nat_gap_opt"] = out["nat_gap_chord"].copy()
        out["conv_area"] = np.array([_hull_area(pts, vt[q]) for q in range(Q)])
        nat_lo, nat_hi = vt.min(axis=1), vt.max(axis=1)
        strip = (m_ch, r.min(axis=1), r.max(axis=1))
    else:
        sl, ol, oh, el, eh = native
        out["nat_range_w"] = eh - el
        out["nat_gap_chord"] = oh - ol
        out["nat_gap_opt"] = np.full(Q, np.nan)
        out["conv_area"] = np.full(Q, np.nan)
        nat_lo, nat_hi = el, eh
        strip = (sl, ol, oh)
    out["nat_strip_area"] = out["nat_gap_chord"] * w
    ew = np.zeros(Q) if err is None else (err[1] - err[0])
    out["err_w"] = ew
    for k in ("ibp_w", "dz_gap", "tri_max"):
        out[k] = out[k] + ew
    out["tri_area"] = out["tri_area"] + ew * w
    # ---- containment checks on samples of the TRUE edge function
    xs = np.linspace(l, u, EDGE_SAMPLES) if w > 0 else np.array([l])
    ft = phi_true(xs)                                        # (Q, N)
    elo = 0.0 if err is None else err[0][:, None]
    ehi = 0.0 if err is None else err[1][:, None]
    # hinge-wise triangle bounds on the hinge form, plus the error interval
    Y = xs[None, :] - t[:, None]                             # (k, N)
    up_g = np.where(inside[:, None], lam[:, None] * (Y - lg[:, None]),
                    np.where(act[:, None], Y, 0.0))
    lo_g = np.where(inside[:, None], alpha[:, None] * Y,
                    np.where(act[:, None], Y, 0.0))
    Ap, An = np.maximum(a, 0.0), np.minimum(a, 0.0)
    U = c0[:, None] + Ap @ up_g + An @ lo_g + ehi
    L = c0[:, None] + Ap @ lo_g + An @ up_g + elo
    tol = 1e-9
    out["ok_tri"] = np.all((ft >= L - tol) & (ft <= U + tol), axis=1)
    m_s, o_l, o_h = strip
    out["ok_strip"] = np.all((ft >= m_s[:, None] * xs[None, :] + o_l[:, None]
                              - tol) &
                             (ft <= m_s[:, None] * xs[None, :] + o_h[:, None]
                              + tol), axis=1)
    if err is None:
        # pwl: the exact 1-D range is contained in the hinge-wise IBP range
        out["ok_range_in_ibp"] = (nat_lo >= ibp_lo - tol) & \
            (nat_hi <= ibp_hi + tol)
    else:
        # cubic: the true values lie in the converted IBP range (+ error)
        out["ok_range_in_ibp"] = np.all(
            (ft >= (ibp_lo + err[0])[:, None] - tol) &
            (ft <= (ibp_hi + err[1])[:, None] + tol), axis=1)
    out["ok_samples_in_native"] = np.all((ft >= nat_lo[:, None] - tol) &
                                         (ft <= nat_hi[:, None] + tol), axis=1)
    return out


EDGE_KEYS = ("n_unstable", "n_unstable_eff", "opposite", "width", "ibp_w",
             "dz_gap", "tri_max", "tri_area", "gap_phi_at_dz_slope",
             "nat_range_w", "nat_gap_chord", "nat_gap_opt", "conv_area",
             "nat_strip_area", "err_w", "ok_tri", "ok_strip",
             "ok_range_in_ibp", "ok_samples_in_native")


def edge_study(name):
    """Per-edge metrics on the query subset of one instance."""
    import crown_member as CM
    ins = setup(name)
    net = ins["net"]
    sel, _ = query_subset(name)
    boxes = [ins["boxes"][i] for i in sel]
    if _is784(name):
        boxes = boxes[:4]                       # 7,840+ edges per query
    recs = {}
    for qn, (lo, hi) in enumerate(boxes):
        _, _, bx = E13.ibp_boxes(net, lo, hi)
        for l, ly in enumerate(net.layers):
            rlo, rhi = bx[l]
            knots, poly = ly.pieces()
            for p in range(ly.n_in):
                l_, u_ = float(rlo[p]), float(rhi[p])
                phi = _edge_fn(ly, knots, poly, p)
                nat = None
                if not BV.is_pwl_name(name):
                    nat = CM.relax_coord(ly, p, l_, u_)
                for s, rn in ins["convs"].items():
                    blk = rn.blocks[l]
                    rows = np.flatnonzero(blk["hinge_p"] == p)
                    t = blk["hinge_t"][rows]
                    a = blk["Wout"][:, rows]
                    it = blk["interp"][p]
                    c0 = it["v"][:, 0].copy()
                    if BV.is_pwl_name(name):
                        c0 = np.zeros(ly.n_out)
                        err = None
                        # the interpolant IS phi; zero left of t_0
                    else:
                        emin, emax = rn.tabs[l][p]
                        bp = it["bp"]
                        a_, b_ = blk["ranges"][0][p], blk["ranges"][1][p]
                        ll, uu = max(l_, a_), min(u_, b_)
                        m = emin.shape[1]
                        if m:
                            sel_i = (bp[1:] >= ll) & (bp[:-1] <= uu)
                            if not sel_i.any():
                                sel_i[:] = True
                            err = (emin[:, sel_i].min(axis=1),
                                   emax[:, sel_i].max(axis=1))
                        else:
                            err = (np.zeros(ly.n_out), np.zeros(ly.n_out))
                        # the hinge form is defined for x >= bp[0]: clip the
                        # (sound, identical) range to the conversion range
                        l_c, u_c = max(l_, a_), min(u_, b_)
                    if BV.is_pwl_name(name):
                        met = edge_metrics(l_, u_, t, a, c0, phi)
                    else:
                        met = edge_metrics(l_c, u_c, t, a, c0, phi,
                                           native=nat, err=err)
                    key = (s, l)
                    R = recs.setdefault(key, {k: [] for k in EDGE_KEYS})
                    for k in EDGE_KEYS:
                        R[k].append(np.asarray(met[k]))
    out_rows, arrays = [], {}
    for (s, l), R in sorted(recs.items(), key=lambda kv: (str(kv[0][0]),
                                                           kv[0][1])):
        A = {k: np.concatenate(v) for k, v in R.items()}
        tag = f"{name}|s={s}|layer={l + 1}"
        for k, v in A.items():
            arrays[f"{tag}|{k}"] = v
        out_rows.extend(edge_summary(name, s, l + 1, A, len(boxes)))
    return name, out_rows, arrays


def _ratio(num, den, eps=1e-12):
    m = den > eps
    return num[m] / den[m], m


def edge_summary(name, s, layer, A, n_q):
    """Summaries per stratum: all / by n_unstable_eff / opposite-sign."""
    rows = []
    nu = A["n_unstable_eff"]
    strata = [("all", np.ones_like(nu, bool)),
              ("unstable=0", nu == 0), ("unstable=1", nu == 1),
              ("unstable=2", nu == 2), ("unstable>=3", nu >= 3),
              ("opposite-sign", A["opposite"].astype(bool)),
              ("unstable>=2 same-sign", (nu >= 2) & ~A["opposite"].astype(bool))]
    for lab, m in strata:
        n = int(m.sum())
        if n == 0:
            continue
        r = dict(kind="edge", instance=name, arm=BV.task_arm(name)[1], s=s,
                 layer=int(layer), stratum=lab, n_edges=n, n_queries=int(n_q))

        def stat(num, den, key):
            q, mm = _ratio(num[m], den[m])
            r[f"n_{key}"] = int(q.size)
            if q.size:
                r[f"median_{key}"] = float(np.median(q))
                r[f"p90_{key}"] = float(np.percentile(q, 90))
                r[f"max_{key}"] = float(q.max())
                r[f"min_{key}"] = float(q.min())
                r[f"n_{key}_lt1"] = int((q < 1 - 1e-9).sum())
        stat(A["ibp_w"], A["nat_range_w"], "ibp_over_native_range")
        stat(A["dz_gap"], A["nat_gap_chord"], "dz_over_native_chord")
        stat(A["tri_max"], A["nat_gap_chord"], "trimax_over_native_chord")
        stat(A["tri_area"], A["nat_strip_area"], "triarea_over_native_strip")
        if np.isfinite(A["nat_gap_opt"]).any():
            stat(A["dz_gap"], A["nat_gap_opt"], "dz_over_native_opt")
            stat(A["tri_max"], A["nat_gap_opt"], "trimax_over_native_opt")
            stat(A["gap_phi_at_dz_slope"], A["dz_gap"],
                 "subadd_phi_over_dz")
            stat(A["tri_area"], A["conv_area"], "triarea_over_conv")
            stat(A["nat_strip_area"], A["conv_area"], "stripa_over_conv")
        if (A["err_w"] > 0).any():
            stat(A["err_w"], A["nat_gap_chord"], "err_over_native_chord")
            stat(A["tri_max"] - A["err_w"], A["nat_gap_chord"],
                 "trimax_noerr_over_native_chord")
        for k in ("ok_tri", "ok_strip", "ok_range_in_ibp",
                  "ok_samples_in_native"):
            r[f"n_fail_{k}"] = int((~A[k][m].astype(bool)).sum())
        # the size of the effect in absolute terms (sum over edges)
        r["sum_native_range_w"] = float(A["nat_range_w"][m].sum())
        r["sum_ibp_w"] = float(A["ibp_w"][m].sum())
        r["sum_native_gap_chord"] = float(A["nat_gap_chord"][m].sum())
        r["sum_tri_max"] = float(A["tri_max"][m].sum())
        r["sum_dz_gap"] = float(A["dz_gap"][m].sum())
        r["sum_err_w"] = float(A["err_w"][m].sum())
        rows.append(r)
    return rows


# ====================================================================
#          end-to-end tightness vs depth (deeper networks)
# ====================================================================

DEPTH_PTS = np.random.default_rng(30).uniform(-0.6, 0.6, (12, 2))
DEPTH_EPS = (0.05, 0.15)
E3_KW = dict(degree=1, use_base=False, grid_min=-1.6, grid_max=1.6,
             num_cells=4)
LADDER = {1: [2, 2], 2: [2, 6, 2], 3: [2, 4, 4, 2], 4: [2, 4, 4, 4, 2]}


def depth_nets():
    """(tag, family, depth) of the depth-study networks."""
    out = [(f"e3-D{D}", "e3-untrained-pwl", D) for D in range(1, 7)]
    out += [(f"ladder-pwl-d{d}", "ladder-trained-pwl", d) for d in LADDER]
    out += [(f"ladder-cubic-d{d}", "ladder-trained-cubic", d) for d in LADDER]
    return out


def _depth_net(tag):
    """E3 panel C (untrained, seed 0, G=4); E13's cubic ladder from its cache
    (sha256-checked); the pwl ladder trained here with E13's recipe and E1's
    pwl arm (seed 0)."""
    from kanverify import KAN
    import hashlib
    if tag.startswith("e3-D"):
        D = int(tag[4:])
        widths = [2] + [4] * (D - 1) + [2]
        return KAN(widths, seed=0, **E3_KW), dict(source="e3_structure panel C "
                                                  "recipe", widths=widths)
    d = int(tag.rsplit("d", 1)[1])
    if tag.startswith("ladder-cubic"):
        npz = C.ROOT / "data" / "crown" / f"ladder_d{d}.npz"
        meta = json.loads((C.ROOT / "data" / "crown" /
                           f"ladder_d{d}.json").read_text())
        net = KAN.load(npz)
        h = hashlib.sha256()
        for ly in net.layers:
            h.update(np.ascontiguousarray(ly.coef).tobytes())
            if ly.use_base:
                h.update(np.ascontiguousarray(ly.w_base).tobytes())
        return net, dict(source=f"data/crown/ladder_d{d}.npz (E13)",
                         widths=list(net.widths),
                         sha_recorded=meta.get("weights_sha256"),
                         sha_here=h.hexdigest())
    rec = C.load_case("e1-annulus")
    kw = dict(rec["arms"]["pwl"])
    t0 = time.perf_counter()
    net = KAN(LADDER[d], seed=0, **kw)
    net.fit(rec["X"], rec["Y"], epochs=rec["epochs"], lr=rec["lr"], seed=0)
    return net, dict(source="trained here: E13 ladder recipe, E1 pwl arm, "
                            "seed 0", widths=LADDER[d],
                     train_acc=float((net.predict(rec["X"]) == rec["Y"]).mean()),
                     train_secs=time.perf_counter() - t0)


def depth_study(tag):
    """Native IBP / CROWN / approx star vs the converted net's IBP / CROWN /
    alpha-CROWN / approx star, same queries; output-box widths and margins."""
    import crown_member as CM
    from kanverify import hull, reach, verify_from_stars
    net, info = _depth_net(tag)
    pwl = net.layers[0].degree == 1 and not net.layers[0].use_base
    qs = []
    for i, x0 in enumerate(DEPTH_PTS):
        for eps in DEPTH_EPS:
            label = int(net.predict(x0[None, :])[0])
            qs.append((i, x0, eps, label, x0 - eps, x0 + eps))
    if pwl:
        convs = {None: convert_pwl(net)}
    else:
        rng = conversion_ranges(net, [(q[4], q[5]) for q in qs])
        convs = {s: convert_cubic(net, rng, s) for s in S_BOUND}
    rows = [dict(kind="depth_net", net=tag, depth=len(net.layers),
                 arm="pwl" if pwl else "cubic", **info)]
    n_out = net.widths[-1]
    for (i, x0, eps, label, lo, hi) in qs:
        base = dict(kind="depth", net=tag, depth=len(net.layers),
                    arm="pwl" if pwl else "cubic", point=i, eps=eps,
                    label=label)
        am, _ = C.attack_margin(net, x0, eps, label)
        S = E13.sample_box(net, lo, hi, 4000, 7)
        Z = net.forward(S)
        slo, shi = Z.min(axis=0), Z.max(axis=0)
        sw = np.maximum(shi - slo, 1e-12)
        Cm, js = _robust_spec(n_out, label)

        def emit(side, method, s, margin, clo, chi, secs):
            wr = None if clo is None else float(np.mean(
                (np.asarray(chi) - np.asarray(clo)) / sw))
            sound = (margin is None or margin <= am + ATT_TOL) and \
                (clo is None or (np.all(np.asarray(clo) <= slo + BOX_TOL) and
                                 np.all(np.asarray(chi) >= shi - BOX_TOL)))
            rows.append(dict(base, side=side, method=method, s=s,
                             margin=_f(margin), attack_margin=float(am),
                             gap=None if margin is None else float(am - margin),
                             width_ratio=wr, sound=bool(sound),
                             secs=float(secs)))
        # ---- native
        t0 = time.perf_counter()
        olo, ohi, _ = E13.ibp_boxes(net, lo, hi)
        emit("kan", "ibp", None, E13.ibp_margin(olo, ohi, label), olo, ohi,
             time.perf_counter() - t0)
        t0 = time.perf_counter()
        stk = CM.crown_stack(net, lo, hi, intermediates="crown")
        m1 = CM.margin(net, lo, hi, label, stack=stk)["bound"]
        clo, chi = CM.output_box(net, lo, hi, stack=stk)
        emit("kan", "crown", None, m1, clo, chi, time.perf_counter() - t0)
        t0 = time.perf_counter()
        inp = box_star(lo, hi)
        stars, st = reach(net, inp, mode="approx", max_stars=1, tighten=True)
        r = verify_from_stars(net, stars, st, inp, x0, eps, label)
        secs = time.perf_counter() - t0
        hlo, hhi = hull(stars, n_out)
        emit("kan", "star-approx", None, r.margin, hlo, hhi, secs)
        # ---- converted
        for s, rn in convs.items():
            vlo, vhi, s_prep = input_box(rn, net, lo, hi, local=True)
            t0 = time.perf_counter()
            pre_i = ibp(rn.maps, vlo, vhi)
            a_, b_ = pre_i[-1]
            emit("relu", "relu-ibp", s, float(min(a_[label] - b_[j] for j in js)),
                 a_, b_, time.perf_counter() - t0 + s_prep)
            t0 = time.perf_counter()
            pre_c = crown_pre(rn.maps, vlo, vhi)
            lb, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, Cm, vlo, vhi)
            nI = np.eye(n_out)
            zl, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, nI, vlo, vhi)
            zh, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, -nI, vlo, vhi)
            emit("relu", "relu-crown", s, float(lb.min()), zl, -zh,
                 time.perf_counter() - t0 + s_prep)
            t0 = time.perf_counter()
            try:
                st_, _ = relu_approx_star(rn.maps, vlo, vhi, pre_c,
                                          Clock(T_LIM))
                best = min(star_min([st_], np.eye(n_out)[label] - np.eye(n_out)[j],
                                    np.zeros(rn.n_x), rn.n_x, Clock(T_LIM))[0]
                           for j in js)
                secs = time.perf_counter() - t0 + s_prep
                bl, bh = st_.bounds()
                emit("relu", "relu-astar", s, float(best), bl, bh, secs)
            except Timeout:
                pass
            if _torch_import():
                _, bm = _depth_bm(tag, s, rn)
                t0 = time.perf_counter()
                lbt, _ = lirpa_bounds(bm, vlo, vhi, Cm, "alpha-CROWN")
                s_m = time.perf_counter() - t0
                lb2, _ = lirpa_bounds(bm, vlo, vhi,
                                      np.vstack([np.eye(n_out),
                                                 -np.eye(n_out)]),
                                      "alpha-CROWN")
                emit("relu", "lirpa-alpha", s, float(lbt.min()),
                     lb2[:n_out], -lb2[n_out:], s_m + s_prep)
    return tag, rows


_DBM = {}


def _depth_bm(tag, s, rn):
    key = (tag, s)
    if key not in _DBM:
        torch = _TORCH["torch"]
        model = torch_model(rn, False)
        with _quiet():
            bm = _TORCH["BM"](model, torch.zeros(1, rn.D, dtype=torch.float64),
                              device="cpu",
                              bound_opts={"optimize_bound_args":
                                          {"iteration": 20}})
        _DBM[key] = (model, bm)
    return _DBM[key]


def depth_summary(drows):
    """Per network and matched class: median converted/native ratios of the
    width ratio and of the gap to the attack."""
    out = []
    nets = sorted({(r["net"], r["depth"], r["arm"]) for r in drows
                   if r["kind"] == "depth"}, key=lambda t: (t[2], t[0]))
    pairs = [("IBP", "ibp", "relu-ibp"), ("CROWN", "crown", "relu-crown"),
             ("CROWN vs alpha-CROWN", "crown", "lirpa-alpha"),
             ("approx star", "star-approx", "relu-astar")]
    for net, depth, arm in nets:
        R = [r for r in drows if r["kind"] == "depth" and r["net"] == net]
        ss = sorted({r["s"] for r in R if r["side"] == "relu"},
                    key=lambda v: -1 if v is None else v)
        for lab, km, rm in pairs:
            for s in ss:
                K = {(r["point"], r["eps"]): r for r in R
                     if r["side"] == "kan" and r["method"] == km}
                V = {(r["point"], r["eps"]): r for r in R
                     if r["side"] == "relu" and r["method"] == rm
                     and r["s"] == s}
                keys = sorted(set(K) & set(V))
                if not keys:
                    continue
                wr = [V[k]["width_ratio"] / K[k]["width_ratio"] for k in keys
                      if K[k]["width_ratio"] and V[k]["width_ratio"]]
                gr = [V[k]["gap"] / K[k]["gap"] for k in keys
                      if K[k]["gap"] is not None and V[k]["gap"] is not None
                      and K[k]["gap"] > 1e-9]
                out.append(dict(
                    kind="depth_agg", net=net, depth=depth, arm=arm, pair=lab,
                    kan=km, relu=rm, s=s, n=len(keys),
                    kan_median_width_ratio=_f(np.median(
                        [K[k]["width_ratio"] for k in keys])),
                    relu_median_width_ratio=_f(np.median(
                        [V[k]["width_ratio"] for k in keys])),
                    median_width_ratio_relu_over_kan=_f(np.median(wr))
                    if wr else None,
                    n_relu_width_tighter=int(sum(w < 1 - 1e-9 for w in wr)),
                    median_gap_ratio_relu_over_kan=_f(np.median(gr))
                    if gr else None,
                    n_relu_gap_tighter=int(sum(g < 1 - 1e-9 for g in gr)),
                    kan_median_secs=_f(np.median([K[k]["secs"] for k in keys])),
                    relu_median_secs=_f(np.median([V[k]["secs"]
                                                   for k in keys]))))
    return out


def frontier_log10(layer, lo, hi):
    """log10 of prod_p (# knot pieces [lo_p, hi_p] meets): the layer-1 split
    frontier of the exact star -- identical for the KAN star and for the
    ReLU star on the shared-hinge conversion (same partition)."""
    kn = layer.knots
    tot = 0.0
    for l_, u_ in zip(np.asarray(lo, float), np.asarray(hi, float)):
        tot += np.log10(max(1, len(kan_regions(kn, float(l_), float(u_)))))
    return float(tot)


# ====================================================================
#                               workers
# ====================================================================

def relu_methods(name):
    ms = ["relu-ibp", "relu-crown", "lirpa-crown", "lirpa-alpha", "abcrown"]
    if not _is784(name):
        ms += ["relu-astar"]
    if not _is784(name) or BV.is_pwl_name(name):
        ms += ["relu-star", "relu-milp"]
    return ms


def run_query(task):
    """One query: KAN-native members and ReLU-side methods, same process,
    order alternating with the query's position."""
    name, qi, pos = task["name"], task["qi"], task["pos"]
    ins = setup(name)
    spec = ins["spec"]
    t0 = time.perf_counter()
    rows = []
    kan_first = (pos % 2 == 0)
    if spec["type"] == "cls":
        q = BV.robust_queries(spec, ins["arrays"])[qi]
        kan_fn = kan_784 if _is784(name) else kan_robust
        if kan_first:
            kr, am, ax = kan_fn(name, qi)
            rr = relu_robust(name, q, am, ax, relu_methods(name))
        else:
            # the attack is deterministic (fixed seeds): run it first so the
            # ReLU side sees the same shared attack point, then the KAN side
            if _is784(name):
                am, ax = MN.attack_margin_hd(
                    ins["net"], q["x0"], q["eps"], q["label"],
                    seed=E15.ATTACK_SEED_784 + q["idx"])
            else:
                am, ax = C.attack_margin(ins["net"], q["x0"], q["eps"],
                                         q["label"])
            rr = relu_robust(name, q, am, ax, relu_methods(name))
            kr, am2, _ = kan_fn(name, qi)
            assert abs(am2 - am) <= 1e-12, (am, am2)
    else:
        b = BV.box_queries(spec)[qi]
        net = ins["net"]
        funs = E15._functional(spec, b)
        U = E13.sample_box(net, b["lo"], b["hi"], E15.N_SAMP_BOX, E15.SAMP_SEED)
        Z = net.forward(U)
        samp = {}
        for fn in funs:
            v = U @ fn[1] + Z @ fn[2] + fn[3]
            samp[fn[0]] = (float(v.min()), float(v.max()))
        s_verdict = E15._box_verdict(b["rule"], b["threshold"], b["target"],
                                     samp, samp)[1]
        if kan_first:
            kr = kan_box(name, qi)
            rr = relu_box(name, b, samp, s_verdict, funs, relu_methods(name))
        else:
            rr = relu_box(name, b, samp, s_verdict, funs, relu_methods(name))
            kr = kan_box(name, qi)
        for r in rr:
            r["samp"] = {k: list(v) for k, v in samp.items()}
    for r in kr:
        r.setdefault("side", "kan")
        r["order"] = "kan-first" if kan_first else "relu-first"
    for r in rr:
        r["order"] = "kan-first" if kan_first else "relu-first"
    rows = kr + rr
    for r in rows:
        r["pid"] = os.getpid()
    return name, qi, rows, time.perf_counter() - t0


def run_gate(name):
    t0 = time.perf_counter()
    rows = conversion_gate(name)
    return name, rows, time.perf_counter() - t0


# ====================================================================
#                        query selection, driver
# ====================================================================

def query_subset(name):
    net, spec, arrays = BV.load(name)
    n = (len(arrays["q_eps"]) if spec["type"] == "cls"
         else len(BV.box_queries(spec)))
    k = N_SUB_784 if _is784(name) else N_SUB
    if n <= k:
        return list(range(n)), n
    return sorted(set(int(v) for v in np.linspace(0, n - 1, k).round())), n


def load_snapshot():
    """CPU load and the python processes present (recorded, never assumed)."""
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=1.0)
        procs = []
        for p in psutil.process_iter(["pid", "name", "cmdline",
                                      "cpu_percent"]):
            n = (p.info.get("name") or "").lower()
            if "python" in n:
                cl = " ".join(p.info.get("cmdline") or [])[:160]
                procs.append(dict(pid=p.info["pid"], cmd=cl))
        return dict(time=time.strftime("%H:%M:%S"), cpu_percent=cpu,
                    n_python=len(procs),
                    foreign=[pr for pr in procs if "e18_relu_compare" not in
                             pr["cmd"] and "multiprocessing" not in pr["cmd"]])
    except Exception as exc:
        return dict(error=str(exc))


def versions():
    v = dict(python=sys.version.split()[0], numpy=np.__version__,
             scipy=scipy.__version__)
    if _torch_import():
        import torch
        import auto_LiRPA
        v.update(torch=torch.__version__, auto_LiRPA=auto_LiRPA.__version__)
    else:
        v["torch_error"] = _TORCH.get("error")
    if _abc_import():
        v["alpha_beta_crown"] = ("0.7.0 (git e5c7e17, 2026-06-16; auto_LiRPA git "
                                 "5a098e8), python API; venv numpy/scipy pinned "
                                 "to the repo versions 2.2.6/1.15.3")
    else:
        v["abcrown_error"] = _TORCH.get("abc_error")
    try:
        import highspy                                          # noqa: F401
        v["highspy"] = "present"
    except Exception:
        v["highs"] = "scipy-bundled HiGHS"
    return v


# ====================================================================
#      ablation: finer conversion of the 784-input cubic networks
# ====================================================================
#
# The main run converts the 784-input cubic nets at s in S_784 = (1, 4).  Is
# the gap to the native members a matter of refinement?  Re-run the converted
# side at s = 8 (one-layer nets) and with a finer second layer for the
# depth-2 net, whose layer-2 grid cells are ~46 units wide.  Same queries,
# same local error boxes, same limits; conversion ranges reused from the
# main run's cache (the union of KAN interval bounds over every query).

ABL_784 = {"mnist-d1-cubic": [8], "fashion-fckan-cubic": [8],
           "mnist-depth2-cubic": [(4, 16), (4, 64)]}


def _abl_key(name, s):
    tag = "-".join(map(str, s)) if isinstance(s, (tuple, list)) else str(s)
    return CACHE / f"abl_{name}_ERR{ERR_N}_s{tag}.pkl"


def abl_convert(task):
    import pickle
    name, s = task
    ins = setup(name)
    base = ins["convs"][S_784[-1]]
    ranges = [blk["ranges"] for blk in base.blocks]
    t0 = time.perf_counter()
    rn = convert_cubic(ins["net"], ranges, s)
    secs = time.perf_counter() - t0
    _abl_key(name, s).write_bytes(pickle.dumps(rn))
    return name, s, dict(kind="ablation_net", instance=name,
                         s=list(s) if isinstance(s, tuple) else s,
                         convert_secs=secs, **size_row(ins["net"], rn),
                         err_glob_width=[float(np.mean(g[1] - g[0]))
                                         for g in rn.glob])


def abl_query(task):
    import pickle
    name, s, qi = task
    ins = setup(name)
    net = ins["net"]
    rn = pickle.loads(_abl_key(name, s).read_bytes())
    q = BV.robust_queries(ins["spec"], ins["arrays"])[qi]
    lo, hi, label = q["lo"], q["hi"], q["label"]
    am, ax = MN.attack_margin_hd(net, q["x0"], q["eps"], label,
                                 seed=E15.ATTACK_SEED_784 + q["idx"])
    n_out = net.widths[-1]
    Cm, js = _robust_spec(n_out, label)
    vlo, vhi, s_prep = input_box(rn, net, lo, hi, local=True)
    stag = "-".join(map(str, s)) if isinstance(s, (tuple, list)) else str(s)
    base = dict(kind="ablation", side="relu", instance=name, qid=q["qid"],
                eps=float(q["eps"]), label=int(label), s=stag,
                attack_margin=float(am), prep_secs=float(s_prep))
    out = []
    t0 = time.perf_counter()
    pre_c = crown_pre(rn.maps, vlo, vhi)
    lb, _ = backward(rn.maps, pre_c, len(rn.maps) - 1, Cm, vlo, vhi)
    b = float(lb.min())
    v, src, ok = E15._robust_verdict(net, b, None, lo, hi, label, am, ax, None)
    out.append(dict(base, member=f"relu-crown@s{stag}", method="relu-crown",
                    bound=b, verdict=v, witness_source=src, cex_confirmed=ok,
                    secs=time.perf_counter() - t0 + s_prep,
                    unstable=n_unstable(pre_c)))
    if _torch_import():
        torch = _TORCH["torch"]
        model = torch_model(rn, False)
        with _quiet():
            bm = _TORCH["BM"](model, torch.zeros(1, rn.D, dtype=torch.float64),
                              device="cpu", bound_opts={"optimize_bound_args":
                                                        {"iteration": 20}})
        t0 = time.perf_counter()
        lbt, _ = lirpa_bounds(bm, vlo, vhi, Cm, "alpha-CROWN")
        b = float(lbt.min())
        v, src, ok = E15._robust_verdict(net, b, None, lo, hi, label, am, ax,
                                         None)
        out.append(dict(base, member=f"lirpa-alpha@s{stag}",
                        method="lirpa-alpha", bound=b, verdict=v,
                        witness_source=src, cex_confirmed=ok,
                        secs=time.perf_counter() - t0 + s_prep))
        if _abc_import():
            T = max(T_LIM - s_prep, 1.0)
            status, secs, doms, cex = abcrown_verify(model, vlo, vhi, Cm,
                                                     np.zeros(len(js)), T)
            kind = abc_status(status)
            if kind == "PROVED":
                v, src, ok = "ROBUST", None, None
            else:
                v, src, ok = E15._robust_verdict(
                    net, None, None if cex is None else cex[:rn.n_x], lo, hi,
                    label, am, ax, "abcrown-cex")
                if v != "FALSIFIED":
                    v = "TIMEOUT" if (kind == "TIMEOUT" or secs >= T_LIM) \
                        else "UNKNOWN"
            out.append(dict(base, member=f"abcrown@s{stag}", method="abcrown",
                            bound=None, verdict=v, abc_status=status,
                            witness_source=src, cex_confirmed=ok,
                            secs=secs + s_prep, bab_domains=doms))
    return out


def ablation_main(workers=WORKERS):
    payload = C.read_rows(ID)
    rows, meta = payload["rows"], payload["meta"]
    rows = [r for r in rows if r["kind"] not in ("ablation", "ablation_net",
                                                 "ablation_agg")
            and not (r["kind"] == "check" and r["name"].startswith("E18-n"))]
    t0 = time.perf_counter()
    loads = [load_snapshot()]
    specs = [(n, s) for n, ss in ABL_784.items() for s in ss]
    new = []
    with ProcessPoolExecutor(max_workers=min(workers, len(specs))) as ex:
        for f in as_completed([ex.submit(abl_convert, t) for t in specs]):
            n, s, r = f.result()
            new.append(r)
            print(f"[e18-abl] converted {n} s={s}", flush=True)
    tasks = [(n, s, qi) for n, s in specs
             for qi in meta["subsets"][n]["selected"]]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(abl_query, t) for t in tasks]):
            new.extend(f.result())
    loads.append(load_snapshot())
    ab = [r for r in new if r["kind"] == "ablation"]
    # summary next to the main run's native members and s = 1, 4 rows
    main_q = [r for r in rows if r["kind"] == "query"]
    aggs = []
    for n in ABL_784:
        cells = {}
        for r in main_q + ab:
            if r["instance"] != n or r["member"] == "attack":
                continue
            if r["side"] == "kan" and r["member"] not in (
                    "crown-best", "star-approx", "ibp"):
                continue
            if r["side"] == "relu" and r.get("method") not in (
                    "relu-crown", "lirpa-alpha", "abcrown"):
                continue
            if r["member"].endswith("-glob@s1") or "-glob" in r["member"]:
                continue
            cells.setdefault((r["side"], r["member"]), []).append(r)
        for (side, mb), rs in sorted(cells.items()):
            secs = [r["secs"] for r in rs if r.get("secs") is not None]
            aggs.append(dict(kind="ablation_agg", instance=n, side=side,
                             member=mb, n=len(rs),
                             n_proved=sum(r["verdict"] in PROVED and
                                          (r.get("secs") or 0) <= T_LIM
                                          for r in rs),
                             n_falsified=sum(r["verdict"] == "FALSIFIED"
                                             for r in rs),
                             n_timeout=sum(r["verdict"] == "TIMEOUT" or
                                           (r.get("secs") or 0) > T_LIM
                                           for r in rs),
                             median_secs=_f(np.median(secs)) if secs else None,
                             median_gap_to_attack=_f(np.median(
                                 [r["attack_margin"] - r["bound"] for r in rs
                                  if r.get("bound") is not None]))
                             if any(r.get("bound") is not None for r in rs)
                             else None))
    cks = ablation_gates(ab)
    rows.extend(new + aggs + cks)
    meta["ablation"] = dict(command=meta["command"] + " --ablation-784",
                            specs={n: [list(s) if isinstance(s, tuple) else s
                                       for s in ss]
                                   for n, ss in ABL_784.items()},
                            wall_secs=time.perf_counter() - t0, loads=loads,
                            gates={c["name"]: c["passed"] for c in cks})
    for c in cks:
        meta["gates"][c["name"]] = c["passed"]
    C.write_rows(ID, rows, {k: v for k, v in meta.items()
                            if k not in ("written", "numpy")})
    render(C.read_rows(ID))
    print("[e18-abl] " + ", ".join(
        f"{c['name'][:6]}: {'PASS' if c['passed'] else 'FAIL'}" for c in cks)
        + f"; {len(ab)} rows, {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


def ablation_gates(ab):
    """E18-n: soundness of the ablation rows; E18-o: alpha,beta-CROWN kept
    to its per-query limit (overruns are counted as timeouts either way)."""
    bad = [f"{r['instance']} {r['qid']} {r['member']}" for r in ab
           if (r.get("bound") is not None and
               r["bound"] > r["attack_margin"] + ATT_TOL)
           or (r["verdict"] in PROVED and r["attack_margin"] <= 0)
           or (r["verdict"] == "FALSIFIED" and not r.get("cex_confirmed"))]
    over = [f"{r['instance']} {r['qid']} {r['member']} {r['secs']:.1f} s "
            f"(verdict {r['verdict']})"
            for r in ab if r["method"] == "abcrown"
            and r["secs"] > T_LIM + T_SLACK]
    return [dict(kind="check", name="E18-n ablation (finer conversion, "
                 "784-input cubic): bounds <= attack margin, no ROBUST with a "
                 "negative attack margin, falsifications re-executed on the "
                 "KAN", passed=not bad, n=len(ab), failures=bad[:30]),
            dict(kind="check", name=f"E18-o ablation: alpha,beta-CROWN within "
                 f"{T_LIM:.0f}+{T_SLACK:.0f} s per query (model build + "
                 "alpha-CROWN init are outside its BaB timeout)",
                 passed=not over, n_over=len(over), failures=over[:30])]


def ablation_regate():
    """Recompute the ablation gates from the stored rows (no re-measuring)."""
    payload = C.read_rows(ID)
    rows, meta = payload["rows"], payload["meta"]
    rows = [r for r in rows if not (r["kind"] == "check" and
                                    r["name"].startswith(("E18-n", "E18-o")))]
    cks = ablation_gates([r for r in rows if r["kind"] == "ablation"])
    rows.extend(cks)
    meta["gates"] = {k: v for k, v in meta["gates"].items()
                     if not k.startswith(("E18-n", "E18-o"))}
    for c in cks:
        meta["gates"][c["name"]] = c["passed"]
    meta.setdefault("ablation", {})["gates"] = {c["name"]: c["passed"]
                                                for c in cks}
    meta["ablation"].pop("gate", None)
    C.write_rows(ID, rows, {k: v for k, v in meta.items()
                            if k not in ("written", "numpy")})
    render(C.read_rows(ID))
    return cks


def _jdefault(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _append_ckpt(path, name, qi, rows, secs):
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(name=name, qi=qi, secs=secs, rows=rows),
                            default=_jdefault) + "\n")


def _read_ckpt(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue                      # a torn last line: re-run that task
        out[(d["name"], int(d["qi"]))] = d
    return out


def main(quick=False, render_only=False, only=None, workers=WORKERS,
         skip_gates=False, fresh=False):
    if render_only:
        render(C.read_rows(ID))
        return 0
    t_start = time.perf_counter()
    names = [n for n in BV.INSTANCES if not only or n in only]
    loads = [load_snapshot()]
    print(f"[e18] load before: {loads[0]}", flush=True)
    rows, stages = [], []
    # ---- conversion + gates, one instance per task
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_gate, n) for n in names]
        for f in as_completed(futs):
            n, rs, secs = f.result()
            rows.extend(rs)
            print(f"[e18] converted {n} ({secs:.1f} s)", flush=True)
    stages.append(dict(kind="stage", stage="conversion", wall_secs=
                       time.perf_counter() - t0))
    loads.append(load_snapshot())
    # ---- per-edge tightness study and depth study
    t0 = time.perf_counter()
    edge_rows, edge_arrays, drows = [], {}, []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(edge_study, n) for n in names]
        futs += [ex.submit(depth_study, tag) for tag, _, _ in depth_nets()
                 if not only]
        for f in as_completed(futs):
            res = f.result()
            if len(res) == 3:
                n, er, ea = res
                edge_rows.extend(er)
                edge_arrays.update(ea)
                print(f"[e18] edge study {n}", flush=True)
            else:
                tag, dr = res
                drows.extend(dr)
                print(f"[e18] depth study {tag}", flush=True)
    np.savez_compressed(C.RESULTS / f"{ID}_edges.npz", **edge_arrays)
    rows.extend(edge_rows)
    rows.extend(drows)
    rows.extend(depth_summary(drows))
    stages.append(dict(kind="stage", stage="edge+depth studies",
                       wall_secs=time.perf_counter() - t0))
    loads.append(load_snapshot())
    # ---- queries: small first then 784 (heaviest last), round-robin order
    tasks, subsets = [], {}
    for n in names:
        sel, total = query_subset(n)
        if quick:
            sel = sel[:2]
        subsets[n] = dict(selected=sel, n_released=total)
        for pos, qi in enumerate(sel):
            tasks.append(dict(name=n, qi=qi, pos=pos))
    tasks.sort(key=lambda t: (_is784(t["name"]), t["pos"], t["name"]))
    t0 = time.perf_counter()
    done, core = 0, 0.0
    ck_q = CACHE / f"{ID}_ckpt_queries{'_quick' if quick else ''}.jsonl"
    prev = _read_ckpt(ck_q) if not fresh else {}
    for t in list(tasks):
        k = (t["name"], t["qi"])
        if k in prev:
            rows.extend(prev[k]["rows"])
            core += prev[k]["secs"]
            tasks.remove(t)
            done += 1
    print(f"[e18] resumed {done} query tasks from {ck_q}", flush=True)
    n_total = done + len(tasks)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_query, t) for t in tasks]
        for f in as_completed(futs):
            n, qi, rs, secs = f.result()
            _append_ckpt(ck_q, n, qi, rs, secs)
            rows.extend(rs)
            done += 1
            core += secs
            if done % max(1, n_total // 40) == 0 or done == n_total:
                print(f"[e18] queries {done}/{n_total} "
                      f"({time.perf_counter() - t0:7.1f} s wall, "
                      f"{core:8.1f} core-s)", flush=True)
                loads.append(load_snapshot())
    stages.append(dict(kind="stage", stage="queries", n_tasks=n_total,
                       n_resumed=n_total - len(tasks),
                       wall_secs=time.perf_counter() - t0, core_secs=core,
                       workers=workers))
    # ---- determinism: re-run 2 queries per instance in a fresh pool
    t0 = time.perf_counter()
    rer = []
    det_tasks = []
    for n in names:
        sel = subsets[n]["selected"]
        for qi in sel[:1] + sel[-1:]:
            det_tasks.append(dict(name=n, qi=qi,
                                  pos=sel.index(qi)))
    ck_d = CACHE / f"{ID}_ckpt_rerun{'_quick' if quick else ''}.jsonl"
    prev = _read_ckpt(ck_d) if not fresh else {}
    for t in list(det_tasks):
        if (t["name"], t["qi"]) in prev:
            rer.extend(prev[(t["name"], t["qi"])]["rows"])
            det_tasks.remove(t)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(run_query, t) for t in det_tasks]):
            n, qi, rs, secs = f.result()
            _append_ckpt(ck_d, n, qi, rs, secs)
            rer.extend(rs)
    stages.append(dict(kind="stage", stage="determinism",
                       wall_secs=time.perf_counter() - t0,
                       n_tasks=len(det_tasks)))
    loads.append(load_snapshot())
    qrows = [r for r in rows if r["kind"] in ("query", "box")]
    attach_width_ratios(qrows)
    attach_width_ratios(rer)
    aggs = aggregate(qrows)
    heads = head_to_head(qrows)
    ck = gates(rows, qrows, rer)
    meta = dict(id=ID, command=("<abcrown-venv>/Scripts/python.exe"
                                " experiments/e18_relu_compare.py"
                                + (" --quick" if quick else "")
                                + (f" --only {','.join(only)}" if only else "")),
                wall_secs=time.perf_counter() - t_start, workers=workers,
                T_LIM=T_LIM, T_SLACK=T_SLACK, S_BOUND=list(S_BOUND),
                S_COMPLETE=list(S_COMPLETE), S_784=list(S_784), N_SUB=N_SUB,
                N_SUB_784=N_SUB_784, ERR_N=ERR_N,
                equiv=dict(n=EQ_N, seed=EQ_SEED, tol=EQ_TOL),
                subsets=subsets, versions=versions(), loads=loads,
                threads="OMP/OPENBLAS/MKL=1, torch.set_num_threads(1); one "
                        "process per query task",
                query_selection="<=30 inputs: all released queries if <= "
                                f"{N_SUB}, else np.linspace(0, N-1, {N_SUB})"
                                ".round(); 784 inputs: np.linspace(0, N-1, "
                                f"{N_SUB_784}).round(); released order",
                gates={c["name"]: c["passed"] for c in ck})
    C.write_rows(ID, rows + aggs + heads + ck + stages
                 + [dict(r, rerun_kind=r["kind"], kind="rerun") for r in rer], meta)
    render(C.read_rows(ID))
    print("[e18] gates: " + ", ".join(
        f"{c['name'].split(' ')[0]}={'PASS' if c['passed'] else 'FAIL'}"
        for c in ck), flush=True)
    return 0


# ====================================================================
#                      aggregation, gates, rendering
# ====================================================================

PROVED = ("ROBUST", "PROVED")


def attach_width_ratios(qrows):
    """Robustness rows of the ReLU side carry certified output boxes; score
    them against the same 20,000-sample floor the KAN rows use (E13's)."""
    samp = {}
    for r in qrows:
        if r["side"] == "kan" and r.get("samp_lo") is not None:
            samp[(r["instance"], r["qid"])] = (np.asarray(r["samp_lo"]),
                                               np.asarray(r["samp_hi"]))
    for r in qrows:
        if r["side"] == "relu" and r["kind"] == "query" and \
                r.get("cert_lo") is not None:
            k = (r["instance"], r["qid"])
            if k in samp:
                slo, shi = samp[k]
                r["width_ratio"] = float(np.mean(
                    (np.asarray(r["cert_hi"]) - np.asarray(r["cert_lo"]))
                    / np.maximum(shi - slo, 1e-12)))
                r["box_sound"] = bool(
                    np.all(np.asarray(r["cert_lo"]) <= slo + BOX_TOL) and
                    np.all(np.asarray(r["cert_hi"]) >= shi - BOX_TOL))


def aggregate(qrows):
    by = {}
    for r in qrows:
        if r["member"] == "attack":
            continue
        by.setdefault((r["instance"], r["side"], r["member"]), []).append(r)
    out = []
    for (inst, side, mb), rs in sorted(by.items()):
        n = len(rs)
        secs = [r["secs"] for r in rs if r.get("secs") is not None]
        tmo = sum(1 for r in rs if r["verdict"] == "TIMEOUT" or
                  (r.get("secs") is not None and r["secs"] > T_LIM))
        a = dict(kind="agg", instance=inst, arm=BV.task_arm(inst)[1],
                 side=side, member=mb, method=rs[0].get("method", mb),
                 s=rs[0].get("s"), n=n,
                 n_proved=sum(r["verdict"] in PROVED and not
                              (r.get("secs") or 0) > T_LIM for r in rs),
                 n_falsified=sum(r["verdict"] == "FALSIFIED" and not
                                 (r.get("secs") or 0) > T_LIM for r in rs),
                 n_unknown=sum(r["verdict"] == "UNKNOWN" for r in rs),
                 n_timeout=tmo,
                 n_enclosed=sum(r["verdict"] == "ENCLOSED" for r in rs),
                 n_error=sum(r["verdict"] == "ERROR" for r in rs),
                 median_secs=_f(np.median(secs)) if secs else None,
                 total_secs=_f(np.sum(secs)) if secs else None)
        b = [r["bound"] for r in rs if r.get("bound") is not None]
        if rs[0]["kind"] == "query" and b:
            a["median_bound"] = _f(np.median(b))
            g = [r["attack_margin"] - r["bound"] for r in rs
                 if r.get("bound") is not None and r.get("attack_margin")
                 is not None]
            a["median_gap_to_attack"] = _f(np.median(g)) if g else None
        wr = [r["width_ratio"] for r in rs if r.get("width_ratio") is not None
              and np.isfinite(r["width_ratio"])]
        if wr:
            a["median_width_ratio"] = _f(np.median(wr))
            a["mean_width_ratio"] = _f(np.mean(wr))
        for k in ("lps", "stars_out", "mip_nodes", "n_bin", "n_var",
                  "unstable", "bab_domains", "prep_secs"):
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                a[f"median_{k}"] = _f(np.median(v))
                a[f"total_{k}"] = _f(np.sum(v))
        out.append(a)
    return out


# the head-to-head pairs: (label, KAN member, ReLU method)
PAIRS_PWL = [("exact star", "star-exact", "relu-star"),
             ("exact MILP", "exact-milp", "relu-milp"),
             ("exact: KAN star vs abcrown", "star-exact", "abcrown"),
             ("IBP", "ibp", "relu-ibp"),
             ("CROWN", "crown", "relu-crown"),
             ("CROWN-best vs alpha-CROWN", "crown-best", "lirpa-alpha"),
             ("approx star", "star-approx", "relu-astar")]
PAIRS_CUB = [("hybrid star vs exact star", "star-hybrid", "relu-star"),
             ("hybrid star vs abcrown", "star-hybrid", "abcrown"),
             ("PWA-MILP vs big-M MILP", "pwa-milp-K4", "relu-milp"),
             ("IBP", "ibp", "relu-ibp"),
             ("CROWN", "crown", "relu-crown"),
             ("CROWN-best vs alpha-CROWN", "crown-best", "lirpa-alpha"),
             ("approx star vs alpha-CROWN", "star-approx", "lirpa-alpha"),
             ("approx star", "star-approx", "relu-astar")]


def head_to_head(qrows):
    """Per-query paired comparison, per instance, per pair (and s)."""
    byq = {}
    for r in qrows:
        byq.setdefault((r["instance"], r["qid"]), {})[
            (r["side"], r["member"])] = r
    out = []
    insts = sorted({r["instance"] for r in qrows})
    for inst in insts:
        pwl = BV.is_pwl_name(inst)
        pairs = PAIRS_PWL if pwl else PAIRS_CUB
        ss = [None] if pwl else sorted({r["s"] for r in qrows
                                        if r["instance"] == inst
                                        and r.get("s") is not None})
        qs = {k: v for k, v in byq.items() if k[0] == inst}
        for lab, km, rm in pairs:
            for s in ss:
                rmb = rm + ("" if s is None else f"@s{s}")
                pr = [(v[("kan", km)], v[("relu", rmb)]) for v in qs.values()
                      if ("kan", km) in v and ("relu", rmb) in v]
                if not pr:
                    continue

                def dec(r):
                    return r["verdict"] in PROVED + ("FALSIFIED", "ENCLOSED") \
                        and not (r.get("secs") or 0) > T_LIM

                ks = [a["secs"] for a, _ in pr if a.get("secs") is not None]
                rs_ = [b["secs"] for _, b in pr if b.get("secs") is not None]
                ratio = [b["secs"] / a["secs"] for a, b in pr
                         if a.get("secs") and b.get("secs")]
                bd = [(a["bound"], b["bound"]) for a, b in pr
                      if a.get("bound") is not None and
                      b.get("bound") is not None]
                row = dict(kind="h2h", instance=inst, arm="pwl" if pwl else
                           "cubic", pair=lab, kan=km, relu=rmb, s=s,
                           n=len(pr),
                           kan_decided=sum(dec(a) for a, _ in pr),
                           relu_decided=sum(dec(b) for _, b in pr),
                           kan_proved=sum(a["verdict"] in PROVED and dec(a)
                                          for a, _ in pr),
                           relu_proved=sum(b["verdict"] in PROVED and dec(b)
                                           for _, b in pr),
                           only_kan_decided=sum(dec(a) and not dec(b)
                                                for a, b in pr),
                           only_relu_decided=sum(dec(b) and not dec(a)
                                                 for a, b in pr),
                           kan_median_secs=_f(np.median(ks)) if ks else None,
                           relu_median_secs=_f(np.median(rs_)) if rs_ else None,
                           kan_total_secs=_f(np.sum(ks)) if ks else None,
                           relu_total_secs=_f(np.sum(rs_)) if rs_ else None,
                           median_time_ratio_relu_over_kan=(
                               _f(np.median(ratio)) if ratio else None))
                gr = [(b["attack_margin"] - b["bound"]) /
                      (a["attack_margin"] - a["bound"]) for a, b in pr
                      if a.get("bound") is not None and b.get("bound")
                      is not None and a.get("attack_margin") is not None
                      and a["attack_margin"] - a["bound"] > 1e-9]
                if gr:
                    row.update(median_gap_ratio_relu_over_kan=_f(np.median(gr)),
                               n_relu_gap_smaller=int(sum(g < 1 - 1e-9
                                                          for g in gr)),
                               n_gap_pairs=len(gr))
                if bd:
                    d = np.array([b_ - a_ for a_, b_ in bd])
                    row.update(n_bound_pairs=len(bd),
                               median_bound_diff_relu_minus_kan=_f(np.median(d)),
                               n_kan_tighter=int((d < -1e-9).sum()),
                               n_relu_tighter=int((d > 1e-9).sum()))
                wr = [(a.get("width_ratio"), b.get("width_ratio"))
                      for a, b in pr]
                wr = [(x, y) for x, y in wr if x is not None and y is not None]
                if wr:
                    row.update(kan_median_width_ratio=_f(np.median(
                        [x for x, _ in wr])),
                        relu_median_width_ratio=_f(np.median(
                            [y for _, y in wr])))
                for k in ("lps", "stars_out", "mip_nodes", "n_bin"):
                    kv = [a.get(k) for a, _ in pr if a.get(k) is not None]
                    rv = [b.get(k) for _, b in pr if b.get(k) is not None]
                    if kv:
                        row[f"kan_median_{k}"] = _f(np.median(kv))
                    if rv:
                        row[f"relu_median_{k}"] = _f(np.median(rv))
                out.append(row)
    return out


def gates(rows, qrows, rer):
    ck = []

    def add(name, passed, **kw):
        ck.append(dict(kind="check", name=name, passed=bool(passed), **kw))

    nets = [r for r in rows if r["kind"] == "net"]
    pw = [r for r in nets if r["arm"] == "pwl"]
    worst = max((r["equiv_max_abs"] for r in pw), default=0.0)
    add("E18-a pwl conversion exact: max|N_KAN - N_ReLU| <= 1e-9 on 10^4 "
        "points spanning and exceeding the query boxes", worst <= EQ_TOL,
        worst=worst, per_instance={r["instance"]: r["equiv_max_abs"]
                                   for r in pw})
    cb = [r for r in nets if r["arm"] == "cubic"]
    w_eq = max((r["aug_equiv_max_abs"] for r in cb), default=0.0)
    w_out = max((r["err_outside_local_box"] for r in cb), default=0.0)
    add("E18-b cubic conversion: N_aug(x, e(x)) = KAN(x) (<= 1e-9) and the "
        "true errors e(x) lie in the certified local error box",
        w_eq <= EQ_TOL and w_out <= 0.0, worst_aug_equiv=w_eq,
        worst_err_outside=w_out)
    # soundness of every ReLU-side bound
    bad = []
    for r in qrows:
        if r["side"] != "relu":
            continue
        if r["kind"] == "query" and r.get("bound") is not None:
            if r["bound"] > r["attack_margin"] + ATT_TOL:
                bad.append(f"{r['instance']} {r['qid']} {r['member']} "
                           f"bound={r['bound']:.3g} > attack "
                           f"{r['attack_margin']:.3g}")
        if r["kind"] == "box" and r.get("box_sound") is False:
            bad.append(f"{r['instance']} {r['qid']} {r['member']} box")
        if r["kind"] == "query" and r["verdict"] == "ROBUST" and \
                r["attack_margin"] <= 0:
            bad.append(f"{r['instance']} {r['qid']} {r['member']} ROBUST "
                       f"but attack margin {r['attack_margin']:.3g}")
    add("E18-c converted-pipeline bounds are sound (<= attack margin + 1e-6; "
        "enclosures contain the 20,000 samples; no ROBUST with a negative "
        "attack margin)", not bad, n_violations=len(bad), failures=bad[:30])
    # sampled outputs inside certified boxes (robust queries, cubic arm)
    bad = []
    for r in qrows:
        if r["side"] == "relu" and r["kind"] == "query" and \
                r.get("cert_lo") is not None and r["arm"] == "cubic":
            k = [x for x in qrows if x["side"] == "kan" and
                 x["instance"] == r["instance"] and x["qid"] == r["qid"] and
                 x.get("samp_lo") is not None]
            if not k:
                continue
            slo, shi = np.asarray(k[0]["samp_lo"]), np.asarray(k[0]["samp_hi"])
            if np.any(np.asarray(r["cert_lo"]) > slo + BOX_TOL) or \
                    np.any(np.asarray(r["cert_hi"]) < shi - BOX_TOL):
                bad.append(f"{r['instance']} {r['qid']} {r['member']}")
    add("E18-d cubic: every sampled KAN output lies inside the converted "
        "pipeline's certified output box", not bad, n_violations=len(bad),
        failures=bad[:30])
    # verdict agreement among complete methods (pwl) and no contradictions
    byq = {}
    for r in qrows:
        byq.setdefault((r["instance"], r["qid"]), []).append(r)
    complete = {"star-exact", "exact-milp", "relu-star", "relu-milp",
                "abcrown"}
    bad, contra = [], []
    n_cmp = 0
    for (inst, qid), rs in byq.items():
        dec = [r for r in rs if r["verdict"] in PROVED + ("FALSIFIED",)]
        pr = {r["member"] for r in dec if r["verdict"] in PROVED}
        fa = {r["member"] for r in dec if r["verdict"] == "FALSIFIED"}
        if pr and fa:
            contra.append(f"{inst} {qid} proved by {sorted(pr)} falsified by "
                          f"{sorted(fa)}")
        if BV.is_pwl_name(inst):
            cv = {r["member"]: r["verdict"] for r in dec
                  if r["member"] in complete}
            if len(cv) >= 2:
                n_cmp += 1
                if len(set(("P" if v in PROVED else "F") for v in cv.values())) > 1:
                    bad.append(f"{inst} {qid} {cv}")
    add("E18-e complete methods agree (pwl: KAN star-exact, KAN exact MILP, "
        "ReLU exact star, ReLU MILP, alpha,beta-CROWN; decided verdicts)",
        not bad, n_queries_compared=n_cmp, failures=bad[:30])
    add("E18-f no query is both proved and falsified (any member, any side)",
        not contra, failures=contra[:30])
    # witnesses re-executed on the ORIGINAL KAN
    bad = [f"{r['instance']} {r['qid']} {r['member']}" for r in qrows
           if r["verdict"] == "FALSIFIED" and r.get("cex_confirmed") is not True
           and r["side"] == "relu"]
    nf = sum(1 for r in qrows if r["verdict"] == "FALSIFIED"
             and r["side"] == "relu")
    add("E18-g every ReLU-side FALSIFIED carries a counterexample re-executed "
        "on the original KAN", not bad, n_falsified=nf, failures=bad[:30])
    # determinism
    ref = {(r["instance"], r["qid"], r["side"], r["member"]): r
           for r in qrows}
    diffs, n = [], 0
    for r in rer:
        k = (r["instance"], r["qid"], r["side"], r["member"])
        if k not in ref or r["member"] == "attack":
            continue
        a = ref[k]
        if a["verdict"] in ("TIMEOUT",) or r["verdict"] in ("TIMEOUT",):
            continue
        n += 1
        if a["verdict"] != r["verdict"]:
            diffs.append(f"{k} verdict {a['verdict']} vs {r['verdict']}")
        elif a.get("bound") is not None and r.get("bound") is not None and \
                abs(a["bound"] - r["bound"]) > 1e-6 * max(1.0, abs(a["bound"])):
            diffs.append(f"{k} bound {a['bound']} vs {r['bound']}")
    add("E18-h determinism: re-run of 2 queries per instance reproduces every "
        "decided verdict and bound (rel. 1e-6; timeouts excluded)", not diffs,
        n_compared=n, failures=diffs[:30])
    # time limits honoured by the hard-limited ReLU side
    over = [f"{r['instance']} {r['qid']} {r['member']} {r['secs']:.1f}s"
            for r in qrows if r["side"] == "relu" and r.get("secs") is not None
            and r["secs"] > T_LIM + T_SLACK]
    kover = [f"{r['instance']} {r['qid']} {r['member']} {r['secs']:.1f}s"
             for r in qrows if r["side"] == "kan" and r.get("secs") is not None
             and r["secs"] > T_LIM]
    add(f"E18-i time limits honoured (ReLU side <= {T_LIM:.0f}+{T_SLACK:.0f} s; "
        "KAN members over the limit are counted as timeouts)", not over,
        n_relu_over=len(over), failures=over[:30],
        n_kan_over_counted_timeout=len(kover), kan_over=kover[:30])
    ed = [r for r in rows if r["kind"] == "edge" and r["stratum"] == "all"]
    fails = {k: int(sum(r.get(f"n_fail_{k}", 0) for r in ed))
             for k in ("ok_tri", "ok_strip", "ok_range_in_ibp",
                       "ok_samples_in_native")}
    add("E18-k per edge: every native exact range (pwl) lies in the hinge-wise "
        "IBP range; sampled true edge values lie in the native relaxation, the "
        "hinge-wise triangle (+ certified conversion error) and the converted "
        "IBP range", not any(fails.values()), n_summary_rows=len(ed), **fails)
    pw_ed = [r for r in ed if r["arm"] == "pwl"]
    sub = max((r.get("max_subadd_phi_over_dz", 0.0) for r in pw_ed),
              default=0.0)
    cva = min((r.get("min_triarea_over_conv", np.inf) for r in pw_ed
               if r.get("n_triarea_over_conv")), default=np.inf)
    cvs = min((r.get("min_stripa_over_conv", np.inf) for r in pw_ed
               if r.get("n_stripa_over_conv")), default=np.inf)
    add("E18-l pwl edges: (iii) gap_phi(sum a_g s_g) <= sum |a_g| gap_g at the "
        "DeepZ slopes; (ii) area(conv graph) <= area(hinge-wise triangle) and "
        "<= area(native strip)", sub <= 1 + 1e-9 and cva >= 1 - 1e-9 and
        cvs >= 1 - 1e-9, max_subadd_ratio=_f(sub),
        min_triarea_over_conv=_f(cva), min_striparea_over_conv=_f(cvs))
    dr = [r for r in rows if r["kind"] == "depth"]
    bad = [f"{r['net']} p{r['point']} eps{r['eps']} {r['method']} s={r['s']}"
           for r in dr if not r["sound"]]
    add("E18-m depth study: every bound <= attack margin and every output box "
        "contains the 4,000 samples", not bad, n=len(dr), failures=bad[:30])
    err = [f"{r['instance']} {r['qid']} {r['member']}: {r.get('error')}"
           for r in qrows if r["verdict"] == "ERROR"]
    add("E18-j no method errored", not err, n=len(err), failures=err[:30])
    return ck


def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    L = ["# E18 -- KAN-native verification vs the equivalent ReLU network\n",
         f"Written {meta['written']}; `{meta['command']}`; wall "
         f"{meta['wall_secs'] / 60:.1f} min, {meta['workers']} workers, "
         f"per-(query, method) limit {meta['T_LIM']:.0f} s on both sides.  "
         f"Versions: {meta['versions']}.\n",
         f"Query selection: {meta['query_selection']}.\n",
         "## Gates (verbatim)\n"]
    for c in [r for r in rows if r["kind"] == "check"]:
        ex = {k: v for k, v in c.items() if k not in ("kind", "name", "passed",
                                                       "failures", "kan_over",
                                                       "per_instance")}
        L.append(f"- **{c['name']}**: {'PASS' if c['passed'] else 'FAIL'} -- "
                 f"{json.dumps(ex, default=str)}")
        for f in c.get("failures", [])[:10]:
            L.append(f"    - {f}")
    L.append("\n## Load snapshots\n")
    for ld in meta.get("loads", []):
        fg = sorted({p['cmd'][:70] for p in ld.get('foreign', [])
                     if '-mcp' not in p['cmd']})
        L.append(f"- {ld.get('time')}: cpu {ld.get('cpu_percent')} %, "
                 f"{ld.get('n_python')} python processes; foreign (non-MCP): "
                 f"{fg}")
    L.append("\n## Sizes (conversion)\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "net"], [
        ("instance", "instance", None), ("s", "s", None),
        ("G", "grid_G", None), ("KAN params", "kan_params", "d"),
        ("KAN edges", "kan_edges", "d"),
        ("ReLU hinges (shared)", "relu_hinges", "d"),
        ("pass-through", "relu_passthrough", "d"),
        ("ReLU params dense", "relu_params_dense", "d"),
        ("ReLU params nnz", "relu_params_nnz", "d"),
        ("hinges unshared", "relu_unshared_hinges", "d"),
        ("params unshared", "relu_unshared_params", "d"),
        ("equiv |diff|", "equiv_max_abs", ".1e"),
        ("aug equiv", "aug_equiv_max_abs", ".1e"),
        ("glob err width", "err_glob_width", None)]))
    L.append("\n## Head-to-head (paired queries)\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "h2h"], [
        ("instance", "instance", None), ("pair", "pair", None),
        ("ReLU", "relu", None), ("n", "n", "d"),
        ("KAN dec", "kan_decided", "d"), ("ReLU dec", "relu_decided", "d"),
        ("KAN proved", "kan_proved", "d"), ("ReLU proved", "relu_proved", "d"),
        ("KAN med s", "kan_median_secs", ".3g"),
        ("ReLU med s", "relu_median_secs", ".3g"),
        ("med ratio R/K", "median_time_ratio_relu_over_kan", ".3g"),
        ("bound diff R-K", "median_bound_diff_relu_minus_kan", ".3g"),
        ("KAN tighter", "n_kan_tighter", "d"),
        ("ReLU tighter", "n_relu_tighter", "d"),
        ("KAN LPs", "kan_median_lps", ".0f"),
        ("ReLU LPs", "relu_median_lps", ".0f"),
        ("KAN stars", "kan_median_stars_out", ".0f"),
        ("ReLU stars", "relu_median_stars_out", ".0f"),
        ("KAN nodes", "kan_median_mip_nodes", ".0f"),
        ("ReLU nodes", "relu_median_mip_nodes", ".0f"),
        ("KAN bin", "kan_median_n_bin", ".0f"),
        ("ReLU bin", "relu_median_n_bin", ".0f")]))
    L.append("\n## Per-edge tightness: one univariate function vs its hinge "
             "terms\n")
    L.append("Ratios are hinge-wise / native (> 1: native tighter).  `IBP/rng`:"
             " hinge-wise IBP width over the exact 1-D range (pwl; cubic: the "
             "native certified range).  `DZ/chord`, `tri-max/chord`: DeepZ "
             "parallel gap and max vertical width of the CROWN triangle over "
             "the native chord-slope parallel gap; `tri-area/strip`: areas; "
             "`#tri<nat`: edges where the hinge-wise triangle is tighter (max "
             "width); `#area<`: where its area is smaller; `subadd`: "
             "gap_phi(sum a_g s_g) / sum |a_g| gap_g (<= 1, (iii)); "
             "`tri/conv`: triangle area over the convex-hull area (>= 1, "
             "(ii)); `err/chord` (cubic): certified conversion error over the "
             "native gap.\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "edge"], [
        ("instance", "instance", None), ("s", "s", None),
        ("layer", "layer", "d"), ("stratum", "stratum", None),
        ("edges", "n_edges", "d"),
        ("IBP/rng", "median_ibp_over_native_range", ".3g"),
        ("IBP/rng max", "max_ibp_over_native_range", ".3g"),
        ("DZ/chord", "median_dz_over_native_chord", ".3g"),
        ("tri-max/chord", "median_trimax_over_native_chord", ".3g"),
        ("#tri<nat", "n_trimax_over_native_chord_lt1", "d"),
        ("tri-area/strip", "median_triarea_over_native_strip", ".3g"),
        ("#area<", "n_triarea_over_native_strip_lt1", "d"),
        ("tri-max/opt", "median_trimax_over_native_opt", ".3g"),
        ("subadd", "median_subadd_phi_over_dz", ".3g"),
        ("tri/conv", "median_triarea_over_conv", ".3g"),
        ("err/chord", "median_err_over_native_chord", ".3g")]))
    L.append("\n## End-to-end tightness vs depth\n")
    L.append("Per network and matched relaxation class: median over 24 "
             "queries of (converted / native) certified output-width ratio "
             "and gap to the attack margin (< 1: the converted pipeline is "
             "tighter).\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "depth_agg"], [
        ("net", "net", None), ("depth", "depth", "d"), ("arm", "arm", None),
        ("pair", "pair", None), ("s", "s", None), ("n", "n", "d"),
        ("KAN wr", "kan_median_width_ratio", ".3g"),
        ("ReLU wr", "relu_median_width_ratio", ".3g"),
        ("wr R/K", "median_width_ratio_relu_over_kan", ".3g"),
        ("#R tighter", "n_relu_width_tighter", "d"),
        ("gap R/K", "median_gap_ratio_relu_over_kan", ".3g"),
        ("#R gap<", "n_relu_gap_tighter", "d"),
        ("KAN s", "kan_median_secs", ".3g"),
        ("ReLU s", "relu_median_secs", ".3g")]))
    if any(r["kind"] == "ablation_agg" for r in rows):
        L.append("\n## Ablation: finer conversion of the 784-input cubic "
                 "nets\n")
        L.append("Native members (side kan) from the main run; converted "
                 "members at the main run's s = 1, 4 and at the ablation's "
                 "finer s (s = 8; depth-2: layer-1 s = 4, layer-2 s = 16 / "
                 "64).  `gap` = attack margin - certified margin (median).\n")
        L.append(C.md_table([r for r in rows if r["kind"] == "ablation_agg"], [
            ("instance", "instance", None), ("side", "side", None),
            ("member", "member", None), ("n", "n", "d"),
            ("proved", "n_proved", "d"), ("falsified", "n_falsified", "d"),
            ("T/O", "n_timeout", "d"), ("med s", "median_secs", ".3g"),
            ("med gap", "median_gap_to_attack", ".3g")]))
        L.append(C.md_table([r for r in rows if r["kind"] == "ablation_net"], [
            ("instance", "instance", None), ("s", "s", None),
            ("hinges", "relu_hinges", "d"),
            ("params nnz", "relu_params_nnz", "d"),
            ("convert s", "convert_secs", ".1f"),
            ("glob err width", "err_glob_width", None)]))
    L.append("\n## Per instance x member (both sides)\n")
    L.append(C.md_table([r for r in rows if r["kind"] == "agg"], [
        ("instance", "instance", None), ("side", "side", None),
        ("member", "member", None), ("n", "n", "d"),
        ("R/P", "n_proved", "d"), ("F", "n_falsified", "d"),
        ("U", "n_unknown", "d"), ("T/O", "n_timeout", "d"),
        ("E", "n_enclosed", "d"), ("err", "n_error", "d"),
        ("med s", "median_secs", ".3g"), ("tot s", "total_secs", ".3g"),
        ("med bound", "median_bound", ".3g"),
        ("med gap", "median_gap_to_attack", ".3g"),
        ("med wr", "median_width_ratio", ".3g"),
        ("med LPs", "median_lps", ".0f"),
        ("med stars", "median_stars_out", ".0f"),
        ("med nodes", "median_mip_nodes", ".0f"),
        ("med bin", "median_n_bin", ".0f"),
        ("med unstable", "median_unstable", ".0f"),
        ("med BaB doms", "median_bab_domains", ".0f")]))
    C.write_md(ID, "\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--fresh", action="store_true",
                    help="ignore the per-task checkpoints")
    ap.add_argument("--ablation-784", action="store_true",
                    help="append the finer-conversion ablation of the "
                         "784-input cubic nets to the existing results")
    a = ap.parse_args()
    if a.ablation_784:
        sys.exit(ablation_main(workers=a.workers))
    sys.exit(main(quick=a.quick, render_only=a.render_only,
                  only=a.only.split(",") if a.only else None,
                  workers=a.workers, fresh=a.fresh))
