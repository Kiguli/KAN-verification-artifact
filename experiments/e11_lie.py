"""E11 -- Lie-derivative discharge (Proposition 2) on the CS1 pendulum barrier.

Theory: ``theory/kanverify-theory.md`` Section 5b (Lemma 10, Proposition 2);
paper ``paper/main.tex`` Proposition ``prop:lie`` and its appendix proof.
Id ``e11_lie``; figure ``f9_lie``.  Nets: exactly the CS1 nets of E5-CS1
(``C.train_best(C.load_case(case), arm, seeds=(0,1,2))``), so the barrier and
controller verified here are bit-identical to the ones in
``results/e5_cs1_pendulum.md``.

What is computed
----------------
1. **Derivative edges (Lemma 10).**  Each edge's spline part is differentiated
   by the standard B-spline recurrence ``k (c_i - c_{i-1}) / (t_{i+k} - t_i)``
   on the *same* knot vector, giving a degree-``k-1`` spline; the base branch
   contributes ``w * silu'``.  The coefficients are validated against central
   finite differences of kanverify's own forward evaluation on a dense grid
   (MUST PASS, gate A), and cross-checked against
   ``kanverify.spline.bspline_basis_derivative``.
2. **Gradient enclosure (Proposition 2.1-2.3).**  Per box,
   ``dB/dx_p = sum_q phi'_q(z_q) psi'_{q,p}(x_p)`` with ``[z_q]`` the coordinate
   bounds of layer 1's output star union (exact for the pwl arm, hybrid for the
   cubic arm), certified ranges for every factor, and sign-aware interval
   products and sums.
3. **Lie derivative.**  ``L = grad B . f(x, u_net(x))`` with ``f`` enclosed by
   interval arithmetic (``sin`` by monotonicity on ``[-pi/4, pi/4]``) and
   ``u_net``'s range from star reachability on the same box.
4. **Band cover (Proposition 2.4).**  ``X`` is cut into an ``N x N`` grid; the
   boxes whose *certified* ``B_net`` range straddles 0 cover ``{B_net = 0}``.
   Each such box is certified for ``sup L <= 0``; failures are split 2x2 and
   retried, to depth 2.

Honesty
-------
Whether ``sup L <= 0`` actually holds is an empirical question: this barrier was
fit to ``B*`` by regression, never trained for the Lie condition.  A failing box
is reported as a failing box, together with the sampled ``L`` on it, so that an
attainable violation is distinguishable from relaxation slack.  Nothing is tuned
to make the property pass.

Everything measured is cached in ``results/e11_lie.json``; ``--render-only``
re-renders the markdown and both figure formats from that cache and measures
nothing (the ``B_net`` contour grids are cached for exactly this reason).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np

import common as C
from kanverify import (ReachStats, box_star, bspline_basis, certified_range,
                     eval_piecewise_poly, hull, reach_layer, silu,
                     to_piecewise_poly)
# Deliberate private imports, both for the same reason: the enclosures below
# must use *the same* piece convention and the same Lipschitz rule as
# kanverify.reach/relax do, or the derivative machinery could silently drift away
# from the network machinery it is supposed to differentiate.  Duplicating the
# code here would risk exactly that divergence (DESIGN.md Section 0 allows the
# underscore import with this comment).
from kanverify.reach import _regions
from kanverify.relax import poly_lipschitz
from kanverify.spline import bspline_basis_derivative

ID = "e11_lie"
FIG = "f9_lie"

XL = C.CS1_XLIM                       # pi/4: X = [-pi/4, pi/4]^2, u = x / XL
CONFIGS = (("pwl", "exact"), ("cubic", "hybrid"))
N0 = 16                               # initial band cover: N0 x N0 over X
MAX_DEPTH = 2                         # refinement depth for failing band boxes
MAX_STARS = 200_000
GATE = {"cs1-barrier": 0.003, "cs1-ctrl": 0.05}    # raw-unit test RMSE gates

# sup |silu''| = 0.5, attained at x = 0.  Derivation:
#   silu'(x)  = s + x s (1 - s),  s = sigma(x)
#   silu''(x) = 2 s(1-s) + x s(1-s)(1-2s) = (2 - x tanh(x/2)) / (4 cosh^2(x/2)),
# an *even* function whose numerator is <= 2 and whose denominator is >= 4, with
# equality only at x = 0.  The brief's suggested constant 0.26 is NOT sound --
# silu''(0) = 0.5 -- so it is rejected here and the true constant is used; the
# script verifies the bound numerically on a dense grid before using it.
SILU_D2 = 0.5
SILU_D1_LO, SILU_D1_HI = -0.1, 1.1    # certified global envelope of silu'

FD_H = 1e-5                # finite-difference step for the derivative gate
KNOT_MARGIN = 1e-3         # keep FD stencils off the knots (degree-1 kinks)
DERIV_GATE = 1e-6          # MUST PASS: relative max abs FD error
N_DERIV_PTS = 4001
N_PTS = 200                # >= 20 sample points per band box (soundness gate B)
BISECT = 60                # bisection steps for the zero-level witness search
SAMP_N, SAMP_SEED = 2000, 71          # certified-vs-attainable floor per box
PT_SEED = 72                          # per-box gradient / Lie sample points
GRID_N = 121                          # contour grid cached for --render-only
PT_TOL = 1e-6                         # relative slack on containment gates


# --------------------------------------------------------------- silu branch

def dsilu(x):
    s = 1.0 / (1.0 + np.exp(-np.asarray(x, float)))
    return s * (1.0 + np.asarray(x, float) * (1.0 - s))


def d2silu(x):
    x = np.asarray(x, float)
    s = 1.0 / (1.0 + np.exp(-x))
    return 2.0 * s * (1.0 - s) + x * s * (1.0 - s) * (1.0 - 2.0 * s)


def silu_constant_check():
    """Verify the certified constants for silu' and silu'' before using them."""
    xs = np.linspace(-40.0, 40.0, 2_000_001)
    d2 = d2silu(xs)
    fd = (dsilu(xs + 1e-5) - dsilu(xs - 1e-5)) / 2e-5
    return dict(kind="silu", d2_max=float(np.abs(d2).max()),
                d2_at_zero=float(d2silu(np.array([0.0]))[0]),
                d2_fd_err=float(np.abs(d2 - fd).max()),
                d1_max=float(dsilu(xs).max()), d1_min=float(dsilu(xs).min()),
                const_used=SILU_D2, const_brief=0.26,
                brief_const_safe=bool(np.abs(d2).max() <= 0.26),
                bound_ok=bool(np.abs(d2).max() <= SILU_D2 + 1e-12),
                env_ok=bool(dsilu(xs).min() >= SILU_D1_LO
                            and dsilu(xs).max() <= SILU_D1_HI))


# ------------------------------------------------------- Lemma 10: derivative

def deriv_coef(coef, knots, degree):
    """B-spline derivative coefficients ``k (c_i - c_{i-1}) / (t_{i+k} - t_i)``.

    ``coef`` has last axis ``G + k`` (the degree-``k`` basis on the extended knot
    vector ``t`` of length ``G + 2k + 1``); the result has last axis
    ``G + k + 1``, the degree-``(k-1)`` basis on the *same* knots, with the
    convention ``c_{-1} = c_{G+k} = 0`` (the boundary terms of the recurrence).
    """
    t = np.asarray(knots, dtype=float)
    k = int(degree)
    n = coef.shape[-1]
    m = n + 1                                     # number of degree-(k-1) basis
    den = t[k:k + m] - t[:m]                      # t_{j+k} - t_j, all > 0
    pad = np.zeros(coef.shape[:-1] + (n + 2,))
    pad[..., 1:n + 1] = coef
    return k * (pad[..., 1:m + 1] - pad[..., :m]) / den


class DerivLayer:
    """The derivative edges of one :class:`kanverify.KANLayer` (Lemma 10).

    ``phi'_{q,p}(x) = w_{q,p} silu'(x) + (degree-(k-1) spline)'``, held in the
    same per-cell power basis the verifier uses for the network itself.
    """

    def __init__(self, layer):
        self.layer = layer
        self.knots = layer.knots
        self.d_degree = layer.degree - 1
        self.dcoef = deriv_coef(layer.coef, self.knots, layer.degree)
        self.dpoly = to_piecewise_poly(self.dcoef, self.knots, self.d_degree)
        self.w = layer.w_base if layer.use_base else None
        # degree-1 no-base edges: the derivative is piecewise *constant*, so its
        # per-cell range is exact and no Lipschitz sampling is needed (and would
        # be unsound across a knot, where the derivative jumps).
        self.exact_const = (self.d_degree == 0) and (self.w is None)

    def eval(self, p, x):
        """``phi'_{q,p}(x)`` for every ``q``; shape ``(n_out, N)``."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = eval_piecewise_poly(self.dpoly[:, p], self.knots, x)
        if self.w is not None:
            out = out + self.w[:, p][:, None] * dsilu(x)[None, :]
        return out

    def rng(self, p, l, u):
        """Certified range of ``phi'_{q,p}`` over ``[l, u]``; shape ``(n_out,)``.

        Region-by-region over the same pieces ``kanverify.reach`` splits on: on a
        bounded cell the derivative is a degree-``k-1`` polynomial (Lipschitz
        bound from :func:`kanverify.relax.poly_lipschitz`, i.e. a bound on
        ``|phi''|``), on the two tails the spline part is identically zero and
        only the base branch survives.
        """
        n_out = self.layer.n_out
        l, u = float(min(l, u)), float(max(l, u))
        lo = np.full(n_out, np.inf)
        hi = np.full(n_out, -np.inf)
        for rlo, rhi, cell in _regions(self.knots, l, u):
            if self.exact_const:
                v = (np.zeros(n_out) if cell is None
                     else self.dpoly[:, p, cell, 0])
                a, b = v, v
            else:
                lip = np.zeros(n_out)
                if cell is not None:
                    lip = lip + poly_lipschitz(self.dpoly[:, p, cell, :],
                                               rlo, rhi, float(self.knots[cell]))
                if self.w is not None:
                    lip = lip + np.abs(self.w[:, p]) * SILU_D2
                a, b = certified_range(lambda x: self.eval(p, x), lip, rlo, rhi)
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        return lo, hi


def validate_derivative(layer, dl, tag):
    """Gate A: derivative edges vs central finite differences of kanverify's own
    forward evaluation, on a dense grid that avoids the knots."""
    kn = layer.knots
    span = float(kn[-1] - kn[0])
    xs = np.linspace(kn[0] - 0.15 * span, kn[-1] + 0.15 * span, N_DERIV_PTS)
    keep = np.min(np.abs(xs[:, None] - kn[None, :]), axis=1) > KNOT_MARGIN
    xs = xs[keep]

    def edge(p, x):
        """The true edge functions leaving ``p``, straight from kanverify."""
        B = bspline_basis(np.asarray(x, float), kn, layer.degree)
        out = layer.coef[:, p, :] @ B.T
        if layer.use_base:
            out = out + layer.w_base[:, p][:, None] * silu(np.asarray(x, float))
        return out

    err_fd = 0.0
    err_basis = 0.0
    scale = 1.0
    for p in range(layer.n_in):
        ana = dl.eval(p, xs)
        fd = (edge(p, xs + FD_H) - edge(p, xs - FD_H)) / (2.0 * FD_H)
        dB = bspline_basis_derivative(xs, kn, layer.degree)
        alt = layer.coef[:, p, :] @ dB.T
        if layer.use_base:
            alt = alt + layer.w_base[:, p][:, None] * dsilu(xs)[None, :]
        err_fd = max(err_fd, float(np.abs(ana - fd).max()))
        err_basis = max(err_basis, float(np.abs(ana - alt).max()))
        scale = max(scale, float(np.abs(ana).max()))
    return dict(kind="deriv", tag=tag, degree=int(layer.degree),
                d_degree=int(dl.d_degree), use_base=bool(layer.use_base),
                n_pts=int(xs.size), n_edges=int(layer.n_in * layer.n_out),
                fd_step=FD_H, max_abs_err=err_fd, scale=scale,
                rel_err=err_fd / scale, max_err_vs_basis_deriv=err_basis,
                gate=DERIV_GATE, gate_pass=bool(err_fd / scale <= DERIV_GATE))


# ------------------------------------------------------- interval arithmetic

def _imul(a_lo, a_hi, b_lo, b_hi):
    """Sign-aware interval product (element-wise, broadcasting)."""
    p = np.stack(np.broadcast_arrays(a_lo * b_lo, a_lo * b_hi,
                                     a_hi * b_lo, a_hi * b_hi))
    return p.min(axis=0), p.max(axis=0)


# ------------------------------------------------------------- certification

def barrier_box(net, dl1, dl2, mode, u_lo, u_hi):
    """One reachability pass: certified ``[z_q]`` (layer 1) and ``[B_net]``."""
    st = ReachStats()
    t0 = time.perf_counter()
    s1 = reach_layer([box_star(u_lo, u_hi)], net.layers[0], mode=mode,
                     max_stars=MAX_STARS, stats=st)
    z_lo, z_hi = hull(s1, net.widths[1])
    s2 = reach_layer(s1, net.layers[1], mode=mode, max_stars=MAX_STARS, stats=st)
    b_lo, b_hi = hull(s2, 1)
    return dict(z_lo=z_lo, z_hi=z_hi, b_lo=float(b_lo[0]), b_hi=float(b_hi[0]),
                stars1=len(s1), stars=len(s2),
                split_truncated=bool(st.split_truncated),
                secs=float(time.perf_counter() - t0))


def grad_enclosure(dl1, dl2, z_lo, z_hi, u_lo, u_hi):
    """Proposition 2.2-2.3: certified ``[dB_net/du_p]`` over the box."""
    H = len(z_lo)
    phi_lo = np.empty(H)
    phi_hi = np.empty(H)
    for q in range(H):
        a, b = dl2.rng(q, z_lo[q], z_hi[q])          # layer 2 has n_out = 1
        phi_lo[q], phi_hi[q] = a[0], b[0]
    g_lo = np.empty(2)
    g_hi = np.empty(2)
    psi = []
    for p in range(2):
        a, b = dl1.rng(p, u_lo[p], u_hi[p])          # shape (H,), indexed by q
        lo, hi = _imul(phi_lo, phi_hi, a, b)
        g_lo[p], g_hi[p] = float(lo.sum()), float(hi.sum())
        psi.append((a, b))
    return g_lo, g_hi, phi_lo, phi_hi, psi


def lie_bounds(g_lo_net, g_hi_net, sd_b, x_lo, x_hi, u_lo_raw, u_hi_raw):
    """``L = grad B . f(x, u_net(x))`` by sign-aware interval arithmetic.

    ``grad_x B_raw = (sd_b / XL) * grad_u B_net`` (``sd_b > 0``); ``f_1 = x_2``;
    ``f_2 = 9.8 sin(x_1) + u``, with ``sin`` monotone on ``[-pi/4, pi/4]``.
    """
    s = sd_b / XL
    gl, gh = s * np.asarray(g_lo_net), s * np.asarray(g_hi_net)
    f1_lo, f1_hi = x_lo[1], x_hi[1]
    f2_lo = 9.8 * np.sin(x_lo[0]) + u_lo_raw
    f2_hi = 9.8 * np.sin(x_hi[0]) + u_hi_raw
    t1 = _imul(gl[0], gh[0], f1_lo, f1_hi)
    t2 = _imul(gl[1], gh[1], f2_lo, f2_hi)
    return (float(t1[0] + t2[0]), float(t1[1] + t2[1]),
            (float(gl[0]), float(gh[0]), float(gl[1]), float(gh[1])),
            (float(f1_lo), float(f1_hi), float(f2_lo), float(f2_hi)))


def sample_points(u_lo, u_hi, seed, n=N_PTS):
    """Interior points of the box (kept off the faces so the FD stencil stays in)."""
    rng = np.random.default_rng(seed)
    w = np.asarray(u_hi) - np.asarray(u_lo)
    return np.asarray(u_lo) + w * rng.uniform(1e-3, 1.0 - 1e-3, size=(n, 2))


def sampled_lie(bnet, cnet, scale, U):
    """Attainable ``L`` and ``grad B_net`` at concrete points (FD, independent
    of the certified machinery above)."""
    mu_b, sd_b, mu_c, sd_c = scale
    h = 1e-6
    gu = np.empty((U.shape[0], 2))
    for p in range(2):
        e = np.zeros(2)
        e[p] = h
        gu[:, p] = ((bnet.forward(U + e)[:, 0] - bnet.forward(U - e)[:, 0])
                    / (2.0 * h))
    X = U * XL
    graw = sd_b * gu / XL
    u_raw = mu_c + sd_c * cnet.forward(U)[:, 0]
    f1 = X[:, 1]
    f2 = 9.8 * np.sin(X[:, 0]) + u_raw
    return graw[:, 0] * f1 + graw[:, 1] * f2, gu, u_raw


def level_set_witness(bnet, cnet, scale, U, Bs, Ls):
    """A point **on** ``{B_net = 0}`` inside the box with the largest ``L``.

    A sampled ``L > 0`` somewhere in a band box is not yet a violation of the
    barrier condition: the condition only constrains the zero level set. So for
    every sampled point with ``L > 0`` we bisect the segment to the nearest
    sampled point of opposite ``B`` sign -- the box is convex, so the whole
    segment lies inside it, and ``B_net`` is continuous, so the bisection
    converges to a genuine zero-level point of the trained barrier. Its ``L`` is
    an *exhibited* violation when positive, not an inference from a bound.
    """
    mu_b, sd_b = scale[0], scale[1]
    pos = np.flatnonzero(Ls > 0.0)
    if pos.size == 0 or not (np.any(Bs > 0.0) and np.any(Bs < 0.0)):
        return None, None, 0
    best_L, best_x, n = -np.inf, None, 0
    for i in pos[np.argsort(-Ls[pos])][:8]:          # the 8 most promising
        opp = np.flatnonzero(np.sign(Bs) == -np.sign(Bs[i]))
        if opp.size == 0:
            continue
        j = opp[int(np.argmin(np.linalg.norm(U[opp] - U[i], axis=1)))]
        a, b, fa = U[i].copy(), U[j].copy(), float(Bs[i])
        for _ in range(BISECT):
            m = 0.5 * (a + b)
            fm = mu_b + sd_b * float(bnet.forward(m[None, :])[0, 0])
            if (fm > 0.0) == (fa > 0.0):
                a, fa = m, fm
            else:
                b = m
        m = 0.5 * (a + b)
        Lm = float(sampled_lie(bnet, cnet, scale, m[None, :])[0][0])
        n += 1
        if Lm > best_L:
            best_L, best_x = Lm, m
    if best_x is None:
        return None, None, 0
    return best_L, (best_x * XL).tolist(), n


def tgt_sup_lie(x_lo, x_hi):
    """``sup`` over the box of the *design* Lie derivative ``L_f B* = -|x|^2``
    (exact: ``u*`` feedback-linearises to ``A = [[0,1],[-4,-4]]`` and
    ``A'P + PA = -I``)."""
    m = 0.0
    for i in (0, 1):
        lo, hi = float(x_lo[i]), float(x_hi[i])
        m += 0.0 if lo <= 0.0 <= hi else min(lo * lo, hi * hi)
    return -m


# --------------------------------------------------------------- band cover

def grid_boxes(n):
    e = np.linspace(-1.0, 1.0, n + 1)
    out = []
    for i in range(n):
        for j in range(n):
            out.append(dict(idx=len(out), row=i, col=j,
                            u_lo=[float(e[i]), float(e[j])],
                            u_hi=[float(e[i + 1]), float(e[j + 1])]))
    return out


def children(u_lo, u_hi):
    m = [(u_lo[0] + u_hi[0]) / 2.0, (u_lo[1] + u_hi[1]) / 2.0]
    out = []
    for a in ((u_lo[0], m[0]), (m[0], u_hi[0])):
        for b in ((u_lo[1], m[1]), (m[1], u_hi[1])):
            out.append(([a[0], b[0]], [a[1], b[1]]))
    return out


def certify_node(nets, dls, arm, mode, scale, u_lo, u_hi, node_id, known=None):
    """Certify one box: ``[B_net]``, ``[grad B]``, ``[u_net]``, ``[L]`` + samples."""
    bnet, cnet = nets
    dl1, dl2 = dls
    mu_b, sd_b, mu_c, sd_c = scale
    u_lo = np.asarray(u_lo, float)
    u_hi = np.asarray(u_hi, float)
    x_lo, x_hi = u_lo * XL, u_hi * XL

    b = known if known is not None else barrier_box(bnet, dl1, dl2, mode,
                                                    u_lo, u_hi)
    b_lo_raw = mu_b + sd_b * b["b_lo"]
    b_hi_raw = mu_b + sd_b * b["b_hi"]
    band = bool(b_lo_raw <= 0.0 <= b_hi_raw)

    row = dict(u_lo=u_lo.tolist(), u_hi=u_hi.tolist(),
               x_lo=x_lo.tolist(), x_hi=x_hi.tolist(),
               b_lo=b_lo_raw, b_hi=b_hi_raw, band=band,
               z_lo=[float(v) for v in b["z_lo"]],
               z_hi=[float(v) for v in b["z_hi"]],
               stars_b=int(b["stars"]),
               # at depth 0 the pass was already paid for (and timed) by the
               # grid sweep, so it is not charged to the band budget twice
               secs_b=0.0 if known is not None else float(b["secs"]),
               split_truncated=bool(b["split_truncated"]))
    if not band:
        return row

    t0 = time.perf_counter()
    g_lo, g_hi, phi_lo, phi_hi, psi = grad_enclosure(dl1, dl2, b["z_lo"],
                                                     b["z_hi"], u_lo, u_hi)
    st = ReachStats()
    cs = reach_layer([box_star(u_lo, u_hi)], cnet.layers[0], mode=mode,
                     max_stars=MAX_STARS, stats=st)
    cs = reach_layer(cs, cnet.layers[1], mode=mode, max_stars=MAX_STARS, stats=st)
    c_lo, c_hi = hull(cs, 1)
    u_lo_raw = mu_c + sd_c * float(c_lo[0])
    u_hi_raw = mu_c + sd_c * float(c_hi[0])
    L_lo, L_hi, graw, frange = lie_bounds(g_lo, g_hi, sd_b, x_lo, x_hi,
                                          u_lo_raw, u_hi_raw)
    secs_l = float(time.perf_counter() - t0)

    # ---- soundness gate B: samples inside the certified enclosures
    U = sample_points(u_lo, u_hi, [PT_SEED, node_id])
    Ls, gu, us = sampled_lie(bnet, cnet, scale, U)
    bs = mu_b + sd_b * bnet.forward(U)[:, 0]
    sg = max(1.0, float(np.abs(gu).max()))
    grad_ok = bool(np.all(gu[:, 0] >= g_lo[0] - PT_TOL * sg)
                   and np.all(gu[:, 0] <= g_hi[0] + PT_TOL * sg)
                   and np.all(gu[:, 1] >= g_lo[1] - PT_TOL * sg)
                   and np.all(gu[:, 1] <= g_hi[1] + PT_TOL * sg))
    sl = max(1.0, float(np.abs(Ls).max()))
    lie_ok = bool(np.all(Ls >= L_lo - PT_TOL * sl)
                  and np.all(Ls <= L_hi + PT_TOL * sl))
    su = max(1.0, abs(u_hi_raw), abs(u_lo_raw))
    ctrl_ok = bool(np.all(us >= u_lo_raw - PT_TOL * su)
                   and np.all(us <= u_hi_raw + PT_TOL * su))
    b_ok = bool(np.all(bs >= b_lo_raw - PT_TOL) and np.all(bs <= b_hi_raw + PT_TOL))
    lvl_L, lvl_x, lvl_n = level_set_witness(bnet, cnet, scale, U, bs, Ls)
    if lvl_L is not None:
        # the witness is a point of the box, so the certified interval must
        # contain its L as well -- one more attainable check, for free
        lie_ok = lie_ok and bool(L_lo - PT_TOL * sl <= lvl_L <= L_hi + PT_TOL * sl)

    row.update(
        lvl_L=lvl_L, lvl_x=lvl_x, lvl_n=int(lvl_n),
        lvl_violation=bool(lvl_L is not None and lvl_L > 0.0),g_lo_net=[float(v) for v in g_lo], g_hi_net=[float(v) for v in g_hi],
               g_lo_raw=[graw[0], graw[2]], g_hi_raw=[graw[1], graw[3]],
               phi_lo=[float(v) for v in phi_lo], phi_hi=[float(v) for v in phi_hi],
               u_lo_raw=u_lo_raw, u_hi_raw=u_hi_raw,
               f1_lo=frange[0], f1_hi=frange[1], f2_lo=frange[2], f2_hi=frange[3],
               L_lo=L_lo, L_hi=L_hi, tgt_sup_L=tgt_sup_lie(x_lo, x_hi),
               proved=bool(L_hi <= 0.0), n_pts=int(U.shape[0]),
               samp_L_max=float(Ls.max()), samp_L_min=float(Ls.min()),
               samp_g0=[float(gu[:, 0].min()), float(gu[:, 0].max())],
               samp_g1=[float(gu[:, 1].min()), float(gu[:, 1].max())],
               samp_b=[float(bs.min()), float(bs.max())],
               grad_contains=grad_ok, lie_contains=lie_ok,
               ctrl_contains=ctrl_ok, b_contains_pts=b_ok,
               stars_u=int(len(cs)), secs_l=secs_l)
    return row


def run_arm(arm, mode, nets, dls, scale, t0):
    """The band cover for one arm: grid, flag, certify, refine."""
    boxes = grid_boxes(N0)
    grid_rows, leaves = [], []
    node = 0
    bnet = nets[0]
    for gb in boxes:
        u_lo = np.asarray(gb["u_lo"])
        u_hi = np.asarray(gb["u_hi"])
        b = barrier_box(bnet, dls[0], dls[1], mode, u_lo, u_hi)
        cva = C.certified_vs_attainable(bnet, u_lo, u_hi, [b["b_lo"]],
                                        [b["b_hi"]], n=SAMP_N, seed=SAMP_SEED)
        mu_b, sd_b = scale[0], scale[1]
        r = dict(kind="grid_box", arm=arm, mode=mode, **gb,
                 x_lo=(u_lo * XL).tolist(), x_hi=(u_hi * XL).tolist(),
                 b_lo=mu_b + sd_b * b["b_lo"], b_hi=mu_b + sd_b * b["b_hi"],
                 samp_lo=mu_b + sd_b * float(cva["samp_lo"][0]),
                 samp_hi=mu_b + sd_b * float(cva["samp_hi"][0]),
                 width_ratio=float(cva["width_ratio"]), sound=bool(cva["sound"]),
                 stars=int(b["stars"]), secs=float(b["secs"]),
                 split_truncated=bool(b["split_truncated"]))
        r["band"] = bool(r["b_lo"] <= 0.0 <= r["b_hi"])
        r["contains"] = bool(r["b_lo"] <= r["samp_lo"] + PT_TOL
                             and r["b_hi"] >= r["samp_hi"] - PT_TOL)
        grid_rows.append(r)
        if not r["band"]:
            continue
        # ---- band box: certify sup L, refine on failure
        stack = [(gb["u_lo"], gb["u_hi"], 0, b)]
        while stack:
            lo, hi, depth, known = stack.pop()
            node += 1
            row = certify_node(nets, dls, arm, mode, scale, lo, hi, node,
                               known=known)
            row.update(kind="leaf", arm=arm, mode=mode, root=gb["idx"],
                       depth=depth, node=node)
            if not row["band"]:
                row["status"] = "OFF_BAND"
                leaves.append(row)
                continue
            if row["proved"]:
                row["status"] = "PROVED"
                leaves.append(row)
                continue
            if depth < MAX_DEPTH:
                row["status"] = "SPLIT"
                leaves.append(row)
                for cl, ch in children(lo, hi):
                    stack.append((cl, ch, depth + 1, None))
            else:
                row["status"] = "FAILED"
                leaves.append(row)
    n_band = sum(r["band"] for r in grid_rows)
    print(f"[{arm}/{mode}] {N0}x{N0} grid: {n_band} band boxes, "
          f"{len(leaves)} nodes, {time.perf_counter() - t0:.0f}s")
    return grid_rows, leaves


# ------------------------------------------------------------- measurement

def measure():
    t0 = time.perf_counter()
    rows = []

    sil = silu_constant_check()
    rows.append(sil)
    print(f"[silu] max|silu''| = {sil['d2_max']:.6f} (constant used "
          f"{SILU_D2}); brief's 0.26 safe? {sil['brief_const_safe']}")

    nets, scales = {}, {}
    for case in ("cs1-barrier", "cs1-ctrl"):
        rec = C.load_case(case)
        for arm in ("cubic", "pwl"):
            with C.timed() as t:
                net, info = C.train_best(rec, arm, seeds=(0, 1, 2))
            sd = float(np.mean(rec["sd"]))
            raw = float(info["test"]) * sd
            rows.append(dict(kind="net", case=case, arm=arm,
                             seed=int(info["seed"]), train=float(info["train"]),
                             test=float(info["test"]), raw_test=raw,
                             gate=GATE[case], gate_pass=bool(raw <= GATE[case]),
                             params=C.n_params(net), mu=float(rec["mu"][0]),
                             sd=float(rec["sd"][0]),
                             all_test=[float(v) for v in info["all_test"]],
                             secs=float(t.secs)))
            print(f"[train] {case:12s} {arm:5s} seed={info['seed']} "
                  f"test={info['test']:.5f} raw={raw:.5f} "
                  f"{'PASS' if raw <= GATE[case] else 'FAIL'} ({t.secs:.0f}s)")
            nets[(case, arm)] = net
            scales[(case, arm)] = (float(rec["mu"][0]), float(rec["sd"][0]))

    # ---- gate A: derivative edges vs finite differences
    dls = {}
    for (case, arm), net in nets.items():
        for li, layer in enumerate(net.layers):
            dl = DerivLayer(layer)
            dls[(case, arm, li)] = dl
            r = validate_derivative(layer, dl, f"{case}/{arm}/L{li + 1}")
            rows.append(dict(r, case=case, arm=arm, layer=li + 1))
            print(f"[deriv] {r['tag']:26s} rel err {r['rel_err']:.3e} "
                  f"(vs basis-deriv {r['max_err_vs_basis_deriv']:.3e}) "
                  f"{'PASS' if r['gate_pass'] else 'FAIL'}")

    # ---- band cover, both arms
    for arm, mode in CONFIGS:
        bnet, cnet = nets[("cs1-barrier", arm)], nets[("cs1-ctrl", arm)]
        dl = (dls[("cs1-barrier", arm, 0)], dls[("cs1-barrier", arm, 1)])
        scale = (scales[("cs1-barrier", arm)][0], scales[("cs1-barrier", arm)][1],
                 scales[("cs1-ctrl", arm)][0], scales[("cs1-ctrl", arm)][1])
        g, lv = run_arm(arm, mode, (bnet, cnet), dl, scale, t0)
        rows += g + lv

        # contour grid of B_net (raw units), cached for --render-only
        u = np.linspace(-1.0, 1.0, GRID_N)
        U1, U2 = np.meshgrid(u, u, indexing="ij")
        Z = (scale[0] + scale[1]
             * bnet.forward(np.stack([U1.ravel(), U2.ravel()], 1))[:, 0]
             ).reshape(GRID_N, GRID_N)
        rows.append(dict(kind="grid", arm=arm, n=GRID_N,
                         x=" ".join(f"{v:.6f}" for v in u * XL),
                         z=[" ".join(f"{v:.6f}" for v in Z[i])
                            for i in range(GRID_N)],
                         encoding="z[i] = row x1 = x[i], columns x2 = x"))

    rows += aggregates(rows)
    checks = run_checks(rows)
    wall = time.perf_counter() - t0
    meta = dict(design="task brief E11a; theory Section 5b (Lemma 10, Prop 2)",
                claims="Proposition 2 (paper prop:lie)", wall_secs=round(wall, 1),
                grid=N0, max_depth=MAX_DEPTH, max_stars=MAX_STARS,
                n_pts=N_PTS, samp_n=SAMP_N, samp_seed=SAMP_SEED,
                pt_seed=PT_SEED, fd_step=FD_H, deriv_gate=DERIV_GATE,
                silu_d2=SILU_D2, configs=[f"{a}/{m}" for a, m in CONFIGS],
                checks=checks,
                nets={f"{r['case']}/{r['arm']}":
                      dict(seed=r["seed"], test=r["test"], raw_test=r["raw_test"])
                      for r in rows if r["kind"] == "net"})
    print(f"[wall] {wall:.1f}s")
    return C.write_rows(ID, rows, meta)


def aggregates(rows):
    out = []
    for arm, mode in CONFIGS:
        gb = [r for r in rows if r["kind"] == "grid_box" and r["arm"] == arm]
        lv = [r for r in rows if r["kind"] == "leaf" and r["arm"] == arm]
        if not gb:
            continue
        band = [r for r in gb if r["band"]]
        d0 = [r for r in lv if r["depth"] == 0]
        term = [r for r in lv if r["status"] != "SPLIT"]
        failed = [r for r in term if r["status"] == "FAILED"]
        # a root band box is discharged iff none of its terminal leaves failed
        bad_roots = {r["root"] for r in failed}
        # the certificate is the set of *terminal* leaves: a split parent's bound
        # is superseded by its children's, so it must not set the worst-case
        L_all = [r["L_hi"] for r in term if "L_hi" in r]
        L_d0 = [r["L_hi"] for r in d0 if "L_hi" in r]
        a = dict(kind="agg", arm=arm, mode=mode, n_grid=len(gb),
                 n_band=len(band), n_nodes=len(lv), n_terminal=len(term),
                 n_proved_d0=sum(r["status"] == "PROVED" for r in d0),
                 n_split_d0=sum(r["status"] == "SPLIT" for r in d0),
                 n_proved=sum(r["status"] == "PROVED" for r in term),
                 n_off_band=sum(r["status"] == "OFF_BAND" for r in term),
                 n_failed=len(failed),
                 n_roots_discharged=len(band) - len(bad_roots),
                 roots_frac=(len(band) - len(bad_roots)) / max(1, len(band)),
                 leaf_frac=(len(term) - len(failed)) / max(1, len(term)),
                 n_depth1=sum(r["depth"] == 1 for r in lv),
                 n_depth2=sum(r["depth"] == 2 for r in lv),
                 worst_sup_L=float(max(L_all)) if L_all else None,
                 worst_sup_L_d0=float(max(L_d0)) if L_d0 else None,
                 worst_root=int(max(((r["L_hi"], r["root"]) for r in term
                                     if "L_hi" in r), default=(0.0, -1))[1]),
                 samp_L_max=float(max((r["samp_L_max"] for r in lv
                                       if "samp_L_max" in r), default=0.0)),
                 n_attainable=sum(r.get("samp_L_max", -1.0) > 0.0 for r in failed),
                 n_lvl_violation=sum(bool(r.get("lvl_violation")) for r in failed),
                 n_lvl_violation_all=sum(bool(r.get("lvl_violation"))
                                         for r in term),
                 lvl_L_max=(lambda v: float(max(v)) if v else None)(
                     [r["lvl_L"] for r in term if r.get("lvl_L") is not None]),
                 tgt_sup_L=float(max((r["tgt_sup_L"] for r in lv
                                      if "tgt_sup_L" in r), default=0.0)),
                 mean_width_ratio=float(np.mean([r["width_ratio"] for r in gb])),
                 mean_stars=float(np.mean([r["stars"] for r in gb])),
                 grid_secs=float(np.sum([r["secs"] for r in gb])),
                 band_secs=float(np.sum([r.get("secs_b", 0.0)
                                         + r.get("secs_l", 0.0) for r in lv])),
                 all_sound=bool(all(r["sound"] and r["contains"] for r in gb)))
        out.append(a)
    return out


def run_checks(rows):
    """MUST-PASS gates.  A failure is a result: written to JSON, printed loudly,
    and set as the exit status."""
    ck = {}
    sil = next(r for r in rows if r["kind"] == "silu")
    ck["silu_d2_bound_verified"] = bool(sil["bound_ok"] and sil["env_ok"])
    for r in (r for r in rows if r["kind"] == "deriv"):
        ck[f"deriv_fd_{r['tag'].replace('/', '_')}"] = bool(r["gate_pass"])
    for r in (r for r in rows if r["kind"] == "net"):
        ck[f"rmse_gate_{r['case']}_{r['arm']}"] = bool(r["gate_pass"])
    gb = [r for r in rows if r["kind"] == "grid_box"]
    lv = [r for r in rows if r["kind"] == "leaf"]
    ck["B_certified_contains_sampled"] = bool(all(r["sound"] and r["contains"]
                                                  for r in gb))
    ck["grad_interval_contains_samples"] = bool(
        all(r["grad_contains"] for r in lv if "grad_contains" in r))
    ck["lie_interval_contains_samples"] = bool(
        all(r["lie_contains"] for r in lv if "lie_contains" in r))
    ck["ctrl_interval_contains_samples"] = bool(
        all(r["ctrl_contains"] for r in lv if "ctrl_contains" in r))
    ck["band_B_contains_samples"] = bool(
        all(r["b_contains_pts"] for r in lv if "b_contains_pts" in r))
    ck["min_20_points_per_band_box"] = bool(
        all(r["n_pts"] >= 20 for r in lv if "n_pts" in r))
    ck["no_split_truncated"] = bool(not any(r["split_truncated"] for r in gb)
                                    and not any(r["split_truncated"] for r in lv))
    bad = [k for k, v in ck.items() if not v]
    print("[checks] " + ("ALL PASS" if not bad else "FAILED: " + ", ".join(bad)))
    return ck


# ----------------------------------------------------------------- markdown

SCOPE = """This is the third barrier condition, the one E5-CS1 explicitly did
**not** discharge: `L_f B = grad(B) . f(x, u_net(x)) <= 0` on the zero level set
`{B_net = 0}`. Proposition 2 makes it checkable against the *trained spline
network* rather than a symbolic surrogate: the derivative of a degree-`k` spline
edge is a degree-`(k-1)` spline on the same knots (Lemma 10), so every factor of
`dB/dx_p = sum_q phi'_q(z_q) psi'_{q,p}(x_p)` lands inside the same
certified-range machinery, `[z_q]` is a by-product of star propagation, and the
boxes whose *certified* `B_net` range straddles 0 cover the level set. What is
still **not** claimed: this is not a closed-loop invariance proof. It certifies
the derivative condition on a cover of the zero level set of the trained barrier,
under the trained controller, in continuous time -- one of the three barrier
conditions, next to P1/P2 of E5-CS1. Discretisation, the region between the level
set and the unsafe set, and any completeness statement are outside it.

One more piece of small print, stated rather than hidden: the `pwl` arm's barrier
is piecewise **linear**, so it is not differentiable on the (measure-zero) set of
knot preimages. The enclosure used here is the interval hull of the derivative
values on every knot cell the box meets, which contains the Clarke generalised
gradient at those points, so `sup L <= 0` certified this way is the correct
non-smooth reading of the condition; for the `cubic` arm the barrier is `C^2` and
no such caveat is needed."""

HONESTY = """The barrier was fit to `B*` by **regression**, not trained for the
Lie condition, and nothing here was tuned to make the property pass. Every box
that fails is reported as a failing box, and each failure is classified by what
can actually be exhibited on it, in three tiers:

- **violation on `{B=0}`** -- the script bisects between two sampled points of
  opposite `B` sign inside the (convex) box and returns a concrete state on the
  zero level set with `L_f B > 0`. The trained barrier does not satisfy the
  derivative condition, full stop.
- **`L > 0` in the box only** -- a sampled point of the box has `L > 0` but no
  zero-level witness was found there; that is evidence of a tight or violated
  condition nearby, *not* a violation, because the condition only constrains
  `{B = 0}`.
- **relaxation slack** -- certified `sup L > 0` while every sampled `L` in the
  box is negative: the enclosure, not the network, is what fails."""


def _bx(r):
    return (f"[{r['x_lo'][0]:+.3f},{r['x_hi'][0]:+.3f}]x"
            f"[{r['x_lo'][1]:+.3f},{r['x_hi'][1]:+.3f}]")


def render_md(payload):
    rows, meta = payload["rows"], payload["meta"]
    sil = next(r for r in rows if r["kind"] == "silu")
    nets = [r for r in rows if r["kind"] == "net"]
    dv = [r for r in rows if r["kind"] == "deriv"]
    gb = [r for r in rows if r["kind"] == "grid_box"]
    lv = [r for r in rows if r["kind"] == "leaf"]
    agg = [r for r in rows if r["kind"] == "agg"]
    ck = meta["checks"]

    L = ["# E11 -- Lie-derivative discharge of Proposition 2 (CS1 pendulum barrier)",
         "",
         f"`results/{ID}.json` | theory: Section 5b (Lemma 10, Proposition 2) "
         f"| paper: `prop:lie` | wall clock {meta['wall_secs']:.0f} s "
         f"| numpy {meta['numpy']} | written {meta['written']}",
         "", "## Scope -- what is and is not claimed", "", SCOPE, "",
         "## Honesty", "", HONESTY, ""]

    # ---- derivative machinery
    L += ["## Step 1 -- derivative edges (Lemma 10) and the silu' constants", "",
          "Each edge's spline part is differentiated by the standard B-spline "
          "recurrence `k (c_i - c_{i-1}) / (t_{i+k} - t_i)` on the **same** knot "
          "vector, giving a degree-`(k-1)` spline; the base branch contributes "
          "`w silu'`. The coefficients are validated against central finite "
          "differences of kanverify's own forward evaluation "
          f"(step {meta['fd_step']:g}, {dv[0]['n_pts']} points per edge, all at "
          f"least {KNOT_MARGIN:g} away from a knot so that the degree-1 arm's "
          "derivative jumps are never straddled), and cross-checked against "
          "`kanverify.spline.bspline_basis_derivative`.", "",
          C.md_table([dict(r, verdict="PASS" if r["gate_pass"] else "**FAIL**")
                      for r in sorted(dv, key=lambda r: r["tag"])], [
              ("net / layer", "tag", ""), ("k", "degree", "d"),
              ("k-1", "d_degree", "d"), ("base", "use_base", ""),
              ("edges", "n_edges", "d"),
              ("max abs(analytic - FD)", "max_abs_err", ".3e"),
              ("scale", "scale", ".4f"), ("relative", "rel_err", ".3e"),
              ("gate <=", "gate", ".0e"),
              ("vs bspline_basis_derivative", "max_err_vs_basis_deriv", ".3e"),
              ("result", "verdict", "")]), ""]

    L += [f"**The brief's suggested constant `|silu''| <= 0.26` is not sound and "
          f"was rejected.** Measured `max |silu''| = {sil['d2_max']:.6f}`, attained "
          f"at `x = 0` where `silu''(0) = {sil['d2_at_zero']:.6f}`. The closed form "
          "`silu''(x) = (2 - x tanh(x/2)) / (4 cosh^2(x/2))` is even, its numerator "
          "is at most 2 and its denominator at least 4, so `sup |silu''| = 0.5` "
          f"exactly; the certified constant used throughout is `{meta['silu_d2']}` "
          "and the script verifies it numerically on a 2e6-point grid over "
          f"`[-40, 40]` (max discrepancy against a finite-difference of `silu'` "
          f"{sil['d2_fd_err']:.2e}) before any enclosure uses it. The theory's "
          f"global envelope `silu' in [{SILU_D1_LO}, {SILU_D1_HI}]` is verified on "
          f"the same grid (`silu'` ranges over "
          f"[{sil['d1_min']:.5f}, {sil['d1_max']:.5f}]); the enclosures below do "
          "not use it, because per-range Lipschitz certification (Lemma 8 with the "
          "constant above) is strictly sharper -- the \"sharpenable per range\" "
          "clause of Lemma 10.", ""]

    # ---- nets
    L += ["## Step 2 -- the networks (identical to E5-CS1)", "",
          "`C.train_best(C.load_case(case), arm, seeds=(0,1,2))`: same seeds, same "
          "data, so the barrier and controller certified here are bit-identical to "
          "the ones in `results/e5_cs1_pendulum.md`.", "",
          C.md_table([dict(r, verdict="PASS" if r["gate_pass"] else "**FAIL**")
                      for r in nets], [
              ("case", "case", ""), ("arm", "arm", ""),
              ("seed", "seed", "d"), ("params", "params", "d"),
              ("test", "test", ".5f"), ("raw test RMSE", "raw_test", ".5f"),
              ("gate <=", "gate", ".3f"), ("result", "verdict", ""),
              ("train s", "secs", ".0f")]), ""]

    # ---- band cover
    L += ["## Step 3 -- the band cover and the certified `sup L`", "",
          f"`X = [-pi/4, pi/4]^2` is cut into a {meta['grid']}x{meta['grid']} grid "
          f"({meta['grid'] ** 2} boxes). A box is in the **band** iff its "
          "*certified* `B_net` range straddles 0; by Proposition 2.4 the band is a "
          "cover of `{B_net = 0}` intersected with `X`, so certifying "
          "`sup L <= 0` on every band box "
          "discharges the condition. A band box whose certified `sup L` is positive "
          f"is split 2x2 and retried, to depth {meta['max_depth']}; a sub-box whose "
          "certified `B_net` range no longer straddles 0 is discharged as "
          "`OFF_BAND` (it cannot meet the level set at all).", "",
          C.md_table(agg, [
              ("config", "arm", ""), ("mode", "mode", ""),
              ("grid boxes", "n_grid", "d"), ("band boxes", "n_band", "d"),
              ("proved at depth 0", "n_proved_d0", "d"),
              ("split", "n_split_d0", "d"),
              ("nodes (all depths)", "n_nodes", "d"),
              ("leaves PROVED", "n_proved", "d"),
              ("leaves OFF_BAND", "n_off_band", "d"),
              ("leaves FAILED", "n_failed", "d"),
              ("band boxes discharged", "n_roots_discharged", "d"),
              ("fraction", "roots_frac", ".3f"),
              ("worst certified sup L", "worst_sup_L", "+.5f"),
              ("max sampled L", "samp_L_max", "+.5f"),
              ("sup L_f B* on the band", "tgt_sup_L", "+.5f")]), "",
          "`sup L_f B*` is the design barrier's own Lie derivative on the same "
          "boxes: `u*` feedback-linearises the pendulum to `A = [[0,1],[-4,-4]]` "
          "and `A'P + PA = -I`, so `L_f B*(x) = -|x|^2` exactly -- the number a "
          "*perfect* fit would have to beat.", ""]

    # ---- refinement detail
    L += ["### Refinement", "",
          C.md_table(agg, [
              ("config", "arm", ""), ("depth-0 nodes", "n_band", "d"),
              ("depth-1 nodes", "n_depth1", "d"),
              ("depth-2 nodes", "n_depth2", "d"),
              ("terminal leaves", "n_terminal", "d"),
              ("leaf pass fraction", "leaf_frac", ".3f"),
              ("worst sup L, depth 0", "worst_sup_L_d0", "+.5f"),
              ("worst sup L, leaves", "worst_sup_L", "+.5f"),
              ("failed with sampled L > 0", "n_attainable", "d"),
              ("failed with a zero-level witness L > 0", "n_lvl_violation", "d"),
              ("largest L on an exhibited zero-level point", "lvl_L_max", "+.5f"),
              ("grid s", "grid_secs", ".1f"), ("band s", "band_secs", ".1f"),
              ("mean B width ratio", "mean_width_ratio", ".3f"),
              ("mean stars/box", "mean_stars", ".1f")]), ""]

    # ---- failing leaves
    fails = [r for r in lv if r.get("status") == "FAILED"]
    L += ["### The boxes that fail, with an attainability verdict on each", ""]
    if not fails:
        L += ["No box fails: `sup L <= 0` is certified on every element of the "
              "band cover, for both arms.", ""]
    else:
        show = sorted(fails, key=lambda r: -r["L_hi"])[:16]
        for r in show:
            r["cfg"] = f"{r['arm']}/{r['mode']}"
            r["bx"] = _bx(r)
            r["attain"] = ("violation on {B=0}" if r.get("lvl_violation")
                           else "L>0 in box only" if r["samp_L_max"] > 0.0
                           else "relaxation slack")
        L += [f"The {min(len(fails), 16)} worst of {len(fails)} failing leaves "
              f"(largest certified `sup L` first):", "",
              C.md_table(show, [
                  ("config", "cfg", ""), ("root box", "root", "d"),
                  ("depth", "depth", "d"), ("raw box", "bx", ""),
                  ("certified B lo", "b_lo", "+.5f"),
                  ("certified B hi", "b_hi", "+.5f"),
                  ("certified L lo", "L_lo", "+.5f"),
                  ("certified sup L", "L_hi", "+.5f"),
                  ("max sampled L", "samp_L_max", "+.5f"),
                  ("L at a zero-level witness", "lvl_L", "+.5f"),
                  ("sup L_f B*", "tgt_sup_L", "+.5f"),
                  ("verdict", "attain", "")]), ""]
        n_att = sum(r["samp_L_max"] > 0.0 for r in fails)
        n_lvl = sum(bool(r.get("lvl_violation")) for r in fails)
        L += [f"Three columns, three different claims, and the difference "
              f"matters. `max sampled L` is the largest `L` at a sampled point "
              f"**anywhere in the box** ({n_att} of {len(fails)} failing leaves "
              f"have it positive) -- that alone is *not* a violation of the "
              f"barrier condition, which only constrains `{{B_net = 0}}`. "
              f"`L at a zero-level witness` is `L` at a point the script "
              f"**exhibits on the level set itself**, found by bisecting between "
              f"two sampled points of opposite `B` sign inside the same (convex) "
              f"box; where that number is positive ({n_lvl} of {len(fails)} "
              f"leaves) the trained barrier really does violate `L_f B <= 0` at a "
              f"concrete, re-executable state. The rest is relaxation slack.", ""]

    # ---- soundness
    L += ["## Soundness checks (MUST PASS)", "",
          C.md_table([dict(check=k, result="PASS" if v else "FAIL")
                      for k, v in ck.items()],
                     [("check", "check", ""), ("result", "result", "")]), "",
          f"Gate B is run on **every** band node: {meta['n_pts']} interior points "
          f"per box (seeded `default_rng([{meta['pt_seed']}, node])`), each of "
          "which must satisfy (i) the certified `grad B_net` box contains the "
          "central finite-difference gradient of the network, (ii) the certified "
          "`[L_lo, L_hi]` contains the sampled `L`, (iii) the certified `u_net` "
          "range contains the sampled controller output, (iv) the certified "
          "`B_net` range contains the sampled barrier value. Gate C is run on "
          f"every grid box: `C.certified_vs_attainable` with {meta['samp_n']} "
          f"samples plus corners (seed {meta['samp_seed']}).", ""]

    # ---- reading
    L += ["## Reading the tables", ""] + reading(rows, meta) + [""]

    L += [f"![F9]({FIG}.png) -- figure `results/figures/{FIG}.pdf` / `.png`: "
          "one row per arm; (a) the band cover over `X` in raw units, boxes "
          "tinted by verdict, with the network's `B_net = 0` contour (solid), the "
          "design `B* = 0` ellipse (dashed) and, as crosses, every state the "
          "script exhibits **on** `B_net = 0` at which `L_f B > 0`; "
          "(b) certified `sup L` per band box, "
          "sorted, with the maximum sampled `L` on the same box overlaid -- the "
          "gap between the two is relaxation slack, the part above zero is what "
          "fails; (c) the worst box in detail: its refinement leaves with "
          "certified `[L_lo, L_hi]` and the sampled range inside.", ""]
    return "\n".join(L)


def reading(rows, meta):
    """Every number below is computed from the measured rows, never typed in."""
    agg = {r["arm"]: r for r in rows if r["kind"] == "agg"}
    lv = [r for r in rows if r["kind"] == "leaf"]
    dv = [r for r in rows if r["kind"] == "deriv"]
    out = []

    worst_dv = max(r["rel_err"] for r in dv)
    out.append(f"1. **The derivative network is the network's derivative.** Over "
               f"all {len(dv)} (net, layer) pairs the largest relative gap between "
               f"the Lemma-10 derivative edges and central finite differences of "
               f"kanverify's forward evaluation is {worst_dv:.2e}, against a gate of "
               f"{meta['deriv_gate']:.0e}; the largest gap against kanverify's own "
               f"`bspline_basis_derivative` is "
               f"{max(r['max_err_vs_basis_deriv'] for r in dv):.2e}. The recurrence "
               f"is therefore doing what Lemma 10 says it does, on the trained "
               f"weights, for both `k=1` (piecewise-constant derivative) and `k=3` "
               f"(degree-2 derivative plus `w silu'`).")

    for arm, a in agg.items():
        frac = 100.0 * a["roots_frac"]
        s = "box proves" if a["n_proved_d0"] == 1 else "boxes prove"
        out.append(
            f"{len(out) + 1}. **{arm}/{a['mode']}: {a['n_band']} of {a['n_grid']} "
            f"boxes carry the level set; {a['n_roots_discharged']} of them "
            f"({frac:.1f}%) are discharged.** {a['n_proved_d0']} band {s} "
            f"`sup L <= 0` at depth 0; {a['n_split_d0']} need refinement, which "
            f"produces {a['n_depth1']} depth-1 and {a['n_depth2']} depth-2 nodes "
            f"and terminates in {a['n_terminal']} leaves "
            f"({a['n_proved']} PROVED, {a['n_off_band']} OFF_BAND -- sub-boxes "
            f"whose tightened `B_net` range no longer reaches 0 -- and "
            f"{a['n_failed']} FAILED). The worst certified `sup L` over the "
            f"terminal leaves -- the certificate the method actually returns -- is "
            f"{a['worst_sup_L']:+.5f} (root box {a['worst_root']}), down from "
            f"{a['worst_sup_L_d0']:+.5f} before refinement, against a maximum "
            f"*sampled* `L` of {a['samp_L_max']:+.5f} and the design barrier's own "
            f"{a['tgt_sup_L']:+.5f} on the same cover.")

    fails = [r for r in lv if r.get("status") == "FAILED"]
    att = [r for r in fails if r["samp_L_max"] > 0.0]
    if fails:
        lvl = [r for r in fails if r.get("lvl_violation")]
        per = ", ".join(
            f"{arm}: {sum(r['arm'] == arm for r in lvl)} exhibited violations and "
            f"{sum(r['arm'] == arm for r in att)} boxes with a positive sampled `L` "
            f"among {sum(r['arm'] == arm for r in fails)} failures"
            for arm in agg)
        out.append(
            f"{len(out) + 1}. **The failures are reported, not tuned away, and the "
            f"two arms fail for different reasons.** {len(fails)} leaves fail across "
            f"both arms ({per}). The strong statement is the exhibited one: on "
            f"{len(lvl)} leaves the script produces a concrete state **on** "
            f"`{{B_net = 0}}` at which `L_f B > 0`, so the trained barrier does not "
            f"satisfy the derivative condition -- unsurprising, since the fit is a "
            f"least-squares regression onto `B*` and nothing in the training loss "
            f"ever saw the Lie condition. The remaining failures are relaxation "
            f"slack and would fall to a tighter enclosure (deeper refinement, or a "
            f"gradient enclosure that does not decouple `[z_q]` from `x`).")
        for arm, a in agg.items():
            fa = [r for r in fails if r["arm"] == arm]
            aa = [r for r in fa if r.get("lvl_violation")]
            if aa:
                w = max(aa, key=lambda r: r["lvl_L"])
                out[-1] += (f" The clearest witness is on {arm}: at "
                            f"`x = ({w['lvl_x'][0]:+.5f}, {w['lvl_x'][1]:+.5f})`, "
                            f"where `B_net = 0` to bisection accuracy, "
                            f"`L_f B = {w['lvl_L']:+.5f}` against the design "
                            f"barrier's `{w['tgt_sup_L']:+.5f}` on that box.")
            elif fa:
                out[-1] += (f" On {arm} **no** violation is exhibited at all: the "
                            f"largest sampled `L` anywhere on its band is "
                            f"{a['samp_L_max']:+.5f} < 0, so all {len(fa)} failures "
                            f"are enclosure slack, not property violations.")
    else:
        out.append(f"{len(out) + 1}. **The condition holds where it is checked.** "
                   f"No leaf fails, so `sup L <= 0` is certified on a cover of the "
                   f"zero level set for both arms -- which is the discharge "
                   f"Proposition 2 promises, on the trained spline networks.")

    ratio = {arm: a["mean_width_ratio"] for arm, a in agg.items()}
    H = len(next(r["phi_lo"] for r in lv if "phi_lo" in r))
    out.append(
        f"{len(out) + 1}. **Where the conservatism lives.** The certified `B_net` "
        f"enclosure is nearly tight (mean certified/sampled width ratio "
        + ", ".join(f"{v:.3f} ({k})" for k, v in ratio.items()) +
        f"), so the band cover itself is barely inflated. The `L` enclosure is "
        f"much looser, and structurally so: the interval product "
        f"`sum_q [phi'_q][psi'_{{q,p}}]` decouples `z_q` from `x`, so cancellation "
        f"between the {H} hidden terms is thrown away. Sub-splitting is what buys "
        f"it back, which is exactly what the refinement column measures: the worst "
        f"certified `sup L` falls from "
        + ", ".join(f"{a['worst_sup_L_d0']:+.5f} to {a['worst_sup_L']:+.5f} ({k})"
                    for k, a in agg.items()) + " under two rounds of splitting.")

    if len(agg) == 2 and "pwl" in agg and "cubic" in agg:
        p, c = agg["pwl"], agg["cubic"]
        out.append(
            f"{len(out) + 1}. **Exactness in the value does not buy tightness in "
            f"the derivative -- and here it actively hurts.** On the *value* the "
            f"exact arm is the tight one (mean `B` width ratio "
            f"{p['mean_width_ratio']:.3f} against {c['mean_width_ratio']:.3f}); on "
            f"the *derivative* it is far the looser (worst certified `sup L` "
            f"{p['worst_sup_L']:+.5f} against {c['worst_sup_L']:+.5f}, "
            f"{p['n_roots_discharged']}/{p['n_band']} band boxes discharged against "
            f"{c['n_roots_discharged']}/{c['n_band']}). The mechanism is structural: "
            f"a degree-1 barrier's gradient is piecewise **constant**, so it jumps "
            f"at every knot, and a box that meets two cells inherits the whole jump "
            f"as enclosure width -- while a degree-3 barrier's gradient is `C^1` and "
            f"varies smoothly across the box. The same architecture choice that "
            f"makes reachability exact makes the derivative condition harder, and "
            f"it is also the arm whose barrier genuinely violates the condition "
            f"({p['n_lvl_violation']} exhibited zero-level violations against "
            f"{c['n_lvl_violation']}). That is a real trade-off "
            f"and it belongs in the paper next to the exactness result, not "
            f"instead of it.")

    out.append(
        f"{len(out) + 1}. **What a reader may conclude.** Proposition 2's pipeline "
        f"runs end-to-end on trained spline networks and every step is checked "
        f"against something attainable: the derivative edges against finite "
        f"differences, the gradient box against sampled gradients, the `L` "
        f"enclosure against sampled `L`, the `B` enclosure against sampled `B`. "
        f"The verdicts it produces are therefore trustworthy in both directions -- "
        f"including where they say the trained barrier does not satisfy the "
        f"condition.")
    return out


# ------------------------------------------------------------------ figure

def render_fig(payload):
    plt = C.setup_mpl()
    import matplotlib.patches as mpatches
    rows = payload["rows"]
    agg = {r["arm"]: r for r in rows if r["kind"] == "agg"}
    arms = [a for a, _ in CONFIGS if a in agg]

    # Okabe-Ito, assigned by verdict and never cycled.
    COL = {"PROVED": C.OKABE[3], "PROVED_R": C.OKABE[6],
           "OFF_BAND": C.OKABE[7], "FAILED": C.OKABE[2]}
    GREY = "#d9d9d9"

    fig, axes = plt.subplots(len(arms), 3, figsize=(12.4, 3.6 * len(arms)),
                             squeeze=False)
    for ri, arm in enumerate(arms):
        a = agg[arm]
        gb = [r for r in rows if r["kind"] == "grid_box" and r["arm"] == arm]
        lv = [r for r in rows if r["kind"] == "leaf" and r["arm"] == arm]
        gr = next(r for r in rows if r["kind"] == "grid" and r["arm"] == arm)
        x = np.array([float(v) for v in gr["x"].split()])
        Z = np.array([[float(v) for v in row.split()] for row in gr["z"]])

        # ---------------------------------------------------------- (a) cover
        ax = axes[ri][0]
        for r in gb:
            if not r["band"]:
                ax.add_patch(mpatches.Rectangle(
                    (r["x_lo"][0], r["x_lo"][1]),
                    r["x_hi"][0] - r["x_lo"][0], r["x_hi"][1] - r["x_lo"][1],
                    facecolor=GREY, edgecolor="white", lw=0.3, alpha=0.35))
        # failures last, so a small failing sub-box is never hidden under a
        # larger discharged neighbour
        order = {"OFF_BAND": 0, "PROVED": 1, "FAILED": 2}
        for r in sorted((r for r in lv if r["status"] != "SPLIT"),
                        key=lambda r: (order[r["status"]], r["depth"])):
            st = r["status"]
            if st == "PROVED" and r["depth"] > 0:
                st = "PROVED_R"
            ax.add_patch(mpatches.Rectangle(
                (r["x_lo"][0], r["x_lo"][1]),
                r["x_hi"][0] - r["x_lo"][0], r["x_hi"][1] - r["x_lo"][1],
                facecolor=COL[st], edgecolor="white", lw=0.4,
                alpha=0.95 if st == "FAILED" else 0.85,
                hatch="///" if st == "FAILED" else None,
                zorder=3 + order[r["status"]]))
        ax.contour(x, x, Z.T, levels=[0.0], colors=[C.OKABE[0]],
                   linewidths=1.4, zorder=7)
        th = np.linspace(0, 2 * np.pi, 400)
        P = C.CS1_P
        w_, V_ = np.linalg.eigh(P)
        E = (V_ @ np.diag(np.sqrt(C.CS1_C / w_)) @ np.stack([np.cos(th),
                                                             np.sin(th)]))
        ax.plot(E[0], E[1], ls="--", lw=1.4, color=C.OKABE[4], zorder=8)
        wit = np.array([r["lvl_x"] for r in lv
                        if r["status"] == "FAILED" and r.get("lvl_violation")])
        if wit.size:
            ax.plot(wit[:, 0], wit[:, 1], ls="none", marker="x", ms=5, mew=1.4,
                    color=C.OKABE[0], zorder=9)
        ax.text(0.02, 0.02,
                "solid: $B_{net}=0$   dashed: $B^*=0$"
                + (f"   x: exhibited $\\mathcal{{L}}_fB>0$ on $B_{{net}}=0$ "
                   f"({len(wit)})" if wit.size else ""),
                transform=ax.transAxes, fontsize=7, color=C.OKABE[0])
        ax.set_xlim(-XL, XL)
        ax.set_ylim(-XL, XL)
        ax.set_xlabel("$x_1$ (rad)")
        ax.set_ylabel("$x_2$ (rad/s)")
        ax.set_title(f"(a{ri + 1}) {arm}/{a['mode']}: band cover, "
                     f"{a['n_band']} boxes", fontsize=9)
        ax.grid(False)

        # ------------------------------------------------ (b) sup L per box
        ax = axes[ri][1]
        term = [r for r in lv if r["status"] in ("PROVED", "FAILED")]
        term = sorted(term, key=lambda r: r["L_hi"])
        yv = np.array([r["L_hi"] for r in term], dtype=float)
        ys = np.array([r["samp_L_max"] for r in term], dtype=float)
        xi = np.arange(len(term))
        if len(term):
            ax.bar(xi, yv, width=0.86,
                   color=[COL["FAILED"] if v > 0 else COL["PROVED"] for v in yv],
                   edgecolor="white", lw=0.2)
            ax.plot(xi, ys, ls="none", marker="o", ms=2.6, color=C.OKABE[0],
                    alpha=0.75)
        ax.axhline(0.0, color=C.OKABE[0], lw=0.9)
        ax.set_xlabel("band leaf (sorted by certified bound)")
        ax.set_ylabel("$\\mathcal{L}_f B$  (raw units)")
        ax.set_title(f"(b{ri + 1}) certified $\\sup$ (bars) vs max sampled "
                     f"(dots), {len(term)} leaves", fontsize=9)

        # -------------------------------------------- (c) worst box detail
        ax = axes[ri][2]
        root = a["worst_root"]
        fam = sorted([r for r in lv if r["root"] == root and "L_hi" in r],
                     key=lambda r: (r["depth"], r["node"]))[:32]
        xi = np.arange(len(fam))
        for i, r in enumerate(fam):
            c = {"SPLIT": "#9e9e9e", "PROVED": COL["PROVED"],
                 "FAILED": COL["FAILED"]}[r["status"]]
            ax.vlines(i, r["L_lo"], r["L_hi"], color=c, lw=7, alpha=0.5)
            ax.vlines(i, r["samp_L_min"], r["samp_L_max"], color=c, lw=2.6)
        ax.axhline(0.0, color=C.OKABE[0], lw=0.9)
        ax.set_xticks(xi)
        ax.set_xticklabels([f"d{r['depth']} {r['status'][0]}" for r in fam],
                           fontsize=7, rotation=90)
        ax.set_xlabel(f"refinement tree of box {root}"
                      f"   (S split, P proved, F failed)", fontsize=8)
        ax.set_ylabel("$\\mathcal{L}_f B$  (raw units)")
        ax.set_title(f"(c{ri + 1}) worst box: certified (wide) vs "
                     f"sampled (narrow)", fontsize=9)

    handles = [mpatches.Patch(facecolor=GREY, label="not in band"),
               mpatches.Patch(facecolor=COL["PROVED"], label="proved (depth 0)"),
               mpatches.Patch(facecolor=COL["PROVED_R"], label="proved after split"),
               mpatches.Patch(facecolor=COL["OFF_BAND"], label="off band after split"),
               mpatches.Patch(facecolor=COL["FAILED"], hatch="///", label="failed")]
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 1.0))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8)
    return C.save_fig(fig, FIG)


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown and figures from the cached JSON")
    args = ap.parse_args()
    if args.render_only:
        # Measures nothing: the aggregate rows and the soundness verdicts are
        # pure functions of the measured rows, so they are re-derived (never
        # re-measured) and the cache is rewritten so that the JSON's derived
        # rows can never drift away from the code that derives them.
        old = C.read_rows(ID)
        rows = [r for r in old["rows"] if r["kind"] != "agg"]
        rows += aggregates(rows)
        meta = dict(old["meta"], checks=run_checks(rows))
        meta.pop("written", None)
        meta.pop("numpy", None)
        payload = C.write_rows(ID, rows, meta)
    else:
        payload = measure()
    C.write_md(ID, render_md(payload))
    paths = render_fig(payload)
    print(f"[write] results/{ID}.md, " + ", ".join(str(p) for p in paths))
    bad = [k for k, v in payload["meta"]["checks"].items() if not v]
    if bad:
        print("[FAIL] " + ", ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
