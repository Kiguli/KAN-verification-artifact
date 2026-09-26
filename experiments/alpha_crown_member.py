"""Native alpha-CROWN for KANs -- E19's bound member (new file; nothing else
in the repository is modified).

What this is
------------
``crown_member`` (E13) relaxes every edge ``phi`` by kanverify's *parallel*
relaxation: one slope (the chord) and two offsets, never tuned.  This module
keeps its backward-substitution skeleton and changes exactly what textbook
alpha-CROWN changes for ReLU networks:

1. **separate lower and upper lines per edge, each with its own slope**::

       a_lo x + o_lo(a_lo)  <=  phi(x)  <=  a_hi x + o_hi(a_hi),
       o_lo(a) = min_{x in [l, u]} (phi(x) - a x),
       o_hi(a) = max_{x in [l, u]} (phi(x) - a x);

   every real slope gives a valid pair, so the slopes are free parameters;
2. **sign-dependent backward substitution**: a backward coefficient
   ``Lam_q >= 0`` picks the lower line of edge ``(q, p)``, ``Lam_q < 0`` the
   upper one (standard CROWN);
3. **slope optimisation per objective** by gradient ascent (Adam, the
   alpha-CROWN optimiser, lr decay 0.98) on the objective's own bound, with
   *sampled* offsets inside the loop (autograd through ``min``/``max`` over a
   grid = the envelope theorem ``d o / d a = -x*``); slopes are initialised at
   the chord, so iteration 0 is the E13 CROWN-style member;
4. **the reported bound is certified**: after optimisation every offset is
   recomputed at the final slopes by :func:`kanverify.relax.certified_range`
   (uniform samples + Lipschitz margin, Lipschitz constant of
   ``phi(x) - a x`` taken as ``lip(phi) + |a|``; ``lip(phi)`` is kanverify's
   per-cell :func:`~kanverify.relax.poly_lipschitz` plus ``|w_base| SILU_LIP``),
   with kanverify's two exact short-circuits (a zero tail, and an affine cell of a
   no-base degree-1 edge); the chord-initialised bound is certified the same
   way and the larger of the two certified values is kept per objective.

The output layer is always relaxed through **combined edges**: an objective
``c . z_L + a . x + d`` equals ``sum_p g_p(z_{L-1,p}) + a . x + d`` with
``g_p = sum_q c_q phi_{q,p}`` a univariate piecewise polynomial (+ silu), so it
is relaxed directly.  For the robustness margin ``c = e_label - e_j`` this is
exactly E13's final-layer elision (difference edges, ``crown-elide``); for an
output-range query ``c = +-e_q`` it is the edge itself.  The input term
``a . x`` (CS3's Euler step) is added before concretisation, i.e. the step is
bounded relationally.

Intermediate bounds.  The networks of the paper have depth 1 or 2.  At depth 2
the only intermediate box is the hidden layer, bounded by the per-edge
certified ranges ``sum_p [e_lo, e_hi]`` (IBP), which D22 of ``crown_member``
shows is never worse than a backward pass for a separable first layer -- so
optimising intermediate slopes cannot tighten it and is not done (this is
*not* "full" alpha-CROWN with optimised intermediate bounds, it does not need
to be at depth 2).  Depth > 2 is refused.

Split constraints (used by ``beta_crown_member``).  ``hsplit=(slo, shi)``
restricts the hidden node ranges; the top layer is then relaxed on
``IBP ∩ split``, and each finite split bound ``z_h <= t`` / ``z_h >= t``
enters the backward pass with a Lagrangian multiplier ``beta >= 0``
(beta-CROWN), optimised jointly with the slopes and projected onto
``beta >= 0`` after every step.  Any ``beta >= 0`` is sound on the subdomain.

Float64 throughout (numpy and ``torch.float64``).
"""

import time

import numpy as np
import torch

from kanverify.relax import SILU_LIP, certified_range, poly_lipschitz, silu
from kanverify.spline import eval_piecewise_poly

import crown_member as CM

torch.set_default_dtype(torch.float64)

N_GRID = 48            # uniform points of the inner-loop grid (+ clipped knots)
LR = 0.1               # Adam learning rate on the scaled slope parameters
LR_DECAY = 0.98        # alpha-CROWN's default per-step decay
ITERS = 60             # optimisation steps per query (root)

__all__ = ["layer_parts", "eval_edges", "coord_ranges", "coord_offsets",
           "KANAlpha", "alpha_objectives", "alpha_margin", "margin_objectives"]


# ================================================================ edge maths

def layer_parts(layer):
    """``(knots, poly (Q, P, C, D), w_base (Q, P) or None)`` of a layer."""
    kn, poly = CM._pieces(layer)
    return kn, poly, (layer.w_base if layer.use_base else None)


def eval_edges(pc, wb, knots, X):
    """Evaluate a batch of edges on per-coordinate grids.

    ``pc`` is ``(..., P, C, D)`` (power basis per cell, as ``layer.pieces``),
    ``wb`` is ``(..., P)`` or ``None`` and ``X`` is ``(P, N)``; returns
    ``(..., P, N)``.  Same convention as
    :func:`kanverify.spline.eval_piecewise_poly` (zero outside the knot range).
    Used for the inner-loop grid only -- never on a certified path.
    """
    X = np.asarray(X, float)
    P, N = X.shape
    C = len(knots) - 1
    g = np.clip(np.searchsorted(knots, X, side="right") - 1, 0, C - 1)
    inside = (X >= knots[0]) & (X <= knots[-1])
    s = X - knots[g]
    D = pc.shape[-1]
    pw = s[..., None] ** np.arange(D)
    coef = pc[..., np.arange(P)[:, None], g, :]
    out = np.einsum("...pnd,pnd->...pn", coef, pw)
    out = np.where(inside, out, 0.0)
    if wb is not None:
        out = out + wb[..., None] * silu(X)
    return out


def _phi_fn(pc_p, wb_p, knots):
    def phi(x):
        x = np.asarray(x, dtype=float)
        out = eval_piecewise_poly(pc_p, knots, x)   # zero tails, never extrapolated
        if wb_p is not None:
            out = out + wb_p[:, None] * silu(x)[None, :]
        return out
    return phi


def _lip_coord(pc_p, wb_p, knots, lo, hi):
    """kanverify's per-edge Lipschitz bound over ``[lo, hi]`` (as E13)."""
    lip = np.zeros(pc_p.shape[0])
    for rlo, rhi, cell in CM._regions(knots, lo, hi):
        if cell is None:
            continue
        lip = np.maximum(lip, poly_lipschitz(pc_p[:, cell, :], rlo, rhi,
                                             float(knots[cell])))
    if wb_p is not None:
        lip = lip + np.abs(wb_p) * SILU_LIP
    return lip


def _short(pc_p, wb_p, knots, lo, hi):
    """kanverify's exact short-circuits: ``(slope, intercept)`` when every edge
    of the batch is affine on ``[lo, hi]`` (zero tail, or a single affine
    cell of a no-base edge), else ``None``."""
    if wb_p is not None:
        return None
    regs = CM._regions(knots, lo, hi)
    if len(regs) != 1:
        return None
    _, _, cell = regs[0]
    E = pc_p.shape[0]
    if cell is None:
        return np.zeros(E), np.zeros(E)
    pcc = pc_p[:, cell, :]
    if pcc.shape[1] <= 2 or not pcc[:, 2:].any():
        slope = pcc[:, 1] if pcc.shape[1] > 1 else np.zeros(E)
        return slope, pcc[:, 0] - slope * float(knots[cell])
    return None


def coord_ranges(pc_p, wb_p, knots, lo, hi):
    """Certified ``(min, max)`` of each edge of a batch over ``[lo, hi]``."""
    sc = _short(pc_p, wb_p, knots, lo, hi)
    if sc is not None:
        s, c = sc
        v1, v2 = s * lo + c, s * hi + c
        return np.minimum(v1, v2), np.maximum(v1, v2)
    return certified_range(_phi_fn(pc_p, wb_p, knots),
                           _lip_coord(pc_p, wb_p, knots, lo, hi), lo, hi)


def coord_offsets(pc_p, wb_p, knots, lo, hi, S_lo, S_hi=None):
    """Certified offsets of a batch of ``E`` edges sharing one input interval.

    ``S_lo`` / ``S_hi`` are ``(M, E)`` slopes.  Returns ``(O_lo, O_hi)`` with
    ``O_lo <= min_x (phi_e(x) - S_lo x)`` and ``O_hi >= max_x (phi_e(x) - S_hi
    x)`` over ``[lo, hi]`` (``O_hi`` is ``None`` when ``S_hi`` is).  The
    certificate is :func:`kanverify.relax.certified_range` on ``phi - a x`` with
    Lipschitz constant ``lip(phi) + |a|``; kanverify's affine short-circuits are
    exact.
    """
    S_lo = np.atleast_2d(np.asarray(S_lo, float))
    sc = _short(pc_p, wb_p, knots, lo, hi)
    if sc is not None:
        s, c = sc

        def ex(S, fn):
            dd = s[None, :] - S
            return fn(dd * lo, dd * hi) + c[None, :]
        return ex(S_lo, np.minimum), (None if S_hi is None
                                      else ex(np.atleast_2d(S_hi), np.maximum))
    lip = _lip_coord(pc_p, wb_p, knots, lo, hi)
    phi = _phi_fn(pc_p, wb_p, knots)
    M = S_lo.shape[0]
    S = S_lo if S_hi is None else np.concatenate(
        [S_lo, np.atleast_2d(np.asarray(S_hi, float))], 0)

    def f(x):
        v = phi(x)
        return (v[None, :, :] - S[:, :, None] * x[None, None, :]).reshape(
            -1, len(x))
    lipr = (lip[None, :] + np.abs(S)).reshape(-1)
    flo, fhi = certified_range(f, lipr, lo, hi)
    flo = np.asarray(flo).reshape(S.shape)
    fhi = np.asarray(fhi).reshape(S.shape)
    return flo[:M], (None if S_hi is None else fhi[M:])


def _grid(lo, hi, knots, n=N_GRID):
    """Inner-loop grid: ``n`` uniform points (index 0 = lo, n-1 = hi) plus
    every knot clipped into the interval (a clipped knot lands on an endpoint,
    a harmless duplicate).  For a piecewise-affine edge the sampled offset is
    then exact (the extremum of pwl - linear sits at a knot or an end)."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    t = np.linspace(0.0, 1.0, n)
    X = lo[:, None] + (hi - lo)[:, None] * t[None, :]
    X[:, 0], X[:, n - 1] = lo, hi
    Kc = np.clip(np.asarray(knots, float)[None, :], lo[:, None], hi[:, None])
    return np.concatenate([X, Kc], axis=1)


def _chord_scale(Phi, lo, hi, n=N_GRID):
    w = np.asarray(hi, float) - np.asarray(lo, float)
    ok = w > 0
    wsafe = np.where(ok, w, 1.0)
    chord = np.where(ok, (Phi[..., n - 1] - Phi[..., 0]) / wsafe, 0.0)
    rng = Phi.max(-1) - Phi.min(-1)
    scale = np.where(ok, rng / wsafe, 0.0) + 1e-6
    return chord, scale


# ============================================================ the member

class KANAlpha:
    """Alpha(-beta)-CROWN bounds of ``K`` linear objectives on a box.

    Objective ``k`` is ``C[k] . f(x) + A[k] . x + d[k]`` over
    ``x in [lo, hi]`` (and, if ``hsplit`` is given, the hidden-node split
    constraints ``slo <= z <= shi``).  :meth:`run` returns certified lower
    bounds.
    """

    def __init__(self, net, lo, hi, C, A=None, d=None, hsplit=None):
        self.net = net
        self.L = len(net.layers)
        if self.L not in (1, 2):
            raise ValueError("alpha_crown_member supports depth 1 and 2")
        self.lo = np.asarray(lo, float).reshape(-1)
        self.hi = np.asarray(hi, float).reshape(-1)
        n_in = self.lo.size
        C = np.atleast_2d(np.asarray(C, float))
        self.K = C.shape[0]
        self.C = C
        self.A = np.zeros((self.K, n_in)) if A is None else np.atleast_2d(
            np.asarray(A, float))
        self.d = np.zeros(self.K) if d is None else np.asarray(d, float).reshape(-1)
        self.infeasible = False
        self.splits = None
        if self.L == 2:
            kn0, pc0, wb0 = layer_parts(net.layers[0])
            self.kn0, self.pc0, self.wb0 = kn0, pc0, wb0
            H, P = pc0.shape[0], pc0.shape[1]
            elo, ehi = np.zeros((H, P)), np.zeros((H, P))
            for p in range(P):
                elo[:, p], ehi[:, p] = coord_ranges(
                    pc0[:, p], None if wb0 is None else wb0[:, p], kn0,
                    float(self.lo[p]), float(self.hi[p]))
            tlo, thi = elo.sum(1), ehi.sum(1)
            self.ibp_lo, self.ibp_hi = tlo.copy(), thi.copy()
            if hsplit is not None:
                slo, shi = (np.asarray(v, float) for v in hsplit)
                tlo, thi = np.maximum(tlo, slo), np.minimum(thi, shi)
                if np.any(tlo > thi):
                    self.infeasible = True
                up = np.isfinite(shi) & (shi < np.inf)
                dn = np.isfinite(slo) & (slo > -np.inf)
                self.splits = (dn, up, np.where(dn, tlo, 0.0),
                               np.where(up, thi, 0.0))
            self.X0 = _grid(self.lo, self.hi, kn0)
            self.Phi0 = eval_edges(pc0, wb0, kn0, self.X0)        # (H, P, N)
            self.ch0, self.sc0 = _chord_scale(self.Phi0, self.lo[None, :],
                                              self.hi[None, :])
        else:
            tlo, thi = self.lo.copy(), self.hi.copy()
        self.tlo, self.thi = tlo, thi
        knT, pcL, wbL = layer_parts(net.layers[-1])
        self.knT = knT
        self.pcT = np.einsum("kq,qpcd->kpcd", C, pcL)
        self.wbT = None if wbL is None else C @ wbL
        if self.infeasible:
            return
        self.XT = _grid(tlo, thi, knT)
        self.PhiT = eval_edges(self.pcT, self.wbT, knT, self.XT)   # (K, P1, N)
        self.chT, self.scT = _chord_scale(self.PhiT, tlo[None, :], thi[None, :])

    # ------------------------------------------------------ sampled (torch)
    def _torch_consts(self):
        T = torch.as_tensor
        c = dict(XT=T(self.XT), PhiT=T(self.PhiT), chT=T(self.chT),
                 scT=T(self.scT), A=T(self.A), d=T(self.d), lo=T(self.lo),
                 hi=T(self.hi))
        if self.L == 2:
            c.update(X0=T(self.X0), Phi0=T(self.Phi0), ch0=T(self.ch0),
                     sc0=T(self.sc0))
        if self.splits is not None:
            dn, up, tl, tu = self.splits
            c.update(dn=T(dn.astype(float)), up=T(up.astype(float)),
                     tl=T(tl), tu=T(tu))
        return c

    def _lb_torch(self, c, th):
        aT = c["chT"] + c["scT"] * th["T"]
        OT = (c["PhiT"] - aT[..., None] * c["XT"][None]).amin(-1)
        Lam = aT
        const = OT.sum(-1)
        if self.splits is not None:
            bu = th["bu"] * c["up"]
            bd = th["bd"] * c["dn"]
            Lam = Lam + bu - bd
            const = const - (bu * c["tu"]).sum(-1) + (bd * c["tl"]).sum(-1)
        if self.L == 2:
            alo = c["ch0"] + c["sc0"] * th["lo"]
            ahi = c["ch0"] + c["sc0"] * th["hi"]
            X0 = c["X0"][None, None]
            Olo = (c["Phi0"][None] - alo[..., None] * X0).amin(-1)
            Ohi = (c["Phi0"][None] - ahi[..., None] * X0).amax(-1)
            pos = (Lam >= 0)[..., None]
            Asel = torch.where(pos, alo, ahi)
            Osel = torch.where(pos, Olo, Ohi)
            const = const + (Lam[..., None] * Osel).sum((-1, -2))
            Lam = (Lam[..., None] * Asel).sum(1)
        Lam = Lam + c["A"]
        return const + torch.minimum(Lam * c["lo"], Lam * c["hi"]).sum(-1) + c["d"]

    def optimize(self, iters=ITERS, lr=LR, beta0=None, active=None):
        """Adam on the scaled slopes (and betas); returns the per-objective
        best parameters (numpy) by the *sampled* bound.  Nothing returned here
        is a bound."""
        K = self.K
        P1 = self.tlo.size
        th = dict(T=torch.zeros(K, P1, requires_grad=True))
        if self.L == 2:
            H, P = self.pc0.shape[:2]
            th["lo"] = torch.zeros(K, H, P, requires_grad=True)
            th["hi"] = torch.zeros(K, H, P, requires_grad=True)
        if self.splits is not None:
            b0u = np.zeros((K, P1)) if beta0 is None else beta0[0]
            b0d = np.zeros((K, P1)) if beta0 is None else beta0[1]
            th["bu"] = torch.tensor(b0u, requires_grad=True)
            th["bd"] = torch.tensor(b0d, requires_grad=True)
        best = {k: v.detach().clone() for k, v in th.items()}
        if iters <= 0:
            return {k: v.numpy() for k, v in best.items()}, None
        c = self._torch_consts()
        opt = torch.optim.Adam(list(th.values()), lr=lr)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, LR_DECAY)
        best_lb = torch.full((K,), -np.inf)
        w = torch.ones(K) if active is None else torch.as_tensor(
            np.asarray(active, float))
        for it in range(iters + 1):
            lb = self._lb_torch(c, th)
            with torch.no_grad():
                imp = lb > best_lb
                if bool(imp.any()):
                    best_lb = torch.where(imp, lb, best_lb)
                    for k, v in th.items():
                        best[k][imp] = v.detach()[imp]
            if it == iters:
                break
            opt.zero_grad()
            (-(lb * w).sum()).backward()
            opt.step()
            sch.step()
            if self.splits is not None:
                with torch.no_grad():
                    th["bu"].clamp_(min=0.0)
                    th["bd"].clamp_(min=0.0)
        return {k: v.numpy() for k, v in best.items()}, best_lb.numpy()

    # ---------------------------------------------------- certified (numpy)
    def certify(self, prm):
        """Certified lower bound of every objective at parameters ``prm``.

        Returns ``(lb (K,), xstar (K, n_in), Lam_top (K, P1))``; ``xstar`` is
        the minimising corner of the final affine form (a *candidate* input,
        never a certificate)."""
        K = self.K
        if self.infeasible:
            return np.full(K, np.inf), np.tile(self.lo, (K, 1)), None
        aT = self.chT + self.scT * prm["T"]
        P1 = self.tlo.size
        OT = np.empty((K, P1))
        for p in range(P1):
            OT[:, p] = coord_offsets(
                self.pcT[:, p], None if self.wbT is None else self.wbT[:, p],
                self.knT, float(self.tlo[p]), float(self.thi[p]),
                aT[None, :, p])[0][0]
        Lam = aT.copy()
        const = OT.sum(1)
        if self.splits is not None:
            dn, up, tl, tu = self.splits
            bu = np.maximum(prm["bu"], 0.0) * up
            bd = np.maximum(prm["bd"], 0.0) * dn
            Lam = Lam + bu - bd
            const = const - (bu * tu).sum(1) + (bd * tl).sum(1)
        lam_top = Lam.copy()
        if self.L == 2:
            alo = self.ch0 + self.sc0 * prm["lo"]
            ahi = self.ch0 + self.sc0 * prm["hi"]
            H, P = self.pc0.shape[:2]
            Olo, Ohi = np.empty((K, H, P)), np.empty((K, H, P))
            for p in range(P):
                Olo[:, :, p], Ohi[:, :, p] = coord_offsets(
                    self.pc0[:, p], None if self.wb0 is None else self.wb0[:, p],
                    self.kn0, float(self.lo[p]), float(self.hi[p]),
                    alo[:, :, p], ahi[:, :, p])
            pos = (Lam >= 0.0)[..., None]
            Asel = np.where(pos, alo, ahi)
            Osel = np.where(pos, Olo, Ohi)
            const = const + np.einsum("kh,khp->k", Lam, Osel)
            Lam = np.einsum("kh,khp->kp", Lam, Asel)
        Lam = Lam + self.A
        xs = np.where(Lam >= 0.0, self.lo[None, :], self.hi[None, :])
        lb = const + (Lam * xs).sum(1) + self.d
        return lb, xs, lam_top

    def zero_params(self):
        K, P1 = self.K, self.tlo.size
        prm = dict(T=np.zeros((K, P1)))
        if self.L == 2:
            H, P = self.pc0.shape[:2]
            prm["lo"] = np.zeros((K, H, P))
            prm["hi"] = np.zeros((K, H, P))
        if self.splits is not None:
            prm["bu"] = np.zeros((K, P1))
            prm["bd"] = np.zeros((K, P1))
        return prm

    def run(self, iters=ITERS, beta0=None, active=None):
        """Chord-initialised certified bound, optimised certified bound, and
        their per-objective maximum (the reported bound)."""
        if self.infeasible:
            inf = np.full(self.K, np.inf)
            return dict(lb=inf, lb_init=inf, lb_opt=inf, lb_sampled=inf,
                        x=np.tile(self.lo, (self.K, 1)), prm=None,
                        lam_top=None, infeasible=True)
        p0 = self.zero_params()
        if beta0 is not None and self.splits is not None:
            p0["bu"], p0["bd"] = beta0
        lb0, x0, lt0 = self.certify(p0)
        if iters > 0:
            prm, lbs = self.optimize(iters=iters, beta0=beta0, active=active)
            lb1, x1, lt1 = self.certify(prm)
        else:
            prm, lbs, lb1, x1, lt1 = p0, None, lb0, x0, lt0
        take = lb1 >= lb0
        lb = np.where(take, lb1, lb0)
        xs = np.where(take[:, None], x1, x0)
        lt = None if lt0 is None else np.where(take[:, None], lt1, lt0)
        prm_best = {k: np.where(take.reshape((-1,) + (1,) * (v.ndim - 1)),
                                prm[k], p0[k]) for k, v in p0.items()}
        return dict(lb=lb, lb_init=lb0, lb_opt=lb1, lb_sampled=lbs, x=xs,
                    prm=prm_best, lam_top=lt, infeasible=False)


# ================================================================ entry points

def margin_objectives(n_out, label):
    js = [j for j in range(n_out) if j != label]
    C = np.zeros((len(js), n_out))
    for k, j in enumerate(js):
        C[k, label], C[k, j] = 1.0, -1.0
    return js, C


def alpha_margin(net, lo, hi, label, iters=ITERS):
    """Certified lower bound on ``min_{j != label} (z_label - z_j)`` over the
    box (final layer elided), plus the minimising corner of the worst
    objective's affine form as a **candidate** input."""
    t0 = time.perf_counter()
    js, C = margin_objectives(net.widths[-1], label)
    pr = KANAlpha(net, lo, hi, C)
    r = pr.run(iters=iters)
    k = int(np.argmin(r["lb"]))
    return dict(bound=float(r["lb"][k]), x=r["x"][k], j=js[k],
                bound_init=float(np.min(r["lb_init"])),
                bound_opt=float(np.min(r["lb_opt"])),
                bound_sampled=(None if r["lb_sampled"] is None
                               else float(np.min(r["lb_sampled"]))),
                per_j={j: float(v) for j, v in zip(js, r["lb"])},
                per_j_init={j: float(v) for j, v in zip(js, r["lb_init"])},
                n_opt_worse=int(np.sum(r["lb_opt"] < r["lb_init"])),
                secs=time.perf_counter() - t0)


def alpha_objectives(net, lo, hi, C, A=None, d=None, iters=ITERS):
    """Certified lower bounds of ``C[k] . f(x) + A[k] . x + d[k]``."""
    pr = KANAlpha(net, lo, hi, C, A, d)
    return pr.run(iters=iters)
