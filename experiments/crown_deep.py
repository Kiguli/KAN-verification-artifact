"""Native CROWN, alpha-CROWN and beta-CROWN (BaB) for KANs of **any depth** --
E23's bound members.  New file: ``crown_member``, ``alpha_crown_member`` and
``beta_crown_member`` are untouched (E13/E15/E19 keep their published code)
and are *imported*, so the edge mathematics cannot diverge from them.

Network ``z^0 = x``, ``z^{l+1}_q = sum_p phi^l_{q,p}(z^l_p)``, ``l = 0..L-1``.

Intermediate bounds (``crown_boxes``)
    Layer by layer: layer ``l``'s edges are relaxed on the certified box
    ``B^l`` of their input (kanverify's parallel relaxation, the grouped
    transcription ``mnist.relax_layer_sparse`` of ``kanverify.reach._relax_edges``
    for a full layer, ``crown_member.relax_coord`` for single coordinates,
    memoised per ``(layer, coordinate, interval)``), and ``B^{l+1}`` is a full
    backward CROWN pass from every node of ``z^{l+1}`` to the input box,
    intersected elementwise with the per-edge IBP box ``sum_p [e_lo, e_hi]``
    and, inside branch and bound, with the subdomain's split interval.  Every
    intersection is of two valid enclosures, hence sound.

Deep alpha-CROWN (``DeepAlpha``)
    Per objective ``k`` (``C[k] . f(x) + A[k] . x + d[k]``) and per edge of
    every *optimised* layer, a lower and an upper line with their own slopes;
    sign-dependent backward substitution (``Lam_q >= 0`` picks the lower line);
    the output layer through *combined* edges ``g_p = sum_q C[k,q]
    phi^{L-1}_{q,p}`` with one lower line each (the margin's final-layer
    elision).  Slopes start at the chord (iteration 0 is the CROWN-style
    member) and are optimised by Adam on the bound computed with *sampled*
    offsets; then **every** offset is recomputed at the final slopes by
    ``kanverify.relax.certified_range`` (``alpha_crown_member.coord_offsets``:
    uniform samples + Lipschitz margin, Lipschitz constant ``lip(phi) + |a|``,
    kanverify's exact affine short-circuits) and the larger of the chord and the
    optimised *certified* bound is kept per objective.  A layer that is not
    optimised (by default: a layer with more than ``OPT_MAX_IN`` inputs, i.e.
    the 784-input first layer, whose eps-box input makes its relaxation gap
    second order) uses its certified parallel relaxation.
    ``inter_alpha=True`` additionally optimises the intermediate bounds:
    ``B^l`` for ``l >= 2`` is refined by a DeepAlpha run on the truncated
    network with objectives ``+-e_q`` before layer ``l`` is relaxed.

Deep beta-CROWN (``bab``)
    Best-first branch and bound on input nodes (exact box split; only when the
    input has at most ``INPUT_SPLIT_MAX`` coordinates) and hidden nodes of any
    layer (split constraint ``z^l_h <= t`` / ``>= t`` at the knot of layer
    ``l`` nearest the midpoint of the node's range).  A split constraint enters
    (i) every relaxation of layer ``l`` (the edges reading ``z^l_h`` are relaxed
    on ``B^l_h`` intersected with the split), (ii) every later intermediate
    bound (recomputed per subdomain), and (iii) the final backward pass with a
    Lagrangian multiplier ``beta >= 0`` (beta-CROWN), optimised jointly with
    the slopes by projected Adam and warm-started from the parent.  Any
    ``beta >= 0`` is sound on the subdomain.  The candidate corner of every
    open objective in every subdomain and a PGD at the root are re-executed on
    the network; only a re-executed violation is a counterexample.

Float64 throughout.
"""

import heapq
import time

import numpy as np
import torch

import alpha_crown_member as AC
import beta_crown_member as BC
import crown_member as CM
import mnist as MN

torch.set_default_dtype(torch.float64)

N_GRID = AC.N_GRID         # inner-loop grid (48 uniform points + clipped knots)
LR = AC.LR
LR_DECAY = AC.LR_DECAY
ITERS = 60
OPT_MAX_IN = 64            # a layer with more inputs keeps its parallel lines
INPUT_SPLIT_MAX = 32
ROOT_ITERS = 60
CHILD_ITERS = 20
CERT_CHUNK = 1024          # max (lines x edges) per certified_range call

__all__ = ["RelaxCache", "crown_boxes", "backward_par", "concretise_lo",
           "crown_margin", "crown_output_box", "DeepAlpha", "alpha_margin",
           "alpha_objectives", "bab", "bab_margin", "bab_objectives"]


# ====================================================================
#                    parallel relaxation, memoised
# ====================================================================

class RelaxCache:
    """kanverify's parallel relaxation of every edge of a layer over a box,
    memoised per ``(layer, coordinate, lo, hi)`` (pure memoisation: the value
    of an entry is a deterministic function of its key)."""

    def __init__(self, layers, max_entries=400_000):
        self.layers = list(layers)
        self.pieces = [CM._pieces(ly) for ly in self.layers]
        self.d = {}
        self.max_entries = max_entries
        self.n_hit = 0
        self.n_miss = 0

    def layer(self, l, lo, hi):
        ly = self.layers[l]
        lo = np.asarray(lo, float).reshape(-1)
        hi = np.asarray(hi, float).reshape(-1)
        keys = [(l, p, float(lo[p]), float(hi[p])) for p in range(ly.n_in)]
        miss = [p for p, k in enumerate(keys) if k not in self.d]
        self.n_hit += ly.n_in - len(miss)
        self.n_miss += len(miss)
        if len(self.d) + len(miss) > self.max_entries:
            self.d.clear()
            miss = list(range(ly.n_in))
        if len(miss) > 16:
            A, ol, oh, el, eh = MN.relax_layer_sparse(ly, lo, hi,
                                                      pieces=self.pieces[l])
            for p in miss:
                self.d[keys[p]] = (A[:, p].copy(), ol[:, p].copy(),
                                   oh[:, p].copy(), el[:, p].copy(),
                                   eh[:, p].copy())
        else:
            for p in miss:
                self.d[keys[p]] = tuple(np.asarray(v, float).copy() for v in
                                        CM.relax_coord(ly, p, lo[p], hi[p]))
        out = [np.empty((ly.n_out, ly.n_in)) for _ in range(5)]
        for p, k in enumerate(keys):
            ent = self.d[k]
            for i in range(5):
                out[i][:, p] = ent[i]
        A, ol, oh, el, eh = out
        return dict(A=A, ol=ol, oh=oh, el=el, eh=eh, lo=lo, hi=hi,
                    olS=ol.sum(1), ohS=oh.sum(1))


# ====================================================================
#                         backward CROWN passes
# ====================================================================

def backward_par(stack, W):
    """Backward substitution of the rows ``W`` (K, n_out of the last stack
    layer) through parallel relaxations.  Returns ``(Lam, c_lo, c_hi)`` with
    ``Lam x + c_lo <= W z <= Lam x + c_hi`` on the box (the two forms share
    ``Lam`` because the two lines of every edge share their slope)."""
    Lam = np.array(W, dtype=float, copy=True)
    K = Lam.shape[0]
    clo = np.zeros(K)
    chi = np.zeros(K)
    for ent in reversed(stack):
        pos = Lam >= 0.0
        clo += np.where(pos, Lam * ent["olS"], Lam * ent["ohS"]).sum(1)
        chi += np.where(pos, Lam * ent["ohS"], Lam * ent["olS"]).sum(1)
        Lam = Lam @ ent["A"]
    return Lam, clo, chi


def concretise_lo(Lam, c, lo, hi):
    xs = np.where(Lam >= 0.0, lo[None, :], hi[None, :])
    return c + (Lam * xs).sum(1), xs


def concretise_hi(Lam, c, lo, hi):
    xs = np.where(Lam >= 0.0, hi[None, :], lo[None, :])
    return c + (Lam * xs).sum(1), xs


def _clip_split(blo, bhi, hs_l):
    if hs_l is None:
        return blo, bhi
    slo, shi = hs_l
    return np.maximum(blo, slo), np.minimum(bhi, shi)


def crown_boxes(cache, lo, hi, hs=None, inter_alpha=False, alpha_iters=ITERS,
                t_deadline=None):
    """Certified input boxes ``B^0..B^{L-1}`` of every layer, and the
    parallel-relaxation stack.

    ``hs[l] = (slo, shi)`` are split intervals of layer ``l``'s inputs
    (``l >= 1``; ``hs[0]`` is ignored -- input splits shrink the box itself).
    Returns ``(stack, boxes, infeasible, info)``; ``boxes[l]`` is already
    intersected with the split interval.
    """
    layers = cache.layers
    L = len(layers)
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    boxes = [(lo, hi)]
    stack = []
    info = dict(n_inter_alpha=0, inter_alpha_gain=[])
    for l in range(L):
        blo, bhi = boxes[l]
        ent = cache.layer(l, blo, bhi)
        stack.append(ent)
        if l == L - 1:
            break
        ibp_lo, ibp_hi = ent["el"].sum(1), ent["eh"].sum(1)
        n = layers[l].n_out
        if l == 0:
            nlo, nhi = ibp_lo, ibp_hi          # D22: IBP is never worse here
        else:
            Lam, clo, chi = backward_par(stack, np.eye(n))
            nlo = concretise_lo(Lam, clo, lo, hi)[0]
            nhi = concretise_hi(Lam, chi, lo, hi)[0]
            nlo, nhi = np.maximum(nlo, ibp_lo), np.minimum(nhi, ibp_hi)
        if hs is not None and l + 1 < len(hs):
            nlo, nhi = _clip_split(nlo, nhi, hs[l + 1])
        if np.any(nlo > nhi):
            return stack, boxes, True, info
        if (inter_alpha and l >= 1
                and (t_deadline is None or time.perf_counter() < t_deadline)):
            Cm = np.vstack([np.eye(n), -np.eye(n)])
            sub = DeepAlpha(layers[:l + 1], lo, hi, Cm, cache=cache,
                            pre=(stack, boxes))
            r = sub.run(iters=alpha_iters)
            alo, ahi = r["lb"][:n], -r["lb"][n:]
            w0 = float(np.sum(nhi - nlo))
            nlo, nhi = np.maximum(nlo, alo), np.minimum(nhi, ahi)
            info["n_inter_alpha"] += 1
            info["inter_alpha_gain"].append(
                (w0 - float(np.sum(nhi - nlo))) / max(w0, 1e-300))
            if np.any(nlo > nhi):
                return stack, boxes, True, info
        boxes.append((nlo, nhi))
    return stack, boxes, False, info


# ====================================================================
#                    CROWN (parallel lines, no optimisation)
# ====================================================================

def _combined_top(layer, C):
    knT, pcL, wbL = AC.layer_parts(layer)
    pcT = np.einsum("kq,qpcd->kpcd", C, pcL)
    wbT = None if wbL is None else C @ wbL
    return knT, pcT, wbT


def _top_parallel(layer, C, lo, hi):
    """Parallel relaxation of the combined top edges ``g_{k,p} = sum_q C[k,q]
    phi_{q,p}`` over the top layer's box: ``(A (K,P), ol, oh, el, eh)``.
    kanverify's rule (``crown_member._relax_batch``) on the combined
    polynomial, Lipschitz bound from the combined coefficients."""
    knT, pcT, wbT = _combined_top(layer, C)
    K, P = pcT.shape[:2]
    out = [np.empty((K, P)) for _ in range(5)]
    for p in range(P):
        r = CM._relax_batch(pcT[:, p], None if wbT is None else wbT[:, p],
                            knT, float(lo[p]), float(hi[p]))
        for i in range(5):
            out[i][:, p] = r[i]
    return out


def crown_objectives(cache, lo, hi, C, A=None, d=None, hs=None, pre=None):
    """CROWN-style certified lower bounds of ``C . f + A . x + d`` (final layer
    through combined edges).  Returns ``(lb, xs, info)``."""
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    C = np.atleast_2d(np.asarray(C, float))
    K = C.shape[0]
    A = np.zeros((K, lo.size)) if A is None else np.atleast_2d(A)
    d = np.zeros(K) if d is None else np.asarray(d, float).reshape(-1)
    if pre is None:
        stack, boxes, infeas, _ = crown_boxes(cache, lo, hi, hs)
    else:
        stack, boxes = pre
        infeas = False
    if infeas:
        return np.full(K, np.inf), np.tile(lo, (K, 1)), dict(infeasible=True)
    L = len(cache.layers)
    tlo, thi = boxes[L - 1]
    At, olt, oht, _, _ = _top_parallel(cache.layers[L - 1], C, tlo, thi)
    Lam = At
    c = olt.sum(1)
    if L > 1:
        Lam, clo, _ = backward_par(stack[:L - 1], Lam)
        c = c + clo
    Lam = Lam + A
    lb, xs = concretise_lo(Lam, c + d, lo, hi)
    return lb, xs, dict(infeasible=False, boxes=boxes)


def crown_margin(net, lo, hi, label, cache=None):
    """Deep CROWN-elide: certified lower bound of ``min_j z_label - z_j``."""
    cache = cache or RelaxCache(net.layers)
    js, Cm = AC.margin_objectives(net.widths[-1], label)
    lb, xs, _ = crown_objectives(cache, lo, hi, Cm)
    k = int(np.argmin(lb))
    return dict(bound=float(lb[k]), x=xs[k], j=js[k],
                per_j={j: float(v) for j, v in zip(js, lb)})


def crown_output_box(net, lo, hi, cache=None):
    cache = cache or RelaxCache(net.layers)
    n = net.widths[-1]
    lb, _, _ = crown_objectives(cache, lo, hi, np.vstack([np.eye(n),
                                                          -np.eye(n)]))
    return lb[:n], -lb[n:]


# ====================================================================
#                          deep alpha-CROWN
# ====================================================================

class _LayersNet:
    def __init__(self, layers):
        self.layers = list(layers)

    @property
    def widths(self):
        return [self.layers[0].n_in] + [ly.n_out for ly in self.layers]


class DeepAlpha:
    """Alpha(-beta)-CROWN lower bounds of ``K`` objectives
    ``C[k] . f(x) + A[k] . x + d[k]`` over ``x in [lo, hi]`` and, with
    ``hs``, the split constraints ``slo^l <= z^l <= shi^l`` (``l >= 1``).

    ``layers`` is the network's layer list (or a ``KAN``).  ``pre = (stack,
    boxes)`` supplies precomputed intermediate boxes (``crown_boxes``);
    otherwise they are computed here.
    """

    def __init__(self, layers, lo, hi, C, A=None, d=None, hs=None, cache=None,
                 pre=None, opt_max_in=OPT_MAX_IN, inter_alpha=False,
                 t_deadline=None):
        if hasattr(layers, "layers"):
            layers = layers.layers
        self.layers = list(layers)
        self.L = L = len(self.layers)
        self.cache = cache or RelaxCache(self.layers)
        self.lo = np.asarray(lo, float).reshape(-1)
        self.hi = np.asarray(hi, float).reshape(-1)
        n_in = self.lo.size
        C = np.atleast_2d(np.asarray(C, float))
        self.K = K = C.shape[0]
        self.C = C
        self.A = (np.zeros((K, n_in)) if A is None
                  else np.atleast_2d(np.asarray(A, float)))
        self.d = (np.zeros(K) if d is None
                  else np.asarray(d, float).reshape(-1))
        self.info = {}
        self.splits = {}
        if pre is None:
            stack, boxes, infeas, info = crown_boxes(
                self.cache, self.lo, self.hi, hs, inter_alpha=inter_alpha,
                t_deadline=t_deadline)
            self.info.update(info)
        else:
            stack, boxes = pre
            infeas = False
        self.infeasible = bool(infeas)
        if self.infeasible:
            return
        self.stack, self.boxes = stack, boxes
        # split constraints with Lagrangian multipliers, per layer l >= 1
        if hs is not None:
            for l in range(1, L):
                if l >= len(hs) or hs[l] is None:
                    continue
                slo, shi = (np.asarray(v, float) for v in hs[l])
                up, dn = np.isfinite(shi), np.isfinite(slo)
                if up.any() or dn.any():
                    blo, bhi = boxes[l]
                    self.splits[l] = (dn, up, np.where(dn, slo, 0.0),
                                      np.where(up, shi, 0.0))
        # hidden layers (all but the top): optimised or parallel
        self.opt = []
        self.lay = []
        for l in range(L - 1):
            ly = self.layers[l]
            kn, pc, wb = AC.layer_parts(ly)
            blo, bhi = boxes[l]
            o = ly.n_in <= opt_max_in
            ent = dict(kn=kn, pc=pc, wb=wb, lo=blo, hi=bhi, opt=o)
            if o:
                X = AC._grid(blo, bhi, kn)
                Phi = AC.eval_edges(pc, wb, kn, X)               # (Q, P, N)
                ch, sc = AC._chord_scale(Phi, blo[None, :], bhi[None, :])
                ent.update(X=X, Phi=Phi, ch=ch, sc=sc)
            self.opt.append(o)
            self.lay.append(ent)
        # the top layer through combined edges
        knT, pcT, wbT = _combined_top(self.layers[L - 1], C)
        tlo, thi = boxes[L - 1]
        self.knT, self.pcT, self.wbT, self.tlo, self.thi = knT, pcT, wbT, tlo, thi
        self.XT = AC._grid(tlo, thi, knT)
        self.PhiT = AC.eval_edges(pcT, wbT, knT, self.XT)          # (K, P, N)
        self.chT, self.scT = AC._chord_scale(self.PhiT, tlo[None, :],
                                             thi[None, :])

    # ---------------------------------------------------------- parameters
    def zero_params(self):
        K = self.K
        prm = dict(T=np.zeros((K, self.tlo.size)))
        for l, ent in enumerate(self.lay):
            if ent["opt"]:
                Q, P = ent["pc"].shape[:2]
                prm[f"lo{l}"] = np.zeros((K, Q, P))
                prm[f"hi{l}"] = np.zeros((K, Q, P))
        for l in self.splits:
            n = self.layers[l].n_in
            prm[f"bu{l}"] = np.zeros((K, n))
            prm[f"bd{l}"] = np.zeros((K, n))
        return prm

    # ------------------------------------------------------- sampled (torch)
    def _consts(self):
        T = torch.as_tensor
        c = dict(XT=T(self.XT), PhiT=T(self.PhiT), chT=T(self.chT),
                 scT=T(self.scT), A=T(self.A), d=T(self.d), lo=T(self.lo),
                 hi=T(self.hi))
        for l, ent in enumerate(self.lay):
            if ent["opt"]:
                c[f"X{l}"] = T(ent["X"])
                c[f"Phi{l}"] = T(ent["Phi"])
                c[f"ch{l}"] = T(ent["ch"])
                c[f"sc{l}"] = T(ent["sc"])
            else:
                st = self.stack[l]
                c[f"Ap{l}"] = T(st["A"])
                c[f"olS{l}"] = T(st["olS"])
                c[f"ohS{l}"] = T(st["ohS"])
        for l, (dn, up, tl, tu) in self.splits.items():
            c[f"dn{l}"] = T(dn.astype(float))
            c[f"up{l}"] = T(up.astype(float))
            c[f"tl{l}"] = T(tl)
            c[f"tu{l}"] = T(tu)
        return c

    def _beta_t(self, l, Lam, const, c, th):
        if l not in self.splits:
            return Lam, const
        bu = th[f"bu{l}"] * c[f"up{l}"]
        bd = th[f"bd{l}"] * c[f"dn{l}"]
        return (Lam + bu - bd,
                const - (bu * c[f"tu{l}"]).sum(-1) + (bd * c[f"tl{l}"]).sum(-1))

    def _lb_torch(self, c, th):
        aT = c["chT"] + c["scT"] * th["T"]
        OT = (c["PhiT"] - aT[..., None] * c["XT"][None]).amin(-1)
        Lam = aT
        const = OT.sum(-1)
        Lam, const = self._beta_t(self.L - 1, Lam, const, c, th)
        for l in range(self.L - 2, -1, -1):
            if self.opt[l]:
                alo = c[f"ch{l}"] + c[f"sc{l}"] * th[f"lo{l}"]
                ahi = c[f"ch{l}"] + c[f"sc{l}"] * th[f"hi{l}"]
                X = c[f"X{l}"][None, None]
                Olo = (c[f"Phi{l}"][None] - alo[..., None] * X).amin(-1)
                Ohi = (c[f"Phi{l}"][None] - ahi[..., None] * X).amax(-1)
                pos = (Lam >= 0)[..., None]
                const = const + (Lam[..., None]
                                 * torch.where(pos, Olo, Ohi)).sum((-1, -2))
                Lam = (Lam[..., None] * torch.where(pos, alo, ahi)).sum(1)
            else:
                pos = Lam >= 0
                const = const + torch.where(pos, Lam * c[f"olS{l}"],
                                            Lam * c[f"ohS{l}"]).sum(-1)
                Lam = Lam @ c[f"Ap{l}"]
            if l >= 1:
                Lam, const = self._beta_t(l, Lam, const, c, th)
        Lam = Lam + c["A"]
        return (const + torch.minimum(Lam * c["lo"], Lam * c["hi"]).sum(-1)
                + c["d"])

    def optimize(self, iters=ITERS, lr=LR, prm0=None, active=None,
                 t_deadline=None):
        p0 = self.zero_params() if prm0 is None else prm0
        th = {k: torch.tensor(v, requires_grad=True) for k, v in p0.items()}
        best = {k: v.detach().clone() for k, v in th.items()}
        if iters <= 0:
            return {k: v.numpy() for k, v in best.items()}, None
        c = self._consts()
        opt = torch.optim.Adam(list(th.values()), lr=lr)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, LR_DECAY)
        best_lb = torch.full((self.K,), -np.inf)
        w = (torch.ones(self.K) if active is None
             else torch.as_tensor(np.asarray(active, float)))
        bkeys = [k for k in th if k.startswith("b")]
        for it in range(iters + 1):
            lb = self._lb_torch(c, th)
            with torch.no_grad():
                imp = lb > best_lb
                if bool(imp.any()):
                    best_lb = torch.where(imp, lb, best_lb)
                    for k, v in th.items():
                        best[k][imp] = v.detach()[imp]
            if it == iters or (t_deadline is not None
                               and time.perf_counter() > t_deadline):
                break
            opt.zero_grad()
            (-(lb * w).sum()).backward()
            opt.step()
            sch.step()
            if bkeys:
                with torch.no_grad():
                    for k in bkeys:
                        th[k].clamp_(min=0.0)
        return {k: v.numpy() for k, v in best.items()}, best_lb.numpy()

    # ----------------------------------------------------- certified (numpy)
    def _offsets(self, ent, alo, ahi):
        """Certified offsets of every (objective, edge) line of one layer:
        ``alpha_crown_member.coord_offsets`` per coordinate, chunked."""
        K, Q, P = alo.shape
        Olo = np.empty((K, Q, P))
        Ohi = np.empty((K, Q, P))
        mk = max(1, CERT_CHUNK // max(1, 2 * Q))
        for p in range(P):
            pcp = ent["pc"][:, p]
            wbp = None if ent["wb"] is None else ent["wb"][:, p]
            for k0 in range(0, K, mk):
                k1 = min(K, k0 + mk)
                ol, oh = AC.coord_offsets(pcp, wbp, ent["kn"],
                                          float(ent["lo"][p]),
                                          float(ent["hi"][p]),
                                          alo[k0:k1, :, p], ahi[k0:k1, :, p])
                Olo[k0:k1, :, p] = ol
                Ohi[k0:k1, :, p] = oh
        return Olo, Ohi

    def certify(self, prm):
        """Certified lower bounds at parameters ``prm``.  Returns ``(lb, xs,
        lam)`` where ``lam[l]`` is the backward coefficient on layer ``l``'s
        outputs ``z^{l+1}`` (for the branching heuristic)."""
        K = self.K
        aT = self.chT + self.scT * prm["T"]
        P1 = self.tlo.size
        OT = np.empty((K, P1))
        for p in range(P1):
            OT[:, p] = AC.coord_offsets(
                self.pcT[:, p], None if self.wbT is None else self.wbT[:, p],
                self.knT, float(self.tlo[p]), float(self.thi[p]),
                aT[None, :, p])[0][0]
        Lam = aT.copy()
        const = OT.sum(1)
        lam = {}
        sel = {}
        Lam, const = self._beta_np(self.L - 1, Lam, const, prm)
        for l in range(self.L - 2, -1, -1):
            lam[l] = Lam.copy()
            if self.opt[l]:
                ent = self.lay[l]
                alo = ent["ch"][None] + ent["sc"][None] * prm[f"lo{l}"]
                ahi = ent["ch"][None] + ent["sc"][None] * prm[f"hi{l}"]
                Olo, Ohi = self._offsets(ent, alo, ahi)
                pos = (Lam >= 0.0)[..., None]
                const = const + np.einsum("kq,kqp->k", Lam,
                                          np.where(pos, Olo, Ohi))
                Asel = np.where(pos, alo, ahi)
                sel[l] = (Asel, np.where(pos, Olo, Ohi))
                Lam = np.einsum("kq,kqp->kp", Lam, Asel)
            else:
                st = self.stack[l]
                pos = Lam >= 0.0
                const = const + np.where(pos, Lam * st["olS"],
                                         Lam * st["ohS"]).sum(1)
                Lam = Lam @ st["A"]
            if l >= 1:
                Lam, const = self._beta_np(l, Lam, const, prm)
        Lam = Lam + self.A
        lb, xs = concretise_lo(Lam, const + self.d, self.lo, self.hi)
        return lb, xs, dict(lam=lam, aT=aT, sel=sel)

    def _beta_np(self, l, Lam, const, prm):
        if l not in self.splits:
            return Lam, const
        dn, up, tl, tu = self.splits[l]
        bu = np.maximum(prm[f"bu{l}"], 0.0) * up
        bd = np.maximum(prm[f"bd{l}"], 0.0) * dn
        return (Lam + bu - bd,
                const - (bu * tu).sum(1) + (bd * tl).sum(1))

    def run(self, iters=ITERS, prm0=None, active=None, t_deadline=None):
        K = self.K
        if self.infeasible:
            inf = np.full(K, np.inf)
            return dict(lb=inf, lb_init=inf, lb_opt=inf, lb_sampled=None,
                        x=np.tile(self.lo, (K, 1)), prm=None, aux=None,
                        infeasible=True)
        p0 = self.zero_params()
        if prm0 is not None:
            for k, v in prm0.items():
                if k in p0 and k.startswith("b"):
                    p0[k] = np.maximum(np.asarray(v, float), 0.0)
        lb0, x0, aux0 = self.certify(p0)
        if iters > 0 and (t_deadline is None
                          or time.perf_counter() < t_deadline):
            prm, lbs = self.optimize(iters=iters, prm0=p0, active=active,
                                     t_deadline=t_deadline)
            lb1, x1, aux1 = self.certify(prm)
        else:
            prm, lbs, lb1, x1, aux1 = p0, None, lb0, x0, aux0
        take = lb1 >= lb0
        lb = np.where(take, lb1, lb0)
        xs = np.where(take[:, None], x1, x0)
        prm_best = {k: np.where(take.reshape((-1,) + (1,) * (v.ndim - 1)),
                                prm[k], p0[k]) for k, v in p0.items()}
        return dict(lb=lb, lb_init=lb0, lb_opt=lb1, lb_sampled=lbs, x=xs,
                    prm=prm_best, aux=(aux1 if take.mean() >= 0.5 else aux0),
                    take=take, infeasible=False)


def alpha_objectives(net, lo, hi, C, A=None, d=None, iters=ITERS,
                     inter_alpha=False, cache=None, t_deadline=None,
                     opt_max_in=OPT_MAX_IN):
    pr = DeepAlpha(net, lo, hi, C, A, d, cache=cache, inter_alpha=inter_alpha,
                   t_deadline=t_deadline, opt_max_in=opt_max_in)
    r = pr.run(iters=iters, t_deadline=t_deadline)
    r["info"] = pr.info
    return r


def alpha_margin(net, lo, hi, label, iters=ITERS, inter_alpha=False,
                 cache=None, t_deadline=None, opt_max_in=OPT_MAX_IN):
    js, Cm = AC.margin_objectives(net.widths[-1], label)
    r = alpha_objectives(net, lo, hi, Cm, iters=iters, inter_alpha=inter_alpha,
                         cache=cache, t_deadline=t_deadline,
                         opt_max_in=opt_max_in)
    k = int(np.argmin(r["lb"]))
    return dict(bound=float(r["lb"][k]), x=r["x"][k], j=js[k],
                bound_init=float(np.min(r["lb_init"])),
                bound_opt=float(np.min(r["lb_opt"])),
                per_j={j: float(v) for j, v in zip(js, r["lb"])},
                n_opt_worse=int(np.sum(r["lb_opt"] < r["lb_init"])),
                info=r["info"])


# ====================================================================
#                        deep beta-CROWN (BaB)
# ====================================================================

def _gaps(pr, r, kk):
    """Relaxation-gap scores of every candidate node for objective ``kk``
    (sampled on the inner-loop grid -- a heuristic, never a bound).
    Returns dict (l, i) -> score; ``l = 0`` are input nodes."""
    out = {}
    aux = r["aux"]
    if aux is None:
        return out
    aT = aux["aT"][kk]                                      # (P_{L-1},)
    R = pr.PhiT[kk] - aT[:, None] * pr.XT
    gT = R.max(-1) - R.min(-1)
    L = pr.L
    for h in range(gT.size):
        out[(L - 1, h)] = float(gT[h])
    for l in range(L - 2, -1, -1):
        lam = np.abs(aux["lam"][l][kk])                      # (Q,)
        ent = pr.lay[l]
        if pr.opt[l] and l in aux["sel"]:
            Asel = aux["sel"][l][0][kk]                      # (Q, P)
            Rl = ent["Phi"] - Asel[..., None] * ent["X"][None]
            band = Rl.max(-1) - Rl.min(-1)
        else:
            st = pr.stack[l]
            band = st["oh"] - st["ol"]
        sc = (lam[:, None] * band).sum(0)                    # (P,)
        for p in range(sc.size):
            out[(l, p)] = out.get((l, p), 0.0) + float(sc[p])
    return out


def _split_point(knots, lo, hi):
    return BC._split_point(knots, lo, hi)


def bab(net, lo, hi, Cm, Am, dm, strict, check, time_limit=60.0,
        root_iters=ROOT_ITERS, child_iters=CHILD_ITERS, falsifiable=True,
        t_start=None, inter_alpha_root=False, input_split_max=INPUT_SPLIT_MAX):
    """Prove ``C[k] . f(x) + A[k] . x + d[k] > 0`` (``strict[k]``, else
    ``>= 0``) for all ``k`` and all ``x`` in the box, or find a re-executed
    violation (``check(x)`` must re-execute the network)."""
    t0 = time.perf_counter() if t_start is None else t_start
    deadline = t0 + time_limit
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    Cm = np.atleast_2d(np.asarray(Cm, float))
    Am = np.atleast_2d(np.asarray(Am, float))
    dm = np.asarray(dm, float).reshape(-1)
    strict = np.asarray(strict, bool).reshape(-1)
    K = Cm.shape[0]
    layers = net.layers
    L = len(layers)
    widths = net.widths
    cache = RelaxCache(layers)
    closed_min = np.full(K, np.inf)
    stats = dict(n_domains=0, n_in_splits=0, n_h_splits=0, max_depth=0,
                 n_infeasible=0)
    counter = [0]
    allow_x = lo.size <= input_split_max

    def bound(dom, iters, inter=False):
        idx = np.where(dom["active"])[0]
        pr = DeepAlpha(layers, dom["lo"], dom["hi"], Cm[idx], Am[idx], dm[idx],
                       hs=dom["hs"], cache=cache, inter_alpha=inter,
                       t_deadline=deadline)
        prm0 = None
        if pr.splits and dom.get("beta") is not None:
            prm0 = {k: v[idx] for k, v in dom["beta"].items()}
        r = pr.run(iters=iters, prm0=prm0, t_deadline=deadline)
        stats["n_domains"] += 1
        return pr, idx, r

    def settle(dom, pr, idx, r):
        if r["infeasible"]:
            stats["n_infeasible"] += 1
            return "closed", None
        lb = r["lb"]
        if falsifiable:
            for kk in range(len(idx)):
                x = np.clip(r["x"][kk], dom["lo"], dom["hi"])
                if check(x):
                    return "cex", x
        ok = np.where(strict[idx], lb > 0.0, lb >= 0.0)
        for kk, k in enumerate(idx):
            if ok[kk]:
                closed_min[k] = min(closed_min[k], lb[kk])
        dom["lb"] = np.full(K, np.inf)
        dom["lb"][idx] = lb
        act = dom["active"].copy()
        act[idx[ok]] = False
        if not act.any():
            return "closed", None
        beta = dict(dom.get("beta") or {})
        if r["prm"] is not None:
            for k, v in r["prm"].items():
                if k.startswith("b"):
                    full = beta.get(k, np.zeros((K, v.shape[1]))).copy()
                    full[idx] = v
                    beta[k] = full
        dom["beta"] = beta
        open_k = np.where(~ok)[0]
        kk = int(open_k[np.argmin(lb[open_k])])
        sc = _gaps(pr, r, kk)
        cands = []
        for (l, i), s in sc.items():
            if l == 0:
                if not allow_x:
                    continue
                if dom["hi"][i] - dom["lo"][i] <= 1e-12:
                    continue
                cands.append((s, 0, i))
            else:
                blo, bhi = pr.boxes[l]
                if bhi[i] - blo[i] <= 1e-9 * max(1.0, abs(bhi[i])):
                    continue
                cands.append((s, l, i))
        best = max(cands, key=lambda c: c[0]) if cands else None
        dom["split"] = None
        if best is not None and best[0] > 1e-12:
            _, l, i = best
            if l == 0:
                t, _ = _split_point(layers[0].knots, float(dom["lo"][i]),
                                    float(dom["hi"][i]))
            else:
                blo, bhi = pr.boxes[l]
                t, _ = _split_point(layers[l].knots, float(blo[i]),
                                    float(bhi[i]))
            dom["split"] = (l, i, t)
        elif allow_x and np.any(dom["hi"] - dom["lo"] > 1e-12):
            # every scored node is exact: bisect the widest input
            w = dom["hi"] - dom["lo"]
            p = int(np.argmax(w))
            dom["split"] = (0, p, float(0.5 * (dom["lo"][p] + dom["hi"][p])))
        elif cands:
            # no gap signal: bisect the widest hidden node range
            _, l, i = max(cands, key=lambda c: (pr.boxes[c[1]][1][c[2]]
                                                - pr.boxes[c[1]][0][c[2]]))
            blo, bhi = pr.boxes[l]
            dom["split"] = (l, i, float(0.5 * (blo[i] + bhi[i])))
        dom["active"] = act
        return "open", float(np.min(lb[~ok]))

    def push(heap, dom, key):
        counter[0] += 1
        heapq.heappush(heap, (key, counter[0], dom))

    hs0 = [None] + [(np.full(widths[l], -np.inf), np.full(widths[l], np.inf))
                    for l in range(1, L)]
    root = dict(lo=lo.copy(), hi=hi.copy(), hs=hs0, active=np.ones(K, bool),
                beta=None, depth=0)
    pr, idx, r = bound(root, root_iters, inter=inter_alpha_root)
    root_lb = r["lb"].copy()
    if falsifiable and time.perf_counter() < deadline:
        starts = [0.5 * (lo + hi)] + [np.clip(x, lo, hi) for x in r["x"]]
        for x in BC.pgd(net, lo, hi, Cm, Am, dm, starts):
            if x is not None and check(np.clip(x, lo, hi)):
                return dict(verdict="FALSIFIED", cex=np.clip(x, lo, hi),
                            witness_source="bab-pgd", bound=None, per_obj=None,
                            bound_root=root_lb, timed_out=False, **stats)
    st, key = settle(root, pr, idx, r)
    if st == "cex":
        return dict(verdict="FALSIFIED", cex=key, witness_source="bab-corner",
                    bound=None, per_obj=None, bound_root=root_lb,
                    timed_out=False, **stats)
    heap = []
    if st == "open":
        push(heap, root, key)
    timed_out = False
    stuck = []                     # open leaves with nothing left to split
    while heap:
        if time.perf_counter() > deadline:
            timed_out = True
            break
        item = heapq.heappop(heap)
        dom = item[2]
        if dom["split"] is None:
            stuck.append(item)
            continue
        l, i, t = dom["split"]
        kids = []
        for side in (0, 1):
            c = dict(lo=dom["lo"].copy(), hi=dom["hi"].copy(),
                     hs=[None] + [(a.copy(), b.copy()) for a, b in dom["hs"][1:]],
                     active=dom["active"].copy(),
                     beta={k: v.copy() for k, v in (dom["beta"] or {}).items()},
                     depth=dom["depth"] + 1)
            if l == 0:
                if side == 0:
                    c["hi"][i] = t
                else:
                    c["lo"][i] = t
            else:
                slo, shi = c["hs"][l]
                if side == 0:
                    shi[i] = min(shi[i], t)
                else:
                    slo[i] = max(slo[i], t)
            kids.append(c)
        stats["n_in_splits" if l == 0 else "n_h_splits"] += 1
        for c in kids:
            stats["max_depth"] = max(stats["max_depth"], c["depth"])
            if time.perf_counter() > deadline:
                timed_out = True
                c["lb"] = dom["lb"]
                c["split"] = None
                push(heap, c, float(np.min(dom["lb"][dom["active"]])))
                continue
            pr, idx, r = bound(c, child_iters)
            st, key = settle(c, pr, idx, r)
            if st == "cex":
                return dict(verdict="FALSIFIED", cex=key,
                            witness_source="bab-corner", bound=None,
                            per_obj=None, bound_root=root_lb, timed_out=False,
                            **stats)
            if st == "open":
                push(heap, c, key)
        if timed_out:
            break
    heap = heap + stuck
    per_obj = closed_min.copy()
    for key, _, dom in heap:
        per_obj = np.minimum(per_obj, dom["lb"])
    verdict = "PROVED" if not heap else "UNKNOWN"
    stats["n_stuck"] = len(stuck)
    return dict(verdict=verdict, cex=None, witness_source=None,
                bound=float(np.min(per_obj)), per_obj=per_obj,
                bound_root=root_lb, timed_out=timed_out,
                cache_hits=int(cache.n_hit), cache_miss=int(cache.n_miss),
                **stats)


def bab_margin(net, lo, hi, label, time_limit=60.0, attack_x=None,
               t_start=None, **kw):
    t0 = time.perf_counter() if t_start is None else t_start
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)

    def check(x):
        x = np.clip(np.asarray(x, float), lo, hi)
        return int(net.predict(x[None, :])[0]) != int(label)

    if attack_x is not None and check(attack_x):
        return dict(verdict="FALSIFIED", cex=np.clip(attack_x, lo, hi),
                    witness_source="attack", bound=None, bound_root=None,
                    timed_out=False, n_domains=0, n_in_splits=0,
                    n_h_splits=0, max_depth=0)
    js, Cm = AC.margin_objectives(net.widths[-1], label)
    K = len(js)
    r = bab(net, lo, hi, Cm, np.zeros((K, lo.size)), np.zeros(K),
            np.ones(K, bool), check, time_limit=time_limit, t_start=t0, **kw)
    r["verdict"] = {"PROVED": "ROBUST"}.get(r["verdict"], r["verdict"])
    r["bound_root"] = (None if r["bound_root"] is None
                       else float(np.min(r["bound_root"])))
    return r


def bab_objectives(net, lo, hi, Cm, Am, dm, strict, time_limit=60.0,
                   falsifiable=True, t_start=None, **kw):
    """Generic: prove every objective positive (strict) / non-negative."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    Cm = np.atleast_2d(np.asarray(Cm, float))
    Am = np.atleast_2d(np.asarray(Am, float))
    dm = np.asarray(dm, float).reshape(-1)
    strict = np.asarray(strict, bool).reshape(-1)

    def check(x):
        v = BC._obj_value(net, np.clip(x, lo, hi), Cm, Am, dm)[0]
        return bool(np.any(np.where(strict, v <= 0.0, v < 0.0)))

    return bab(net, lo, hi, Cm, Am, dm, strict, check, time_limit=time_limit,
               falsifiable=falsifiable, t_start=t_start, **kw)
