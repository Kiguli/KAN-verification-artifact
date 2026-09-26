"""Branch and bound on top of the native alpha-CROWN member, with beta-CROWN
multipliers on hidden split constraints -- E19's BaB member ("bab-beta-crown").

What is implemented, exactly
----------------------------
* **Bounding**: every subdomain is bounded by
  :class:`alpha_crown_member.KANAlpha` -- per-edge lower/upper lines with
  separate slopes optimised per objective (``CHILD_ITERS`` Adam steps in a
  child, ``ROOT_ITERS`` at the root), then *every* offset recomputed by
  :func:`kanverify.relax.certified_range` at the final slopes.  A subdomain is
  closed only on a certified bound.
* **Branching on node ranges**.  Two kinds of node:

  - an *input* node ``x_p``: the child boxes are ``[lo_p, t]`` and
    ``[t, hi_p]`` -- the split is exact (the box shrinks; every relaxation
    and every hidden range is recomputed on the child box);
  - a *hidden* node ``z_h`` (depth-2 networks): the children carry the split
    constraint ``z_h <= t`` or ``z_h >= t``.  The top layer is relaxed on the
    hidden range ``IBP ∩ split``, and the constraint enters the backward pass
    with a **Lagrangian multiplier beta >= 0** (beta-CROWN), optimised jointly
    with the slopes by projected gradient ascent (Adam, then ``beta <- max(beta,
    0)``) and warm-started from the parent.  An empty ``IBP ∩ split`` closes the
    subdomain as infeasible.

  The split point is the knot of the edges reading the node (the layer's
  shared knot vector) strictly inside the node's range and nearest its
  midpoint; the midpoint when there is none.  The node is chosen by a
  relaxation-gap score for the worst open objective: for a hidden node the
  band width ``max(g - a z) - min(g - a z)`` of the top-layer line of the
  combined edge, for an input node the |Lam|-weighted band widths of the
  first-layer lines reading it (sampled on the inner-loop grid -- a
  heuristic, never a bound).  When every edge is exact on the subdomain (a
  degree-1 no-base network split to single knot cells) the widest input is
  bisected.
* **What is *not* done** (so the name is "BaB with alpha-CROWN bounds and
  beta multipliers", i.e. beta-CROWN-*style*): no re-optimisation of the
  intermediate (hidden) bounds under the split constraints (they stay the
  per-edge IBP box of the subdomain intersected with the split), no batched
  GPU bounding, no FSB/BaBSR branching, no MILP/LP at the leaves.
* **Counterexamples**: the minimising corner of every open objective's final
  affine form in every bounded subdomain, plus a short PGD at the root, are
  **re-executed on the network**; only a re-executed violation is returned as
  ``FALSIFIED``.
* Order: best-first on the lowest open certified bound; a per-query wall-clock
  limit (60 s in E19, as E18).
"""

import heapq
import time

import numpy as np

import alpha_crown_member as AC

ROOT_ITERS = 100
CHILD_ITERS = 20
PGD_STEPS = 20


# ================================================================ helpers

def _split_point(knots, lo, hi):
    w = hi - lo
    mid = 0.5 * (lo + hi)
    kn = np.asarray(knots, float)
    inside = kn[(kn > lo + 1e-9 * w) & (kn < hi - 1e-9 * w)]
    if inside.size:
        return float(inside[np.argmin(np.abs(inside - mid))]), True
    return float(mid), False


def _gaps(pr, prm, lam_top):
    aT = pr.chT + pr.scT * prm["T"]
    R = pr.PhiT - aT[..., None] * pr.XT[None]
    gT = R.max(-1) - R.min(-1)
    g0 = None
    if pr.L == 2:
        alo = pr.ch0 + pr.sc0 * prm["lo"]
        ahi = pr.ch0 + pr.sc0 * prm["hi"]
        a = np.where((lam_top >= 0)[..., None], alo, ahi)
        R0 = pr.Phi0[None] - a[..., None] * pr.X0[None, None]
        g0 = (R0.max(-1) - R0.min(-1)) * np.abs(lam_top)[..., None]
    return gT, g0


def _obj_value(net, X, Cm, Am, dm):
    """Objective values ``C . f(x) + A . x + d`` re-executed on the network:
    shape ``(N, K)``."""
    X = np.atleast_2d(np.asarray(X, float))
    Z = net.forward(X)
    return Z @ Cm.T + X @ Am.T + dm[None, :]


def pgd(net, lo, hi, Cm, Am, dm, starts, steps=PGD_STEPS):
    """Signed-gradient descent on each objective from each start, projected on
    the box; returns every iterate's best point per objective (candidates)."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    step = (hi - lo) / 4.0
    out = []
    X0 = np.clip(np.atleast_2d(np.asarray(starts, float)), lo, hi)
    for k in range(Cm.shape[0]):
        X = X0.copy()
        best_v, best_x = np.inf, None
        for s in range(steps):
            Z = net.forward(X, cache=True)
            v = Z @ Cm[k] + X @ Am[k] + dm[k]
            i = int(np.argmin(v))
            if v[i] < best_v:
                best_v, best_x = float(v[i]), X[i].copy()
            dZ = np.tile(Cm[k][None, :], (X.shape[0], 1))
            for ly in reversed(net.layers):
                dZ, _, _ = ly.backward(dZ)
            g = dZ + Am[k][None, :]
            X = np.clip(X - step * (0.8 ** s) * np.sign(g), lo, hi)
        v = _obj_value(net, X, Cm[k:k + 1], Am[k:k + 1], dm[k:k + 1])[:, 0]
        i = int(np.argmin(v))
        if v[i] < best_v:
            best_v, best_x = float(v[i]), X[i].copy()
        out.append(best_x)
    return out


# ============================================================== the BaB

def bab(net, lo, hi, Cm, Am, dm, strict, check, time_limit=60.0,
        root_iters=ROOT_ITERS, child_iters=CHILD_ITERS, falsifiable=True,
        t_start=None):
    """Prove ``C[k] . f(x) + A[k] . x + d[k] > 0`` (``strict[k]``) or ``>= 0``
    for every ``k`` and every ``x`` in the box, or find a re-executed violation.

    ``check(x)`` must return True iff ``x`` is a genuine violation, computed by
    re-executing the network.  Returns a dict with ``verdict`` in
    ``{PROVED, FALSIFIED, UNKNOWN}``, ``bound`` (certified lower bound of
    ``min_k`` objective over the box -- the minimum over all closed and open
    leaves), ``per_obj`` (the same per objective), ``cex``, counters.
    """
    t0 = time.perf_counter() if t_start is None else t_start
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    Cm = np.atleast_2d(np.asarray(Cm, float))
    Am = np.atleast_2d(np.asarray(Am, float))
    dm = np.asarray(dm, float).reshape(-1)
    strict = np.asarray(strict, bool).reshape(-1)
    K = Cm.shape[0]
    L = len(net.layers)
    P1 = net.widths[-2]
    knX = AC.layer_parts(net.layers[0])[0]
    knT = AC.layer_parts(net.layers[-1])[0]
    closed_min = np.full(K, np.inf)        # per objective, over closed leaves
    stats = dict(n_domains=0, n_in_splits=0, n_h_splits=0, max_depth=0)
    counter = [0]

    def bound(dom, iters):
        idx = np.where(dom["active"])[0]
        hs = None
        if L == 2 and (np.any(np.isfinite(dom["slo"]))
                       or np.any(np.isfinite(dom["shi"]))):
            hs = (dom["slo"], dom["shi"])
        pr = AC.KANAlpha(net, dom["lo"], dom["hi"], Cm[idx], Am[idx], dm[idx],
                         hsplit=hs)
        beta0 = None
        if pr.splits is not None:
            beta0 = (dom["bu"][idx], dom["bd"][idx])
        r = pr.run(iters=iters, beta0=beta0)
        stats["n_domains"] += 1
        return pr, idx, r

    def settle(dom, pr, idx, r):
        """Returns ('cex', x) | ('closed', None) | ('open', key)."""
        if r["infeasible"]:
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
        if r["prm"] is not None and pr.splits is not None:
            dom["bu"] = dom["bu"].copy()
            dom["bd"] = dom["bd"].copy()
            dom["bu"][idx] = r["prm"]["bu"]
            dom["bd"][idx] = r["prm"]["bd"]
        # decide the split now (the relaxation objects are not kept)
        open_k = np.where(~ok)[0]
        kk = int(open_k[np.argmin(lb[open_k])])
        gT, g0 = _gaps(pr, r["prm"], r["lam_top"])
        cands = []
        if L == 2:
            for h in range(P1):
                if pr.thi[h] - pr.tlo[h] > 1e-12:
                    cands.append((float(gT[kk, h]), "h", h))
            for p in range(lo.size):
                if dom["hi"][p] - dom["lo"][p] > 1e-12:
                    cands.append((float(g0[kk, :, p].sum()), "x", p))
        else:
            for p in range(lo.size):
                if dom["hi"][p] - dom["lo"][p] > 1e-12:
                    cands.append((float(gT[kk, p]), "x", p))
        best = max(cands, key=lambda c: c[0]) if cands else None
        if best is None or best[0] <= 1e-12:
            w = dom["hi"] - dom["lo"]
            p = int(np.argmax(w))
            dom["split"] = ("x", p, float(0.5 * (dom["lo"][p] + dom["hi"][p])))
        elif best[1] == "h":
            h = best[2]
            t, _ = _split_point(knT, float(pr.tlo[h]), float(pr.thi[h]))
            dom["split"] = ("h", h, t)
        else:
            p = best[2]
            t, _ = _split_point(knX if L == 2 else knT, float(dom["lo"][p]),
                                float(dom["hi"][p]))
            dom["split"] = ("x", p, t)
        dom["active"] = act
        return "open", float(np.min(lb[~ok]))

    def push(heap, dom, key):
        counter[0] += 1
        heapq.heappush(heap, (key, counter[0], dom))

    root = dict(lo=lo.copy(), hi=hi.copy(), slo=np.full(P1, -np.inf),
                shi=np.full(P1, np.inf), active=np.ones(K, bool),
                bu=np.zeros((K, P1)), bd=np.zeros((K, P1)), depth=0)
    pr, idx, r = bound(root, root_iters)
    root_lb = r["lb"].copy()
    if falsifiable:
        starts = [0.5 * (lo + hi)] + [np.clip(x, lo, hi) for x in r["x"]]
        for x in pgd(net, lo, hi, Cm, Am, dm, starts):
            if x is not None and check(np.clip(x, lo, hi)):
                return dict(verdict="FALSIFIED", cex=np.clip(x, lo, hi),
                            witness_source="bab-pgd", bound=None,
                            per_obj=None, bound_root=root_lb,
                            timed_out=False, **stats)
    st, key = settle(root, pr, idx, r)
    if st == "cex":
        return dict(verdict="FALSIFIED", cex=key if isinstance(key, np.ndarray)
                    else None, witness_source="bab-corner", bound=None,
                    per_obj=None, bound_root=root_lb, timed_out=False, **stats)
    heap = []
    if st == "open":
        push(heap, root, key)
    timed_out = False
    while heap:
        if time.perf_counter() - t0 > time_limit:
            timed_out = True
            break
        _, _, dom = heapq.heappop(heap)
        kind, i, t = dom["split"]
        kids = []
        for side in (0, 1):
            c = dict(lo=dom["lo"].copy(), hi=dom["hi"].copy(),
                     slo=dom["slo"].copy(), shi=dom["shi"].copy(),
                     active=dom["active"].copy(), bu=dom["bu"].copy(),
                     bd=dom["bd"].copy(), depth=dom["depth"] + 1)
            if kind == "x":
                if side == 0:
                    c["hi"][i] = t
                else:
                    c["lo"][i] = t
            else:
                if side == 0:
                    c["shi"][i] = min(c["shi"][i], t)
                else:
                    c["slo"][i] = max(c["slo"][i], t)
            kids.append(c)
        stats["n_in_splits" if kind == "x" else "n_h_splits"] += 1
        for c in kids:
            stats["max_depth"] = max(stats["max_depth"], c["depth"])
            pr, idx, r = bound(c, child_iters)
            st, key = settle(c, pr, idx, r)
            if st == "cex":
                return dict(verdict="FALSIFIED", cex=key,
                            witness_source="bab-corner", bound=None,
                            per_obj=None, bound_root=root_lb,
                            timed_out=False, **stats)
            if st == "open":
                push(heap, c, key)
    per_obj = closed_min.copy()
    for key, _, dom in heap:
        per_obj = np.minimum(per_obj, dom["lb"])
    verdict = "PROVED" if not heap else "UNKNOWN"
    return dict(verdict=verdict, cex=None, witness_source=None,
                bound=float(np.min(per_obj)), per_obj=per_obj,
                bound_root=root_lb, timed_out=timed_out, **stats)


# ======================================================== entry points

def bab_margin(net, lo, hi, label, time_limit=60.0, attack_x=None):
    """Local robustness by BaB.  ``ROBUST`` iff every leaf's certified margin
    bound is > 0."""
    t0 = time.perf_counter()
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)

    def check(x):
        x = np.clip(np.asarray(x, float), lo, hi)
        return int(net.predict(x[None, :])[0]) != int(label)

    if attack_x is not None and check(attack_x):
        x = np.clip(np.asarray(attack_x, float), lo, hi)
        return dict(verdict="FALSIFIED", cex=x, witness_source="attack",
                    bound=None, bound_root=None, timed_out=False, n_domains=0,
                    n_in_splits=0, n_h_splits=0, max_depth=0)
    js, Cm = AC.margin_objectives(net.widths[-1], label)
    K = len(js)
    r = bab(net, lo, hi, Cm, np.zeros((K, lo.size)), np.zeros(K),
            np.ones(K, bool), check, time_limit=time_limit, t_start=t0)
    r["verdict"] = {"PROVED": "ROBUST"}.get(r["verdict"], r["verdict"])
    r["bound_root"] = (None if r["bound_root"] is None
                       else float(np.min(r["bound_root"])))
    return r


def bab_box(net, lo, hi, funs, b, samp, time_limit=60.0, enc_rel_tol=1e-3):
    """A case-study box query: the property's objectives by BaB; the
    functionals' other ends from the root alpha-CROWN bound."""
    t0 = time.perf_counter()
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    names = [fn[0] for fn in funs]
    # root alpha for every end of every functional (as the alpha stage)
    Cs, As, ds = [], [], []
    for _, au, az, cc in funs:
        Cs += [az, -az]
        As += [au, -au]
        ds += [cc, -cc]
    root = AC.alpha_objectives(net, lo, hi, np.array(Cs), np.array(As),
                               np.array(ds), iters=ROOT_ITERS)
    cert = {nm: [float(root["lb"][2 * i]), float(-root["lb"][2 * i + 1])]
            for i, nm in enumerate(names)}
    rule, thr, tgt = b["rule"], b["threshold"], b["target"]
    fmap = {fn[0]: fn for fn in funs}
    obj = []          # (functional, side (+1 lower end / -1 upper end), shift, strict)
    if rule == "sup_y_lt":
        obj = [("y", -1, thr, True)]
    elif rule == "inf_y_gt":
        obj = [("y", +1, thr, True)]
    elif rule == "abs_y_le":
        obj = [("y", -1, thr, False), ("y", +1, -thr, False)]
    elif rule == "euler_prey_pos":
        obj = [("S0", +1, thr, True)]
    elif rule == "euler_in_T":
        for i in range(len(tgt["lo"])):
            obj += [(f"S{i}", +1, tgt["lo"][i], False),
                    (f"S{i}", -1, tgt["hi"][i], False)]
    elif rule == "enclosure":
        span = samp["y"][1] - samp["y"][0]
        tol = enc_rel_tol * span
        obj = [("y", +1, samp["y"][0] - tol, False),
               ("y", -1, samp["y"][1] + tol, False)]
    else:
        raise KeyError(rule)
    # side +1: f - shift >= / > 0 ; side -1: shift - f >= / > 0
    Cm = np.array([s * fmap[nm][2] for nm, s, _, _ in obj])
    Am = np.array([s * fmap[nm][1] for nm, s, _, _ in obj])
    dm = np.array([s * (fmap[nm][3] - sh) for nm, s, sh, _ in obj])
    strict = np.array([st for _, _, _, st in obj])

    def check(x):
        v = _obj_value(net, np.clip(x, lo, hi), Cm, Am, dm)[0]
        return bool(np.any(np.where(strict, v <= 0.0, v < 0.0)))

    r = bab(net, lo, hi, Cm, Am, dm, strict, check, time_limit=time_limit,
            falsifiable=(rule != "enclosure"), t_start=t0)
    if r["per_obj"] is not None:
        for (nm, s, sh, _), v in zip(obj, r["per_obj"]):
            if not np.isfinite(v):
                continue
            if s > 0:
                cert[nm][0] = max(cert[nm][0], float(v + sh))
            else:
                cert[nm][1] = min(cert[nm][1], float(sh - v))
    return dict(cert={k: tuple(v) for k, v in cert.items()},
                verdict=r["verdict"], timed_out=r["timed_out"],
                n_domains=r["n_domains"],
                cex=(None if r.get("cex") is None
                     else [float(v) for v in r["cex"]]))
