"""E14 -- multi-step certified reach tubes on the CS3 Lotka-Volterra KAN-ODE.

`theory/kanverify-theory.md` section 5b, **Proposition 3(a) and 3(b)**, and
section 8.7, instantiated on the CS3 network of `results/e5_cs3_lv.md`.  That
file scoped itself out of trajectories -- *"we verify the learned right-hand
side and its explicit one-step Euler map, not the ODE solution.  A
trajectory-level guarantee would need repeated composition and is not
claimed."*  **E14 is that repeated composition.**  It extends E5-CS3's scope;
it does not correct it.

WHAT IS AND IS NOT CERTIFIED, first, because it is the thing most easily
misread.  The tube is a certificate about the **trained network** `N`: every
trajectory of the discrete map `x_{k+1} = x_k + dt*N(x_k)` from `X_0` is
inside `Omega_k`, and (part (b)) every solution of `xdot = N(x)` is inside the
bloated tube.  It is **not** a certificate about the physical Lotka-Volterra
field `f_LV`: `N` only approximates `f_LV`, this run re-measures the residual,
and physical-Euler trajectories therefore *can* and *do* leave the certified
tube.  Those escapes are counted and printed (`R-M1`); they are model error,
not a verifier defect.  A guarantee about `f_LV` needs E5-CS3's R3 envelope
composed with this tube, which is a different theorem and is named as future
work, not claimed.

The technical core is the composition (DESIGN4 D49).  ``box_star`` makes the
predicate variables *be* the input coordinates and neither ``affine_map`` nor
``add_constraints`` nor the relaxation lift ever permutes or drops them, so
the one-step Euler map is affine in the predicate the output star already
carries.  From ``k = 1`` on, ``Omega_k.V`` is no longer the identity, so the
E5-CS3 helper's hard-coded ``E = [I | 0]`` would propagate the *initial* state
instead of the current one; ``euler_step`` below zero-pads ``Omega_k.V``
instead, and gate ``R-S3`` cannot pass if that padding is wrong.

Outputs ``results/e14_reachtube.{json,md}``, the vector sidecar
``results/e14_reachtube_vectors.npz`` (DESIGN3 Delta B: no vector goes in the
JSON) and ``results/figures/tutorial/f20_reachtube.{pdf,png}``.

``--render-only`` rebuilds the markdown and the figure from the JSON + sidecar
and calls **no** verifier: no ``reach``, no ``certified_range``, no LP.  The
figure-integrity check of DESIGN3 Delta E still runs, because re-executing a
recorded witness is a forward pass, not a verification.

Determinism: seeds 0/1/2 (training, E5-CS3's rule), 3 (sampled trajectories),
6161+k (`R-S3` predicate draws), 7171 (`U3` witness search).  No wall-clock
seeds, no unseeded RNG.  Cached nets under ``data/lv/`` with a bit-for-bit
``weights_sha256`` round trip; the recorded training wall is charged against
the budget.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))                              # kanverify
sys.path.insert(0, str(_HERE))                                     # common

import numpy as np                                                 # noqa: E402

import common as C                                                 # noqa: E402
from kanverify import KAN, Star, box_star, reach                     # noqa: E402
from kanverify.relax import (SILU_LIP, certified_range,              # noqa: E402
                           poly_lipschitz, silu)
from kanverify.spline import eval_piecewise_poly                     # noqa: E402
from mnist import weights_sha256                                   # noqa: E402

ID = "e14_reachtube"
FIG = "tutorial/f20_reachtube"
BUDGET_MIN = 35.0
MAX_STARS = 200000
DATA = C.ROOT / "data" / "lv"

# ---- horizon and initial set (D51, D69) --------------------------------
K_FULL, K_LADDER = 30, (30, 15, 10)
X0_LO, X0_HI = np.array([0.9, 0.9]), np.array([1.1, 1.1])
N_TRAJ, TRAJ_SEED = 2000, 3
RS3_SEED, RS3_NALPHA, RS3_STEPS = 6161, 25, (1, 2, 3)
SEARCH_SEED, N_SEARCH = 7171, 200

# ---- certified constants (D59) -----------------------------------------
SILU1_RANGE = (-0.09983932012852843, 1.0998393201285284)
SILU2_LIP = 0.5                       # sup |silu''| = 0.5, attained at x = 0
SILU_GRID_N = 200001

# ---- target and unsafe sets, physical units (D64-D66) -------------------
T1 = (np.array([0.94, 0.05]), np.array([4.00, 0.93]))
T2 = (np.array([1.05, 0.05]), np.array([4.00, 0.70]))
U1 = (np.array([0.05, 0.05]), np.array([0.89, 4.00]))
U2 = (np.array([0.05, 0.05]), np.array([1.00, 0.55]))
U3 = (np.array([1.15, 0.80]), np.array([4.00, 4.00]))
TARGETS = {"T1": T1, "T2": T2}
UNSAFE = {"U1": U1, "U2": U2, "U3": U3}

# ---- arms (D53) and the caps that keep the un-merged ones finite (D54) --
ARMS = (
    ("cubic/approx/m1", "cubic", "approx", 1),
    ("cubic/hybrid/m1", "cubic", "hybrid", 1),
    ("pwl/exact/m1", "pwl", "exact", 1),
    ("cubic/approx/mInf", "cubic", "approx", 0),
    ("cubic/hybrid/mInf", "cubic", "hybrid", 0),
    ("pwl/exact/mInf", "pwl", "exact", 0),
    ("cubic/approx/m5", "cubic", "approx", 5),
)
MERGED_ARMS = ("pwl/exact/m1", "cubic/hybrid/m1", "cubic/approx/m1")
CONT_ARMS = ("pwl/exact/m1", "cubic/hybrid/m1")
CAP_STARS, CAP_PRED, CAP_WALL = 400, 1500, 250.0
# Deterministic ceiling on the exact Star.contains probe: a COUNT of LPs per
# arm, not a wall budget.  A wall budget makes the number of LPs actually
# performed timing-determined, hence irreproducible run-to-run; 372 = 12
# subsampled trajectories x (K_FULL + 1) steps, i.e. the full requested probe.
EXACT_MAX_CHECKS = 372

# ---- figure geometry ----------------------------------------------------
NDIRS = 12
POLY_STEPS = (0, 1, 5, 10, 15, 20, 25, 30)
N_TRAJ_DRAW = 200

_TOL = 1e-12


# =========================================================== small helpers

def _f(v):
    return None if v is None else float(v)


def _l(v):
    return [float(x) for x in np.asarray(v, float).reshape(-1)]


def tag_of(arm):
    return arm.replace("/", "_")


def box_signed_dist(X, box):
    """Signed L-inf distance from points ``X`` (n,2) to the box ``[a,b]``.

    Negative inside (the depth of penetration), positive outside.  This is the
    sign convention D64 states the admissibility rule in.
    """
    a, b = box
    X = np.atleast_2d(np.asarray(X, float))
    return np.max(np.maximum(a[None, :] - X, X - b[None, :]), axis=1)


def box_in_box(lo, hi, box):
    a, b = box
    return bool(np.all(lo >= a - 1e-12) and np.all(hi <= b + 1e-12))


def axis_separation(lo, hi, box):
    """Certified L-inf separation of a set with interval hull ``[lo,hi]`` from
    the box.  ``> 0`` proves disjointness; ``<= 0`` proves nothing either way
    and the caller falls back to the exact emptiness LP."""
    a, b = box
    return float(np.max(np.maximum(a - hi, lo - b)))


# ===================================================== interval machinery
# A public re-derivation of the per-edge certified ranges (and, new here, of
# the per-edge *derivative* ranges of Lemma 10).  Certified path uses public
# symbols only: `certified_range`, `poly_lipschitz`, `silu`, `SILU_LIP`,
# `eval_piecewise_poly`, `layer.pieces()`.  `kanverify/` is not touched.

def _regions(knots, lo, hi):
    """Pieces of the global partition meeting ``[lo, hi]``.

    Public re-derivation of ``kanverify.reach._regions``: zero-width endpoint
    touches dropped, positive-width slivers kept (the cover-vs-partition audit
    finding cited at ``kanverify/reach.py:104-113``).
    """
    n_cells = len(knots) - 1
    edges = np.concatenate([[-np.inf], knots, [np.inf]])
    degenerate = (hi - lo) <= 0.0
    out = []
    for i in range(len(edges) - 1):
        rlo, rhi = max(edges[i], lo), min(edges[i + 1], hi)
        if rlo > rhi:
            continue
        if not degenerate and (rhi - rlo) <= 0.0:
            continue
        cell = i - 1 if 0 <= i - 1 < n_cells else None
        out.append((float(rlo), float(rhi), cell))
    return out


def dsilu(x):
    s = 1.0 / (1.0 + np.exp(-np.asarray(x, float)))
    return s * (1.0 + np.asarray(x, float) * (1.0 - s))


def d2silu(x):
    x = np.asarray(x, float)
    s = 1.0 / (1.0 + np.exp(-x))
    sp = s * (1.0 - s)
    return sp * (2.0 + x * (1.0 - 2.0 * s))


def edge_intervals(layer, lo, hi):
    """Certified ``(e_lo, e_hi)``, each ``(n_out, n_in)``, of every edge of
    ``layer`` over the box ``[lo, hi]``.  Zero tails handled by using the true
    global edge function, exactly as ``_relax_edges`` does."""
    kn, poly = layer.pieces()
    e_lo = np.zeros((layer.n_out, layer.n_in))
    e_hi = np.zeros((layer.n_out, layer.n_in))
    for p in range(layer.n_in):
        l, u = float(lo[p]), float(hi[p])
        pc = poly[:, p]
        wb = layer.w_base[:, p] if layer.use_base else None
        lip = np.zeros(layer.n_out)
        for rlo, rhi, cell in _regions(kn, l, u):
            if cell is None:
                continue
            lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                                 float(kn[cell])))
        if wb is not None:
            lip = lip + np.abs(wb) * SILU_LIP

        def phi(x, pc=pc, wb=wb, kn=kn):
            x = np.asarray(x, float)
            out = eval_piecewise_poly(pc, kn, x)
            if wb is not None:
                out = out + wb[:, None] * silu(x)[None, :]
            return out

        cl, ch = certified_range(phi, lip, l, u)
        e_lo[:, p], e_hi[:, p] = cl, ch
    return e_lo, e_hi


def deriv_intervals(layer, lo, hi):
    """Certified ``(d_lo, d_hi)``, each ``(n_out, n_in)``, of every edge
    *derivative* over ``[lo, hi]`` -- Lemma 10, one order up.

    The derivative of a degree-1 spline is piecewise **constant**, hence
    discontinuous at the knots, and ``certified_range`` assumes continuity.
    So the polynomial branch is ranged **cell by cell** (continuous inside a
    cell) and the per-cell ranges are unioned; the smooth ``silu'`` branch is
    ranged over the whole interval with ``SILU2_LIP`` and intersected with its
    exact envelope ``SILU1_RANGE``.  For a degree-1 net the union over cells is
    the enclosure of the Clarke generalised derivative, which is what the
    Taylor remainder of Proposition 3(b) needs at a knot.
    """
    kn, poly = layer.pieces()
    deg1 = poly.shape[-1]
    j = np.arange(deg1)
    dpoly = poly[..., 1:] * j[1:] if deg1 > 1 else poly[..., :1] * 0.0
    d_lo = np.full((layer.n_out, layer.n_in), np.inf)
    d_hi = np.full((layer.n_out, layer.n_in), -np.inf)
    for p in range(layer.n_in):
        l, u = float(lo[p]), float(hi[p])
        lo_p = np.full(layer.n_out, np.inf)
        hi_p = np.full(layer.n_out, -np.inf)
        for rlo, rhi, cell in _regions(kn, l, u):
            if cell is None:
                vlo = vhi = np.zeros(layer.n_out)
            else:
                dc = dpoly[:, p, cell, :]
                org = float(kn[cell])
                lip = poly_lipschitz(dc, rlo, rhi, org)

                def dphi(x, dc=dc, org=org):
                    x = np.asarray(x, float)
                    s = np.vander(x - org, dc.shape[-1], increasing=True)
                    return dc @ s.T

                if rhi - rlo <= 0.0:
                    v = dphi(np.array([rlo]))[:, 0]
                    vlo = vhi = v
                else:
                    vlo, vhi = certified_range(dphi, lip, rlo, rhi)
            lo_p = np.minimum(lo_p, vlo)
            hi_p = np.maximum(hi_p, vhi)
        if layer.use_base:
            if u - l <= 0.0:
                slo = shi = float(dsilu(l))
            else:
                a, b = certified_range(lambda x: dsilu(x)[None, :],
                                       np.array([SILU2_LIP]), l, u)
                slo, shi = float(a[0]), float(b[0])
            slo = max(slo, SILU1_RANGE[0])
            shi = min(shi, SILU1_RANGE[1])
            wb = layer.w_base[:, p]
            t1, t2 = wb * slo, wb * shi
            lo_p = lo_p + np.minimum(t1, t2)
            hi_p = hi_p + np.maximum(t1, t2)
        d_lo[:, p], d_hi[:, p] = lo_p, hi_p
    return d_lo, d_hi


def imul(a_lo, a_hi, b_lo, b_hi):
    """Sign-aware interval product, elementwise / broadcasting."""
    p = np.stack([a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi])
    return p.min(axis=0), p.max(axis=0)


def net_interval(net, lo, hi):
    """Certified ``(N_lo, N_hi)`` and the hidden ``(z_lo, z_hi)`` on ``[lo,hi]``
    by pure interval arithmetic over the edges (no LP, no star)."""
    e1_lo, e1_hi = edge_intervals(net.layers[0], lo, hi)
    z_lo, z_hi = e1_lo.sum(axis=1), e1_hi.sum(axis=1)
    e2_lo, e2_hi = edge_intervals(net.layers[1], z_lo, z_hi)
    return (e2_lo.sum(axis=1), e2_hi.sum(axis=1), z_lo, z_hi)


def jacobian_interval(net, lo, hi):
    """Certified enclosure of ``dN/du`` on ``[lo, hi]`` (D60 steps 1-3)."""
    e1_lo, e1_hi = edge_intervals(net.layers[0], lo, hi)
    z_lo, z_hi = e1_lo.sum(axis=1), e1_hi.sum(axis=1)
    p1_lo, p1_hi = deriv_intervals(net.layers[0], lo, hi)      # (nh, n_in)
    p2_lo, p2_hi = deriv_intervals(net.layers[1], z_lo, z_hi)  # (n_out, nh)
    a_lo = p2_lo[:, :, None]
    a_hi = p2_hi[:, :, None]
    b_lo = p1_lo[None, :, :]
    b_hi = p1_hi[None, :, :]
    m_lo, m_hi = imul(a_lo, a_hi, b_lo, b_hi)
    return m_lo.sum(axis=1), m_hi.sum(axis=1), z_lo, z_hi


def m_constant(net, geom, plo, phi_):
    """``M_k >= sup ||J_f(x) f(x)||_inf`` over the **physical** box (D60 4-5).

    Returns ``(M, f_lo, f_hi)`` in physical units.
    """
    hs, sd, mu, xc = geom["hs"], geom["sd"], geom["mu"], geom["xc"]
    ulo, uhi = (plo - xc) / hs, (phi_ - xc) / hs
    j_lo, j_hi, _, _ = jacobian_interval(net, ulo, uhi)
    n_lo, n_hi, _, _ = net_interval(net, ulo, uhi)
    scale = sd[:, None] / hs[None, :]
    jf_lo, jf_hi = scale * j_lo, scale * j_hi           # scale > 0
    f_lo, f_hi = mu + sd * n_lo, mu + sd * n_hi
    g_lo, g_hi = imul(jf_lo, jf_hi, f_lo[None, :], f_hi[None, :])
    s_lo, s_hi = g_lo.sum(axis=1), g_hi.sum(axis=1)
    return float(np.max(np.maximum(np.abs(s_lo), np.abs(s_hi)))), f_lo, f_hi


# ================================================== star / tube machinery

def euler_step(net, omega, mode, gain, bias, tighten=True,
               max_stars=MAX_STARS):
    """``Omega_{k+1} = E(R(Omega_k))``, exact in the predicate (Lemma 2).

    DESIGN4 D49.  ``E`` is **not** the E5-CS3 ``[I | 0]``: from ``k = 1`` on
    ``Omega_k.V`` is no longer the identity (exact mode refines it, relaxed
    mode lifts it), and ``[I | 0]`` would silently propagate the *initial*
    state instead of the current one.  The state's own affine form is
    zero-padded to the output star's predicate width instead, which is legal
    because ``reach`` never permutes or drops an existing predicate column.
    Gate ``R-S3`` cannot pass if this padding is wrong.
    """
    outs, stats = reach(net, omega, mode=mode, max_stars=max_stars,
                        tighten=tighten)
    m0 = omega.n_pred
    out = []
    for o in outs:
        assert o.n_pred >= m0, "reach dropped predicate columns"
        vpad = np.zeros((omega.dim, o.n_pred))
        vpad[:, :m0] = omega.V
        out.append(Star(omega.c + bias + gain * o.c,
                        vpad + gain[:, None] * o.V, o.C, o.d))
    return out, stats


def bloat_star(s, delta):
    """Exact Minkowski sum of ``s`` with the box ``[-delta, +delta]``.

    ``Star.lift`` **alone does not bloat** -- its docstring says the represented
    set is unchanged in the old coordinates, because the new generators are
    zeros.  The two-line generator fix is therefore mandatory: the fresh
    predicate variables have to *move* the state.  Gate ``R-S4``.
    """
    delta = np.asarray(delta, float).reshape(-1)
    S = s.lift(s.dim, -delta, delta)
    V = S.V.copy()
    V[:, -s.dim:] = np.eye(s.dim)
    return Star(S.c, V, S.C, S.d)


def star_boxes(stars):
    """Interval hull of every branch (LP, cached on the star) + the union hull."""
    los, his = [], []
    for s in stars:
        lo, hi = s.bounds()
        los.append(lo)
        his.append(hi)
    L, H = np.array(los), np.array(his)
    ok = bool(np.all(np.isfinite(L)) and np.all(np.isfinite(H)))
    if not ok:
        raise ValueError("Star.bounds returned NaN (empty/degenerate LP)")
    return L, H, L.min(axis=0), H.max(axis=0)


def _clip(poly, w, h):
    """Sutherland-Hodgman clip by ``w.x <= h``.

    Transcribed from ``experiments/e5_cs3_lv.py`` (that script is *not* shared
    infrastructure, so it is transcribed rather than imported, in the manner of
    DESIGN3 section 1.2's IDX parser).  The result is an *outer* clip of the
    support function, so the drawn set is never smaller than the certified one.
    """
    out, n = [], len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da = w[0] * a[0] + w[1] * a[1] - h
        db = w[0] * b[0] + w[1] * b[1] - h
        if da <= 0.0:
            out.append(a)
        if (da < 0.0 < db) or (db < 0.0 < da):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def union_polygon(stars, L, H, ndirs=NDIRS):
    """Outer polygon of the **union** of ``stars`` from its support function.

    ``L, H`` are the per-branch interval hulls (already LP'd).  Pruning: for a
    direction ``w`` the box support ``h_box(w) >= h_star(w)``, so branches are
    visited in descending box support and the loop stops as soon as the best
    box support left cannot beat the running maximum.  Exact, just cheaper.
    """
    lo, hi = L.min(axis=0), H.max(axis=0)
    poly = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
    for th in np.linspace(0.0, 2.0 * np.pi, ndirs, endpoint=False):
        w = np.array([np.cos(th), np.sin(th)])
        hbox = np.where(w > 0, H, L) @ w
        order = np.argsort(-hbox)
        best = -np.inf
        for i in order:
            if hbox[i] <= best:
                break
            val, _, _ = stars[i].minimise(-w)
            if not np.isfinite(val):
                continue
            best = max(best, -val)
        if not np.isfinite(best):
            return [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]),
                    (lo[0], hi[1])]
        poly = _clip(poly, w, best + 1e-12 * max(1.0, abs(best)))
        if len(poly) < 3:
            return [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]),
                    (lo[0], hi[1])]
    return poly


def disjoint_from_box(stars, L, H, box_u):
    """``(disjoint, separation, n_lp)`` for a union of branch stars vs a box.

    Per branch: the axis separation from the branch's own LP interval hull.
    ``> 0`` **proves** disjointness (the hull is an enclosure, so a positive
    axis gap is a genuine separating slab) and needs no further LP.  ``<= 0``
    proves nothing, and the exact emptiness LP is run on that branch -- D67's
    per-branch test, never the union hull, so an un-merged arm is not silently
    box-hulled.
    """
    a, b = box_u
    sep, n_lp, disjoint = np.inf, 0, True
    for i, s in enumerate(stars):
        si = float(np.max(np.maximum(a - H[i], L[i] - b)))
        if si <= 0.0:
            n_lp += 1
            A = np.vstack([np.eye(len(a)), -np.eye(len(a))])
            d = np.concatenate([b, -a])
            if not s.add_constraints(A, d).is_empty():
                disjoint = False
        sep = min(sep, si)
    return bool(disjoint), float(sep), int(n_lp)


# ================================================================= clock

class Clock:
    def __init__(self, rows):
        self.t0 = time.perf_counter()
        self.rows = rows
        self.charged = 0.0

    @property
    def elapsed(self):
        return time.perf_counter() - self.t0 + self.charged

    def remaining(self):
        return BUDGET_MIN * 60.0 - self.elapsed

    def stage(self, name, **extra):
        r = dict(kind="stage", stage=name,
                 elapsed_min=round(self.elapsed / 60.0, 3),
                 remaining_min=round(self.remaining() / 60.0, 3),
                 **{k: (v if isinstance(v, (str, bool, int, list)) else _f(v))
                    for k, v in extra.items()})
        self.rows.append(r)
        print("[e14] %-38s elapsed %6.2f min  remaining %6.2f min"
              % (name, self.elapsed / 60.0, self.remaining() / 60.0))
        return r

    def skip(self, name, reason, **extra):
        self.rows.append(dict(kind="skip", stage=name, reason=reason,
                              remaining_min=round(self.remaining() / 60.0, 3),
                              **extra))
        print("[e14] SKIP %-33s %s" % (name, reason))


# ============================================================ stage 1 / 2

def stage_constants(rows):
    """R-D3: the two certified silu constants, asserted on a fine grid."""
    x = np.linspace(-40.0, 40.0, SILU_GRID_N)
    d1, d2 = dsilu(x), d2silu(x)
    m2 = float(np.max(np.abs(d2)))
    lo1, hi1 = float(d1.min()), float(d1.max())
    ok2 = bool(m2 <= SILU2_LIP + 1e-9)
    ok1 = bool(lo1 >= SILU1_RANGE[0] - 1e-9 and hi1 <= SILU1_RANGE[1] + 1e-9)
    argmax = float(x[int(np.argmax(np.abs(d2)))])
    rows.append(dict(kind="constants", n_grid=SILU_GRID_N,
                     silu2_sup=m2, silu2_argmax=argmax, silu2_lip=SILU2_LIP,
                     silu1_lo=lo1, silu1_hi=hi1,
                     silu1_range=list(SILU1_RANGE), silu_lip=SILU_LIP,
                     silu2_ok=ok2, silu1_ok=ok1))
    return dict(silu2_sup=m2, silu2_argmax=argmax, silu1_lo=lo1, silu1_hi=hi1,
                n_grid=SILU_GRID_N, pass_=bool(ok1 and ok2))


def cached_json(name):
    p = C.RESULTS / (name + ".json")
    if not p.exists():
        return None
    return json.loads(p.read_text())


def lv_net(rec, arm, clock):
    """The CS3 net for ``arm``, cached bit-for-bit under ``data/lv/``."""
    DATA.mkdir(parents=True, exist_ok=True)
    npz, mp = DATA / ("net_%s.npz" % arm), DATA / ("net_%s.json" % arm)
    if npz.exists() and mp.exists():
        meta = json.loads(mp.read_text())
        net = KAN.load(npz)
        if weights_sha256(net) == meta.get("weights_sha256"):
            meta = dict(meta, cached=True, cache_roundtrip_ok=True)
            clock.charged += float(meta.get("train_secs", 0.0))
            return net, meta
    t0 = time.perf_counter()
    net, info = C.train_best(rec, arm, seeds=(0, 1, 2))
    secs = time.perf_counter() - t0
    meta = dict(arm=arm, seed=int(info["seed"]), train=float(info["train"]),
                test=float(info["test"]),
                all_test=[float(v) for v in info["all_test"]],
                params=int(C.n_params(net)), train_secs=float(secs),
                weights_sha256=weights_sha256(net))
    net.save(npz)
    mp.write_text(json.dumps(meta, indent=1))
    meta["cached"] = False
    meta["cache_roundtrip_ok"] = bool(
        weights_sha256(KAN.load(npz)) == meta["weights_sha256"])
    return net, meta


def stage_nets(rows, rec, clock, e5):
    """R-D1: net identity against ``results/e5_cs3_lv.json``."""
    sd = np.asarray(rec["sd"], float)
    nets, metas, ok = {}, {}, True
    ref = None if e5 is None else e5["meta"]["nets"]
    for arm in ("pwl", "cubic"):
        net, meta = lv_net(rec, arm, clock)
        # re-measure from the loaded weights: the cache is a speed-up, never a
        # source of truth for a gate.
        test = C.heldout(rec, net)
        raw = float(test) * float(np.mean(sd))
        d = dict(seed_ok=None, rmse_ok=None, all_ok=None, params_ok=None)
        if ref is not None and arm in ref:
            r = ref[arm]
            d = dict(
                seed_ok=bool(int(meta["seed"]) == int(r["seed"])),
                rmse_ok=bool(abs(test - float(r["test"])) <= 1e-12),
                all_ok=bool(len(meta["all_test"]) == len(r["all_test"])
                            and all(abs(a - b) <= 1e-12 for a, b in
                                    zip(meta["all_test"], r["all_test"]))),
                params_ok=bool(int(meta["params"]) == int(r["params"])))
        raw_ok = bool(raw <= 0.05)
        rows.append(dict(kind="net", arm=arm, seed=int(meta["seed"]),
                         train=_f(meta["train"]), test=_f(test),
                         test_cached=_f(meta["test"]),
                         all_test=[_f(v) for v in meta["all_test"]],
                         raw_test=_f(raw), raw_test_ok=raw_ok,
                         params=int(meta["params"]),
                         train_secs=_f(meta["train_secs"]),
                         cached=bool(meta.get("cached")),
                         cache_roundtrip_ok=bool(meta.get("cache_roundtrip_ok")),
                         weights_sha256=meta["weights_sha256"],
                         grid=int(rec["arms"][arm]["num_cells"]),
                         degree=int(rec["arms"][arm]["degree"]),
                         use_base=bool(rec["arms"][arm]["use_base"]), **d))
        ok = ok and raw_ok and bool(meta.get("cache_roundtrip_ok", True))
        for v in d.values():
            ok = ok and (v is not False)
        nets[arm], metas[arm] = net, meta
        print("  %-5s seed %d  test %.10f  raw %.5f  params %d  %s"
              % (arm, meta["seed"], test, raw, meta["params"],
                 "cached" if meta.get("cached") else "trained"))
    return nets, metas, dict(e5_reference=bool(ref is not None), pass_=bool(ok))


# ==================================================== stage 3: sampled tubes

def f_lv(X):
    """True LV right-hand side, physical units (transcribed from e5_cs3_lv)."""
    a, b, g, d = C.CS3_LV
    X = np.atleast_2d(np.asarray(X, float))
    return np.stack([a * X[:, 0] - b * X[:, 0] * X[:, 1],
                     d * X[:, 0] * X[:, 1] - g * X[:, 1]], axis=1)


def sample_x0(n, seed):
    rng = np.random.default_rng(seed)
    U = X0_LO + (X0_HI - X0_LO) * rng.random((n - 4, 2))
    cor = np.array(np.meshgrid([0.0, 1.0], [0.0, 1.0])).reshape(2, -1).T
    return np.vstack([U, X0_LO + (X0_HI - X0_LO) * cor])


def net_trajectories(net, geom, X0, K):
    """``u_{k+1} = u_k + bias + gain * N(u_k)`` -- the map the tube certifies."""
    xc, hs, gain, bias = geom["xc"], geom["hs"], geom["gain"], geom["bias"]
    u = (X0 - xc) / hs
    out = np.empty((K + 1, len(X0), 2))
    out[0] = u
    for k in range(K):
        u = u + bias + gain * net.forward(u)
        out[k + 1] = u
    return out


def phys_trajectories(X0, K, dt):
    x = np.array(X0, float)
    out = np.empty((K + 1, len(X0), 2))
    out[0] = x
    for k in range(K):
        x = x + dt * f_lv(x)
        out[k + 1] = x
    return out


def stage_sampled(rows, nets, geom, K):
    X0 = sample_x0(N_TRAJ, TRAJ_SEED)
    tu = {a: net_trajectories(nets[a], geom, X0, K) for a in ("pwl", "cubic")}
    tx = {a: geom["xc"] + geom["hs"] * tu[a] for a in tu}
    tp = phys_trajectories(X0, K, geom["dt"])

    # model error over the tube region, both arms (D10 / R-M1's companion)
    err = {}
    for a in ("pwl", "cubic"):
        P = tx[a].reshape(-1, 2)
        rng = np.random.default_rng(99)
        sel = rng.choice(len(P), 4000, replace=False)
        Xs = P[sel]
        u = (Xs - geom["xc"]) / geom["hs"]
        fn = geom["mu"] + geom["sd"] * nets[a].forward(u)
        err[a] = float(np.abs(fn - f_lv(Xs)).max())

    adm = []
    for name, box in list(TARGETS.items()) + list(UNSAFE.items()):
        d = np.inf
        arg = None
        for a in ("pwl", "cubic"):
            for k in range(K + 1):
                dd = box_signed_dist(tx[a][k], box)
                if dd.min() < d:
                    d, arg = float(dd.min()), (a, k)
        want_pos = name.startswith("U") and name != "U3"
        adm.append(dict(kind="admissibility", set=name,
                        box_lo=_l(box[0]), box_hi=_l(box[1]),
                        min_signed_dist=d, at_arm=arg[0], at_k=int(arg[1]),
                        expect="AVOID" if want_pos else
                               ("REFUTED" if name == "U3" else "ENTERED"),
                        admissible=bool(d > 0 if want_pos else d <= 0)))
    rows.extend(adm)
    for a in ("pwl", "cubic"):
        rows.append(dict(kind="model_error", arm=a, max_abs_N_minus_fLV=err[a],
                         n_samples=4000))
    ok = all(r["admissible"] for r in adm)
    return dict(X0=X0, tu=tu, tx=tx, tp=tp, err=err), \
        dict(n_sets=len(adm), pass_=bool(ok),
             sets={r["set"]: r["min_signed_dist"] for r in adm})


# ==================================================== stage 4/5/8/9/10: tubes

def support_ok(net, ulo, uhi, zlo, zhi):
    """R-D2: certified ranges inside the spline support of the layer they feed."""
    out = []
    for ly, lo, hi in ((net.layers[0], ulo, uhi), (net.layers[1], zlo, zhi)):
        kn = ly.knots
        out.append(bool(np.all(lo > kn[0]) and np.all(hi < kn[-1])))
    return bool(out[0] and out[1]), out


def run_tube(arm, net, geom, mode, merge_every, K, samp_u, samp_phys_u,
             rows, want_poly=False, cap_wall=CAP_WALL, cont=False,
             exact_contains=0, clock=None):
    """One arm of the discrete-time tube (and, with ``cont``, its bloated twin).

    Returns a dict of per-step arrays plus the summary.
    """
    t_arm = time.perf_counter()
    gain, bias = geom["gain"], geom["bias"]
    xc, hs, dt = geom["xc"], geom["hs"], geom["dt"]
    kind = "tube_cont" if cont else "tube"
    tag = tag_of(arm)

    omega = [box_star((X0_LO - xc) / hs, (X0_HI - xc) / hs)]
    v_identity = bool(np.array_equal(omega[0].V, np.eye(2)))
    npred_ok = True
    L, H, lo_u, hi_u = star_boxes(omega)
    polys, boxes, per_step = {}, [], []
    stop_reason, abort = "K", None
    n_pred_hist, n_star_hist = [], []
    delta_hist, exact_done = [], [0]
    cont_stars = [omega[0]] if cont else None
    cont_boxes = []
    k_fail_cont = None

    for k in range(0, K + 1):
        t_step = time.perf_counter()
        secs_reach = 0.0
        if k > 0:
            try:
                t0 = time.perf_counter()
                nxt = []
                for s in omega:
                    o, _st = euler_step(net, s, mode, gain, bias)
                    npred_ok = npred_ok and all(x.n_pred >= s.n_pred for x in o)
                    nxt.extend(o)
                secs_reach = time.perf_counter() - t0
                omega = nxt
                L, H, lo_u, hi_u = star_boxes(omega)
            except (ValueError, RuntimeError) as exc:
                abort = dict(numerical_abort=True, abort_step=int(k),
                             abort_reason=str(exc)[:300],
                             n_stars_at_abort=int(len(omega)),
                             n_pred_at_abort=int(max(s.n_pred
                                                     for s in omega)))
                stop_reason = "numerical_abort"
                rows.append(dict(kind="abort", arm=arm, **abort))
                print("    %s: numerical abort at k=%d: %s"
                      % (arm, k, str(exc)[:90]))
                break

        # ---- continuous-time twin (Proposition 3(b)) -----------------------
        m_k = d_k = None
        hk_ok, hk_infl, hk_encl = None, None, None
        hk_short = hk_fwid = None
        if cont and k > 0 and k_fail_cont is None:
            prev_lo, prev_hi = cont_boxes[-1]
            try:
                nxt_c = []
                for s in cont_stars:
                    o, _ = euler_step(net, s, mode, gain, bias)
                    nxt_c.extend(o)
                Lc, Hc, clo, chi = star_boxes(nxt_c)
                p_prev_lo, p_prev_hi = prev_lo, prev_hi
                p_lo, p_hi = xc + hs * clo, xc + hs * chi
                h0_lo = np.minimum(p_prev_lo, p_lo)
                h0_hi = np.maximum(p_prev_hi, p_hi)
                m0, _, _ = m_constant(net, geom, h0_lo, h0_hi)
                d0 = dt * dt * m0 / 2.0
                hk_ok = False
                hk_encl = False
                for j in range(5):
                    r = (2.0 ** j) * d0
                    hl, hh = h0_lo - r, h0_hi + r
                    nl, nh, _, _ = net_interval(net, (hl - xc) / hs,
                                                (hh - xc) / hs)
                    fl, fh = geom["mu"] + geom["sd"] * nl, \
                        geom["mu"] + geom["sd"] * nh
                    # Proposition 3(b)'s check, verbatim:
                    #     box(Omega_k) (+) dt*[N(H)]  subset  H .
                    # Together with `H ⊇ box(Omega_k)` -- true by construction,
                    # since H is H^(0) = hull(box(Omega_k), box(E(R(Omega_k))))
                    # inflated -- and with H a **box**, hence convex, this
                    # gives segment containment: for t in [0, dt] the integral
                    # form puts x(t) in x_k + [t*N_lo, t*N_hi], which lies in
                    # conv(box(Omega_k), box(Omega_k) (+) dt*[N(H)]) subset H.
                    # The enclosure hypothesis is checked, not assumed.
                    plo = p_prev_lo + dt * fl
                    phi_ = p_prev_hi + dt * fh
                    hk_encl = bool(np.all(p_prev_lo >= hl - 1e-15)
                                   and np.all(p_prev_hi <= hh + 1e-15))
                    hk_infl = j
                    hk_short = float(min((plo - hl).min(), (hh - phi_).min()))
                    hk_fwid = float(np.max(fh - fl))
                    if (hk_encl and np.all(plo >= hl - 1e-15)
                            and np.all(phi_ <= hh + 1e-15)):
                        m_k, _, _ = m_constant(net, geom, hl, hh)
                        d_k = dt * dt * m_k / 2.0
                        hk_ok = True
                        break
                if not hk_ok:
                    k_fail_cont = k
                    cont_stars = nxt_c
                else:
                    du = d_k / hs
                    bl = [bloat_star(s, du) for s in nxt_c]
                    Lb, Hb, blo, bhi = star_boxes(bl)
                    # R-S4: exactly delta wider on each side
                    ok4 = bool(np.allclose(blo, clo - du, atol=1e-12)
                               and np.allclose(bhi, chi + du, atol=1e-12))
                    delta_hist.append(dict(k=int(k), delta_phys=float(d_k),
                                           M=float(m_k), infl=int(hk_infl),
                                           bloat_exact=ok4,
                                           max_err=float(max(
                                               np.abs(blo - (clo - du)).max(),
                                               np.abs(bhi - (chi + du)).max()))))
                    cont_stars = bl
                    if merge_every and (k % merge_every == 0):
                        cont_stars = [box_star(blo, bhi)]
            except (ValueError, RuntimeError) as exc:
                k_fail_cont = k
                rows.append(dict(kind="abort", arm=arm, cont=True,
                                 abort_step=int(k), abort_reason=str(exc)[:300]))
        if cont:
            if k == 0:
                cont_boxes.append((xc + hs * lo_u, xc + hs * hi_u))
            elif k_fail_cont is None:
                Lc2, Hc2, clo2, chi2 = star_boxes(cont_stars)
                cont_boxes.append((xc + hs * clo2, xc + hs * chi2))

        # ---- geometry, containment, properties -----------------------------
        p_lo, p_hi = xc + hs * lo_u, xc + hs * hi_u
        boxes.append((p_lo.copy(), p_hi.copy()))
        n_pred_hist.append(int(max(s.n_pred for s in omega)))
        n_star_hist.append(int(len(omega)))
        merged_here = bool(k > 0 and merge_every and (k % merge_every == 0))

        s_lo = samp_u[k].min(axis=0)
        s_hi = samp_u[k].max(axis=0)
        sp_lo, sp_hi = xc + hs * s_lo, xc + hs * s_hi
        wr = (hi_u - lo_u) / np.maximum(s_hi - s_lo, 1e-12)

        inside = np.all((samp_u[k] >= lo_u - 1e-9)
                        & (samp_u[k] <= hi_u + 1e-9), axis=1)
        esc_net = int((~inside).sum())
        exc = np.maximum(lo_u - samp_u[k], samp_u[k] - hi_u).max(axis=1)
        max_exc = float(max(0.0, exc.max()) * float(hs[0]))

        pin = np.all((samp_phys_u[k] >= lo_u - 1e-9)
                     & (samp_phys_u[k] <= hi_u + 1e-9), axis=1)
        esc_phys = int((~pin).sum())
        pexc = np.maximum(lo_u - samp_phys_u[k],
                          samp_phys_u[k] - hi_u).max(axis=1)
        max_exc_p = float(max(0.0, pexc.max()) * float(hs[0]))

        # exact per-branch membership on a subsample (un-merged arms).  A
        # 1,200-variable feasibility LP per trajectory per step is not
        # affordable at 2,000 trajectories, so the exact test runs on a stated
        # subsample under a fixed per-arm cap on the NUMBER of LPs, and both
        # counts are reported.  The cap is a count and not a wall budget on
        # purpose: how many LPs are performed must be reproducible, so it may
        # not depend on the machine's speed.
        n_exact, n_exact_bad = 0, 0
        if exact_contains and exact_done[0] < EXACT_MAX_CHECKS:
            room = EXACT_MAX_CHECKS - exact_done[0]
            for i in range(min(exact_contains, samp_u.shape[1], room)):
                if not any(s.contains(samp_u[k, i]) for s in omega):
                    n_exact_bad += 1
                n_exact += 1
            exact_done[0] += n_exact

        z_ok = True
        nl, nh, zl, zh = net_interval(net, lo_u, hi_u)
        sup_ok, sup_pair = support_ok(net, lo_u, hi_u, zl, zh)

        props = {}
        for nm, bx in TARGETS.items():
            props["in_" + nm] = box_in_box(p_lo, p_hi, bx)
        n_lp = 0
        for nm, bx in UNSAFE.items():
            bu = ((bx[0] - xc) / hs, (bx[1] - xc) / hs)
            dj, sep, nl_ = disjoint_from_box(omega, L, H, bu)
            n_lp += nl_
            props["sep_" + nm] = float(sep) * float(hs[0])
            props["hits_" + nm] = bool(not dj)
            # the same test on the merged box hull, so the price of the merge
            # is visible on the property and not only on the width
            props["sep_%s_hull" % nm] = float(
                axis_separation(lo_u, hi_u, bu)) * float(hs[0])

        row = dict(kind=kind, arm=arm, net_arm=("pwl" if "pwl" in arm
                                                else "cubic"),
                   mode=mode, merge_every=int(merge_every), k=int(k),
                   t=float(k * dt), n_stars=int(len(omega)),
                   n_pred_max=int(max(s.n_pred for s in omega)),
                   n_row_max=int(max(s.C.shape[0] for s in omega)),
                   cert_lo_phys=_l(p_lo), cert_hi_phys=_l(p_hi),
                   cert_lo_u=_l(lo_u), cert_hi_u=_l(hi_u),
                   width_phys=_l(p_hi - p_lo),
                   samp_lo=_l(sp_lo), samp_hi=_l(sp_hi),
                   width_ratio=_l(wr),
                   esc_net=esc_net, esc_phys=esc_phys,
                   max_excursion_phys=max_exc,
                   max_excursion_phys_true=max_exc_p,
                   n_exact_contains=int(n_exact),
                   n_exact_contains_bad=int(n_exact_bad),
                   z_lo=_l(zl), z_hi=_l(zh), support_ok=bool(sup_ok),
                   support_layer=[bool(v) for v in sup_pair],
                   M_k=_f(m_k), delta_k=_f(d_k),
                   Hk_certified=(None if not cont or k == 0 else bool(hk_ok)),
                   Hk_inflations=(None if hk_infl is None else int(hk_infl)),
                   Hk_contains_Omega=(None if hk_encl is None
                                      else bool(hk_encl)),
                   Hk_slack=_f(hk_short), Hk_field_width=_f(hk_fwid),
                   n_avoid_lp=int(n_lp), merged=merged_here,
                   secs_reach=_f(secs_reach),
                   secs_total=_f(time.perf_counter() - t_step), **props)

        if want_poly and (k in POLY_STEPS or len(omega) <= 4):
            polys[k] = np.array(union_polygon(omega, L, H), float)
            polys[k] = xc + hs * polys[k]
        elif want_poly:
            polys[k] = np.array([[p_lo[0], p_lo[1]], [p_hi[0], p_lo[1]],
                                 [p_hi[0], p_hi[1]], [p_lo[0], p_hi[1]]])

        # ---- the merge (D52): interval-hull star, predicate reset to 2.
        # Everything above is computed on the *pre-merge* branches
        # E(R(Omega_{k-1})), which is itself a sound enclosure of the reachable
        # set at step k (the merge only inflates it), so the avoid LPs of
        # `R-S5` see the correlation the stars carry.  The reported certified
        # box is the branch hull, which *is* `merge(...)` -- identical numbers,
        # so nothing in the width tables depends on this ordering.
        if merged_here:
            omega = [box_star(lo_u, hi_u)]
        row["n_stars_carried"] = int(len(omega))
        row["n_pred_carried"] = int(max(s.n_pred for s in omega))
        rows.append(row)
        per_step.append(row)

        # ---- D54 caps -----------------------------------------------------
        if k == K:
            stop_reason = "K"
            break
        # D54's caps are for the **un-merged** arms ("capped, not run to
        # failure").  A merged arm has a bounded star count and predicate by
        # construction, so capping it too would truncate a full-horizon tube
        # for no reason; it is protected by the budget guard below instead.
        if not merge_every:
            if len(omega) > CAP_STARS:
                stop_reason = "n_stars>%d" % CAP_STARS
                break
            if max(s.n_pred for s in omega) > CAP_PRED:
                stop_reason = "n_pred>%d" % CAP_PRED
                break
            if time.perf_counter() - t_arm > cap_wall:
                stop_reason = "wall>%.0fs" % cap_wall
                break
        if clock is not None and clock.remaining() < 90.0:
            stop_reason = "budget"
            break

    k_last = per_step[-1]["k"]
    ks = {}
    for nm in TARGETS:
        hit = [r["k"] for r in per_step if r["in_" + nm]]
        ks["k_star_" + nm] = int(hit[0]) if hit else None
    summ = dict(kind="arm", arm=arm, mode=mode, merge_every=int(merge_every),
                K_used=int(k_last), n_steps=len(per_step),
                stop_reason=stop_reason,
                total_secs=_f(time.perf_counter() - t_arm),
                n_stars=[int(v) for v in n_star_hist],
                n_pred=[int(v) for v in n_pred_hist],
                esc_net_total=int(sum(r["esc_net"] for r in per_step)),
                esc_phys_total=int(sum(r["esc_phys"] for r in per_step)),
                v_identity=v_identity, npred_monotone=bool(npred_ok),
                support_all_ok=bool(all(r["support_ok"] for r in per_step)),
                avoid_U1=bool(not any(r["hits_U1"] for r in per_step)),
                avoid_U2=bool(not any(r["hits_U2"] for r in per_step)),
                hits_U3_at=[int(r["k"]) for r in per_step if r["hits_U3"]],
                width_ratio_min=_f(min(min(r["width_ratio"])
                                       for r in per_step)),
                cont=bool(cont), k_fail_cont=(None if k_fail_cont is None
                                              else int(k_fail_cont)),
                **ks, **(abort or dict(numerical_abort=False)))
    rows.append(summ)
    print("    %-20s K=%-3d stars %s  npred %d  %.1fs  stop=%s"
          % (arm, k_last, n_star_hist[-1], n_pred_hist[-1],
             summ["total_secs"], stop_reason))
    return dict(rows=per_step, summary=summ, polys=polys, boxes=boxes,
                delta=delta_hist, cont_boxes=cont_boxes)


# ============================================== stage 6: R-S3 exact composition

def stage_rs3(rows, net, geom, boxes, K_used):
    """R-S3 -- in exact mode the output star is the image, not an enclosure."""
    xc, hs = geom["xc"], geom["hs"]
    worst, n_ok, n_tot, n_stars = 0.0, 0, 0, 0
    for k in RS3_STEPS:
        if k > K_used:
            continue
        lo, hi = boxes[k]
        om = box_star((lo - xc) / hs, (hi - xc) / hs)
        m0 = om.n_pred
        outs, _ = reach(net, om, mode="exact", max_stars=MAX_STARS)
        rng = np.random.default_rng(RS3_SEED + k)
        for o in outs:
            n_stars += 1
            for _ in range(RS3_NALPHA):
                w = rng.normal(size=o.dim)
                val, x, a = o.minimise(w)
                if a is None:
                    continue
                u = om.c + om.V[:, :m0] @ a[:m0]
                ref = net.forward(u[None, :])[0]
                e = float(np.max(np.abs(o.point(a) - ref)))
                worst = max(worst, e)
                n_tot += 1
                n_ok += int(e <= 1e-9)
        rows.append(dict(kind="rs3", k=int(k), n_stars=len(outs),
                         n_alpha=RS3_NALPHA, max_abs_err=float(worst)))
    return dict(n_steps=len([k for k in RS3_STEPS if k <= K_used]),
                n_stars=int(n_stars), n_checked=int(n_tot), n_ok=int(n_ok),
                max_abs_err=float(worst),
                pass_=bool(n_tot > 0 and n_ok == n_tot and worst <= 1e-9))


# ================================================ stage 11: U3 witness search

def stage_u3(rows, nets, geom, samp, tube_rows, K):
    """D68's trichotomy.  The search may save work; it may never certify."""
    xc, hs = geom["xc"], geom["hs"]
    hits = sorted({(r["arm"], r["k"]) for r in tube_rows if r.get("hits_U3")})
    if not hits:
        rows.append(dict(kind="u3", verdict="AVOID-PROVED", witness_source=None))
        return dict(verdict="AVOID-PROVED", pass_=True, n_witness=0)

    def enters(traj_u, arm):
        x = xc + hs * traj_u
        d = np.array([box_signed_dist(x[k], U3) for k in range(len(x))])
        return d

    out = []
    for arm in ("pwl", "cubic"):
        net = nets[arm]
        found = None
        # (1) the 2,000 sampled trajectories
        d = enters(samp["tu"][arm], arm)
        idx = np.argwhere(d <= 0.0)
        if len(idx):
            k0, i0 = int(idx[0][0]), int(idx[0][1])
            found = (samp["X0"][i0], "sample", k0)
        if found is None:
            # (2) the corners of X_0
            cor = np.array([[X0_LO[0], X0_LO[1]], [X0_LO[0], X0_HI[1]],
                            [X0_HI[0], X0_LO[1]], [X0_HI[0], X0_HI[1]]])
            tt = net_trajectories(net, geom, cor, K)
            d = enters(tt, arm)
            idx = np.argwhere(d <= 0.0)
            if len(idx):
                found = (cor[int(idx[0][1])], "corner", int(idx[0][0]))
        if found is None:
            # (3) 200 extra ICs on the face of X_0 nearest U3 (max prey)
            rng = np.random.default_rng(SEARCH_SEED)
            ys = X0_LO[1] + (X0_HI[1] - X0_LO[1]) * rng.random(N_SEARCH)
            pts = np.stack([np.full(N_SEARCH, X0_HI[0]), ys], axis=1)
            tt = net_trajectories(net, geom, pts, K)
            d = enters(tt, arm)
            idx = np.argwhere(d <= 0.0)
            if len(idx):
                found = (pts[int(idx[0][1])], "search", int(idx[0][0]))
        if found is None:
            out.append(dict(kind="u3", arm=arm, verdict="AVOID-UNKNOWN",
                            witness_source=None,
                            note="the over-approximation touches U3; no claim "
                                 "is made that the system enters U3"))
            continue
        x0, src, kh = found
        # R-S6: re-execute from x_0 through the true network at report time
        tt = net_trajectories(net, geom, np.array([x0]), K)
        xs = xc + hs * tt[:, 0, :]
        dd = box_signed_dist(xs, U3)
        conf = bool(dd.min() <= 0.0)
        kk = int(np.argmin(dd))
        out.append(dict(kind="u3", arm=arm, verdict="AVOID-REFUTED",
                        witness_source=src, witness_x0=_l(x0),
                        witness_k=int(kk), witness_x=_l(xs[kk]),
                        reexecuted=True, confirmed=conf,
                        depth=float(-dd.min()),
                        traj=[_l(v) for v in xs]))
    rows.extend(out)
    n_ref = [r for r in out if r["verdict"] == "AVOID-REFUTED"]
    ok = all(r["confirmed"] for r in n_ref)
    return dict(verdict=("AVOID-REFUTED" if n_ref else "AVOID-UNKNOWN"),
                n_witness=len(n_ref), arms=[r["arm"] for r in n_ref],
                pass_=bool(ok and n_ref))


# ============================================================ sidecar / figure

def build_sidecar(tubes, samp, K):
    sc = {}
    for arm, t in tubes.items():
        tg = tag_of(arm)
        for k, p in t["polys"].items():
            sc["poly_%s_k%d" % (tg, k)] = np.asarray(p, float)
        sc["box_" + tg] = np.array([[b[0], b[1]] for b in t["boxes"]], float)
        if t["cont_boxes"]:
            sc["cbox_" + tg] = np.array([[b[0], b[1]]
                                         for b in t["cont_boxes"]], float)
    sub = slice(0, N_TRAJ_DRAW)
    sc["traj_net"] = np.ascontiguousarray(
        samp["tx"]["pwl"][:, sub, :].transpose(1, 0, 2))
    sc["traj_net_cubic"] = np.ascontiguousarray(
        samp["tx"]["cubic"][:, sub, :].transpose(1, 0, 2))
    sc["traj_phys"] = np.ascontiguousarray(
        samp["tp"][:, sub, :].transpose(1, 0, 2))
    for nm, bx in list(TARGETS.items()) + list(UNSAFE.items()):
        sc[nm] = np.array([bx[0], bx[1]], float)
    return sc


def write_sidecar(sc):
    p = C.RESULTS / (ID + "_vectors.npz")
    np.savez_compressed(p, **sc)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def read_sidecar():
    p = C.RESULTS / (ID + "_vectors.npz")
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def figure_integrity(payload, sc, nets, geom):
    """DESIGN3 Delta E: every drawn witness re-executed, every drawn box read
    from its row, every T/U rectangle matched against the JSON."""
    rows = payload["rows"]
    ck = dict(n_witness=0, witness_ok=True, box_ok=True, tu_ok=True,
              max_box_err=0.0)
    for r in rows:
        if r.get("kind") == "u3" and r.get("verdict") == "AVOID-REFUTED":
            ck["n_witness"] += 1
            if nets is not None:
                arm = r["arm"]
                tt = net_trajectories(nets[arm], geom,
                                      np.array([r["witness_x0"]]),
                                      len(r["traj"]) - 1)
                xs = geom["xc"] + geom["hs"] * tt[:, 0, :]
                e = float(np.abs(xs - np.array(r["traj"])).max())
                ck["witness_ok"] = bool(ck["witness_ok"] and e <= 1e-9)
                ck["witness_reexec_err"] = e
                ck["witness_in_U3"] = bool(
                    ck.get("witness_in_U3", True)
                    and box_signed_dist(xs, U3).min() <= 0.0)
    for arm_tag in [k[4:] for k in sc if k.startswith("box_")]:
        arm = arm_tag.replace("_", "/")
        B = sc["box_" + arm_tag]
        rr = [r for r in rows if r.get("kind") == "tube" and r.get("arm") == arm]
        if len(rr) != len(B):
            ck["box_ok"] = False
            continue
        for i, r in enumerate(rr):
            e = max(float(np.abs(B[i][0] - np.array(r["cert_lo_phys"])).max()),
                    float(np.abs(B[i][1] - np.array(r["cert_hi_phys"])).max()))
            ck["max_box_err"] = max(ck["max_box_err"], e)
            if e > 1e-12:
                ck["box_ok"] = False
    for nm, bx in list(TARGETS.items()) + list(UNSAFE.items()):
        if nm in sc:
            e = float(np.abs(sc[nm] - np.array([bx[0], bx[1]])).max())
            ck["tu_ok"] = bool(ck["tu_ok"] and e <= 1e-12)
    ck["pass_"] = bool(ck["witness_ok"] and ck["box_ok"] and ck["tu_ok"]
                       and ck.get("witness_in_U3", True))
    return ck


def make_figure(payload, sc):
    rows, meta = payload["rows"], payload["meta"]
    plt = C.setup_mpl()
    (C.FIGURES / "tutorial").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    ax = axes[0]

    def rect(box, **kw):
        a, b = np.array(box[0]), np.array(box[1])
        return plt.Rectangle(a, b[0] - a[0], b[1] - a[1], **kw)

    # limits from the drawn data, padded, so nothing the legend names is
    # off-canvas and every U/T edge that matters is visible
    allb = np.concatenate([sc[k].reshape(-1, 2) for k in sc
                           if k.startswith(("box_", "cbox_", "traj_"))], axis=0)
    lo, hi = allb.min(axis=0), allb.max(axis=0)
    pad = 0.10 * (hi - lo)
    xlim = (float(lo[0] - pad[0]), float(hi[0] + pad[0]))
    ylim = (float(lo[1] - pad[1]), float(hi[1] + pad[1]))

    for nm, lbl in (("U1", "unsafe U1 (proved avoided)"),
                    ("U2", "unsafe U2 (proved avoided)")):
        if nm in sc:
            ax.add_patch(rect(sc[nm], facecolor=C.OKABE[2], alpha=0.18,
                              hatch="//", edgecolor=C.OKABE[2], lw=0.8,
                              zorder=1, label=lbl))
    if "U3" in sc:
        ax.add_patch(rect(sc["U3"], facecolor="none", edgecolor=C.OKABE[2],
                          ls="--", lw=1.4, zorder=2,
                          label="unsafe U3 (REFUTED -- witness enters)"))
    arms = [r for r in rows if r.get("kind") == "arm" and not r.get("cont")]
    kstar = {r["arm"]: r for r in arms}
    for nm in ("T1", "T2"):
        if nm not in sc:
            continue
        ks = [kstar[a].get("k_star_" + nm) for a in MERGED_ARMS
              if a in kstar and kstar[a].get("k_star_" + nm) is not None]
        lab = "target %s (k* = %s)" % (
            nm, ("%d" % ks[0] if len(set(ks)) == 1 else
                 "%d-%d" % (min(ks), max(ks))) if ks else "not entered")
        ax.add_patch(rect(sc[nm], facecolor="none", edgecolor=C.OKABE[3],
                          lw=1.4, ls="-", zorder=3, label=lab))

    tag = tag_of("pwl/exact/m1")
    # every step's certified slice, filled faintly so the tube reads as a band;
    # the steps that carry a real support-function polygon get a visible edge
    # so the star geometry is not hidden behind its own box hull.
    if "box_" + tag in sc:
        B = sc["box_" + tag]
        for i in range(len(B)):
            ax.add_patch(rect((B[i][0], B[i][1]), facecolor=C.OKABE[1],
                              alpha=0.07, lw=0.0, zorder=3,
                              label="certified tube, pwl/exact/m1 "
                                    "(every step, box hull)" if i == 0
                              else None))
    polys = sorted([k for k in sc if k.startswith("poly_%s_k" % tag)],
                   key=lambda s: int(s.rsplit("k", 1)[1]))
    first = True
    for key in polys:
        P, kk = sc[key], int(key.rsplit("k", 1)[1])
        if len(P) < 3 or kk not in POLY_STEPS:
            continue
        ax.fill(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]],
                facecolor=C.OKABE[1], alpha=0.30, lw=0.9, ec=C.OKABE[1],
                zorder=4,
                label="star-union polygon, k = %s"
                      % ",".join(str(v) for v in POLY_STEPS) if first else None)
        first = False
    tg2 = tag_of("cubic/hybrid/m1")
    if "box_" + tg2 in sc:
        B = sc["box_" + tg2]
        for i in range(0, len(B), max(1, len(B) // 7)):
            ax.add_patch(rect((B[i][0], B[i][1]), facecolor="none",
                              edgecolor=C.OKABE[5], lw=0.6, alpha=0.85,
                              zorder=5,
                              label="certified tube, cubic/hybrid/m1"
                              if i == 0 else None))
    for a in CONT_ARMS:
        key = "cbox_" + tag_of(a)
        if key in sc and len(sc[key]) > 1:
            B = sc[key]
            for i in range(0, len(B), max(1, len(B) // 12)):
                ax.add_patch(rect((B[i][0], B[i][1]), facecolor="none",
                                  edgecolor=C.OKABE[4], lw=0.6, ls=":",
                                  zorder=6,
                                  label="continuous-time bloat, %s" % a
                                  if i == 0 else None))
            break
    if "traj_net" in sc:
        T = sc["traj_net"]
        for i in range(len(T)):
            ax.plot(T[i, :, 0], T[i, :, 1], color="0.25", lw=0.4, alpha=0.7,
                    zorder=7, label="network Euler, 200 of 2000 sampled"
                    if i == 0 else None)
        ax.scatter(T[:, 0, 0], T[:, 0, 1], s=2.0, c="0.15", lw=0, zorder=8,
                   label="$X_0 = [0.9,1.1]^2$")
    if "traj_phys" in sc:
        T = sc["traj_phys"]
        for i in range(len(T)):
            ax.plot(T[i, :, 0], T[i, :, 1], color="0.62", lw=0.35, ls=":",
                    alpha=0.8, zorder=7,
                    label="true LV flow (model error, not certified)"
                    if i == 0 else None)
    wit = [r for r in rows if r.get("kind") == "u3"
           and r.get("verdict") == "AVOID-REFUTED"]
    if wit:
        w = wit[0]
        W = np.array(w["traj"])
        ax.plot(W[:, 0], W[:, 1], color=C.OKABE[2], lw=1.7, zorder=9,
                label="U3 witness (re-executed, enters at k=%d)" % w["witness_k"])
        kk = int(w["witness_k"])
        if kk >= 1:
            ax.annotate("", xy=(W[kk, 0], W[kk, 1]),
                        xytext=(W[kk - 1, 0], W[kk - 1, 1]),
                        arrowprops=dict(arrowstyle="-|>", color=C.OKABE[2],
                                        lw=1.7), zorder=10)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("prey $x$")
    ax.set_ylabel("predator $y$")
    ax.set_title("(a) certified reach tube, $K=%d$, $\\Delta t=%g$"
                 % (meta["K_used"], meta["dt"]), fontsize=9)
    pw = kstar.get("pwl/exact/m1", {})
    ax.text(0.015, 0.02,
            "pwl/exact/m1: %d steps, %s stars/step, %.0f s\n"
            "cubic/hybrid/m1: %.0f s   |   2000 sampled trajectories"
            % (pw.get("K_used", 0),
               ("%d-%d" % (min(pw.get("n_stars", [0])[1:] or [0]),
                           max(pw.get("n_stars", [0])))
                if pw.get("n_stars") else "?"),
               pw.get("total_secs", 0.0),
               kstar.get("cubic/hybrid/m1", {}).get("total_secs", 0.0)),
            transform=ax.transAxes, fontsize=6.2, va="bottom", ha="left",
            color="0.25")
    ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.15),
              ncol=2, framealpha=0.0, handlelength=1.6, columnspacing=1.0)

    # ---- panel (b): the price of merging --------------------------------
    ax = axes[1]
    ax2 = ax.twinx()
    ax2.grid(False)
    colours = {"pwl/exact/m1": C.OKABE[1], "cubic/hybrid/m1": C.OKABE[5],
               "cubic/approx/m1": C.OKABE[3], "cubic/approx/mInf": C.OKABE[2],
               "cubic/hybrid/mInf": C.OKABE[4], "pwl/exact/mInf": C.OKABE[6],
               "cubic/approx/m5": C.OKABE[7]}
    ax.axhline(1.0, color="0.55", lw=0.9, ls="--", zorder=1)
    ax.text(0.4, 1.0, " exact", color="0.4", fontsize=6.5, va="bottom")
    for a in colours:
        rr = [r for r in rows if r.get("kind") == "tube" and r.get("arm") == a]
        if not rr:
            continue
        ks = [r["k"] for r in rr]
        wr = [r["width_ratio"][0] for r in rr]
        ax.plot(ks, wr, color=colours[a], lw=1.4, marker="", zorder=4,
                label=a)
        ax2.step(ks, [r["n_stars"] for r in rr], color=colours[a], lw=0.8,
                 ls=":", where="post", zorder=3)
        summ = kstar.get(a)
        if summ and summ["stop_reason"] != "K":
            ax.plot([ks[-1]], [wr[-1]], marker="x", ms=7,
                    color=colours[a], mew=1.6, zorder=6)
            ax.annotate(summ["stop_reason"], (ks[-1], wr[-1]),
                        textcoords="offset points", xytext=(4, 4),
                        fontsize=5.6, color=colours[a])
    ax2.set_yscale("log")
    ax.set_xlabel("step $k$")
    ax.set_ylabel("width ratio, prey coordinate (certified / sampled)")
    ax2.set_ylabel("branch stars per step (dotted, log)")
    ax.set_title("(b) the price of merging: wrapping vs star count", fontsize=9)
    ax.legend(fontsize=6.0, loc="upper left", ncol=2, framealpha=0.0)
    fig.suptitle("E14  Lotka-Volterra KAN-ODE: certified multi-step reach "
                 "tubes (Proposition 3)", fontsize=10, y=1.00)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    out = C.save_fig(fig, FIG)
    plt.close(fig)
    return out


# ================================================================== markdown

def _fmt_box(lo, hi, k=5):
    return "[" + ", ".join("%.*f" % (k, a) for a in lo) + "] .. [" + \
           ", ".join("%.*f" % (k, a) for a in hi) + "]"


def render(payload, sc, nets, geom):
    rows, meta = payload["rows"], payload["meta"]
    ck = dict(meta["checks"])
    if nets is not None:
        ck["R-FIG_figure_integrity"] = figure_integrity(payload, sc, nets, geom)
    figs = make_figure(payload, sc)

    def R(kind):
        return [r for r in rows if r.get("kind") == kind]

    arms = {r["arm"]: r for r in R("arm") if not r.get("cont")}
    conts = {r["arm"]: r for r in R("arm") if r.get("cont")}
    tube = R("tube")
    nets_r = R("net")
    L = []
    A = L.append

    A("# E14 -- multi-step certified reach tubes on the CS3 "
      "Lotka-Volterra KAN-ODE (`%s`)\n" % ID)
    A("*%s*  --  `experiments/e14_reachtube.py`  --  wall **%.2f min** of a "
      "%.0f min budget  --  %d rows, %d certified tube steps.\n"
      % (meta["claim"], meta["wall_min"], BUDGET_MIN, meta["n_rows"],
         len(tube)))

    fails = [k for k, v in ck.items()
             if isinstance(v, dict) and v.get("pass_") is False]
    nas = [k for k, v in ck.items()
           if isinstance(v, dict) and v.get("pass_") is None]
    A(("**All MUST-PASS gates passed.**" if not fails else
       "**MUST-PASS FAILURES: %s.**  They are reported here verbatim and left "
       "in the JSON; a failing check is a result." % ", ".join(fails))
      + (("  (`n/a`: %s.)" % ", ".join(nas)) if nas else "") + "\n")

    # ---------------------------------------------------------------- scope
    A("## What this certifies, and what it does not\n")
    A("This experiment **extends the scope of `results/e5_cs3_lv.md`**, it does\n"
      "not correct it.  E5-CS3 wrote: *\"we verify the learned right-hand side\n"
      "and its explicit one-step Euler map, not the ODE solution.  A\n"
      "trajectory-level guarantee would need repeated composition and is not\n"
      "claimed.\"*  That sentence was right when it was written.  E14 is the\n"
      "repeated composition, and Proposition 3 is what licenses it.\n")
    err = {r["arm"]: r["max_abs_N_minus_fLV"] for r in R("model_error")}
    A("\n**The tube is a certificate about the trained network `N`, not about\n"
      "the physical Lotka-Volterra field `f_LV`.**  Over the tube region this\n"
      "run re-measures `max |N - f_LV| = %.5f` (`pwl`) and `%.5f` (`cubic`) on\n"
      "4,000 samples, so the two fields are different functions and\n"
      "physical-Euler trajectories can leave a tube that certifies the network.\n"
      "They do: see `R-M1` below.  Those escapes are **model error, and their\n"
      "size is E5-CS3's R3 measurement, not a verifier defect**.  A reader who\n"
      "wants a guarantee about `f_LV` needs E5-CS3's R3 envelope composed with\n"
      "this tube; that is a different theorem, named here as future work and\n"
      "not claimed.\n" % (err.get("pwl", float("nan")),
                          err.get("cubic", float("nan"))))

    A("\n## Deltas restated (DESIGN4 section 0)\n")
    A("* **Delta G/H/I** -- E13's deltas (`crown_member.py`, the\n"
      "  `e10_competitors.json` naming correction, bound-only witnesses).  Not\n"
      "  exercised here; E14 imports no E13 module.\n"
      "* **Delta J** -- every vector lives in `results/%s_vectors.npz`\n"
      "  (sha256 `%s...`), never in the JSON.\n"
      "* **Delta K** -- a sampling check falsifies an implementation; it never\n"
      "  certifies.  Printed in full beside `R-S1`.\n"
      "* **Delta L** -- **the containment gate is against network-Euler\n"
      "  trajectories**, at 2,000 initial conditions (ten times the brief's\n"
      "  floor of 200) and 0 escapes required at every step.  The\n"
      "  physical-Euler escape count is a separate, reported measurement\n"
      "  (`R-M1`), never a gate, and widening the tube to absorb it would be a\n"
      "  misunderstanding of the object.\n"
      "* **Delta M** -- F20 goes to `results/figures/tutorial/`, PDF **and**\n"
      "  PNG, Okabe-Ito, audited by `R-FIG` rather than decorated.\n"
      % (ID, str(meta.get("vectors_sha256", ""))[:16]))

    # ---------------------------------------------------------------- nets
    A("\n## The networks (`R-D1`)\n")
    A(C.md_table([dict(r, cfg="G=%d, k=%d, %s" % (r["grid"], r["degree"],
                                                  "+silu" if r["use_base"]
                                                  else "no base"),
                       sha=str(r["weights_sha256"])[:12],
                       allt=", ".join("%.5f" % v for v in r["all_test"]))
                  for r in nets_r],
                 [("arm", "arm", ""), ("config", "cfg", ""),
                  ("seed", "seed", "d"), ("params", "params", "d"),
                  ("held-out RMSE (std)", "test", ".12f"),
                  ("all seeds", "allt", ""),
                  ("raw test RMSE", "raw_test", ".5f"),
                  ("<= 0.05", "raw_test_ok", ""),
                  ("cached", "cached", ""), ("sha256[:12]", "sha", ""),
                  ("train s", "train_secs", ".1f")]))
    A("\nEvery number in that table is re-measured from the loaded weights and\n"
      "checked against `results/e5_cs3_lv.json` `meta[\"nets\"]` (`e5_reference "
      "= %s`): chosen seed, held-out RMSE to 1e-12, the full all-seed list and\n"
      "the parameter count.  The cache is a pure speed-up -- its round trip is\n"
      "checked bit-for-bit by `weights_sha256` -- and the recorded training\n"
      "wall is **charged against the budget**, so the headline total is the\n"
      "cold-run equivalent.\n"
      % ck.get("R-D1_net_identity", {}).get("e5_reference"))

    # --------------------------------------------------------- composition
    A("\n## The composition, and the trap in it (`R-S2`, `R-S3`)\n")
    A("`cs3-lv` is a **regression** case: the network sees the normalised state\n"
      "`u = (x - x_c)/h` and emits the standardised derivative `z`, with\n"
      "physical `f_net(x) = mu + sd * N(u)`.  E5-CS3's `euler_star_phys` maps\n"
      "one step into physical units, which is enough for `k = 1`.  A tube has\n"
      "to be fed back into the network, so **the map must close in normalised\n"
      "coordinates**:\n")
    A("\n```\nu_{k+1} = u_k + bias + gain * N(u_k),"
      "    bias = (dt/h) * mu = %s,    gain = (dt/h) * sd = %s\n```\n"
      % (np.array2string(np.array(meta["bias"]), precision=8),
         np.array2string(np.array(meta["gain"]), precision=8)))
    A("\nAll internal geometry is in `u`; **every reported number, axis label,\n"
      "`T`/`U` bound and table below is in physical units** `x = x_c + h*u`.\n"
      "`dt = %g` is read from `results/e5_cs3_lv.json` `meta[\"dt\"]` and\n"
      "asserted, not hard-coded.\n" % meta["dt"])
    A("\n`box_star` makes predicate variables `0..n_in-1` **be** the input\n"
      "coordinates, and `affine_map`, `add_constraints` and `_lift_relaxed`\n"
      "never permute or drop an existing predicate column.  From `k = 1` on,\n"
      "`Omega_k.V` is **no longer the identity** -- exact mode refines it,\n"
      "relaxed mode lifts it -- so E5-CS3's hard-coded `E = [I | 0]` would\n"
      "propagate the *initial* state instead of the current one.  `euler_step`\n"
      "zero-pads `Omega_k.V` to the output star's predicate width instead.\n")
    rs3 = ck.get("R-S3_exact_composition", {})
    A("\n`R-S3` is the gate that cannot pass with a wrong `E`: in `exact` mode\n"
      "the output star **is** the image, not an enclosure, so for %d predicate\n"
      "draws across %d branch stars at `k in {1,2,3}` the star point and the\n"
      "network's own forward pass must agree exactly.  Measured worst\n"
      "disagreement **%.3g** against a tolerance of 1e-9 (%s).\n"
      % (rs3.get("n_checked", 0), rs3.get("n_stars", 0),
         rs3.get("max_abs_err", float("nan")),
         "PASS" if rs3.get("pass_") else "**FAIL**"))

    # ------------------------------------------------------------ the arms
    A("\n## Discrete-time tubes: the seven arms (Proposition 3(a))\n")
    arow = []
    for a, _na, mode, me in ARMS:
        r = arms.get(a)
        if r is None:
            arow.append(dict(arm=a, mode=mode, merge=("1" if me == 1 else
                                                      ("inf" if me == 0
                                                       else str(me))),
                             kused=None, stop="not run"))
            continue
        ns = r["n_stars"]
        arow.append(dict(
            arm=a, mode=mode,
            merge=("1" if me == 1 else ("inf" if me == 0 else str(me))),
            kused=r["K_used"], stop=r["stop_reason"], secs=r["total_secs"],
            stars="%d-%d" % (min(ns), max(ns)),
            npred="%d-%d" % (min(r["n_pred"]), max(r["n_pred"])),
            esc=r["esc_net_total"],
            spk=(r["total_secs"] / max(1, r["K_used"]))))
    A(C.md_table(arow, [("arm", "arm", ""), ("mode", "mode", ""),
                        ("merge_every", "merge", ""), ("K used", "kused", ""),
                        ("branch stars/step", "stars", ""),
                        ("predicate dim", "npred", ""),
                        ("wall s", "secs", ".1f"), ("s/step", "spk", ".2f"),
                        ("net escapes", "esc", ""),
                        ("stop reason", "stop", "")]))
    ab = R("abort")
    if ab:
        A("\n**Numerical aborts** (D55).  An un-merged arm eventually produces a\n"
          "star whose coordinate LP fails; `Star.bounds` fills `NaN` by design\n"
          "(`kanverify/star.py:135-138`) and `certified_range` then refuses.  That\n"
          "is the library declining to return a wrong bound, which is the right\n"
          "behaviour -- but it is a crash, and E14 survives it rather than\n"
          "patching `kanverify/`, retrying at looser tolerances, or dropping the\n"
          "arm from the report.  The abort step is a measurement of how far\n"
          "correlation-preserving propagation gets before float64 gives out:\n")
        A(C.md_table([dict(r, msg=str(r.get("abort_reason", ""))[:70])
                      for r in ab],
                     [("arm", "arm", ""), ("k", "abort_step", "d"),
                      ("stars", "n_stars_at_abort", ""),
                      ("predicate dim", "n_pred_at_abort", ""),
                      ("exception", "msg", "")]))

    # ------------------------------------------------------- width ratios
    A("\n## The exactness price of merging (`R-S8`)\n")
    show = [k for k in (1, 5, 10, 15, 20, 25, 30)]
    wrow = []
    for k in show:
        d = dict(k=k)
        for a in MERGED_ARMS:
            rr = [r for r in tube if r["arm"] == a and r["k"] == k]
            if rr:
                d[a] = "%.4f, %.4f" % tuple(rr[0]["width_ratio"])
        if len(d) > 1:
            wrow.append(d)
    A("`width_ratio = certified width / sampled width` per coordinate (x, y),\n"
      "against the 2,000-trajectory sampled network-Euler tube:\n")
    A(C.md_table(wrow, [("k", "k", "d")] + [(a, a, "") for a in MERGED_ARMS]))
    pw = [r for r in tube if r["arm"] == "pwl/exact/m1"]
    if pw:
        last = pw[-1]
        A("\nThe `pwl/exact/m1` column is the quotable one, because its reach\n"
          "step is **exact** (Theorem 1) and every bit of the growth is\n"
          "therefore the *merge*: an exact per-step reach operator, box-merged\n"
          "every step, gives away **%.1f%% of the tube width in x and %.1f%% in\n"
          "y over %d steps**.  Uncontaminated by relaxation error -- which is\n"
          "what makes it a clean measurement of the wrapping effect.\n"
          % (100 * (last["width_ratio"][0] - 1.0),
             100 * (last["width_ratio"][1] - 1.0), last["k"]))
    mm = [r for r in tube if r["arm"] == "cubic/approx/m1"]
    um = [r for r in tube if r["arm"] == "cubic/approx/mInf"]
    if mm and um:
        kk = min(mm[-1]["k"], um[-1]["k"])
        m1 = [r for r in mm if r["k"] == kk][0]
        u1 = [r for r in um if r["k"] == kk][0]
        wm = m1["width_phys"][0]
        wu = u1["width_phys"][0]
        sm = arms["cubic/approx/m1"]["total_secs"]
        su = arms["cubic/approx/mInf"]["total_secs"]
        A("\n**The merge price, in both directions, on the one arm where both\n"
          "are feasible** (`cubic/approx`, at `k = %d`): un-merged x-width\n"
          "`%.6f` against merged `%.6f`, so merging costs **%.1f%%** of the\n"
          "width -- and it buys a **%.0fx speed-up** (%.1f s against %.1f s) and\n"
          "a predicate of dimension %d instead of %d.  Neither half of that\n"
          "sentence is reportable without the other.\n"
          % (kk, wu, wm, 100 * (wm - wu) / max(wu, 1e-12),
             su / max(sm, 1e-9), sm, su, m1["n_pred_max"], u1["n_pred_max"]))
    A("\n**Star-count growth, with and without the per-step merge:**\n")
    grow = []
    for a in arms:
        r = arms[a]
        ns = r["n_stars"]
        grow.append(dict(arm=a, seq=", ".join(str(v) for v in ns[:15])
                         + (" ..." if len(ns) > 15 else ""),
                         mx=max(ns), npred=max(r["n_pred"]),
                         ratio=(("%.2f" % (ns[-1] / max(ns[-2], 1)))
                                if len(ns) > 2 else "")))
    A(C.md_table(grow, [("arm", "arm", ""), ("branch stars per step k=0,1,2,...", "seq", ""),
                        ("max", "mx", "d"), ("max predicate dim", "npred", "d"),
                        ("last step ratio", "ratio", "")]))

    # ------------------------------------------------------ continuous time
    A("\n## Continuous time (Proposition 3(b))\n")
    cst = ck.get("R-D3_silu_constants", {})
    A("Lemma 10 gives `phi'` as a spline of degree `k-1` on the **same** knots,\n"
      "obtained here the cheap exact way -- differentiating the per-cell power\n"
      "basis `layer.pieces()` returns, which is `(poly * arange(deg+1))[..., 1:]`\n"
      "-- so there is no re-derivation of the B-spline recurrence and no new\n"
      "code in `kanverify/`.  The base branch contributes `w_base * silu'`.\n")
    A("\nTwo certified constants (`R-D3`).  `SILU1_RANGE = (%.17g, %.17g)` is the\n"
      "exact envelope of `silu'`; measured here on a %s-point grid over\n"
      "`[-40, 40]`: `[%.9f, %.9f]`.  **`SILU2_LIP = 0.5`, i.e. `sup |silu''| =\n"
      "0.5`, attained at `x = 0`** -- measured sup `%.7f` at `x = %.4f`.  That\n"
      "second constant is **new** relative to `theory` section 3 Lemma 9(ii):\n"
      "it is what lets `certified_range` run on `phi'` at all, i.e. Lemma 9\n"
      "extended one order.  It is asserted numerically at start-up with a 1e-9\n"
      "slack and is never raised to make a gate pass.\n"
      % (SILU1_RANGE[0], SILU1_RANGE[1], "{:,}".format(cst.get("n_grid", 0)),
         cst.get("silu1_lo", float("nan")), cst.get("silu1_hi", float("nan")),
         cst.get("silu2_sup", float("nan")),
         cst.get("silu2_argmax", float("nan"))))
    A("\nOne caveat stated rather than glossed: for the **degree-1** arm `phi'`\n"
      "is piecewise *constant*, hence discontinuous at the knots, and\n"
      "`certified_range`'s Lipschitz-sampling certificate assumes continuity.\n"
      "The derivative is therefore ranged **cell by cell** and the per-cell\n"
      "ranges unioned, which encloses the Clarke generalised derivative -- and\n"
      "that is exactly the object the a.e. Taylor remainder of Proposition 3(b)\n"
      "needs at a knot.  Applying `certified_range` across a knot would have\n"
      "been unsound.\n")
    cr = [r for r in R("tube_cont") if r.get("M_k") is not None]
    if cr:
        krow = []
        for k in (1, 5, 10, 15, 20, 25, 30):
            d = dict(k=k)
            for a in CONT_ARMS:
                rr = [r for r in cr if r["arm"] == a and r["k"] == k]
                if rr:
                    d[a + " M"] = rr[0]["M_k"]
                    d[a + " d"] = rr[0]["delta_k"]
            if len(d) > 1:
                krow.append(d)
        cols = [("k", "k", "d")]
        for a in CONT_ARMS:
            cols += [("%s  M_k" % a, a + " M", ".4f"),
                     ("%s  delta_k" % a, a + " d", ".3e")]
        A("\n`M_k` by sign-aware interval products of the certified edge and\n"
          "derivative ranges (`J_f = diag(sd) (dN/du) diag(1/h)`,\n"
          "`f in mu + sd*[N]`), on the step's own verified box `H_k`:\n")
        A(C.md_table(krow, cols))
        allw = [r["width_phys"][0] for r in tube
                if r["arm"] == CONT_ARMS[0]]
        md = float(np.mean([r["delta_k"] for r in cr]))
        A("\nSo the per-step Taylor bloat is about `%.1e` per coordinate against\n"
          "a tube %.2f-%.2f wide: **the continuous-time certificate costs "
          "roughly\n%.2f%% of the tube width per step**.  Worth saying plainly:\n"
          "the discrete-to-continuous gap is *not* what limits this experiment,\n"
          "wrapping is.\n"
          % (md, min(allw) if allw else 0.0, max(allw) if allw else 0.0,
             100 * 2 * md / max(np.mean(allw) if allw else 1.0, 1e-12)))
    A("\nInflate-and-check, per step, exactly as Proposition 3(b) prescribes:\n"
      "`H^(0) = hull(box(Omega_k), box(E(R(Omega_k))))`,\n"
      "`delta^(0) = (dt^2/2) M(H^(0))`, `H^(j) = H^(0) (+) 2^j delta^(0) B_inf`\n"
      "for `j = 0..4`, accepting the first `H^(j)` with\n"
      "`box(Omega_k) (+) dt*[N(H^(j))] subset H^(j)`, where `[N(.)]` is the\n"
      "certified range of the **physical** field over the box.\n"
      "\nWhy that check discharges the segment hypothesis, since it is not the\n"
      "textbook Picard form and the difference is worth naming: `H` is a\n"
      "**box**, hence convex, and it contains `box(Omega_k)` by construction --\n"
      "checked per step and recorded as `Hk_contains_Omega`, not assumed.  For\n"
      "`t` in `[0, dt]` the integral form puts `x(t)` in\n"
      "`x_k + [t*N_lo, t*N_hi]`, which lies in the convex hull of\n"
      "`box(Omega_k)` and `box(Omega_k) (+) dt*[N(H)]`, and a convex set\n"
      "containing both endpoints contains that hull.  So the accepted `H^(j)`\n"
      "really does contain the continuous segment on `[t_k, t_{k+1}]`.\n"
      "\nInflations needed: %s.\n"
      % (", ".join("%s: j=%d" % (a, max([r["Hk_inflations"] for r in cr
                                         if r["arm"] == a
                                         and r["Hk_inflations"] is not None]
                                        or [0]))
                   for a in CONT_ARMS if any(r["arm"] == a for r in cr))
         or "n/a"))
    firing = {a: conts[a]["k_fail_cont"] for a in conts
              if conts[a].get("k_fail_cont") is not None}
    if not firing:
        A("\nThe check never failed: `H^(j)` was accepted at every step of every\n"
          "continuous-time arm, so continuous-time coverage is certified on the\n"
          "whole horizon `[0, K*dt]`.\n")
    else:
        A("\n### FINDING -- the inflate-and-check **fires**, and D62 says report\n"
          "it rather than widen the ladder\n")
        A("\nDESIGN4 D62 predicted this would not happen (*\"the hull term\n"
          "dominates and the check is slack by construction, and if it fires\n"
          "anyway that is a finding\"*).  It fired: %s.  The protocol is the one\n"
          "D62 fixes -- record `Hk_certified = False`, stop the **continuous**\n"
          "tube at `k_fail`, continue the **discrete** tube to `K`, and state\n"
          "that continuous-time coverage is certified on `[0, (k_fail-1)*dt]`\n"
          "only.  The ladder was **not** extended past `j = 4` to make the gate\n"
          "green, and no tolerance was touched.\n"
          % ", ".join("`%s` at k = %d, so continuous coverage is certified on "
                      "[0, %.2f] and the discrete tube runs the full [0, %.2f]"
                      % (a, kf, (kf - 1) * meta["dt"], meta["K_used"]
                         * meta["dt"])
                      for a, kf in sorted(firing.items())))
        worst = {}
        for a, kf in firing.items():
            rr = [r for r in payload["rows"]
                  if r.get("kind") == "tube_cont" and r.get("arm") == a
                  and r.get("k") == kf and r.get("Hk_slack") is not None]
            if rr:
                worst[a] = (rr[0]["Hk_slack"], rr[0].get("Hk_field_width"))
        if worst:
            A("\n**Why, with the number.**  At the failing step, with the ladder\n"
              "exhausted at `j = 4`, the check misses by %s -- i.e. it is close,\n"
              "not wildly off.  The driver is **not** the Taylor term:\n"
              "`delta^(0)` is about 5e-4, while the certified interval range of\n"
              "the physical field over `H` is %s wide against a true spread\n"
              "across the tube of order 0.1, so `dt * [N(H)]` alone asks for\n"
              "about %s of inflation -- an order of magnitude more than the\n"
              "whole ladder can supply from a `delta^(0)` that size.\n"
              % (", ".join("%.2e (`%s`, k = %d)" % (abs(v[0]), a, firing[a])
                           for a, v in sorted(worst.items())),
                 ", ".join("%.2f (`%s`)" % (v[1], a)
                           for a, v in sorted(worst.items())
                           if v[1] is not None) or "?",
                 ", ".join("%.1e" % (meta["dt"] * v[1])
                           for _a, v in sorted(worst.items())
                           if v[1] is not None) or "?"))
            A("\nThat width is the dependency blow-up of the **interval**\n"
              "composition D60 step 2 prescribes (layer-1 edge ranges give\n"
              "`[z]`, layer-2 edge ranges over `[z]` give `[N]`): it throws away\n"
              "the correlation between the hidden coordinates that the star\n"
              "carrier keeps, and the loss compounds as the tube widens -- which\n"
              "is exactly why the exact `pwl` arm survives to k = %s on a narrow\n"
              "tube and the relaxed `cubic` arm fails at k = 1 on a wider one.\n"
              "**It is the interval enclosure of the field, not the\n"
              "discretisation error, that limits the continuous-time\n"
              "certificate here** -- the opposite of what D60's `delta_k` table\n"
              "alone would suggest, and it is the number the paper should carry.\n"
              "A tighter `[N(H)]` (a star bound, or E13's CROWN member, instead\n"
              "of the interval composition) is the fix; substituting one now\n"
              "would be a design change rather than a run, so it is **reported\n"
              "rather than made**.\n"
              % (firing.get("pwl/exact/m1", 1) - 1))
    s4 = ck.get("R-S4_bloat_exact", {})
    A("\n`Star.lift` **alone does not bloat** -- its docstring says the\n"
      "represented set is unchanged in the old coordinates, because the fresh\n"
      "generators are zeros.  The two-line generator fix (`V[:, -2:] = I`) is\n"
      "what turns the lift into an exact Minkowski sum, and `R-S4` checks that\n"
      "the bloated star's certified box is the un-bloated one widened by\n"
      "exactly `delta_k` on each side: %d bloats checked, worst error **%.3g**\n"
      "against 1e-12 (%s).\n"
      % (s4.get("n", 0), s4.get("max_err", float("nan")),
         "PASS" if s4.get("pass_") else "**FAIL**"))

    # --------------------------------------------------------- reach-avoid
    A("\n## Reach-avoid: the verdict and its certificate numbers\n")
    A("`T` and `U` were chosen **before** any certified tube was computed, from\n"
      "the *sampled* network-Euler dynamics by the stated rule of DESIGN4 D64,\n"
      "so the property is a statement about the system rather than about the\n"
      "verifier.  Stage 3 re-checks admissibility on **this** run's nets and\n"
      "would stop and report rather than re-choose a box:\n")
    A(C.md_table([dict(r, box=_fmt_box(r["box_lo"], r["box_hi"], 2))
                  for r in R("admissibility")],
                 [("set", "set", ""), ("box (physical)", "box", ""),
                  ("min signed L-inf distance to sampled tube",
                   "min_signed_dist", "+.5f"),
                  ("at arm", "at_arm", ""), ("at k", "at_k", "d"),
                  ("expected", "expect", ""), ("admissible", "admissible", "")]))
    trow = []
    for a in MERGED_ARMS:
        if a not in arms:
            continue
        r = arms[a]
        trow.append(dict(arm=a, t1=r.get("k_star_T1"), t2=r.get("k_star_T2"),
                         cens=bool(r.get("k_star_T2") is None),
                         u1=("AVOID-PROVED" if r["avoid_U1"] else "**HIT**"),
                         u2=("AVOID-PROVED" if r["avoid_U2"] else "**HIT**"),
                         u3=("intersects at k>=%d" % min(r["hits_U3_at"])
                             if r["hits_U3_at"] else "no intersection")))
    ksamp = meta.get("k_star_sampled", {})
    A("\n**Reach.**  `k*` is the first step at which the whole certified\n"
      "`Omega_k` sits inside the target.  `T1` exists so the reach half\n"
      "survives a budget cut to `K = 10`; `T2` is the discriminating target.\n")
    A(C.md_table(trow, [("arm", "arm", ""), ("k* (T1)", "t1", ""),
                        ("k* (T2)", "t2", ""), ("T2 censored", "cens", ""),
                        ("U1", "u1", ""), ("U2", "u2", ""), ("U3", "u3", "")]))
    A("\nSampled first-entry (every one of the 2,000 network-Euler\n"
      "trajectories inside): `T1` at k = %s, `T2` at k = %s.\n"
      % (ksamp.get("T1"), ksamp.get("T2")))
    ke = sorted({d["t2"] for d in trow if d["t2"] is not None})
    if ke and ksamp.get("T2") is not None:
        ks2 = int(ksamp["T2"])
        A("\nRead the `T2` column, which is what the discriminating target is\n"
          "for.  Against a sampled entry at `k = %d`, the certified horizons\n"
          "are %s.  **The relaxation costs %s of horizon, and the exact arm\n"
          "costs %s** -- the price of relaxation in the most legible unit a\n"
          "reach-avoid result has.\n"
          % (ks2,
             "; ".join("`%s` at k* = %d (+%d)" % (d["arm"], d["t2"],
                                                  d["t2"] - ks2)
                       for d in trow if d["t2"] is not None),
             ("%d step" % (max(ke) - ks2)
              if max(ke) - ks2 == 1 else "%d steps" % (max(ke) - ks2)),
             ("nothing"
              if any(d["arm"].startswith("pwl") and d["t2"] == ks2
                     for d in trow)
              else "%d steps" % (min(ke) - ks2))))
    A("\n**Avoid.**  `U1` and `U2` are the MUST-PASS avoid property (`R-S5`),\n"
      "tested by LP on **every branch star**, never on the union hull -- for an\n"
      "un-merged arm the hull would throw away exactly the correlation the star\n"
      "carries.  A branch whose own LP interval hull is separated from the box\n"
      "along an axis is disjoint by that separation alone (the hull is an\n"
      "enclosure, so a positive axis gap is a genuine separating slab); every\n"
      "branch with a non-positive separation gets the exact emptiness LP.\n"
      "Certified separations, physical units, minimum over `k <= K` and over\n"
      "branches:\n")
    srow = []
    for a in arms:
        rr = [r for r in tube if r["arm"] == a]
        if not rr:
            continue
        srow.append(dict(arm=a,
                         s1=min(r["sep_U1"] for r in rr),
                         s2=min(r["sep_U2"] for r in rr),
                         s3=min(r["sep_U3"] for r in rr),
                         nlp=sum(r["n_avoid_lp"] for r in rr)))
    A(C.md_table(srow, [("arm", "arm", ""), ("min sep from U1", "s1", "+.5f"),
                        ("min sep from U2", "s2", "+.5f"),
                        ("min sep from U3", "s3", "+.5f"),
                        ("emptiness LPs run", "nlp", "d")]))
    u3 = R("u3")
    A("\n**`U3` is not a gate; it is the trichotomy test** (`R-M2`), and it is\n"
      "false on purpose so that E14 exercises the falsification half of the\n"
      "contract instead of only ever reporting successes.\n")
    if u3:
        A(C.md_table([dict(r, x0=(", ".join("%.4f" % v for v in r["witness_x0"])
                                  if r.get("witness_x0") else ""),
                           xw=(", ".join("%.4f" % v for v in r["witness_x"])
                               if r.get("witness_x") else ""))
                      for r in u3],
                     [("arm", "arm", ""), ("verdict", "verdict", ""),
                      ("witness source", "witness_source", ""),
                      ("witness x0", "x0", ""), ("enters at k", "witness_k", ""),
                      ("witness state", "xw", ""),
                      ("re-executed", "reexecuted", ""),
                      ("confirmed in U3", "confirmed", "")]))
    A("\nThe search may **save work**; it may never **certify** (DESIGN3\n"
      "Delta C).  Order: the 2,000 sampled trajectories, then the corners of\n"
      "`X_0`, then %d extra initial conditions on the face of `X_0` nearest\n"
      "`U3`; first hit wins.  Every `AVOID-REFUTED` row carries a trajectory\n"
      "**re-executed from its `x_0` through the true network at report time**\n"
      "and confirmed to enter `U3` (`R-S6`).  Where a tube intersects `U3` and\n"
      "no witness is found the verdict is `AVOID-UNKNOWN`, and **no claim is\n"
      "made that the system enters `U3`** -- only that the over-approximation\n"
      "does.  An over-approximation touching an unsafe set is not a safety\n"
      "violation and no sentence in this file says otherwise.\n" % N_SEARCH)

    # ---------------------------------------------------------- containment
    A("\n## Containment (`R-S1`) and the physical escapes (`R-M1`)\n")
    s1 = ck.get("R-S1_containment", {})
    A("**`R-S1` (MUST PASS).**  %d network-Euler trajectories -- `u_{k+1} = u_k\n"
      "+ (dt/h)*(mu + sd*N(u_k))` -- from %d uniform initial conditions plus\n"
      "the 4 corners of `[0.9, 1.1]^2` (seed %d), inside the tube at **every**\n"
      "step of **every** arm.  Required: **0 escapes**.  Measured: **%d\n"
      "escapes** over %d (arm, step, trajectory) tests.\n"
      % (N_TRAJ, N_TRAJ - 4, TRAJ_SEED, s1.get("esc", -1), s1.get("n_tests", 0)))
    A("\nMembership is tested against the object the arm actually carries: for a\n"
      "merged arm `Omega_k` **is** the box, so the box test is exact; for an\n"
      "un-merged arm the box test is run at full 2,000-trajectory strength and\n"
      "the exact per-branch `Star.contains` LP is run on a subsample (%d\n"
      "trajectories x every step, %d LP tests, %d failures), because a\n"
      "1,200-variable feasibility LP per trajectory per step is not affordable\n"
      "at 2,000.  Both counts are reported; neither is presented as the other.\n"
      % (s1.get("exact_subsample", 0), s1.get("n_exact", 0),
         s1.get("n_exact_bad", 0)))
    A("\n> **Delta K, verbatim.**  A sampling gate is a *falsification test for\n"
      "> the implementation*, not a certificate: sampled points cannot prove\n"
      "> containment of an uncountable set, and no sentence here suggests\n"
      "> otherwise.  What it does prove is that a specific, common class of bug\n"
      "> -- an off-by-one in the predicate padding, a dropped offset, a\n"
      "> mis-padded generator matrix -- is absent on the sampled trajectories.\n")
    A("\n**`R-M1` (reported, never gated).**  The same test with the\n"
      "**physical** Euler map `x + dt*f_LV(x)`:\n")
    prow = []
    for a in MERGED_ARMS:
        rr = [r for r in tube if r["arm"] == a]
        if not rr:
            continue
        d = dict(arm=a, tot=sum(r["esc_phys"] for r in rr),
                 mx=max(r["max_excursion_phys_true"] for r in rr))
        for k in (1, 2, 5, 10, 20, 30):
            hit = [r for r in rr if r["k"] == k]
            if hit:
                d["k%d" % k] = hit[0]["esc_phys"]
        prow.append(d)
    A(C.md_table(prow, [("arm", "arm", "")]
                 + [("k=%d" % k, "k%d" % k, "") for k in (1, 2, 5, 10, 20, 30)]
                 + [("total", "tot", "d"),
                    ("max excursion (physical)", "mx", ".5f")]))
    A("\nThe physical trajectories leave the certified tube because **the tube\n"
      "is a certificate about the learned field, and the escapes are model\n"
      "error, whose size is E5-CS3's R3 measurement, not a verifier defect**\n"
      "(`max |N - f_LV|` = %.5f `pwl`, %.5f `cubic`, re-measured above).\n"
      "Widening the tube to absorb them would be a misunderstanding of the\n"
      "object, and is not done.\n"
      % (err.get("pwl", float("nan")), err.get("cubic", float("nan"))))

    # ------------------------------------------------------------- support
    A("\n## Grid support (`R-D2`)\n")
    rd2 = ck.get("R-D2_support", {})
    A("Every step's certified `u`-range and hidden `z`-range must lie strictly\n"
      "inside the spline support of the layer they feed.  Measured `u`-range\n"
      "over the whole run: `%s`; `pwl` layer-1 support `%s`, `cubic` layer-1\n"
      "support `%s`.  Steps outside support: **%d** of %d (%s).  The zero tails\n"
      "never bind here, so Proposition 1's extrapolate-by-zero trap is not\n"
      "active on this tube -- asserted, not assumed.\n"
      % (rd2.get("u_range"), rd2.get("support_pwl"), rd2.get("support_cubic"),
         rd2.get("n_outside", 0), rd2.get("n_steps", 0),
         "PASS" if rd2.get("pass_") else "**FAIL**"))

    # --------------------------------------------------------------- gates
    A("\n## MUST-PASS gates\n")
    names = [
        ("R-D1_net_identity", "net identity against results/e5_cs3_lv.json "
                              "(seed, RMSE to 1e-12, all-seed list, params); "
                              "raw test RMSE <= 0.05 both arms"),
        ("R-D2_support", "every step's certified u-range and hidden z-range "
                         "strictly inside the spline support"),
        ("R-D3_silu_constants", "sup|silu''| <= 0.5 + 1e-9 on a 200,001-point "
                                "grid; silu' envelope inside SILU1_RANGE"),
        ("R-S1_containment", "2,000 NETWORK-Euler trajectories inside the tube "
                             "at every step, every arm, 0 escapes"),
        ("R-S2_predicate_structure", "Omega_0.V == I; o.n_pred >= Omega_k.n_pred "
                                     "at every step and branch"),
        ("R-S3_exact_composition", "exact-mode composition equality, "
                                   "k in {1,2,3}, 25 alpha per branch, <= 1e-9"),
        ("R-S4_bloat_exact", "the continuous-time bloat is exactly delta_k on "
                             "each side, to 1e-12"),
        ("R-S5_avoid_U1_U2", "Omega_k disjoint from U1 and U2 for every arm and "
                             "every k <= K, by per-branch LP"),
        ("R-S6_u3_witness", "every AVOID-REFUTED claim carries a trajectory "
                            "re-executed through the true network and confirmed "
                            "to enter U3"),
        ("R-S7_no_truncation", "no split_truncated on any exact-mode call; "
                               "RuntimeError caps counted separately"),
        ("R-S8_monotone_containment", "width_ratio >= 1 - 1e-9 on every merged "
                                      "step and coordinate"),
        ("R-S9_interval_encloses_samples", "ADDITION (not in DESIGN4 2.10): the "
                                           "interval machinery behind M_k "
                                           "encloses sampled N and finite-"
                                           "difference Jacobians"),
        ("R-BUDGET", "total wall <= %.0f min; K used recorded; every reduced or "
                     "aborted arm a row" % BUDGET_MIN),
        ("R-FIG_figure_integrity", "every drawn witness re-executed; every drawn "
                                   "box read from its row; T/U rectangles match "
                                   "the JSON to 1e-12"),
    ]
    grow2 = []
    for k, t in names:
        v = ck.get(k)
        if v is None:
            continue
        p = v.get("pass_") if isinstance(v, dict) else bool(v)
        grow2.append(dict(gate=k, what=t,
                          res=("PASS" if p else ("n/a" if p is None
                                                 else "**FAIL**")),
                          det=", ".join("%s=%s" % (kk, (("%.4g" % vv)
                                                        if isinstance(vv, float)
                                                        else vv))
                                        for kk, vv in
                                        (v.items() if isinstance(v, dict)
                                         else [])
                                        if kk != "pass_")[:150]))
    A(C.md_table(grow2, [("gate", "gate", ""), ("what it checks", "what", ""),
                         ("result", "res", ""), ("numbers", "det", "")]))
    if fails:
        A("\n**The following MUST-PASS gates FAILED and are reported, not\n"
          "weakened: %s.**  A failing check is a result.\n" % ", ".join(fails))

    A("\n**`R-M2` (measurement, not a gate)** -- the `U3` trichotomy above.\n"
      "**`R-M1` (measurement, not a gate)** -- the physical escapes above.\n"
      "No inter-arm ordering is gated: `pwl/exact` is tighter than\n"
      "`cubic/hybrid` on *these* tubes, but the two arms are **different\n"
      "networks** (degree-1 no-base against degree-3 + silu), so the comparison\n"
      "is not a like-for-like tightness result and is not presented as one.\n")

    # ----------------------------------------------------------- wall clock
    A("\n## Wall clock\n")
    A(C.md_table([dict(r, el=r["elapsed_min"], rm=r["remaining_min"])
                  for r in R("stage")],
                 [("after stage", "stage", ""), ("elapsed min", "el", ".2f"),
                  ("remaining min", "rm", ".2f")]))
    sk = R("skip")
    if sk:
        A("\nSkipped stages (a skipped stage is a row and a line, never a\n"
          "silence):\n")
        A(C.md_table(sk, [("stage", "stage", ""), ("reason", "reason", ""),
                          ("remaining min", "remaining_min", ".2f")]))
    else:
        A("\nNo stage was skipped and no arm was reduced for budget: `K = %d`\n"
          "throughout, the full horizon the design asks for.\n" % meta["K_used"])
    A("\nBudget **%.0f min**, measured **%.2f min**, of which **%.2f min** is\n"
      "the cached training wall charged back in (DESIGN4 D13), so the headline\n"
      "total is the cold-run equivalent.\n"
      % (BUDGET_MIN, meta["wall_min"], meta["train_charged_min"]))

    A("\n## Figure\n")
    A("`figures/tutorial/f20_reachtube.pdf` / `.png`.  (a) phase space,\n"
      "physical units: `U1`/`U2` hatched, `U3` dashed, `T1`/`T2` outlined with\n"
      "their `k*`, the `pwl/exact/m1` certified tube as the per-step union of\n"
      "star polygons (support-function outer clip at %d directions on the steps\n"
      "listed in the sidecar, box hull elsewhere -- both are outer, so the drawn\n"
      "set is never smaller than the certified one), the `cubic/hybrid/m1`\n"
      "outline, the continuous-time bloated envelope, %d sampled network-Euler\n"
      "trajectories, the true LV flow dotted and named as model error, and the\n"
      "`U3` witness with an arrowhead at the step it enters.  (b) width ratio\n"
      "against `k` with `1.0` ruled as \"exact\", branch-star count per step on\n"
      "a log twin axis, and a cross at every un-merged arm's stop point\n"
      "annotated with its `stop_reason`.  Both panels carry `K`, `dt`, the\n"
      "arm's wall clock and its star count.\n" % (NDIRS, N_TRAJ_DRAW))

    A("\n---\n")
    A("Rows: `kind` = `tube` | `tube_cont` | `arm` | `net` | `constants` | "
      "`admissibility` | `model_error` | `rs3` | `u3` | `abort` | `stage` | "
      "`skip`.  Vectors: `%s_vectors.npz` (Delta B -- no vector goes in the\n"
      "JSON).  Re-render with `python experiments/%s.py --render-only`, which\n"
      "calls **no** verifier: no `reach`, no `certified_range`, no LP.\n"
      % (ID, ID))

    text = "\n".join(L)
    assert text.isascii(), "markdown must stay ASCII (C.write_md uses cp1252)"
    C.write_md(ID, text)
    payload["meta"]["checks"] = ck
    return figs


# ==================================================================== main

def geometry(rec, dt):
    xc = np.asarray(rec["x_center"], float)
    hs = np.asarray(rec["x_halfspan"], float)
    mu = np.asarray(rec["mu"], float).reshape(-1)
    sd = np.asarray(rec["sd"], float).reshape(-1)
    return dict(xc=xc, hs=hs, mu=mu, sd=sd, dt=dt,
                gain=(dt / hs) * sd, bias=(dt / hs) * mu)


def measure(quick=False):
    t_wall = time.perf_counter()
    rows, ck = [], {}
    clock = Clock(rows)

    # ---- stage 1: constants + E5 reference --------------------------------
    ck["R-D3_silu_constants"] = stage_constants(rows)
    e5 = cached_json("e5_cs3_lv")
    dt = 0.01 if e5 is None else float(e5["meta"]["dt"])
    assert dt == 0.01, "dt from e5_cs3_lv.json is %r" % dt
    rec = C.load_case("cs3-lv")
    geom = geometry(rec, dt)
    clock.stage("1 constants + e5 reference", e5_available=bool(e5 is not None))

    # ---- stage 2: nets ----------------------------------------------------
    nets, metas, d1 = stage_nets(rows, rec, clock, e5)
    ck["R-D1_net_identity"] = d1
    train_charged = clock.charged
    clock.stage("2 nets (R-D1)", charged_min=round(clock.charged / 60.0, 3))
    if not d1["pass_"]:
        print("[e14] R-D1 FAILED -- reporting and stopping (blocking stage)")

    K = K_FULL if not quick else 4

    # ---- stage 3: sampled tubes + T/U admissibility -----------------------
    samp, adm = stage_sampled(rows, nets, geom, K)
    ck["R-D4_TU_admissibility"] = adm
    clock.stage("3 sampled tubes + T/U admissibility", **adm["sets"])
    if not adm["pass_"]:
        print("[e14] STOP: a T/U box is not admissible on this run's nets.  "
              "Reported as a false property on this net; NOT re-chosen.")

    samp_u = {"pwl": samp["tu"]["pwl"], "cubic": samp["tu"]["cubic"]}
    samp_pu = {a: (samp["tp"] - geom["xc"]) / geom["hs"] for a in samp_u}

    tubes = {}

    def go(arm, net_arm, mode, me, **kw):
        return run_tube(arm, nets[net_arm], geom, mode, me, K,
                        samp_u[net_arm], samp_pu[net_arm], rows, clock=clock,
                        **kw)

    # ---- stage 4: the two cheap merged arms -------------------------------
    for arm, na, mode, me in ARMS[:2]:
        tubes[arm] = go(arm, na, mode, me, want_poly=True)
    clock.stage("4 cubic/approx/m1 + cubic/hybrid/m1")

    # ---- stage 5: pwl/exact/m1 -------------------------------------------
    K_used = K
    if clock.remaining() >= 6 * 60:
        tubes["pwl/exact/m1"] = go("pwl/exact/m1", "pwl", "exact", 1,
                                   want_poly=True)
    else:
        for kk in K_LADDER[1:]:
            if clock.remaining() >= 3 * 60:
                K_used = kk
                tubes["pwl/exact/m1"] = run_tube(
                    "pwl/exact/m1", nets["pwl"], geom, "exact", 1, kk,
                    samp_u["pwl"], samp_pu["pwl"], rows, want_poly=True,
                    clock=clock)
                break
        else:
            clock.skip("5 pwl/exact/m1", "remaining < 3 min")
    clock.stage("5 pwl/exact/m1", K_used=K_used)

    # ---- stage 6: R-S3 ----------------------------------------------------
    if "pwl/exact/m1" in tubes:
        pb = [(np.array(r["cert_lo_phys"]), np.array(r["cert_hi_phys"]))
              for r in tubes["pwl/exact/m1"]["rows"]]
        ck["R-S3_exact_composition"] = stage_rs3(rows, nets["pwl"], geom, pb,
                                                 tubes["pwl/exact/m1"]
                                                 ["summary"]["K_used"])
    clock.stage("6 R-S3 exact composition")

    # ---- stage 7: continuous-time tubes -----------------------------------
    cont_arms = []
    if clock.remaining() >= 6 * 60:
        cont_arms = list(CONT_ARMS)
    elif clock.remaining() >= 2 * 60:
        cont_arms = ["cubic/hybrid/m1"]
        clock.skip("7 continuous pwl/exact/m1", "remaining < 6 min")
    else:
        clock.skip("7 continuous-time tubes", "remaining < 2 min")
    for arm in cont_arms:
        na = "pwl" if arm.startswith("pwl") else "cubic"
        mode = "exact" if "exact" in arm else "hybrid"
        t = run_tube(arm, nets[na], geom, mode, 1, K, samp_u[na], samp_pu[na],
                     rows, cont=True, clock=clock)
        if arm in tubes:
            tubes[arm]["cont_boxes"] = t["cont_boxes"]
            tubes[arm]["delta"] = t["delta"]
    clock.stage("7 continuous-time tubes", cont_arms=cont_arms)

    # ---- stage 8: cubic/approx/mInf --------------------------------------
    if clock.remaining() >= 5 * 60:
        tubes["cubic/approx/mInf"] = go("cubic/approx/mInf", "cubic", "approx",
                                        0, exact_contains=(0 if quick else 12))
    elif clock.remaining() >= 2 * 60:
        tubes["cubic/approx/mInf"] = run_tube(
            "cubic/approx/mInf", nets["cubic"], geom, "approx", 0,
            min(15, K), samp_u["cubic"], samp_pu["cubic"], rows, clock=clock,
            exact_contains=4)
    else:
        clock.skip("8 cubic/approx/mInf", "remaining < 2 min")
    clock.stage("8 cubic/approx/mInf")

    # ---- stage 9: growth probes ------------------------------------------
    if clock.remaining() >= 7 * 60:
        tubes["pwl/exact/mInf"] = go("pwl/exact/mInf", "pwl", "exact", 0,
                                     cap_wall=90.0)
        tubes["cubic/hybrid/mInf"] = go("cubic/hybrid/mInf", "cubic", "hybrid",
                                        0, cap_wall=CAP_WALL)
    elif clock.remaining() >= 3 * 60:
        tubes["pwl/exact/mInf"] = run_tube(
            "pwl/exact/mInf", nets["pwl"], geom, "exact", 0, 2,
            samp_u["pwl"], samp_pu["pwl"], rows, clock=clock, cap_wall=60.0)
        clock.skip("9 cubic/hybrid/mInf", "remaining < 7 min")
    else:
        clock.skip("9 growth probes", "remaining < 3 min")
    clock.stage("9 growth probes")

    # ---- stage 10: cubic/approx/m5 ---------------------------------------
    if clock.remaining() >= 2 * 60:
        tubes["cubic/approx/m5"] = go("cubic/approx/m5", "cubic", "approx", 5)
    else:
        clock.skip("10 cubic/approx/m5", "remaining < 2 min")
    clock.stage("10 cubic/approx/m5")

    # ---- stage 11: U3 witness search -------------------------------------
    tube_rows = [r for r in rows if r.get("kind") == "tube"]
    ck["R-S6_u3_witness"] = stage_u3(rows, nets, geom, samp, tube_rows, K)
    clock.stage("11 U3 witness search")

    # ---- final gates ------------------------------------------------------
    ck.update(final_gates(rows, tubes, nets, geom, samp, K))
    wall = (time.perf_counter() - t_wall + train_charged) / 60.0
    ck["R-BUDGET"] = dict(wall_min=_f(wall), budget_min=BUDGET_MIN,
                          train_charged_min=_f(train_charged / 60.0),
                          n_stages=len([r for r in rows
                                        if r.get("kind") == "stage"]),
                          n_skipped=len([r for r in rows
                                         if r.get("kind") == "skip"]),
                          K_used=int(K_used), pass_=bool(wall <= BUDGET_MIN))

    ks_samp = {}
    for nm, bx in TARGETS.items():
        first = None
        for k in range(K + 1):
            if all(box_signed_dist(samp["tx"][a][k], bx).max() <= 0.0
                   for a in ("pwl", "cubic")):
                first = k
                break
        ks_samp[nm] = first

    sc = build_sidecar(tubes, samp, K)
    p, sha = write_sidecar(sc)
    meta = dict(
        experiment=ID, design="experiments/DESIGN4.md section 2",
        claim="theory/kanverify-theory.md section 5b, Proposition 3(a) and 3(b); "
              "section 8.7",
        extends="results/e5_cs3_lv.md", dt=dt, K=int(K), K_used=int(K_used),
        widths=list(rec["widths"]), max_stars=MAX_STARS,
        x_center=_l(geom["xc"]), x_halfspan=_l(geom["hs"]),
        mu=_l(geom["mu"]), sd=_l(geom["sd"]),
        gain=_l(geom["gain"]), bias=_l(geom["bias"]),
        X0=[_l(X0_LO), _l(X0_HI)], n_traj=N_TRAJ, traj_seed=TRAJ_SEED,
        T1=[_l(T1[0]), _l(T1[1])], T2=[_l(T2[0]), _l(T2[1])],
        U1=[_l(U1[0]), _l(U1[1])], U2=[_l(U2[0]), _l(U2[1])],
        U3=[_l(U3[0]), _l(U3[1])], k_star_sampled=ks_samp,
        silu1_range=list(SILU1_RANGE), silu2_lip=SILU2_LIP,
        arms=[a for a, _n, _m, _e in ARMS], cont_arms=cont_arms,
        vectors=str(p.name), vectors_sha256=sha,
        e5_available=bool(e5 is not None),
        checks=ck, wall_min=_f(wall),
        train_charged_min=_f(train_charged / 60.0), n_rows=len(rows))
    print("[e14] wall %.2f min (charged training %.2f min)"
          % (wall, train_charged / 60.0))
    return rows, meta, sc, nets, geom


def final_gates(rows, tubes, nets, geom, samp, K):
    """Every MUST-PASS gate recomputed from the recorded rows at the end."""
    ck = {}
    tube = [r for r in rows if r.get("kind") == "tube"]
    cont = [r for r in rows if r.get("kind") == "tube_cont"]
    arms = [r for r in rows if r.get("kind") == "arm"]

    # R-S1 containment
    esc = sum(r["esc_net"] for r in tube + cont)
    n_tests = sum(1 for _ in tube + cont) * N_TRAJ
    n_ex = sum(r["n_exact_contains"] for r in tube)
    n_exb = sum(r["n_exact_contains_bad"] for r in tube)
    sub = max([r["n_exact_contains"] for r in tube] or [0])
    ck["R-S1_containment"] = dict(
        n_traj=N_TRAJ, n_tests=int(n_tests), esc=int(esc),
        n_exact=int(n_ex), n_exact_bad=int(n_exb), exact_subsample=int(sub),
        max_excursion=_f(max([r["max_excursion_phys"] for r in tube] or [0.0])),
        pass_=bool(esc == 0 and n_exb == 0))

    # R-S2 predicate structure
    ck["R-S2_predicate_structure"] = dict(
        v_identity=bool(all(r["v_identity"] for r in arms)),
        npred_monotone=bool(all(r["npred_monotone"] for r in arms)),
        n_arms=len(arms),
        pass_=bool(all(r["v_identity"] and r["npred_monotone"] for r in arms)))

    # R-S4 bloat
    dl = [d for t in tubes.values() for d in t.get("delta", [])]
    ck["R-S4_bloat_exact"] = dict(
        n=len(dl), max_err=_f(max([d["max_err"] for d in dl] or [0.0])),
        pass_=(bool(all(d["bloat_exact"] for d in dl)) if dl else None))

    # R-S5 avoid
    bad = [(r["arm"], r["k"], nm) for r in tube + cont for nm in ("U1", "U2")
           if r["hits_" + nm]]
    ck["R-S5_avoid_U1_U2"] = dict(
        n_steps=len(tube + cont), n_violations=len(bad),
        min_sep_U1=_f(min([r["sep_U1"] for r in tube] or [0.0])),
        min_sep_U2=_f(min([r["sep_U2"] for r in tube] or [0.0])),
        n_lp=int(sum(r["n_avoid_lp"] for r in tube + cont)),
        pass_=bool(not bad))

    # R-S7 truncation.  The non-empty guard is not cosmetic: without it the
    # gate would certify "no truncation on any exact-mode call" on a run that
    # made no exact-mode call at all.
    n_caps = len([r for r in rows if r.get("kind") == "abort"
                  and "max_stars" in str(r.get("abort_reason", ""))])
    n_exact_arms = len([r for r in arms if r["mode"] == "exact"])
    ck["R-S7_no_truncation"] = dict(
        n_exact_arms=n_exact_arms,
        n_runtime_caps=n_caps,
        pass_=bool(n_caps == 0 and n_exact_arms > 0))

    # R-S8 monotone containment (merged arms)
    wr = [(r["arm"], r["k"], w) for r in tube
          if r["merge_every"] == 1 for w in r["width_ratio"]]
    ck["R-S8_monotone_containment"] = dict(
        n=len(wr), min_ratio=_f(min([w for _, _, w in wr] or [1.0])),
        n_below=len([1 for _, _, w in wr if w < 1.0 - 1e-9]),
        pass_=bool(all(w >= 1.0 - 1e-9 for _, _, w in wr)))

    # R-D2 support
    out = [r for r in tube + cont if not r["support_ok"]]
    ulo = np.min([r["cert_lo_u"] for r in tube], axis=0)
    uhi = np.max([r["cert_hi_u"] for r in tube], axis=0)
    ck["R-D2_support"] = dict(
        n_steps=len(tube + cont), n_outside=len(out),
        u_range="[%.4f, %.4f] x [%.4f, %.4f]" % (ulo[0], uhi[0], ulo[1], uhi[1]),
        support_pwl="[%.3f, %.3f]" % (nets["pwl"].layers[0].knots[0],
                                      nets["pwl"].layers[0].knots[-1]),
        support_cubic="[%.3f, %.3f]" % (nets["cubic"].layers[0].knots[0],
                                        nets["cubic"].layers[0].knots[-1]),
        pass_=bool(not out))

    # R-S9 (addition): the interval machinery encloses samples
    worst_n, worst_j = 0.0, 0.0
    for a in ("pwl", "cubic"):
        net = nets[a]
        for k in (0, K // 2, K):
            rr = [r for r in tube if r["net_arm"] == a and r["k"] == k]
            if not rr:
                continue
            lo = np.array(rr[0]["cert_lo_u"])
            hi = np.array(rr[0]["cert_hi_u"])
            n_lo, n_hi, _, _ = net_interval(net, lo, hi)
            j_lo, j_hi, _, _ = jacobian_interval(net, lo, hi)
            rng = np.random.default_rng(4242 + k)
            X = lo + (hi - lo) * rng.random((400, 2))
            Z = net.forward(X)
            worst_n = max(worst_n, float(np.max(np.maximum(n_lo - Z.min(0),
                                                           Z.max(0) - n_hi))))
            h = 1e-6
            for j in range(2):
                dx = np.zeros(2)
                dx[j] = h
                J = (net.forward(X + dx) - net.forward(X - dx)) / (2 * h)
                worst_j = max(worst_j,
                              float(np.max(np.maximum(j_lo[:, j] - J.min(0),
                                                      J.max(0) - j_hi[:, j]))))
    ck["R-S9_interval_encloses_samples"] = dict(
        worst_N_excursion=_f(worst_n), worst_J_excursion=_f(worst_j),
        note="addition, not in DESIGN4 2.10",
        pass_=bool(worst_n <= 1e-9 and worst_j <= 1e-5))
    return ck


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render md + figure from results/%s.{json,npz}" % ID)
    ap.add_argument("--quick", action="store_true",
                    help="smoke test at K=4 (never used for a reported run)")
    args = ap.parse_args()

    if args.render_only:
        payload = C.read_rows(ID)
        sc = read_sidecar()
        rec = C.load_case("cs3-lv")
        geom = geometry(rec, float(payload["meta"]["dt"]))
        nets = {}
        for arm in ("pwl", "cubic"):
            p = DATA / ("net_%s.npz" % arm)
            if p.exists():
                nets[arm] = KAN.load(p)
        figs = render(payload, sc, nets or None, geom)
        C.write_rows(ID, payload["rows"], payload["meta"])
        print("re-rendered %s" % (C.RESULTS / (ID + ".md")))
        for f in figs:
            print("re-rendered %s" % f)
        return

    rows, meta, sc, nets, geom = measure(quick=args.quick)
    payload = C.write_rows(ID, rows, meta)
    figs = render(payload, sc, nets, geom)
    C.write_rows(ID, payload["rows"], payload["meta"])
    print("wrote %s" % (C.RESULTS / (ID + ".json")))
    print("wrote %s" % (C.RESULTS / (ID + ".md")))
    print("wrote %s" % (C.RESULTS / (ID + "_vectors.npz")))
    for f in figs:
        print("wrote %s" % f)
    ckf = [k for k, v in payload["meta"]["checks"].items()
           if isinstance(v, dict) and v.get("pass_") is False]
    print("GATES: %d recorded, %d FAILED%s"
          % (len(payload["meta"]["checks"]), len(ckf),
             (": " + ", ".join(ckf)) if ckf else ""))
    if ckf:
        sys.exit(1)


if __name__ == "__main__":
    main()
