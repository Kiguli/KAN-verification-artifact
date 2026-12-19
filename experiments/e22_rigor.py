"""E22 -- rigorous (outward-rounded) arithmetic for a-posteriori validation of
the float64 certificates.  New code; nothing in ``kanverify/`` or in the other
experiment modules is changed, and nothing here is on any E1-E19 path.

Design (the validator is independent of the float64 pipeline's arithmetic)
------------------------------------------------------------------------
* **Interval arithmetic in NumPy with directed rounding emulated by
  ``np.nextafter``.**  IEEE-754 ``+ - * /`` are correctly rounded (round to
  nearest), so the exact result of one operation on two floats lies in
  ``[nextafter(r, -inf), nextafter(r, +inf)]`` for the computed ``r``.  Every
  elementwise interval operation below widens by one ulp each way.  Sums and
  matrix products use the a-priori bound ``|fl(sum) - sum| <= gamma_n sum|x_i|``
  (valid for any summation order, pairwise or FMA; Higham 2002, Thm 3.1 / Rump
  2012), with ``gamma_n`` over-estimated by ``(n+2) u (1+1e-6)`` and an underflow
  term.
* **Exact network semantics.**  The verified function is the mathematical KAN:
  knots ``t_j = a + j (b-a)/G`` with ``a, b`` the stored float64 grid ends taken
  as exact rationals, the stored float64 spline coefficients as exact
  rationals, and the cardinal B-spline pieces (rational polynomials) on each
  knot cell, zero on both tails.  The per-cell power basis is rebuilt from these
  rationals with outward rounding; ``kanverify.spline.to_piecewise_poly`` (a
  float Vandermonde solve) is **not** used.
* **Rigorous SiLU.**  ``exp`` by range reduction with an interval ``ln 2`` and
  a degree-``EXP_M`` Taylor polynomial with a rigorous remainder (constants from
  python-flint ``arb``); the global bounds ``sup|silu'| < 1.1`` and
  ``sup|silu''| < 0.501`` are proved by ``arb`` branch and bound
  (:func:`prove_silu_bounds`).
* **Per-edge enclosures** (:func:`edge_ranges`): for a degree-1 no-base edge the
  residual ``phi(x) - s x`` is affine on every piece, so its range is the hull
  of rigorous evaluations at the piece endpoints (exact up to rounding).  For a
  degree-3 (+SiLU) edge, which is C^2, the **second-order** sampling rule: on
  each sample interval of width ``D`` the function lies above its chord minus
  ``M2 D^2 / 8`` (the pointwise bound in the proof of Lemma ``lem:gap``,
  formalised in Lean as ``KanVerify.chord_residual_bound``), with ``M2`` a
  rigorous bound on ``|phi''|``.  Any slope is sound once the offsets are
  rigorous (Lemma ``lem:parallel`` (i)), so the float pipeline's slopes are
  used unchanged.
* **LP certificates** (:class:`RStar`): HiGHS is an *untrusted oracle*.  A
  lower bound of ``min g.a`` over ``{C a <= d}`` is recomputed from the solver's
  dual ``y >= 0`` as ``inf_{a in box} (g + C^T y).a - sup y.d`` (Neumaier and
  Shcherbina 2004), all predicate variables being box-bounded.  Emptiness of a
  region star is accepted only with a rigorous Farkas certificate.  Rounding in
  the star data (``c``, ``V``, tighten rows) is carried by a per-coordinate
  error radius ``r`` and by outward relaxation of constraint right-hand sides.
"""

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

__all__ = ["dn", "up", "prove_silu_bounds", "rsilu_pts", "RLayer",
           "edge_ranges", "RStar", "rbox_star", "r_forward", "FLINT_VERSION"]

U = 2.0 ** -53
ETA = 2.0 ** -1074
SILU_LIP = 1.1          # sup |silu'| (proved by prove_silu_bounds)
SILU_D2 = 0.501         # > sup |silu''| = 1/2 (proved by prove_silu_bounds)
TOL2 = 1e-12            # target of the second-order sampling margin
NMAX2 = 2048            # sample-interval cap of the second-order rule
EXP_M = 18              # Taylor degree of the rigorous exp

try:
    import flint
    FLINT_VERSION = flint.__version__
except Exception:            # pragma: no cover
    flint = None
    FLINT_VERSION = None


def _G(n):
    return (n + 2) * U * (1.0 + 1e-6)


def dn(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


# ================================================================ intervals

def iadd(a, b):
    return dn(a[0] + b[0]), up(a[1] + b[1])


def isub(a, b):
    return dn(a[0] - b[1]), up(a[1] - b[0])


def imul(a, b):
    p1, p2, p3, p4 = a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return dn(lo), up(hi)


def ipt(x):
    x = np.asarray(x, float)
    return x, x


def ihull(a, b):
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def idiv_pos(a, b):
    """``a / b`` for intervals with ``b > 0``."""
    q = (a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])
    lo = np.minimum(np.minimum(q[0], q[1]), np.minimum(q[2], q[3]))
    hi = np.maximum(np.maximum(q[0], q[1]), np.maximum(q[2], q[3]))
    return dn(lo), up(hi)


def iabs_max(a):
    return np.maximum(np.abs(a[0]), np.abs(a[1]))


def rsum(x, axis=-1):
    """Enclosure of the exact sum of the float array ``x`` along ``axis``."""
    x = np.asarray(x, float)
    n = x.shape[axis]
    s = np.sum(x, axis=axis)
    a = np.sum(np.abs(x), axis=axis)
    e = up(a * _G(n) + (n + 2) * ETA)
    return dn(s - e), up(s + e)


def isum(a, axis=-1):
    return rsum(a[0], axis)[0], rsum(a[1], axis)[1]


def _midrad(a):
    m = 0.5 * (a[0] + a[1])
    r = up(np.maximum(up(a[1] - m), up(m - a[0])))
    return m, r


def imv(A, x):
    """Point matrix ``A`` (exact floats) times interval ``x`` (vector or
    matrix), rigorous (Rump-style midpoint-radius)."""
    A = np.asarray(A, float)
    xm, xr = _midrad(x)
    n = A.shape[-1]
    ym = A @ xm
    aA = np.abs(A)
    e = up((aA @ np.abs(xm)) * _G(n) + (n + 2) * ETA)
    yr = up((aA @ xr) * (1.0 + _G(n)) + e)
    return dn(ym - yr), up(ym + yr)


def imm(A, x):
    """Interval matrix ``A = (Al, Ah)`` times interval ``x``."""
    Am, Ar = _midrad(A)
    y = imv(Am, x)
    xm, xr = _midrad(x)
    n = Am.shape[-1]
    extra = up((Ar @ (np.abs(xm) + xr)) * (1.0 + _G(n)) + (n + 2) * ETA)
    return dn(y[0] - extra), up(y[1] + extra)


def frac_iv(F):
    """Outward float enclosure of a Fraction."""
    f = float(F)
    lo = f if Fraction(f) <= F else float(dn(f))
    hi = f if Fraction(f) >= F else float(up(f))
    return lo, hi


# ================================================================ exp, silu

def _arb_consts():
    from flint import arb, ctx
    ctx.prec = 200
    ln2 = arb(2).log()
    inv = [arb(1)]
    for m in range(1, EXP_M + 1):
        inv.append(inv[-1] / m)
    rmax = arb("0.36")
    rem = rmax ** (EXP_M + 1) * inv[EXP_M] / (EXP_M + 1) * rmax.exp()

    def lohi(x):
        lo = float(x.lower())
        hi = float(x.upper())
        return float(dn(lo)), float(up(hi))
    ln2i = lohi(ln2)
    invi = [lohi(v) for v in inv]
    remi = lohi(rem)[1]
    return ln2i, invi, remi


if flint is not None:
    _LN2, _INVF, _REM = _arb_consts()
else:                                                     # pragma: no cover
    _LN2 = _INVF = _REM = None


def rexp_pts(y):
    """Rigorous enclosure of ``exp(y)`` for float points ``|y| <= 700``."""
    y = np.asarray(y, float)
    if np.any(np.abs(y) > 700.0):
        raise ValueError("rexp_pts: |y| > 700")
    k = np.round(y / 0.6931471805599453)
    kl = imul(ipt(k), _LN2)
    r = isub(ipt(y), kl)
    if np.any(np.maximum(np.abs(r[0]), np.abs(r[1])) > 0.36):
        raise AssertionError("rexp_pts: range reduction left |r| > 0.36")
    p = (np.full_like(y, _INVF[EXP_M][0]), np.full_like(y, _INVF[EXP_M][1]))
    for m in range(EXP_M - 1, -1, -1):
        p = imul(p, r)
        p = iadd(p, (np.full_like(y, _INVF[m][0]), np.full_like(y, _INVF[m][1])))
    p = (dn(p[0] - _REM), up(p[1] + _REM))
    ki = k.astype(np.int64)
    return np.ldexp(p[0], ki), np.ldexp(p[1], ki)


def rsilu_pts(x):
    """Rigorous enclosure of ``silu(x) = x / (1 + exp(-x))`` at float points."""
    x = np.asarray(x, float)
    lo = np.empty_like(x)
    hi = np.empty_like(x)
    big = x > 700.0
    small = x < -700.0
    mid = ~(big | small)
    if np.any(mid):
        xm = x[mid]
        e = rexp_pts(-xm)
        den = (dn(1.0 + e[0]), up(1.0 + e[1]))
        q = idiv_pos(ipt(xm), den)
        lo[mid], hi[mid] = q
    if np.any(big):          # 0 < exp(-x) < 1e-304: x/(1+e) in (x(1-1e-304), x]
        lo[big], hi[big] = dn(x[big]), x[big]
    if np.any(small):        # |silu(x)| <= |x| exp(-|x|) < 1e-290 for |x| < 1e10
        lo[small], hi[small] = -1e-290, 0.0
    return lo, hi


def rsilu_iv(a):
    """Enclosure of silu over an interval (mean value form, |silu'| < 1.1)."""
    m, r = _midrad(a)
    s = rsilu_pts(m)
    w = up(SILU_LIP * r)
    return dn(s[0] - w), up(s[1] + w)


def prove_silu_bounds(lo=-60.0, hi=60.0, max_boxes=400000):
    """Prove ``sup|silu'| < 1.1`` and ``sup|silu''| < 0.501`` on ``R`` with arb.

    On ``[lo, hi]``: bisection with ball (interval) enclosures until every box
    certifies the strict bound.  Outside, analytically: for ``x >= 60`` with
    ``s = sigma(x) in (1 - e^{-x}, 1)``, ``silu' = s + x s (1-s) <= 1 + x e^{-x}
    < 1.1`` and ``|silu''| = s(1-s)|2 + x(1-2s)| <= e^{-x}(2 + x) < 0.501``; for
    ``x <= -60``, ``s <= e^{x}`` so ``|silu'| <= e^{x}(1 + |x|)`` and
    ``|silu''| <= e^{x}(2 + |x|)``, both below ``1e-20``.  (``silu''(0) = 1/2``;
    the constant 0.501 is used because a strict bound is certifiable by
    enclosures.)
    """
    from flint import arb, ctx
    ctx.prec = 120

    def d1(X):
        s = 1 / (1 + (-X).exp())
        return s * (1 + X * (1 - s))

    def d2(X):
        s = 1 / (1 + (-X).exp())
        return s * (1 - s) * (2 + X * (1 - 2 * s))

    out = {}
    for name, fn, bound in (("silu_d1", d1, SILU_LIP), ("silu_d2", d2, SILU_D2)):
        stack = [(lo, hi)]
        n = 0
        ok = True
        while stack:
            a, b = stack.pop()
            n += 1
            if n > max_boxes or b - a < 1e-12:
                ok = False
                break
            X = arb((a + b) / 2, (b - a) / 2)
            v = fn(X)
            vmax = max(abs(float(v.upper())), abs(float(v.lower())))
            if vmax < bound:
                continue
            m = 0.5 * (a + b)
            stack += [(a, m), (m, b)]
        out[name] = dict(bound=bound, proved=bool(ok), boxes=n,
                         interval=[lo, hi])
    return out


# ============================================================ spline pieces

def _cardinal(k):
    """``M[r][j]``: coefficient of ``u**j`` of the r-th unit piece of the
    cardinal B-spline of degree ``k`` (support ``[0, k+1]``), ``u in [0, 1]``."""
    # piecewise polynomials in global x on [r, r+1]: list of coefficient lists
    pieces = {0: [[Fraction(1)]]}             # degree 0: one piece, value 1
    for d in range(1, k + 1):
        prev = pieces[d - 1]                  # d pieces for N_{0,d-1}

        def poly_mul(p, q):
            out = [Fraction(0)] * (len(p) + len(q) - 1)
            for i, a in enumerate(p):
                for j, b in enumerate(q):
                    out[i + j] += a * b
            return out

        def poly_add(p, q):
            n = max(len(p), len(q))
            return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0)
                    for i in range(n)]

        new = []
        for r in range(d + 1):
            # N_{0,d}(x) = x/d N_{0,d-1}(x) + (d+1-x)/d N_{1,d-1}(x),
            # N_{1,d-1}(x) = N_{0,d-1}(x-1): piece r of it is piece r-1 of N0.
            acc = [Fraction(0)]
            if r < d:
                acc = poly_add(acc, poly_mul([Fraction(0), Fraction(1, d)],
                                             prev[r]))
            if r >= 1:
                q = prev[r - 1]               # in x-1: shift q(x-1)
                sh = [Fraction(0)] * len(q)
                for j, a in enumerate(q):     # expand a (x-1)^j
                    for i in range(j + 1):
                        from math import comb
                        sh[i] += a * comb(j, i) * (-1) ** (j - i)
                acc = poly_add(acc, poly_mul([Fraction(d + 1, d),
                                              Fraction(-1, d)], sh))
            new.append(acc)
        pieces[d] = new
    # convert piece r (global x in [r, r+1]) to local u = x - r
    M = []
    for r, p in enumerate(pieces[k]):
        loc = [Fraction(0)] * (k + 1)
        for j, a in enumerate(p):             # a x^j = a (u + r)^j
            from math import comb
            for i in range(j + 1):
                loc[i] += a * comb(j, i) * r ** (j - i)
        M.append(loc)
    return M


class RLayer:
    """Rigorous per-cell data of one KAN layer (exact semantics).

    ``PL, PH``: ``(Q, P, C, k+1)`` outward enclosures of the coefficient of
    ``(x - t_g)**j`` on knot cell ``g`` (array index, ``C = G + 2k`` cells).
    ``TL, TH``: ``(C+1,)`` outward enclosures of the exact knots.
    """

    def __init__(self, layer):
        k = int(layer.degree)
        G = int(layer.num_cells)
        a = Fraction(float(layer.grid_min))
        b = Fraction(float(layer.grid_max))
        h = (b - a) / G
        self.k, self.G, self.C = k, G, G + 2 * k
        self.Q, self.P = int(layer.n_out), int(layer.n_in)
        kn = [a + (g - k) * h for g in range(self.C + 1)]
        T = np.array([frac_iv(t) for t in kn])
        self.TL, self.TH = T[:, 0].copy(), T[:, 1].copy()
        self.TM = 0.5 * (self.TL + self.TH)
        M = _cardinal(k)
        coef = np.asarray(layer.coef, float)              # (Q, P, G+k)
        nb = coef.shape[-1]
        D = k + 1
        PL = np.zeros((self.Q, self.P, self.C, D))
        PH = np.zeros((self.Q, self.P, self.C, D))
        for j in range(D):
            hj = frac_iv(h ** j)
            for g in range(self.C):
                acc = (np.zeros((self.Q, self.P)), np.zeros((self.Q, self.P)))
                for r in range(k + 1):
                    i = g - r
                    if i < 0 or i >= nb or M[r][j] == 0:
                        continue
                    m = frac_iv(M[r][j])
                    acc = iadd(acc, imul(ipt(coef[:, :, i]), m))
                q = idiv_pos(acc, (np.full_like(acc[0], hj[0]),
                                   np.full_like(acc[0], hj[1])))
                PL[:, :, g, j], PH[:, :, g, j] = q
        self.PL, self.PH = PL, PH
        self.W = (np.asarray(layer.w_base, float) if layer.use_base else None)

    # ---- edge batches -------------------------------------------------
    def batch(self, p, comb=None):
        """Edges leaving input ``p`` (``comb=None``) or their linear
        combinations ``comb @ phi_{., p}`` (``comb`` a ``(K, Q)`` float
        matrix).  Returns a dict usable by :func:`edge_ranges`."""
        PL, PH = self.PL[:, p], self.PH[:, p]               # (Q, C, D)
        if comb is None:
            W = None if self.W is None else ipt(self.W[:, p])
            return dict(PL=PL, PH=PH, W=W, lay=self)
        comb = np.atleast_2d(np.asarray(comb, float))
        Q, C, D = PL.shape
        q = imv(comb, (PL.reshape(Q, -1), PH.reshape(Q, -1)))
        K = comb.shape[0]
        W = None
        if self.W is not None:
            W = imv(comb, ipt(self.W[:, p]))
        return dict(PL=q[0].reshape(K, C, D), PH=q[1].reshape(K, C, D), W=W,
                    lay=self)


def _horner(PL, PH, tau):
    """Interval Horner: coefficients ``(..., D)``, ``tau`` interval
    broadcastable against ``PL[..., 0]``."""
    D = PL.shape[-1]
    p = (PL[..., D - 1], PH[..., D - 1])
    for j in range(D - 2, -1, -1):
        p = imul(p, tau)
        p = iadd(p, (PL[..., j], PH[..., j]))
    return p


def _deriv(PL, PH, order):
    """Coefficients of the ``order``-th derivative (interval)."""
    D = PL.shape[-1]
    if D <= order:
        z = np.zeros(PL.shape[:-1] + (1,))
        return z, z.copy()
    j = np.arange(order, D)
    f = np.ones(D - order)
    for o in range(order):
        f = f * (j - o)
    f = f.astype(float)
    return dn(PL[..., order:] * f), up(PH[..., order:] * f)


def _pieces_meeting(lay, l, u):
    """``[(g, a, b)]`` with ``g`` in ``-1`` (left tail) .. ``C`` (right tail):
    float sub-intervals that together contain every point of ``[l, u]``,
    the point lying in the exact piece ``g`` and in ``[a, b]``."""
    out = []
    TL, TH, C = lay.TL, lay.TH, lay.C
    if l <= TH[0]:
        out.append((-1, l, min(u, TH[0])))
    for g in range(C):
        a = max(l, TL[g])
        b = min(u, TH[g + 1])
        if a <= b:
            out.append((g, a, b))
    if u >= TL[C]:
        out.append((C, max(l, TL[C]), u))
    return out


def _tau(lay, g, x):
    """``x - t_g`` as an interval (``x`` float point array)."""
    return dn(x - lay.TH[g]), up(x - lay.TL[g])


def _eval_pts(eb, xs):
    """Rigorous ``phi_e(xs)``: ``(E, N)`` interval (spline part only), with
    the knot ambiguity resolved by the hull of both neighbouring pieces."""
    lay = eb["lay"]
    PL, PH = eb["PL"], eb["PH"]                           # (E, C, D)
    E, C, D = PL.shape
    xs = np.asarray(xs, float)
    z = np.zeros((E, 1, D))
    PLe = np.concatenate([z, PL, z], axis=1)              # tails = 0 poly
    PHe = np.concatenate([z, PH, z], axis=1)
    TLe = np.concatenate([[0.0], lay.TL[:C], [0.0]])
    THe = np.concatenate([[0.0], lay.TH[:C], [0.0]])
    ci = np.searchsorted(lay.TH, xs, side="right") - 1    # x >= TH[ci]
    amb = (ci + 1 <= C) & (xs >= lay.TL[np.minimum(ci + 1, C)])

    def ev(pid):
        pe = pid + 1                                      # -1..C -> 0..C+1
        cl = PLe[:, pe, :]                                # (E, N, D)
        ch = PHe[:, pe, :]
        tau = (dn(xs - THe[pe]), up(xs - TLe[pe]))
        return _horner(cl, ch, (tau[0][None, :], tau[1][None, :]))

    v = ev(np.clip(ci, -1, C))
    if np.any(amb):
        v2 = ev(np.clip(ci + 1, -1, C))
        v = (np.where(amb[None, :], np.minimum(v[0], v2[0]), v[0]),
             np.where(amb[None, :], np.maximum(v[1], v2[1]), v[1]))
    return v


def edge_ranges(eb, l, u, S=None, stats=None):
    """Rigorous ranges over ``[l, u]`` of a batch of ``E`` edges ``phi_e`` and
    of the residuals ``phi_e(x) - S[m, e] x``.

    Returns ``(phi_lo, phi_hi)`` of shape ``(E,)`` and ``(res_lo, res_hi)`` of
    shape ``(M, E)`` (``None`` if ``S is None``).
    """
    lay = eb["lay"]
    PL, PH, W = eb["PL"], eb["PH"], eb["W"]
    E = PL.shape[0]
    l, u = float(l), float(u)
    if not (l <= u) or not np.isfinite(l) or not np.isfinite(u):
        raise ValueError(f"edge_ranges: bad interval [{l}, {u}]")
    Sm = None if S is None else np.atleast_2d(np.asarray(S, float))
    pcs = _pieces_meeting(lay, l, u)
    affine = (W is None and PL.shape[-1] <= 2)
    if affine:
        # degree 1, no base: phi - s x affine on each piece -> endpoints
        xs = np.array(sorted({v for _, a, b in pcs for v in (a, b)}))
        vals_lo, vals_hi, rl, rh = [], [], [], []
        for g, a, b in pcs:
            pts = np.array([a, b])
            if g < 0 or g >= lay.C:
                v = (np.zeros((E, 2)), np.zeros((E, 2)))
            else:
                tau = _tau(lay, g, pts)
                v = _horner(PL[:, g, :][:, None, :].repeat(2, 1),
                            PH[:, g, :][:, None, :].repeat(2, 1),
                            (tau[0][None, :], tau[1][None, :]))
            vals_lo.append(v[0])
            vals_hi.append(v[1])
            if Sm is not None:
                sx = imul(ipt(Sm[:, :, None]), ipt(pts[None, None, :]))
                rr = isub((v[0][None], v[1][None]), sx)
                rl.append(rr[0])
                rh.append(rr[1])
        flo = np.min(np.concatenate(vals_lo, 1), 1)
        fhi = np.max(np.concatenate(vals_hi, 1), 1)
        res = None
        if Sm is not None:
            res = (np.min(np.concatenate(rl, 2), 2), np.max(np.concatenate(rh, 2), 2))
        if stats is not None:
            stats["n_affine"] = stats.get("n_affine", 0) + 1
        return (flo, fhi), res
    # ---- smooth (k >= 2) or first-order fallback (k == 1 with base)
    k = lay.k
    if k >= 2:
        d2l, d2h = _deriv(PL, PH, 2)
        M2 = np.zeros(E)
        for g, a, b in pcs:
            if g < 0 or g >= lay.C:
                continue
            tau = (dn(a - lay.TH[g]), up(b - lay.TL[g]))
            v = _horner(d2l[:, g, :], d2h[:, g, :], tau)
            M2 = np.maximum(M2, iabs_max(v))
        if W is not None:
            M2 = up(M2 + up(iabs_max(W) * SILU_D2))
        width = u - l
        n = 1 if width <= 0 else int(np.ceil(width * np.sqrt(
            max(float(np.max(M2)), 1e-300) / (8.0 * TOL2))))
        n = int(np.clip(n, 2, NMAX2)) if width > 0 else 0
        xs = np.linspace(l, u, n + 1) if n > 0 else np.array([l])
        gmax = float(up(np.max(np.diff(xs)))) if n > 0 else 0.0
        marg = up(up(M2 * up(gmax * gmax)) / 8.0)          # (E,), same any slope
        margS = marg
        mode = "second-order"
    else:
        d1l, d1h = _deriv(PL, PH, 1)
        L1 = np.zeros(E)
        for g, a, b in pcs:
            if g < 0 or g >= lay.C:
                continue
            tau = (dn(a - lay.TH[g]), up(b - lay.TL[g]))
            v = _horner(d1l[:, g, :], d1h[:, g, :], tau)
            L1 = np.maximum(L1, iabs_max(v))
        L1 = up(L1 + up(iabs_max(W) * SILU_LIP))
        width = u - l
        n = int(np.clip(np.ceil(float(np.max(L1)) * width / 2e-10), 8, 8192))
        xs = np.linspace(l, u, n + 1)
        gmax = float(up(np.max(np.diff(xs))))
        marg = up(L1 * gmax / 2.0)
        margS = None
        mode = "first-order"
    v = _eval_pts(eb, xs)
    if W is not None:
        sv = rsilu_pts(xs)
        bw = imul((W[0][:, None], W[1][:, None]), (sv[0][None, :], sv[1][None, :]))
        v = iadd(v, bw)
    flo = dn(np.min(v[0], 1) - marg)
    fhi = up(np.max(v[1], 1) + marg)
    res = None
    if Sm is not None:
        sx = imul(ipt(Sm[:, :, None]), ipt(xs[None, None, :]))
        rr = isub((v[0][None], v[1][None]), sx)
        if margS is None:      # first order: residual Lipschitz L1 + |s|
            mres = up((L1[None, :] + np.abs(Sm)) * gmax / 2.0)
        else:
            mres = np.broadcast_to(margS[None, :], Sm.shape)
        res = (dn(np.min(rr[0], 2) - mres), up(np.max(rr[1], 2) + mres))
    if stats is not None:
        stats["last_margin"] = float(np.max(marg))
        stats["n_" + mode] = stats.get("n_" + mode, 0) + 1
        stats["n_samples"] = stats.get("n_samples", 0) + len(xs)
    return (flo, fhi), res


# ===================================================== forward (re-execution)

def r_forward(RN, x):
    """Rigorous enclosure of ``N(x)`` at a float input point ``x``."""
    x = np.asarray(x, float).reshape(-1)
    cur = (x.copy(), x.copy())
    for lay in RN:
        Q, P = lay.Q, lay.P
        zl = np.empty((Q, P))
        zh = np.empty((Q, P))
        for p in range(P):
            eb = lay.batch(p)
            if cur[0][p] == cur[1][p]:
                v = _eval_pts(eb, np.array([cur[0][p]]))
                if eb["W"] is not None:
                    sv = rsilu_pts(np.array([cur[0][p]]))
                    v = iadd(v, imul((eb["W"][0][:, None], eb["W"][1][:, None]),
                                     (sv[0][None, :], sv[1][None, :])))
                zl[:, p], zh[:, p] = v[0][:, 0], v[1][:, 0]
            else:
                (fl, fh), _ = edge_ranges(eb, cur[0][p], cur[1][p])
                zl[:, p], zh[:, p] = fl, fh
        cur = isum((zl, zh), axis=1)
    return cur


# ================================================================== stars

_LP_OPTS = {"presolve": True}


class LPStats:
    def __init__(self):
        self.n_lp = 0
        self.n_ns = 0
        self.n_box_fallback = 0
        self.n_lp_fail = 0
        self.n_infeasible = 0
        self.n_farkas_ok = 0
        self.n_farkas_fail = 0
        self.max_ns_gap = 0.0          # |NS bound - LP value| (diagnostic)

    def as_dict(self):
        return dict(self.__dict__)


class RStar:
    """``{c + V a + e : C a <= d, |e| <= r}`` with box-bounded predicate
    variables ``vlo <= a <= vhi`` (the box rows are rows of ``C``).  All
    entries are floats with exact meaning; rounding of the construction is
    carried by ``r`` and by outward right-hand sides."""

    __slots__ = ("c", "V", "C", "d", "r", "vlo", "vhi", "_box", "_fbox",
                 "_empty", "st")

    def __init__(self, c, V, C, d, r, vlo, vhi, st):
        self.c, self.V, self.C, self.d = c, V, C, d
        self.r, self.vlo, self.vhi = r, vlo, vhi
        self._box = None
        self._fbox = None
        self._empty = None
        self.st = st

    @property
    def dim(self):
        return self.c.shape[0]

    @property
    def m(self):
        return self.V.shape[1]

    def vabs(self):
        return np.maximum(np.abs(self.vlo), np.abs(self.vhi))

    # ---- LP lower bounds ------------------------------------------------
    def _box_lb(self, g):
        return isum(imul(g, (self.vlo, self.vhi)))[0]

    def ns_min(self, g):
        """Rigorous lower bound of ``min g.a`` over the predicate (``g`` an
        interval vector).  Returns ``(lb, lp_value, x, status)``; ``lb`` is
        ``+inf`` iff emptiness is proved."""
        st = self.st
        gm = 0.5 * (g[0] + g[1])
        st.n_lp += 1
        res = linprog(gm, A_ub=self.C, b_ub=self.d, bounds=(None, None),
                      method="highs", options=_LP_OPTS)
        lbb = self._box_lb(g)
        if res.status == 0:
            y = np.maximum(-np.asarray(res.ineqlin.marginals, float), 0.0)
            cty = imv(self.C.T, ipt(y))
            rr = iadd(g, cty)
            t1 = isum(imul(rr, (self.vlo, self.vhi)))[0]
            yd = rsum(y * self.d)  # products: widen by one ulp each
            ydu = up(yd[1] + up(np.sum(np.abs(y * self.d)) * U * 1.0001))
            lb = float(dn(t1 - ydu))
            st.n_ns += 1
            st.max_ns_gap = max(st.max_ns_gap, abs(float(res.fun) - lb)
                                if np.isfinite(lb) else 0.0)
            if lbb > lb:
                st.n_box_fallback += 1
            return max(lb, float(lbb)), float(res.fun), res.x, 0
        if res.status == 2:
            st.n_infeasible += 1
            if self.prove_empty():
                return np.inf, np.inf, None, 2
            return float(lbb), None, None, 2
        st.n_lp_fail += 1
        st.n_box_fallback += 1
        return float(lbb), None, None, int(res.status)

    def prove_empty(self):
        """Rigorous Farkas certificate of ``{C a <= d} = {}`` (cached)."""
        if self._empty is True:
            return True
        st = self.st
        m = self.m
        p = self.C.shape[0]
        A = np.hstack([self.C, -np.ones((p, 1))])
        obj = np.zeros(m + 1)
        obj[-1] = 1.0
        bnds = [(None, None)] * m + [(-1.0, None)]
        st.n_lp += 1
        res = linprog(obj, A_ub=A, b_ub=self.d, bounds=bnds, method="highs",
                      options=_LP_OPTS)
        ok = False
        if res.status == 0 and res.fun > 0:
            y = np.maximum(-np.asarray(res.ineqlin.marginals, float), 0.0)
            g = imv(self.C.T, ipt(y))
            lhs = isum(imul(g, (self.vlo, self.vhi)))[0]
            yd = rsum(y * self.d)
            ydu = up(yd[1] + up(np.sum(np.abs(y * self.d)) * U * 1.0001))
            ok = bool(lhs > ydu)
        if ok:
            st.n_farkas_ok += 1
            self._empty = True
        else:
            st.n_farkas_fail += 1
        return ok

    def is_empty(self):
        """``True`` only with a rigorous emptiness certificate; the float
        verdict (HiGHS infeasible) is returned second."""
        st = self.st
        st.n_lp += 1
        res = linprog(np.zeros(self.m), A_ub=self.C, b_ub=self.d,
                      bounds=(None, None), method="highs", options=_LP_OPTS)
        f_empty = res.status == 2
        if res.status not in (0, 2):
            st.n_lp_fail += 1
        if not f_empty:
            return False, False
        st.n_infeasible += 1
        return self.prove_empty(), True

    def bounds(self):
        """Rigorous and float coordinate bounds (all coordinates, cached)."""
        if self._box is None:
            n = self.dim
            lo, hi = np.empty(n), np.empty(n)
            flo, fhi = np.full(n, np.nan), np.full(n, np.nan)
            for i in range(n):
                g = ipt(self.V[i])
                lb, fv, _, _ = self.ns_min(g)
                if lb == np.inf:
                    self._empty = True
                    lo[:] = np.nan
                    hi[:] = np.nan
                    break
                lo[i] = dn(dn(self.c[i] + lb) - self.r[i])
                if fv is not None:
                    flo[i] = fv + self.c[i]
                g2 = ipt(-self.V[i])
                lb2, fv2, _, _ = self.ns_min(g2)
                if lb2 == np.inf:
                    self._empty = True
                    lo[:] = np.nan
                    hi[:] = np.nan
                    break
                hi[i] = up(up(self.c[i] - lb2) + self.r[i])
                if fv2 is not None:
                    fhi[i] = -fv2 + self.c[i]
            self._box = (lo, hi)
            self._fbox = (flo, fhi)
        return self._box, self._fbox

    def lin_lb(self, w, wpred=None, const=0.0):
        """Rigorous lower bound of ``w.x + wpred.a + const`` over the star
        (``x = c + V a + e``); returns ``(lb, float_lp_value, a*)``."""
        w = np.asarray(w, float)
        g = imv(self.V.T, ipt(w))
        if wpred is not None:
            g = iadd(g, ipt(np.asarray(wpred, float)))
        cc = imv(w[None, :], ipt(self.c))
        cc = (cc[0][0], cc[1][0])
        er = float(up(rsum(np.abs(w) * self.r)[1]))
        lb, fv, ax, _ = self.ns_min(g)
        if lb == np.inf:
            return np.inf, np.inf, None
        out = float(dn(dn(dn(cc[0] + lb) - er) + const))
        fval = None if fv is None else float(fv + w @ self.c + const)
        return out, fval, ax

    # ---- constructions --------------------------------------------------
    def add_rows(self, rows, rhs):
        C = np.vstack([self.C, rows])
        d = np.concatenate([self.d, rhs])
        return RStar(self.c, self.V, C, d, self.r, self.vlo, self.vhi, self.st)

    def split_row(self, p, t_iv, upper):
        """Row for ``x_p <= t`` (``upper``) or ``x_p >= t`` with ``t`` given by
        an outward interval; the right-hand side is relaxed outward."""
        if upper:
            rhs = up(up(t_iv[1] - self.c[p]) + self.r[p])
            return self.V[p][None, :].copy(), np.array([rhs])
        rhs = up(up(self.c[p] - t_iv[0]) + self.r[p])
        return -self.V[p][None, :].copy(), np.array([rhs])

    def _affine_parts(self, S):
        """``S c`` (interval), ``fl(S V)`` and the error radius it adds."""
        P = S.shape[1]
        Sc = imv(S, ipt(self.c))
        SV = S @ self.V
        aS = np.abs(S)
        errV = up((aS @ np.abs(self.V)) * _G(P) + (P + 2) * ETA)
        rV = up((errV @ self.vabs()) * (1.0 + _G(self.m)) + (self.m + 2) * ETA)
        rS = up((aS @ self.r) * (1.0 + _G(P)) + (P + 2) * ETA)
        return Sc, SV, up(rV + rS)

    def fold(self, S, off):
        """Affine layer ``z = S x + sum_p delta_{q,p}``, ``delta`` in ``off``
        (interval ``(Q, P)``): offsets folded into the error radius."""
        Sc, SV, rr = self._affine_parts(S)
        so = isum(off, axis=1)
        tot = iadd(Sc, so)
        cm, crad = _midrad(tot)
        r = up(rr + crad)
        return RStar(cm, SV, self.C, self.d, r, self.vlo, self.vhi, self.st)

    def lift(self, S, off, phi, tighten=True):
        """The lifted star of Theorem ``thm:sound`` with rigorous offsets
        ``off`` and ranges ``phi`` (intervals ``(Q, P)``)."""
        Q, P = S.shape
        E = Q * P
        m = self.m
        Sc, SV, rr = self._affine_parts(S)
        cm, crad = _midrad(Sc)
        r = up(rr + crad)
        Eagg = np.zeros((Q, E))
        for q in range(Q):
            Eagg[q, q * P:(q + 1) * P] = 1.0
        V = np.hstack([SV, Eagg])
        ol = off[0].reshape(-1)
        oh = off[1].reshape(-1)
        C = np.vstack([np.hstack([self.C, np.zeros((self.C.shape[0], E))]),
                       np.hstack([np.zeros((E, m)), np.eye(E)]),
                       np.hstack([np.zeros((E, m)), -np.eye(E)])])
        d = np.concatenate([self.d, oh, -ol])
        vlo = np.concatenate([self.vlo, ol])
        vhi = np.concatenate([self.vhi, oh])
        if tighten:
            rows = np.zeros((E, m + E))
            rhs_hi = np.empty(E)
            rhs_lo = np.empty(E)
            va = self.vabs()
            for q in range(Q):
                for p in range(P):
                    e = q * P + p
                    s = S[q, p]
                    row = s * self.V[p]
                    erow = up(U * 1.0001 * np.abs(row) + ETA)
                    slack = up(up(rsum(erow * va)[1] * 1.0001)
                               + up(abs(s) * self.r[p]))
                    sc = imul(ipt(s), ipt(self.c[p]))
                    rows[e, :m] = row
                    rows[e, m + e] = 1.0
                    rhs_hi[e] = up(up(phi[1][q, p] - sc[0]) + slack)
                    rhs_lo[e] = up(up(sc[1] - phi[0][q, p]) + slack)
            C = np.vstack([C, rows, -rows])
            d = np.concatenate([d, rhs_hi, rhs_lo])
        return RStar(cm, V, C, d, r, vlo, vhi, self.st)


def rbox_star(lo, hi, st):
    """The input box (``lo``/``hi`` exact floats) as an :class:`RStar`."""
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    n = lo.size
    eye = np.eye(n)
    return RStar(np.zeros(n), eye, np.vstack([eye, -eye]),
                 np.concatenate([hi, -lo]), np.zeros(n), lo.copy(), hi.copy(),
                 st)
