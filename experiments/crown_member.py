"""CROWN-style backward linear bounds for KANs -- E13's own module (DESIGN4 D1).

What this is
------------
For each layer ``l`` and each input coordinate ``p`` of that layer, take
kanverify's **own** parallel relaxation over the coordinate's certified range,

    s_{q,p} x_p + o^lo_{q,p}  <=  phi_{q,p}(x_p)  <=  s_{q,p} x_p + o^hi_{q,p},

and compose these backwards through the network into a single affine form on the
input box -- no LP, no joint predicate, no solver.  That is CROWN (Zhang et al.
2018) / auto_LiRPA's backward mode, transposed from "one bound per neuron" to
"one bound per **edge**".

The relaxation *rule* is never re-derived here: :func:`kanverify.relax.parallel_relax`
and :func:`kanverify.relax.certified_range` are **called**, so the backward member
and kanverify's star path cannot diverge in the mathematics -- only the carrier
differs (an affine form on the input box, instead of a star's joint predicate).
Everything on the certified path is imported from kanverify's public API (D2); no
underscore import appears anywhere except inside :func:`reference_check`, which
is audit-only, guarded, and never on a certified path (D3).

CROWN-*style*, not CROWN (D17), and the three differences are named rather than
glossed:

1. **the slopes are equal** -- ``parallel_relax`` returns *one* slope with two
   offsets (Lemma 5/6), where textbook ReLU-CROWN uses different slopes for the
   two bounds;
2. **no alpha-optimisation** -- the per-edge slope is the chord, never tuned by
   gradient ascent on the bound.  This is the un-tuned member, which is the
   right comparison for an un-tuned star relaxation;
3. **no branch-and-bound** -- beta-CROWN's split constraints are what
   ``star-hybrid`` already does by knot cells (Lemma 4).

The one structural consequence (D18): because the two offsets *share* a slope,
backward substitution's linear part is **sign-free**.  Substituting a row ``w``
on layer ``l``'s outputs,

    sum_q w_q phi_{q,p}(x_p)
        in  (sum_q w_q s_{q,p}) x_p + [ sum_q rho(w_q, o^lo, o^hi),
                                        sum_q rho(w_q, o^hi, o^lo) ],
    rho(w, a, b) = w a if w >= 0 else w b

so the coefficient matrix ``Lam`` of the lower and the upper backward form is the
**same** matrix -- the plain product of slope matrices -- and only the scalar
offset differs.  For ReLU-CROWN the two forms carry different matrices and the
sign pattern must be tracked twice.  :func:`backward` therefore builds the two
forms by two independent passes and records their agreement in
:data:`BACKWARD_STATS` (gate ``C-EQ1``); it is a claim about kanverify's
relaxation, and if it ever fails the relaxation has stopped being parallel and
that is a finding, not a bug to route around.

Intermediate bounds (D21/D22).  Two policies, both first-class:

``crown``
    the box on layer ``l``'s *inputs* is a full backward pass from layer
    ``l-1``'s outputs to the input box, intersected elementwise with the
    per-edge IBP box ``sum_p [e_lo, e_hi]`` (both are valid enclosures, so the
    intersection is sound, and it is free);
``ibp``
    the per-edge IBP box alone; one backward pass at the end.

The elementwise intersection applies to **intermediate** boxes only -- never to
the reported output box and never to the margin, which are pure backward forms
under both policies.  That is what makes the two policies provably identical on
a depth-2 network (D22): the only intermediate box there is bounded either by a
one-layer backward pass or by ``sum_p [e_lo, e_hi]``, and the latter is never
worse, since ``e_lo`` is the certified minimum of the *true* univariate edge
(Lemma 8) while the backward form minimises an affine lower bound of it.

No ``tighten`` rows.  ``kanverify.reach._lift_relaxed`` additionally constrains
``A_{q,p} x_p + delta_{q,p}`` to the certified range ``[e_lo, e_hi]``; those rows
couple ``x`` and ``delta`` and are representable only in a joint predicate.  That
coupling is precisely what E13 exists to price (D23), so it is absent here by
construction.
"""

import numpy as np

from kanverify import KAN, Star, box_star
from kanverify.kan import KANLayer
from kanverify.relax import (SILU_LIP, certified_range, parallel_relax,
                           poly_lipschitz, silu)
from kanverify.spline import eval_piecewise_poly, knot_vector

__all__ = ["relax_coord", "relax_layer", "backward", "concretise",
           "crown_stack", "output_box", "margin", "reference_check",
           "selftest", "BACKWARD_STATS"]

#: Audit counters for ``C-EQ1``.  ``n_lam_mismatch`` must stay 0: the lower and
#: the upper backward form are built by independent passes and their coefficient
#: matrices are required to agree **bit-for-bit** (D18).
BACKWARD_STATS = dict(n_passes=0, n_lam_checked=0, n_lam_mismatch=0,
                      max_lam_diff=0.0)


# --------------------------------------------------------------- piece cache

_PIECES = {}


def _pieces(layer):
    """``layer.pieces()``, memoised.  Keyed on the layer object *and* a
    fingerprint of its coefficients, so a re-trained layer cannot be served a
    stale power basis; the layer itself is kept alive by the entry so an ``id``
    can never be recycled underneath the cache."""
    key = id(layer)
    fp = float(np.sum(layer.coef))
    ent = _PIECES.get(key)
    if ent is not None and ent[0] is layer and ent[1] == fp:
        return ent[2], ent[3]
    kn, poly = layer.pieces()
    # The knot vector is a fixed hyperparameter, not learned: assert the public
    # constructor reproduces it rather than trusting the property.
    assert np.array_equal(kn, knot_vector(layer.grid_min, layer.grid_max,
                                          layer.num_cells, layer.degree))
    if len(_PIECES) > 64:
        _PIECES.clear()
    _PIECES[key] = (layer, fp, kn, poly)
    return kn, poly


def _regions(knots, lo, hi):
    """Pieces of the global partition meeting ``[lo, hi]`` -- public
    re-derivation of ``kanverify.reach._regions`` (D20).

    Yields ``(rlo, rhi, cell)``; ``cell is None`` marks the two unbounded tails
    on which the spline part vanishes identically.  **Zero-width endpoint
    touches are dropped and positive-width slivers are kept**: assigning a
    sliver to the neighbouring cell's polynomial would apply the wrong affine
    map on it and silently break exactness (the E1 audit finding
    "cover-vs-partition at knot boundaries", ``kanverify/reach.py:104-113``).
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


def _relax_batch(pc, wb, knots, lo, hi, lip=None):
    """Parallel relaxation of a batch of ``E`` univariate edges over ``[lo, hi]``.

    ``pc`` is ``(E, n_cells, deg + 1)`` in the per-cell power basis and ``wb`` is
    ``(E,)`` or ``None``.  Reproduces all three short-circuits of
    ``kanverify.reach._relax_edges`` (D20), because omitting any of them changes
    the bound:

    * a range inside a single **tail** piece returns all zeros (Lemma 1) -- the
      network really is zero there, and an extrapolating bound would be the
      false-ROBUST of Proposition 1(i);
    * a ``use_base=False`` range inside a single **affine** cell reads slope and
      intercept straight off the coefficients, with ``off_lo == off_hi``
      bit-for-bit and no sampling margin at all -- this is what makes degree 1
      exact;
    * otherwise :func:`~kanverify.relax.parallel_relax` over the whole range, with
      ``lip`` the per-cell maximum of :func:`~kanverify.relax.poly_lipschitz` over
      the pieces the range meets plus ``|w_base| * SILU_LIP``.
    """
    E = pc.shape[0]
    regs = _regions(knots, lo, hi)
    if wb is None and len(regs) == 1:
        rlo, rhi, cell = regs[0]
        if cell is None:
            z = np.zeros(E)
            return z, z.copy(), z.copy(), z.copy(), z.copy()
        pcc = pc[:, cell, :]
        if pcc.shape[1] <= 2 or not pcc[:, 2:].any():
            slope = pcc[:, 1] if pcc.shape[1] > 1 else np.zeros(E)
            intercept = pcc[:, 0] - slope * float(knots[cell])
            v1, v2 = slope * rlo + intercept, slope * rhi + intercept
            return (slope, intercept, intercept.copy(),
                    np.minimum(v1, v2), np.maximum(v1, v2))

    def phi(x):
        x = np.asarray(x, dtype=float)
        out = eval_piecewise_poly(pc, knots, x)      # zero tails, never extrapolated
        if wb is not None:
            out = out + wb[:, None] * silu(x)[None, :]
        return out

    if lip is None:
        lip = np.zeros(E)
        for rlo, rhi, cell in regs:
            if cell is None:
                continue                             # spline part is zero there
            lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                                 float(knots[cell])))
        if wb is not None:
            lip = lip + np.abs(wb) * SILU_LIP
    return parallel_relax(phi, lip, lo, hi)


# ------------------------------------------------------------------ public API

def relax_coord(layer, p, lo, hi):
    """``(slope, off_lo, off_hi, e_lo, e_hi)``, each ``(n_out,)``, for the
    ``n_out`` edges leaving input coordinate ``p`` of ``layer`` over
    ``[lo, hi]``.  Handles multi-cell ranges and the zero tails.  Public
    re-derivation of kanverify's own rule (D20)."""
    knots, poly = _pieces(layer)
    wb = layer.w_base[:, p] if layer.use_base else None
    return _relax_batch(poly[:, p], wb, knots, float(lo), float(hi))


def relax_layer(layer, lo, hi):
    """``(A, off_lo, off_hi, e_lo, e_hi)``, each ``(n_out, n_in)``, over the box."""
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    n_out, n_in = layer.n_out, layer.n_in
    A = np.zeros((n_out, n_in))
    off_lo = np.zeros((n_out, n_in))
    off_hi = np.zeros((n_out, n_in))
    e_lo = np.zeros((n_out, n_in))
    e_hi = np.zeros((n_out, n_in))
    for p in range(n_in):
        sl, ol, oh, cl, ch = relax_coord(layer, p, lo[p], hi[p])
        A[:, p], off_lo[:, p], off_hi[:, p] = sl, ol, oh
        e_lo[:, p], e_hi[:, p] = cl, ch
    return A, off_lo, off_hi, e_lo, e_hi


def _diff_layer(layer, lo, hi, label, js):
    """The final layer relaxed **as difference edges** (D24, ``crown-elide``).

    The margin is ``sum_p (phi_{label,p} - phi_{j,p})(x_p)``, so relaxing the
    difference polynomial directly -- one :func:`parallel_relax` per ``(j, p)``,
    base weight ``w_base[label,p] - w_base[j,p]``, ``lip`` the sum of the two
    edges' Lipschitz bounds (sound: ``|f' - g'| <= |f'| + |g'|``) -- is the
    CROWN analogue of the final-layer elision ``DESIGN2.md`` 3.1(a) insists on
    for IBP.  Returns a stack entry whose ``n_out`` is ``len(js)``.
    """
    knots, poly = _pieces(layer)
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    js = np.asarray(js, int)
    J, n_in = len(js), layer.n_in
    A = np.zeros((J, n_in))
    off_lo = np.zeros((J, n_in))
    off_hi = np.zeros((J, n_in))
    e_lo = np.zeros((J, n_in))
    e_hi = np.zeros((J, n_in))
    for p in range(n_in):
        pc = poly[:, p]
        pcd = pc[label][None, :, :] - pc[js]
        wbd = (layer.w_base[label, p] - layer.w_base[js, p]
               if layer.use_base else None)
        lip_all = _edge_lip(pc, layer, p, knots, lo[p], hi[p])
        lip = lip_all[label] + lip_all[js]      # sound: |f' - g'| <= |f'| + |g'|
        sl, ol, oh, cl, ch = _relax_batch(pcd, wbd, knots, float(lo[p]),
                                          float(hi[p]), lip=lip)
        A[:, p], off_lo[:, p], off_hi[:, p] = sl, ol, oh
        e_lo[:, p], e_hi[:, p] = cl, ch
    return dict(A=A, off_lo=off_lo, off_hi=off_hi, e_lo=e_lo, e_hi=e_hi,
                lo=lo, hi=hi, js=js)


def _edge_lip(pc, layer, p, knots, lo, hi):
    """Per-edge Lipschitz bound over ``[lo, hi]`` -- kanverify's construction."""
    lip = np.zeros(pc.shape[0])
    for rlo, rhi, cell in _regions(knots, lo, hi):
        if cell is None:
            continue
        lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                             float(knots[cell])))
    if layer.use_base:
        lip = lip + np.abs(layer.w_base[:, p]) * SILU_LIP
    return lip


def _one_pass(stack, w, upper, upto):
    """One backward form.  ``upper=False`` builds the lower one."""
    Lam = np.asarray(w, dtype=float).reshape(-1).copy()
    lam = 0.0
    for ent in reversed(stack[upto:]):
        lo_off, hi_off = ent["off_lo"], ent["off_hi"]
        if upper:
            lo_off, hi_off = hi_off, lo_off
        lam += float((Lam[:, None] * np.where(Lam[:, None] >= 0.0,
                                              lo_off, hi_off)).sum())
        Lam = Lam @ ent["A"]
    return Lam, lam


def backward(stack, w, lo, hi, upto=0):
    """Backward-substitute the row vector ``w`` on the outputs of layer
    ``len(stack)-1`` down to the inputs of layer ``upto``.

    Returns ``(Lam, lam_lo, lam_hi)`` with

        Lam @ x + lam_lo  <=  w . z  <=  Lam @ x + lam_hi   on the box.

    The two forms are built by two independent passes and their coefficient
    matrices are compared bit-for-bit (D18 / ``C-EQ1``); the comparison is
    accumulated into :data:`BACKWARD_STATS`.
    """
    Lam_lo, lam_lo = _one_pass(stack, w, False, upto)
    Lam_hi, lam_hi = _one_pass(stack, w, True, upto)
    BACKWARD_STATS["n_passes"] += 2
    BACKWARD_STATS["n_lam_checked"] += 1
    if not np.array_equal(Lam_lo, Lam_hi):
        BACKWARD_STATS["n_lam_mismatch"] += 1
        BACKWARD_STATS["max_lam_diff"] = max(
            BACKWARD_STATS["max_lam_diff"],
            float(np.max(np.abs(Lam_lo - Lam_hi))))
    return Lam_lo, lam_lo, lam_hi


def concretise(Lam, lam, lo, hi, sense):
    """min (``sense=-1``) or max (``sense=+1``) of ``Lam @ x + lam`` over the box.

    Returns ``(value, x)``; ``x`` is the coordinate-wise optimiser, a **corner**
    of the box.  For a lower bound that corner is a *candidate* input and never a
    certificate of anything (D6): it optimises an affine lower bound of the
    network, not the network.
    """
    Lam = np.asarray(Lam, dtype=float).reshape(-1)
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    take_lo = (Lam >= 0.0) if sense < 0 else (Lam < 0.0)
    x = np.where(take_lo, lo, hi)
    return float(Lam @ x + lam), x


def crown_stack(net, lo, hi, intermediates="crown", boxes=None):
    """Relaxation stack + per-layer certified input boxes.

    ``intermediates`` in ``{"crown", "ibp", "star"}``.  ``"star"`` is the
    decisive-test policy of D35: the boxes are supplied by the caller (from
    ``Star.bounds`` on ``reach(..., mode="approx", tighten=False)``) so that
    ``crown`` and the star carrier are compared with their intermediate ranges
    *forced equal*.

    Returns ``(stack, boxes, n_backward_passes)``; ``boxes[l]`` is the certified
    input box of layer ``l``.
    """
    if intermediates not in ("crown", "ibp", "star"):
        raise ValueError(f"unknown intermediates policy {intermediates!r}")
    if intermediates == "star" and boxes is None:
        raise ValueError("intermediates='star' needs the star boxes (D35)")
    L = len(net.layers)
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    blo, bhi = [lo], [hi]
    stack, n_bp = [], 0
    for li, layer in enumerate(net.layers):
        if intermediates == "star":
            cur_lo = np.asarray(boxes[li][0], float)
            cur_hi = np.asarray(boxes[li][1], float)
        else:
            cur_lo, cur_hi = blo[li], bhi[li]
        A, ol, oh, el, eh = relax_layer(layer, cur_lo, cur_hi)
        stack.append(dict(A=A, off_lo=ol, off_hi=oh, e_lo=el, e_hi=eh,
                          lo=cur_lo, hi=cur_hi))
        if li + 1 >= L:
            break
        ibp_lo, ibp_hi = el.sum(axis=1), eh.sum(axis=1)
        if intermediates == "ibp":
            nlo, nhi = ibp_lo, ibp_hi
        elif intermediates == "star":
            nlo = np.asarray(boxes[li + 1][0], float)
            nhi = np.asarray(boxes[li + 1][1], float)
        else:
            nlo = np.empty(layer.n_out)
            nhi = np.empty(layer.n_out)
            for q in range(layer.n_out):
                w = np.zeros(layer.n_out)
                w[q] = 1.0
                Lam, llo, lhi = backward(stack, w, lo, hi)
                nlo[q] = concretise(Lam, llo, lo, hi, -1)[0]
                nhi[q] = concretise(Lam, lhi, lo, hi, +1)[0]
                n_bp += 1
            # Both are valid enclosures, so the intersection is sound -- and it
            # is free.  This is what auto_LiRPA does (D22).
            nlo, nhi = np.maximum(nlo, ibp_lo), np.minimum(nhi, ibp_hi)
        blo.append(nlo)
        bhi.append(nhi)
    return stack, list(zip(blo, bhi)), n_bp


def output_box(net, lo, hi, intermediates="crown", stack=None):
    """Certified ``(cert_lo, cert_hi)`` on the network output.

    A pure backward form under **both** policies: the elementwise IBP
    intersection of D22 applies to intermediate boxes only, which is what makes
    the two policies provably identical at depth 2.
    """
    if stack is None:
        stack = crown_stack(net, lo, hi, intermediates=intermediates)
    st, _, _ = stack
    n_out = net.widths[-1]
    clo = np.empty(n_out)
    chi = np.empty(n_out)
    for q in range(n_out):
        w = np.zeros(n_out)
        w[q] = 1.0
        Lam, llo, lhi = backward(st, w, lo, hi)
        clo[q] = concretise(Lam, llo, lo, hi, -1)[0]
        chi[q] = concretise(Lam, lhi, lo, hi, +1)[0]
    return clo, chi


def margin(net, lo, hi, label, intermediates="crown", elide=False, stack=None):
    """Certified lower bound on ``min_{j != label} (z_label - z_j)`` over the box,
    plus the coordinate-wise argmin of the concretisation as a **candidate**
    input (never a witness by itself -- D6).

    Returns a dict with ``bound``, ``x`` (the candidate), ``j`` (the runner-up
    that attains the bound), ``per_j`` and ``n_backward_passes``.
    """
    if stack is None:
        stack = crown_stack(net, lo, hi, intermediates=intermediates)
    st, boxes, n_bp = stack
    lo = np.asarray(lo, dtype=float).reshape(-1)
    hi = np.asarray(hi, dtype=float).reshape(-1)
    n_out = net.widths[-1]
    js = [j for j in range(n_out) if j != label]
    best, bx, bj, per_j = np.inf, None, None, {}
    if elide:
        ent = _diff_layer(net.layers[-1], boxes[-1][0], boxes[-1][1], label, js)
        st2 = st[:-1] + [ent]
        for k, j in enumerate(js):
            w = np.zeros(len(js))
            w[k] = 1.0
            Lam, llo, _ = backward(st2, w, lo, hi)
            v, x = concretise(Lam, llo, lo, hi, -1)
            per_j[j] = v
            if v < best:
                best, bx, bj = v, x, j
            n_bp += 1
    else:
        for j in js:
            w = np.zeros(n_out)
            w[label], w[j] = 1.0, -1.0
            Lam, llo, _ = backward(st, w, lo, hi)
            v, x = concretise(Lam, llo, lo, hi, -1)
            per_j[j] = v
            if v < best:
                best, bx, bj = v, x, j
            n_bp += 1
    return dict(bound=float(best), x=bx, j=bj, per_j=per_j,
                n_backward_passes=int(n_bp))


# ------------------------------------------------------------------- audits

def reference_check(net, n=30, seed=0):
    """AUDIT ONLY (D3).  Compares :func:`relax_coord` against
    ``kanverify.reach._relax_edges`` on ``n`` random ``(layer, p, lo, hi)`` draws.

    The private symbols are imported **inside this function body**, guarded, so
    that no certified path in this module ever touches one.  If the import
    fails the check records ``reference_available=False`` and ``C-EQ0`` is
    reported as ``n/a``, loudly -- never as a pass.
    """
    try:
        from kanverify.reach import _regions as _ref_regions
        from kanverify.reach import _relax_edges
    except ImportError as exc:                                   # pragma: no cover
        return dict(reference_available=False, reason=str(exc), n=0,
                    max_abs_diff=None, n_region_disagree=None)

    nets = net if isinstance(net, (list, tuple)) else [net]
    layers = [ly for nt in nets for ly in nt.layers]
    rng = np.random.default_rng(seed)
    worst, n_reg_bad, done = 0.0, 0, 0
    for _ in range(int(n)):
        ly = layers[int(rng.integers(len(layers)))]
        p = int(rng.integers(ly.n_in))
        span = ly.grid_max - ly.grid_min
        h = span / ly.num_cells
        a = ly.grid_min - 1.5 * h + (span + 3.0 * h) * float(rng.random())
        b = a + float(rng.random()) * 0.9 * span
        knots, poly = _pieces(ly)
        got = relax_coord(ly, p, a, b)
        ref = _relax_edges(ly, knots, poly, p, a, b)
        worst = max(worst, max(float(np.max(np.abs(np.asarray(g) - np.asarray(r))))
                               for g, r in zip(got, ref)))
        if _regions(knots, a, b) != _ref_regions(knots, a, b):
            n_reg_bad += 1
        done += 1
    return dict(reference_available=True, n=done, max_abs_diff=float(worst),
                n_region_disagree=int(n_reg_bad))


def selftest(seed=0):
    """The three cheap invariants of ``C-EQ1`` / ``C-EQ2`` / ``C-EQ3``."""
    out = {}

    # -- C-EQ1: the lower and the upper backward form share their matrix.
    before = dict(BACKWARD_STATS)
    net = KAN([3, 4, 4, 2], seed=int(seed), degree=3, use_base=True,
              num_cells=4, grid_min=-1.6, grid_max=1.6)
    rng = np.random.default_rng(seed)
    n_eq1 = 0
    for _ in range(8):
        x0 = rng.uniform(-0.8, 0.8, size=3)
        eps = float(rng.uniform(0.02, 0.25))
        for pol in ("crown", "ibp"):
            st = crown_stack(net, x0 - eps, x0 + eps, intermediates=pol)
            margin(net, x0 - eps, x0 + eps, 0, stack=st)
            output_box(net, x0 - eps, x0 + eps, stack=st)
            n_eq1 += 1
    out["eq1_n_queries"] = n_eq1
    out["eq1_n_checked"] = (BACKWARD_STATS["n_lam_checked"]
                            - before["n_lam_checked"])
    out["eq1_n_mismatch"] = (BACKWARD_STATS["n_lam_mismatch"]
                             - before["n_lam_mismatch"])
    out["eq1_pass"] = bool(out["eq1_n_mismatch"] == 0 and out["eq1_n_checked"] > 0)

    # -- C-EQ2: degree 1, no base, range inside one cell -> exact affine.
    ly = KANLayer(2, 3, grid_min=-1.6, grid_max=1.6, num_cells=4, degree=1,
                  use_base=False, seed=int(seed) + 1)
    knots = ly.knots
    c0, c1 = float(knots[3]), float(knots[4])           # one interior cell
    a = c0 + 0.2 * (c1 - c0)
    b = c0 + 0.7 * (c1 - c0)
    A, ol, oh, el, eh = relax_layer(ly, [a, a], [b, b])
    out["eq2_off_equal"] = bool(np.array_equal(ol, oh))
    one = KAN([2, 3], seed=0, grid_min=-1.6, grid_max=1.6, num_cells=4,
              degree=1, use_base=False)
    one.layers[0] = ly
    st = crown_stack(one, [a, a], [b, b], intermediates="ibp")
    w = np.array([1.0, -1.0, 0.5])
    Lam, llo, lhi = backward(st[0], w, [a, a], [b, b])
    v, x = concretise(Lam, llo, [a, a], [b, b], -1)
    true_v = float(one.forward(x[None, :])[0] @ w)
    # the same object through the star carrier, exact affine image, no reach
    sb = box_star(np.array([a, a]), np.array([b, b]))
    img = sb.affine_map(A, ol.sum(axis=1))
    slo, shi = img.bounds()
    star_v = float(min(np.array([np.dot(w, img.c + img.V @ al)
                                 for al in _corners([a, a], [b, b])])))
    out["eq2_backward_vs_true"] = abs(v - true_v)
    out["eq2_backward_vs_star"] = abs(v - star_v)
    out["eq2_star_box_finite"] = bool(np.all(np.isfinite(slo))
                                      and np.all(np.isfinite(shi)))
    out["eq2_pass"] = bool(out["eq2_off_equal"]
                           and out["eq2_backward_vs_true"] <= 1e-12
                           and out["eq2_backward_vs_star"] <= 1e-12)

    # -- C-EQ3: a box strictly beyond the grid support of a pwl net is zero.
    # The claim is about the *edge*, so it is tested where the whole network is
    # one layer of edges (Proposition 1(iii)).  On a deeper net only the first
    # layer's output is identically zero: the next layer then sees the in-grid
    # point 0 and answers with its own value there, which is a statement about
    # composition, not a leak -- so it is recorded separately rather than
    # folded into the gate.
    pw1 = KAN([2, 2], seed=int(seed) + 2, grid_min=-1.6, grid_max=1.6,
              num_cells=16, degree=1, use_base=False)
    ly0 = pw1.layers[0]
    sup_hi = (ly0.grid_max
              + ly0.degree * (ly0.grid_max - ly0.grid_min) / ly0.num_cells)
    a3, b3 = sup_hi + 0.5, sup_hi + 1.5
    sl, ol3, oh3, el3, eh3 = relax_coord(ly0, 0, a3, b3)
    zero_coord = bool(not np.any(sl) and not np.any(ol3) and not np.any(oh3)
                      and not np.any(el3) and not np.any(eh3))
    clo, chi = output_box(pw1, [a3, a3], [b3, b3], intermediates="crown")
    fwd = pw1.forward(np.array([[a3, a3], [b3, b3], [0.5 * (a3 + b3)] * 2]))
    out["eq3_coord_zero"] = zero_coord
    out["eq3_box_zero"] = bool(np.array_equal(clo, np.zeros_like(clo))
                               and np.array_equal(chi, np.zeros_like(chi)))
    out["eq3_forward_max_abs"] = float(np.max(np.abs(fwd)))
    out["eq3_pass"] = bool(zero_coord and out["eq3_box_zero"]
                           and out["eq3_forward_max_abs"] == 0.0)
    pw2 = KAN([2, 4, 2], seed=int(seed) + 2, grid_min=-1.6, grid_max=1.6,
              num_cells=16, degree=1, use_base=False)
    _, bx2, _ = crown_stack(pw2, [a3, a3], [b3, b3], intermediates="crown")
    clo2, chi2 = output_box(pw2, [a3, a3], [b3, b3], intermediates="crown")
    f0 = pw2.forward(np.array([[a3, a3]]))[0]
    out["eq3_depth2_hidden_zero"] = bool(
        np.array_equal(bx2[1][0], np.zeros_like(bx2[1][0]))
        and np.array_equal(bx2[1][1], np.zeros_like(bx2[1][1])))
    out["eq3_depth2_degenerate"] = float(np.max(np.abs(chi2 - clo2)))
    out["eq3_depth2_equals_f0"] = float(np.max(np.abs(clo2 - f0)))
    return out


def _corners(lo, hi):
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    d = lo.shape[0]
    sg = np.array(np.meshgrid(*[[0.0, 1.0]] * d)).reshape(d, -1).T
    return lo + (hi - lo) * sg
