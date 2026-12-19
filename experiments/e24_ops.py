"""E24 helper: KAN networks as auto_LiRPA / alpha,beta-CROWN (GenBaB) models.

Two encodings of a degree-3 + SiLU KAN, both evaluated in float64:

``generic`` (GenBaB-generic)
    Only operators auto_LiRPA already has.  Per layer, every input node
    ``x_p`` feeds (i) the shared truncated powers ``relu(x_p - t_g)**3`` over
    the extended knots (one-sided form) or, in the ``centered`` form,
    ``relu(t_g - x_p)**3`` left of a middle knot, ``relu(x_p - t_g)**3`` from
    it on, plus the cubic polynomial part ``sum_j c_j (x_p - t_m)**j`` (``j =
    1, 2, 3`` via ``pow``); (ii) the base branch ``x_p * sigmoid(x_p)``.  A
    linear layer then combines them with the per-edge coefficients
    ``a_{q,p,g}`` and ``w_base[q,p]``.  Exactness: a C^2 cubic spline that
    vanishes left of ``t_0`` equals ``sum_g a_g (x - t_g)_+^3`` with
    ``a_g = c3[g] - c3[g-1]`` (the jumps of ``S'''/6``); its right zero tail is
    reproduced only through cancellation (checked numerically by the caller).

``bspline`` (GenBaB + B-spline operator)
    A custom auto_LiRPA operator ``custom::KANEdges`` (:class:`BoundKANEdges`)
    computes all ``Q x P`` edges of a layer from its ``P`` inputs (output
    ``y[b, q*P + p] = phi_{q,p}(x[b, p])``), followed by an unweighted sum.
    Its linear bounds are the parallel-relaxation family of the native
    members: lower line ``a_lo x + o_lo(a_lo)``, upper ``a_hi x + o_hi(a_hi)``,
    slopes initialised at the chord and optimisable (alpha), offsets
    certified on the current input interval of every edge.  Because one
    operator reads ``x_p`` for all ``Q`` edges, a GenBaB split on ``x_p``
    tightens all of them (``share=True``).  ``share=False`` first copies every
    input once per edge through a 0/1 linear layer, so each edge has its own
    pre-activation node and a split tightens one edge only (per-operator
    branching, the way GenBaB treats elementwise activations).  ``combine=True``
    relaxes the last layer through the combined edges ``g_{k,p} = sum_q
    C[k,q] phi_{q,p}`` of the property's linear functionals (the native
    members' default), so the model outputs the functionals directly.

Certified offsets (``cert="c2"``, the default).  Every KAN edge is C^2
(cubic B-splines with simple knots, zero tails included, plus SiLU), and
``phi(x) - a x`` has the same second derivative as ``phi``.  With
``M2 >= max |phi''|`` on ``[l, u]`` and ``n`` uniform sub-intervals of width
``h``, piecewise-linear interpolation error gives

    min_[l,u] (phi - a x)  >=  min_i (phi(x_i) - a x_i) - M2 h^2 / 8,

and dually for the max.  ``M2`` is exact for the spline part (``S''`` is
continuous piecewise linear, so its maximum modulus on ``[l, u]`` is attained
at ``l``, ``u`` or a knot inside) plus ``|w_base| * 0.5`` (``max |silu''| =
0.5`` at 0).  The margin is independent of the slope, so the sampled offsets
are certified for every alpha iterate and are differentiable in the slopes
(envelope theorem).  ``cert="lip1"`` instead uses the native members'
first-order rule (kanverify.relax.certified_range: Lipschitz constant
``lip(phi) + |a|``, ``nu = clip(ceil(Lambda w / 2e-10), 8, 8192)`` intervals)
-- only for the certificate ablation on small networks, it is slow.

Nothing here edits kanverify/ or the native members.
"""

import math
import os
import sys
import types

import numpy as np

# complete_verifier directory of the released alpha,beta-CROWN (as E18's
# E18_ABCROWN_DIR); empty if its ``api`` module is already importable
ABCROWN_DIR = os.environ.get("E24_ABCROWN_DIR",
                             os.environ.get("E18_ABCROWN_DIR", ""))

_T = {}

SILU_D2 = 0.5          # max |silu''(x)| = 0.5 at x = 0
NSAMP_SMALL = 64       # sub-intervals per edge interval (layers <= 2000 edges)
NSAMP_LARGE = 32       # sub-intervals per edge interval (larger layers)


def torch_setup():
    if "torch" in _T:
        return _T["torch"]
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_default_dtype(torch.float64)
    _T["torch"] = torch
    return torch


def abc_import():
    """alpha,beta-CROWN python API (skl2onnx stubbed as in E18: the Windows
    application-control policy blocks a scikit-learn DLL it drags in)."""
    if "api" in _T:
        return _T["api"]
    torch_setup()
    for m in ("skl2onnx", "skl2onnx.helpers", "skl2onnx.helpers.onnx_helper"):
        sys.modules.setdefault(m, types.ModuleType(m))
    for a in ("select_model_inputs_outputs", "save_onnx_model",
              "enumerate_model_node_outputs"):
        setattr(sys.modules["skl2onnx.helpers.onnx_helper"], a, None)
    if ABCROWN_DIR and ABCROWN_DIR not in sys.path:
        sys.path.insert(0, ABCROWN_DIR)
    import api
    _T["api"] = api
    return api


# ====================================================================
#                     edge data (numpy -> torch)
# ====================================================================

class EdgeSet:
    """``Q x P`` univariate functions on a shared uniform knot vector:
    ``phi_{q,p}(x) = sum_cell 1[x in cell] poly[q,p,cell](x - t_cell)
    + wb[q,p] silu(x)``, identically ``wb silu`` outside the knots."""

    def __init__(self, knots, poly, wb, nsamp=None, cert="c2"):
        torch = torch_setup()
        self.knots_np = np.asarray(knots, float)
        self.poly_np = np.asarray(poly, float)              # (Q, P, Nc, D)
        self.wb_np = None if wb is None else np.asarray(wb, float)
        self.Q, self.P, self.Nc, self.D = self.poly_np.shape
        self.knots = torch.as_tensor(self.knots_np)
        self.poly = torch.as_tensor(self.poly_np)
        self.wb = None if wb is None else torch.as_tensor(self.wb_np)
        self.h = float(self.knots_np[1] - self.knots_np[0])
        self.nsamp = int(nsamp or (NSAMP_SMALL if self.Q * self.P <= 2000
                                   else NSAMP_LARGE))
        self.cert = cert
        # rounding allowance (E24 revision): relative tolerance added to the
        # c2 offsets, times (1 + max|phi| + |a| max|x|) on the interval; covers
        # the power-basis vs Cox-de Boor evaluation difference that the c2
        # margin M2 h^2/8 alone does not (E24-b).  0 = as registered.
        self.rtol = float(os.environ.get("E24_ROUND", "0")) if cert == "c2"             else 0.0
        # |S''| at every knot (S'' is continuous piecewise linear)
        d2l = 2.0 * self.poly_np[..., 2] if self.D > 2 else \
            np.zeros(self.poly_np.shape[:-1])
        last = self.poly_np[..., -1, :]
        d2r = (2.0 * last[..., 2] + 6.0 * last[..., 3] * self.h) \
            if self.D > 3 else (2.0 * last[..., 2] if self.D > 2 else
                                np.zeros(last.shape[:-1]))
        self.d2knot = torch.as_tensor(np.abs(np.concatenate(
            [d2l, d2r[..., None]], -1)))                     # (Q, P, Nc+1)
        self.silu_d2 = None if wb is None else torch.as_tensor(
            np.abs(self.wb_np) * SILU_D2)

    # ---------------------------------------------------------- evaluation
    def _feat(self, X, deriv=0):
        """Per-cell power features of X (..., P, S): returns (..., P, S, Nc, D)
        with the one-hot cell mask (zero outside the knots)."""
        torch = _T["torch"]
        t0 = self.knots[0]
        g = torch.floor((X - t0) / self.h).clamp(0, self.Nc - 1).long()
        inside = (X >= self.knots[0]) & (X <= self.knots[-1])
        s = X - self.knots[g]
        oh = torch.nn.functional.one_hot(g, self.Nc).to(X.dtype)
        oh = oh * inside[..., None].to(X.dtype)
        if deriv == 0:
            pw = torch.stack([s ** j for j in range(self.D)], -1)
        else:   # second derivative features
            cols = []
            for j in range(self.D):
                cols.append(j * (j - 1) * s ** (j - 2) if j >= 2
                            else torch.zeros_like(s))
            pw = torch.stack(cols, -1)
        return oh[..., :, None] * pw[..., None, :]

    def eval(self, X):
        """X (..., P, S) -> (..., Q, P, S)."""
        torch = _T["torch"]
        F = self._feat(X)
        out = torch.einsum("...psgd,qpgd->...qps", F, self.poly)
        if self.wb is not None:
            out = out + self.wb[..., None] * torch.nn.functional.silu(
                X)[..., None, :, :]
        return out

    def forward(self, x):
        """x (B, P) -> (B, Q*P) laid out q-major (gather form: cheap and
        differentiable, used by the forward pass and the attacks)."""
        torch = _T["torch"]
        if not hasattr(self, "_poly_pg"):
            self._poly_pg = self.poly.permute(1, 2, 0, 3).contiguous()
        g = torch.floor((x - self.knots[0]) / self.h).clamp(
            0, self.Nc - 1).long()                           # (B, P)
        inside = ((x >= self.knots[0]) & (x <= self.knots[-1])).to(x.dtype)
        s = x - self.knots[g]
        pw = torch.stack([s ** j for j in range(self.D)], -1)   # (B, P, D)
        cf = self._poly_pg[torch.arange(self.P), g]          # (B, P, Q, D)
        y = torch.einsum("bpqd,bpd->bqp", cf, pw) * inside[:, None, :]
        if self.wb is not None:
            y = y + self.wb * torch.nn.functional.silu(x)[:, None, :]
        return y.reshape(y.shape[0], self.Q * self.P)

    def d2max(self, l, u):
        """Sound max |phi''| on [l, u] per edge: (B, P) -> (B, Q, P)."""
        torch = _T["torch"]
        E = torch.stack([l, u], -1)                         # (B, P, 2)
        d2e = torch.einsum("...psgd,qpgd->...qps", self._feat(E, 2),
                           self.poly).abs().amax(-1)        # (B, Q, P)
        kn = self.knots
        m = ((kn[None, None, :] >= l[..., None]) &
             (kn[None, None, :] <= u[..., None])).to(l.dtype)   # (B, P, Nk)
        d2k = (m[..., None, :, :] * self.d2knot).amax(-1)   # (B, Q, P)
        out = torch.maximum(d2e, d2k)
        if self.silu_d2 is not None:
            out = out + self.silu_d2
        return out

    def samples(self, l, u):
        torch = _T["torch"]
        n = self.nsamp
        t = torch.linspace(0.0, 1.0, n + 1, dtype=l.dtype)
        X = l[..., None] + (u - l)[..., None] * t           # (B, P, S)
        X[..., 0], X[..., -1] = l, u
        return X

    def relax_base(self, l, u):
        """Sampled values, certified margin, chord and scale: shapes
        X (B,P,S), Phi (B,Q,P,S), marg (B,Q,P), chord (B,Q,P), scale (B,Q,P).
        ``marg`` is the c2 margin; for ``cert='lip1'`` see :meth:`offsets`."""
        torch = _T["torch"]
        X = self.samples(l, u)
        Phi = self.eval(X)
        w = (u - l)[..., None, :]
        hs = w / self.nsamp
        marg = self.d2max(l, u) * hs * hs / 8.0
        ok = w > 0
        wsafe = torch.where(ok, w, torch.ones_like(w))
        chord = torch.where(ok, (Phi[..., -1] - Phi[..., 0]) / wsafe,
                            torch.zeros_like(Phi[..., 0]))
        rng = Phi.amax(-1) - Phi.amin(-1)
        scale = torch.where(ok, rng / wsafe, torch.zeros_like(rng)) + 1e-6
        return X, Phi, marg, chord, scale

    def offsets(self, X, Phi, marg, a, side, l=None, u=None):
        """Certified offset of slope ``a`` (broadcast (..., B, Q, P)):
        side -1: lower offset, +1: upper offset."""
        R = Phi - a[..., None] * X[..., None, :, :]
        if self.cert == "lip1":
            return self._lip1_offsets(a, side, l, u)
        if self.rtol > 0:
            marg = marg + self.rtol * (
                1.0 + Phi.abs().amax(-1)
                + a.abs() * X.abs().amax(-1)[..., None, :])
        if side < 0:
            return R.amin(-1) - marg
        return R.amax(-1) + marg

    # native first-order certificate (ablation only, numpy, slow)
    def _lip1_offsets(self, a, side, l, u):
        torch = _T["torch"]
        from kanverify.relax import certified_range
        import alpha_crown_member as AC
        an = a.detach().cpu().numpy()
        ln = l.detach().cpu().numpy()
        un = u.detach().cpu().numpy()
        lead = an.shape[:-2]
        out = np.empty(an.shape)
        A2 = an.reshape((-1,) + an.shape[-3:])               # (M, B, Q, P)
        O2 = out.reshape(A2.shape)
        for b in range(A2.shape[1]):
            for p in range(self.P):
                lo_, hi_ = float(ln[b, p]), float(un[b, p])
                pc = self.poly_np[:, p]
                wbp = None if self.wb_np is None else self.wb_np[:, p]
                S = A2[:, b, :, p]                          # (M, Q)
                if side < 0:
                    O2[:, b, :, p] = AC.coord_offsets(pc, wbp, self.knots_np,
                                                      lo_, hi_, S)[0]
                else:
                    O2[:, b, :, p] = AC.coord_offsets(pc, wbp, self.knots_np,
                                                      lo_, hi_, S, S)[1]
        del lead
        return torch.as_tensor(out, dtype=a.dtype)

    def range(self, l, u):
        """Certified range of every edge on [l, u]: (B, Q*P) each."""
        X, Phi, marg, _, _ = self.relax_base(l, u)
        if self.rtol > 0:
            marg = marg + self.rtol * (1.0 + Phi.abs().amax(-1))
        lo = Phi.amin(-1) - marg
        hi = Phi.amax(-1) + marg
        if self.cert == "lip1":
            torch = _T["torch"]
            z = torch.zeros_like(lo)
            lo = self._lip1_offsets(z, -1, l, u)
            hi = self._lip1_offsets(z, +1, l, u)
        Q, P = self.Q, self.P
        return (lo.reshape(*lo.shape[:-2], Q * P),
                hi.reshape(*hi.shape[:-2], Q * P))

    # ---------------------------------------------------- branch points
    def branch_points(self, lb, ub, mode):
        """GenBaB branch point per input node: (B, P) -> (B, P, 1).

        ``knot``: the native rule -- the knot strictly inside (lb, ub) nearest
        the midpoint, the midpoint if there is none.  ``opt``: GenBaB's
        branching-point objective (bp_opt.py: sum over the two children of the
        integrated gap between the upper and lower line, plus the range term)
        minimised online over 15 candidates per node, summed over the node's
        edges -- a per-edge version of the offline lookup table, which GenBaB
        cannot build for a parameterised operator."""
        torch = _T["torch"]
        mid = 0.5 * (lb + ub)
        if mode == "knot":
            kn = self.knots
            w = (ub - lb)[..., None]
            ins = (kn > lb[..., None] + 1e-9 * w) & (kn < ub[..., None] - 1e-9 * w)
            diff = (kn - mid[..., None]).abs()
            d = torch.where(ins, diff, torch.full_like(diff, float("inf")))
            j = d.argmin(-1)
            has = ins.any(-1)
            pt = torch.where(has, kn[j], mid)
            return pt[..., None]
        if mode == "opt":
            ratios = torch.linspace(0.0, 1.0, 17, dtype=lb.dtype)[1:-1]
            best, best_pt = None, mid.clone()
            for r in ratios:
                pt = lb + (ub - lb) * r
                loss = self._gap_area(lb, pt) + self._gap_area(pt, ub)
                if best is None:
                    best, best_pt = loss, pt
                else:
                    imp = loss < best
                    best = torch.where(imp, loss, best)
                    best_pt = torch.where(imp, pt, best_pt)
            return best_pt[..., None]
        return mid[..., None]

    def _gap_area(self, l, u):
        X, Phi, marg, chord, _ = self.relax_base(l, u)
        R = Phi - chord[..., None] * X[..., None, :, :]
        gap = (R.amax(-1) - R.amin(-1) + 2 * marg)          # (B, Q, P)
        return (gap * (u - l)[..., None, :]).sum(-2)        # (B, P)


# ====================================================================
#                 the custom operator and its Bound class
# ====================================================================

REG = {}


def _make_op():
    torch = torch_setup()

    class KANEdgesOp(torch.autograd.Function):
        @staticmethod
        def symbolic(g, x, key):
            return g.op("custom::KANEdges", x, key_i=key)

        @staticmethod
        def forward(ctx, x, key):
            return REG[key].forward(x)

    class KANEdges(torch.nn.Module):
        def __init__(self, key):
            super().__init__()
            self.key = int(key)

        def forward(self, x):
            if torch.jit.is_tracing():
                return KANEdgesOp.apply(x, self.key)
            return REG[self.key].forward(x)       # differentiable (attacks)

    return KANEdgesOp, KANEdges


def _make_bound():
    torch = torch_setup()
    from auto_LiRPA.operators import BoundOptimizableActivation

    class BoundKANEdges(BoundOptimizableActivation):
        def __init__(self, attr=None, inputs=None, output_index=0,
                     options=None):
            super().__init__(attr, inputs, output_index, options)
            self.key = int(attr["key"])
            self.ed = REG[self.key]
            self.splittable = True
            self.requires_input_bounds = [0]
            self.use_default_ibp = False

        def forward(self, x):
            return self.ed.forward(x)

        def interval_propagate(self, *v):
            l, u = v[0]
            return self.ed.range(l, u)

        def get_split_mask(self, lower, upper, input_index):
            return (upper - lower) > 1e-9

        def get_unstable_mask(self, lower, upper):
            return (upper - lower) > 1e-9

        def _init_opt_parameters_impl(self, size_spec, name_start=None,
                                      **kwargs):
            l = self.inputs[0].lower
            return torch.zeros(4, size_spec, *l.shape[:-1], self.ed.Q,
                               self.ed.P, device=l.device, dtype=l.dtype)

        def bound_relax(self, x, init=False, dim_opt=None):
            raise NotImplementedError("BoundKANEdges uses bound_backward")

        def bound_backward(self, last_lA, last_uA, x, start_node=None,
                           start_shape=None, reduce_bias=True,
                           unstable_idx=None, **kwargs):
            ed = self.ed
            Q, P = ed.Q, ed.P
            if start_node is not None:
                self._start = start_node.name
            l, u = x.lower, x.upper
            X, Phi, marg, chord, scale = ed.relax_base(l, u)
            opt = self.opt_stage in ("opt", "reuse") and \
                getattr(self, "_start", None) in self.alpha
            if opt:
                al = self.alpha[self._start]
                if unstable_idx is not None:
                    al = al[:, unstable_idx]
                slopes = chord + scale * al                  # (4, S, B, Q, P)
            else:
                slopes = None

            def side(last_A, k_pos, k_neg, s_pos, s_neg):
                """A >= 0 takes line k_pos (side s_pos), A < 0 line k_neg."""
                if last_A is None:
                    return None, 0.0
                A = last_A.reshape(*last_A.shape[:2], Q, P)
                if slopes is None:
                    ap = an = chord[None]
                else:
                    ap, an = slopes[k_pos], slopes[k_neg]
                op_ = ed.offsets(X, Phi, marg, ap, s_pos, l, u)
                on_ = ed.offsets(X, Phi, marg, an, s_neg, l, u)
                Ap, An = A.clamp(min=0), A.clamp(max=0)
                newA = (Ap * ap + An * an).sum(2)            # (S, B, P)
                bias = Ap * op_ + An * on_                   # (S, B, Q, P)
                bias = bias.sum((2, 3)) if reduce_bias else bias.sum(2)
                return newA, bias

            # lower bound: A>=0 -> lower line (alpha 0), A<0 -> upper (alpha 1)
            lA, lb = side(last_lA, 0, 1, -1, +1)
            # upper bound: A>=0 -> upper line (alpha 3), A<0 -> lower (alpha 2)
            uA, ub = side(last_uA, 3, 2, +1, -1)
            return [(lA, uA)], lb, ub

    return BoundKANEdges


def register():
    if "registered" in _T:
        return _T["registered"]
    torch_setup()
    from auto_LiRPA import register_custom_op
    Op, Mod = _make_op()
    Bound = _make_bound()
    register_custom_op("custom::KANEdges", Bound)
    _T["registered"] = (Op, Mod, Bound)
    return _T["registered"]


# ====================================================================
#                           model builders
# ====================================================================

def _layer_parts(layer):
    kn, poly = layer.pieces()
    return kn, poly, (layer.w_base if layer.use_base else None)


def functionals_to_C(n_out, n_in, funs):
    """Property functionals ``a_u . u + a_z . z + c`` -> (C (K, n_out),
    A (K, n_in), d (K,))."""
    C = np.array([f[2] for f in funs], float).reshape(-1, n_out)
    A = np.array([f[1] for f in funs], float).reshape(-1, n_in)
    d = np.array([f[3] for f in funs], float).reshape(-1)
    return C, A, d


class _Key:
    n = 0


def _identity(n):
    """``x -> I x``: a linear node in front of the first nonlinearities.
    GenBaB cannot split the input node itself (BBPS needs the saved A
    matrix of the split node w.r.t. the input, which the input lacks), so
    the first-layer split node is this copy; a split on it enters the
    backward pass with a beta multiplier, as for any linear node."""
    torch = torch_setup()
    lin = torch.nn.Linear(n, n, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.eye(n))
        lin.bias.zero_()
    return lin


def _new_key(es):
    _Key.n += 1
    REG[_Key.n] = es
    return _Key.n


def bspline_model(net, share=True, combine=None, cert="c2", nsamp=None):
    """The KAN as a torch model built from ``custom::KANEdges``.

    ``combine=None``: model outputs ``z`` (n_out).  ``combine=(C, A, d)``:
    the last layer is relaxed through combined edges and the model outputs
    the K functionals ``C z + A u + d`` directly."""
    torch = torch_setup()
    _, Mod, _ = register()
    nn = torch.nn
    n_in = net.widths[0]
    L = len(net.layers)
    mods = []
    for li, ly in enumerate(net.layers):
        kn, poly, wb = _layer_parts(ly)
        if li == L - 1 and combine is not None:
            Cc = np.asarray(combine[0], float)
            poly = np.einsum("kq,qpcd->kpcd", Cc, poly)
            wb = None if wb is None else Cc @ wb
        Q, P = poly.shape[:2]
        if share:
            es = EdgeSet(kn, poly, wb, nsamp=nsamp, cert=cert)
            mods.append(("edges", es, Q, P))
        else:
            # one input copy per edge: P' = Q*P inputs, Q' = 1 edge each
            es = EdgeSet(kn, poly.reshape(1, Q * P, *poly.shape[2:]),
                         None if wb is None else wb.reshape(1, Q * P),
                         nsamp=nsamp, cert=cert)
            mods.append(("expand", es, Q, P))

    class KANModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList()
            self.exp = nn.ModuleList()
            self.sums = nn.ModuleList()
            self.kinds = []
            for kind, es, Q, P in mods:
                key = _new_key(es)
                self.blocks.append(Mod(key))
                self.kinds.append(kind)
                if kind == "expand":
                    W = np.zeros((Q * P, P))
                    W[np.arange(Q * P), np.tile(np.arange(P), Q)] = 1.0
                    e = nn.Linear(P, Q * P, bias=False)
                    with torch.no_grad():
                        e.weight.copy_(torch.as_tensor(W))
                    self.exp.append(e)
                else:
                    self.exp.append(nn.Identity())
                S = np.zeros((Q, Q * P))
                for q in range(Q):
                    S[q, q * P:(q + 1) * P] = 1.0
                s = nn.Linear(Q * P, Q, bias=False)
                with torch.no_grad():
                    s.weight.copy_(torch.as_tensor(S))
                self.sums.append(s)
            self.front = _identity(n_in)
            self.comb = None
            if combine is not None:
                A = np.asarray(combine[1], float)
                d = np.asarray(combine[2], float)
                self.comb = nn.Linear(n_in, A.shape[0], bias=True)
                with torch.no_grad():
                    self.comb.weight.copy_(torch.as_tensor(A))
                    self.comb.bias.copy_(torch.as_tensor(d))

        def forward(self, x):
            u = x
            x = self.front(x)
            for blk, e, s in zip(self.blocks, self.exp, self.sums):
                x = s(blk(e(x)))
            if self.comb is not None:
                x = x + self.comb(u)
            return x

    return KANModel().double().eval()


def truncated_power(poly, knots):
    """Per-edge truncated-power coefficients of a C^2 cubic spline that is
    zero outside ``[t_0, t_N]``: ``S(x) = sum_g a_g (x - t_g)_+^3``,
    ``a_g = c3[g] - c3[g-1]`` (c3[-1] = c3[N] = 0).  poly (..., Nc, 4) ->
    a (..., Nc + 1)."""
    c3 = poly[..., 3]
    z = np.zeros(c3.shape[:-1] + (1,))
    return np.concatenate([c3, z], -1) - np.concatenate([z, c3], -1)


def generic_model(net, form="onesided", combine=None):
    """The KAN in auto_LiRPA's own operators (ReLU, Pow, Sigmoid, Mul,
    Linear).  ``form``: ``onesided`` = sum_g a_g relu(x - t_g)^3 over all
    knots; ``centered`` = polynomial part about the middle knot t_m plus
    relu(t_g - x)^3 for g < m and relu(x - t_g)^3 for g >= m."""
    torch = torch_setup()
    nn = torch.nn
    n_in = net.widths[0]
    L = len(net.layers)
    specs = []
    for li, ly in enumerate(net.layers):
        kn, poly, wb = _layer_parts(ly)
        if poly.shape[-1] != 4:
            raise ValueError("generic model is for degree-3 KANs")
        if li == L - 1 and combine is not None:
            Cc = np.asarray(combine[0], float)
            poly = np.einsum("kq,qpcd->kpcd", Cc, poly)
            wb = None if wb is None else Cc @ wb
        a = truncated_power(poly, kn)                       # (Q, P, Nk)
        Q, P, Nk = a.shape
        if form == "onesided":
            sgn = np.ones(Nk)
            coefs = a
            m = None
            pc = None
        else:
            m = Nk // 2
            sgn = np.where(np.arange(Nk) < m, -1.0, 1.0)
            # (x - t)_+^3 = (x - t)^3 + (t - x)_+^3 for the knots left of t_m
            coefs = a.copy()
            tm = kn[m]
            pc = np.zeros((Q, P, 4))
            for g in range(m):
                dlt = tm - kn[g]          # (x - t_g) = (x - t_m) + dlt
                # (y + dlt)^3 = y^3 + 3 dlt y^2 + 3 dlt^2 y + dlt^3
                pc[..., 3] += a[..., g]
                pc[..., 2] += 3 * dlt * a[..., g]
                pc[..., 1] += 3 * dlt ** 2 * a[..., g]
                pc[..., 0] += dlt ** 3 * a[..., g]
        specs.append(dict(kn=kn, sgn=sgn, coefs=coefs, wb=wb, Q=Q, P=P,
                          Nk=Nk, m=m, pc=pc))

    class GenericKAN(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.ModuleList()
            self.mix = nn.ModuleList()
            self.base = nn.ModuleList()
            self.polyL = nn.ModuleList()
            self.cen = nn.ModuleList()
            self.has_base = []
            self.has_poly = []
            for sp in specs:
                Q, P, Nk = sp["Q"], sp["P"], sp["Nk"]
                # pre-activations sgn_g (x_p - t_g), laid out p-major
                W = np.zeros((P * Nk, P))
                b = np.zeros(P * Nk)
                for p in range(P):
                    for g in range(Nk):
                        W[p * Nk + g, p] = sp["sgn"][g]
                        b[p * Nk + g] = -sp["sgn"][g] * sp["kn"][g]
                pre = nn.Linear(P, P * Nk)
                mix = nn.Linear(P * Nk, Q, bias=False)
                M = np.zeros((Q, P * Nk))
                for q in range(Q):
                    for p in range(P):
                        M[q, p * Nk:(p + 1) * Nk] = sp["coefs"][q, p]
                with torch.no_grad():
                    pre.weight.copy_(torch.as_tensor(W))
                    pre.bias.copy_(torch.as_tensor(b))
                    mix.weight.copy_(torch.as_tensor(M))
                self.pre.append(pre)
                self.mix.append(mix)
                bl = nn.Linear(P, Q, bias=False)
                if sp["wb"] is not None:
                    with torch.no_grad():
                        bl.weight.copy_(torch.as_tensor(sp["wb"]))
                self.base.append(bl)
                self.has_base.append(sp["wb"] is not None)
                if sp["pc"] is not None:
                    cen = nn.Linear(P, P)
                    with torch.no_grad():
                        cen.weight.copy_(torch.eye(P))
                        cen.bias.copy_(torch.full((P,), -float(sp["kn"][sp["m"]])))
                    pl = nn.Linear(3 * P, Q, bias=True)
                    Wp = np.concatenate([sp["pc"][..., 1], sp["pc"][..., 2],
                                         sp["pc"][..., 3]], 1)
                    with torch.no_grad():
                        pl.weight.copy_(torch.as_tensor(Wp))
                        pl.bias.copy_(torch.as_tensor(sp["pc"][..., 0].sum(1)))
                    self.cen.append(cen)
                    self.polyL.append(pl)
                    self.has_poly.append(True)
                else:
                    self.cen.append(nn.Identity())
                    self.polyL.append(nn.Identity())
                    self.has_poly.append(False)
            self.front = _identity(n_in)
            self.comb = None
            if combine is not None:
                A = np.asarray(combine[1], float)
                d = np.asarray(combine[2], float)
                self.comb = nn.Linear(n_in, A.shape[0], bias=True)
                with torch.no_grad():
                    self.comb.weight.copy_(torch.as_tensor(A))
                    self.comb.bias.copy_(torch.as_tensor(d))

        def forward(self, x):
            u = x
            x = self.front(x)
            for i in range(len(self.pre)):
                r = torch.relu(self.pre[i](x))
                y = self.mix[i](torch.pow(r, 3))
                if self.has_base[i]:
                    y = y + self.base[i](x * torch.sigmoid(x))
                if self.has_poly[i]:
                    c = self.cen[i](x)
                    y = y + self.polyL[i](torch.cat(
                        [c, torch.pow(c, 2), torch.pow(c, 3)], 1))
                x = y
            if self.comb is not None:
                x = x + self.comb(u)
            return x

    return GenericKAN().double().eval()


def generic_conditioning(net, form="onesided"):
    """Size of the truncated-power coefficients relative to the B-spline
    ones, and the cancellation they imply on the grid (per layer)."""
    out = []
    for ly in net.layers:
        kn, poly, wb = _layer_parts(ly)
        a = truncated_power(poly, kn)
        h = kn[1] - kn[0]
        span = kn[-1] - kn[0]
        out.append(dict(max_abs_a=float(np.abs(a).max()),
                        max_abs_coef=float(np.abs(ly.coef).max()),
                        sum_abs_a_span3=float((np.abs(a).sum(-1)
                                               * span ** 3).max()),
                        h=float(h)))
    return out


# ====================================================================
#                 GenBaB branching-point hook (BBPS)
# ====================================================================

BP_MODE = {"mode": "uniform"}


def install_bp_hook(mode):
    """Make GenBaB's BBPS use ``mode`` (uniform | knot | opt) branch points
    for nodes read by a ``custom::KANEdges`` operator.  ``uniform`` is
    GenBaB's own default (midpoint); its ``opt`` lookup tables cannot be
    built for a parameterised operator, so ``opt`` here is the online
    per-edge version (EdgeSet.branch_points)."""
    abc_import()
    from heuristics.nonlinear.bbps import NonlinearBranching
    _, _, Bound = register()
    BP_MODE["mode"] = mode
    if getattr(NonlinearBranching, "_e24_patched", False):
        return
    orig = NonlinearBranching.compute_branching_scores

    def patched(self, node, domains, branching_point_method=None):
        acts = [a[0] for a in self.net.split_activations[node.name]]
        kan = [a for a in acts if isinstance(a, Bound)]
        if kan and BP_MODE["mode"] in ("knot", "opt"):
            lb = domains["lower_bounds"][node.name]
            ub = domains["upper_bounds"][node.name]
            pts = kan[0].ed.branch_points(lb, ub, BP_MODE["mode"])
            return self.compute_scores_with_points(node, domains, pts)
        return orig(self, node, domains, branching_point_method)

    NonlinearBranching.compute_branching_scores = patched
    NonlinearBranching._e24_patched = True


# ====================================================================
#                        bounds without BaB
# ====================================================================

def lirpa_bounds(model, lo, hi, method="CROWN-Optimized", iters=100, C=None,
                 opts=None):
    """auto_LiRPA lower/upper bounds of the model outputs over a box."""
    torch = torch_setup()
    register()
    from auto_LiRPA import BoundedModule, BoundedTensor
    from auto_LiRPA.perturbations import PerturbationLpNorm
    lo_t = torch.as_tensor(np.asarray(lo, float))[None]
    hi_t = torch.as_tensor(np.asarray(hi, float))[None]
    bo = {"optimize_bound_args": {"iteration": iters}}
    bo.update(opts or {})
    bm = BoundedModule(model, torch.zeros_like(lo_t), device="cpu",
                       bound_opts=bo)
    x = BoundedTensor((lo_t + hi_t) / 2, PerturbationLpNorm(
        norm=np.inf, x_L=lo_t, x_U=hi_t))
    Ct = None if C is None else torch.as_tensor(np.asarray(C, float))[None]
    lb, ub = bm.compute_bounds(x=(x,), C=Ct, method=method)
    return lb.detach().numpy()[0], ub.detach().numpy()[0], bm


def math_ok():
    return math.isfinite(1.0)


# ====================================================================
#                 alpha,beta-CROWN (GenBaB) entry point
# ====================================================================

def relational(model, n_in):
    """Wrap a model so that it outputs ``[y, u]`` (for properties with an
    input term, e.g. the CS3 Euler step)."""
    torch = torch_setup()

    class Rel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model

        def forward(self, v):
            return torch.cat([self.m(v), v[:, :n_in]], dim=1)
    return Rel().double().eval()


def genbab_config(T, bp="uniform", batch_size=64, input_split=False,
                  extra=None):
    api = abc_import()
    cfg = (api.ConfigBuilder.from_defaults()
           .set("general/device", "cpu")
           .set("general/double_fp", True)
           .set("general/complete_verifier", "bab")
           .set("general/seed", 100)
           .set("general/sparse_alpha", False)
           .set("general/sparse_interm", False)
           .set("solver/crown/compare_crown_with_ibp", True)
           .set("solver/batch_size", int(batch_size))
           .set("bab/timeout", float(max(T, 1.0)))
           # the shared E15 attack runs before every method (same cost for
           # both sides); the tool's own 30x100-step PGD would repeat it
           .set("attack/pgd_order", "skip"))
    if input_split:
        cfg = cfg.set("bab/branching/input_split/enable", True)
    else:
        cfg = (cfg.set("bab/branching/method", "nonlinear")
               .set("bab/branching/nonlinear_split/branching_point_method",
                    "opt" if bp == "genbab-opt" else "uniform"))
    for k, v in (extra or {}).items():
        cfg = cfg.set(k, v)
    return cfg


def genbab_verify(model, lo, hi, rows, rhs, cfg, quiet=True):
    """Prove ``rows @ out > rhs`` (every row) over the box with
    alpha,beta-CROWN.  Returns dict(status, secs, n_branches, n_domains,
    cex)."""
    import contextlib
    import io
    import time
    torch = torch_setup()
    api = abc_import()
    D = len(lo)
    n_out = rows.shape[1]
    x = api.input_vars((D,))
    y = api.output_vars(n_out)
    lo_t = torch.as_tensor(np.asarray(lo, float))
    hi_t = torch.as_tensor(np.asarray(hi, float))
    ic = (x >= lo_t) & (x <= hi_t)
    oc = None
    for r_, c_ in zip(rows, rhs):
        expr = None
        for j in np.flatnonzero(r_):
            term = float(r_[j]) * y[int(j)]
            expr = term if expr is None else expr + term
        cl = expr > float(c_)
        oc = cl if oc is None else (oc & cl)
    buf = io.StringIO()
    ctx = (contextlib.redirect_stdout(buf) if quiet
           else contextlib.nullcontext())
    t0 = time.perf_counter()
    with ctx, (contextlib.redirect_stderr(io.StringIO()) if quiet
               else contextlib.nullcontext()):
        cons = api.IOConstraints(input_vars=x, output_vars=y,
                                 input_constraint=ic, output_constraint=oc)
        solver = api.ABCrownSolver(model, x, y, config=cfg)
        res = solver.verify(constraints=cons)
    secs = time.perf_counter() - t0
    st = res.stats or {}
    nb = nd = None
    bab_lb = None
    try:
        bb = st.get("bab") or []
        nd = int(sum(int(b[2]) for b in bb))
        if bb:
            bab_lb = float(np.min(np.asarray(bb[-1][1], float)))
    except Exception:
        nd = None
    log = buf.getvalue()
    # number of branching rounds / split decisions from the log
    nsplit = log.count("splitting decisions")
    cex = None
    ae = st.get("attack_examples")
    if ae is not None:
        try:
            a = np.asarray(ae.detach().cpu().numpy(), float)
            if a.size:
                cex = a.reshape(-1)[:D]
        except Exception:
            cex = None
    return dict(status=str(res.status), secs=secs, n_domains=nd,
                n_split_rounds=nsplit, cex=cex, log_tail=log[-3000:],
                log_full=log, bab_lb=bab_lb,
                stats_keys=sorted(st.keys()), n_branches=nb)


# ====================================================================
#                patches of the released tool (documented)
# ====================================================================

PATCH = {"final_ibp": True, "depth_factor": 1}


def install_tool_patches(final_ibp=False, depth_factor=1):
    """Two switches on the released alpha,beta-CROWN, both recorded per row.

    ``final_ibp=False`` (used in every GenBaB run of E24): with
    ``compare_crown_with_ibp`` on, auto_LiRPA also takes ``max(CROWN, IBP)``
    at the *final* node (bound_general.py, compute_bounds), which gives the
    slope optimiser a zero gradient whenever IBP wins and stops it after
    ``early_stop_patience`` steps.  We keep the IBP intersection on every
    intermediate node (the hidden boxes then equal the native members'
    per-edge certified IBP boxes) and leave the final bound pure CROWN, as in
    the native members.

    ``depth_factor``: the released BaB stops branching a domain once its
    split depth equals the number of unstable neurons at the root
    (``net.tot_ambi_nodes``, bab.py / bab_bootstrap.py), a ReLU-era cap (a
    ReLU neuron is stable after one split); general nonlinear splits can need
    several per node.  ``depth_factor > 1`` multiplies the cap (ablation)."""
    abc_import()
    from auto_LiRPA import BoundedModule
    PATCH["final_ibp"] = bool(final_ibp)
    PATCH["depth_factor"] = int(depth_factor)
    if not getattr(BoundedModule, "_e24_patched", False):
        orig = BoundedModule.compare_with_IBP

        def cmp(self, node, lower, upper, C=None):
            if not PATCH["final_ibp"] and node.name == self.final_name:
                return lower, upper
            return orig(self, node, lower, upper, C=C)
        BoundedModule.compare_with_IBP = cmp
        BoundedModule._e24_patched = True
    import activation_split.bab_bootstrap as BB
    if not getattr(BB, "_e24_patched", False):
        orig_g = BB.get_unstable_neurons

        def gun(updated_mask, net):
            m, n = orig_g(updated_mask, net)
            return m, int(n) * PATCH["depth_factor"]
        BB.get_unstable_neurons = gun
        BB._e24_patched = True
