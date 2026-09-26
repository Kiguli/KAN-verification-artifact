"""A *different basis*: FastKAN-style Gaussian-RBF KAN layers, verified by the
same machinery.

Why this module exists
----------------------
Everything in :mod:`kanverify` is written for the ``efficient-kan``
parameterisation (uniform B-splines + optional ``silu``).  The reachability
argument, however, never uses "B-spline" anywhere.  It uses exactly two things:

1. a way to **evaluate** an edge function ``phi_{q,p}`` on a vector of points;
2. a sound upper bound on ``|phi_{q,p}'(x)|`` over the interval of interest.

Given those, :func:`kanverify.relax.parallel_relax` produces the certified
parallel affine relaxation (Lemma 5 / Lemma 6: sampling + a Lipschitz margin,
chord slope, residual offsets) and :func:`kanverify.reach._lift_relaxed` builds
the over-approximating star (Theorem 2: one fresh predicate variable per edge,
``delta[q,p] in [off_lo[q,p], off_hi[q,p]]``, plus the optional concrete-range
tightening of Lemma 8).  Nothing in either step inspects knots, cells, degrees
or supports.

This module supplies (1) and (2) for a **Gaussian radial-basis** edge, the
parameterisation of FastKAN (Li, 2024), and nothing else.  The port is 20 lines
of relaxation glue; the star lift is imported verbatim.

The derivative bound (the only model-specific input)
----------------------------------------------------
An RBF edge is ``phi(x) = sum_i c_i g_i(x)`` with
``g_i(x) = exp(-((x - mu_i)/h)^2)``.  Then

    g_i'(x) = -2 (x - mu_i) / h^2 * g_i(x)

and with ``t = (x - mu_i)/h`` we have ``|g_i'| = (2/h) |t| exp(-t^2)``.  That is
maximised where ``d/dt [t exp(-t^2)] = exp(-t^2) (1 - 2 t^2) = 0``, i.e. at
``t = +-1/sqrt(2)``  (``x - mu_i = +- h/sqrt(2)``), with value

    (2/h) * (1/sqrt(2)) * exp(-1/2) = sqrt(2/e) / h ~= 0.857763 / h .

Hence, by the triangle inequality,

    |phi'(x)| <= (sqrt(2/e) / h) * sum_i |c_i|      FOR ALL x.

No interval dependence, no piecewise structure, no B-splines, no knots.  That
single scalar per edge is the entire model-specific input the method needs;
:meth:`RBFKANLayer.lipschitz` returns it and :func:`reach_rbf` feeds it straight
to ``parallel_relax``.

Honest limitation: approx mode only
-----------------------------------
:func:`reach_rbf` implements the ``approx`` mode of :mod:`kanverify.reach` and
nothing else.  ``exact`` and ``hybrid`` both split the predicate on the *knot
cells* of the spline -- a partition that is a fixed hyperparameter of the
architecture, known before the weights are seen.  A Gaussian RBF has no knots
and no compact support, so there is **no canonical partition to split on**.
Artificial breakpoints would recover a hybrid mode (the relaxation gap falls
quadratically in the sub-interval width exactly as in Lemma 7, since that lemma
only needs ``C^2``), but they would have to be *chosen* -- which is precisely
the branch-and-bound-over-general-nonlinearities problem that GenBaB
(Shi et al., TACAS 2025) attacks.  We do not claim it here.

Self-test: ``python experiments/variants.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify

import numpy as np

from kanverify.relax import parallel_relax
# Deliberate private import.  `_lift_relaxed` *is* Theorem 2 -- the rule that
# turns per-edge parallel bounds into an output star with one fresh predicate
# variable per edge (plus the Lemma 8 concrete-range rows when `tighten`).
# Re-implementing it here would create a second copy of the paper's central
# construction that could silently drift out of step with the verified one; the
# whole point of this module is that the *same* lift applies to a different
# basis, so it must be the same code object.
from kanverify.reach import _lift_relaxed

__all__ = ["RBF_LIP_CONST", "RBFKANLayer", "RBFKAN", "reach_rbf"]

# max_t (2 |t| exp(-t^2)) = sqrt(2/e), attained at t = +-1/sqrt(2).
RBF_LIP_CONST = float(np.sqrt(2.0 / np.e))          # 0.8577638849607068


class RBFKANLayer:
    """One FastKAN-style layer: ``z_q = sum_p phi_{q,p}(x_p)`` with

        phi_{q,p}(x) = sum_i coef[q, p, i] * exp(-((x - mu_i) / h)^2).

    Deliberately mirrors :class:`kanverify.kan.KANLayer`'s attribute and method
    signatures (``coef``, ``use_base``, ``forward(X, cache=)``,
    ``backward(dZ)``) so that ``common.fit_mse`` trains it **unmodified**.
    """

    def __init__(self, n_in, n_out, lo=-1.6, hi=1.6, n_basis=8, seed=0):
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.lo = float(lo)
        self.hi = float(hi)
        self.n_basis = int(n_basis)
        if self.n_basis < 2:
            raise ValueError("n_basis must be >= 2")
        self.mu = np.linspace(self.lo, self.hi, self.n_basis)      # centres
        self.h = (self.hi - self.lo) / (self.n_basis - 1)          # width
        rng = np.random.default_rng(seed)
        self.coef = rng.normal(0.0, 1.0 / np.sqrt(self.n_in),
                               size=(self.n_out, self.n_in, self.n_basis))
        # No residual branch: an RBF layer is already globally smooth, and this
        # keeps `common.fit_mse`'s `use_base` bookkeeping happy.
        self.use_base = False
        self.w_base = None
        self._cache = None

    # ------------------------------------------------------------- evaluation

    def basis(self, x):
        """``(N, n_basis)`` Gaussian features of a scalar coordinate."""
        x = np.asarray(x, dtype=float).reshape(-1)
        return np.exp(-(((x[:, None] - self.mu[None, :]) / self.h) ** 2))

    def _basis_all(self, X):
        """``(N, n_in, n_basis)`` features of every input coordinate at once."""
        X = np.asarray(X, dtype=float)
        return np.exp(-(((X[:, :, None] - self.mu[None, None, :]) / self.h) ** 2))

    def edge(self, p, x):
        """``(n_out, N)``: all edges leaving input coordinate ``p``.

        This is the callable the relaxation sees -- note it is a *batch* of
        ``n_out`` scalar functions of the same scalar ``x_p``, which is the
        shared-branching structure of Lemma 4(4), unchanged by the basis.
        """
        return self.coef[:, p, :] @ self.basis(x).T

    def forward(self, X, cache=False):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        B = self._basis_all(X)
        # identical to  sum_p edge(p, X[:, p]).T ; the self-test asserts it.
        Z = np.einsum("qpi,npi->nq", self.coef, B)
        if cache:
            self._cache = (X, B)
        return Z

    __call__ = forward

    def backward(self, dZ):
        """Same signature as :meth:`kanverify.kan.KANLayer.backward`.

        ``dphi/dc_i = B_i`` and ``dphi/dx = sum_i c_i * (-2 (x - mu_i)/h^2) B_i``.
        """
        X, B = self._cache
        dZ = np.asarray(dZ, dtype=float)
        g_coef = np.einsum("nq,npi->qpi", dZ, B)
        T = (X[:, :, None] - self.mu[None, None, :]) / self.h
        dB = (-2.0 * T / self.h) * B
        dX = np.einsum("nq,qpi,npi->np", dZ, self.coef, dB)
        return dX, g_coef, None

    # ------------------------------------------------------- certified bound

    def lipschitz(self, p):
        """``(n_out,)`` sound bound on ``|phi_{q,p}'(x)|``, valid for **all** x.

        ``sqrt(2/e)/h * sum_i |c_i|`` -- see the module docstring.  Global, so
        it needs no interval argument; ``reach_rbf`` passes it verbatim to
        ``parallel_relax``, which is the only place the model enters.
        """
        return np.abs(self.coef[:, p, :]).sum(axis=1) * RBF_LIP_CONST / self.h


class RBFKAN:
    """A stack of :class:`RBFKANLayer`, duck-typed as :class:`kanverify.kan.KAN`."""

    def __init__(self, widths, n_basis=8, lo=-1.6, hi=1.6, seed=0):
        rng = np.random.default_rng(seed)
        self.layers = [
            RBFKANLayer(widths[i], widths[i + 1], lo=lo, hi=hi,
                        n_basis=n_basis, seed=int(rng.integers(1 << 30)))
            for i in range(len(widths) - 1)
        ]

    @property
    def widths(self):
        return [self.layers[0].n_in] + [ly.n_out for ly in self.layers]

    def forward(self, X, cache=False):
        for ly in self.layers:
            X = ly.forward(X, cache=cache)
        return X

    __call__ = forward

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)


# ------------------------------------------------------------- reachability

def reach_rbf(net, star, tighten=True):
    """Approx-mode star reachability for an :class:`RBFKAN`.

    Mirrors phase 2 of :func:`kanverify.reach.reach_layer` exactly; phase 1 (the
    knot-cell split) has no analogue for an RBF and is simply absent, which is
    why this is approx mode only.

    Returns ``(stars, per_layer_counts)``.  One star in, one star out per
    layer, so ``per_layer_counts`` is all ones -- recorded anyway so the JSON
    row has the same shape as the B-spline experiments'.
    """
    stars = [star]
    per_layer = []
    for layer in net.layers:
        out = []
        for s in stars:
            n_out, n_in = layer.n_out, layer.n_in
            A = np.zeros((n_out, n_in))
            off_lo = np.zeros((n_out, n_in))
            off_hi = np.zeros((n_out, n_in))
            e_lo = np.zeros((n_out, n_in))
            e_hi = np.zeros((n_out, n_in))
            for p in range(n_in):
                lo, hi = s.bounds(p)
                sl, ol, oh, cl, ch = parallel_relax(
                    lambda x, _p=p: layer.edge(_p, x),   # (1) evaluation
                    layer.lipschitz(p),                  # (2) derivative bound
                    float(lo), float(hi))
                A[:, p], off_lo[:, p], off_hi[:, p] = sl, ol, oh
                e_lo[:, p], e_hi[:, p] = cl, ch
            if np.array_equal(off_hi, off_lo):
                # Degenerate (zero-width) input coordinates only; kept so the
                # control flow matches reach_layer's.
                out.append(s.affine_map(A, off_lo.sum(axis=1)))
            else:
                out.append(_lift_relaxed(s, A, off_lo, off_hi,
                                         e_lo, e_hi, tighten))
        stars = out
        per_layer.append(len(stars))
    return stars, per_layer


def hull(stars, dim):
    """Interval hull of a list of stars over ``dim`` output coordinates."""
    lo = np.full(dim, np.inf)
    hi = np.full(dim, -np.inf)
    for s in stars:
        sl, sh = s.bounds()
        lo = np.minimum(lo, sl)
        hi = np.maximum(hi, sh)
    return lo, hi


# ------------------------------------------------------------------ self-test

if __name__ == "__main__":
    from kanverify import box_star

    print(f"RBF_LIP_CONST = sqrt(2/e) = {RBF_LIP_CONST:.6f}")

    # --- the two identities the module's own code depends on -----------------
    ly = RBFKANLayer(2, 3, seed=1)
    Xs = np.random.default_rng(2).uniform(-1.6, 1.6, (7, 2))
    ref = sum(ly.edge(p, Xs[:, p]).T for p in range(ly.n_in))
    assert np.allclose(ly.forward(Xs), ref, atol=1e-14), "forward != sum_p edge"
    # finite-difference audit of the analytic derivative bound
    xs = np.linspace(-3.0, 3.0, 20001)
    phi = ly.edge(0, xs)                                  # (n_out, N)
    d_num = np.abs(np.diff(phi, axis=1) / np.diff(xs)).max(axis=1)
    lipb = ly.lipschitz(0)
    assert np.all(d_num <= lipb + 1e-9), (d_num, lipb)
    print(f"derivative bound  max|phi'| numeric {np.array2string(d_num, precision=4)}"
          f"  <=  certified {np.array2string(lipb, precision=4)}")

    # --- certified vs 20000 samples, one box -------------------------------
    np.set_printoptions(precision=4, suppress=True)
    lo = np.array([-0.30, 0.10])
    hi = np.array([0.20, 0.55])

    def audit(net, tag):
        stars, per_layer = reach_rbf(net, box_star(lo, hi), tighten=True)
        clo, chi = hull(stars, net.widths[-1])
        S = lo + (hi - lo) * np.random.default_rng(0).uniform(size=(20000, 2))
        S = np.vstack([S, np.array([[lo[0], lo[1]], [lo[0], hi[1]],
                                    [hi[0], lo[1]], [hi[0], hi[1]]])])
        Z = net.forward(S)
        slo, shi = Z.min(axis=0), Z.max(axis=0)
        sound = bool(np.all(clo <= slo + 1e-7) and np.all(chi >= shi - 1e-7))
        ratio = float(np.mean((chi - clo) / np.maximum(shi - slo, 1e-12)))
        print(f"\n{tag}  widths {net.widths}  per_layer {per_layer}  "
              f"n_pred out {stars[0].n_pred}")
        print(f"  certified  lo {clo}  hi {chi}")
        print(f"  sampled    lo {slo}  hi {shi}")
        print(f"  width ratio {ratio:.4f}   sound={sound}")
        assert sound, f"SOUNDNESS FAILURE in {tag}"
        assert ratio >= 1.0 - 1e-9
        return ratio

    # one layer: the relaxation is the only source of looseness, so the ratio
    # should sit just above 1 (the regime the design note validated).
    audit(RBFKAN([2, 3], n_basis=8, lo=-1.6, hi=1.6, seed=0), "one-layer [2,3]")
    # two layers: layer 1 relaxes over the *inflated* hidden ranges as well.
    audit(RBFKAN([2, 4, 3], n_basis=8, lo=-1.6, hi=1.6, seed=0),
          "two-layer [2,4,3]")
    print("\nself-test OK")
