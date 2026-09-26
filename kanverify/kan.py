"""A minimal, verification-oriented KAN in NumPy.

One KAN layer computes

    z_q = sum_p phi_{q,p}(x_p),      phi_{q,p}(x) = w_base[q,p] * silu(x)
                                                   + sum_i coef[q,p,i] B_i(x)

There is deliberately **no weight matrix and no elementwise activation**.  The
whole nonlinearity of the layer lives on its ``n_in * n_out`` edges, and the
only thing that happens at a node is an unweighted sum.  That inversion --
nonlinearity on the edges, linearity at the nodes -- is the entire reason a
verifier written for MLPs does not transfer, and it is what the reachability
rules in :mod:`kanverify.reach` are built around.

The implementation is intentionally small and dependency-light (NumPy only, no
autodiff) so that the object being verified is short enough to read in full.
It follows the `efficient-kan` parameterisation: a uniform B-spline of degree
``k`` on ``G`` cells, plus an optional ``silu`` residual branch per edge.
"""

import numpy as np

from .relax import silu
from .spline import (bspline_basis, bspline_basis_derivative, knot_vector,
                     to_piecewise_poly)

__all__ = ["KANLayer", "KAN"]


def _dsilu(x):
    s = 1.0 / (1.0 + np.exp(-x))
    return s * (1.0 + x * (1.0 - s))


class KANLayer:
    """A single Kolmogorov--Arnold layer.

    Parameters
    ----------
    n_in, n_out : int
    grid_min, grid_max : float
        Range the spline grid covers.  Outside ``[grid_min - k h,
        grid_max + k h]`` every edge's spline part is identically zero -- see
        :mod:`kanverify.spline`.
    num_cells : int
        ``G``, the number of grid cells.  Together with ``degree`` this fixes
        the branching factor of exact reachability, so it is a verification
        hyperparameter as much as a modelling one.
    degree : int
        Spline degree.  ``degree=1`` makes every edge piecewise **affine**, so
        star reachability is exact (sound *and* complete), exactly as it is for
        ReLU.  ``degree >= 2`` is piecewise polynomial and needs relaxation.
    use_base : bool
        Include the ``silu`` residual branch.  It is a globally smooth,
        non-piecewise-polynomial term, so it forces relaxation even at
        ``degree=1``.
    """

    def __init__(self, n_in, n_out, grid_min=-1.0, grid_max=1.0, num_cells=5,
                 degree=3, use_base=True, seed=None):
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.num_cells = int(num_cells)
        self.degree = int(degree)
        self.use_base = bool(use_base)
        if self.degree < 1:
            # Degree-0 edges are piecewise constant, hence discontinuous; the
            # Lipschitz-sampling certificates in reach/relax assume continuity
            # and would be unsound for them (audit finding).
            raise ValueError(f"degree must be >= 1, got {self.degree}")

        rng = np.random.default_rng(seed)
        n_basis = self.num_cells + self.degree
        scale = 1.0 / np.sqrt(self.n_in)
        self.coef = rng.normal(0.0, scale, size=(self.n_out, self.n_in, n_basis))
        self.w_base = (rng.normal(0.0, scale, size=(self.n_out, self.n_in))
                       if self.use_base else None)

    # ------------------------------------------------------------- geometry

    @property
    def knots(self):
        return knot_vector(self.grid_min, self.grid_max, self.num_cells,
                           self.degree)

    @property
    def n_cells(self):
        """Number of bounded pieces of the global piecewise-polynomial form."""
        return self.num_cells + 2 * self.degree

    def pieces(self):
        """Per-cell power-basis form of every edge.

        Returns
        -------
        knots : array, shape (n_cells + 1,)
        poly : array, shape (n_out, n_in, n_cells, degree + 1)
            ``poly[q, p, g, j]`` multiplies ``(x - knots[g]) ** j``.
        """
        kn = self.knots
        return kn, to_piecewise_poly(self.coef, kn, self.degree)

    # -------------------------------------------------------------- forward

    def forward(self, X, cache=False):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        B = bspline_basis(X, self.knots, self.degree)        # (N, n_in, n_basis)
        Z = np.einsum("qpi,npi->nq", self.coef, B)
        if self.use_base:
            Z = Z + silu(X) @ self.w_base.T
        if cache:
            self._cache = (X, B)
        return Z

    __call__ = forward

    def backward(self, dZ):
        """Gradients w.r.t. parameters and input; needs ``forward(cache=True)``."""
        X, B = self._cache
        g_coef = np.einsum("nq,npi->qpi", dZ, B)
        dB = bspline_basis_derivative(X, self.knots, self.degree)
        dX = np.einsum("nq,qpi,npi->np", dZ, self.coef, dB)
        g_base = None
        if self.use_base:
            g_base = np.einsum("nq,np->qp", dZ, silu(X))
            dX = dX + np.einsum("nq,qp,np->np", dZ, self.w_base, _dsilu(X))
        return dX, g_coef, g_base


class KAN:
    """A stack of :class:`KANLayer`."""

    def __init__(self, widths, seed=0, **layer_kw):
        rng = np.random.default_rng(seed)
        self.layers = [
            KANLayer(widths[i], widths[i + 1], seed=int(rng.integers(1 << 30)),
                     **layer_kw)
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

    # ------------------------------------------------------------- training

    def fit(self, X, y, epochs=400, lr=0.05, batch=None, seed=0, verbose=False,
            l2=0.0):
        """Adam + softmax cross-entropy.  Small by design; this is a testbed."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(seed)
        params = []
        for ly in self.layers:
            params.append(ly.coef)
            if ly.use_base:
                params.append(ly.w_base)
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8

        n = X.shape[0]
        step = 0
        for ep in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch or n):
                sel = idx[s:s + (batch or n)]
                xb, yb = X[sel], y[sel]
                logits = self.forward(xb, cache=True)
                logits = logits - logits.max(axis=1, keepdims=True)
                p = np.exp(logits)
                p /= p.sum(axis=1, keepdims=True)
                loss = -np.log(np.maximum(p[np.arange(len(yb)), yb], 1e-12)).mean()
                dZ = p.copy()
                dZ[np.arange(len(yb)), yb] -= 1.0
                dZ /= len(yb)

                grads = []
                for ly in reversed(self.layers):
                    dZ, g_coef, g_base = ly.backward(dZ)
                    if ly.use_base:
                        grads.append(g_base)
                    grads.append(g_coef)
                grads.reverse()

                step += 1
                for i, (p_, g) in enumerate(zip(params, grads)):
                    if l2:
                        g = g + l2 * p_
                    m, v = state[i]
                    m[:] = b1 * m + (1 - b1) * g
                    v[:] = b2 * v + (1 - b2) * g * g
                    mhat = m / (1 - b1 ** step)
                    vhat = v / (1 - b2 ** step)
                    p_ -= lr * mhat / (np.sqrt(vhat) + eps)
            if verbose and (ep + 1) % max(1, epochs // 10) == 0:
                acc = (self.predict(X) == y).mean()
                print(f"  epoch {ep + 1:4d}  loss {loss:.4f}  acc {acc:.3f}")
        return self

    # ---------------------------------------------------------------- io

    def save(self, path):
        d = {}
        for i, ly in enumerate(self.layers):
            d[f"coef{i}"] = ly.coef
            if ly.use_base:
                d[f"base{i}"] = ly.w_base
            d[f"meta{i}"] = np.array([ly.n_in, ly.n_out, ly.grid_min,
                                      ly.grid_max, ly.num_cells, ly.degree,
                                      float(ly.use_base)])
        np.savez(path, n_layers=np.array([len(self.layers)]), **d)

    @staticmethod
    def load(path):
        z = np.load(path)
        n = int(z["n_layers"][0])
        net = KAN.__new__(KAN)
        net.layers = []
        for i in range(n):
            m = z[f"meta{i}"]
            ly = KANLayer(int(m[0]), int(m[1]), m[2], m[3], int(m[4]),
                          int(m[5]), bool(m[6]))
            ly.coef = z[f"coef{i}"]
            if ly.use_base:
                ly.w_base = z[f"base{i}"]
            net.layers.append(ly)
        return net
