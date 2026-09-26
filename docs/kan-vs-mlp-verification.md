# What a KAN changes about verification

Everything a set-based verifier does to an MLP rests on one shape:

```
    z = W x + b          affine, exact, cheap
    y = sigma(z)         elementwise, one nonlinearity per neuron
```

A KAN layer is

```
    z_q = sum_p  phi_{q,p}(x_p),      q = 1..n_out,  p = 1..n_in
```

with a *different learned univariate function on every edge* and nothing but an
unweighted sum at each node. There is no weight matrix and no elementwise
activation. Below is what that actually costs and what it actually gives back,
in the order the differences bite.

---

## 1. Nonlinearity moves from nodes to edges: quadratic, not linear

| | MLP layer | KAN layer |
|---|---|---|
| parameters | `n_in * n_out` | `n_in * n_out * (G + k)` |
| **nonlinear units** | `n_out` | **`n_in * n_out`** |
| affine algebra | one dense matmul | one fixed 0/1 sum |

An MLP with 100×100 weights has 100 nonlinearities. A KAN with the same number
of *edges* has 10 000. Every verification method whose cost is driven by the
number of nonlinear units -- relaxation variables in a LP/MILP, ReLU splits in
branch-and-bound, new generators in a zonotope, new predicate variables in an
approx-star -- takes that factor directly. In `kanverify`, the over-approximate
rule (`reach._lift_relaxed`) adds `n_in * n_out` predicate variables per layer,
where NNV's sigmoid rule adds `n_out`.

Conversely the *affine* part gets cheaper: node aggregation is a fixed 0/1
matrix, so it is exact and structured, and there is no learned `W` whose norm
the analysis has to absorb.

## 2. The shared-branching lemma: case splits scale with **input** width

This is the compensating structure, and it is the reason the picture above is
survivable.

> All `n_out` edge functions leaving input coordinate `p` are functions of the
> **same scalar** `x_p`. The layer's piecewise structure is therefore the
> product of `n_in` one-dimensional knot partitions, and does not depend on
> `n_out` at all.

Case splitting is *per input coordinate*, not per edge:

* KAN layer: `prod_p (G_p + 2k + 2)` regions, driven by **input** width and grid
  resolution;
* ReLU layer: up to `2 ** n_out` regions, driven by **output** width.

`examples/01_first_example.py` demonstrates it directly -- a `[2, n_out]` KAN
over the same input box produces **9 output stars for `n_out` = 2, 8, and 32
alike**, while the nonlinear-unit count goes 4 → 16 → 64.

Practical consequence: widen a KAN and exact reachability does not get harder;
*deepen* it, or raise its grid resolution, and it does.

## 3. Piecewise polynomial, not piecewise linear

A ReLU network is continuous piecewise affine, which is what makes exact star
reachability possible at all. A KAN edge is a degree-`k` spline, and the default
`k = 3`.

* **`k = 1`: exactly piecewise affine.** Star reachability is exact -- sound
  *and complete*, no relaxation, no `UNKNOWN`. A degree-1 KAN is precisely as
  verifiable as a ReLU network, and its partition is *structurally simpler*
  (see §4). This is a real architecture lever: "verification-aware KAN" is a
  meaningful design point and, as far as the literature review found, an
  unclaimed one.
* **`k >= 2`: relaxation is unavoidable** inside each piece.

And the relaxation is harder than ReLU's, for a specific reason. ReLU's bounds
are free because it is **convex** and its two pieces are known in closed form:
tight lower bound = a line through the origin, tight upper bound = the chord.
A cubic spline piece is neither convex nor concave nor monotone -- it can carry
an inflection *inside* a single cell -- so the sign of the second derivative is
not known ahead of time and there is no closed-form "the" relaxation. `kanverify`
uses the parallel (same-slope) relaxation: chord slope, offset up and down by
the certified extrema of the residual. It is optimal among *parallel* bound
pairs and, usefully, collapses to the exact function when the piece happens to
be affine, so `k = 1` needs no special case.

## 4. Branch points are known in advance, and branching is multi-way

The single most transferable piece of prior art here is **GenBaB** (TACAS 2025),
which extends branch-and-bound to general nonlinearities. Two of its
contributions are a branching heuristic and, notably, *pre-optimised branching
points stored in a lookup table* -- because for a general nonlinear unit it is
not obvious **where** to split.

For a KAN that problem does not exist. **The branch points are the knots.**
They are a hyperparameter, fixed before training, identical across every edge
leaving a coordinate. The hardest engineering problem GenBaB solves is handed to
a KAN verifier for free.

Three further structural differences follow:

* the partition is **axis-aligned in the layer's input space**. A ReLU
  network's regions are bounded by learned affine forms in arbitrary
  directions; a KAN's are bounded by `x_p = t_g` for a fixed grid;
* the partition is **known before looking at the weights**, so cost can be
  predicted, and the accuracy/verifiability trade-off can be tuned by choosing
  `G` -- unlike ReLU, where the partition is discovered during analysis;
* branching is **multi-way** (one case per knot cell), not binary, and each
  case is a **two-sided box constraint** `t_g <= x_p <= t_{g+1}`, not a single
  halfspace. Existing BaB infrastructure assumes binary splits on halfspaces.

## 5. Bounded support: the soundness trap with no MLP analogue

A B-spline basis has **compact support**. Outside `[grid_min - k h,
grid_max + k h]` every basis function is zero, so the learned part of the edge
is *identically zero* -- not extrapolated, not clamped, zero. An input box that
escapes the grid enters a region where the network has, in the most literal
sense, learned nothing.

An MLP has no equivalent: `ReLU(Wx + b)` is globally defined and its behaviour
far from the data is at least continuous with its behaviour near the data.

Three ways this goes wrong in a verifier, all easy to hit:

1. evaluate the spline by its coefficients without checking support and you
   *extrapolate a polynomial* that the network does not compute -- unsound in
   whichever direction the polynomial happens to run;
2. clamp inputs to the grid and you verify a *different network*;
3. treat the grid range as the input domain and you have silently added a
   precondition the property never stated.

`kanverify` represents the true global function -- zero tails included -- as an
explicit piecewise polynomial over the whole real line, with the two unbounded
tails as zero pieces (`spline.to_piecewise_poly`, `reach._regions`). A box
straddling the grid edge simply splits into more regions, some of them zero, and
`tests/test_kanverify.py::test_out_of_grid_box_is_still_sound` pins it.

This interacts with training: `pykan` *updates the grid from samples* during
training. Whatever the grid was when the checkpoint was written is the grid the
verifier must use, and grid refinement changes the partition, hence the
verification cost. A KAN checkpoint is not fully specified by its weights.

## 6. The residual branch breaks piecewise-polynomiality outright

The reference implementation's edge is not a bare spline:

```
    phi(x) = w_base * silu(x) + w_spline * sum_i c_i B_i(x)
```

`silu` is globally smooth, has **no** piecewise structure, and does not vanish
outside the grid. So:

* a degree-1 KAN *with* the base branch is **not** piecewise affine, and exact
  reachability does not apply to it -- the "`k=1` is exactly verifiable" lever
  requires dropping the base branch too;
* the zero tails of §5 are not zero: outside the grid the edge reduces to
  `w_base * silu(x)`, which is exactly the term that makes a KAN behave
  sensibly off-grid, and exactly the term that must still be relaxed there.

`kanverify` handles it with a Lipschitz-certified enclosure (`|silu'| <= 1.0998`)
added to the polynomial part, and `KANLayer(use_base=False)` exposes the
architecture choice as a first-class switch.

## 7. "KAN" is a family, and the variants verify differently

There is no canonical KAN nonlinearity the way ReLU is canonical for MLPs.

| variant | edge basis | verification character |
|---|---|---|
| `pykan` / `efficient-kan` | uniform B-spline, degree `k` | piecewise polynomial; knot splitting works |
| **degree-1 B-spline** | linear spline | **CPWL: exact and complete** |
| FastKAN | Gaussian RBF | globally smooth, unbounded degree; no knots to split on -- needs CROWN-style linear relaxation per bump |
| ChebyKAN | `tanh` then Chebyshev polynomials | **globally** high-degree polynomial, *no piecewise structure at all*; knot splitting is meaningless. Closer to a polynomial-arithmetic problem (Bernstein / polynomial zonotopes) |
| Wav-KAN, SineKAN | wavelets, sinusoids | oscillatory; interval and chord relaxations degrade badly with range |

A ReLU verifier ports across MLP architectures. A B-spline KAN verifier does
**not** port to ChebyKAN. This fragmentation is a practical obstacle to KAN
verification tooling that covers every variant.

## 8. Normalisation couples the coordinates back together

Many KAN implementations (FastKAN among them) insert a `LayerNorm` before each
layer, precisely to keep activations inside the grid range -- which is §5
showing up as an architectural workaround.

For a verifier this is a real cost. LayerNorm is not elementwise: it divides by
a norm computed across the coordinates, so it is a genuinely multivariate
nonlinearity. Star sets handle it badly (division by an interval loses the
affine structure that makes stars exact), and it re-couples exactly the
coordinates the KAN's edge decomposition had separated. The `kanverify` layers
have no normalisation, which is a scope limitation, not an oversight.

## 9. The interpretability workflow is a verification lever

`pykan`'s intended pipeline -- train, **prune** to a sparse edge set, then
**snap** surviving edges to closed-form symbolic functions -- has no MLP
counterpart, and it points straight at verification:

* pruning removes edges, and edges *are* the nonlinear units (§1), so pruning
  attacks the exact quantity that dominates cost;
* a symbolically-snapped edge (`sin`, `exp`, `x^2`) is a *known* function with a
  known closed-form relaxation, replacing a learned spline with something a
  solver already understands.

A pruned, symbolified KAN could plausibly be verified by an SMT solver outright
-- which is roughly what the IJCAI 2025 barrier-certificate work exploits, and,
to our knowledge, is unmeasured as a robustness-verification strategy.

---

## Summary table

| | ReLU MLP | KAN (B-spline, degree `k`, `G` cells) |
|---|---|---|
| nonlinear units / layer | `n_out` | `n_in * n_out` |
| case splits / layer | up to `2**n_out` | `prod_p (G + 2k + 2)` -- **independent of `n_out`** |
| split geometry | halfspace, learned direction | two-sided box on one input coordinate |
| split locations | discovered during analysis | **fixed knots, known a priori** |
| branching arity | binary | multi-way |
| exact reachability | yes (CPWL) | yes iff `k = 1` and no base branch |
| relaxation shape | convex, closed form | non-convex, non-monotone, inflection inside a cell |
| behaviour off-domain | globally defined | **zero outside grid support** |
| affine algebra | learned dense `W` | fixed 0/1 sum (exact, free) |
| cost knob | width, depth | **grid resolution `G`, degree `k`**, input width, depth |
| tool support | α,β-CROWN, NNV, Marabou, … | no spline operator in mainstream tools |

## What this means for building a verifier

1. **Split on knots first, relax second.** Splitting is exact, shared across
   the output dimension, and it shrinks the interval each relaxation has to
   cover -- so relaxation error is bounded by *cell width* rather than by the
   whole reachable range. That is the `hybrid` mode. On the sweep in
   `results/robustness_sweep.md` it gives tighter bounds at every radius, but
   the honest version of the claim is narrower than that: on a task with
   generous margins the loose single-star bound already decides most queries,
   and splitting changes the *verdict* mainly at middle radii, where margins
   are thin enough for the gap to matter and the star count has not yet
   exploded. Splitting is not free and should not be sold as free.
2. **Degree 1 without a base branch is a genuinely different regime** --
   complete, not just sound. Worth stating as an architecture recommendation
   for safety-critical KANs, and worth measuring the accuracy cost of.
3. **Grid resolution is the cost knob.** It is chosen at design time, so unlike
   an MLP's learned partition the verification budget can be fixed up front.
4. **Do not assume the network is defined off-grid.** It mostly is not.
5. **Polynomial zonotopes are the obvious next representation** -- they can
   carry a degree-`k` piece *exactly* instead of relaxing it, which would make
   `k >= 2` behave like `k = 1`. Untried on KANs, to our knowledge.
