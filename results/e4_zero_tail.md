# E4 -- Zero-tail soundness: naive extrapolation certifies a false ROBUST

**Claim** Proposition 1 (theory sec. 8.5) | **script**
`experiments/e4_zero_tail.py` | **id** `e4_zero_tail` | written 2026-08-07 12:31 |
numpy 2.2.6

A KAN edge is *identically zero* outside its extended knot range. `kanverify`
represents those tails as explicit zero pieces, so a box that escapes the grid is
handled soundly and completely (Prop. 1(iii)). A verifier that instead
**extrapolates** the boundary cell's polynomial bounds a function the network does
not realise (Prop. 1(i)). This experiment builds that broken propagator -- a copy of
the `kanverify.reach` / `kanverify.spline` path with **exactly one** change, the tail
rule -- and runs the two side by side on the same instances.

**Headline.** On the 2-D instance over the box [1.7, 2.2] x [0.1, 0.4] the network truly attains
z in [-0.15000, 0.05000]. `kanverify` (mode `exact`,
1 star) certifies [-0.15000, 0.05000] and
reports the property `z >= 0` **VIOLATED**, returning the witness
x = (1.700, 0.400) at which a forward pass gives z = -0.15000. The
extrapolating propagator certifies
[0.21000, 1.31000] -- a **lower bound of
+0.21000 on a region where the first coordinate's edge is identically
zero** -- and therefore reports **ROBUST**. That is a false ROBUST: the
certified interval does not even intersect the attainable one.

## 1. The two instances

Both use `KANLayer(..., grid_min=0.0, grid_max=1.0, num_cells=2, degree=1,
use_base=False)`, whose extended knots are [-0.5, 0, 0.5, 1, 1.5]. A degree-1 spline equals
`coef[j]` at `t_j` (j = 0,1,2) and 0 at `t_-1` and `t_3`, so a **negative last
coefficient** makes the last bounded cell rise into the right tail: extrapolating it
yields *positive* values where the network is zero -- the optimistic direction
Prop. 1(i) needs.

- **I1 (1-D, minimal)** `coef[0,0] = [0.4, -0.2, -0.9]`; per cell
  `[-0.5,0]: 0.8x`, `[0,0.5]: 0.4-1.2x`, `[0.5,1]: -0.2-1.4(x-0.5)`,
  `[1,1.5]: -0.9+1.8(x-1)`. Box `[1.6, 2.1]` lies entirely in the right tail, where
  phi == 0 and the extrapolated edge is `1.8(x-1.5)`. Property `phi(x) >= 0.1`.
- **I2 (2-D, headline)** adds `coef[0,1] = [7/60, -13/60, 0]`. Box
  `[1.7, 2.2] x [0.1, 0.4]`: coordinate 1 in the right tail, coordinate 2 inside the
  grid where that edge is genuinely affine and decreasing (slope -2/3).
  Property `z >= 0`.

| instance | propagator | box | where | certified | sampled | certified contains sampled? | tau | verdict | LP argmin x | true z there | stars | s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I1 | kanverify-exact | [1.6, 2.1] | out-of-grid | [0.00000, 0.00000] | [0.00000, 0.00000] | yes | 0.1 | VIOLATED | (1.600) | 0.00000 | 1 | 0.003 |
| I1 | extrapolating | [1.6, 2.1] | out-of-grid | [0.18000, 1.08000] | [0.00000, 0.00000] | **NO** | 0.1 | ROBUST | (1.600) | 0.00000 | 1 | 0.002 |
| I1 | kanverify-exact | [0.1, 0.4] | in-grid | [-0.08000, 0.28000] | [-0.08000, 0.28000] | yes | 0.1 | VIOLATED | (0.400) | -0.08000 | 1 | 0.002 |
| I1 | extrapolating | [0.1, 0.4] | in-grid | [-0.08000, 0.28000] | [-0.08000, 0.28000] | yes | 0.1 | VIOLATED | (0.400) | -0.08000 | 1 | 0.002 |
| I2 | kanverify-exact | [1.7, 2.2] x [0.1, 0.4] | out-of-grid | [-0.15000, 0.05000] | [-0.15000, 0.05000] | yes | 0 | VIOLATED | (1.700, 0.400) | -0.15000 | 1 | 0.003 |
| I2 | extrapolating | [1.7, 2.2] x [0.1, 0.4] | out-of-grid | [0.21000, 1.31000] | [-0.15000, 0.05000] | **NO** | 0 | ROBUST | (1.700, 0.400) | -0.15000 | 1 | 0.003 |
| I2 | kanverify-exact | [0.1, 0.4] x [0.1, 0.4] | in-grid | [-0.23000, 0.33000] | [-0.23000, 0.33000] | yes | 0 | VIOLATED | (0.400, 0.400) | -0.23000 | 1 | 0.003 |
| I2 | extrapolating | [0.1, 0.4] x [0.1, 0.4] | in-grid | [-0.23000, 0.33000] | [-0.23000, 0.33000] | yes | 0 | VIOLATED | (0.400, 0.400) | -0.23000 | 1 | 0.003 |

`stars` is the star count out of the (single) layer; `s` is wall-clock seconds for
the reachability pass. `LP argmin x` is the input the propagator's own minimising LP
selects, and `true z there` is a **forward pass of the real network** at that input --
so on a `VIOLATED` row it is a confirmed counterexample, and on the two extrapolating
`ROBUST` rows it is the point that refutes the certificate. Sampled ranges use
20000 uniform points **plus all box corners**, seed
0 (`C.certified_vs_attainable`). The corners are why the sampled
endpoints land on the extrema exactly: dropping them, the same draw on the I2
out-of-grid box gives [-0.14999, 0.04998],
reproducing the design document's validated reference for this instance to all five
quoted digits.

## 2. Soundness checks

| check | what it asserts | value | result |
|---:|---:|---:|---:|
| G-I1 in-grid agreement | largest absolute disagreement between the two propagators' certified endpoints on the in-grid box [0.1, 0.4]; must be <= 1e-9 | 0.000e+00 | PASS |
| G-I2 in-grid agreement | largest absolute disagreement between the two propagators' certified endpoints on the in-grid box [0.1, 0.4] x [0.1, 0.4]; must be <= 1e-9 | 0.000e+00 | PASS |
| S-I1 kanverify sound | containment slack on the out-of-grid box (certified must enclose sampled, so this must be <= 0 up to the 1e-7 tolerance in C.certified_vs_attainable) | 0.000e+00 | PASS |
| S-I2 kanverify sound | containment slack on the out-of-grid box (certified must enclose sampled, so this must be <= 0 up to the 1e-7 tolerance in C.certified_vs_attainable) | 1.388e-17 | PASS |
| F-I1 extrapolating UNSOUND | same containment slack for the extrapolating propagator; must be > 0, i.e. its certified interval does NOT contain the sampled one (this is the finding, not a failure) | 1.800e-01 | PASS |
| F-I2 extrapolating UNSOUND | same containment slack for the extrapolating propagator; must be > 0, i.e. its certified interval does NOT contain the sampled one (this is the finding, not a failure) | 3.600e-01 | PASS |
| P-I1 false ROBUST | extrapolating verdict is ROBUST with certified lower bound +0.18000 >= tau=0.1, yet a forward pass at its own LP minimiser gives z=0.00000 < tau; value is that z | 0.000e+00 | PASS |
| P-I2 false ROBUST | extrapolating verdict is ROBUST with certified lower bound +0.21000 >= tau=0, yet a forward pass at its own LP minimiser gives z=-0.15000 < tau; value is that z | -1.500e-01 | PASS |
| T trained-net sound | C.certified_vs_attainable on the E1 pwl net at x0=[1.5,1.5], eps=0.5 (box escapes the grid); value is the certified/sampled width ratio, sound must be True | 1.008e+00 | PASS |
| T trained-net verdict sound | C.check_verdict: certified margin <= attack margin, witness (if any) confirmed; value is the attack margin | -3.632e+01 | PASS |

0 of 10 checks failed.

The **in-grid agreement guard** is what makes the demonstration mean anything: on the
in-grid box [0.1, 0.4] x [0.1, 0.4] the two propagators agree to 0.000e+00 (threshold 1e-9)
on both certified endpoints. The divergence out of grid is therefore the tail rule and
nothing else -- not a different relaxation, not a different split, not a different LP.

## 3. Reading the table

On I1 the true function on the box is identically 0, so the sampled interval is
[0.00000, 0.00000]. `kanverify` certifies exactly
[0.00000, 0.00000] -- width
0.00000, i.e. the tail is not merely enclosed but
*represented*. Since 0.00000 < tau = 0.1, every point of the
box witnesses the violation and the verdict is **VIOLATED**. The extrapolating
propagator instead evaluates the last cell's polynomial past `t_3 = 1.5`, giving
[0.18000, 1.08000]; its lower bound
0.18000 >= tau = 0.1, so it answers **ROBUST** --
for a property that is false at *every* point of the box.

This is not a tightness question. The extrapolating certified interval sits
0.18000 above the attainable maximum on I1 and
0.16000 above it on I2; a sound over-approximation may
be arbitrarily loose but can never be *disjoint* from the attainable set, which is
exactly what checks `F-I1` / `F-I2` record.

On I2 the LP minimiser is a genuine input because reachability was exact
(`exact = True`), so the witness comes back in input space with no
bookkeeping and is re-confirmed by a forward pass: z = -0.15000 at
x2 = 0.400 (any x1 in the box gives the same value, the first
edge being zero there). The extrapolating run reports no witness at all -- it
believes the property holds.

## 4. The broken propagator, precisely

`_eval_extrap` is `kanverify.spline.eval_piecewise_poly` with the final
`np.where(inside, out, 0.0)` deleted. `_regions_extrap` is
`kanverify.reach._regions` with the `(-inf, t_0)` piece reporting cell 0 and the
`(t_last, inf)` piece reporting cell `n_cells-1` instead of `None`.
`_relax_edges_extrap`, `reach_layer_extrap` and `reach_extrap` mirror their kanverify
originals line for line; every diverging line carries a `THE BREAK` comment naming
what kanverify does there, and kanverify's now-unreachable `cell is None` branches are
kept as comments so the correspondence stays visible. `_lift_relaxed` (Theorem 2) is
**imported** from `kanverify.reach` rather than copied, so the two paths cannot drift
apart anywhere except in the tail rule. Nothing in `kanverify/` was modified.

## 5. Trained-net check (Prop. 1(iii))

The E1 `pwl` net (`C.train_best(C.load_case("e1-annulus"), "pwl", seeds=(0,))`,
seed 0, train acc 1.0000, held-out acc 0.9917,
120 parameters -- matching the design's reproducibility
reference) verified at x0 = [1.5, 1.5], eps = 0.5: a box that escapes the fitted grid
[-1.6, 1.6] on both coordinates.

- verdict **FALSIFIED**, certified margin -37.629309, attack margin
  -36.316781
- certified output box
  [-18.59316, 1.14526] x [-0.95194, 19.03615]
- sampled output box
  [-18.43579, 1.13821] x [-0.94652, 18.88695]
- `C.certified_vs_attainable`: **sound = True**, width ratio
  1.0081
- 58 output stars (per layer [4, 58]), exact = True,
  split_truncated = False, 0.74 s
- `C.check_verdict` (certified margin <= attack margin, witness re-confirmed):
  sound = True

Where the box sits relative to grid and support: layer 0: input range [1.000, 2.000], grid [-1.6, 1.6], support [-2.4, 2.4], 2/2 coords out of grid, 0/2 out of support; layer 1: input range [-2.761, 3.430], grid [-1.6, 1.6], support [-2.4, 2.4], 6/6 coords out of grid, 5/6 out of support.

Read that honestly. At layer 0 all 2 input coordinates leave the
*fitted* grid but stay inside the spline *support*, so what they meet are the decaying
boundary cells, not the identically-zero unbounded tails. The unbounded tails are
reached one layer later: 5 of 6 hidden
coordinates run outside layer 1's support [-2.4,
2.4], so the zero pieces are genuinely exercised on a trained
network and not only on the hand-built instances. Prop. 1(iii) is that this needs no
special case: the box simply meets more pieces, some of them zero, and exact mode
stays exact (True) and complete (the verdict comes with a confirmed
counterexample, `cex_confirmed = True`).

## 6. Figure

`results/figures/f2_edge_anatomy.pdf` / `.png`.

F2 One KAN edge, end to end. Degree-1 spline on grid [0,1] with G=2, so the extended knots are
[-0.5, 0, 0.5, 1, 1.5] and the edge is identically zero outside them (grey). The query box [1.6,
2.1] lies entirely in the right zero tail. kanverify propagates the explicit zero piece and
certifies [0.00, 0.00] (blue bar) -- containing the sampled range [0.00, 0.00], so the property
phi >= 0.1 is correctly reported VIOLATED. The extrapolating propagator continues the last
cell's polynomial (dashed vermillion) and certifies [0.18, 1.08] (vermillion bar): **the
vermillion bar is the unsound one** -- it lies entirely above the threshold and does not even
intersect the attainable range, so the broken verifier reports ROBUST for a property that every
point of the box violates. On cell 2 the parallel relaxation bounds coincide (gap = 0 exactly):
a degree-1 edge is affine on each cell, which is why exact mode is exact (Thm. 1).

## Cost

0.76 s of measurement in total (0.020 s for the eight
instance passes, 0.74 s for the trained-net query; training the E1 pwl net
is the rest of the wall clock). Budget was < 2 min, and no reduction in point counts
was needed. `--render-only` re-renders this file and the figure from
`results/e4_zero_tail.json` and measures nothing: every number the figure needs is cached in
`meta["f2"]`.
