# E3 -- Shared branching: output width is free

*id* `e3_structure` | *claims* Lemma 4(4), Theorem 4 (sec. 8.3, sec. 8.4) | *mode* `exact` | *max_stars* 200000 | *measured* 2026-08-07 12:49 | *wall* 7.8 min

Exact star reachability of a KAN layer splits over the layer's **input** coordinates and never over its output coordinates (Lemma 4(4)), so the branching factor is `prod_p r_p` -- the number of knot cells each input coordinate's reachable range meets (Theorem 4). Output width enters the cost only through matrix shapes, not through the case split. The four panels below are that statement made into a measurement: one sweep where the count must be flat, three where it must grow.

## Why the nets are untrained (and why that is the control)

The measured quantity is the **size of the induced partition**, not an accuracy. For the first layer it does not depend on the weights *at all*: the knots are fixed hyperparameters (`grid_min`, `grid_max`, `num_cells`, `degree`), so the partition of the input box into cells is decided before any training happens. For later layers the weights enter only through the intermediate coordinate *ranges*, i.e. only through which cells the hidden activations reach. Sharing one seed across the `m`-sweep therefore makes layer 1 **bit-identical** for every `m` -- `KAN.__init__` draws its layer seeds in order, and layer 0's `coef` has shape `(6, 2, n_basis)` independently of `m` -- which is exactly what turns a flat curve into a controlled measurement rather than a coincidence. A trained sweep would confound the structural claim with per-`m` optimisation noise.

The **trained control row** makes that split visible instead of assuming it. The E1 pwl net (`e1-annulus`, `[2, 6, 2]`, `G=4`, seed 0, 120 parameters, train acc 1.0000, held-out acc 0.9917) is queried on the same 5 points as the untrained net of identical shape and grid (panel B, `G=4`). Layer-1 star counts: trained [2, 2, 1, 1, 4] vs untrained [2, 2, 1, 1, 4] -- identical on every point, as Theorem 4 requires (the knots, not the weights, decide the first partition). Totals: trained [31, 33, 25, 23, 48] vs untrained [9, 12, 5, 4, 13], agreeing on 0 of 5 points -- and they need not agree, because layer 2 splits on the *learned* hidden ranges. That is exactly the dependence structure the untrained sweep is designed to isolate, and it is why the `m`-sweep (where layer 1 is bit-identical across `m`) is a controlled measurement.

## Panel A -- output width `m` (the headline)

`num_cells=8`, `eps=0.15`, 5 query points from `np.random.default_rng(30).uniform(-0.6, 0.6, (5, 2))` plus the reference point `x0 = [0.3, 0.3]` at which the design document quotes its numbers (column *stars ref*).

**Family `[2, m]`** -- one layer.

| m | edges/layer | params | stars p0 | stars p1 | stars p2 | stars p3 | stars p4 | stars ref | s p0 | s ref | s mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 36 | 4 | 4 | 4 | 2 | 4 | 4 | 0.011 | 0.011 | 0.010 |
| 4 | 8 | 72 | 4 | 4 | 4 | 2 | 4 | 4 | 0.012 | 0.012 | 0.011 |
| 8 | 16 | 144 | 4 | 4 | 4 | 2 | 4 | 4 | 0.013 | 0.011 | 0.010 |
| 16 | 32 | 288 | 4 | 4 | 4 | 2 | 4 | 4 | 0.011 | 0.011 | 0.010 |
| 32 | 64 | 576 | 4 | 4 | 4 | 2 | 4 | 4 | 0.011 | 0.011 | 0.010 |
| 64 | 128 | 1152 | 4 | 4 | 4 | 2 | 4 | 4 | 0.012 | 0.012 | 0.011 |


**Family `[2, 6, m]`** -- two layers.

| m | edges/layer | params | stars p0 | stars p1 | stars p2 | stars p3 | stars p4 | stars ref | s p0 | s ref | s mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12 + 12 | 216 | 133 | 122 | 78 | 113 | 145 | 110 | 1.658 | 1.383 | 1.513 |
| 4 | 12 + 24 | 324 | 133 | 122 | 78 | 113 | 145 | 110 | 1.619 | 1.452 | 1.477 |
| 8 | 12 + 48 | 540 | 133 | 122 | 78 | 113 | 145 | 110 | 1.585 | 1.366 | 1.499 |
| 16 | 12 + 96 | 972 | 133 | 122 | 78 | 113 | 145 | 110 | 1.592 | 1.467 | 1.505 |
| 32 | 12 + 192 | 1836 | 133 | 122 | 78 | 113 | 145 | 110 | 1.617 | 1.378 | 1.513 |
| 64 | 12 + 384 | 3564 | 133 | 122 | 78 | 113 | 145 | 110 | 1.598 | 1.382 | 1.499 |


Star count is constant down every column: 4 for `[2, m]` and 133 for `[2, 6, m]` at the first query point, and 4 / 110 at the reference point -- matching the design's expected 4 and 110 -- while `m` runs over 2...64 and the number of nonlinear units (spline edges) runs 4->128 and 24->396. Wall time follows the star count, not `m`: the 36 `[2, 6, m]` queries span 0.96-1.88 s across *query points* (they have different star counts), but at a fixed query point the max/min **across `m`** never exceeds 1.10 (gate < 2.0). `[2, m]` runs 4.1-13.3 ms throughout.


The gate itself, per query point (max/min wall time **across `m`**, which is the quantity that has to be flat). Panel A's wall times are the best of 2 runs of each query -- the minimum is the standard estimator when other processes may be competing for cores, every repeat is in the JSON (`secs_all`), and the reachability result itself is deterministic so nothing but the timing estimate is affected. Panels B-D report a single run each; their claim is orders of magnitude, not flatness.

| query point | [2, 6, m] max/min (gated < 2.0) | [2, m] max/min (reported) |
|---:|---:|---:|
| point 0 | 1.05 | 1.13 |
| point 1 | 1.05 | 1.10 |
| point 2 | 1.08 | 1.18 |
| point 3 | 1.10 | 1.06 |
| point 4 | 1.04 | 1.15 |
| reference | 1.07 | 1.09 |


**Contrast (analytic, not run).** Exact star reachability of a ReLU layer of width `m` splits on the sign of each of the `m` post-affine coordinates, so the star count is `2**m` in the worst case -- 2^64 = 1.84e+19 at the right-hand end of this sweep (Tran et al., *Star-Based Reachability Analysis of Deep Neural Networks*, FM 2019). It is drawn dashed in the figure and was not executed.


## Panel B -- grid `G`

`[2, 6, 2]`, `eps=0.15`, point counts (G=2: 5, G=4: 5, G=8: 5, G=16: 3, G=32: 1) -- the `G=32` cell is the budget: one query costs 115 s.

| G | points | layer-1 stars | per_layer | stars | stars min | stars max | s (pt 0) | s mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5 | 2 | 2, 5 | 5 | 2 | 8 | 0.06 | 0.07 |
| 4 | 5 | 2 | 2, 9 | 9 | 4 | 13 | 0.18 | 0.16 |
| 8 | 5 | 4 | 4, 133 | 133 | 78 | 145 | 1.67 | 1.56 |
| 16 | 3 | 9 | 9, 779 | 779 | 779 | 1223 | 10.79 | 13.99 |
| 32 | 1 | 16 | 16, 9939 | 9939 | 9939 | 9939 | 115.05 | 115.05 |


From `G=2` to `G=32` the star count at the common query point grows 5 -> 9939 (x1988) and the query cost 0.0629 s -> 115 s (x1830). Grid resolution, not width, is what exact reachability actually pays for.


## Panel C -- depth

`[2] + [4]*(D-1) + [2]`, `num_cells=4`, `eps=0.15`, 5 sample points plus the reference point `x0 = [0.3, 0.3]`.

| D (layers) | widths | per_layer (pt 0) | per_layer (ref x0) | stars (pt 0) | stars min | stars max | s (pt 0) | s (ref) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | [2, 2] | 2 | 1 | 2 | 1 | 4 | 0.004 | 0.004 |
| 2 | [2, 4, 2] | 2, 7 | 1, 4 | 7 | 3 | 10 | 0.061 | 0.050 |
| 3 | [2, 4, 4, 2] | 2, 7, 17 | 1, 4, 12 | 17 | 8 | 22 | 0.167 | 0.127 |
| 4 | [2, 4, 4, 4, 2] | 2, 7, 17, 59 | 1, 4, 12, 32 | 59 | 22 | 75 | 0.706 | 0.368 |
| 5 | [2, 4, 4, 4, 4, 2] | 2, 7, 17, 59, 145 | 1, 4, 12, 32, 137 | 145 | 103 | 171 | 1.956 | 1.491 |
| 6 | [2, 4, 4, 4, 4, 4, 2] | 2, 7, 17, 59, 145, 392 | 1, 4, 12, 32, 137, 349 | 392 | 248 | 488 | 4.927 | 5.402 |


The compounding across layers is the object of interest: the deepest net's per-layer frontier is `[2, 7, 17, 59, 145, 392]` at query point 0 and `[1, 4, 12, 32, 137, 349]` at the reference point -- each layer replaces every star in the frontier by the knot cells its 4 input coordinates jointly straddle, and the counts compound. Total stars grow 2 -> 392 (x196) over 1...6 layers.


## Panel D -- input width `n`

`[n, 6, 2]`, `num_cells=8`, `eps=0.25`, `x0 = 0.3*ones(n)` as point 0, point counts (n=1: 3, n=2: 3, n=3: 3, n=4: 1) -- the `n=4` query costs 70.9 s.

| n | points | layer-1 stars | prod_p r_p = 2^n | per_layer | total stars | s (x0) | s mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 2 | 2 | 2, 19 | 19 | 0.34 | 0.30 |
| 2 | 3 | 4 | 4 | 4, 230 | 230 | 2.99 | 3.46 |
| 3 | 3 | 8 | 8 | 8, 1286 | 1286 | 16.08 | 16.21 |
| 4 | 1 | 16 | 16 | 16, 6385 | 6385 | 70.89 | 70.89 |


**Direct confirmation of Theorem 4.** At `eps=0.25` the input box has width 0.5 and the cell width is 0.4, so every input coordinate's range meets exactly `r_p = 2` cells; Theorem 4 predicts a first-layer star count of `prod_p r_p = 2^n`. Measured: 2, 4, 8, 16 for n = 1, 2, 3, 4 -- exactly 2, 4, 8, 16. The totals (19, 230, 1286, 6385, i.e. x336 over the sweep) then compound through layer 2, whose 6 input coordinates each straddle more cells as the first layer's output ranges widen.


## Soundness checks

| check |  | verdict | detail |
|---:|---:|---:|---:|
| S1_no_split_truncated | MUST PASS | PASS | 0 of 142 queries truncated |
| S2_stars_out_eq_per_layer_last | MUST PASS | PASS | 0 of 142 queries mismatched |
| A1_stars_constant_in_m | MUST PASS | PASS | 12 (family, point) groups, each with 6 values of m; 0 non-constant |
| A2_time_flat_in_m | MUST PASS | PASS | max/min wall time across m for [2, 6, m], per point; gate < 2.0. [2, m] ratios are reported only: those queries take a few ms, where process noise dominates. |
| D1_layer1_eq_prod_r_p | report | PASS | Theorem 4: layer-1 star count = prod_p r_p; at eps=0.25 with cell width 0.4 every coordinate meets r_p = 2 cells. |
| R1_matches_design_reference | report | PASS | DESIGN sec. 4 reference values at x0 = [0.3, 0.3]; reported, not gated -- a mismatch means the environment moved, not that a bound is unsound. |
| T1_layer1_weight_independent | MUST PASS | PASS | trained vs untrained [2,6,2] G=4 on 5 shared points: layer-1 counts agree on 5, totals on 0 (totals need not agree -- layer 2 sees the learned ranges) |
| S3_certified_contains_sampled | MUST PASS | PASS | 23 of 142 queries sampled (budget 5000 LPs); exact mode should give ratio ~1. |
| S4_all_layers_exact | MUST PASS | PASS | 0 of 142 runs relaxed |


`S3` is the standing project rule that no certified bound is reported without an attainable comparison: on 23 of 142 queries (those whose hull costs <= 5000 LPs) the certified interval hull of the star union is compared against 4000 uniform samples plus the box corners; every one contains the sampled range, with mean certified/sampled width ratio <= 1.0204 -- exact mode, so ~1 is the expectation, not a coincidence.


`R1` is the environment check DESIGN sec. 1 asks for: at the design's reference point `x0 = [0.3, 0.3]` this run measured A [2, 6, m] stars = [110]; A [2, m] stars = [4]; C D=6 per_layer = [1, 4, 12, 32, 137, 349], against the design's A [2, 6, m] stars = [110]; A [2, m] stars = [4]; C D=6 per_layer = [1, 4, 12, 32, 137, 349] -- every one reproduces exactly.


Wall-clock reproduction is looser than star counts, as expected. The design's cost notes give 217 s for the `G=32` query and 76 s for `n=4`; this run measured 115 s and 70.9 s. The `n=4` number matches -- same net, same `x0`. The `G=32` one does not, and the design does not record which query point produced it; cost tracks the star count, which at `G=16` already varies 779-1223 across query points. Star counts are exact combinatorial quantities and reproduce bit-for-bit at the reference point (check `R1`); seconds are reported as measured and should not be over-read.


`A2` gates only the `[2, 6, m]` family. The `[2, m]` queries take 4.1-13.3 ms, where OS scheduling noise dominates the signal; their ratios are recorded in the JSON (`A2_time_flat_in_m.ratios_thin_reported_not_asserted`) and reported, not asserted.


## Figure

`results/figures/f4_structural_scaling.{pdf,png}` -- 2 rows x 4 columns; columns are the four panels, top row exact star count, bottom row wall time per query. Log `y` throughout; log `x` for `m` and `G`. The line is the value at the query point common to every cell of a sweep (point 0, which for panel D is the design's `x0 = 0.3*ones(n)`), because the point counts differ across cells and a mean would not be comparable; the shaded band is the min-max over the points actually measured there. The dotted triangles are the layer-1 star count `prod_p r_p`. The dashed black line in panel A is the analytic `2**m` ReLU reference -- cited, not run.


## Reproduction

```
python experiments/e3_structure.py          # measure (~8 min)
python experiments/e3_structure.py --render-only  # tables + figure from cached JSON
```
