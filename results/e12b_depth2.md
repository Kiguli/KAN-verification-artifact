# E12b -- depth 2 at 784 inputs: repairing E9's training failure, and what depth costs

`experiments/e12b_depth2.py` * id `e12b_depth2` * `DESIGN3.md` sec.2 (binding) * claims sec.8.1, sec.8.4, sec.8.6.
Wall **42.3 min** of a 50 min budget. MUST PASS: **12/12**.

E9's `cubic16` scored **0.0369** -- below the 0.10 chance level -- because layer 2 was dead from initialisation. Moving **two floats**, layer 2's `grid_min` and `grid_max`, takes the same architecture with a **bit-identical layer 1** (D-C1 proves it, hash and all) to **0.9369**, with **100.0%** of hidden activations inside layer 2's spline support. That is a live depth-2 KAN, and sec.2.7's depth comparison is therefore about depth and not about a residual.

## 1. The diagnosis: before and after

Both columns are measured over all 10,000 test images (batched at 2,000). E9's column is recomputed from `recomputed from data/mnist/kan_cubic16.npz`; no number is typed out of a markdown file.

| quantity | E9 `cubic16` | fixed (`B`) |
|---|---:|---:|
| layer-2 `grid_min, grid_max` | 0.000, 1.000 | -157.121, 75.095 |
| layer-2 spline support | [-0.600, 1.600] | [-296.450, 214.425] |
| layer-2 cell width | 0.2000 | 46.4432 |
| layer-1 output range | [-59.81, -21.82] | [-141.93, 52.42] |
| mean abs(layer-1 output) | 42.405 | 34.785 |
| **fraction of hidden activations inside the support** | **0.0000** | **1.0000** |
| clean test accuracy | 0.0369 | 0.9369 |
| layer-2 edges with an identically-zero spline branch over the data | 160 / 160 | 0 / 160 |

Outside `[knots[0], knots[-1]]` every B-spline basis function vanishes (Proposition 1), so an edge in that state contributes nothing to the forward pass **and receives no gradient**. That is the whole of the E9 failure: not a bad learning rate, not a bad seed -- a grid on the wrong interval.

## 2. The controlled construction (D-C1)

`KAN.__init__` broadcasts one `layer_kw` to every layer, so a per-layer grid cannot be passed through it. The net is therefore assembled from explicitly built `KANLayer`s under `KAN.__init__`'s own seed rule (`rng = default_rng(0)`, then `int(rng.integers(1 << 30))` per layer, in layer order) -- the construction `DESIGN.md` sec.5 already uses for E4's instance 2. **Nothing in `kanverify/` is modified.**

Checked against E9's own constructor call `KAN([784,16,10], seed=0, num_cells=5, degree=3, use_base=True, grid_min=0.0, grid_max=1.0)`: layer-1 `coef` == and `w_base` ==; layer-2 `coef` == and `w_base` ==; the two nets differ in **exactly** `grid_min, grid_max` and nothing else. Both hash to `921b6995cb628ab3...` (114,336 parameters, 12,704 edges), because the initial weights are literally the same array -- the grid is geometry, not parameters.

So the only difference between E9's failed run and this one is **two floats**, and every accuracy difference below is caused by them.

## 3. Three placements: two trained, one rejected with a measurement

All three place layer 2's grid from the *measured* distribution of layer-1 outputs. `H` is always `net.layers[0].forward(Xtr[:5000])` -- a fixed prefix, not a draw, so no seed is needed -- and the percentile grid is `lo, hi = percentile(H, 0.1), percentile(H, 99.9)`, `w = hi - lo`, `g2 = (lo - 0.25 w, hi + 0.25 w)`. From the **initialised** layer 1 that gives `g2 = (-3.0182, 3.0946)`.

### 3.1 The screen, and what it gets right and wrong

Trained on the first 20,000 images with `PLAN20 = [[0.01, 1, 0], [0.01, 2, 1]]` (3 epochs), held-out accuracy on all 10,000 test images. The control is E9's configuration `g2 = (0.0, 1.0)` at the identical budget -- it is not a candidate, it is the "before".

| strategy | name | held-out acc | inside support | re-grids | s |
|---:|---:|---:|---:|---:|---:|
| ctrl | E9 configuration (control) | 0.2220 | 0.0043 | 0 | 95 |
| A | pct-init | 0.8937 | 0.1836 | 0 | 94 |
| B | pct-init + re-grid | 0.9131 | 1.0000 | 2 | 115 |

The control's hidden range at the end of the screen was `[-75.65, 49.38]` against layer 2's support `[-0.600, 1.600]` -- the E9 failure, reproduced in 95 seconds.

**The screen is a proxy, and it ranks correctly.** Screen order B > A; full-run order B > A. The screen and the full run agree on the ordering here, and both candidates were still trained to completion, as sec.2.3 requires. Note that this is itself a difference from the design's validated run, where the screen ranked `A > B` (0.8937 vs 0.8874) and the full run reversed it. The rule that saved that run -- train both, select on the full run -- is the same rule that makes this one uninteresting, which is the point of having it: a proxy you only trust when it agrees is not a proxy you can use to skip work.

### 3.2 The full runs

**Strategy A -- `pct-init`.** Grid placed once, from the initialised layer 1, then trained by the standard plan. 9 epochs on 60,000 images, `PLAN = [[0.01, 3, 0], [0.003, 3, 1], [0.001, 3, 2]]`, 573 s (from cache; the wall is the recorded cold-run cost). Held-out after each stage: 0.9034 -> 0.9117 -> 0.9220. Final **0.9220**, inside-support **0.1519**, layer-2 grid `(-3.0, 3.1)`, cell width **1.223**, sha `da35aa98d7717a7f...`.

**Strategy B -- `pct-init + re-grid`.** A, plus a function-preserving re-grid of layer 2 after every stage. 9 epochs on 60,000 images, `PLAN = [[0.01, 3, 0], [0.003, 3, 1], [0.001, 3, 2]]`, 611 s (from cache; the wall is the recorded cold-run cost). Held-out after each stage: 0.9032 -> 0.9285 -> 0.9369. Final **0.9369**, inside-support **1.0000**, layer-2 grid `(-157.1, 75.1)`, cell width **46.443**, sha `a2dc233508c4f64f...`.

| after stage | new g2 lo | new g2 hi | acc before | acc after | delta | lstsq resid | inside support | D-C2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | -85.1 | 61.8 | 0.9034 | 0.9032 | -0.0002 | 4.99 | 1.0000 | preserved |
| 1 | -161.6 | 75.3 | 0.9278 | 0.9285 | +0.0007 | 4.30 | 1.0000 | preserved |
| 2 | -157.1 | 75.1 | 0.9366 | 0.9369 | +0.0003 | 1.09 | 1.0000 | preserved |

The re-grid is exactly pykan's `update_grid_from_samples`, written in this script from the public `kanverify.spline.bspline_basis` (`numpy.linalg.lstsq (rcond=None)`) with **no change to `kanverify/`**: the spline part's values on the samples are the least-squares target on the new knots, and `w_base` is copied unchanged because the SiLU branch is grid-independent. Every re-grid is gated (D-C2): if held-out accuracy moves by more than 0.005 the old layer is restored and the row says so. A re-grid that changes the function is not a re-grid.

**The honest cost of B.** B's re-grids follow the activations outward, so its final layer-2 grid is `(-157.1, 75.1)` -- cell width **46.44** against A's **1.22**. Corollary 2 makes the relaxation gap quadratic in cell width, so B buys its accuracy and its live spline branch at the price of a coarser layer-2 partition; sec.5 reports `gap_layer2` against that width, and the direction Corollary 2 predicts is the direction to check. A third variant -- re-grid **and** raise layer 2's `num_cells` to compensate -- is future work and is **not run here**, because it leaves the efficient-kan default (`G = 5`, `k = 3`) that this whole line of experiments is anchored to.

**Cell width against the relaxation gap, measured on both nets over the same images** (the first three verification images at `eps = 1/255`, relax layer 1 -> certified hidden box -> relax layer 2, i.e. exactly what the verifier does):

| net | layer-2 cell width | grid lo | grid hi | mean gap layer 1 | mean gap layer 2 | mean hidden width | hidden inside support |
|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1.223 | -3.0 | 3.1 | 7.060e-06 | 7.397e-03 | 0.9424 | 0.0945 |
| B | 46.443 | -157.1 | 75.1 | 1.087e-05 | 1.575e-03 | 1.7933 | 1.0000 |

`B`'s layer-2 cells are **38.0x** wider than `A`'s, and its measured layer-2 gap is **0.21x** `A`'s -- i.e. **smaller**.

**That is the opposite of the naive reading of Corollary 2, and it is reported as measured.** The corollary bounds the relaxation gap of a *fixed* edge function as its cell width shrinks; it does not compare two *different* functions. `B` and `A` are different layer 2s, trained to different weights, relaxed over different certified hidden boxes (1.793 against 0.942 wide), with different Lipschitz constants. A cross-net comparison is therefore **not a test of Corollary 2** and must not be read as one. What the two rows do license is the practical statement: on this pair, the coarser partition did **not** cost tightness at layer 2 -- plausibly because `A`'s hidden box lies 91% outside its own spline support, where the certified range is carried by the SiLU branch rather than by a well-resolved spline. The cell-width price sec.2.2 anticipates is real in the theory and was not observed here; a controlled test would vary `num_cells` on one net, which sec.2.2 explicitly leaves as future work.

### 3.3 Strategy C -- `rescale`: considered, measured, rejected

The tempting fix is to standardise layer 1's output scale: multiply `layers[0].coef` and `layers[0].w_base` by `c` (which scales `z1` by exactly `c`, both branches being linear in their parameters) and refit layer 2 on `c H`. It was implemented and measured. It does not work, for two reasons worth stating because they are what a reader will propose.

1. **In principle it cannot help.** A linear change of the hidden coordinate maps a `G`-cell B-spline to a `G`-cell B-spline with knots scaled by the same `c`, so the cell width *relative to the function's own variation* -- the only thing Corollary 2's `h^2` gap depends on -- is invariant. Rescaling the hidden coordinate is a change of units. The E9 failure was a **placement** error, not a scale error, and placement is what A and B fix.
2. **In practice it costs accuracy**, because the one part of the layer that is *not* scale-equivariant is the SiLU base branch (`silu(c h) != a silu(h)`), so the refit must fold the old base branch into the spline target and start a new one at zero; whenever the new knots are not the exact image of the old ones the refit is lossy.

**Measured on this machine**, on *both* candidates, one rescaling re-grid (`c = 1 / std(H)`, i.e. a hidden coordinate standardised to unit variance):

| net C was applied to | c | held-out before | after | delta | lstsq resid | new knots = c x old knots? | max knot deviation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.0355 | 0.9220 | 0.9196 | -0.0024 | 7.72 | no | 5.794e+00 |
| B | 0.0283 | 0.9369 | 0.9366 | -0.0003 | 6.13 | yes | 5.329e-15 |

The two rows say different things, and the difference is exactly reason (2). Where the grid was **already** placed by the percentile rule on the net's own activations, the same rule applied to `c H` returns the **exact image** of the old knots under `c`, the spline refit is then an identity up to least squares, and C is nearly free (`B`: -0.0003). Where the grid was placed at **initialisation** and the activations have since drifted, the new knots are not that image (`A`: max knot deviation 5.794e+00), the base-branch fold has to be absorbed by a spline on genuinely different knots, and held-out accuracy moves **0.9220 -> 0.9196** (`-0.0024`).

So the practical objection is real but **conditional**, and this run is more specific than the design's: C costs accuracy precisely when the rescaling is not a relabelling of the knots it already had -- worst case measured here `-0.0024` on `A` -- and costs nothing when it is, which is the case in which it also **achieves nothing**. That is reason (1) restated as a measurement: where C is free it is a change of units, and where it is not a change of units it is lossy. The placement-only re-grids of B, by contrast, moved held-out accuracy by -0.0002 at best and +0.0007 at worst while moving 100% of the activations inside the support. C is reported as a **negative result** and is not implemented in this script beyond the measurements that justify rejecting it.

The design's validated run reports a single much larger drop (0.9125 -> 0.6743) for this step. This run does not reproduce a drop of that size on either candidate, and that is recorded rather than smoothed: the size of the loss depends on how far the re-placed knots sit from the image of the old ones, which depends on the net C is applied to. The **direction** of the conclusion is unchanged, and reason (1) -- which is an argument, not a measurement -- is what actually rejects C.

### 3.4 Reproduction check against the design's own measurements

`DESIGN3.md` sec.0 requires a runner whose numbers differ materially from the design's validated run to stop and report it. The right-hand column is **quoted from the design, not measured here**; everything reported as a result of this experiment is measured by this script.

| quantity | measured here | DESIGN3 sec.2.2 | difference |
|---:|---:|---:|---:|
| screen ctrl accuracy | 0.2220 | 0.2220 | +0.0000 |
| screen ctrl inside-support | 0.0043 | 0.0050 | -0.0007 |
| screen A accuracy | 0.8937 | 0.8937 | +0.0000 |
| screen A inside-support | 0.1836 | 0.1810 | +0.0026 |
| screen B accuracy | 0.9131 | 0.8874 | +0.0257 |
| screen B inside-support | 1.0000 | 1.0000 | +0.0000 |
| full A accuracy | 0.9220 | 0.9220 | +0.0000 |
| full A inside-support | 0.1519 | 0.1480 | +0.0039 |
| full B accuracy | 0.9369 | 0.9361 | +0.0008 |
| full B inside-support | 1.0000 | 1.0000 | +0.0000 |
| E9 cubic16 accuracy | 0.0369 | 0.0369 | +0.0000 |
| E9 inside-support | 0.0000 | 0.0000 | +0.0000 |

**1 quantity(ies) differ by more than 0.005: `screen B accuracy` (+0.0257).** Reported, not absorbed. The control and Strategy A reproduce the design's screen numbers, which pins the machine, the data and the seed rule; so the divergence is confined to the arm that re-grids. The most likely cause is the re-grid schedule: sec.2.2's full-run evidence quotes **three** re-grid deltas for a **three**-stage plan, so this script re-grids after *every* stage (two of them in the two-stage screen), and sec.2.3's phrase "between the stages" would give one fewer. That changes B and leaves the control and A untouched, which is exactly the pattern observed. The experiment's logic is unaffected: both candidates are trained to completion and sec.4 selects on the full run, never on the screen.

## 4. Which net gets verified, and why that is not a tie-break

Rule (sec.2.3, mechanical): among candidates clearing the 0.90 accuracy gate, verify the one with the highest held-out accuracy **subject to `inside_support >= 0.5`**, where `inside_support` is the fraction of hidden activations over the 10,000 test images that lie inside layer 2's spline support.

| candidate | full-run acc | inside support | screen acc | screen inside | layer-2 cell width | verified |
|---:|---:|---:|---:|---:|---:|---:|
| A | 0.9220 | 0.1519 | 0.8937 | 0.1836 | 1.223 |  |
| B | 0.9369 | 1.0000 | 0.9131 | 1.0000 | 46.443 | YES |

2 of 2 candidates cleared the accuracy gate; 1 cleared the inside-support constraint as well. Selected: **B**.

The constraint is a *scoping requirement*, not a tie-break: a net whose activations sit in layer 2's zero tails has a spline branch that contributes nothing there, so verifying it would answer a question about "depth 1 plus a SiLU residual" rather than about depth 2 -- and sec.6's whole point is the depth question.

## 5. Verification at depth 2

`eps in {1, 2}/255`, **25 images** drawn from the fixed net's correctly-classified test set (9,369 of 10,000) with `np.random.default_rng(1616)`; overlap with E9's 50-image draw: **0** image(s). Class histogram of the draw: [1, 5, 2, 3, 4, 0, 3, 1, 4, 2] -- a 25-image sample of a 10-class problem is not balanced and is not presented as if it were.

Mode `approx`, `tighten=True`, on the sparse path, all of it imported from `experiments/mnist.py`:

```
A1, ol1, oh1, el1, eh1 = mnist.relax_layer_sparse(net.layers[0], lo, hi)
S1 = mnist.KANSparseStar(lo, hi, A1, ol1, oh1, el1, eh1, tighten=True)
h_lo, h_hi = S1.bounds()                       # 32 sparse LPs
A2, ol2, oh2, el2, eh2 = mnist.relax_layer_sparse(net.layers[1], h_lo, h_hi)
S2 = mnist.KANSparseStarDeep(S1, A2, ol2, oh2, el2, eh2, tighten=True)
```

| eps/255 | n | ROBUST | FALSIFIED | UNKNOWN | certified | Wilson lo | Wilson hi | empirical robust | mean margin | mean attacked | mean gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25 | 24 | 1 | 0 | 0.960 | 0.805 | 0.993 | 0.960 | 5.2793 | 5.3372 | 0.0579 |
| 2 | 25 | 23 | 2 | 0 | 0.920 | 0.750 | 0.978 | 0.920 | 4.3015 | 4.5091 | 0.2076 |

### 5.1 The hidden box -- the measurement the paper should quote for depth at scale

| eps/255 | secs hidden bounds (32 LPs) | s / LP | mean hidden width | hidden inside support | gap layer 1 | gap layer 2 | secs relax 1 | secs / query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.765 | 0.0551 | 1.9648 | 1.0000 | 1.28e-05 | 3.09e-03 | 5.31 | 17.64 |
| 2 | 2.163 | 0.0676 | 3.8928 | 1.0000 | 4.74e-05 | 1.14e-02 | 5.28 | 18.23 |

`S1.bounds()` costs **32 sparse LPs** per query -- 2 per hidden coordinate -- and that is the price of depth, paid once per query before layer 2 can be relaxed at all. E9 measured 1.71 s / 32 LPs / 53 ms per LP on the **dead** net; this run repeats it on a live one: **1.96 s / 32 LPs / 61 ms per LP**.

The program grows with depth, and the growth **is** the measurement. Layer 2's tighten rows are dense -- row `q` of `V1` carries `784 + 784` non-zeros -- so the sparse program goes from E9's depth-1 `15,680 x 8,624` with 31,360 non-zeros to `25,408 x 13,488` with **552,256** non-zeros. The dense star kanverify's `_lift_relaxed` would have allocated for one depth-2 star is 2,741,624,832 B (2.55 GiB) -- computed, never allocated.

`hidden_inside_support` is recorded per query: it is the fraction of the **certified hidden interval** that lies inside layer 2's spline support, mean **1.0000** here. Where it is below 1 the certified hidden box reaches into the zero tails. That is *sound* -- the relaxation represents the true global function, zero tails included -- but it means part of the certificate is carried by the SiLU branch alone, and it is said rather than hidden.

`split_truncated = False` **by construction**: `approx` never splits, so there is no frontier to cap. It is not a cap that was tested and not hit.

`exact_edges` is **checked, not assumed** (sec.1.6 step 4): the affine short-circuit makes a relaxation identically exact only where an edge is affine with no base branch, and this arm has a SiLU base branch on every edge, so the Corollary 1 margin-0 boundary case cannot be reached. Measured over the 50 queries: `exact_edges / E = 0.000` (max 0 of 12,544 edges), and 0 queries took that branch.

The relaxation groups the 784 input coordinates by their clipped pixel interval -- pure memoisation, since after clipping to `[0,1]` a coordinate's interval depends only on its raw pixel value. Measured here: 61 groups and 81 batched `parallel_relax` calls per query.

## 6. The comparison this experiment exists for: IBP at depth 2

Both baselines are re-implemented in this script on top of `kanverify.relax.certified_range`, reusing `mnist.relax_layer_sparse`'s own `phi` and `lip` branches rather than inventing a second bound. **IBP**: per layer, per input coordinate, the certified per-edge range, summed coordinate-wise. **IBP-elide**: the final layer only, one `certified_range` per coordinate on the *difference* edge `phi_{label,p} - phi_{j,p}` (polynomial difference, base-weight difference, Lipschitz `lip[label] + lip[j]`), summed over `p`; the hidden interval it starts from is still plain IBP's. The layer-1 per-edge intervals are literally the same `certified_range` output the star consumes, so they are shared rather than recomputed, and the seconds below exclude that shared relaxation (reported separately as `secs relax 1`).

| method | ROBUST | certified fraction | mean bound | mean gap to attack | median gap to attack | median s / query |
|---:|---:|---:|---:|---:|---:|---:|
| approx-star (sparse, tighten) | 47 | 0.940 | 4.7904 | 0.1328 | 0.0870 | 4.539 |
| IBP | 38 | 0.760 | 2.2352 | 2.6880 | 2.4847 | 0.045 |
| IBP-elide (final layer) | 44 | 0.880 | 3.6685 | 1.2546 | 1.0782 | 0.020 |

**Win/loss, star vs IBP-elide, on the same 50 queries: `n_star_beats_elide = 50`, `n_elide_beats_star = 0`** -- the star wins.

E10 sec.3.1(a) measured that on a **depth-1** spline GAM the margin separates into 784 independent one-dimensional minimisations, so IBP-with-elision is near-exact and beat `approx`-star on 9/9 rows. The prediction was that this is a depth-1 phenomenon. At 784 inputs and depth 2 the prediction holds: **the star is tighter on 50 of 50 queries -- every one**. Once a hidden layer intervenes the margin no longer separates over input coordinates, so elision has to start from a plain-IBP hidden interval and pays for it again in the final layer, while the star carries the hidden coordinates as affine functionals of the input and lets one LP couple them.

The star also certifies **exactly** the set the attack fails to break: at both radii the certified fraction equals the empirical robust fraction (0.960 and 0.920 against 0.960 and 0.920), so on these queries there is **no** image that is robust but uncertifiable. Elision leaves 3 such images on the table and plain IBP leaves 9.

D-C3 gates the star against **`ibp_plain` only**: the tighten rows constrain each edge by exactly IBP's per-edge interval, so the star LP's minimum dominates the term-wise sum and a violation would be a bug in the lift or in the IBP, not a result. `ibp_elide` is **not** dominated by `approx`-star in general, and gating against it would be gating against a true statement.

## 7. MUST PASS

| gate | detail | result |
|---|---|---|
| D-S1 S1 sparse path == kanverify dense path (approx mode) | worst abs(dense - sparse) = 3.414e-15 over 12 configurations (tolerance 1e-9) | **PASS** |
| D-C1 layer 1 bit-identical to E9's cubic16 | KAN([784,16,10], seed=0, num_cells=5, degree=3, use_base=True, grid_min=0, grid_max=1) vs the assembled net: coef and w_base equal on BOTH layers; only layers[1].grid_min/grid_max differ; assembled sha 921b6995cb628ab3... | **PASS** |
| D-G1 clean test accuracy >= 0.90 | A 0.9220 (inside 0.152); B 0.9369 (inside 1.000); verified net = B (0.9369) | **PASS** |
| D-C2 every re-grid preserves held-out accuracy (|d| <= 0.005) | 5 re-grids; worst |delta| 0.0022; 0 reverted and recorded as reverted (regrid_rejected=True with both accuracies) | **PASS** |
| D-S2 certified margin <= attacked margin + 1e-6 | 50/50 queries; worst excess -1.232e-02 | **PASS** |
| D-S3 certified logit box contains the sampled one | 50/50 queries sound (tol 1e-7); mean width ratio 2.761; mean ABSOLUTE certified logit width 1.9579 -- readable because the net is alive (E9's ratio divided by a 1e-12 floor on a net whose logits were constant over the box) | **PASS** |
| D-S4 every FALSIFIED carries a confirmed witness | 3/3 witness-bearing FALSIFIED rows re-executed and confirmed; 0 margin-0 exact-boundary rows counted separately (Corollary 1) | **PASS** |
| D-S5 every ROBUST query survives the attack | 47/47 ROBUST rows; min attacked margin over them 0.4987 | **PASS** |
| D-S6 certified fraction <= empirical robust fraction | 2/2 eps cells; max excess +0.000 | **PASS** |
| D-S7 hidden box sound (lo <= hi; 2,000 sampled points inside, tol 1e-7) | 50/50 queries; worst slack 6.010e-01 (a negative slack beyond -1e-7 would be a proof of unsoundness) | **PASS** |
| D-C3 star margin >= IBP-plain - 1e-9 | 50/50 queries; worst deficit +9.824e-01; the tighten rows constrain each edge by exactly IBP's per-edge interval, so the star LP minimum dominates the term-wise sum | **PASS** |
| D-FIG figure integrity (DESIGN3 Delta E) | 103 annotated/plotted quantities re-read from their recorded rows, n_annotation_mismatch = 0; n_witness_rechecked = 0, n_witness_failed = 0 (no adversarial witness is drawn as an image in E12b's figures, so n_witness_rechecked = 0 by construction; every FALSIFIED witness was re-executed at measure time under D-S4) | **PASS** |

12/12 passed. Every gate ran and none was weakened.

## 8. Figures

- `results/figures/tutorial/f12_depth2_fix.{pdf,png}` -- (a) the diagnosis: log-y histograms of layer-1 outputs for E9's configuration and for the fixed net, with each net's layer-2 spline support as a shaded band with dashed edges (the fixed net's support is wider than the activations and runs off-axis, which is the point); (b) training: held-out accuracy per stage for the control, A and B (screen) and for the full runs, with re-grid points marked (`^` accepted, `v` reverted); (c) certified vs attacked margin per query with IBP and IBP-elide on the same axes and `y = x` drawn.
- `results/figures/tutorial/f13_depth2_cost.{pdf,png}` -- (a) seconds per query split by phase, depth 1 (read from `results/e9_mnist.json`) against depth 2; (b) non-zeros and predicate variables for the two programs, with the dense-equivalent byte count printed.

Figure integrity (Delta E): 103 annotated quantities re-read from their recorded rows, `n_annotation_mismatch = 0`, `n_witness_rechecked = 0`, `n_witness_failed = 0`. no adversarial witness is drawn as an image in E12b's figures, so n_witness_rechecked = 0 by construction; every FALSIFIED witness was re-executed at measure time under D-S4.

Sidecar `results/e12b_depth2_vectors.npz` (Delta B) carries the histogram arrays only; `vectors_sha256 = 2e3e4153d10b957d...`.

## 9. Budget and stage gates

Charged wall **42.3 min** against 50 min. Cached training is a pure speed-up and is **charged**, not forgiven: this process ran for 17.5 min and 24.8 min of recorded training wall was loaded from cache instead of being re-spent, so the headline above is the cold-run equivalent. Training in total costs 24.8 min of it.

**Measurement environment.** The per-LP and per-query seconds above are numbers this paper quotes, so the machine's state while they were taken is recorded rather than assumed: 116 samples at 30 s intervals, 7 Python process(es) resident at peak, 3.06 on average, and **87% of the run shared the machine with a sibling experiment** (24 logical cores). Timings from this run are therefore an upper bound on an idle machine and are not exactly comparable with E9's; the *ratios* between phases, and the LP counts and program sizes, are unaffected because they are counts, not clocks.

| stage | elapsed min | remaining min | note |
|---:|---:|---:|---:|
| stage 1 data + D-S1 | 0.0 | 50.0 |  |
| stage 2 D-C1 | 0.0 | 50.0 |  |
| stage 3 screen | 0.1 | 49.9 |  |
| stage 4 full A | 0.1 | 49.9 | test 0.9220 |
| stage 5 full B | 0.1 | 49.9 | test 0.9369 |
| stage 5c strategy C | 0.6 | 49.4 |  |
| stage 6 diagnosis | 0.9 | 49.1 |  |
| stage 6b gap probe | 1.7 | 48.3 |  |
| stage 7 verification | 17.4 | 32.6 | 50 queries |
| stage 8 IBP | 17.5 | 32.5 |  |

- `full training of B`: gate `remaining >= 26 min` -> ran (`remaining_secs = 2992`)
- `verification`: gate `remaining >= 12 min` -> ran (`remaining_secs = 2898`)
- `ibp baselines`: gate `remaining >= 4 min` -> ran (`remaining_secs = 1955`)

Caches: `data/mnist/kan_cubic16fix_A.npz`, `data/mnist/kan_cubic16fix_B.npz` (plus `.sha256` and `.meta.json`), and the three screen nets. Weight hashes: `A` da35aa98d7717a7f...; `B` a2dc233508c4f64f....
