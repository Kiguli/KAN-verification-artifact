# E11c -- deep refinement of the Lie-derivative discharge (cubic CS1 pendulum barrier)

`results/e11c_lie_deep.json` | follows `results/e11_lie.md` | theory: Section 5b (Lemma 10, Proposition 2) | paper: `prop:lie` | wall clock 161 s (grid 20 s, refinement 24 s, determinism pass 25 s) | 1 process, BLAS threads 1 | numpy 2.2.6 | written 2026-09-24 16:49

## Result in one paragraph

The Lie-derivative condition is **fully discharged** for the trained cubic CS1 barrier under the trained cubic controller: every leaf of the refined band cover is PROVED or OFF_BAND. Plain splitting of E11's enclosure (`nat`) closes all 34 band boxes at depth 3 with 378 certified nodes, worst certified `sup L` <= -8.70e-05; with the mean-value form intersected in (`int`) it closes at depth 2 with 206 nodes, worst certified `sup L` <= -8.70e-05. The largest `L_f B` found on the zero level set itself is -0.03975, and the level set lies strictly inside `X`. E11 (depth 2) had closed 27/34 band boxes, with worst certified `sup L` +0.00972. Every gate passes.

## What changed relative to E11, and what did not

Same networks, same 16x16 grid over `X = [-pi/4, pi/4]^2`, same band (boxes whose *certified* `B_net` range straddles 0), same per-node certification and gates -- E11's `certify_node` is imported and called verbatim. Two things change. (1) Failing band leaves are split 2x2 **breadth first up to depth 6** (E11: 2), within a budget of 12000 nodes / 20 min (stopped by: nothing -- the tree closed). (2) Every band node additionally gets a **mean-value-form** enclosure of `L`, and variant `int` certifies with its intersection with E11's natural enclosure. The refinement tree is driven by the natural (E11) verdict; the `int` tree is the sub-tree the intersection verdict would have built (it is a sub-tree because `L_hi_int <= L_hi_nat`). The pwl/exact arm is left out: it has genuine, exhibited zero-level violations (E11), so no amount of refinement can discharge it.

Scope is E11's: this certifies the derivative condition `L_f B = grad B . f(x, u_net(x)) <= 0` on a cover of the zero level set of the trained barrier under the trained controller, in continuous time. It is not a closed-loop invariance proof beyond what the three barrier conditions give together, and floating-point rounding is not modelled (as in every other experiment here); the margins below are many orders of magnitude above double-precision rounding.

## The two enclosures

**`nat` (E11, natural interval extension).** `[dB/du_p] = sum_q [phi'_q]([z_q]) [psi'_{q,p}]([u_p])`, then `[L] = [grad B] . [f]` by sign-aware interval products. Its excess width is first order in the box width: the product decouples `z_q` from `u`, and `[grad B]` from `[f]`.

**`mvf` (mean-value form).** With `c` the box centre and `h` its half-widths (normalised `u = x / (pi/4)`),

    L(X)  subset  L(c) + sum_r [dL/du_r](X) * [-h_r, h_r]

by the mean value theorem, since `L` is `C^1` on the (convex) box: the barrier is `C^2` and the controller `C^1` (degree-3 B-splines on simple knots plus `silu`). `L(c)` is a point evaluation of the analytic formula; the derivative enclosure is

    dL/du_r = (sd_B/XL) [ H_1r XL u_2 + d_r2 XL G_1 + H_2r F_2 + G_2 dF_2/du_r ]

with `G = grad_u B_net` and `F_2 = 9.8 sin x_1 + u_net` taken from the natural enclosure, `dF_2/du_1 = 9.8 XL cos(x_1) + sd_u Gc_1`, `dF_2/du_2 = sd_u Gc_2` (`Gc` = the controller's gradient, Lemma 10 on the controller, `[zc]` from its own layer-1 star), and the barrier Hessian

    H_pr = sum_q phi''_q(z_q) psi'_qp(u_p) psi'_qr(u_r) + d_pr sum_q phi'_q(z_q) psi''_qp(u_p).

The second-derivative edges are Lemma 10's recurrence applied twice on the same knots (for `k=3`: continuous piecewise-linear) plus `w silu''`; their per-region ranges use `kanverify.relax.certified_range` with Lipschitz constant `|slope| + |w| sup|silu'''|`, `sup|silu'''| <= 1` (proof in the script header; measured max 0.308182 at x = +1.0320, closed form vs FD of `silu''` 3.9e-10). The excess width of the mean-value form is second order in the box width, which is why it overtakes the natural enclosure as boxes shrink.

**`int`** certifies `L_hi = min(L_hi_nat, L_hi_mvf)`: the intersection of two sound enclosures is sound.

## Networks and provenance

`C.train_best(C.load_case(case), 'cubic', seeds=(0,1,2))`, exactly as E11. Each net is checked three ways: its training record (seed, train/test RMSE, all three seeds' test RMSEs, target scaling) must equal E11's recorded one bit for bit, and its weight SHA-256 (`mnist.weights_sha256`, as `benchmarks/export.py` computes it) must equal both the hash recorded in `benchmarks/index.json` and the hash of the released `benchmarks/nets/<name>.npz`. (E11's JSON records training scores, not hashes; the benchmark release, which retrains with the same `train_best` call, is where the hash lives.)

| case | arm | seed | params | test RMSE | raw test RMSE | weights sha256 | = E11 record | = index.json | = released .npz | train s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier | cubic | 1 | 135 | 0.00454 | 0.00102 | f22c9f89ed76d47e... | yes | yes | yes | 45 |
| cs1-ctrl | cubic | 0 | 135 | 0.00241 | 0.01545 | b14555d32bfa0628... | yes | yes | yes | 44 |


## Derivative edges (gate A, first and second order)

| net / layer | order | k | edges | points | max abs(analytic - FD) | relative | gate <= | knot jump | result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier/cubic/L1 | 1 | 3 | 10 | 3991 | 3.116e-09 | 1.893e-10 | 1e-06 |  | PASS |
| cs1-barrier/cubic/L2 | 1 | 3 | 5 | 3991 | 5.032e-10 | 1.716e-10 | 1e-06 |  | PASS |
| cs1-ctrl/cubic/L1 | 1 | 3 | 10 | 3991 | 1.523e-09 | 1.946e-10 | 1e-06 |  | PASS |
| cs1-ctrl/cubic/L2 | 1 | 3 | 5 | 3991 | 4.429e-10 | 2.208e-10 | 1e-06 |  | PASS |
| cs1-barrier/cubic/L1 | 2 | 3 | 10 | 3991 | 8.772e-10 | 1.190e-11 | 1e-06 | 1.2e-10 | PASS |
| cs1-barrier/cubic/L2 | 2 | 3 | 5 | 3991 | 1.443e-10 | 1.247e-11 | 1e-06 | 1.8e-11 | PASS |


Order 1 is E11's gate (Lemma 10 edges vs central FD of kanverify's forward pass), re-run on these nets. Order 2 checks the twice-differentiated edges against central FD of the order-1 edges, and that they do not jump across any knot (the `C^2` premise of the mean value theorem).

## Refinement: per depth

Nodes certified at each depth, and the verdict each variant gives them. `half-width` is the box half-width in raw units (the same for `x_1` in rad and `x_2` in rad/s, since `X` is a square). `worst L_hi` is the largest certified `sup L` among band nodes at that depth; `max sampled L` the largest sampled `L` among the same nodes.

**Variant `nat`** (E11's enclosure, deeper)

| depth | half-width | nodes | PROVED | OFF_BAND | SPLIT | FAILED | UNRESOLVED | worst L_hi | max sampled L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.04909 | 34 | 1 | 0 | 33 | 0 | 0 | +0.30745 | -0.00944 |
| 1 | 0.02454 | 132 | 31 | 70 | 31 | 0 | 0 | +0.08280 | -0.02344 |
| 2 | 0.01227 | 124 | 37 | 65 | 22 | 0 | 0 | +0.00972 | -0.03324 |
| 3 | 0.00614 | 88 | 43 | 45 | 0 | 0 | 0 | -0.01713 | -0.03758 |


**Variant `int`** (natural enclosure intersected with the mean-value form)

| depth | half-width | nodes | PROVED | OFF_BAND | SPLIT | FAILED | UNRESOLVED | worst L_hi | max sampled L |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.04909 | 34 | 1 | 0 | 33 | 0 | 0 | +0.30745 | -0.00944 |
| 1 | 0.02454 | 132 | 52 | 70 | 10 | 0 | 0 | +0.01963 | -0.02344 |
| 2 | 0.01227 | 40 | 20 | 20 | 0 | 0 | 0 | -0.02309 | -0.03324 |


## Refinement: summary

| variant | band boxes | nodes | terminal leaves | PROVED | OFF_BAND | FAILED | UNRESOLVED | band boxes discharged | fully discharged | deepest leaf | worst certified sup L (terminal leaves) | max sampled L (same leaves) | certification s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nat | 34 | 378 | 292 | 112 | 180 | 0 | 0 | 34 | YES | 3 | -8.7089e-05 | -0.03617 | 16.6 |
| int | 34 | 206 | 163 | 73 | 90 | 0 | 0 | 34 | YES | 2 | -8.7089e-05 | -0.03324 | 13.4 |


Band boxes by the depth their last leaf needed: `nat` d0: 1, d1: 14, d2: 12, d3: 7; `int` d0: 1, d1: 27, d2: 6.

E11 for comparison (same band, depth <= 2, variant `nat`): 27/34 band boxes, 22 FAILED leaves, worst certified sup L +0.00972.

A leaf stops as soon as its certified `sup L` is `<= 0`, so the worst certified value is set by the stopping rule, not by how tight the enclosure can get: the worst leaf (root 167, depth 1, certified `sup L` <= -8.70e-05, largest sampled `L` in it -0.03617) is proved with a small margin and so is never refined further. A larger certified margin would only need a stricter stopping threshold.

## Which enclosure proves what

Over every band node the refinement certified (all depths, then per depth): how many each enclosure proves on its own. `width ratio` is the median of `width(mvf) / width(nat)` for the `L` interval.

| depth | band nodes | nat proves | mvf proves | int proves | both | nat only | mvf only | neither | mvf sup tighter | width ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 198 | 112 | 152 | 155 | 109 | 3 | 43 | 43 | 165 | 0.338 |
| 0 | 34 | 1 | 0 | 1 | 0 | 1 | 0 | 33 | 5 | 0.923 |
| 1 | 62 | 31 | 50 | 52 | 29 | 2 | 21 | 10 | 58 | 0.479 |
| 2 | 59 | 37 | 59 | 59 | 37 | 0 | 22 | 0 | 59 | 0.255 |
| 3 | 43 | 43 | 43 | 43 | 43 | 0 | 0 | 0 | 43 | 0.183 |


**The 8 tightest terminal band leaves, variant `nat`** (largest certified `sup L` first)

| root | depth | raw box | status | certified B lo | certified B hi | certified sup L | nat sup L | mvf sup L | max sampled L | sup L_f B* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 167 | 1 | [+0.1963,+0.2454]x[-0.0491,+0.0000] | PROVED | -0.00589 | +0.02102 | -0.000087 | -0.000087 | +0.004758 | -0.03617 | -0.03855 |
| 88 | 1 | [-0.2454,-0.1963]x[+0.0000,+0.0491] | PROVED | -0.00471 | +0.02248 | -0.000659 | -0.000659 | +0.002284 | -0.03989 | -0.03855 |
| 166 | 1 | [+0.1963,+0.2454]x[-0.1963,-0.1473] | PROVED | -0.00666 | +0.01652 | -0.001679 | -0.001679 | -0.022225 | -0.05876 | -0.06024 |
| 88 | 1 | [-0.2454,-0.1963]x[+0.0491,+0.0982] | PROVED | -0.00580 | +0.01979 | -0.001748 | -0.001748 | -0.006368 | -0.04122 | -0.04096 |
| 168 | 2 | [+0.1963,+0.2209]x[+0.0245,+0.0491] | PROVED | -0.00237 | +0.01106 | -0.002574 | -0.002574 | -0.029142 | -0.03919 | -0.03916 |
| 87 | 2 | [-0.2209,-0.1963]x[-0.0491,-0.0245] | PROVED | -0.00085 | +0.01268 | -0.004327 | -0.004327 | -0.032039 | -0.04256 | -0.03916 |
| 100 | 2 | [-0.1473,-0.1227]x[-0.3191,-0.2945] | PROVED | -0.00470 | +0.00760 | -0.005801 | -0.005801 | -0.079711 | -0.09587 | -0.10180 |
| 154 | 2 | [+0.1473,+0.1718]x[+0.2209,+0.2454] | PROVED | -0.00573 | +0.00762 | -0.005949 | -0.005949 | -0.075286 | -0.09049 | -0.07048 |


**The 8 tightest terminal band leaves, variant `int`** (largest certified `sup L` first)

| root | depth | raw box | status | certified B lo | certified B hi | certified sup L | nat sup L | mvf sup L | max sampled L | sup L_f B* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 167 | 1 | [+0.1963,+0.2454]x[-0.0491,+0.0000] | PROVED | -0.00589 | +0.02102 | -0.000087 | -0.000087 | +0.004758 | -0.03617 | -0.03855 |
| 88 | 1 | [-0.2454,-0.1963]x[+0.0000,+0.0491] | PROVED | -0.00471 | +0.02248 | -0.000659 | -0.000659 | +0.002284 | -0.03989 | -0.03855 |
| 101 | 1 | [-0.1963,-0.1473]x[-0.2454,-0.1963] | PROVED | -0.00727 | +0.02055 | -0.003715 | +0.076889 | -0.003715 | -0.06861 | -0.06024 |
| 167 | 1 | [+0.1963,+0.2454]x[-0.0982,-0.0491] | PROVED | -0.00683 | +0.01857 | -0.004093 | +0.006461 | -0.004093 | -0.03724 | -0.04096 |
| 101 | 1 | [-0.1473,-0.0982]x[-0.2945,-0.2454] | PROVED | -0.01768 | +0.00467 | -0.005217 | +0.072462 | -0.005217 | -0.07321 | -0.06988 |
| 88 | 1 | [-0.2454,-0.1963]x[+0.0491,+0.0982] | PROVED | -0.00580 | +0.01979 | -0.006368 | -0.001748 | -0.006368 | -0.04122 | -0.04096 |
| 101 | 1 | [-0.1963,-0.1473]x[-0.2945,-0.2454] | PROVED | -0.00146 | +0.02686 | -0.011557 | +0.082799 | -0.011557 | -0.08645 | -0.08193 |
| 166 | 1 | [+0.1963,+0.2454]x[-0.1473,-0.0982] | PROVED | -0.00682 | +0.01712 | -0.012080 | +0.007161 | -0.012080 | -0.04434 | -0.04819 |


## The band covers the level set

Independent of the grid: 394 points **on** `{B_net = 0}` were found by bisection (60 steps) on every sign change of `B_net` along 200 horizontal and 200 vertical scan lines of 2001 points (largest `|B_net|` at a found point 1.4e-16). For each tree, every such point must lie in a band grid box and in a band terminal leaf (cover), every terminal leaf containing it -- OFF_BAND ones included -- must have a certified `B_net` range containing `B_net(point)` (soundness), and its analytic `L` must not exceed the certified `sup L` of any PROVED leaf containing it.

| tree | points | in a band grid box | in a band leaf | B range sound | in a PROVED leaf | all in PROVED leaves | L <= certified sup | max L on {B=0} | min L on {B=0} | gates |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nat | 394 | 394 | 394 | 394 | 394 | yes | 394 | -0.03975 | -0.31659 | PASS |
| int | 394 | 394 | 394 | 394 | 394 | yes | 394 | -0.03975 | -0.31659 | PASS |


The largest `L_f B` found anywhere on the zero level set is -0.03975, at x = (+0.20469, -0.00391): the attainable value the certified worst case has to be compared with.

The level set stays strictly inside `X`: all 60 grid boxes on the border of `X` have a certified `B_net` range entirely above 0 (smallest certified lower bound +0.02002; 0 of them in the band), so `{B_net <= 0}` meets no point of the border and the certified cover is a cover of the whole zero level set, not of its intersection with `X` only.

## Soundness, reproduction and determinism checks (MUST PASS)

| check | result |
|---:|---:|
| silu_d2_bound_verified | PASS |
| silu_d3_bound_verified | PASS |
| net_cs1-barrier_matches_e11_record | PASS |
| net_cs1-barrier_sha256_matches_benchmark | PASS |
| net_cs1-ctrl_matches_e11_record | PASS |
| net_cs1-ctrl_sha256_matches_benchmark | PASS |
| deriv_fd_cs1-barrier_cubic_L1 | PASS |
| deriv_fd_cs1-barrier_cubic_L2 | PASS |
| deriv_fd_cs1-ctrl_cubic_L1 | PASS |
| deriv_fd_cs1-ctrl_cubic_L2 | PASS |
| deriv2_fd_cs1-barrier_cubic_L1 | PASS |
| deriv2_fd_cs1-barrier_cubic_L2 | PASS |
| B_certified_contains_sampled_grid | PASS |
| grad_interval_contains_samples | PASS |
| lie_interval_contains_samples | PASS |
| ctrl_interval_contains_samples | PASS |
| band_B_contains_samples | PASS |
| min_20_points_per_band_node | PASS |
| no_split_truncated | PASS |
| mvf_hessian_contains_fd | PASS |
| mvf_ctrl_grad_contains_fd | PASS |
| mvf_dL_contains_fd | PASS |
| mvf_analytic_L_matches_fd_L | PASS |
| mvf_interval_contains_samples | PASS |
| int_interval_contains_samples | PASS |
| mvf_center_value_in_nat | PASS |
| levelset_covered_by_band_nat | PASS |
| levelset_B_sound_nat | PASS |
| levelset_L_below_certified_nat | PASS |
| levelset_covered_by_band_int | PASS |
| levelset_B_sound_int | PASS |
| levelset_L_below_certified_int | PASS |
| e11_depth_le2_reproduced | PASS |
| determinism_npz_recertify_bitwise | PASS |


Per-node gates (every certified band node, 200 interior points each, seeded `default_rng([72, key])` with a traversal-independent `key` from (root, depth, i, j); relative tolerance 1e-06): E11's four -- certified `grad B_net` box contains the central-FD gradient, `[L_lo, L_hi]` contains the sampled `L`, the certified `u_net` range contains the sampled controller output, the certified `B_net` range contains the sampled barrier value -- plus, for the mean-value form: the certified Hessian box contains the FD Hessian (FD of the analytic gradient, step `min(1e-6, 5e-4 * width)` so the stencil stays in the box), the certified controller-gradient box contains its FD gradient, the certified `[dL/du_r]` contains the FD derivative of the analytic `L`, the analytic `L` equals E11's FD-sampled `L`, the centre value `L(c)` lies in the natural enclosure, and both the `mvf` and the `int` intervals contain every sampled `L`. Gate C on every grid box: `C.certified_vs_attainable` with 2000 samples plus corners (seed 71).

**E11 reproduction.** The depth <= 2 part of this run's `nat` tree has 290 nodes against E11's 290 cubic leaves; same boxes: True; same verdicts (E11's depth-2 FAILED = SPLIT here): True; largest difference in any certified `B` or `L` bound 0.0e+00 (leaves), 0.0e+00 (grid), band flags identical: True.

**Determinism.** 378 of 378 certified nodes were re-certified from scratch in a second pass that loads the networks from the released `.npz` files and rebuilds every derivative object; 378 reproduce every certified and sampled number bit for bit (`B` and `z` ranges, gradient, Hessian, controller-gradient and `dL/du` boxes, all three `L` intervals, sampled extremes). Digest of the certified numbers: `f581510c0f4559d1600b67ba...`.

## Reading

1. **Splitting alone.** Variant `nat` is E11's enclosure, unchanged, run deeper. It certifies 378 nodes over depths 0..3 and ends with 112 PROVED, 180 OFF_BAND, 0 FAILED and 0 UNRESOLVED terminal leaves: 34/34 band boxes discharged (E11 at depth 2: 27/34). By depth, the worst certified `sup L` is +0.3075 -> +0.0828 -> +0.0097 -> -0.0171 and its distance to the largest sampled `L` at the same depth is 0.3169 -> 0.1062 -> 0.0430 -> 0.0205, shrinking by a factor 2.1-3.0 per halving of the box width, at least as fast as a first-order enclosure's excess must.
2. **The mean-value form.** Over all 198 band nodes, `nat` proves 112, `mvf` alone 152, their intersection 155 (43 nodes only `mvf` proves, 3 only `nat` proves). The `mvf` bound on `sup L` is the tighter one on 165/198 nodes. The `int` tree needs 206 nodes (deepest leaf at depth 2) against `nat`'s 378 (depth 3).
3. **Why the crossover.** The median width ratio `width(mvf)/width(nat)` by depth is d0: 0.92, d1: 0.48, d2: 0.25, d3: 0.18. The natural enclosure's excess is first order in the box width (interval products decouple `z_q` from `x`, and `grad B` from `f`); the mean-value form's is second order, so it wins more clearly the smaller the boxes get, while on the largest boxes its loose Hessian enclosure keeps it close to the natural one. The intersection is sound whichever of the two is tighter.
4. **Certified vs attainable.** The worst certified `sup L` over terminal band leaves is -8.7089e-05 (`nat`) and -8.7089e-05 (`int`); the largest `L_f B` at any of the 394 zero-level points the script found is -0.03975, and the largest sampled `L` in any terminal band leaf is -0.03617. The certified worst case sits 0.0397 above the attainable value on the level set. Most of that gap comes from stopping each leaf at the first certified `sup L <= 0` (see the note under the summary table): where the rule did refine, to depth 3, the worst certified `sup L` is -0.0171 against a largest sampled `L` of -0.0376 on the same nodes.
5. **What the paper can say.** *"Refining the band cover of the cubic pendulum barrier to depth 3 (378 certified boxes; 206 boxes, depth 2, when a mean-value-form enclosure is intersected in) proves `sup L_f B <= -8.70e-05 < 0` on every box that can meet the zero level set of the trained barrier, under the trained controller; together with the initial-set and unsafe-set conditions certified in CS1, the trained cubic barrier and controller are certified on all three barrier conditions."*
