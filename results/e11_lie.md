# E11 -- Lie-derivative discharge of Proposition 2 (CS1 pendulum barrier)

`results/e11_lie.json` | theory: Section 5b (Lemma 10, Proposition 2) | paper: `prop:lie` | wall clock 363 s | numpy 2.2.6 | written 2026-08-07 21:04

## Scope -- what is and is not claimed

This is the third barrier condition, the one E5-CS1 explicitly did
**not** discharge: `L_f B = grad(B) . f(x, u_net(x)) <= 0` on the zero level set
`{B_net = 0}`. Proposition 2 makes it checkable against the *trained spline
network* rather than a symbolic surrogate: the derivative of a degree-`k` spline
edge is a degree-`(k-1)` spline on the same knots (Lemma 10), so every factor of
`dB/dx_p = sum_q phi'_q(z_q) psi'_{q,p}(x_p)` lands inside the same
certified-range machinery, `[z_q]` is a by-product of star propagation, and the
boxes whose *certified* `B_net` range straddles 0 cover the level set. What is
still **not** claimed: this is not a closed-loop invariance proof. It certifies
the derivative condition on a cover of the zero level set of the trained barrier,
under the trained controller, in continuous time -- one of the three barrier
conditions, next to P1/P2 of E5-CS1. Discretisation, the region between the level
set and the unsafe set, and any completeness statement are outside it.

One more piece of small print, stated rather than hidden: the `pwl` arm's barrier
is piecewise **linear**, so it is not differentiable on the (measure-zero) set of
knot preimages. The enclosure used here is the interval hull of the derivative
values on every knot cell the box meets, which contains the Clarke generalised
gradient at those points, so `sup L <= 0` certified this way is the correct
non-smooth reading of the condition; for the `cubic` arm the barrier is `C^2` and
no such caveat is needed.

## Honesty

The barrier was fit to `B*` by **regression**, not trained for the
Lie condition, and nothing here was tuned to make the property pass. Every box
that fails is reported as a failing box, and each failure is classified by what
can actually be exhibited on it, in three tiers:

- **violation on `{B=0}`** -- the script bisects between two sampled points of
  opposite `B` sign inside the (convex) box and returns a concrete state on the
  zero level set with `L_f B > 0`. The trained barrier does not satisfy the
  derivative condition, full stop.
- **`L > 0` in the box only** -- a sampled point of the box has `L > 0` but no
  zero-level witness was found there; that is evidence of a tight or violated
  condition nearby, *not* a violation, because the condition only constrains
  `{B = 0}`.
- **relaxation slack** -- certified `sup L > 0` while every sampled `L` in the
  box is negative: the enclosure, not the network, is what fails.

## Step 1 -- derivative edges (Lemma 10) and the silu' constants

Each edge's spline part is differentiated by the standard B-spline recurrence `k (c_i - c_{i-1}) / (t_{i+k} - t_i)` on the **same** knot vector, giving a degree-`(k-1)` spline; the base branch contributes `w silu'`. The coefficients are validated against central finite differences of kanverify's own forward evaluation (step 1e-05, 3991 points per edge, all at least 0.001 away from a knot so that the degree-1 arm's derivative jumps are never straddled), and cross-checked against `kanverify.spline.bspline_basis_derivative`.

| net / layer | k | k-1 | base | edges | max abs(analytic - FD) | scale | relative | gate <= | vs bspline_basis_derivative | result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier/cubic/L1 | 3 | 2 | True | 10 | 3.116e-09 | 16.4599 | 1.893e-10 | 1e-06 | 1.465e-14 | PASS |
| cs1-barrier/cubic/L2 | 3 | 2 | True | 5 | 5.032e-10 | 2.9323 | 1.716e-10 | 1e-06 | 2.220e-15 | PASS |
| cs1-barrier/pwl/L1 | 1 | 0 | False | 10 | 7.368e-11 | 13.8432 | 5.323e-12 | 1e-06 | 1.776e-15 | PASS |
| cs1-barrier/pwl/L2 | 1 | 0 | False | 5 | 7.785e-11 | 10.2789 | 7.574e-12 | 1e-06 | 8.882e-16 | PASS |
| cs1-ctrl/cubic/L1 | 3 | 2 | True | 10 | 1.523e-09 | 7.8262 | 1.946e-10 | 1e-06 | 7.216e-15 | PASS |
| cs1-ctrl/cubic/L2 | 3 | 2 | True | 5 | 4.429e-10 | 2.0056 | 2.208e-10 | 1e-06 | 2.220e-15 | PASS |
| cs1-ctrl/pwl/L1 | 1 | 0 | False | 10 | 6.879e-11 | 13.0566 | 5.268e-12 | 1e-06 | 1.776e-15 | PASS |
| cs1-ctrl/pwl/L2 | 1 | 0 | False | 5 | 5.200e-11 | 7.4352 | 6.994e-12 | 1e-06 | 1.332e-15 | PASS |


**The brief's suggested constant `|silu''| <= 0.26` is not sound and was rejected.** Measured `max |silu''| = 0.500000`, attained at `x = 0` where `silu''(0) = 0.500000`. The closed form `silu''(x) = (2 - x tanh(x/2)) / (4 cosh^2(x/2))` is even, its numerator is at most 2 and its denominator at least 4, so `sup |silu''| = 0.5` exactly; the certified constant used throughout is `0.5` and the script verifies it numerically on a 2e6-point grid over `[-40, 40]` (max discrepancy against a finite-difference of `silu'` 4.00e-10) before any enclosure uses it. The theory's global envelope `silu' in [-0.1, 1.1]` is verified on the same grid (`silu'` ranges over [-0.09984, 1.09984]); the enclosures below do not use it, because per-range Lipschitz certification (Lemma 8 with the constant above) is strictly sharper -- the "sharpenable per range" clause of Lemma 10.

## Step 2 -- the networks (identical to E5-CS1)

`C.train_best(C.load_case(case), arm, seeds=(0,1,2))`: same seeds, same data, so the barrier and controller certified here are bit-identical to the ones in `results/e5_cs1_pendulum.md`.

| case | arm | seed | params | test | raw test RMSE | gate <= | result | train s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier | cubic | 1 | 135 | 0.00454 | 0.00102 | 0.003 | PASS | 44 |
| cs1-barrier | pwl | 0 | 255 | 0.00624 | 0.00140 | 0.003 | PASS | 39 |
| cs1-ctrl | cubic | 0 | 135 | 0.00241 | 0.01545 | 0.050 | PASS | 41 |
| cs1-ctrl | pwl | 0 | 255 | 0.00157 | 0.01008 | 0.050 | PASS | 40 |


## Step 3 -- the band cover and the certified `sup L`

`X = [-pi/4, pi/4]^2` is cut into a 16x16 grid (256 boxes). A box is in the **band** iff its *certified* `B_net` range straddles 0; by Proposition 2.4 the band is a cover of `{B_net = 0}` intersected with `X`, so certifying `sup L <= 0` on every band box discharges the condition. A band box whose certified `sup L` is positive is split 2x2 and retried, to depth 2; a sub-box whose certified `B_net` range no longer straddles 0 is discharged as `OFF_BAND` (it cannot meet the level set at all).

| config | mode | grid boxes | band boxes | proved at depth 0 | split | nodes (all depths) | leaves PROVED | leaves OFF_BAND | leaves FAILED | band boxes discharged | fraction | worst certified sup L | max sampled L | sup L_f B* on the band |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl | exact | 256 | 32 | 1 | 31 | 320 | 63 | 146 | 39 | 14 | 0.438 | +3.06542 | +2.33141 | -0.00964 |
| cubic | hybrid | 256 | 34 | 1 | 33 | 290 | 69 | 135 | 22 | 27 | 0.794 | +0.00972 | -0.01005 | -0.00964 |


`sup L_f B*` is the design barrier's own Lie derivative on the same boxes: `u*` feedback-linearises the pendulum to `A = [[0,1],[-4,-4]]` and `A'P + PA = -I`, so `L_f B*(x) = -|x|^2` exactly -- the number a *perfect* fit would have to beat.

### Refinement

| config | depth-0 nodes | depth-1 nodes | depth-2 nodes | terminal leaves | leaf pass fraction | worst sup L, depth 0 | worst sup L, leaves | failed with sampled L > 0 | failed with a zero-level witness L > 0 | largest L on an exhibited zero-level point | grid s | band s | mean B width ratio | mean stars/box |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl | 32 | 124 | 164 | 248 | 0.843 | +12.06231 | +3.06542 | 17 | 8 | +0.31168 | 93.9 | 68.6 | 1.001 | 45.0 |
| cubic | 34 | 132 | 124 | 226 | 0.903 | +0.30745 | +0.00972 | 0 | 0 |  | 18.8 | 13.6 | 1.050 | 4.0 |


### The boxes that fail, with an attainability verdict on each

The 16 worst of 61 failing leaves (largest certified `sup L` first):

| config | root box | depth | raw box | certified B lo | certified B hi | certified L lo | certified sup L | max sampled L | L at a zero-level witness | sup L_f B* | verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl/exact | 153 | 2 | [+0.147,+0.172]x[+0.147,+0.172] | -0.01455 | +0.00072 | -3.15324 | +3.06542 | +0.03088 | +0.00213 | -0.04337 | violation on {B=0} |
| pwl/exact | 153 | 2 | [+0.172,+0.196]x[+0.147,+0.172] | -0.00137 | +0.01333 | -3.15816 | +3.01410 | +0.00292 | -0.00711 | -0.05120 | L>0 in box only |
| pwl/exact | 155 | 2 | [+0.147,+0.172]x[+0.295,+0.319] | -0.00218 | +0.01984 | -2.77802 | +2.98162 | +0.31166 | +0.31168 | -0.10843 | violation on {B=0} |
| pwl/exact | 155 | 2 | [+0.123,+0.147]x[+0.295,+0.319] | -0.00687 | +0.00558 | -2.42579 | +2.52600 | +0.31156 | -0.60546 | -0.10180 | L>0 in box only |
| pwl/exact | 140 | 2 | [+0.049,+0.074]x[+0.466,+0.491] | -0.00235 | +0.00926 | -2.73806 | +1.71840 | +0.06435 | +0.06253 | -0.21987 | violation on {B=0} |
| pwl/exact | 100 | 2 | [-0.147,-0.123]x[-0.319,-0.295] | -0.00593 | +0.00642 | -2.17856 | +1.71614 | -0.10706 |  | -0.10180 | relaxation slack |
| pwl/exact | 140 | 2 | [+0.025,+0.049]x[+0.466,+0.491] | -0.00564 | +0.00033 | -2.52693 | +1.63968 | +0.06565 |  | -0.21807 | L>0 in box only |
| pwl/exact | 102 | 2 | [-0.196,-0.172]x[-0.172,-0.147] | -0.00310 | +0.01097 | -1.63196 | +1.50114 | -0.02204 |  | -0.05120 | relaxation slack |
| pwl/exact | 108 | 2 | [-0.172,-0.147]x[+0.466,+0.491] | -0.00554 | +0.00373 | -1.67058 | +1.06655 | -0.12955 |  | -0.23915 | relaxation slack |
| pwl/exact | 89 | 2 | [-0.221,-0.196]x[+0.147,+0.172] | -0.00478 | +0.00624 | -1.03919 | +0.85641 | -0.06046 |  | -0.06024 | relaxation slack |
| pwl/exact | 154 | 2 | [+0.147,+0.172]x[+0.270,+0.295] | -0.00348 | +0.01333 | -0.63635 | +0.73654 | +0.30953 | +0.30841 | -0.09458 | violation on {B=0} |
| pwl/exact | 147 | 2 | [+0.147,+0.172]x[-0.491,-0.466] | -0.00747 | +0.00453 | -1.35097 | +0.63007 | -0.26171 |  | -0.23915 | relaxation slack |
| pwl/exact | 91 | 2 | [-0.221,-0.196]x[+0.295,+0.319] | -0.00173 | +0.00885 | -0.88628 | +0.61519 | -0.12029 |  | -0.12530 | relaxation slack |
| pwl/exact | 164 | 2 | [+0.196,+0.221]x[-0.319,-0.295] | -0.00189 | +0.00928 | -0.84403 | +0.54821 | -0.13063 |  | -0.12530 | relaxation slack |
| pwl/exact | 166 | 2 | [+0.196,+0.221]x[-0.172,-0.147] | -0.00565 | +0.00501 | -0.59017 | +0.45906 | -0.05123 |  | -0.06024 | relaxation slack |
| pwl/exact | 154 | 2 | [+0.147,+0.172]x[+0.245,+0.270] | -0.00550 | +0.01089 | -0.59185 | +0.44425 | +0.09342 | +0.09186 | -0.08193 | violation on {B=0} |


Three columns, three different claims, and the difference matters. `max sampled L` is the largest `L` at a sampled point **anywhere in the box** (17 of 61 failing leaves have it positive) -- that alone is *not* a violation of the barrier condition, which only constrains `{B_net = 0}`. `L at a zero-level witness` is `L` at a point the script **exhibits on the level set itself**, found by bisecting between two sampled points of opposite `B` sign inside the same (convex) box; where that number is positive (8 of 61 leaves) the trained barrier really does violate `L_f B <= 0` at a concrete, re-executable state. The rest is relaxation slack.

## Soundness checks (MUST PASS)

| check | result |
|---:|---:|
| silu_d2_bound_verified | PASS |
| deriv_fd_cs1-barrier_cubic_L1 | PASS |
| deriv_fd_cs1-barrier_cubic_L2 | PASS |
| deriv_fd_cs1-barrier_pwl_L1 | PASS |
| deriv_fd_cs1-barrier_pwl_L2 | PASS |
| deriv_fd_cs1-ctrl_cubic_L1 | PASS |
| deriv_fd_cs1-ctrl_cubic_L2 | PASS |
| deriv_fd_cs1-ctrl_pwl_L1 | PASS |
| deriv_fd_cs1-ctrl_pwl_L2 | PASS |
| rmse_gate_cs1-barrier_cubic | PASS |
| rmse_gate_cs1-barrier_pwl | PASS |
| rmse_gate_cs1-ctrl_cubic | PASS |
| rmse_gate_cs1-ctrl_pwl | PASS |
| B_certified_contains_sampled | PASS |
| grad_interval_contains_samples | PASS |
| lie_interval_contains_samples | PASS |
| ctrl_interval_contains_samples | PASS |
| band_B_contains_samples | PASS |
| min_20_points_per_band_box | PASS |
| no_split_truncated | PASS |


Gate B is run on **every** band node: 200 interior points per box (seeded `default_rng([72, node])`), each of which must satisfy (i) the certified `grad B_net` box contains the central finite-difference gradient of the network, (ii) the certified `[L_lo, L_hi]` contains the sampled `L`, (iii) the certified `u_net` range contains the sampled controller output, (iv) the certified `B_net` range contains the sampled barrier value. Gate C is run on every grid box: `C.certified_vs_attainable` with 2000 samples plus corners (seed 71).

## Reading the tables

1. **The derivative network is the network's derivative.** Over all 8 (net, layer) pairs the largest relative gap between the Lemma-10 derivative edges and central finite differences of kanverify's forward evaluation is 2.21e-10, against a gate of 1e-06; the largest gap against kanverify's own `bspline_basis_derivative` is 1.47e-14. The recurrence is therefore doing what Lemma 10 says it does, on the trained weights, for both `k=1` (piecewise-constant derivative) and `k=3` (degree-2 derivative plus `w silu'`).
2. **pwl/exact: 32 of 256 boxes carry the level set; 14 of them (43.8%) are discharged.** 1 band box proves `sup L <= 0` at depth 0; 31 need refinement, which produces 124 depth-1 and 164 depth-2 nodes and terminates in 248 leaves (63 PROVED, 146 OFF_BAND -- sub-boxes whose tightened `B_net` range no longer reaches 0 -- and 39 FAILED). The worst certified `sup L` over the terminal leaves -- the certificate the method actually returns -- is +3.06542 (root box 153), down from +12.06231 before refinement, against a maximum *sampled* `L` of +2.33141 and the design barrier's own -0.00964 on the same cover.
3. **cubic/hybrid: 34 of 256 boxes carry the level set; 27 of them (79.4%) are discharged.** 1 band box proves `sup L <= 0` at depth 0; 33 need refinement, which produces 132 depth-1 and 124 depth-2 nodes and terminates in 226 leaves (69 PROVED, 135 OFF_BAND -- sub-boxes whose tightened `B_net` range no longer reaches 0 -- and 22 FAILED). The worst certified `sup L` over the terminal leaves -- the certificate the method actually returns -- is +0.00972 (root box 102), down from +0.30745 before refinement, against a maximum *sampled* `L` of -0.01005 and the design barrier's own -0.00964 on the same cover.
4. **The failures are reported, not tuned away, and the two arms fail for different reasons.** 61 leaves fail across both arms (pwl: 8 exhibited violations and 17 boxes with a positive sampled `L` among 39 failures, cubic: 0 exhibited violations and 0 boxes with a positive sampled `L` among 22 failures). The strong statement is the exhibited one: on 8 leaves the script produces a concrete state **on** `{B_net = 0}` at which `L_f B > 0`, so the trained barrier does not satisfy the derivative condition -- unsurprising, since the fit is a least-squares regression onto `B*` and nothing in the training loss ever saw the Lie condition. The remaining failures are relaxation slack and would fall to a tighter enclosure (deeper refinement, or a gradient enclosure that does not decouple `[z_q]` from `x`). The clearest witness is on pwl: at `x = (+0.15074, +0.29793)`, where `B_net = 0` to bisection accuracy, `L_f B = +0.31168` against the design barrier's `-0.10843` on that box. On cubic **no** violation is exhibited at all: the largest sampled `L` anywhere on its band is -0.01005 < 0, so all 22 failures are enclosure slack, not property violations.
5. **Where the conservatism lives.** The certified `B_net` enclosure is nearly tight (mean certified/sampled width ratio 1.001 (pwl), 1.050 (cubic)), so the band cover itself is barely inflated. The `L` enclosure is much looser, and structurally so: the interval product `sum_q [phi'_q][psi'_{q,p}]` decouples `z_q` from `x`, so cancellation between the 5 hidden terms is thrown away. Sub-splitting is what buys it back, which is exactly what the refinement column measures: the worst certified `sup L` falls from +12.06231 to +3.06542 (pwl), +0.30745 to +0.00972 (cubic) under two rounds of splitting.
6. **Exactness in the value does not buy tightness in the derivative -- and here it actively hurts.** On the *value* the exact arm is the tight one (mean `B` width ratio 1.001 against 1.050); on the *derivative* it is far the looser (worst certified `sup L` +3.06542 against +0.00972, 14/32 band boxes discharged against 27/34). The mechanism is structural: a degree-1 barrier's gradient is piecewise **constant**, so it jumps at every knot, and a box that meets two cells inherits the whole jump as enclosure width -- while a degree-3 barrier's gradient is `C^1` and varies smoothly across the box. The same architecture choice that makes reachability exact makes the derivative condition harder, and it is also the arm whose barrier genuinely violates the condition (8 exhibited zero-level violations against 0). That is a real trade-off and it belongs in the paper next to the exactness result, not instead of it.
7. **What a reader may conclude.** Proposition 2's pipeline runs end-to-end on trained spline networks and every step is checked against something attainable: the derivative edges against finite differences, the gradient box against sampled gradients, the `L` enclosure against sampled `L`, the `B` enclosure against sampled `B`. The verdicts it produces are therefore trustworthy in both directions -- including where they say the trained barrier does not satisfy the condition.

![F9](f9_lie.png) -- figure `results/figures/f9_lie.pdf` / `.png`: one row per arm; (a) the band cover over `X` in raw units, boxes tinted by verdict, with the network's `B_net = 0` contour (solid), the design `B* = 0` ellipse (dashed) and, as crosses, every state the script exhibits **on** `B_net = 0` at which `L_f B > 0`; (b) certified `sup L` per band box, sorted, with the maximum sampled `L` on the same box overlaid -- the gap between the two is relaxation slack, the part above zero is what fails; (c) the worst box in detail: its refinement leaves with certified `[L_lo, L_hi]` and the sampled range inside.
