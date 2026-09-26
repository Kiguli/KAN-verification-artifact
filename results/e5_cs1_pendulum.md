# E5-CS1 -- pendulum barrier & controller KANs (KAN4CBC, IJCAI 2025)

`results/e5_cs1_pendulum.json` | design: DESIGN.md Section 6 | claims: theory 8.1, 8.7 | wall clock 393 s | numpy 2.2.6 | written 2026-08-07 12:50

## Scope -- what is and is not claimed

The system is KAN4CBC's Ex1: the inverted pendulum `x1' = x2`,
`x2' = 9.8 sin(x1) + u` on `X = [-pi/4, pi/4]^2`, with `[2,5,1]` KANs used as
controller and barrier template (their grid `G=5`, `k=3`). We do **not** have
their weights, so we train our own controller and barrier surrogates on the same
system and verify **input-output properties of the trained KANs over
operating-region boxes** -- this is reachability of the KAN, *not* closed-loop
continuous-time invariance. The three barrier conditions include a
Lie-derivative condition `grad(B).f(x, u) <= 0` on `{B = 0}`, which needs the
*derivative* network and a non-box set; both are outside this paper's rules and
we say so rather than implying a closed-loop guarantee. What we do verify is
precisely the part KAN4CBC's pipeline never checks: properties of the **actual
spline network** rather than of the pruned symbolic surrogate it hands to
dReal.

Concretely: every row below is a certified enclosure of a **trained spline network** over an axis-aligned box, obtained by star-set reachability, and every certified bound is printed next to a sampled range that is attainable by construction.

## System, design targets and margins

All of these are re-derived in the script and asserted, not hard-coded.

| quantity | value | requirement |
|---:|---:|---:|
| P from A'P + PA = -I (scipy.linalg.solve_continuous_lyapunov) |  | [[1.1250000000000002, 0.12500000000000006], [0.12500000000000008, 0.15625]] |
| max abs(P - common.CS1_P) | 2.22045e-16 | required <= 1e-12 |
| max abs(A'P + PA + I) (residual) | 4.44089e-16 | required <= 1e-12 |
| max B* over the box [-0.15,0.15]^2 containing X_I | -0.0105469 | < 0 required |
| max B* over the P1 box (u in [-0.191,0.191]^2) | -0.0105418 | < 0 required |
| min B* over X_U = X \ (-0.7,0.7)^2 | 0.0247569 | > 0 required |
| min B* over the 64-box P2 cover of X_U | 0.024715 | > 0 required (the cover is a superset of X_U) |
| max abs(u*) over X (corners of X; u* is monotone in both x) | 13.2128 | must lie in (13.0, 14.0) |


Note on the design brief: it quotes `max |u*| over X = 13.16`. The exact value at the corner `(pi/4, pi/4)` is `9.8 sin(pi/4) + 8(pi/4) = 13.2128`, which is what the script computes and what the tables use. The difference is immaterial to the experiment's design -- both numbers sit strictly between the two actuator limits tested (13.0 and 14.0) -- but it does sharpen P3: because the true maximum exceeds 13.0, the tighter property is not merely unprovable, it is **false**, and the sampled ranges below exhibit witnesses.

## Networks

`C.train_best(C.load_case(case), arm, seeds=(0,1,2))`: three seeds, best held-out RMSE, ties to the lowest seed. `test` is held out in standardised units; `raw` multiplies by the target scale `sd`.

| case / arm | seed | params | train | test | raw test RMSE | gate <= | gate result | test per seed 0,1,2 | train s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-barrier/cubic | 1 | 135 | 0.00453 | 0.00454 | 0.00102 | 0.003 | PASS | 0.0070, 0.0045, 0.0059 | 56 |
| cs1-barrier/pwl | 0 | 255 | 0.00569 | 0.00624 | 0.00140 | 0.003 | PASS | 0.0062, 0.0323, 0.0747 | 45 |
| cs1-ctrl/cubic | 0 | 135 | 0.00241 | 0.00241 | 0.01545 | 0.050 | PASS | 0.0024, 0.0032, 0.0029 | 57 |
| cs1-ctrl/pwl | 0 | 255 | 0.00134 | 0.00157 | 0.01008 | 0.050 | PASS | 0.0016, 0.0032, 0.0053 | 45 |


Target scales: barrier `sd = 0.224999`, controller `sd = 6.398700`; certified network bounds are reported as `y = mu + sd * y_net` throughout.

## P1 -- initial-set containment: certified max B_net < 0

One box, `u in [-0.191, 0.191]^2` (raw `[-0.150011, +0.150011]^2`), the box **circumscribing** `X_I = {||x||_2 <= 0.15}`: `0.15/(pi/4) = 0.190986 <= 0.191`, so the box is a superset of `X_I` and proving `B_net < 0` on it proves it on `X_I`. (The inscribed box would prove nothing about the rest of `X_I`; a superset is the sound direction.)

| config | certified lo | certified hi | sampled lo | sampled hi | B* hi (target) | margin -cert_hi | verdict | width ratio | stars | s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/hybrid | -0.058327 | -0.006426 | -0.045096 | -0.010131 | -0.010542 | 0.006426 | PROVED | 1.484 | 4 | 0.11 |
| cubic/approx | -0.059150 | -0.005379 | -0.045096 | -0.010131 | -0.010542 | 0.005379 | PROVED | 1.538 | 1 | 0.03 |
| pwl/exact | -0.047629 | -0.010740 | -0.047509 | -0.010740 | -0.010542 | 0.010740 | PROVED | 1.003 | 194 | 2.58 |


## P2 -- unsafe-set exclusion: certified min B_net > 0

`X_U = X \ (-0.7,0.7)^2` is covered by four slabs, `u1 in +-[0.891, 1.0]` (with `u2 in [-1,1]`) and `u2 in +-[0.891, 1.0]` (with `u1 in [-1,1]`); `0.7/(pi/4) = 0.891268 >= 0.891`, so the four slabs are an axis-aligned **cover** of `X_U` (their union is a superset). Each slab is cut into 16 equal sub-boxes along its long axis, giving 64 boxes; the property is checked on each. Region decomposition into axis-aligned boxes is standard and sound: proving the property on every element of a cover proves it on the union.

| config | proved | of | binding box | min certified lo | its sampled lo | min sampled lo over boxes | min B* on the cover | mean width ratio | mean stars | mean s | total s | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/hybrid | 64 | 64 | 56 | +0.022644 | +0.025279 | +0.025204 | +0.024715 | 1.022 | 5.3 | 0.124 | 7.9 | True |
| cubic/approx | 64 | 64 | 56 | +0.021904 | +0.025279 | +0.025204 | +0.024715 | 1.052 | 1.0 | 0.028 | 1.8 | True |
| pwl/exact | 64 | 64 | 56 | +0.022984 | +0.023153 | +0.023153 | +0.024715 | 1.000 | 18.7 | 0.229 | 14.7 | True |


The five tightest sub-boxes per configuration (smallest certified lower bound -- these are the boxes that decide the property):

| config | slab | box | raw box | certified lo | sampled lo | B* lo (target) | verdict | s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/hybrid | u2- | 56 | [+0.000,+0.098]x[-0.785,-0.700] | +0.022644 | +0.025279 | +0.024715 | PROVED | 0.10 |
| cubic/hybrid | u2- | 57 | [+0.098,+0.196]x[-0.785,-0.700] | +0.022943 | +0.025426 | +0.025184 | PROVED | 0.08 |
| cubic/hybrid | u2+ | 39 | [-0.098,+0.000]x[+0.700,+0.785] | +0.023718 | +0.025204 | +0.024715 | PROVED | 0.17 |
| cubic/hybrid | u2+ | 38 | [-0.196,-0.098]x[+0.700,+0.785] | +0.023801 | +0.025455 | +0.025184 | PROVED | 0.09 |
| cubic/hybrid | u2- | 55 | [-0.098,+0.000]x[-0.785,-0.700] | +0.030540 | +0.032953 | +0.031517 | PROVED | 0.04 |
| cubic/approx | u2- | 56 | [+0.000,+0.098]x[-0.785,-0.700] | +0.021904 | +0.025279 | +0.024715 | PROVED | 0.03 |
| cubic/approx | u2+ | 38 | [-0.196,-0.098]x[+0.700,+0.785] | +0.022227 | +0.025455 | +0.025184 | PROVED | 0.02 |
| cubic/approx | u2+ | 39 | [-0.098,+0.000]x[+0.700,+0.785] | +0.022466 | +0.025204 | +0.024715 | PROVED | 0.03 |
| cubic/approx | u2- | 57 | [+0.098,+0.196]x[-0.785,-0.700] | +0.022552 | +0.025426 | +0.025184 | PROVED | 0.03 |
| cubic/approx | u2+ | 40 | [+0.000,+0.098]x[+0.700,+0.785] | +0.029129 | +0.032294 | +0.031517 | PROVED | 0.03 |
| pwl/exact | u2- | 56 | [+0.000,+0.098]x[-0.785,-0.700] | +0.022984 | +0.023153 | +0.024715 | PROVED | 0.14 |
| pwl/exact | u2+ | 39 | [-0.098,+0.000]x[+0.700,+0.785] | +0.024775 | +0.024875 | +0.024715 | PROVED | 0.14 |
| pwl/exact | u2- | 57 | [+0.098,+0.196]x[-0.785,-0.700] | +0.024829 | +0.024829 | +0.025184 | PROVED | 0.21 |
| pwl/exact | u2+ | 38 | [-0.196,-0.098]x[+0.700,+0.785] | +0.025352 | +0.025352 | +0.025184 | PROVED | 0.14 |
| pwl/exact | u2+ | 40 | [+0.000,+0.098]x[+0.700,+0.785] | +0.028596 | +0.028596 | +0.031517 | PROVED | 0.16 |


## P3 -- actuator limit: certified abs(u_net) <= 14.0 (and <= 13.0)

The whole operating region as an 8x8 grid of sub-boxes of half-width 0.125 in `u` (64 boxes). One reachability pass per box; **both** thresholds are tested against the same certified interval, so the tighter variant is free. The true `max abs(u*) = 13.2128` lies strictly between them, so a sound and reasonably tight verifier proves 14.0 and cannot prove 13.0 -- which is what makes the 14.0 result non-vacuous.

| config | proved @14.0 | proved @13.0 | of | certified max abs(u_net) | sampled max abs(u_net) | max abs(u*) (target) | boxes whose *samples* exceed 13.0 | mean width ratio | mean stars | mean s | total s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/hybrid | 64 | 62 | 64 | 13.2448 | 13.2390 | 13.2128 | 2 | 1.031 | 6.9 | 0.164 | 10.5 |
| cubic/approx | 64 | 62 | 64 | 13.3992 | 13.2390 | 13.2128 | 2 | 1.057 | 1.0 | 0.027 | 1.8 |
| pwl/exact | 64 | 62 | 64 | 13.2212 | 13.2131 | 13.2128 | 2 | 1.000 | 246.1 | 2.266 | 145.0 |


The boxes on which the tighter limit 13.0 is not proved (certified `abs(u_net)` above it), with the sampled maximum next to each so a genuine violation is distinguishable from relaxation slack:

| config | box | raw box | certified max abs(u) | sampled max abs(u) | max abs(u*) | > 13.0 attained? | verdict @14.0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/hybrid | 0 | [-0.785,-0.589]x[-0.785,-0.589] | 13.2121 | 13.2039 | 13.2128 | yes (attainable) | PROVED |
| cubic/hybrid | 63 | [+0.589,+0.785]x[+0.589,+0.785] | 13.2448 | 13.2390 | 13.2128 | yes (attainable) | PROVED |
| cubic/approx | 0 | [-0.785,-0.589]x[-0.785,-0.589] | 13.3728 | 13.2039 | 13.2128 | yes (attainable) | PROVED |
| cubic/approx | 63 | [+0.589,+0.785]x[+0.589,+0.785] | 13.3992 | 13.2390 | 13.2128 | yes (attainable) | PROVED |
| pwl/exact | 0 | [-0.785,-0.589]x[-0.785,-0.589] | 13.2212 | 13.2131 | 13.2128 | yes (attainable) | PROVED |
| pwl/exact | 63 | [+0.589,+0.785]x[+0.589,+0.785] | 13.1930 | 13.1611 | 13.2128 | yes (attainable) | PROVED |


## P4 -- soundness sub-sample

`C.certified_vs_attainable` (corners + 4000 uniform samples, seed 41) is in fact run on **every** box above, which is stronger than the design's sub-sample; the 16 boxes drawn from P2 u P3 with `default_rng(41)` are listed here in full. `sound` means the certified interval contains the attainable one; `width ratio` is certified width / sampled width, so 1.00 is a certified interval with no measurable slack.

| prop | config | box | raw box | certified lo | certified hi | sampled lo | sampled hi | width ratio | sound | contains |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P2 | cubic/hybrid | 47 | [+0.687,+0.785]x[+0.700,+0.785] | +0.68151 | +0.90023 | +0.68333 | +0.89921 | 1.013 | True | True |
| P3 | cubic/hybrid | 2 | [-0.785,-0.589]x[-0.393,-0.196] | +8.54526 | +11.69778 | +8.61950 | +11.66658 | 1.035 | True | True |
| P3 | cubic/hybrid | 31 | [-0.196,+0.000]x[+0.589,+0.785] | -3.19677 | +0.41290 | -3.15196 | +0.34771 | 1.031 | True | True |
| P3 | cubic/hybrid | 61 | [+0.589,+0.785]x[+0.196,+0.393] | -11.64201 | -8.57735 | -11.62316 | -8.58569 | 1.009 | True | True |
| P2 | cubic/approx | 4 | [+0.700,+0.785]x[-0.393,-0.295] | +0.45763 | +0.60416 | +0.46209 | +0.60270 | 1.042 | True | True |
| P3 | cubic/approx | 3 | [-0.785,-0.589]x[-0.196,+0.000] | +7.70006 | +10.90176 | +7.82927 | +10.85319 | 1.059 | True | True |
| P3 | cubic/approx | 39 | [+0.000,+0.196]x[+0.589,+0.785] | -5.95771 | -2.18643 | -5.84077 | -2.35449 | 1.082 | True | True |
| P3 | cubic/approx | 53 | [+0.393,+0.589]x[+0.196,+0.393] | -9.42877 | -6.10180 | -9.35983 | -6.11781 | 1.026 | True | True |
| P2 | pwl/exact | 8 | [+0.700,+0.785]x[+0.000,+0.098] | +0.50609 | +0.66817 | +0.50609 | +0.66817 | 1.000 | True | True |
| P2 | pwl/exact | 29 | [-0.785,-0.700]x[+0.491,+0.589] | +0.45686 | +0.58921 | +0.45706 | +0.58921 | 1.002 | True | True |
| P2 | pwl/exact | 51 | [-0.491,-0.393]x[-0.785,-0.700] | +0.27359 | +0.41698 | +0.27359 | +0.41698 | 1.000 | True | True |
| P2 | pwl/exact | 54 | [-0.196,-0.098]x[-0.785,-0.700] | +0.05948 | +0.13310 | +0.05948 | +0.13310 | 1.000 | True | True |
| P3 | pwl/exact | 0 | [-0.785,-0.589]x[-0.785,-0.589] | +10.15661 | +13.22119 | +10.15661 | +13.21306 | 1.003 | True | True |
| P3 | pwl/exact | 33 | [+0.000,+0.196]x[-0.589,-0.393] | -1.12134 | +2.35492 | -1.12134 | +2.35492 | 1.000 | True | True |
| P3 | pwl/exact | 51 | [+0.393,+0.589]x[-0.196,+0.000] | -7.80155 | -4.53151 | -7.80155 | -4.53151 | 1.000 | True | True |
| P3 | pwl/exact | 62 | [+0.589,+0.785]x[+0.393,+0.589] | -12.43747 | -9.37996 | -12.43747 | -9.37996 | 1.000 | True | True |


## Soundness checks (MUST PASS)

| check | result |
|---:|---:|
| lyapunov_P_1e-12 | PASS |
| margin_XI_negative | PASS |
| margin_XU_positive | PASS |
| umax_between_limits | PASS |
| rmse_gate_cs1-barrier_cubic | PASS |
| rmse_gate_cs1-barrier_pwl | PASS |
| rmse_gate_cs1-ctrl_cubic | PASS |
| rmse_gate_cs1-ctrl_pwl | PASS |
| all_boxes_sound | PASS |
| certified_contains_sampled | PASS |
| no_split_truncated | PASS |
| p3_limit14_all_proved_cubic_hybrid | PASS |
| p3_limit14_all_proved_pwl_exact | PASS |
| p3_limit13_not_proved_somewhere | PASS |
| p4_sample_size | PASS |


## Reading the tables

1. **The properties hold on the trained networks.** P1 is proved by all three configurations: the certified maximum of `B_net` on the box circumscribing `X_I` is `-0.006426` (cubic/hybrid), `-0.005379` (cubic/approx) and `-0.010740` (pwl/exact), against `max B* = -0.010542` for the target barrier on the same box. The exact arm reports the *largest* margin, and the reason is relaxation, not fit: its certified maximum equals its sampled maximum to 1.9e-16 (exact reachability returns the true interval hull), whereas cubic/hybrid sits +0.003705 above its own sampled maximum -- that difference is pure relaxation slack, and it is 35% of the design margin. On a property this tight the mode choice, not the architecture, is what decides how much margin survives.

2. **P2 is decided by a handful of boxes.** All 64/64 sub-boxes are proved by every configuration. The binding certified lower bound is `+0.022644` (cubic/hybrid) and `+0.022984` (pwl/exact) against `min B* = +0.024715` on the same cover -- i.e. fit error plus relaxation together consume 8.4% (cubic/hybrid) and 7.0% (pwl/exact) of the design margin on the boxes that decide the property. For the exact arm that shortfall is entirely fit error -- its smallest *sampled* lower bound is +0.023153, already below `min B*` -- while on cubic/hybrid's binding box (box 56) the certified bound sits 0.002635 below that box's own sampled floor, which is relaxation slack. Shrinking the design margin, or enlarging `X_U`, would flip this property, which is why the binding box is quoted rather than the mean.

3. **P3 is non-vacuous.** At the 14.0 limit, 64/64 (cubic/hybrid) and 64/64 (pwl/exact) boxes are proved; at 13.0, 62/64 and 62/64. The certified global maximum of `|u_net|` is 13.2448 (cubic/hybrid), 13.2212 (pwl/exact) and 13.3992 (cubic/approx), against a sampled 13.2131 and the analytic 13.2128. The tighter limit fails on 2 boxes for cubic/hybrid, and on 2 of them the *sampled* range already exceeds 13.0: the failure is a true property violation with an attainable witness, not verifier looseness.

4. **Exactness costs time, not width.** Mean certified/sampled width ratio on the P3 grid: 1.000 (pwl/exact), 1.031 (cubic/hybrid), 1.057 (cubic/approx); mean seconds per box 2.266, 0.164 and 0.027 respectively, at 246, 6.9 and 1.0 output stars. The exact arm's ratio is not exactly 1.000 because the denominator is a 4000-sample floor, not the true range; it is a lower bound on the sampled width, so the ratio is an upper bound on the real slack.

5. **Every certified bound is checked against something attainable.** 387/387 boxes pass `sound` and the raw-unit containment test; no box hit `split_truncated`. Total measurement time over all 387 boxes: 184.4 s.

6. **What is not claimed.** Nothing above is a closed-loop guarantee. P1 and P2 are the two set-containment conditions of a barrier certificate, checked on the trained network rather than on a symbolic surrogate; the third (Lie-derivative) condition is not checked, for the reason given under Scope. P3 is an input-output range property of the controller network over its operating region.

## Cost

| property | config | boxes | proved | mean s/box | total s | mean stars |
|---:|---:|---:|---:|---:|---:|---:|
| P1 | cubic/hybrid | 1 | 1 | 0.108 | 0.1 | 4.0 |
| P2 | cubic/hybrid | 64 | 64 | 0.124 | 7.9 | 5.3 |
| P3 | cubic/hybrid | 64 | 64 | 0.164 | 10.5 | 6.9 |
| P1 | cubic/approx | 1 | 1 | 0.028 | 0.0 | 1.0 |
| P2 | cubic/approx | 64 | 64 | 0.028 | 1.8 | 1.0 |
| P3 | cubic/approx | 64 | 64 | 0.027 | 1.8 | 1.0 |
| P1 | pwl/exact | 1 | 1 | 2.578 | 2.6 | 194.0 |
| P2 | pwl/exact | 64 | 64 | 0.229 | 14.7 | 18.7 |
| P3 | pwl/exact | 64 | 64 | 2.266 | 145.0 | 246.1 |


Training: cs1-barrier/cubic 56s, cs1-barrier/pwl 45s, cs1-ctrl/cubic 57s, cs1-ctrl/pwl 45s. Whole script 393 s against a design budget of about 8 minutes. Every seed is fixed (training seeds 0,1,2; sampling seed 41; P4 selection `default_rng(41)`), so the only run-to-run variation in the cached JSON is the wall-clock columns; `--render-only` rebuilds this file and both figure formats from the cache and measures nothing.

![F6](f6_cs1_pendulum.png) -- figure `results/figures/f6_cs1_pendulum.pdf` / `.png`: (a) filled contour of `B_net` (the cubic barrier net) over `X` in raw units, with the `B* = 0` contour, the `X_I` box, the four `X_U` slabs, and each P2 sub-box tinted by its cubic/hybrid verdict; (b) the 64 P3 boxes for cubic/hybrid: certified `[lo, hi]` of `u_net` as bars with the sampled range as a darker inner bar and the +-14.0 / +-13.0 limits as horizontal lines.

