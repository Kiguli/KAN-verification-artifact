# E2 -- Quadratic splitting payoff: relaxation gap vs cell width

`experiments/e2_splitting.py`  |  claims **Corollary 2**, **Lemma 6**, **Lemma 7** (theory sec. 8.2)  |  figure `f5_gap_vs_h`  |  measured in 9.4 s (A+B 9.2 s, C 0.1 s, D 0.1 s).

Everything here runs directly on `kanverify.relax.parallel_relax` and `kanverify.spline.eval_piecewise_poly`: no reachability, no stars, no LPs. The quantity measured throughout is the **per-edge parallel-relaxation gap** `off_hi - off_lo`, the vertical distance between the two parallel affine bounds Theorem 2 lifts into a star.

## Soundness first

Every one of the **1622 `parallel_relax` calls** this script made was audited at 1001 attainable points of the very function it bounds: `slope*x + off_lo <= phi(x) <= slope*x + off_hi` and `lo <= phi(x) <= hi`. Worst violation over all of them: **4.44e-16** (a certified bound never fell below an attainable value; the check is one-sided and would have caught any unsound relaxation).

### The certifier's own sampling floor, and why it is reported everywhere

`parallel_relax` certifies its residual range by sampling plus a Lipschitz margin `L*(u-l)/(2N)` with `N` capped at `n_max=8192`, so the gap it returns is the true gap **plus `2 x` that margin**. The margin is *linear* in the interval width while the gap it is added to is *quadratic*, so at small `h` the floor eventually swamps the signal. Every gap below is therefore given twice: `gap_max` as returned, and `gap_max_bare = gap_max - 2*margin_resid` with the certifier's own conservatism removed. `margin/gap` and `floor/gap` are reported per point and gated, never assumed small.

## A, B -- the slope-2 law inside one cell, and across knots

**A** subdivides `W = 0.9 x cell_width` centred on a single cubic piece, so every sub-interval stays inside one polynomial and Lemma 7's C^2 hypothesis holds exactly. Random edge: `KANLayer(1, 6, +/-1.6, G=5, k=3, use_base=False, seed=3)`, bounded cell [0.320, 0.960] -> interval `[0.3520, 0.9280]`. Trained edge: layer 0 / coordinate 0 of the E1 annulus cubic net (seed 0, train acc 1.0000, held-out acc 0.9933, 192 params), cell [0.000, 0.800] -> `[0.0400, 0.7600]`.

**B** is the identical sweep on `W = 1.0` centred at 0.1, i.e. `[-0.4, 0.6]`, which straddles knots -- this is what `mode="hybrid"` does when a box spans several cells.

| part/edge | j | k | h | gap_max | gap_mean | gap_max_bare | margin | margin/gap | floor/gap | #knot-straddling | max on knot iv | max on interior iv | argmax sits on |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A/random | 0 | 1 | 0.576 | 0.16719 | 0.16719 | 0.16556 | 0.00072 | 0.0043 | 0.0098 | 0 |  | 0.16719 | interior |
| A/random | 1 | 2 | 0.288 | 0.096252 | 0.077749 | 0.095863 | 0.00036 | 0.0037 | 0.0086 | 0 |  | 0.096252 | interior |
| A/random | 2 | 4 | 0.144 | 0.033126 | 0.020203 | 0.03302 | 0.00018 | 0.0054 | 0.0123 | 0 |  | 0.033126 | interior |
| A/random | 3 | 8 | 0.072 | 0.0094465 | 0.0050751 | 0.0094133 | 9e-05 | 0.0095 | 0.0212 | 0 |  | 0.0094465 | interior |
| A/random | 4 | 16 | 0.036 | 0.0025111 | 0.0012924 | 0.0024991 | 4.5e-05 | 0.0179 | 0.0395 | 0 |  | 0.0025111 | interior |
| A/random | 5 | 32 | 0.018 | 0.0006479 | 0.00033421 | 0.00064306 | 2.25e-05 | 0.0347 | 0.0762 | 0 |  | 0.0006479 | interior |
| A/random | 6 | 64 | 0.009 | 0.00016519 | 8.9284e-05 | 0.00016305 | 1.12e-05 | 0.0681 | 0.1491 | 0 |  | 0.00016519 | interior |
| A/random | 7 | 128 | 0.0045 | 4.3972e-05 | 2.5353e-05 | 4.1049e-05 | 5.62e-06 | 0.1279 | 0.2797 | 0 |  | 4.3972e-05 | interior |
| A/trained | 0 | 1 | 0.72 | 0.42942 | 0.42942 | 0.42859 | 0.00078 | 0.0018 | 0.0042 | 0 |  | 0.42942 | interior |
| A/trained | 1 | 2 | 0.36 | 0.16172 | 0.13075 | 0.16128 | 0.00039 | 0.0024 | 0.0059 | 0 |  | 0.16172 | interior |
| A/trained | 2 | 4 | 0.18 | 0.047743 | 0.032714 | 0.047626 | 0.000195 | 0.0041 | 0.0101 | 0 |  | 0.047743 | interior |
| A/trained | 3 | 8 | 0.09 | 0.012863 | 0.0082164 | 0.012828 | 9.75e-05 | 0.0076 | 0.0187 | 0 |  | 0.012863 | interior |
| A/trained | 4 | 16 | 0.045 | 0.0033354 | 0.0020748 | 0.0033227 | 4.88e-05 | 0.0146 | 0.0361 | 0 |  | 0.0033354 | interior |
| A/trained | 5 | 32 | 0.0225 | 0.0008509 | 0.00052919 | 0.00084516 | 2.44e-05 | 0.0287 | 0.0707 | 0 |  | 0.0008509 | interior |
| A/trained | 6 | 64 | 0.01125 | 0.00021584 | 0.00013754 | 0.0002131 | 1.22e-05 | 0.0565 | 0.1393 | 0 |  | 0.00021584 | interior |
| A/trained | 7 | 128 | 0.005625 | 5.4835e-05 | 3.7066e-05 | 5.3502e-05 | 6.1e-06 | 0.1112 | 0.2741 | 0 |  | 5.4835e-05 | interior |
| A/trained+silu | 0 | 1 | 0.72 | 0.47759 | 0.47759 | 0.47651 | 0.000858 | 0.0018 | 0.0043 | 0 |  | 0.47759 | interior |
| A/trained+silu | 1 | 2 | 0.36 | 0.17442 | 0.14269 | 0.17386 | 0.000429 | 0.0025 | 0.0062 | 0 |  | 0.17442 | interior |
| A/trained+silu | 2 | 4 | 0.18 | 0.051009 | 0.035728 | 0.050833 | 0.000214 | 0.0042 | 0.0107 | 0 |  | 0.051009 | interior |
| A/trained+silu | 3 | 8 | 0.09 | 0.013699 | 0.0089856 | 0.013635 | 0.000107 | 0.0078 | 0.0200 | 0 |  | 0.013699 | interior |
| A/trained+silu | 4 | 16 | 0.045 | 0.0035509 | 0.002275 | 0.0035247 | 5.36e-05 | 0.0151 | 0.0387 | 0 |  | 0.0035509 | interior |
| A/trained+silu | 5 | 32 | 0.0225 | 0.00090737 | 0.00058315 | 0.0008957 | 2.68e-05 | 0.0295 | 0.0757 | 0 |  | 0.00090737 | interior |
| A/trained+silu | 6 | 64 | 0.01125 | 0.00023123 | 0.000153 | 0.00022574 | 1.34e-05 | 0.0580 | 0.1485 | 0 |  | 0.00023123 | interior |
| A/trained+silu | 7 | 128 | 0.005625 | 5.9318e-05 | 4.1912e-05 | 5.6662e-05 | 6.7e-06 | 0.1130 | 0.2894 | 0 |  | 5.9318e-05 | interior |
| B/random | 0 | 1 | 1 | 0.98137 | 0.98137 | 0.97908 | 0.00107 | 0.0011 | 0.0023 | 1 | 0.98137 |  | knot |
| B/random | 1 | 2 | 0.5 | 0.43238 | 0.29091 | 0.43127 | 0.000536 | 0.0012 | 0.0026 | 2 | 0.43238 |  | knot |
| B/random | 2 | 4 | 0.25 | 0.10861 | 0.070832 | 0.10804 | 0.000268 | 0.0025 | 0.0053 | 2 | 0.10861 | 0.080392 | knot |
| B/random | 3 | 8 | 0.125 | 0.03235 | 0.01792 | 0.032078 | 0.000134 | 0.0041 | 0.0084 | 2 | 0.03235 | 0.026076 | knot |
| B/random | 4 | 16 | 0.0625 | 0.0086574 | 0.0045159 | 0.0085214 | 6.7e-05 | 0.0077 | 0.0157 | 2 | 0.0086574 | 0.007535 | knot |
| B/random | 5 | 32 | 0.03125 | 0.0021707 | 0.0011445 | 0.0021017 | 3.35e-05 | 0.0154 | 0.0318 | 2 | 0.0021707 | 0.0021671 | knot |
| B/random | 6 | 64 | 0.015625 | 0.00057164 | 0.0002938 | 0.00053737 | 1.68e-05 | 0.0293 | 0.0599 | 2 | 0.00057164 | 0.00056905 | knot |
| B/random | 7 | 128 | 0.0078125 | 0.0001529 | 7.7317e-05 | 0.00013583 | 8.38e-06 | 0.0548 | 0.1116 | 2 | 0.0001529 | 0.00015204 | knot |
| B/trained | 0 | 1 | 1 | 1.3195 | 1.3195 | 1.3176 | 0.000972 | 0.0007 | 0.0015 | 1 | 1.3195 |  | knot |
| B/trained | 1 | 2 | 0.5 | 0.34005 | 0.28562 | 0.33892 | 0.000486 | 0.0014 | 0.0033 | 1 | 0.34005 | 0.23119 | knot |
| B/trained | 2 | 4 | 0.25 | 0.10483 | 0.075291 | 0.10431 | 0.000243 | 0.0023 | 0.0050 | 1 | 0.10483 | 0.077108 | knot |
| B/trained | 3 | 8 | 0.125 | 0.02683 | 0.01871 | 0.026581 | 0.000121 | 0.0045 | 0.0099 | 1 | 0.02683 | 0.024397 | knot |
| B/trained | 4 | 16 | 0.0625 | 0.0070398 | 0.0047097 | 0.0069119 | 6.07e-05 | 0.0086 | 0.0186 | 1 | 0.0070398 | 0.0065183 | knot |
| B/trained | 5 | 32 | 0.03125 | 0.0017949 | 0.0011945 | 0.0017301 | 3.04e-05 | 0.0169 | 0.0366 | 1 | 0.0017949 | 0.0017114 | knot |
| B/trained | 6 | 64 | 0.015625 | 0.00046961 | 0.00030759 | 0.00043743 | 1.52e-05 | 0.0323 | 0.0701 | 1 | 0.00046961 | 0.00045935 | knot |
| B/trained | 7 | 128 | 0.0078125 | 0.00012552 | 8.1458e-05 | 0.00010948 | 7.59e-06 | 0.0605 | 0.1312 | 1 | 0.00012552 | 0.00012499 | knot |
| B/trained+silu | 0 | 1 | 1 | 1.417 | 1.417 | 1.4148 | 0.00108 | 0.0008 | 0.0016 | 1 | 1.417 |  | knot |
| B/trained+silu | 1 | 2 | 0.5 | 0.36457 | 0.30956 | 0.36337 | 0.00054 | 0.0015 | 0.0033 | 1 | 0.36457 | 0.25456 | knot |
| B/trained+silu | 2 | 4 | 0.25 | 0.1111 | 0.081042 | 0.11054 | 0.00027 | 0.0024 | 0.0054 | 1 | 0.1111 | 0.083266 | knot |
| B/trained+silu | 3 | 8 | 0.125 | 0.028417 | 0.020163 | 0.02814 | 0.000135 | 0.0047 | 0.0108 | 1 | 0.028417 | 0.025967 | knot |
| B/trained+silu | 4 | 16 | 0.0625 | 0.0074374 | 0.0050821 | 0.0073023 | 6.74e-05 | 0.0091 | 0.0207 | 1 | 0.0074374 | 0.0069157 | knot |
| B/trained+silu | 5 | 32 | 0.03125 | 0.0018962 | 0.0012916 | 0.0018277 | 3.37e-05 | 0.0178 | 0.0407 | 1 | 0.0018962 | 0.0018141 | knot |
| B/trained+silu | 6 | 64 | 0.015625 | 0.00049585 | 0.00033391 | 0.00046183 | 1.69e-05 | 0.0340 | 0.0780 | 1 | 0.00049585 | 0.0004856 | knot |
| B/trained+silu | 7 | 128 | 0.0078125 | 0.00013253 | 8.9039e-05 | 0.00011558 | 8.43e-06 | 0.0636 | 0.1459 | 1 | 0.00013253 | 0.00013201 | knot |


Log-log fits (`np.polyfit(log h, log gap_max, 1)`):

| part/edge | slope j=2..7 | R^2 | slope (bare gap) | clean j | slope (clean j) | slope, knot ivs | slope, interior ivs | j with argmax on knot | max margin/gap | max floor/gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A/random | 1.9215 | 0.9998 | 1.9363 | 2..4 | 1.8608 |  | 1.9215 | 0 | 0.1279 | 0.2797 |
| A/trained | 1.9569 | 0.9999 | 1.9628 | 2..4 | 1.9197 |  | 1.9569 | 0 | 0.1112 | 0.2741 |
| A/trained+silu | 1.9536 | 1.0000 | 1.9649 | 2..4 | 1.9222 |  | 1.9536 | 0 | 0.1130 | 0.2894 |
| B/random | 1.9093 | 0.9997 | 1.9399 | 2..5 | 1.8836 | 1.9093 | 1.8167 | 8 | 0.0548 | 0.1116 |
| B/trained | 1.9431 | 1.0000 | 1.9787 | 2..5 | 1.9534 | 1.9431 | 1.8705 | 8 | 0.0605 | 0.1312 |
| B/trained+silu | 1.9443 | 1.0000 | 1.9798 | 2..5 | 1.9552 | 1.9443 | 1.8759 | 8 | 0.0636 | 0.1459 |


Exact derivative jumps at the interior knots of B's window `[-0.4, 0.6]`, read off the per-cell power basis (this decides whether a knot-straddling sub-interval really loses the C^2 hypothesis):

| edge | degree | interior knots | max jump in phi'' | max abs phi'' | relative | max jump in phi''' |
|---:|---:|---:|---:|---:|---:|---:|
| random | 3 | 2 | 1.066e-13 | 17.94 | 5.94e-15 | 93.85 |
| trained | 3 | 1 | 3.553e-14 | 14.4 | 2.47e-15 | 43.79 |


## C -- grid sweep (Corollary 2 as stated)

`KANLayer(1, 1, +/-1.2, G, k=3, use_base=False, seed=0)` with the coefficients set by **least squares** (not Adam) against `exp(sin(pi x))` on 2001 points of `[-1, 1]`, so the fitted function is deterministic and converges to a fixed target as `G` grows -- which is what makes the curvature constant comparable across the sweep. `W = [-0.6, 0.6]`; `approx_gap` is one `parallel_relax` over all of `W`, `hybrid_gap` the max over the cells meeting `W` of `parallel_relax` on `cell  cap  W`.

| G | h | approx | hybrid | ratio | (h/W)^2 | ratio/(h/W)^2 | cells cap W | argmax cell width | max abs (fit - target) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.2 | 0.66691 | 0.29974 | 0.44944 | 1.00000 | 0.449 | 2 | 0.6 | 5.36e-01 |
| 3 | 0.8 | 0.82424 | 0.27555 | 0.33431 | 0.44444 | 0.752 | 3 | 0.8 | 3.31e-01 |
| 4 | 0.6 | 0.92898 | 0.46923 | 0.50510 | 0.25000 | 2.020 | 3 | 0.6 | 6.12e-02 |
| 6 | 0.4 | 0.97295 | 0.16083 | 0.16530 | 0.11111 | 1.488 | 4 | 0.4 | 6.51e-02 |
| 8 | 0.3 | 0.92657 | 0.23019 | 0.24843 | 0.06250 | 3.975 | 5 | 0.3 | 2.97e-02 |
| 12 | 0.2 | 0.95463 | 0.12246 | 0.12828 | 0.02778 | 4.618 | 7 | 0.2 | 4.97e-03 |
| 16 | 0.15 | 0.95623 | 0.071453 | 0.07472 | 0.01562 | 4.782 | 9 | 0.15 | 1.05e-03 |
| 24 | 0.1 | 0.95536 | 0.03146 | 0.03293 | 0.00694 | 4.742 | 13 | 0.1 | 1.77e-04 |
| 32 | 0.075 | 0.9554 | 0.018659 | 0.01953 | 0.00391 | 5.000 | 17 | 0.075 | 5.02e-05 |


## D -- Lemma 6: is the chord slope the optimal slope?

`KANLayer(1, 4, +/-1.6, G=5, degree, use_base=False, seed=7)`. For every bounded cell and every edge, `chord_gap` comes from `parallel_relax` and `opt_gap` from `scipy.optimize.minimize_scalar` on `f(s) = max(phi - s x) - min(phi - s x)` over 2001 points of the cell. `opt_gap` is an *uncertified* sampled quantity, so the like-for-like comparison uses `chord_gap_bare` (certifier's margin removed); the raw ratio is reported next to it.

| deg | cell | edge | chord slope | opt slope | chord gap | chord gap bare | opt gap | (chord-opt)/opt | bare (chord-opt)/opt |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 7 | 3 | 1.9662 | 1.9662 | 0.18049 | 0.17992 | 0.17992 | 3.172e-03 | 3.548e-15 |
| 2 | 5 | 1 | -0.30033 | -0.30033 | 0.014869 | 0.014815 | 0.014815 | 3.656e-03 | 2.927e-15 |
| 2 | 2 | 1 | -1.5318 | -1.5318 | 0.21357 | 0.21302 | 0.21302 | 2.588e-03 | 2.085e-15 |
| 2 | 8 | 2 | 1.4389 | 1.4389 | 0.23078 | 0.23022 | 0.23022 | 2.441e-03 | 1.808e-15 |
| 2 | 1 | 2 | 0.54321 | 0.54321 | 0.094364 | 0.094226 | 0.094226 | 1.465e-03 | 1.178e-15 |
| 2 | 6 | 2 | 0.046475 | 0.046475 | 0.14571 | 0.14549 | 0.14549 | 1.515e-03 | 1.145e-15 |
| 2 | 1 | 0 | 0.23339 | 0.23339 | 0.03709 | 0.037036 | 0.037036 | 1.473e-03 | 1.124e-15 |
| 3 | 3 | 1 | 1.0886 | 1.1285 | 0.040251 | 0.039803 | 0.025999 | 5.482e-01 | 5.309e-01 |
| 3 | 7 | 2 | -0.25627 | -0.33456 | 0.084316 | 0.08362 | 0.056422 | 4.944e-01 | 4.820e-01 |
| 3 | 2 | 2 | 0.19755 | 0.26239 | 0.073898 | 0.073304 | 0.050685 | 4.580e-01 | 4.463e-01 |
| 3 | 5 | 0 | 0.15371 | 0.17937 | 0.032981 | 0.032706 | 0.023679 | 3.928e-01 | 3.812e-01 |
| 3 | 3 | 2 | -1.1136 | -1.1606 | 0.072253 | 0.07158 | 0.054823 | 3.179e-01 | 3.057e-01 |
| 3 | 6 | 2 | 1.2609 | 1.2992 | 0.081159 | 0.080439 | 0.066534 | 2.198e-01 | 2.090e-01 |
| 3 | 1 | 1 | -0.54612 | -0.55034 | 0.015325 | 0.01514 | 0.013557 | 1.304e-01 | 1.168e-01 |


(worst 7 rows per degree, ranked by the like-for-like suboptimality; the full set is in the JSON.)

| degree | cells | edges | (cell,edge) used | max (chord-opt)/opt | max, like-for-like | bracket fallbacks |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 9 | 4 | 36 | 0.02715 | 3.548e-15 | 0 |
| 3 | 11 | 4 | 44 | 0.5482 | 0.5309 | 0 |


## MUST-PASS checks

| check | value | gate | verdict | what it is |
|---:|---:|---:|---:|---:|
| S0_relaxation_sound | 4.441e-16 | 1e-09 | PASS | worst violation of any parallel_relax bound over 1622 calls, audited at 1001 attainable points each |
| A_slope_random | 1.922 | [1.85, 2.1] | PASS | log-log fit of gap_max vs h, j=2..7, inside one cubic piece |
| A_margin_ratio_random | 0.1279 | 0.05 | **FAIL** | max over j=2..7 of sampling_margin/gap_max |
| A_floor_ratio_random | 0.2797 | 0.05 | **FAIL** | same, using the margin that actually inflates the gap (2 x residual margin) |
| A_slope_random_clean | 1.861 | [1.85, 2.1] | PASS | same fit restricted to j=2..4, where both margin ratios clear the gate |
| A_slope_random_bare | 1.936 | [1.85, 2.1] | PASS | fit to the gap with the certifier's sampling margin subtracted |
| A_no_interior_knots | 0 | 0 | PASS | sub-intervals of part A that contain a knot: Lemma 7's hypothesis is constructive here, so this must be exactly 0 |
| B_argmax_on_knot_interval | 8 | of 8 | REPORTED | how many j have their max gap on a knot-straddling sub-interval (the design's claim about where the max lives) |
| B_second_derivative_jump | 5.941e-15 | reported | REPORTED | relative jump of phi'' across the interior knots of B's window; a cubic B-spline is C^2 there, so the design's stated reason for B's deficit ('not C^2') is checked rather than repeated |
| C_hybrid_slope_G>=4 | 1.459 | [1.7, 2.3] | **FAIL** | log-log fit of hybrid_gap vs h over G >= 4 (the gate DESIGN.md states) |
| C_hybrid_slope_G>=8 | 1.841 | [1.7, 2.3] | PASS | same fit over the grids whose least-squares fit has converged |
| D_deg2_subopt_bare | 3.548e-15 | 1e-06 | PASS | max (chord - opt)/opt at degree 2, like-for-like (both uncertified) |
| D_deg2_subopt_raw | 0.02715 | 1e-06 | REPORTED | same against the raw certified chord gap; the difference is the sampling margin, not chord suboptimality (reported, not gated) |


## Reading the tables

**A (Lemma 7 holds).** Inside a single cubic piece the gap of the random edge falls from 0.1672 at `h = 0.576` to 4.397e-05 at `h = 0.0045` -- a factor 3802 for a factor 128 in width. The fitted exponent over j=2..7 is **1.9215** (R^2 0.9998), inside the [1.85, 2.1] gate. The trained E1 edge gives **1.9569** on its spline part and **1.9536** once the `silu` branch it actually carries (`w_base` up to 1.89 in magnitude) is included -- the law is not an artefact of random coefficients.

**The margin gate did not pass everywhere, and that matters.** The design requires `sampling_margin/gap_max < 0.05` at every `j` in the fit. For the random A edge it is 0.1279 at the tightest `h` (floor/gap 0.2797): the certifier's sampling floor, which is linear in `h`, is a 28% share of the reported gap at `h = 0.0045` and is therefore biasing the exponent *downwards*. Three fits bracket the answer and all three clear the gate: j=2..7 as specified **1.9215**; restricted to the `j` that pass the margin gate (j=2..4) **1.8608**; and over the full j=2..7 with the margin subtracted **1.9363**. The conclusion -- an exponent of 2, not 1 -- is robust to the choice; the 4% shortfall of the headline number from 2 is mostly the floor, not the mathematics. The fix is not ours to make here: `n_max=8192` is `kanverify.relax`'s, and this script must not modify it.

**B (across knots, what `hybrid` really does) -- and one part of the design's explanation that the measurement does not support.** The same sweep on `[-0.4, 0.6]` gives **1.9093** (random) and **1.9431** (trained), against 1.9215 and 1.9569 for A: a deficit of +0.0122 and +0.0138. Two things were checked rather than assumed.

*Where the max lives:* confirmed. The max over sub-intervals sits on a knot-straddling sub-interval at **8 of 8** values of `j` for the random edge and 8/8 for the trained one -- and only 2 of the 128 sub-intervals at the finest `j` contain a knot at all, so this is not an accident of counting.

*Why:* **not** because the C^2 hypothesis fails. A uniform B-spline of degree `k` is C^(k-1) at its simple knots, so a cubic edge is C^2 *across* a knot, and the table above measures exactly that: the jump in `phi''` at the interior knots of `[-0.4, 0.6]` is 1.07e-13 against a `|phi''|` of 17.94 (relative 5.9e-15 -- conversion round-off), while `phi'''` jumps by 93.85. Lemma 7's hypothesis therefore *does* hold on knot-straddling intervals; what those intervals lose is the *constant*. A sub-interval spanning a knot sees two pieces, so its effective `M2` is the max of the two rather than one piece's, and the quadratic model is degraded by the jump in the third derivative. The measurement matches that reading and not the C^2-failure reading: restricted to knot-straddling sub-intervals the exponent is 1.9093, restricted to knot-free ones 1.8167 -- both essentially the same law, offset by a constant. Once the sampling floor is removed the A/B deficit reverses sign and becomes negligible (1.9363 for A vs 1.9399 for B, -0.0036), so the paper should claim `h^2` for both and attribute the split to the constant, not the exponent. (`hybrid` mode splits *at the knots*, so it never builds a knot-straddling sub-interval in the first place.)

**C (Corollary 2 as stated).** `approx_gap` is flat -- it sits at 0.9496 for `G >= 8`, because relaxing the whole of `W` in one piece cannot benefit from a finer grid at all -- while `hybrid_gap` falls from 0.2997 to 0.01866. **The gate as stated fails: the log-log slope over `G >= 4` is 1.4587, outside [1.7, 2.3].** The cause is visible in the table's last two columns and is pre-asymptotic, not a failure of the corollary: at `G = 4` and `G = 6` the least-squares B-spline fit has not converged (max |fit - target| = 0.061 and 0.065, against 5e-05 at `G = 32`), so the function whose curvature is being measured is still moving with `G`; and at `G = 6` the maximising cell is `[-0.4, 0]`, so the peak-curvature region of `exp(sin(pi x))` near `x = 0.5` does not sit in a full-width cell. Over the converged part of the sweep (`G >= 8`, fit error below 0.03) the slope is **1.8406**, inside the gate, against -0.0184 for `approx`. Reported as measured: the quadratic law is there, the stated `G >= 4` window was simply too optimistic about where the asymptotics start.

**C, ratio vs `(h/W)^2`.** Corollary 2 is an **upper bound**, so the right question is whether the ratio *tracks* `(h/W)^2`, not whether it equals it. Over `G >= 8` the correlation of `log(ratio)` with `log((h/W)^2)` is **0.9992** (Pearson; 0.9972 on the raw values), with a median `ratio/(h/W)^2` of **4.74**. The measured ratio therefore exceeds `(h/W)^2` by a roughly constant factor of ~5: the decay *rate* is the corollary's, the constant is not 1 and we do not claim it is.

**D (Lemma 6).** At degree 2 the chord slope is the optimal parallel slope to machine precision: the largest like-for-like `(chord - opt)/opt` over 36 (cell, edge) pairs is **3.55e-15**, i.e. zero. (Against the *raw* certified chord gap the same quantity reads 0.02715; every bit of that difference is the `2 x` sampling margin the certifier adds and the numerical optimiser does not, which is why the like-for-like comparison is the one that answers the Lemma-6 question.) At degree 3 the chord is genuinely suboptimal: up to **0.53** (53% wider than the best parallel pair) over 44 pairs. That is the honest price of the chord on cubics -- a cheap, closed-form slope in exchange for up to a ~53% wider gap on the worst cell. Note both numbers are per-cell and the splitting law of A dominates them: one halving of `h` buys a factor ~4, more than the whole degree-3 chord penalty.

## Deviations from DESIGN.md sec. 3

1. **Two extra quantities per gap.** `gap_max_bare` (certifier's sampling margin removed) and `floor/gap` are reported alongside the specified `gap_max` and `margin/gap`. They are additions, not substitutions: every number the design asks for is in the tables.
2. **Part D's gate is evaluated like-for-like.** `opt_gap` is an uncertified sampled quantity; `chord_gap` from `parallel_relax` is certified and so carries `+2*margin`. Comparing them directly measures the certifier's sampling margin, not chord suboptimality (it reads 0.0271 at degree 2, which would fail the `<= 1e-6` gate for a reason that has nothing to do with Lemma 6). The gate is therefore evaluated on `chord_gap_bare`; the raw number is reported next to it and neither is hidden.
3. **One extra series.** `A/trained+silu` and `B/trained+silu` add the `silu` residual branch the trained E1 edge really carries (the design's `edge_view` covers the spline part only). Reported as a diagnostic; the specified spline-only series are unchanged.
4. **`C` slope is reported over two windows.** The `G >= 4` gate of the design is evaluated and **fails**; the `G >= 8` window is reported beside it with the fit-convergence evidence that explains the difference. No gate was moved to make anything pass.
5. **Part B's explanation is measured, and half of it did not hold.** The design asks the markdown to say that a knot-straddling sub-interval "is not C^2, and Lemma 7 does not apply to it". A uniform cubic B-spline is C^2 at its simple knots, and the measured jump in `phi''` there is 1.1e-13 (relative 6e-15), so that reason is wrong; the *other* half of the claim -- that the max over sub-intervals is attained on a knot-straddling interval -- is confirmed at every `j`. The markdown gives the measured version (larger constant, same exponent) rather than the stated one.
6. **File id.** Written as `results/e2_splitting.{json,md}` per DESIGN.md sec. 3 (the runner brief's `results/e2.*` would break the `<id>` convention every other experiment follows).
