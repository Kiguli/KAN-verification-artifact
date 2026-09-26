# E7 -- The price of verifiability

**Claim** Theorem 5 remark (theory sec.8.6) | **script** `experiments/e7_price.py` |
**id** `e7_price` | **budget** 27 min | **measured** 19.7 min |
**checks** 5/5 pass

What the exactly-verifiable regime costs in accuracy, measured on all
9 case-study tasks at matched widths, epochs, learning rate and data.
The `pwl` arm (degree 1, no base -- the arm `mode="exact"` accepts) is given a
**tuned grid**: comparing a degree-1 net to a cubic at equal `G` would be a straw
man, since a piecewise-affine spline needs more cells to reach the same
approximation error. Two findings follow, and the second is not a footnote.
**One:** on the 6 regression tasks the tuned degree-1 arm costs a median
**x2.83** in held-out RMSE, ranging x0.87-x6.04;
on the 3 classification tasks it costs
-0.22 to
+0.83 accuracy points.
**Two:** the degree-1 arm is the less
stable of the two across seeds -- mean std/mean over seeds
0.286 for `pwl` against 0.102 for
`cubic` -- and the mechanism is architectural, not incidental (below).

## Protocol

- **Tasks** all 9 registry entries: `e1-annulus`, `cs1-barrier`, `cs1-ctrl`, `cs2-toy`, `cs3-lv`, `cs4-feynman`, `cs4-feynman-22`, `cs5-moons`, `cs5b-tab4`.
- **Arms** `cubic` = degree 3 + silu at the case's own `num_cells`
  (4 on `e1-annulus`; 5 on `cs1-barrier`, `cs1-ctrl`, `cs2-toy`, `cs3-lv`, `cs4-feynman`, `cs4-feynman-22`, `cs5-moons`, `cs5b-tab4`)
  versus `pwl` = degree 1, no base at `G in {5, 8, 16, 24}`.
  Everything else -- widths, epochs, lr, grid range, train/test split -- is the
  registry's, untouched.
- **Seeds** {0, 1, 2} for **every** task, including the classification ones:
  the spread is itself a finding, so no arm is reduced to a single seed here.
  Fits go through `C.train_case(rec, arm, seed=s, num_cells=G)` directly, never
  through `C.train_best`, because E7 reports the whole distribution rather than
  its argmin.
- **Tuned `G`, defined operationally:** the `G` minimising the **mean held-out
  score over the three seeds** (`C.heldout` -- test RMSE for regression, test
  error rate for classification); ties go to the smaller `G`. No human choice
  enters, and every `G` stays in the JSON and in panel (b).
- **Metrics** regression: train and held-out RMSE in standardised *and* raw
  units (raw = standardised x `float(np.mean(rec["sd"]))`; for `cs3-lv` that is
  the mean of the two component scales). Classification: train and held-out
  accuracy. Always `C.n_params`, and always mean +/- std (population std, ddof=0)
  over exactly three seeds, with the min alongside.
- **No certified claims.** E7 runs no reachability and quotes no bound, so there
  is no certified-vs-attainable comparison to make here; its checks are the
  protocol and reproducibility ones below.

## Headline -- cubic (case's own `G`) vs tuned `pwl`

Regression rows quote **raw-unit held-out RMSE** and the cost as the ratio
`pwl / cubic`; classification rows quote **held-out accuracy** and the cost as
`cubic - pwl` in accuracy points. "Best seed" applies the paper's canonical
`C.train_best` rule (best of three seeds) to both arms instead of averaging.

| task | kind | cubic held-out (mean +/- std, 3 seeds) | pwl held-out (mean +/- std, 3 seeds) | tuned G | cost (mean) | cost (best seed) | params | param ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus | cls | 99.22 +/- 0.08% | 98.39 +/- 0.08% | 5 | +0.83 pp | +0.83 pp | 192 -> 144 | x0.75 |
| cs1-barrier | reg | 0.00131 +/- 0.00023 | 0.00345 +/- 0.00201 | 8 | x2.64 | x1.83 | 135 -> 135 | x1.00 |
| cs1-ctrl | reg | 0.01826 +/- 0.00217 | 0.01581 +/- 0.00920 | 8 | x0.87 | x0.57 | 135 -> 135 | x1.00 |
| cs2-toy | reg | 0.00781 +/- 0.00035 | 0.03744 +/- 0.01488 | 8 | x4.79 | x2.86 | 135 -> 135 | x1.00 |
| cs3-lv | reg | 0.01073 +/- 0.00064 | 0.03239 +/- 0.00997 | 8 | x3.02 | x2.15 | 360 -> 360 | x1.00 |
| cs4-feynman | reg | 0.00257 +/- 0.00029 | 0.00391 +/- 0.00039 | 16 | x1.52 | x1.55 | 135 -> 255 | x1.89 |
| cs4-feynman-22 | reg | 0.00312 +/- 0.00042 | 0.01887 +/- 0.00090 | 5 | x6.04 | x6.35 | 54 -> 36 | x0.67 |
| cs5-moons | cls | 100.00 +/- 0.00% | 100.00 +/- 0.00% | 5 | +0.00 pp | +0.00 pp | 288 -> 192 | x0.67 |
| cs5b-tab4 | cls | 94.22 +/- 0.42% | 94.44 +/- 1.23% | 5 | -0.22 pp | -1.33 pp | 378 -> 252 | x0.67 |

## Full grid sweep

`*` marks the tuned `pwl` configuration. Standardised held-out score is
`C.heldout` (RMSE, or error rate for `cls`) -- the quantity the tuning minimises.

| task | arm | G | params | train (raw RMSE / acc) | held out (raw RMSE / acc) | held out, standardised score | per seed 0 / 1 / 2 (standardised) | best seed | max/min over seeds | fit s (3 seeds) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus | cubic | 4 | 192 | 100.00 +/- 0.00% | 99.22 +/- 0.08% | 0.00778 | 0.0067 / 0.0083 / 0.0083 | 99.33% | x1.2 | 3.9 |
| e1-annulus | pwl * | 5 | 144 | 100.00 +/- 0.00% | 98.39 +/- 0.08% | 0.01611 | 0.0150 / 0.0167 / 0.0167 | 98.50% | x1.1 | 1.7 |
| e1-annulus | pwl | 8 | 216 | 100.00 +/- 0.00% | 98.00 +/- 0.95% | 0.02000 | 0.0150 / 0.0333 / 0.0117 | 98.83% | x2.9 | 1.9 |
| e1-annulus | pwl | 16 | 408 | 100.00 +/- 0.00% | 87.72 +/- 1.93% | 0.12278 | 0.1483 / 0.1017 / 0.1183 | 89.83% | x1.5 | 4.0 |
| e1-annulus | pwl | 24 | 600 | 100.00 +/- 0.00% | 62.28 +/- 3.77% | 0.37722 | 0.3650 / 0.3383 / 0.4283 | 66.17% | x1.3 | 4.7 |
| cs1-barrier | cubic | 5 | 135 | 0.00131 +/- 0.00023 | 0.00131 +/- 0.00023 | 0.00580 | 0.0070 / 0.0045 / 0.0059 | 0.00102 | x1.5 | 48.2 |
| cs1-barrier | pwl | 5 | 90 | 0.00422 +/- 0.00068 | 0.00435 +/- 0.00072 | 0.01934 | 0.0238 / 0.0172 / 0.0170 | 0.00383 | x1.4 | 12.9 |
| cs1-barrier | pwl * | 8 | 135 | 0.00338 +/- 0.00196 | 0.00345 +/- 0.00201 | 0.01532 | 0.0083 / 0.0097 / 0.0279 | 0.00187 | x3.4 | 19.7 |
| cs1-barrier | pwl | 16 | 255 | 0.00748 +/- 0.00527 | 0.00849 +/- 0.00635 | 0.03775 | 0.0062 / 0.0323 / 0.0747 | 0.00140 | x12.0 | 43.7 |
| cs1-barrier | pwl | 24 | 375 | 0.10981 +/- 0.03516 | 0.16023 +/- 0.05184 | 0.71215 | 0.5951 / 0.5073 / 1.0340 | 0.11414 | x2.0 | 55.4 |
| cs1-ctrl | cubic | 5 | 135 | 0.01819 +/- 0.00213 | 0.01826 +/- 0.00217 | 0.00285 | 0.0024 / 0.0032 / 0.0029 | 0.01545 | x1.3 | 47.5 |
| cs1-ctrl | pwl | 5 | 90 | 0.01528 +/- 0.00627 | 0.01715 +/- 0.00557 | 0.00268 | 0.0037 / 0.0028 / 0.0016 | 0.01006 | x2.4 | 14.1 |
| cs1-ctrl | pwl * | 8 | 135 | 0.01393 +/- 0.00648 | 0.01581 +/- 0.00920 | 0.00247 | 0.0015 / 0.0045 / 0.0014 | 0.00878 | x3.3 | 17.7 |
| cs1-ctrl | pwl | 16 | 255 | 0.00616 +/- 0.00186 | 0.02161 +/- 0.00989 | 0.00338 | 0.0016 / 0.0032 / 0.0053 | 0.01008 | x3.4 | 39.7 |
| cs1-ctrl | pwl | 24 | 375 | 1.53596 +/- 2.15835 | 2.24227 +/- 3.13362 | 0.35043 | 0.0003 / 1.0430 / 0.0080 | 0.00168 | x3970.3 | 53.8 |
| cs2-toy | cubic | 5 | 135 | 0.00763 +/- 0.00052 | 0.00781 +/- 0.00035 | 0.00546 | 0.0057 / 0.0055 / 0.0051 | 0.00735 | x1.1 | 43.4 |
| cs2-toy | pwl | 5 | 90 | 0.07978 +/- 0.03323 | 0.08309 +/- 0.03425 | 0.05809 | 0.0459 / 0.0915 / 0.0368 | 0.05265 | x2.5 | 13.7 |
| cs2-toy | pwl * | 8 | 135 | 0.03583 +/- 0.01446 | 0.03744 +/- 0.01488 | 0.02618 | 0.0147 / 0.0239 / 0.0399 | 0.02103 | x2.7 | 18.9 |
| cs2-toy | pwl | 16 | 255 | 0.14897 +/- 0.18158 | 0.18235 +/- 0.22453 | 0.12749 | 0.0136 / 0.3495 / 0.0194 | 0.01945 | x25.7 | 40.1 |
| cs2-toy | pwl | 24 | 375 | 0.42787 +/- 0.37582 | 0.63415 +/- 0.55238 | 0.44335 | 0.3737 / 0.9473 / 0.0091 | 0.01297 | x104.5 | 54.8 |
| cs3-lv | cubic | 5 | 360 | 0.01055 +/- 0.00063 | 0.01073 +/- 0.00064 | 0.00373 | 0.0035 / 0.0037 / 0.0040 | 0.00994 | x1.2 | 121.2 |
| cs3-lv | pwl | 5 | 240 | 0.05959 +/- 0.02180 | 0.06058 +/- 0.02168 | 0.02107 | 0.0114 / 0.0298 / 0.0220 | 0.03284 | x2.6 | 28.4 |
| cs3-lv | pwl * | 8 | 360 | 0.03106 +/- 0.01009 | 0.03239 +/- 0.00997 | 0.01127 | 0.0105 / 0.0074 / 0.0158 | 0.02136 | x2.1 | 47.8 |
| cs3-lv | pwl | 16 | 680 | 0.03335 +/- 0.02796 | 0.03823 +/- 0.02760 | 0.01330 | 0.0269 / 0.0069 / 0.0061 | 0.01754 | x4.4 | 73.2 |
| cs3-lv | pwl | 24 | 1000 | 0.49951 +/- 0.34282 | 0.99200 +/- 0.72195 | 0.34507 | 0.2853 / 0.6781 / 0.0718 | 0.20629 | x9.5 | 99.3 |
| cs4-feynman | cubic | 5 | 135 | 0.00261 +/- 0.00028 | 0.00257 +/- 0.00029 | 0.00449 | 0.0043 / 0.0040 / 0.0052 | 0.00229 | x1.3 | 43.6 |
| cs4-feynman | pwl | 5 | 90 | 0.00956 +/- 0.00113 | 0.00975 +/- 0.00111 | 0.01702 | 0.0196 / 0.0149 / 0.0166 | 0.00853 | x1.3 | 14.0 |
| cs4-feynman | pwl | 8 | 135 | 0.00786 +/- 0.00194 | 0.00797 +/- 0.00190 | 0.01391 | 0.0094 / 0.0171 / 0.0153 | 0.00536 | x1.8 | 17.8 |
| cs4-feynman | pwl * | 16 | 255 | 0.00380 +/- 0.00035 | 0.00391 +/- 0.00039 | 0.00683 | 0.0078 / 0.0062 / 0.0065 | 0.00355 | x1.3 | 40.5 |
| cs4-feynman | pwl | 24 | 375 | 0.11285 +/- 0.15793 | 0.16373 +/- 0.22965 | 0.28586 | 0.0023 / 0.8529 / 0.0023 | 0.00134 | x365.1 | 55.7 |
| cs4-feynman-22 | cubic | 5 | 54 | 0.00319 +/- 0.00045 | 0.00312 +/- 0.00042 | 0.00545 | 0.0049 / 0.0065 / 0.0050 | 0.00279 | x1.3 | 20.1 |
| cs4-feynman-22 | pwl * | 5 | 36 | 0.01880 +/- 0.00098 | 0.01887 +/- 0.00090 | 0.03295 | 0.0309 / 0.0348 / 0.0331 | 0.01772 | x1.1 | 7.6 |
| cs4-feynman-22 | pwl | 8 | 54 | 0.05406 +/- 0.06352 | 0.05399 +/- 0.06315 | 0.09426 | 0.2502 / 0.0169 / 0.0157 | 0.00901 | x15.9 | 8.9 |
| cs4-feynman-22 | pwl | 16 | 102 | 0.07740 +/- 0.10415 | 0.08241 +/- 0.11121 | 0.14388 | 0.4185 / 0.0068 / 0.0063 | 0.00363 | x66.0 | 12.0 |
| cs4-feynman-22 | pwl | 24 | 150 | 0.36496 +/- 0.07325 | 0.40946 +/- 0.08290 | 0.71491 | 0.9176 / 0.5890 / 0.6381 | 0.33736 | x1.6 | 18.9 |
| cs5-moons | cubic | 5 | 288 | 100.00 +/- 0.00% | 100.00 +/- 0.00% | 0.00000 | 0.0000 / 0.0000 / 0.0000 | 100.00% |  | 5.3 |
| cs5-moons | pwl * | 5 | 192 | 100.00 +/- 0.00% | 100.00 +/- 0.00% | 0.00000 | 0.0000 / 0.0000 / 0.0000 | 100.00% |  | 2.1 |
| cs5-moons | pwl | 8 | 288 | 100.00 +/- 0.00% | 100.00 +/- 0.00% | 0.00000 | 0.0000 / 0.0000 / 0.0000 | 100.00% |  | 2.5 |
| cs5-moons | pwl | 16 | 544 | 100.00 +/- 0.00% | 98.50 +/- 0.74% | 0.01500 | 0.0250 / 0.0075 / 0.0125 | 99.25% | x3.3 | 3.3 |
| cs5-moons | pwl | 24 | 800 | 100.00 +/- 0.00% | 84.83 +/- 5.12% | 0.15167 | 0.1675 / 0.2050 / 0.0825 | 91.75% | x2.5 | 4.5 |
| cs5b-tab4 | cubic | 5 | 378 | 100.00 +/- 0.00% | 94.22 +/- 0.42% | 0.05778 | 0.0567 / 0.0533 / 0.0633 | 94.67% | x1.2 | 4.2 |
| cs5b-tab4 | pwl * | 5 | 252 | 100.00 +/- 0.00% | 94.44 +/- 1.23% | 0.05556 | 0.0400 / 0.0700 / 0.0567 | 96.00% | x1.7 | 1.6 |
| cs5b-tab4 | pwl | 8 | 378 | 100.00 +/- 0.00% | 93.00 +/- 0.72% | 0.07000 | 0.0600 / 0.0767 / 0.0733 | 94.00% | x1.3 | 2.0 |
| cs5b-tab4 | pwl | 16 | 714 | 100.00 +/- 0.00% | 77.44 +/- 2.20% | 0.22556 | 0.2567 / 0.2100 / 0.2100 | 79.00% | x1.2 | 2.4 |
| cs5b-tab4 | pwl | 24 | 1050 | 100.00 +/- 0.00% | 49.00 +/- 3.31% | 0.51000 | 0.4833 / 0.5567 / 0.4900 | 51.67% | x1.2 | 3.1 |

## The second finding: the degree-1 arm is seed-sensitive

Held-out score (lower is better; error rate for the classification rows) per
seed, for the cubic arm and the tuned `pwl` arm:

| task | arm | G | seed 0 | seed 1 | seed 2 | mean | std | min | std/mean | max/min |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus | cubic | 4 | 0.0067 | 0.0083 | 0.0083 | 0.0078 | 0.0008 | 0.0067 | 0.10 | x1.2 |
| e1-annulus | pwl | 5 | 0.0150 | 0.0167 | 0.0167 | 0.0161 | 0.0008 | 0.0150 | 0.05 | x1.1 |
| cs1-barrier | cubic | 5 | 0.00699 | 0.00454 | 0.00587 | 0.00580 | 0.00100 | 0.00454 | 0.17 | x1.5 |
| cs1-barrier | pwl | 8 | 0.00831 | 0.00974 | 0.02792 | 0.01532 | 0.00893 | 0.00831 | 0.58 | x3.4 |
| cs1-ctrl | cubic | 5 | 0.00241 | 0.00324 | 0.00290 | 0.00285 | 0.00034 | 0.00241 | 0.12 | x1.3 |
| cs1-ctrl | pwl | 8 | 0.00154 | 0.00450 | 0.00137 | 0.00247 | 0.00144 | 0.00137 | 0.58 | x3.3 |
| cs2-toy | cubic | 5 | 0.00573 | 0.00552 | 0.00514 | 0.00546 | 0.00024 | 0.00514 | 0.04 | x1.1 |
| cs2-toy | pwl | 8 | 0.01470 | 0.02394 | 0.03989 | 0.02618 | 0.01040 | 0.01470 | 0.40 | x2.7 |
| cs3-lv | cubic | 5 | 0.00346 | 0.00374 | 0.00400 | 0.00373 | 0.00022 | 0.00346 | 0.06 | x1.2 |
| cs3-lv | pwl | 8 | 0.01054 | 0.00743 | 0.01583 | 0.01127 | 0.00347 | 0.00743 | 0.31 | x2.1 |
| cs4-feynman | cubic | 5 | 0.00429 | 0.00400 | 0.00519 | 0.00449 | 0.00050 | 0.00400 | 0.11 | x1.3 |
| cs4-feynman | pwl | 16 | 0.00776 | 0.00619 | 0.00653 | 0.00683 | 0.00068 | 0.00619 | 0.10 | x1.3 |
| cs4-feynman-22 | cubic | 5 | 0.00487 | 0.00649 | 0.00500 | 0.00545 | 0.00074 | 0.00487 | 0.14 | x1.3 |
| cs4-feynman-22 | pwl | 5 | 0.03093 | 0.03478 | 0.03312 | 0.03295 | 0.00158 | 0.03093 | 0.05 | x1.1 |
| cs5-moons | cubic | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |  |  |
| cs5-moons | pwl | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |  |  |
| cs5b-tab4 | cubic | 5 | 0.0567 | 0.0533 | 0.0633 | 0.0578 | 0.0042 | 0.0533 | 0.07 | x1.2 |
| cs5b-tab4 | pwl | 5 | 0.0400 | 0.0700 | 0.0567 | 0.0556 | 0.0123 | 0.0400 | 0.22 | x1.7 |

Averaged over the tasks whose mean score is nonzero (a task where an arm scores
exactly 0 has no defined ratio: 8 of 9 for cubic,
8 of 9 for pwl), the mean coefficient of variation over
seeds is **0.102 for cubic** against
**0.286 for pwl**, and the mean max/min ratio is
**x1.28** against **x2.09**. The
worst single configuration in the whole sweep is `cs1-ctrl` /
`pwl` at `G=24`, where the best and worst seed
differ by a factor **3970.3**
(0.0003, 1.0430, 0.0080 across seeds 0/1/2).
8 of the 36 `pwl`
configurations have a max/min >= 5, against
0
of the 9 `cubic` ones.
Their max/min runs from x9.5 to x3970.3 -- the failing seed sits far above its siblings rather than slightly above, which is the signature of a **dead fit** (a unit that stopped receiving gradient) rather than of a merely harder optimisation landscape.

The DESIGN sec.13 examples reproduce here at the registry's own `pwl` grid
`G=16` (per-seed held-out score, seeds 0/1/2):
- `cs1-barrier`: 0.0062 / 0.0323 / 0.0747
- `cs2-toy`: 0.0136 / 0.3495 / 0.0194
- `cs4-feynman-22`: 0.4185 / 0.0068 / 0.0063

**The mechanism is architectural, not incidental.** A B-spline edge has
**bounded support**: outside `[grid_min - k*h, grid_max + k*h]` it is identically
zero, and so is its derivative. A hidden unit whose pre-activations drift off
the grid therefore receives **no gradient on its spline part** and cannot come
back -- the dead unit stays dead for the rest of training. In the `cubic` arm the
`silu` base branch is a globally supported path with a nonzero derivative
everywhere, so gradient still flows and the unit is rescued. The `pwl` arm
removes exactly that branch -- that is what makes it exactly verifiable -- and
with it the recovery path. The resulting spread is a **real cost of the
verifiable regime**, on the optimisation side rather than the approximation
side, and it is why `common.py` selects the canonical net by held-out score over
three seeds rather than fixing one: a single-seed protocol would report an
optimisation failure as an architecture limit.

**The instability scales with the grid, which is what the mechanism predicts.**
A finer grid gives each basis function narrower support and fewer training
points per cell, so more hidden units can drift out of the region where they
still receive gradient -- and none of them can be rescued, because there is no
base branch:

| pwl G | mean std/mean over seeds | configs with max/min >= 5 | tasks tuned to this G |
|---:|---:|---:|---:|
| 5 | 0.211 | 0 / 9 | 4 / 9 |
| 8 | 0.482 | 1 / 9 | 4 / 9 |
| 16 | 0.595 | 3 / 9 | 1 / 9 |
| 24 | 0.603 | 4 / 9 | 0 / 9 |

That is also why the tuned `G` is not simply the largest one on offer:
0 of 9 tasks tune to
`G=24`, and the mean held-out score at `G=24` is worse than at
the tuned `G` on 9
of 9 tasks.

**The spread is large enough to move the hyperparameter choice.** Tuning on the
best of three seeds instead of on the mean would pick a different `G` on
7 of 9 tasks (`e1-annulus` 5 -> 8; `cs1-barrier` 8 -> 16; `cs1-ctrl` 8 -> 24; `cs2-toy` 8 -> 24; `cs3-lv` 8 -> 16; `cs4-feynman` 16 -> 24; `cs4-feynman-22` 5 -> 16).
On those tasks the fine grid is the best model *when the fit succeeds* and a
dead one otherwise -- so the selection rule has to be stated, which is why the
mean-over-seeds rule is fixed in advance here and every seed is printed.

## Soundness / protocol checks

| check | result | detail |
|---:|---:|---:|
| S1 every configuration trains without raising | PASS | 135/135 fits completed, 0 failure(s) |
| S2 every reported number is a 3-seed mean with its std | PASS | 45 configuration rows, all with n_seeds=3, seeds [0,1,2] and finite mean/std |
| S3 determinism: a repeated fit reproduces its score exactly | PASS | cs4-feynman-22/pwl/G=5/seed=0 identical; e1-annulus/cubic/G=4/seed=0 identical |
| S4 parameter counts match the DESIGN sec.1 table | PASS | 17 configurations compared |
| S5 canonical held-out scores reproduce the DESIGN sec.1 table | PASS | regression within 2% rel., classification within 0.002 abs.; seed picked agrees on 17/17 |

### Reproducibility against the DESIGN sec.1 reference table

Regression rows compare the **best of three seeds** (the canonical
`C.train_best` selection) against the reference `test` column; classification
rows compare the **seed-0** held-out accuracy, which is the canonical rule for
those cases. The annulus `pwl` reference sits at `G=4`, outside this sweep's
`G` grid, so it is listed as not measured rather than compared.

| task | arm | G | measured | DESIGN sec.1 | deviation | seed measured / ref | params measured / ref | status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus | cubic | 4 | 0.99333 | 0.99330 | 3.33e-05 | 0 / 0 | 192 / 192 | ok |
| e1-annulus | pwl | 4 |  | 0.99170 |  |  |  | not in sweep |
| cs1-barrier | cubic | 5 | 0.00454 | 0.00454 | 2.25e-04 | 1 / 1 | 135 / 135 | ok |
| cs1-barrier | pwl | 16 | 0.00624 | 0.00624 | 6.21e-04 | 0 / 0 | 255 / 255 | ok |
| cs1-ctrl | cubic | 5 | 0.00241 | 0.00241 | 1.80e-03 | 0 / 0 | 135 / 135 | ok |
| cs1-ctrl | pwl | 16 | 0.00157 | 0.00157 | 2.97e-03 | 0 / 0 | 255 / 255 | ok |
| cs2-toy | cubic | 5 | 0.00514 | 0.00514 | 1.74e-04 | 2 / 2 | 135 / 135 | ok |
| cs2-toy | pwl | 16 | 0.01360 | 0.01360 | 5.33e-05 | 0 / 0 | 255 / 255 | ok |
| cs3-lv | cubic | 5 | 0.00346 | 0.00346 | 8.30e-04 | 0 / 0 | 360 / 360 | ok |
| cs3-lv | pwl | 16 | 0.00610 | 0.00610 | 1.77e-04 | 2 / 2 | 680 / 680 | ok |
| cs4-feynman | cubic | 5 | 0.00400 | 0.00400 | 9.97e-04 | 1 / 1 | 135 / 135 | ok |
| cs4-feynman | pwl | 16 | 0.00619 | 0.00619 | 4.40e-04 | 1 / 1 | 255 / 255 | ok |
| cs4-feynman-22 | cubic | 5 | 0.00487 | 0.00487 | 6.34e-04 | 0 / 0 | 54 / 54 | ok |
| cs4-feynman-22 | pwl | 16 | 0.00634 | 0.00634 | 6.37e-04 | 2 / 2 | 102 / 102 | ok |
| cs5-moons | cubic | 5 | 1.00000 | 1.00000 | 0.00e+00 | 0 / 0 | 288 / 288 | ok |
| cs5-moons | pwl | 8 | 1.00000 | 1.00000 | 0.00e+00 | 0 / 0 | 288 / 288 | ok |
| cs5b-tab4 | cubic | 5 | 0.94333 | 0.94330 | 3.33e-05 | 0 / 0 | 378 / 378 | ok |
| cs5b-tab4 | pwl | 8 | 0.94000 | 0.94000 | 0.00e+00 | 0 / 0 | 378 / 378 | ok |

## Reading the table

- On the 6 regression tasks the tuned degree-1 arm costs a median
  **x2.83** in held-out RMSE against the cubic arm on 3-seed means
  (x1.99 if both arms use their best seed). The extremes are
  `cs1-ctrl` at x0.87 and `cs4-feynman-22` at
  x6.04.
- On the 3 classification tasks the cost in held-out accuracy is
  `e1-annulus` +0.83 pp, `cs5-moons` +0.00 pp, `cs5b-tab4` -0.22 pp
  (positive = cubic ahead), on 3-seed means.
- **Tuning matters.** The tuned `G` is
  5 on 4 task(s), 8 on 4 task(s), 16 on 1 task(s): it is
  not one value across the board,
  which is why the sweep is reported rather than one fixed grid. Panel (b) shows
  where the extra cells stop buying accuracy.
- **The gap is not a capacity gap.** The tuned `pwl` nets carry x0.67-
  x1.89 the cubic parameter count (mean x0.96):
  1 of 9 are the larger model and
  4 are **exactly parameter-matched**
  (`cs1-barrier`, `cs1-ctrl`, `cs2-toy`, `cs3-lv` -- a degree-1
  net at `G=8` has the same coefficient count as a degree-3 net at `G=5` plus its
  base weights). On those like-for-like rows the cubic arm wins
  3 of 4
  (`cs1-ctrl`
  goes the other way),
  so the gap is not explained by capacity. What the degree-1 arm buys is
  exactness: `mode="exact"` runs on it, and on the cubic arm it raises.
- **Where the pwl arm wins.** Regression:
  `cs1-ctrl` (x0.87);
  classification:
  `cs5b-tab4` (+0.22 pp).
  A lower-degree model on a finer grid is not uniformly worse, and the table
  says so rather than reporting only the average.
- The seed spread above is the honest counterweight: quoting only the best seed
  (the `cost (best seed)` column) makes the verifiable arm look
  better than the mean column, and both
  columns are printed so neither can be quoted alone.

## Figures

`results/figures/f_price_of_verifiability.pdf` / `.png`

- **(a)** grouped bars, one group per task: cubic (baseline 1) against the tuned
  `pwl` arm, plotted as the **relative degradation** `pwl / cubic` on the
  held-out score so tasks with different units share one axis; the raw held-out
  value (raw RMSE, or accuracy for `cls`) is printed on every bar and the tuned
  `G` inside the `pwl` bar.
- **(b)** held-out score vs `G` for the `pwl` arm, one line per task, each
  normalised to its own cubic baseline = 1, with **all three per-seed points
  scattered** at every `G` so the spread is visible and not only the mean.
  Tasks whose cubic baseline is exactly 0 have no defined ratio and are named in
  the panel title instead of being plotted.

## Wall clock and determinism

135 fits, 19.7 min total against a 27-min
budget (0 failures). All figures and tables re-render from
`results/e7_price.json` with `--render-only`, which measures nothing. Every RNG is
seeded by a literal (seeds {0,1,2}; the data seeds live in `common.py`), and
S3 above re-runs two fits to confirm bit-identical scores; the only fields that
change between runs are the timing fields and `meta.written`.
