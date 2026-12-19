# E22 -- a-posteriori validation of the final certificates in rigorous arithmetic

Every member behind Table 2 and the native alpha/beta-CROWN table is re-run with instrumentation in new code (`experiments/e22_validate.py`, `experiments/e22_rigor.py`); the float64 run supplies slopes, splits, multipliers and LP duals as hints, and each final certificate is re-established in outward-rounded interval arithmetic on the exact network (rational knots and coefficients, cardinal B-spline pieces, zero tails, a rigorous SiLU). LP bounds are Neumaier--Shcherbina safe bounds from the HiGHS dual; region stars dropped as empty need a rigorous Farkas certificate. MILP and PWA-MILP verdicts are validated through an independent rigorous certificate of the same query.

Versions: {'python': '3.10.11', 'numpy': '2.2.6', 'scipy': '1.15.3', 'python_flint': '0.9.0'}. Rows: 34680 (<= 30 inputs), 267 (784-input sample). Errors: 0.

## Registered checks

| id | check | passed | detail |
|---|---|---|---|
| V1 | sup|silu'| < 1.1 and sup|silu''| < 0.501 proved on R by arb branch and bound (constants of the rigorous enclosures) | True | {"detail": {"silu_d1": {"bound": 1.1, "proved": true, "boxes": 541, "interval": [-60.0, 60.0]}, "silu_d2": {"bound": 0.501, "proved": true, "boxes": 161, "interval": [-60.0, 60.0]}}} |
| V2 | the rigorous forward pass encloses the float64 forward pass of every benchmark network (1,000 points per network for <= 30 inputs, 50 at 784 inputs, on and beyond the query boxes) | True | {"n_points": 22200, "n_outside": 0, "max_enclosure_width": 3.404636572668096e-10, "max_float_piece_minus_exact": 2.1827872842550278e-11} |
| V3 | reproduction: the re-run float64 verdict of every member equals the recorded E15/E19 verdict on every query | True | {"n_compared": 23322, "n_verdict_diff": 0, "diffs": [], "max_abs_bound_diff": 0.0, "note": "float re-run of IBP/CROWN/alpha/beta (the star float run is not repeated; its reproduction is E15 G6)"} |
| V4 | every recorded ROBUST/PROVED verdict and every certified enclosure of the members re-certified here is validated by the rigorous bound | True | {"n_fail": 0, "fails": []} |
| V5 | no validated lower bound exceeds the rigorously evaluated attack/sample value (rigorous soundness sanity check) | True | {"n_violations": 0, "violations": []} |
| V6 | every pooled counterexample of Table 2 re-executes as a violation in interval arithmetic | True | {"n_pooled_rec": 540, "n_confirmed_r": 540, "unconfirmed": []} |
| V7 | the float64 bound never exceeds the validated bound by more than 1e-9 (float optimism beyond rounding) | False | {"cells": [{"member": "star-hybrid", "group": "uci", "arm": "cubic", "scope": "<=30", "max_float_opt": 0.08829514492034463}, {"member": "star-approx", "group": "uci", "arm": "cubic", "scope": "<=30", "max_float_opt": 0.07391001498538152}]} |
| V8 | every region star dropped as empty by the float run has a rigorous Farkas emptiness certificate (else it is kept and propagated) | True | {"region_float_empty": 0, "region_proved_empty": 0, "region_unproved_empty": 0, "region_unreached": 0, "lp": {"n_lp": 3219747.0, "n_ns": 2957622.0, "n_box_fallback": 343972.0, "n_lp_fail": 13.0, "n_infeasible": 253.0, "n_farkas_ok": 0.0, "n_farkas_fail": 253.0, "max_ns_gap": 13.950910938355435}} |
| V9 | MILP / PWA-MILP proofs: each has an independent validated certificate of the same query | True | {"n_without": 0, "cases": []} |

## Audit: acceptance rules, tolerances and where rounding enters

| item | rule | file:line |
|---|---|---|
| Robust verdict, star-set modes | ROBUST iff the minimum over output stars and rival classes of the HiGHS LP value is > 0 (strict, no tolerance) | `kanverify/verify.py:139` |
| Robust verdict, IBP / CROWN / alpha / PWA-MILP (E13/E15/E19) | ROBUST iff float bound > 0 (strict, no tolerance) | `experiments/e15_matrix.py:162; e13_crown.py:252; e19_native_crown.py:99` |
| Robust verdict, exact MILP | ROBUST iff the HiGHS MIP dual bound > 0 for every rival class | `experiments/e15_matrix.py:244` |
| beta-CROWN leaf closure | objective closed iff certified float bound > 0 (strict rules) or >= 0 (non-strict rules); an empty IBP-intersect-split hidden box closes the leaf as infeasible (float comparison) | `experiments/beta_crown_member.py:179; alpha_crown_member.py:272` |
| Box properties | P1 sup y < thr and R2 inf S0 > thr strict; P2 inf y > thr strict; P3/V1 |y| <= thr non-strict; R1 S in T non-strict; Q1 enclosure reported, no verdict | `experiments/e15_matrix.py:340-362` |
| Falsified | a candidate counts only if net.predict (float argmax) differs from the label, i.e. a float margin <= 0 (ties count) | `experiments/e15_matrix.py:132; kanverify/kan.py:154` |
| Lipschitz sampling | n = clip(ceil(L (u-l) / (2 tol)), 8, 8192) samples, tol = 1e-10; margin L (u-l) / (2n) added in float64; the clip binds on wide intervals, so the margin is then up to ~1e-4 | `kanverify/relax.py:89-114` |
| SiLU Lipschitz constant | SILU_LIP = 1.1 (> sup|silu'| ~ 1.09984), asserted, not proved | `kanverify/relax.py:63` |
| Per-cell power basis | Vandermonde solve at Chebyshev nodes, accepted if the relative residual at check points <= 1e-8; the residual is not added to any bound | `kanverify/spline.py:98-158` |
| Exact affine short-circuit | a degree-1 no-base edge on one piece uses the float coefficients with zero margin (off_lo == off_hi bit for bit) | `kanverify/reach.py:139; kanverify/relax.py:171` |
| Knot-boundary snapping | a split constraint within 1e-12 of the star's own bound is dropped and the relaxation range falls back to the star bound | `kanverify/reach.py:61, 229-243` |
| Region emptiness | a region star is dropped iff HiGHS reports the LP infeasible (status 2, model status Infeasible); no Farkas certificate | `kanverify/reach.py:248; kanverify/star.py:132; lpstatus.py:82` |
| LP solver | scipy linprog(method='highs', presolve=True), HiGHS default tolerances (primal/dual feasibility 1e-7); the LP value is used as the bound with no safe-bound correction | `kanverify/star.py:37, 117-121` |
| MILP solver | scipy milp (HiGHS) defaults: mip_rel_gap 1e-4, mip_feasibility_tolerance 1e-6; big-M encoding with SLACK 1e-6 and BIG_Y 1e4; box properties widened by 1e-12 | `experiments/e6_milp.py:77-78, 256; e15_matrix.py:86` |
| PWA-MILP | node limit 1,000 (10-30 inputs) or 60 s; a capped solve reports the HiGHS dual bound; per-edge errors by certified_range | `experiments/e15_matrix.py:83-84, 136-155; e10_competitors.py:310` |
| alpha/beta-CROWN | slopes optimised in PyTorch float64 on 48-point grids (heuristic only); the reported bound recomputes every offset by certified_range; beta >= 0 projected | `experiments/alpha_crown_member.py:74, 380-424` |
| beta-CROWN branching | knot split point must lie 1e-9*w inside the range; ranges narrower than 1e-12 are not split | `experiments/beta_crown_member.py:66, 201-211` |
| Floating point in the bounds | every sum, product, Horner evaluation, exp and the margin itself is round-to-nearest float64; no directed rounding | `kanverify/relax.py:52-54 (documented)` |

## Validation per member and row

validated / proved (float), smallest validated margin (robustness), largest |float - validated|, largest float optimism (float - validated; > 0 means the float bound was tighter than the rigorous one), newly proved by the rigorous run, seconds (validation / recorded float).

| row | regime | scope | member | validated/proved | n | min valid margin | max abs diff | max float opt. | new | secs val/float |
|---|---|---|---|---|---|---|---|---|---|---|
| Annulus | cubic | <=30 | alpha-crown | 444/444 | 660 | 3.86e-01 | 2.28e-01 | -1.39e-03 | 0 | 75/59 |
| Annulus | cubic | <=30 | bab-beta-crown | 451/451 | 660 | 3.11e-03 | 1.92e-01 | -1.39e-03 | 0 | 58/45 |
| Annulus | cubic | <=30 | crown-best | 423/423 | 660 | 2.64e-02 | 2.14e-01 | -1.44e-03 | 0 | 34/12 |
| Annulus | cubic | <=30 | crown-elide | 423/423 | 660 | 2.64e-02 | 2.14e-01 | -1.44e-03 | 0 | 34/12 |
| Annulus | cubic | <=30 | crown | 423/423 | 660 | 2.62e-02 | 2.15e-01 | -1.45e-03 | 0 | 34/9 |
| Annulus | cubic | <=30 | ibp-elide | 408/408 | 660 | 3.30e-01 | 2.12e-01 | -9.92e-04 | 0 | 29/12 |
| Annulus | cubic | <=30 | star-approx | 435/435 | 660 | 2.25e-01 | 2.45e-01 | -1.35e-03 | 0 | 40/22 |
| Annulus | cubic | <=30 | star-hybrid | 450/450 | 660 | 2.70e-01 | 8.70e-02 | -6.09e-04 | 0 | 1607/1054 |
| Annulus | pwl | <=30 | alpha-crown | 378/378 | 660 | 8.17e-02 | 3.90e-02 | 1.34e-12 | 0 | 60/51 |
| Annulus | pwl | <=30 | bab-beta-crown | 440/440 | 660 | 1.17e-02 | 2.09e-02 | 1.03e-12 | 0 | 136/129 |
| Annulus | pwl | <=30 | crown-best | 323/323 | 660 | 6.97e-02 | 3.23e-02 | 1.51e-12 | 0 | 9/6 |
| Annulus | pwl | <=30 | crown-elide | 323/323 | 660 | 6.97e-02 | 3.23e-02 | 1.51e-12 | 0 | 9/6 |
| Annulus | pwl | <=30 | crown | 322/322 | 660 | 6.97e-02 | 3.23e-02 | 1.54e-12 | 0 | 9/4 |
| Annulus | pwl | <=30 | ibp-elide | 251/251 | 660 | 1.76e-02 | 2.93e-02 | 4.79e-13 | 0 | 7/6 |
| Annulus | pwl | <=30 | star-approx | 349/349 | 660 | 6.97e-02 | 3.15e-02 | 1.55e-12 | 0 | 20/16 |
| Annulus | pwl | <=30 | star-exact | 440/440 | 660 | 1.46e-01 | 2.41e-12 | 2.41e-12 | 0 | 374/286 |
| Two-moons | cubic | <=30 | alpha-crown | 490/490 | 500 | 1.22e-01 | 4.95e-02 | -6.13e-04 | 0 | 62/47 |
| Two-moons | cubic | <=30 | bab-beta-crown | 491/491 | 500 | 1.22e-01 | 4.95e-02 | -6.13e-04 | 0 | 64/43 |
| Two-moons | cubic | <=30 | crown-best | 487/487 | 500 | 1.32e-01 | 4.74e-02 | -6.13e-04 | 0 | 34/14 |
| Two-moons | cubic | <=30 | crown-elide | 487/487 | 500 | 1.32e-01 | 4.74e-02 | -6.13e-04 | 0 | 34/14 |
| Two-moons | cubic | <=30 | crown | 487/487 | 500 | 1.26e-01 | 4.74e-02 | -6.17e-04 | 0 | 34/10 |
| Two-moons | cubic | <=30 | ibp-elide | 483/483 | 500 | 8.63e-02 | 3.56e-02 | -4.92e-04 | 0 | 28/13 |
| Two-moons | cubic | <=30 | star-approx | 489/489 | 500 | 5.37e-02 | 4.81e-02 | -5.68e-04 | 0 | 39/24 |
| Two-moons | cubic | <=30 | star-hybrid | 491/491 | 500 | 1.42e-01 | 2.03e-02 | -2.96e-04 | 0 | 444/322 |
| Two-moons | pwl | <=30 | alpha-crown | 489/489 | 500 | 5.57e-01 | 1.51e-02 | 1.09e-12 | 0 | 45/38 |
| Two-moons | pwl | <=30 | bab-beta-crown | 495/495 | 500 | 2.18e-02 | 1.51e-02 | 1.09e-12 | 0 | 48/41 |
| Two-moons | pwl | <=30 | crown-best | 439/439 | 500 | 1.55e-01 | 1.68e-02 | 1.34e-12 | 0 | 8/6 |
| Two-moons | pwl | <=30 | crown-elide | 439/439 | 500 | 1.55e-01 | 1.68e-02 | 1.35e-12 | 0 | 8/6 |
| Two-moons | pwl | <=30 | crown | 438/438 | 500 | 1.37e-01 | 1.69e-02 | 1.34e-12 | 0 | 8/5 |
| Two-moons | pwl | <=30 | ibp-elide | 424/424 | 500 | 3.12e-02 | 9.65e-03 | 3.20e-13 | 2 | 6/6 |
| Two-moons | pwl | <=30 | star-approx | 471/471 | 500 | 5.28e-02 | 1.34e-02 | 1.09e-12 | 0 | 19/17 |
| Two-moons | pwl | <=30 | star-exact | 495/495 | 500 | 2.37e-01 | 2.15e-12 | 2.15e-12 | 0 | 482/401 |
| Gaussian-4 | cubic | <=30 | alpha-crown | 115/115 | 120 | 6.46e-01 | 1.03e-02 | -6.54e-04 | 0 | 19/14 |
| Gaussian-4 | cubic | <=30 | bab-beta-crown | 115/115 | 120 | 6.46e-01 | 1.03e-02 | -6.54e-04 | 0 | 20/12 |
| Gaussian-4 | cubic | <=30 | crown-best | 115/115 | 120 | 5.59e-01 | 1.11e-02 | -7.68e-04 | 0 | 9/4 |
| Gaussian-4 | cubic | <=30 | crown-elide | 115/115 | 120 | 5.59e-01 | 1.11e-02 | -7.68e-04 | 0 | 9/4 |
| Gaussian-4 | cubic | <=30 | crown | 115/115 | 120 | 5.59e-01 | 1.12e-02 | -7.70e-04 | 0 | 9/3 |
| Gaussian-4 | cubic | <=30 | ibp-elide | 114/114 | 120 | 1.31e-01 | 8.50e-03 | -5.21e-04 | 0 | 8/4 |
| Gaussian-4 | cubic | <=30 | star-approx | 115/115 | 120 | 5.85e-01 | 1.02e-02 | -7.35e-04 | 0 | 11/7 |
| Gaussian-4 | cubic | <=30 | star-hybrid | 115/115 | 120 | 6.14e-01 | 9.24e-03 | -5.32e-04 | 0 | 30/24 |
| Gaussian-4 | pwl | <=30 | alpha-crown | 116/116 | 120 | 3.07e-02 | 3.35e-03 | 8.60e-13 | 0 | 11/10 |
| Gaussian-4 | pwl | <=30 | bab-beta-crown | 116/116 | 120 | 3.07e-02 | 3.35e-03 | 8.60e-13 | 0 | 11/9 |
| Gaussian-4 | pwl | <=30 | crown-best | 115/115 | 120 | 1.05e-01 | 3.80e-03 | 1.13e-12 | 0 | 1/1 |
| Gaussian-4 | pwl | <=30 | crown-elide | 115/115 | 120 | 1.05e-01 | 3.80e-03 | 1.13e-12 | 0 | 1/1 |
| Gaussian-4 | pwl | <=30 | crown | 115/115 | 120 | 1.01e-02 | 3.88e-03 | 1.12e-12 | 0 | 1/1 |
| Gaussian-4 | pwl | <=30 | ibp-elide | 112/112 | 120 | 5.87e-02 | 2.16e-03 | 3.41e-13 | 0 | 1/1 |
| Gaussian-4 | pwl | <=30 | star-approx | 115/115 | 120 | 1.01e-02 | 3.73e-03 | 9.98e-13 | 0 | 4/3 |
| Gaussian-4 | pwl | <=30 | star-exact | 116/116 | 120 | 1.30e-01 | 2.85e-12 | 2.85e-12 | 0 | 21/17 |
| UCI x3 | cubic | <=30 | alpha-crown | 458/458 | 480 | 1.66e-02 | 1.06e-02 | -3.57e-04 | 0 | 197/151 |
| UCI x3 | cubic | <=30 | bab-beta-crown | 462/462 | 480 | 2.20e-03 | 1.06e-02 | -3.57e-04 | 0 | 217/119 |
| UCI x3 | cubic | <=30 | crown-best | 455/455 | 480 | 1.41e-03 | 1.12e-02 | -3.63e-04 | 0 | 93/42 |
| UCI x3 | cubic | <=30 | crown-elide | 455/455 | 480 | 1.41e-03 | 1.12e-02 | -3.63e-04 | 0 | 93/42 |
| UCI x3 | cubic | <=30 | crown | 452/452 | 480 | 3.74e-03 | 1.11e-02 | -3.74e-04 | 1 | 93/37 |
| UCI x3 | cubic | <=30 | ibp-elide | 431/431 | 480 | 1.42e-02 | 9.94e-03 | -2.80e-04 | 0 | 83/42 |
| UCI x3 | cubic | <=30 | star-approx | 454/454 | 480 | 6.83e-03 | 7.39e-02 | 7.39e-02 | 1 | 140/83 |
| UCI x3 | cubic | <=30 | star-hybrid | 456/456 | 480 | 2.95e-02 | 8.83e-02 | 8.83e-02 | 1 | 873/616 |
| UCI x3 | pwl | <=30 | alpha-crown | 410/410 | 480 | 6.73e-03 | 5.46e-03 | 9.24e-13 | 0 | 64/61 |
| UCI x3 | pwl | <=30 | bab-beta-crown | 422/422 | 480 | 6.03e-03 | 5.46e-03 | 9.24e-13 | 0 | 66/54 |
| UCI x3 | pwl | <=30 | crown-best | 393/393 | 480 | 2.51e-02 | 8.67e-03 | 1.44e-12 | 0 | 9/7 |
| UCI x3 | pwl | <=30 | crown-elide | 393/393 | 480 | 2.51e-02 | 8.67e-03 | 1.44e-12 | 0 | 9/7 |
| UCI x3 | pwl | <=30 | crown | 378/378 | 480 | 4.08e-03 | 8.88e-03 | 1.47e-12 | 1 | 9/5 |
| UCI x3 | pwl | <=30 | ibp-elide | 369/369 | 480 | 4.52e-02 | 7.20e-03 | 4.37e-13 | 0 | 6/6 |
| UCI x3 | pwl | <=30 | star-approx | 398/398 | 480 | 4.08e-03 | 8.84e-03 | 1.82e-12 | 0 | 47/42 |
| UCI x3 | pwl | <=30 | star-exact | 422/422 | 480 | 9.81e-02 | 4.35e-11 | 4.35e-11 | 0 | 743/720 |
| MNIST | cubic | 784 | alpha-crown | 7/7 | 10 | 8.74e-01 | 6.16e-03 | -6.46e-04 | 0 | 73/66 |
| MNIST | cubic | 784 | bab-beta-crown | 7/7 | 10 | 8.74e-01 | 2.60e-03 | -6.46e-04 | 0 | 52/53 |
| MNIST | cubic | 784 | crown-best | 7/7 | 10 | 7.57e-01 | 8.98e-03 | -8.96e-04 | 0 | 132/95 |
| MNIST | cubic | 784 | crown-elide | 7/7 | 10 | 7.57e-01 | 8.98e-03 | -8.96e-04 | 0 | 132/95 |
| MNIST | cubic | 784 | crown | 7/7 | 10 | 7.25e-01 | 9.63e-03 | -9.49e-04 | 0 | 132/52 |
| MNIST | cubic | 784 | ibp-elide | 7/7 | 10 | 8.74e-01 | 7.35e-03 | -7.14e-04 | 0 | 99/94 |
| MNIST | cubic | 784 | star-approx | 7/7 | 10 | 8.30e-01 | 7.99e-03 | -7.76e-04 | 0 | 68/33 |
| MNIST | pwl | 784 | alpha-crown | 5/5 | 10 | 8.68e-01 | 3.18e-04 | -4.95e-07 | 0 | 6/17 |
| MNIST | pwl | 784 | bab-beta-crown | 5/5 | 10 | 8.68e-01 | 3.33e-05 | -4.95e-07 | 0 | 4/10 |
| MNIST | pwl | 784 | crown-best | 5/5 | 10 | 8.66e-01 | 5.52e-04 | -6.55e-07 | 0 | 2/1 |
| MNIST | pwl | 784 | crown-elide | 5/5 | 10 | 8.66e-01 | 5.52e-04 | -6.55e-07 | 0 | 2/1 |
| MNIST | pwl | 784 | crown | 5/5 | 10 | 8.43e-01 | 6.00e-04 | -6.55e-07 | 0 | 2/0 |
| MNIST | pwl | 784 | ibp-elide | 5/5 | 10 | 8.68e-01 | 4.21e-04 | -3.81e-07 | 0 | 1/1 |
| MNIST | pwl | 784 | star-approx | 5/5 | 10 | 8.49e-01 | 4.68e-04 | -3.81e-07 | 0 | 1/2 |
| Fashion-MNIST | cubic | 784 | alpha-crown | 7/7 | 10 | 1.46e-01 | 9.56e-03 | -6.36e-04 | 0 | 40/64 |
| Fashion-MNIST | cubic | 784 | bab-beta-crown | 7/7 | 10 | 1.46e-01 | 3.81e-03 | -6.36e-04 | 0 | 32/48 |
| Fashion-MNIST | cubic | 784 | crown-best | 7/7 | 10 | 9.43e-02 | 1.35e-02 | -9.05e-04 | 0 | 97/84 |
| Fashion-MNIST | cubic | 784 | crown-elide | 7/7 | 10 | 9.43e-02 | 1.35e-02 | -9.05e-04 | 0 | 97/84 |
| Fashion-MNIST | cubic | 784 | crown | 7/7 | 10 | 5.28e-02 | 1.43e-02 | -9.86e-04 | 0 | 97/44 |
| Fashion-MNIST | cubic | 784 | ibp-elide | 7/7 | 10 | 1.46e-01 | 1.08e-02 | -6.82e-04 | 0 | 74/82 |
| Fashion-MNIST | cubic | 784 | star-approx | 7/7 | 10 | 1.26e-01 | 1.16e-02 | -7.71e-04 | 0 | 51/35 |
| MNIST, depth 2 | cubic | 784 | alpha-crown | 1/1 | 1 | 5.56e+00 | 1.30e-03 | -1.30e-03 | 0 | 51/133 |
| MNIST, depth 2 | cubic | 784 | bab-beta-crown | 1/1 | 1 | 5.56e+00 | 1.30e-03 | -1.30e-03 | 0 | 49/126 |
| MNIST, depth 2 | cubic | 784 | crown-best | 4/4 | 5 | 4.80e-01 | 7.15e-03 | -1.73e-03 | 0 | 44/54 |
| MNIST, depth 2 | cubic | 784 | crown-elide | 4/4 | 5 | 4.80e-01 | 7.15e-03 | -1.73e-03 | 0 | 44/54 |
| MNIST, depth 2 | cubic | 784 | crown | 4/4 | 5 | 4.73e-01 | 7.50e-03 | -1.80e-03 | 0 | 44/53 |
| MNIST, depth 2 | cubic | 784 | ibp-elide | 2/2 | 5 | 4.81e+00 | 6.32e-03 | -1.49e-03 | 0 | 42/53 |
| CS1 barrier | cubic | <=30 | alpha-crown | 129/129 | 129 | 6.40e-03 | 9.18e-03 | -6.62e-05 | 0 | 15/13 |
| CS1 barrier | cubic | <=30 | bab-beta-crown | 129/129 | 129 | 6.40e-03 | 9.18e-03 | -6.62e-05 | 0 | 31/25 |
| CS1 barrier | cubic | <=30 | crown | 129/129 | 129 | 5.44e-03 | 9.23e-03 | -7.67e-05 | 0 | 4/1 |
| CS1 barrier | cubic | <=30 | ibp | 122/122 | 129 | 1.60e-03 | 8.38e-03 | -5.55e-05 | 0 | 3/1 |
| CS1 barrier | cubic | <=30 | star-approx | 129/129 | 129 | 5.54e-03 | 8.88e-03 | -5.98e-05 | 0 | 6/3 |
| CS1 barrier | cubic | <=30 | star-hybrid | 129/129 | 129 | 6.54e-03 | 3.24e-03 | -1.41e-05 | 0 | 30/18 |
| CS1 barrier | pwl | <=30 | alpha-crown | 128/128 | 129 | 6.47e-03 | 2.86e-03 | -4.51e-06 | 0 | 12/12 |
| CS1 barrier | pwl | <=30 | bab-beta-crown | 129/129 | 129 | 2.24e-03 | 2.86e-03 | -4.51e-06 | 0 | 24/22 |
| CS1 barrier | pwl | <=30 | crown | 127/127 | 129 | 1.61e-02 | 2.69e-03 | -4.69e-06 | 0 | 1/1 |
| CS1 barrier | pwl | <=30 | ibp | 123/123 | 129 | 6.82e-04 | 2.07e-03 | -3.40e-06 | 0 | 1/1 |
| CS1 barrier | pwl | <=30 | star-approx | 128/128 | 129 | 3.62e-03 | 2.42e-03 | -4.37e-06 | 0 | 3/3 |
| CS1 barrier | pwl | <=30 | star-exact | 129/129 | 129 | 1.07e-02 | 1.37e-12 | 1.37e-12 | 0 | 234/172 |
| CS2 enclosure | cubic | <=30 | alpha-crown | 36/36 | 36 | - | 4.48e-03 | -6.19e-04 | 0 | 4/4 |
| CS2 enclosure | cubic | <=30 | bab-beta-crown | 36/36 | 36 | - | 2.25e-03 | -1.03e-05 | 0 | 74/49 |
| CS2 enclosure | cubic | <=30 | crown | 36/36 | 36 | - | 4.26e-03 | -6.12e-04 | 0 | 1/0 |
| CS2 enclosure | cubic | <=30 | ibp | 36/36 | 36 | - | 4.34e-03 | -4.60e-04 | 0 | 1/0 |
| CS2 enclosure | cubic | <=30 | star-approx | 36/36 | 36 | - | 4.40e-03 | -5.62e-04 | 0 | 2/1 |
| CS2 enclosure | cubic | <=30 | star-hybrid | 36/36 | 36 | - | 1.30e-03 | -2.31e-05 | 0 | 24/13 |
| CS2 enclosure | pwl | <=30 | alpha-crown | 36/36 | 36 | - | 1.58e-03 | -8.57e-05 | 0 | 4/4 |
| CS2 enclosure | pwl | <=30 | bab-beta-crown | 36/36 | 36 | - | 1.96e-04 | 1.24e-13 | 0 | 612/579 |
| CS2 enclosure | pwl | <=30 | crown | 36/36 | 36 | - | 1.93e-03 | -7.85e-05 | 0 | 1/0 |
| CS2 enclosure | pwl | <=30 | ibp | 36/36 | 36 | - | 1.41e-03 | -5.38e-05 | 0 | 0/0 |
| CS2 enclosure | pwl | <=30 | star-approx | 36/36 | 36 | - | 1.41e-03 | -5.35e-05 | 0 | 1/1 |
| CS2 enclosure | pwl | <=30 | star-exact | 36/36 | 36 | - | 1.82e-13 | 1.82e-13 | 0 | 194/135 |
| CS3 Euler step | cubic | <=30 | alpha-crown | 21/21 | 21 | 3.10e-02 | 1.23e-05 | -5.06e-06 | 0 | 3/3 |
| CS3 Euler step | cubic | <=30 | bab-beta-crown | 21/21 | 21 | 3.10e-02 | 1.23e-05 | -5.06e-06 | 0 | 6/5 |
| CS3 Euler step | cubic | <=30 | crown | 21/21 | 21 | 2.68e-02 | 1.23e-05 | -5.04e-06 | 0 | 2/1 |
| CS3 Euler step | cubic | <=30 | ibp | 21/21 | 21 | 2.35e-02 | 1.10e-05 | -4.30e-06 | 0 | 1/1 |
| CS3 Euler step | cubic | <=30 | star-approx | 21/21 | 21 | 3.08e-02 | 1.21e-05 | -4.95e-06 | 0 | 2/1 |
| CS3 Euler step | cubic | <=30 | star-hybrid | 21/21 | 21 | 3.08e-02 | 7.70e-06 | -4.57e-07 | 0 | 10/6 |
| CS3 Euler step | pwl | <=30 | alpha-crown | 21/21 | 21 | 3.11e-02 | 4.08e-06 | -3.12e-07 | 0 | 2/2 |
| CS3 Euler step | pwl | <=30 | bab-beta-crown | 21/21 | 21 | 3.11e-02 | 4.08e-06 | -3.12e-07 | 0 | 4/3 |
| CS3 Euler step | pwl | <=30 | crown | 21/21 | 21 | 2.67e-02 | 3.93e-06 | -2.50e-07 | 0 | 0/0 |
| CS3 Euler step | pwl | <=30 | ibp | 21/21 | 21 | 2.57e-02 | 2.17e-06 | -1.62e-07 | 0 | 0/0 |
| CS3 Euler step | pwl | <=30 | star-approx | 21/21 | 21 | 3.08e-02 | 3.99e-06 | -2.50e-07 | 0 | 1/1 |
| CS3 Euler step | pwl | <=30 | star-exact | 21/21 | 21 | 3.11e-02 | 1.04e-14 | 1.04e-14 | 0 | 63/57 |
| CS4 range | cubic | <=30 | alpha-crown | 64/64 | 64 | 7.56e-03 | 1.48e-03 | -1.66e-04 | 0 | 9/6 |
| CS4 range | cubic | <=30 | bab-beta-crown | 64/64 | 64 | 7.56e-03 | 1.48e-03 | -1.66e-04 | 0 | 17/13 |
| CS4 range | cubic | <=30 | crown | 60/60 | 64 | 2.27e-02 | 1.49e-03 | -2.00e-04 | 0 | 2/1 |
| CS4 range | cubic | <=30 | ibp | 57/57 | 64 | 1.75e-02 | 1.38e-03 | -1.46e-04 | 0 | 2/1 |
| CS4 range | cubic | <=30 | star-approx | 61/61 | 64 | 4.13e-03 | 1.43e-03 | -1.57e-04 | 0 | 3/2 |
| CS4 range | cubic | <=30 | star-hybrid | 64/64 | 64 | 1.20e-02 | 3.19e-04 | -1.82e-05 | 0 | 26/14 |
| CS4 range | pwl | <=30 | alpha-crown | 64/64 | 64 | 2.09e-02 | 2.50e-04 | -2.79e-05 | 0 | 7/6 |
| CS4 range | pwl | <=30 | bab-beta-crown | 64/64 | 64 | 2.09e-02 | 2.50e-04 | -2.79e-05 | 0 | 14/14 |
| CS4 range | pwl | <=30 | crown | 63/63 | 64 | 2.78e-03 | 2.39e-04 | -3.66e-05 | 0 | 1/1 |
| CS4 range | pwl | <=30 | ibp | 64/64 | 64 | 1.30e-02 | 2.56e-04 | -1.95e-05 | 0 | 0/1 |
| CS4 range | pwl | <=30 | star-approx | 64/64 | 64 | 1.49e-02 | 2.43e-04 | -2.15e-05 | 0 | 2/1 |
| CS4 range | pwl | <=30 | star-exact | 64/64 | 64 | 2.11e-02 | 1.65e-13 | 1.65e-13 | 0 | 198/132 |

## MILP and PWA-MILP through an independent rigorous certificate

| row | regime | member | validated/proved | n | corrected enclosures |
|---|---|---|---|---|---|
| Annulus | cubic | pwa-milp-K4 | 441/441 | 660 | 0 |
| Two-moons | cubic | pwa-milp-K4 | 491/491 | 500 | 0 |
| UCI x3 | cubic | pwa-milp-K4 | 442/442 | 480 | 0 |
| Gaussian-4 | cubic | pwa-milp-K4 | 115/115 | 120 | 0 |
| Annulus | pwl | exact-milp | 440/440 | 660 | 0 |
| CS1 barrier | pwl | exact-milp | 129/129 | 129 | 4 |
| CS1 barrier | cubic | pwa-milp-K4 | 129/129 | 129 | 0 |
| CS2 enclosure | pwl | exact-milp | 35/36 | 36 | 1 |
| CS2 enclosure | cubic | pwa-milp-K4 | 36/36 | 36 | 0 |
| CS3 Euler step | pwl | exact-milp | 21/21 | 21 | 1 |
| CS3 Euler step | cubic | pwa-milp-K4 | 21/21 | 21 | 0 |
| CS4 range | pwl | exact-milp | 64/64 | 64 | 1 |
| CS4 range | cubic | pwa-milp-K4 | 64/64 | 64 | 0 |
| Two-moons | pwl | exact-milp | 495/495 | 500 | 0 |
| Gaussian-4 | pwl | exact-milp | 116/116 | 120 | 0 |
| UCI x3 | pwl | exact-milp | 422/422 | 480 | 0 |

## Table 2 under validated mode

Each entry: validated (float). For 784-input rows the counts are on the validated sample (n stated). CS2: mean width ratio validated (recorded).


**degree 1, no base**

| task | # | F val (rec) | exact | approx | IBP | CROWN(beta) | MILP |
|---|---|---|---|---|---|---|---|
| Annulus | 660 | 220 (220) | 440 (440) | 349 (349) | 251 (251) | 440 (440) | 440 (440) |
| Two-moons | 500 | 5 (5) | 495 (495) | 471 (471) | 424 (424) +2 | 495 (495) | 495 (495) |
| Gaussian-4 | 120 | 4 (4) | 116 (116) | 115 (115) | 112 (112) | 116 (116) | 116 (116) |
| UCI x3 | 480 | 58 (58) | 422 (422) | 398 (398) | 369 (369) | 422 (422) | 422 (422) |
| MNIST | 10 | 5 (5) | x | 5 (5) | 5 (5) | 5 (5) | x |
| CS1 barrier | 129 | - | 129 (129) | 128 (128) | 123 (123) | 129 (129) | 129 (129) |
| CS2 enclosure | 36 | - | 1.00 (1.00) | 1.21 (1.21) | 1.27 (1.27) | 1.00 (1.00) | 35/36 contain (1 corrected) |
| CS3 Euler step | 21 | - | 21 (21) | 21 (21) | 21 (21) | 21 (21) | 21 (21) |
| CS4 range | 64 | - | 64 (64) | 64 (64) | 64 (64) | 64 (64) | 64 (64) |

**degree 3 + SiLU**

| task | # | F val (rec) | hybrid | approx | IBP | CROWN(beta) | PWA-MILP |
|---|---|---|---|---|---|---|---|
| Annulus | 660 | 209 (209) | 450 (450) | 435 (435) | 408 (408) | 451 (451) | 441 (441) |
| Two-moons | 500 | 9 (9) | 491 (491) | 489 (489) | 483 (483) | 491 (491) | 491 (491) |
| Gaussian-4 | 120 | 5 (5) | 115 (115) | 115 (115) | 114 (114) | 115 (115) | 115 (115) |
| UCI x3 | 480 | 18 (18) | 456 (456) +1 | 454 (454) +1 | 431 (431) | 462 (462) | 442 (442) |
| MNIST | 10 | 3 (3) | x | 7 (7) | 7 (7) | 7 (7) | x |
| Fashion-MNIST | 10 | 3 (3) | x | 7 (7) | 7 (7) | 7 (7) | x |
| MNIST, depth 2 | 1 | 1 (1) | x | x | 2 (2) | 1 (1) | x |
| CS1 barrier | 129 | - | 129 (129) | 129 (129) | 122 (122) | 129 (129) | 129 (129) |
| CS2 enclosure | 36 | - | 1.07 (1.07) | 1.12 (1.13) | 1.55 (1.55) | 1.00 (1.00) | 36/36 contain (0 corrected) |
| CS3 Euler step | 21 | - | 21 (21) | 21 (21) | 21 (21) | 21 (21) | 21 (21) |
| CS4 range | 64 | - | 64 (64) | 61 (61) | 57 (57) | 64 (64) | 64 (64) |

## Native CROWN table under validated mode

| task | regime | CROWN | alpha-CROWN | beta-CROWN |
|---|---|---|---|---|
| Annulus | pwl | 323/323 of 660 | 378/378 of 660 | 440/440 of 660 |
| Annulus | cubic | 423/423 of 660 | 444/444 of 660 | 451/451 of 660 |
| Two-moons | pwl | 439/439 of 500 | 489/489 of 500 | 495/495 of 500 |
| Two-moons | cubic | 487/487 of 500 | 490/490 of 500 | 491/491 of 500 |
| Gaussian-4 | pwl | 115/115 of 120 | 116/116 of 120 | 116/116 of 120 |
| Gaussian-4 | cubic | 115/115 of 120 | 115/115 of 120 | 115/115 of 120 |
| UCI x3 | pwl | 393/393 of 480 | 410/410 of 480 | 422/422 of 480 |
| UCI x3 | cubic | 455/455 of 480 | 458/458 of 480 | 462/462 of 480 |
| MNIST | pwl | 5/5 of 10 | 5/5 of 10 | 5/5 of 10 |
| MNIST | cubic | 7/7 of 10 | 7/7 of 10 | 7/7 of 10 |
| Fashion-MNIST | cubic | 7/7 of 10 | 7/7 of 10 | 7/7 of 10 |
| MNIST, depth 2 | cubic | 4/4 of 5 | 1/1 of 1 | 1/1 of 1 |
| CS1 barrier | pwl | 127/127 of 129 | 128/128 of 129 | 129/129 of 129 |
| CS1 barrier | cubic | 129/129 of 129 | 129/129 of 129 | 129/129 of 129 |
| CS2 enclosure | pwl | 36/36 of 36 | 36/36 of 36 | 36/36 of 36 |
| CS2 enclosure | cubic | 36/36 of 36 | 36/36 of 36 | 36/36 of 36 |
| CS3 Euler step | pwl | 21/21 of 21 | 21/21 of 21 | 21/21 of 21 |
| CS3 Euler step | cubic | 21/21 of 21 | 21/21 of 21 | 21/21 of 21 |
| CS4 range | pwl | 63/63 of 64 | 64/64 of 64 | 64/64 of 64 |
| CS4 range | cubic | 60/60 of 64 | 64/64 of 64 | 64/64 of 64 |

## Disclosed failed checks (app:checks) revisited

```json
{
 "ii_milp_vs_rigorous": {
  "n": 1760,
  "n_dual_above_true_ub": 8,
  "max_dual_minus_true_ub": 2.9203306439740118e-12,
  "max_fun_minus_rig": 7.773195851967785e-05,
  "max_bracket": 4.5220716060612176e-11,
  "worst": {
   "instance": "e1-annulus-pwl",
   "qid": "p74@0.15",
   "dual": -23.881421375924685,
   "true_lb_r": -23.881421375929865,
   "true_ub_r": -23.881421375927605,
   "milp_fun": -23.881421375924685
  }
 },
 "iv_lv_box": {
  "milp_cert": [
   0.05008759900510462,
   0.15165309585956654
  ],
  "samp_float": [
   0.05015538271534514,
   0.1516531962090375
  ],
  "samp_r": [
   [
    0.0501553827153438,
    0.050155382715346704
   ],
   [
    0.15165319620903592,
    0.15165319620903908
   ]
  ],
  "star_exact_cert_r": [
   0.0501153852611027,
   0.15165319620904041
  ],
  "corrected_cert": [
   0.05008759900510462,
   0.15165319620904041
  ],
  "milp_upper_minus_rigorous_upper": -1.0034947386938775e-07,
  "property_end_unaffected": null,
  "verdict_rigorous": true
 },
 "v_ctrl_box": {
  "star_exact_cert_r": [
   -10.947854521598817,
   -7.667042300979695
  ],
  "samp_r": [
   [
    -10.947854521598694,
    -10.947854521598588
   ],
   [
    -7.66704230097983,
    -7.667042300979757
   ]
  ],
  "relu_milp_upper": -8.012873394723679,
  "relu_milp_presolve_off_upper": -7.6670423009798245,
  "kan_star_float": [
   -10.947854521598646,
   -7.6670423009797934
  ]
 },
 "i_e2_floor": {
  "rows": [
   {
    "j": 0,
    "h": 0.5760000000000001,
    "gap_float": 0.16718828573032063,
    "gap_rigorous": 0.16555589933640835,
    "floor_float": 0.001632571669010514,
    "floor_rigorous": 3.229350238396463e-07,
    "floor_ratio_float": 0.009764868763855248,
    "floor_ratio_rigorous": 1.950610187459673e-06
   },
   {
    "j": 1,
    "h": 0.28800000000000003,
    "gap_float": 0.09625214029289175,
    "gap_rigorous": 0.0958631004380801,
    "floor_float": 0.0008256625527847893,
    "floor_rigorous": 8.073375595991157e-08,
    "floor_ratio_float": 0.008578121486673734,
    "floor_ratio_rigorous": 8.421776010891607e-07
   },
   {
    "j": 2,
    "h": 0.14400000000000002,
    "gap_float": 0.033125985429157456,
    "gap_rigorous": 0.03301992073961646,
    "floor_float": 0.00040601362498435164,
    "floor_rigorous": 2.0183438989977893e-08,
    "floor_ratio_float": 0.012256650473165362,
    "floor_ratio_rigorous": 6.112503766782916e-07
   },
   {
    "j": 3,
    "h": 0.07200000000000001,
    "gap_float": 0.00944649096115846,
    "gap_rigorous": 0.009413281533048767,
    "floor_float": 0.0002001571707679242,
    "floor_rigorous": 5.045859747510407e-09,
    "floor_ratio_float": 0.021188520858265676,
    "floor_ratio_rigorous": 5.360362090303016e-07
   },
   {
    "j": 4,
    "h": 0.036000000000000004,
    "gap_float": 0.0025110696920327413,
    "gap_rigorous": 0.002499134501163347,
    "floor_float": 9.92230213438691e-05,
    "floor_rigorous": 1.2614649368776018e-09,
    "floor_ratio_float": 0.03951424433128611,
    "floor_ratio_rigorous": 5.047607226783472e-07
   },
   {
    "j": 5,
    "h": 0.018000000000000002,
    "gap_float": 0.0006478981471602641,
    "gap_rigorous": 0.000643062073754308,
    "floor_float": 4.937972546078249e-05,
    "floor_rigorous": 3.1536623421940046e-10,
    "floor_ratio_float": 0.07621525957006313,
    "floor_ratio_rigorous": 4.904133630183439e-07
   },
   {
    "j": 6,
    "h": 0.009000000000000001,
    "gap_float": 0.00016519287235250424,
    "gap_rigorous": 0.00016305322248943988,
    "floor_float": 2.4629679652462464e-05,
    "floor_rigorous": 7.884155855485011e-11,
    "floor_ratio_float": 0.14909650338850766,
    "floor_ratio_rigorous": 4.835326609994248e-07
   },
   {
    "j": 7,
    "h": 0.0045000000000000005,
    "gap_float": 4.3972243849665915e-05,
    "gap_rigorous": 4.104944959903989e-05,
    "floor_float": 1.2299514459856006e-05,
    "floor_rigorous": 1.971038963871253e-11,
    "floor_ratio_float": 0.2797108671985465,
    "floor_ratio_rigorous": 4.801620930667372e-07
   }
  ],
  "gate": 0.05,
  "max_floor_ratio_float": 0.2797108671985465,
  "max_floor_ratio_rigorous": 6.112503766782916e-07,
  "slope_float": 1.9215114620600966,
  "slope_rigorous": 1.9363153603049652,
  "note": "part C's end-to-end slope (1.46 over G >= 4) is a training-convergence effect, not a numerical one, and is not revisited"
 }
}
```
