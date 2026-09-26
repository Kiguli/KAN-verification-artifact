# E6 -- MILP baseline: exact big-M encoding vs exact star reachability

`experiments/e6_milp.py` | id `e6_milp` | DESIGN section 12 | 560 queries, 680 MILPs | measured in 4.8 min (written 2026-08-07 14:38).

A degree-1 / no-base KAN is exactly continuous piecewise affine, so local robustness has an exact MILP encoding: one binary per (input coordinate, knot region) per layer, big-M linking that indicator to the region's affine edge map, and one equality per node for the unweighted sum. That is the encoding style of the PWA/MILP prior work (arXiv:2602.06737) instantiated at our scale. Both methods are exact, so the verdicts must agree on every query; what is being compared is cost and what each method hands back.

## Networks and problem sizes

| net | task | params | train acc | held-out acc | regions/coord R | MILP vars | MILP rows | binaries | MILPs/query | queries |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1 | E1 annulus [2,6,2] G=4 | 120 | 1.0000 | 0.9917 | 8 | 98 | 226 | 64 | 1 | 240 |
| moons | CS5 moons [2,8,2] G=8 | 288 | 1.0000 | 1.0000 | 12 | 164 | 236 | 120 | 1 | 200 |
| tab4 | CS5b tab4 [4,6,3] G=8 | 378 | 1.0000 | 0.9400 | 12 | 175 | 199 | 120 | 2 | 120 |

Both sides see the *same* networks (`C.train_best(..., "pwl", seeds=(0,))`, the canonical classification rule) and the *same* queries: the first 40 points of the point list E1 / E5-CS5 draw for each net, at those experiments' radii. `R = n_cells + 2` counts the bounded knot cells plus the two unbounded tails; it is the branching factor of both methods -- the star verifier splits on it, the MILP puts a binary on it. Variable / row / binary counts are maxima over radii: regions that miss the box are dropped and their binary pinned to 0, so a small radius yields a smaller program.

## Head to head

| net | eps | n | ROBUST | FALSIFIED | verdicts agree | star s | star reach s | MILP s | MILP solve s | star/MILP | star/solve | mean stars | max abs margin diff | margins within 1e-5 | frozen-LP within 1e-5 | max frozen-LP diff | max bracket width |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1 | 0.02 | 40 | 40 | 0 | 40 | 0.034 | 0.032 | 0.002 | 0.002 | 15.53 | 17.73 | 2.7 | 2.21e-05 | 40 | 40 | 1.5e-14 | 2.2e-05 |
| e1 | 0.05 | 40 | 37 | 3 | 40 | 0.099 | 0.094 | 0.006 | 0.005 | 17.51 | 18.66 | 6.1 | 3.33e-05 | 40 | 40 | 5.2e-15 | 3.3e-05 |
| e1 | 0.10 | 40 | 34 | 6 | 40 | 0.249 | 0.236 | 0.017 | 0.016 | 14.94 | 15.29 | 15.0 | 6.19e-05 | 38 | 40 | 1.0e-14 | 6.2e-05 |
| e1 | 0.15 | 40 | 26 | 14 | 40 | 0.459 | 0.437 | 0.034 | 0.033 | 13.68 | 13.86 | 27.2 | 7.02e-05 | 34 | 40 | 2.6e-14 | 9.7e-05 |
| e1 | 0.20 | 40 | 17 | 23 | 40 | 0.693 | 0.659 | 0.054 | 0.054 | 12.73 | 12.84 | 41.9 | 6.90e-05 | 38 | 40 | 2.0e-14 | 1.0e-04 |
| e1 | 0.30 | 40 | 6 | 34 | 40 | 1.245 | 1.183 | 0.124 | 0.123 | 10.04 | 10.09 | 78.9 | 7.34e-05 | 39 | 40 | 2.7e-14 | 7.3e-05 |
| moons | 0.02 | 40 | 40 | 0 | 40 | 0.079 | 0.076 | 0.003 | 0.003 | 23.57 | 26.36 | 3.5 | 3.31e-05 | 40 | 40 | 1.4e-15 | 3.3e-05 |
| moons | 0.05 | 40 | 40 | 0 | 40 | 0.192 | 0.185 | 0.008 | 0.007 | 25.48 | 26.98 | 8.3 | 1.27e-05 | 40 | 40 | 1.5e-15 | 1.3e-05 |
| moons | 0.10 | 40 | 40 | 0 | 40 | 0.464 | 0.448 | 0.024 | 0.023 | 19.58 | 19.93 | 21.1 | 1.88e-05 | 39 | 40 | 1.4e-14 | 1.9e-05 |
| moons | 0.15 | 40 | 39 | 1 | 40 | 0.907 | 0.874 | 0.055 | 0.055 | 16.47 | 16.63 | 41.9 | 2.48e-05 | 40 | 40 | 1.4e-14 | 2.5e-05 |
| moons | 0.20 | 40 | 39 | 1 | 40 | 1.450 | 1.397 | 0.104 | 0.104 | 13.89 | 13.96 | 68.2 | 1.73e-05 | 40 | 40 | 1.4e-14 | 1.7e-05 |
| tab4 | 0.01 | 40 | 40 | 0 | 40 | 0.042 | 0.038 | 0.005 | 0.004 | 9.02 | 9.70 | 2.6 | 2.26e-14 | 40 | 40 | 2.1e-14 | 6.8e-14 |
| tab4 | 0.02 | 40 | 39 | 1 | 40 | 0.064 | 0.058 | 0.006 | 0.006 | 10.29 | 10.91 | 3.9 | 4.03e-06 | 40 | 40 | 9.1e-15 | 4.0e-06 |
| tab4 | 0.05 | 40 | 37 | 3 | 40 | 0.229 | 0.207 | 0.021 | 0.021 | 10.87 | 11.08 | 14.2 | 1.42e-05 | 40 | 40 | 2.5e-14 | 1.4e-05 |

## Reading the table

**The baseline wins on the stopwatch, and the paper must say so in the same sentence as everything else.** Over all 560 queries HiGHS spends 18.3 s of solver time against 248.1 s for exact star reachability -- a factor of **13.6x** in the MILP's favour. Counting this script's Python assembly of the constraint matrix as well (1% of the MILP total), the MILP is still **13.4x** faster end to end. Per net the solver-time ratio is e1 11.9x, moons 16.1x, tab4 10.9x. A single MILP solve takes 0.001-0.296 s; a single star query takes 0.011-2.628 s.

Two footnotes on the timing, both in the baseline's favour. `star s` is the whole verdict -- propagation, one LP per star per rival class, and on a FALSIFIED query the realisation of the counterexample -- of which `star reach s` (96% of it) is the propagation alone; the MILP column is charged only for what HiGHS does plus this script's matrix assembly. And section 12's reference measurement for the E1 net was 3-10x; we measure 10.1-18.7x there, so the baseline does somewhat better here than the design anticipated. Reported, not adjusted.

**What the star propagation buys for that price**, none of which the MILP column measures:

1. *All classes at once.* The MILP needs one program per rival class (680 programs for these 560 queries); one star propagation produces a set from which every class pair is read off with one LP each, so the cost of a K-class query grows by an LP, not by a MILP.
2. *The reachable set itself.* Star reachability returns the exact output set as a union of polytopes -- the object the reach-set figures plot, and the object every non-robustness property in this paper (a certified enclosure, a monotonicity ladder, a one-step Euler image) is checked against. A MILP returns one optimal point for one linear objective; a second question means a second program.
3. *The complete counter-input set.* Because `box_star` makes the predicate variables *be* the input coordinates, the falsifying region comes back as a union of stars over those same variables (Tran et al., FAoC 2021), not as a single witness point.

This is positioning, not point-scoring: at this scale the MILP is the faster way to answer *one* margin question, and the honest claim for star reachability is about what it returns rather than how fast it returns it.

**Witness quality.** The MILP's argmin touches the boundary of the box (some coordinate at exactly x0 +/- eps) on 515/560 queries and is a full vertex on 233/560; mean ||x* - x0||_inf / eps = 0.9739. Interior coordinates are not a defect: the minimum of a piecewise-affine function sits at a vertex of the *induced partition*, which inside the box means a knot crossing, and a coordinate whose edge functions are flat there is free. Of the 86 FALSIFIED queries the star verifier returned a concrete misclassified point on 86 (82 on the box boundary, 48 full vertices). Both methods hand back a usable witness; the difference is that the star's LP minimiser is one point of a counter-input *set* the propagation already holds.

**Certified vs attainable.** Averaged over all queries the attack margin (`C.attack_margin`) exceeds the star's certified margin by 2.51e-02. Both methods are exact, so this gap is the sampling / hill-climb search failing to find the true minimiser, not verifier slack. On the 11 two-dimensional audit queries a brute-force 401x401 lattice of the box reproduces the star margin exactly (to 1e-9) on 5 of them and never falls below it (worst gap 1.92e-02, where the true minimiser is not a lattice point). That is an independent confirmation of exactness neither method was allowed to influence.

## Do the two exact methods return the same number?

For the verdict, yes: 560/560. For the margin, yes -- but only once the solver is separated from the encoding, and that separation is the most useful thing this experiment measured. Section 12's 1e-5 gate is written against `res.fun`, and `res.fun` **fails it on 12/560 queries** (worst relative disagreement 5.17e-05, worst absolute 7.34e-05). The gate is reported as FAIL below. Here is what is actually happening.

1. **The encoding is exact -- verified, not assumed.** Freeze the binaries at the values HiGHS returned and re-solve. Every big-M row collapses: on the selected region `b = 1` turns the two edge rows into `y = a*x_p + b_coef` and the two indicator rows into `glo <= x_p <= ghi`, and every unselected region's rows go vacuous. What is left is a pure LP over **one cell of the induced partition** -- the same object the star verifier's LP sees -- with no integrality tolerance and no big-M constant left in any coefficient. That LP reproduces the star margin on **560/560** queries, worst relative disagreement 2.7e-14, worst absolute 1.1e-13. It also reproduces its own objective through a forward pass on 560/560 queries (worst 4.6e-14). Same model, same number, to floating point.
2. **So the gap is HiGHS's feasibility tolerance, amplified by the big-M constants.** HiGHS reports a MIP incumbent that satisfies rows and bounds only to its `mip_feasibility_tolerance` (1e-6 by default): measured here, the returned argmin sits up to 8.3e-07 outside the input box and violates constraint rows by a comparable amount. Multiply that slack by the constants a big-M encoding needs (`sum_p M_e` reaches ~2e2 on the second layer of the E1 net at eps=0.3) and a few times 1e-5 in the objective is exactly what you get.
3. **It is not tunable from the interface section 12 specifies.** `scipy.optimize.milp` forwards only `disp`, `mip_rel_gap`, `node_limit`, `presolve`, `time_limit`; a `mip_feasibility_tolerance` is rejected by the wrapper. So the gate cannot be met by asking the solver for more precision, and it was not met by relaxing the gate either -- it is recorded as measured.
4. **Every disagreement is one-sided and pessimistic.** The MILP objective lands **below** the true minimum on 399/560 queries and never above it by more than 5.8e-13. Under-reporting a margin can produce a spurious FALSIFIED, never a false ROBUST, so nothing here is a soundness failure; it is a precision failure.
5. **What the MILP hands back is a bracket, not a number.** Its objective is slightly too low; the margin at its argmin clipped back into the box -- as any consumer of a witness must clip, and as kanverify's own verifier does with its LP minimiser -- is an attainable, slightly too high value. The exact margin lies between them on 560/560 queries (one-sided violations 5.8e-13 and 6.8e-14, i.e. LP noise) and the bracket is at most 1.0e-04 wide (mean 4.7e-06). The same slack is what section 12's argmin-reproduces-its-objective gate sees: it holds on 491/560 queries, worst 9.77e-05, and also comes out FAIL.

The exhaustive audit closes the loop without using the star verifier at all. On 13 of the 14 audited queries (point 0 at each net and radius) the product of the active region groups was small enough -- 5982 patterns in total, against a cap of 3000 -- to enumerate **every** admissible region assignment and solve each one as an LP. The minimum over all of them equals the star margin on 13/13 of those audits, worst difference 3.4e-14. So HiGHS's branch-and-bound also picked an optimal cell every time, and the only thing wrong with `res.fun` is its last five digits.

This belongs next to the timing, because it is the part of the comparison a stopwatch hides. A big-M program answers in absolute numbers whose accuracy degrades with the size of its constants, so at default solver tolerances this baseline cannot resolve a margin within about 7e-05 of zero; star reachability reads the same margin off an exactly represented set and has no such constant. It did not bite here: the smallest margin over the 560 queries is 0.13, a factor of 1772 above the worst observed disagreement, so no verdict flipped -- but it is a failure mode a MILP baseline has and star reachability does not.

The frozen-binary LPs cost 0.7 s in total across all 560 queries (4% of the MILP solver time), so this diagnostic is cheap enough that a MILP baseline wanting an exact margin could simply do it: solve, round, re-solve. That is a fair fix and the paper should say so -- but it is a fix the baseline needs and the star method does not.

## Soundness checks

| check | tolerance | measured | result |
|---:|---:|---:|---:|
| verdicts agree on every query | - | 560/560 | PASS |
| abs(milp - star) <= 1e-5 * max(1, abs(star)) | 1e-05 | 548/560, worst 5.17e-05 | FAIL |
| MILP argmin reproduces its objective through the net | 1e-06 | 491/560, worst 9.77e-05 | FAIL |
| same encoding, binaries frozen (LP): abs(lp - star) | 1e-05 | 560/560, worst 2.74e-14 | PASS |
| frozen-binary LP argmin reproduces its objective | 1e-06 | 560/560, worst 4.62e-14 | PASS |
| exhaustive region-pattern minimum == star margin | 1e-05 | 13/13 audits, 5982 patterns, worst 3.38e-14 | PASS |
| both margins <= attack margin + 1e-6 | 1e-06 | 560/560 | PASS |
| MILP margin never above star (false-ROBUST direction) | 1e-05 | max signed +5.83e-13 | PASS |
| MILP objective <= star margin <= MILP clipped witness | 1e-9 | 560/560, bracket <= 9.99e-05 | PASS |
| star margin <= brute-force 401x401 lattice minimum | 1e-9 | 11/11 audits, worst gap 1.92e-02 | PASS |
| MILP interval propagation encloses sampled activations | 1e-9 | 3/3 nets, worst violation -7.92e-04 | PASS |
| every MILP solved to optimality (status 0) | - | 560/560 | PASS |
| reversed big-M is detected by the margin comparison | - | 5/18 programs optimistic | PASS |
| no star split truncation | - | 560/560 | PASS |

**The big-M orientation trap, demonstrated rather than asserted.** `M_lo` must dominate `glo - l_p`, not `u_p - glo`. This script builds the reversed variant too (`build_milp(..., flip=True)`) and runs it on the first 6 points at each net's middle radius. Nothing raises and nothing goes infeasible -- 18/18 of those programs still solve to optimality -- but the optimum comes out **too high** on 5/18 of them, by up to +10.318, and the verdict flips from FALSIFIED to ROBUST on 1. A verifier reporting that margin would be certifying robustness for a network that is not robust, and the only thing that reveals it is the margin comparison against an exact method: the reversed encoding cuts feasible points out of the program instead of making it infeasible.

| net | eps | point | star margin (exact) | MILP margin | reversed big-M margin | overshoot | exact verdict | reversed verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1 | 0.15 | 0 | -13.514076 | -13.514076 | -13.514076 | +0.000000 | FALSIFIED | FALSIFIED |
| e1 | 0.15 | 1 | 8.509811 | 8.509811 | 8.509811 | -0.000000 | ROBUST | ROBUST |
| e1 | 0.15 | 2 | 5.472542 | 5.472535 | 9.959884 | +4.487342 | ROBUST | ROBUST |
| e1 | 0.15 | 3 | -19.860145 | -19.860180 | -9.541900 | +10.318245 | FALSIFIED | FALSIFIED |
| e1 | 0.15 | 4 | -6.872392 | -6.872392 | 2.552072 | +9.424464 | FALSIFIED | ROBUST |
| e1 | 0.15 | 5 | 9.030578 | 9.030578 | 9.030578 | -0.000000 | ROBUST | ROBUST |
| moons | 0.10 | 0 | 7.443393 | 7.443393 | 8.014659 | +0.571266 | ROBUST | ROBUST |
| moons | 0.10 | 1 | 26.785454 | 26.785454 | 27.544811 | +0.759356 | ROBUST | ROBUST |
| moons | 0.10 | 2 | 5.967701 | 5.967701 | 5.967701 | -0.000000 | ROBUST | ROBUST |
| moons | 0.10 | 3 | 6.252341 | 6.252341 | 6.252341 | -0.000000 | ROBUST | ROBUST |
| moons | 0.10 | 4 | 12.760892 | 12.760892 | 12.760892 | -0.000000 | ROBUST | ROBUST |
| moons | 0.10 | 5 | 10.431677 | 10.431677 | 10.431677 | +0.000000 | ROBUST | ROBUST |
| tab4 | 0.02 | 0 | 14.301380 | 14.301380 | 14.301380 | +0.000000 | ROBUST | ROBUST |
| tab4 | 0.02 | 1 | 13.412103 | 13.412102 | 13.412102 | -0.000000 | ROBUST | ROBUST |
| tab4 | 0.02 | 2 | 11.234901 | 11.234901 | 11.234901 | +0.000000 | ROBUST | ROBUST |
| tab4 | 0.02 | 3 | 10.933569 | 10.933569 | 10.933569 | -0.000000 | ROBUST | ROBUST |
| tab4 | 0.02 | 4 | 9.207604 | 9.207600 | 9.207600 | -0.000004 | ROBUST | ROBUST |
| tab4 | 0.02 | 5 | 0.129988 | 0.129988 | 0.129988 | -0.000000 | ROBUST | ROBUST |

**The exhaustive region-pattern audit.** Where affordable, the whole binary search space is enumerated and each pattern solved as an LP -- the MILP's combinatorics without branch-and-bound, without integrality tolerance, and without the star verifier.

| net | eps | patterns | enumerated | feasible LPs | secs | exhaustive min | star margin | difference |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1 | 0.02 | 4 | True | 3 | 0.00 | 5.077712298 | 5.077712298 | -3.38e-14 |
| e1 | 0.05 | 16 | True | 6 | 0.01 | -6.588772215 | -6.588772215 | +0.00e+00 |
| e1 | 0.10 | 96 | True | 13 | 0.06 | -10.825203444 | -10.825203444 | +1.78e-15 |
| e1 | 0.15 | 324 | True | 29 | 0.22 | -13.514075527 | -13.514075527 | -3.55e-15 |
| e1 | 0.20 | 1296 | True | 41 | 0.89 | -16.108707470 | -16.108707470 | -7.11e-15 |
| e1 | 0.30 | 16000 | False | 0 | 0.00 |  | -21.759625446 |  |
| moons | 0.02 | 2 | True | 2 | 0.00 | 10.016805798 | 10.016805798 | -3.55e-15 |
| moons | 0.05 | 4 | True | 3 | 0.01 | 8.435764077 | 8.435764077 | +1.78e-15 |
| moons | 0.10 | 192 | True | 18 | 0.13 | 7.443392734 | 7.443392734 | -1.78e-15 |
| moons | 0.15 | 1440 | True | 43 | 1.02 | 6.012289651 | 6.012289651 | -8.88e-16 |
| moons | 0.20 | 2592 | True | 59 | 2.05 | 4.226763997 | 4.226763997 | +3.55e-15 |
| tab4 | 0.01 | 4 | True | 3 | 0.00 | 14.742383163 | 14.742383163 | +5.33e-15 |
| tab4 | 0.02 | 4 | True | 4 | 0.00 | 14.301380055 | 14.301380055 | +0.00e+00 |
| tab4 | 0.05 | 8 | True | 6 | 0.01 | 12.663795318 | 12.663795318 | -5.33e-15 |

The interval-propagation check is what keeps the baseline *independent*. The MILP's layer input bounds are computed inside `e6_milp.py` from `KANLayer.pieces()` alone -- exact endpoint enumeration over knot regions, including the two zero tails -- and never borrowed from the star verifier. The worst violation over the audited boxes is -7.92e-04 (negative means the propagated interval is wider than anything sampled, which is what soundness looks like).

## Figure

`results/figures/e6_milp_vs_star.pdf` / `.png`. (a) seconds per query against radius, log-log, one line per method per network (colour = network, filled/solid = exact star, open/dashed = MILP). (b) the per-query signed margin difference with the 1e-5 agreement band drawn, for both the raw MILP objective (which carries the big-M conditioning discussed above) and the same encoding with its binaries frozen (which sits on zero to floating point -- the flat line the design expected, once the solver is taken out of the comparison).

## Budget and deviations

Measured in 4.8 min against a design budget of 8 min. Point lists truncated to the first 40 per radius, exactly as section 12 specifies; no other reduction was needed. The encoding, the big-M constants, the variable bounds, the objective and the `scipy.optimize.milp` call with default options are section 12 verbatim, and nothing was tuned to make a check pass. The extra check rows (signed direction, bracket containment, frozen-binary LP, exhaustive region patterns, brute-force lattice, reversed big-M) are diagnostics added to explain and cross-examine the specified gates, not substitutes for them: the two gates that FAIL are still reported as FAIL. Every seed is fixed (section 12's point lists, `train_best(..., seeds=(0,))`, the sampling seeds in `C.attack_margin`), so verdicts, margins, witnesses and problem sizes reproduce bit for bit; the wall-clock columns are the only fields that move between runs.

**Reported failure, and what it is a failure of.** Two of section 12's four MUST-PASS numerical gates come out FAIL: `abs(milp - star) <= 1e-5 * max(1, abs(star))` fails on 12/560 queries (worst 5.17e-05) and `argmin reproduces its objective to 1e-6` fails on 69/560 (worst 9.77e-05). Both are evaluated on `res.fun`, both fail in the pessimistic direction only, and both are traced above to HiGHS's MIP feasibility tolerance amplified by the big-M constants -- not to the encoding, which reproduces the star margin to 1.1e-13 once the binaries are frozen, and not to either verifier's soundness, which every other check confirms. The two gates that carry the scientific content -- verdicts agree on every query (560/560) and neither certified margin exceeds an attainable one (560/560) -- PASS. Nothing was tuned, no tolerance was widened, and `scipy.optimize.milp` exposes no knob that would have made these two pass.
