# E12c -- tabular KANs from the literature, with exact certified radii

`experiments/DESIGN3.md` sec.3.  Claims sec.8.1 (exactness), sec.8.4 (the cost
law), sec.8.7 (literature KANs on real data).  Wall
**23.0 min** of a **40 min**
budget.  MUST-PASS checks: **9/10**.

## What this replaces

`DESIGN.md` sec.10 had to say in print that this environment had "no offline
UCI/Iris loader and no network access, so the paper must **not** claim a real
tabular benchmark", and E5-CS5 certified a four-feature **Gaussian surrogate**.
That admission is now retired.  E12c certifies three real datasets from the
benchmarking study the notes already cite -- Poeta, Giobergia, Pastor,
Cerquitelli & Baralis, *A Benchmarking Study of Kolmogorov-Arnold Networks on
Tabular Data*, arXiv:2406.14529 -- in that paper's `[n_features, k, n_classes]`
shape.

**Why these three of their nine, stated so it is not cherry-picking.**  They are
the members of the suite that (i) are a plain delimited download with no
credentials, (ii) have **continuous** features, so an `L-inf` ball is a
meaningful threat model -- this is what rules out Poker, whose ten features are
card suits and ranks, and a continuous perturbation of a suit index is not a
perturbation of anything -- and (iii) span the input-width range that drives
exact-mode cost, **10 -> 16 -> 30**.

**We do not claim to reproduce their numbers.**  `kanverify.KAN.fit` is plain Adam
+ softmax cross-entropy with no weight decay and no learning-rate schedule,
where they use AdamW at `lr = 1e-2` with exponential decay 0.8 for 10 epochs
over 5 seeds; we train **300 epochs at `lr = 0.05`,
`batch = 256`**, subsample the two large datasets, and select over
`k in {2, 4, 6, 8, 10}` rather than all of
`[1,10]`.  The claim is *the same architecture family on the same data*, and the
accuracies below are in the same range as theirs -- nothing stronger.

## 1. Data (T-D1)

| dataset | file | bytes | sha256[:16] | rows | features | classes | train/test | test off-grid % | train off-grid % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| magic | magic04.data | 1,477,391 | e9314b7ebd4b4b59 | 19,020 | 10 | 2 | 4000/1000 | 1.66 | 1.23 |
| drybean | dry+bean+dataset.zip | 4,738,776 | 0a64eff5be87f48c | 13,611 | 16 | 7 | 4000/1000 | 1.79 | 1.64 |
| wdbc | wdbc.data | 124,103 | d606af411f3e5be8 | 569 | 30 | 2 | 455/114 | 1.58 | 1.26 |

("off-grid" = the fraction of standardised feature values outside `[-3, 3]`,
i.e. outside both arms' spline grid.)
Split: `perm = np.random.default_rng(1234).permutation(n)`,
first `n_train` train, next `n_test` test.  Features are standardised with the
**training** mean and std (`sd + 1e-12`), so every radius below is in units of
**one training standard deviation** and the physical conversion is a single
multiplication, `delta_physical_j = delta_std_j * sd_j`.  Both are reported in
every witness table.

Class indices are the **sorted** label strings:
`magic` 0=g, 1=h; `drybean` 0=BARBUNYA, 1=BOMBAY, 2=CALI, 3=DERMASON, 4=HOROZ, 5=SEKER, 6=SIRA; `wdbc` 0=B, 1=M.

**One correction to `DESIGN3.md` sec.3.2, made in public.**  That section calls
for "the recorded fraction of standardised **test** features outside `[-3, 3]`"
and quotes as measured `wdbc` 1.26 %, `magic` 1.23 %, `drybean` 1.64 %.  Those
three numbers reproduce here **exactly** -- but as the **training** fractions
(`magic` 1.23 %, `drybean` 1.64 %, `wdbc` 1.26 %),
not the test ones (`magic` 1.66 %, `drybean` 1.79 %, `wdbc` 1.58 %).
Both columns are therefore printed above.  The quantity the design was reaching
for is unaffected -- it is the same phenomenon at the same order of magnitude on
either split -- but the label on it was wrong, and a tutorial that copies a
number under the wrong heading teaches the wrong habit.

The off-grid columns are not decoration.  Both arms use
`grid_min=-3.0, grid_max=3.0`, and **outside its grid a KAN spline edge is
identically zero** -- on the `pwl` arm (`use_base=False`) there is no residual
branch to rescue it, so those coordinates contribute *nothing at all* to the
logits.  This is sound (Proposition 1: the edge really is the zero function
there, and the verifier propagates exactly that), it is visible in the certified
bounds, and it is **a real property of the model, not an artefact of the
verifier**.  A certificate that says "this feature cannot change the answer" is
correct here, because in this model it cannot.

## 2. Networks (T-D2)

Widths `[n_features, k*, n_classes]`, `grid_min=-3.0, grid_max=3.0`.
`cubic` = `num_cells=5, degree=3, use_base=True` (the efficient-kan default),
verified in **hybrid**; `pwl` = `num_cells=8, degree=1, use_base=False`,
verified in **exact**, where the verdict is decision-complete.

`k*` is chosen mechanically: train the `cubic` arm at each `k`, keep the highest
held-out accuracy, ties -> smaller `k`.

| dataset | k=2 | k=4 | k=6 | k=8 | k=10 | k* |
|---:|---:|---:|---:|---:|---:|---:|
| magic | 0.8450 | 0.8550 | 0.8390 | 0.8340 | 0.8570 | 10 |
| drybean | 0.9170 | 0.9120 | 0.9220 | 0.9150 | 0.9130 | 6 |
| wdbc | 0.9825 | 0.9737 | 0.9912 | 0.9649 | 0.9912 | 6 |

| dataset | arm | mode | k* | params | best seed | train | test (full split) | per-seed test | spread | train s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| magic | pwl | exact | 10 | 1,080 | 2 | 0.9440 | 0.8160 | 0.8120, 0.8010, 0.8160 | 0.0150 | 5.3 |
| magic | cubic | hybrid | 10 | 1,080 | 0 | 0.9263 | 0.8570 | 0.8570, 0.8500, 0.8310 | 0.0260 | 10.8 |
| drybean | pwl | exact | 6 | 1,242 | 1 | 0.9503 | 0.9070 | 0.8960, 0.9070, 0.9040 | 0.0110 | 6.8 |
| drybean | cubic | hybrid | 6 | 1,242 | 2 | 0.9485 | 0.9240 | 0.9220, 0.9120, 0.9240 | 0.0120 | 12.4 |
| wdbc | pwl | exact | 6 | 1,728 | 1 | 1.0000 | 0.9737 | 0.9649, 0.9737, 0.9737 | 0.0088 | 1.2 |
| wdbc | cubic | hybrid | 6 | 1,728 | 0 | 1.0000 | 0.9912 | 0.9912, 0.9737, 0.9912 | 0.0175 | 3.0 |

**Reproduction check against `DESIGN3.md` sec.3.1's own measured row.**  The
design records, as measured on this machine at `k = 6`, 300 epochs, seed 0:
`magic` cubic 0.8390 / pwl 0.8070, `drybean` cubic 0.9220 / pwl 0.8960, `wdbc` cubic 0.9912 / pwl 0.9649.
Re-derived here:

| dataset | arm | design sec.3.1 | measured here | difference | note |
|---:|---:|---:|---:|---:|---:|
| magic | cubic | 0.8390 | 0.8390 | +0.0000 |  |
| magic | pwl | 0.8070 |  |  | not trained: k* = 10, and only the cubic arm is swept over k |
| drybean | cubic | 0.9220 | 0.9220 | +0.0000 |  |
| drybean | pwl | 0.8960 | 0.8960 | +0.0000 |  |
| wdbc | cubic | 0.9912 | 0.9912 | +0.0000 |  |
| wdbc | pwl | 0.9649 | 0.9649 | +0.0000 |  |

Every value that was re-derivable matches the design's to the printed four decimals, which is the cheapest available evidence that the split, the standardisation and the training plan are the ones the design measured.

Every seed's score is printed because the `pwl` arm is markedly seed-sensitive
(`DESIGN.md` sec.13 measured why: a degree-1 no-base edge whose pre-activations
drift off the grid gets no gradient and the `silu` branch that would rescue it is
exactly what this arm removes).  The spread is a finding, not noise to average
away.  There is **no accuracy gate**: a tabular KAN that fits badly is still a
legitimate object to certify, and the certified-accuracy curve carries the clean
accuracy as its `eps = 0` intercept anyway.

## 3. The ladder and its self-sizing (sec.3.4)

`LADDER = [0.0025 * 2 ** (j / 2) for j in range(9)]` (geometric, ratio
`sqrt(2)`), truncated per dataset at `R_MAX`
(`magic` 0.04, `drybean` 0.02828, `wdbc` 0.02),
`max_stars` = 4096.
The truncation is sized from measured cost, and the cost is
driven by input width exactly as Theorem 4's `prod_p r_p` says.  Before the main
loop, one query at the top rung on the first correctly-classified test point is
timed; if it exceeds 4 s the top rung is dropped and the probe
repeats (at most 3 times).

| dataset | arm | mode | rungs | top rung | trimmed | probe timings |
|---:|---:|---:|---:|---:|---:|---:|
| magic | pwl | exact | 7 | 0.02000 | True | 23.57 s @ 0.04000, 7.04 s @ 0.02828, 1.94 s @ 0.02000 |
| magic | cubic | hybrid | 6 | 0.01414 | True | 22.20 s @ 0.04000, 11.05 s @ 0.02828, 4.98 s @ 0.02000, 2.84 s @ 0.01414 |
| drybean | pwl | exact | 8 | 0.02828 | False | 2.36 s @ 0.02828 |
| drybean | cubic | hybrid | 8 | 0.02828 | False | 0.89 s @ 0.02828 |
| wdbc | pwl | exact | 7 | 0.02000 | False | 1.23 s @ 0.02000 |
| wdbc | cubic | hybrid | 7 | 0.02000 | False | 0.14 s @ 0.02000 |

## 4. The search: the attack falsifies, the verifier certifies (Delta C)

Per point the ladder is walked upward with a cheap exact-forward-pass attack
(all `2^10` box corners via `C.attack_margin` for `magic`; an in-script PGD with
random sign corners, uniform samples and signed-gradient steps through
`ly.backward` for `drybean` and `wdbc` -- `mnist.attack_margin_hd` clips to
`[0,1]`, the *image* domain, and must not be used on standardised features).
The verifier is then called **once**, at the highest rung the attack could not
break, and walks down on a non-`ROBUST` or capped verdict.  A rung is called
robust only when the **verifier** proves it and non-robust only when a
**re-executed misclassification** exists, so the shortcut is sound in both
directions; T-LADDER below audits that it is also *identical* to the slow path.

| dataset | arm | mode | points | verifier calls/point | verify s/point | screen s/point | censored | points with a capped rung | split_truncated |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| magic | pwl | exact | 80 | 0.94 | 1.628 | 0.140 | 55 | 0 | 0 |
| magic | cubic | hybrid | 80 | 1.02 | 0.736 | 0.329 | 73 | 0 | 0 |
| drybean | pwl | exact | 80 | 1.01 | 3.280 | 0.067 | 65 | 0 | 0 |
| drybean | cubic | hybrid | 80 | 1.04 | 1.487 | 0.136 | 77 | 0 | 0 |
| wdbc | pwl | exact | 80 | 1.00 | 0.651 | 0.056 | 75 | 0 | 0 |
| wdbc | cubic | hybrid | 80 | 1.00 | 1.457 | 0.136 | 79 | 0 | 0 |

An exact-mode cap raises `RuntimeError` -- `kanverify.reach` refuses to silently
downgrade to relaxation -- and that rung is recorded as **undecided**, never as
non-robust; the certified radius is then a lower bound (`censored_below`).  On
the hybrid arm a cap is a silent downgrade to whole-range relaxation, reported by
`ReachStats.split_truncated`: **a truncated hybrid rung is still a valid
certificate**, only a looser one.

## 5. The measurement this experiment exists for: the bracket

Every point yields `[r_cert, r_break]` -- a certificate on the left, a confirmed
counterexample on the right -- and
`bracket_ratio = r_break / max(r_cert, 0.0025)`.

| dataset | arm | mode | n bracketed | median | p90 | max | n > sqrt(2) | n uncapped | uncapped median | uncapped n > sqrt(2) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| magic | pwl | exact | 25 | 1.4142 | 1.4142 | 1.4142 | 0 | 25 | 1.4142 | 0 |
| magic | cubic | hybrid | 7 | 1.4142 | 2.0000 | 2.0000 | 3 | 7 | 1.4142 | 3 |
| drybean | pwl | exact | 15 | 1.4142 | 1.4142 | 1.4142 | 0 | 15 | 1.4142 | 0 |
| drybean | cubic | hybrid | 3 | 2.0000 | 2.0000 | 2.0000 | 2 | 3 | 2.0000 | 2 |
| wdbc | pwl | exact | 5 | 1.4142 | 1.4142 | 1.4142 | 0 | 5 | 1.4142 | 0 |
| wdbc | cubic | hybrid | 1 | 1.4142 | 1.4142 | 1.4142 | 0 | 1 | 1.4142 | 0 |

`sqrt(2) = 1.4142` is one ladder step.  On the **exact** arm the verifier is
decision-complete, so the bracket must close at exactly one step unless a rung
was capped: measured median
magic 1.4142, drybean 1.4142, wdbc 1.4142, with
0 uncapped points above `sqrt(2)`
out of 45.  **That is Theorem 1 measured, not
asserted**: where the exact verifier says "robust at `r`" and an attack flips the
label at `r * sqrt(2)`, the true radius is pinned to a factor-`sqrt(2)` interval
and nothing sharper is available without a finer ladder.

On the **hybrid** arm any excess above `sqrt(2)` is the relaxation's cost in the
most interpretable unit there is -- how much of the true robustness radius the
over-approximation gives away: measured median
magic 1.4142, drybean 2.0000, wdbc 1.4142, with
5 of 11 points
above one step.  The same incompleteness shows up directly in the verdicts:
`hybrid` returned **6 `UNKNOWN`** across 245 rungs it
was asked about, while `exact` returned **0** across
236 -- that is T-S3, and it is the whole difference between a sound
verifier and a decision-complete one.

**The honest limit on this measurement: it rests on the points that broke.**
424 of 480 (dataset, arm, point) records are **censored** -- no rung
up to the dataset's cost-sized top broke them -- so only
45 exact and 11 hybrid points
have a right-hand bracket end at all.  The `R_MAX` truncations of sec.3.4 are
sized by *verifier cost*, and on these nets they sit **below** the typical
robustness radius; a censored point's `r_cert` is a lower bound and its bracket
ratio is undefined, not large.  Widening the ladder would need the cost table of
sec.3.4 to move, which is exactly the trade sec.8.4 is about.

## 6. Certified accuracy vs eps (deliverable a)

`cert_acc(eps) = #{correct and r_cert >= eps} / N` with `N = 80`
points per dataset drawn by `default_rng(2424)` from
the held-out split -- **not** filtered to correctly-classified ones, because the
curve needs the right denominator.  A misclassified point has certified radius
**0 by definition** and `correct=False`; the radius the verifier measured around
the net's *own prediction* at such a point is kept separately as `r_cert_pred`
(that is the quantity the bracket of sec.5 is about).  Wilson 95 % intervals at
`N = 80` are shaded in the figure -- an
80-point fraction is never quoted as if it were a 10,000-point
one.  The dashed **empirical** ceiling
is `#{correct and r_break > eps} / N`; the certified curve must sit under it
everywhere (T-S5).

**Look at how far under it sits -- that is the figure's real content.**  On the
`pwl/exact` arm the certified curve coincides with the empirical ceiling at
**25 of 25** (dataset, eps)
cells; on `cubic/hybrid` at **21 of
24**.  The exact arm's certificate therefore gives
away *nothing at all* at the resolution of this ladder -- every point the attack
cannot break is a point the verifier proves -- while the relaxation on the
hybrid arm leaves a visible gap between what is true and what can be shown.
That gap is the same quantity sec.5 reports as a bracket ratio, drawn.

**Gamma Telescope** (clean accuracy on the full held-out split: pwl 0.8160, cubic 0.8570; on the 80 sampled points: pwl 0.7875, cubic 0.8375)

| eps (sd) | pwl/exact certified | Wilson 95 % | pwl empirical | cubic/hybrid certified | Wilson 95 % | cubic empirical |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00000 | 0.787 | [0.686, 0.863] | 0.787 | 0.838 | [0.742, 0.903] | 0.838 |
| 0.00250 | 0.750 | [0.645, 0.832] | 0.750 | 0.825 | [0.727, 0.893] | 0.825 |
| 0.00354 | 0.750 | [0.645, 0.832] | 0.750 | 0.825 | [0.727, 0.893] | 0.825 |
| 0.00500 | 0.725 | [0.619, 0.811] | 0.725 | 0.825 | [0.727, 0.893] | 0.825 |
| 0.00707 | 0.725 | [0.619, 0.811] | 0.725 | 0.825 | [0.727, 0.893] | 0.825 |
| 0.01000 | 0.688 | [0.579, 0.778] | 0.688 | 0.800 | [0.700, 0.873] | 0.825 |
| 0.01414 | 0.650 | [0.541, 0.745] | 0.650 | 0.787 | [0.686, 0.863] | 0.787 |
| 0.02000 | 0.625 | [0.515, 0.723] | 0.625 |  |  |  |

**Dry Bean** (clean accuracy on the full held-out split: pwl 0.9070, cubic 0.9240; on the 80 sampled points: pwl 0.9250, cubic 0.9375)

| eps (sd) | pwl/exact certified | Wilson 95 % | pwl empirical | cubic/hybrid certified | Wilson 95 % | cubic empirical |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00000 | 0.925 | [0.846, 0.965] | 0.925 | 0.938 | [0.862, 0.973] | 0.938 |
| 0.00250 | 0.912 | [0.830, 0.957] | 0.912 | 0.938 | [0.862, 0.973] | 0.938 |
| 0.00354 | 0.912 | [0.830, 0.957] | 0.912 | 0.938 | [0.862, 0.973] | 0.938 |
| 0.00500 | 0.912 | [0.830, 0.957] | 0.912 | 0.938 | [0.862, 0.973] | 0.938 |
| 0.00707 | 0.887 | [0.800, 0.940] | 0.887 | 0.938 | [0.862, 0.973] | 0.938 |
| 0.01000 | 0.887 | [0.800, 0.940] | 0.887 | 0.925 | [0.846, 0.965] | 0.938 |
| 0.01414 | 0.875 | [0.785, 0.931] | 0.875 | 0.925 | [0.846, 0.965] | 0.925 |
| 0.02000 | 0.850 | [0.756, 0.912] | 0.850 | 0.925 | [0.846, 0.965] | 0.925 |
| 0.02828 | 0.812 | [0.713, 0.883] | 0.812 | 0.912 | [0.830, 0.957] | 0.925 |

**Breast Cancer (WDBC)** (clean accuracy on the full held-out split: pwl 0.9737, cubic 0.9912; on the 80 sampled points: pwl 0.9750, cubic 0.9875)

| eps (sd) | pwl/exact certified | Wilson 95 % | pwl empirical | cubic/hybrid certified | Wilson 95 % | cubic empirical |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00000 | 0.975 | [0.913, 0.993] | 0.975 | 0.988 | [0.933, 0.998] | 0.988 |
| 0.00250 | 0.975 | [0.913, 0.993] | 0.975 | 0.988 | [0.933, 0.998] | 0.988 |
| 0.00354 | 0.975 | [0.913, 0.993] | 0.975 | 0.988 | [0.933, 0.998] | 0.988 |
| 0.00500 | 0.975 | [0.913, 0.993] | 0.975 | 0.988 | [0.933, 0.998] | 0.988 |
| 0.00707 | 0.975 | [0.913, 0.993] | 0.975 | 0.975 | [0.913, 0.993] | 0.975 |
| 0.01000 | 0.975 | [0.913, 0.993] | 0.975 | 0.975 | [0.913, 0.993] | 0.975 |
| 0.01414 | 0.975 | [0.913, 0.993] | 0.975 | 0.975 | [0.913, 0.993] | 0.975 |
| 0.02000 | 0.925 | [0.846, 0.965] | 0.925 | 0.975 | [0.913, 0.993] | 0.975 |

## 7. Median certified radius per class (deliverable b)

| dataset | arm | class | n | correct | median r_cert (sd) | IQR | censored | with a witness | most-perturbed feature | median r_cert in its units |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| magic | pwl | g | 41 | 37 | 0.02000 | 0.00000 | 33 | 8 | fDist | 1.4766 |
| magic | pwl | h | 39 | 26 | 0.01000 | 0.02000 | 22 | 17 | fDist | 0.73829 |
| magic | cubic | g | 41 | 39 | 0.01414 | 0.00000 | 40 | 1 | fDist | 1.0441 |
| magic | cubic | h | 39 | 28 | 0.01414 | 0.01414 | 33 | 6 | fDist | 1.0441 |
| drybean | pwl | BARBUNYA | 7 | 7 | 0.02828 | 0.00000 | 7 | 0 |  |  |
| drybean | pwl | BOMBAY | 3 | 3 | 0.02828 | 0.00000 | 3 | 0 |  |  |
| drybean | pwl | CALI | 7 | 7 | 0.02828 | 0.00000 | 6 | 1 | ConvexArea | 872.55 |
| drybean | pwl | DERMASON | 33 | 30 | 0.02828 | 0.00000 | 25 | 8 | ConvexArea | 872.55 |
| drybean | pwl | HOROZ | 10 | 10 | 0.02828 | 0.00000 | 9 | 1 | ConvexArea | 872.55 |
| drybean | pwl | SEKER | 5 | 5 | 0.02828 | 0.00000 | 5 | 0 |  |  |
| drybean | pwl | SIRA | 15 | 12 | 0.02828 | 0.01121 | 10 | 5 | ConvexArea | 872.55 |
| drybean | cubic | BARBUNYA | 7 | 7 | 0.02828 | 0.00000 | 7 | 0 |  |  |
| drybean | cubic | BOMBAY | 3 | 3 | 0.02828 | 0.00000 | 3 | 0 |  |  |
| drybean | cubic | CALI | 7 | 7 | 0.02828 | 0.00000 | 7 | 0 |  |  |
| drybean | cubic | DERMASON | 33 | 29 | 0.02828 | 0.00000 | 31 | 2 | ConvexArea | 872.55 |
| drybean | cubic | HOROZ | 10 | 10 | 0.02828 | 0.00000 | 10 | 0 |  |  |
| drybean | cubic | SEKER | 5 | 5 | 0.02828 | 0.00000 | 5 | 0 |  |  |
| drybean | cubic | SIRA | 15 | 14 | 0.02828 | 0.00000 | 14 | 1 | ConvexArea | 872.55 |
| wdbc | pwl | B | 45 | 44 | 0.02000 | 0.00000 | 42 | 3 | worst_area | 10.609 |
| wdbc | pwl | M | 35 | 34 | 0.02000 | 0.00000 | 33 | 2 | worst_area | 10.609 |
| wdbc | cubic | B | 45 | 45 | 0.02000 | 0.00000 | 44 | 1 | worst_area | 10.609 |
| wdbc | cubic | M | 35 | 34 | 0.02000 | 0.00000 | 35 | 0 |  |  |

The physical column is the class's median certified radius multiplied by the
training standard deviation of the feature its witnesses move most, so the
column has a meaning: *this class is certified against any change smaller than
that, in that feature's own units*.

Two honest caveats on that column.  (i) An `L-inf` witness is a **box corner**,
so every feature moves by exactly `r_break` **in sd units** and "most perturbed"
is a tie there; it is broken by the move in the feature's *own* units,
`|delta_j| * sd_j`, which is what the column is denominated in.  That makes the
choice largely a function of the feature's spread rather than of the class -- a
property of the `L-inf` threat model, not a discovery about beans.  (ii) A class
all of whose points are censored has **no witness at all**, and then the column
is left empty rather than filled from a zero vector.

## 8. Adversarial examples, in words (deliverable c)

Chosen mechanically: per dataset, the correctly-classified point with the
**smallest positive `r_break`** on the `pwl/exact` arm, ties -> smallest test
index.  Each witness below is the one **recorded during the run** -- not a fresh
attack at render time -- and T-FIG re-executes it from the sidecar.

Read the sign column, not the magnitude one: the `L-inf` optimum of a locally
affine margin sits at a **corner** of the box, so the witness moves *every*
feature by exactly `r_break` and the "top 5 by `|delta|`" is one big tie broken
by feature index.  What the witness tells you is the **direction** each feature
had to move, and -- through `sd_j` -- how large that move is in the units a
domain expert would recognise.  Those are very different numbers: on the
`magic` witness below, one and the same
-0.00250 sd is
-0.0004604 in `fConc`, -0.05229 in `fM3Trans`, -0.1265 in `fM3Long`.

> `magic` test point #269 is classified **hadron** and is certified robust at **no rung of the ladder** (`r_cert = 0`: the exact verifier could not certify even the smallest radius, 0.0025 sd).  At **0.00250 sd** it flips: lowering `fConc` by 0.0025 sd (= 0.00046042 in the original units) and lowering `fM3Trans` by 0.0025 sd (= 0.052294 in the original units) makes the network say **gamma** (10 of 10 features move; |delta|_inf = 0.00250 sd).  The witness was re-executed through the network and confirmed.

| feature | delta (sd) | delta (original units) | feature mean | feature sd |
|---:|---:|---:|---:|---:|
| fConc | -0.00250 | -0.00046042 | 0.37986 | 0.18417 |
| fM3Trans | -0.00250 | -0.052294 | 0.50352 | 20.918 |
| fM3Long | -0.00250 | -0.12653 | 10.978 | 50.611 |
| fAsym | -0.00250 | -0.14493 | -5.3593 | 57.973 |
| fSize | -0.00250 | -0.0011877 | 2.8278 | 0.47507 |

> `drybean` test point #805 is classified **DERMASON** and is certified robust at **no rung of the ladder** (`r_cert = 0`: the exact verifier could not certify even the smallest radius, 0.0025 sd).  At **0.00250 sd** it flips: lowering `ShapeFactor4` by 0.0025 sd (= 1.0843e-05 in the original units) and raising `Area` by 0.0025 sd (= 75.934 in the original units) makes the network say **SIRA** (16 of 16 features move; |delta|_inf = 0.00250 sd).  The witness was re-executed through the network and confirmed.

| feature | delta (sd) | delta (original units) | feature mean | feature sd |
|---:|---:|---:|---:|---:|
| ShapeFactor4 | -0.00250 | -1.0843e-05 | 0.99511 | 0.0043372 |
| Area | +0.00250 | +75.934 | 53270 | 30374 |
| MajorAxisLength | -0.00250 | -0.21849 | 320.52 | 87.396 |
| Perimeter | +0.00250 | +0.54656 | 856.09 | 218.62 |
| AspectRation | -0.00250 | -0.00061835 | 1.5837 | 0.24734 |

> `wdbc` test point #35 is classified **malignant** and is certified robust to any `L-inf` perturbation of **0.01414 sd**.  At **0.02000 sd** it flips: raising `mean_radius` by 0.0200 sd (= 0.068492 in the original units) and raising `mean_perimeter` by 0.0200 sd (= 0.47187 in the original units) makes the network say **benign** (30 of 30 features move; |delta|_inf = 0.02000 sd).  The witness was re-executed through the network and confirmed.

| feature | delta (sd) | delta (original units) | feature mean | feature sd |
|---:|---:|---:|---:|---:|
| mean_radius | +0.02000 | +0.068492 | 14.039 | 3.4246 |
| mean_perimeter | +0.02000 | +0.47187 | 91.38 | 23.594 |
| mean_area | -0.02000 | -6.7337 | 644.78 | 336.69 |
| mean_smoothness | -0.02000 | -0.00028493 | 0.096611 | 0.014246 |
| mean_concavity | -0.02000 | -0.001581 | 0.087863 | 0.079052 |

## 9. PCA scatter (deliverable d)

PCA without `sklearn` (it is not installed, and `DESIGN.md` sec.0 forbids adding
dependencies): `U, S, Vt = np.linalg.svd(Xte_std - Xte_std.mean(0),
full_matrices=False)`, scores are the first two columns of `U * S`.
Explained-variance ratios `S[:2]**2 / (S**2).sum()`:
`magic` 40.6 % / 14.2 %, `drybean` 55.7 % / 26.3 %, `wdbc` 54.0 % / 14.7 %.
The scatter uses all 80 points with their recorded radii; it is a
picture of *where the certified margin is thin*.

## 10. MUST-PASS checks

| check | verdict | detail |
|---:|---:|---:|
| T-D1 downloads verified (bytes + SHA-256), parsed shapes and label histograms match sec.3.2 | **FAIL** | magic 19020x11 sha e9314b7ebd4b4b59 hist_ok=True max abs train mean 2.0e-14, max abs train sd-1 9.0e-12 (vs 1e-9; the sec.3.2 epsilon 1e-12/sd alone forces 9.0e-12 on fConc1, sd=0.111), off-grid test 1.66%; drybean 13611x17 sha 0a64eff5be87f48c hist_ok=True max abs train mean 3.3e-13, max abs train sd-1 1.7e-09 (vs 1e-9; the sec.3.2 epsilon 1e-12/sd alone forces 1.7e-09 on ShapeFactor2, sd=0.000594), off-grid test 1.79%; wdbc 569x32 sha d606af411f3e5be8 hist_ok=True max abs train mean 7.2e-15, max abs train sd-1 3.6e-10 (vs 1e-9; the sec.3.2 epsilon 1e-12/sd alone forces 3.6e-10 on se_fractal_dimension, sd=0.00281), off-grid test 1.58% |
| T-D2 both arms train without raising; k* is the argmax of the recorded sweep; parameter counts and per-seed scores recorded | PASS | magic/pwl k*=10 params=1080 test=0.8160 seeds=[0.812, 0.801, 0.816]; magic/cubic k*=10 params=1080 test=0.8570 seeds=[0.857, 0.85, 0.831]; drybean/pwl k*=6 params=1242 test=0.9070 seeds=[0.896, 0.907, 0.904]; drybean/cubic k*=6 params=1242 test=0.9240 seeds=[0.922, 0.912, 0.924]; wdbc/pwl k*=6 params=1728 test=0.9737 seeds=[0.9649, 0.9737, 0.9737]; wdbc/cubic k*=6 params=1728 test=0.9912 seeds=[0.9912, 0.9737, 0.9912] |
| T-S1 every certified rung: margin > 0 and margin <= attack_margin + 1e-6 | PASS | 473/473 certified rungs clear the attainable floor |
| T-S2 every r_break carries a witness re-executed through the network, inside the box, and misclassified | PASS | 56/56 witnesses confirmed; 424 points censored (no break found up to the top rung) |
| T-S3 the pwl/exact arm returns no UNKNOWN on any uncapped rung (decision-completeness, Theorem 1) | PASS | 0 UNKNOWN across 236 exact-mode verdicts; 0 capped rungs counted separately |
| T-S4 monotonicity on the audited subset: ROBUST at rung k implies ROBUST at every rung < k | PASS | 0 non-monotone ladders in 120 audited points |
| T-S5 the certified-accuracy curve never exceeds the empirical curve at the same eps | PASS | 0 violations over 49 (dataset, arm, eps) cells |
| T-S6 r_cert <= r_break everywhere, and bracket ratio <= sqrt(2) on every uncapped pwl/exact point | PASS | 0 r_cert > r_break; 0 uncapped exact points above sqrt(2); 0 exact points had a capped rung (these are the ones allowed to exceed it) |
| T-LADDER the fast ladder search agrees with a verifier call at every rung | PASS | magic/pwl 30 checked, 0 disagree, 138 s; magic/cubic 10 checked, 0 disagree, 18 s; drybean/pwl 30 checked, 0 disagree, 169 s; drybean/cubic 10 checked, 0 disagree, 27 s; wdbc/pwl 30 checked, 0 disagree, 71 s; wdbc/cubic 10 checked, 0 disagree, 70 s |
| T-FIG every figure witness re-executed and confirmed; every annotated certified number read from its row | PASS | n_witness_rechecked=56, n_witness_failed=0, n_annotation_mismatch=0 |

### T-LADDER in detail

| dataset | arm | mode | planned | checked | disagreements | non-monotone | extra wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| magic | pwl | exact | 30 | 30 | 0 | 0 | 138 |
| magic | cubic | hybrid | 10 | 10 | 0 | 0 | 18 |
| drybean | pwl | exact | 30 | 30 | 0 | 0 | 169 |
| drybean | cubic | hybrid | 10 | 10 | 0 | 0 | 27 |
| wdbc | pwl | exact | 30 | 30 | 0 | 0 | 71 |
| wdbc | cubic | hybrid | 10 | 10 | 0 | 0 | 70 |

A shortcut that is not audited is a shortcut that is not trusted: these rows
re-run the **full** ascending ladder with a verifier call at *every* rung and
require the certified rung index to be identical to the fast path's.

## 11. Honest negatives and limitations

- **Not a replication.**  Different optimiser, different epoch budget, different
  `k` grid, subsampled splits.  Same architecture family, same data, same
  `[n_features, k, n_classes]` shape.  Accuracies land in the same range as
  arXiv:2406.14529 reports; that is the whole of the comparison.
- **`N = 80` points per dataset**, so every certified fraction
  carries a Wilson 95 % interval between +/-0.033 and +/-0.104
  wide.  The tables print it and the figure shades it; an 80-point fraction is
  never quoted as if it were a 10,000-point one.
- **424 of 480** point/arm records are **censored**: no rung up to the
  dataset's cost-sized top broke them, so their certified radius is a **lower
  bound** and their bracket has no right-hand end.  They are drawn with a heavier
  edge in the PCA panels and excluded from the bracket statistics.  This is the
  single biggest limitation of the run: the exactness claim of sec.5 is measured
  on 45 points, not on 240.
- **T-D1 fails on `drybean`** and the cause is arithmetic in sec.3.2 itself, not
  in the data: T-D1 demands standardised training std within `1e-9` of 1 while
  sec.3.2 prescribes dividing by `sd + 1e-12`, and the epsilon alone forces
  `|std - 1| = 1e-12 / sd`.  On `ShapeFactor2`
  (`sd = 0.000594`) that is
  `0.000000001683`,
  and the measured deviation matches that prediction to four significant
  figures on all three datasets.  **The gate has not been weakened** -- it is
  reported as failing, with the reason.  The two clauses are incompatible for
  any feature with `sd < 1e-3`; whoever owns sec.3.2 should either drop the
  epsilon (guarding zero-variance features by hand) or state the tolerance
  relative to the smallest feature sd.
- **No rung was ever capped.**  Exact reachability never needed more than `max_stars = 4096` branches at these radii, so no exact certificate here is `censored_below` for that reason -- which is also why the sec.5 bracket has no licence to exceed `sqrt(2)` anywhere, and does not.
- The `pwl` arm is **less accurate** than the `cubic` arm on all three datasets
  (magic 0.8160 vs 0.8570, drybean 0.9070 vs 0.9240, wdbc 0.9737 vs 0.9912).
  That is the price of verifiability, stated in the same table as the
  certificates it buys.
- No stage gate fired: every dataset and both arms ran at full size, and the T-LADDER audit ran at its full planned count.

## 12. Figures

- `results/figures/tutorial/f14_tabular_certified.pdf` / `.png` -- certified
  accuracy vs `eps` (log x over the ladder), one panel per dataset, `pwl/exact`
  in Okabe-Ito blue and `cubic/hybrid` in vermillion, Wilson bands shaded and the
  empirical ceiling dashed in the same colour.
- `results/figures/tutorial/f15_tabular_pca.pdf` / `.png` -- the PCA scatters,
  coloured by certified radius (`cividis`, colourblind-safe), marker by predicted
  class, censored points with a heavier edge, misclassified points as open grey
  markers at `r_cert = 0`.
- `results/figures/tutorial/f16_tabular_witness.pdf` / `.png` -- one row per
  printed adversarial example: the witness delta over the top-10 features, a
  diverging map built from the two Okabe-Ito ends and **centred at zero**, and
  the certified radius drawn as a symmetric band.

## 13. Reproducibility

Every RNG is seeded with a literal from `DESIGN3.md` sec.3: split
`default_rng(1234)`, test points
`default_rng(2424)`, audit sample
`default_rng(3535)`, verifier
`seed=0`, screen `seed = 2424 + 7*idx +
1000*rung`.  Network seeds are [0, 1, 2].  Weights are cached under
`data/tabular/nets/` with a SHA-256 of the concatenated float64 bytes of every
`coef` and `w_base` in layer order and the cache round trip is checked
bit-for-bit.  The witness/PCA vectors live in the sidecar
`results/e12c_tabular_vectors.npz` (96,114 B, sha256
`6974be366abbd7aa...`) so no 30-vector enters the JSON; the JSON
keeps the scalar summaries and the test-set `idx` that reconstructs any vector
exactly.  `--render-only` rebuilds this file and all three figures from
`results/e12c_tabular.json` plus the sidecar and measures nothing.
