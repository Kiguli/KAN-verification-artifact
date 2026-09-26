# E1 -- Exactness and the price of relaxation

**Claim.** Theorem 1 / Corollary 1 (theory section 8.1): for a piecewise-affine
KAN (`degree=1`, `use_base=False`) star reachability is sound *and complete*, so
`mode="exact"` never returns `UNKNOWN`, its certified margin **is** the true
minimum of the margin over the input box, and every query it fails to prove
comes with a concrete misclassified point.  The three relaxed configurations are
run on the identical queries and are the price of giving that up.

**Task.** `e1-annulus` -- disc vs annulus on `[-1,1]^2`, `[2,6,2]`,
`num_cells=4`, grid `[-1.6, 1.6]`, `epochs=600`, `lr=0.05`, seed 0; identical to
`examples/02_robustness_sweep.py` so the nets match the published sweep.

| arm | degree | base | params | train acc | held-out acc | mode(s) |
|---|---:|---|---:|---:|---:|---|
| `pwl` | 1 | none | 120 | 1.000 | 0.9917 | `exact`, `approx` |
| `cubic` | 3 | silu | 192 | 1.000 | 0.9933 | `hybrid`, `approx` |

Gate (both train accuracies >= 0.99): **PASS**.

**Protocol.** `rng = np.random.default_rng(20)`;
`idx = rng.choice(len(rec["X"]), 120, replace=False)`; the same 120
points at every radius in {0.02, 0.05, 0.1, 0.15, 0.2}, and the
**first 60 of that same list** (a nested subset, so the curves stay
comparable) at eps = 0.3.  `max_stars=20000`, `tighten=True`.  One
`reach` call per query serves the verdict, the certified output box and the
certified margin.  2640 queries in total, 22.9 min of verifier
wall clock (reachability + the property LPs, i.e. the `s / query` column) and
26.1 min end to end including training, the 4000-point
sampling floor and the attack ceiling.  No reduction was needed: 120 points at each of 0.02, 0.05, 0.1, 0.15, 0.2 and the first 60 of the same list at 0.3.

**Timing caveat.**  Summed over the five main radii this run measured
1.76 s/query for `pwl/exact`,
0.13 for `pwl/approx`,
5.32 for `cubic/hybrid` and
0.15 for `cubic/approx`, i.e.
1.05-1.25x the reference figures in `DESIGN.md` section 2
(1.41 / 0.12 / 5.02 / 0.14) -- no material discrepancy, so the environment is
the one the design was validated on.  The excess is nonetheless real and has a
known cause: five other experiment scripts were running on this machine
throughout, so **the wall-clock columns are an upper bound and should not be
quoted as single-process timings**.  Nothing else is affected: star counts,
verdicts, LP counts and both width ratios are deterministic functions of the
weights and the box.

Both width columns are ratios of a certified width to the width spanned by
4000 sampled inputs (seed 7); `logit width` averages over the two
output coordinates, `margin width` is the ratio for `y_0 - y_1`, the quantity
the property is actually about.  Sampling under-reports the true range, so an
exact method lands slightly **above** 1.00 rather than at it.  `margin slack` is
`attack_margin - certified margin`, in logit units: for `exact` it is the
attack's own search error, for the relaxed modes it is relaxation loss.

## Verdicts

| config | eps | n | ROBUST | FALSIFIED | UNKNOWN | verified | verified % | decided | decided % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl / exact | 0.02 | 120 | 114 | 6 | 0 | 114/120 | 95.0% | 120/120 | 100.0% |
| pwl / exact | 0.05 | 120 | 108 | 12 | 0 | 108/120 | 90.0% | 120/120 | 100.0% |
| pwl / exact | 0.10 | 120 | 88 | 32 | 0 | 88/120 | 73.3% | 120/120 | 100.0% |
| pwl / exact | 0.15 | 120 | 72 | 48 | 0 | 72/120 | 60.0% | 120/120 | 100.0% |
| pwl / exact | 0.20 | 120 | 50 | 70 | 0 | 50/120 | 41.7% | 120/120 | 100.0% |
| pwl / exact | 0.30 | 60 | 8 | 52 | 0 | 8/60 | 13.3% | 60/60 | 100.0% |
| pwl / approx | 0.02 | 120 | 114 | 6 | 0 | 114/120 | 95.0% | 120/120 | 100.0% |
| pwl / approx | 0.05 | 120 | 108 | 12 | 0 | 108/120 | 90.0% | 120/120 | 100.0% |
| pwl / approx | 0.10 | 120 | 74 | 32 | 14 | 74/120 | 61.7% | 106/120 | 88.3% |
| pwl / approx | 0.15 | 120 | 45 | 48 | 27 | 45/120 | 37.5% | 93/120 | 77.5% |
| pwl / approx | 0.20 | 120 | 8 | 70 | 42 | 8/120 | 6.7% | 78/120 | 65.0% |
| pwl / approx | 0.30 | 60 | 0 | 52 | 8 | 0/60 | 0.0% | 52/60 | 86.7% |
| cubic / hybrid | 0.02 | 120 | 114 | 6 | 0 | 114/120 | 95.0% | 120/120 | 100.0% |
| cubic / hybrid | 0.05 | 120 | 109 | 11 | 0 | 109/120 | 90.8% | 120/120 | 100.0% |
| cubic / hybrid | 0.10 | 120 | 90 | 29 | 1 | 90/120 | 75.0% | 119/120 | 99.2% |
| cubic / hybrid | 0.15 | 120 | 73 | 47 | 0 | 73/120 | 60.8% | 120/120 | 100.0% |
| cubic / hybrid | 0.20 | 120 | 54 | 66 | 0 | 54/120 | 45.0% | 120/120 | 100.0% |
| cubic / hybrid | 0.30 | 60 | 10 | 50 | 0 | 10/60 | 16.7% | 60/60 | 100.0% |
| cubic / approx | 0.02 | 120 | 114 | 6 | 0 | 114/120 | 95.0% | 120/120 | 100.0% |
| cubic / approx | 0.05 | 120 | 109 | 11 | 0 | 109/120 | 90.8% | 120/120 | 100.0% |
| cubic / approx | 0.10 | 120 | 87 | 29 | 4 | 87/120 | 72.5% | 116/120 | 96.7% |
| cubic / approx | 0.15 | 120 | 70 | 47 | 3 | 70/120 | 58.3% | 117/120 | 97.5% |
| cubic / approx | 0.20 | 120 | 48 | 66 | 6 | 48/120 | 40.0% | 114/120 | 95.0% |
| cubic / approx | 0.30 | 60 | 7 | 50 | 3 | 7/60 | 11.7% | 57/60 | 95.0% |

## Cost

| config | eps | n | mean stars | mean LPs | s / query | total s |
|---:|---:|---:|---:|---:|---:|---:|
| pwl / exact | 0.02 | 120 | 2.6 | 2.6 | 0.047 | 5.7 |
| pwl / exact | 0.05 | 120 | 6.0 | 6.0 | 0.112 | 13.5 |
| pwl / exact | 0.10 | 120 | 14.4 | 14.4 | 0.279 | 33.4 |
| pwl / exact | 0.15 | 120 | 26.4 | 26.4 | 0.513 | 61.6 |
| pwl / exact | 0.20 | 120 | 42.2 | 42.2 | 0.809 | 97.0 |
| pwl / exact | 0.30 | 60 | 78.3 | 78.3 | 1.349 | 81.0 |
| pwl / approx | 0.02 | 120 | 1.0 | 1.0 | 0.019 | 2.3 |
| pwl / approx | 0.05 | 120 | 1.0 | 1.0 | 0.023 | 2.8 |
| pwl / approx | 0.10 | 120 | 1.0 | 1.0 | 0.027 | 3.2 |
| pwl / approx | 0.15 | 120 | 1.0 | 1.0 | 0.030 | 3.6 |
| pwl / approx | 0.20 | 120 | 1.0 | 1.0 | 0.031 | 3.7 |
| pwl / approx | 0.30 | 60 | 1.0 | 1.0 | 0.031 | 1.9 |
| cubic / hybrid | 0.02 | 120 | 3.5 | 3.5 | 0.115 | 13.8 |
| cubic / hybrid | 0.05 | 120 | 8.6 | 8.6 | 0.280 | 33.6 |
| cubic / hybrid | 0.10 | 120 | 23.1 | 23.1 | 0.742 | 89.0 |
| cubic / hybrid | 0.15 | 120 | 48.5 | 48.5 | 1.523 | 182.8 |
| cubic / hybrid | 0.20 | 120 | 90.8 | 90.8 | 2.663 | 319.5 |
| cubic / hybrid | 0.30 | 60 | 250.2 | 250.2 | 6.798 | 407.9 |
| cubic / approx | 0.02 | 120 | 1.0 | 1.0 | 0.030 | 3.6 |
| cubic / approx | 0.05 | 120 | 1.0 | 1.0 | 0.029 | 3.5 |
| cubic / approx | 0.10 | 120 | 1.0 | 1.0 | 0.030 | 3.6 |
| cubic / approx | 0.15 | 120 | 1.0 | 1.0 | 0.029 | 3.5 |
| cubic / approx | 0.20 | 120 | 1.0 | 1.0 | 0.030 | 3.6 |
| cubic / approx | 0.30 | 60 | 1.0 | 1.0 | 0.030 | 1.8 |

## Tightness

| config | eps | logit width | margin width | mean margin slack | max margin slack |
|---:|---:|---:|---:|---:|---:|
| pwl / exact | 0.02 | 1.002 | 1.019 | 0.0017 | 0.0235 |
| pwl / exact | 0.05 | 1.004 | 1.021 | 0.0056 | 0.0917 |
| pwl / exact | 0.10 | 1.006 | 1.020 | 0.0239 | 0.1998 |
| pwl / exact | 0.15 | 1.007 | 1.024 | 0.0351 | 0.3139 |
| pwl / exact | 0.20 | 1.009 | 1.027 | 0.0718 | 0.6713 |
| pwl / exact | 0.30 | 1.008 | 1.022 | 0.1063 | 0.7924 |
| pwl / approx | 0.02 | 1.131 | 1.148 | 0.1695 | 1.2898 |
| pwl / approx | 0.05 | 1.357 | 1.382 | 1.1370 | 5.1919 |
| pwl / approx | 0.10 | 1.691 | 1.715 | 4.4156 | 11.3682 |
| pwl / approx | 0.15 | 1.865 | 1.899 | 8.3419 | 17.1127 |
| pwl / approx | 0.20 | 1.869 | 1.905 | 11.2773 | 23.1252 |
| pwl / approx | 0.30 | 1.807 | 1.835 | 14.5233 | 29.9661 |
| cubic / hybrid | 0.02 | 1.069 | 1.089 | 0.0787 | 0.5661 |
| cubic / hybrid | 0.05 | 1.073 | 1.095 | 0.2659 | 1.7477 |
| cubic / hybrid | 0.10 | 1.073 | 1.094 | 0.5429 | 2.5986 |
| cubic / hybrid | 0.15 | 1.077 | 1.096 | 0.8971 | 3.7056 |
| cubic / hybrid | 0.20 | 1.091 | 1.112 | 1.4538 | 6.3119 |
| cubic / hybrid | 0.30 | 1.094 | 1.113 | 2.5455 | 9.9884 |
| cubic / approx | 0.02 | 1.104 | 1.122 | 0.1302 | 0.9995 |
| cubic / approx | 0.05 | 1.184 | 1.210 | 0.7220 | 4.0571 |
| cubic / approx | 0.10 | 1.262 | 1.289 | 2.4659 | 9.2403 |
| cubic / approx | 0.15 | 1.315 | 1.340 | 4.3351 | 19.2806 |
| cubic / approx | 0.20 | 1.348 | 1.375 | 6.1891 | 16.0811 |
| cubic / approx | 0.30 | 1.313 | 1.338 | 8.0377 | 18.1898 |

## Soundness checks

* **S1** `(pwl, exact)` UNKNOWN count at every radius: 0 -- **PASS**
* **S2** FALSIFIED verdicts 858, of which 858 carry a confirmed counterexample; 0 are the Corollary 1 boundary case (exact mode, certified margin exactly 0, no misclassified witness); 0 unexplained -- **PASS**
* **S3** rows with `margin > attack_margin + 1e-6`: 0 (largest `margin - attack_margin` over all 2640 rows: +6.75e-14) -- **PASS**
* **S4** rows with `certified_vs_attainable(...)['sound'] = False`: 0; rows with `check_verdict(...)['sound'] = False`: 0 -- **PASS**
* **S5** `(pwl, exact)` mean margin width per radius: eps 0.02 -> 1.019, eps 0.05 -> 1.021, eps 0.1 -> 1.020, eps 0.15 -> 1.024, eps 0.2 -> 1.027, eps 0.3 -> 1.022 (target [0.99, 1.10]) -- **PASS**
* **S6** rows with `split_truncated`: 0 -- **PASS**

S4 is checked with the `tol=1e-7` of `C.certified_vs_attainable`, and that
tolerance is doing work worth naming: the smallest `certified - sampled` gap
over all 2640 rows and both output coordinates is -3.20e-14.  It is negative
because in exact mode the certified bound **is** an attained value -- the LP
optimum and a sampled point are the same number up to round-off -- so the gap
sits at floating-point resolution against logits of order
78
(a relative error of 4e-16).
That is the expected signature of exactness, not a soundness event; a real
violation would be a gap of the order of the relaxation, which is what the
`margin slack` column measures for the relaxed modes.

## Reading the tables

* **Exact mode is complete, measurably.** Across all 660 `(pwl, exact)` queries there are **0 UNKNOWN**
  verdicts, at every radius up to eps = 0.3.  The same network verified
  in `approx` mode returns 91 UNKNOWN over the same
  queries, and the cubic net 1 in `hybrid` /
  16 in `approx`.  Completeness is a property of the
  propagation, not of the network: same weights, same boxes, only the mode
  differs.
* **The certified margin is the attained margin.** 57.1% of exact queries have `attack_margin - margin <= 1e-6`, and the mean
  gap over all of them is +0.0348 logits
  (median relative gap 2.08e-15); the maximum is
  0.7924, which is the *attack* failing to find the true
  minimiser, not the bound being loose -- the certified value is the LP optimum
  over the exact image, so it can only sit at or below the attacked one.  On the
  scatter that is the diagonal.  The relaxed configurations sit strictly below
  it: mean gap 5.928 (`pwl/approx`),
  0.820 (`cubic/hybrid`),
  3.247 (`cubic/approx`) logits.
* **Width ratio ~1.0.** `(pwl, exact)` mean margin width is
  1.022 (range 1.001-1.188) and mean
  logit width 1.006; the excess over 1.00 is the 4000-sample
  estimate falling short of the true range, which is why S5's window is
  [0.99, 1.10] rather than [1.00, 1.00].  For comparison the mean margin widths
  are 1.630 (`pwl/approx`),
  1.098 (`cubic/hybrid`) and
  1.274 (`cubic/approx`).
* **Every unproved exact query has a witness.** Of 858 FALSIFIED verdicts
  across all configurations, 858 carry a counterexample that
  was re-run through the network and confirmed misclassified, and
  0 are the Corollary 1 boundary case (exact
  reachability, certified minimum exactly 0, so the *strict* property fails with
  no misclassified point).  There is no third category.
* **Splitting buys tightness reliably and decisions sometimes.** On the cubic
  net, `hybrid` is 1.16x tighter than `approx` on the margin, averaged
  over radii; on the pwl net, `exact` proves 91 more queries ROBUST than
  `approx` does over the same 660 queries.  The cost is
  68x
  (cubic) and 19x (pwl) the wall
  clock of the unsplit baseline.  `approx` is not a rival method; it is the
  floor the splitting has to beat, and reporting it stops the splitting modes
  from looking good against nothing.
* **UNKNOWN peaks at the middle radii rather than growing with eps.** On the
  60 points shared by both radii,
  `pwl/approx` decides 65.0% at eps = 0.20 and
  **more** at eps = 0.3, 86.7% --
  a non-monotone curve.  (`cubic/approx`, whose bound is tighter to begin with,
  declines gently instead: 98.3% then
  95.0%.)  The reason is that a large box
  contains grossly misclassified points, so the falsifier returns a witness even
  when the bound is far too loose to prove anything; what a relaxed verifier
  cannot settle are the queries whose *true* margin is small, and those cluster
  at the middle radii.  `exact` decides 100% at every radius, which is the
  difference completeness makes.  Comparisons at eps = 0.3 use the nested
  60-point subset on both sides, never the 120-point denominator.
* **Star count is driven by the grid, not the width.** Mean stars at
  eps = 0.3: 78.3 (`pwl/exact`, 6
  pieces per edge) against
  250.2 (`cubic/hybrid`, `G + 2k = 10`
  pieces).  Both are 1 in `approx`, which is the whole of its speed.

## Figures

* `figures/f1_reach_sets` -- the reach sets at `x0 = [0.55, 0.35]`,
  eps = 0.15, drawn in `(y_0-y_1, y_0+y_1)` coordinates via the exact star
  affine map `M = [[1,-1],[1,1]]` (in raw logit space they are ~1px slivers
  along `y_1 = -y_0` and the panel would look empty).  Outlines are support
  functions in 64 directions; the star counts are
  25 / 46 / 1.  Panel (d) overlays the three and the
  nesting is measured, not assumed: 100.0% of the `cubic/hybrid` outline
  vertices lie inside the single `cubic/approx` star -- same network, strictly
  more splitting, so `hybrid` refines `approx`.  The `pwl/exact` union is a
  *different network's* image (100.0% of its vertices happen to fall
  inside that star) and is drawn for scale, not as a subset.  Both sample clouds
  are shown in panel (d).
* `figures/f3_verified_fraction_e1` -- verified (solid) and decided (dashed)
  fractions vs eps, log x, markers at the measured radii only.  The exact line's
  solid and dashed curves are the two things Theorem 1 separates: what is
  provable falls with eps because the network really does stop being robust,
  while what is *decided* stays at 100%.
* `figures/e1_margin_scatter` -- certified margin (x) vs attack margin (y), one
  point per query (2640 points), **symlog axes on both sides**
  (`linthresh=1`, so the near-zero decisions stay legible next to margins of
  78).  The
  shaded half-plane above `y=x` is the region a sound verifier can never enter;
  0 of 2640 points do.

Cached rows: `e1_exactness.json` (`kind` = `query` | `agg` | `f1_poly` | `f1_cloud`).
Re-render with `python experiments/e1_exactness.py --render-only`, which
measures nothing.
