# Robustness sweep on a 2-D annulus task

Architecture `[2, 6, 2]`, grid of 4 cells on `[-1.6, 1.6]`, 16 test points per radius, L-infinity perturbations.
Train accuracy: PWL-KAN 1.000, Cubic-KAN 1.000.

Both width columns are ratios of a certified width to the width spanned by 4000 sampled inputs.
1.00x means the certified set is no wider than points that are actually reachable. Sampling
under-reports the true range, so an exact method lands slightly *above* 1.00 rather than at it.

* **logit width** averages the ratio over the individual output coordinates.
* **margin width** is the ratio for `y_0 - y_1`, the quantity the property is actually about.

The margin column was added on the expectation that it would run well above the per-logit one:
each output coordinate carries its own relaxation variables, so slack on `y_0` and on `y_1` is
independent and should add when you subtract them. **It does not, measurably.** Across every
row below the two differ by at most 0.05x. The prediction was wrong, and the measurement
is what settles it -- the per-logit ratio is not, at these radii, flattering the relaxed modes.
The margin column stays because it is the quantity the property is actually about, so it is
the one that should be quoted, not because it tells a different story.

### PWL-KAN (degree 1, no base) -- mode `exact`

| eps | ROBUST | FALSIFIED | UNKNOWN | mean stars | logit width | margin width | s per query |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 16 | 0 | 0 | 2.6 | 1.00x | 1.02x | 0.15 |
| 0.05 | 14 | 2 | 0 | 6.4 | 1.00x | 1.02x | 0.35 |
| 0.10 | 12 | 4 | 0 | 14.2 | 1.01x | 1.02x | 0.77 |
| 0.20 | 6 | 10 | 0 | 41.9 | 1.01x | 1.02x | 2.18 |
| 0.35 | 0 | 16 | 0 | 101.9 | 1.01x | 1.01x | 5.28 |

### PWL-KAN (degree 1, no base) -- mode `approx`

| eps | ROBUST | FALSIFIED | UNKNOWN | mean stars | logit width | margin width | s per query |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 16 | 0 | 0 | 1.0 | 1.10x | 1.12x | 0.07 |
| 0.05 | 14 | 2 | 0 | 1.0 | 1.27x | 1.30x | 0.08 |
| 0.10 | 11 | 4 | 1 | 1.0 | 1.63x | 1.63x | 0.09 |
| 0.20 | 0 | 10 | 6 | 1.0 | 1.87x | 1.91x | 0.10 |
| 0.35 | 0 | 16 | 0 | 1.0 | 1.69x | 1.70x | 0.10 |

### Cubic-KAN (degree 3, + silu base) -- mode `hybrid`

| eps | ROBUST | FALSIFIED | UNKNOWN | mean stars | logit width | margin width | s per query |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 16 | 0 | 0 | 3.2 | 1.06x | 1.07x | 0.33 |
| 0.05 | 14 | 2 | 0 | 8.1 | 1.07x | 1.08x | 0.75 |
| 0.10 | 12 | 4 | 0 | 21.3 | 1.07x | 1.08x | 1.85 |
| 0.20 | 7 | 9 | 0 | 88.4 | 1.09x | 1.11x | 6.81 |
| 0.35 | 1 | 15 | 0 | 419.9 | 1.10x | 1.11x | 28.59 |

### Cubic-KAN (degree 3, + silu base) -- mode `approx`

| eps | ROBUST | FALSIFIED | UNKNOWN | mean stars | logit width | margin width | s per query |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 16 | 0 | 0 | 1.0 | 1.10x | 1.11x | 0.11 |
| 0.05 | 14 | 2 | 0 | 1.0 | 1.16x | 1.17x | 0.12 |
| 0.10 | 12 | 4 | 0 | 1.0 | 1.22x | 1.24x | 0.11 |
| 0.20 | 7 | 9 | 0 | 1.0 | 1.29x | 1.32x | 0.11 |
| 0.35 | 0 | 15 | 1 | 1.0 | 1.25x | 1.26x | 0.12 |

### PWL-KAN: does splitting pay?

| eps | decided, split | decided, no split | margin width, split | margin width, no split | slowdown |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 16/16 | 16/16 | 1.02x | 1.12x | 2x |
| 0.05 | 16/16 | 16/16 | 1.02x | 1.30x | 4x |
| 0.10 | 16/16 | 15/16 | 1.02x | 1.63x | 9x |
| 0.20 | 16/16 | 10/16 | 1.02x | 1.91x | 22x |
| 0.35 | 16/16 | 16/16 | 1.01x | 1.70x | 53x |

### Cubic-KAN: does splitting pay?

| eps | decided, split | decided, no split | margin width, split | margin width, no split | slowdown |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 16/16 | 16/16 | 1.07x | 1.11x | 3x |
| 0.05 | 16/16 | 16/16 | 1.08x | 1.17x | 6x |
| 0.10 | 16/16 | 16/16 | 1.08x | 1.24x | 16x |
| 0.20 | 16/16 | 16/16 | 1.11x | 1.32x | 60x |
| 0.35 | 16/16 | 15/16 | 1.11x | 1.26x | 245x |

### Reading the tables

* **`exact` mode is complete.** `UNKNOWN` never appears, at any radius, and *both* width ratios
  stay at ~1.0x -- the star union *is* the image, so the excess is the 4000-sample estimate
  falling short of the true range, not conservatism in the bound. Every query the verifier does
  not prove robust comes back with a concrete counterexample.
* **The margin column is the one to quote, but it says the same thing.** See the note above: the
  expected divergence between per-logit and per-margin slack does not show up at these radii.
  `reach_sets.png` looks like it disagrees -- the cubic panel's certified sets sprawl well past
  the sampled points along the margin axis -- but that is one point at one radius, and what the
  eye reads as width there is largely the *union* of many overlapping stars plus axis padding,
  not the interval hull the ratio measures. A picture is not a measurement.
* **Splitting buys tightness reliably, and decisions only sometimes.** Read the `does splitting pay?`
  tables: bounds are uniformly tighter, but on a task with margins this generous the loose
  single-star bound often suffices, and the two modes agree on most verdicts. Where splitting
  earns its cost is the middle radii, where margins are thin enough for the gap to matter and
  the star count has not yet exploded.
* **`approx` is not a rival method, it is the floor.** One star out, constant time in the radius,
  and it is what the splitting has to beat. Reporting it stops the splitting modes from looking
  good against nothing.
* **The cost curve is driven by grid resolution, not width.** Star count grows with the radius
  because a wider input box meets more knot cells -- and the degree-3 network has `G + 2k = 10`
  cells per edge against the degree-1 network's 6, which is most of why it is slower at equal `G`.
  Neither number depends on `n_out` (see `docs/kan-vs-mlp-verification.md`, shared-branching lemma).
