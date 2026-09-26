# E11b -- Slope optimisation: what closing E2's 53% actually buys

`experiments/e11_slope.py` | id `e11_slope` | ablation on `kanverify.relax.parallel_relax`
| measured in 6.1 min | no figure (four tables)

**The question.** `parallel_relax` builds its two parallel affine bounds on the
**chord slope**. E2 part D measured what that costs on one cell: at degree 2 the
chord is exactly optimal (Lemma 6), at degree 3 it is up to
**0.55** (0.53 like-for-like) wider than the
best parallel pair. E11b asks what closing that gap buys *end to end*: certified
margins, verdicts, certified bounds on a case study -- and what it costs.

**The answer, in one line.** On the cells a verifier actually touches the chord is
already optimal far more often than E2's worst case suggests -- it is beaten on
only **4.6%** of 22351 distinct
edge-cells (median suboptimality 0.00%), though where it does lose it
loses by up to **52.4%**, in E2's range. End to end that buys
**0.4%** of the E1 relaxation slack and
**0 verdict flips** across 120 robustness queries and
65 barrier boxes, at **1.4x** the wall clock on E1 and
**1.4x** on CS1. The ablation is a **negative result**, and that is the
useful thing to know before paying for it.

## Method

For each edge, on each cell interval `[l, u]`, the slope `s` is chosen by a
vectorised search (20 gap evaluations per edge) on the **certified**
gap of the residual `e(x) = phi(x) - s x`, certified by
`kanverify.relax.certified_range` with Lipschitz constant `lip + |s|` -- exactly the
quantity `parallel_relax` reports, with the chord slope freed.

`gap(s)` is a max of affine functions of `s` minus a min of affine functions of
`s` plus a term affine in `|s|`: **convex and piecewise linear**, so the search is
a **bisection on the subgradient**, which the same sample that gives the gap also
gives for free (`d gap/ds = x_argmin - x_argmax + sign(s)(u-l)/n`). For a
piecewise-linear objective that converges as `2^-k` where golden section only
manages `0.618^k`; at 20 evaluations that is the difference between an
answer good to ~1e-4 and one good to ~1e-6, and it is what makes the "a minimiser
cannot lose" gate testable at all. The minimiser lies in `[min phi', max phi']`,
so the bracket starts as the finite-difference range of a 513-point sample
padded by 5%, with any endpoint whose subgradient has the wrong
sign replaced by `-+(lip + 1)`, which brackets unconditionally.

The chosen slope is then certified by a genuine `certified_range` call, so
**soundness never depends on the search**. Per edge the optimised pair replaces
the chord pair only where its certified gap is strictly smaller (the chord was
kept on 40558 of 43955 edge relaxations); the raw
pre-fallback gap is recorded, which is what makes gate G2 a measurement of the
search rather than a tautology about that fallback.

The reachability is an **experimental fork** of `kanverify/reach.py` living entirely
in this script (`reach_slope` / `reach_layer_slope` / `_relax_edges_slope`),
hybrid-only, differing from the library in the slope and nothing else; both audit
fixes are intact (no snap-to-exact; positive-width knot slivers kept). `_regions`
and `_lift_relaxed` are imported from `kanverify.reach` rather than copied. Gate G3
below checks the fork against the library in chord mode on
12 queries.

**Networks.** E1: `e1-annulus` cubic (degree 3 + silu, `num_cells=4`), seed
0, train acc 1.0000,
held-out acc 0.9933,
192 params -- the E1 net, same seed rule.
CS1: `cs1-barrier` cubic, seed 1,
test RMSE 0.00454 standardised
(0.00102 raw), 135 params -- the
E5-CS1 net, same seed rule.
Queries: the **first 40** of E1's own 120-point draw
(`default_rng(20)`, `choice(len(X), 120)`) at
eps in {0.05, 0.1, 0.15}, `max_stars=20000`,
`tighten=True`; and E5-CS1's P1 box plus its 64 P2 sub-boxes verbatim.

## E1 cubic net -- 40 points x 3 radii, chord vs optimised slope

| eps | n | chord verdicts | opt verdicts | flips | mean d margin | max d margin | tighter | looser | slack chord | slack opt | slack cut | width chord | width opt | s/q chord | s/q opt | overhead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 40 | 37R/3F/0U | 37R/3F/0U | 0 | +0.0007 | +0.0093 | 15 | 4 | 0.333 | 0.332 | 0.22% | 1.1120 | 1.1118 | 0.234 | 0.325 | 1.4 |
| 0.10 | 40 | 35R/5F/0U | 35R/5F/0U | 0 | +0.0020 | +0.0299 | 13 | 10 | 0.578 | 0.576 | 0.34% | 1.0829 | 1.0828 | 0.649 | 0.899 | 1.4 |
| 0.15 | 40 | 26R/14F/0U | 26R/14F/0U | 0 | +0.0036 | +0.0455 | 14 | 8 | 0.889 | 0.885 | 0.41% | 1.0826 | 1.0825 | 1.304 | 1.756 | 1.3 |

`d margin` = optimised certified margin minus chord certified margin (logits;
positive = tighter). `slack` = attack margin minus certified margin, the
relaxation loss the bound still carries; `slack cut` is how much of it the slope
search removes. `width` is `C.certified_vs_attainable`'s certified/sampled width
ratio over the two logits.

## CS1 barrier net -- P1 initial set, P2 unsafe set (raw units)

| property | boxes | proved chord | proved opt | flips | worst slack chord | worst slack opt | mean d slack | max d slack | tighter | looser | width chord | width opt | s/box chord | s/box opt | overhead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 1 | 1/1 | 1/1 | 0 | 0.006426 | 0.006485 | +5.92e-05 | +5.92e-05 | 1 | 0 | 1.484 | 1.481 | 0.084 | 0.110 | 1.3 |
| P2 | 64 | 64/64 | 64/64 | 0 | 0.022644 | 0.022644 | +4.49e-09 | +2.07e-05 | 7 | 9 | 1.022 | 1.022 | 0.097 | 0.140 | 1.4 |

`slack` is the signed distance from the certified bound to the threshold the
property asks for (`-cert_hi` for P1's `B < 0`, `cert_lo` for P2's `B > 0`), so
`worst slack` is how close the whole property came to failing and `d slack > 0`
means the optimised bound is further from the threshold.

## Per-cell gap reduction -- E2 part D, on the cells a verifier really touches

The 22351 distinct `(layer, input coordinate, interval, output edge)`
relaxations visited by the E1 and CS1 runs (22351 of them with a nonzero chord
gap, which is what the rows below are over). `opt gap` is the gap actually
carried, i.e. `min(chord, searched)`.

| quantity | n edges x cells | median | p90 | p99 | max | mean |
|---:|---:|---:|---:|---:|---:|---:|
| (chord-opt)/opt, certified | 22351 | 0.0000 | 0.0000 | 0.2249 | 0.5243 | 0.0056 |
| (chord-opt)/opt, bare | 22351 | 0.0000 | 0.0000 | 0.2852 | 0.5377 | 0.0069 |
| gap reduction 1 - opt/chord | 22351 | 0.0000 | 0.0000 | 0.1836 | 0.3439 | 0.0045 |

| layer | edges x cells | mean cell width | mean chord gap | mean opt gap | search beat chord | median subopt | max subopt |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2108 | 0.1486 | 0.01587 | 0.01586 | 4.5% | 0.0000 | 0.4843 |
| 1 | 20243 | 0.2210 | 0.06668 | 0.06641 | 4.7% | 0.0000 | 0.5243 |

Worst eight edge-cells by certified suboptimality:

| layer | coord | edge | cell | l | u | chord slope | opt slope | chord gap | opt gap | (chord-opt)/opt |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 1 | 1 | -3.2000 | -2.4318 | 4.8999 | 5.0464 | 0.17659 | 0.11586 | 0.5243 |
| 1 | 1 | 0 | 8 | 2.5810 | 3.2000 | -21.2799 | -21.8574 | 0.57278 | 0.37966 | 0.5086 |
| 1 | 4 | 1 | 2 | -2.0490 | -1.6000 | 4.7615 | 4.8296 | 0.04898 | 0.03248 | 0.5080 |
| 1 | 2 | 0 | 7 | 1.6000 | 1.9195 | -5.5754 | -5.6047 | 0.01509 | 0.01002 | 0.5060 |
| 1 | 1 | 0 | 4 | -0.7673 | 0.0000 | 0.7890 | 0.8167 | 0.03433 | 0.02284 | 0.5033 |
| 1 | 3 | 1 | 1 | -3.0794 | -2.5508 | 5.2105 | 5.2784 | 0.05813 | 0.03873 | 0.5010 |
| 1 | 4 | 0 | 7 | 1.6741 | 1.9828 | -13.1210 | -13.1949 | 0.03716 | 0.02484 | 0.4963 |
| 1 | 4 | 0 | 8 | 2.6376 | 3.2000 | 9.0370 | 9.3003 | 0.24444 | 0.16427 | 0.4880 |

## MUST-PASS checks

| check | value | gate | verdict | what it is |
|---:|---:|---:|---:|---:|
| G1_opt_bounds_sound | 0 | 0 | **PASS** | queries/boxes where the optimised relaxation's certified box failed to contain 4000 sampled outputs |
| G1_opt_verdict_sound | 0 | 0 | **PASS** | queries where check_verdict() rejected the optimised verdict (certified margin above the attacked one, or an unconfirmed counterexample) |
| G2_gap_never_worse | 0 | 0 | **PASS** | edge-cells where the searched gap exceeded the chord gap by more than that edge's own certified search resolution (|gap'| x final bracket width; median 2.9e-07) -- a minimiser cannot lose by more than its resolution, so a nonzero count means the search is broken |
| G2_max_used_excess | 0.000e+00 | <=0 | **PASS** | largest (gap actually used - chord gap): the relaxation keeps the chord per edge unless the search strictly beats it, which it did on 3397 of 43955 edge relaxations |
| G2_max_raw_excess | 1.847e-05 | reported | REPORTED | largest (searched gap - chord gap) before that fallback, absolute -- the search's own resolution, not a soundness event |
| G3_fork_fidelity | 0.000e+00 | 1e-12 | **PASS** | max |fork(chord) - kanverify.reach(hybrid)| over certified margins and output boxes on 12 queries -- the fork differs from the library in the slope and nothing else |
| G4_oracle_agreement | 0.000e+00 | 1e-09 | **PASS** | max |fast oracle - certified_range oracle| over certified margins on 6 queries |
| G5_no_truncation | 0 | 0 | **PASS** | rows with split_truncated |
| G6_cert_le_attack | -1.353e-03 | <=1e-06 | **PASS** | max (certified margin - attack margin) over the optimised E1 queries |
| G7_matches_e1_cache | 0.000e+00 | 1e-12 | **PASS** | max |this run's chord margin - results/e1_exactness.json| over the 120 queries the two experiments share -- same net, same points, same radii, same mode, so they must agree |


## Reading the tables

* **Per cell the chord is optimal far more often than E2's worst case suggests.**
  Over 22351 distinct
  edge-cells the chord slope is a median 0.00% and a maximum
  **52.43%** wider than the searched optimum (like-for-like, with the
  certifier's sampling margin removed from both: median 0.00%, max
  53.77%). E2 part D measured
  53.09% on a synthetic degree-3 layer over whole cells; that
  is a different net and different cells, so the two are the same order rather
  than the same number -- and the *shape* of the distribution matters more than
  its maximum. Only **4.6%** of
  edge-cells improve at all, and 3.6% gain more than 1%: a chord is
  *exactly* optimal wherever `phi - chord` is one-signed, which is every cell on
  which the edge has no interior inflection, and most sub-cells of a cubic
  B-spline clipped by an input box are of that kind. E2's 53% is the worst
  inflected cell of a synthetic layer, not a typical one.
* **End to end it buys almost nothing.** The mean certified margin moves by
  +0.0021 logits over 120 E1 queries (max
  +0.0455), which is 0.35% of the
  mean relaxation slack of 0.600. On CS1 the certified barrier bounds move by
  +9.16e-07
  raw units on average against a worst-case property slack of
  0.0226.
* **Why the two disagree, and this is the finding.** Minimising the *gap*
  minimises the freedom of the fresh predicate variable Theorem 2 introduces --
  the only over-approximation the lift adds. It does **not** minimise the width of
  the certified output interval: the relaxed image is `L_s(X) + Box(gap(s))`, and
  changing `s` moves `L_s(X)` as well. A slope that is better by the E2 metric can
  therefore be neutral, or marginally worse, downstream; the table's `looser`
  column counts exactly that (22 of 120 E1
  queries, 9 of 65 CS1 boxes). Per-edge
  gap minimisation is a *local* surrogate for a *global* objective, and on these
  networks the surrogate is nearly flat where it matters.
* **There was no verdict headroom to win.** Both arms decide
  120/120 E1 queries and prove 65/65
  CS1 boxes; `hybrid` already returns no `UNKNOWN` on this net at these radii
  (E1's cache: 1 in 660). A flip would need a query
  whose chord margin sits in
  `[-0.0455, 0)`; **0** of 120 do. The honest reading is not
  "slope optimisation cannot flip verdicts" but "on a net where the chord bound is
  already 0.60 logits from the attack ceiling and the slope search closes
  0.4% of that, the flip probability is negligible".
* **The cost is real.** 1.4x on E1 and 1.4x on CS1 wall clock, for
  20 extra gap evaluations per edge on top of the one
  `parallel_relax` already does, over 21513 searched
  edge-group relaxations (43955 individual edge relaxations). The
  `fast` oracle reuses a single sample of
  `phi` across all 20 candidates -- valid because
  `certified_range`'s grid does not depend on `s` once `n` saturates at
  `n_max=8192` -- and gate G4 confirms it agrees with the literal
  `certified_range`-per-candidate implementation to
  0.0e+00. The literal implementation is
  3.9x the cost of the fast one on the same queries,
  so the numbers above are the *achievable* overhead, not a strawman.
* **What would be worth doing instead.** E2 part A's splitting law: one halving of
  the cell width buys a factor ~4 on the gap, against the ~52% the best
  possible slope buys on the worst cell. Slope optimisation is the wrong lever at
  this scale, and the measurement says so in the same units as the alternative.

## Deviations and limits

1. **Three radii, 40 points.** The design's E1 sweep is 120 points x 6 radii;
   E11b uses the first 40 of the same draw at 3 radii to fit
   the budget. The points are a nested prefix of E1's list, so any row here is
   comparable to the corresponding E1 row.
2. **P3 and the pwl arm are out of scope.** The ablation is about the *cubic*
   relaxation; `pwl/exact` has no relaxation to optimise (its gap is identically
   zero and the fast path fires), and P3 exercises the controller net, not the
   barrier property the question is about.
3. **The search is per-edge and greedy.** It minimises each edge's gap
   independently; a joint optimisation over the layer (or a slope chosen to
   minimise the downstream LP objective, as alpha-CROWN does) is a different and
   strictly stronger method, and this experiment does not bound what that would
   buy. What it does show is that the *gap* -- the quantity Lemma 6 and E2 are
   about -- is not the bottleneck.
4. **`opt_gap` is certified, E2's was not.** E2 part D compared a certified chord
   gap against an uncertified sampled optimum. Here both sides are certified by
   `certified_range`, and the bare columns (certifier's margin removed from both)
   are reported next to the raw ones, so the comparison against E2's
   0.53 is like-for-like.

Cached rows: `e11_slope.json` (`kind` = `e1` | `cs1` | `gap`).
Re-render with `python experiments/e11_slope.py --render-only`, which measures
nothing.
