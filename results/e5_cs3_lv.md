# E5-CS3 -- KAN-ODE Lotka-Volterra learned dynamics (`e5_cs3_lv`)

*xdot = 1.5x - xy, ydot = xy - 3y  (Koenig/Kim/Deng, CMAME 2024)*, architecture `[2, 10, 2]` (the KAN-ODEs `[2,10] + [10,2]`, G=5, k=3), operating box `[0.05, 4.0]^2`, Euler step `dt = 0.01`.  Wall clock **669 s**.

## Scoping -- what is and is not verified

We verify the **learned right-hand side** `N` and its explicit one-step
Euler map `S(x) = x + dt*N(x)`.  We do **not** verify the ODE solution:
a trajectory-level guarantee would need repeated composition of `S` (or a
validated integrator carrying its own defect bound), and is not claimed
anywhere here.  R2 is therefore *one-step* positivity -- invariance-
flavoured, not an invariance proof.  Every certified number below is a
bound on the network over a box, reported next to an attainable sampled
floor in the same row.

## Networks

| arm | config | seed | params | train RMSE (std) | test RMSE (std) | test RMSE (raw) | <= 0.05 ? | train s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic | G=5, k=3, +silu | 0 | 360 | 0.00339 | 0.00346 | 0.00994 | True | 120 |
| pwl | G=16, k=1, no base | 2 | 680 | 0.00474 | 0.00610 | 0.01754 | True | 76 |

Held-out RMSE over seeds (0,1,2): `cubic` {0.0035, 0.0037, 0.0040}; `pwl` {0.0269, 0.0069, 0.0061}.  `train_best` picks the best held-out seed, mechanically.


Target magnitudes reach 11.7 over the operating box, so the worst raw-unit
test RMSE of 0.01754 is 0.15% of full scale -- comfortably inside every
property margin used below.


## The one-step map is exact, and free

`box_star` makes predicate variables `0..n_in-1` **be** the input
coordinates; `affine_map` only remaps `V`, `add_constraints` only appends
rows to `(C, d)`, and the relaxation lift `_lift_relaxed` only *appends*
fresh columns.  The input coordinates therefore survive intact to the
output star, and


```
S(x) = x + dt*N(x)   ->   Star(dt*out.c, dt*out.V + E, out.C, out.d),   E = [I_{n_in} | 0]
```


is an affine re-read of the predicate the output star already carries:
no new variables, no extra relaxation, no additional LPs, and no loss of
the correlation between `x` and `N(x)` that an interval-arithmetic
composition would throw away.  This is validated rather than assumed --
for 20 inputs drawn in the R1 box (seed 5), some output star's Euler image
must *contain* the true one-step point, in network units and again in
physical units:

| arm | mode | n_pred | n_in | n_pred >= n_in | input star V = I | contains, net units | contains, physical | helper == DESIGN form | ok |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl | exact | 2 | 2 | True | True | 20 | 20 | True | True |
| cubic | hybrid | 42 | 2 | True | True | 20 | 20 | True | True |
| cubic | approx | 42 | 2 | True | True | 20 | 20 | True | True |


## R1 -- one-step enclosure at the reference state

Raw box `[0.9, 1.1]^2` (the KAN-ODE initial condition `(1,1)`), target
`T = [0.85, 1.15]^2`, `dt = 0.01`.  Sampled boxes use 20000 points plus every
corner (seed 6).


Learned right-hand side `N`, physical units (xdot, ydot):

| config | certified | sampled | width ratio | sound | stars | per layer | s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl/exact | [0.3493, -2.3025] .. [0.6371, -1.6919] | [0.3493, -2.3025] .. [0.6371, -1.6919] | 1.0000 | True | 189 | [1, 189] | 4.54 |
| cubic/hybrid | [0.3296, -2.3039] .. [0.6843, -1.6938] | [0.3601, -2.2942] .. [0.6631, -1.7186] | 1.1153 | True | 2 | [1, 2] | 0.09 |
| cubic/approx | [0.3276, -2.3044] .. [0.6846, -1.6938] | [0.3601, -2.2942] .. [0.6631, -1.7186] | 1.1194 | True | 1 | [1, 1] | 0.04 |


Exact interval range of the **true** LV field on the same box (four
corners, exact): `[0.3600, -2.3100] .. [0.6600, -1.7100]`.


One-step Euler map `S`, physical state space:

| config | certified S | sampled S | width ratio | sound | certified S inside T |
|---:|---:|---:|---:|---:|---:|
| pwl/exact | [0.9035, 0.8811] .. [1.1064, 1.0791] | [0.9035, 0.8811] .. [1.1064, 1.0791] | 1.0000 | True | True |
| cubic/hybrid | [0.9034, 0.8808] .. [1.1068, 1.0793] | [0.9036, 0.8812] .. [1.1066, 1.0791] | 1.0024 | True | True |
| cubic/approx | [0.9033, 0.8808] .. [1.1068, 1.0793] | [0.9036, 0.8812] .. [1.1066, 1.0791] | 1.0026 | True | True |


Sampled box of the **true** Euler step `x + dt*f_LV(x)`: `[0.9036, 0.8811] .. [1.1066, 1.0791]`, inside `T`
(True).  Model error and relaxation error are therefore separable by eye:
true box -> sampled network box is fit error, sampled network box ->
certified box is relaxation.


On `N`, `pwl/exact` returns a width ratio of 1.0000 over 189 stars -- the
certified box *is* the reachable hull, up to the sampling floor.
`cubic/hybrid` sits at 1.1153 with 2 star(s) and `cubic/approx` at 1.1194 with
1: at this box size the two relaxed modes are nearly indistinguishable,
because a normalised half-width of 0.0506 barely spans one knot cell of the
G=5 cubic grid, so `hybrid` has almost nothing left to split.  The `S`
width ratios are all close to 1 for a different and less interesting
reason: the exact `x` term dominates the `dt*N` term by a factor ~69.


## R2 -- one-step positivity near the prey axis

Raw box `[0.05, 0.15] x [0.1, 4.0]`, split into 20 sub-boxes along `y`
(normalised half-widths 0.0253 x 0.0494 -- sized to keep the exact arm near
its measured ~4 s/box point rather than its ~30 s/box point).  Property:
the certified lower bound of `S_0 = x + dt*N_0` is `> 0`, i.e. the learned
one-step map cannot drive the prey population negative.

| config | proved | min certified S_0 | s/box | total s |
|---:|---:|---:|---:|---:|
| pwl/exact | 20/20 | 0.04870 | 1.76 | 35.3 |
| cubic/hybrid | 20/20 | 0.04846 | 0.22 | 4.4 |
| cubic/approx | 20/20 | 0.04816 | 0.04 | 0.9 |


True margin: `xdot = x(1.5 - y)`, so `S_0 = x(1.015 - 0.01y)` and the
bracket stays positive for `y <= 4`; the minimum sits at `x = 0.05`, giving
`S_0 >= 0.05 * 0.975 = 0.04875` -- equivalently the DESIGN bound
`0.05 - 0.01*0.125 = 0.0488`.  Sampling the true one-step map over the 20
sub-boxes gives a minimum of 0.04875, consistent with that.


Per sub-box certified lower bound of `S_0` (physical units); `true min`
is the sampled minimum of the *true* one-step map on the same box:

| box | y lo | y hi | true min S_0 | pwl/exact | cubic/hybrid | cubic/approx | > 0 (pwl/exact) | > 0 (cubic/hybrid) | > 0 (cubic/approx) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.100 | 0.295 | 0.05060 | 0.05033 | 0.05037 | 0.05025 | True | True | True |
| 1 | 0.295 | 0.490 | 0.05051 | 0.05023 | 0.05031 | 0.05027 | True | True | True |
| 2 | 0.490 | 0.685 | 0.05041 | 0.05033 | 0.05024 | 0.05017 | True | True | True |
| 3 | 0.685 | 0.880 | 0.05031 | 0.05011 | 0.04998 | 0.04996 | True | True | True |
| 4 | 0.880 | 1.075 | 0.05021 | 0.04987 | 0.04978 | 0.04973 | True | True | True |
| 5 | 1.075 | 1.270 | 0.05011 | 0.04986 | 0.04963 | 0.04959 | True | True | True |
| 6 | 1.270 | 1.465 | 0.05002 | 0.04989 | 0.04966 | 0.04955 | True | True | True |
| 7 | 1.465 | 1.660 | 0.04992 | 0.04992 | 0.04958 | 0.04955 | True | True | True |
| 8 | 1.660 | 1.855 | 0.04982 | 0.04981 | 0.04960 | 0.04956 | True | True | True |
| 9 | 1.855 | 2.050 | 0.04973 | 0.04957 | 0.04962 | 0.04955 | True | True | True |
| 10 | 2.050 | 2.245 | 0.04963 | 0.04947 | 0.04954 | 0.04952 | True | True | True |
| 11 | 2.245 | 2.440 | 0.04953 | 0.04925 | 0.04951 | 0.04945 | True | True | True |
| 12 | 2.440 | 2.635 | 0.04943 | 0.04943 | 0.04934 | 0.04928 | True | True | True |
| 13 | 2.635 | 2.830 | 0.04934 | 0.04936 | 0.04916 | 0.04911 | True | True | True |
| 14 | 2.830 | 3.025 | 0.04924 | 0.04917 | 0.04912 | 0.04907 | True | True | True |
| 15 | 3.025 | 3.220 | 0.04914 | 0.04902 | 0.04913 | 0.04911 | True | True | True |
| 16 | 3.220 | 3.415 | 0.04904 | 0.04889 | 0.04915 | 0.04905 | True | True | True |
| 17 | 3.415 | 3.610 | 0.04895 | 0.04898 | 0.04886 | 0.04875 | True | True | True |
| 18 | 3.610 | 3.805 | 0.04885 | 0.04882 | 0.04850 | 0.04837 | True | True | True |
| 19 | 3.805 | 4.000 | 0.04875 | 0.04870 | 0.04846 | 0.04816 | True | True | True |


## R3 -- certified approximation-error envelope for the vector field

Per sub-box we certify the enclosure of `N` and compare it against the
**exact** interval range of the true LV right-hand side on the same box.
That range is exact, not sampled: each component is bilinear plus linear
(`x(1.5 - y)` and `y(x - 3)`), so for fixed `y` it is affine in `x` and for
fixed `x` affine in `y`, and both extrema are attained at one of the four
corners.  Asserted, not assumed -- 4000 interior samples per box (seed 10)
must never leave the corner range, and never did (PASS).


Three numbers per component, and they say different things:


- **endpoint gap** = `max(|cert_lo - true_lo|, |cert_hi - true_hi|)`.
  The DESIGN quantity: how far the certified enclosure of the learned field
  sits from the exact range of the true field, endpoint by endpoint.
- **pointwise envelope** = `max(cert_hi - true_lo, true_hi - cert_lo)`.
  A *sound* bound on `|N(x) - f(x)|` for **every** `x` in the sub-box.  It
  is necessarily at least the width of `f`'s own range on the box, so at
  coarse decompositions it measures the grid, not the fit; it tightens
  towards the true error as the grid refines.  Quoted because it is the
  only one of the three that is a pointwise guarantee, and it is quoted
  with its floor rather than alone.
- **sampled max |N - f|** = the attainable floor, 4000 points per box.

| config | grid | domain | norm. half-width | gap xdot | gap ydot | envelope xdot | envelope ydot | sampled err xdot | sampled err ydot | mean width ratio | sound | s/box | total s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl/exact | 10x10 | [1.0, 1.0] .. [3.0, 3.0] | 0.0506 | 0.0392 | 0.4285 | 0.8853 | 0.9661 | 0.1122 | 0.6732 | 1.001 | 100/100 | 3.71 | 370.7 |
| cubic/hybrid | 5x5 | [0.2, 0.2] .. [3.5, 3.5] | 0.1671 | 0.2892 | 0.2985 | 3.2980 | 3.9470 | 0.0230 | 0.0316 | 1.187 | 25/25 | 1.10 | 27.5 |
| cubic/approx | 5x5 | [0.2, 0.2] .. [3.5, 3.5] | 0.1671 | 0.5053 | 0.6185 | 3.4200 | 4.0639 | 0.0230 | 0.0316 | 1.399 | 25/25 | 0.04 | 1.1 |


All figures are maxima over the grid, in physical units.


With `pwl/exact` the certified enclosure *is* the exact range of `N` on
each sub-box (mean width ratio 1.001), so its endpoint gap of 0.4285 contains
no relaxation whatsoever -- it is a pure model-versus-truth range
difference.  For the relaxed modes the endpoint gap mixes the two, and the
excess over the sampled pointwise error (0.2670 for `hybrid`, 0.5869 for
`approx`) is what relaxation plus the unsampled part of the fit error
contributes.


One finding worth not burying: the sampled worst-case error of the `pwl`
net (0.6732, on its own grid) is 21x that of the `cubic` net (0.0316, on its
own -- wider -- grid) even though its raw test RMSE is only 1.8x larger
(0.01754 vs 0.00994).  The exactly-verifiable arm's
error is not spread evenly -- it is concentrated in localised spikes that an
RMSE hides and a certified per-box enclosure does not.  That is a cost of
the degree-1 no-base regime (E7 quantifies it across all tasks), and it is
visible here only because the comparison is against an exact interval range
rather than against an average.


**The two arms use different decompositions, and that asymmetry is itself
the measurement.**  `cubic` runs a 5x5 grid over `[0.2, 3.5]^2` (normalised
half-width 0.167, measured 1.10 s/box in `hybrid`); `pwl/exact` runs a 10x10
grid over the smaller `[1.0, 3.0]^2` (half-width 0.0506, 3.71 s/box).  Exact
reachability at `G=16` on a `[2,10,2]` net costs ~30 s at normalised
half-width 0.125 and ~100 s at 0.25, so a coarse decomposition is simply not
affordable: **the finer grid is what exactness costs here**.  Two
consequences the paper must state plainly.  (i) The two totals (0.4285 vs
0.2985 max endpoint gap) are *not* measured over the same domain and must not
be read as a like-for-like tightness comparison -- the exact arm looks
better partly because its boxes are smaller and its domain excludes the
high-|f| corners.  (ii) What *is* like-for-like is the width ratio, which
each arm reports on its own grid: 1.001 for exact against 1.187 (hybrid) and
1.399 (approx).  Exactness buys a ratio of 1 and pays for it in boxes, not
in looseness.


## Soundness checks

| check | result |
|---:|---:|
| raw test RMSE <= 0.05 for both arms | PASS |
| Euler star contains the true one-step point (20 pts x 3 configs, network and physical units) | PASS |
| every output star has n_pred >= n_in | PASS |
| input star's first n_in columns of V are the identity | PASS |
| pwl/exact width ratio <= 1.05 on R1 | PASS |
| R2 proved on all 20 sub-boxes for pwl/exact and cubic/hybrid | PASS |
| true LV range attained at the four corners (4000 samples/box) | PASS |
| every box: certified interval contains the sampled interval (R1, R2, R3; both N and S) | PASS |
| the same containment re-checked using only the numbers stored in the JSON (enclosures rounded outward, attainable ranges inward) | PASS |
| no split_truncated anywhere | PASS |
| **all of the above** | PASS |


On `cache_sound`, because it is the one check that came out of an audit
rather than out of the design: certified intervals are serialised with
**outward** rounding at 1e-6 and attainable ranges with **inward**
rounding, so every interval in the JSON is still valid after it has been
written down.  Round-to-nearest is not good enough here.  On the exact arm
the certified bound equals the attainable extremum to ~1e-15, so rounding
a certified endpoint to the nearest 1e-6 moves it inward by up to 5e-7 and
the *stored* number stops being a bound -- which an independent re-attack
of the cache duly reported on 86 of the exact arm's rows, all of them at
exactly one half-ulp, and none of them reproducible at full precision.
The verifier was never wrong; the serialisation was.  Reported because a
reader who recomputes from the JSON would otherwise hit it too.


## Reading the table

213 certified boxes across R1/R2/R3 and three configurations, every one
checked against an attainable sampled floor.  Three things to read off.


1. **The one-step map costs nothing.**  Every `S` row shares the star
count and the wall clock of the `N` row above it, because `S` is an affine
re-read of the same predicate rather than a second propagation.  The
certified `S` box at the reference state is `[0.9035, 0.8811] .. [1.1064, 1.0791]` for `pwl/exact`, inside
`T = [0.85, 1.15]^2`, at a width ratio of 1.0000.


2. **Positivity holds with room to spare, and is not vacuous.**  The
tightest certified lower bound on `S_0` over the 20 sub-boxes is 0.04816
(`cubic/approx`), against a sampled true one-step floor of 0.04875.  Breaking it
would need a relaxation gap of more than 4.8 in `N_0` units, where the
true field only reaches 0.375 in magnitude on this strip -- so the margin is
real, but the property is a genuine test rather than a formality.


3. **The error envelope is the SciML-facing number.**  Over `[1.0, 3.0]^2`
the exact arm certifies `|N - f| <= 0.9661` at every point of every sub-box
(xdot 0.8853, ydot 0.9661), against a sampled worst case of 0.6732; over the wider
`[0.2, 3.5]^2` the cubic arm certifies 3.9470 in `hybrid` and 4.0639 in
`approx`, against a sampled 0.0316.  The gap between certified and sampled is
dominated by the width of the true field's own range on a sub-box, which is
why refining the grid -- not improving the fit -- is what tightens it.
These are guarantees about the *vector field*, not about any trajectory.


## Wall clock

| cumulative after | s |
|---:|---:|
| train | 196.6 |
| R1 | 220.2 |
| R2 | 263.4 |
| R3 | 668.6 |


Budget was ~15 min (DESIGN Sec. 8: training 206 s, R1 ~10 s, R2 ~120 s,
R3 ~530 s); measured 669 s.  No reduction in point counts, grid sizes or
sub-box counts was needed.  Reported seconds per box include the LP hull of
the output star union and of its Euler image, not just the propagation.


## Figure

`figures/f6_cs3_lv.pdf` / `.png`.  (a) the 2-D **output** reach set of `N` over the
R1 box: the union of 189 exact stars (`pwl`, filled), the single
`cubic/approx` star (outline) and the 2 `cubic/hybrid` stars between them,
with sampled clouds in grey; axes `(xdot, ydot)`.  Honest caveat: the exact
set belongs to a **different network** from the two relaxed sets (degree-1
no-base vs degree-3 + silu), so it is not nested inside them; only
`hybrid` inside `approx` is a containment, and that pair shares a net.
(b) the one-step Euler image in state space, with the true-flow one-step
points overlaid and `T` outlined; the `S` sets there are dominated by the
exact `x` term, which is exactly why one Euler step is cheap to certify and
why a trajectory-level claim would not be.
