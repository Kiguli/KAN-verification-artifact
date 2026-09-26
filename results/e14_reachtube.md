# E14 -- multi-step certified reach tubes on the CS3 Lotka-Volterra KAN-ODE (`e14_reachtube`)

*theory/kanverify-theory.md section 5b, Proposition 3(a) and 3(b); section 8.7*  --  `experiments/e14_reachtube.py`  --  wall **16.83 min** of a 35 min budget  --  271 rows, 173 certified tube steps.

**All MUST-PASS gates passed.**

## What this certifies, and what it does not

This experiment **extends the scope of `results/e5_cs3_lv.md`**, it does
not correct it.  E5-CS3 wrote: *"we verify the learned right-hand side
and its explicit one-step Euler map, not the ODE solution.  A
trajectory-level guarantee would need repeated composition and is not
claimed."*  That sentence was right when it was written.  E14 is the
repeated composition, and Proposition 3 is what licenses it.


**The tube is a certificate about the trained network `N`, not about
the physical Lotka-Volterra field `f_LV`.**  Over the tube region this
run re-measures `max |N - f_LV| = 0.04850` (`pwl`) and `0.02102` (`cubic`) on
4,000 samples, so the two fields are different functions and
physical-Euler trajectories can leave a tube that certifies the network.
They do: see `R-M1` below.  Those escapes are **model error, and their
size is E5-CS3's R3 measurement, not a verifier defect**.  A reader who
wants a guarantee about `f_LV` needs E5-CS3's R3 envelope composed with
this tube; that is a different theorem, named here as future work and
not claimed.


## Deltas restated (DESIGN4 section 0)

* **Delta G/H/I** -- E13's deltas (`crown_member.py`, the
  `e10_competitors.json` naming correction, bound-only witnesses).  Not
  exercised here; E14 imports no E13 module.
* **Delta J** -- every vector lives in `results/e14_reachtube_vectors.npz`
  (sha256 `b625081e83f72c55...`), never in the JSON.
* **Delta K** -- a sampling check falsifies an implementation; it never
  certifies.  Printed in full beside `R-S1`.
* **Delta L** -- **the containment gate is against network-Euler
  trajectories**, at 2,000 initial conditions (ten times the brief's
  floor of 200) and 0 escapes required at every step.  The
  physical-Euler escape count is a separate, reported measurement
  (`R-M1`), never a gate, and widening the tube to absorb it would be a
  misunderstanding of the object.
* **Delta M** -- F20 goes to `results/figures/tutorial/`, PDF **and**
  PNG, Okabe-Ito, audited by `R-FIG` rather than decorated.


## The networks (`R-D1`)

| arm | config | seed | params | held-out RMSE (std) | all seeds | raw test RMSE | <= 0.05 | cached | sha256[:12] | train s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl | G=16, k=1, no base | 2 | 680 | 0.006101079678 | 0.02687, 0.00693, 0.00610 | 0.01754 | True | True | 5886c0afebef | 78.7 |
| cubic | G=5, k=3, +silu | 0 | 360 | 0.003457128344 | 0.00346, 0.00374, 0.00400 | 0.00994 | True | True | a69397634356 | 121.9 |


Every number in that table is re-measured from the loaded weights and
checked against `results/e5_cs3_lv.json` `meta["nets"]` (`e5_reference = True`): chosen seed, held-out RMSE to 1e-12, the full all-seed list and
the parameter count.  The cache is a pure speed-up -- its round trip is
checked bit-for-bit by `weights_sha256` -- and the recorded training
wall is **charged against the budget**, so the headline total is the
cold-run equivalent.


## The composition, and the trap in it (`R-S2`, `R-S3`)

`cs3-lv` is a **regression** case: the network sees the normalised state
`u = (x - x_c)/h` and emits the standardised derivative `z`, with
physical `f_net(x) = mu + sd * N(u)`.  E5-CS3's `euler_star_phys` maps
one step into physical units, which is enough for `k = 1`.  A tube has
to be fed back into the network, so **the map must close in normalised
coordinates**:


```
u_{k+1} = u_k + bias + gain * N(u_k),    bias = (dt/h) * mu = [-0.00537667 -0.01000613],    gain = (dt/h) * sd = [0.01414573 0.01496632]
```


All internal geometry is in `u`; **every reported number, axis label,
`T`/`U` bound and table below is in physical units** `x = x_c + h*u`.
`dt = 0.01` is read from `results/e5_cs3_lv.json` `meta["dt"]` and
asserted, not hard-coded.


`box_star` makes predicate variables `0..n_in-1` **be** the input
coordinates, and `affine_map`, `add_constraints` and `_lift_relaxed`
never permute or drop an existing predicate column.  From `k = 1` on,
`Omega_k.V` is **no longer the identity** -- exact mode refines it,
relaxed mode lifts it -- so E5-CS3's hard-coded `E = [I | 0]` would
propagate the *initial* state instead of the current one.  `euler_step`
zero-pads `Omega_k.V` to the output star's predicate width instead.


`R-S3` is the gate that cannot pass with a wrong `E`: in `exact` mode
the output star **is** the image, not an enclosure, so for 14350 predicate
draws across 574 branch stars at `k in {1,2,3}` the star point and the
network's own forward pass must agree exactly.  Measured worst
disagreement **6.66e-16** against a tolerance of 1e-9 (PASS).


## Discrete-time tubes: the seven arms (Proposition 3(a))

| arm | mode | merge_every | K used | branch stars/step | predicate dim | wall s | s/step | net escapes | stop reason |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/approx/m1 | approx | 1 | 30 | 1-1 | 2-42 | 1.9 | 0.06 | 0 | K |
| cubic/hybrid/m1 | hybrid | 1 | 30 | 1-3 | 2-42 | 2.9 | 0.10 | 0 | K |
| pwl/exact/m1 | exact | 1 | 30 | 1-220 | 2-2 | 129.4 | 4.31 | 0 | K |
| cubic/approx/mInf | approx | inf | 30 | 1-1 | 2-1202 | 186.6 | 6.22 | 0 | K |
| cubic/hybrid/mInf | hybrid | inf | 14 | 1-19 | 2-562 | 187.9 | 13.42 | 0 | numerical_abort |
| pwl/exact/mInf | exact | inf | 2 | 1-704 | 2-2 | 21.6 | 10.80 | 0 | n_stars>400 |
| cubic/approx/m5 | approx | 5 | 30 | 1-1 | 2-202 | 3.7 | 0.12 | 0 | K |


**Numerical aborts** (D55).  An un-merged arm eventually produces a
star whose coordinate LP fails; `Star.bounds` fills `NaN` by design
(`kanverify/star.py:135-138`) and `certified_range` then refuses.  That
is the library declining to return a wrong bound, which is the right
behaviour -- but it is a crash, and E14 survives it rather than
patching `kanverify/`, retrying at looser tolerances, or dropping the
arm from the report.  The abort step is a measurement of how far
correlation-preserving propagation gets before float64 gives out:

| arm | k | stars | predicate dim | exception |
|---:|---:|---:|---:|---:|
| cubic/hybrid/mInf | 15 | 19 | 562 | cannot convert float NaN to integer |


## The exactness price of merging (`R-S8`)

`width_ratio = certified width / sampled width` per coordinate (x, y),
against the 2,000-trajectory sampled network-Euler tube:

| k | pwl/exact/m1 | cubic/hybrid/m1 | cubic/approx/m1 |
|---:|---:|---:|---:|
| 1 | 1.0000, 1.0000 | 1.0020, 1.0028 | 1.0021, 1.0031 |
| 5 | 1.0019, 1.0012 | 1.0115, 1.0172 | 1.0128, 1.0180 |
| 10 | 1.0077, 1.0050 | 1.0265, 1.0376 | 1.0302, 1.0419 |
| 15 | 1.0166, 1.0111 | 1.0445, 1.0633 | 1.0515, 1.0719 |
| 20 | 1.0276, 1.0249 | 1.0670, 1.0985 | 1.0765, 1.1084 |
| 25 | 1.0419, 1.0522 | 1.0955, 1.1426 | 1.1055, 1.1531 |
| 30 | 1.0598, 1.0830 | 1.1273, 1.1963 | 1.1386, 1.2083 |


The `pwl/exact/m1` column is the quotable one, because its reach
step is **exact** (Theorem 1) and every bit of the growth is
therefore the *merge*: an exact per-step reach operator, box-merged
every step, gives away **6.0% of the tube width in x and 8.3% in
y over 30 steps**.  Uncontaminated by relaxation error -- which is
what makes it a clean measurement of the wrapping effect.


**The merge price, in both directions, on the one arm where both
are feasible** (`cubic/approx`, at `k = 30`): un-merged x-width
`0.320167` against merged `0.337856`, so merging costs **5.5%** of the
width -- and it buys a **100x speed-up** (1.9 s against 186.6 s) and
a predicate of dimension 42 instead of 1202.  Neither half of that
sentence is reportable without the other.


**Star-count growth, with and without the per-step merge:**

| arm | branch stars per step k=0,1,2,... | max | max predicate dim | last step ratio |
|---:|---:|---:|---:|---:|
| cubic/approx/m1 | 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 ... | 1 | 42 | 1.00 |
| cubic/hybrid/m1 | 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2 ... | 3 | 42 | 2.00 |
| pwl/exact/m1 | 1, 189, 188, 189, 197, 220, 210, 212, 204, 199, 196, 190, 188, 188, 182 ... | 220 | 2 | 1.02 |
| cubic/approx/mInf | 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 ... | 1 | 1202 | 1.00 |
| pwl/exact/mInf | 1, 189, 704 | 704 | 2 | 3.72 |
| cubic/hybrid/mInf | 1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19 | 19 | 562 | 1.12 |
| cubic/approx/m5 | 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 ... | 1 | 202 | 1.00 |


## Continuous time (Proposition 3(b))

Lemma 10 gives `phi'` as a spline of degree `k-1` on the **same** knots,
obtained here the cheap exact way -- differentiating the per-cell power
basis `layer.pieces()` returns, which is `(poly * arange(deg+1))[..., 1:]`
-- so there is no re-derivation of the B-spline recurrence and no new
code in `kanverify/`.  The base branch contributes `w_base * silu'`.


Two certified constants (`R-D3`).  `SILU1_RANGE = (-0.099839320128528433, 1.0998393201285284)` is the
exact envelope of `silu'`; measured here on a 200,001-point grid over
`[-40, 40]`: `[-0.099839319, 1.099839319]`.  **`SILU2_LIP = 0.5`, i.e. `sup |silu''| =
0.5`, attained at `x = 0`** -- measured sup `0.5000000` at `x = 0.0000`.  That
second constant is **new** relative to `theory` section 3 Lemma 9(ii):
it is what lets `certified_range` run on `phi'` at all, i.e. Lemma 9
extended one order.  It is asserted numerically at start-up with a 1e-9
slack and is never raised to make a gate pass.


One caveat stated rather than glossed: for the **degree-1** arm `phi'`
is piecewise *constant*, hence discontinuous at the knots, and
`certified_range`'s Lipschitz-sampling certificate assumes continuity.
The derivative is therefore ranged **cell by cell** and the per-cell
ranges unioned, which encloses the Clarke generalised derivative -- and
that is exactly the object the a.e. Taylor remainder of Proposition 3(b)
needs at a knot.  Applying `certified_range` across a knot would have
been unsound.


`M_k` by sign-aware interval products of the certified edge and
derivative ranges (`J_f = diag(sd) (dN/du) diag(1/h)`,
`f in mu + sd*[N]`), on the step's own verified box `H_k`:

| k | pwl/exact/m1  M_k | pwl/exact/m1  delta_k | cubic/hybrid/m1  M_k | cubic/hybrid/m1  delta_k |
|---:|---:|---:|---:|---:|
| 1 | 9.1201 | 4.560e-04 |  |  |
| 5 | 11.5065 | 5.753e-04 |  |  |
| 10 | 10.9024 | 5.451e-04 |  |  |
| 15 | 11.6749 | 5.837e-04 |  |  |
| 20 | 9.0998 | 4.550e-04 |  |  |


So the per-step Taylor bloat is about `5.2e-04` per coordinate against
a tube 0.20-0.32 wide: **the continuous-time certificate costs roughly
0.41% of the tube width per step**.  Worth saying plainly:
the discrete-to-continuous gap is *not* what limits this experiment,
wrapping is.


Inflate-and-check, per step, exactly as Proposition 3(b) prescribes:
`H^(0) = hull(box(Omega_k), box(E(R(Omega_k))))`,
`delta^(0) = (dt^2/2) M(H^(0))`, `H^(j) = H^(0) (+) 2^j delta^(0) B_inf`
for `j = 0..4`, accepting the first `H^(j)` with
`box(Omega_k) (+) dt*[N(H^(j))] subset H^(j)`, where `[N(.)]` is the
certified range of the **physical** field over the box.

Why that check discharges the segment hypothesis, since it is not the
textbook Picard form and the difference is worth naming: `H` is a
**box**, hence convex, and it contains `box(Omega_k)` by construction --
checked per step and recorded as `Hk_contains_Omega`, not assumed.  For
`t` in `[0, dt]` the integral form puts `x(t)` in
`x_k + [t*N_lo, t*N_hi]`, which lies in the convex hull of
`box(Omega_k)` and `box(Omega_k) (+) dt*[N(H)]`, and a convex set
containing both endpoints contains that hull.  So the accepted `H^(j)`
really does contain the continuous segment on `[t_k, t_{k+1}]`.

Inflations needed: pwl/exact/m1: j=4.


### FINDING -- the inflate-and-check **fires**, and D62 says report
it rather than widen the ladder


DESIGN4 D62 predicted this would not happen (*"the hull term
dominates and the check is slack by construction, and if it fires
anyway that is a finding"*).  It fired: `cubic/hybrid/m1` at k = 1, so continuous coverage is certified on [0, 0.00] and the discrete tube runs the full [0, 0.30], `pwl/exact/m1` at k = 22, so continuous coverage is certified on [0, 0.21] and the discrete tube runs the full [0, 0.30].  The protocol is the one
D62 fixes -- record `Hk_certified = False`, stop the **continuous**
tube at `k_fail`, continue the **discrete** tube to `K`, and state
that continuous-time coverage is certified on `[0, (k_fail-1)*dt]`
only.  The ladder was **not** extended past `j = 4` to make the gate
green, and no tolerance was touched.


**Why, with the number.**  At the failing step, with the ladder
exhausted at `j = 4`, the check misses by 1.32e-04 (`cubic/hybrid/m1`, k = 1), 9.11e-05 (`pwl/exact/m1`, k = 22) -- i.e. it is close,
not wildly off.  The driver is **not** the Taylor term:
`delta^(0)` is about 5e-4, while the certified interval range of
the physical field over `H` is 1.50 (`cubic/hybrid/m1`), 1.16 (`pwl/exact/m1`) wide against a true spread
across the tube of order 0.1, so `dt * [N(H)]` alone asks for
about 1.5e-02, 1.2e-02 of inflation -- an order of magnitude more than the
whole ladder can supply from a `delta^(0)` that size.


That width is the dependency blow-up of the **interval**
composition D60 step 2 prescribes (layer-1 edge ranges give
`[z]`, layer-2 edge ranges over `[z]` give `[N]`): it throws away
the correlation between the hidden coordinates that the star
carrier keeps, and the loss compounds as the tube widens -- which
is exactly why the exact `pwl` arm survives to k = 21 on a narrow
tube and the relaxed `cubic` arm fails at k = 1 on a wider one.
**It is the interval enclosure of the field, not the
discretisation error, that limits the continuous-time
certificate here** -- the opposite of what D60's `delta_k` table
alone would suggest, and it is the number the paper should carry.
A tighter `[N(H)]` (a star bound, or E13's CROWN member, instead
of the interval composition) is the fix; substituting one now
would be a design change rather than a run, so it is **reported
rather than made**.


`Star.lift` **alone does not bloat** -- its docstring says the
represented set is unchanged in the old coordinates, because the fresh
generators are zeros.  The two-line generator fix (`V[:, -2:] = I`) is
what turns the lift into an exact Minkowski sum, and `R-S4` checks that
the bloated star's certified box is the un-bloated one widened by
exactly `delta_k` on each side: 21 bloats checked, worst error **5.55e-17**
against 1e-12 (PASS).


## Reach-avoid: the verdict and its certificate numbers

`T` and `U` were chosen **before** any certified tube was computed, from
the *sampled* network-Euler dynamics by the stated rule of DESIGN4 D64,
so the property is a statement about the system rather than about the
verifier.  Stage 3 re-checks admissibility on **this** run's nets and
would stop and report rather than re-choose a box:

| set | box (physical) | min signed L-inf distance to sampled tube | at arm | at k | expected | admissible |
|---:|---:|---:|---:|---:|---:|---:|
| T1 | [0.94, 0.05] .. [4.00, 0.93] | -0.41137 | cubic | 30 | ENTERED | True |
| T2 | [1.05, 0.05] .. [4.00, 0.70] | -0.19578 | cubic | 30 | ENTERED | True |
| U1 | [0.05, 0.05] .. [0.89, 4.00] | +0.01000 | pwl | 0 | AVOID | True |
| U2 | [0.05, 0.05] .. [1.00, 0.55] | +0.04543 | pwl | 20 | AVOID | True |
| U3 | [1.15, 0.80] .. [4.00, 4.00] | -0.03443 | cubic | 14 | REFUTED | True |


**Reach.**  `k*` is the first step at which the whole certified
`Omega_k` sits inside the target.  `T1` exists so the reach half
survives a budget cut to `K = 10`; `T2` is the discriminating target.

| arm | k* (T1) | k* (T2) | T2 censored | U1 | U2 | U3 |
|---:|---:|---:|---:|---:|---:|---:|
| pwl/exact/m1 | 10 | 26 | False | AVOID-PROVED | AVOID-PROVED | intersects at k>=7 |
| cubic/hybrid/m1 | 10 | 27 | False | AVOID-PROVED | AVOID-PROVED | intersects at k>=7 |
| cubic/approx/m1 | 10 | 27 | False | AVOID-PROVED | AVOID-PROVED | intersects at k>=7 |


Sampled first-entry (every one of the 2,000 network-Euler
trajectories inside): `T1` at k = 10, `T2` at k = 26.


Read the `T2` column, which is what the discriminating target is
for.  Against a sampled entry at `k = 26`, the certified horizons
are `pwl/exact/m1` at k* = 26 (+0); `cubic/hybrid/m1` at k* = 27 (+1); `cubic/approx/m1` at k* = 27 (+1).  **The relaxation costs 1 step of horizon, and the exact arm
costs nothing** -- the price of relaxation in the most legible unit a
reach-avoid result has.


**Avoid.**  `U1` and `U2` are the MUST-PASS avoid property (`R-S5`),
tested by LP on **every branch star**, never on the union hull -- for an
un-merged arm the hull would throw away exactly the correlation the star
carries.  A branch whose own LP interval hull is separated from the box
along an axis is disjoint by that separation alone (the hull is an
enclosure, so a positive axis gap is a genuine separating slab); every
branch with a non-positive separation gets the exact emptiness LP.
Certified separations, physical units, minimum over `k <= K` and over
branches:

| arm | min sep from U1 | min sep from U2 | min sep from U3 | emptiness LPs run |
|---:|---:|---:|---:|---:|
| cubic/approx/m1 | +0.01000 | +0.01648 | -0.05852 | 11 |
| cubic/hybrid/m1 | +0.01000 | +0.01794 | -0.05771 | 19 |
| pwl/exact/m1 | +0.01000 | +0.02204 | -0.05301 | 215 |
| cubic/approx/mInf | +0.01000 | +0.02095 | -0.05716 | 11 |
| pwl/exact/mInf | +0.01000 | +0.31260 | +0.03699 | 0 |
| cubic/hybrid/mInf | +0.01000 | +0.11865 | -0.04112 | 43 |
| cubic/approx/m5 | +0.01000 | +0.01725 | -0.05822 | 11 |


**`U3` is not a gate; it is the trichotomy test** (`R-M2`), and it is
false on purpose so that E14 exercises the falsification half of the
contract instead of only ever reporting successes.

| arm | verdict | witness source | witness x0 | enters at k | witness state | re-executed | confirmed in U3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl | AVOID-REFUTED | sample | 1.0977, 0.9473 | 8 | 1.1513, 0.8146 | True | True |
| cubic | AVOID-REFUTED | sample | 1.0977, 0.9473 | 8 | 1.1530, 0.8131 | True | True |


The search may **save work**; it may never **certify** (DESIGN3
Delta C).  Order: the 2,000 sampled trajectories, then the corners of
`X_0`, then 200 extra initial conditions on the face of `X_0` nearest
`U3`; first hit wins.  Every `AVOID-REFUTED` row carries a trajectory
**re-executed from its `x_0` through the true network at report time**
and confirmed to enter `U3` (`R-S6`).  Where a tube intersects `U3` and
no witness is found the verdict is `AVOID-UNKNOWN`, and **no claim is
made that the system enters `U3`** -- only that the over-approximation
does.  An over-approximation touching an unsafe set is not a safety
violation and no sentence in this file says otherwise.


## Containment (`R-S1`) and the physical escapes (`R-M1`)

**`R-S1` (MUST PASS).**  2000 network-Euler trajectories -- `u_{k+1} = u_k
+ (dt/h)*(mu + sd*N(u_k))` -- from 1996 uniform initial conditions plus
the 4 corners of `[0.9, 1.1]^2` (seed 3), inside the tube at **every**
step of **every** arm.  Required: **0 escapes**.  Measured: **0
escapes** over 470000 (arm, step, trajectory) tests.


Membership is tested against the object the arm actually carries: for a
merged arm `Omega_k` **is** the box, so the box test is exact; for an
un-merged arm the box test is run at full 2,000-trajectory strength and
the exact per-branch `Star.contains` LP is run on a subsample (12
trajectories x every step, 372 LP tests, 0 failures), because a
1,200-variable feasibility LP per trajectory per step is not affordable
at 2,000.  Both counts are reported; neither is presented as the other.


> **Delta K, verbatim.**  A sampling gate is a *falsification test for
> the implementation*, not a certificate: sampled points cannot prove
> containment of an uncountable set, and no sentence here suggests
> otherwise.  What it does prove is that a specific, common class of bug
> -- an off-by-one in the predicate padding, a dropped offset, a
> mis-padded generator matrix -- is absent on the sampled trajectories.


**`R-M1` (reported, never gated).**  The same test with the
**physical** Euler map `x + dt*f_LV(x)`:

| arm | k=1 | k=2 | k=5 | k=10 | k=20 | k=30 | total | max excursion (physical) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl/exact/m1 | 3 | 1 | 1 | 0 | 0 | 0 | 10 | 0.00050 |
| cubic/hybrid/m1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00000 |
| cubic/approx/m1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00000 |


The physical trajectories leave the certified tube because **the tube
is a certificate about the learned field, and the escapes are model
error, whose size is E5-CS3's R3 measurement, not a verifier defect**
(`max |N - f_LV|` = 0.04850 `pwl`, 0.02102 `cubic`, re-measured above).
Widening the tube to absorb them would be a misunderstanding of the
object, and is not done.


## Grid support (`R-D2`)

Every step's certified `u`-range and hidden `z`-range must lie strictly
inside the spline support of the layer they feed.  Measured `u`-range
over the whole run: `[-0.5696, -0.3077] x [-0.7860, -0.4684]`; `pwl` layer-1 support `[-1.800, 1.800]`, `cubic` layer-1
support `[-3.520, 3.520]`.  Steps outside support: **0** of 235 (PASS).  The zero tails
never bind here, so Proposition 1's extrapolate-by-zero trap is not
active on this tube -- asserted, not assumed.


## MUST-PASS gates

| gate | what it checks | result | numbers |
|---:|---:|---:|---:|
| R-D1_net_identity | net identity against results/e5_cs3_lv.json (seed, RMSE to 1e-12, all-seed list, params); raw test RMSE <= 0.05 both arms | PASS | e5_reference=True |
| R-D2_support | every step's certified u-range and hidden z-range strictly inside the spline support | PASS | n_steps=235, n_outside=0, u_range=[-0.5696, -0.3077] x [-0.7860, -0.4684], support_pwl=[-1.800, 1.800], support_cubic=[-3.520, 3.520] |
| R-D3_silu_constants | sup|silu''| <= 0.5 + 1e-9 on a 200,001-point grid; silu' envelope inside SILU1_RANGE | PASS | silu2_sup=0.5, silu2_argmax=0, silu1_lo=-0.09984, silu1_hi=1.1, n_grid=200001 |
| R-S1_containment | 2,000 NETWORK-Euler trajectories inside the tube at every step, every arm, 0 escapes | PASS | n_traj=2000, n_tests=470000, esc=0, n_exact=372, n_exact_bad=0, exact_subsample=12, max_excursion=2.193e-16 |
| R-S2_predicate_structure | Omega_0.V == I; o.n_pred >= Omega_k.n_pred at every step and branch | PASS | v_identity=True, npred_monotone=True, n_arms=9 |
| R-S3_exact_composition | exact-mode composition equality, k in {1,2,3}, 25 alpha per branch, <= 1e-9 | PASS | n_steps=3, n_stars=574, n_checked=14350, n_ok=14350, max_abs_err=6.661e-16 |
| R-S4_bloat_exact | the continuous-time bloat is exactly delta_k on each side, to 1e-12 | PASS | n=21, max_err=5.551e-17 |
| R-S5_avoid_U1_U2 | Omega_k disjoint from U1 and U2 for every arm and every k <= K, by per-branch LP | PASS | n_steps=235, n_violations=0, min_sep_U1=0.01, min_sep_U2=0.01648, n_lp=544 |
| R-S6_u3_witness | every AVOID-REFUTED claim carries a trajectory re-executed through the true network and confirmed to enter U3 | PASS | verdict=AVOID-REFUTED, n_witness=2, arms=['pwl', 'cubic'] |
| R-S7_no_truncation | no split_truncated on any exact-mode call; RuntimeError caps counted separately | PASS | n_exact_arms=3, n_runtime_caps=0 |
| R-S8_monotone_containment | width_ratio >= 1 - 1e-9 on every merged step and coordinate | PASS | n=186, min_ratio=1, n_below=0 |
| R-S9_interval_encloses_samples | ADDITION (not in DESIGN4 2.10): the interval machinery behind M_k encloses sampled N and finite-difference Jacobians | PASS | worst_N_excursion=0, worst_J_excursion=0, note=addition, not in DESIGN4 2.10 |
| R-BUDGET | total wall <= 35 min; K used recorded; every reduced or aborted arm a row | PASS | wall_min=16.83, budget_min=35, train_charged_min=3.345, n_stages=11, n_skipped=0, K_used=30 |
| R-FIG_figure_integrity | every drawn witness re-executed; every drawn box read from its row; T/U rectangles match the JSON to 1e-12 | PASS | n_witness=2, witness_ok=True, box_ok=True, tu_ok=True, max_box_err=0, witness_reexec_err=0, witness_in_U3=True |


**`R-M2` (measurement, not a gate)** -- the `U3` trichotomy above.
**`R-M1` (measurement, not a gate)** -- the physical escapes above.
No inter-arm ordering is gated: `pwl/exact` is tighter than
`cubic/hybrid` on *these* tubes, but the two arms are **different
networks** (degree-1 no-base against degree-3 + silu), so the comparison
is not a like-for-like tightness result and is not presented as one.


## Wall clock

| after stage | elapsed min | remaining min |
|---:|---:|---:|
| 1 constants + e5 reference | 0.00 | 35.00 |
| 2 nets (R-D1) | 3.35 | 31.66 |
| 3 sampled tubes + T/U admissibility | 3.36 | 31.64 |
| 4 cubic/approx/m1 + cubic/hybrid/m1 | 3.44 | 31.56 |
| 5 pwl/exact/m1 | 5.59 | 29.41 |
| 6 R-S3 exact composition | 5.96 | 29.04 |
| 7 continuous-time tubes | 10.16 | 24.84 |
| 8 cubic/approx/mInf | 13.28 | 21.73 |
| 9 growth probes | 16.77 | 18.23 |
| 10 cubic/approx/m5 | 16.83 | 18.17 |
| 11 U3 witness search | 16.83 | 18.17 |


No stage was skipped and no arm was reduced for budget: `K = 30`
throughout, the full horizon the design asks for.


Budget **35 min**, measured **16.83 min**, of which **3.34 min** is
the cached training wall charged back in (DESIGN4 D13), so the headline
total is the cold-run equivalent.


## Figure

`figures/tutorial/f20_reachtube.pdf` / `.png`.  (a) phase space,
physical units: `U1`/`U2` hatched, `U3` dashed, `T1`/`T2` outlined with
their `k*`, the `pwl/exact/m1` certified tube as the per-step union of
star polygons (support-function outer clip at 12 directions on the steps
listed in the sidecar, box hull elsewhere -- both are outer, so the drawn
set is never smaller than the certified one), the `cubic/hybrid/m1`
outline, the continuous-time bloated envelope, 200 sampled network-Euler
trajectories, the true LV flow dotted and named as model error, and the
`U3` witness with an arrowhead at the step it enters.  (b) width ratio
against `k` with `1.0` ruled as "exact", branch-star count per step on
a log twin axis, and a cross at every un-merged arm's stop point
annotated with its `stop_reason`.  Both panels carry `K`, `dt`, the
arm's wall clock and its star count.


---

Rows: `kind` = `tube` | `tube_cont` | `arm` | `net` | `constants` | `admissibility` | `model_error` | `rs3` | `u3` | `abort` | `stage` | `skip`.  Vectors: `e14_reachtube_vectors.npz` (Delta B -- no vector goes in the
JSON).  Re-render with `python experiments/e14_reachtube.py --render-only`, which
calls **no** verifier: no `reach`, no `certified_range`, no LP.
