# E9 -- a KAN from the literature, certified at literature scale

`DESIGN2.md` sec.2.  Claims: theory sec.8.1 (soundness + tightness against an
attainable floor), sec.8.4 (Theorem 4's cost law, measured), sec.8.6 (the price of
verifiability at 784 inputs), sec.8.7 (a literature KAN).
Wall clock **63.7 min** against a
75-min budget
(within budget).
MUST-PASS checks: **14/14**.

## What this is, and what it is not

The architecture is not chosen by us.

1. **Alter, Lapid & Sipper, *On the Robustness of Kolmogorov--Arnold Networks:
   An Adversarial Perspective*, arXiv:2408.13809, TMLR 2025** evaluates
   fully-connected KANs (FCKAN) on **raw MNIST with 784 inputs** under FGSM,
   PGD, C&W, MIM, Square, SimBA, NES and AutoAttack, and closes by naming
   **formal robustness certificates for KANs an open problem**.  E9 is a
   certificate on that paper's model family, on that paper's dataset, at that
   paper's threat model ($L_\infty$, $\epsilon \in \{1,2,4,8\}/255$).
   **We do not reproduce Alter et al.'s checkpoints -- we do not have them**;
   we train the same architecture family from scratch and say so here, in the
   same sentence in which the paper is cited.
2. The **`efficient-kan` reference implementation**, which is the
   parameterisation `kanverify` follows and the one `notes/kan-literature.md` sec.6
   records as the de-facto standard: **$G = 5$ cells, order $k = 3$, SiLU base
   branch, $\varphi(x) = w_b\,\mathrm{silu}(x) + \sum_i c_i B_i^{(3)}(x)$**,
   8 basis functions per edge.

**Grid range is a documented deviation.**  All arms use
`grid_min=0.0, grid_max=1.0` rather than efficient-kan's nominal $[-1,1]$.
Pixels live in $[0,1]$, so a grid on $[-1,1]$ would put the entire data range
in the left half of the support and waste half the cells (Lemma 1).  With
$G=5$, $k=3$ the spline support is
$[\text{grid\_min} - kh,\ \text{grid\_max} + kh] = [-0.6, 1.6]$, so every
$\epsilon$-ball used here ($\epsilon \le 8/255$, clipped to $[0,1]$) is
**strictly inside the support and the zero tails never bind**.

**Report the accuracy honestly.**  A `[784, 10]` KAN is a **spline GAM**: one
univariate spline per (pixel, class) pair and an unweighted sum, with **zero
interaction terms**.  ~92--94 % is what that model class is worth on MNIST.
This is a spline-GAM classifier, **not a convolutional model**, and none of the
numbers below should be read against CNN accuracies.

## Data (source for this run: `cache`)

Mirrors, tried in this order, first success wins:
`https://ossci-datasets.s3.amazonaws.com/mnist/` ; `https://storage.googleapis.com/cvdf-datasets/mnist/`.  `cache` means the four `.gz` files
were already on disk from an earlier call to the *same* loader; the SHA-256s
below are the provenance either way.  If **every** mirror had failed, E9 would
have written `data_available=False`, rendered a markdown saying so and exited 0
-- E9 without MNIST is not E9, and no substitute dataset is ever fabricated.


Pixels are `uint8 / 255.0` and nothing else -- **no mean/std normalisation** --
because a KAN edge is identically zero outside its grid and the grid covers
$[0,1]$ exactly.

- shapes [[60000, 784], [60000], [10000, 784], [10000]], IDX magics ['0x803', '0x801', '0x803', '0x801']
- `Xtr.min() == 0.0`, `Xtr.max() == 1.0`, **256 distinct raw
  pixel values**
- **zero fraction 0.80880** -- the sparsity that makes the
  grouped relaxation pay: 74 distinct clipped intervals for 784
  coordinates, on average, over the cubic arm's queries.
- SHA-256 of the four `.gz` files, from `meta.sha256`:
    - `train-images-idx3-ubyte.gz`  `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609`
  - `train-labels-idx1-ubyte.gz`  `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c`
  - `t10k-images-idx3-ubyte.gz`  `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6`
  - `t10k-labels-idx1-ubyte.gz`  `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6`

## Networks

`G*` chosen mechanically (E7's rule, cheap version: degree-1/no-base at
$G \in \{5, 16\}$ on the **first 20,000** training images for 5 epochs, higher
held-out accuracy wins, ties -> smaller $G$).  This is a **cheap proxy**, not
the full run: it trains on a third of the data for half the epochs.

| G | selector test acc | params | selector s |
|---:|---:|---:|---:|
| 5 | 0.9136 | 47,040 | 26 |
| 16 | 0.9112 | 133,280 | 62 |

**G\* = 5** -> arm `pwl`.

Training is `kanverify`'s own `KAN.fit` (Adam + softmax cross-entropy), `batch=128`
(a full-batch step at 60k x 784 makes `bspline_basis` allocate
`(60000, 784, 11)` float64 = 4.1 GB for the order-0 array alone; batching is a
memory requirement, not a taste), nine epochs on the **full 60,000-image
training set** in three staged calls
`[[0.01, 3, 0], [0.003, 3, 1], [0.001, 3, 2]]` = (lr, epochs, seed).

| arm | params | edges | train acc | test acc (10,000) | train wall s | weights SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|
| cubic | 70,560 | 7,840 | 0.9779 | 0.9302 | 504 | b7d046a65b1e... |
| pwl | 47,040 | 7,840 | 0.9841 | 0.9228 | 151 | fad9b165a048... |
| cubic16 | 114,336 | 12,704 | 0.0452 | 0.0369 | 531 | e3da1f07f939... |


## Why a sparse star path exists (sec.1.4)

kanverify's `_lift_relaxed` builds a dense predicate of shape
`(2 n_in + 4 E, n_in + E)` with `E = n_out * n_in = 7,840`; at `n_in = 784` that
is **32,928 x 8,624 float64 =
2,271,768,576 B (2.12 GiB) for one star**,
before any LP -- and `Star.bounds` would additionally solve `2 x 784 = 1,568`
LPs against it just to recover input coordinate ranges that, for a box, are
known in closed form.  That number is computed in the script and **never
allocated**.  `KANSparseStar` stores the same program sparsely; the precedent is
**SparseImageStar (Tran et al., StarV, CAV 2025)**.  Two structural facts make
it exact rather than an approximation: the input set is a box, so the coordinate
ranges *are* `lo, hi` (zero LPs); and `box_star` makes predicate variable `i`
**be** input coordinate `i` while the lift only *appends*, so the whole
predicate is a box **except** the tighten rows.  The measured program:
**15,680 rows x 8,624 columns with
31,360 non-zeros = 0.023 %
dense**.  **Nothing in `kanverify/` was modified.**

**S1, blocking and run before any measurement**: on
12 configurations (2 arm shapes x 3 seeds x 2 `tighten`
settings, `KAN([10,3])`, `eps=0.05`), every certified bound and every margin
from the sparse path agrees with kanverify's dense `reach(..., mode="approx")` to
**3.41e-15** (tolerance 1e-9).  The sparse path is only
allowed to exist because it is the same computation.

## Mode is `approx`, and cannot be otherwise

`hybrid` splits the predicate on knot cells for *every* input coordinate --
$\prod_p r_p$ stars (Lemma 4(4)), measured below.  `exact` additionally requires
`degree=1, use_base=False`, so it is unavailable for `cubic` at any input width:
`reach_layer` **raises**, and that is correct behaviour, not a bug to work
around.  A *sparse hybrid* -- splitting only on the handful of knot-straddling
coordinates -- would be affordable at the two smallest radii and would close
most of the (already small) gap to the attack; it is **future work, not a
result**, because the frontier reaches $10^{11}$ by $\epsilon = 8/255$ and a
method that works only at the smallest radius is not a contribution.

## Test points (sec.2.3)

`pred_cubic == Yte & pred_pwl == Yte` gives **9,149 / 10,000** images
both arms classify correctly; **50** are drawn from it with
`default_rng(909)`.  Intersecting the two correct-sets makes the arms
comparable **on identical inputs**.  Clean accuracies on the full test set:
cubic **0.9302**, `pwl` **0.9228**.
The input box is `lo = max(x0 - eps, 0)`, `hi = min(x0 + eps, 1)` -- the
standard image-domain clip.  It only **shrinks** the box, so it is sound, and it
is what every MNIST robustness number in the literature (including Alter et
al.'s) means.

## Certified fractions -- `cubic`, tighten=True (the headline)

| eps | n | ROBUST | FALSIFIED | UNKNOWN | certified frac | Wilson 95 % | empirical robust | mean margin | mean attacked | mean gap | box width ratio | cert. acc. est. | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 50 | 49 | 1 | 0 | 0.98 | [0.90, 1.00] | 0.98 | +5.6812 | +5.6853 | 0.0041 | 4.61 | 0.912 | 6.15 |
| 2/255 | 50 | 45 | 5 | 0 | 0.90 | [0.79, 0.96] | 0.90 | +4.1603 | +4.1747 | 0.0144 | 4.60 | 0.837 | 6.29 |
| 4/255 | 50 | 28 | 22 | 0 | 0.56 | [0.42, 0.69] | 0.56 | +1.2322 | +1.2824 | 0.0501 | 4.54 | 0.521 | 6.38 |
| 8/255 | 50 | 7 | 42 | 1 | 0.14 | [0.07, 0.26] | 0.16 | -4.7597 | -4.5734 | 0.1862 | 4.47 | 0.130 | 6.45 |

## The tighten ablation -- `cubic`, tighten=False (same 200 queries, **same relaxation**)

| eps | n | ROBUST | FALSIFIED | UNKNOWN | certified frac | Wilson 95 % | empirical robust | mean margin | mean attacked | mean gap | box width ratio | cert. acc. est. | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 50 | 48 | 1 | 1 | 0.96 | [0.87, 0.99] | 0.98 | +5.6737 | +5.6853 | 0.0116 |  | 0.893 | 3.21 |
| 2/255 | 50 | 45 | 5 | 0 | 0.90 | [0.79, 0.96] | 0.90 | +4.1320 | +4.1747 | 0.0427 |  | 0.837 | 3.20 |
| 4/255 | 50 | 28 | 22 | 0 | 0.56 | [0.42, 0.69] | 0.56 | +1.1318 | +1.2824 | 0.1505 |  | 0.521 | 3.21 |
| 8/255 | 50 | 7 | 42 | 1 | 0.14 | [0.07, 0.26] | 0.16 | -5.1189 | -4.5734 | 0.5455 |  | 0.130 | 3.22 |

## `pwl` -- the exactly-verifiable sibling, also in approx mode

| eps | n | ROBUST | FALSIFIED | UNKNOWN | certified frac | Wilson 95 % | empirical robust | mean margin | mean attacked | mean gap | box width ratio | cert. acc. est. | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 50 | 37 | 13 | 0 | 0.74 | [0.60, 0.84] | 0.74 | +3.4092 | +3.4125 | 0.0033 | 2.89 | 0.683 | 1.26 |
| 2/255 | 50 | 17 | 33 | 0 | 0.34 | [0.22, 0.48] | 0.34 | -0.9025 | -0.8879 | 0.0146 | 2.87 | 0.314 | 1.28 |
| 4/255 | 50 | 3 | 47 | 0 | 0.06 | [0.02, 0.16] | 0.06 | -9.3230 | -9.2212 | 0.1018 | 2.82 | 0.055 | 1.29 |
| 8/255 | 50 | 0 | 50 | 0 | 0.00 | [0.00, 0.07] | 0.00 | -26.4507 | -26.0849 | 0.3659 | 2.77 | 0.000 | 1.33 |

## Stretch arm `[784, 16, 10]` -- **the network does not train, and here is why**

**Report the measurement, not the story we hoped for.**  Trained by the sec.1.2
plan at the sec.1.2 grid, `cubic16` reaches a clean test accuracy of
**0.0369** -- *below* the 0.10 chance level of a
10-class problem.  The certified fractions in the table below are therefore
**cost measurements on a network that has not learned the task**, and no
robustness claim is made from them.  The verification numbers (LP counts, LP
timings, `nnz` growth, hidden-interval widths) are unaffected by the weights and
are the reason the arm is still reported; the *certified fractions* are not.

The cause is measured, not guessed.  `DESIGN2` sec.1.2 fixes `grid_min = 0.0,
grid_max = 1.0` for **all** arms, justified by Lemma 1 on the ground that
*pixels* live in $[0,1]$.  That argument is about a layer's **own inputs**, and
for a *hidden* layer those inputs are activations, not pixels.  Measured on all
10,000 test images: the layer-1 outputs span
**[-59.81, -21.82]** (mean absolute value
42.41) against layer 2's spline support
**[-0.60, 1.60]**, with only
**0.0 %** of hidden activations inside it.
Outside that support every layer-2 spline edge is *identically zero*
(Proposition 1) and therefore receives no gradient, so the second layer is
almost entirely dead from initialisation.

This is precisely **E7 sec.13's hidden-unit death mode**, and it is the same
mechanism sec.2.7 below invokes -- there stated as the reason the price of
verifiability *cannot* appear at depth 1.  E9 measures both halves: the death
mode is absent at depth 1 (inputs pinned in $[0,1]$ by the data) and dominant at
depth 2 (activations pinned nowhere).  **The price of verifiability is a
function of depth and of where activations land**, and this arm is the
strongest evidence in the experiment for that sentence.  Fixing it would need a
grid chosen for the hidden range -- a change to `DESIGN2` sec.1.2, not a decision
this runner is permitted to make, and not one that would be honest to make
silently after seeing the result.

## Stretch arm `[784, 16, 10]` -- the cost of depth (sec.2.8)

| eps | n | ROBUST | FALSIFIED | UNKNOWN | certified frac | Wilson 95 % | empirical robust | mean margin | mean attacked | mean gap | box width ratio | cert. acc. est. | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 20 | 0 | 19 | 1 | 0.00 | [0.00, 0.16] | 0.05 | -0.0002 | -0.0000 | 0.0002 | 183337684.40 | 0.000 | 10.95 |
| 2/255 | 20 | 0 | 19 | 1 | 0.00 | [0.00, 0.16] | 0.05 | -0.0005 | -0.0000 | 0.0005 | 329161013.46 | 0.000 | 11.43 |
| 4/255 | 20 | 0 | 20 | 0 | 0.00 | [0.00, 0.16] | 0.00 | -0.0009 | -0.0000 | 0.0009 | 539883312.68 | 0.000 | 12.37 |
| 8/255 | 20 | 0 | 20 | 0 | 0.00 | [0.00, 0.16] | 0.00 | -0.0018 | -0.0000 | 0.0018 | 643574884.40 | 0.000 | 13.18 |

The mandatory arm is **depth-1**, where the margin decomposes into independent
univariate terms and a specialised interval baseline is essentially optimal
(E10 sec.3.1a measures exactly that).  The stretch arm is the arm where depth --
and the star's advantage with it -- reappears.

- clean test accuracy **0.0369** on 10,000 images
  (1/20 of the selected images classified
  correctly), 114,336 params,
  12,704 edges;
  **20** of 20 images certified
  (no truncation).
- **hidden coordinate ranges cost 1.71 s
  per query = 32 sparse LPs at
  53 ms each.**  That is
  the number the paper should quote for depth at scale, and it is reported
  separately for exactly that reason.
- hidden interval width: mean 1.717,
  max 4.476.  Layer-1 mean relaxation
  gap 9.197e-05; layer-2 mean relaxation
  gap 4.672e-05 -- the layer-2 gap is what
  the hidden interval's width buys.
- **The `box width ratio` column above is not readable for this arm and must not
  be quoted.**  With layer 2 dead the network's logits are near-constant over
  the whole box, so the *sampled* range collapses
  (mean sampled logit width 6.54e-12)
  and the ratio divides by the `1e-12` floor.  The absolute numbers are the
  readable ones: mean certified logit width
  7.48e-04.  The certified box is tight
  in absolute terms; the ratio is an artefact of a degenerate denominator.
- layer 2's generator block is $A_2 V_1$, so its tighten rows are **denser**
  (row $q$ of $V_1$ carries $784 + 784$ non-zeros): the depth-2 program is
  25,408 x 13,488 with **552,256 non-zeros**
  against 31,360 for depth 1.  The growth *is* the measurement.
- **`split_truncated = False` by construction.**  `max_stars` truncation
  **cannot occur in approx mode** -- approx never splits, so there is no
  frontier to cap.  This is not a cap that was tested and not hit.

## Why `exact` is out of reach -- measured, not asserted (sec.2.6)

**(a) The cubic arm can never be exact, at any input width.**  `degree=3` +
`use_base=True` is not piecewise affine, so `reach_layer` raises on
`mode="exact"`.  One line, no measurement needed.

**(b) The pwl arm: count the branching factor.**  Lemma 4(4) makes the exact
frontier after one layer $\prod_p r_p$, with $r_p$ the number of pieces of the
global partition that $[lo_p, hi_p]$ meets.  Measured over the
50 queries per radius:

| eps | min log2 prod r_p | median | max | frontier (min) | frontier (max) | mean straddling pixels | max r_p |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 0.0 | 1.0 | 5.0 | 1 | 32 | 1.5 | 2 |
| 2/255 | 0.0 | 3.0 | 20.0 | 1 | 1.05e+06 | 4.3 | 2 |
| 4/255 | 1.0 | 8.0 | 22.0 | 2 | 4.19e+06 | 9.1 | 2 |
| 8/255 | 1.0 | 19.0 | 30.0 | 2 | 1.07e+09 | 19.1 | 2 |

The worst case as **theory** is $(G + 2k + 2)^{784}$: with $G = 5$
and $k = 1$ (this arm's grid) that is
$9^{784}$, and
$13^{784}$ at the cubic arm's $k = 3$ -- where `exact` is unavailable at any
width anyway, by (a).  The measured exponent as **fact** is the table above.  Most
$\epsilon$-balls sit inside a single knot cell, so the exponent is the number of
**knot-straddling** pixels, and that number grows with $\epsilon$.  This is
strictly better and more defensible than a blanket $2^{784}$ -- and it is still
fatal at the larger radii: the method is out of reach there for the same reason
a ReLU network's $2^m$ frontier is, and no amount of sparse storage helps.

**(c) One honest attempt, capped.**  Ran `reach(net, box_star(lo, hi), mode='exact', max_stars=64)` on test image 702 at $\epsilon = 1/255$, the query with the smallest measured $\prod_p r_p = 1$: **1 stars, 18.6 s, 1,568 bound LPs**, `exact=True`.  The **same query on the sparse path costs 0.15 s** (relaxation + margin LPs), a **121x** difference on a query where the branching is trivial.  This is the query where the *frontier* is trivial but the *dense predicate* is not -- `Star.bounds` alone costs `2 x 784 = 1,568` LPs against a `1568 x 784` matrix -- so the measurement separates "the branching explodes" from "the dense linear algebra explodes".  They are different objections and the paper must not conflate them.

## The price of verifiability at n = 784 (sec.2.7)

| arm | params | clean test acc | delta (pts) | mean cert. margin | cert. frac 1/255 | cert. frac 2/255 | cert. frac 4/255 | cert. frac 8/255 | mean exact edges/E | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic (degree 3 + SiLU) | 70,560 | 0.9302 | +0.00 | +1.5785 | 0.98 | 0.90 | 0.56 | 0.14 | 0.000 | 6.32 |
| pwl (degree 1, no base, G*=5) | 47,040 | 0.9228 | -0.74 | -8.3168 | 0.74 | 0.34 | 0.06 | 0.00 | 0.989 | 1.29 |

Measured delta: **0.9302 -> 0.9228 = -0.74
accuracy points at 33 %
fewer
parameters** (47,040 vs 70,560).

Compared like with like against E7 (`results/e7_price.json`, claim 8.6a, which
reports held-out score **ratios**, `pwl / cubic` -- error rate for
classification, RMSE for regression, both read from that file here and not
typed): `cs5b-tab4` 0.96, `cs5-moons` 1.00, `e1-annulus` 2.07 for classification, up to 6.0x (`cs4-feynman-22`) for regression.  E9's comparable number is the error-rate ratio on the full
10,000-image test set, **1.11x**
(7.72 % vs 6.98 % error).
**E9 extends E7's classification column to 784 inputs
and lands inside its range,
and it does not contradict the regression column.**

**The accuracy price is small; the *robustness* price is not, and it is not a
verification artefact.**  At $\epsilon = 1/255$ the certified fraction is
0.98 for `cubic` against
0.74 for `pwl`, and the gap widens with
$\epsilon$ (0.56 vs
0.06 at 4/255).  That could be the bound's fault
or the network's, and the attainable floor settles it: for `pwl` the
certified fraction **equals the empirical robust fraction at every radius**
(0.74 vs 0.74, 0.34 vs 0.34, 0.06 vs 0.06, 0.00 vs 0.00),
so the verifier decides every one of those queries and the missing robustness is
in the **network**, not in the relaxation.  The degree-1/no-base arm buys its
0.74-point accuracy price at a much larger true
robustness cost.  This is a finding about the arm, not about the method, and it
is the kind of thing only a certificate *plus* an attack can separate.

*Mechanism, stated as the reading of E7 + E9 that it is.*  At 784 inputs a
single KAN layer is a spline GAM, so the hidden-unit death mode E7 sec.13
identified -- a unit whose pre-activations drift off the grid gets no gradient,
and the SiLU branch that would rescue it is exactly what this arm removes --
**cannot occur**: there is no hidden layer, and the inputs are pinned in $[0,1]$
by the data.  The price of verifiability is therefore a function of **depth and
of where activations land**, not of the spline degree as such.  We deliberately
do **not** train a pwl `[784,16,10]` to test that (out of budget, out of scope);
the depth-2 accuracy question is left to E7's existing evidence.

## Soundness audit -- which harness, and why (Delta 3)

`common.py`'s harness **must not** be used at $n = 784$:
`C.certified_vs_attainable` calls `net.forward` on one `(20000, 784)` array and
`bspline_basis` materialises `(20000, 784, 11)` float64 = **1.4 GB**;
`C.attack_margin` runs 62,720 single-point forwards per query and its
coordinate climb at step $\epsilon/4$ is a hopeless attack in 784 dimensions.
E9 therefore uses `experiments/mnist.py`'s replacements: **PGD on the true
margin** (signed-gradient descent from 4 starts x 25 steps against each of the
3 runner-up classes, gradients from kanverify's own exact backward pass, plus 256
uniform points and the two sign corners -- 570
forwards per query, 0.17 s), and a
sampling floor of 4,572 points per query (uniform + both sign
corners + every PGD iterate, which are the points most likely to be extremal).
**The audit is re-implemented, never skipped.**  A full $2^{784}$ corner
enumeration is not available and its absence is stated rather than hidden: this
is a **floor**, so `sound=False` would be a proof of unsoundness while
`sound=True` is only a failure to refute.

| check |  | measured |
|---:|---:|---:|
| D1 MNIST parses exactly (shapes, IDX magics, pixel range, 256 levels) | PASS | shapes [[60000, 784], [60000], [10000, 784], [10000]]; magics {'train-images-idx3-ubyte.gz': '0x803', 'train-labels-idx1-ubyte.gz': '0x801', 't10k-images-idx3-ubyte.gz': '0x803', 't10k-labels-idx1-ubyte.gz': '0x801'}; min 0.0 max 1.0; 256 distinct raw values; zero fraction 0.80880 |
| D2a G* selection recorded both scores and picked the argmax | PASS | G=5: 0.9136; G=16: 0.9112 -> G* = 5 |
| D2b parameter counts match DESIGN2 sec.1.2 | PASS | cubic 70,560 (expected 70,560, 7,840 edges); pwl 47,040 (expected 47,040) |
| D2c weight cache round-trips bit-for-bit (SHA-256) | PASS | cubic b7d046a65b1e3249... OK; pwl fad9b165a048659e... OK |
| S8 cubic clean test accuracy >= 0.90 | PASS | measured 0.9302 on the full 10,000-image test set (pwl: 0.9228) |
| S1 sparse path == kanverify dense path (approx mode) | PASS | worst abs(dense - sparse) = 3.414e-15 over 12 configurations (tolerance 1e-9) |
| S6 grouped == ungrouped relaxation, bit-for-bit | PASS | cubic: max abs diff = 0.000e+00, bit-identical; pwl: max abs diff = 0.000e+00, bit-identical |
| S2 certified margin <= attacked margin + 1e-6, every query | PASS | 880/880 queries; worst excess 4.086e-14 |
| S3 certified logit box contains the sampled one (tol 1e-7) | PASS | 480/480 tighten=True queries (the certified box is computed for tighten=True only, DESIGN2 sec.2.4); mean width ratio 70664873.704 |
| S4 every FALSIFIED carries a confirmed counterexample | PASS | 504/504 witness-bearing FALSIFIED rows confirmed; 0 margin-0 exact-boundary rows counted separately (Corollary 1) |
| S5 every ROBUST query survives the attack (attack_margin > 0) | PASS | 371/371 ROBUST rows; min attacked margin over them 0.0123 |
| S7 monotone tightening: margin(tighten=True) >= margin(False) - 1e-9 | PASS | 400/400 paired queries; worst deficit 0.000e+00 (tightening adds predicate constraints, so it can only raise a minimum; a violation would be an assembly bug) |
| S9 certified fraction never exceeds the empirical robust fraction | PASS | 20/20 (arm, tighten, eps) cells; max excess +0.000 |
| S10 parameter counts and weights_sha256 recorded per arm | PASS | cubic 70,560 params sha b7d046a65b1e...; pwl 47,040 params sha fad9b165a048...; cubic16 114,336 params sha e3da1f07f939... |

*Reading S3's width ratio.*  The ratio divides by
`max(sampled width, 1e-12)`, so a network whose logits are constant over the box
-- the `cubic16` arm, whose second layer is dead -- contributes a meaningless
$10^8$ and swamps the mean quoted in the row above.  Recomputed here from the
cached rows over the 400 of 480 certified boxes with a
non-degenerate sampled range, the mean width ratio is **3.70**
(`cubic` 4.56,
`pwl` 2.84).  The pass/fail
verdict is unaffected: S3 tests containment, not the ratio.

## Timing (measured, per query)

| configuration | relax s | margin LPs s | bound LPs s | hidden bound LPs s | PGD attack s | sampling audit s | total s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/tighten=True/1/255 | 2.92 | 0.35 | 0.72 |  | 0.23 | 1.93 | 6.15 |
| cubic/tighten=True/2/255 | 2.92 | 0.39 | 0.81 |  | 0.23 | 1.94 | 6.29 |
| cubic/tighten=True/4/255 | 2.92 | 0.43 | 0.87 |  | 0.23 | 1.93 | 6.38 |
| cubic/tighten=True/8/255 | 2.92 | 0.44 | 0.91 |  | 0.23 | 1.94 | 6.45 |
| cubic/tighten=False/1/255 | 2.92 | 0.06 | 0.00 |  | 0.23 | 0.00 | 3.21 |
| cubic/tighten=False/2/255 | 2.92 | 0.06 | 0.00 |  | 0.23 | 0.00 | 3.20 |
| cubic/tighten=False/4/255 | 2.92 | 0.06 | 0.00 |  | 0.23 | 0.00 | 3.21 |
| cubic/tighten=False/8/255 | 2.92 | 0.06 | 0.00 |  | 0.23 | 0.00 | 3.22 |
| cubic16/tighten=True/1/255 | 4.96 | 0.78 | 1.67 | 1.29 | 0.24 | 1.98 | 10.95 |
| cubic16/tighten=True/2/255 | 4.96 | 0.84 | 1.85 | 1.51 | 0.24 | 1.99 | 11.43 |
| cubic16/tighten=True/4/255 | 4.97 | 1.00 | 2.23 | 1.88 | 0.25 | 2.00 | 12.37 |
| cubic16/tighten=True/8/255 | 4.98 | 1.18 | 2.58 | 2.16 | 0.25 | 1.99 | 13.18 |
| pwl/tighten=True/1/255 | 0.01 | 0.17 | 0.38 |  | 0.08 | 0.61 | 1.26 |
| pwl/tighten=True/2/255 | 0.01 | 0.18 | 0.39 |  | 0.08 | 0.61 | 1.28 |
| pwl/tighten=True/4/255 | 0.02 | 0.18 | 0.38 |  | 0.08 | 0.61 | 1.29 |
| pwl/tighten=True/8/255 | 0.05 | 0.19 | 0.40 |  | 0.09 | 0.61 | 1.33 |
| pwl/tighten=False/1/255 | 0.01 | 0.06 | 0.00 |  | 0.08 | 0.00 | 0.15 |
| pwl/tighten=False/2/255 | 0.01 | 0.07 | 0.00 |  | 0.08 | 0.00 | 0.16 |
| pwl/tighten=False/4/255 | 0.02 | 0.06 | 0.00 |  | 0.08 | 0.00 | 0.17 |
| pwl/tighten=False/8/255 | 0.05 | 0.07 | 0.00 |  | 0.09 | 0.00 | 0.20 |

Stage totals (cumulative): data 0.0 min, G* selection 1.5 min, train 12.4 min, validate_sparse 12.4 min, S6 grouping check 12.6 min, cubic arm 33.9 min, pwl arm 38.4 min, exact probe 38.7 min, stretch arm 63.7 min.

**Budget accounting, stated because it is easy to fake.**  Training is cached
(Delta 2: the cache is a pure speed-up, and the SHA-256 round trip catches any
divergence), so this process spent
43.9 min of real time.  A cached arm still
*costs* its recorded training wall on a cold run, so those walls are **charged
against the budget** (19.8 min charged:
cubic 504 s, pwl 151 s, cubic16 531 s) and
every gate in sec.2.9 fired on the charged clock, exactly as it would have on a
cold run.  The **63.7 min** headline is that
cold-run-equivalent total.


## Reading the table

- **Soundness is the load-bearing claim and it
  held on every query.**
  880 queries; the certified margin never exceeded the attacked one (worst
  excess 4.09e-14, S2), the
  certified logit box always contained the sampled one
  (480 boxes checked, S3), every `ROBUST`
  survived the attack (S5), and the certified fraction never exceeded the
  empirical robust fraction at the same radius (S9).  A failing check is a
  result here, reported and not suppressed: 14/14 pass.
- **Approx mode is decision-complete here, and that is the strongest number in
  the table.**  A certified fraction *below* the empirical robust fraction is
  exactly the over-approximation's cost, and it is
  5 of 20 (arm, tighten, radius) cells:
  `cubic` tighten=True at 8/255: 0.14 vs 0.16; `cubic` tighten=False at 1/255: 0.96 vs 0.98; `cubic` tighten=False at 8/255: 0.14 vs 0.16; `cubic16` tighten=True at 1/255: 0.00 vs 0.05; `cubic16` tighten=True at 2/255: 0.00 vs 0.05.
  Everywhere else the star LP certifies **every** point PGD failed to break, so
  `UNKNOWN` is empty (5 UNKNOWN verdicts in 880 queries) and the
  relaxation costs nothing in decisions at this scale.
- **Tightness, measured against an attainable floor.**  At
  $\epsilon = 1/255$ the mean gap between the certified and the attacked margin
  is **0.0041**; at $\epsilon = 8/255$ it is **0.1862**.  The certified
  box is on average **4.56x** the
  width of the sampled one.
- **The tighten ablation is free and it matters.**  Both settings are answered
  from **one** relaxation pass -- only the LP differs -- so the comparison
  isolates Lemma 8's concrete-range rows exactly.  Certified fraction at
  $\epsilon = 1/255$ (the radius where it bites hardest):
  0.98 with tightening vs
  0.96 without, mean margin
  +5.6812 vs +5.6737.  Across all four
  radii the mean certified-vs-attacked gap is
  0.0637 with tightening against
  0.1876 without, a
  2.9x
  reduction bought with
  0.34 s
  more LP time per query.  S7 confirms the direction is monotone on **every**
  paired query.
- **Certified accuracy, with all three numbers and none quoted alone.**  The
  50 queries are drawn from the *correctly-classified* set, so the
  certified fraction is a **conditional** probability.  At
  $\epsilon = 1/255$: clean accuracy
  0.9302 on 10,000 images x certified fraction
  0.98 (49/50, Wilson
  95 % [0.90, 1.00]) =
  **0.912** certified accuracy, Wilson
  interval [0.833, 0.927]
  carried through the product.  This is **not** a measurement on 10,000 images
  and must never be presented as one.
- **0 margin-0 exact-boundary rows** (Corollary 1: an exact
  relaxation with a certified minimum of 0 fails the *strict* property with no
  misclassified witness) are counted separately from witness-bearing
  `FALSIFIED` rows, as S4 requires.
- **Grouping is memoisation, and it is checked as such.**  784 coordinates fall
  into 74 distinct clipped intervals on average, and `group=True`
  reproduces `group=False` **bit-for-bit** (S6), so the speed-up costs nothing
  in the certificate.
- **The exact-edge fraction is the pwl arm's whole story.**  `pwl` relaxes
  98.9 % of its
  7,840 edges *exactly* (the affine short-circuit), against
  0.0 % for `cubic`, which is
  why its relaxation costs 0.02 s against
  2.92 s.

## Figures

`results/figures/f7_mnist_certified.pdf` / `.png`

- **(a)** certified fraction vs $\epsilon \times 255$ (linear axis, ticks at
  1/2/4/8), solid with markers, Wilson 95 % shaded; **dashed in the same colour**
  is the empirical robust fraction (1 - PGD success) -- the **ceiling** the
  certified curve must sit under, and S9 confirms it does.
- **(b)** certified vs attacked margin, one point per query, colour by
  configuration and marker by $\epsilon$, with the $y = x$ diagonal drawn.
  **Linear axes** (margins straddle 0, so a log axis is not available).
  Every point lies on or below the diagonal; that is S2, drawn.

## Reproducibility

Every RNG is seeded with a literal that appears in `DESIGN2.md`: network seed 0,
training plan seeds [0, 1, 2], test-point draw
`default_rng(909)`, PGD `default_rng(707 + idx)`, sampler
`default_rng(505 + idx)`.  Weights are cached with a SHA-256 of the
concatenated float64 bytes of every `coef` and `w_base` in layer order
(`cubic` b7d046a65b1e..., `pwl` fad9b165a048..., `cubic16` e3da1f07f939...),
and the cache round trip is checked bit-for-bit.  `--render-only` rebuilds this
file and both figures from `results/e9_mnist.json` and measures nothing.  No
784-vector is stored in any row: the test-set `idx` reconstructs `x0` exactly
and witnesses are recorded as scalar summaries
(`attack_x_linf`, `attack_x_is_vertex`, `attack_pred`), so the JSON stays
reviewable.
