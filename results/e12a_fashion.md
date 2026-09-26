# E12a -- Fashion-MNIST FCKAN: certified robustness, and the tutorial's money figures

`DESIGN3.md` sec.1.  Claims: theory sec.8.1 (soundness + tightness against an
attainable floor), sec.8.7 (a KAN from the literature, second dataset).
Wall clock **31.7 min** against a
45-min budget
(within budget).
MUST-PASS checks: **12/12**.
Figures: `results/figures/tutorial/f10_fashion_gallery.{pdf,png}`,
`results/figures/tutorial/f11_fashion_certified.{pdf,png}`.

## Anchoring -- the architecture family is not chosen by us

**Alter, Lapid & Sipper, *On the Robustness of Kolmogorov--Arnold Networks: An
Adversarial Perspective*, arXiv:2408.13809, TMLR 2025**, Table 1, evaluates
these fully-connected KANs (input 784, output 10) and states that "All the KAN
models were configured with a uniform setting of num knots = 5 and spline
order = 3".  Datasets for the fully-connected arm: **MNIST, FashionMNIST,
KMNIST**; attacks FGSM / PGD / C&W / MIM / Square / SimBA / NES / AutoAttack.

| model | hidden layers | edges | edges x 10 | params (theirs) |  |
|---:|---:|---:|---:|---:|---:|
| FCKAN_small | [64] | 50,816 | 508,160 | 508,160 | OK |
| FCKAN_medium | [256, 1024] | 473,088 | 4,730,880 | 4,730,880 | OK |
| FCKAN_large | [128, 128, 256, 256, 256, 512, 512, 512, 1024, 1024, 1024] | 3,567,616 | 35,676,160 | 35,676,160 | OK |

**The parameter counts confirm the parameterisation, and the script asserts it
rather than taking it on trust** (check `F-A1` in the audit table below).
With `G = 5`,
`k = 3` an `efficient-kan` edge carries `G + k = 8` spline coefficients plus
`w_base` plus `w_spline`, i.e. **10 parameters per edge**;
`FCKAN_small` has `784.64 + 64.10 = 50,816` edges -> `508,160`, and
`FCKAN_medium` has `784.256 + 256.1024 + 1024.10 = 473,088` edges ->
`4,730,880`.  Both are exact, as is `FCKAN_large` (3,567,616 edges ->
35,676,160).  **Where we differ**: `kanverify` has no `w_spline` scaler (it is
absorbed into `coef`), so our per-edge count is **9** with the base branch, and
`C.n_params` counts `coef.size + w_base.size` = **70,560** over
**7,840** edges.

**What E12a is.**  The `[784, 10]` net verified here is the **depth-1 member of
that family** -- same edge parameterisation (`G = 5`, `k = 3`, SiLU base), same
dataset, no hidden layer.  It is a **spline GAM**: one univariate spline per
(pixel, class) pair and an unweighted sum, with **zero interaction terms**.  Its
clean test accuracy is **0.8560**, which is what that model class is worth on
Fashion-MNIST -- roughly multinomial-logistic-regression territory, below the
~0.88-0.91 of an MLP and the ~0.92+ of a CNN.  **None of these numbers should be
read against CNN accuracies, and we do not chase the accuracy.**  We also do
**not reproduce Alter et al.'s checkpoints -- we do not have them**; we train the
same architecture family from scratch and say so in the same sentence in which
the paper is cited.  `FCKAN_small` itself (`[784, 64, 10]`) is out of budget
here: layer-1 relaxation alone scales with `n_out` (3.1 s at `n_out = 10`, 5.0 s
at `n_out = 16`, `results/e9_mnist.md`), so `n_out = 64` is ~20 s/query before
any LP.  E12b attacks the depth question at `n_out = 16` instead.

## A correction, made in public (Delta F, `DESIGN3.md` sec.0.6)

`DESIGN2.md` sec.1.2 -- and `results/e9_mnist.md`, which inherits it -- calls
`eps in {1,2,4,8}/255` "that paper's threat model".  **It is not.**  Alter et
al.'s experimental setup states that for the **grayscale** datasets (MNIST,
FashionMNIST, KMNIST) "an epsilon value of 32/255 was utilized", and
`eps = 8/255` for the multi-channel ones (CIFAR-10, SVHN, ImageNet).  What is
correctly anchored to that paper is the **model family, the parameterisation and
the datasets**; `{1,2,4,8}/255` is the standard certification ladder of the
certified-robustness literature these tables must be comparable with (IBP /
CROWN / GloroKAN), and that is the honest justification for it.
**`results/e9_mnist.md` carries the same misattribution and is the file to be
fixed; E12a does not quietly rewrite E9.**
E12a therefore **certifies** at `{1,2,4,8}/255` and **attacks only** at
`32/255` (below), and every table keeps the two apart.

## Data (source for this run: `cache`)

Mirrors, tried in this order, first success wins:
`http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/` ; `https://storage.googleapis.com/tensorflow/tf-keras-datasets/` ; `https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/`.  `cache` means the four `.gz`
files were already on disk from an earlier call to the *same* loader; the
SHA-256s below are the provenance either way.  The loader is **transcribed**
from `mnist.load_mnist` (that function is MNIST-specific and
`experiments/mnist.py` is read-only): same `_idx` parser, same mirror-loop
shape, same `uint8 / 255.0` scaling, nothing else.  If **every** mirror had
failed, E12a would have written `data_available=False`, rendered a markdown
saying so and exited 0 -- **no substitute dataset is ever fabricated**.

- shapes [[60000, 784], [60000], [10000, 784], [10000]], IDX magics ['0x803', '0x801', '0x803', '0x801'], sizes
  [26421880, 29515, 4422102, 5148] B (all four asserted against `DESIGN3.md` sec.1.2)
- `Xtr.min() == 0.0`, `Xtr.max() == 1.0`, **256 distinct raw
  pixel values**, `np.bincount(Ytr) == [6000, 6000, 6000, 6000, 6000, 6000, 6000, 6000, 6000, 6000]`
- **zero fraction 0.50205**, against MNIST's **0.80880**.
  That difference is not trivia: the grouped relaxation memoises over *distinct
  clipped pixel intervals*, and Fashion-MNIST's denser histogram gives
  **48-188
  groups per image** (mean 124)
  against MNIST's ~74, which is why the relaxation costs
  3.0 s here against MNIST's 2.9 s.  It
  is the cheapest possible illustration of a data-dependent verification cost.
  (`DESIGN3.md` sec.1.2 quotes **103-133** groups per image from its own validation
  run; this run measured
  48-188,
  and the measured number is the one reported.  The direction of the claim --
  denser than MNIST, and more expensive for it -- is unchanged.)
- SHA-256 of the four `.gz` files:
  - `train-images-idx3-ubyte.gz`  `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84`
  - `train-labels-idx1-ubyte.gz`  `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845`
  - `t10k-images-idx3-ubyte.gz`  `346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073`
  - `t10k-labels-idx1-ubyte.gz`  `67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5`

## Network

`KAN([784, 10], seed=0, num_cells=5, degree=3, use_base=True, grid_min=0.0,
grid_max=1.0)` -- **70,560 parameters, 7,840 edges**,
both asserted.  Training is `kanverify`'s own `KAN.fit` (Adam + softmax
cross-entropy), `batch=128` (a memory requirement, not a taste: a
full-batch step at 60k x 784 makes `bspline_basis` allocate `(60000, 784, 11)`
float64 = 4.1 GB for the order-0 array alone), **nine epochs on the full
60,000-image training set** in three staged calls
`[[0.01, 3, 0], [0.003, 3, 1], [0.001, 3, 2]]` = (lr, epochs, seed).

| stage | test acc (10,000) | wall s |
|---:|---:|---:|
| lr=0.01 x3ep seed=0 | 0.8225 | 160 |
| lr=0.003 x3ep seed=1 | 0.8318 | 162 |
| lr=0.001 x3ep seed=2 | 0.8560 | 160 |

Train accuracy **0.9306**, test accuracy **0.8560**,
523 s total (58 s/epoch, against
`DESIGN3.md` sec.1.3's measured 52.9-53.6 s), weights SHA-256
`142d275d4a6ee86c...` (cache round trip
OK).
`DESIGN3.md` sec.1.3 quotes **0.8357 after 3 epochs** as measured on the design
machine; this run's first stage (3 epochs, lr=0.01, seed=0) measured
**0.8225**, and the reported number is always the one
this run measured.  The gate is `>= 0.80` and the model class is the point: a
0.8560 spline GAM is neither surprising nor chased.

**Grid range `[0, 1]` is the documented deviation of `DESIGN2.md` sec.1.2 and its
justification carries over unchanged and correctly**, because this is a depth-1
network whose inputs are pixels: with `G = 5, k = 3` the spline support is
`[grid_min - kh, grid_max + kh] = [-0.6, 1.6]`, so every `eps`-ball used here
(`eps <= 8/255`, clipped to `[0,1]`) **and also the `32/255` attack ball** is
strictly inside the support, and **the zero tails never bind**.  (E12b is where
that argument stops applying, and E12b says so.)

## Test points (sec.1.5)

`pred == Yte` on the full test set gives **8,560 / 10,000** correctly
classified images; **50** are drawn from it with
`default_rng(1212)`.  Class histogram of the sample:
T-shirt/top 5, Trouser 2, Pullover 5, Dress 8, Coat 1, Sandal 6, Shirt 6, Sneaker 6, Bag 3, Ankle boot 8.
**A 50-image sample of a 10-class
problem is not balanced and is not presented as if it were.**  The input box is
`lo = max(x0 - eps, 0)`, `hi = min(x0 + eps, 1)` -- the standard image-domain
clip, which only **shrinks** the box and is therefore sound.

Mode is `approx` on the sparse path and **cannot be otherwise**: `hybrid` would
split on knot cells for every one of 784 coordinates (`prod_p r_p` stars,
Lemma 4(4)) and `exact` additionally requires `degree=1, use_base=False`.
`DESIGN2.md` sec.2.6 measures that claim on MNIST; E12a cites it and does not
re-measure it, except for the one cheap branching statistic below.

## Certified fractions -- the headline

| eps | n | ROBUST | FALSIFIED | UNKNOWN | certified frac | Wilson 95 % | empirical robust | decided | mean margin | median margin | mean attacked | mean gap | box width ratio | cert. acc. est. | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 50 | 43 | 7 | 0 | 0.86 | [0.74, 0.93] | 0.86 | 1.00 | +6.0429 | +4.0202 | +6.0487 | 0.0059 | 5.21 | 0.736 | 6.66 |
| 2/255 | 50 | 34 | 16 | 0 | 0.68 | [0.54, 0.79] | 0.68 | 1.00 | +3.9059 | +1.6903 | +3.9273 | 0.0213 | 5.23 | 0.582 | 6.75 |
| 4/255 | 50 | 20 | 30 | 0 | 0.40 | [0.28, 0.54] | 0.40 | 1.00 | -0.3951 | -2.7097 | -0.3150 | 0.0801 | 5.26 | 0.342 | 6.79 |
| 8/255 | 50 | 1 | 49 | 0 | 0.02 | [0.00, 0.10] | 0.02 | 1.00 | -9.2233 | -11.2960 | -8.8920 | 0.3312 | 5.30 | 0.017 | 6.87 |

**Certified accuracy, with all three numbers and none quoted alone.**  The
50 queries are drawn from the *correctly-classified* set, so the
certified fraction is a **conditional** probability and the product below is an
estimate, **not** a measurement on 10,000 images:

| eps | clean acc (10,000) | x certified frac | ROBUST/n | Wilson 95 % | = certified accuracy est. | Wilson carried through |
|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 0.8560 | 0.86 | 43/50 | [0.74, 0.93] | 0.736 | [0.632, 0.797] |
| 2/255 | 0.8560 | 0.68 | 34/50 | [0.54, 0.79] | 0.582 | [0.464, 0.678] |
| 4/255 | 0.8560 | 0.40 | 20/50 | [0.28, 0.54] | 0.342 | [0.236, 0.461] |
| 8/255 | 0.8560 | 0.02 | 1/50 | [0.00, 0.10] | 0.017 | [0.003, 0.090] |

## The Alter-et-al radius, **attacked and not certified** (sec.1.7a)

At **32/255** -- Alter et al.'s own grayscale budget -- we run
`attack_margin_hd` **only**, on the same 50 images, in
13 s.  Empirical robust fraction
**0/50 = 0.00**
(Wilson 95 % [0.00, 0.07]),
`certified=None`, `method="PGD only"`.
**No certificate is claimed at this radius.**  The certified ladder stops at
8/255, where the certified fraction is
0.02.  This is how the paper gets to mention
their budget without overclaiming: a PGD number is an *upper* bound on
robustness, and the gap between 8/255 and
32/255 is exactly the region where this model class is broken by an
attack we did not have to certify against.

## MNIST vs Fashion-MNIST, same architecture, same protocol

Read from `results/e9_mnist.json` (cubic arm, `tighten=True`), **not re-run**.
Clean accuracy MNIST **0.9302** vs Fashion-MNIST **0.8560**.

| eps | Fashion cert. frac | MNIST cert. frac | Fashion mean gap | MNIST mean gap | Fashion s/query | MNIST s/query | Fashion groups | MNIST groups |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 0.86 | 0.98 | 0.0059 | 0.0041 | 6.66 | 6.15 | 124 | 74 |
| 2/255 | 0.68 | 0.90 | 0.0213 | 0.0144 | 6.75 | 6.29 | 124 | 74 |
| 4/255 | 0.40 | 0.56 | 0.0801 | 0.0501 | 6.79 | 6.38 | 124 | 74 |
| 8/255 | 0.02 | 0.14 | 0.3312 | 0.1862 | 6.87 | 6.45 | 124 | 74 |

## The branching statistic, one line (sec.1.7b)

`r_p = region_counts(knots, lo, hi)` per query -- a vectorised knot count,
microseconds -- makes "why `hybrid` is out of reach here" a measurement on *this*
dataset rather than a citation of E9's.

| eps | min log2 prod r_p | median | max | median frontier | max r_p | mean straddling pixels |
|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 0.0 | 5.5 | 33.0 | 45.3 | 2 | 7.2 |
| 2/255 | 3.0 | 18.0 | 65.0 | 2.62e+05 | 2 | 18.9 |
| 4/255 | 9.0 | 37.5 | 146.0 | 1.94e+11 | 2 | 40.2 |
| 8/255 | 20.0 | 82.5 | 289.0 | 6.84e+24 | 2 | 87.7 |

## The tutorial gallery (sec.1.9), chosen mechanically

c_i = number of radii at which image i is ROBUST.  Sort the selected test indices ascending and take, in this order: the first two with c_i = n_eps ('certified everywhere'), the first two with 1 <= c_i <= n_eps - 1 ('the interesting middle'), the first two with c_i = 0 ('broken at the smallest radius'), subject to the tiebreak that no class may appear more than twice; if a bucket is short, fill from the next non-empty bucket by ascending index.

| test idx | class | bucket | c_i (radii ROBUST) | clean margin | status per radius | witness source |
|---:|---:|---:|---:|---:|---:|---:|
| 8359 | Sandal | certified everywhere | 4 | +34.8677 | RRRR | -/-/-/- |
| 536 | Dress | the interesting middle | 1 | +2.5692 | RFFF | -/lp/lp/lp |
| 698 | Dress | the interesting middle | 2 | +6.3365 | RRFF | -/-/lp/lp |
| 1019 | Sneaker | broken at 1/255 | 0 | +1.5283 | FFFF | lp/lp/lp/lp |
| 1369 | Shirt | broken at 1/255 | 0 | +1.0299 | FFFF | lp/lp/lp/lp |
| 970 | Ankle boot | the interesting middle | 3 | +12.8316 | RRRF | -/-/-/lp |

Status letters are `R`/`F`/`U` in radius order
1/255, 2/255, 4/255, 8/255.
Bucket sizes {'certified everywhere': 1, 'the interesting middle': 42, 'broken at 1/255': 7}; class cap
2 per class, relaxed:
False.  **A hand-picked gallery is not
reproducible and is not permitted**, so the rule, the indices and the counts are
all in `results/e12a_fashion.json`.

Vectors live in the sidecar `results/e12a_fashion_vectors.npz`
(SHA-256 `323eb98589b71f0c...`, recorded in the JSON meta so
the pairing is auditable), holding exactly `gallery_idx, x0, label, delta,
witness_pred, witness_source, margin, attack_margin, cert_lo, cert_hi` and
nothing else (Delta B).  **Deltas are `witness - x0` from the recorded witness of
sec.1.6, never a re-attack at render time.**

## Soundness audit -- which harness, and why

`common.py`'s harness must not be used at n = 784 (`C.certified_vs_attainable`
materialises a 1.4 GB array; `C.attack_margin` runs 62,720 single-point forwards
per query and its coordinate climb is a hopeless 784-D attack), so E12a uses
`experiments/mnist.py`'s replacements exactly as E9 does: **PGD on the true
margin** (4 starts x 25 steps against each of the 3 runner-up classes, gradients
from kanverify's own exact backward pass, plus 256 uniform points and the two sign
corners -- 570 forwards per query,
0.25 s) and a sampling floor of
4,572 points per query.  A full `2^784` corner enumeration is not
available and its absence is stated rather than hidden: this is a **floor**, so
`sound=False` would be a proof of unsoundness while `sound=True` is only a
failure to refute.

Why a sparse star path exists at all: kanverify's `_lift_relaxed` would build a
dense predicate of shape `(2 n_in + 4 E, n_in + E)` with `E = 7,840`, i.e.
**32,928 x 8,624 float64 =
2,271,768,576 B (2.12 GiB) for one
star** -- computed in the script and **never allocated**.  The measured sparse
program is **15,680 rows x 8,624 columns with
31,360 non-zeros
(0.023 % dense)**.
F-S1, run before any measurement, compares it against kanverify's dense
`reach(..., mode="approx")` on 12 configurations: worst
|dense - sparse| = **3.41e-15** (tolerance 1e-9).

| check |  | measured |
|---:|---:|---:|
| F-D1 Fashion-MNIST parses exactly (shapes, IDX magics, sizes, SHA-256, pixel range, 256 levels, balanced labels) | PASS | shapes [[60000, 784], [60000], [10000, 784], [10000]]; magics ['0x803', '0x801', '0x803', '0x801']; sizes [26421880, 29515, 4422102, 5148]; all four SHA-256 match DESIGN3 sec.1.2 = True; min 0.0 max 1.0; 256 distinct raw values; class counts [6000, 6000, 6000, 6000, 6000, 6000, 6000, 6000, 6000, 6000]; zero fraction 0.50205 (MNIST 0.80880) |
| F-S1 sparse path == kanverify dense path (approx mode) | PASS | worst abs(dense - sparse) = 3.414e-15 over 12 configurations (tolerance 1e-9) |
| F-A1 Alter et al. Table 1 parameter counts reproduce from (G + k) + w_base + w_spline = 10 per edge | PASS | FCKAN_small 50,816 edges x 10 = 508,160 vs 508,160 OK; FCKAN_medium 473,088 edges x 10 = 4,730,880 vs 4,730,880 OK; FCKAN_large 3,567,616 edges x 10 = 35,676,160 vs 35,676,160 OK |
| F-D2 parameter/edge counts, cache round trip, clean test accuracy >= 0.80 | PASS | 70,560 params (expected 70,560), 7,840 edges (expected 7,840); cache round trip OK (sha 142d275d4a6ee86c...); clean test accuracy 0.8560 on the full 10,000-image test set |
| F-S6 grouped == ungrouped relaxation, bit-for-bit | PASS | test image 8829 at 4/255: max abs diff 0.000e+00, bit-identical; 177 groups (3.29 s) vs 784 coordinates (2.77 s) |
| F-S2 certified margin <= attacked margin + 1e-6, every query | PASS | 200/200 queries; worst excess -3.310e-03 |
| F-S3 certified logit box contains the sampled one (tol 1e-7) | PASS | 200/200 queries; mean width ratio 5.25 over 4572 sampled points per query (uniform + both sign corners + every PGD iterate) |
| F-S4 every FALSIFIED carries a witness re-executed through the true network and confirmed | PASS | 102/102 witness-bearing FALSIFIED rows confirmed (101 from the star's own counter-input, 1 from PGD); 0 margin-0 exact-boundary rows counted separately (Corollary 1); exact_edges recorded on every query and non-zero on 0 of 200 (E9 measured exact_edges/E = 0.000 on the cubic arm) |
| F-S5 every ROBUST query survives the attack (attack_margin > 0) | PASS | 98/98 ROBUST rows; min attacked margin over them 0.1462 |
| F-S7 certified fraction never exceeds the empirical robust fraction at the same radius | PASS | 4/4 radii; max excess +0.000 |
| F-S8 split_truncated = False by construction | PASS | max_stars truncation CANNOT occur in approx mode: approx never splits, so there is no frontier to cap.  This is a property of the mode, not a cap that was tested and not hit; all 200 queries ran in mode='approx' on the sparse path |
| F-FIG figure integrity (Delta E) over every gallery cell | PASS | 24 cells; n_witness_rechecked=14, n_witness_failed=0, n_annotation_mismatch=0; every witness re-executed through the true network and misclassified, worst |delta|_inf/eps = 1.0000 |

## Timing (measured, per query)

| eps | relax s | margin LPs s | bound LPs s | PGD attack s | sampling audit s | total s | relaxation groups |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/255 | 3.02 | 0.44 | 0.94 | 0.24 | 2.01 | 6.66 | 124 |
| 2/255 | 3.02 | 0.47 | 1.00 | 0.25 | 2.01 | 6.75 | 124 |
| 4/255 | 3.02 | 0.49 | 1.03 | 0.24 | 2.01 | 6.79 | 124 |
| 8/255 | 3.03 | 0.51 | 1.06 | 0.25 | 2.01 | 6.87 | 124 |

Stage totals (cumulative): data 0.0 min, validate_sparse (blocking) 0.0 min, train 8.7 min, F-S6 grouping check 8.9 min, verification queries 31.5 min, 32/255 PGD (attack only) 31.7 min, gallery + sidecar 31.7 min.
Stage gate for the query stage: `remaining >= 26 min` with
`remaining = 36.1 min` -> `reduced=False`,
radii [1, 2, 4, 8].
No truncation: every planned image ran.

**Budget accounting, stated because it is easy to fake.**  Training is cached
(sec.0.8: the cache is a pure speed-up, and the SHA-256 round trip catches any
divergence), so this process spent
23.0 min of real time.  A cached net still
*costs* its recorded training wall on a cold run, so that wall is **charged
against the budget** (8.7 min charged) and
every stage gate fired on the charged clock, exactly as it would have on a cold
run.  The **31.7 min** headline is that
cold-run-equivalent total.

## Reading the table

- **Soundness is the load-bearing claim and it
  held on every query.**
  200 queries: the certified margin never exceeded the attacked one (worst
  excess -3.31e-03, F-S2), the
  certified logit box always contained the sampled one (F-S3), every `FALSIFIED`
  carried a witness **re-executed through the true network and confirmed**
  (F-S4: 101 from the star's own counter-input,
  1 from PGD), every `ROBUST` survived the
  attack (F-S5), and the certified fraction never exceeded the empirical robust
  fraction (F-S7).  A failing check is a result here, reported and not
  suppressed: 12/12 pass.
- **`exact_edges` is recorded on every query, not assumed.**  E9 measured
  `exact_edges / E = 0.000` for the cubic arm; measured here it is
  0.000
  (0 of 200 queries non-zero), so
  the affine short-circuit never fires with a base branch and the margin-0
  exact-boundary case of `DESIGN2.md` sec.2.4 step 4 does not arise
  (0 such rows).
- **What the over-approximation costs in decisions: nothing measurable here.**  A
  certified fraction *below* the empirical robust fraction is exactly the
  relaxation's price, and it is paid at **0 of 4** radii; there
  are **0 `UNKNOWN`** verdicts in 200 queries, so `decided` is
  1.00 at every radius.  The star LP certifies **every** point PGD failed to
  break and refutes every point it broke -- approx mode is decision-complete on
  this network, at this scale, at these radii.  That is a statement about a
  depth-1 spline GAM whose relaxation gap is
  0.110 on margins of order
  5, not a general claim.
- **Tightness, measured against an attainable floor.**  Mean certified-vs-attacked
  gap 0.1096 overall
  (0.0059 at 1/255,
  0.3312 at 8/255); the certified logit box
  is on average **5.25x** the width
  of the sampled one.
- **Grouping is memoisation, and it is checked as such -- and on this dataset it
  is not a speed-up.**  784 coordinates fall into 177 distinct
  clipped intervals on the audited query (185
  `parallel_relax` calls against 784 ungrouped), and
  `group=True` reproduces `group=False` **bit-for-bit** (F-S6, max abs diff
  0.0e+00).  Measured wall on that one query: grouped
  3.29 s against ungrouped 2.77 s, a
  **0.84x** ratio -- so
  on Fashion-MNIST's dense pixel histogram, where a group averages
  4.4 coordinates against MNIST's ~10, the
  memoisation does **not** pay.
  That is a measurement, not a disappointment: what F-S6 buys is the guarantee
  that the two paths are the same arithmetic, and the cost model is
  data-dependent in exactly the way sec.1.2's zero-fraction number predicts.
- **`split_truncated = False` by construction** (F-S8): `max_stars` truncation
  cannot occur in approx mode because approx never splits.  This is a property
  of the mode, not a cap that was tested and not hit.

## Figures

`results/figures/tutorial/f10_fashion_gallery.pdf` / `.png` -- **six images,
four panels each**: (1) the clean image with its class and clean margin; (2) the
certified (solid, blue) and attacked (dashed, vermillion) margin across
`eps in {1, 2, 4, 8}/255`,
with the shaded band between them labelled "the relaxation gap" and the first
zero-crossing annotated; (3) the verifier's **own** witness perturbation at the
smallest falsifying radius, as a diverging map built from the two Okabe-Ito ends
and **centred at zero** with a symmetric scale shared across the column
(colour bar in units of 1/255); (4) the confirmed perturbed image with its
predicted class.  Rows with no falsifying radius show "certified at every radius
tested" rather than an invented perturbation.

`results/figures/tutorial/f11_fashion_certified.pdf` / `.png` -- (a) certified
fraction vs `eps x 255` on a **log2** x-axis (so the isolated 32/255 attack-only
point is legible next to the 1/2/4/8 ladder), Wilson 95 % shaded, empirical
robust fraction dashed in the same colour, MNIST (E9) in a second colour,
and the 32/255 point drawn as a star marker labelled "attack only, no
certificate"; (b) certified vs attacked margin, one point per query, marker by
`eps`, `y = x` drawn, **linear axes** (margins straddle zero, so a log axis is
not available).
Every point lies on or below the diagonal; that is F-S2, drawn.

**Every panel is a recorded row** (Delta E, check F-FIG): at render time every
witness drawn is re-loaded from the sidecar, box-tested, pushed through the
network and required to be misclassified, and every annotated certified quantity
is compared against the JSON row it belongs to
(14 witnesses re-executed,
0 failed, 0
annotation mismatches over 24 cells).

## Reproducibility

Every RNG is seeded with a literal that appears in `DESIGN3.md`: network seed 0,
training plan seeds [0, 1, 2], test-point draw
`default_rng(1212)`, PGD `default_rng(707 + idx)`, sampler
`default_rng(505 + idx)`.  Weights are cached under `data/fashion/`
with a SHA-256 of the concatenated float64 bytes of every `coef` and `w_base` in
layer order (`142d275d4a6ee86c...`, `mnist.weights_sha256`
imported, not re-derived) and the round trip is checked bit-for-bit.
`--render-only` rebuilds this file and both figures from `results/e12a_fashion.json` +
`results/e12a_fashion_vectors.npz` and measures nothing.  No 784-vector enters the JSON:
the test-set `idx` reconstructs `x0` exactly from the loader, and the only
vectors kept anywhere are the 6 gallery
images and their witnesses, in the sidecar.
