# E13 -- CROWN-style backward linear bounds as a first-class family member

*theory 8.2 (relaxation cost) / tab:family row 2 / DESIGN2 3 (family head-to-head)*  --  `experiments/e13_crown.py` + `experiments/crown_member.py`  --  wall **6.83 min** of a 35 min budget  --  11,898 rows.

**All MUST-PASS gates passed.**

## What this member is, and what it is not

For each layer and each input coordinate, kanverify's **own** parallel relaxation `s x + o_lo <= phi(x) <= s x + o_hi` (Lemma 5) is composed backwards through the network into a single affine form on the input box: no LP, no joint predicate, no solver.  `parallel_relax` and `certified_range` are *called*, never re-derived, so the backward member and kanverify's star path cannot diverge in the mathematics -- only the carrier differs.  `crown_member.py` is **E13's own module** (Delta G); its certified path imports public kanverify symbols only and no file under `kanverify/` was touched.

This is CROWN-**style**, and three differences from textbook CROWN are named rather than glossed (D17).  **(1) The slopes are equal**: `parallel_relax` returns one slope with two offsets, because Lemma 6 makes the chord slope gap-optimal among parallel pairs on a convex/concave cell; textbook ReLU-CROWN uses *different* slopes for the upper and the lower bound.  E13 does not implement a two-slope variant and does not claim to.  **(2) No alpha-optimisation**: alpha-CROWN tunes per-neuron slopes by gradient ascent on the bound; E13 does not, and the un-tuned member is the right comparison for an un-tuned star relaxation.  **(3) No branch-and-bound**: beta-CROWN's split constraints are what `star-hybrid` already does by knot cells (Lemma 4), and comparing them is the family table's job, not a reason to build a third splitting engine.

The one structural observation this member contributes (D18): because the two offsets *share* a slope, backward substitution's linear part is **sign-free** -- the coefficient matrix of the lower and the upper backward form is the same matrix, the plain product of slope matrices, and only the scalar offset differs.  For ReLU-CROWN the two forms carry different matrices and the sign pattern has to be tracked twice.  That is a claim about kanverify's relaxation, so it is **asserted in code** and not assumed: `C-EQ1` built 24,112 lower/upper form pairs by independent passes and required bit-identical matrices -- 0 mismatches.  A single mismatch would mean the relaxation had stopped being parallel, which is a finding, not a bug to route around.

No `tighten` rows.  `kanverify.reach._lift_relaxed` additionally constrains `A x_p + delta_{q,p}` to the certified range `[e_lo, e_hi]`; those rows couple `x` and `delta` and are representable only in a joint predicate.  **That coupling is precisely what this experiment prices** (D23), so it is absent here by construction and its value is measured below.

## Deltas this run declares

* **Delta G** -- `crown_member.py` is E13's own module, not a third shared one; public-API imports only on the certified path.  The single private-symbol touch is `crown_member.reference_check()`, guarded, audit-only, off every certified path, and reported `n/a` -- never as a pass -- if the import fails.
* **Delta H** -- the brief names `results/e10_family.json` as the source of the E10 family query set.  **There is no such file**: `results/` carries `e10_competitors.json` (2,313 rows, `meta["experiment"] == "e10_competitors"`), written by `experiments/e10_competitors.py`.  This is a naming slip in the brief, not a missing artifact, and it is corrected in public: E13 reads `results/e10_competitors.json` and records `e10_source` in its meta.
* **Delta I** -- a bound-only member has **no witnesses**, and that is a contract, not an omission.  E13 never emits `FALSIFIED` from a CROWN bound alone: the concretisation's coordinate-wise argmin is a *candidate*, and the verdict becomes `FALSIFIED` only when that candidate -- or `C.attack_margin`'s point -- is clipped into the box, pushed through the **true** network and found misclassified (`C-S4`).  The soundness of the bound itself is checked two ways that need no witness at all: against exact-mode ground truth (`C-S1`/`C-S2`) and by sampling (`C-S5`).  The brief's "witness re-execution N/A for pure bounding" is discharged by saying this, not by dropping a check.
* **Delta J** -- every vector lives in `results/e13_crown_vectors.npz` (sha256 `51d46a757eac58d1...`), never in the JSON.
* **Delta K** -- printed verbatim beside the sampling gate below.
* **Delta L** -- E14's delta (reach tubes); not exercised here.
* **Delta M** -- F19 goes to `results/figures/tutorial/`, PDF **and** PNG, Okabe-Ito, audited by `C-FIG` rather than decorated.

## Networks

| family | case | arm | widths | D | seed | train (acc / RMSE) | held out (err / RMSE) | params | train s | cached | undertrained | sha256[:12] |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B2 | cs1-barrier | cubic | [2, 5, 1] | 2 | 1 | 0.0045 | 0.0045 | 135 | 34.40 |  |  | f22c9f89ed76 |
| B2 | cs1-ctrl | cubic | [2, 5, 1] | 2 | 0 | 0.0024 | 0.0024 | 135 | 33.28 |  |  | b14555d32bfa |
| B3 | cs2-toy | cubic | [2, 5, 1] | 2 | 2 | 0.0049 | 0.0051 | 135 | 33.75 |  |  | a336295706dc |
| E1 |  | cubic | [2, 6, 2] | 2 | 0 | 1.0000 | 0.0067 | 192 | 1.21 |  |  | 26b4409f8010 |
| E1 |  | pwl | [2, 6, 2] | 2 | 0 | 1.0000 | 0.0083 | 120 | 0.51 |  |  | 2a92ba4c779d |
| ladder |  | cubic | [2, 2] | 1 |  | 0.9900 | 0.0233 | 32 | 0.43 | True | True | 9eb519f98244 |
| ladder |  | cubic | [2, 6, 2] | 2 |  | 1.0000 | 0.0067 | 192 | 1.33 | True | False | 26b4409f8010 |
| ladder |  | cubic | [2, 4, 4, 2] | 3 |  | 1.0000 | 0.0083 | 256 | 1.55 | True | False | 30f77e1ca9a4 |
| ladder |  | cubic | [2, 4, 4, 4, 2] | 4 |  | 1.0000 | 0.0100 | 384 | 2.32 | True | False | 0ceb755cab83 |

`C-D1` asserts the two E1 nets against `results/e1_exactness.json`'s own `meta["nets"]` / `meta["params"]` rather than against numbers typed into a design document; `C-D2` asserts the reconstructed point draw against E1's recorded `idx` in `pos` order.  `C-D3` is deliberately **not** an accuracy gate: the `D = 1` ladder member does not reach train accuracy 1.0, and a gate there would fail on a network whose only job is to be bounded.  A badly-fit net is still a legitimate object to bound; the reader simply has to be told, so every row from it carries `undertrained=True`.

## Query set 1 -- the E1 exactness set (660 queries per arm)

Points and radii transcribed from `experiments/e1_exactness.py:736-743`: `rng(20)` draws 120 of the annulus training points, five radii `{0.02, 0.05, 0.10, 0.15, 0.20}` at 120 points each and `0.30` at the first 60.  On the `pwl` arm E1's `exact` margins are **decision-complete ground truth** (Theorem 1; E1's own `S1_exact_unknown = 0` and `S6_truncated = 0`), which is what makes `C-S1` a comparison against truth rather than against a floor.

**arm `cubic`**

| eps | method | n | ROB | FAL | UNK | cert frac | Wilson lo | Wilson hi | emp robust | mean bound | mean attack | mean gap | mean w-ratio | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | crown | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +30.126 | +30.402 | 0.276 | 1.174 | 0.0099 |
| 0.02 | crown-best | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +30.129 | +30.402 | 0.273 |  | 0.0133 |
| 0.02 | crown-elide | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +30.129 | +30.402 | 0.273 |  | 0.0133 |
| 0.02 | crown-ibp | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +30.126 | +30.402 | 0.276 | 1.174 | 0.0095 |
| 0.02 | ibp | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +28.509 | +30.402 | 1.892 | 2.225 | 0.0102 |
| 0.02 | ibp-elide | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +28.554 | +30.402 | 1.848 |  | 0.0136 |
| 0.05 | crown | 120 | 109 | 11 | 0 | 0.908 | 0.843 | 0.948 | 0.908 | +21.652 | +23.198 | 1.545 | 1.329 | 0.0099 |
| 0.05 | crown-best | 120 | 109 | 11 | 0 | 0.908 | 0.843 | 0.948 | 0.908 | +21.668 | +23.198 | 1.530 |  | 0.0134 |
| 0.05 | crown-elide | 120 | 109 | 11 | 0 | 0.908 | 0.843 | 0.948 | 0.908 | +21.668 | +23.198 | 1.530 |  | 0.0134 |
| 0.05 | crown-ibp | 120 | 109 | 11 | 0 | 0.908 | 0.843 | 0.948 | 0.908 | +21.652 | +23.198 | 1.545 | 1.329 | 0.0095 |
| 0.05 | ibp | 120 | 107 | 11 | 2 | 0.892 | 0.823 | 0.936 | 0.908 | +18.745 | +23.198 | 4.453 | 1.984 | 0.0101 |
| 0.05 | ibp-elide | 120 | 107 | 11 | 2 | 0.892 | 0.823 | 0.936 | 0.908 | +18.840 | +23.198 | 4.358 |  | 0.0136 |
| 0.10 | crown | 120 | 87 | 29 | 4 | 0.725 | 0.639 | 0.797 | 0.758 | +6.146 | +11.286 | 5.140 | 1.483 | 0.0099 |
| 0.10 | crown-best | 120 | 87 | 29 | 4 | 0.725 | 0.639 | 0.797 | 0.758 | +6.189 | +11.286 | 5.097 |  | 0.0134 |
| 0.10 | crown-elide | 120 | 87 | 29 | 4 | 0.725 | 0.639 | 0.797 | 0.758 | +6.189 | +11.286 | 5.097 |  | 0.0134 |
| 0.10 | crown-ibp | 120 | 87 | 29 | 4 | 0.725 | 0.639 | 0.797 | 0.758 | +6.146 | +11.286 | 5.140 | 1.483 | 0.0097 |
| 0.10 | ibp | 120 | 79 | 29 | 12 | 0.658 | 0.570 | 0.737 | 0.758 | +3.482 | +11.286 | 7.805 | 1.768 | 0.0103 |
| 0.10 | ibp-elide | 120 | 80 | 29 | 11 | 0.667 | 0.578 | 0.745 | 0.758 | +3.599 | +11.286 | 7.688 |  | 0.0139 |
| 0.15 | crown | 120 | 66 | 47 | 7 | 0.550 | 0.461 | 0.636 | 0.608 | -9.119 | -0.157 | 8.963 | 1.591 | 0.0099 |
| 0.15 | crown-best | 120 | 66 | 47 | 7 | 0.550 | 0.461 | 0.636 | 0.608 | -9.072 | -0.157 | 8.915 |  | 0.0134 |
| 0.15 | crown-elide | 120 | 66 | 47 | 7 | 0.550 | 0.461 | 0.636 | 0.608 | -9.072 | -0.157 | 8.915 |  | 0.0134 |
| 0.15 | crown-ibp | 120 | 66 | 47 | 7 | 0.550 | 0.461 | 0.636 | 0.608 | -9.119 | -0.157 | 8.963 | 1.591 | 0.0096 |
| 0.15 | ibp | 120 | 57 | 47 | 16 | 0.475 | 0.388 | 0.564 | 0.608 | -9.936 | -0.157 | 9.780 | 1.652 | 0.0103 |
| 0.15 | ibp-elide | 120 | 57 | 47 | 16 | 0.475 | 0.388 | 0.564 | 0.608 | -9.819 | -0.157 | 9.663 |  | 0.0137 |
| 0.20 | crown | 120 | 42 | 66 | 12 | 0.350 | 0.271 | 0.439 | 0.450 | -23.519 | -11.312 | 12.206 | 1.650 | 0.0099 |
| 0.20 | crown-best | 120 | 42 | 66 | 12 | 0.350 | 0.271 | 0.439 | 0.450 | -23.449 | -11.312 | 12.137 |  | 0.0135 |
| 0.20 | crown-elide | 120 | 42 | 66 | 12 | 0.350 | 0.271 | 0.439 | 0.450 | -23.449 | -11.312 | 12.137 |  | 0.0135 |
| 0.20 | crown-ibp | 120 | 42 | 66 | 12 | 0.350 | 0.271 | 0.439 | 0.450 | -23.519 | -11.312 | 12.206 | 1.650 | 0.0096 |
| 0.20 | ibp | 120 | 43 | 66 | 11 | 0.358 | 0.278 | 0.447 | 0.450 | -22.193 | -11.312 | 10.880 | 1.560 | 0.0102 |
| 0.20 | ibp-elide | 120 | 43 | 66 | 11 | 0.358 | 0.278 | 0.447 | 0.450 | -22.082 | -11.312 | 10.770 |  | 0.0136 |
| 0.30 | crown | 60 | 5 | 50 | 5 | 0.083 | 0.036 | 0.181 | 0.167 | -49.016 | -30.664 | 18.353 | 1.691 | 0.0108 |
| 0.30 | crown-best | 60 | 5 | 50 | 5 | 0.083 | 0.036 | 0.181 | 0.167 | -48.920 | -30.664 | 18.256 |  | 0.0146 |
| 0.30 | crown-elide | 60 | 5 | 50 | 5 | 0.083 | 0.036 | 0.181 | 0.167 | -48.920 | -30.664 | 18.256 |  | 0.0146 |
| 0.30 | crown-ibp | 60 | 5 | 50 | 5 | 0.083 | 0.036 | 0.181 | 0.167 | -49.016 | -30.664 | 18.353 | 1.691 | 0.0103 |
| 0.30 | ibp | 60 | 7 | 50 | 3 | 0.117 | 0.058 | 0.222 | 0.167 | -41.790 | -30.664 | 11.126 | 1.401 | 0.0110 |
| 0.30 | ibp-elide | 60 | 7 | 50 | 3 | 0.117 | 0.058 | 0.222 | 0.167 | -41.711 | -30.664 | 11.047 |  | 0.0147 |

**arm `pwl`**

| eps | method | n | ROB | FAL | UNK | cert frac | Wilson lo | Wilson hi | emp robust | mean bound | mean attack | mean gap | mean w-ratio | s/query |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | crown | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +14.073 | +14.286 | 0.213 | 1.170 | 0.0015 |
| 0.02 | crown-best | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +14.073 | +14.286 | 0.213 |  | 0.0020 |
| 0.02 | crown-elide | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +14.073 | +14.286 | 0.213 |  | 0.0020 |
| 0.02 | crown-ibp | 120 | 114 | 6 | 0 | 0.950 | 0.895 | 0.977 | 0.950 | +14.073 | +14.286 | 0.213 | 1.170 | 0.0013 |
| 0.02 | ibp | 120 | 113 | 6 | 1 | 0.942 | 0.884 | 0.971 | 0.950 | +11.538 | +14.286 | 2.747 | 3.379 | 0.0014 |
| 0.02 | ibp-elide | 120 | 113 | 6 | 1 | 0.942 | 0.884 | 0.971 | 0.950 | +11.539 | +14.286 | 2.747 |  | 0.0020 |
| 0.05 | crown | 120 | 107 | 12 | 1 | 0.892 | 0.823 | 0.936 | 0.900 | +9.393 | +10.788 | 1.394 | 1.450 | 0.0034 |
| 0.05 | crown-best | 120 | 107 | 12 | 1 | 0.892 | 0.823 | 0.936 | 0.900 | +9.393 | +10.788 | 1.394 |  | 0.0046 |
| 0.05 | crown-elide | 120 | 107 | 12 | 1 | 0.892 | 0.823 | 0.936 | 0.900 | +9.393 | +10.788 | 1.394 |  | 0.0046 |
| 0.05 | crown-ibp | 120 | 107 | 12 | 1 | 0.892 | 0.823 | 0.936 | 0.900 | +9.393 | +10.788 | 1.394 | 1.450 | 0.0031 |
| 0.05 | ibp | 120 | 88 | 12 | 20 | 0.733 | 0.648 | 0.804 | 0.900 | +4.331 | +10.788 | 6.456 | 3.141 | 0.0034 |
| 0.05 | ibp-elide | 120 | 88 | 12 | 20 | 0.733 | 0.648 | 0.804 | 0.900 | +4.335 | +10.788 | 6.453 |  | 0.0046 |
| 0.10 | crown | 120 | 71 | 32 | 17 | 0.592 | 0.502 | 0.675 | 0.733 | -1.040 | +4.801 | 5.842 | 1.907 | 0.0057 |
| 0.10 | crown-best | 120 | 71 | 32 | 17 | 0.592 | 0.502 | 0.675 | 0.733 | -1.039 | +4.801 | 5.840 |  | 0.0075 |
| 0.10 | crown-elide | 120 | 71 | 32 | 17 | 0.592 | 0.502 | 0.675 | 0.733 | -1.039 | +4.801 | 5.840 |  | 0.0075 |
| 0.10 | crown-ibp | 120 | 71 | 32 | 17 | 0.592 | 0.502 | 0.675 | 0.733 | -1.040 | +4.801 | 5.842 | 1.907 | 0.0053 |
| 0.10 | ibp | 120 | 40 | 32 | 48 | 0.333 | 0.255 | 0.422 | 0.733 | -6.604 | +4.801 | 11.406 | 2.786 | 0.0057 |
| 0.10 | ibp-elide | 120 | 40 | 32 | 48 | 0.333 | 0.255 | 0.422 | 0.733 | -6.593 | +4.801 | 11.394 |  | 0.0075 |
| 0.15 | crown | 120 | 25 | 48 | 47 | 0.208 | 0.145 | 0.289 | 0.600 | -12.632 | -0.938 | 11.694 | 2.223 | 0.0064 |
| 0.15 | crown-best | 120 | 26 | 48 | 46 | 0.217 | 0.152 | 0.299 | 0.600 | -12.618 | -0.938 | 11.680 |  | 0.0084 |
| 0.15 | crown-elide | 120 | 26 | 48 | 46 | 0.217 | 0.152 | 0.299 | 0.600 | -12.618 | -0.938 | 11.680 |  | 0.0084 |
| 0.15 | crown-ibp | 120 | 25 | 48 | 47 | 0.208 | 0.145 | 0.289 | 0.600 | -12.632 | -0.938 | 11.694 | 2.223 | 0.0062 |
| 0.15 | ibp | 120 | 8 | 48 | 64 | 0.067 | 0.034 | 0.126 | 0.600 | -15.999 | -0.938 | 15.061 | 2.554 | 0.0066 |
| 0.15 | ibp-elide | 120 | 9 | 48 | 63 | 0.075 | 0.040 | 0.136 | 0.600 | -15.976 | -0.938 | 15.037 |  | 0.0086 |
| 0.20 | crown | 120 | 5 | 70 | 45 | 0.042 | 0.018 | 0.094 | 0.417 | -24.111 | -7.513 | 16.598 | 2.309 | 0.0068 |
| 0.20 | crown-best | 120 | 5 | 70 | 45 | 0.042 | 0.018 | 0.094 | 0.417 | -24.094 | -7.513 | 16.581 |  | 0.0088 |
| 0.20 | crown-elide | 120 | 5 | 70 | 45 | 0.042 | 0.018 | 0.094 | 0.417 | -24.094 | -7.513 | 16.581 |  | 0.0088 |
| 0.20 | crown-ibp | 120 | 5 | 70 | 45 | 0.042 | 0.018 | 0.094 | 0.417 | -24.111 | -7.513 | 16.598 | 2.309 | 0.0065 |
| 0.20 | ibp | 120 | 1 | 70 | 49 | 0.008 | 0.001 | 0.046 | 0.417 | -23.712 | -7.513 | 16.199 | 2.237 | 0.0070 |
| 0.20 | ibp-elide | 120 | 1 | 70 | 49 | 0.008 | 0.001 | 0.046 | 0.417 | -23.687 | -7.513 | 16.174 |  | 0.0090 |
| 0.30 | crown | 60 | 0 | 52 | 8 | 0.000 | 0.000 | 0.060 | 0.133 | -39.243 | -17.566 | 21.677 | 2.244 | 0.0077 |
| 0.30 | crown-best | 60 | 0 | 52 | 8 | 0.000 | 0.000 | 0.060 | 0.133 | -39.224 | -17.566 | 21.658 |  | 0.0098 |
| 0.30 | crown-elide | 60 | 0 | 52 | 8 | 0.000 | 0.000 | 0.060 | 0.133 | -39.224 | -17.566 | 21.658 |  | 0.0098 |
| 0.30 | crown-ibp | 60 | 0 | 52 | 8 | 0.000 | 0.000 | 0.060 | 0.133 | -39.243 | -17.566 | 21.677 | 2.244 | 0.0072 |
| 0.30 | ibp | 60 | 0 | 52 | 8 | 0.000 | 0.000 | 0.060 | 0.133 | -35.233 | -17.566 | 17.667 | 1.939 | 0.0076 |
| 0.30 | ibp-elide | 60 | 0 | 52 | 8 | 0.000 | 0.000 | 0.060 | 0.133 | -35.191 | -17.566 | 17.625 |  | 0.0096 |

## Query set 2 -- the depth ladder

Four networks on the same annulus data, `[2,2]`, `[2,6,2]`, `[2,4,4,2]`, `[2,4,4,4,2]`, fixed seed 0 and **no model search** (D32): a controlled depth sweep, not a search.  20 points x `eps in {0.05, 0.10}` per depth.  `D = 1` is included because the depth-1 prediction below has to be testable somewhere, and a `[2,2]` KAN can in principle separate the annulus -- the target is a function of `x^2 + y^2`, already a sum of univariate terms, the GAM's best case.

**mean certified margin at `eps = 0.05`** (`n_robust`/`n` in brackets)

| method | D=1 | D=2 | D=3 | D=4 |
|---:|---:|---:|---:|---:|
| `ibp` | +6.080 (18/20) | +18.238 (18/20) | +19.844 (18/20) | +13.079 (18/20) |
| `ibp-elide` | +6.080 (18/20) | +18.349 (18/20) | +19.949 (18/20) | +13.232 (18/20) |
| `crown-ibp` | +6.064 (18/20) | +22.368 (18/20) | +21.365 (18/20) | +14.406 (18/20) |
| `crown` | +6.064 (18/20) | +22.368 (18/20) | +21.435 (18/20) | +15.164 (18/20) |
| `crown-elide` | +6.064 (18/20) | +22.385 (18/20) | +21.461 (18/20) | +15.229 (18/20) |
| `crown-best` | +6.064 (18/20) | +22.385 (18/20) | +21.461 (18/20) | +15.229 (18/20) |
| `star-approx-nt` | +6.064 (18/20) | +22.318 (18/20) | +21.300 (18/20) | +15.051 (18/20) |
| `star-approx` | +6.080 (18/20) | +22.812 (18/20) | +21.864 (18/20) | +15.746 (18/20) |
| `star-hybrid` | +6.080 (18/20) | +23.183 (18/20) | +22.312 (18/20) | +16.177 (18/20) |
| attack (attainable ceiling) | +6.081 | +23.524 | +22.473 | +16.465 |

**mean certified margin at `eps = 0.10`** (`n_robust`/`n` in brackets)

| method | D=1 | D=2 | D=3 | D=4 |
|---:|---:|---:|---:|---:|
| `ibp` | +4.145 (17/20) | +3.726 (15/20) | +12.380 (16/20) | +5.238 (15/20) |
| `ibp-elide` | +4.147 (17/20) | +3.882 (15/20) | +12.508 (16/20) | +5.491 (15/20) |
| `crown-ibp` | +4.080 (17/20) | +7.873 (17/20) | +12.972 (16/20) | +5.707 (16/20) |
| `crown` | +4.080 (17/20) | +7.873 (17/20) | +13.318 (17/20) | +7.940 (17/20) |
| `crown-elide` | +4.080 (17/20) | +7.931 (17/20) | +13.378 (17/20) | +8.094 (17/20) |
| `crown-best` | +4.080 (17/20) | +7.931 (17/20) | +13.378 (17/20) | +8.094 (17/20) |
| `star-approx-nt` | +4.080 (17/20) | +7.609 (17/20) | +12.856 (17/20) | +7.579 (17/20) |
| `star-approx` | +4.146 (17/20) | +10.549 (17/20) | +15.288 (17/20) | +10.258 (17/20) |
| `star-hybrid` | +4.146 (17/20) | +12.250 (17/20) | +16.359 (17/20) | +11.719 (17/20) |
| attack (attainable ceiling) | +4.148 | +12.816 | +16.713 | +12.245 |

Read the `D = 1` column first.  **CROWN is strictly dominated by plain IBP there** -- and that is a prediction, made before the measurement, from `DESIGN2.md` 3.1's separability argument: on a depth-1 KAN the margin separates into `n_in` independent univariate minimisations, so `ibp`'s per-edge certified range is the *exact* univariate minimum (Lemma 8), while a CROWN bound minimises `s x_p + o_lo` over the coordinate box, which is `<= min phi`.  Any method that keeps a linear term instead of the exact per-coordinate minimum is dominated **by construction** at depth 1.  Predicting a loss and then measuring it is the honest move; omitting the arm and hoping nobody asks is not.  This row is also the measured counterexample to "CROWN dominates IBP", which is why no inter-method ordering is a MUST-PASS in this experiment.

**Reproduction check.**  `DESIGN4.md` 1.6 records a 10-point probe of this ladder and says the runner should reproduce its *shape*.  The five orderings that probe asserts, re-measured here on the specified 20 points at `eps = 0.10` (a measurement, not a gate -- no inter-method ordering is gated in this experiment):

| ordering asserted by DESIGN4 1.6 | measured here | reproduced |
|---:|---:|---:|
| D=1: plain IBP beats CROWN (separability) | ibp +4.145 vs crown +4.080 | yes |
| crown separates from crown-ibp only at D>=3 | D=2: +0.000; D=3: +0.346; D=4: +2.233 | yes |
| crown sits on top of star-approx-nt | D=2: +0.264; D=3: +0.463; D=4: +0.361 | yes |
| the tighten rows are worth more than the backward pass | D=2: +2.940 vs +0.000; D=3: +2.432 vs +0.346; D=4: +2.679 vs +2.233 | yes |
| splitting is worth more again (hybrid over approx) | D=2: +1.701; D=3: +1.072; D=4: +1.461 | yes |

`DESIGN4.md` 1.6's probe table marks `ibp-elide` as "--" for `D >= 2`.  The elision is in fact computable at every depth -- E10 reports it at depth 2 on B1 -- so it is measured at every depth here and the extra columns are reported rather than dropped.

### The central measurement: what does the joint predicate buy? (H1)

**H1** (D34): with the same per-edge parallel relaxation *and the same intermediate ranges*, `crown` and `star-approx` **with `tighten=False`** compute the *same* bound, because the star's LP objective separates -- `x` and every lift variable `delta_{q,p}` are box-constrained and mutually independent once the `tighten` rows are removed, so the LP minimum is `sum_p min (Lam_p x_p) + sum_{q,p} min delta`, which is exactly the backward form's concretisation.

H1 is a *hypothesis*, not a theorem, for one concrete reason: `crown` and the star compute their **intermediate ranges** differently (the elementwise IBP intersection vs `Star.bounds`'s LP), and different intermediate ranges give different chord slopes, so the two are not forced to agree numerically even where the algebra says they should.  The decisive test therefore forces the intermediates equal (`crown_stack(..., intermediates="star")`): on **820 queries**, `n_disagree = 0` at tolerance `1e-8`, `max_abs_diff = 1.208e-13`.  **H1 holds.**  In `approx` mode the star carrier's entire advantage is the `tighten` rows, and nothing else.

**The price of the joint predicate**: `star-approx - crown` on the ladder, in margin units.  This is the number `tab:family` needs -- what you give up by dropping the joint predicate for a backward form.

| D | eps | mean crown | mean star-approx | mean gain | certificates gained | of n |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.05 | +6.064 | +6.080 | +0.017 | 0 | 20 |
| 1 | 0.10 | +4.080 | +4.146 | +0.066 | 0 | 20 |
| 2 | 0.05 | +22.368 | +22.812 | +0.444 | 0 | 20 |
| 2 | 0.10 | +7.873 | +10.549 | +2.676 | 0 | 20 |
| 3 | 0.05 | +21.435 | +21.864 | +0.430 | 0 | 20 |
| 3 | 0.10 | +13.318 | +15.288 | +1.969 | 0 | 20 |
| 4 | 0.05 | +15.164 | +15.746 | +0.582 | 0 | 20 |
| 4 | 0.10 | +7.940 | +10.258 | +2.318 | 0 | 20 |

The predicate is worth real margin at every depth beyond 1, and the last column is the honest qualifier: on this run it converts **0** additional query into a certificate.  `DESIGN4.md` 1.8's 10-point probe reported +2.51 of margin at `D = 4`, `eps = 0.10` *and* one converted `UNKNOWN`; this run reproduces the margin (+2.318) on 20 points but not the conversion, because `crown` already certifies as many of these 20 queries as `star-approx` does.  The margin gain is the robust number; the verdict flip is one query's worth of luck and is reported as such.

### `crown` vs `crown-ibp`: predicted, then measured (C-M1)

Two intermediate-bound policies, both reported as separate methods, because their difference *is* the depth story.  `crown` bounds layer `l`'s inputs by a full backward pass from layer `l-1`'s outputs, intersected elementwise with the per-edge IBP box (sound -- both are valid enclosures -- and free; it is what auto_LiRPA does).  `crown-ibp` uses the IBP box alone and one backward pass at the end.  On a **depth-2** network the two coincide, which looks like a bug unless it is predicted first: the only intermediate box is bounded either by a one-layer backward pass or by `sum_p [e_lo, e_hi]`, and in exact arithmetic the latter is never worse, because `e_lo` is the minimum of the *true* univariate edge (Lemma 8) while the backward form minimises an affine lower bound of it.  Recorded as a **measurement, not a pass/fail** (D22, C-M1):

**The depth-2 agreement is not exactly 1**, and the size says why: 1315 of 1480 depth-2 queries agree bit-for-bit and the largest disagreement anywhere is 4.26e-14.  Two things can separate the policies even where the algebra says they coincide.  (1) The intersection is computed by two different summation orders, which agree in exact arithmetic but not bit-for-bit in floating point -- that is what a disagreement of this magnitude is.  (2) More interestingly, the two enclosures carry **different Lipschitz sampling margins** (`kanverify/relax.py:36-44`): `certified_range` on the edge uses the edge's own Lipschitz constant, while the backward form's offsets use the *residual's*, which for a nearly-affine edge is much smaller, so the affine lower bound's minimum can land a margin's width *above* the concrete `e_lo` and the elementwise intersection genuinely bites.  Both boxes are sound either way; the intersection takes the tighter one, which is the whole point of taking it.

| query set / depth | n | n identical | agreement | mean (crown - crown-ibp) | max abs diff |
|---:|---:|---:|---:|---:|---:|
| E1/cubic D=2 | 660 | 660 | 1.000 | +0.0000 | 0.00e+00 |
| E1/pwl D=2 | 660 | 495 | 0.750 | +0.0000 | 4.26e-14 |
| E10-B1 D=2 | 120 | 120 | 1.000 | +0.0000 | 0.00e+00 |
| ladder D=1 | 40 | 40 | 1.000 | +0.0000 | 0.00e+00 |
| ladder D=2 | 40 | 40 | 1.000 | +0.0000 | 0.00e+00 |
| ladder D=3 | 40 | 6 | 0.150 | +0.2079 | 3.12e+00 |
| ladder D=4 | 40 | 0 | 0.000 | +1.4955 | 1.48e+01 |

## The width-ratio ladder

Median certified width / sampled width (`C.certified_vs_attainable`, n = 20,000 + all corners, seed fixed per box), IQR in brackets; larger = looser.  **This is an empirical median ordering on these benchmarks, not a theorem, and it is deliberately not gated** (D42).  Three measured reasons: `ibp >= crown-ibp` *fails* at depth 1 (IBP's per-edge certified range is the exact univariate minimum, an affine lower bound is not); `crown-ibp <= crown` is not forced either, because a tighter intermediate box changes the chord slope and the bound is not monotone in the box; and `crown` vs `star-approx-nt` flips sign with the radius.  Gating any of these orderings would be the `T-D1` mistake.

| method | B2 | B3 | E1/cubic | E1/pwl | E10-B1 | ladder D=1 | ladder D>=2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `ibp` | 1.418 [1.254, 1.630] (129) | 1.219 [1.099, 1.475] (36) | 1.445 [1.188, 2.007] (660) | 2.379 [1.736, 3.149] (660) | 1.730 [1.239, 2.475] (120) | 1.000 [1.000, 1.000] (40) | 2.501 [1.530, 4.058] (120) |
| `crown-ibp` | 1.120 [1.090, 1.169] (129) | 1.260 [1.249, 1.302] (36) | 1.411 [1.268, 1.606] (660) | 1.753 [1.339, 2.210] (660) | 1.488 [1.314, 1.707] (120) | 1.016 [1.010, 1.030] (40) | 1.724 [1.424, 2.514] (120) |
| `crown` | 1.120 [1.090, 1.169] (129) | 1.260 [1.249, 1.302] (36) | 1.411 [1.268, 1.606] (660) | 1.753 [1.339, 2.210] (660) | 1.488 [1.314, 1.707] (120) | 1.016 [1.010, 1.030] (40) | 1.694 [1.404, 2.088] (120) |
| `star-approx-nt` |  |  |  |  |  | 1.016 [1.010, 1.030] (40) | 1.733 [1.410, 2.184] (120) |
| `star-approx` |  |  |  |  |  | 1.000 [1.000, 1.000] (40) | 1.347 [1.158, 1.703] (120) |
| `star-hybrid` |  |  |  |  |  | 1.000 [1.000, 1.000] (40) | 1.099 [1.034, 1.212] (120) |
| `ibp (E10 cached)` | 1.418 [1.254, 1.630] (129) | 1.219 [1.099, 1.476] (36) |  |  |  |  |  |
| `pwa-milp-K2 (E10 cached)` | 1.033 [1.023, 1.047] (129) | 1.040 [1.022, 1.158] (36) |  |  |  |  |  |
| `pwa-milp-K4 (E10 cached)` | 1.010 [1.007, 1.014] (129) | 1.014 [1.010, 1.049] (36) |  |  |  |  |  |
| `pwa-milp-K8 (E10 cached)` | 1.003 [1.003, 1.004] (129) | 1.005 [1.004, 1.014] (36) |  |  |  |  |  |
| `star-approx (E1 cached)` |  |  | 1.195 [1.083, 1.329] (660) | 1.479 [1.215, 1.869] (660) |  |  |  |
| `star-approx (E10 cached)` | 1.047 [1.032, 1.068] (129) | 1.053 [1.030, 1.113] (36) |  |  |  |  |  |
| `star-exact (E1 cached)` |  |  |  | 1.003 [1.001, 1.007] (660) |  |  |  |
| `star-hybrid (E1 cached)` |  |  | 1.052 [1.025, 1.100] (660) |  |  |  |  |
| `star-hybrid (E10 cached)` | 1.023 [1.016, 1.035] (129) | 1.022 [1.008, 1.047] (36) |  |  |  |  |  |

### Pairwise domination (C-M2) -- reported, never gated

For each **ordered** pair of methods, how often the first's bound *strictly* exceeds the second's, with the denominator.  Nine methods = 72 ordered pairs; the full matrix is printed for the depth ladder (pooled over both radii, cell = `wins / n`) and E1/E10 are summarised by win counts, exactly as D42b prescribes.  Every per-pair count, per radius, is in the JSON as a `kind="dominate"` row.

**ladder `D = 1`** -- row method's bound strictly exceeds the column method's, in `wins/n`

| beats -> | `ibp` | `ibp-elide` | `crown-ibp` | `crown` | `crown-elide` | `crown-best` | `star-approx-nt` | `star-approx` | `star-hybrid` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ibp` | -- | 14/40 | 38/40 | 38/40 | 38/40 | 38/40 | 38/40 | 14/40 | 12/40 |
| `ibp-elide` | 20/40 | -- | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 18/40 | 13/40 |
| `crown-ibp` | 2/40 | 0/40 | -- | 0/40 | 4/40 | 0/40 | 17/40 | 0/40 | 0/40 |
| `crown` | 2/40 | 0/40 | 0/40 | -- | 4/40 | 0/40 | 17/40 | 0/40 | 0/40 |
| `crown-elide` | 2/40 | 0/40 | 30/40 | 30/40 | -- | 0/40 | 33/40 | 0/40 | 0/40 |
| `crown-best` | 2/40 | 0/40 | 30/40 | 30/40 | 4/40 | -- | 36/40 | 0/40 | 0/40 |
| `star-approx-nt` | 2/40 | 0/40 | 11/40 | 11/40 | 6/40 | 3/40 | -- | 0/40 | 0/40 |
| `star-approx` | 17/40 | 15/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | -- | 0/40 |
| `star-hybrid` | 20/40 | 22/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 9/40 | -- |

**ladder `D = 2`** -- row method's bound strictly exceeds the column method's, in `wins/n`

| beats -> | `ibp` | `ibp-elide` | `crown-ibp` | `crown` | `crown-elide` | `crown-best` | `star-approx-nt` | `star-approx` | `star-hybrid` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ibp` | -- | 3/40 | 9/40 | 9/40 | 9/40 | 9/40 | 9/40 | 1/40 | 0/40 |
| `ibp-elide` | 34/40 | -- | 9/40 | 9/40 | 9/40 | 9/40 | 10/40 | 2/40 | 0/40 |
| `crown-ibp` | 31/40 | 31/40 | -- | 0/40 | 1/40 | 0/40 | 30/40 | 0/40 | 0/40 |
| `crown` | 31/40 | 31/40 | 0/40 | -- | 1/40 | 0/40 | 30/40 | 0/40 | 0/40 |
| `crown-elide` | 31/40 | 31/40 | 37/40 | 37/40 | -- | 0/40 | 36/40 | 0/40 | 0/40 |
| `crown-best` | 31/40 | 31/40 | 37/40 | 37/40 | 1/40 | -- | 36/40 | 0/40 | 0/40 |
| `star-approx-nt` | 31/40 | 30/40 | 10/40 | 10/40 | 4/40 | 4/40 | -- | 0/40 | 0/40 |
| `star-approx` | 38/40 | 37/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | -- | 0/40 |
| `star-hybrid` | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | -- |

**ladder `D = 3`** -- row method's bound strictly exceeds the column method's, in `wins/n`

| beats -> | `ibp` | `ibp-elide` | `crown-ibp` | `crown` | `crown-elide` | `crown-best` | `star-approx-nt` | `star-approx` | `star-hybrid` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ibp` | -- | 8/40 | 9/40 | 8/40 | 8/40 | 8/40 | 10/40 | 0/40 | 0/40 |
| `ibp-elide` | 19/40 | -- | 10/40 | 9/40 | 9/40 | 9/40 | 10/40 | 1/40 | 0/40 |
| `crown-ibp` | 31/40 | 30/40 | -- | 10/40 | 6/40 | 6/40 | 30/40 | 0/40 | 0/40 |
| `crown` | 32/40 | 31/40 | 24/40 | -- | 1/40 | 0/40 | 39/40 | 0/40 | 0/40 |
| `crown-elide` | 32/40 | 31/40 | 34/40 | 38/40 | -- | 0/40 | 40/40 | 0/40 | 0/40 |
| `crown-best` | 32/40 | 31/40 | 34/40 | 38/40 | 1/40 | -- | 40/40 | 0/40 | 0/40 |
| `star-approx-nt` | 30/40 | 30/40 | 10/40 | 1/40 | 0/40 | 0/40 | -- | 0/40 | 0/40 |
| `star-approx` | 40/40 | 39/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | -- | 0/40 |
| `star-hybrid` | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | -- |

**ladder `D = 4`** -- row method's bound strictly exceeds the column method's, in `wins/n`

| beats -> | `ibp` | `ibp-elide` | `crown-ibp` | `crown` | `crown-elide` | `crown-best` | `star-approx-nt` | `star-approx` | `star-hybrid` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ibp` | -- | 1/40 | 9/40 | 6/40 | 6/40 | 6/40 | 7/40 | 0/40 | 0/40 |
| `ibp-elide` | 38/40 | -- | 10/40 | 7/40 | 6/40 | 6/40 | 7/40 | 0/40 | 0/40 |
| `crown-ibp` | 31/40 | 30/40 | -- | 1/40 | 0/40 | 0/40 | 3/40 | 0/40 | 0/40 |
| `crown` | 34/40 | 33/40 | 39/40 | -- | 0/40 | 0/40 | 32/40 | 0/40 | 0/40 |
| `crown-elide` | 34/40 | 34/40 | 40/40 | 40/40 | -- | 0/40 | 35/40 | 0/40 | 0/40 |
| `crown-best` | 34/40 | 34/40 | 40/40 | 40/40 | 0/40 | -- | 35/40 | 0/40 | 0/40 |
| `star-approx-nt` | 33/40 | 33/40 | 37/40 | 8/40 | 5/40 | 5/40 | -- | 0/40 | 0/40 |
| `star-approx` | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | -- | 0/40 |
| `star-hybrid` | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | 40/40 | -- |

| family | method | strictly beats | of comparisons | win rate |
|---:|---:|---:|---:|---:|
| E1 eps=0.02 | crown-best | 800 | 1200 | 0.667 |
| E1 eps=0.02 | crown-elide | 743 | 1200 | 0.619 |
| E1 eps=0.02 | crown | 510 | 1200 | 0.425 |
| E1 eps=0.02 | crown-ibp | 507 | 1200 | 0.422 |
| E1 eps=0.02 | ibp-elide | 214 | 1200 | 0.178 |
| E1 eps=0.02 | ibp | 131 | 1200 | 0.109 |
| E1 eps=0.05 | crown-best | 797 | 1200 | 0.664 |
| E1 eps=0.05 | crown-elide | 738 | 1200 | 0.615 |
| E1 eps=0.05 | crown | 502 | 1200 | 0.418 |
| E1 eps=0.05 | crown-ibp | 496 | 1200 | 0.413 |
| E1 eps=0.05 | ibp-elide | 258 | 1200 | 0.215 |
| E1 eps=0.05 | ibp | 177 | 1200 | 0.147 |
| E1 eps=0.10 | crown-best | 779 | 1200 | 0.649 |
| E1 eps=0.10 | crown-elide | 728 | 1200 | 0.607 |
| E1 eps=0.10 | crown | 441 | 1200 | 0.367 |
| E1 eps=0.10 | crown-ibp | 421 | 1200 | 0.351 |
| E1 eps=0.10 | ibp-elide | 386 | 1200 | 0.322 |
| E1 eps=0.10 | ibp | 272 | 1200 | 0.227 |
| E1 eps=0.15 | crown-best | 707 | 1200 | 0.589 |
| E1 eps=0.15 | crown-elide | 672 | 1200 | 0.560 |
| E1 eps=0.15 | ibp-elide | 552 | 1200 | 0.460 |
| E1 eps=0.15 | ibp | 409 | 1200 | 0.341 |
| E1 eps=0.15 | crown | 341 | 1200 | 0.284 |
| E1 eps=0.15 | crown-ibp | 330 | 1200 | 0.275 |
| E1 eps=0.20 | ibp-elide | 758 | 1200 | 0.632 |
| E1 eps=0.20 | crown-best | 618 | 1200 | 0.515 |
| E1 eps=0.20 | ibp | 600 | 1200 | 0.500 |
| E1 eps=0.20 | crown-elide | 593 | 1200 | 0.494 |
| E1 eps=0.20 | crown | 224 | 1200 | 0.187 |
| E1 eps=0.20 | crown-ibp | 221 | 1200 | 0.184 |
| E1 eps=0.30 | ibp-elide | 485 | 600 | 0.808 |
| E1 eps=0.30 | ibp | 400 | 600 | 0.667 |
| E1 eps=0.30 | crown-best | 257 | 600 | 0.428 |
| E1 eps=0.30 | crown-elide | 250 | 600 | 0.417 |
| E1 eps=0.30 | crown | 51 | 600 | 0.085 |
| E1 eps=0.30 | crown-ibp | 51 | 600 | 0.085 |
| E10-B1 eps=0.05 | crown-best | 140 | 200 | 0.700 |
| E10-B1 eps=0.05 | crown-elide | 138 | 200 | 0.690 |
| E10-B1 eps=0.05 | crown | 66 | 200 | 0.330 |
| E10-B1 eps=0.05 | crown-ibp | 66 | 200 | 0.330 |
| E10-B1 eps=0.05 | ibp-elide | 62 | 200 | 0.310 |
| E10-B1 eps=0.05 | ibp | 40 | 200 | 0.200 |
| E10-B1 eps=0.10 | crown-best | 128 | 200 | 0.640 |
| E10-B1 eps=0.10 | crown-elide | 128 | 200 | 0.640 |
| E10-B1 eps=0.10 | ibp-elide | 98 | 200 | 0.490 |
| E10-B1 eps=0.10 | ibp | 61 | 200 | 0.305 |
| E10-B1 eps=0.10 | crown | 50 | 200 | 0.250 |
| E10-B1 eps=0.10 | crown-ibp | 50 | 200 | 0.250 |
| E10-B1 eps=0.20 | ibp-elide | 139 | 200 | 0.695 |
| E10-B1 eps=0.20 | crown-best | 110 | 200 | 0.550 |
| E10-B1 eps=0.20 | crown-elide | 110 | 200 | 0.550 |
| E10-B1 eps=0.20 | ibp | 100 | 200 | 0.500 |
| E10-B1 eps=0.20 | crown | 30 | 200 | 0.150 |
| E10-B1 eps=0.20 | crown-ibp | 30 | 200 | 0.150 |
| ladder D=1 eps=0.05 | star-hybrid | 121 | 160 | 0.756 |
| ladder D=1 eps=0.05 | ibp-elide | 120 | 160 | 0.750 |
| ladder D=1 eps=0.05 | ibp | 119 | 160 | 0.744 |
| ladder D=1 eps=0.05 | star-approx | 118 | 160 | 0.738 |
| ladder D=1 eps=0.05 | crown-best | 49 | 160 | 0.306 |
| ladder D=1 eps=0.05 | crown-elide | 45 | 160 | 0.281 |
| ladder D=1 eps=0.05 | star-approx-nt | 21 | 160 | 0.131 |
| ladder D=1 eps=0.05 | crown | 11 | 160 | 0.069 |
| ladder D=1 eps=0.05 | crown-ibp | 11 | 160 | 0.069 |
| ladder D=1 eps=0.10 | ibp-elide | 131 | 160 | 0.819 |
| ladder D=1 eps=0.10 | star-hybrid | 130 | 160 | 0.812 |
| ladder D=1 eps=0.10 | star-approx | 114 | 160 | 0.713 |
| ladder D=1 eps=0.10 | ibp | 111 | 160 | 0.694 |
| ladder D=1 eps=0.10 | crown-best | 53 | 160 | 0.331 |
| ladder D=1 eps=0.10 | crown-elide | 50 | 160 | 0.312 |
| ladder D=1 eps=0.10 | crown | 12 | 160 | 0.075 |
| ladder D=1 eps=0.10 | crown-ibp | 12 | 160 | 0.075 |
| ladder D=1 eps=0.10 | star-approx-nt | 12 | 160 | 0.075 |
| ladder D=2 eps=0.05 | star-hybrid | 160 | 160 | 1.000 |
| ladder D=2 eps=0.05 | star-approx | 138 | 160 | 0.863 |
| ladder D=2 eps=0.05 | crown-best | 90 | 160 | 0.562 |
| ladder D=2 eps=0.05 | crown-elide | 89 | 160 | 0.556 |
| ladder D=2 eps=0.05 | crown | 51 | 160 | 0.319 |
| ladder D=2 eps=0.05 | crown-ibp | 51 | 160 | 0.319 |
| ladder D=2 eps=0.05 | star-approx-nt | 44 | 160 | 0.275 |
| ladder D=2 eps=0.05 | ibp-elide | 30 | 160 | 0.188 |
| ladder D=2 eps=0.05 | ibp | 18 | 160 | 0.113 |
| ladder D=2 eps=0.10 | star-hybrid | 160 | 160 | 1.000 |
| ladder D=2 eps=0.10 | star-approx | 137 | 160 | 0.856 |
| ladder D=2 eps=0.10 | crown-best | 83 | 160 | 0.519 |
| ladder D=2 eps=0.10 | crown-elide | 83 | 160 | 0.519 |
| ladder D=2 eps=0.10 | ibp-elide | 52 | 160 | 0.325 |
| ladder D=2 eps=0.10 | star-approx-nt | 45 | 160 | 0.281 |
| ladder D=2 eps=0.10 | crown | 42 | 160 | 0.263 |
| ladder D=2 eps=0.10 | crown-ibp | 42 | 160 | 0.263 |
| ladder D=2 eps=0.10 | ibp | 31 | 160 | 0.194 |
| ladder D=3 eps=0.05 | star-hybrid | 160 | 160 | 1.000 |
| ladder D=3 eps=0.05 | star-approx | 140 | 160 | 0.875 |
| ladder D=3 eps=0.05 | crown-best | 90 | 160 | 0.562 |
| ladder D=3 eps=0.05 | crown-elide | 89 | 160 | 0.556 |
| ladder D=3 eps=0.05 | crown | 68 | 160 | 0.425 |
| ladder D=3 eps=0.05 | crown-ibp | 63 | 160 | 0.394 |
| ladder D=3 eps=0.05 | star-approx-nt | 39 | 160 | 0.244 |
| ladder D=3 eps=0.05 | ibp-elide | 24 | 160 | 0.150 |
| ladder D=3 eps=0.05 | ibp | 16 | 160 | 0.100 |
| ladder D=3 eps=0.10 | star-hybrid | 160 | 160 | 1.000 |
| ladder D=3 eps=0.10 | star-approx | 139 | 160 | 0.869 |
| ladder D=3 eps=0.10 | crown-best | 86 | 160 | 0.537 |
| ladder D=3 eps=0.10 | crown-elide | 86 | 160 | 0.537 |
| ladder D=3 eps=0.10 | crown | 59 | 160 | 0.369 |
| ladder D=3 eps=0.10 | crown-ibp | 50 | 160 | 0.312 |
| ladder D=3 eps=0.10 | ibp-elide | 43 | 160 | 0.269 |
| ladder D=3 eps=0.10 | ibp | 35 | 160 | 0.219 |
| ladder D=3 eps=0.10 | star-approx-nt | 32 | 160 | 0.200 |
| ladder D=4 eps=0.05 | star-hybrid | 160 | 160 | 1.000 |
| ladder D=4 eps=0.05 | star-approx | 140 | 160 | 0.875 |
| ladder D=4 eps=0.05 | crown-best | 97 | 160 | 0.606 |
| ladder D=4 eps=0.05 | crown-elide | 97 | 160 | 0.606 |
| ladder D=4 eps=0.05 | crown | 76 | 160 | 0.475 |
| ladder D=4 eps=0.05 | star-approx-nt | 62 | 160 | 0.388 |
| ladder D=4 eps=0.05 | crown-ibp | 35 | 160 | 0.219 |
| ladder D=4 eps=0.05 | ibp-elide | 25 | 160 | 0.156 |
| ladder D=4 eps=0.05 | ibp | 7 | 160 | 0.044 |
| ladder D=4 eps=0.10 | star-hybrid | 160 | 160 | 1.000 |
| ladder D=4 eps=0.10 | star-approx | 140 | 160 | 0.875 |
| ladder D=4 eps=0.10 | crown-best | 86 | 160 | 0.537 |
| ladder D=4 eps=0.10 | crown-elide | 86 | 160 | 0.537 |
| ladder D=4 eps=0.10 | crown | 62 | 160 | 0.388 |
| ladder D=4 eps=0.10 | star-approx-nt | 59 | 160 | 0.369 |
| ladder D=4 eps=0.10 | ibp-elide | 49 | 160 | 0.306 |
| ladder D=4 eps=0.10 | crown-ibp | 30 | 160 | 0.188 |
| ladder D=4 eps=0.10 | ibp | 28 | 160 | 0.175 |

## Box-enclosure benchmarks B2 / B3, in physical units

A bound-only member should be measured on bound-only properties and not only on robustness margins.  CS1 barrier (P1: 1 box, P2: 64 boxes), CS1 control (P3: 64 boxes) and CS2 toy (Q1: 36 boxes), with the E10 row-id convention.  Certified bounds are converted with `y = mu + sd*y_net` and quoted in physical units.

| bench | prop | method | boxes | median width ratio | mean width (phys) | mean s/box | unsound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| B2 | P1 | crown | 1 | 1.546 | 0.0541 | 0.0077 | 0 |
| B2 | P1 | crown-ibp | 1 | 1.546 | 0.0541 | 0.0063 | 0 |
| B2 | P1 | ibp | 1 | 7.567 | 0.2646 | 0.0059 | 0 |
| B2 | P2 | crown | 64 | 1.090 | 0.1459 | 0.0071 | 0 |
| B2 | P2 | crown-ibp | 64 | 1.090 | 0.1459 | 0.0066 | 0 |
| B2 | P2 | ibp | 64 | 1.392 | 0.1923 | 0.0064 | 0 |
| B2 | P3 | crown | 64 | 1.153 | 3.8218 | 0.0073 | 0 |
| B2 | P3 | crown-ibp | 64 | 1.153 | 3.8218 | 0.0068 | 0 |
| B2 | P3 | ibp | 64 | 1.429 | 4.7594 | 0.0066 | 0 |
| B3 | Q1 | crown | 36 | 1.260 | 2.3006 | 0.0074 | 0 |
| B3 | Q1 | crown-ibp | 36 | 1.260 | 2.3006 | 0.0068 | 0 |
| B3 | Q1 | ibp | 36 | 1.219 | 2.1866 | 0.0066 | 0 |

## Why E13 is not run at MNIST scale (D26)

Two reasons, both already established.  **(i)** At `n_in = 784` the dense `layer.pieces()` path is the 2.12 GiB object `DESIGN3.md` 1.4 computes and never allocates; the sparse replacement lives in `experiments/mnist.py`, whose grouped relaxation is built for the star carrier, and porting it is a second module, not a budget line.  **(ii)** On a depth-1 KAN -- which is what E9/E10's MNIST nets are -- the margin separates into `n_in` independent univariate minimisations, so `ibp-elide` is already near-exact (E10 measured it within 0.008 of PGD on all 9 MNIST rows) and any method keeping a linear term instead of the exact per-coordinate minimum is dominated by construction.  That is stated as a **prediction with a proof sketch, then tested** at `D = 1` on the 2-D ladder this experiment can afford; E10's MNIST table is quoted rather than re-measured.

## Soundness

**The sampling gate (`C-S5`)**: 60 queries x 3 methods (`crown`, `crown-elide`, `crown-ibp` are three different bounds and one being sound says nothing about the others), **50,000 points per query** -- uniform, plus **every corner**, plus the axis extremes and the centre.  `n_violations = 0`, worst excursion 0.000e+00.  Corners are in the draw because the extremum of an affine functional over a box **is** at a corner, so a bound that is wrong by a sign is caught with probability 1 rather than with probability `2**-d`.

> 50,000 points cannot prove containment of an uncountable set. What the sampling gate proves is that a specific, common class of bug -- an off-by-one in the backward sign selection, a dropped offset, a mis-padded generator matrix -- is absent on the sampled queries.

**`C-S1` (bound never exceeds truth).**  Every CROWN bound on the `pwl` arm against E1's **exact** margin -- the true minimum over the box, not a floor: 2640 comparisons, 0 violations, worst excess 2.842e-14 at tolerance `1e-7`.  The tolerance is not `0`, and the reason is stated rather than assumed: E1's exact margins come from an LP at HiGHS default tolerances and CROWN's come from Lipschitz-certified sampling with a margin around `1e-5..1e-4` (`kanverify/relax.py:36-44`), so the comparison is float-limited on both sides.  A violation above `1e-7` would be a real violation and would be reported as one.

**`C-S2` (no verdict contradiction).**  No CROWN method returned `ROBUST` where E1's exact row is `FALSIFIED` (0), and no CROWN `FALSIFIED` row sits on an exact `ROBUST` without a confirmed witness (0).  `UNKNOWN` against an exact `ROBUST` is **not** a violation -- it is the relaxation's cost, and it is counted instead: 470 of 2640.

On the **`cubic`** arm there is no exact mode -- `reach_layer` *raises* for `degree=3, use_base=True`, by design -- so there is no exact result to contradict and no gate asks for one.  The ground truth there is the attainable floor: `C-S3` requires `bound <= attack_margin + 1e-6` on every cubic query, with the attack being all four corners plus 4,000 samples plus a coordinate climb.

## MUST PASS

| gate | verdict | detail |
|---|:--:|---|
| `C-BUDGET` | **PASS** | {"wall_min": 6.82521662999837, "budget_min": 35.0, "n_stages": 8, "n_skipped": 0, "pass_": true} |
| `C-D1_e1_net_identity` | **PASS** | {"available": true, "train_ok": true, "test_match": true, "params_match": true, "seed_match": true, "e1_test": {"pwl": 0.008333333333333304, "cubic": 0.00666666666666671}, "got_test": {"pwl": 0.008333333333333304, "cubic": 0.006666666666666 |
| `C-D2_query_set_identity` | **PASS** | {"available": true, "arms": {"pwl": {"n_pos": 120, "n_mismatch": 0}, "cubic": {"n_pos": 120, "n_mismatch": 0}}, "pass_": true} |
| `C-D3_ladder_training_audit` | **PASS** | {"depths": [1, 2, 3, 4], "skipped": [], "train": {"1": 0.99, "2": 1.0, "3": 1.0, "4": 1.0}, "undertrained": [1], "d1_present": true, "pass_": true} |
| `C-EQ0_reference_check` | **PASS** | {"reference_available": true, "n": 60, "max_abs_diff": 0.0, "n_region_disagree": 0, "pass_": true} |
| `C-EQ1_lambda_sign_free` | **PASS** | {"n_checked": 24112, "n_mismatch": 0, "max_lam_diff": 0.0, "n_passes": 48224, "pass_": true} |
| `C-EQ2_degree1_is_exact` | **PASS** | {"off_lo_equals_off_hi": true, "backward_vs_true": 2.220446049250313e-16, "backward_vs_star_carrier": 1.1102230246251565e-16, "tol": 1e-12, "pass_": true} |
| `C-EQ3_zero_tail_is_zero` | **PASS** | {"coord_all_zero": true, "output_box_is_zero": true, "network_max_abs_on_box": 0.0, "depth2_hidden_box_zero": true, "depth2_output_degenerate": 0.0, "pass_": true} |
| `C-EQ4_h1_forced_intermediates` | **PASS** | {"n_checked": 820, "n_disagree": 0, "max_abs_diff": 1.2079226507921703e-13, "tol": 1e-08, "pass_": true} |
| `C-FIG_figure_integrity` | **PASS** | {"n_witness_rechecked": 2934, "n_witness_failed": 0, "n_annotation_checked": 114, "n_annotation_mismatch": 0, "pass_": true} |
| `C-S1_bound_never_exceeds_exact` | **PASS** | {"available": true, "n_compared": 2640, "n_violations": 0, "max_excess": 2.842170943040401e-14, "tol": 1e-07, "pass_": true} |
| `C-S2_no_verdict_contradiction` | **PASS** | {"available": true, "n_compared": 2640, "n_robust_vs_falsified": 0, "n_falsified_vs_robust": 0, "n_lost": 470, "pass_": true} |
| `C-S3_bound_under_attainable_floor` | **PASS** | {"n_compared": 10080, "n_compared_cubic": 6120, "n_violations": 0, "max_excess": 2.1316282072803006e-14, "scope": "D38 scopes this to the cubic arm; it is applied to every query here, which is stricter, never weaker", "pass_": true} |
| `C-S4_witness_reexecution` | **PASS** | {"n_falsified": 2934, "n_with_witness": 2934, "n_rechecked": 2934, "n_failed": 0, "pass_": true} |
| `C-S5_sampling_gate` | **PASS** | {"n_queries_checked": 60, "n_points_per_query": 50000, "n_method_checks": 180, "n_violations": 0, "worst_excursion": 0.0, "pass_": true} |
| `C-S6_certified_under_empirical` | **PASS** | {"n_groups": 162, "n_violations": 0, "pass_": true} |
| `C-S7_crown_best_is_max` | **PASS** | {"n_compared": 1600, "n_violations": 0, "max_abs_diff": 0.0, "pass_": true} |
| `C-X1_ibp_matches_e10` | **PASS** | {"available": true, "n_matched": 120, "n_unmatched": 0, "n_disagree": 0, "max_abs_diff": 0.0, "tol": 1e-09, "pass_": true} |

`C-EQ0` compares this module's public re-derivation of the per-coordinate relaxation against kanverify's own internal `_relax_edges` on 30 random `(layer, p, lo, hi)` draws across all E13 nets.  The private import lives **inside** that one audit function, guarded by `try/except ImportError`, and is on no certified path; if it were unavailable the gate would read `n/a`, loudly, and never `PASS`.

## Figure

`results/figures/tutorial/f19_crown_family.{pdf,png}`.  **(a) the ladder, by depth**: mean certified margin at `eps = 0.10` normalised by the attack margin, so `1.0` is the attainable ceiling and the axis is comparable across depths; error bars are the interquartile range over the points behind each marker, and every point's `n` is written into the JSON as a `kind="fig_annot"` row.  The visual claim is the member in one panel: the backward pass buys the gap between the IBP and the CROWN line, and it only opens at depth 3.  **(b) cost vs tightness**: mean seconds per query against width ratio, both log, colour = method and shape = benchmark family, so a method that is both slower *and* looser than another is visibly dominated -- including where that method is CROWN.  `star-exact` is pinned as the rule at width ratio 1.0: it exists only on the E1 `pwl` arm, and E1's cached rows put it there (Theorem 1), so the line is the member.

Figure integrity (DESIGN3 Delta E), re-run at render time so it also runs under `--render-only`: `n_witness_rechecked = 2934`, `n_witness_failed = 0`, `n_annotation_checked = 114`, `n_annotation_mismatch = 0`.  Every witness was re-loaded from the sidecar, box-tested and pushed through the network; every number annotated on the figure was recomputed from the JSON row it belongs to.


```latex
% PAPER UPDATE -- tab:family row 2 and sec-exp-e6
% every number below is formatted from a row of results/e13_crown.json
% (kind="agg", query_set="ladder", eps=0.10) -- none is hand-typed.
\textrm{CROWN-style (E13)} & \checkmark & --- & --- & --- & \checkmark & backsubstitution, 10\,ms/query at $D{=}2$; 14\,ms/query at $D{=}3$; 20\,ms/query at $D{=}4$ \\

% replacement for the \textbf{(ii)~CROWN-style} sentence:
\textbf{(ii)~CROWN-style}: Lemma~\ref{lem:parallel}'s relaxation
composed by backward substitution, no solver.  On the depth ladder at
$\epsilon=0.10$ it costs 10--20\,ms per query ($D{=}2$ to $D{=}4$) and certifies 85\% of queries at $D{=}4$,
against 75\% for plain IBP and 85\% for the star carrier; the joint
predicate's \texttt{tighten} rows are worth $+2.32$ of margin there
(H1, gate \texttt{C-EQ4}: with the intermediate ranges forced equal the
backward form and the star with \texttt{tighten=False} agree to
$10^{-8}$).  At $D{=}1$ the member is \emph{dominated} by plain IBP
(+4.080 vs +4.145), because the margin separates and IBP's per-edge range is
the exact univariate minimum.
```


```markdown
PAPER UPDATE -- E10 family table (B1 robustness, 120 queries)

| method | source | ROBUST | of | cert frac | mean bound | s/query |
|---|---|---:|---:|---:|---:|---:|
| `crown` | E13 (this run) | 85 | 120 | 0.708 | +4.899 | 0.0105 |
| `crown-best` | E13 (this run) | 85 | 120 | 0.708 | +4.938 | 0.0143 |
| `crown-elide` | E13 (this run) | 85 | 120 | 0.708 | +4.938 | 0.0143 |
| `crown-ibp` | E13 (this run) | 85 | 120 | 0.708 | +4.899 | 0.0100 |
| `ibp` | E13 (this run) | 82 | 120 | 0.683 | +2.494 | 0.0109 |
| `ibp-elide` | E13 (this run) | 82 | 120 | 0.683 | +2.613 | 0.0147 |
| `ibp` | E10 (cached) | 82 | 120 | 0.683 | +2.494 | 0.0070 |
| `ibp-elide` | E10 (cached) | 82 | 120 | 0.683 | +2.613 | 0.0089 |
| `pwa-milp-K2` | E10 (cached) | 88 | 120 | 0.733 | +6.969 | 0.0348 |
| `pwa-milp-K4` | E10 (cached) | 89 | 120 | 0.742 | +9.085 | 0.1683 |
| `pwa-milp-K8` | E10 (cached) | 90 | 120 | 0.750 | +10.122 | 1.1260 |
| `star-approx` | E10 (cached) | 88 | 120 | 0.733 | +7.896 | 0.0261 |
| `star-hybrid` | E10 (cached) | 90 | 120 | 0.750 | +10.061 | 0.8972 |

Where CROWN loses, it is said in the same table.  `ibp-elide` beats every CROWN variant on the depth-1 MNIST rows E10 measured (within 0.008 of PGD on all 9 rows), and the depth ladder here decides the depth >= 2 half of the same sentence by measurement rather than by expectation, at eps = 0.10:

  D=1: ibp-elide +4.147 vs crown-best +4.080 (ibp-elide wins); D=2: ibp-elide +3.882 vs crown-best +7.931 (crown-best wins); D=3: ibp-elide +12.508 vs crown-best +13.378 (crown-best wins); D=4: ibp-elide +5.491 vs crown-best +8.094 (crown-best wins)
```


---

Stage log (`kind="stage"` rows) and every skipped stage (`kind="skip"`) are in the JSON; a skipped stage is a row and a line, never a silence.  Cached rows: `e13_crown.json` (`kind` = `query` | `box` | `agg` | `net` | `stage` | `skip` | `dominate` | `sample_gate` | `fig_annot` | `eq4` | `selftest` | `reference_check`), vectors: `e13_crown_vectors.npz`.  Re-render with `python experiments/e13_crown.py --render-only`, which calls **no** verifier: no `reach`, no `certified_range`, no LP.
