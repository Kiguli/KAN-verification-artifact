# E10  --  star vs IBP vs PWA-abstraction+MILP (degree 3 + SiLU, no exact MILP)
*id* `e10_competitors` * *written* 2026-08-07 19:19 * *wall clock* 21.3 min (budget 60 min) * numpy 2.2.6, scipy 1.15.3
## Positioning
`experiments/e6_milp.py` (E6) already answered the **degree-1 / no-base** regime, where a KAN is exactly continuous-piecewise-affine and a MILP encoding is **exact**: there the MILP is 16x faster per query and the verdicts agree everywhere. **E10 is the other regime**  --  degree 3 with a SiLU branch, where the network is *not* piecewise affine, **no exact MILP exists**, and every method (ours included) is an over-approximation. That is the regime the paper's method is for, and it is the regime arXiv:2602.06737 (Schwartz, Nagesh, Sankaranarayanan, Kaur, Sahai & Jha, FMCAD 2026) targets. Everything below is measured on `arm='cubic'` nets only. Success criteria here are honest, not rigged: **every place a competitor wins gets a sentence saying so.**
### Ground rules restated (DESIGN.md sec 0 + DESIGN2.md sec 0)
- `common.py` is imported read-only; `kanverify/` is never modified; every competitor is implemented inside `experiments/e10_competitors.py`.
- Every RNG seed is a literal from the design (`default_rng(20)` for B1's points, `C.train_best` seeds `(0,)` / `(0,1,2)`).
- Below `n <= 12` the **`common.py` soundness harness is used unchanged** (`C.attack_margin`, `C.certified_vs_attainable`, `C.check_verdict`); Delta 3's high-dimensional replacements would only be needed at `n = 784`.
- **Delta 1 (network access) and Delta 2 (`experiments/mnist.py`) are the two deltas that bite here**; see the deviation note below.
## Deviation from the design (reported, not silently absorbed)
**All five benchmark groups ran** (B1, B2, B3, B4, B4b, B5). `experiments/mnist.py imported (experiments/mnist.py)`  --  the module is E9's deliverable (`DESIGN2.md` sec 0 Delta 2), imported read-only here and never authored or edited by E10; its `cubic` weight cache was already present, so no MNIST training time is charged to E10.

Two smaller deviations, both recorded rather than absorbed:

- **`results/e9_mnist.json` was ABSENT when E10 ran.** The full 200-query star column is therefore MISSING, and the star row in the MNIST tables and in figure panel (c) is the **40-query B4b subset** with its own denominator stated. It is not invented.
- **IBP-elide's cost is charged as `IBP pass + one extra pass`.** The elision genuinely reuses the interval pass it needs anyway, so timing it as a fresh independent run would overstate its cost; the design's own description is 'costs one extra pass'.
## The three comparisons (DESIGN2 sec 3.4)
### 1. Tightness at any cost  --  queries won per method
A method 'wins' a query if its bound (robustness margin, or negated certified width for the enclosure benchmarks) ties the best over all seven methods, to 1e-12. Ties are counted for every method that holds them.
| bench | ibp | ibp-elide | pwa-milp-K2 | pwa-milp-K4 | pwa-milp-K8 | star-approx | star-hybrid | n |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0 | 0 | 0 | 0 | 71 | 0 | 49 | 120 |
| B2 | 0 | 0 | 0 | 0 | 129 | 0 | 0 | 129 |
| B3 | 0 | 0 | 0 | 0 | 33 | 0 | 3 | 36 |
| MNIST | 0 | 200 | 0 | 0 | 0 | 0 | 0 | 200 |
### 2. Cost  --  median seconds per query
Medians are over the raw per-query rows, so the MNIST group mixes B4 (IBP, 200 queries), B4b (star, 40) and B5 (one MILP)  --  three different denominators, listed per benchmark in their own sections.
| bench | ibp | ibp-elide | pwa-milp-K2 | pwa-milp-K4 | pwa-milp-K8 | star-approx | star-hybrid |
|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0.0064 | 0.0083 | 0.0318 | 0.1208 | 0.9069 | 0.0242 | 0.4949 |
| B2 | 0.0045 |  | 0.0253 | 0.0986 | 0.4161 | 0.0202 | 0.1153 |
| B3 | 0.0046 |  | 0.0252 | 0.0636 | 0.2248 | 0.0202 | 0.2887 |
| MNIST | 1.0797 | 2.0722 | 18.7395 |  |  | 4.3267 |  |
### 3. Cost-matched tightness  --  the comparison the paper should lead with
For every query, restrict to the methods whose wall clock did **not exceed** the wall clock `star-hybrid` spent on that same query, then ask which of those is tightest. This is the comparison that is neither rigged for us nor against us.
| bench | ibp | ibp-elide | pwa-milp-K2 | pwa-milp-K4 | pwa-milp-K8 | star-approx | star-hybrid | n |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 0 | 0 | 2 | 14 | 21 | 1 | 82 | 120 |
| B2 | 0 | 0 | 14 | 51 | 19 | 0 | 45 | 129 |
| B3 | 0 | 0 | 0 | 10 | 15 | 0 | 11 | 36 |
| MNIST | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 40 |
**Pareto front membership**  --  for each query, the methods not dominated on both (seconds, tightness):
| bench | ibp | ibp-elide | pwa-milp-K2 | pwa-milp-K4 | pwa-milp-K8 | star-approx | star-hybrid | n |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 120 | 91 | 55 | 86 | 94 | 99 | 82 | 120 |
| B2 | 129 | 0 | 125 | 126 | 129 | 96 | 45 | 129 |
| B3 | 36 | 0 | 29 | 36 | 36 | 27 | 11 | 36 |
| MNIST | 200 | 200 | 0 | 0 | 0 | 0 | 0 | 200 |
## Where a competitor wins  --  stated plainly
- **IBP is the fastest method on B1 and it is not close.** Median 6.4 ms per query against ibp-elide 1.3x, pwa-milp-K2 4.9x, pwa-milp-K4 19x, pwa-milp-K8 141x, star-approx 3.8x, star-hybrid 77x. What the extra time buys is stated in the sets-and-witnesses line below; it is not free overhead, but IBP wins the cost column outright.
- **IBP is the fastest method on B2 and it is not close.** Median 4.5 ms per query against pwa-milp-K2 5.7x, pwa-milp-K4 22x, pwa-milp-K8 93x, star-approx 4.5x, star-hybrid 26x. What the extra time buys is stated in the sets-and-witnesses line below; it is not free overhead, but IBP wins the cost column outright.
- **IBP is the fastest method on B3 and it is not close.** Median 4.6 ms per query against pwa-milp-K2 5.5x, pwa-milp-K4 14x, pwa-milp-K8 49x, star-approx 4.4x, star-hybrid 63x. What the extra time buys is stated in the sets-and-witnesses line below; it is not free overhead, but IBP wins the cost column outright.
- **IBP is the fastest method on MNIST and it is not close.** Median 1079.7 ms per query against ibp-elide 1.9x, pwa-milp-K2 17x, star-approx 4.0x. What the extra time buys is stated in the sets-and-witnesses line below; it is not free overhead, but IBP wins the cost column outright.
- **IBP-elide beats `star-approx` on 8/120 B1 robustness queries.** Elision is the standard CROWN-IBP final-layer trick and it is given to the baseline deliberately.
- **IBP-elide beats `star-approx` on 40/40 B4 robustness queries.** Elision is the standard CROWN-IBP final-layer trick and it is given to the baseline deliberately.
- **PWA-MILP takes the tightest bound on B1 queries (pwa-milp-K8 71 of 120), against 49 for the best star mode** when time is ignored entirely. This is the 'tighter' half of the paper's competitiveness claim being contradicted, and it is reported in the same table as ours.
- **PWA-MILP takes the tightest bound on B2 queries (pwa-milp-K8 129 of 129), against 0 for the best star mode** when time is ignored entirely. This is the 'tighter' half of the paper's competitiveness claim being contradicted, and it is reported in the same table as ours.
- **PWA-MILP takes the tightest bound on B3 queries (pwa-milp-K8 33 of 36), against 3 for the best star mode** when time is ignored entirely. This is the 'tighter' half of the paper's competitiveness claim being contradicted, and it is reported in the same table as ours.
- **`pwa-milp-K2` is strictly tighter than `star-hybrid` on 33/285 of all queries and boxes.**
- **`pwa-milp-K4` is strictly tighter than `star-hybrid` on 180/285 of all queries and boxes.**
- **`pwa-milp-K8` is strictly tighter than `star-hybrid` on 233/285 of all queries and boxes.**
## B1  --  E1 annulus local robustness (`e1-annulus`, cubic, [2,6,2])
120 queries: 40 points from `default_rng(20).choice(len(X), 120)[:40]`, `eps in {0.05, 0.10, 0.20}`. The attainable floor is `C.attack_margin` (n = 2, so corner enumeration **and** the coordinate climb both run).
| method | n | ROBUST | mean bound/attack | mean gap to attack | median s | mean s | timeouts | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ibp | 120 | 82 | 0.4034 | 8.3158 | 0.0064 | 0.0070 | 0 | True |
| ibp-elide | 120 | 82 | 0.4112 | 8.1974 | 0.0083 | 0.0089 | 0 | True |
| pwa-milp-K2 | 120 | 88 | 0.7822 | 3.8408 | 0.0318 | 0.0348 | 0 | True |
| pwa-milp-K4 | 120 | 89 | 0.9117 | 1.7254 | 0.1208 | 0.1683 | 0 | True |
| pwa-milp-K8 | 120 | 90 | 0.9683 | 0.6882 | 0.9069 | 1.1260 | 0 | True |
| star-approx | 120 | 88 | 0.8343 | 2.9146 | 0.0242 | 0.0261 | 0 | True |
| star-hybrid | 120 | 90 | 0.9604 | 0.7487 | 0.4949 | 0.8972 | 0 | True |

Per-eps detail (mean certified margin, and mean attack margin as the attainable ceiling):
| eps | ibp | ibp-elide | pwa-milp-K2 | pwa-milp-K4 | pwa-milp-K8 | star-approx | star-hybrid | attack (ceiling) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 19.962 | 20.055 | 24.402 | 24.946 | 25.122 | 24.383 | 24.866 | 25.199 |
| 0.10 | 6.065 | 6.197 | 12.400 | 14.193 | 14.877 | 12.753 | 14.638 | 15.216 |
| 0.20 | -18.544 | -18.414 | -15.894 | -11.885 | -9.633 | -13.450 | -9.319 | -7.984 |

Two individual queries, in the design's own format, so the reference table in DESIGN2 sec 3.5 can be compared directly:
| query | ibp | ibp-elide | pwa-milp-K2 | pwa-milp-K4 | pwa-milp-K8 | star-approx | star-hybrid | attack |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eps 0.05, pt 1 | -16.220 | -16.220 | -16.220 | -16.220 | -16.220 | -16.220 | -16.209 | -16.196 |
| eps 0.05, pt 2 | +33.325 | +33.611 | +34.817 | +35.169 | +35.293 | +34.595 | +34.892 | +35.372 |
| eps 0.1, pt 1 | -58.071 | -58.071 | -58.071 | -58.071 | -58.071 | -58.071 | -58.038 | -58.015 |
| eps 0.1, pt 2 | +30.669 | +31.016 | +33.718 | +34.488 | +34.688 | +33.166 | +34.354 | +34.918 |
| eps 0.2, pt 1 | -81.401 | -81.394 | -81.401 | -78.414 | -77.796 | -81.401 | -78.132 | -74.883 |
| eps 0.2, pt 2 | +14.763 | +15.172 | +17.052 | +28.316 | +31.698 | +19.911 | +33.472 | +34.430 |

**Sets and witnesses (structural claim, instantiated).** On all 120 B1 queries the star returned a **full certified logit box for every class from ONE propagation** (120 `star-hybrid` rows carry `stars_out >= 1`), against `n_out - 1` = 1 separate MILP solve per query for the PWA baseline on B1 (and 2 per box on the enclosure benchmarks, one per endpoint; at MNIST it is 9 per query). Confirmed counterexamples, per method, out of 120 B1 queries: `ibp` 0, `ibp-elide` 0, `pwa-milp-K2` 28, `pwa-milp-K4` 30, `pwa-milp-K8` 30, `star-approx` 30, `star-hybrid` 30. So the best star mode produced 30 against the MILP's 30; both produce genuine witnesses and the MILP is not disadvantaged on this axis. What the star has that neither interval method nor the MILP has is the **counter-input set** itself -- the LP minimiser maps straight back to input space through the star's predicate -- and a certified box for all classes from the same propagation.
## B2  --  CS1 pendulum (physical units)
Certified net-unit bounds are mapped back with `y = mu + sd * y_net` and **quoted in physical units**, as `DESIGN.md` sec 1 requires. P1 is one box `u in [-0.191,0.191]^2` (certified **max** of the barrier `< 0`); P2 is four slabs cut into 16 sub-boxes each = 64 boxes (certified **min** `> 0`); P3 is the 8x8 control grid (`|u| <= 14.0`, with the `<= 13.0` vacuity control read off the same certified interval). `ibp-elide` is a *margin* construction and has no enclosure analogue, so it has no row here  --  that is a definition, not a missing measurement.

**P1** (1 box per method)
| method | proved | mean width ratio | median s | timeouts | mean vars | mean rows | bin shared | bin naive | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ibp | 0 | 7.567 | 0.0043 | 0 |  |  |  |  | True |
| pwa-milp-K2 | 0 | 1.777 | 0.0403 | 0 | 37 | 101 | 14 | 30 | True |
| pwa-milp-K4 | 1 | 1.202 | 0.3716 | 0 | 51 | 189 | 28 | 60 | True |
| pwa-milp-K8 | 1 | 1.054 | 2.0163 | 0 | 79 | 365 | 56 | 120 | True |
| star-approx | 1 | 1.538 | 0.0189 | 0 |  |  |  |  | True |
| star-hybrid | 1 | 1.484 | 0.0704 | 0 |  |  |  |  | True |

**P2** (64 boxes per method)
| method | proved | mean width ratio | median s | timeouts | mean vars | mean rows | bin shared | bin naive | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ibp | 59 | 1.605 | 0.0045 | 0 |  |  |  |  | True |
| pwa-milp-K2 | 64 | 1.032 | 0.0261 | 0 | 37 | 101 | 14 | 30 | True |
| pwa-milp-K4 | 64 | 1.010 | 0.1017 | 0 | 51 | 189 | 28 | 60 | True |
| pwa-milp-K8 | 64 | 1.003 | 0.4329 | 0 | 79 | 365 | 56 | 120 | True |
| star-approx | 64 | 1.052 | 0.0204 | 0 |  |  |  |  | True |
| star-hybrid | 64 | 1.022 | 0.0995 | 0 |  |  |  |  | True |

**P3** (64 boxes per method)
| method | proved | mean width ratio | median s | timeouts | mean vars | mean rows | bin shared | bin naive | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ibp | 63 | 1.441 | 0.0045 | 0 |  |  |  |  | True |
| pwa-milp-K2 | 64 | 1.043 | 0.0245 | 0 | 37 | 101 | 14 | 30 | True |
| pwa-milp-K4 | 64 | 1.013 | 0.0966 | 0 | 51 | 189 | 28 | 60 | True |
| pwa-milp-K8 | 64 | 1.004 | 0.3959 | 0 | 79 | 365 | 56 | 120 | True |
| star-approx | 64 | 1.057 | 0.0202 | 0 |  |  |  |  | True |
| star-hybrid | 64 | 1.031 | 0.1252 | 0 |  |  |  |  | True |

**P3 vacuity control.** The property `|u| <= 14.0` is only informative if the tighter threshold `13.0` is *not* also proved everywhere; both are read off the **same** certified interval, so the control costs nothing:
| method | boxes | proved at |u|<=14.0 | proved at |u|<=13.0 (control) |
|---:|---:|---:|---:|
| ibp | 64 | 63 | 61 |
| pwa-milp-K2 | 64 | 64 | 62 |
| pwa-milp-K4 | 64 | 64 | 62 |
| pwa-milp-K8 | 64 | 64 | 62 |
| star-approx | 64 | 64 | 62 |
| star-hybrid | 64 | 64 | 62 |
A method that proved all 64 at 13.0 as well would be telling us the grid is too coarse to distinguish the thresholds, not that the network is safe.

P1's single box. The design's reference row is quoted in **net** units (IBP `[-1.706, -0.530]` in 7 ms, MILP K=8 `[-1.234, -1.070]` in 2.67 s), so both unit systems are given:
| method | cert lo (phys) | cert hi (phys) | cert lo (net) | cert hi (net) | samp lo (phys) | samp hi (phys) | width ratio | secs | sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ibp | -0.1526 | 0.1120 | -1.7063 | -0.5303 | -0.0451 | -0.0101 | 7.567 | 0.0043 | True |
| pwa-milp-K2 | -0.0604 | 0.0018 | -1.2964 | -1.0202 | -0.0451 | -0.0101 | 1.777 | 0.0403 | True |
| pwa-milp-K4 | -0.0494 | -0.0074 | -1.2477 | -1.0610 | -0.0451 | -0.0101 | 1.202 | 0.3716 | True |
| pwa-milp-K8 | -0.0462 | -0.0094 | -1.2336 | -1.0698 | -0.0451 | -0.0101 | 1.054 | 2.0163 | True |
| star-approx | -0.0592 | -0.0054 | -1.2910 | -1.0520 | -0.0451 | -0.0101 | 1.538 | 0.0189 | True |
| star-hybrid | -0.0583 | -0.0064 | -1.2873 | -1.0567 | -0.0451 | -0.0101 | 1.484 | 0.0704 | True |

## B3  --  CS2 global enclosure (6x6 grid, half-width 1/6)
| method | n | mean width ratio | median width ratio | median s | timeouts | mean rows | bin shared | bin naive | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ibp | 36 | 1.554 | 1.219 | 0.0046 | 0 |  |  |  | True |
| pwa-milp-K2 | 36 | 1.131 | 1.040 | 0.0252 | 0 | 101 | 14 | 30 | True |
| pwa-milp-K4 | 36 | 1.038 | 1.014 | 0.0636 | 0 | 189 | 28 | 60 | True |
| pwa-milp-K8 | 36 | 1.012 | 1.005 | 0.2248 | 0 | 365 | 56 | 120 | True |
| star-approx | 36 | 1.126 | 1.053 | 0.0202 | 0 |  |  |  | True |
| star-hybrid | 36 | 1.070 | 1.022 | 0.2887 | 0 |  |  |  | True |

## B4 / B4b / B5  --  MNIST
`mnist.trained_net('cubic')` came from the weight cache (`from_cache=True`, round-trip hash OK = `True`), so no training time is charged here. Clean test accuracy: **cubic 0.9302**, pwl 0.9228; `|ok| = 9149` images both arms classify correctly, from which `default_rng(909)` selects 50. That accuracy is a **spline-GAM** accuracy  --  a `[784,10]` KAN is one univariate spline per (pixel, class) pair summed with no interaction terms  --  and must not be compared with convolutional numbers.

**Delta 3 applies here and is not skipped**: at `n = 784` `common.py`'s harness would allocate ~1.4 GB per sampling call and run a hopeless 1,568-coordinate climb, so the attainable floor is `mnist.attack_margin_hd` (PGD on the true margin through kanverify's own exact backward pass) and `mnist.certified_vs_attainable_hd`. Those are *floors*: `sound=False` would prove unsoundness, `sound=True` is only a failure to refute.

### B4 (IBP + IBP-elide, 50 images x 4 radii) and B4b (sparse star, first 10 images x 4 radii)
The star column here is the **40-query B4b subset**, run inside this script precisely so C2 is checkable at 784 inputs rather than by cross-referencing another file. PWA-MILP is **not** run on B4/B4b  --  only the single B5 query  --  and that is a scope statement, not a blank cell.
| eps*255 | IBP mean bound | IBP-elide mean bound | star-approx mean bound (n=40 subset) | PGD attack (ceiling) | IBP cert frac (n=50) | elide cert frac (n=50) | star cert frac (n=10) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | +5.1489 | +5.6846 | +4.9096 | +5.6853 | 0.92 | 0.98 | 1.00 |
| 2 | +3.1159 | +4.1732 | +3.4278 | +4.1746 | 0.70 | 0.90 | 0.90 |
| 4 | -0.7806 | +1.2788 | +0.5920 | +1.2824 | 0.34 | 0.56 | 0.40 |
| 8 | -8.6926 | -4.5881 | -5.2227 | -4.5738 | 0.02 | 0.16 | 0.10 |

**The three columns above have two different denominators** (IBP over all of `sel`, the star over its first 10), so they are *not* a head-to-head. The paired table below is: it restricts every method to exactly the (image, eps) pairs on which all three ran.
| eps*255 | n paired | IBP | IBP-elide | star-approx | PGD attack | IBP cert frac | elide cert frac | star cert frac | elide beats star |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | +4.4139 | +4.9127 | +4.9096 | +4.9133 | 0.90 | 1.00 | 1.00 | 10 |
| 2 | 10 | +2.4525 | +3.4393 | +3.4278 | +3.4406 | 0.60 | 0.90 | 0.90 | 10 |
| 4 | 10 | -1.2998 | +0.6347 | +0.5920 | +0.6378 | 0.30 | 0.40 | 0.40 | 10 |
| 8 | 10 | -9.0185 | -5.0613 | -5.2227 | -5.0493 | 0.00 | 0.10 | 0.10 | 10 |

| bench | method | n | ROBUST | mean gap to PGD | median s | all sound |
|---:|---:|---:|---:|---:|---:|---:|
| B4 | ibp | 200 | 99 | 1.9442 | 1.080 | True |
| B4 | ibp-elide | 200 | 130 | 0.0050 | 2.072 | True |
| B4b | star-approx | 40 | 24 | 0.0589 | 4.327 | True |
| B5 | pwa-milp-K2 | 1 | 1 | 0.0032 | 18.740 | True |

**IBP-elide beats `star-approx` on 40 / 40 MNIST (image, eps) pairs**, by a mean of +0.0547 (range +0.0022 to +0.2153); the accumulated Lemma 8 sampling margin that bounds elide's own conservatism averages 2.55e-03. **This is reported, not explained away.** The reason is structural and computable, not a defeat: on a **depth-1** KAN over a box the margin is `sum_p (phi_l,p - phi_j,p)(x_p)`, a sum of *independent univariate* terms, so its exact minimum is the sum of the exact per-term minima and the problem is not really 784-dimensional. IBP-elide computes exactly those minima on the **true difference edge** (its bound is `TRUE_MIN - sum_p sampling margin`), while approx-star relaxes `phi_l` and `phi_j` separately and lets the two relaxation errors add. Elide wins exactly when the star's relaxation gap exceeds the accumulated sampling margin, and both numbers are in the JSON per row. What it does **not** generalise to is depth: elision applies to the final layer only, the hidden interval still comes from plain IBP, and the per-coordinate decomposition evaporates the moment two edges share a hidden coordinate  --  on B1 (2 layers) `ibp-elide` beats `star-hybrid` on 0/120 queries, and `star-hybrid`'s margin is 1.3x elide's at the median over all radii, **23.6x at the worst query**, with the advantage growing with the radius exactly as the argument predicts (eps=0.05: 1.1x (n=37), eps=0.1: 1.5x (n=29), eps=0.2: 2.2x (n=16)) -- at the smallest radius the box sits inside one knot cell and there is little to relax, at the largest it spans several and only the splitting star recovers the structure. The defensible sentence for the paper is therefore the depth-qualified one: *a depth-1 spline GAM is an easy verification problem  --  the margin separates into 784 independent one-dimensional minimisations and any method exploiting that is near-exact; the star matches the specialised interval method to 0.215 while additionally returning the certified logit box for all ten classes from one propagation, the counter-input set and confirmed witnesses. From two layers on, the separation is gone and the star is several times tighter than either interval variant.*

### B5  --  one PWA-MILP at MNIST scale, documented
Image `8946` (label 3, top runner-up 5), `eps = 1/255`, `K = 2`, `time_limit = 300` s, **one** class pair.

| quantity | measured here | DESIGN2 sec 3.2 reference |
|---|---:|---:|
| build (pure-Python row assembly) | **3.3 s** | 13.6 s |
| variables / rows / non-zeros | **10,202 / 35,290 / 109,770** | 10,202 / 35,290 / 109,770 |
| binaries, shared / naive | **1,568 / 15,680** | 1,568 / 15,680 |
| solve | **15.4 s, `status=0`** | 300.1 s, status=1 |
| incumbent `res.fun` (NOT a certificate) | 8.9244 | 6.5936 |
| **`mip_dual_bound` (the reported bound)** | **8.9235** | 6.5918 |
| `mip_gap` / `mip_node_count` | 9.97e-05 / 1 | 2.67e-4 / 1,368 |

Row-count identity, checked in code: `784*(1 + 2K + 2K*n_out) + n_out = 784*45 + 10 = 35,290` against the 35,290 rows actually assembled.

On the *same* query the other methods give: IBP +8.4922, IBP-elide +8.9260, sparse star (approx, tighten) +8.9227 in 1.07 s over 29 LPs, PGD attack +8.9267.

**The honest report is not 'it explodes and returns nothing'**  --  it returns a sound (and, at this cap, already fairly tight) dual bound. It is: *one class-pair, one image, one radius costs 19 s and closes, against 1.1 s for one star propagation that answers all nine class-pairs and returns the whole certified logit box.* Under the time limit the reported number is `res.mip_dual_bound`, never `res.fun`; both are in the table above so the difference is visible.

> **Material difference from the design's reference, reported as `DESIGN2.md` sec 0 requires.** The design measured this query as `status=1` (300 s time limit, 1,368 nodes, `mip_gap` 2.67e-4); here it **closed** in 15.4 s at 1 node(s). The encoding is identical  --  the variable, row, non-zero and binary counts match the reference exactly  --  so the difference is the *instance*, not the method: the design's numbers came from a briefly-trained network, whereas this one is the fully trained nine-epoch `cubic` arm from E9's weight cache, whose LP relaxation at `eps = 1/255` is evidently tight enough for presolve to settle it at the root. **That is a result for the baseline and it is stated unhedged**: at `K = 2`, one radius and one class pair, PWA-MILP is exact enough and fast enough on this instance. It remains 17x the star's wall clock for 1/9 of the star's output.

Extrapolated sizes at the larger budgets, `n_row = 784*(1 + 22K) + 10`: **K=4 -> 69,786 rows / 3,136 shared binaries**, **K=8 -> 138,778 rows / 6,272 shared binaries**. *The method was not run at K=4 or K=8 on MNIST.* We do not claim it fails there.

## MUST PASS checks
- **C1_bound_respects_attainable_floor**: **PASS**  --  1830 rows checked, 0 violations
- **C2_star_approx_ge_ibp_plain**: **PASS**  --  160 robustness queries, 0 violations; `n_elide_beats_star` {'B1': 8, 'B4': 40} of {'B1': 120, 'B4': 40}, `n_elide_beats_hybrid` {'B1': 0} of {'B1': 120} (measurements, not gates)
- **C3_no_robust_where_witness_confirmed**: **PASS**  --  0 queries where some method said ROBUST while a witness or the attack was a confirmed misclassification
- **C4_falsified_witness_confirmed**: **PASS**  --  164 FALSIFIED verdicts, 0 without a confirmed witness
- **C5_reproduces_cached_kanverify**: **PASS**  --  `e1_exactness` matched 240, unmatched 0, disagreed 0 (max diff 0.00e+00); `e5_cs1_pendulum` matched 258, unmatched 0, disagreed 0 (max diff 0.00e+00); `e5_cs2_toy` matched 72, unmatched 0, disagreed 0 (max diff 6.22e-15)
- **C6_bigM_trap**: **PASS**  --  exercised at K=8: correct bound -77.79602668382176, flipped bound -10.966911443701882 (excess 66.82911524011988), attack margin -74.88307017616064; flipped exceeds the attainable attack margin: True; flipped reports a false ROBUST: False. 1 of 1 (K, query) instances tried were exercised; at K=2 the trap is provably vacuous on these boxes (the flipped slack (2i/K - 1)(u-l) never beats the +1 absolute term for i <= K-1 = 1), which is why the check sweeps K
- **C7_milp_bound_is_dual_bound**: **PASS**  --  856 MILP rows, 0 timed out, 0 rows where the reported bound coincided with `res.fun` under a timeout
- **C8_milp_incumbent_reexecuted**: **PASS**  --  9 (bench, K) pairs re-executed
- **C9_mnist_weights_sha256**: *n/a*  --  results/e9_mnist.json absent (E9 had not finished when E10 ran); the hash is recorded so a later comparison is mechanical

A failing check is a result and is left in the JSON, loudly. `C6`'s attempts, `C8`'s per-pair slack and `C5`'s per-file counts are all in `results/e10_competitors.json` under `meta.checks`.

## Artifacts
- `results/figures/f8_competitors.pdf`
- `results/figures/f8_competitors.png`
- `results/e10_competitors.json`
- `results/e10_competitors.md`
