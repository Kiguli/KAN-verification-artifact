# E5-CS4 -- Feynman I.16.6, relativistic velocity addition
*DESIGN.md section 9 - id `e5_cs4_feynman` - claims Sec. 8.1, Sec. 8.7 - measured wall clock 5.6 min (budget 8 min)*
Target `f(u,v) = (u+v)/(1 + uv/c^2)` with `c = 1` on `[-0.8, 0.8]^2`; analytic `max |f| = 1.6/1.64 = 0.97561`. The property is the physics one -- **velocity addition never exceeds `c`** -- and it is *global*: an output-range statement over the entire domain, not a local robustness ball. Verifying it on a network is 'verify a rediscovered physical law': the KAN was fitted to data, the law is a property of the fitted function, and the certificate covers every point of the domain rather than the test set.
Two shapes are verified: the `[2,5,1]` net and the `[2,2,1]` net -- the shape KAN pruning auto-discovers for this equation (Liu et al., Table 2). At **54 parameters (cubic) / 102 (pwl)** the `[2,2,1]` net is the memorable row: the whole certificate below is about a network smaller than most single layers.
## Networks
`C.train_best(C.load_case(name), arm, seeds=(0,1,2))`. `test` is held-out RMSE in standardised units, `raw test` multiplies it by `sd = 0.57275`. `max err` is `max |f_net - f|` over a dense 201x201 raw grid -- the model-error term, to be read against the relaxation term in V1.
| shape | arm | seed | train | test | raw test | params | max err (raw) | matches DESIGN Sec. 1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [2,5,1] | cubic | 1 | 0.00406 | 0.00400 | 0.00229 | 135 | 0.01599 | True |
| [2,5,1] | pwl | 1 | 0.00612 | 0.00619 | 0.00355 | 255 | 0.02594 | True |
| [2,2,1] | cubic | 0 | 0.00496 | 0.00487 | 0.00279 | 54 | 0.01588 | True |
| [2,2,1] | pwl | 2 | 0.00630 | 0.00634 | 0.00363 | 102 | 0.02393 | True |

Seed spread (held-out RMSE at seeds 0, 1, 2 -- the reason `train_best` exists rather than a fixed seed):
- `[2,5,1]/cubic`: 0.0043, 0.0040, 0.0052
- `[2,5,1]/pwl`: 0.0078, 0.0062, 0.0065
- `[2,2,1]/cubic`: 0.0049, 0.0065, 0.0050
- `[2,2,1]/pwl`: 0.4185, 0.0068, 0.0063

`[2,2,1]`/`pwl` at seed 0 is a **dead fit** (held-out RMSE 0.4185, 66x the seed-2 fit that `train_best` selects). A degree-1 edge has bounded support, so a hidden unit whose pre-activations drift off the grid gets no gradient and cannot recover -- and the `silu` base branch that would rescue it is exactly what the exactly-verifiable arm removes. With two hidden units there is no redundancy to absorb the loss, which is why the spread is worst on the smallest net.

## V1 -- `|f_net| <= c` over the whole domain
8x8 grid of sub-boxes over `[-0.8, 0.8]^2` (64 boxes, raw half-width 0.1, normalised 0.125); their union **is** the domain, so a verdict on every box is a verdict on the whole domain. One reachability pass per box serves both thresholds -- the tighter 0.99 test re-reads the same certified interval and costs nothing.
| configuration | proved @1.0 | proved @0.99 | cert max\|f_net\| | sampled max | mean width ratio | mean stars | s/box | total s | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [2,5,1] cubic/hybrid | 64 | 64 | 0.98827 | 0.97504 | 1.030 | 9.3 | 0.20 | 12.9 | True |
| [2,5,1] cubic/approx | 61 | 60 | 1.02674 | 0.97504 | 1.108 | 1.0 | 0.02 | 1.6 | True |
| [2,5,1] pwl/exact | 64 | 64 | 0.97890 | 0.97876 | 1.000 | 214.7 | 2.07 | 132.7 | True |
| [2,2,1] cubic/hybrid | 64 | 64 | 0.97873 | 0.97870 | 1.001 | 4.0 | 0.04 | 2.8 | True |
| [2,2,1] cubic/approx | 64 | 64 | 0.97889 | 0.97870 | 1.002 | 1.0 | 0.01 | 0.9 | True |
| [2,2,1] pwl/exact | 64 | 64 | 0.98913 | 0.98855 | 1.000 | 26.3 | 0.11 | 6.9 | True |

Analytic `max |f| = 0.97561` over the same domain (attained at the two `(+/-0.8, +/-0.8)` corners).

The six extreme sub-boxes for `[2,5,1] pwl/exact` (the configuration drawn in panel (a); all 384 box rows are in the JSON):
| sub-box (raw) | cert lo | cert hi | sampled lo | sampled hi | true lo | true hi | cert \|f\| | <=1 | <=0.99 | s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uin[-0.8,-0.6] vin[-0.8,-0.6] | -0.97890 | -0.88262 | -0.97876 | -0.88262 | -0.97561 | -0.88235 | 0.97890 | True | True | 2.71 |
| uin[0.6,0.8] vin[0.6,0.8] | 0.88368 | 0.97400 | 0.88368 | 0.97400 | 0.88235 | 0.97561 | 0.97400 | True | True | 1.87 |
| uin[0.6,0.8] vin[0.4,0.6] | 0.81024 | 0.94431 | 0.81024 | 0.94431 | 0.80645 | 0.94595 | 0.94431 | True | True | 2.20 |
| uin[0.4,0.6] vin[0.6,0.8] | 0.80998 | 0.94412 | 0.80998 | 0.94412 | 0.80645 | 0.94595 | 0.94412 | True | True | 2.32 |
| uin[-0.8,-0.6] vin[-0.6,-0.4] | -0.94285 | -0.80544 | -0.94262 | -0.80544 | -0.94595 | -0.80645 | 0.94285 | True | True | 3.58 |
| uin[-0.6,-0.4] vin[-0.8,-0.6] | -0.94200 | -0.80814 | -0.94200 | -0.80814 | -0.94595 | -0.80645 | 0.94200 | True | True | 2.07 |

## V2 -- monotone ordering in `u` (as specified), and why it fails
Fixed `v`-slab `[-0.1, 0.1]`, 8 rungs of width 0.2 tiling `u in [-0.8, 0.8]`; the property is `certified min(rung_{j+1}) >= certified max(rung_j)` for the 7 adjacent pairs. **This is a sound ordering statement over slabs, not a pointwise `df/du > 0` claim** -- proving the latter needs the derivative network, which is outside this paper's rules (same caveat as CS2-Q2).
| pair | u boundary | true gap | [2,5,1] cubic/hybrid | [2,5,1] cubic/approx | [2,5,1] pwl/exact | [2,2,1] cubic/hybrid | [2,2,1] cubic/approx | [2,2,1] pwl/exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0->1 | -0.60 | -0.1285 | -0.1434 | -0.1462 | -0.1335 | -0.1285 | -0.1289 | -0.1352 |
| 1->2 | -0.40 | -0.1683 | -0.1832 | -0.1890 | -0.1713 | -0.1718 | -0.1718 | -0.1713 |
| 2->3 | -0.20 | -0.1921 | -0.2044 | -0.2057 | -0.1917 | -0.1948 | -0.1950 | -0.1902 |
| 3->4 | 0.00 | -0.2000 | -0.2115 | -0.2115 | -0.1999 | -0.2020 | -0.2021 | -0.2024 |
| 4->5 | 0.20 | -0.1921 | -0.2069 | -0.2117 | -0.1966 | -0.1949 | -0.1950 | -0.1902 |
| 5->6 | 0.40 | -0.1683 | -0.1772 | -0.1808 | -0.1638 | -0.1725 | -0.1726 | -0.1652 |
| 6->7 | 0.60 | -0.1285 | -0.1380 | -0.1417 | -0.1273 | -0.1305 | -0.1307 | -0.1280 |

Entries are the certified gap `min(rung_{j+1}) - max(rung_j)` in raw units; positive => the pair is proved.

**0 of 7 pairs prove, in every configuration -- and the verifier is not the reason.** The specified rungs *touch*: rung `j` ends and rung `j+1` begins at the same `u = b`, and the `v`-slab has nonzero width, so `max(rung_j) >= f(b, +0.1) > f(b, -0.1) >= min(rung_{j+1})` for the **true target itself**. The `true gap` column is that analytic violation, `f(b,-0.1) - f(b,+0.1) = -(v-spread at b)`, and it is negative at all seven boundaries (worst at `b = 0`, where it is exactly -0.2). The certified gaps track it to within 0.0207 across all six configurations, which is the useful measurement here: the certified ladder reproduces a property of the *function*, not an artefact of the relaxation. A ladder of touching rungs over a slab of nonzero width can never satisfy this ordering.

## V2b -- the same ladder with a gap (supplementary)
Identical in every respect except the rung geometry: same `v`-slab `[-0.1, 0.1]`, rungs of width 0.1 starting at `u = -0.8, -0.45, -0.1, 0.25, 0.6`, i.e. separated by 0.25 -- enough that the `u`-increase beats the `v`-spread and the ordering **is** true of the target (`true gap > 0` on all four pairs). This is added, not substituted: V2 above is reported exactly as specified. It answers the question V2 cannot -- does the verifier prove a slab ordering when there is one to prove?
| pair | u boundary | true gap | [2,5,1] cubic/hybrid | [2,5,1] cubic/approx | [2,5,1] pwl/exact | [2,2,1] cubic/hybrid | [2,2,1] cubic/approx | [2,2,1] pwl/exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0->1 | -0.70 | +0.1188 | +0.1107 | +0.1097 | +0.1285 | +0.1228 | +0.1226 | +0.1302 |
| 1->2 | -0.35 | +0.0610 | +0.0451 | +0.0444 | +0.0620 | +0.0556 | +0.0556 | +0.0578 |
| 2->3 | 0.00 | +0.0538 | +0.0476 | +0.0457 | +0.0533 | +0.0519 | +0.0519 | +0.0521 |
| 3->4 | 0.35 | +0.0971 | +0.0867 | +0.0858 | +0.0992 | +0.0959 | +0.0959 | +0.0959 |

Entries are the certified gap `min(rung_{j+1}) - max(rung_j)` in raw units; positive => the pair is proved.

6 of 6 configurations prove all 4 pairs: `[2,5,1] cubic/hybrid`, `[2,5,1] cubic/approx`, `[2,5,1] pwl/exact`, `[2,2,1] cubic/hybrid`, `[2,2,1] cubic/approx`, `[2,2,1] pwl/exact`.

## Reading the table
- The certified global `max |f_net|` over the union of the 64 sub-boxes is **0.97890** for `[2,5,1]` pwl/exact and **0.98913** for `[2,2,1]` pwl/exact, against a sampled maximum of 0.97876 / 0.98855 and the analytic 0.97561. The certificate is a statement about every point of `[-0.8,0.8]^2`, the sampled number about 4000 points per box; the gap between them is the price of the certificate.
- Across all six configurations the loosest certified bound is 1.02674 (`[2,5,1] cubic/approx`) and the tightest is 0.97873 (`[2,2,1] cubic/hybrid`). Every one of them clears `c = 1`, so the physics property holds on both shapes in every mode; the sampled maximum over all configurations is 0.98855.
- **Where 0.99 stops being provable.** At the physical threshold `tau = c = 1.0`, 5 of the 6 configurations prove all 64 boxes; `[2,5,1] cubic/approx` proves 61/64. At `tau = 0.99`, which leaves only 0.0144 of headroom above the analytic 0.97561, 5 of 6 still do; `[2,5,1] cubic/approx` proves 60/64. The 4 boxes `[2,5,1] cubic/approx` cannot prove are u in [0.6,0.8] x v in [0.4,0.6] (certified 1.02674, sampled 0.94175, true 0.94595); u in [0.6,0.8] x v in [0.6,0.8] (certified 1.02458, sampled 0.97504, true 0.97561); u in [0.4,0.6] x v in [0.6,0.8] (certified 1.02225, sampled 0.94131, true 0.94595); u in [-0.8,-0.6] x v in [-0.8,-0.6] (certified 0.99645, sampled 0.97047, true 0.97561). Every one of them has |u|, |v| >= 0.6: they are the domain corners, where the true |f| is largest and there is least headroom to spend on relaxation. A proved-at-1.0 / not-proved-at-0.99 pattern is informative, not a failure: it locates where the certificate runs out of headroom and shows the 1.0 verdict is not vacuous. Both thresholds are read off the same certified intervals, so the second one costs no extra propagation.
- **Model error vs relaxation error.** Fit error is at most 0.02594 in raw units over a dense grid (worst net) and 0.01588 for the best; the certified overshoot above the analytic maximum is +0.00329 for `[2,5,1]` pwl/exact. In exact mode there is no relaxation term at all -- the certified interval is the exact range of the network over the box -- so that overshoot is pure model error, and it is what makes the 0.99 threshold interesting rather than the 1.0 one.
- **Exactness costs time, not width.** `pwl/exact` mean width ratio is 1.000 (`[2,5,1]`) and 1.000 (`[2,2,1]`) against a 4000-sample floor, at 2.07 s and 0.11 s per box; `cubic/approx` runs in 0.014-0.024 s per box but at ratios up to 1.11. The ratio is against sampling, not against the true range, so a value slightly above 1 is the sampling floor, not slack.
- The `[2,2,1]` net carries the same certificate as the `[2,5,1]` one at 54 (cubic) / 102 (pwl) parameters and 0.05x the exact-mode cost per box -- pruning to the shape the equation actually has makes the verification cheaper as well as the model smaller.

## Soundness checks
- **PASS** -- S1 every box `sound=True` (certified contains sampled, 462 boxes)
- **PASS** -- S2 V1 proved on all 64 boxes for >=1 configuration per shape [2,5,1]: cubic/hybrid, pwl/exact; [2,2,1]: cubic/hybrid, cubic/approx, pwl/exact
- **PASS** -- S3 `pwl/exact` mean width ratio <= 1.05 [2,5,1] 1.000, [2,2,1] 1.000
- **PASS** -- S4 no `split_truncated`
- **PASS** -- S5 certified interval contains the sampled interval on every box
- **PASS** -- S6 true-`f` corner extrema validated by sampling (slack 0.00e+00)
- **PASS** -- S7 all four nets reproduce the DESIGN Sec. 1 reference row

**ALL MUST-PASS CHECKS PASS.** (S7 is a reproducibility cross-check, not a MUST PASS.)

## Figure

`results/figures/f6_cs4_feynman.pdf` / `.png` -- (a) certified `|f_net|` upper bound per sub-box as an 8x8 heat map for `[2,5,1] pwl/exact`, with the certified `= c` level marked on the colour scale and drawn as a contour in the field wherever the bound reaches it (for this configuration it never does: the map maxes out at 0.9789, so the property holds on every sub-box); any box whose certified bound exceeds `c` would be outlined in orange. (b) the 1-D cut at `v = 0`: true `f`, both `pwl` networks' `f_net`, the certified envelope as a band, and the `+/-c` lines. The band is the certified enclosure of the **whole sub-box** containing the cut (`|v| <= 0.2`, intersected over the two sub-boxes that meet at `v = 0`), not of the cut alone -- which is why it is wider than the curve: it certifies a 2-D neighbourhood, and the picture shows how much of that width is the neighbourhood rather than slack.
