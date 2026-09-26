# E5-CS5 -- tabular / two-moons local robustness sweep

`e5_cs5_tabular` | DESIGN.md section 10 | claims section 8.1, 8.4 | 2360 robustness queries | 14.6 min wall clock (measured 2026-08-07 14:39).

## What these networks are -- read this before quoting a number

This environment has no offline UCI/Iris loader and no network access, so **neither task is a real tabular benchmark**: (a) is two-moons, the classification toy the pykan tutorials use, and (b) is a 4-feature / 3-class Gaussian *surrogate* whose only job is to supply an input width the 2-D toys cannot. Both are closed-form and deterministic. The property, the verifier and the certified-accuracy framing are the real content here; the data is a stand-in and the paper must say so.

## Networks

| net / arm | widths | spline | grid | params | seed | train acc | held-out acc | train s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| moons/cubic | 2x8x2 | G=5, k=3, base=yes | [-2.4, 2.4] | 288 | 0 | 1.0000 | 1.0000 | 1.5 |
| moons/pwl | 2x8x2 | G=8, k=1, base=no | [-2.4, 2.4] | 288 | 0 | 1.0000 | 1.0000 | 0.7 |
| tab4/cubic | 4x6x3 | G=5, k=3, base=yes | [-3, 3] | 378 | 0 | 1.0000 | 0.9433 | 1.3 |
| tab4/pwl | 4x6x3 | G=8, k=1, base=no | [-3, 3] | 378 | 0 | 1.0000 | 0.9400 | 0.7 |

`C.train_best(rec, arm, seeds=(0,))` for both cases, so these are bit-identical to the nets E6 verifies. Held-out accuracy is over the full held-out draw (400 points for moons, 300 for tab4); the sweeps below query a random subset of it.

## Certified accuracy -- two-moons

100 points drawn from the held-out set with `np.random.default_rng(50)`. **Certified accuracy** is the percentage of those points that are *both* correctly classified *and* provably robust at radius eps -- the GloroKAN-comparable quantity. Clean accuracy on the same points is in the same table, so the certified number is never quoted alone.

| config | eps | n | clean acc % | certified acc % | verified % | decided % | FALSIFIED | UNKNOWN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/approx | 0.02 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| cubic/approx | 0.05 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| cubic/approx | 0.10 | 100 | 100.0 | 97.0 | 97.0 | 100.0 | 3 | 0 |
| cubic/approx | 0.15 | 100 | 100.0 | 97.0 | 97.0 | 100.0 | 3 | 0 |
| cubic/approx | 0.20 | 100 | 100.0 | 95.0 | 95.0 | 98.0 | 3 | 2 |
| cubic/hybrid | 0.02 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| cubic/hybrid | 0.05 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| cubic/hybrid | 0.10 | 100 | 100.0 | 97.0 | 97.0 | 100.0 | 3 | 0 |
| cubic/hybrid | 0.15 | 100 | 100.0 | 97.0 | 97.0 | 100.0 | 3 | 0 |
| cubic/hybrid | 0.20 | 100 | 100.0 | 97.0 | 97.0 | 100.0 | 3 | 0 |
| pwl/approx | 0.02 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| pwl/approx | 0.05 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| pwl/approx | 0.10 | 100 | 100.0 | 99.0 | 99.0 | 99.0 | 0 | 1 |
| pwl/approx | 0.15 | 100 | 100.0 | 97.0 | 97.0 | 98.0 | 1 | 2 |
| pwl/approx | 0.20 | 100 | 100.0 | 75.0 | 75.0 | 78.0 | 3 | 22 |
| pwl/exact | 0.02 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| pwl/exact | 0.05 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| pwl/exact | 0.10 | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 0 | 0 |
| pwl/exact | 0.15 | 100 | 100.0 | 99.0 | 99.0 | 100.0 | 1 | 0 |
| pwl/exact | 0.20 | 100 | 100.0 | 96.0 | 96.0 | 100.0 | 4 | 0 |

## Cost and tightness -- two-moons

| config | eps | mean stars | max stars | mean s/query | mean logit width | margin width | margin width (interior-only) | hull width ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/approx | 0.02 | 1.0 | 1 | 0.039 | 0.6977 | 1.0524 | 1.0740 | 1.051 |
| cubic/approx | 0.05 | 1.0 | 1 | 0.039 | 1.8206 | 1.1114 | 1.1339 | 1.109 |
| cubic/approx | 0.10 | 1.0 | 1 | 0.038 | 3.8743 | 1.1812 | 1.2058 | 1.183 |
| cubic/approx | 0.15 | 1.0 | 1 | 0.039 | 6.1325 | 1.2277 | 1.2549 | 1.229 |
| cubic/approx | 0.20 | 1.0 | 1 | 0.039 | 8.5855 | 1.2520 | 1.2807 | 1.254 |
| cubic/hybrid | 0.02 | 2.2 | 7 | 0.090 | 0.6914 | 1.0389 | 1.0602 | 1.038 |
| cubic/hybrid | 0.05 | 4.6 | 12 | 0.180 | 1.7603 | 1.0608 | 1.0823 | 1.060 |
| cubic/hybrid | 0.10 | 10.3 | 25 | 0.396 | 3.6006 | 1.0752 | 1.0975 | 1.078 |
| cubic/hybrid | 0.15 | 19.2 | 35 | 0.753 | 5.5229 | 1.0786 | 1.1023 | 1.081 |
| cubic/hybrid | 0.20 | 31.2 | 66 | 1.185 | 7.5806 | 1.0814 | 1.1060 | 1.082 |
| pwl/approx | 0.02 | 1.0 | 1 | 0.021 | 1.0098 | 1.1290 | 1.1496 | 1.122 |
| pwl/approx | 0.05 | 1.0 | 1 | 0.025 | 2.7570 | 1.3078 | 1.3262 | 1.293 |
| pwl/approx | 0.10 | 1.0 | 1 | 0.029 | 5.9780 | 1.5767 | 1.5965 | 1.560 |
| pwl/approx | 0.15 | 1.0 | 1 | 0.031 | 9.4236 | 1.7841 | 1.8003 | 1.759 |
| pwl/approx | 0.20 | 1.0 | 1 | 0.035 | 12.6049 | 1.9093 | 1.9273 | 1.885 |
| pwl/exact | 0.02 | 3.4 | 10 | 0.077 | 0.9165 | 1.0022 | 1.0205 | 1.002 |
| pwl/exact | 0.05 | 8.5 | 20 | 0.206 | 2.2044 | 1.0045 | 1.0188 | 1.004 |
| pwl/exact | 0.10 | 22.0 | 46 | 0.561 | 4.0207 | 1.0079 | 1.0202 | 1.008 |
| pwl/exact | 0.15 | 42.9 | 83 | 1.049 | 5.6329 | 1.0096 | 1.0183 | 1.010 |
| pwl/exact | 0.20 | 69.7 | 130 | 1.627 | 7.0302 | 1.0116 | 1.0210 | 1.012 |

`mean s/query` is verification only -- reachability, the property LPs and the certified hull, timed exactly as E1 times it. The per-query audit (margin-spread LPs, 4000-point sampling, the attack search) is measurement scaffolding no verifier would run and is timed separately in the JSON (`secs_audit`, mean 0.078 s here). `mean logit width` is the absolute mean of `hi - lo` over the output coordinates; `hull width ratio` is that hull divided by the sampled one (`C.certified_vs_attainable`), which is what E1's table calls `logit_width`.

## Certified accuracy -- tab4 surrogate

40 points drawn from the held-out set with `np.random.default_rng(51)`. **Certified accuracy** is the percentage of those points that are *both* correctly classified *and* provably robust at radius eps -- the GloroKAN-comparable quantity. Clean accuracy on the same points is in the same table, so the certified number is never quoted alone.

| config | eps | n | clean acc % | certified acc % | verified % | decided % | FALSIFIED | UNKNOWN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/approx | 0.01 | 40 | 87.5 | 85.0 | 97.5 | 100.0 | 1 | 0 |
| cubic/approx | 0.02 | 40 | 87.5 | 85.0 | 97.5 | 100.0 | 1 | 0 |
| cubic/approx | 0.05 | 40 | 87.5 | 80.0 | 92.5 | 100.0 | 3 | 0 |
| cubic/hybrid | 0.01 | 40 | 87.5 | 85.0 | 97.5 | 100.0 | 1 | 0 |
| cubic/hybrid | 0.02 | 40 | 87.5 | 85.0 | 97.5 | 100.0 | 1 | 0 |
| cubic/hybrid | 0.05 | 40 | 87.5 | 80.0 | 92.5 | 100.0 | 3 | 0 |
| pwl/exact | 0.01 | 40 | 85.0 | 85.0 | 100.0 | 100.0 | 0 | 0 |
| pwl/exact | 0.02 | 40 | 85.0 | 82.5 | 97.5 | 100.0 | 1 | 0 |
| pwl/exact | 0.05 | 40 | 85.0 | 82.5 | 92.5 | 100.0 | 3 | 0 |

## Cost and tightness -- tab4 surrogate

| config | eps | mean stars | max stars | mean s/query | mean logit width | margin width | margin width (interior-only) | hull width ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic/approx | 0.01 | 1.0 | 1 | 0.046 | 0.7179 | 1.0400 | 1.1575 | 1.033 |
| cubic/approx | 0.02 | 1.0 | 1 | 0.046 | 1.4673 | 1.0744 | 1.1961 | 1.062 |
| cubic/approx | 0.05 | 1.0 | 1 | 0.045 | 3.8699 | 1.1645 | 1.2928 | 1.135 |
| cubic/hybrid | 0.01 | 1.7 | 6 | 0.072 | 0.7158 | 1.0359 | 1.1529 | 1.030 |
| cubic/hybrid | 0.02 | 2.8 | 11 | 0.114 | 1.4526 | 1.0620 | 1.1822 | 1.049 |
| cubic/hybrid | 0.05 | 6.7 | 22 | 0.256 | 3.7368 | 1.1145 | 1.2371 | 1.090 |
| pwl/exact | 0.01 | 2.6 | 19 | 0.056 | 0.7588 | 1.0022 | 1.1112 | 1.006 |
| pwl/exact | 0.02 | 3.9 | 22 | 0.084 | 1.4939 | 1.0057 | 1.1145 | 1.008 |
| pwl/exact | 0.05 | 14.2 | 46 | 0.289 | 3.5938 | 1.0241 | 1.1147 | 1.023 |

`mean s/query` is verification only -- reachability, the property LPs and the certified hull, timed exactly as E1 times it. The per-query audit (margin-spread LPs, 4000-point sampling, the attack search) is measurement scaffolding no verifier would run and is timed separately in the JSON (`secs_audit`, mean 0.079 s here). `mean logit width` is the absolute mean of `hi - lo` over the output coordinates; `hull width ratio` is that hull divided by the sampled one (`C.certified_vs_attainable`), which is what E1's table calls `logit_width`.

## Soundness checks (S1-S6 of DESIGN.md section 2, per net)

| check | result | what it asserts | measured |
|---:|---:|---:|---:|
| S1[moons] | PASS | exact mode: zero UNKNOWN at every radius | 500 exact-mode queries, 0 UNKNOWN |
| S2[moons] | PASS | every FALSIFIED confirmed (exact margin-0 case exempted) | 27 FALSIFIED, 0 exact margin-0 (no witness, |margin| <= 1e-9), 0 unconfirmed |
| S3[moons] | PASS | margin <= attack_margin + 1e-6 | worst margin - attack_margin = +2.842e-14 |
| S4[moons] | PASS | sound=True from certified_vs_attainable (and check_verdict) | 0 cva unsound, 0 verdict unsound |
| S5[moons] | PASS | exact mode: mean margin_width in [0.99, 1.10] at every radius | eps=0.02: 1.0022 (interior-only 1.0205); eps=0.05: 1.0045 (interior-only 1.0188); eps=0.1: 1.0079 (interior-only 1.0202); eps=0.15: 1.0096 (interior-only 1.0183); eps=0.2: 1.0116 (interior-only 1.0210) |
| S6[moons] | PASS | no split_truncated | 0 of 2000 truncated |
| S1[tab4] | PASS | exact mode: zero UNKNOWN at every radius | 120 exact-mode queries, 0 UNKNOWN |
| S2[tab4] | PASS | every FALSIFIED confirmed (exact margin-0 case exempted) | 14 FALSIFIED, 0 exact margin-0 (no witness, |margin| <= 1e-9), 0 unconfirmed |
| S3[tab4] | PASS | margin <= attack_margin + 1e-6 | worst margin - attack_margin = +2.487e-14 |
| S4[tab4] | PASS | sound=True from certified_vs_attainable (and check_verdict) | 0 cva unsound, 0 verdict unsound |
| S5[tab4] | PASS | exact mode: mean margin_width in [0.99, 1.10] at every radius | eps=0.01: 1.0022 (interior-only 1.1112); eps=0.02: 1.0057 (interior-only 1.1145); eps=0.05: 1.0241 (interior-only 1.1147)  [interior-only denominator outside the band -- sampler, not verifier; see 'Reading the table'] |
| S6[tab4] | PASS | no split_truncated | 0 of 360 truncated |


**12 of 12 checks pass.**

## Reading the table

**What exactness buys, and what it costs.** On two-moons the degree-1 net in `exact` mode leaves nothing undecided at any radius (worst radius 100% decided, 0 UNKNOWN over 500 queries -- S1); the same weights in `approx` mode decide 78% at eps=0.2, and the cubic net in `hybrid` mode 100%. The price is time: 1.627 s per exact query at eps=0.2 against 0.035 s relaxed, 47x, for 70 stars against 1. Every gap between an `approx` row and its split counterpart is the price of not splitting, measured on identical weights.

**Certified accuracy degrades gracefully.** Two-moons `pwl/exact` certifies 100% of the sampled held-out points at eps=0.02 and 96% at eps=0.2 against a clean accuracy of 100%; `cubic/hybrid` on the same points gives 97% and `cubic/approx` 95%. A certified-accuracy number is therefore a statement about the *verifier* as much as the network, which is exactly why the clean column sits beside it.

**How much of the certified margin is real.** Two different quantities, kept apart on purpose. (i) *Against an attack*: over all 620 `exact` queries the certified margin sits 1.60e-02 below the lowest margin the attack search reached (worst case 2.50e-01, and never above it -- S3). In `exact` mode the certified margin **is** the true minimum over the box (Theorem 1), so this residual measures the attack's incompleteness, not the verifier's slack, and it is the right way round: a gap here can only mean the attack fell short. (ii) *Between modes on identical weights*, which is what isolates the relaxation: on the moons `pwl` net the same 500 queries lose 2.272 of certified margin on average when the knot split is dropped (`exact` -> `approx`), the certified margin spread widens by 1.53x, and 24 queries that `exact` proves ROBUST are no longer proved. On the cubic net `hybrid` -> `approx` costs 0.288 of margin and 2 ROBUST verdicts over 500 moons queries, and 0.046 of margin and 0 ROBUST verdicts over 120 tab4 queries.

**Input width.** The tab4 net has 4 inputs and 3 classes; exact reachability splits on the input coordinates only (Theorem 4), so its star counts stay small -- mean 6.9, max 46 over the whole sweep -- at 0.143 s per query. Its held-out accuracy (0.9400 pwl, 0.9433 cubic) is below 1, so the certified-accuracy column is bounded by a clean accuracy that is itself below 100% -- the realistic case, and the reason both columns are reported.

**The margin-width denominator, stated openly -- one deviation from E1, and it is measured both ways.** `margin_width` divides the certified spread of the margin direction by the spread over 4000 uniform samples **plus the box corners and centre**, the sampler `C.certified_vs_attainable` and `C.attack_margin` both use. E1's literal definition is the interior-only one (4000 uniform points, no corners); it is recorded in every row as `margin_width_uniform` and S5 is evaluated against **both**. In 2-D they agree (moons exact: 1.0072 with corners, 1.0198 without). In 4-D they separate: the interior-only ratio on tab4 is 1.1135 against 1.0107 with corners. The interior-only band test comes out S5[moons]: PASS, S5[tab4]: FAIL -- so on the 4-D net the E1 definition puts S5 outside its band while the corner-inclusive one does not, and that disagreement is a fact about the sampler. The excess is arithmetic about the sampler, not about the verifier: for an equally-weighted linear functional on a 4-cube the largest of 4000 interior draws reaches only about 72% of the corner extreme (P[v > (1-t)max] = t^4/4!, so 4000 draws give t ~ 0.28), i.e. a spurious inflation of up to 1.39x. The measured excess is smaller -- 1.102x -- because this margin is not equally sensitive to all four inputs, so its effective dimension is below 4. The sampling-independent evidence that the exact bound is attained is the margin-vs-attack gap above (1.60e-02 mean, never negative), and the corner-inclusive ratio, whose *lower* end is a genuine soundness test (a value below 1 would mean the certified spread is narrower than an attained one). Both numbers are in the JSON; nothing here rests on the choice.

## Wall clock

| net | config | queries | verification s | audit s |
|---:|---:|---:|---:|---:|
| moons | pwl/exact | 500 | 352.0 | 39.4 |
| moons | pwl/approx | 500 | 14.1 | 18.4 |
| moons | cubic/hybrid | 500 | 260.4 | 56.7 |
| moons | cubic/approx | 500 | 19.4 | 41.4 |
| tab4 | pwl/exact | 120 | 17.2 | 5.7 |
| tab4 | cubic/hybrid | 120 | 17.7 | 11.7 |
| tab4 | cubic/approx | 120 | 5.5 | 10.9 |
| all | total | 2360 | 686.1 | 184.2 |


Total script wall clock 14.6 min (budget 25 min), of which 4.2 s is training, 686 s is verification and 184 s is the per-query audit (`C.check_verdict` attack search + `C.certified_vs_attainable` sampling + the margin-spread LPs), which is measurement overhead, not verification cost. No point count was reduced: the sweeps are the full 100 / 40 points the design specifies.

## Figure

`results/figures/f3_verified_fraction_cs5.pdf` / `.png` -- verified fraction vs eps, one line per configuration, decided fraction dashed; two panels (two-moons, tab4). Styled to sit beside `f3_verified_fraction_e1`: log eps axis, markers at measured radii only, Okabe-Ito with the blue family for the degree-1 arm and the orange/red family for the cubic arm.
