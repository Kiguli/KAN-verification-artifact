# E19 -- native alpha-CROWN and BaB (beta-CROWN-style) for KANs

Written 2026-09-25 17:50:19.  Rows: 4670 alpha-crown, 4670 bab-beta-crown.

## Members

* `alpha-crown` -- experiments/alpha_crown_member.py: native alpha-CROWN for KANs (separate lower/upper slopes per edge, sign-dependent backward substitution, Adam on the sampled bound, 100 steps, lr 0.1, decay 0.98; every reported offset recomputed by kanverify.relax.certified_range at the final slopes; best of chord-init and optimised certified bound per objective; final layer via combined (elided) edges; intermediate = per-edge IBP box, exact at depth <= 2)
* `bab-beta-crown` -- experiments/beta_crown_member.py: best-first BaB on input and hidden node ranges (knot split points, midpoint fallback), each subdomain bounded by alpha-crown (20 steps, 100 at the root) with beta multipliers >= 0 on hidden split constraints; intermediate bounds not re-optimised under splits; 60 s per query

## Soundness gates

* **a_bound_le_attack_or_samples**: PASS -- n_checked=8494, n_fail=0
* **b_no_proof_against_e15_counterexample**: PASS -- n_proved_checked=7411, n_pwl_checked=3407, n_fail=0
* **c_alpha_ge_crown**: PASS -- n_checked=4670, n_fail=0, n_queries_optimised_below_chord_before_keep_best=15
* **c2_bab_proves_every_alpha_proof**: PASS -- n_fail=0
* **d_falsified_have_reexecuted_cex**: PASS -- n_falsified=1691, n_reexecuted_at_render=846, n_fail=0
* **e_exact_agreement_pwl**: PASS -- n_agree=3948, n_disagree=0, n_bab_undecided=0, disagreements=[]
* **f_heavy_attack_on_new_proofs**: PASS -- n_robust=242, n_box=7, n_violation=0, violations=[], min_heavy_margin=0.030387020955277844
* **g_smallest_certified_margin**: PASS -- alpha_crown={'min_positive_bound': 0.005421441888864287, 'n_below_1e_6': 0, 'n_below_1e_9': 0}, bab_beta_crown={'min_positive_bound': 0.00024394252548609607, 'n_below_1e_6': 0, 'n_below_1e_9': 0}

## Table 2 comparison (proved counts; CS2 = mean certified/sampled width ratio)

| row | arm | N | ceiling (N - pooled F) | star exact/hybrid | star approx | CROWN-best (E15) | alpha-CROWN | BaB+beta | BaB unknown (timeouts) | alpha med s | BaB med s | BaB max s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| annulus | pwl | 660 | 440 | 440 | 349 | 323 | 378 | 440 | 0 (0) | 0.08 | 0.057 | 9.4 |
| annulus | cubic | 660 | 451 | 450 | 435 | 423 | 444 | 451 | 0 (0) | 0.094 | 0.082 | 1.2 |
| moons | pwl | 500 | 495 | 495 | 471 | 439 | 489 | 495 | 0 (0) | 0.077 | 0.081 | 1.3 |
| moons | cubic | 500 | 491 | 491 | 489 | 487 | 490 | 491 | 0 (0) | 0.097 | 0.089 | 0.2 |
| gauss4 | pwl | 120 | 116 | 116 | 115 | 115 | 116 | 116 | 0 (0) | 0.084 | 0.075 | 0.1 |
| gauss4 | cubic | 120 | 115 | 115 | 115 | 115 | 115 | 115 | 0 (0) | 0.122 | 0.107 | 0.1 |
| UCI (wdbc, magic, drybean) | pwl | 480 | 422 | 422 | 398 | 393 | 410 | 422 | 0 (0) | 0.107 | 0.096 | 1.1 |
| UCI (wdbc, magic, drybean) | cubic | 480 | 462 | 456 | 454 | 455 | 458 | 462 | 0 (0) | 0.274 | 0.205 | 4.1 |
| MNIST [784,10] | pwl | 200 | 57 | -- | 57 | 57 | 57 | 57 | 0 (0) | 1.664 | 0.0 | 2.4 |
| MNIST [784,10] | cubic | 200 | 130 | -- | 129 | 129 | 130 | 130 | 0 (0) | 6.46 | 6.946 | 10.0 |
| Fashion [784,10] | cubic | 200 | 98 | -- | 98 | 98 | 98 | 98 | 0 (0) | 6.29 | 0.001 | 7.9 |
| MNIST [784,16,10] | cubic | 50 | 47 | -- | 47 | 47 | 47 | 47 | 0 (0) | 136.437 | 124.676 | 126.7 |
| CS1 barrier + controller | pwl | 129 | 129 | 129 | 128 | 127 | 128 | 129 | 0 (0) | 0.099 | 0.177 | 0.3 |
| CS1 barrier + controller | cubic | 129 | 129 | 129 | 129 | 129 | 129 | 129 | 0 (0) | 0.108 | 0.209 | 0.3 |
| CS3 KAN-ODE | pwl | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 0 (0) | 0.096 | 0.156 | 0.3 |
| CS3 KAN-ODE | cubic | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 0 (0) | 0.127 | 0.258 | 0.3 |
| CS4 Feynman | pwl | 64 | 64 | 64 | 64 | 63 | 64 | 64 | 0 (0) | 0.102 | 0.234 | 0.3 |
| CS4 Feynman | cubic | 64 | 64 | 64 | 61 | 60 | 64 | 64 | 0 (0) | 0.101 | 0.225 | 0.3 |
| CS2 pykan enclosure | pwl | 36 | -- | 1.001 | 1.206 | 1.473 | 1.107 | 1.002 | -- (9) | 0.109 | 1.229 | 60.0 |
| CS2 pykan enclosure | cubic | 36 | -- | 1.069 | 1.125 | 1.313 | 1.077 | 1.001 | -- (0) | 0.108 | 0.923 | 4.0 |

## Per-instance aggregates

| instance | member | n | proved | falsified | unknown | median s | max s | timeouts | width ratio |
|---|---|---|---|---|---|---|---|---|---|
| cs1-barrier-cubic | alpha-crown | 65 | 65 | 0 | 0 | 0.107 | 0.12 | -- | 1.0245 |
| cs1-barrier-cubic | bab-beta-crown | 65 | 65 | 0 | 0 | 0.201 | 0.23 | 0 | 1.0245 |
| cs1-barrier-pwl | alpha-crown | 65 | 64 | 0 | 1 | 0.093 | 0.11 | -- | 1.1216 |
| cs1-barrier-pwl | bab-beta-crown | 65 | 65 | 0 | 0 | 0.155 | 0.21 | 0 | 1.0963 |
| cs1-ctrl-cubic | alpha-crown | 64 | 64 | 0 | 0 | 0.108 | 0.13 | -- | 1.0118 |
| cs1-ctrl-cubic | bab-beta-crown | 64 | 64 | 0 | 0 | 0.217 | 0.27 | 0 | 1.0118 |
| cs1-ctrl-pwl | alpha-crown | 64 | 64 | 0 | 0 | 0.106 | 0.12 | -- | 1.1856 |
| cs1-ctrl-pwl | bab-beta-crown | 64 | 64 | 0 | 0 | 0.199 | 0.27 | 0 | 1.1856 |
| cs2-toy-cubic | alpha-crown | 36 | 0 | 0 | 0 | 0.108 | 0.13 | -- | 1.0774 |
| cs2-toy-cubic | bab-beta-crown | 36 | 0 | 0 | 0 | 0.923 | 4.00 | 0 | 1.0013 |
| cs2-toy-pwl | alpha-crown | 36 | 0 | 0 | 0 | 0.109 | 0.12 | -- | 1.1074 |
| cs2-toy-pwl | bab-beta-crown | 36 | 0 | 0 | 0 | 1.229 | 60.03 | 9 | 1.0016 |
| cs3-lv-cubic | alpha-crown | 21 | 21 | 0 | 0 | 0.127 | 0.17 | -- | 1.0020 |
| cs3-lv-cubic | bab-beta-crown | 21 | 21 | 0 | 0 | 0.258 | 0.32 | 0 | 1.0020 |
| cs3-lv-pwl | alpha-crown | 21 | 21 | 0 | 0 | 0.096 | 0.12 | -- | 1.0043 |
| cs3-lv-pwl | bab-beta-crown | 21 | 21 | 0 | 0 | 0.156 | 0.26 | 0 | 1.0043 |
| cs4-feynman-cubic | alpha-crown | 64 | 64 | 0 | 0 | 0.101 | 0.12 | -- | 1.0302 |
| cs4-feynman-cubic | bab-beta-crown | 64 | 64 | 0 | 0 | 0.225 | 0.27 | 0 | 1.0302 |
| cs4-feynman-pwl | alpha-crown | 64 | 64 | 0 | 0 | 0.102 | 0.12 | -- | 1.0184 |
| cs4-feynman-pwl | bab-beta-crown | 64 | 64 | 0 | 0 | 0.234 | 0.29 | 0 | 1.0184 |
| cs5-moons-cubic | alpha-crown | 500 | 490 | 9 | 1 | 0.097 | 0.15 | -- | nan |
| cs5-moons-cubic | bab-beta-crown | 500 | 491 | 9 | 0 | 0.089 | 0.20 | 0 | nan |
| cs5-moons-pwl | alpha-crown | 500 | 489 | 5 | 6 | 0.077 | 0.11 | -- | nan |
| cs5-moons-pwl | bab-beta-crown | 500 | 495 | 5 | 0 | 0.081 | 1.30 | 0 | nan |
| cs5b-tab4-cubic | alpha-crown | 120 | 115 | 5 | 0 | 0.122 | 0.14 | -- | nan |
| cs5b-tab4-cubic | bab-beta-crown | 120 | 115 | 5 | 0 | 0.107 | 0.13 | 0 | nan |
| cs5b-tab4-pwl | alpha-crown | 120 | 116 | 4 | 0 | 0.084 | 0.10 | -- | nan |
| cs5b-tab4-pwl | bab-beta-crown | 120 | 116 | 4 | 0 | 0.075 | 0.10 | 0 | nan |
| drybean-cubic | alpha-crown | 160 | 157 | 3 | 0 | 0.468 | 0.55 | -- | nan |
| drybean-cubic | bab-beta-crown | 160 | 157 | 3 | 0 | 0.349 | 0.42 | 0 | nan |
| drybean-pwl | alpha-crown | 160 | 144 | 12 | 4 | 0.185 | 0.27 | -- | nan |
| drybean-pwl | bab-beta-crown | 160 | 147 | 13 | 0 | 0.176 | 0.76 | 0 | nan |
| e1-annulus-cubic | alpha-crown | 660 | 444 | 209 | 7 | 0.094 | 0.11 | -- | nan |
| e1-annulus-cubic | bab-beta-crown | 660 | 451 | 209 | 0 | 0.082 | 1.21 | 0 | nan |
| e1-annulus-pwl | alpha-crown | 660 | 378 | 220 | 62 | 0.080 | 0.11 | -- | nan |
| e1-annulus-pwl | bab-beta-crown | 660 | 440 | 220 | 0 | 0.057 | 9.37 | 0 | nan |
| fashion-fckan-cubic | alpha-crown | 200 | 98 | 102 | 0 | 6.290 | 6.95 | -- | nan |
| fashion-fckan-cubic | bab-beta-crown | 200 | 98 | 102 | 0 | 0.001 | 7.88 | 0 | nan |
| magic-cubic | alpha-crown | 160 | 143 | 13 | 4 | 0.214 | 0.25 | -- | nan |
| magic-cubic | bab-beta-crown | 160 | 147 | 13 | 0 | 0.166 | 4.08 | 0 | nan |
| magic-pwl | alpha-crown | 160 | 112 | 39 | 9 | 0.093 | 0.13 | -- | nan |
| magic-pwl | bab-beta-crown | 160 | 121 | 39 | 0 | 0.081 | 1.08 | 0 | nan |
| mnist-d1-cubic | alpha-crown | 200 | 130 | 70 | 0 | 6.460 | 7.48 | -- | nan |
| mnist-d1-cubic | bab-beta-crown | 200 | 130 | 70 | 0 | 6.946 | 10.02 | 0 | nan |
| mnist-d1-pwl | alpha-crown | 200 | 57 | 143 | 0 | 1.664 | 2.03 | -- | nan |
| mnist-d1-pwl | bab-beta-crown | 200 | 57 | 143 | 0 | 0.000 | 2.37 | 0 | nan |
| mnist-depth2-cubic | alpha-crown | 50 | 47 | 3 | 0 | 136.437 | 140.39 | -- | nan |
| mnist-depth2-cubic | bab-beta-crown | 50 | 47 | 3 | 0 | 124.676 | 126.69 | 0 | nan |
| wdbc-cubic | alpha-crown | 160 | 158 | 2 | 0 | 0.274 | 0.33 | -- | nan |
| wdbc-cubic | bab-beta-crown | 160 | 158 | 2 | 0 | 0.205 | 0.23 | 0 | nan |
| wdbc-pwl | alpha-crown | 160 | 154 | 6 | 0 | 0.107 | 0.13 | -- | nan |
| wdbc-pwl | bab-beta-crown | 160 | 154 | 6 | 0 | 0.096 | 0.12 | 0 | nan |

## Runs

* alpha: 567 tasks, 18 workers, wall 614 s, core 9981 s, finished 2026-09-25 17:39:17, quick=False
* bab: 1132 tasks, 16 workers, wall 141 s, core 1366 s, finished 2026-09-25 17:40:56, quick=False
* bab: 325 tasks, 16 workers, wall 511 s, core 7007 s, finished 2026-09-25 17:49:59, quick=False
