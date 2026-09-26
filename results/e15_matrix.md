# E15 -- the member x benchmark matrix

Written 2026-09-24 15:32.  Command: `python experiments/e15_matrix.py; then python experiments/e15_matrix.py --rerun-box-stars`.  Wall 27.9 min (7.51 core-hours).  Every network and query was loaded from benchmark release v2 (`benchmarks/nets`, `benchmarks/props`).  Times are measured under parallel load (appendix only); the main text quotes the owners' single-process rows.

## Gates (verbatim)

- **G1 bound <= attainable + 1e-9; enclosures contain samples**: FAIL -- {"n_bounds": 35625, "n_bound_violations": 0, "worst_excess": 7.549516567451064e-13, "n_enclosures": 20100, "n_enclosure_violations": 1, "n_box_enclosure_violations_at_1e7": 1}
    - cs3-lv-pwl R2-3 exact-milp
- **G2 pwl star exact: 0 Unknown, 0 split_truncated**: PASS -- {"n": 2010, "n_unknown": 0, "n_split_truncated": 0}
- **G3 exact MILP = star exact (verdict; |margin diff| <= 1e-4)**: PASS -- {"n": 2010, "n_verdict_mismatch": 0, "max_abs_margin_diff": 7.773196005800287e-05, "worst": "e1-annulus-pwl p68@0.15", "n_queries_over_1e4": 0, "max_rel_margin_diff": 6.094640364825629e-05, "rel_definition": "|milp res.fun - star| / max(1, |star|) (E6's)", "max_abs_dual_bound_diff": 0.0013367869250657805, "boxes_max_abs_enclosure_diff": 0.0003431685184063227, "boxes_worst": "cs2-toy-pwl Q1-23", "scope": "the registered G3 quantity is the robustness margin on every degree-1 query; the box-enclosure differences (MILP dual bounds vs the exact star hull) are reported, not gated", "note": "HiGHS stops at its default relative MIP gap 1e-4, so res.fun and the dual bound sit within ~1e-4 x |margin| of the optimum"}
- **G4 no relaxed bound exceeds exact + 1e-9 (pwl)**: PASS -- {"n_violations": 0, "worst_excess": 2.842170943040401e-14}
- **G5 every Falsified re-executes, witness_source recorded**: PASS -- {"n_falsified": 7501, "n_bad": 0, "witness_sources": {"pwa-argmin": 234, "attack": 2592, "crown-argmin": 3015, "star": 1268, "milp-argmin": 287, "star-lp": 104, "star-pgd": 1}}
- **G7 capped PWA solves report a finite dual bound**: FAIL -- {"n_rows": 2010, "n_capped_solves": 1063, "n_rows_capped": 405, "n_no_dual": 5, "by_instance": {"cs1-barrier-cubic": 0, "cs1-ctrl-cubic": 0, "cs2-toy-cubic": 0, "cs3-lv-cubic": 0, "cs4-feynman-cubic": 0, "cs5-moons-cubic": 0, "cs5b-tab4-cubic": 0, "drybean-cubic": 814, "e1-annulus-cubic": 0, "magic-cubic": 158, "wdbc-cubic": 91}}
- **G8 R+F+U=N; pooled F >= own F; pwl pooled F = exact F; no query both proved and falsified**: PASS -- {"n_cells": 209}
- **G6 reproduction of the owners' rows (all cells)**: FAIL -- {"n_cells": 76, "n_records": 17911, "n_missing": 0, "n_verdict": 0, "max_abs": 0.00029774367169288496, "n_failing": 1}
    - e10_competitors / cs2-toy-cubic / pwa-milp-K4: n=36 missing=0 verdict=0 max|diff|=0.00029774367169288496
- **G9 fig_a exact polygons = e1 f1_poly**: PASS -- {"n_ref": 25, "n_mine": 25, "max_abs_diff": 0.0}
- G6 diagnosis, e10_competitors / cs2-toy-cubic / pwa-milp-K4: 27/36 of E10's boxes differ from the released ones; re-solved on E10's own boxes the max |diff| to E10's rows is 0.00e+00. the released boxes are E5's; E10 built the same boxes with different float arithmetic (1-ulp differences), and the MILP, stopping at HiGHS's default 1e-4 relative gap, returns a different sound dual bound on the shifted box; re-solved on E10's own boxes it reproduces E10's rows to max_abs_diff_resolved_on_e10_boxes

### G6 per (source, instance, member) cell

| source | instance | member | n | missing | verdict diff | max abs diff | pass |
|---:|---:|---:|---:|---:|---:|---:|---:|
| e10_competitors | cs1-barrier-cubic | ibp | 65 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs1-barrier-cubic | pwa-milp-K4 | 65 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs1-barrier-cubic | star-approx | 65 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs1-barrier-cubic | star-hybrid | 65 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs1-ctrl-cubic | ibp | 64 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs1-ctrl-cubic | pwa-milp-K4 | 64 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs1-ctrl-cubic | star-approx | 64 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs1-ctrl-cubic | star-hybrid | 64 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | cs2-toy-cubic | ibp | 36 | 0 | 0 | 1.78e-15 | True |
| e10_competitors | cs2-toy-cubic | pwa-milp-K4 | 36 | 0 | 0 | 2.98e-04 | False |
| e10_competitors | cs2-toy-cubic | star-approx | 36 | 0 | 0 | 6.22e-15 | True |
| e10_competitors | cs2-toy-cubic | star-hybrid | 36 | 0 | 0 | 4.88e-15 | True |
| e10_competitors | e1-annulus-cubic | ibp | 120 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | e1-annulus-cubic | ibp-elide | 120 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | e1-annulus-cubic | pwa-milp-K4 | 120 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | e1-annulus-cubic | star-approx | 120 | 0 | 0 | 0.00e+00 | True |
| e10_competitors | e1-annulus-cubic | star-hybrid | 120 | 0 | 0 | 0.00e+00 | True |
| e12c_tabular | drybean-cubic | star-hybrid | 159 | 0 | 0 | 0.00e+00 | True |
| e12c_tabular | drybean-pwl | star-exact | 160 | 0 | 0 | 0.00e+00 | True |
| e12c_tabular | magic-cubic | star-hybrid | 77 | 0 | 0 | 0.00e+00 | True |
| e12c_tabular | magic-pwl | star-exact | 160 | 0 | 0 | 0.00e+00 | True |
| e12c_tabular | wdbc-cubic | star-hybrid | 160 | 0 | 0 | 0.00e+00 | True |
| e12c_tabular | wdbc-pwl | star-exact | 160 | 0 | 0 | 0.00e+00 | True |
| e13_crown | cs1-barrier-cubic | crown | 65 | 0 | 0 | 0.00e+00 | True |
| e13_crown | cs1-barrier-cubic | ibp | 65 | 0 | 0 | 0.00e+00 | True |
| e13_crown | cs1-ctrl-cubic | crown | 64 | 0 | 0 | 0.00e+00 | True |
| e13_crown | cs1-ctrl-cubic | ibp | 64 | 0 | 0 | 0.00e+00 | True |
| e13_crown | cs2-toy-cubic | crown | 36 | 0 | 0 | 3.55e-15 | True |
| e13_crown | cs2-toy-cubic | ibp | 36 | 0 | 0 | 1.78e-15 | True |
| e13_crown | e1-annulus-cubic | crown | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-cubic | crown-best | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-cubic | crown-elide | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-cubic | crown-ibp | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-cubic | ibp | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-cubic | ibp-elide | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-pwl | crown | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-pwl | crown-best | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-pwl | crown-elide | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-pwl | crown-ibp | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-pwl | ibp | 660 | 0 | 0 | 0.00e+00 | True |
| e13_crown | e1-annulus-pwl | ibp-elide | 660 | 0 | 0 | 0.00e+00 | True |
| e1_exactness | e1-annulus-cubic | star-approx | 660 | 0 | 0 | 0.00e+00 | True |
| e1_exactness | e1-annulus-cubic | star-hybrid | 660 | 0 | 0 | 0.00e+00 | True |
| e1_exactness | e1-annulus-pwl | star-approx | 660 | 0 | 0 | 0.00e+00 | True |
| e1_exactness | e1-annulus-pwl | star-exact | 660 | 0 | 0 | 0.00e+00 | True |
| e5_cs1_pendulum | cs1-barrier-cubic | star-approx | 65 | 0 | 0 | 0.00e+00 | True |
| e5_cs1_pendulum | cs1-barrier-cubic | star-hybrid | 65 | 0 | 0 | 0.00e+00 | True |
| e5_cs1_pendulum | cs1-barrier-pwl | star-exact | 65 | 0 | 0 | 0.00e+00 | True |
| e5_cs1_pendulum | cs1-ctrl-cubic | star-approx | 64 | 0 | 0 | 0.00e+00 | True |
| e5_cs1_pendulum | cs1-ctrl-cubic | star-hybrid | 64 | 0 | 0 | 0.00e+00 | True |
| e5_cs1_pendulum | cs1-ctrl-pwl | star-exact | 64 | 0 | 0 | 0.00e+00 | True |
| e5_cs2_toy | cs2-toy-cubic | star-approx | 36 | 0 | 0 | 0.00e+00 | True |
| e5_cs2_toy | cs2-toy-cubic | star-hybrid | 36 | 0 | 0 | 0.00e+00 | True |
| e5_cs2_toy | cs2-toy-pwl | star-exact | 36 | 0 | 0 | 0.00e+00 | True |
| e5_cs3_lv | cs3-lv-cubic | star-approx | 21 | 0 | 0 | 0.00e+00 | True |
| e5_cs3_lv | cs3-lv-cubic | star-hybrid | 21 | 0 | 0 | 0.00e+00 | True |
| e5_cs3_lv | cs3-lv-pwl | star-exact | 21 | 0 | 0 | 0.00e+00 | True |
| e5_cs4_feynman | cs4-feynman-cubic | star-approx | 64 | 0 | 0 | 0.00e+00 | True |
| e5_cs4_feynman | cs4-feynman-cubic | star-hybrid | 64 | 0 | 0 | 0.00e+00 | True |
| e5_cs4_feynman | cs4-feynman-pwl | star-exact | 64 | 0 | 0 | 0.00e+00 | True |
| e5_cs5_tabular | cs5-moons-cubic | star-approx | 500 | 0 | 0 | 0.00e+00 | True |
| e5_cs5_tabular | cs5-moons-cubic | star-hybrid | 500 | 0 | 0 | 0.00e+00 | True |
| e5_cs5_tabular | cs5-moons-pwl | star-approx | 500 | 0 | 0 | 0.00e+00 | True |
| e5_cs5_tabular | cs5-moons-pwl | star-exact | 500 | 0 | 0 | 0.00e+00 | True |
| e5_cs5_tabular | cs5b-tab4-cubic | star-approx | 120 | 0 | 0 | 0.00e+00 | True |
| e5_cs5_tabular | cs5b-tab4-cubic | star-hybrid | 120 | 0 | 0 | 0.00e+00 | True |
| e5_cs5_tabular | cs5b-tab4-pwl | star-exact | 120 | 0 | 0 | 0.00e+00 | True |
| e6_milp | cs5-moons-pwl | exact-milp | 200 | 0 | 0 | 0.00e+00 | True |
| e6_milp | cs5b-tab4-pwl | exact-milp | 120 | 0 | 0 | 0.00e+00 | True |
| e6_milp | e1-annulus-pwl | exact-milp | 240 | 0 | 0 | 0.00e+00 | True |
| e9/e12a/e12b attack_margin | 784-input | attack | 650 | 0 | 0 | 0.00e+00 | True |
| e9/e12a/e12b approx (every 10th query re-run) | 784-input | star-approx | 65 | 0 | 0 | 0.00e+00 | True |
| e10_competitors B4 | mnist-d1-cubic | ibp | 200 | 0 | 0 | 0.00e+00 | True |
| e10_competitors B4 | mnist-d1-cubic | ibp-elide | 200 | 0 | 0 | 1.95e-14 | True |
| e12b_depth2 | mnist-depth2-cubic | ibp | 50 | 0 | 0 | 0.00e+00 | True |
| e12b_depth2 | mnist-depth2-cubic | ibp-elide | 50 | 0 | 0 | 7.11e-15 | True |


## Proved / falsified / unknown per instance and member

Cells: proved/falsified/unknown (own verdicts).  `pooled F`: queries with a re-executed counterexample from any member or the attack.  Enclosure rows (cs2-toy) print the mean width ratio.

| instance | N | pooled F | ibp | ibp-elide | crown | crown-elide | crown-best | star-approx | star-hybrid | star-exact | exact-milp | pwa-milp-K4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus-pwl | 660 | 220 | 250/220/190 | 251/220/189 | 322/220/118 | 323/220/117 | 323/220/117 | 349/220/91 |  | 440/220/0 | 440/220/0 |  |
| e1-annulus-cubic | 660 | 209 | 407/209/44 | 408/209/43 | 423/209/28 | 423/209/28 | 423/209/28 | 435/209/16 | 450/209/1 |  |  | 441/209/10 |
| cs1-barrier-pwl | 65 | 0 | 60/0/5 |  | 63/0/2 |  |  | 64/0/1 |  | 65/0/0 | 65/0/0 |  |
| cs1-barrier-cubic | 65 | 0 | 59/0/6 |  | 65/0/0 |  |  | 65/0/0 | 65/0/0 |  |  | 65/0/0 |
| cs1-ctrl-pwl | 64 | 0 | 63/0/1 |  | 64/0/0 |  |  | 64/0/0 |  | 64/0/0 | 64/0/0 |  |
| cs1-ctrl-cubic | 64 | 0 | 63/0/1 |  | 64/0/0 |  |  | 64/0/0 | 64/0/0 |  |  | 64/0/0 |
| cs2-toy-pwl | 36 | 0 | 1.270 |  | 1.473 |  |  | 1.206 |  | 1.001 | 1.001 |  |
| cs2-toy-cubic | 36 | 0 | 1.553 |  | 1.313 |  |  | 1.125 | 1.069 |  |  | 1.038 |
| cs3-lv-pwl | 21 | 0 | 21/0/0 |  | 21/0/0 |  |  | 21/0/0 |  | 21/0/0 | 21/0/0 |  |
| cs3-lv-cubic | 21 | 0 | 21/0/0 |  | 21/0/0 |  |  | 21/0/0 | 21/0/0 |  |  | 21/0/0 |
| cs4-feynman-pwl | 64 | 0 | 64/0/0 |  | 63/0/1 |  |  | 64/0/0 |  | 64/0/0 | 64/0/0 |  |
| cs4-feynman-cubic | 64 | 0 | 57/0/7 |  | 60/0/4 |  |  | 61/0/3 | 64/0/0 |  |  | 64/0/0 |
| cs5-moons-pwl | 500 | 5 | 422/5/73 | 424/5/71 | 438/5/57 | 439/5/56 | 439/5/56 | 471/4/25 |  | 495/5/0 | 495/5/0 |  |
| cs5-moons-cubic | 500 | 9 | 483/9/8 | 483/9/8 | 487/9/4 | 487/9/4 | 487/9/4 | 489/9/2 | 491/9/0 |  |  | 491/9/0 |
| cs5b-tab4-pwl | 120 | 4 | 111/4/5 | 112/4/4 | 115/4/1 | 115/4/1 | 115/4/1 | 115/4/1 |  | 116/4/0 | 116/4/0 |  |
| cs5b-tab4-cubic | 120 | 5 | 113/5/2 | 114/5/1 | 115/5/0 | 115/5/0 | 115/5/0 | 115/5/0 | 115/5/0 |  |  | 115/5/0 |
| mnist-d1-cubic | 200 | 70 | 99/70/31 | 130/70/0 | 128/70/2 | 129/70/1 | 129/70/1 | 129/70/1 |  |  |  |  |
| mnist-d1-pwl | 200 | 143 | 35/143/22 | 57/143/0 | 57/143/0 | 57/143/0 | 57/143/0 | 57/143/0 |  |  |  |  |
| fashion-fckan-cubic | 200 | 102 | 84/102/14 | 98/102/0 | 98/102/0 | 98/102/0 | 98/102/0 | 98/102/0 |  |  |  |  |
| mnist-depth2-cubic | 50 | 3 | 38/3/9 | 44/3/3 | 47/3/0 | 47/3/0 | 47/3/0 | 47/3/0 |  |  |  |  |
| magic-pwl | 160 | 39 | 83/39/38 | 87/39/34 | 104/39/17 | 105/39/16 | 105/39/16 | 106/39/15 |  | 121/39/0 | 121/39/0 |  |
| magic-cubic | 160 | 13 | 121/13/26 | 122/13/25 | 139/13/8 | 140/13/7 | 140/13/7 | 141/13/6 | 142/13/5 |  |  | 132/13/15 |
| drybean-pwl | 160 | 13 | 103/12/45 | 129/12/19 | 120/12/28 | 134/12/14 | 134/12/14 | 138/13/9 |  | 147/13/0 | 147/13/0 |  |
| drybean-cubic | 160 | 3 | 146/3/11 | 151/3/6 | 155/3/2 | 157/3/0 | 157/3/0 | 155/3/2 | 156/3/1 |  |  | 152/3/5 |
| wdbc-pwl | 160 | 6 | 152/6/2 | 153/6/1 | 154/6/0 | 154/6/0 | 154/6/0 | 154/6/0 |  | 154/6/0 | 154/6/0 |  |
| wdbc-cubic | 160 | 2 | 158/2/0 | 158/2/0 | 158/2/0 | 158/2/0 | 158/2/0 | 158/2/0 | 158/2/0 |  |  | 158/2/0 |

## Median seconds per query (E15, parallel load)

| instance | ibp | ibp-elide | crown | crown-elide | crown-best | star-approx | star-hybrid | star-exact | exact-milp | pwa-milp-K4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus-pwl | 0.00687 | 0.00906 | 0.00706 | 0.00932 | 0.00932 | 0.0236 |  | 0.294 | 0.0187 |  |
| e1-annulus-cubic | 0.0126 | 0.017 | 0.0127 | 0.0173 | 0.0173 | 0.0314 | 0.701 |  |  | 0.188 |
| cs1-barrier-pwl | 0.00291 |  | 0.00273 |  |  | 0.0204 |  | 0.245 | 0.0324 |  |
| cs1-barrier-cubic | 0.00902 |  | 0.00871 |  |  | 0.0257 | 0.121 |  |  | 0.132 |
| cs1-ctrl-pwl | 0.00591 |  | 0.00552 |  |  | 0.0243 |  | 2.02 | 0.283 |  |
| cs1-ctrl-cubic | 0.00899 |  | 0.00885 |  |  | 0.0263 | 0.162 |  |  | 0.144 |
| cs2-toy-pwl | 0.00604 |  | 0.00589 |  |  | 0.024 |  | 3.34 | 0.459 |  |
| cs2-toy-cubic | 0.00801 |  | 0.00726 |  |  | 0.0266 | 0.323 |  |  | 0.0973 |
| cs3-lv-pwl | 0.0115 |  | 0.0114 |  |  | 0.0416 |  | 2.36 | 0.125 |  |
| cs3-lv-cubic | 0.0221 |  | 0.0207 |  |  | 0.0585 | 0.276 |  |  | 2.7 |
| cs4-feynman-pwl | 0.00625 |  | 0.00579 |  |  | 0.0233 |  | 1.84 | 0.208 |  |
| cs4-feynman-cubic | 0.00879 |  | 0.00869 |  |  | 0.0266 | 0.2 |  |  | 0.14 |
| cs5-moons-pwl | 0.00833 | 0.0112 | 0.0088 | 0.0117 | 0.0117 | 0.0326 |  | 0.516 | 0.0251 |  |
| cs5-moons-cubic | 0.0186 | 0.0253 | 0.0188 | 0.0257 | 0.0257 | 0.0471 | 0.398 |  |  | 0.466 |
| cs5b-tab4-pwl | 0.00322 | 0.00582 | 0.00353 | 0.00629 | 0.00629 | 0.0261 |  | 0.0685 | 0.00739 |  |
| cs5b-tab4-cubic | 0.0228 | 0.0325 | 0.0229 | 0.0322 | 0.0322 | 0.0557 | 0.112 |  |  | 2.61 |
| mnist-d1-cubic | 4.72 | 8.84 | 4.73 | 8.81 | 8.81 | 3.33 |  |  |  |  |
| mnist-d1-pwl | 0.0418 | 0.084 | 0.0414 | 0.0831 | 0.0831 | 0.198 |  |  |  |  |
| fashion-fckan-cubic | 4.52 | 8.52 | 4.56 | 8.56 | 8.56 | 3.48 |  |  |  |  |
| mnist-depth2-cubic | 9.81 | 9.88 | 9.54 | 9.62 | 9.62 | 9.87 |  |  |  |  |
| magic-pwl | 0.00883 | 0.0127 | 0.00964 | 0.014 | 0.014 | 0.0672 |  | 1.57 | 0.0318 |  |
| magic-cubic | 0.0649 | 0.0753 | 0.0666 | 0.0752 | 0.0752 | 0.149 | 1.09 |  |  | 8.29 |
| drybean-pwl | 0.00944 | 0.0197 | 0.0107 | 0.0199 | 0.0199 | 0.0837 |  | 0.565 | 0.192 |  |
| drybean-cubic | 0.0719 | 0.0907 | 0.0729 | 0.0934 | 0.0934 | 0.165 | 0.515 |  |  | 41 |
| wdbc-pwl | 0.00526 | 0.00645 | 0.00568 | 0.0069 | 0.0069 | 0.111 |  | 0.353 | 0.0171 |  |
| wdbc-cubic | 0.0842 | 0.0887 | 0.0859 | 0.0902 | 0.0902 | 0.196 | 0.627 |  |  | 10.8 |

## PWA-MILP caps

| instance | n | capped solves | queries capped | no dual |
|---:|---:|---:|---:|---:|
| cs1-barrier-cubic | 65 | 0 | 0 | 0 |
| cs1-ctrl-cubic | 64 | 0 | 0 | 0 |
| cs2-toy-cubic | 36 | 0 | 0 | 0 |
| cs3-lv-cubic | 21 | 0 | 0 | 0 |
| cs4-feynman-cubic | 64 | 0 | 0 | 0 |
| cs5-moons-cubic | 500 | 0 | 0 | 0 |
| cs5b-tab4-cubic | 120 | 0 | 0 | 0 |
| drybean-cubic | 160 | 814 | 156 | 3 |
| e1-annulus-cubic | 660 | 0 | 0 | 0 |
| magic-cubic | 160 | 158 | 158 | 2 |
| wdbc-cubic | 160 | 91 | 91 | 0 |


## Stages

| stage | tasks | workers | wall s | core s |
|---:|---:|---:|---:|---:|
| 1 <=30 inputs, every member | 530 | 22 | 841.3 | 17535.2 |
| 2 fig_a | 1 | 1 | 2.9 | 2.9 |
| 3 784 inputs, IBP + CROWN-style | 130 | 12 | 795.7 | 8976.3 |
| 1b box stars re-run on the owners' hull path (pendulum, pykan, feynman) | 116 | 22 | 31.3 | 532.2 |


## fig_a (degree-1 annulus, x0=[0.55,0.35], eps=0.15)

- ibp: {"u_lo": -24.762601481479074, "u_hi": 46.3234413587148, "v_lo": -35.94830585553482, "v_hi": 35.13773698465906}
- crown: {"u_lo": -28.102555318132417, "u_hi": 52.64183450300747, "v_lo": -23.62149833214685, "v_hi": 23.265928373309514}
- exact-milp: {"margin_min": -13.51211850177773}
