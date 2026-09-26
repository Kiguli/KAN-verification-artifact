# LP-status re-check (fail-closed fix) -- `lpcheck`

Written 2026-09-25 01:20; scipy 1.15.3 (HiGHS), numpy 2.2.6; 20 worker processes; wall 15.1 min.  Script: `experiments/lpcheck.py` (the docstring states the subsets).

## Gates

| gate | result |
|---|---|
| every LP/MILP optimal or proved infeasible (non-optimal = 0) | PASS (0) |
| no verdict change vs stored JSON | PASS (0) |
| every bound within 1e-9 (relative, floor 1) | PASS (0) |
| same rows / fields | PASS (0) |
| every run completed | PASS  |
| `results/`, `benchmarks/` untouched (231 files hashed) | PASS  |

**Solves counted:** 5,191,160 LPs and 0 MILPs; by status: lp {0: 5,186,508, 2: 4,652}.  Status 0 = optimal, 2 = infeasible (HiGHS model status *Infeasible*).

## Runs

| run | queries / rows | LP status counts | non-optimal | compared leaves | max scaled diff | diffs |
|---|---:|---|---:|---:|---:|---:|
| E1 | 2640 | lp {0: 1,342,977} | 0 | 97,680 | 0.00e+00 | 0 |
| E15/E18 star subset | 852 | lp {0: 923,727} | 0 | 70,286 | 0.00e+00 | 0 |
| e5_cs5_tabular | 2391 | lp {0: 801,295} | 0 | 105,208 | 0.00e+00 | 0 |
| e5_cs3_lv | 225 | lp {0: 718,221, 2: 4,652} | 0 | 6,692 | 0.00e+00 | 0 |
| e3_structure | 142 | lp {0: 567,303} | 0 | 3,822 | 0.00e+00 | 0 |
| e5_cs2_toy | 538 | lp {0: 270,008} | 0 | 13,364 | 0.00e+00 | 0 |
| e5_cs1_pendulum | 402 | lp {0: 227,192} | 0 | 13,061 | 0.00e+00 | 0 |
| e5_cs4_feynman | 551 | lp {0: 248,406} | 0 | 15,959 | 0.00e+00 | 0 |
| e11c_lie_deep | 663 | lp {0: 55,104} | 0 | 28,398 | 0.00e+00 | 0 |
| e4_zero_tail | 19 | lp {0: 1,555} | 0 | 331 | 0.00e+00 | 0 |
| e5_cs4b_rbf | 69 | lp {0: 30,720} | 0 | 1,563 | 5.44e-13 | 0 |

Comparison rule: verdict-like and string fields exactly; numbers to |a - b| <= 1e-9 max(1, |a|, |b|); keys naming a time, a process or the run order are skipped (substrings secs, time, wall, written, elapsed, speed; keys numpy, order, over_budget, pid, ref_ratio, side, slowdown, timings, vs_ref).

### E1 per configuration

| arm / mode | LP status counts |
|---|---|
| pwl/exact | lp {0: 417,925} |
| pwl/approx | lp {0: 15,180} |
| cubic/hybrid | lp {0: 894,692} |
| cubic/approx | lp {0: 15,180} |

### E15 / E18 star subset

Compared against `e15_matrix.json` (all rows; the 784-input approx star against its recorded owner value) and the KAN-native rows of `e18_relu_compare.json` (incl. E18's per-mode LP counts `lps`).

| reference | rows compared | missing | leaves | max scaled diff | diffs |
|---|---:|---:|---:|---:|---:|
| e15 | 1686 | 6 | 34,120 | 0.00e+00 | 0 |
| e18 | 1692 | 0 | 36,166 | 0.00e+00 | 0 |

`missing` for E15: the 784-input exact star is not an E15 member (E18 runs it), so those rows compare against E18 only.

Timing-limited fields (not gated): the number of LPs an exact-star run finished before E18's 60 s wall limit, on rows whose stored and fresh verdict are both TIMEOUT:

- `('query', 'mnist-d1-pwl', 'p0@0.00392156862745098', 'star-exact').lps`: stored 3963, fresh 3113
- `('query', 'mnist-d1-pwl', 'p16@0.00784313725490196', 'star-exact').lps`: stored 2657, fresh 3113
- `('query', 'mnist-d1-pwl', 'p33@0.01568627450980392', 'star-exact').lps`: stored 2445, fresh 3129
- `('query', 'mnist-d1-pwl', 'p49@0.03137254901960784', 'star-exact').lps`: stored 4698, fresh 3083

Verdicts re-derived: star-approx:ENCLOSED 72, star-approx:FALSIFIED 43, star-approx:PROVED 279, star-approx:ROBUST 433, star-approx:UNKNOWN 25, star-exact:ENCLOSED 36, star-exact:FALSIFIED 22, star-exact:PROVED 141, star-exact:ROBUST 220, star-exact:TIMEOUT 4, star-hybrid:ENCLOSED 36, star-hybrid:FALSIFIED 16, star-hybrid:PROVED 141, star-hybrid:ROBUST 223, star-hybrid:UNKNOWN 1

| instance | LP status counts |
|---|---|
| cs1-barrier-cubic | lp {0: 4,491} |
| cs1-barrier-pwl | lp {0: 14,121} |
| cs1-ctrl-cubic | lp {0: 6,212} |
| cs1-ctrl-pwl | lp {0: 121,992} |
| cs2-toy-cubic | lp {0: 11,426} |
| cs2-toy-pwl | lp {0: 170,612} |
| cs3-lv-cubic | lp {0: 4,018} |
| cs3-lv-pwl | lp {0: 56,527} |
| cs4-feynman-cubic | lp {0: 8,269} |
| cs4-feynman-pwl | lp {0: 95,869} |
| cs5-moons-cubic | lp {0: 17,976} |
| cs5-moons-pwl | lp {0: 35,020} |
| cs5b-tab4-cubic | lp {0: 4,446} |
| cs5b-tab4-pwl | lp {0: 7,404} |
| drybean-cubic | lp {0: 31,636} |
| drybean-pwl | lp {0: 74,951} |
| e1-annulus-cubic | lp {0: 47,589} |
| e1-annulus-pwl | lp {0: 23,481} |
| fashion-fckan-cubic | lp {0: 36} |
| magic-cubic | lp {0: 22,643} |
| magic-pwl | lp {0: 101,660} |
| mnist-d1-cubic | lp {0: 36} |
| mnist-d1-pwl | lp {0: 15,642} |
| mnist-depth2-cubic | lp {0: 164} |
| wdbc-cubic | lp {0: 23,616} |
| wdbc-pwl | lp {0: 23,890} |

## Non-optimal solves and errors

None: no LP or MILP ended in a status other than 0 or a genuine 2, no `LPFailure` was raised, and every run completed.


## Smallest certified ROBUST margin in the stored results

Classification robustness rows with verdict ROBUST, over every `results/*.json` (member/method rows of E10, E13, E15, E17, E18; mode rows of E1, E5-CS5, E9, E11-slope, E12*; E6 and E16 by their own fields).  HiGHS primal feasibility tolerance 1e-07.

| mode / member | ROBUST rows | smallest margin | / 1e-7 | where |
|---|---:|---:|---:|---|
| exact-milp | 1,920 | 0.0980889 | 9.81e+05 | e15_matrix {"kind": "query", "instance": "magic-pwl", "arm": "pwl", "member": "exact-milp", "qid": "p68@0.01", "eps": 0.01, "pos": 68, "idx": 543} |
| exact-milp (E6 res.fun) | 474 | 0.129988 | 1.3e+06 | e6_milp {"kind": "query", "net": "tab4", "eps": 0.02, "point": 5} |
| pwa-milp | 1,989 | 0.0474502 | 4.75e+05 | e15_matrix {"kind": "query", "instance": "magic-cubic", "arm": "cubic", "member": "pwa-milp-K4", "qid": "p34@0.01", "eps": 0.01, "pos": 34, "idx": 374} |
| relu-milp | 821 | 0.0271324 | 2.71e+05 | e18_relu_compare {"kind": "query", "instance": "cs5b-tab4-cubic", "arm": "cubic", "member": "relu-milp@s1", "method": "relu-milp", "qid": "p27@0.02", "eps": 0.02} |
| relu-star | 756 | 0.0271324 | 2.71e+05 | e18_relu_compare {"kind": "query", "instance": "cs5b-tab4-cubic", "arm": "cubic", "member": "relu-star@s1", "method": "relu-star", "qid": "p27@0.02", "eps": 0.02} |
| star (E11-slope variant) | 199 | 0.570295 | 5.7e+06 | e11_slope {"kind": "e1", "arm": "chord", "eps": 0.1, "pos": 23, "idx": 595} |
| star-approx | 6,271 | 0.00401262 | 4.01e+04 | e15_matrix {"kind": "query", "instance": "drybean-pwl", "arm": "pwl", "member": "star-approx", "qid": "p9@0.01", "eps": 0.01, "pos": 9, "idx": 185} |
| star-approx-nt | 140 | 0.130191 | 1.3e+06 | e13_crown {"kind": "query", "bench": "ladder", "arm": "cubic", "method": "star-approx-nt", "eps": 0.1, "pos": 9, "idx": 9} |
| star-exact | 5,991 | 0.000322841 | 3.23e+03 | e12d_gallery {"kind": "grid", "net": "annulus"} |
| star-hybrid | 3,624 | 0.00433072 | 4.33e+04 | e17_splitcap {"kind": "query", "instance": "magic-cubic", "qid": "p18@0.01", "eps": 0.01} |

Per source file (ROBUST rows, smallest margin):

| mode / member | source | rows | smallest margin |
|---|---|---:|---:|
| exact-milp | e15_matrix | 1,473 | 0.0980889 |
| exact-milp | e16_relu | 219 | 0.268083 |
| exact-milp | e18_relu_compare | 228 | 0.268083 |
| exact-milp (E6 res.fun) | e6_milp | 474 | 0.129988 |
| pwa-milp | e15_matrix | 1,489 | 0.0474502 |
| pwa-milp | e18_relu_compare | 232 | 0.125042 |
| pwa-milp | e10_competitors | 268 | 0.378564 |
| relu-milp | e18_relu_compare | 602 | 0.0271324 |
| relu-milp | e16_relu | 219 | 0.268083 |
| relu-star | e18_relu_compare | 537 | 0.0271324 |
| relu-star | e16_relu | 219 | 0.268083 |
| star (E11-slope variant) | e11_slope | 199 | 0.570295 |
| star-approx | e15_matrix | 3,157 | 0.00401262 |
| star-approx | e9_mnist | 371 | 0.00726429 |
| star-approx | e5_cs5_tabular | 1,075 | 0.0485807 |
| star-approx | e18_relu_compare | 487 | 0.050419 |
| star-approx | e1_exactness | 784 | 0.0623787 |
| star-approx | e12a_fashion | 98 | 0.123843 |
| star-approx | e10_competitors | 112 | 0.294248 |
| star-approx | e12b_depth2 | 47 | 0.475222 |
| star-approx | e13_crown | 140 | 0.771478 |
| star-approx-nt | e13_crown | 140 | 0.130191 |
| star-exact | e12d_gallery | 2,334 | 0.000322841 |
| star-exact | e12c_tabular | 211 | 0.0491565 |
| star-exact | e15_matrix | 1,473 | 0.0980889 |
| star-exact | e5_cs5_tabular | 611 | 0.129988 |
| star-exact | e6_milp | 474 | 0.129988 |
| star-exact | e1_exactness | 440 | 0.14562 |
| star-exact | e16_relu | 219 | 0.268083 |
| star-exact | e18_relu_compare | 229 | 0.268083 |
| star-hybrid | e17_splitcap | 372 | 0.00433072 |
| star-hybrid | e15_matrix | 1,512 | 0.0276538 |
| star-hybrid | e12c_tabular | 220 | 0.0731054 |
| star-hybrid | e5_cs5_tabular | 606 | 0.139989 |
| star-hybrid | e18_relu_compare | 234 | 0.144483 |
| star-hybrid | e1_exactness | 450 | 0.241995 |
| star-hybrid | e10_competitors | 90 | 0.570295 |
| star-hybrid | e13_crown | 140 | 0.772457 |

