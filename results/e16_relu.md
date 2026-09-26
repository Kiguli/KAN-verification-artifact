# E16 -- the degree-1 convert-to-ReLU baseline

Written 2026-09-24 15:29; `python experiments/e16_relu.py`; wall 666.9 s with 4 workers (one network per worker; every method of a query runs in the same process).

## Gates (verbatim)

- **E16-a equivalence <= 1e-9 on 10^4 points (on and off the grid)**: PASS -- {'worst': 1.2470025012589758e-12, 'per_net': {'e1-annulus-pwl': 2.0827783941967937e-13, 'cs5-moons-pwl': 1.4921397450962104e-13, 'cs5b-tab4-pwl': 1.0125233984581428e-13, 'cs1-ctrl-pwl': 6.727951529228449e-14, 'magic-pwl': 6.821210263296962e-13, 'drybean-pwl': 1.2470025012589758e-12, 'wdbc-pwl': 6.084022174945858e-14}}
- **E16-b exact ReLU star and ReLU MILP verdicts = KAN exact on 100% of queries**: PASS -- {'n': 280, 'n_star_mismatch': 0, 'n_milp_mismatch': 0}
- **E16-c LP margins within 1e-6, MILP within 1e-4 (of the KAN exact star)**: FAIL -- {'max_lp_diff': 8.171241461241152e-13, 'max_milp_diff': 0.3458310937438851, 'max_milp_dual_diff': 0.3458310937438851}
- **E16-d IBP and CROWN on the converted net are sound against the attack / samples**: PASS -- {'n_violations': 0}
- **E16-e (extra, not registered) big-M ReLU MILP enclosures contain the sampled outputs**: FAIL -- {'n': 40, 'n_violations': 1}
    - cs1-ctrl-pwl P3-55: ReLU MILP [-10.9479, -8.01287] vs sampled [-10.9479, -7.66704]

## ReLU-MILP values more than 1e-4 from the exact star, re-solved (diagnostic)

| instance | query | KAN exact | ReLU MILP | |diff| | re-solve default | re-solve presolve off | max abs IBP bound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-ctrl-pwl | P3-55 | [-10.947854521598646, -7.6670423009797934] | [-10.947854521598638, -8.012873394723679] | 0.346 | [-10.947854521598638, -8.012873394723679] | [-10.947854521598677, -7.6670423009798245] | 2793 |


## Sizes

| instance | KAN params | G | ReLU widths | ReLUs (shared) | per KAN layer | params dense | params nnz | ReLUs (unshared) | params (unshared) | equiv max |diff| |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus-pwl | 120 | [4, 4] | [2, 14, 42, 2] | 56 | [14, 42] | 758 | 734 | 168 | 504 | 2.1e-13 |
| cs5-moons-pwl | 288 | [8, 8] | [2, 22, 88, 2] | 110 | [22, 88] | 2268 | 2234 | 352 | 1056 | 1.5e-13 |
| cs5b-tab4-pwl | 378 | [8, 8] | [4, 44, 66, 3] | 110 | [44, 66] | 3391 | 3246 | 462 | 1386 | 1.0e-13 |
| cs1-ctrl-pwl | 255 | [16, 16] | [2, 38, 95, 1] | 133 | [38, 95] | 3915 | 3869 | 285 | 855 | 6.7e-14 |
| magic-pwl | 1080 | [8, 8] | [10, 110, 110, 2] | 220 | [110, 110] | 13642 | 12630 | 1320 | 3960 | 6.8e-13 |
| drybean-pwl | 1242 | [8, 8] | [16, 176, 66, 7] | 242 | [176, 66] | 15143 | 12474 | 1518 | 4554 | 1.2e-12 |
| wdbc-pwl | 1728 | [8, 8] | [30, 330, 66, 2] | 396 | [330, 66] | 32210 | 22602 | 2112 | 6336 | 6.1e-14 |


## Per network (median seconds per query; same process)

| instance | n | KAN star s | ReLU star s | star ratio | KAN MILP s | ReLU MILP s | MILP ratio | KAN stars | ReLU stars | ReLU LPs | KAN bin | ReLU bin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus-pwl | 40 | 0.299 | 0.374 | 1.25 | 0.0221 | 0.00817 | 0.37 | 17 | 17 | 378 | 64 | 30 |
| cs5-moons-pwl | 40 | 0.33 | 0.711 | 2.15 | 0.0198 | 0.0105 | 0.53 | 14 | 14 | 710 | 120 | 63 |
| cs5b-tab4-pwl | 40 | 0.0542 | 0.0246 | 0.45 | 0.00586 | 0.00718 | 1.22 | 3 | 3 | 30 | 120 | 11 |
| cs1-ctrl-pwl | 40 | 2.61 | 9.88 | 3.78 | 0.34 | 0.055 | 0.16 | 203 | 203 | 9511 | 140 | 97 |
| magic-pwl | 40 | 1.56 | 2.17 | 1.39 | 0.0351 | 0.0247 | 0.70 | 46 | 46 | 2039 | 240 | 68 |
| drybean-pwl | 40 | 0.463 | 0.513 | 1.11 | 0.157 | 0.0888 | 0.57 | 12 | 12 | 452 | 264 | 43 |
| wdbc-pwl | 40 | 0.268 | 0.165 | 0.61 | 0.0169 | 0.0322 | 1.91 | 6 | 6 | 102 | 432 | 20 |


## Bound quality (robustness: proved of n; median margin)

| instance | exact | KAN IBP | KAN IBP-elide | KAN CROWN | ReLU IBP | ReLU CROWN | exact margin | KAN IBP | ReLU IBP | KAN CROWN | ReLU CROWN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus-pwl | 30 | 17 | 17 | 20 | 0 | 20 | 8.38 | -4.29 | -663 | -0.627 | -1.16 |
| cs5-moons-pwl | 40 | 35 | 35 | 35 | 0 | 33 | 10.4 | 7.25 | -1.47e+03 | 9.06 | 8.08 |
| cs5b-tab4-pwl | 39 | 37 | 38 | 38 | 0 | 39 | 9.63 | 7.73 | -220 | 9.38 | 9.21 |
| magic-pwl | 34 | 26 | 26 | 31 | 0 | 30 | 3.47 | 0.792 | -595 | 2.56 | 2.68 |
| drybean-pwl | 38 | 27 | 33 | 35 | 0 | 29 | 4.48 | 1.82 | -1.95e+03 | 2.98 | 2.98 |
| wdbc-pwl | 38 | 38 | 38 | 38 | 0 | 38 | 8.46 | 7.32 | -138 | 7.94 | 7.96 |


## CS1 controller P3 (|u| <= 14): proved of n; mean width ratio

| instance | n | KAN star | KAN IBP | KAN CROWN | ReLU IBP | ReLU CROWN | wr KAN IBP | wr ReLU IBP | wr KAN CROWN | wr ReLU CROWN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cs1-ctrl-pwl | 40 | 40 | 39 | 40 | 0 | 40 | 2.087 | 1341.003 | 1.877 | 1.425 |

