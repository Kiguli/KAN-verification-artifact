# E17 -- the hybrid split cap S_max (appendix only)

Written 2026-09-24 15:29; `python experiments/e17_splitcap.py`; wall 66.6 s (8 workers).

## Gates

- **E17-a every margin <= attack + 1e-9**: PASS -- {'n': 560}
- **E17-b S_max=4096 reproduces E1 hybrid margins (1e-9) and E12c (not ROBUST one rung above r_cert)**: PASS -- {'e1_n': 120, 'e1_max_abs': 0.0, 'magic_n_in_ladder': 2, 'magic_n_robust_above_rcert': 0}
- **E17-c non-monotone margins (listed, not a pass/fail)**: PASS -- {'n_non_monotone': 3}
    - e1-annulus-cubic p6@0.2: S=16 28.3172 -> S=256 28.176
    - magic-cubic p15@0.02: S=16 5.14539 -> S=256 5.13887
    - magic-cubic p18@0.01: S=1 0.00433072 -> S=16 -0.00751454

## Per cap

| instance | S_max | n | robust | falsified | unknown | cap reached | fallback coords | mean margin | median s | median stars |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e1-annulus-cubic | 1 | 120 | 75 | 41 | 4 | 120 | 960 | -0.2322 | 0.0272 | 1 |
| e1-annulus-cubic | 16 | 120 | 79 | 41 | 0 | 88 | 215 | 2.7048 | 0.794 | 31 |
| e1-annulus-cubic | 256 | 120 | 79 | 41 | 0 | 0 | 0 | 2.7805 | 1.01 | 44 |
| e1-annulus-cubic | 4096 | 120 | 79 | 41 | 0 | 0 | 0 | 2.7805 | 1 | 44 |
| magic-cubic | 1 | 20 | 15 | 2 | 3 | 20 | 400 | 3.7952 | 0.113 | 1 |
| magic-cubic | 16 | 20 | 15 | 2 | 3 | 10 | 28 | 3.9425 | 1.33 | 16 |
| magic-cubic | 256 | 20 | 15 | 2 | 3 | 0 | 0 | 3.9471 | 1.52 | 18 |
| magic-cubic | 4096 | 20 | 15 | 2 | 3 | 0 | 0 | 3.9471 | 1.42 | 18 |

