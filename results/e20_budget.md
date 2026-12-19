# E20 -- one strict end-to-end budget for every method

Budget: **60 s per (method, query), end to end** (load of the released files, conversion, model build, attack, alpha-CROWN initialisation, verification), on the parent's clock, worker killed from outside. Over-limit = TIMEOUT = not proved, native and converted alike. Cells: `published -> E20 strict` (TO: strict timeouts); bold: at the ceiling (# - F) under the strict budget.

## Table 2 under the strict budget

| Row | arm | # | ceiling | exact/hybrid | approx | IBP(+el.) | beta-CROWN (i) | MILP/PWA | CROWN | CR.best | alpha-CROWN | beta-CROWN (ii, NEW) | PWA opt. (added) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Annulus | pwl | 660 | 440 | **440 -> 440** | 349 -> 349 | 251 -> 251 | **440 -> 440** | **440 -> 440** | 322 -> 322 | 323 -> 323 | 378 -> 378 | **- -> 440** | x |
| Annulus | cubic | 660 | 451 | 450 -> 450 | 435 -> 435 | 408 -> 408 | **451 -> 451** | 441 -> 441 | 423 -> 423 | 423 -> 423 | 444 -> 444 | **- -> 451** | - -> 449 |
| Two-moons | pwl | 500 | 495 | **495 -> 495** | 471 -> 471 | 424 -> 424 | **495 -> 495** | **495 -> 495** | 438 -> 438 | 439 -> 439 | 489 -> 489 | **- -> 495** | x |
| Two-moons | cubic | 500 | 491 | **491 -> 491** | 489 -> 489 | 483 -> 483 | **491 -> 491** | **491 -> 491** | 487 -> 487 | 487 -> 487 | 490 -> 490 | **- -> 491** | **- -> 491** |
| Gaussian-4 | pwl | 120 | 116 | **116 -> 116** | 115 -> 115 | 112 -> 112 | **116 -> 116** | **116 -> 116** | 115 -> 115 | 115 -> 115 | **116 -> 116** | **- -> 116** | x |
| Gaussian-4 | cubic | 120 | 115 | **115 -> 115** | **115 -> 115** | 114 -> 114 | **115 -> 115** | **115 -> 115** | **115 -> 115** | **115 -> 115** | **115 -> 115** | **- -> 115** | **- -> 115** |
| UCI x3 | pwl | 480 | 422 | **422 -> 422** | 398 -> 398 | 369 -> 369 | **422 -> 422** | **422 -> 422** | 378 -> 378 | 393 -> 393 | 410 -> 410 | **- -> 422** | x |
| UCI x3 | cubic | 480 | 462 | 456 -> 456 | 454 -> 454 | 431 -> 431 | **462 -> 462** | 442 -> 439 (3 TO) | 452 -> 452 | 455 -> 455 | 458 -> 458 | **- -> 462** | - -> 426 (36 TO) |
| MNIST | pwl | 200 | 57 | x | **57 -> 57** | **57 -> 57** | **57 -> 57** | x | **57 -> 57** | **57 -> 57** | **57 -> 57** | **- -> 57** | x |
| MNIST | cubic | 200 | 130 | x | 129 -> 129 | **130 -> 130** | **130 -> 130** | x | 128 -> 128 | 129 -> 129 | **130 -> 130** | **- -> 130** | x |
| Fashion-MNIST | cubic | 200 | 98 | x | **98 -> 98** | **98 -> 98** | **98 -> 98** | x | **98 -> 98** | **98 -> 98** | **98 -> 98** | **- -> 98** | x |
| MNIST, depth 2 | cubic | 50 | 47 | x | **47 -> 47** | 44 -> 44 | 47 -> 0 (47 TO) | x | **47 -> 47** | **47 -> 47** | 47 -> 0 (50 TO) | **- -> 47** | x |
| CS1 barrier | pwl | 129 | 129 | **129 -> 129** | 128 -> 128 | 123 -> 123 | **129 -> 129** | **129 -> 129** | 127 -> 127 | x | 128 -> 128 | **- -> 129** | x |
| CS1 barrier | cubic | 129 | 129 | **129 -> 129** | **129 -> 129** | 122 -> 122 | **129 -> 129** | **129 -> 129** | **129 -> 129** | x | **129 -> 129** | **- -> 129** | **- -> 129** |
| CS2 enclosure | pwl | 36 | - | 1.00 -> 1.00 | 1.21 -> 1.21 | 1.27 -> 1.27 | 1.00 -> 1.00 (9 TO) | 1.00 -> 1.00 | 1.47 -> 1.47 | x | 1.11 -> 1.11 | - -> 1.47 | x |
| CS2 enclosure | cubic | 36 | - | 1.07 -> 1.07 | 1.13 -> 1.13 | 1.55 -> 1.55 | 1.00 -> 1.00 | 1.04 -> 1.04 | 1.31 -> 1.31 | x | 1.08 -> 1.08 | - -> 1.31 | - -> 1.03 |
| CS3 Euler step | pwl | 21 | 21 | **21 -> 21** | **21 -> 21** | **21 -> 21** | **21 -> 21** | **21 -> 21** | **21 -> 21** | x | **21 -> 21** | **- -> 21** | x |
| CS3 Euler step | cubic | 21 | 21 | **21 -> 21** | **21 -> 21** | **21 -> 21** | **21 -> 21** | **21 -> 21** | **21 -> 21** | x | **21 -> 21** | **- -> 21** | **- -> 21** |
| CS4 range | pwl | 64 | 64 | **64 -> 64** | **64 -> 64** | **64 -> 64** | **64 -> 64** | **64 -> 64** | 63 -> 63 | x | **64 -> 64** | **- -> 64** | x |
| CS4 range | cubic | 64 | 64 | **64 -> 64** | 61 -> 61 | 57 -> 57 | **64 -> 64** | **64 -> 64** | 60 -> 60 | x | **64 -> 64** | **- -> 64** | **- -> 64** |

## Ranking and ceiling-reaching members per row

- **Annulus (pwl, ceiling 440)** published: beta(i) 440, MILP 440, exact 440, alpha 378, approx 349, CR.best 323, IBP+el 251, IBP 250; strict: beta(i) 440, beta(ii) 440, MILP 440, exact 440, alpha 378, approx 349, CR.best 323, IBP+el 251, IBP 250. At ceiling: published ['beta(i)', 'MILP', 'exact'], strict ['beta(i)', 'beta(ii)', 'MILP', 'exact'].
- **Annulus (cubic, ceiling 451)** published: beta(i) 451, hybrid 450, alpha 444, PWA4 441, approx 435, CR.best 423, IBP+el 408, IBP 407; strict: beta(i) 451, beta(ii) 451, hybrid 450, PWA4opt 449, alpha 444, PWA4 441, approx 435, CR.best 423, IBP+el 408, IBP 407. At ceiling: published ['beta(i)'], strict ['beta(i)', 'beta(ii)'].
- **Two-moons (pwl, ceiling 495)** published: beta(i) 495, MILP 495, exact 495, alpha 489, approx 471, CR.best 439, IBP+el 424, IBP 422; strict: beta(i) 495, beta(ii) 495, MILP 495, exact 495, alpha 489, approx 471, CR.best 439, IBP+el 424, IBP 422. At ceiling: published ['beta(i)', 'MILP', 'exact'], strict ['beta(i)', 'beta(ii)', 'MILP', 'exact'].
- **Two-moons (cubic, ceiling 491)** published: beta(i) 491, PWA4 491, hybrid 491, alpha 490, approx 489, CR.best 487, IBP 483, IBP+el 483; strict: beta(i) 491, beta(ii) 491, PWA4 491, PWA4opt 491, hybrid 491, alpha 490, approx 489, CR.best 487, IBP 483, IBP+el 483. At ceiling: published ['beta(i)', 'PWA4', 'hybrid'], strict ['beta(i)', 'beta(ii)', 'PWA4', 'PWA4opt', 'hybrid'].
- **Gaussian-4 (pwl, ceiling 116)** published: alpha 116, beta(i) 116, MILP 116, exact 116, CR.best 115, approx 115, IBP+el 112, IBP 111; strict: alpha 116, beta(i) 116, beta(ii) 116, MILP 116, exact 116, CR.best 115, approx 115, IBP+el 112, IBP 111. At ceiling: published ['alpha', 'beta(i)', 'MILP', 'exact'], strict ['alpha', 'beta(i)', 'beta(ii)', 'MILP', 'exact'].
- **Gaussian-4 (cubic, ceiling 115)** published: alpha 115, beta(i) 115, CR.best 115, PWA4 115, approx 115, hybrid 115, IBP+el 114, IBP 113; strict: alpha 115, beta(i) 115, beta(ii) 115, CR.best 115, PWA4 115, PWA4opt 115, approx 115, hybrid 115, IBP+el 114, IBP 113. At ceiling: published ['alpha', 'beta(i)', 'CR.best', 'PWA4', 'approx', 'hybrid'], strict ['alpha', 'beta(i)', 'beta(ii)', 'CR.best', 'PWA4', 'PWA4opt', 'approx', 'hybrid'].
- **UCI x3 (pwl, ceiling 422)** published: beta(i) 422, MILP 422, exact 422, alpha 410, approx 398, CR.best 393, IBP+el 369, IBP 338; strict: beta(i) 422, beta(ii) 422, MILP 422, exact 422, alpha 410, approx 398, CR.best 393, IBP+el 369, IBP 338. At ceiling: published ['beta(i)', 'MILP', 'exact'], strict ['beta(i)', 'beta(ii)', 'MILP', 'exact'].
- **UCI x3 (cubic, ceiling 462)** published: beta(i) 462, alpha 458, hybrid 456, CR.best 455, approx 454, PWA4 442, IBP+el 431, IBP 425; strict: beta(i) 462, beta(ii) 462, alpha 458, hybrid 456, CR.best 455, approx 454, PWA4 439, IBP+el 431, PWA4opt 426, IBP 425. At ceiling: published ['beta(i)'], strict ['beta(i)', 'beta(ii)'].
- **MNIST (pwl, ceiling 57)** published: alpha 57, beta(i) 57, CR.best 57, IBP+el 57, approx 57, IBP 35; strict: alpha 57, beta(i) 57, beta(ii) 57, CR.best 57, IBP+el 57, approx 57, IBP 35. At ceiling: published ['alpha', 'beta(i)', 'CR.best', 'IBP+el', 'approx'], strict ['alpha', 'beta(i)', 'beta(ii)', 'CR.best', 'IBP+el', 'approx'].
- **MNIST (cubic, ceiling 130)** published: alpha 130, beta(i) 130, IBP+el 130, CR.best 129, approx 129, IBP 99; strict: alpha 130, beta(i) 130, beta(ii) 130, IBP+el 130, CR.best 129, approx 129, IBP 99. At ceiling: published ['alpha', 'beta(i)', 'IBP+el'], strict ['alpha', 'beta(i)', 'beta(ii)', 'IBP+el'].
- **Fashion-MNIST (cubic, ceiling 98)** published: alpha 98, beta(i) 98, CR.best 98, IBP+el 98, approx 98, IBP 84; strict: alpha 98, beta(i) 98, beta(ii) 98, CR.best 98, IBP+el 98, approx 98, IBP 84. At ceiling: published ['alpha', 'beta(i)', 'CR.best', 'IBP+el', 'approx'], strict ['alpha', 'beta(i)', 'beta(ii)', 'CR.best', 'IBP+el', 'approx'].
- **MNIST, depth 2 (cubic, ceiling 47)** published: alpha 47, beta(i) 47, CR.best 47, approx 47, IBP+el 44, IBP 38; strict: beta(ii) 47, CR.best 47, approx 47, IBP+el 44, IBP 38, alpha 0, beta(i) 0. At ceiling: published ['alpha', 'beta(i)', 'CR.best', 'approx'], strict ['beta(ii)', 'CR.best', 'approx'].
- **CS1 barrier (pwl, ceiling 129)** published: beta(i) 129, MILP 129, exact 129, alpha 128, approx 128, CROWN 127, IBP 123; strict: beta(i) 129, beta(ii) 129, MILP 129, exact 129, alpha 128, approx 128, CROWN 127, IBP 123. At ceiling: published ['beta(i)', 'MILP', 'exact'], strict ['beta(i)', 'beta(ii)', 'MILP', 'exact'].
- **CS1 barrier (cubic, ceiling 129)** published: alpha 129, beta(i) 129, CROWN 129, PWA4 129, approx 129, hybrid 129, IBP 122; strict: alpha 129, beta(i) 129, beta(ii) 129, CROWN 129, PWA4 129, PWA4opt 129, approx 129, hybrid 129, IBP 122. At ceiling: published ['alpha', 'beta(i)', 'CROWN', 'PWA4', 'approx', 'hybrid'], strict ['alpha', 'beta(i)', 'beta(ii)', 'CROWN', 'PWA4', 'PWA4opt', 'approx', 'hybrid'].
- **CS3 Euler step (pwl, ceiling 21)** published: alpha 21, beta(i) 21, CROWN 21, MILP 21, IBP 21, approx 21, exact 21; strict: alpha 21, beta(i) 21, beta(ii) 21, CROWN 21, MILP 21, IBP 21, approx 21, exact 21. At ceiling: published ['alpha', 'beta(i)', 'CROWN', 'MILP', 'IBP', 'approx', 'exact'], strict ['alpha', 'beta(i)', 'beta(ii)', 'CROWN', 'MILP', 'IBP', 'approx', 'exact'].
- **CS3 Euler step (cubic, ceiling 21)** published: alpha 21, beta(i) 21, CROWN 21, IBP 21, PWA4 21, approx 21, hybrid 21; strict: alpha 21, beta(i) 21, beta(ii) 21, CROWN 21, IBP 21, PWA4 21, PWA4opt 21, approx 21, hybrid 21. At ceiling: published ['alpha', 'beta(i)', 'CROWN', 'IBP', 'PWA4', 'approx', 'hybrid'], strict ['alpha', 'beta(i)', 'beta(ii)', 'CROWN', 'IBP', 'PWA4', 'PWA4opt', 'approx', 'hybrid'].
- **CS4 range (pwl, ceiling 64)** published: alpha 64, beta(i) 64, MILP 64, IBP 64, approx 64, exact 64, CROWN 63; strict: alpha 64, beta(i) 64, beta(ii) 64, MILP 64, IBP 64, approx 64, exact 64, CROWN 63. At ceiling: published ['alpha', 'beta(i)', 'MILP', 'IBP', 'approx', 'exact'], strict ['alpha', 'beta(i)', 'beta(ii)', 'MILP', 'IBP', 'approx', 'exact'].
- **CS4 range (cubic, ceiling 64)** published: alpha 64, beta(i) 64, PWA4 64, hybrid 64, approx 61, CROWN 60, IBP 57; strict: alpha 64, beta(i) 64, beta(ii) 64, PWA4 64, PWA4opt 64, hybrid 64, approx 61, CROWN 60, IBP 57. At ceiling: published ['alpha', 'beta(i)', 'PWA4', 'hybrid'], strict ['alpha', 'beta(i)', 'beta(ii)', 'PWA4', 'PWA4opt', 'hybrid'].

## Time breakdown (medians, s) on the 784-input rows

| row | member | strict median | max | load+build | attack/sample | crown | bab | verify | TO |
|---|---|---|---|---|---|---|---|---|---|
| MNIST pwl | approx | 0.48 | 0.7 | 0.01 | 0.12 | - | - | 0.36 | 0 |
| MNIST pwl | IBP+el | 0.20 | 0.4 | 0.01 | 0.12 | - | - | 0.08 | 0 |
| MNIST pwl | beta(i) | 0.13 | 1.8 | 0.01 | 0.11 | - | 0.00 | 0.00 | 0 |
| MNIST pwl | IBP | 0.17 | 0.3 | 0.01 | 0.11 | - | - | 0.04 | 0 |
| MNIST pwl | CROWN | 0.05 | 0.1 | 0.01 | - | - | - | 0.04 | 0 |
| MNIST pwl | CR.best | 0.09 | 0.2 | 0.01 | - | - | - | 0.08 | 0 |
| MNIST pwl | alpha | 0.99 | 1.3 | 0.01 | - | - | - | 0.99 | 0 |
| MNIST pwl | beta(ii) | 0.05 | 0.2 | 0.01 | - | 0.04 | - | 0.00 | 0 |
| MNIST cubic | approx | 5.73 | 6.5 | 0.01 | 0.37 | - | - | 5.55 | 0 |
| MNIST cubic | IBP+el | 7.86 | 8.6 | 0.01 | 0.37 | - | - | 7.69 | 0 |
| MNIST cubic | beta(i) | 5.41 | 7.6 | 0.01 | 0.35 | - | 5.06 | 0.00 | 0 |
| MNIST cubic | IBP | 4.30 | 4.9 | 0.01 | 0.37 | - | - | 4.07 | 0 |
| MNIST cubic | CROWN | 4.05 | 4.9 | 0.01 | 0.35 | - | - | 4.04 | 0 |
| MNIST cubic | CR.best | 7.70 | 8.3 | 0.01 | 0.35 | - | - | 7.69 | 0 |
| MNIST cubic | alpha | 4.55 | 5.1 | 0.01 | - | - | - | 4.54 | 0 |
| MNIST cubic | beta(ii) | 4.07 | 9.8 | 0.01 | 0.34 | 4.05 | 5.24 | 0.00 | 0 |
| Fashion-MNIST cubic | approx | 5.66 | 6.8 | 0.01 | 0.36 | - | - | 5.44 | 0 |
| Fashion-MNIST cubic | IBP+el | 7.67 | 10.3 | 0.01 | 0.35 | - | - | 7.42 | 0 |
| Fashion-MNIST cubic | beta(i) | 0.45 | 7.1 | 0.01 | 0.36 | - | 0.00 | 0.00 | 0 |
| Fashion-MNIST cubic | IBP | 4.23 | 4.9 | 0.01 | 0.37 | - | - | 3.93 | 0 |
| Fashion-MNIST cubic | CROWN | 3.91 | 5.3 | 0.01 | - | - | - | 3.90 | 0 |
| Fashion-MNIST cubic | CR.best | 7.46 | 8.5 | 0.01 | - | - | - | 7.45 | 0 |
| Fashion-MNIST cubic | alpha | 4.40 | 6.2 | 0.01 | - | - | - | 4.39 | 0 |
| Fashion-MNIST cubic | beta(ii) | 3.95 | 4.8 | 0.01 | - | 3.94 | - | 0.00 | 0 |
| MNIST, depth 2 cubic | approx | 19.98 | 21.6 | 0.01 | 0.41 | - | - | 19.87 | 0 |
| MNIST, depth 2 cubic | IBP+el | 9.97 | 10.8 | 0.01 | 0.40 | - | - | 9.88 | 0 |
| MNIST, depth 2 cubic | beta(i) | 60.04 | 60.1 | 0.01 | 0.43 | - | 0.00 | 0.00 | 47 |
| MNIST, depth 2 cubic | IBP | 9.80 | 10.6 | 0.01 | 0.42 | - | - | 9.69 | 0 |
| MNIST, depth 2 cubic | CROWN | 9.83 | 10.7 | 0.01 | - | - | - | 9.83 | 0 |
| MNIST, depth 2 cubic | CR.best | 10.03 | 10.8 | 0.01 | - | - | - | 10.02 | 0 |
| MNIST, depth 2 cubic | alpha | 60.03 | 60.1 | 0.01 | - | - | - | - | 50 |
| MNIST, depth 2 cubic | beta(ii) | 9.71 | 10.5 | 0.01 | - | 9.70 | - | 0.00 | 0 |

## E18 paired comparison (proved; published -> strict)

**deg1 <=30** (381 queries)  
native: IBP 317->317; CROWN 332->332; approx 340->340; exact 360->360; MILP 360->360; alpha 351->351; beta(i) 360->360; beta(ii) None->360  
converted: relu-ibp best-s 0->0 (amort. 0); relu-crown best-s 320->320 (amort. 320); relu-astar best-s 349->349 (amort. 349); relu-star best-s 360->360 (amort. 360); relu-milp best-s 360->360 (amort. 360); lirpa-crown best-s 320->320 (amort. 320); lirpa-alpha best-s 345->345 (amort. 345); abcrown best-s 360->360 (amort. 360)  
union native 360->360, converted 360->360

**deg3 <=30** (381 queries)  
native: IBP 340->340; CROWN 358->358; approx 361->361; hybrid 364->364; PWA4 362->362; alpha 364->364; beta(i) 365->365; beta(ii) None->365  
converted: relu-ibp best-s 77->77 (amort. 77); relu-crown best-s 353->353 (amort. 353); relu-astar best-s 357->357 (amort. 357); relu-star best-s 307->299 (amort. 302); relu-milp best-s 356->356 (amort. 356); lirpa-crown best-s 353->353 (amort. 353); lirpa-alpha best-s 357->357 (amort. 357); abcrown best-s 356->356 (amort. 356); abcrown-anytime best-s None->356 (amort. 356)  
union native 365->365, converted 360->360

**MNIST pwl** (16 queries)  
native: IBP 3->3; CROWN 4->4; approx 4->4; alpha 4->4; beta(i) 4->4; beta(ii) None->4; star-exact-784 1->1 (14 TO)  
converted: relu-ibp best-s 0->0 (amort. 0); relu-crown best-s 4->4 (amort. 4); relu-star best-s 4->4 (amort. 4); relu-milp best-s 4->4 (amort. 4); lirpa-crown best-s 4->4 (amort. 4); lirpa-alpha best-s 4->4 (amort. 4); abcrown best-s 4->4 (amort. 4)  
union native 4->4, converted 4->4

**MNIST** (16 queries)  
native: IBP 9->9; CROWN 11->11; approx 11->11; alpha 12->12; beta(i) 12->12; beta(ii) None->12  
converted: relu-ibp best-s 2->2 (amort. 2); relu-crown best-s 10->10 (amort. 10); lirpa-crown best-s 10->10 (amort. 10); lirpa-alpha best-s 10->10 (amort. 10); abcrown best-s 10->7 (amort. 10); abcrown-anytime best-s None->7 (amort. 10)  
union native 12->12, converted 10->10

**Fashion** (16 queries)  
native: IBP 7->7; CROWN 9->9; approx 9->9; alpha 9->9; beta(i) 9->9; beta(ii) None->9  
converted: relu-ibp best-s 2->0 (amort. 2); relu-crown best-s 6->0 (amort. 6); lirpa-crown best-s 6->0 (amort. 6); lirpa-alpha best-s 6->0 (amort. 6); abcrown best-s 6->0 (amort. 6); abcrown-anytime best-s None->0 (amort. 6)  
union native 9->9, converted 6->0

**MNIST d2** (16 queries)  
native: IBP 11->11; CROWN 16->16; approx 16->16; alpha 16->0 (16 TO); beta(i) 16->0 (16 TO); beta(ii) None->16  
converted: relu-ibp best-s 0->0 (amort. 0); relu-crown best-s 10->0 (amort. 10); lirpa-crown best-s 10->0 (amort. 10); lirpa-alpha best-s 11->0 (amort. 11); abcrown best-s 11->0 (amort. 11); abcrown-anytime best-s None->0 (amort. 11)  
union native 16->16, converted 11->0

## Fig. 2(c) query set (120 degree-3 annulus queries)

- hybrid: proved 90 -> 90; median None ms (E19 panel-c re-run, member call only) vs 845.3490500105545 ms end to end (E20)
- approx: proved 88 -> 88; median None ms (E19 panel-c re-run, member call only) vs 37.00319986091927 ms end to end (E20)
- IBP: proved 82 -> 82; median None ms (E19 panel-c re-run, member call only) vs 21.38784999260679 ms end to end (E20)
- CROWN: proved 85 -> 85; median None ms (E19 panel-c re-run, member call only) vs 20.56514995638281 ms end to end (E20)
- alpha: proved 88 -> 88; median 52.74850002024323 ms (E19 panel-c re-run, member call only) vs 92.15409989701584 ms end to end (E20)
- beta(i): proved 90 -> 90; median 55.384500010404736 ms (E19 panel-c re-run, member call only) vs 128.05884995032102 ms end to end (E20)
- beta(ii): proved 0 -> 90; median None ms (E19 panel-c re-run, member call only) vs 20.401000045239925 ms end to end (E20)

## Certified robustness of the prediction vs certified accuracy

cert. rob. = proved; cert. acc. = proved and prediction = true label (labels from the property files).

| row | arm | # | correct | member | published rob. / acc. | strict rob. / acc. | ceiling rob. / acc. |
|---|---|---|---|---|---|---|---|
| Annulus | pwl | 660 | 660 | exact | 440 / 440 | 440 / 440 | 440 / 440 |
| Annulus | pwl | 660 | 660 | approx | 349 / 349 | 349 / 349 | 440 / 440 |
| Annulus | pwl | 660 | 660 | IBP+el | 251 / 251 | 251 / 251 | 440 / 440 |
| Annulus | pwl | 660 | 660 | beta(i) | 440 / 440 | 440 / 440 | 440 / 440 |
| Annulus | pwl | 660 | 660 | MILP | 440 / 440 | 440 / 440 | 440 / 440 |
| Annulus | pwl | 660 | 660 | IBP | 250 / 250 | 250 / 250 | 440 / 440 |
| Annulus | pwl | 660 | 660 | CROWN | 322 / 322 | 322 / 322 | 440 / 440 |
| Annulus | pwl | 660 | 660 | CR.best | 323 / 323 | 323 / 323 | 440 / 440 |
| Annulus | pwl | 660 | 660 | alpha | 378 / 378 | 378 / 378 | 440 / 440 |
| Annulus | pwl | 660 | 660 | beta(ii) | None / None | 440 / 440 | 440 / 440 |
| Annulus | cubic | 660 | 660 | hybrid | 450 / 450 | 450 / 450 | 451 / 451 |
| Annulus | cubic | 660 | 660 | approx | 435 / 435 | 435 / 435 | 451 / 451 |
| Annulus | cubic | 660 | 660 | IBP+el | 408 / 408 | 408 / 408 | 451 / 451 |
| Annulus | cubic | 660 | 660 | beta(i) | 451 / 451 | 451 / 451 | 451 / 451 |
| Annulus | cubic | 660 | 660 | PWA4 | 441 / 441 | 441 / 441 | 451 / 451 |
| Annulus | cubic | 660 | 660 | IBP | 407 / 407 | 407 / 407 | 451 / 451 |
| Annulus | cubic | 660 | 660 | CROWN | 423 / 423 | 423 / 423 | 451 / 451 |
| Annulus | cubic | 660 | 660 | CR.best | 423 / 423 | 423 / 423 | 451 / 451 |
| Annulus | cubic | 660 | 660 | alpha | 444 / 444 | 444 / 444 | 451 / 451 |
| Annulus | cubic | 660 | 660 | beta(ii) | None / None | 451 / 451 | 451 / 451 |
| Annulus | cubic | 660 | 660 | PWA4opt | None / None | 449 / 449 | 451 / 451 |
| Two-moons | pwl | 500 | 500 | exact | 495 / 495 | 495 / 495 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | approx | 471 / 471 | 471 / 471 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | IBP+el | 424 / 424 | 424 / 424 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | beta(i) | 495 / 495 | 495 / 495 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | MILP | 495 / 495 | 495 / 495 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | IBP | 422 / 422 | 422 / 422 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | CROWN | 438 / 438 | 438 / 438 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | CR.best | 439 / 439 | 439 / 439 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | alpha | 489 / 489 | 489 / 489 | 495 / 495 |
| Two-moons | pwl | 500 | 500 | beta(ii) | None / None | 495 / 495 | 495 / 495 |
| Two-moons | cubic | 500 | 500 | hybrid | 491 / 491 | 491 / 491 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | approx | 489 / 489 | 489 / 489 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | IBP+el | 483 / 483 | 483 / 483 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | beta(i) | 491 / 491 | 491 / 491 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | PWA4 | 491 / 491 | 491 / 491 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | IBP | 483 / 483 | 483 / 483 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | CROWN | 487 / 487 | 487 / 487 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | CR.best | 487 / 487 | 487 / 487 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | alpha | 490 / 490 | 490 / 490 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | beta(ii) | None / None | 491 / 491 | 491 / 491 |
| Two-moons | cubic | 500 | 500 | PWA4opt | None / None | 491 / 491 | 491 / 491 |
| Gaussian-4 | pwl | 120 | 102 | exact | 116 / 100 | 116 / 100 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | approx | 115 / 99 | 115 / 99 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | IBP+el | 112 / 97 | 112 / 97 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | beta(i) | 116 / 100 | 116 / 100 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | MILP | 116 / 100 | 116 / 100 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | IBP | 111 / 97 | 111 / 97 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | CROWN | 115 / 99 | 115 / 99 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | CR.best | 115 / 99 | 115 / 99 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | alpha | 116 / 100 | 116 / 100 | 116 / 100 |
| Gaussian-4 | pwl | 120 | 102 | beta(ii) | None / None | 116 / 100 | 116 / 100 |
| Gaussian-4 | cubic | 120 | 105 | hybrid | 115 / 100 | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | approx | 115 / 100 | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | IBP+el | 114 / 99 | 114 / 99 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | beta(i) | 115 / 100 | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | PWA4 | 115 / 100 | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | IBP | 113 / 99 | 113 / 99 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | CROWN | 115 / 100 | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | CR.best | 115 / 100 | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | alpha | 115 / 100 | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | beta(ii) | None / None | 115 / 100 | 115 / 100 |
| Gaussian-4 | cubic | 120 | 105 | PWA4opt | None / None | 115 / 100 | 115 / 100 |
| UCI x3 | pwl | 480 | 430 | exact | 422 / 396 | 422 / 396 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | approx | 398 / 381 | 398 / 381 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | IBP+el | 369 / 358 | 369 / 358 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | beta(i) | 422 / 396 | 422 / 396 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | MILP | 422 / 396 | 422 / 396 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | IBP | 338 / 329 | 338 / 329 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | CROWN | 378 / 361 | 378 / 361 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | CR.best | 393 / 374 | 393 / 374 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | alpha | 410 / 390 | 410 / 390 | 422 / 396 |
| UCI x3 | pwl | 480 | 430 | beta(ii) | None / None | 422 / 396 | 422 / 396 |
| UCI x3 | cubic | 480 | 442 | hybrid | 456 / 425 | 456 / 425 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | approx | 454 / 424 | 454 / 424 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | IBP+el | 431 / 410 | 431 / 410 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | beta(i) | 462 / 430 | 462 / 430 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | PWA4 | 442 / 415 | 439 / 412 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | IBP | 425 / 407 | 425 / 407 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | CROWN | 452 / 424 | 452 / 424 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | CR.best | 455 / 426 | 455 / 426 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | alpha | 458 / 428 | 458 / 428 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | beta(ii) | None / None | 462 / 430 | 462 / 430 |
| UCI x3 | cubic | 480 | 442 | PWA4opt | None / None | 426 / 397 | 462 / 430 |
| MNIST | pwl | 200 | 200 | approx | 57 / 57 | 57 / 57 | 57 / 57 |
| MNIST | pwl | 200 | 200 | IBP+el | 57 / 57 | 57 / 57 | 57 / 57 |
| MNIST | pwl | 200 | 200 | beta(i) | 57 / 57 | 57 / 57 | 57 / 57 |
| MNIST | pwl | 200 | 200 | IBP | 35 / 35 | 35 / 35 | 57 / 57 |
| MNIST | pwl | 200 | 200 | CROWN | 57 / 57 | 57 / 57 | 57 / 57 |
| MNIST | pwl | 200 | 200 | CR.best | 57 / 57 | 57 / 57 | 57 / 57 |
| MNIST | pwl | 200 | 200 | alpha | 57 / 57 | 57 / 57 | 57 / 57 |
| MNIST | pwl | 200 | 200 | beta(ii) | None / None | 57 / 57 | 57 / 57 |
| MNIST | cubic | 200 | 200 | approx | 129 / 129 | 129 / 129 | 130 / 130 |
| MNIST | cubic | 200 | 200 | IBP+el | 130 / 130 | 130 / 130 | 130 / 130 |
| MNIST | cubic | 200 | 200 | beta(i) | 130 / 130 | 130 / 130 | 130 / 130 |
| MNIST | cubic | 200 | 200 | IBP | 99 / 99 | 99 / 99 | 130 / 130 |
| MNIST | cubic | 200 | 200 | CROWN | 128 / 128 | 128 / 128 | 130 / 130 |
| MNIST | cubic | 200 | 200 | CR.best | 129 / 129 | 129 / 129 | 130 / 130 |
| MNIST | cubic | 200 | 200 | alpha | 130 / 130 | 130 / 130 | 130 / 130 |
| MNIST | cubic | 200 | 200 | beta(ii) | None / None | 130 / 130 | 130 / 130 |
| Fashion-MNIST | cubic | 200 | 200 | approx | 98 / 98 | 98 / 98 | 98 / 98 |
| Fashion-MNIST | cubic | 200 | 200 | IBP+el | 98 / 98 | 98 / 98 | 98 / 98 |
| Fashion-MNIST | cubic | 200 | 200 | beta(i) | 98 / 98 | 98 / 98 | 98 / 98 |
| Fashion-MNIST | cubic | 200 | 200 | IBP | 84 / 84 | 84 / 84 | 98 / 98 |
| Fashion-MNIST | cubic | 200 | 200 | CROWN | 98 / 98 | 98 / 98 | 98 / 98 |
| Fashion-MNIST | cubic | 200 | 200 | CR.best | 98 / 98 | 98 / 98 | 98 / 98 |
| Fashion-MNIST | cubic | 200 | 200 | alpha | 98 / 98 | 98 / 98 | 98 / 98 |
| Fashion-MNIST | cubic | 200 | 200 | beta(ii) | None / None | 98 / 98 | 98 / 98 |
| MNIST, depth 2 | cubic | 50 | 50 | approx | 47 / 47 | 47 / 47 | 47 / 47 |
| MNIST, depth 2 | cubic | 50 | 50 | IBP+el | 44 / 44 | 44 / 44 | 47 / 47 |
| MNIST, depth 2 | cubic | 50 | 50 | beta(i) | 47 / 47 | 0 / 0 | 47 / 47 |
| MNIST, depth 2 | cubic | 50 | 50 | IBP | 38 / 38 | 38 / 38 | 47 / 47 |
| MNIST, depth 2 | cubic | 50 | 50 | CROWN | 47 / 47 | 47 / 47 | 47 / 47 |
| MNIST, depth 2 | cubic | 50 | 50 | CR.best | 47 / 47 | 47 / 47 | 47 / 47 |
| MNIST, depth 2 | cubic | 50 | 50 | alpha | 47 / 47 | 0 / 0 | 47 / 47 |
| MNIST, depth 2 | cubic | 50 | 50 | beta(ii) | None / None | 47 / 47 | 47 / 47 |

## Checks (registered before the run)

- **C1 budget: PASS** `{"n_over_scored": 0, "n_late_kill": 0, "max_kill_late": 0.09709940000902861, "n_killed": 290, "examples": []}`
- **C2 reproduction: PASS** `{"n_verdicts_compared": 54154, "n_verdict_diffs": 3, "n_verdict_diffs_deterministic": 0, "n_bounds_compared": 52042, "n_bound_diffs": 0, "n_bound_diffs_deterministic": 0, "verdict_diffs": [{"instance": "drybean-cubic", "qid": "p12@0.01", "member": "relu-star", "s": 4, "e20": "TIMEOUT", "published": "ROBUST", "pub_secs": 20.515983199933544, "pub_timed_out": null, "e20_own": 21.795873999944888, "e20_internal": null}, {"instance": "drybean-cubic", "qid": "p16@0.01", "member": "relu-star", "s": 4, "e20": "TIMEOUT", "published": "ROBUST", "pub_secs": 23.274923000019044, "pub_timed_out": null, "e20_own": 12.963949299999513, "e20_internal": null}, {"instance": "drybean-cubic", "qid": "p34@0.02", "member": "relu-star", "s": 4, "e20": "TIMEOUT", "published": "ROBUST", "pub_secs": 36.0091394999763, "pub_timed_out": null, "e20_own": 20.872234000009485, "e20_internal": null}], "bound_diffs_by_member`
- **C3 soundness: FAIL** `{"n_bounds": 58686, "n_unsound": 1, "unsound": [{"instance": "cs3-lv-pwl", "qid": "R2-3", "member": "exact-milp", "s": null, "cert": [0.05008759900510462, 0.15165309585956654], "samp": [0.05015538271534514, 0.1516531962090375]}]}`
- **C4 counterexamples: PASS** `{"n_falsified": 8866, "n_unconfirmed": 0, "examples": []}`
- **C5 consistency: PASS** `{"n_conflicts": 0, "examples": []}`
- **C6 workers: PASS** `{"n_worker_starts": 327, "one_thread_each": true, "max_workers_seen_by_sampler": 8, "run_workers": [8, 3, 8]}`
- **C7 amortised: PASS** `{"violations": []}`
- **C8 certified accuracy: PASS** `{"violations": []}`
- **C9 coverage: PASS** `{"n_planned": 61946, "n_scored": 61946, "n_missing": 0, "missing_by_phase": {}, "n_error": 0, "errors": []}`
- **C10 machine load: PASS** `{"n_samples": 379, "frac_samples_foreign": 1.0, "note": "informational: foreign processes are disclosed"}`

## Machine load and compute

load: `{"n_samples": 379, "first": "2026-11-06T10:50:46", "last": "2026-11-10T15:25:20", "cpu_percent_mean": 77.77203166226913, "cpu_percent_max": 99.2, "cpu_percent_median": 80.8, "load_cores_mean": 18.66754617414248, "foreign_python_mean": 6.2928759894459105, "foreign_python_max": 12, "frac_samples_with_foreign": 1.0, "e20_workers_max": 8, "e20_workers_mean": 7.981530343007916, "foreign_cmd_top": [["<other process>", 379], ["e23_depth.py run --workers 6", 189], ["e22_validate.py big --workers 3", 189], ["python.exe experiments/e23_train.py mnist --arms cubic,pwl -", 119], ["e24_genbab.py run --methods nat-alpha,nat-beta,gb-gen-c,gb-b", 114], ["python.exe experiments/e22_validate.py run --workers 3", 91], ["python.exe -u experiments/e21_pwa_opt.py --stage e10", 74], ["python.exe -W ignore experiments/e23_validate.py 1", 63]]}`

compute: `{"wall_secs_runs": 7136.907025100081, "n_runs": 3, "core_secs_methods": 72597.25560601207, "core_secs_prefixes": 16672.084055100684, "core_secs_total": 89269.33966111275, "n_worker_starts": 327, "worker_import_secs_median": {"native": 1.505344899953343, "relu": 3.503860800061375}, "worker_warmup_secs_median": {"native": 1.1725810000207275, "relu": 0.3178930999711156}, "n_rows": 61946, "n_scored": 61946, "n_killed": 290}`

depth-2 literal conversion seconds per s: `{'1': 530.9035351999337, '4': 560.5803152000299}`

