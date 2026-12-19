# E23 -- depth scaling: native vs converted verification of deep KANs

Written 2026-11-11 12:57:00; 22572 rows.  `experiments/e23_depth.py` (driver), `experiments/crown_deep.py` (deep CROWN / alpha-CROWN / beta-CROWN members), `experiments/e23_train.py` (training), `experiments/e23_export.py` (release files), `experiments/e23_validate.py` (member validation).

Budget: hard **60 s end-to-end** per (query, member), enforced by the parent process (network load, conversion, initialisation, the member's own attack and verification all inside the window; a worker over the limit is killed).  TIMEOUT = not proved.  Every process uses one thread.

## Networks

| instance | widths | params | arm | held-out | queries |
|---|---|---|---|---|---|
| lorenz-e23-d2-cubic | [3, 16, 3] | 864 | cubic | rel. RMSE 0.0081, 0.0092, 0.0102 | 64 |
| lorenz-e23-d3-cubic | [3, 8, 8, 3] | 1,008 | cubic | rel. RMSE 0.0071, 0.0118, 0.0098 | 64 |
| lorenz-e23-d4-cubic | [3, 8, 8, 8, 3] | 1,584 | cubic | rel. RMSE 0.0158, 0.0173, 0.0185 | 64 |
| lorenz-e23-d2-pwl | [3, 16, 3] | 864 | pwl | rel. RMSE 0.0014, 0.0191, 0.0220 | 64 |
| lorenz-e23-d3-pwl | [3, 8, 8, 3] | 1,008 | pwl | rel. RMSE 0.0082, 0.0381, 0.0309 | 64 |
| lorenz-e23-d4-pwl | [3, 8, 8, 8, 3] | 1,584 | pwl | rel. RMSE 0.0165, 0.0462, 0.0383 | 64 |
| cartpole-e23-d2-cubic | [4, 16, 1] | 720 | cubic | rel. RMSE 0.0074 | 162 |
| cartpole-e23-d3-cubic | [4, 8, 8, 1] | 936 | cubic | rel. RMSE 0.0071 | 162 |
| cartpole-e23-d4-cubic | [4, 8, 8, 8, 1] | 1,512 | cubic | rel. RMSE 0.0050 | 162 |
| cartpole-e23-d2-pwl | [4, 16, 1] | 720 | pwl | rel. RMSE 0.0107 | 162 |
| cartpole-e23-d3-pwl | [4, 8, 8, 1] | 936 | pwl | rel. RMSE 0.0052 | 162 |
| cartpole-e23-d4-pwl | [4, 8, 8, 8, 1] | 1,512 | pwl | rel. RMSE 0.0062 | 162 |
| mnist-e23-d2-cubic | [784, 32, 10] | 228,672 | cubic | acc 0.9598 | 100 |
| mnist-e23-d3-cubic | [784, 32, 16, 10] | 231,840 | cubic | acc 0.9334 | 100 |
| mnist-e23-d4-cubic | [784, 32, 32, 16, 10] | 241,056 | cubic | acc 0.9395 | 100 |
| mnist-e23-d2-pwl | [784, 32, 10] | 152,448 | pwl | acc 0.9297 | 100 |
| mnist-e23-d3-pwl | [784, 32, 16, 10] | 154,560 | pwl | acc 0.9385 | 100 |
| mnist-e23-d4-pwl | [784, 32, 32, 16, 10] | 160,704 | pwl | acc 0.9347 | 100 |

## Soundness gates (registered before the run)

* **G1_certified_le_attained**: PASS -- every certified slack <= attained slack + 1e-7 (attained: heavy attack / samples+PGD, and every re-executed counterexample).  n_checked=15656, n_fail=0, fails=[]
* **G2_no_proof_with_counterexample**: PASS -- no PROVED row on a query with a re-executed counterexample.  n_proved=6134, n_cex_queries=147, n_fail=0, fails=[]
* **G3_falsified_reexecuted**: PASS -- every FALSIFIED row carries a re-executed violation (own candidate or the attack's).  n_falsified=1348, n_fail=0
* **G4_pwl_le_exact**: PASS -- degree-1 no-base nets: every native certified slack <= the exact star slack + 1e-7 (where star-exact finished untruncated).  n_checked=959, n_exact=123, n_fail=0, fails=[]
* **G5_alpha_ge_crown_info**: info -- alpha / alpha-int certified slack >= crown - 1e-6 (informational: both start from the same chord).  n_worse=3, worst=[('mnist-e23-d3-cubic', 'p16@0.00784313725490196', 'alpha-int', -0.045823485810821296), ('mnist-e23-d3-cubic', 'p33@0.00392156862745098', 'alpha-int', -0.006887179382463415), ('mnist-e23-d3-cubic', 'p16@0.00392156862745098', 'alpha-int', -0.003817279933642226)]
* **G6_no_errors**: **FAIL** -- no member raised (ERROR rows).  n_error=174, first=[('mnist-e23-d4-cubic', 'p0@0.00392156862745098', 'star-approx', 'TimeoutError: LPStar: deadline in intermediate bounds'), ('mnist-e23-d4-cubic', 'p0@0.00784313725490196', 'star-approx', 'TimeoutError: LPStar: deadline in intermediate bounds'), ('mnist-e23-d4-cubic', 'p1@0.00392156862745098', 'star-approx', 'TimeoutError: LPStar: deadline in intermediate bounds'), ('mnist-e23-d4-cubic', 'p1@0.00784313725490196', 'star-approx', 'TimeoutError: LPStar: deadline in intermediate bounds'), ('mnist-e23-d4-cubic', 'p2@0.00392156862745098', 'star-approx', 'TimeoutError: LPStar: deadline in intermediate bounds')]

## MNIST

Cell: proved / ceiling (timeouts); median end-to-end s; median gap = attained - certified slack (bound members).


### cubic

| member | D=2 | D=3 | D=4 |
|---|---|---|---|
| ibp | 67/100 (0); 22.9 s; 5.44 | 0/95 (0); 28.0 s; 362 | 0/94 (0); 29.0 s; 290 |
| ibp-elide | 91/100 (0); 23.5 s; 3.03 | 0/95 (0); 27.9 s; 300 | 0/94 (0); 28.8 s; 192 |
| crown | 99/100 (0); 22.7 s; 0.196 | 52/95 (0); 27.9 s; 6.94 | 84/94 (0); 29.0 s; 1.64 |
| alpha | 99/100 (0); 20.1 s; 0.185 | 55/95 (0); 30.4 s; 6.88 | 84/94 (0); 37.4 s; 1.64 |
| alpha-int | 99/100 (0); 21.5 s; 0.185 | 55/95 (0); 31.4 s; 6.85 | 66/94 (22); 57.6 s; 1.77 |
| bab | 100/100 (0); 24.1 s; 0.185 | 92/95 (0); 33.8 s; 5.12 | 89/94 (0); 40.4 s; 1.41 |
| star-approx | 98/100 (1); 49.4 s; 0.272 | 6/95 (16); 58.6 s; 7.66 | 0/94 (0); 58.4 s; -- |
| lirpa-alpha@4 | 99/100 (0); 40.6 s; 0.308 | 49/95 (0); 44.7 s; 7.32 | 10/94 (0); 42.8 s; 23.3 |
| abcrown@1 | 99/100 (0); 36.1 s; -- | 52/95 (0); 47.2 s; -- | 8/94 (0); 47.5 s; -- |
| abcrown@4 | 99/100 (0); 38.3 s; -- | 55/95 (0); 47.9 s; -- | 10/94 (0); 48.0 s; -- |

(cell = proved/ceiling (timeouts); median s; median gap)

### pwl

| member | D=2 | D=3 | D=4 |
|---|---|---|---|
| ibp | 3/65 (0); 0.1 s; 8.16 | 0/77 (0); 0.3 s; 33.9 | 0/65 (0); 0.6 s; 768 |
| ibp-elide | 10/65 (0); 0.2 s; 6.12 | 0/77 (0); 0.3 s; 25.6 | 0/65 (0); 0.7 s; 428 |
| crown | 38/65 (0); 0.2 s; 2.35 | 6/77 (0); 0.3 s; 12.2 | 0/65 (0); 0.7 s; 456 |
| alpha | 39/65 (0); 0.2 s; 2.11 | 19/77 (0); 2.0 s; 9.76 | 0/65 (0); 6.4 s; 205 |
| alpha-int | 39/65 (0); 0.2 s; 2.11 | 23/77 (0); 2.4 s; 8.71 | 0/65 (0); 17.8 s; 149 |
| bab | 63/65 (0); 1.2 s; 1.52 | 38/77 (0); 5.8 s; 6.25 | 0/65 (0); 58.2 s; 87.6 |
| star-approx | 31/65 (0); 13.3 s; 3.29 | 4/77 (0); 19.7 s; 13.6 | 0/65 (0); 26.1 s; 267 |
| lirpa-alpha@exact | 40/65 (0); 11.8 s; 2.79 | 37/77 (0); 20.1 s; 6.33 | 13/65 (0); 24.0 s; 35.9 |
| abcrown@exact | 63/65 (2); 27.9 s; -- | 42/77 (35); 32.5 s; -- | 26/65 (40); 44.1 s; -- |

(cell = proved/ceiling (timeouts); median s; median gap)

## cart-pole controller

Cell: proved / ceiling (timeouts); median end-to-end s; median gap = attained - certified slack (bound members).


### cubic

| member | D=2 | D=3 | D=4 |
|---|---|---|---|
| ibp | 16/161 (0); 0.1 s; 2.34 | 23/157 (0); 0.1 s; 1.49 | 9/160 (0); 0.1 s; 3.19 |
| ibp-elide | 16/161 (0); 0.1 s; 2.34 | 23/157 (0); 0.1 s; 1.49 | 9/160 (0); 0.1 s; 3.19 |
| crown | 46/161 (0); 0.1 s; 2.19 | 29/157 (0); 0.1 s; 3.13 | 9/160 (0); 0.1 s; 5.48 |
| alpha | 115/161 (0); 0.2 s; 0.357 | 97/157 (0); 0.2 s; 0.733 | 15/160 (0); 0.3 s; 2.01 |
| alpha-int | 115/161 (0); 0.2 s; 0.357 | 113/157 (0); 0.6 s; 0.515 | 43/160 (0); 1.2 s; 1.07 |
| bab | 161/161 (0); 0.3 s; 0.115 | 124/157 (0); 0.3 s; 0.311 | 57/160 (0); 58.0 s; 0.368 |
| star-approx | 69/161 (0); 0.1 s; 1 | 79/157 (0); 0.1 s; 0.947 | 20/160 (0); 0.2 s; 2.22 |
| star-hybrid | 0/161 (162); 60.0 s; -- | 0/157 (162); 60.0 s; -- | 0/160 (162); 60.0 s; -- |
| lirpa-alpha@4 | 125/161 (0); 0.7 s; 0.34 | 111/157 (0); 0.9 s; 0.54 | 19/160 (0); 1.4 s; 2.15 |
| abcrown@1 | 96/161 (0); 0.5 s; -- | 72/157 (0); 0.5 s; -- | 53/160 (0); 0.5 s; -- |
| abcrown@4 | 155/161 (0); 0.8 s; -- | 140/157 (0); 0.8 s; -- | 127/160 (0); 7.3 s; -- |

(cell = proved/ceiling (timeouts); median s; median gap)

Per property (proved / ceiling):

| member | D=2 C1 | D=2 C2 | D=3 C1 | D=3 C2 | D=4 C1 | D=4 C2 |
|---|---|---|---|---|---|---|
| ibp | 0/80 | 16/81 | 1/77 | 22/80 | 0/79 | 9/81 |
| ibp-elide | 0/80 | 16/81 | 1/77 | 22/80 | 0/79 | 9/81 |
| crown | 0/80 | 46/81 | 0/77 | 29/80 | 0/79 | 9/81 |
| alpha | 35/80 | 80/81 | 31/77 | 66/80 | 0/79 | 15/81 |
| alpha-int | 35/80 | 80/81 | 41/77 | 72/80 | 1/79 | 42/81 |
| bab | 80/80 | 81/81 | 48/77 | 76/80 | 0/79 | 57/81 |
| star-approx | 7/80 | 62/81 | 19/77 | 60/80 | 0/79 | 20/81 |
| star-hybrid | 0/80 | 0/81 | 0/77 | 0/80 | 0/79 | 0/81 |
| lirpa-alpha@4 | 44/80 | 81/81 | 41/77 | 70/80 | 0/79 | 19/81 |
| abcrown@1 | 18/80 | 78/81 | 11/77 | 61/80 | 0/79 | 53/81 |
| abcrown@4 | 74/80 | 81/81 | 62/77 | 78/80 | 50/79 | 77/81 |

### pwl

| member | D=2 | D=3 | D=4 |
|---|---|---|---|
| ibp | 9/161 (0); 0.0 s; 4.56 | 44/162 (0); 0.0 s; 0.59 | 9/158 (0); 0.0 s; 4.26 |
| ibp-elide | 9/161 (0); 0.1 s; 4.56 | 44/162 (0); 0.0 s; 0.59 | 9/158 (0); 0.1 s; 4.26 |
| crown | 13/161 (0); 0.1 s; 4.65 | 9/162 (0); 0.0 s; 2.37 | 9/158 (0); 0.1 s; 5.72 |
| alpha | 48/161 (0); 0.2 s; 1.68 | 87/162 (0); 0.2 s; 0.39 | 9/158 (0); 0.3 s; 4.09 |
| alpha-int | 48/161 (0); 0.2 s; 1.68 | 104/162 (0); 0.5 s; 0.38 | 9/158 (0); 1.2 s; 3.65 |
| bab | 161/161 (0); 1.2 s; 0.221 | 131/162 (0); 0.3 s; 0.354 | 9/158 (0); 58.0 s; 8.28 |
| star-approx | 16/161 (0); 0.1 s; 3.62 | 57/162 (0); 0.1 s; 0.538 | 9/158 (0); 0.2 s; 4.26 |
| star-hybrid | 0/161 (162); 60.0 s; -- | 0/162 (162); 60.0 s; -- | 0/158 (162); 60.0 s; -- |
| star-exact | 0/161 (162); 60.0 s; -- | 0/162 (162); 60.0 s; -- | 0/158 (162); 60.0 s; -- |
| lirpa-alpha@exact | 78/161 (0); 0.3 s; 0.341 | 0/162 (0); 0.5 s; 9.46 | 0/158 (0); 0.8 s; 1.22e+03 |
| abcrown@exact | 154/161 (0); 0.6 s; -- | 102/162 (0); 23.9 s; -- | 0/158 (0); 58.3 s; -- |

(cell = proved/ceiling (timeouts); median s; median gap)

Per property (proved / ceiling):

| member | D=2 C1 | D=2 C2 | D=3 C1 | D=3 C2 | D=4 C1 | D=4 C2 |
|---|---|---|---|---|---|---|
| ibp | 0/80 | 9/81 | 20/81 | 24/81 | 0/78 | 9/80 |
| ibp-elide | 0/80 | 9/81 | 20/81 | 24/81 | 0/78 | 9/80 |
| crown | 0/80 | 13/81 | 0/81 | 9/81 | 0/78 | 9/80 |
| alpha | 0/80 | 48/81 | 35/81 | 52/81 | 0/78 | 9/80 |
| alpha-int | 0/80 | 48/81 | 41/81 | 63/81 | 0/78 | 9/80 |
| bab | 80/80 | 81/81 | 54/81 | 77/81 | 0/78 | 9/80 |
| star-approx | 0/80 | 16/81 | 24/81 | 33/81 | 0/78 | 9/80 |
| star-hybrid | 0/80 | 0/81 | 0/81 | 0/81 | 0/78 | 0/80 |
| star-exact | 0/80 | 0/81 | 0/81 | 0/81 | 0/78 | 0/80 |
| lirpa-alpha@exact | 18/80 | 60/81 | 0/81 | 0/81 | 0/78 | 0/80 |
| abcrown@exact | 73/80 | 81/81 | 30/81 | 72/81 | 0/78 | 0/80 |

## Lorenz-63 KAN-ODE

Cell: proved / ceiling (timeouts); median end-to-end s; median gap = attained - certified slack (bound members).


### cubic

| member | D=2 | D=3 | D=4 |
|---|---|---|---|
| ibp | 0/64 (0); 0.1 s; 2.54 | 0/63 (0); 0.0 s; 5.04 | 0/63 (0); 0.1 s; 12.4 |
| ibp-elide | 0/64 (0); 0.1 s; 2.54 | 0/63 (0); 0.1 s; 5.04 | 0/63 (0); 0.1 s; 12.4 |
| crown | 0/64 (0); 0.1 s; 1.37 | 0/63 (0); 0.1 s; 1.91 | 0/63 (0); 0.1 s; 5.42 |
| alpha | 0/64 (0); 0.3 s; 0.653 | 0/63 (0); 0.3 s; 1.15 | 0/63 (0); 0.5 s; 3.99 |
| alpha-int | 0/64 (0); 0.3 s; 0.653 | 0/63 (0); 0.6 s; 0.96 | 0/63 (0); 1.3 s; 2.38 |
| bab | 64/64 (0); 2.9 s; 0.12 | 58/63 (0); 13.3 s; 0.121 | 2/63 (0); 58.1 s; 2.66 |
| star-approx | 0/64 (0); 0.1 s; 0.951 | 0/63 (0); 0.1 s; 1.41 | 0/63 (0); 0.3 s; 3.6 |
| star-hybrid | 3/64 (1); 22.4 s; 0.248 | 0/63 (7); 30.0 s; 0.28 | 0/63 (61); 60.0 s; 0.724 |
| lirpa-alpha@4 | 0/64 (0); 0.6 s; 0.681 | 0/63 (0); 0.9 s; 0.855 | 0/63 (0); 1.5 s; 2.13 |
| abcrown@1 | 0/64 (0); 0.4 s; -- | 0/63 (0); 0.3 s; -- | 0/63 (0); 0.4 s; -- |
| abcrown@4 | 22/64 (0); 0.5 s; -- | 4/63 (0); 0.5 s; -- | 0/63 (0); 0.8 s; -- |

(cell = proved/ceiling (timeouts); median s; median gap)

Per property (proved / ceiling):

| member | D=2 E1 | D=3 E1 | D=4 E1 |
|---|---|---|---|
| ibp | 0/64 | 0/63 | 0/63 |
| ibp-elide | 0/64 | 0/63 | 0/63 |
| crown | 0/64 | 0/63 | 0/63 |
| alpha | 0/64 | 0/63 | 0/63 |
| alpha-int | 0/64 | 0/63 | 0/63 |
| bab | 64/64 | 58/63 | 2/63 |
| star-approx | 0/64 | 0/63 | 0/63 |
| star-hybrid | 3/64 | 0/63 | 0/63 |
| lirpa-alpha@4 | 0/64 | 0/63 | 0/63 |
| abcrown@1 | 0/64 | 0/63 | 0/63 |
| abcrown@4 | 22/64 | 4/63 | 0/63 |

### pwl

| member | D=2 | D=3 | D=4 |
|---|---|---|---|
| ibp | 0/61 (0); 0.0 s; 3.18 | 0/56 (0); 0.0 s; 6.4 | 0/47 (0); 0.1 s; 14.1 |
| ibp-elide | 0/61 (0); 0.1 s; 3.18 | 0/56 (0); 0.0 s; 6.4 | 0/47 (0); 0.1 s; 14.1 |
| crown | 0/61 (0); 0.1 s; 2.41 | 0/56 (0); 0.0 s; 3.14 | 0/47 (0); 0.1 s; 11.8 |
| alpha | 0/61 (0); 0.2 s; 1.05 | 0/56 (0); 0.3 s; 2.01 | 0/47 (0); 0.5 s; 8.29 |
| alpha-int | 0/61 (0); 0.2 s; 1.05 | 0/56 (0); 0.5 s; 1.6 | 0/47 (0); 1.4 s; 4.5 |
| bab | 61/61 (0); 1.8 s; 0.0842 | 50/56 (0); 12.5 s; 0.081 | 0/47 (0); 58.1 s; 7.23 |
| star-approx | 0/61 (0); 0.1 s; 1.59 | 0/56 (0); 0.1 s; 2.29 | 0/47 (0); 0.2 s; 7.43 |
| star-hybrid | 16/61 (47); 60.0 s; 1.78e-15 | 56/56 (0); 13.9 s; 1.78e-15 | 28/47 (24); 51.2 s; 1.78e-15 |
| star-exact | 18/61 (45); 60.0 s; 1.78e-15 | 56/56 (0); 13.7 s; 1.78e-15 | 28/47 (24); 50.9 s; 1.78e-15 |
| lirpa-alpha@exact | 0/61 (0); 0.4 s; 0.781 | 0/56 (0); 0.5 s; 1.12 | 0/47 (0); 0.8 s; 2.14 |
| abcrown@exact | 61/61 (0); 4.1 s; -- | 53/56 (0); 4.0 s; -- | 40/47 (0); 8.7 s; -- |

(cell = proved/ceiling (timeouts); median s; median gap)

Per property (proved / ceiling):

| member | D=2 E1 | D=3 E1 | D=4 E1 |
|---|---|---|---|
| ibp | 0/61 | 0/56 | 0/47 |
| ibp-elide | 0/61 | 0/56 | 0/47 |
| crown | 0/61 | 0/56 | 0/47 |
| alpha | 0/61 | 0/56 | 0/47 |
| alpha-int | 0/61 | 0/56 | 0/47 |
| bab | 61/61 | 50/56 | 0/47 |
| star-approx | 0/61 | 0/56 | 0/47 |
| star-hybrid | 16/61 | 56/56 | 28/47 |
| star-exact | 18/61 | 56/56 | 28/47 |
| lirpa-alpha@exact | 0/61 | 0/56 | 0/47 |
| abcrown@exact | 61/61 | 53/56 | 40/47 |
