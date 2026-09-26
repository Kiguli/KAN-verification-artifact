# E5-CS2 -- `exp(sin(pi x) + y^2)`, the pykan hello-world

`e5_cs2_toy` - DESIGN.md Sec. 7 - claims Sec. 8.1, Sec. 8.2, Sec. 8.7 - measured in 440 s (budget 600 s)

The target is the regression toy the KAN paper and every pykan tutorial open with, `f(x, y) = exp(sin(pi x) + y^2)` on `[-1,1]^2`. The case record uses `x_center = 0`, `x_halfspan = 1`, so **normalised and physical input coordinates coincide** and every box quoted below is a box of the real domain. Targets are standardised for training (`mu = 1.879336`, `sd = 1.430356`); every certified bound in this file is converted back to physical units with `y = mu + sd * y_net`.

## Networks

| net | seed | train (std) | test (std) | train (raw) | test (raw) | params | test per seed 0/1/2 | train s | = DESIGN Sec. 1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cubic G=3 | 2 | 0.00881 | 0.00895 | 0.01260 | 0.01280 | 105 | 0.0103/0.0101/0.0089 | 45 | -- |
| cubic G=5 | 2 | 0.00486 | 0.00514 | 0.00694 | 0.00735 | 135 | 0.0057/0.0055/0.0051 | 57 | yes |
| cubic G=10 | 2 | 0.00379 | 0.00393 | 0.00542 | 0.00562 | 210 | 0.0040/0.0076/0.0039 | 65 | -- |
| pwl G=16 | 0 | 0.01153 | 0.01360 | 0.01649 | 0.01945 | 255 | 0.0136/0.3495/0.0194 | 43 | yes |

Raw units are standardised units times `sd = 1.43036`. The grid extension does what the pykan tutorial advertises: cubic test RMSE 0.00895 -> 0.00514 -> 0.00393 (standardised) as `G` goes 3 -> 5 -> 10, a factor 2.28 for a factor 2.0 in parameters. The degree-1 refit at `G=16` -- the net the *exact* mode needs -- costs 3.46x the held-out RMSE of the best cubic net with 1.21x the parameters. That trade is the price of exactness on this task; E7 quantifies it across all nine tasks.

Per-seed held-out RMSE is printed in full because the degree-1 arm is seed-sensitive: a B-spline edge has bounded support, so a hidden unit whose pre-activations drift off the grid receives no gradient, and the `silu` branch that would rescue it is exactly what this arm removes. `C.train_best` picks the best seed mechanically and the spread stays visible.

## Q1 -- certified global output enclosure

`[-1,1]^2` is covered by a 6x6 grid of sub-boxes of half-width 0.166667 (36 boxes; a partition up to shared faces, so their union *is* the domain and the union of the per-box certified hulls is a certified enclosure of the network over the whole domain). The analytic range of the **true** target is `[e^-1, e^2] = [0.36788, 7.38906]`: the range of `sin(pi x)` is `[-1,1]` and that of `y^2` is `[0,1]` on this domain, both attained (at `x = -0.5` and `x = +0.5` with `y = 0`, and at `|y| = 1`).

| configuration | certified hull (raw) | sampled hull (raw) | overshoot below | overshoot above | mean width ratio | max ratio | max abs fit error | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl G=16 / exact | [0.36205, 7.30488] | [0.36225, 7.29348] | 0.00583 | 0.00000 | 1.0013 | 1.0090 | 0.18786 | True |
| cubic G=3 / hybrid | [0.23630, 7.41484] | [0.37274, 7.32939] | 0.13158 | 0.02578 | 1.2682 | 2.9264 | 0.08185 | True |
| cubic G=3 / approx | [0.18520, 7.38384] | [0.37274, 7.32939] | 0.18268 | 0.00000 | 1.5477 | 4.8908 | 0.08185 | True |
| cubic G=5 / hybrid | [0.34104, 7.39384] | [0.37321, 7.36359] | 0.02684 | 0.00478 | 1.0702 | 1.5505 | 0.08388 | True |
| cubic G=5 / approx | [0.33687, 7.40643] | [0.37321, 7.36359] | 0.03101 | 0.01737 | 1.1261 | 1.7999 | 0.08388 | True |
| cubic G=10 / hybrid | [0.29363, 7.39970] | [0.36671, 7.34918] | 0.07425 | 0.01064 | 1.0934 | 1.9303 | 0.05288 | True |
| cubic G=10 / approx | [0.28156, 7.42290] | [0.36671, 7.34918] | 0.08632 | 0.03385 | 1.2049 | 2.3671 | 0.05288 | True |

`overshoot below` is `max(0, e^-1 - certified_hull_lo)` and `overshoot above` is `max(0, certified_hull_hi - e^2)`: how far the certified enclosure of the *network* sticks out of the analytic range of the *target*. It mixes two error sources, which the next table separates.

| configuration | attainable hull (samples U lattice) | fit term: attainable outside analytic | relaxation term: certified outside attainable | total overshoot | max abs fit error (201x201) | dense RMSE (raw) |
|---:|---:|---:|---:|---:|---:|---:|
| pwl G=16 / exact | [0.36209, 7.30478] | 0.00579 | 0.00010 | 0.00583 | 0.18786 | 0.01890 |
| cubic G=3 / hybrid | [0.37273, 7.33129] | 0.00000 | 0.13643 | 0.13158 | 0.08185 | 0.01174 |
| cubic G=3 / approx | [0.37273, 7.33129] | 0.00000 | 0.18753 | 0.18268 | 0.08185 | 0.01174 |
| cubic G=5 / hybrid | [0.37321, 7.36734] | 0.00000 | 0.03217 | 0.02684 | 0.08388 | 0.00664 |
| cubic G=5 / approx | [0.37321, 7.36734] | 0.00000 | 0.03909 | 0.03101 | 0.08388 | 0.00664 |
| cubic G=10 / hybrid | [0.36671, 7.35273] | 0.00117 | 0.07308 | 0.07425 | 0.05288 | 0.00523 |
| cubic G=10 / approx | [0.36671, 7.35273] | 0.00117 | 0.08515 | 0.08632 | 0.05288 | 0.00523 |

**Which term dominates -- and the answer is not the same for the two arms.** The *fit* term is how far the network's own attainable range leaves the analytic range of the target: pure approximation error, nothing to do with verification. The *relaxation* term is how much wider the certified hull is than the attainable one: pure verifier looseness. For `pwl G=16 / exact` the relaxation term is 0.00010 against a fit term of 0.00579 -- a factor 60. Exact reachability is exact (Theorem 1) and the dense lattice confirms it to five decimals, so essentially the whole overshoot is the network dipping below `e^-1`. For the cubic arms the story inverts: the network's attainable range sits *inside* the analytic range -- the fit undershoots the extremes rather than overshooting them -- so the fit term is exactly 0.00000 and **all** of the overshoot is relaxation: 0.03217 for `cubic G=5 / hybrid` against 0.03909 for `cubic G=5 / approx` on the same network. Note that pointwise fit error is much larger than either term (max |f_net - f| = 0.08388 for the degree-3 net at G=5, 0.18786 for the degree-1 net, both attained at the steep corner near `x = 0.5, y = 1`); it does not appear in the range because the property is about the image of the whole domain, not about any one point.

### The 36 sub-boxes (headline configurations)

| box (ix,iy) | x | y | exact certified (raw) | exact sampled (raw) | true f range | ratio exact | ratio hybrid | ratio approx | exact stars | s exact | s hybrid | s approx | sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (0,0) | [-1.000, -0.667] | [-1.000, -0.667] | [0.6632, 2.7367] | [0.6632, 2.7367] | [0.6560, 2.7183] | 1.0000 | 1.0110 | 1.0205 | 184 | 2.72 | 0.52 | 0.020 | yes |
| (0,1) | [-1.000, -0.667] | [-0.667, -0.333] | [0.4798, 1.5584] | [0.4798, 1.5584] | [0.4701, 1.5596] | 1.0000 | 1.0173 | 1.0352 | 153 | 1.92 | 0.26 | 0.021 | yes |
| (0,2) | [-1.000, -0.667] | [-0.333, -0.000] | [0.4215, 1.1206] | [0.4230, 1.1206] | [0.4206, 1.1175] | 1.0021 | 1.0342 | 1.0782 | 170 | 1.69 | 0.20 | 0.021 | yes |
| (0,3) | [-1.000, -0.667] | [-0.000, +0.333] | [0.4243, 1.0845] | [0.4243, 1.0845] | [0.4206, 1.1175] | 1.0000 | 1.0220 | 1.0736 | 152 | 1.49 | 0.22 | 0.022 | yes |
| (0,4) | [-1.000, -0.667] | [+0.333, +0.667] | [0.4834, 1.5714] | [0.4834, 1.5714] | [0.4701, 1.5596] | 1.0000 | 1.0135 | 1.0448 | 213 | 2.17 | 0.19 | 0.021 | yes |
| (0,5) | [-1.000, -0.667] | [+0.667, +1.000] | [0.6585, 2.7336] | [0.6585, 2.7336] | [0.6560, 2.7183] | 1.0000 | 1.0057 | 1.0122 | 293 | 3.87 | 0.31 | 0.021 | yes |
| (1,0) | [-0.667, -0.333] | [-1.000, -0.667] | [0.5759, 1.1571] | [0.5773, 1.1571] | [0.5738, 1.1434] | 1.0024 | 1.0457 | 1.2575 | 234 | 3.26 | 0.27 | 0.021 | yes |
| (1,1) | [-0.667, -0.333] | [-0.667, -0.333] | [0.4123, 0.6635] | [0.4137, 0.6635] | [0.4111, 0.6560] | 1.0058 | 1.2880 | 1.4064 | 205 | 2.48 | 0.20 | 0.023 | yes |
| (1,2) | [-0.667, -0.333] | [-0.333, -0.000] | [0.3620, 0.4798] | [0.3622, 0.4798] | [0.3679, 0.4701] | 1.0017 | 1.5505 | 1.7999 | 211 | 1.87 | 0.26 | 0.021 | yes |
| (1,3) | [-0.667, -0.333] | [-0.000, +0.333] | [0.3692, 0.4834] | [0.3695, 0.4834] | [0.3679, 0.4701] | 1.0019 | 1.5388 | 1.7540 | 201 | 1.91 | 0.15 | 0.020 | yes |
| (1,4) | [-0.667, -0.333] | [+0.333, +0.667] | [0.4158, 0.6599] | [0.4174, 0.6599] | [0.4111, 0.6560] | 1.0066 | 1.2790 | 1.4105 | 294 | 3.03 | 0.13 | 0.021 | yes |
| (1,5) | [-0.667, -0.333] | [+0.667, +1.000] | [0.5775, 1.1677] | [0.5788, 1.1677] | [0.5738, 1.1434] | 1.0023 | 1.0694 | 1.2546 | 381 | 4.39 | 0.24 | 0.021 | yes |
| (2,0) | [-0.333, -0.000] | [-1.000, -0.667] | [0.6635, 2.7485] | [0.6635, 2.7485] | [0.6560, 2.7183] | 1.0000 | 1.0034 | 1.0482 | 298 | 3.31 | 0.63 | 0.020 | yes |
| (2,1) | [-0.333, -0.000] | [-0.667, -0.333] | [0.4704, 1.5639] | [0.4704, 1.5639] | [0.4701, 1.5596] | 1.0000 | 1.0364 | 1.0449 | 215 | 2.46 | 0.20 | 0.020 | yes |
| (2,2) | [-0.333, -0.000] | [-0.333, -0.000] | [0.4074, 1.1229] | [0.4076, 1.1229] | [0.4206, 1.1175] | 1.0003 | 1.0241 | 1.0677 | 206 | 1.77 | 0.17 | 0.021 | yes |
| (2,3) | [-0.333, -0.000] | [-0.000, +0.333] | [0.4161, 1.1181] | [0.4161, 1.1181] | [0.4206, 1.1175] | 1.0000 | 1.0188 | 1.0842 | 211 | 1.67 | 0.31 | 0.020 | yes |
| (2,4) | [-0.333, -0.000] | [+0.333, +0.667] | [0.4711, 1.5484] | [0.4711, 1.5484] | [0.4701, 1.5596] | 1.0000 | 1.0222 | 1.0591 | 213 | 2.41 | 0.23 | 0.021 | yes |
| (2,5) | [-0.333, -0.000] | [+0.667, +1.000] | [0.6599, 2.7436] | [0.6599, 2.7436] | [0.6560, 2.7183] | 1.0000 | 1.0106 | 1.0514 | 364 | 3.52 | 0.40 | 0.019 | yes |
| (3,0) | [-0.000, +0.333] | [-1.000, -0.667] | [1.5639, 6.4450] | [1.5639, 6.4450] | [1.5596, 6.4626] | 1.0000 | 1.0009 | 1.0111 | 456 | 6.05 | 0.31 | 0.022 | yes |
| (3,1) | [-0.000, +0.333] | [-0.667, -0.333] | [1.1229, 3.6811] | [1.1229, 3.6811] | [1.1175, 3.7079] | 1.0000 | 1.0050 | 1.0269 | 356 | 3.78 | 0.33 | 0.021 | yes |
| (3,2) | [-0.000, +0.333] | [-0.333, -0.000] | [0.9859, 2.6647] | [0.9859, 2.6647] | [1.0000, 2.6568] | 1.0000 | 1.0141 | 1.0264 | 478 | 4.00 | 0.48 | 0.023 | yes |
| (3,3) | [-0.000, +0.333] | [-0.000, +0.333] | [0.9859, 2.6525] | [0.9859, 2.6525] | [1.0000, 2.6568] | 1.0000 | 1.0044 | 1.0304 | 396 | 2.87 | 0.32 | 0.020 | yes |
| (3,4) | [-0.000, +0.333] | [+0.333, +0.667] | [1.1181, 3.6989] | [1.1181, 3.6989] | [1.1175, 3.7079] | 1.0000 | 1.0086 | 1.0264 | 532 | 4.47 | 0.24 | 0.021 | yes |
| (3,5) | [-0.000, +0.333] | [+0.667, +1.000] | [1.5484, 6.4825] | [1.5484, 6.4825] | [1.5596, 6.4626] | 1.0000 | 1.0039 | 1.0112 | 610 | 7.87 | 0.36 | 0.022 | yes |
| (4,0) | [+0.333, +0.667] | [-1.000, -0.667] | [3.6811, 7.3049] | [3.6811, 7.2935] | [3.7079, 7.3891] | 1.0032 | 1.0541 | 1.1120 | 641 | 7.00 | 0.35 | 0.021 | yes |
| (4,1) | [+0.333, +0.667] | [-0.667, -0.333] | [2.6574, 4.2724] | [2.6574, 4.2676] | [2.6568, 4.2395] | 1.0030 | 1.0446 | 1.0900 | 528 | 4.36 | 0.26 | 0.022 | yes |
| (4,2) | [+0.333, +0.667] | [-0.333, -0.000] | [2.3502, 3.0560] | [2.3502, 3.0526] | [2.3774, 3.0377] | 1.0048 | 1.1262 | 1.1376 | 609 | 4.37 | 0.19 | 0.020 | yes |
| (4,3) | [+0.333, +0.667] | [-0.000, +0.333] | [2.3502, 3.0667] | [2.3502, 3.0603] | [2.3774, 3.0377] | 1.0090 | 1.0710 | 1.1310 | 538 | 3.82 | 0.27 | 0.020 | yes |
| (4,4) | [+0.333, +0.667] | [+0.333, +0.667] | [2.6525, 4.2474] | [2.6525, 4.2416] | [2.6568, 4.2395] | 1.0036 | 1.0475 | 1.1138 | 752 | 5.53 | 0.30 | 0.021 | yes |
| (4,5) | [+0.333, +0.667] | [+0.667, +1.000] | [3.6659, 7.2222] | [3.6659, 7.2167] | [3.7079, 7.3891] | 1.0016 | 1.0606 | 1.1188 | 1024 | 8.78 | 0.28 | 0.023 | yes |
| (5,0) | [+0.667, +1.000] | [-1.000, -0.667] | [1.5649, 6.4902] | [1.5649, 6.4902] | [1.5596, 6.4626] | 1.0000 | 1.0049 | 1.0113 | 505 | 4.51 | 0.45 | 0.021 | yes |
| (5,1) | [+0.667, +1.000] | [-0.667, -0.333] | [1.1329, 3.6821] | [1.1329, 3.6821] | [1.1175, 3.7079] | 1.0000 | 1.0076 | 1.0368 | 341 | 2.59 | 0.20 | 0.020 | yes |
| (5,2) | [+0.667, +1.000] | [-0.333, -0.000] | [1.0007, 2.6574] | [1.0007, 2.6574] | [1.0000, 2.6568] | 1.0000 | 1.0363 | 1.0514 | 388 | 2.83 | 0.47 | 0.023 | yes |
| (5,3) | [+0.667, +1.000] | [-0.000, +0.333] | [1.0007, 2.6829] | [1.0007, 2.6829] | [1.0000, 2.6568] | 1.0000 | 1.0253 | 1.0549 | 341 | 2.63 | 0.34 | 0.020 | yes |
| (5,4) | [+0.667, +1.000] | [+0.333, +0.667] | [1.1212, 3.6659] | [1.1212, 3.6659] | [1.1175, 3.7079] | 1.0000 | 1.0137 | 1.0307 | 380 | 3.07 | 0.24 | 0.022 | yes |
| (5,5) | [+0.667, +1.000] | [+0.667, +1.000] | [1.5701, 6.4667] | [1.5701, 6.4667] | [1.5596, 6.4626] | 1.0000 | 1.0072 | 1.0143 | 639 | 5.17 | 0.44 | 0.021 | yes |

## Q2 -- monotone slab ordering in `y`

The true `f` is strictly increasing in `y` for `y > 0`. The specified property fixes `x` to `[-0.2, 0.2]`, takes the slabs `y = [0.2 + 0.1j, 0.3 + 0.1j]` for `j = 0..7`, and asks for

> `certified_min(slab_{j+1}) >= certified_max(slab_j)`   for `j = 0..6`.

**What this would and would not establish.** It is a *sound sufficient condition for a monotone ordering across the ladder*: the entire image of one slab lying below the entire image of the next. It is **not** a pointwise claim that `df/dy > 0` anywhere. Proving that needs the derivative network, which is outside this paper's rules, and nothing below may be read as a derivative certificate.

### The specified ladder -- and why it is unprovable

| pair | true-f gap | cert gap exact | samp gap exact | cert gap hybrid | samp gap hybrid | cert gap approx | samp gap approx | verdict E/H/A |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 -> 1 | -1.3616 | -1.4118 | -1.4115 | -1.3723 | -1.3666 | -1.3852 | -1.3666 | N/N/N |
| 1 -> 2 | -1.4604 | -1.4137 | -1.4129 | -1.4673 | -1.4617 | -1.4814 | -1.4617 | N/N/N |
| 2 -> 3 | -1.5979 | -1.5861 | -1.5859 | -1.6053 | -1.5999 | -1.6193 | -1.5999 | N/N/N |
| 3 -> 4 | -1.7837 | -1.8228 | -1.8225 | -1.7980 | -1.7879 | -1.8098 | -1.7879 | N/N/N |
| 4 -> 5 | -2.0313 | -2.0906 | -2.0904 | -2.0445 | -2.0315 | -2.0609 | -2.0315 | N/N/N |
| 5 -> 6 | -2.3601 | -2.4658 | -2.4656 | -2.3687 | -2.3503 | -2.3915 | -2.3503 | N/N/N |
| 6 -> 7 | -2.7974 | -2.9074 | -2.9070 | -2.8089 | -2.7828 | -2.8316 | -2.7828 | N/N/N |

**The property is false for the target itself, so no sound verifier can prove it: this instance is a specification failure, not a verifier failure.** The arithmetic is closed-form and needs no network. Over `x` in `+/-0.2` the factor `exp(sin(pi x))` alone spans `exp(2 sin(0.2pi)) = 3.2400`, while consecutive slabs **touch**: `slab_j` ends at the same `y` where `slab_{j+1}` begins, so the `y^2` term contributes *exactly zero* separation at the comparison point -- `max(slab_j)` is attained at `(x = +0.2, y = 0.3 + 0.1j)` and `min(slab_{j+1})` at `(x = -0.2, y = 0.3 + 0.1j)`, the same `y`. The true-f gap is therefore negative at every rung (best rung -1.3616), and even the extreme comparison `min(slab_7) - max(slab_0)` is -0.7207. Measured: 21 of 21 configuration-rungs return `NOT PROVED`, the three configurations agree at every rung, and every certified gap sits below the corresponding sampled gap exactly as soundness requires (check C6).

### Q2b -- the diagnostic ladder (an addition, not a substitute)

Q2 as specified is run and reported above, unchanged. Because its verdict column carries no information about the verifier, the two geometric knobs behind the failure are swept separately: the width of the `x` slab, and whether consecutive rungs touch. Rungs marked `separated` are `y = [0.2 + 0.1j, 0.22 + 0.1j]`, leaving 0.08 of `y` between consecutive rungs; everything else -- the ladder anchors, the networks, the modes, the sampling -- is identical. The `rungs where the ordering is true of f` column says whether the property holds for the target at all; a rung where it does not can only ever read `NOT PROVED`.

| ladder (geometry / x half-width) | = spec | rungs | true of f | proved: exact | best cert gap | proved: hybrid | best cert gap | proved: approx | best cert gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| touching/xhalf=0.2 | yes | 7 | 0 | 0 | -1.4118 | 0 | -1.3723 | 0 | -1.3852 |
| touching/xhalf=0.02 |  | 7 | 0 | 0 | -0.1356 | 0 | -0.1415 | 0 | -0.1435 |
| touching/xhalf=0.005 |  | 7 | 0 | 0 | -0.0294 | 0 | -0.0362 | 0 | -0.0380 |
| separated/xhalf=0.2 |  | 7 | 0 | 0 | -1.3100 | 0 | -1.2926 | 0 | -1.2976 |
| separated/xhalf=0.02 |  | 7 | 1 | 1 | +0.0284 | 1 | +0.0276 | 1 | +0.0276 |
| separated/xhalf=0.005 |  | 7 | 7 | 7 | +0.2155 | 7 | +0.2245 | 7 | +0.2245 |

Per-rung detail for `separated/xhalf=0.005`, the ladder with the most provable rungs:

| pair | true-f gap | sampled gap (exact net) | cert gap exact | cert gap hybrid | cert gap approx | verdict E/H/A |
|---:|---:|---:|---:|---:|---:|---:|
| 0 -> 1 | +0.0109 | +0.0081 | +0.0081 | +0.0117 | +0.0117 | Y/Y/Y |
| 1 -> 2 | +0.0299 | +0.0264 | +0.0264 | +0.0338 | +0.0338 | Y/Y/Y |
| 2 -> 3 | +0.0522 | +0.0602 | +0.0602 | +0.0554 | +0.0554 | Y/Y/Y |
| 3 -> 4 | +0.0798 | +0.0762 | +0.0762 | +0.0793 | +0.0793 | Y/Y/Y |
| 4 -> 5 | +0.1149 | +0.1090 | +0.1090 | +0.1121 | +0.1121 | Y/Y/Y |
| 5 -> 6 | +0.1610 | +0.1680 | +0.1680 | +0.1597 | +0.1597 | Y/Y/Y |
| 6 -> 7 | +0.2229 | +0.2155 | +0.2155 | +0.2245 | +0.2245 | Y/Y/Y |

No rung has the three configurations disagreeing.

## Q3 -- exact vs hybrid head to head (the same 36 boxes)

| configuration | params | test RMSE (raw) | mean width ratio | max width ratio | mean certified width | mean s/box | total s | mean stars | max stars | all sound |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pwl G=16 / exact | 255 | 0.01945 | 1.0013 | 1.0090 | 1.8249 | 3.601 | 129.6 | 380.9 | 1024 | True |
| cubic G=3 / hybrid | 105 | 0.01280 | 1.2682 | 2.9264 | 2.0206 | 0.135 | 4.9 | 7.7 | 18 | True |
| cubic G=3 / approx | 105 | 0.01280 | 1.5477 | 4.8908 | 2.1991 | 0.021 | 0.7 | 1.0 | 1 | True |
| cubic G=5 / hybrid | 135 | 0.00735 | 1.0702 | 1.5505 | 1.8662 | 0.299 | 10.7 | 18.9 | 34 | True |
| cubic G=5 / approx | 135 | 0.00735 | 1.1261 | 1.7999 | 1.9204 | 0.021 | 0.8 | 1.0 | 1 | True |
| cubic G=10 / hybrid | 210 | 0.00562 | 1.0934 | 1.9303 | 1.8698 | 1.237 | 44.5 | 100.0 | 204 | True |
| cubic G=10 / approx | 210 | 0.00562 | 1.2049 | 2.3671 | 1.9892 | 0.021 | 0.8 | 1.0 | 1 | True |

The degree-1 refit verified in `mode='exact'` returns a mean width ratio of 1.0013 (max 1.0090): the certified interval *is* the reachable interval up to the sampling floor, which is Theorem 1 instantiated on this task. It costs 3.60 s/box against 0.30 s/box for hybrid on the degree-3 net (12.1x) and 0.021 s/box for approx (171x) -- and it needs a different network, at 3.46x the held-out error of the best cubic net. Hybrid buys most of the tightness for a fraction of the cost: mean ratio 1.0702 against 1.1261 for approx on the *same* network, i.e. it removes 44% of the excess width approx carries.

**The grid-extension sweep, read honestly.** Hybrid's mean width ratio across `G` = 3: 1.2682, 5: 1.0702, 10: 1.0934 and approx's 3: 1.5477, 5: 1.1261, 10: 1.2049. At **every** `G`, hybrid is tighter than approx on 100% of the 36 boxes (check C3) -- that comparison holds the network fixed and is the one Corollary 2 speaks to. The ratios are **not monotone in `G`** (1.0702 at `G=5` versus 1.0934 at `G=10`), and it would be wrong to read that as a failure of the h^2 law: each `G` is a *separately trained network* with different edge curvature and a different attainable width, so this sweep varies the function as well as the cell width, while Corollary 2 is a statement about one fixed function. E2 measures the law itself, on a fixed function, and gets the slope-2 behaviour. What the sweep does show unambiguously is the **cost** of splitting, which grows with `G` exactly as the branching factor predicts: hybrid seconds per box 0.135 -> 0.299 -> 1.237 and mean star counts 7.7 -> 18.9 -> 100.0, against a flat 1 star and 0.021 s for approx at every `G`.

## Soundness checks

- **C1** every box sound: **PASS** -- 396 boxes (252 Q1 + 144 Q2/Q2b slabs), 0 unsound.
- **C2** `pwl/exact` mean width ratio <= 1.05: **PASS** -- measured 1.0013 (max 1.0090).
- **C3** `cubic/hybrid` tighter than `cubic/approx` on >= 90% of boxes: **PASS** -- 100% at `G=5`; per grid `G=3` 100%, `G=5` 100%, `G=10` 100%.
- **C4** Q2 verdicts consistent across modes: **PASS** -- 8 rungs proved by all three, 0 rungs with a disagreement, 0 tightness inversions (approx proving what hybrid cannot on the same net).
- **C5** no `split_truncated`: **PASS** -- 0 truncated queries at `max_stars=200000`.
- **C6** certified ladder gap <= sampled gap, and no `PROVED` rung contradicted by samples: **PASS** -- 0 and 0 violations respectively.
- **C7** training reproduces the DESIGN.md Sec. 1 reference: **PASS** -- 2 rows checked (seed, train, test, params).
- **C8** union of certified hulls contains the network on a 201x201 lattice over the whole domain: **PASS** -- 0 violations (an independent floor: a different sample generator, and it checks the union, which is the number the paper quotes).

All checks pass: **True**.

## Reading the table

1. **The headline enclosure, and it is tight where exactness is available.** Over the 36-box cover of `[-1,1]^2` the exact configuration certifies `[0.36205, 7.30488]` against an attainable `[0.36209, 7.30478]` and the analytic `[0.36788, 7.38906]`. The certified hull exceeds the attainable one by 0.00010 -- five decimal places of agreement, which is Theorem 1 showing up as a measurement -- so the verifier contributes essentially nothing to the 0.00583 by which the enclosure leaves the analytic range.

2. **The two arms fail differently, and the decomposition says so.** For the exact arm the overshoot is 0.00579 of fit against 0.00010 of relaxation: the degree-1 network really does dip below `e^-1`. For the cubic arms the attainable range sits *inside* the analytic one, so the fit term is exactly 0 and the whole overshoot is relaxation (0.03217 hybrid, 0.03909 approx at `G=5`). Pointwise fit error is larger than both (max |f_net - f| = 0.18786 degree-1, 0.08388 degree-3 at `G=5`, 0.05288 at `G=10`) and is invisible in the range: a paper that quoted the certified hull against the analytic range without this split would be attributing approximation error to the verifier, or the reverse.

3. **Hybrid is most of exactness for a fraction of the cost.** On the same degree-3 net, hybrid's mean width ratio is 1.0702 against approx's 1.1261 -- it removes 44% of approx's excess width -- at 14x the cost. Exact on the degree-1 refit reaches 1.0013 at 171x the cost of approx and with a different, 3.5x-less-accurate network. Both facts belong in the same sentence.

4. **The monotonicity slot is a negative result with a clean cause.** The specified ladder holds for the target function at 0 of 7 rungs, so its `NOT PROVED` column says nothing about kanverify: touching slabs give the `y^2` term zero room at the comparison point while the `x` window contributes a factor 3.24. Shrinking the `x` window alone does not rescue it -- the certified gaps converge to the true-f gaps and stay negative -- but separating the rungs does: on `separated/xhalf=0.005` all 7 of 7 rungs are proved by every configuration, with certified gaps within ~0.003 of the true-f gaps, and the intermediate ladder `separated/xhalf=0.02` proves exactly the one rung where the ordering is true. That transition is the measurement the slot was meant to produce.

**Honest caveats.** (i) The sampled ranges are floors from 4000 uniform samples plus the box corners (seed 3); the true reachable range can only be wider, so every width ratio here is an *over*-estimate of looseness and `sound=True` is a necessary, not a sufficient, condition. (ii) Seconds are wall-clock on this machine and are the only non-deterministic field in the JSON; they were recorded while sibling experiment scripts were running on the same box, so read them as an upper bound on per-query cost and compare ratios rather than absolute values. (iii) The exact arm is a different network from the hybrid/approx arms -- degree 1, no `silu`, `G=16` -- so Q3 compares exactness *including* the accuracy cost of the refit, not a free tightening of one model. (iv) Q2b is an addition to DESIGN.md Sec. 7, not a substitution: Q2 is reported exactly as specified, and Q2b exists because that instance is unprovable for reasons that have nothing to do with the verifier.

**Figure `f6_cs2_toy`.** (a) certified interval width per sub-box, one 6x6 map per configuration on a shared sequential log scale. The scale spans a factor 47 because the *function* varies that much across the domain: the widest boxes are where `exp(sin(pi x) + y^2)` is steepest, near `x = 0.5, |y| = 1`, and the narrowest sit in the flat trough near `x = -0.5, y = 0`. The configuration-to-configuration difference is the factor ~1.0-1.5 quoted as `mean ratio` under each panel; the panels deliberately share one scale, so the reader sees that *where* a KAN is expensive to enclose is set mostly by the function and only secondarily by the mode. (b) the Q2 ladder as specified: consecutive slabs overlap, so no rung is provable -- and none is true of the target either. (c) the Q2b diagnostic ladder -- same machinery, same networks, a geometry in which the ordering is true -- every rung proved by every configuration, the certified brackets sitting just outside the sampled ranges and the true-f band.

Figure: `results/figures/f6_cs2_toy.pdf` / `.png`.
