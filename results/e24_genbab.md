# E24: GenBaB vs the native KAN members (degree 3 + SiLU)

Rendered 2026-11-11 13:13:49. Coverage: 7052 rows, main runs 2152/2152 (complete); audit 538 queries; rerun 112 rows; gates present.

Per method rows / planned: `nat-alpha` 538/538, `nat-beta` 538/538, `gb-gen-c` 538/538, `gb-gen-1` 490/538, `gb-bs` 538/538, `gb-bs-knot` 490/538, `gb-bs-opt` 490/538, `gb-bs-op` 490/538, `gb-bs-comb` 490/538, `gb-bs-nocap` 490/538, `gb-bs-tuned` 490/538, `gb-bs-nat` 490/538, `gb-bs-insplit` 490/490, `gb-bs-lip1` 490/490.

60 s end-to-end per (query, method), fresh process, killed from outside; over-limit = TIMEOUT = not proved. Ceiling = queries minus those with a re-executed counterexample from any E24 method, the shared attack, the sampler, or the E15/E19 recorded results (computed over every planned query, run or not).

## Proved (cells: proved [rows/planned]) against the ceiling

| instance / group | # | ceiling | `nat-alpha` | `nat-beta` | `gb-gen-c` | `gb-bs` |
|---|---|---|---|---|---|---|
| e1-annulus-cubic | 40 | 30 | 29 [40/40] | 30 [40/40] | 14 [40/40] | 30 [40/40] |
| cs5-moons-cubic | 40 | 40 | 40 [40/40] | 40 [40/40] | 29 [40/40] | 40 [40/40] |
| cs5b-tab4-cubic | 40 | 40 | 40 [40/40] | 40 [40/40] | 39 [40/40] | 40 [40/40] |
| wdbc-cubic | 40 | 40 | 40 [40/40] | 40 [40/40] | 38 [40/40] | 40 [40/40] |
| magic-cubic | 40 | 35 | 35 [40/40] | 35 [40/40] | 5 [40/40] | 35 [40/40] |
| drybean-cubic | 40 | 39 | 39 [40/40] | 39 [40/40] | 11 [40/40] | 39 [40/40] |
| **robust small** | 240 | 224 | 223 [240/240] | 224 [240/240] | 136 [240/240] | 224 [240/240] |
| cs1-barrier-cubic | 65 | 65 | 65 [65/65] | 65 [65/65] | 64 [65/65] | 65 [65/65] |
| cs1-ctrl-cubic | 64 | 64 | 64 [64/64] | 64 [64/64] | 61 [64/64] | 64 [64/64] |
| cs2-toy-cubic | 36 | 36 | 0 [36/36] | 36 [36/36] | 0 [36/36] | 13 [36/36] |
| cs3-lv-cubic | 21 | 21 | 21 [21/21] | 21 [21/21] | 21 [21/21] | 21 [21/21] |
| cs4-feynman-cubic | 64 | 64 | 64 [64/64] | 64 [64/64] | 50 [64/64] | 64 [64/64] |
| **boxes** | 250 | 250 | 214 [250/250] | 250 [250/250] | 196 [250/250] | 227 [250/250] |
| mnist-d1-cubic | 16 | 12 | 12 [16/16] | 12 [16/16] | 8 [16/16] | 12 [16/16] |
| fashion-fckan-cubic | 16 | 9 | 9 [16/16] | 9 [16/16] | 7 [16/16] | 9 [16/16] |
| mnist-depth2-cubic | 16 | 16 | 0 [16/16] | 0 [16/16] | 7 [16/16] | 16 [16/16] |
| **784-input** | 48 | 37 | 21 [48/48] | 21 [48/48] | 22 [48/48] | 37 [48/48] |
| **all** | 538 | 511 | 458 [538/538] | 495 [538/538] | 354 [538/538] | 488 [538/538] |

## FALSIFIED / UNKNOWN / TIMEOUT / ERROR · median end-to-end s

| instance / group | `nat-alpha` | `nat-beta` | `gb-gen-c` | `gb-bs` |
|---|---|---|---|---|
| e1-annulus-cubic | 10/1/0/0 · 3.6 | 10/0/0/0 · 3.7 | 10/0/16/0 · 6.5 | 10/0/0/0 · 4.5 |
| cs5-moons-cubic | 0/0/0/0 · 3.6 | 0/0/0/0 · 3.6 | 0/0/11/0 · 6.6 | 0/0/0/0 · 4.3 |
| cs5b-tab4-cubic | 0/0/0/0 · 3.8 | 0/0/0/0 · 3.7 | 0/0/1/0 · 6.3 | 0/0/0/0 · 4.3 |
| wdbc-cubic | 0/0/0/0 · 4.9 | 0/0/0/0 · 4.8 | 0/0/2/0 · 7.7 | 0/0/0/0 · 5.5 |
| magic-cubic | 5/0/0/0 · 4.0 | 5/0/0/0 · 3.9 | 5/0/29/1 · 60.0 | 5/0/0/0 · 4.6 |
| drybean-cubic | 1/0/0/0 · 4.7 | 1/0/0/0 · 5.0 | 1/0/22/6 · 60.0 | 1/0/0/0 · 5.3 |
| **robust small** | 16/1/0/0 · 4.0 | 16/0/0/0 · 3.9 | 16/0/81/7 · 7.8 | 16/0/0/0 · 4.7 |
| cs1-barrier-cubic | 0/0/0/0 · 4.0 | 0/0/0/0 · 4.1 | 0/0/1/0 · 6.6 | 0/0/0/0 · 4.9 |
| cs1-ctrl-cubic | 0/0/0/0 · 4.8 | 0/0/0/0 · 5.0 | 0/0/2/1 · 7.8 | 0/0/0/0 · 5.8 |
| cs2-toy-cubic | 0/36/0/0 · 3.4 | 0/0/0/0 · 4.6 | 0/0/34/2 · 60.0 | 0/23/0/0 · 5.7 |
| cs3-lv-cubic | 0/0/0/0 · 4.0 | 0/0/0/0 · 4.1 | 0/0/0/0 · 6.7 | 0/0/0/0 · 4.8 |
| cs4-feynman-cubic | 0/0/0/0 · 4.6 | 0/0/0/0 · 4.6 | 0/0/13/1 · 8.4 | 0/0/0/0 · 5.4 |
| **boxes** | 0/36/0/0 · 4.2 | 0/0/0/0 · 4.4 | 0/0/50/4 · 7.8 | 0/23/0/0 · 5.3 |
| mnist-d1-cubic | 4/0/0/0 · 7.9 | 4/0/0/0 · 9.2 | 4/0/4/0 · 31.8 | 4/0/0/0 · 8.9 |
| fashion-fckan-cubic | 7/0/0/0 · 8.1 | 7/0/0/0 · 8.7 | 7/0/2/0 · 24.2 | 7/0/0/0 · 8.3 |
| mnist-depth2-cubic | 0/0/16/0 · 60.0 | 0/0/16/0 · 60.0 | 0/0/9/0 · 60.0 | 0/0/0/0 · 9.8 |
| **784-input** | 11/0/16/0 · 10.7 | 11/0/16/0 · 11.7 | 11/0/15/0 · 31.6 | 11/0/0/0 · 8.9 |
| **all** | 27/37/16/0 · 4.2 | 27/0/16/0 · 4.3 | 27/0/146/11 · 8.0 | 27/23/0/0 · 5.1 |

Other methods present (all instances): `gb-gen-1` proved 67 [490/538]; `gb-bs-knot` proved 449 [490/538]; `gb-bs-opt` proved 449 [490/538]; `gb-bs-op` proved 455 [490/538]; `gb-bs-comb` proved 452 [490/538]; `gb-bs-nocap` proved 456 [490/538]; `gb-bs-tuned` proved 458 [490/538]; `gb-bs-nat` proved 454 [490/538]; `gb-bs-insplit` proved 437 [490/490]; `gb-bs-lip1` proved 433 [490/490].

Notes: `gb-bs`: 0 unconfirmed counterexamples (counted UNKNOWN), 23 'all nodes are split', 0 internal BaB timeouts.

## Ablations (paired with `gb-bs` on the same queries)

| variant | rows/planned | paired | proved | proved `gb-bs` | Δ proved | gained / lost | TO | ERR | median s |
|---|---|---|---|---|---|---|---|---|---|
| `gb-bs-knot` | 490/538 | 490 | 449 | 451 | -2 | 1 / 3 | 0 | 0 | 6.0 |
| `gb-bs-opt` | 490/538 | 490 | 449 | 451 | -2 | 0 / 2 | 0 | 0 | 6.0 |
| `gb-bs-op` | 490/538 | 490 | 455 | 451 | +4 | 5 / 1 | 0 | 0 | 5.8 |
| `gb-bs-comb` | 490/538 | 490 | 452 | 451 | +1 | 1 / 0 | 0 | 0 | 5.9 |
| `gb-bs-nocap` | 490/538 | 490 | 456 | 451 | +5 | 5 / 0 | 10 | 0 | 5.9 |
| `gb-bs-tuned` | 490/538 | 490 | 458 | 451 | +7 | 8 / 1 | 14 | 0 | 5.9 |
| `gb-bs-nat` | 490/538 | 490 | 454 | 451 | +3 | 5 / 2 | 13 | 0 | 5.9 |
| `gb-gen-1` | 490/538 | 490 | 67 | 451 | -384 | 0 / 384 | 375 | 21 | 60.0 |
| `gb-bs-insplit` | 490/490 | 490 | 437 | 451 | -14 | 0 / 14 | 0 | 37 | 5.8 |
| `gb-bs-lip1` | 490/490 | 490 | 433 | 451 | -18 | 0 / 18 | 30 | 0 | 6.2 |

## Registered checks (verbatim results)

- **E24-a: PASS** [14/14 instances]
    - worst_rel_err: 2.882311044305234e-11
    - worst_right_tail_rel_err: 1.3148060398619408e-10
    - tol: 1e-09 * max(1, max|N_KAN|)
    - written: 2026-11-07 08:40:16
- **E24-b: PASS** [14/14 instances]
    - n_values_checked: 152889120
    - n_raw_violations_gt0: 5502
    - n_raw_violations_by_category: `{"inside": 5488, "straddling": 0, "beyond": 14}`
    - note_raw: values beyond a certified line by a positive amount below the tolerance (floating-point level; the c2 margin M2 h^2/8 has no rounding allowance and drops below the power-basis vs Cox-de Boor evaluation difference on very narrow intervals: interval widths go down to 1e-6 of the grid span)
    - worst_violation_normalised: `{"lower": 7.031784392844503e-17, "upper": 5.821192666616564e-17, "range_lo": 2.708864924895266e-17, "range_hi": 7.279453299911304e-17}`
    - worst_violation_raw: `{"lower": 6.821210263296962e-12, "upper": 1.4551915228366852e-11, "range_lo": 2.7755575615628914e-17, "range_hi": 8.326672684688674e-17}`
    - tol: 1e-12 * (1+|phi|+|a t|+|o|)
    - written: 2026-11-07 08:40:16
- **E24-c: PASS** [7052 rows (2152/2152 main runs)]
    - n_queries_with_cex: 27
    - n_violations: 0
- **E24-d: PASS** [7052 rows (2152/2152 main runs)]
    - n_falsified: 268
    - n_violations: 0
- **E24-e: FAIL** [538/538 queries audited x 5 models; 5106 GenBaB rows with reported bounds checked]
    - models: `["gb-bs", "gb-bs-op", "gb-bs-comb", "gb-gen-c", "gb-gen-1"]`
    - root_bound_method: `{"gb-bs: CROWN-Optimized": 538, "gb-bs-op: CROWN-Optimized": 538, "gb-bs-comb: CROWN-Optimized": 538, "gb-gen-c: CROWN-Optimized": 490, "gb-gen-1: CROWN-Optimized": 490, "gb-gen-c: CROWN": 48, "gb-gen-1: CROWN": 48}`
    - n_killed: 48
    - n_root_failures: 96
    - root_failures: `[{"instance": "fashion-fckan-cubic", "qi": 0, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.3 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 0, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.3 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 13, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.4 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 13, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.4 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 27, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.4 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 27, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.4 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 40, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.3 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 40, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.3 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 53, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.4 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 53, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.4 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 66, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.4 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 66, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.4 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 80, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.0 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 80, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.0 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 93, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.4 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 93, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.4 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 106, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.1 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 106, "model": "gb-gen-1", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "not reached (killed: memory 8.1 GB > 8.0 GB)"}, {"instance": "fashion-fckan-cubic", "qi": 119, "model": "gb-gen-c", "bound": null, "gap_to_attack": null, "per_row_le_attack_point": null, "min_slack": null, "error": "killed: memory 8.3 GB > 8.0 GB"}, {"instance": "fashion-fckan-cubic", "qi": 119, "model ... (truncated; full list in e24_genbab.json)`
    - worst_root_slack: 8.382284981678367e-07
    - reported_bounds: `{"n_rows_with_bounds": 5106, "n_values": 10705, "n_weak_values": 77, "n_violations": 0, "violations": []}`
- **E24-f: PASS** [7052 rows (2152/2152 main runs)]
    - n_timeout: 620
    - n_relabelled_timeout: 1
    - max_wall_non_timeout: 59.997310638427734
    - n_violations: 0
- **E24-g: PASS** [7052 rows (2152/2152 main runs)]
    - n_compared: 1007
    - n_violations: 0
- **E24-h: FAIL** [7052 rows (2152/2152 main runs)]
    - n_crashes: 70
    - crashes: `[{"method": "gb-gen-c", "instance": "magic-cubic", "qi": 77, "verdict": "ERROR", "returncode": 1, "error": "n bab\n    return bab_core(self, *args, **kwargs)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\complete_verifier_func.py\", line 142, in bab\n    batch_result = general_bab(\n                   ^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\bab_bootstrap.py\", line 297, in general_bab\n    solve_packet: SolvePacket = branch_and_bound_solve(\n                                ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\stage_solve.py\", line 79, in branch_and_bound_solve\n    coreResults = update_bounds_core(\n                  ^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\update_bounds_phases.py\", line 460, in update_bounds_core\n    ret = net.update_bounds_precompute_extract(\n          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\decision_precompute.py\", line 476, in update_bounds_precompute_extract\n    WorkingIntermBoundsInfo.from_net(self, move=True).mask_batch_dim_inplace(\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\state\\intermediate_bounds.py\", line 64, in mask_batch_dim_inplace\n    bounds_info.lower_bound = bounds_info.lower_bound[batch_mask]\n                              ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^\nIndexError: The shape of the mask [4] at index 0 does not match the shape of the indexed tensor [1, 120] at index 0\n"}, {"method": "gb-gen-c", "instance": "drybean-cubic", "qi": 4, "verdict": "ERROR", "returncode": 1, "error": "n bab\n    return bab_core(self, *args, **kwargs)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\complete_verifier_func.py\", line 142, in bab\n    batch_result = general_bab(\n                   ^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\bab_bootstrap.py\", line 297, in general_bab\n    solve_packet: SolvePacket = branch_and_bound_solve(\n                                ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\stage_solve.py\", line 79, in branch_and_bound_solve\n    coreResults = update_bounds_core(\n                  ^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\update_bounds_phases.py\", line 460, in update_bounds_core\n    ret = net.update_bounds_precompute_extract(\n          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\decision_precompute.py\", line 476, in update_bounds_precompute_extract\n    WorkingIntermBoundsInfo.from_net(self, move=True).mask_batch_dim_inplace(\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\state\\intermediate_bounds.py\", line 64, in mask_batch_dim_inplace\n    bounds_info.lower_bound = bounds_info.lower_bound[batch_mask]\n                              ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^\nIndexError: The shape of the mask [2] at index 0 does not match the shape of the indexed tensor [1, 192] at index 0\n"}, {"method": "gb-gen-c", "instance": "drybean-cubic", "qi": 8, "verdict": "ERROR", "returncode": 1, "error": "n bab\n    return bab_core(self, *args, **kwargs)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\complete_verifier_func.py\", line 142, in bab\n    batch_result = general_bab(\n                   ^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_src\\complete_verifier\\activation_split\\bab_bootstrap.py\", line 297, in general_bab\n    solve_packet: SolvePacket = branch_and_bound_solve(\n                                ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"<directory>\\envs\\abcrown_sr ... (truncated; full list in e24_genbab.json)`
- **E24-i: PASS** [112/112 re-runs]
    - n_rerun_rows: 112
    - n_pairs: 112
    - n_decided_compared: 96
    - n_timeout_excluded: 14
    - n_diffs: 0
