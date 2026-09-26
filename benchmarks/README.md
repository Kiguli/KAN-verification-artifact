# KAN verification benchmark (release v2)

No KAN benchmark exists in any VNN-COMP edition (2021--2025), no mainstream
verifier has a spline-edge operator, and a KAN checkpoint is **not fully
specified by its weights** (the grid range/resolution is part of the
function; outside the extended grid the spline part is identically zero).
This directory releases the paper's networks and properties as a common target
for future KAN verifiers: **26 instances** in eleven tasks (Table 2 of the
paper), 16 from the case studies and 10 from the literature-scale experiments
(E9, E12a, E12b, E12c).

## What changed in v2

* **Every property carries its concrete query set** -- the exact points,
  labels and radii (classification) or boxes, thresholds and output maps
  (regression) that the paper's Table 2 counts.  v1 described the properties
  ("radii match the paper") without the points; v2 makes that sentence true
  and machine-checkable.  The query sets are defined once, in
  `experiments/bench_v2.py`, and `export.py --v2` checks each one against the
  owning experiment's JSON rows before writing it (all 26 match).
* **A normalisation block** in every property file: `u = (x - x_center) /
  x_halfspan` into the network and `y = mu + sd * z` out of it, so every
  threshold is stated in physical units and can be checked from the files
  alone.
* **Bug fix:** v1's `export.py::props_for` tested `kind == "classification"`
  but the registry spells it `"cls"`, so every case-study classifier was
  exported with the regression property.
* **`cs5b-tab4-cubic` is the seed-0 network** that CS5, E6 and E13 verified
  (v1 shipped the seed-1 net that `train_best(seeds=(0,1,2))` prefers).
* **Two new instances**, the `[784,10]` MNIST KANs of E9 (`mnist-d1-cubic`,
  `mnist-d1-pwl`): the networks behind the paper's 784-input claims were not
  in v1.
* **Reference verdicts of every member of the method family** (IBP,
  CROWN-style, the star modes, exact MILP, PWA-MILP) per query, from
  `results/e15_matrix.json`, in the `reference` block of each property file
  and the `ref_<member>_verdict` / `ref_<member>_bound` arrays of its sidecar
  `props/<name>_queries.npz` (for box instances the sidecar holds only these
  arrays, aligned with the box order of the property file).
* **Release gates** (`results/s0_bench_v2.md`): the weights sha256 of every
  network equals the one its verifying experiment recorded (17 instances; the
  other 9 are retrained at the recorded seed and match both the sha256 of the
  retrain and the recorded held-out score); the props schema validates; every
  classification instance carries concrete points and radii; and the
  reference member re-run on three released queries per instance, from the
  released files alone, reproduces the recorded bound to 1e-9 (drybean-cubic:
  two, the only released queries that sit at a recorded certified radius).

## Contents

- `nets/<name>.npz` — the trained network in `kanverify.KAN.save` format:
  per-layer spline coefficients, optional SiLU base weights, and the grid
  metadata `(grid_min, grid_max, num_cells, degree, use_base)` per layer.
  Load with `kanverify.KAN.load`. Arms: `pwl` = degree-1 no-base (the exactly
  verifiable regime), `cubic` = degree-3 + SiLU (the standard KAN
  parameterization).
- `props/<name>.json` — self-describing property specs (schema
  `kan-benchmark/v2`): the input domain, the `normalisation`
  block, and the properties with their **concrete query sets**.  A
  `local-robustness` property (kind `robust`) names its sidecar
  `props/<name>_queries.npz` (points `x0` or `x0_uint8`, `label` = the clean
  prediction, `true_label`, `idx`, and one entry per query in `q_point`,
  `q_eps`); a box property (kind `box`: `P1`, `P2`, `P3`, `V1`, `Q1`, `R1`,
  `R2`) lists its boxes inline in network input coordinates `u`, with its
  rule (`sup_y_lt`, `inf_y_gt`, `abs_y_le`, `enclosure`, `euler_in_T`,
  `euler_prey_pos`) and threshold in physical units.  (VNN-LIB/ONNX have no
  spline-edge operator; the JSON carries the same logical content.) Every
  file carries `schema, task, type, input_dim, output_dim, domain, notes,
  properties, training`; `export.py --v2` validates all 26.
- `props/<name>_points.npz` — for the literature instances, the concrete
  property points and the reference results recorded for them. Vectors live
  here, never in the JSON; the JSON names and describes every array.
- `index.json` — instance inventory (v2: `{"schema", "version",
  "instances"}`): name, widths, parameter count, `group` (`case-study` or
  `literature`), `table_group` (the Table 2 row), arm, number of queries and
  the weights sha256.
- `export.py` — regenerates everything. `python benchmarks/export.py`
  retrains the 16 case studies deterministically (paper seeds) via
  `experiments/common.py` and re-exports the 8 literature instances from their
  caches; `--from-cache` does the literature instances only and trains nothing;
  `--cases-only` does the case studies only.  `--v2` writes release v2 (the
  concrete query sets, the seed-0 tab4 cubic net, the E9 MNIST nets, the
  index) and runs its gates; `--add-reference` adds the per-member reference
  verdicts from `results/e15_matrix.json`.

## Instances

| instance | widths | params | property (N queries) | Table 2 row | origin |
| --- | --- | --- | --- | --- | --- |
| `e1-annulus-pwl` | [2,6,2] | 120 | local robustness (660) | annulus | paper case study |
| `e1-annulus-cubic` | [2,6,2] | 192 | local robustness (660) | annulus | paper case study |
| `cs1-barrier-pwl` | [2,5,1] | 255 | barrier sign, P1 + P2 (65 boxes) | pendulum | KAN4CBC setting |
| `cs1-barrier-cubic` | [2,5,1] | 135 | barrier sign, P1 + P2 (65 boxes) | pendulum | KAN4CBC setting |
| `cs1-ctrl-pwl` | [2,5,1] | 255 | max abs(u) <= 14, P3 (64 boxes) | pendulum | KAN4CBC setting |
| `cs1-ctrl-cubic` | [2,5,1] | 135 | max abs(u) <= 14, P3 (64 boxes) | pendulum | KAN4CBC setting |
| `cs2-toy-pwl` | [2,5,1] | 255 | output enclosure, Q1 (36 boxes) | pykan | pykan example |
| `cs2-toy-cubic` | [2,5,1] | 135 | output enclosure, Q1 (36 boxes) | pykan | pykan example |
| `cs3-lv-pwl` | [2,10,2] | 680 | Euler step into T, R1, + positivity, R2 (21 boxes) | lv | KAN-ODE setting |
| `cs3-lv-cubic` | [2,10,2] | 360 | Euler step into T, R1, + positivity, R2 (21 boxes) | lv | KAN-ODE setting |
| `cs4-feynman-pwl` | [2,5,1] | 255 | max abs(f) <= 1, V1 (64 boxes) | feynman | Feynman I.16.6 |
| `cs4-feynman-cubic` | [2,5,1] | 135 | max abs(f) <= 1, V1 (64 boxes) | feynman | Feynman I.16.6 |
| `cs5-moons-pwl` | [2,8,2] | 288 | local robustness (500) | moons | paper case study |
| `cs5-moons-cubic` | [2,8,2] | 288 | local robustness (500) | moons | paper case study |
| `cs5b-tab4-pwl` | [4,6,3] | 378 | local robustness (120) | gauss4 | paper case study |
| `cs5b-tab4-cubic` | [4,6,3] | 378 | local robustness (120) | gauss4 | paper case study (seed 0 in v2) |
| `mnist-d1-cubic` | [784,10] | 70,560 | local robustness (200) | mnist-d1 | E9 / Alter et al. (new in v2) |
| `mnist-d1-pwl` | [784,10] | 47,040 | local robustness (200) | mnist-d1 | E9 (new in v2) |
| `fashion-fckan-cubic` | [784,10] | 70,560 | local robustness (200) | fashion | E12a / Alter et al. |
| `mnist-depth2-cubic` | [784,16,10] | 114,336 | local robustness (50) | mnist-d2 | E12b |
| `magic-pwl` | [10,10,2] | 1,080 | local robustness (160) + certified-radius ladder | uci | E12c / Poeta et al. |
| `magic-cubic` | [10,10,2] | 1,080 | local robustness (160) + certified-radius ladder | uci | E12c / Poeta et al. |
| `drybean-pwl` | [16,6,7] | 1,242 | local robustness (160) + certified-radius ladder | uci | E12c / Poeta et al. |
| `drybean-cubic` | [16,6,7] | 1,242 | local robustness (160) + certified-radius ladder | uci | E12c / Poeta et al. |
| `wdbc-pwl` | [30,6,2] | 1,728 | local robustness (160) + certified-radius ladder | uci | E12c / Poeta et al. |
| `wdbc-cubic` | [30,6,2] | 1,728 | local robustness (160) + certified-radius ladder | uci | E12c / Poeta et al. |

Query sets, one line each (the property files carry the full text): annulus --
E1's 120 training points (`default_rng(20)`) at eps in {0.02, 0.05, 0.10,
0.15, 0.20} and the first 60 at 0.30; moons -- 100 held-out points x 5 radii;
gauss4 -- 40 held-out points x {0.01, 0.02, 0.05}; UCI -- the 80 released E12c
points at the ladder rungs 0.01 and 0.02 (training standard deviations);
MNIST/Fashion -- 50 test images x {1,2,4,8}/255, depth-2 MNIST 25 images x
{1,2}/255, balls clipped to [0,1]^784; the box properties as listed.

The 16 case studies are eight tasks x two arms: the 2-D annulus (E1), the
KAN4CBC pendulum barrier and controller (IJCAI'25 setting), the pykan
hello-world regression `exp(sin(pi x) + y^2)`, the KAN-ODE Lotka--Volterra
vector field, Feynman I.16.6 relativistic velocity addition, two-moons, and a
4-feature tabular classifier. Reference verdicts, certified bounds, and
attainability floors for every instance are in `results/` (per-experiment JSON
rows), so a new verifier can be checked for soundness against attained
behavior, not just compared on speed.

## The literature instances

- **`mnist-d1-cubic`, `mnist-d1-pwl`** (E9, new in v2) -- the `[784,10]`
  MNIST KANs of E9: `G=5`, degree 3 + SiLU (70,560 parameters, 0.9302 clean
  accuracy) and degree 1 without base (47,040 parameters, 0.9228), exported
  from `data/mnist/kan_{cubic,pwl}.npz` with their recorded weight sha256.
  Properties: local robustness at `eps in {1,2,4,8}/255` on the 50 test
  images E9 verified (seed 909), balls clipped to `[0,1]^784`.

The first sixteen instances top out at four inputs, which is a fair reading of
"toy examples". The ten added here are the networks the paper's
literature-scale claims actually rest on, and they are exported **from the
caches the experiments wrote** — they cost 30+ minutes of training each and are
never retrained by `export.py`. Every one is round-trip checked on export:
`kanverify.KAN.load`, a forward pass over the full test split, and a comparison
against the accuracy, the per-point predictions and the weight SHA-256 recorded
in `results/`. A net that does not reproduce its recorded behaviour is reported
and not shipped.

- **`fashion-fckan-cubic`** (E12a) — Fashion-MNIST `[784,10]`, `G=5`, spline
  order `k=3`, SiLU base branch: the depth-1 member of the FCKAN family
  attacked by **Alter, Lapid & Sipper, *Robustness of Kolmogorov-Arnold
  Networks*, arXiv:2408.13809 (TMLR 2025)**. 70,560 parameters on 7,840 edges,
  0.8560 clean accuracy on the full 10,000-image test set. Properties: local
  robustness at `eps in {1,2,4,8}/255` on the 50 test images E12a verified,
  with the L-inf ball clipped to `[0,1]^784`. Alter et al.'s own grayscale
  budget, 32/255, is recorded as a separate **attack-only** property: E12a
  attacks there and certifies nothing.
- **`mnist-depth2-cubic`** (E12b) — the repaired `[784,16,10]` MNIST KAN,
  0.9369 clean accuracy, 114,336 parameters. Properties: local robustness at
  `eps in {1,2}/255` on the 25 images E12b verified. This is the instance the
  grid metadata exists for: layer 1's grid is `[0,1]` and layer 2's is
  `[-157.1205, 75.0954]`, placed on the measured distribution of layer-1
  outputs. Reload the weights without the per-layer grid and you get a
  different function — E9's earlier arm, whose layer-2 grid was left at
  `[0,1]`, scored 0.0369 (below chance) because every hidden activation landed
  outside the spline support, where the spline part is identically zero.
- **`magic-*`, `drybean-*`, `wdbc-*`** (E12c) — MAGIC Gamma Telescope
  `[10,10,2]`, Dry Bean `[16,6,7]` and Breast Cancer WDBC `[30,6,2]`, in the
  `[n_features, k, n_classes]` shape of **Poeta, Giobergia, Pastor, Cerquitelli
  & Baralis, *A Benchmarking Study of Kolmogorov-Arnold Networks on Tabular
  Data*, arXiv:2406.14529**, both arms each. Properties: the certified-radius
  ladder E12c searched (rungs `0.0025 * 2**(j/2)`, per-dataset `r_max`) at the
  80 test points E12c used, with E12c's own `r_cert` and witness radius
  `r_break` in the sidecar.

**Scoping, stated once.** These are our own networks, trained by
`kanverify.KAN.fit` in kanverify's parameterization, in the architectures and on the
datasets of the cited papers. They are **not** those authors' checkpoints — we
do not have them — and pykan/efficient-kan checkpoints with data-adaptive
non-uniform grids are outside what `kanverify.KAN.load` accepts. The certified
radii are this paper's contribution, not the cited studies'.

**Units for the tabular instances.** Their inputs are **standardized**
features, not physical ones: `x_std = (x_phys - mu) / (sd + 1e-12)`, with `mu`
and `sd` computed on the **training split only** (split
`np.random.default_rng(1234).permutation(n)`, first `n_train` rows train, next
`n_test` test). Every radius in `props/<name>.json` is therefore an L-inf
radius in units of one training standard deviation per feature; the physical
radius on feature `j` is `r * sd[j]`. `mu`, `sd` and the UCI `feature_names`
ship in `props/<name>_points.npz`, and the `standardization` block of the props
JSON states the formula, the epsilon, the split rule and the units. A radius
without that scaling is meaningless, so the scaling travels with the instance —
for the same reason the grid metadata does.
