# Formal Verification of Kolmogorov-Arnold Networks

Anonymous authors, under review at ICLR 2027.

This repository is the artifact of the paper. It contains:

* `kanverify`, a Python package (NumPy and SciPy only) that verifies trained
  Kolmogorov-Arnold Networks (KANs) by star-set reachability in three modes,
  `exact`, `hybrid` and `approx`;
* the other members of the method family compared in the paper, built on the
  same certified per-edge enclosures: interval bound propagation (IBP),
  CROWN-style backward linear bounds (CROWN), alpha-CROWN, beta-CROWN, a
  piecewise-affine abstraction encoded as a mixed-integer linear program
  (PWA-MILP), and an exact MILP encoding of degree-1 KANs (MILP);
* every experiment script with its cached measurement rows, fixed seeds and
  rendered report, and the scripts that regenerate the paper's tables and
  figures from those rows;
* a benchmark release of 26 trained KANs with property specifications and
  concrete query sets;
* a Lean 4 / mathlib development of the core lemmas.

## The verified properties at a glance

One figure per property verified in the paper, as in its appendix. Each is
drawn from the cached measurement rows by the script named with it, which also
writes a provenance file recording every plotted value with its source row.

**Local robustness** on the classifier benchmarks with 2 to 30 inputs
(annulus, two-moons, Gaussian-4 and three UCI datasets, both regimes): the
fraction of queries each member proves at each radius, against the attack
ceiling (`experiments/fig_app_robustness.py`).

<img src="results/figures/app_robustness.png" alt="Local robustness per radius" width="600">

**Output range** on CS4 (Feynman I.16.6, |N| <= 1) and CS2 (the pykan example,
certified enclosure), box by box (`experiments/fig_app_range.py`).

<img src="results/figures/app_range.png" alt="Output range box by box" width="600">

**Barrier conditions** on CS1 (the KAN4CBC pendulum): the Lie-derivative
condition leaf by leaf, discharged for the degree-3 barrier and violated in 8
leaves of the degree-1 barrier (`experiments/fig_app_barrier.py`).

<img src="results/figures/app_barrier.png" alt="Lie-derivative condition leaf by leaf" width="600">

**Monotone ordering** on CS2: certified slab maxima against the next slab's
minima, for touching and separated slabs (`experiments/fig_app_monotone.py`).

<img src="results/figures/app_monotone.png" alt="Monotone ordering" width="600">

**One-step reachability and reach tubes** on CS3 (the Lotka--Volterra KAN-ODE):
the certified Euler image against the target box, prey positivity, and a
30-step reach tube (`experiments/fig_app_reach.py`).

<img src="results/figures/app_reach.png" alt="One-step reachability and reach tubes" width="600">

## The method family

| member | what it does | implementation |
|---|---|---|
| exact | for degree-1 KANs without the SiLU base branch: splits the star into the knot cells of each layer's inputs and applies each cell's exact affine map; sound and complete | `kanverify/` (`mode="exact"`) |
| hybrid (default mode) | any degree, with or without the base branch: the same knot-cell splitting, then a certified affine relaxation inside each knot cell; sound | `kanverify/` (`mode="hybrid"`) |
| approx | no splitting: one certified relaxation over each edge's whole input range; sound | `kanverify/` (`mode="approx"`) |
| IBP | interval bound propagation (on robustness margins, with final-layer elision) | `experiments/e13_crown.py`, `experiments/e10_competitors.py` |
| CROWN | CROWN-style backward linear bounds on the per-edge relaxations | `experiments/crown_member.py` |
| alpha-CROWN | separate lower and upper line per edge, slopes optimized per objective (networks of depth at most 2) | `experiments/alpha_crown_member.py` |
| beta-CROWN | branch and bound on alpha-CROWN, with beta multipliers on hidden split constraints (depth at most 2) | `experiments/beta_crown_member.py` |
| PWA-MILP | piecewise-affine abstraction with K pieces per edge, solved as a MILP | `experiments/e10_competitors.py` |
| MILP | exact big-M MILP encoding of a degree-1 KAN | `experiments/e6_milp.py` |

`experiments/e15_matrix.py` runs the star-set modes, IBP, CROWN, PWA-MILP and
MILP on every instance of the benchmark release,
`experiments/e19_native_crown.py` adds alpha-CROWN and beta-CROWN, and
`experiments/e18_relu_compare.py` compares with verifying the equivalent ReLU
network using alpha,beta-CROWN and auto_LiRPA.
LPs and MILPs are solved with HiGHS through SciPy; alpha-CROWN and beta-CROWN
use PyTorch for the slope optimization. All computations are in float64.

## Requirements and installation

* Python >=3.9. The recorded runs used Python 3.10.11, numpy 2.2.6,
  scipy 1.15.3 and matplotlib 3.10.9; every `results/<id>.json` records the
  versions it ran with under `meta`.
* The package `kanverify` needs only numpy and scipy (numpy>=1.22,
  scipy>=1.8); the experiment scripts add matplotlib for figures. No GPU is
  needed.
* alpha-CROWN and beta-CROWN (E19) and their tests
  (`tests/test_native_crown.py`) also need PyTorch; a CPU build is enough (the
  recorded runs used 2.12.0+cpu).
* **E18 only** (`experiments/e18_relu_compare.py`) needs alpha,beta-CROWN
  0.7.0 and auto_LiRPA 0.7.2 with PyTorch 2.11.0+cpu; it was run under Python
  3.11.9 in a separate environment (the exact versions are in
  `results/e18_relu_compare.json` under `meta.versions`). Point
  `E18_ABCROWN_DIR` at alpha,beta-CROWN's `complete_verifier` directory
  (default `~/envs/abcrown_src/complete_verifier`); `E18_CACHE` sets its cache
  directory and `--workers K` its process pool.
* Datasets (MNIST, Fashion-MNIST and three UCI tabular sets) are downloaded
  on first use from the public mirrors listed in `experiments/mnist.py`,
  `experiments/e12a_fashion.py` and `experiments/e12c_tabular.py` into
  `data/` (not included); the SHA-256 of every downloaded file is recorded in
  the corresponding `results/<id>.json`. Trained networks are cached under
  `data/` too. Everything else is generated with fixed seeds.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"              # numpy, scipy; [dev] adds pytest and matplotlib
pip install torch                    # a CPU build is enough (E19 and its tests)
# optional, to match the recorded runs exactly:
pip install numpy==2.2.6 scipy==1.15.3 matplotlib==3.10.9
```

## Quick start

```bash
python examples/01_first_example.py  # a one-edge KAN, verified end to end
python -m pytest -q                  # 44 test functions, some parametrized
```

Verify one released query of the benchmark:

```python
import sys; sys.path[:0] = ["experiments"]
import bench_v2 as BV
from kanverify import verify_robustness
net, spec, arrays = BV.load("e1-annulus-pwl")        # network + property file
q = BV.robust_queries(spec, arrays)[0]                # one released query
print(verify_robustness(net, q["x0"], q["eps"], label=q["label"], mode="exact"))
```

`verify_robustness` returns a `Result` with the status (`ROBUST`,
`FALSIFIED` or `UNKNOWN`), the certified margin, a counterexample when one is
found (checked on the network), and the reachability statistics;
`output_bounds` returns certified output bounds. Both take
`mode="exact" | "hybrid" | "approx"`.

## Reproducing the paper

**`results/SUMMARY.md`** lists the numbers quoted in the paper, each with the
JSON file, row filter and field it is read from, together with the pass/fail
matrix of every experiment's registered checks (failed checks are reported, not
hidden). It is rebuilt from the cached rows alone, without measuring anything:

```bash
python experiments/e8_summary.py        # about 20 s; writes results/SUMMARY.{md,json}
```

### Tables and figures

The table and figure generators read only `results/*.json` (and the benchmark
metadata) and record every table cell and plotted value with its source file,
row filter and field in a provenance file (`results/tab_section6.json`,
`results/tab_e19.json`, `results/figures/f21_family_data.json`).

| in the paper | script | output |
|---|---|---|
| Table 2 (the benchmark and what each member proves) | `experiments/tab_section6.py` | `results/tables/tab_bench.tex` |
| appendix tables: the benchmark release; the full member-by-instance matrix and the certified fractions at 784 inputs; the ablations and further ablations | `experiments/tab_section6.py` | `results/tables/tab_instances.tex`, `results/tables/tab_matrix.tex`, `results/tables/tab_ablation.tex`, `results/tables/tab_ablation_more.tex` |
| appendix table: native alpha-CROWN and beta-CROWN | `experiments/tab_e19.py` | `results/tables/tab_native_crown.tex` |
| Figure 1 (the verification loop) | `experiments/gen_hero_tikz.py` | a TikZ picture at `--out FILE`, with its raster at `--data DIR` (run `experiments/fig_hero.py` first; the default paths point to a `paper/` directory that is not part of this repository) |
| Figure 2 (the family on the benchmark) | `experiments/fig_section6.py` | `results/figures/f21_family.pdf`, `results/figures/f21_family.png`, `results/figures/f21_family_data.json` |
| appendix figure: reachable output sets | `experiments/e1_exactness.py` | `results/figures/f1_reach_sets.pdf` |
| appendix figure: the quadratic relaxation law | `experiments/e2_splitting.py` | `results/figures/f5_gap_vs_h.pdf` |
| appendix figure: the convexity ladder | `experiments/fig_regimes.py` | `results/figures/tutorial/regimes.pdf` |
| appendix figure: where the cost of exact mode lives | `experiments/e3_structure.py` | `results/figures/f4_structural_scaling.pdf` |
| appendix figure: the pendulum networks | `experiments/e5_cs1_pendulum.py` | `results/figures/f6_cs1_pendulum.pdf` |
| appendix figure: local robustness per radius (2-30 inputs) | `experiments/fig_app_robustness.py` | `results/figures/app_robustness.pdf`, `results/figures/app_robustness_data.json` |
| appendix figure: monotone ordering (CS2) | `experiments/fig_app_monotone.py` | `results/figures/app_monotone.pdf`, `results/figures/app_monotone_data.json` |
| appendix figure: one-step reachability and reach tubes (CS3) | `experiments/fig_app_reach.py` | `results/figures/app_reach.pdf`, `results/figures/app_reach_data.json` |
| appendix figure: output range box by box (CS4, CS2) | `experiments/fig_app_range.py` | `results/figures/app_range.pdf`, `results/figures/app_range_data.json` |
| appendix figure: the Lie-derivative condition leaf by leaf (CS1) | `experiments/fig_app_barrier.py` | `results/figures/app_barrier.pdf`, `results/figures/app_barrier_data.json` |

```bash
python experiments/tab_section6.py      # Table 2 and the appendix tables
python experiments/tab_e19.py           # the alpha-CROWN / beta-CROWN table
python experiments/fig_section6.py      # Figure 2
python experiments/e1_exactness.py --render-only   # a report and its figures, from the cached rows
```

The figure scripts write PDF and PNG (Figure 1 is TikZ).

### Experiments

Each experiment `experiments/<id>.py` measures and writes `results/<id>.json`
(all rows plus `meta`: seeds, versions, wall time) and renders
`results/<id>.md` (the report with its checks) and its figures under
`results/figures/`. Scripts marked *render-only* accept `--render-only`, which
rebuilds the report and figures from the cached JSON without measuring. Every
certified bound in the reports is shown next to an attainable value (sampled
outputs or an attack), and every counterexample is re-executed on the network.

The figure-integrity re-checks of E12a, E12c and E13 re-execute their
witnesses through the trained networks cached under `data/`, which is not
included. Without that cache, a `--render-only` run of E12a reports its F-FIG
check as NOT RUN, which counts as a failed check, and E12c and E13 re-check
fewer witnesses (E12c none; both checks still pass). Running the experiment
first creates the cache. The shipped reports come from runs with the cache
present.

| script | what it measures | outputs in `results/` | recorded wall time | render-only |
|---|---|---|---|---|
| `e1_exactness.py` | exact mode on degree-1 KANs against hybrid and approx on the annulus task: verdicts, certified against attainable margins, reachable output sets | `e1_exactness.json`, `e1_exactness.md` | 26 min | yes |
| `e2_splitting.py` | the relaxation gap against the knot-cell width (the quadratic law) within one piece, across knots and end to end; chord slope against the optimal slope | `e2_splitting.json`, `e2_splitting.md` | n/r | yes |
| `e3_structure.py` | cost of exact mode: stars and time against output width, grid, depth and input width | `e3_structure.json`, `e3_structure.md` | 8 min | yes |
| `e4_zero_tail.py` | zero tails outside the grid: a propagator that extrapolates the boundary polynomial certifies a false verdict, the verifier does not | `e4_zero_tail.json`, `e4_zero_tail.md` | n/r | yes |
| `e5_cs1_pendulum.py` | case study: pendulum barrier and controller KANs (barrier sign conditions, actuator bound) | `e5_cs1_pendulum.json`, `e5_cs1_pendulum.md` | 7 min | yes |
| `e5_cs2_toy.py` | case study: the regression exp(sin(pi x) + y^2), certified output enclosures | `e5_cs2_toy.json`, `e5_cs2_toy.md` | 7 min | yes |
| `e5_cs3_lv.py` | case study: Lotka-Volterra KAN-ODE vector field, certified Euler step and positivity | `e5_cs3_lv.json`, `e5_cs3_lv.md` | 11 min | yes |
| `e5_cs4_feynman.py` | case study: Feynman I.16.6 (relativistic velocity addition), certified bound on abs(f) | `e5_cs4_feynman.json`, `e5_cs4_feynman.md` | 6 min | yes |
| `e5_cs4b_rbf.py` | the same machinery on a Gaussian-RBF KAN layer (a basis other than B-splines) | `e5_cs4b_rbf.json`, `e5_cs4b_rbf.md` | 40 s | yes |
| `e5_cs5_tabular.py` | case study: local robustness on two-moons and a 4-feature tabular classifier | `e5_cs5_tabular.json`, `e5_cs5_tabular.md` | 15 min | yes |
| `e6_milp.py` | exact MILP encoding against exact star-set reachability on degree-1 KANs | `e6_milp.json`, `e6_milp.md` | 5 min | yes |
| `e7_price.py` | accuracy of degree-1 KANs without the base branch against degree 3 with SiLU | `e7_price.json`, `e7_price.md` | 20 min | yes |
| `e8_summary.py` | aggregates every `results/<id>.json` into `results/SUMMARY.md` (measures nothing) | `SUMMARY.json`, `SUMMARY.md` | 21 s | yes |
| `e9_e10_crosscheck.py` | cross-check of the two sparse-star MNIST implementations of E9 and E10 | `e9_e10_crosscheck.json` | n/r |  |
| `e9_mnist.py` | 784-input MNIST KANs: certified local robustness with the sparse star | `e9_mnist.json`, `e9_mnist.md` | 64 min | yes |
| `e10_competitors.py` | star-set modes against IBP and PWA-MILP on degree-3 KANs with SiLU | `e10_competitors.json`, `e10_competitors.md` | n/r | yes |
| `e11_lie.py` | Lie-derivative condition of the pendulum barrier, discharged on a box cover | `e11_lie.json`, `e11_lie.md` | 6 min | yes |
| `e11_slope.py` | ablation: chord slope against the optimized slope, end to end | `e11_slope.json`, `e11_slope.md` | 6 min | yes |
| `e11c_lie_deep.py` | deeper refinement of the Lie-derivative discharge on the degree-3 barrier | `e11c_lie_deep.json`, `e11c_lie_deep.md` | 3 min | yes |
| `e12a_fashion.py` | Fashion-MNIST KAN: certified local robustness | `e12a_fashion.json`, `e12a_fashion.md`, `e12a_fashion_vectors.npz` | 32 min | yes |
| `e12b_depth2.py` | depth-2 [784,16,10] MNIST KAN: training and certified local robustness | `e12b_depth2.json`, `e12b_depth2.md`, `e12b_depth2_env.jsonl`, `e12b_depth2_load.jsonl`, `e12b_depth2_vectors.npz` | 42 min | yes |
| `e12c_tabular.py` | tabular KANs on three UCI datasets: certified radii | `e12c_tabular.json`, `e12c_tabular.md`, `e12c_tabular_vectors.npz` | 23 min | yes |
| `e12d_gallery.py` | counterexample gallery on the 2-D networks (figures) | `e12d_gallery.json`, `e12d_gallery.md`, `e12d_gallery_vectors.npz` | 24 min | yes |
| `e13_crown.py` | CROWN-style backward linear bounds as a member of the family | `e13_crown.json`, `e13_crown.md`, `e13_crown_vectors.npz` | n/r | yes |
| `e14_reachtube.py` | multi-step reach tubes on the Lotka-Volterra KAN-ODE | `e14_reachtube.json`, `e14_reachtube.md`, `e14_reachtube_vectors.npz` | n/r | yes |
| `e15_matrix.py` | the star-set modes, IBP, CROWN, PWA-MILP and MILP on every instance of the benchmark release (Table 2 and the full matrix) | `e15_matrix.json`, `e15_matrix.md` | 28 min | yes |
| `e16_relu.py` | first degree-1 conversion to a ReLU network (baseline) | `e16_relu.json`, `e16_relu.md` | 11 min | yes |
| `e17_splitcap.py` | the split cap S_max of hybrid mode | `e17_splitcap.json`, `e17_splitcap.md` | 67 s | yes |
| `e18_relu_compare.py` | KAN-native verification against verifying the equivalent ReLU network (alpha,beta-CROWN, auto_LiRPA) | `e18_relu_compare.json`, `e18_relu_compare.md`, `e18_relu_compare_edges.npz` | 34 min | yes |
| `e19_audit.py` | independent checks of the E19 verdicts (agreement with exact mode, heavy attack on every new proof) | `e19_native_crown_audit.json` | n/r |  |
| `e19_native_crown.py` | native alpha-CROWN and beta-CROWN for KANs on the Table 2 query set (stages `alpha`, `bab`, `render`) | `e19_native_crown.json`, `e19_native_crown.md`, `e19_native_crown_alpha.jsonl`, `e19_native_crown_alpha_runs.jsonl`, `e19_native_crown_bab.jsonl`, `e19_native_crown_bab_runs.jsonl` | 21 min |  |
| `e19_panel_c_timing.py` | single-process times of alpha-CROWN and beta-CROWN on the 120 queries of Figure 2(c) | `e19_panel_c_timing.json` | 16 s |  |
| `e19_render.py` | aggregation and soundness gates of E19 (called by `e19_native_crown.py render`) | `e19_native_crown.json`, `e19_native_crown.md` | n/r |  |

Run the experiments in numeric order: later ones reuse rows or cached networks
of earlier ones (E10, E12b and the benchmark export reuse the networks cached
by E9 and E12a-c; E15-E19 read the benchmark release; E19 and
`benchmarks/export.py --add-reference` read E15's rows). E19 runs in stages:
`python experiments/e19_native_crown.py alpha`, then `bab`, then
`python experiments/e19_audit.py`, then `python experiments/e19_native_crown.py
render`, which rebuilds `results/e19_native_crown.{json,md}` from the
`_alpha` and `_bab` rows. Then run `e8_summary.py` and the generators above.

Shared modules:

| module | role |
|---|---|
| `experiments/common.py` | deterministic helpers shared by the experiments: case-study registry, training, results writer, figure saving |
| `experiments/mnist.py` | MNIST loader, the 784-input networks, and the sparse star (`KANSparseStar`) |
| `experiments/bench_v2.py` | loader and query sets of the benchmark release |
| `experiments/variants.py` | Gaussian-RBF KAN layers for the machinery of the package |
| `experiments/crown_member.py` | CROWN-style backward linear bounds for KANs |
| `experiments/alpha_crown_member.py` | alpha-CROWN for KANs (PyTorch) |
| `experiments/beta_crown_member.py` | branch and bound on alpha-CROWN with beta multipliers (PyTorch) |
| `experiments/lpcheck.py` | re-check of the LP statuses of the recorded experiments |
| `experiments/s6_data.py` | loaders and provenance recording for the table and figure generators |

### Times

Times depend on the hardware and on the parallel load. The recorded times were
measured on one machine (Intel Core Ultra 9 285K, 24 logical cores, Windows).
Most times quoted in the paper are medians of single-process runs; the matrix
run (E15), the ReLU comparison (E18) and the alpha-CROWN / beta-CROWN runs
(E19) used many worker processes at once, and the paper labels their times as
measured under that load. Several other scripts also use a process pool. On
other machines the absolute times differ, and a run that stops at a wall-clock
limit (for example PWA-MILP, beta-CROWN, or the verifiers of E18) can end
differently.

## The benchmark release

`benchmarks/README.md` documents the release: 26 trained KANs, namely 16
case-study networks (eight tasks, each at degree 1 without the base branch and
at degree 3 with SiLU), two 784-input MNIST networks, a 784-input
Fashion-MNIST network, a depth-2 MNIST network, and six tabular networks on
three UCI datasets. Each instance consists of

* `benchmarks/nets/<name>.npz`: the network in `kanverify.KAN.save` format,
  with the spline coefficients, the optional SiLU base weights and the grid of
  every layer (a KAN checkpoint is not specified by its weights alone); load it
  with `kanverify.KAN.load`;
* `benchmarks/props/<name>.json`: the property specification (schema
  `kan-benchmark/v2`) with the input domain, the input and output
  normalization, the properties with their concrete query sets, and the
  reference verdicts of the members of the family;
* `benchmarks/props/<name>_queries.npz` or `<name>_points.npz`: the query
  points, labels, radii and reference bounds;
* an entry in `benchmarks/index.json`, the inventory with each network's
  weight SHA-256.

The release checks (weight hashes equal to those the verifying experiments
recorded, schema validation, every query set checked against the experiment
rows, and a re-run of the reference member from the released files alone) are
in `results/s0_bench_v2.md`. `python benchmarks/export.py --v2` regenerates
the release and re-runs the checks; it reads the networks that the 784-input
and tabular experiments cached under `data/`, so run those first.

## Lean proofs

`lean/` is a Lake project pinned to `leanprover/lean4:v4.29.0`
(`lean/lean-toolchain`) and mathlib `v4.29.0` (`lean/lakefile.toml`; exact
commit `8a178386ffc0f5fef0b77738bb5449d50efeea95` in
`lean/lake-manifest.json`).

```bash
cd lean
lake exe cache get      # prebuilt mathlib (otherwise mathlib is compiled locally)
lake build
```

The development contains no occurrences of `sorry`.

| file | contents |
|---|---|
| `lean/KanVerify/ChordGap.lean` | the chord interpolation error of a C^2 function is quadratically small in the interval width |
| `lean/KanVerify/KanLayer.lean` | the KAN layer: soundness of the relaxed star rule for one layer, and the exact affine case used by exact mode |
| `lean/KanVerify/PolyBound.lean` | derivative bounds for polynomials in centered form by interval arithmetic on the coefficients |
| `lean/KanVerify/ReachTube.lean` | multi-step reach tubes for KAN-ODEs (discrete time, explicit Euler) |
| `lean/KanVerify/Relaxation.lean` | the parallel (same-slope) affine relaxation and its certified instantiation by Lipschitz sampling, the soundness statement of `kanverify.relax.parallel_relax` |
| `lean/KanVerify/Sampling.lean` | certified extrema by Lipschitz sampling |
| `lean/KanVerify/Star.lean` | star sets and their exact transformations under affine maps and halfspace refinement |
| `lean/KanVerify.lean` | root file; imports all of the above |

## Repository layout

| path | contents | size |
|---|---|---|
| `kanverify/` | the verifier (NumPy and SciPy): splines, KAN model, star sets, certified relaxations, reachability, verification | 8 files, 67 kB |
| `experiments/` | one script per experiment (E1-E19), the other members of the family, shared helpers, and the table and figure generators | 54 files, 2.7 MB |
| `results/` | cached measurement rows (`<id>.json`), rendered reports with their checks (`<id>.md`), per-query vectors (`*_vectors.npz`), figures, LaTeX tables, and `SUMMARY.md` | 169 files, 135.9 MB |
| `benchmarks/` | the benchmark release: 26 networks, property files, query sets, exporter | 89 files, 3.6 MB |
| `lean/` | Lean 4 / mathlib development of the core lemmas | 11 files, 49 kB |
| `tests/` | pytest suite (soundness, exactness, consistency) | 4 files, 30 kB |
| `examples/` | two small worked examples | 2 files, 23 kB |
| `docs/` | background note: what a KAN changes for verification, compared with a ReLU MLP | 1 file, 13 kB |
| `pyproject.toml` | package metadata (`pip install -e .`) | |

## Notes

* Absolute local paths that some reports had recorded were replaced by
  repository-relative paths or neutral placeholders (`<abcrown-venv>`,
  `<abcrown-src>`, `<tmp>`, `<local>`), and the command lines of unrelated
  processes in E18's CPU-load snapshots were replaced by `<redacted>`. No
  number was changed.
* Comments in some scripts refer to internal design notes (`DESIGN*.md`,
  `BRIEF.md`) and a theory note that are not included; the paper and its
  appendix are the authoritative statements. `e8_summary.py` reads the planned
  wall-clock budgets from those notes, so a re-render of `SUMMARY.md` shows
  `--` in the Budget and Actual/budget columns of its wall-clock table; every
  other line is reproduced exactly.
* Some `results/*.md` files contain drafting aids (e.g. blocks headed
  "PAPER UPDATE"); they restate numbers from the same JSON rows.
