# Formal Verification of Kolmogorov-Arnold Networks

**Ben Wooding and Taylor T. Johnson** (Vanderbilt University)

Published as a conference paper at the International Conference on Learning
Representations (ICLR 2027).

* Paper: *Formal Verification of Kolmogorov-Arnold Networks*, ICLR 2027
  ([OpenReview](https://openreview.net/forum?id=ooPc1aQXLJ))
* Code: <https://github.com/Kiguli/KAN-verification-artifact>
* Archived artifact: [doi:10.5281/zenodo.25557267](https://doi.org/10.5281/zenodo.25557267)

This repository is the artifact of the paper, in the state of the accepted
(camera-ready) version: it includes the experiments added during the review
(E20 to E24, Appendices C.11 to C.15 and Table 3 of the paper). It contains:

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
  concrete query sets, plus the 18 deeper KANs (depth 2 to 4) of the depth
  study (Table 3);
* an a-posteriori validator that re-establishes the certificates in
  outward-rounded interval arithmetic (E22, E23);
* a Lean 4 / mathlib development of the lemmas, theorems and propositions of
  the paper.

## Citation

```bibtex
@inproceedings{wooding2027kanverification,
  title     = {Formal Verification of {K}olmogorov-{A}rnold Networks},
  author    = {Wooding, Ben and Johnson, Taylor T.},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=ooPc1aQXLJ}
}
```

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
| PWA-MILP | piecewise-affine abstraction with K pieces per edge, solved as a MILP; uniform pieces (E10, E15) and the optimized piece allocation of Schwartz et al. (E21), which is the PWA-MILP column of Table 2 and Figure 2(c) | `experiments/e10_competitors.py`, `experiments/e21_pwa_opt.py` |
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
  directory and `--workers K` its process pool. E20, E23 and E24 use the same
  environment (E24 calls GenBaB through alpha,beta-CROWN and auto_LiRPA).
* **E22 and E23's rigorous validation** need python-flint (the recorded runs
  used 0.9.0) for outward-rounded interval arithmetic.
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

The tables added or changed during the review are read from the reports of
E20 to E24 rather than written by a generator: the PWA-MILP column of Table 2
(optimized allocation, `dp-opt-relu` with K = 4, in `results/e21_pwa_opt.md`;
`tab_section6.py` still writes the uniform-allocation column of the submitted
version), Table 3 (`results/e23_depth.md`, `results/e23_rigor.md`), and the
appendix Tables 10 to 15 (`results/e20_budget.md`, `results/e21_pwa_opt.md`,
`results/e23_depth.md`, `results/e23_depth_t120.md`, `results/e24_genbab.md`).
Figure 2(c) is drawn by `fig_section6.py` from the E21 timings.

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
| `e20_budget.py` | one strict 60 s end-to-end budget per (method, query) for every member, native and converted alike, and certified accuracy (Appendix C.11, Tables 10 and 11); stages `register`, `run`, `render` | `e20_budget.json`, `e20_budget.md`, `e20_budget_registered.json`, `e20_budget_runs.jsonl`, `e20_budget_workers.jsonl`, `e20_budget_load.jsonl` | about 2 h | `e20_render.py` |
| `e21_pwa_opt.py` | PWA-MILP with the optimized piece allocation of Schwartz et al. against uniform pieces (Appendix C.12, Table 12); checks registered before the run | `e21_pwa_opt.json`, `e21_pwa_opt.md`, `e21_pwa_opt_prereg.json`, `e21_pwa_opt_rows.jsonl` | n/r | yes |
| `e21_panel_c_timing.py` | single-process times of the optimized PWA-MILP at K = 2, 4, 8 on the 120 queries of Figure 2(c) | `e21_panel_c_timing.json` | n/r |  |
| `e22_validate.py` | a-posteriori validation: every certificate behind Table 2 and the native alpha-CROWN / beta-CROWN table re-established in outward-rounded interval arithmetic on the exact network (Appendix C.13); stages `run`, `big`, `render` | `e22_validate.json`, `e22_validate.md`, `e22_validate_rows*.jsonl`, `e22_validate_preflight.json`, `e22_validate_revisit.json`, `e22_validate_784_*.json` | n/r | `e22_render.py` |
| `e22_validate_pwa_opt_budget.py` | E22's rule for MILP verdicts applied to the optimized PWA-MILP of Table 2 | `e22_validate_pwa_opt_budget.json` | n/r |  |
| `e23_train.py`, `e23_export.py` | training of the 18 deeper KANs of the depth study (MNIST, cart-pole, Lorenz; depth 2 to 4; both arms) and their export in the release format | `benchmarks/nets/*-e23-*.npz`, `benchmarks/props/*-e23-*`, `benchmarks/e23_index.json` | n/r |  |
| `e23_depth.py` | depth scaling: the native members (with `crown_deep.py`) against the converted network under alpha,beta-CROWN, 60 s end to end (Section 6 "Depth", Table 3, Appendix C.14, Table 13); stages `validate`, `run`, `render` | `e23_depth.json`, `e23_depth.md`, `e23_depth_run.jsonl`, `e23_depth_run_runs.jsonl` | n/r | `e23_render.py` |
| `e23_validate.py` | validation of the deep native members, registered before the E23 run | `e23_validate.json`, `e23_validate.md` | 32 min |  |
| `e23_t120.py` | E23 at a doubled 120 s budget (Table 14) | `e23_depth_t120.md`, `e23_depth_t120_p0.jsonl`, `e23_depth_t120_p1.jsonl` | n/r |  |
| `e23_rigor.py` | the proofs behind Table 3 re-established in outward-rounded arithmetic, as E22 does for Table 2 | `e23_rigor.md`, `e23_rigor_rows.jsonl` | n/r |  |
| `e24_genbab.py` | GenBaB (alpha,beta-CROWN's branch and bound for general nonlinearities) against the native alpha-CROWN and beta-CROWN members on degree-3 + SiLU KANs (Appendix C.15, Table 15); stages `gates`, `run`, `audit`, `render` (helpers `e24_ops.py`, `e24_stages.py`) | `e24_genbab.json`, `e24_genbab.md`, `e24_genbab_round.{json,md}`, `e24_genbab_rows*.jsonl`, `e24_genbab_gates*.json`, `e24_genbab_audit.jsonl`, `e24_genbab_rerun.jsonl`, `e24_genbab_registration.json`, `e24_genbab_load.jsonl` | n/r | yes |

Run the experiments in numeric order: later ones reuse rows or cached networks
of earlier ones (E10, E12b and the benchmark export reuse the networks cached
by E9 and E12a-c; E15-E19 read the benchmark release; E19 and
`benchmarks/export.py --add-reference` read E15's rows). E19 runs in stages:
`python experiments/e19_native_crown.py alpha`, then `bab`, then
`python experiments/e19_audit.py`, then `python experiments/e19_native_crown.py
render`, which rebuilds `results/e19_native_crown.{json,md}` from the
`_alpha` and `_bab` rows. Then run `e8_summary.py` and the generators above.

The experiments added during the review (E20 to E24) come after E19, because
they read the benchmark release and the rows of E15, E18 and E19. E20, E23 and
E24 run the released alpha,beta-CROWN, so start them with the Python of the
E18 environment (see Requirements). E23 needs its networks first:
`python experiments/e23_train.py mnist`, `... cartpole`, `... lorenz`, then
`python experiments/e23_export.py`, then `python experiments/e23_validate.py`
and `experiments/e23_depth.py validate`, `run` and `render`. Each of these
experiments records its checks before the run and reports failed checks in
its `results/<id>.md`; `e8_summary.py` lists their JSON files but does not
read them. The renderers (`e20_render.py`, `e22_render.py`,
`e23_render.py`, `e21_pwa_opt.py --render-only`, `e24_genbab.py render`)
rebuild the reports from the cached rows without measuring; apart from the
time stamp, they reproduce the shipped reports exactly.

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
| `experiments/crown_deep.py` | CROWN, alpha-CROWN and beta-CROWN for KANs of any depth (E23); the depth-2 members above are unchanged |
| `experiments/e22_rigor.py` | outward-rounded interval arithmetic (python-flint) on the exact network: rational knots and coefficients, used by E22 and E23 |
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
differently. E20, E23 and E24 enforce a 60 s end-to-end limit per (method,
query) from the parent process, so their counts in particular depend on the
machine and its load; each records its CPU-load snapshots in a `*_load.jsonl`
file.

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
in `results/s0_bench_v2.md`.

The depth study (E23) adds 18 networks in the same format: MNIST, cart-pole
and Lorenz KANs of depth 2, 3 and 4, each in both arms
(`benchmarks/nets/<family>-e23-d<D>-<arm>.npz`, their property files in
`benchmarks/props/`, listed in `benchmarks/e23_index.json`). `python benchmarks/export.py --v2` regenerates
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
| `lean/KanVerify/BSpline.lean` | B-splines on the uniform extended grid; Lemma 1 (KANs are piecewise with zero tails) |
| `lean/KanVerify/Bridge.lean` | Lemma 2(iii), Theorem 1 and Corollary 1 for actual B-spline KANs, with no piecewise hypothesis left |
| `lean/KanVerify/CaseSplits.lean` | Lemma 2 (knot-cell case splits), parts (i) to (iv) |
| `lean/KanVerify/ChordGap.lean` | the chord interpolation error of a C^2 function is quadratically small in the interval width (constant 1/4) |
| `lean/KanVerify/ChordOptimal.lean` | Lemma 3(iii): optimality of the chord slope for convex or concave edges |
| `lean/KanVerify/ExactReach.lean` | Theorem 1 (exact degree-1 reachability) |
| `lean/KanVerify/Hinge.lean` | Proposition 3 (native against hinge-wise relaxation of a degree-1 edge) |
| `lean/KanVerify/KanLayer.lean` | the KAN layer: soundness of the relaxed star rule for one layer (Theorem 2), and the exact affine case used by exact mode (Theorem 1) |
| `lean/KanVerify/LieDischarge.lean` | Proposition 2 (sound Lie-derivative discharge) |
| `lean/KanVerify/LieSmooth.lean` | smoothness of degree k >= 2 edges, the last clause of Proposition 2 |
| `lean/KanVerify/Offsets.lean` | offsets and gap of the parallel relaxation (Lemma 3(i), (ii)) |
| `lean/KanVerify/SharpGap.lean` | Lemma 4 (quadratic relaxation gap) with the sharp constant M2 h^2/8 and its equality case |
| `lean/KanVerify/SoundCompose.lean` | Theorem 2 (soundness of the lifted star) in full, including composition over layers |
| `lean/KanVerify/Tails.lean` | Proposition 1 (unsound extrapolation of the zero tails) |
| `lean/KanVerify/Witness.lean` | Corollary 1 (decision procedure with counterexamples) |
| `lean/KanVerify/PolyBound.lean` | derivative bounds for polynomials in centered form by interval arithmetic on the coefficients |
| `lean/KanVerify/ReachTube.lean` | multi-step reach tubes for KAN-ODEs (discrete time, explicit Euler) |
| `lean/KanVerify/Relaxation.lean` | the parallel (same-slope) affine relaxation and its certified instantiation by Lipschitz sampling, the soundness statement of `kanverify.relax.parallel_relax` |
| `lean/KanVerify/Sampling.lean` | certified extrema by Lipschitz sampling |
| `lean/KanVerify/Star.lean` | star sets and their exact transformations under affine maps and halfspace refinement |
| `lean/KanVerify.lean` | root file; imports all of the above and maps every statement of the paper to its Lean name |

## Repository layout

| path | contents | size |
|---|---|---|
| `kanverify/` | the verifier (NumPy and SciPy): splines, KAN model, star sets, certified relaxations, reachability, verification | 8 files, 67 kB |
| `experiments/` | one script per experiment (E1-E24), the other members of the family, shared helpers, and the table and figure generators | 73 files, 3.4 MB |
| `results/` | cached measurement rows (`<id>.json`, `*.jsonl`), rendered reports with their checks (`<id>.md`), per-query vectors (`*_vectors.npz`), figures, LaTeX tables, and `SUMMARY.md` | 216 files, 240 MB |
| `benchmarks/` | the benchmark release: 26 networks, property files, query sets, exporter; the 18 depth-study networks of E23 (`*-e23-*`, `e23_index.json`) | 132 files, 14.8 MB |
| `lean/` | Lean 4 / mathlib development of the statements of the paper | 25 files, 238 kB |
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
* The reports of E20 to E24 already replaced home-directory prefixes in
  recorded paths and command lines by `<directory>` and the command lines of
  unrelated processes in their CPU-load snapshots by `<other process>`. No
  number was changed.
* Some `results/*.md` files contain drafting aids (e.g. blocks headed
  "PAPER UPDATE"); they restate numbers from the same JSON rows.

## Licence

This artifact is released under the MIT License; see `LICENSE`.

The query files under `benchmarks/props/` (and the vectors under `results/`)
contain test points from public datasets, which stay under their own terms:

* Dry Bean (2020), <https://doi.org/10.24432/C50S4B>, CC BY 4.0;
* MAGIC Gamma Telescope (R. Bock, 2004), <https://doi.org/10.24432/C52C8B>,
  CC BY 4.0;
* Breast Cancer Wisconsin (Diagnostic) (Wolberg, Mangasarian, Street and
  Street, 1993), <https://doi.org/10.24432/C5DW2B>, CC BY 4.0;
* Fashion-MNIST (Zalando SE),
  <https://github.com/zalandoresearch/fashion-mnist>, MIT;
* MNIST (Y. LeCun, C. Cortes and C. J. C. Burges).

The points were subsampled from these datasets, and the property files record
the normalization applied to them.
