"""E8 -- summary aggregator (DESIGN.md sec 14).

Reads every ``results/<id>.json`` named in ``EXPERIMENTS`` (E1-E7 originally;
E9-E14 as later design documents landed) and renders
``results/SUMMARY.md``: the numbers the paper quotes, each with its source file
and row key; a soundness-check matrix (experiment x check -> PASS/FAIL/not
run); the wall-clock table (budget vs actual); and the figure inventory.

**This script measures nothing.**  No training, no reachability, no sampling,
no figures: it imports ``common`` only for the cache round-trip (``read_rows``,
``write_rows``, ``md_table``, ``write_md``) and the results paths.  It is the
only script that reads another experiment's output, and it reads *artifacts,
not code*, so all the others stay independently runnable in parallel.

Three consequences of that, and they are deliberate:

* A missing ``results/<id>.json`` is reported as "not yet run", never an error.
  A half-written one (a parallel run mid-flush) is reported as "unreadable",
  also not an error.
* Every number rendered is read from a JSON row; nothing is re-typed.  The
  wall-clock *budgets* are parsed out of ``DESIGN.md`` sec 16 rather than
  transcribed, for the same reason.  (The figure inventory below is a list of
  identifiers -- stems, producing scripts, captions -- not measurements;
  whether each figure exists, and in which formats, is read off disk.)
* Because each experiment owns its own row schema, the extractors here are
  tolerant (field aliases, normalised key matching).  When a lookup fails
  against a file that *does* exist, the row says "not found" and prints what it
  looked for -- it never silently renders a blank.

The aggregator additionally **re-derives** soundness straight from the cached
rows instead of trusting each script's own ``checks`` dict -- X1 certified box
contains sampled box, X2 certified margin <= attack margin, X3 no row
self-reports ``sound=false``, X4 the deliberately-broken extrapolating
propagator really is unsound (a vacuous demonstration would be worse than
none) -- and it surfaces every check id it finds even if this file never heard
of it, so a FAIL cannot hide behind a naming mismatch.

CLI: ``--render-only`` is accepted and is a no-op; this script is render-only by
construction.  Runtime < 1 s.
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common
import common as C                                             # noqa: E402

ID = "SUMMARY"
DESIGN = Path(__file__).resolve().parent / "DESIGN.md"
DESIGN2 = Path(__file__).resolve().parent / "DESIGN2.md"
DESIGN3 = Path(__file__).resolve().parent / "DESIGN3.md"
DESIGN4 = Path(__file__).resolve().parent / "DESIGN4.md"

NOT_RUN = "not yet run"
UNREADABLE = "unreadable"
NOT_FOUND = "not found"

# ---------------------------------------------------------------- registries

# (experiment id == results/<id>.json stem, short label, script)
EXPERIMENTS = [
    ("e1_exactness", "E1", "e1_exactness.py"),
    ("e2_splitting", "E2", "e2_splitting.py"),
    ("e3_structure", "E3", "e3_structure.py"),
    ("e4_zero_tail", "E4", "e4_zero_tail.py"),
    ("e5_cs1_pendulum", "E5-CS1", "e5_cs1_pendulum.py"),
    ("e5_cs2_toy", "E5-CS2", "e5_cs2_toy.py"),
    ("e5_cs3_lv", "E5-CS3", "e5_cs3_lv.py"),
    ("e5_cs4_feynman", "E5-CS4", "e5_cs4_feynman.py"),
    ("e5_cs4b_rbf", "E5-CS4b", "e5_cs4b_rbf.py"),
    ("e5_cs5_tabular", "E5-CS5", "e5_cs5_tabular.py"),
    ("e6_milp", "E6", "e6_milp.py"),
    ("e7_price", "E7", "e7_price.py"),
    # DESIGN2.md sec 2-3.  DESIGN2 sec 5 claims this aggregator "picks up both
    # new files with no change"; it does not -- EXPERIMENTS is a registry, not
    # a glob, deliberately (an unlisted results/*.json is a file nobody vouched
    # for).  Registering them here is the change that claim assumed.
    ("e9_mnist", "E9", "mnist.py + e9_mnist.py"),
    ("e10_competitors", "E10", "e10_competitors.py"),
    # DESIGN3.md sec 1-4 and DESIGN4.md sec 1-2 repeat DESIGN2 sec 5's claim
    # that this aggregator "picks all four up with no change".  It still does
    # not, and for the same reason: the list above is a registry, not a glob.
    # Until an id appears here its JSON is a file nobody vouched for, and it is
    # named in the "not paper inputs" line of section 3 rather than read.  These
    # eight are vouched for -- the paper and the tutorial quote them -- so they
    # are registered, which is the change every one of those claims assumed.
    ("e11_lie", "E11-lie", "e11_lie.py"),
    ("e11_slope", "E11-slope", "e11_slope.py"),
    # E11c: E11's cubic-arm discharge refined to completion (34/34); Section
    # 6, Fig. 2(d) and App. B.5 quote it.
    ("e11c_lie_deep", "E11c", "e11c_lie_deep.py"),
    ("e12a_fashion", "E12a", "e12a_fashion.py"),
    ("e12b_depth2", "E12b", "e12b_depth2.py"),
    ("e12c_tabular", "E12c", "e12c_tabular.py"),
    ("e12d_gallery", "E12d", "e12d_gallery.py"),
    ("e13_crown", "E13", "e13_crown.py + crown_member.py"),
    ("e14_reachtube", "E14", "e14_reachtube.py"),
    # Section 6 rework: benchmark release v2 (S0), the member x benchmark
    # matrix (E15), the first convert-to-ReLU baseline (E16, appendix only)
    # and the split-cap sweep (E17).  Registered because Table 2, Fig. 2 and
    # the appendices quote them.
    ("s0_bench_v2", "S0", "benchmarks/export.py --v2 + bench_v2.py"),
    ("e15_matrix", "E15", "e15_matrix.py + bench_v2.py"),
    ("e16_relu", "E16", "e16_relu.py"),
    ("e17_splitcap", "E17", "e17_splitcap.py"),
    # E18: KAN-native verification vs the equivalent ReLU network on all 26
    # instances.  ablation table (Appendix B) row 6, Section 6 and the ReLU-comparison appendix
    # quote it.
    ("e18_relu_compare", "E18", "e18_relu_compare.py"),
    # E19: native alpha-CROWN and BaB with beta multipliers for KANs on the
    # Table 2 query set.  Its audit (`e19_native_crown_audit.json`) is read by
    # claims 19-n and 19-o as a derived cross-check, not a separate run.
    ("e19_native_crown", "E19",
     "e19_native_crown.py + alpha_crown_member.py + beta_crown_member.py "
     "+ e19_audit.py"),
]

# (F-id, figure stem, produced by, appears as).  Stems are identifiers from
# DESIGN.md sec 2-13 and DESIGN2.md sec 4; existence and format are read off
# disk, never assumed.
FIGURE_INVENTORY = [
    ("F1", "f1_reach_sets", "e1_exactness.py",
     "F1 reach-set panels, exact/hybrid/approx overlay"),
    ("F2", "f2_edge_anatomy", "e4_zero_tail.py",
     "F2 one-edge anatomy: pieces, knots, parallel bounds, zero tails"),
    ("F3", "f3_verified_fraction_e1", "e1_exactness.py",
     "F3 verified fraction vs eps (annulus)"),
    ("F3", "f3_verified_fraction_cs5", "e5_cs5_tabular.py",
     "F3 verified fraction vs eps (moons, tab4)"),
    ("F4", "f4_structural_scaling", "e3_structure.py",
     "F4 structural scaling, 4 axes x {stars, time}"),
    ("F5", "f5_gap_vs_h", "e2_splitting.py",
     "F5 gap vs h, log-log, slope-2 reference"),
    ("F6", "f6_cs1_pendulum", "e5_cs1_pendulum.py", "F6 case study CS1"),
    ("F6", "f6_cs2_toy", "e5_cs2_toy.py", "F6 case study CS2"),
    ("F6", "f6_cs3_lv", "e5_cs3_lv.py", "F6 case study CS3"),
    ("F6", "f6_cs4_feynman", "e5_cs4_feynman.py", "F6 case study CS4"),
    ("F6 (optional)", "f6_cs4b_rbf", "e5_cs4b_rbf.py",
     "F6 case study CS4b -- DESIGN sec 11 marks this one not required"),
    ("--", "e1_margin_scatter", "e1_exactness.py",
     "unnumbered: certified vs attack margin scatter"),
    ("--", "e6_milp_vs_star", "e6_milp.py", "unnumbered: MILP vs star cost"),
    ("--", "f_price_of_verifiability", "e7_price.py",
     "unnumbered: price of verifiability"),
    ("F7", "f7_mnist_certified", "e9_mnist.py",
     "F7 MNIST certified fraction vs eps + certified-vs-attack scatter "
     "(DESIGN2 sec 4)"),
    ("F8", "f8_competitors", "e10_competitors.py",
     "F8 competitor Pareto / enclosure bars / MNIST panel (DESIGN2 sec 4)"),
    # DESIGN3.md sec 5 and DESIGN4.md sec 3.  These stems are written through
    # `C.save_fig("tutorial/<stem>")`, i.e. into `results/figures/tutorial/`, so
    # the inventory carries the subdirectory in the stem -- existence and format
    # are still read off disk below, from that path, never assumed.  (The paper
    # places nine of them; f13, f15 and f9 are tutorial-only, which is a fact
    # about where they appear, not about whether they exist.)
    ("F9", "f9_lie", "e11_lie.py",
     "F9 Lie-derivative / barrier certificate panels (tutorial only)"),
    ("F10", "tutorial/f10_fashion_gallery", "e12a_fashion.py",
     "F10 Fashion-MNIST gallery: image, margin vs eps, delta heat map, "
     "perturbed image (DESIGN3 sec 5)"),
    ("F11", "tutorial/f11_fashion_certified", "e12a_fashion.py",
     "F11 Fashion-MNIST certified fraction + margin scatter (DESIGN3 sec 5)"),
    ("F12", "tutorial/f12_depth2_fix", "e12b_depth2.py",
     "F12 depth-2 fix: activation histogram vs support, training, margins "
     "(DESIGN3 sec 5)"),
    ("F13", "tutorial/f13_depth2_cost", "e12b_depth2.py",
     "F13 depth-2 cost: phase breakdown, program size (DESIGN3 sec 5; "
     "tutorial only)"),
    ("F14", "tutorial/f14_tabular_certified", "e12c_tabular.py",
     "F14 tabular certified accuracy vs eps, 3 datasets (DESIGN3 sec 5)"),
    ("F15", "tutorial/f15_tabular_pca", "e12c_tabular.py",
     "F15 tabular PCA scatter coloured by certified radius (DESIGN3 sec 5; "
     "tutorial only)"),
    ("F16", "tutorial/f16_tabular_witness", "e12c_tabular.py",
     "F16 tabular adversarial witnesses as feature deltas (DESIGN3 sec 5)"),
    ("F17", "tutorial/f17_gallery_annulus", "e12d_gallery.py",
     "F17 annulus: boundary + certified boxes + witness arrows; radius field "
     "(DESIGN3 sec 5)"),
    ("F18", "tutorial/f18_gallery_moons", "e12d_gallery.py",
     "F18 two-moons: the same two panels (DESIGN3 sec 5)"),
    ("F19", "tutorial/f19_crown_family", "e13_crown.py",
     "F19 CROWN in the family: ladder by depth; cost vs tightness "
     "(DESIGN4 sec 3)"),
    ("F20", "tutorial/f20_reachtube", "e14_reachtube.py",
     "F20 LV reach tube: certified tube + T/U sets + sampled trajectories; "
     "the price of merging (DESIGN4 sec 3)"),
]

# Canonical soundness checks per experiment, from DESIGN.md's "MUST PASS"
# blocks.  `aliases` are matched against whatever key the producing script
# actually used (normalised, substring-tolerant); unmatched keys found in the
# file are appended to the matrix as "extra" rows so nothing hides.
CHECKS = {
    "e1_exactness": [
        ("S1", "(pwl, exact): zero UNKNOWN at every radius", ["s1"]),
        ("S2", "every FALSIFIED has a confirmed counterexample (margin-0 "
               "exact rows counted separately)", ["s2"]),
        ("S3", "certified margin <= attack margin + 1e-6, every row", ["s3"]),
        ("S4", "certified_vs_attainable sound=True, every row", ["s4"]),
        ("S5", "(pwl, exact) mean margin_width in [0.99, 1.10]", ["s5"]),
        ("S6", "no row split_truncated", ["s6"]),
    ],
    "e2_splitting": [
        ("A-slope", "part A random-edge log-log slope in [1.85, 2.10]",
         ["aslope", "slopea", "randomslope", "slope_random", "partaslope"]),
        ("A-margin", "sampling_margin / gap_max < 0.05 for every j in the fit",
         ["amargin", "samplingmargin", "marginfloor", "margin_gate"]),
        ("C-slope", "part C hybrid_gap vs h slope in [1.7, 2.3] for G >= 4",
         ["cslope", "slopec", "hybridslope", "gridslope"]),
        ("D-lemma6", "Lemma 6: degree-2 chord suboptimality <= 1e-6",
         ["dlemma6", "lemma6", "chordoptimal", "deg2", "degree2"]),
    ],
    "e3_structure": [
        ("A-const", "star count exactly constant across m in each family",
         ["aconst", "constant", "constancy", "flat", "invariant"]),
        ("A-time", "max/min wall time across m < 2.0 for [2,6,m]",
         ["atime", "timeflat", "flat", "timing", "timeratio", "walltime"]),
        ("trunc", "no split_truncated in any panel",
         ["trunc", "notruncation", "split"]),
        ("stars-out", "stars_out == per_layer[-1] on every query",
         ["starsout", "perlayer", "consistency"]),
    ],
    "e4_zero_tail": [
        ("in-grid", "in-grid box: both propagators agree to 1e-9",
         ["ingrid", "agree", "agreement"]),
        ("contain", "kanverify's certified interval contains the sampled one on "
                    "both instances",
         ["contain", "kanverifysound", "enclos", "sound"]),
        ("flip", "extrapolating propagator does NOT contain the sampled range "
                 "out of grid (the false ROBUST)",
         ["flip", "extrap", "unsound", "falserobust"]),
        ("trained", "trained pwl net, box escaping the grid: sound=True",
         ["trained", "e1net", "prop1iii"]),
    ],
    "e5_cs1_pendulum": [
        ("sound", "every box sound=True; certified interval contains sampled",
         ["sound", "contain"]),
        ("P3-14", "P3 at limit 14.0 proved on all 64 boxes (cubic/hybrid and "
                  "pwl/exact)", ["p314", "p3_14", "limit14", "p3proved"]),
        ("P3-13", "P3 at limit 13.0 NOT proved on at least one box (the check "
                  "is not vacuous)", ["p313", "p3_13", "limit13", "vacuous"]),
        ("trunc", "no split_truncated", ["trunc", "split"]),
        ("rmse", "raw test RMSE <= 0.003 barrier, <= 0.05 controller",
         ["rmse", "fit", "accuracy"]),
    ],
    "e5_cs2_toy": [
        ("sound", "every box sound=True", ["sound"]),
        ("exact-ratio", "pwl/exact mean width ratio <= 1.05",
         ["exactratio", "widthratio", "ratio"]),
        ("hybrid<approx", "cubic/hybrid tighter than cubic/approx on >= 90% "
                          "of boxes", ["hybridlt", "hybridvsapprox", "90"]),
        ("Q2", "Q2 verdicts identical across modes where all three prove",
         ["q2", "monoton", "ladder"]),
    ],
    "e5_cs3_lv": [
        ("sound", "every box sound=True", ["sound"]),
        ("euler", "euler_star contains x + dt*net(x) for 20 sampled inputs",
         ["euler", "onestep", "startrick"]),
        ("R1-ratio", "pwl/exact width ratio <= 1.05 on R1",
         ["r1ratio", "r1", "widthratio", "ratio"]),
        ("R2", "R2 proved on all 20 sub-boxes (pwl/exact, cubic/hybrid)",
         ["r2", "positivity"]),
        ("trunc", "no split_truncated", ["trunc", "split"]),
    ],
    "e5_cs4_feynman": [
        ("sound", "every box sound=True", ["sound"]),
        ("V1", "V1 proved on all 64 boxes for >= 1 configuration per shape",
         ["v1", "proved"]),
        ("exact-ratio", "pwl/exact width ratio <= 1.05",
         ["exactratio", "widthratio", "ratio"]),
    ],
    "e5_cs4b_rbf": [
        ("sound", "certified_vs_attainable sound=True on all 64 boxes",
         ["sound"]),
        ("rmse", "test RMSE <= 0.05 (standardised)", ["rmse", "fit"]),
    ],
    "e5_cs5_tabular": [
        ("S1", "exact mode: zero UNKNOWN at every radius, each net", ["s1"]),
        ("S2", "every FALSIFIED has a confirmed counterexample", ["s2"]),
        ("S3", "certified margin <= attack margin + 1e-6", ["s3"]),
        ("S4", "certified_vs_attainable sound=True", ["s4"]),
        ("S5", "exact-mode mean margin_width in [0.99, 1.10]", ["s5"]),
        ("S6", "no row split_truncated", ["s6"]),
    ],
    "e6_milp": [
        ("verdicts", "MILP and star verdicts agree on every query",
         ["verdict", "agree"]),
        ("margins", "|milp_margin - star_margin| <= 1e-5 * max(1, |star|)",
         ["margin", "gap"]),
        # "reproduc" before "witness": a file carrying both
        # `witness_reproduces` (this gate) and `witness_margin_agrees`
        # (a different one) must not map the gate onto the wrong key.
        ("argmin", "MILP argmin re-run through the network reproduces its "
                   "objective to 1e-6", ["argmin", "reproduc", "witness"]),
        ("attack", "both margins <= attack margin + 1e-6",
         ["attack", "ceiling"]),
    ],
    "e7_price": [
        ("trains", "every configuration trains without raising",
         ["train", "noerror", "ran"]),
        ("3-seeds", "every reported number is a mean over exactly three seeds "
                    "with its std", ["seed", "threeseed", "3seed", "std"]),
    ],
    # DESIGN2.md sec 2.9's MUST-PASS block.  E9 writes `meta.checks` as a list
    # of {name, passed, detail}; the ids are embedded in the name string, so
    # the aliases below are matched substring-wise against it.
    "e9_mnist": [
        ("D1", "MNIST parses exactly: shapes, IDX magics, pixel range, 256 "
               "distinct levels", ["d1", "mnistparses", "shapes"]),
        ("D2a", "G* selection recorded both scores and picked the argmax",
         ["d2a", "gstar", "gselection"]),
        ("D2b", "parameter counts match DESIGN2 sec 1.2 exactly",
         ["d2b", "parametercountsmatch"]),
        ("D2c", "weight cache round-trips bit-for-bit (SHA-256)",
         ["d2c", "cacheroundtrip", "roundtrip"]),
        # S10 BEFORE S1, for the same reason e6_milp orders "reproduc" before
        # "witness": the canonical id "S1" substring-matches E9's
        # `S10 parameter counts...` key as readily as its own `S1 sparse
        # path...` key, and the matcher consumes whichever it sees first.
        # Letting S10 claim its key first leaves S1 exactly one candidate.
        ("S10", "parameter counts and weights_sha256 recorded per arm",
         ["s10", "parametercountsandweights"]),
        ("S1", "BLOCKING: the sparse path equals kanverify's dense "
               "reach(mode=approx); only storage differs",
         ["s1", "sparsepath", "sparsevsdense"]),
        ("S2", "certified margin <= attacked margin + 1e-6, every query",
         ["s2", "certifiedmarginattacked"]),
        ("S3", "certified logit box contains the sampled one (tol 1e-7), "
               "tighten=True rows", ["s3", "certifiedlogitbox"]),
        ("S4", "every FALSIFIED carries a confirmed counterexample "
               "(Corollary 1)", ["s4", "falsified", "counterexample"]),
        ("S5", "every ROBUST query survives the attack (attack_margin > 0)",
         ["s5", "robustsurvives"]),
        ("S6", "grouped == ungrouped relaxation, bit-for-bit",
         ["s6", "groupedungrouped"]),
        ("S7", "monotone tightening: margin(tighten=True) >= "
               "margin(False) - 1e-9", ["s7", "monotonetightening"]),
        ("S8", "cubic clean test accuracy >= 0.90 on the full 10,000-image "
               "test set", ["s8", "cleantestaccuracy"]),
        ("S9", "certified fraction never exceeds the empirical robust "
               "fraction", ["s9", "certifiedfractionnever"]),
    ],
    # DESIGN2.md sec 3.6's MUST-PASS block.  E10 writes `meta.checks` as a
    # dict of {C<n>_<name>: {pass_: bool|None, ...}}; `pass_` normalises to
    # the verdict and C9's `null` renders as "not run", which is the honest
    # rendering of "E9's JSON was absent when E10 measured".
    "e10_competitors": [
        ("C1", "every reported bound respects the attainable floor (bound <= "
               "attack margin + 1e-6; certified interval contains the sampled "
               "one)", ["c1", "boundrespectsattainable", "floor"]),
        ("C2", "star-approx >= ibp_plain on every robustness query (gated "
               "against plain IBP only, never against elide)",
         ["c2", "starapproxgeibp"]),
        ("C3", "no ROBUST verdict on a query with a confirmed "
               "misclassification", ["c3", "norobustwherewitness"]),
        ("C4", "every FALSIFIED verdict carries a witness re-executed through "
               "the true network", ["c4", "falsifiedwitness"]),
        ("C5", "reproduces the cached kanverify rows of E1/E5, matched by "
               "geometry", ["c5", "reproducescached"]),
        ("C6", "the flipped big-M orientation is caught and the trap is not "
               "vacuous", ["c6", "bigmtrap", "bigm"]),
        ("C7", "every reported MILP bound is res.mip_dual_bound, never "
               "res.fun under a timeout", ["c7", "milpbounddual", "dualbound"]),
        ("C8", "one MILP solution per (bench, K) re-executed through the true "
               "network, per layer and per output coordinate",
         ["c8", "milpincumbentreexecuted", "incumbent"]),
        # E10 recorded `pass_: null` here because results/e9_mnist.json had
        # not been written when it measured; that renders as "not run", which
        # is the honest state OF E10'S RUN.  The comparison itself is closed
        # in claim P8, which reads both JSONs.
        ("C9", "E10's MNIST weights_sha256 equals E9's cubic arm (deferred by "
               "E10, closed in claim P8)",
         ["c9", "mnistweightssha", "weightssha"]),
    ],
}

AGG_KINDS = {"agg", "aggregate", "summary", "total", "overall", "mean",
             "headline", "meta", "aggd", "aggregated"}
CHECK_KINDS = {"check", "checks", "soundness", "gate", "mustpass"}


# ------------------------------------------------------------------ plumbing

def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def fnum(v):
    """Render a JSON scalar without inventing precision it does not have."""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


class Store:
    """Lazy, fault-tolerant reader for the other experiments' caches."""

    def __init__(self):
        self._cache, self.state = {}, {}
        # Provenance: the producing script's own ``meta.written`` stamp and the
        # file mtime, per input.  Recorded so every number in SUMMARY.md is
        # traceable to a *specific version* of an artifact, and so a summary
        # rendered before an experiment re-landed can be spotted as stale
        # rather than quietly quoting superseded numbers.
        self.stamp, self.mtime = {}, {}

    def get(self, eid):
        if eid not in self._cache:
            try:
                p = C.read_rows(eid)
                self._cache[eid], self.state[eid] = p, "ok"
                self.stamp[eid] = meta(p).get("written")
                try:
                    self.mtime[eid] = (C.RESULTS / f"{eid}.json").stat().st_mtime
                except OSError:
                    self.mtime[eid] = None
            except FileNotFoundError:
                self._cache[eid], self.state[eid] = None, NOT_RUN
            except (json.JSONDecodeError, ValueError, OSError) as exc:
                self._cache[eid] = None
                self.state[eid] = f"{UNREADABLE} ({type(exc).__name__})"
        return self._cache[eid]

    def stale(self):
        """Inputs whose JSON is newer than the SUMMARY.md this run replaces --
        i.e. experiments that re-landed since the last render."""
        try:
            prev = (C.RESULTS / f"{ID}.md").stat().st_mtime
        except OSError:
            return []
        return sorted(e for e, t in self.mtime.items()
                      if t is not None and t > prev)


def rows(p):
    r = (p or {}).get("rows")
    return [x for x in r if isinstance(x, dict)] if isinstance(r, list) else []


def meta(p):
    m = (p or {}).get("meta")
    return m if isinstance(m, dict) else {}


def match(rv, want):
    """Row-field match: exact first, then case-insensitive substring."""
    if isinstance(want, (list, tuple, set)):
        return any(match(rv, w) for w in want)
    if rv is None:
        return want is None
    if isinstance(want, bool) or isinstance(rv, bool):
        return bool(rv) is bool(want)
    if isinstance(want, str) and isinstance(rv, str):
        return _norm(rv) == _norm(want) or (_norm(want) in _norm(rv))
    if isinstance(want, str) or isinstance(rv, str):
        try:
            return abs(float(rv) - float(want)) <= 1e-12
        except (TypeError, ValueError):
            return _norm(rv) == _norm(want)
    try:
        return abs(float(rv) - float(want)) <= 1e-12
    except (TypeError, ValueError):
        return False


def field(row, aliases):
    """(key, value) for the first alias present; exact match wins, then a
    substring match so ``cert_lo`` finds ``cert_lo_raw``."""
    keys = {_norm(k): k for k in row}
    for a in aliases:
        k = keys.get(_norm(a))
        if k is not None and row[k] is not None:
            return k, row[k]
    for a in aliases:
        na = _norm(a)
        if len(na) < 3:          # a 1-2 char alias must match exactly: "G"
            continue             # substring-matched "corr_log", once.
        for nk, k in sorted(keys.items()):
            if na in nk and row[k] is not None:
                return k, row[k]
    return None, None


def kind_of(r):
    return _norm(r.get("kind", r.get("row", "")))


def is_agg_kind(k):
    """Aggregate rows: ``agg``/``summary``/``aggD``, and the ``*_config`` /
    ``*_summary`` per-configuration rows the E5 scripts write."""
    return (k in AGG_KINDS or k.startswith("agg") or k.endswith("agg")
            or k.endswith("config") or k.endswith("summary")
            or k.endswith("total"))


def select(p, agg=None, **flt):
    """Rows matching ``flt``.  ``agg=True`` keeps aggregate rows only,
    ``agg=False`` per-query rows only, ``None`` keeps everything."""
    out = []
    for r in rows(p):
        k = kind_of(r)
        if agg is True and not is_agg_kind(k):
            continue
        if agg is False and (is_agg_kind(k) or k in CHECK_KINDS):
            continue
        if all(match(field(r, [k2])[1], v) for k2, v in flt.items()):
            out.append(r)
    return out


def qrows(p, **flt):
    """Per-query rows: not aggregates, and carrying a ``status`` verdict."""
    return [r for r in select(p, agg=False, **flt) if r.get("status") is not None]


def vals(rs, aliases):
    out = []
    for r in rs:
        _, v = field(r, aliases)
        if _isnum(v):
            out.append(float(v))
    return out


def md_table(rs, cols):
    """``C.md_table`` with pipes escaped.

    Measured values and gate descriptions legitimately contain ``|`` (absolute
    values, ``|f_net| <= 1``); unescaped they silently split a row into extra
    columns.  ``common.py`` is read-only, so the escaping happens here.
    """
    return C.md_table([{k: (v.replace("|", "\\|") if isinstance(v, str) else v)
                        for k, v in r.items()} for r in rs], cols)


def stats(xs):
    n = len(xs)
    return (sum(xs) / n, min(xs), max(xs), n) if n else (None, None, None, 0)


# --------------------------------------------------------- claim extraction

class Missing(Exception):
    """Raised by an extractor when the file exists but the number does not."""


def need(xs, what):
    if not xs:
        raise Missing(what)
    return xs


def mean_str(rs, aliases, what):
    xs = need(vals(rs, aliases), what)
    m, lo, hi, n = stats(xs)
    if n == 1:
        return fnum(m)
    return f"{m:.6g}  (min {lo:.6g}, max {hi:.6g}, n={n})"


def count_status(p, status, **flt):
    rs = need(qrows(p, **flt), f"per-query rows {flt}")
    k = sum(1 for r in rs if _norm(r.get("status")) == _norm(status))
    return k, len(rs)


def series(p, x_aliases, y_aliases, agg=None, **flt):
    """``x: y`` pairs sorted by x -- the shape every scaling claim needs."""
    pairs = []
    for r in select(p, agg=agg, **flt):
        _, x = field(r, x_aliases)
        _, y = field(r, y_aliases)
        if _isnum(x) and _isnum(y):
            pairs.append((float(x), float(y)))
    need(pairs, f"({x_aliases[0]}, {y_aliases[0]}) pairs {flt}")
    agg_map = {}
    for x, y in pairs:
        agg_map.setdefault(x, []).append(y)
    return [(x, agg_map[x]) for x in sorted(agg_map)]


def series_str(p, x_aliases, y_aliases, agg=None, **flt):
    ser = series(p, x_aliases, y_aliases, agg=agg, **flt)
    parts = []
    for x, ys in ser:
        u = sorted(set(ys))
        parts.append(f"{fnum(x)}:{fnum(u[0])}" if len(u) == 1
                     else f"{fnum(x)}:[{fnum(min(u))}-{fnum(max(u))}]")
    return ", ".join(parts)


def _grouped(p, x_al, y_al, g_al, **flt):
    groups, xs = {}, set()
    for r in select(p, agg=False, **flt):
        _, g = field(r, g_al)
        _, x = field(r, x_al)
        _, y = field(r, y_al)
        if g is None or not _isnum(x) or not _isnum(y):
            continue
        groups.setdefault(g, {})[float(x)] = float(y)
        xs.add(float(x))
    need(groups, f"({x_al[0]}, {y_al[0]}) grouped by {g_al[0]} {flt}")
    return groups, sorted(xs)


def const_str(p, x_al, y_al, g_al, **flt):
    """"Constant across the sweep" said properly: one value per group, and the
    count of groups that vary.  A min-max over groups would read as variation
    in the swept variable, which is the opposite of the claim."""
    groups, xs = _grouped(p, x_al, y_al, g_al, **flt)
    per, bad = [], 0
    for g in sorted(groups):
        vs = sorted(set(groups[g].values()))
        per.append(fnum(vs[0]) if len(vs) == 1 else "VARIES" + str(vs))
        bad += len(vs) != 1
    return (f"{', '.join(per)} (one per input point), identical at every "
            f"{x_al[0]} in {{{', '.join(fnum(x) for x in xs)}}}; "
            f"{bad} of {len(groups)} points vary")


def ratio_str(p, x_al, y_al, g_al, **flt):
    """max/min across the sweep, per group -- the shape of E3's timing gate."""
    groups, xs = _grouped(p, x_al, y_al, g_al, **flt)
    rs = []
    for g in sorted(groups):
        vs = [v for v in groups[g].values() if v > 0]
        if vs:
            rs.append(max(vs) / min(vs))
    need(rs, "positive values to take a ratio of")
    return (f"max/min across {len(xs)} values of {x_al[0]}: "
            + ", ".join(f"{r:.3g}" for r in rs)
            + f" (worst {max(rs):.3g} over {len(rs)} points)")


def scan(p, tokens, agg=None, **flt):
    """(key, value) for numeric fields whose name contains every token."""
    hits = []
    toks = [_norm(t) for t in tokens]
    for r in select(p, agg=agg, **flt):
        tag = ""
        for tk in ("series", "label", "name", "case", "task", "arm", "degree",
                   "G_min", "G", "shape", "property", "part", "panel"):
            k2, v2 = field(r, [tk])
            if k2 is not None and k2 not in flt and not isinstance(v2, list):
                sv = str(v2)
                tag = f"{k2}={sv[:26] + '~' if len(sv) > 27 else sv}."
                break
        for k, v in r.items():
            nk = _norm(k)
            if _isnum(v) and all(t in nk for t in toks):
                hits.append((f"{tag}{k}", float(v)))
    need(hits, f"numeric field containing {tokens} {flt}")
    seen, out = set(), []
    for k, v in hits:
        if (k, round(v, 12)) not in seen:
            seen.add((k, round(v, 12)))
            out.append((k, v))
    return out


def scan_str(p, tokens, agg=None, limit=4, **flt):
    hits = scan(p, tokens, agg=agg, **flt)
    if len(hits) == 1:
        return fnum(hits[0][1])
    return "; ".join(f"{k}={fnum(v)}" for k, v in hits[:limit]) + (
        f" (+{len(hits) - limit} more)" if len(hits) > limit else "")


# ---- the claims themselves ---------------------------------------------
# Each entry: (id, group, claim text, experiment id, row key, extractor).
# The extractor gets the loaded payload and returns a rendered string; it
# raises Missing when the file is there but the number is not.

def _e1_width(p, aliases, arm="pwl", mode="exact"):
    """Per-radius means when the experiment published them -- that is the
    quantity DESIGN's S5 gate is stated over, so quoting a per-query min/max
    instead would look like it contradicts a passing gate."""
    pairs, key = [], None
    for r in select(p, agg=True, arm=arm, mode=mode):
        _, e = field(r, ["eps"])
        k, v = field(r, aliases)
        if _isnum(e) and _isnum(v):
            pairs.append((float(e), float(v)))
            key = k
    if pairs:
        pairs.sort()
        m = sum(v for _, v in pairs) / len(pairs)
        return (f"{m:.6g} mean over {len(pairs)} radii (per-radius `{key}`: "
                + ", ".join(f"eps={fnum(e)}:{v:.5g}" for e, v in pairs) + ")")
    return mean_str(qrows(p, arm=arm, mode=mode), aliases, aliases[0])


def _cs3_r1(p):
    out = []
    for r in need(select(p, kind="r1"), "kind=r1 rows"):
        lab = label_of(r)
        for k, v in sorted(r.items()):
            if _isnum(v) and "widthratio" in _norm(k):
                out.append(f"{lab} {k}={fnum(v)}")
        for al in ("s_in_T", "in_T", "contained"):
            k, v = field(r, [al])
            if isinstance(v, bool):
                out.append(f"{lab} {k}={v}")
                break
    return "; ".join(need(out, "width ratio on the R1 rows"))


def _e1_witness(p):
    fal = [r for r in qrows(p, arm="pwl", mode="exact")
           if _norm(r.get("status")) == "falsified"]
    need(fal, "FALSIFIED rows in (pwl, exact)")
    ok = sum(1 for r in fal if field(r, ["cex_confirmed"])[1] is True)
    zero = sum(1 for r in fal
               if _isnum(field(r, ["margin"])[1])
               and abs(float(field(r, ["margin"])[1])) <= 1e-12)
    return f"{ok} / {len(fal)} confirmed; {zero} margin-0 boundary rows"


def _e1_unknown_by_cfg(p):
    out = []
    for arm, mode in (("pwl", "exact"), ("pwl", "approx"),
                      ("cubic", "hybrid"), ("cubic", "approx")):
        try:
            k, n = count_status(p, "UNKNOWN", arm=arm, mode=mode)
            out.append(f"{arm}/{mode} {k}/{n}")
        except Missing:
            continue
    return "; ".join(need(out, "per-configuration query rows"))


def _e1_width_by_cfg(p, aliases):
    out = []
    for arm, mode in (("pwl", "exact"), ("pwl", "approx"),
                      ("cubic", "hybrid"), ("cubic", "approx")):
        xs = vals(qrows(p, arm=arm, mode=mode), aliases)
        if xs:
            out.append(f"{arm}/{mode} {sum(xs) / len(xs):.6g}")
    return "; ".join(need(out, f"{aliases[0]} per configuration"))


def _e1_secs_by_cfg(p):
    out = []
    for arm, mode in (("pwl", "exact"), ("pwl", "approx"),
                      ("cubic", "hybrid"), ("cubic", "approx")):
        xs = vals(qrows(p, arm=arm, mode=mode), ["secs", "seconds", "time"])
        if xs:
            out.append(f"{arm}/{mode} {sum(xs) / len(xs):.4g}s")
    return "; ".join(need(out, "per-query seconds per configuration"))


def label_of(r, skip=()):
    """Short identifying label for an aggregate row."""
    bits = []
    for k in ("case", "net", "shape", "widths", "arm", "mode", "basis",
              "property", "prop", "ladder", "grid", "G", "eps"):
        _, v = field(r, [k])
        if _isnum(v) or (isinstance(v, str) and not isinstance(v, bool)):
            if k not in skip:
                bits.append(fnum(v) if _isnum(v) else str(v))
    return "/".join(dict.fromkeys(bits)) or str(r.get("kind", "row"))


def agg_fields(p, tokens, denom=("n_boxes", "n_pairs", "n_sub_boxes", "n"),
               limit=8, **flt):
    """``label: field=value`` over aggregate rows -- the shape every
    case-study count and mean needs."""
    out = []
    toks = [_norm(t) for t in tokens]
    for r in select(p, agg=True, **flt):
        _, tot = field(r, list(denom))
        for k, v in sorted(r.items()):
            if _isnum(v) and any(t in _norm(k) for t in toks):
                out.append(f"{label_of(r)} {k}={fnum(v)}"
                           + (f"/{fnum(tot)}" if _isnum(tot)
                              and k.startswith("n_") else ""))
    need(out, f"aggregate field matching {tokens} {flt}")
    return "; ".join(out[:limit]) + (f" (+{len(out) - limit} more)"
                                     if len(out) > limit else "")


def _mean_ratio(p, **flt):
    """Mean certified/sampled width ratio, per configuration when the
    experiment published one, else averaged over the per-box rows."""
    try:
        return agg_fields(p, ["mean_width_ratio", "meanratio"], **flt)
    except Missing:
        pass
    return mean_str(select(p, agg=False, **flt), ["width_ratio"],
                    f"width_ratio {flt}")


def _cs5_unknown(p):
    """UNKNOWN count per net, under whichever field CS5 used to name them."""
    for key in ("net", "case", "task", "dataset", "name"):
        out = []
        for net in ("moons", "tab4"):
            try:
                k, n = count_status(p, "UNKNOWN", mode="exact", **{key: net})
                out.append(f"{net} {k}/{n}")
            except Missing:
                continue
        if out:
            return "; ".join(out) + f" (grouped by `{key}`)"
    k, n = count_status(p, "UNKNOWN", mode="exact")
    return f"{k} / {n} over all exact-mode rows (no per-net field found)"


def tagged(p, tag, agg=None):
    """Rows carrying ``tag`` under whichever field the experiment used to name
    its property (``property``, ``prop``, ``q``, ``ladder``, ``kind``, ...).
    Each script owns its schema; this keeps the summary from depending on the
    one it happened to pick."""
    if tag is None:
        return select(p, agg=agg)
    for k in ("property", "prop", "q", "query", "ladder", "name", "label",
              "panel", "part", "case", "kind"):
        rs = select(p, agg=agg, **{k: tag})
        if rs:
            return rs
    return []


def proved_str(p, tag=None, tokens=("n_proved",), limit=8, denom_tok="n_"):
    """Proved counts for a property: the experiment's own aggregate count when
    it published one, else counted from the per-box verdicts."""
    out = []
    for exact in (True, False):     # exact key names first: "n_proved" must
        for r in tagged(p, tag, agg=True):     # not also drag in "n_proved13"
            _, tot = field(r, ["n_boxes", "n_pairs", "n_sub_boxes", "n_rungs",
                               "n"])
            for k, v in sorted(r.items()):
                hit = any((_norm(t) == _norm(k)) if exact
                          else (_norm(t) in _norm(k)) for t in tokens)
                if _isnum(v) and hit:
                    out.append(f"{label_of(r)} {k}={fnum(v)}"
                               + (f"/{fnum(tot)}" if _isnum(tot) else ""))
        if out:
            break
    if out:
        return "; ".join(out[:limit]) + (f" (+{len(out) - limit} more)"
                                         if len(out) > limit else "")
    rs = [r for r in need(tagged(p, tag, agg=False), f"rows tagged {tag!r}")
          if field(r, ["proved", "verdict", "status", "result"])[0]]
    need(rs, f"a proved/verdict field on rows tagged {tag!r}")
    kk, key = 0, "verdict/status/proved"
    for r in rs:
        k, v = field(r, ["proved", "verdict", "status", "result"])
        if k:
            key = k
        if v is True or (isinstance(v, str) and _norm(v) in (
                "proved", "robust", "true", "pass", "holds", "verified")):
            kk += 1
    kinds = ", ".join(sorted({str(r.get("kind", "?")) for r in rs}))
    return f"{kk} / {len(rs)} proved (per-row `{key}` over kind {kinds})"


def proved_by(p, tag, limit=12):
    """Per-configuration proved counts from the per-row verdicts.  CS2's Q2
    ladder is run in several geometries and modes; one pooled fraction over
    all of them would not be the number DESIGN asks for."""
    rs = [r for r in need(tagged(p, tag, agg=False), f"rows tagged {tag!r}")
          if field(r, ["proved", "verdict"])[0]]
    need(rs, f"a proved/verdict field on rows tagged {tag!r}")
    groups = {}
    for r in rs:
        _, v = field(r, ["proved", "verdict"])
        g = "/".join(str(r[k]) for k in
                     ("net", "config", "arm", "mode", "geom", "cell")
                     if k in r and not isinstance(r[k], (list, dict)))
        d = groups.setdefault(g or "all", [0, 0])
        d[1] += 1
        d[0] += (v is True or (isinstance(v, str) and _norm(v) in
                               ("proved", "true", "pass", "holds")))
    out = [f"{g} {a}/{b}" for g, (a, b) in sorted(groups.items())]
    tot = sum(a for a, _ in groups.values()), sum(b for _, b in groups.values())
    return (f"{tot[0]}/{tot[1]} overall -- " + "; ".join(out[:limit])
            + (f" (+{len(out) - limit} more)" if len(out) > limit else ""))


def _is_proved(v):
    return v is True or (isinstance(v, str) and _norm(v) in
                         ("proved", "true", "pass", "holds", "verified"))


def _cs2_q2(p):
    """CS2's Q2 ladder, split the way the artifact splits it.

    The ladder DESIGN specifies uses *touching* slabs, and the rows carry
    ``true_holds``: the ordering is false for the true f on every one of those
    pairs, so nothing could prove them and a pooled "24/126" would misreport
    that as verifier looseness.  The separated variants are counted
    separately, and the proved-but-false count is a cross-check -- it must be
    zero, since proving a false ordering would be unsound.
    """
    rs = need(tagged(p, "q2_pair", agg=False), "kind=q2_pair rows")
    out, bad = [], 0
    for name, sel in (("DESIGN ladder (spec)",
                       [r for r in rs if r.get("spec") is True]),
                      ("variants",
                       [r for r in rs if r.get("spec") is not True])):
        if not sel:
            continue
        pr = sum(_is_proved(field(r, ["proved", "verdict"])[1]) for r in sel)
        tr = sum(1 for r in sel if field(r, ["true_holds"])[1] is True)
        bad += sum(1 for r in sel
                   if _is_proved(field(r, ["proved", "verdict"])[1])
                   and field(r, ["true_holds"])[1] is False)
        out.append(f"{name}: {pr}/{len(sel)} proved, true ordering holds on "
                   f"{tr}/{len(sel)}")
    need(out, "q2_pair rows with a verdict")
    return "; ".join(out) + f"; {bad} proved-but-false (must be 0)"


def first_ok(*fns):
    """First extractor that finds something; re-raises the first Missing if
    none do, so the row key still says what was looked for."""
    err = None
    for f in fns:
        try:
            return f()
        except Missing as exc:
            err = err or exc
    raise err or Missing("no extractor matched")


# ------------------------------------------------- E9 / E10 (DESIGN2 sec 2-3)

def _e9_q(p, arm=None, **flt):
    """E9's per-image query rows.  ``kind='query'`` carries ``status``, so
    ``qrows`` finds them, but the arm/tighten/eps filters are what every E9
    claim is stated over and a bare mean across arms would be meaningless.

    ``arm`` is matched **exactly**, not through ``match``: this module's row
    filter is deliberately substring-tolerant, and E9's arms are named `cubic`
    and `cubic16`, so `arm="cubic"` would silently pull in the 20 dead
    stretch-arm images and turn a 50-image denominator into 70.  That is not
    hypothetical -- it is what this extractor did on its first run.
    """
    rs = [r for r in qrows(p, **flt) if kind_of(r) == "query"
          and (arm is None or _norm(r.get("arm")) == _norm(arm))]
    return need(rs, f"E9 kind=query rows arm={arm} {flt}")


def _e9_certified(p, arm="cubic", tighten=True):
    """Certified fraction per radius, with the Wilson interval and the
    empirical PGD ceiling beside it.

    The ceiling is recomputed here from ``attack_margin`` rather than read from
    a summary field: 'decision-complete at this radius' is the claim that the
    two numbers are *equal*, and a claim of equality must not be sourced from
    one of the two sides.
    """
    out = []
    for eps in sorted({int(field(r, ["eps255"])[1])
                       for r in _e9_q(p, arm=arm, tighten=tighten)}):
        rs = _e9_q(p, arm=arm, tighten=tighten, eps255=eps)
        n = len(rs)
        k = sum(1 for r in rs if _norm(r.get("status")) == "robust")
        ceil = sum(1 for r in rs if float(field(r, ["attack_margin"])[1]) > 0)
        lo, hi = _wilson(k, n)
        out.append(f"{eps}/255: {k}/{n} = {k / n:.4f} "
                   f"[{lo:.2f}, {hi:.2f}] (PGD ceiling {ceil / n:.4f}"
                   f"{', equal' if k == ceil else ', gap ' + str(ceil - k)})")
    return need(out, "E9 eps255 groups")


def _wilson(k, n, z=1.959963984540054):
    """Wilson score interval -- the same literal z as `mnist.wilson`, so this
    row and E9's own markdown agree to the last digit."""
    if not n:
        return 0.0, 0.0
    ph, den = k / n, 1.0 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, c - h), min(1.0, c + h)


def _e9_cert_acc(p, arm="cubic", tighten=True):
    """Certified accuracy = clean accuracy x certified fraction.

    The multiplication is the honest reading: the 50 images are drawn from the
    *correctly classified* ones, so the certified fraction is conditional on
    correctness and is not itself an accuracy.
    """
    m = meta(p)
    clean = (m.get("clean_acc") or {}).get(arm)
    if not _isnum(clean):
        raise Missing(f"meta.clean_acc[{arm}]")
    out = []
    for eps in sorted({int(field(r, ["eps255"])[1])
                       for r in _e9_q(p, arm=arm, tighten=tighten)}):
        rs = _e9_q(p, arm=arm, tighten=tighten, eps255=eps)
        k = sum(1 for r in rs if _norm(r.get("status")) == "robust")
        out.append(f"{eps}/255: {clean * k / len(rs):.4f}")
    return (f"clean {clean:.4f} x certified fraction -> "
            + ", ".join(need(out, "E9 eps255 groups")))


def _e9_gap(p, arm="cubic", tighten=True):
    out = []
    for eps in sorted({int(field(r, ["eps255"])[1])
                       for r in _e9_q(p, arm=arm, tighten=tighten)}):
        rs = _e9_q(p, arm=arm, tighten=tighten, eps255=eps)
        g = [float(field(r, ["attack_margin"])[1]) - float(r["margin"])
             for r in rs]
        out.append(f"{eps}/255: {sum(g) / len(g):.4f}")
    return ", ".join(need(out, "E9 margin / attack_margin pairs"))


def _e9_unknown(p):
    rs = _e9_q(p)
    k = sum(1 for r in rs if _norm(r.get("status")) == "unknown")
    return f"{k} / {len(rs)} queries UNKNOWN (all arms, both tighten settings)"


def _e9_arms(p):
    out = []
    for r in select(p, kind="arm"):
        out.append(f"{r.get('arm')} {r.get('widths')}: "
                   f"{int(r['n_params']):,} params / {int(r['n_edges']):,} "
                   f"edges, test {float(r['test_acc']):.4f}, sha "
                   f"{str(r['weights_sha256'])[:12]}...")
    return "; ".join(need(out, "E9 kind=arm rows"))


def _e9_sparse(p):
    """S1: the blocking sparse-vs-dense equality, plus the dense program that
    was never allocated.  Both belong in one row -- the size is the reason the
    sparse path exists and the equality is its licence to."""
    v = need(select(p, kind="validation"), "E9 kind=validation row")[0]
    m = meta(p)
    q = _e9_q(p, arm="cubic", tighten=True)[0]
    return (f"worst |dense - sparse| = {float(v['worst_abs_diff']):.3e} over "
            f"{len(v.get('rows', []))} configurations, passed="
            f"{bool(v['passed'])}; dense program "
            f"{'x'.join(str(int(x)) for x in m.get('dense_shape', []))} = "
            f"{int(m['dense_bytes']):,} B computed and never allocated, "
            f"against {int(q['n_row']):,} x {int(q['n_pred']):,} with "
            f"{int(q['nnz']):,} nnz")


def _e9_stretch(p):
    """The stretch arm's measured failure, reported as a finding.

    Rendered from the diagnosis row rather than from prose: a negative result
    that only exists as a sentence is one edit away from disappearing.
    """
    d = need(select(p, kind="stretch_diagnosis"), "E9 stretch_diagnosis row")[0]
    return (f"{d.get('arm')} clean test {float(d['clean_acc']):.4f} vs chance "
            f"{float(d['chance']):.2f}: hidden activations span "
            f"[{float(d['hidden_min']):.2f}, {float(d['hidden_max']):.2f}] "
            f"against layer 2's spline support "
            f"[{float(d['layer2_support'][0]):.2f}, "
            f"{float(d['layer2_support'][1]):.2f}], "
            f"{float(d['hidden_frac_in_support']):.1%} of activations inside "
            f"it -- every layer-2 edge is identically zero (Proposition 1) and "
            f"gets no gradient, so the arm DOES NOT TRAIN and its certified "
            f"fractions are not usable for robustness claims")


def _e9_probe(p):
    d = need(select(p, kind="exact_probe"), "E9 exact_probe row")[0]
    return (f"image {d.get('idx')}, prod r_p = {fnum(d.get('prod_r_p'))}: "
            f"{int(d['stars'])} star, {float(d['secs']):.1f} s over "
            f"{int(d['n_lp_bounds']):,} bound LPs against "
            f"{float(d['sparse_secs']):.2f} s on the sparse path = "
            f"{float(d['speedup']):.0f}x")


def _e10_rows(p, **flt):
    """E10's per-query rows across all three row kinds (`query` for B1,
    `box` for B2/B3, `mnist` for B4/B4b/B5).  They are one population for the
    soundness claims and three for the cost ones, so the caller filters."""
    rs = [r for r in rows(p)
          if kind_of(r) in ("query", "box", "mnist")
          and all(match(field(r, [k])[1], v) for k, v in flt.items())]
    return need(rs, f"E10 query/box/mnist rows {flt}")


def _e10_cost(p, bench="B1"):
    med = lambda xs: float(statistics.median(xs))                # noqa: E731
    out = []
    for m in ("ibp", "ibp-elide", "pwa-milp-K2", "pwa-milp-K4", "pwa-milp-K8",
              "star-approx", "star-hybrid"):
        xs = [float(r["secs"]) for r in rows(p)
              if r.get("bench") == bench and r.get("method") == m
              and kind_of(r) in ("query", "box", "mnist")
              and _isnum(r.get("secs"))]
        if xs:
            out.append(f"{m} {med(xs) * 1000:.1f} ms (n={len(xs)})")
    return "; ".join(need(out, f"E10 {bench} rows with secs"))


def _e10_tight(p, bench="B1"):
    """Tightest-bound counts, recomputed from the raw bounds.

    ``meta.comparisons`` carries the same table, but the claim the paper makes
    is 'the competitor wins here', so it is re-derived from the bounds rather
    than read from a field that could have been written by the winner.
    """
    best = {}
    for r in _e10_rows(p, bench=bench):
        _, bd = field(r, ["bound"])
        if not _isnum(bd):
            continue
        key = (r.get("idx"), r.get("eps"), r.get("prop"), r.get("case"))
        best.setdefault(key, []).append((float(bd), r["method"]))
    won = {}
    for cands in best.values():
        top = max(v for v, _ in cands)
        for v, m in cands:
            if v >= top - 1e-12:
                won[m] = won.get(m, 0) + 1
    n = len(need(best, f"E10 {bench} bounds"))
    return (", ".join(f"{m} {won[m]}/{n}" for m in sorted(won, key=lambda k:
                      -won[k]) if won[m]) + " (ties counted for each holder)")


def _e10_floor(p):
    bad = tot = 0
    for r in _e10_rows(p):
        _, s = field(r, ["sound"])
        if isinstance(s, bool):
            tot += 1
            bad += not s
    if not tot:
        raise Missing("E10 rows carrying `sound`")
    return (f"{tot - bad} / {tot} rows respect the attainable floor "
            f"({bad} violations)")


def _e10_b5(p):
    r = need([x for x in rows(p) if x.get("bench") == "B5"
              and kind_of(x) == "mnist"], "E10 B5 row")[0]
    return (f"{int(r['n_var']):,} vars / {int(r['n_row']):,} rows / "
            f"{int(r['nnz']):,} nnz / {int(r['n_bin']):,} shared binaries "
            f"(vs {int(r['n_bin_naive']):,} naive); status={int(r['status'])}, "
            f"{float(r['secs_solve']):.1f} s solve over "
            f"{int(r['mip_node_count'])} node(s), dual bound "
            f"{float(r['bound']):.4f} vs star {float(r['star_bound']):.4f} in "
            f"{float(r['star_secs']):.2f} s and PGD "
            f"{float(r['attack_margin']):.4f}")


# The only cross-file claim in this registry.  Every other extractor is a pure
# function of one JSON, which is what keeps a missing input a "not yet run" row
# instead of an error; C9 is inherently a statement ABOUT two files, so it gets
# the store rather than a second hard-coded path.  Set by ``build``.
_STORE = None


def _sibling(eid):
    return (_STORE.get(eid) if _STORE is not None else None) or {}


def _e10_c9(p):
    """C9 across the two files: E10 recorded the hash it used, E9 owns the
    weights.  E10 left this `not_available` because E9 had not finished; the
    comparison is mechanical once both JSONs exist, so it is closed here."""
    c = (meta(p).get("checks") or {}).get("C9_mnist_weights_sha256") or {}
    got = c.get("e10_weights_sha256")
    if not isinstance(got, str):
        raise Missing("meta.checks.C9_mnist_weights_sha256.e10_weights_sha256")
    want = (meta(_sibling("e9_mnist")).get("weights_sha256") or {}).get("cubic")
    if not isinstance(want, str):
        return (f"E10 used {got[:16]}...; E9's JSON not readable here, so the "
                f"comparison stays open (E10 recorded it as "
                f"{c.get('status', 'not_available')})")
    return (f"E10 {got[:16]}... vs E9 cubic {want[:16]}... -> "
            + ("MATCH: same weights, so E10's B4/B4b/B5 rows and E9's cubic "
               "rows are the same network"
               if got == want else
               "MISMATCH -- the two experiments did NOT verify the same net"))


def _e10_elide(p, bench="B1"):
    """From depth 2, the star beats final-layer-elided IBP on every query.

    Counted per query from the two methods' own bounds on the SAME (idx, eps)
    pair: "beats it 120/120" is a per-query statement and no pair of aggregate
    means could establish it.  The ratio is formed only where both margins are
    positive -- a ratio of signed margins straddling zero is not a tightness
    factor, and E10's own report forms it the same way.  This lived only in
    E10's markdown prose until now.
    """
    q = [r for r in rows(p) if kind_of(r) == "query"
         and str(r.get("bench")) == bench]
    hyb = {(r.get("idx"), r.get("eps")): r for r in q
           if str(r.get("method")) == "star-hybrid"}
    pairs = []
    for r in q:
        if str(r.get("method")) != "ibp-elide":
            continue
        h = hyb.get((r.get("idx"), r.get("eps")))
        if h is not None and _isnum(r.get("bound")) and _isnum(h.get("bound")):
            pairs.append((float(h["bound"]), float(r["bound"])))
    need(pairs, f"E10 {bench} star-hybrid / ibp-elide bound pairs")
    win = sum(1 for a, b in pairs if a > b)
    rat = sorted(a / b for a, b in pairs if a > 0 and b > 0)
    need(rat, "pairs where BOTH margins are positive")
    c2 = ((meta(p).get("checks") or {})
          .get("C2_star_approx_ge_ibp_plain") or {})
    lost = (c2.get("n_elide_beats_hybrid") or {}).get(bench)
    of = (c2.get("n_elide_beats_hybrid_of") or {}).get(bench)
    return (f"{bench} (depth 2, cubic [2,6,2]): star-hybrid's certified "
            f"margin exceeds ibp-elide's on {win}/{len(pairs)} queries; over "
            f"the {len(rat)} pairs where both margins are positive the ratio "
            f"is median {statistics.median(rat):.4g}x, max {max(rat):.4g}x, "
            f"min {min(rat):.4g}x (E10's own C2 records "
            f"n_elide_beats_hybrid {fnum(lost)} of {fnum(of)})")


def _crosscheck(p):
    """The E9-vs-E10 shared-query cross-check, recounted from its own rows.

    ``results/e9_e10_crosscheck.json`` is written by
    ``experiments/e9_e10_crosscheck.py``: E10 ran before ``e9_mnist.json``
    existed, so E10's own C9 could only match weight hashes and the margin
    comparison the paper quotes had to be recorded separately.  It is a paper
    input -- so it is read here, and no longer named in section 3's "not paper
    inputs" line, which was false while this claim did not exist.
    """
    m, rs = meta(p), rows(p)
    need(rs, "e9_e10_crosscheck rows")
    if not _isnum(m.get("n_matched")):
        raise Missing("meta.n_matched")
    dm = [abs(float(r["e9_margin"]) - float(r["e10_bound"])) for r in rs
          if _isnum(r.get("e9_margin")) and _isnum(r.get("e10_bound"))]
    need(dm, "e9_margin / e10_bound pairs")
    vm = sum(1 for r in rs
             if _norm(r.get("e9_status")) != _norm(r.get("e10_verdict")))
    n = int(m["n_matched"])
    tail = "" if n == len(rs) else f"  ** {len(rs)} rows on disk **"
    return (f"{n} shared (image, eps) queries matched{tail}; recomputed here "
            f"from the rows: worst |E9 margin - E10 bound| = {max(dm):.6g} "
            f"(recorded worst_abs_margin_diff "
            f"{fnum(m.get('worst_abs_margin_diff'))}), {vm} verdict "
            f"mismatch(es) (recorded {fnum(m.get('verdict_mismatches'))}); "
            f"passed={m.get('passed')}")


# --------------------------------------- E12 / E13 / E14 (DESIGN3, DESIGN4)
#
# Same contract as everything above: every number is read out of a row of the
# named JSON, `Missing` is raised (never a blank) when the file is present but
# the number is not, and a claim that is a statement of *equality* between two
# quantities recomputes both sides rather than reading one of them off a
# summary field written by the side that would benefit.

def _kind_rows(p, kind, **flt):
    """Rows of one ``kind``, matched on the normalised kind string.

    ``select`` is deliberately substring-tolerant on field values; the row
    *kind* is not something to be tolerant about here, because E12a carries
    both ``query`` and ``attack_only`` rows and E14 both ``tube`` and
    ``tube_cont`` -- pooling either pair would silently change a denominator.
    """
    rs = [r for r in rows(p) if kind_of(r) == _norm(kind)
          and all(match(field(r, [k])[1], v) for k, v in flt.items())]
    return need(rs, f"rows[kind={kind}] {flt}")


def _num(r, aliases, what):
    _, v = field(r, aliases)
    if not _isnum(v):
        raise Missing(f"{what} ({aliases[0]})")
    return float(v)


def xfield(row, name):
    """Value under an EXACT field name -- no substring fallback.

    ``field`` is deliberately substring-tolerant, and that is wrong for the
    rows below: E12d's broken-outright points carry no ``margin``, so a
    tolerant lookup silently returns ``attack_margin`` and the certified-vs-
    attained gap on 90 rows becomes exactly zero -- 90 free "agreements" and a
    shifted median.  (That is not hypothetical; it is what this extractor did
    on its first run.)  Same hazard for ``r_cert`` vs ``r_cert_pred``.
    """
    for k in row:
        if _norm(k) == _norm(name):
            return row[k]
    return None


def xnum(row, name):
    v = xfield(row, name)
    return float(v) if _isnum(v) else None


def _named_check(p, prefix):
    """One entry of a ``meta.checks`` LIST, by the id its name starts with."""
    for c in meta(p).get("checks") or []:
        if isinstance(c, dict) and _norm(str(c.get("name"))).startswith(
                _norm(prefix)):
            return c
    raise Missing(f"meta.checks entry named {prefix}*")


def _gate_tally(p):
    """PASS/FAIL over a ``meta.checks`` DICT whose entries carry ``pass_``.

    Only entries that actually gate are counted: E13's ``C-M1`` is a recorded
    measurement with no pass field, and counting it would turn "18 gates" into
    "19 gates, one of them not a gate".
    """
    ch = meta(p).get("checks")
    if not isinstance(ch, dict):
        raise Missing("meta.checks dict")
    gated, failed = [], []
    for k, v in ch.items():
        if not isinstance(v, dict):
            continue
        for kk in v:
            if _norm(kk) == "pass":
                gated.append(k)
                if not v[kk]:
                    failed.append(k)
                break
    need(gated, "meta.checks entries carrying pass_")
    return (f"{len(gated) - len(failed)} / {len(gated)} gates PASS"
            + (f" -- FAILING: {', '.join(sorted(failed))}" if failed
               else "; 0 FAIL"))


# ------------------------------------------------------- E11 (e11a / e11b)
#
# E11 was registered in ``EXPERIMENTS`` but had NO claim line: its twenty gates
# reached the soundness matrix as ``(extra)`` rows and every quantity the paper
# quotes off it -- the 79% discharge, the exhibited +0.31 zero-level
# violations, the whole slope ablation -- was untraceable from this file.  Same
# contract as everything above: read out of a row, never re-typed, and a claim
# of the form "n of N" is recounted from the per-row verdicts rather than taken
# from the producing script's own aggregate wherever both exist.

def _e11_agg(p, arm):
    rs = [r for r in rows(p) if kind_of(r) == "agg"
          and _norm(r.get("arm")) == _norm(arm)]
    return need(rs, f"E11 kind=agg row arm={arm}")[0]


def _e11_cover(p):
    """The cover: grid, band, and the 2x2 refinement to depth 2.

    The 2x2 fan-out is not a field -- it is ``n_depth1 / n_split_d0``, which is
    exactly 4 when every split box produced four children.  Deriving it makes
    the paper's "split 2x2 to depth 2" checkable instead of assumed.
    """
    m = meta(p)
    g, dep = m.get("grid"), m.get("max_depth")
    if not (_isnum(g) and _isnum(dep)):
        raise Missing("meta.grid / meta.max_depth")
    out = []
    for arm in ("cubic", "pwl"):
        r = _e11_agg(p, arm)
        sp = int(_num(r, ["n_split_d0"], "n_split_d0"))
        d1 = int(_num(r, ["n_depth1"], "n_depth1"))
        out.append(f"{arm}/{r.get('mode')}: "
                   f"{int(_num(r, ['n_grid'], 'n_grid'))} grid boxes, "
                   f"{int(_num(r, ['n_band'], 'n_band'))} in the band, "
                   f"{int(_num(r, ['n_proved_d0'], 'n_proved_d0'))} proved at "
                   f"depth 0 and {sp} split into {d1} depth-1 children "
                   f"(fan-out {d1 / sp:.6g} = 2x2) plus "
                   f"{int(_num(r, ['n_depth2'], 'n_depth2'))} at depth 2; "
                   f"{int(_num(r, ['n_terminal'], 'n_terminal'))} terminal "
                   f"leaves carry the certificate")
    return (f"{int(g)}x{int(g)} = {int(g) ** 2} grid boxes, refined to depth "
            f"{int(dep)} (meta.grid, meta.max_depth); " + "; ".join(out))


def _e11_roots(p, arm="cubic"):
    """Band boxes discharged.  A root counts as discharged iff none of its
    TERMINAL leaves failed, which is what the certificate actually returns, so
    the count is recomputed from the leaf verdicts and checked against the
    aggregate rather than read off it."""
    r = _e11_agg(p, arm)
    nb = int(_num(r, ["n_band"], "n_band"))
    nd = int(_num(r, ["n_roots_discharged"], "n_roots_discharged"))
    fr = _num(r, ["roots_frac"], "roots_frac")
    lv = [x for x in rows(p) if kind_of(x) == "leaf"
          and _norm(x.get("arm")) == _norm(arm)]
    term = [x for x in lv if _norm(x.get("status")) != "split"]
    bad = {x.get("root") for x in term if _norm(x.get("status")) == "failed"}
    re_nd = nb - len(bad)
    tail = "" if re_nd == nd else f"  ** recount {re_nd} DISAGREES with {nd} **"
    return (f"{arm}/{r.get('mode')}: {nd} of {nb} band boxes discharged = "
            f"roots_frac {fr:.7g} = {fr:.1%} (recounted here from "
            f"{len(term)} terminal leaves: {len(bad)} root(s) carry a failed "
            f"leaf -> {re_nd} discharged{tail}); "
            f"{int(_num(r, ['n_failed'], 'n_failed'))} failed leaves, "
            f"{int(_num(r, ['n_proved'], 'n_proved'))} proved, "
            f"all_sound={field(r, ['all_sound'])[1]}")


def _e11_refine(p, arm="cubic"):
    """What sub-splitting buys, and the two reference values it is read
    against.  ``n_attainable`` is the load-bearing one: it is the count of
    failed boxes whose SAMPLED Lie derivative is also positive, i.e. of
    failures that are property violations rather than enclosure slack."""
    r = _e11_agg(p, arm)
    d0 = _num(r, ["worst_sup_L_d0"], "worst_sup_L_d0")
    lf = _num(r, ["worst_sup_L"], "worst_sup_L")
    sm = _num(r, ["samp_L_max"], "samp_L_max")
    tg = _num(r, ["tgt_sup_L"], "tgt_sup_L")
    na = int(_num(r, ["n_attainable"], "n_attainable"))
    return (f"{arm}/{r.get('mode')}: worst certified sup L_f B {d0:+.7g} over "
            f"the depth-0 boxes -> {lf:+.7g} over the terminal leaves, "
            f"against a sampled maximum of {sm:+.8g} and the design barrier's "
            f"own {tg:+.8g} on the same cover; {na} failed box(es) carry an "
            f"attainable violation, so the residual {lf:+.6g} > 0 is "
            f"enclosure slack, not a property violation")


def _e11_violations(p, arm="pwl"):
    """The degree-1 barrier's EXHIBITED zero-level violations -- a negative
    result about the trained network, so it is recounted from the leaf rows
    (terminal + FAILED + lvl_violation, which is how the aggregate defines it)
    rather than quoted from the aggregate alone."""
    r = _e11_agg(p, arm)
    nv = int(_num(r, ["n_lvl_violation"], "n_lvl_violation"))
    mx = _num(r, ["lvl_L_max"], "lvl_L_max")
    lv = [x for x in rows(p) if kind_of(x) == "leaf"
          and _norm(x.get("arm")) == _norm(arm)]
    term = [x for x in lv if _norm(x.get("status")) != "split"]
    vio = [x for x in term if _norm(x.get("status")) == "failed"
           and field(x, ["lvl_violation"])[1] is True]
    xs = [xnum(x, "lvl_L") for x in vio]
    xs = [v for v in xs if v is not None]
    need(xs, f"lvl_L on the {arm} terminal FAILED leaves")
    tail = ("" if len(vio) == nv and abs(max(xs) - mx) <= 1e-12
            else f"  ** recount {len(vio)} / {max(xs):+.7g} DISAGREES **")
    return (f"{arm}/{r.get('mode')}: "
            f"{int(_num(r, ['n_roots_discharged'], 'n_roots_discharged'))} of "
            f"{int(_num(r, ['n_band'], 'n_band'))} band boxes discharged, "
            f"{int(_num(r, ['n_failed'], 'n_failed'))} failed leaves of which "
            f"{int(_num(r, ['n_attainable'], 'n_attainable'))} carry an "
            f"ATTAINABLE violation (sampled sup L_f B > 0), against "
            f"{int(_num(_e11_agg(p, 'cubic'), ['n_attainable'], 'cubic'))} on "
            f"the cubic arm; "
            f"{nv} terminal leaves carry an EXHIBITED zero-level witness with "
            f"L_f B up to {mx:+.7g} (recounted here: {len(vio)} such leaves, "
            f"max lvl_L {max(xs):+.7g}, min {min(xs):+.7g}, over "
            f"{sum(int(xnum(x, 'lvl_n') or 0) for x in vio)} witness "
            f"points){tail} -- the trained degree-1 barrier satisfies both "
            f"sign conditions and VIOLATES the derivative condition, which is "
            f"a defect of the network, not slack in the enclosure")


def _e11_gates(p):
    """E11's ``meta.checks`` is a flat name -> bool map, so ``_gate_tally``
    (which wants ``pass_`` sub-dicts) does not apply."""
    ch = meta(p).get("checks")
    if not isinstance(ch, dict) or not ch:
        raise Missing("meta.checks dict")
    bad = sorted(k for k, v in ch.items() if v is not True)
    return (f"{len(ch) - len(bad)} / {len(ch)} recorded gates PASS"
            + (f" -- NOT PASSING: {', '.join(bad)}" if bad else "; 0 FAIL"))


# ------------------------------------------------------- E11c (deep refinement)
#
# E11c re-runs E11's cubic-arm certification (same networks, grid, band and
# per-node gates; E11's certify_node is imported verbatim) with the 2x2
# refinement continued past depth 2 and a mean-value-form enclosure
# intersected in.  The paper quotes the full discharge (34/34), the node count,
# the worst certified sup L_f B and the level-set cover; each is read out of a
# row, and every "n of N" is recounted from the node rows.

def _e11c_agg(p, variant):
    rs = [r for r in rows(p) if kind_of(r) == "agg"
          and _norm(r.get("variant")) == _norm(variant)]
    return need(rs, f"E11c kind=agg row variant={variant}")[0]


def _e11c_discharge(p, variant="nat"):
    """Band boxes discharged, recounted from the node rows: a band root is
    discharged iff none of its terminal nodes is FAILED or UNRESOLVED."""
    r = _e11c_agg(p, variant)
    nat = _norm(variant) == "nat"
    st = "status_nat" if nat else "status_int"
    nodes = [x for x in rows(p) if kind_of(x) == "node"
             and (nat or xfield(x, "in_int_tree") is True)]
    band = [x for x in nodes if xfield(x, "band") is True]
    term = [x for x in band if _norm(x.get(st)) != "split"]
    bad = {x.get("root") for x in term
           if _norm(x.get(st)) in ("failed", "unresolved")}
    roots = {x.get("root") for x in band}
    nb = int(xnum(r, "n_band"))
    nd = int(xnum(r, "n_roots_discharged"))
    nn = int(xnum(r, "n_nodes"))
    re_nd = len(roots) - len(bad)
    ok = re_nd == nd and len(roots) == nb and len(nodes) == nn
    tail = "" if ok else (f"  ** recount {re_nd}/{len(roots)} over {len(nodes)} "
                          f"nodes DISAGREES with {nd}/{nb} over {nn} **")
    return (f"variant {variant}: {nd} of {nb} band boxes discharged "
            f"(discharged={xfield(r, 'discharged')}; recounted here from "
            f"{len(term)} terminal band nodes of {len(nodes)} nodes: {len(bad)} "
            f"root(s) carry a failed or unresolved leaf -> {re_nd} discharged"
            f"{tail}); {int(xnum(r, 'n_terminal'))} terminal leaves, "
            f"{int(xnum(r, 'n_proved'))} proved, {int(xnum(r, 'n_off_band'))} "
            f"off band, {int(xnum(r, 'n_failed'))} failed, "
            f"{int(xnum(r, 'n_unresolved'))} unresolved; deepest leaf at depth "
            f"{int(xnum(r, 'depth_used'))}; worst certified sup L_f B "
            f"{xnum(r, 'worst_sup_L'):+.5g} against a largest sampled L of "
            f"{xnum(r, 'samp_L_max'):+.5g} on the same leaves; "
            f"{xnum(r, 'secs'):.1f} s of certification")


def _e11c_levelset(p):
    ls = need([x for x in rows(p) if kind_of(x) == "levelset"
               and _norm(x.get("tree")) == "nat"],
              "E11c kind=levelset row tree=nat")[0]
    ins = need([x for x in rows(p) if kind_of(x) == "inside"],
               "E11c kind=inside row")[0]
    for row, ks in ((ls, ("n_points", "n_covered", "n_in_proved_leaf",
                          "n_L_below_cert", "L_max")),
                    (ins, ("n", "min_b_lo", "n_band"))):
        for k in ks:
            if xnum(row, k) is None:
                raise Missing(f"E11c {row.get('kind')} row field {k}")
    return (f"{int(xnum(ls, 'n_points'))} points located on {{B_net = 0}} by "
            f"bisection: {int(xnum(ls, 'n_covered'))} lie in a band leaf, "
            f"{int(xnum(ls, 'n_in_proved_leaf'))} in a PROVED leaf, "
            f"{int(xnum(ls, 'n_L_below_cert'))} with L_f B below that leaf's "
            f"certified sup (all_proved={xfield(ls, 'all_proved')}, "
            f"cover_ok={xfield(ls, 'cover_ok')}); largest L_f B on the level "
            f"set {xnum(ls, 'L_max'):+.5g}; the level set is strictly inside X: "
            f"all {int(xnum(ins, 'n'))} border grid boxes have certified B_net "
            f"> 0 (smallest lower bound {xnum(ins, 'min_b_lo'):+.5g}, "
            f"{int(xnum(ins, 'n_band'))} of them in the band)")


def _e11c_repro(p):
    rp = need([x for x in rows(p) if _norm(x.get("kind")) == _norm("e11_repro")],
              "E11c kind=e11_repro row")[0]
    dt = need([x for x in rows(p) if kind_of(x) == "determinism"],
              "E11c kind=determinism row")[0]
    for row, ks in ((rp, ("n_mine", "n_e11", "max_abs_diff_leaf",
                          "max_abs_diff_grid")),
                    (dt, ("n_identical", "n_total"))):
        for k in ks:
            if xnum(row, k) is None:
                raise Missing(f"E11c {row.get('kind')} row field {k}")
    return (f"E11 reproduction: {int(xnum(rp, 'n_mine'))} depth<=2 nodes "
            f"against E11's {int(xnum(rp, 'n_e11'))} cubic leaves, same boxes="
            f"{xfield(rp, 'same_boxes')}, statuses match="
            f"{xfield(rp, 'statuses_match')}, largest bound difference "
            f"{xnum(rp, 'max_abs_diff_leaf'):.3g} (leaves) / "
            f"{xnum(rp, 'max_abs_diff_grid'):.3g} (grid); determinism: "
            f"{int(xnum(dt, 'n_identical'))} of {int(xnum(dt, 'n_total'))} "
            f"nodes re-certified from {xfield(dt, 'source')} reproduce every "
            f"certified and sampled number bit for bit")


def _e11_headroom(p):
    """E11b: how often the chord slope is beaten, and by how much.

    The suboptimality is RECOMPUTED from ``chord_gap`` and ``opt_gap`` rather
    than read from a stored ratio, and ``used`` (the per-edge fallback flag) is
    what "beaten" means here -- the relaxation keeps the chord unless the
    search strictly wins, so counting anything else would report the search's
    resolution as a win.
    """
    gs = _kind_rows(p, "gap")
    used = sum(1 for r in gs if field(r, ["used"])[1] is True)
    sub = [(xnum(r, "chord_gap") - xnum(r, "opt_gap")) / xnum(r, "opt_gap")
           for r in gs
           if _isnum(xfield(r, "chord_gap")) and _isnum(xfield(r, "opt_gap"))
           and xnum(r, "opt_gap") > 0]
    need(sub, "chord_gap / opt_gap pairs on the kind=gap rows")
    dc = meta(p).get("distinct_edge_cells")
    dcs = f"{int(dc):,}" if _isnum(dc) else fnum(dc)
    return (f"the searched slope strictly beats the chord on {used:,} of "
            f"{len(gs):,} distinct edge-cells = {used / len(gs):.1%} "
            f"(meta.distinct_edge_cells {dcs}); "
            f"(chord_gap - opt_gap)/opt_gap: median "
            f"{statistics.median(sub):+.3g}, max {max(sub):.6g} = "
            f"{max(sub):.2%}, against E2 part D's "
            f"{fnum(meta(p).get('e2_deg3_subopt'))} "
            f"({fnum(meta(p).get('e2_deg3_subopt_bare'))} like-for-like) on "
            f"a synthetic degree-3 cell")


def _e11_pairs(p, kind, key):
    """(chord, opt) row pairs of one kind, matched on their own identity
    fields.  Pairing matters: a mean over the chord rows against a mean over
    the opt rows would silently compare different queries if either arm were
    short a row."""
    ch = {tuple(r.get(k) for k in key): r for r in _kind_rows(p, kind)
          if _norm(r.get("arm")) == "chord"}
    op = {tuple(r.get(k) for k in key): r for r in _kind_rows(p, kind)
          if _norm(r.get("arm")) == "opt"}
    ks = need(sorted(set(ch) & set(op), key=repr),
              f"paired chord/opt rows[kind={kind}] on {key}")
    return [(ch[k], op[k]) for k in ks]


def _e11_end_to_end(p):
    """E11b's negative result: what the slope search buys end to end and what
    it costs.  Both halves in one line, because neither is reportable without
    the other."""
    pe = _e11_pairs(p, "e1", ("eps", "pos"))
    pc = _e11_pairs(p, "cs1", ("prop", "idx"))
    slc = statistics.mean(_num(a, ["attack_margin"], "attack_margin")
                          - _num(a, ["margin"], "margin") for a, _ in pe)
    slo = statistics.mean(_num(b, ["attack_margin"], "attack_margin")
                          - _num(b, ["margin"], "margin") for _, b in pe)
    fl1 = sum(1 for a, b in pe
              if _norm(a.get("status")) != _norm(b.get("status")))
    fl2 = sum(1 for a, b in pc
              if _norm(a.get("verdict")) != _norm(b.get("verdict")))
    sec = lambda rs: sum(_num(r, ["secs"], "secs") for r in rs)   # noqa: E731
    ce, oe = sec([a for a, _ in pe]), sec([b for _, b in pe])
    cc, oc = sec([a for a, _ in pc]), sec([b for _, b in pc])
    return (f"mean E1 relaxation slack (attack margin - certified margin) "
            f"{slc:.6g} -> {slo:.6g} over {len(pe)} queries = "
            f"{100 * (1 - slo / slc):.3f}% of it removed; "
            f"{fl1} verdict flip(s) on E1 and {fl2} on the {len(pc)} CS1 "
            f"barrier boxes; wall clock {oe / ce:.3f}x on E1, "
            f"{oc / cc:.3f}x on CS1, {(oe + oc) / (ce + cc):.3f}x pooled -- "
            f"a NEGATIVE RESULT: the closed-form chord slope is the right "
            f"default at this scale")


def _e12a_certified(p):
    """Certified fraction per radius against the PGD ceiling, recomputed.

    The ceiling is counted here from ``attack_margin`` rather than read from a
    published fraction, for the reason ``_e9_certified`` gives: the claim is
    that the two are *equal*, and an equality must not be sourced from one of
    its sides.
    """
    qs = _kind_rows(p, "query")
    out = []
    for eps in sorted({int(_num(r, ["eps255"], "eps255")) for r in qs}):
        rs = [r for r in qs if int(_num(r, ["eps255"], "eps255")) == eps]
        n = len(rs)
        k = sum(1 for r in rs if _norm(r.get("status")) == "robust")
        ce = sum(1 for r in rs
                 if _num(r, ["attack_margin"], "attack_margin") > 0)
        lo, hi = _wilson(k, n)
        tail = "EQUAL" if k == ce else ("gap " + str(ce - k))
        out.append(f"{eps}/255: {k}/{n} = {k / n:.4f} [{lo:.2f}, {hi:.2f}] "
                   f"(PGD ceiling {ce}/{n} = {ce / n:.4f}, {tail})")
    return "; ".join(need(out, "E12a query rows carrying eps255"))


def _e12a_unknown(p):
    qs = _kind_rows(p, "query")
    k = sum(1 for r in qs if _norm(r.get("status")) == "unknown")
    st = sorted({str(r.get("status")) for r in qs})
    return (f"{k} / {len(qs)} queries UNKNOWN (statuses present: "
            f"{', '.join(st)})")


def _e12a_clean(p):
    """Clean accuracy from the two rows that record it, not from meta."""
    tp = _kind_rows(p, "testpoints")[0]
    am = _kind_rows(p, "arm")[0]
    a = _num(tp, ["clean_acc_full_test", "clean_acc"], "clean accuracy")
    b = _num(am, ["test_acc"], "arm test accuracy")
    n = _num(tp, ["n_sel"], "n selected")
    tail = "" if abs(a - b) <= 1e-12 else "  ** the two rows DISAGREE **"
    return (f"{a:.4f} on the full 10,000-image test set (kind=testpoints), "
            f"{b:.4f} on the trained arm row; the {int(n)} verified images are "
            f"drawn from the correctly-classified ones{tail}")


def _e12a_net(p):
    """The certified network and the measured cost per query.

    There is no ``secs`` field on E12a's query rows: the cost is recorded as
    five disjoint phases, so the per-query total is their sum.  Summing them
    here (rather than quoting one phase) is what makes the s/query number the
    paper quotes mean what it says.
    """
    a = _kind_rows(p, "arm")[0]
    w = xfield(a, "widths")
    if not isinstance(w, list) or not all(_isnum(x) for x in w):
        raise Missing("widths list on the kind=arm row")
    phases = ["secs_relax", "secs_lp", "secs_bounds", "secs_attack",
              "secs_audit"]
    qs = _kind_rows(p, "query")
    per = []
    for eps in sorted({int(_num(r, ["eps255"], "eps255")) for r in qs}):
        rs = [r for r in qs if int(_num(r, ["eps255"], "eps255")) == eps]
        tot = [sum(xnum(r, k) or 0.0 for k in phases) for r in rs]
        if not all(any(_isnum(xfield(r, k)) for k in phases) for r in rs):
            raise Missing("secs_* phase fields on the query rows")
        per.append(f"{eps}/255 {statistics.mean(tot):.2f}")
    return (f"[{','.join(str(int(x)) for x in w)}] "
            f"{int(_num(a, ['n_params'], 'n_params')):,} params / "
            f"{int(_num(a, ['n_edges'], 'n_edges')):,} spline edges "
            f"(expected {int(_num(a, ['params_expected'], 'expected')):,}, "
            f"params_ok={field(a, ['params_ok'])[1]}), test acc "
            f"{_num(a, ['test_acc'], 'test_acc'):.4f}, sha "
            f"{str(xfield(a, 'weights_sha256'))[:12]}...; mean seconds per "
            f"query (sum of the five secs_* phases): " + ", ".join(per))


def _e12a_witness(p):
    """Corollary 1 at Fashion-MNIST scale, counted over the query rows."""
    qs = _kind_rows(p, "query")
    fal = [r for r in qs if _norm(r.get("status")) == "falsified"]
    need(fal, "FALSIFIED kind=query rows")
    ok = sum(1 for r in fal if xfield(r, "cex_confirmed") is True)
    src = sorted({str(xfield(r, "witness_source")) for r in fal})
    bad = sum(1 for r in fal
              if not (_isnum(xfield(r, "attack_margin"))
                      and xnum(r, "attack_margin") < 0))
    return (f"{ok} / {len(fal)} FALSIFIED rows carry cex_confirmed=True "
            f"(of {len(qs)} queries; witness_source {', '.join(src)}); "
            f"{bad} of them fail to re-execute to a negative attacked margin")


def _e12a_32(p):
    """The 32/255 row: attack-only, and it says so in the artifact."""
    r = _kind_rows(p, "attack_only")[0]
    n = int(_num(r, ["n"], "n"))
    k = int(_num(r, ["n_robust"], "n_robust"))
    cert = field(r, ["certified"])[1]
    per = _kind_rows(p, "attack32")
    bad = sum(1 for x in per
              if _num(x, ["attack_margin"], "attack_margin") <= 0)
    return (f"{int(_num(r, ['eps255'], 'eps255'))}/255: {k}/{n} empirically "
            f"robust = {_num(r, ['empirical_robust_fraction'], 'frac'):.4f}, "
            f"method={r.get('method')}, certified={cert!r} -- NO certificate "
            f"is claimed at this radius; {bad}/{len(per)} per-image rows carry "
            f"a negative attacked margin")


def _e12b_fix(p):
    """3.69% -> 93.69%, both sides read from their own row."""
    d = [r for r in _kind_rows(p, "diagnosis")
         if _norm(str(field(r, ["column", "tag"])[1])).startswith("e9")]
    d = need(d, "kind=diagnosis row for the E9 column")[0]
    s = _kind_rows(p, "selection")[0]
    return (f"E9's configuration clean_acc {_num(d, ['clean_acc'], 'acc'):.4f} "
            f"with inside_support "
            f"{_num(d, ['inside_support'], 'support'):.4f} and "
            f"{int(_num(d, ['dead_spline_edges'], 'dead edges'))}/"
            f"{int(_num(d, ['n_layer2_edges'], 'layer-2 edges'))} layer-2 "
            f"edges identically zero -> selected net "
            f"{s.get('selected')} clean_acc "
            f"{_num(s, ['selected_acc'], 'selected_acc'):.4f} with "
            f"{_num(s, ['selected_inside_support'], 'inside'):.1%} of hidden "
            f"activations inside layer 2's spline support")


def _e12b_zero_tail(p):
    """The zero-tail trap at TRAINING time, in the numbers that diagnose it.

    ``12b-a`` renders the repair (3.69% -> 93.69%); this row renders the
    *diagnosis* -- layer 2's grid, the spline support it induces, and the
    measured hidden range that misses it entirely.  The support interval is the
    quantity the paper quotes and it exists nowhere else in this summary.
    """
    d = [r for r in _kind_rows(p, "diagnosis")
         if _norm(str(field(r, ["column", "tag"])[1])).startswith("e9")]
    d = need(d, "kind=diagnosis row for the E9 column")[0]
    return (f"layer 2's grid [{_num(d, ['grid_min'], 'grid_min'):.6g}, "
            f"{_num(d, ['grid_max'], 'grid_max'):.6g}] with cell width "
            f"{_num(d, ['cell_width'], 'cell_width'):.6g} induces a degree-3 "
            f"spline support of [{_num(d, ['support_lo'], 'support_lo'):.6g}, "
            f"{_num(d, ['support_hi'], 'support_hi'):.6g}]; the measured "
            f"layer-2 pre-activations run "
            f"[{_num(d, ['hidden_min'], 'hidden_min'):.6g}, "
            f"{_num(d, ['hidden_max'], 'hidden_max'):.6g}] over "
            f"{int(_num(d, ['n_test'], 'n_test')):,} test images, "
            f"{_num(d, ['inside_support'], 'inside_support'):.1%} of them "
            f"inside it -- so all "
            f"{int(_num(d, ['dead_spline_edges'], 'dead edges'))}/"
            f"{int(_num(d, ['n_layer2_edges'], 'layer-2 edges'))} layer-2 "
            f"edges are identically zero (Proposition 1), get no gradient, and "
            f"the arm trains to {_num(d, ['clean_acc'], 'clean_acc'):.4f}")


def _e12b_certified(p):
    qs = _kind_rows(p, "query")
    out = []
    for eps in sorted({int(_num(r, ["eps255"], "eps255")) for r in qs}):
        rs = [r for r in qs if int(_num(r, ["eps255"], "eps255")) == eps]
        k = sum(1 for r in rs if _norm(r.get("status")) == "robust")
        ce = sum(1 for r in rs
                 if _num(r, ["attack_margin"], "attack_margin") > 0)
        u = sum(1 for r in rs if _norm(r.get("status")) == "unknown")
        tail = "EQUAL" if k == ce else ("gap " + str(ce - k))
        out.append(f"{eps}/255: {k}/{len(rs)} = {k / len(rs):.4f} "
                   f"(PGD ceiling {ce / len(rs):.4f}, {tail}; {u} UNKNOWN)")
    return "; ".join(need(out, "E12b query rows carrying eps255"))


def _e12b_ibp(p):
    """Star vs IBP head-to-head, counted from the per-query bounds.

    ``margin`` and ``ibp_margin`` sit on the same row, so the comparison is
    made per query rather than between two aggregates -- "tighter on 50 of 50"
    is a per-query statement and a mean would not establish it.
    """
    qs = _kind_rows(p, "query")
    out, ties = [], 0
    for key, lab in (("ibp_margin", "IBP-plain"),
                     ("ibp_elide_margin", "IBP-elide")):
        w = t = 0
        for r in qs:
            _, v = field(r, [key])
            _, m = field(r, ["margin"])
            if _isnum(v) and _isnum(m):
                t += 1
                w += float(m) > float(v)
                ties += abs(float(m) - float(v)) <= 0.0
        if t:
            out.append(f"star strictly tighter than {lab} on {w}/{t}")
    need(out, "ibp_margin / ibp_elide_margin beside margin on the query rows")
    return "; ".join(out) + f" ({ties} exact ties)"


def _e12c_points(p, arm, mode):
    return [r for r in _kind_rows(p, "point")
            if _norm(r.get("arm")) == _norm(arm)
            and _norm(r.get("mode")) == _norm(mode)]


def _e12c_brackets(p, arm, mode):
    """(real, degenerate) bracket ratios, RECOMPUTED as r_break / r_cert_pred.

    Two things this does not do.  It does not read ``bracket_ratio`` and quote
    it -- the claim is that the ratio *is* the ladder step, so it is recomputed
    from the two radii and the recorded value is checked against it.  And it
    does not pool the points whose certified radius is zero: such a point was
    broken at the very first rung and never certified at any r, so there is no
    "certified at r, attacked at r*sqrt(2)" bracket to measure.  The producing
    script still writes ``bracket_ratio = 1.0`` on them; counting that as a
    measured ratio would report a recording convention as data.
    """
    rs = need(_e12c_points(p, arm, mode), f"{arm}/{mode} point rows")
    real, deg, dev = [], [], 0.0
    for r in rs:
        rec = xnum(r, "bracket_ratio")
        if rec is None:
            continue
        lo, hi = xnum(r, "r_cert_pred"), xnum(r, "r_break")
        if lo is not None and hi is not None and lo > 0:
            real.append(hi / lo)
            dev = max(dev, abs(hi / lo - rec))
        else:
            deg.append(rec)
    need(real + deg, f"bracket_ratio on the {arm}/{mode} point rows")
    return rs, real, deg, dev


def _e12c_bracket(p):
    rt2 = 2.0 ** 0.5
    rs, real, deg, dev = _e12c_brackets(p, "pwl", "exact")
    parts = [f"{len(real) + len(deg)} of {len(rs)} pwl/exact points carry a "
             f"bracket_ratio"]
    if real:
        parts.append(f"{len(real)} of them have r_cert_pred > 0 (a real "
                     f"bracket) and recompute to sqrt(2) within "
                     f"{max(abs(x - rt2) for x in real):.3g} absolute, "
                     f"agreeing with the recorded ratio to {dev:.3g}")
    if deg:
        parts.append(f"the other {len(deg)} have r_cert_pred = 0 -- broken at "
                     f"the first rung, so NO bracket exists -- and carry the "
                     f"recorded convention ratio "
                     f"{', '.join(sorted({fnum(x) for x in deg}))}, which is "
                     f"NOT a measured sqrt(2)")
    parts.append(f"{sum(1 for x in real if x > rt2 + 1e-12)} real bracket(s) "
                 f"above sqrt(2)")
    return "; ".join(parts)


def _e12c_hybrid(p):
    rt2 = 2.0 ** 0.5
    rs, real, deg, dev = _e12c_brackets(p, "cubic", "hybrid")
    need(real, "cubic/hybrid points with r_cert_pred > 0")
    return (f"max bracket ratio {max(real):.6g} over {len(real)} real "
            f"cubic/hybrid brackets of {len(rs)} points "
            f"({sum(1 for x in real if x > rt2 + 1e-12)} above sqrt(2); "
            f"median {statistics.median(real):.6g}; {len(deg)} degenerate "
            f"r_cert_pred = 0 excluded)")


def _e12c_unknown(p):
    """UNKNOWN counted over the ladder verdicts, per arm/mode."""
    out = []
    for arm, mode in (("pwl", "exact"), ("cubic", "hybrid")):
        rs = _e12c_points(p, arm, mode)
        if not rs:
            continue
        n = u = 0
        for r in rs:
            v = field(r, ["verdicts"])[1]
            if isinstance(v, dict):
                n += len(v)
                u += sum(1 for x in v.values() if _norm(x) == "unknown")
        out.append(f"{arm}/{mode}: {u} UNKNOWN in {n} rung verdicts over "
                   f"{len(rs)} points")
    return "; ".join(need(out, "point rows carrying a `verdicts` map"))


def _e12c_td1(p):
    """T-D1, reported verbatim.  It FAILS, and that is the point of the row."""
    c = _named_check(p, "T-D1")
    return (f"{norm_verdict(c.get('passed'))} -- {str(c.get('name'))[:70]}: "
            + _ascii(str(c.get("detail", ""))))


def _e12d_all(p):
    return [r for r in rows(p) if kind_of(r) in ("grid", "gallery")]


def _e12d_unknown(p):
    rs = need(_e12d_all(p), "E12d grid/gallery rows")
    calls = sum(int(field(r, ["n_verify_calls"])[1] or 0) for r in rs)
    unk = sum(int(field(r, ["n_unknown"])[1] or 0) for r in rs)
    nocex = sum(int(field(r, ["n_fals_no_cex"])[1] or 0) for r in rs)
    trunc = sum(1 for r in rs if field(r, ["split_truncated"])[1] is True)
    cap = sum(1 for r in rs if field(r, ["capped"])[1] is True)
    if not calls:
        raise Missing("n_verify_calls on the grid/gallery rows")
    return (f"{unk} UNKNOWN over {calls:,} exact-mode verifier calls on "
            f"{len(rs):,} points; {trunc} split_truncated; {cap} capped "
            f"(max_stars); {nocex} FALSIFIED with no witness")


def _e12d_witness(p):
    rs = need(_e12d_all(p), "E12d grid/gallery rows")
    brk = [r for r in rs if _isnum(field(r, ["r_break"])[1])]
    need(brk, "rows carrying r_break")
    bra = sum(1 for r in brk if _isnum(field(r, ["r_cert"])[1])
              and float(field(r, ["r_cert"])[1]) > 0)
    ok = sum(1 for r in brk if field(r, ["witness_ok"])[1] is True)
    return (f"{len(brk):,} points carry a break witness, {ok:,} of them "
            f"re-executed and confirmed; {len(brk) - bra} broken outright "
            f"(r_cert = 0, no bracket) and {bra:,} bracketed between r_cert "
            f"and r_break")


def _e12d_ladder(p):
    """The ladder ratio, read off the rung values the rows actually used."""
    vs = sorted({float(v) for r in _e12d_all(p)
                 for v in (field(r, ["r_cert"])[1], field(r, ["r_break"])[1])
                 if _isnum(v) and float(v) > 0})
    if len(vs) < 2:
        raise Missing("two or more distinct positive rungs in r_cert/r_break")
    rat = [vs[i + 1] / vs[i] for i in range(len(vs) - 1)]
    tgt = 2.0 ** 0.25
    return (f"{len(vs)} distinct rungs from {vs[0]:.6g} to {vs[-1]:.6g}; "
            f"consecutive ratio in [{min(rat):.12f}, {max(rat):.12f}] against "
            f"2^(1/4) = {tgt:.12f} (max deviation "
            f"{max(abs(x - tgt) for x in rat):.3g})")


def _e12d_rcert(p, net="annulus"):
    rs = [r for r in _e12d_all(p) if kind_of(r) == "grid"
          and _norm(r.get("net")) == _norm(net)]
    xs = [float(field(r, ["r_cert"])[1]) for r in need(rs, f"grid rows {net}")
          if _isnum(field(r, ["r_cert"])[1]) and float(field(r,
                                                            ["r_cert"])[1]) > 0]
    need(xs, f"positive r_cert on the {net} grid rows")
    return (f"median r_cert {statistics.median(xs):.6g} over {len(xs):,} "
            f"certified {net} grid points (of {len(rs):,}; min {min(xs):.6g}, "
            f"max {max(xs):.6g})")


def _e12d_nets(p):
    """The two drawn nets and the grids they are drawn on.  The grid side is
    ``meta.nets[*].grid_k``; the row count is read off the rows, so a grid that
    did not finish cannot render as complete."""
    nets = meta(p).get("nets")
    if not isinstance(nets, dict) or not nets:
        raise Missing("meta.nets")
    out = []
    for name in sorted(nets):
        d = nets[name]
        if not isinstance(d, dict) or not _isnum(d.get("grid_k")):
            continue
        k = int(d["grid_k"])
        rs = [r for r in rows(p) if kind_of(r) == "grid"
              and _norm(r.get("net")) == _norm(name)]
        out.append(f"{name} ({d.get('case')}, arm {d.get('arm')}): "
                   f"{int(d['params'])} params, {k}x{k} = {k * k:,} grid "
                   f"points ({len(rs):,} kind=grid rows on disk), held-out "
                   f"error {float(d['test']):.6g}")
    return "; ".join(need(out, "meta.nets entries carrying grid_k"))


def _e12d_audit(p):
    """The fast rung search audited against the full ladder.

    Agreement is counted per point, and the two cost ratios are formed from
    the summed calls and summed seconds of the SAME 60 points -- a ratio of
    two separately-taken medians would not be a speed-up on any point.
    """
    rs = need([r for r in rows(p) if kind_of(r) == "audit"],
              "E12d kind=audit rows")
    ag = sum(1 for r in rs if field(r, ["agree"])[1] is True)
    fc = sum(_num(r, ["full_calls"], "full_calls") for r in rs)
    qc = sum(_num(r, ["fast_calls"], "fast_calls") for r in rs)
    fs = sum(_num(r, ["full_secs"], "full_secs") for r in rs)
    qs = sum(_num(r, ["fast_secs"], "fast_secs") for r in rs)
    cap = sum(_num(r, ["full_capped"], "full_capped") for r in rs)
    if qc <= 0 or qs <= 0:
        raise Missing("positive fast_calls / fast_secs on the audit rows")
    return (f"{ag} / {len(rs)} audited points: the fast search returns the "
            f"same certified rung as the full ladder; it used {int(qc)} "
            f"verifier calls against {int(fc)} = {fc / qc:.2f}x fewer, in "
            f"{qs:.1f} s against {fs:.1f} s = {fs / qs:.2f}x less wall clock "
            f"({int(cap)} capped in the full ladder)")


def _e12d_exactness(p):
    """"The certificate is exact, drawn": certified margin vs attained margin.

    The gap is reported signed, because that is what the sign means -- the
    screen samples, the star solves, so ``attack - certified >= 0`` is the
    screen's shortfall and a negative value would be a soundness violation.
    """
    pairs = [(xnum(r, "margin"), xnum(r, "attack_margin"))
             for r in _e12d_all(p)]
    pairs = [(m, a) for m, a in pairs if m is not None and a is not None]
    need(pairs, "margin / attack_margin pairs (exact field names)")
    g = [a - m for m, a in pairs]
    eq = sum(1 for x in g if abs(x) <= 1e-9)
    neg = sum(1 for x in g if x < -1e-9)
    return (f"{eq:,} of {len(g):,} certified rungs agree to 1e-9 = "
            f"{eq / len(g):.1%}; median signed gap "
            f"{statistics.median(g):.3g}, max {max(g):.3g}; {neg} negative "
            f"beyond -1e-9 (a negative gap would be unsound)")


def _e13_q(p, query_set, **flt):
    rs = [r for r in rows(p) if kind_of(r) == "query"
          and _norm(r.get("query_set")) == _norm(query_set)
          and all(match(field(r, [k])[1], v) for k, v in flt.items())]
    return need(rs, f"E13 kind=query rows query_set={query_set} {flt}")


def _e13_b1(p):
    """The shared E10-B1 block, per method.

    Mean AND median bound are both rendered: the paper quotes one number for
    this block and calling it by the wrong name is exactly the kind of drift
    this file exists to make visible.
    """
    qs = _e13_q(p, "E10-B1")
    out = []
    for m in sorted({str(r.get("method")) for r in qs}):
        rs = [r for r in qs if str(r.get("method")) == m]
        k = sum(1 for r in rs if _norm(r.get("verdict")) == "robust")
        bd = [_num(r, ["bound"], "bound") for r in rs]
        sc = [_num(r, ["secs"], "secs") for r in rs]
        out.append(f"{m} {k}/{len(rs)} = {k / len(rs):.4f}, mean bound "
                   f"{statistics.mean(bd):+.4f}, median bound "
                   f"{statistics.median(bd):+.4f}, "
                   f"{statistics.median(sc) * 1000:.1f} ms/query")
    return "; ".join(need(out, "E10-B1 methods"))


def _e13_cost(p, method="crown"):
    # Exact method match, for the reason `_e9_q` gives about E9's arms: the row
    # filter is substring-tolerant and E13's methods are `crown`, `crown-ibp`,
    # `crown-best`, `crown-elide`, so `method="crown"` pulls in four methods and
    # turns a 40-query median into a 160-query one across different algorithms.
    qs = [r for r in _e13_q(p, "ladder") if str(r.get("method")) == method]
    need(qs, f"E13 ladder rows with method exactly {method!r}")
    out = []
    for d in sorted({int(_num(r, ["depth"], "depth")) for r in qs}):
        sc = [_num(r, ["secs"], "secs") for r in qs
              if int(_num(r, ["depth"], "depth")) == d]
        out.append(f"D={d}: median {statistics.median(sc) * 1000:.1f} ms, mean "
                   f"{statistics.mean(sc) * 1000:.1f} ms (n={len(sc)})")
    return f"{method}: " + "; ".join(need(out, "ladder depths"))


def _e13_depth4(p, eps=0.10, depth=4):
    qs = _e13_q(p, "ladder", depth=depth, eps=eps)
    out = []
    for m in sorted({str(r.get("method")) for r in qs}):
        rs = [r for r in qs if str(r.get("method")) == m]
        k = sum(1 for r in rs if _norm(r.get("verdict")) == "robust")
        out.append(f"{m} {k}/{len(rs)} = {k / len(rs):.2f}")
    return (f"depth {depth}, eps={eps}: " + ", ".join(need(out, "methods")))


def _e13_decomp(p, eps=0.10, depth=4):
    """The joint-predicate price, decomposed on the rows it is stated over.

    star-approx - star-approx-nt is what the `tighten` rows buy; star-approx-nt
    - crown is what CROWN's tighter intermediate boxes reclaim; the sum is the
    net gap the paper quotes.  All three come from the same 20 queries, so the
    decomposition is an identity on this block rather than three unrelated
    means.
    """
    qs = _e13_q(p, "ladder", depth=depth, eps=eps)
    mean = {}
    for m in ("star-approx", "star-approx-nt", "crown"):
        bd = [_num(r, ["bound"], "bound") for r in qs
              if str(r.get("method")) == m]
        if not bd:
            raise Missing(f"E13 ladder rows method={m} depth={depth} eps={eps}")
        mean[m] = statistics.mean(bd)
        n = len(bd)
    tig = mean["star-approx"] - mean["star-approx-nt"]
    cro = mean["star-approx-nt"] - mean["crown"]
    return (f"n={n} queries: star tighten rows {tig:+.4f}; CROWN's tighter "
            f"intermediates {cro:+.4f}; net star-approx - crown "
            f"{mean['star-approx'] - mean['crown']:+.4f} (means "
            f"star-approx {mean['star-approx']:.4f}, star-approx-nt "
            f"{mean['star-approx-nt']:.4f}, crown {mean['crown']:.4f})")


def _e13_x1(p):
    c = (meta(p).get("checks") or {}).get("C-X1_ibp_matches_e10")
    if not isinstance(c, dict):
        raise Missing("meta.checks['C-X1_ibp_matches_e10']")
    return (f"{norm_verdict(c.get('pass_'))}: {int(c.get('n_matched', 0))} "
            f"queries matched, {int(c.get('n_unmatched', 0))} unmatched, "
            f"{int(c.get('n_disagree', 0))} disagree, max |E13 - E10 cached| "
            f"= {fnum(c.get('max_abs_diff'))} (tol {fnum(c.get('tol'))})")


def _e13_gate(p, key, fields):
    """One named ``meta.checks`` entry of E13's DICT form, rendered with its
    own denominators.  ``_gate_tally`` only counts these; a gate whose numbers
    the paper quotes has to show them."""
    c = (meta(p).get("checks") or {}).get(key)
    if not isinstance(c, dict):
        raise Missing(f"meta.checks['{key}']")
    bits = [f"{f}={fnum(c[f])}" for f in fields if c.get(f) is not None]
    return f"{norm_verdict(c.get('pass_'))}: " + ", ".join(
        need(bits, f"fields {fields} on meta.checks['{key}']"))


def _e13_witness(p):
    """C-S4 beside an independent recount of the FALSIFIED rows it is about.

    "2,934 falsified rows all re-executed" is a statement about the rows, so
    the rows are counted here and the check's own denominator is printed next
    to that count -- a mismatch between them is exactly what this row exists
    to make visible.
    """
    c = (meta(p).get("checks") or {}).get("C-S4_witness_reexecution")
    if not isinstance(c, dict):
        raise Missing("meta.checks['C-S4_witness_reexecution']")
    fal = [r for r in rows(p) if kind_of(r) == "query"
           and _norm(r.get("verdict")) == "falsified"]
    need(fal, "E13 kind=query rows with verdict FALSIFIED")
    ok = sum(1 for r in fal if xfield(r, "cex_confirmed") is True)
    tail = ("" if len(fal) == c.get("n_falsified")
            else f"  ** recount {len(fal)} DISAGREES with "
                 f"{fnum(c.get('n_falsified'))} **")
    return (f"{norm_verdict(c.get('pass_'))}: n_falsified="
            f"{fnum(c.get('n_falsified'))}, n_with_witness="
            f"{fnum(c.get('n_with_witness'))}, n_rechecked="
            f"{fnum(c.get('n_rechecked'))}, n_failed="
            f"{fnum(c.get('n_failed'))}; recounted here from the rows: "
            f"{len(fal):,} FALSIFIED query rows, {ok:,} with "
            f"cex_confirmed=True{tail}")


def _e14_arm(p, arm, cont=None):
    rs = [r for r in rows(p) if kind_of(r) == "arm"
          and _norm(r.get("arm")) == _norm(arm)
          and (cont is None or bool(r.get("cont")) is cont)]
    return need(rs, f"E14 kind=arm row arm={arm} cont={cont}")[0]


def _e14_tube(p, arm, k, kind="tube"):
    rs = [r for r in rows(p) if kind_of(r) == _norm(kind)
          and _norm(r.get("arm")) == _norm(arm)
          and _isnum(r.get("k")) and int(r["k"]) == k]
    return need(rs, f"E14 kind={kind} row arm={arm} k={k}")[0]


def _e14_width(p, arm="pwl/exact/m1", k=30):
    r = _e14_tube(p, arm, k)
    wr = field(r, ["width_ratio"])[1]
    if not isinstance(wr, list) or not all(_isnum(x) for x in wr):
        raise Missing(f"width_ratio list on the {arm} k={k} tube row")
    return (f"{arm} at k={k} (t={fnum(r.get('t'))}): width_ratio "
            + ", ".join(f"{c}={float(v):.4f} ({float(v) - 1:+.1%})"
                        for c, v in zip("xy", wr))
            + f" against the sampled hull; the reach step is exact, so the "
              f"excess is the per-step box merge")


def _e14_merge(p, k=30):
    """The merge price and what it buys, in one row.

    DESIGN4 says neither half of that sentence is reportable without the
    other, so the width cost, the predicate size and the wall clock are one
    claim line, not three.
    """
    a = _e14_tube(p, "cubic/approx/m1", k)
    b = _e14_tube(p, "cubic/approx/mInf", k)
    wa = field(a, ["width_phys"])[1]
    wb = field(b, ["width_phys"])[1]
    if not (isinstance(wa, list) and isinstance(wb, list)
            and len(wa) == len(wb)):
        raise Missing(f"width_phys on the cubic/approx k={k} tube rows")
    sa = _num(_e14_arm(p, "cubic/approx/m1"), ["total_secs"], "total_secs")
    sb = _num(_e14_arm(p, "cubic/approx/mInf"), ["total_secs"], "total_secs")
    return ("merged vs un-merged at k=%d: " % k
            + ", ".join("%s %.6g -> %.6g (%+.2f%%)"
                        % (c, float(y), float(x), 100.0 * (float(x) / float(y)
                                                           - 1.0))
                        for c, x, y in zip("xy", wa, wb))
            + f"; predicate rows {int(_num(b, ['n_pred_max'], 'n_pred_max')):,}"
              f" -> {int(_num(a, ['n_pred_max'], 'n_pred_max'))}; "
              f"{sb:.1f} s -> {sa:.1f} s = {sb / sa:.1f}x faster")


def _e14_reach(p):
    """EVERY non-continuous arm, including the ones that reach no target.

    An arm with no ``k_star_*`` is the informative case, not an empty row.
    ``pwl/exact/mInf`` stopped at ``K_used=2`` of 30 on ``stop_reason
    n_stars>400`` and certified reach to NEITHER target; skipping it rendered
    six arms where seven exist, with no note -- a silently dropped negative,
    which is the worst failure mode this file has.  Arms are now rendered
    unconditionally and a missing k* is spelled out with the stop reason and
    the step the run actually got to.
    """
    K = meta(p).get("K")
    out = []
    for r in [x for x in rows(p) if kind_of(x) == "arm"
              and not bool(x.get("cont"))]:
        k1, k2 = field(r, ["k_star_T1"])[1], field(r, ["k_star_T2"])[1]
        used = field(r, ["K_used"])[1]
        why = (f"K_used={fnum(used)} of {fnum(K)}, stop_reason "
               f"{str(r.get('stop_reason'))!r}")
        line = (f"{r.get('arm')}: k*(T1)={fnum(k1)}, k*(T2)={fnum(k2)}, "
                f"avoid U1={field(r, ['avoid_U1'])[1]}, "
                f"U2={field(r, ['avoid_U2'])[1]}")
        if k1 is None and k2 is None:
            line += f" -- REACHES NEITHER TARGET ({why})"
        elif k1 is None or k2 is None:
            line += (f" -- reaches only {'T2' if k1 is None else 'T1'} "
                     f"({why})")
        out.append(line)
    return "; ".join(need(out, "E14 kind=arm rows with cont=False"))


def _e14_abort(p):
    """The numerical abort, rendered from its own row.

    A run that stopped mid-horizon because float64 gave out is a measurement
    about how far correlation-preserving propagation gets, and it must not be
    invisible in the summary: before this row, `abort`, `stop_reason` and
    `NaN` appeared ZERO times in SUMMARY.md and SUMMARY.json.  Rendered from
    ``rows[kind=abort]`` and cross-read against the arm row that carries
    ``numerical_abort``, so neither half can disappear on its own.
    """
    ab = [r for r in rows(p) if kind_of(r) == "abort"]
    arms = [r for r in rows(p) if kind_of(r) == "arm"
            and field(r, ["numerical_abort"])[1] is True]
    if not ab and not arms:
        return ("0 rows[kind=abort] and 0 arm rows with numerical_abort=True "
                "-- no arm aborted on this run")
    out = []
    for r in ab:
        out.append(f"rows[kind=abort] {r.get('arm')}: NUMERICAL ABORT at step "
                   f"{fnum(field(r, ['abort_step'])[1])} -- abort_reason "
                   f"{str(field(r, ['abort_reason'])[1])!r}, with "
                   f"{fnum(field(r, ['n_stars_at_abort'])[1])} stars and "
                   f"predicate dimension "
                   f"{fnum(field(r, ['n_pred_at_abort'])[1])}")
    for r in arms:
        out.append(f"its arm row {r.get('arm')}: stop_reason "
                   f"{str(r.get('stop_reason'))!r}, K_used "
                   f"{fnum(field(r, ['K_used'])[1])} of "
                   f"{fnum(meta(p).get('K'))}, k*(T1)="
                   f"{fnum(field(r, ['k_star_T1'])[1])}, k*(T2)="
                   f"{fnum(field(r, ['k_star_T2'])[1])}")
    return "; ".join(out)


def _e14_bloat(p):
    """The continuous-time Taylor bloat and the certified curvature it comes
    from.  Only the arm that certifies any continuous-time step carries a
    ``delta_k`` at all, so the arm is named rather than averaged over."""
    rs = [r for r in rows(p) if kind_of(r) in ("tube", "tubecont")
          and _isnum(xfield(r, "delta_k"))]
    need(rs, "delta_k on the tube / tube_cont rows")
    top = max(rs, key=lambda r: xnum(r, "delta_k"))
    ds = [xnum(r, "delta_k") for r in rs]
    ms = [xnum(r, "M_k") for r in rs if _isnum(xfield(r, "M_k"))]
    arms = sorted({str(r.get("arm")) for r in rs})
    return (f"max delta_k {max(ds):.6g} at k={fnum(top.get('k'))} on "
            f"{top.get('arm')} (min {min(ds):.6g}, mean "
            f"{statistics.mean(ds):.6g}, over {len(rs)} steps carrying one, "
            f"arm(s) {', '.join(arms)})"
            + (f"; certified curvature M_k in [{min(ms):.6g}, {max(ms):.6g}]"
               if ms else ""))


def _e14_relaxed_width(p, k=30):
    """The relaxed-cubic arms' width penalty against the sampled hull.

    ``14-a`` quotes the EXACT arm, where the excess is purely the box merge.
    These arms carry relaxation error on top of it, so they are a different
    quantity and get their own line rather than being averaged in.
    """
    rs = [r for r in rows(p) if kind_of(r) == "tube"
          and _isnum(r.get("k")) and int(r["k"]) == k
          and _norm(r.get("mode")) != "exact"]
    need(rs, f"relaxed-mode rows[kind=tube] at k={k}")
    out = []
    for r in sorted(rs, key=lambda x: str(x.get("arm"))):
        wr = xfield(r, "width_ratio")
        if isinstance(wr, list) and all(_isnum(v) for v in wr):
            out.append(f"{r.get('arm')} " + ", ".join(
                f"{c}={float(v):.4f} ({float(v) - 1:+.1%})"
                for c, v in zip("xy", wr)))
    return (f"at k={k} (t={fnum(rs[0].get('t'))}): "
            + "; ".join(need(out, f"width_ratio lists at k={k}")))


def _e14_avoid(p):
    """U1/U2 avoided at every step, recounted from the per-step separations."""
    # `kind_of` normalises, so the underscore is gone: "tube_cont" -> "tubecont".
    ts = [r for r in rows(p) if kind_of(r) in ("tube", "tubecont")]
    need(ts, "E14 tube rows")
    out = []
    for u in ("U1", "U2", "U3"):
        hit = [r for r in ts if field(r, ["hits_" + u])[1] is True]
        sep = [float(field(r, ["sep_" + u])[1]) for r in ts
               if _isnum(field(r, ["sep_" + u])[1])]
        if not sep:
            continue
        out.append(f"{u}: {len(hit)} of {len(ts)} steps intersect, min "
                   f"separation {min(sep):+.6g}")
    return "; ".join(need(out, "sep_U*/hits_U* on the tube rows"))


def _e14_u3(p):
    rs = need([r for r in rows(p) if kind_of(r) == "u3"], "E14 kind=u3 rows")
    return "; ".join(
        f"{r.get('arm')}: {r.get('verdict')} (witness from "
        f"{r.get('witness_source')} at k={fnum(r.get('witness_k'))}, "
        f"re-executed={field(r, ['reexecuted'])[1]}, "
        f"confirmed={field(r, ['confirmed'])[1]}, depth into U3 "
        f"{fnum(r.get('depth'))})" for r in rs)


def _e14_containment(p):
    """R-S1's own numbers, rendered because the paper quotes a trajectory and
    a test count for this gate and there is nowhere else for a reader to check
    them against."""
    c = (meta(p).get("checks") or {}).get("R-S1_containment")
    if not isinstance(c, dict):
        raise Missing("meta.checks['R-S1_containment']")
    # esc_net and esc_phys are DIFFERENT quantities and summing them would
    # report a disclosed finding as a gate failure: the gate is against
    # network-Euler trajectories (esc_net), while esc_phys counts PHYSICAL-
    # Euler trajectories leaving a tube that certifies the *network* -- which
    # is the model-error result (R-M1), expected and reported, not an escape
    # from the certificate.
    ts = [r for r in rows(p) if kind_of(r) in ("tube", "tubecont")]
    net = sum(int(xnum(r, "esc_net") or 0) for r in ts)
    phy = sum(int(xnum(r, "esc_phys") or 0) for r in ts)
    return (f"{norm_verdict(c.get('pass_'))}: {int(c['n_traj']):,} "
            f"network-Euler trajectories, {int(c['n_tests']):,} (arm, step, "
            f"trajectory) containment tests, {int(c['esc'])} escapes, max "
            f"excursion {fnum(c.get('max_excursion'))}; {int(c['n_exact']):,} "
            f"exact-membership LP tests, {int(c['n_exact_bad'])} bad. "
            f"Re-counted here from the {len(ts)} per-step tube rows: {net} "
            f"network-Euler escapes (the gate) and {phy} physical-Euler ones "
            f"(the model-error finding R-M1, not a certificate escape)")


def _e14_cont(p):
    """Continuous-time coverage, counted from the per-step Hk_certified flags.

    Zero certified steps on cubic/hybrid is a DISCLOSED LIMITATION -- DESIGN4
    D62 says report it rather than widen the ladder -- so it is rendered as its
    own claim line and never folded into an average with the arm that works.
    """
    rs = [r for r in rows(p) if kind_of(r) == "tubecont"]   # normalised kind
    need(rs, "E14 kind=tube_cont rows")
    out = []
    for arm in sorted({str(r.get("arm")) for r in rs}):
        sel = [r for r in rs if str(r.get("arm")) == arm]
        ok = [r for r in sel if field(r, ["Hk_certified"])[1] is True]
        bad = [r for r in sel if field(r, ["Hk_certified"])[1] is False]
        ts = [float(r["t"]) for r in ok if _isnum(r.get("t"))]
        ks = [int(r["k"]) for r in bad if _isnum(r.get("k"))]
        out.append(f"{arm}: {len(ok)} certified step(s) of {len(sel)}, "
                   + (f"horizon t <= {max(ts):.6g}" if ts else
                      "horizon t <= 0.0 -- ZERO CERTIFIED STEPS")
                   + (f", first failure at k={min(ks)}" if ks else ""))
    return "; ".join(out)


CLAIMS = [
    # ------------------------------------------------------------- sec 8.1
    ("8.1a", "8.1", "exact mode returns no UNKNOWN (Theorem 1)",
     "e1_exactness", "rows[arm=pwl, mode=exact] -> count(status==UNKNOWN) / n",
     lambda p: "%d / %d" % count_status(p, "UNKNOWN", arm="pwl", mode="exact")),
    ("8.1b", "8.1", "exact-mode certified/sampled margin width ratio ~ 1.0 "
                    "(the S5 quantity, per radius)",
     "e1_exactness",
     "rows[kind=agg, arm=pwl, mode=exact] -> (eps, margin_width)",
     lambda p: _e1_width(p, ["margin_width"])),
    ("8.1c", "8.1", "exact-mode certified/sampled logit width ratio",
     "e1_exactness",
     "rows[kind=agg, arm=pwl, mode=exact] -> (eps, logit_width)",
     lambda p: _e1_width(p, ["width_ratio", "logit_width"])),
    ("8.1d", "8.1", "every FALSIFIED carries a concrete witness (Corollary 1)",
     "e1_exactness",
     "rows[arm=pwl, mode=exact, status=FALSIFIED].cex_confirmed",
     _e1_witness),
    ("8.1e", "8.1", "UNKNOWN count by configuration (the relaxation contrast)",
     "e1_exactness", "rows[arm, mode] -> count(status==UNKNOWN) / n",
     _e1_unknown_by_cfg),
    ("8.1f", "8.1", "mean margin width ratio by configuration",
     "e1_exactness", "rows[arm, mode].margin_width -> mean",
     lambda p: _e1_width_by_cfg(p, ["margin_width"])),
    ("8.1g", "8.1", "CS2 toy: pwl/exact mean certified width ratio",
     "e5_cs2_toy", "rows[mode=exact].width_ratio -> mean",
     lambda p: _mean_ratio(p, mode="exact")),
    ("8.1h", "8.1", "CS3 Lotka-Volterra: width ratio on the R1 reference box, "
                    "and whether the certified one-step image sits in T",
     "e5_cs3_lv", "rows[kind=r1] -> *width_ratio, s_in_T", _cs3_r1),
    ("8.1i", "8.1", "CS4 Feynman: pwl/exact mean certified width ratio",
     "e5_cs4_feynman", "rows[mode=exact].width_ratio -> mean",
     lambda p: _mean_ratio(p, mode="exact")),
    ("8.1j", "8.1", "CS5 moons/tab4: exact-mode UNKNOWN count",
     "e5_cs5_tabular", "rows[mode=exact] -> count(status==UNKNOWN) / n",
     _cs5_unknown),
    # ------------------------------------------------------------- sec 8.2
    ("8.2a", "8.2", "part A: within-cell gap vs h, log-log slope (random "
                    "edge; the clean instantiation of Lemma 7)",
     "e2_splitting", "rows[kind=fit, part=A, series=random] -> slope*",
     lambda p: scan_str(p, ["slope"], part="A", series="random", limit=6)),
    ("8.2b", "8.2", "part A: the same sweep on a trained edge",
     "e2_splitting", "rows[kind=fit, part=A, series=trained] -> slope*",
     lambda p: scan_str(p, ["slope"], part="A", series="trained", limit=6)),
    ("8.2c", "8.2", "part A: sampling margin / gap_max -- the floor that "
                    "would contaminate the exponent (DESIGN gate: < 0.05)",
     "e2_splitting", "rows[kind=check, name~'ratio'+'random'] -> value, "
                     "threshold, passed",
     lambda p: check_value(p, ["ratio", "random"])
     if _has_check(p, ["ratio", "random"])
     else scan_str(p, ["ratio"], part="A", limit=6)),
    ("8.2d", "8.2", "part B: slope when sub-intervals straddle knots (a "
                    "knot-crossing sub-interval is not C2, so Lemma 7 does "
                    "not apply to it and the max is attained there)",
     "e2_splitting", "rows[kind=fit, part=B] -> slope*",
     lambda p: scan_str(p, ["slope"], part="B", limit=6)),
    ("8.2e", "8.2", "part C: hybrid_gap vs h log-log slope (Corollary 2, the "
                    "upper-bound reading)",
     "e2_splitting", "rows[kind=fitC, part=C] -> slope_hybrid*",
     lambda p: scan_str(p, ["slope", "hybrid"], part="C", limit=6)),
    ("8.2f", "8.2", "part C: hybrid:approx gap ratio across the grid sweep "
                    "(G -> ratio)",
     "e2_splitting", "rows[kind=grid, part=C] -> (G, ratio)",
     lambda p: series_str(p, ["G", "num_cells", "h"], ["ratio"], part="C")),
    ("8.2g", "8.2", "part C: ratio / (h/W)^2 -- Corollary 2 bounds it, it is "
                    "not an identity",
     "e2_splitting", "rows[part=C] -> ratio_over_hW2, correlation",
     lambda p: scan_str(p, ["ratiooverhw2"], part="C", limit=4)
     + "; " + scan_str(p, ["corr"], part="C", limit=3)),
    ("8.2h", "8.2", "part D: chord-slope suboptimality -- degree 2 is Lemma 6 "
                    "(chord exactly optimal), degree 3 is the honest cost",
     "e2_splitting", "rows[kind=aggD, part=D] -> max_rel_subopt*",
     lambda p: scan_str(p, ["maxrelsubopt"], part="D", limit=6)),
    # ------------------------------------------------------------- sec 8.3
    ("8.3a", "8.3", "[2,m]: star count vs output width m (Lemma 4(4))",
     "e3_structure", "rows[panel=A, family=[2,m]] -> stars_out per point, over m",
     lambda p: const_str(p, ["sweep_val", "m"], ["stars_out"],
                         ["point_idx", "point", "pos"], panel="A",
                         family="2,m")),
    ("8.3b", "8.3", "[2,6,m]: star count vs output width m",
     "e3_structure", "rows[panel=A, family=[2,6,m]] -> stars_out per point, over m",
     lambda p: const_str(p, ["sweep_val", "m"], ["stars_out"],
                         ["point_idx", "point", "pos"], panel="A",
                         family="2,6,m")),
    ("8.3c", "8.3", "[2,6,m]: wall time across m (flat within noise)",
     "e3_structure", "rows[panel=A, family=[2,6,m]] -> max/min secs over m, per point",
     lambda p: ratio_str(p, ["sweep_val", "m"], ["secs"],
                         ["point_idx", "point", "pos"], panel="A",
                         family="2,6,m")),
    ("8.3d", "8.3", "nonlinear-unit count that grows while the star count "
                    "does not",
     "e3_structure", "rows[panel=A, family=[2,6,m]] -> (m, edges_total)",
     lambda p: series_str(p, ["sweep_val", "m"], ["edges_total", "edges",
                          "units"], panel="A", family="2,6,m")),
    # ------------------------------------------------------------- sec 8.4
    ("8.4a", "8.4", "cost vs grid G (Theorem 4)",
     "e3_structure", "rows[panel=B] -> (G, stars_out)",
     lambda p: series_str(p, ["sweep_val", "G", "num_cells"],
                          ["stars_out", "stars"], panel="B")),
    ("8.4b", "8.4", "wall time vs grid G",
     "e3_structure", "rows[panel=B] -> (G, secs)",
     lambda p: series_str(p, ["sweep_val", "G", "num_cells"],
                          ["secs", "seconds"], panel="B")),
    ("8.4c", "8.4", "cost vs depth: stars per layer compound",
     "e3_structure", "rows[panel=C] -> (depth, stars_out)",
     lambda p: series_str(p, ["sweep_val", "depth", "n_layers"],
                          ["stars_out", "stars"], panel="C")),
    ("8.4d", "8.4", "cost vs input width: per_layer[0] == prod_p r_p "
                    "(Theorem 4, direct)",
     "e3_structure", "rows[panel=D] -> (n_in, layer1_stars == per_layer[0])",
     lambda p: series_str(p, ["sweep_val", "n_in"],
                          ["layer1_stars", "per_layer0"], panel="D")),
    ("8.4e", "8.4", "cost vs input width: total stars",
     "e3_structure", "rows[panel=D] -> (n_in, stars_out)",
     lambda p: series_str(p, ["sweep_val", "n_in"],
                          ["stars_out", "stars"], panel="D")),
    ("8.4f", "8.4", "cost of degree/mode on one task: mean seconds per query",
     "e1_exactness", "rows[arm, mode].secs -> mean", _e1_secs_by_cfg),
    # ------------------------------------------------------------- sec 8.5
    ("8.5a", "8.5", "instance 1 (1-D, box strictly beyond the grid): kanverify "
                    "certified interval (the edge is identically zero there)",
     "e4_zero_tail",
     "rows[instance=I1, propagator=kanverify, box_kind=out-of-grid] -> cert_lo, "
     "cert_hi", lambda p: _interval(p, instance="I1", propagator="kanverify")),
    ("8.5b", "8.5", "instance 1: extrapolating propagator's certified interval "
                    "(Proposition 1(i))",
     "e4_zero_tail",
     "rows[instance=I1, propagator=extrap, box_kind=out-of-grid] -> cert_lo, "
     "cert_hi", lambda p: _interval(p, instance="I1", propagator="extrap")),
    ("8.5c", "8.5", "instance 2 (2-D headline): kanverify certified vs sampled",
     "e4_zero_tail",
     "rows[instance=I2, propagator=kanverify, box_kind=out-of-grid] -> cert/samp",
     lambda p: _interval(p, instance="I2", propagator="kanverify", samp=True)),
    ("8.5d", "8.5", "instance 2: extrapolating certified interval -- it "
                    "excludes every reachable value (the false ROBUST)",
     "e4_zero_tail",
     "rows[instance=I2, propagator=extrap, box_kind=out-of-grid] -> cert_lo, "
     "cert_hi", lambda p: _interval(p, instance="I2", propagator="extrap")),
    ("8.5e", "8.5", "the flipped verdict on instance 2 (true answer vs the "
                    "extrapolating verifier's)",
     "e4_zero_tail", "rows[instance=I2, box_kind=out-of-grid] -> verdict per "
                     "propagator", lambda p: _verdict_pair(p, "I2")),
    ("8.5f", "8.5", "in-grid control: the two propagators agree, so the "
                    "divergence is the tail rule and nothing else",
     "e4_zero_tail", "rows[kind=check, name~'in-grid agreement'] -> value, "
                     "threshold",
     lambda p: check_value(p, ["ingrid"]) if _has_check(p, ["ingrid"])
     else scan_str(p, ["agree"])),
    ("8.5g", "8.5", "trained pwl net, box escaping the grid: verdict and "
                    "soundness (Proposition 1(iii))",
     "e4_zero_tail", "rows[kind=trained] -> status, sound, stars, width_ratio",
     lambda p: _trained_row(p)),
    # ------------------------------------------------------------- sec 8.6
    ("8.6a", "8.6", "held-out degradation, best pwl vs cubic, per task "
                    "(Theorem 5 remark; > 1 means the verifiable arm is worse)",
     "e7_price", "rows[kind=headline] -> (task, ratio_mean)",
     lambda p: _e7_pairs(p, ["ratio_mean", "ratio", "degradation"])),
    ("8.6a2", "8.6", "the same at each arm's best seed rather than its mean",
     "e7_price", "rows[kind=headline] -> (task, ratio_min)",
     lambda p: _e7_pairs(p, ["ratio_min"])),
    ("8.6b", "8.6", "tuned grid G for the pwl arm (the G minimising the "
                    "3-seed mean held-out score), against the cubic's own G",
     "e7_price", "rows[kind=headline] -> (task, pwl_G, cubic_G)",
     lambda p: _e7_pairs(p, ["pwl_G", "cubic_G"], limit=18)),
    ("8.6c", "8.6", "parameter counts, cubic vs best pwl",
     "e7_price", "rows[kind=headline] -> (task, cubic_params, pwl_params)",
     lambda p: _e7_pairs(p, ["cubic_params", "pwl_params"], limit=18)),
    ("8.6d", "8.6", "seed spread over the three seeds -- the pwl arm's real "
                    "and unhidden cost (bounded spline support: a hidden unit "
                    "whose pre-activations leave the grid gets no gradient, "
                    "and the silu branch that would rescue it is what this "
                    "arm removes)",
     "e7_price", "rows[kind=headline] -> (task, cubic_held_std, pwl_held_std)",
     lambda p: _e7_pairs(p, ["cubic_held_std", "pwl_held_std"], limit=18)),
    ("8.6e", "8.6", "worst-to-best seed spread ratio per arm",
     "e7_price", "rows[kind=headline] -> (task, cubic_spread, pwl_spread)",
     lambda p: _e7_pairs(p, ["cubic_spread", "pwl_spread"], limit=18)),
    # ------------------------------------------------------------- sec 8.7
    ("8.7a", "8.7", "CS1 pendulum: P1 initial set and P2 unsafe-set boxes "
                    "proved (barrier sign over the operating region)",
     "e5_cs1_pendulum", "aggregate rows tagged P1/P2 -> n_proved / n_boxes",
     lambda p: proved_str(p, "P2") + " -- P1: " + proved_str(p, "P1")),
    ("8.7b", "8.7", "CS1: P3 actuator limit |u| <= 14.0 (true max 13.16) "
                    "proved",
     "e5_cs1_pendulum", "aggregate rows tagged P3 -> n_proved at limit 14",
     lambda p: proved_str(p, "P3", ("n_proved_14", "n_proved_14_0",
                                    "proved_14", "n_proved"))),
    ("8.7c", "8.7", "CS1: P3 at the 2%-tighter limit 13.0 -- must NOT prove "
                    "everywhere, or the check is vacuous",
     "e5_cs1_pendulum", "aggregate rows tagged P3 -> n_proved at limit 13",
     lambda p: proved_str(p, "P3", ("n_proved_13", "n_proved_13_0",
                                    "proved_13"))),
    ("8.7d", "8.7", "CS2 toy: certified global enclosure vs the sampled and "
                    "analytic ranges",
     "e5_cs2_toy", "aggregate rows -> hull / max / min fields",
     lambda p: agg_fields(p, ["hull", "cert_max", "cert_min", "analytic",
                              "overshoot"], limit=8)),
    ("8.7e", "8.7", "CS2: Q2 monotone-ladder pairs ordered (a sound ordering "
                    "statement, not a pointwise derivative claim)",
     "e5_cs2_toy", "rows[kind=q2_pair] -> proved, true_holds, split by spec",
     lambda p: first_ok(lambda: _cs2_q2(p),
                        lambda: proved_by(p, "q2_pair"),
                        lambda: proved_str(p, "Q2"))),
    ("8.7f", "8.7", "CS3 LV: R2 one-step positivity near the prey axis",
     "e5_cs3_lv", "aggregate rows tagged R2 -> proved / n_boxes",
     lambda p: proved_str(p, "R2", ("n_proved", "proved"))),
    ("8.7g", "8.7", "CS3: R3 certified approximation-error envelope for the "
                    "learned vector field vs the true LV right-hand side",
     "e5_cs3_lv", "aggregate rows tagged R3 -> max |certified - true|",
     lambda p: agg_fields(p, ["err", "envelope"], limit=6)),
    ("8.7h", "8.7", "CS4 Feynman: |f_net| <= 1 proved -- relativistic "
                    "velocity addition never exceeds c",
     "e5_cs4_feynman", "rows[kind=v1_config] -> n_proved_1 / n_boxes",
     lambda p: proved_str(p, "V1", ("n_proved_1",))),
    ("8.7i", "8.7", "CS4: the same property at the tighter threshold 0.99 "
                    "(where it stops being provable is informative)",
     "e5_cs4_feynman", "rows[kind=v1_config] -> n_proved_0.99 / n_boxes",
     lambda p: proved_str(p, "V1", ("n_proved_0.99", "n_proved_099"))),
    ("8.7i2", "8.7", "CS4: certified global max |f_net| vs sampled and "
                     "analytic",
     "e5_cs4_feynman", "rows[kind=v1_config] -> cert_max_abs, samp_max_abs, "
                       "analytic_max",
     lambda p: agg_fields(p, ["cert_max_abs", "samp_max_abs", "true_max_abs",
                              "analytic_max"], limit=8)),
    ("8.7j", "8.7", "CS4b variant basis (FastKAN-style RBF): certified boxes "
                    "sound, mean width ratio",
     "e5_cs4b_rbf", "rows -> width_ratio -> mean; count(sound)",
     lambda p: _rbf(p)),
    ("8.7k", "8.7", "CS5 tabular/moons: certified accuracy (correct AND "
                    "provably robust) vs clean accuracy",
     "e5_cs5_tabular", "rows[kind=agg] -> certified and clean accuracy by "
                       "(net, arm, mode, eps)",
     lambda p: agg_fields(p, ["certified_acc", "cert_acc", "clean_acc",
                              "verified", "acc"], limit=12)),
    # ------------------------------------------------- positioning (not sec 8)
    ("P1", "P", "E6 MILP baseline: verdict agreement (both methods are exact)",
     "e6_milp", "rows -> count(milp_verdict == star_verdict) / n",
     lambda p: _agree(p)),
    ("P2", "P", "E6: median seconds per query, MILP vs exact-star, and the "
                "ratio -- the baseline is faster at this scale, and the paper "
                "says so",
     "e6_milp", "rows -> median(milp_secs), median(star_secs)",
     lambda p: _milp_speed(p)),
    ("P3", "P", "E6: |milp_margin - star_margin| over all queries",
     "e6_milp", "rows -> max |milp_margin - star_margin|",
     lambda p: _milp_margin_gap(p)),
    # ------------------------------------------------ sec 8.7 at MNIST scale
    # DESIGN2 sec 2.  Every E9 row below is stated over the `cubic` arm with
    # `tighten=True`, which is the configuration DESIGN2 sec 2.4 computes the
    # certified box for; the arm and the setting are named in the row key so a
    # reader cannot mistake the denominator.
    ("9a", "8.7", "E9 MNIST: the certified networks -- an efficient-kan FCKAN "
                  "on raw 784-input MNIST, no normalisation",
     "e9_mnist", "rows[kind=arm] -> params, edges, test_acc, weights_sha256",
     _e9_arms),
    ("9b", "8.7", "E9: certified fraction of 50 correctly-classified images "
                  "per radius, with its Wilson 95% interval and the empirical "
                  "PGD ceiling -- equality is decision-completeness at that "
                  "radius",
     "e9_mnist", "rows[kind=query, arm=cubic, tighten=True] -> "
                 "count(ROBUST)/n and count(attack_margin>0)/n, by eps255",
     lambda p: "; ".join(_e9_certified(p))),
    ("9c", "8.7", "E9: certified accuracy (correct AND provably robust) = "
                  "clean accuracy x certified fraction",
     "e9_mnist", "meta.clean_acc[cubic] x rows[arm=cubic, tighten=True] "
                 "count(ROBUST)/n, by eps255",
     _e9_cert_acc),
    ("9d", "8.7", "E9: mean certified-vs-attacked margin gap -- the relaxation "
                  "cost, measured against the attainable floor",
     "e9_mnist", "rows[arm=cubic, tighten=True] -> mean(attack_margin - "
                 "margin), by eps255",
     _e9_gap),
    ("9e", "8.7", "E9: UNKNOWN count -- approx-star decides all but a handful "
                  "of queries at this scale",
     "e9_mnist", "rows[kind=query] -> count(status==UNKNOWN) / n",
     _e9_unknown),
    ("9f", "8.4", "E9: S1, the blocking sparse-vs-dense equality, and the "
                  "dense predicate it makes unnecessary (Theorem 4's cost law "
                  "at n = 784)",
     "e9_mnist", "rows[kind=validation] -> worst_abs_diff; meta.dense_bytes; "
                 "rows[kind=query].nnz / n_row / n_pred",
     _e9_sparse),
    ("9g", "8.4", "E9: the one capped exact-mode probe at n = 784 -- measured, "
                  "not asserted",
     "e9_mnist", "rows[kind=exact_probe] -> stars, secs, n_lp_bounds, speedup",
     _e9_probe),
    ("9h", "8.6", "E9 NEGATIVE RESULT: the depth-2 stretch arm does not train "
                  "at DESIGN2 sec 1.2's mandated grid -- E7 sec 13's "
                  "hidden-unit death mode, confirming sec 2.7's mechanism",
     "e9_mnist", "rows[kind=stretch_diagnosis] -> hidden range vs layer-2 "
                 "spline support, clean_acc",
     _e9_stretch),
    # ------------------------------------------- positioning at scale (E10)
    ("P4", "P", "E10: every reported bound of every method respects the "
                "attainable floor -- the gate that makes the comparison "
                "meaningful in both directions",
     "e10_competitors", "rows[kind in query/box/mnist].sound -> count(false)",
     _e10_floor),
    ("P5", "P", "E10 COMPETITOR WIN: tightest bound per query when time is "
                "ignored entirely (B1 annulus, cubic [2,6,2])",
     "e10_competitors", "rows[bench=B1] -> argmax(bound) per query, ties to "
                        "1e-12",
     lambda p: _e10_tight(p, "B1")),
    ("P6", "P", "E10 COMPETITOR WIN: IBP is the fastest method on B1 and it "
                "is not close -- median seconds per query, per method",
     "e10_competitors", "rows[bench=B1] -> median(secs) by method",
     lambda p: _e10_cost(p, "B1")),
    ("P7", "P", "E10: the MNIST MILP at K=2 -- one image, one radius, one "
                "class pair, against one star propagation that answers all "
                "nine",
     "e10_competitors", "rows[bench=B5] -> encoding size, status, nodes, dual "
                        "bound vs star bound vs PGD",
     _e10_b5),
    ("P8", "P", "E10 C9, closed here across the two JSONs: E10 deferred it "
                "because E9 had not finished writing when E10 measured",
     "e10_competitors", "meta.checks.C9.e10_weights_sha256 vs "
                        "results/e9_mnist.json :: meta.weights_sha256[cubic]",
     _e10_c9),
    ("P9", "P", "E10: the depth qualifier on the elision finding -- from "
                "depth 2 the star beats final-layer-elided IBP on every query "
                "(the per-coordinate decomposition that makes elision "
                "near-exact at depth 1 is gone once two edges share a hidden "
                "coordinate)",
     "e10_competitors",
     "rows[kind=query, bench=B1, method in {star-hybrid, ibp-elide}] -> "
     "count(hybrid bound > elide bound) per (idx, eps); median/max ratio over "
     "the pairs with both bounds > 0; meta.checks.C2.n_elide_beats_hybrid",
     _e10_elide),
    ("P10", "P", "E9 vs E10: two independent sparse-star implementations on "
                 "the MNIST queries they share -- the comparison E10's own C9 "
                 "could not make, recorded by "
                 "`experiments/e9_e10_crosscheck.py`",
     "e9_e10_crosscheck",
     "meta.n_matched / worst_abs_margin_diff / verdict_mismatches; rows -> "
     "max |e9_margin - e10_bound|, count(e9_status != e10_verdict)",
     _crosscheck),
    # -------------------------------------------------- E11a / E11b (E11)
    ("11-a", "E11", "E11a Lie discharge on the pendulum: the cover -- grid, "
                    "band (the boxes whose certified B range straddles 0, so "
                    "they cover the zero level set) and the 2x2 refinement to "
                    "depth 2",
     "e11_lie", "meta.grid, meta.max_depth; rows[kind=agg] -> n_grid, n_band, "
                "n_proved_d0, n_split_d0, n_depth1, n_depth2, n_terminal",
     _e11_cover),
    ("11-b", "E11", "E11a cubic barrier (hybrid): band boxes on which the "
                    "derivative condition is discharged (Proposition 2)",
     "e11_lie", "rows[kind=agg, arm=cubic] -> n_roots_discharged / n_band, "
                "roots_frac; recounted from rows[kind=leaf, status!=SPLIT]",
     lambda p: _e11_roots(p, "cubic")),
    ("11-c", "E11", "E11a cubic: what sub-splitting buys, against the sampled "
                    "maximum and the design barrier's own value on the same "
                    "cover -- every remaining failure is enclosure slack",
     "e11_lie", "rows[kind=agg, arm=cubic] -> worst_sup_L_d0, worst_sup_L, "
                "samp_L_max, tgt_sup_L, n_attainable",
     lambda p: _e11_refine(p, "cubic")),
    ("11-d", "E11", "E11a NEGATIVE RESULT about the trained network: the "
                    "degree-1 barrier (exact) passes both sign conditions and "
                    "the derivative check EXHIBITS genuine zero-level "
                    "violations -- the defect class a surrogate pipeline "
                    "cannot see",
     "e11_lie", "rows[kind=agg, arm=pwl] -> n_band, n_roots_discharged, "
                "n_lvl_violation, lvl_L_max; recounted from rows[kind=leaf, "
                "status=FAILED, lvl_violation=True] -> lvl_L, lvl_n",
     lambda p: _e11_violations(p, "pwl")),
    ("11-e", "E11", "E11a: the recorded soundness gates (derivative edges vs "
                    "finite differences, certified gradient / Lie / "
                    "controller enclosures contain the samples)",
     "e11_lie", "meta.checks -> count(True) / count(all)", _e11_gates),
    ("11c-a", "E11", "E11c cubic barrier, E11's enclosure refined past depth 2: "
                     "band boxes discharged (the full discharge Section 6 and "
                     "App. B.5 quote), node count, worst certified sup L_f B",
     "e11c_lie_deep", "rows[kind=agg, variant=nat] -> n_band, "
                      "n_roots_discharged, n_nodes, n_terminal, n_proved, "
                      "n_off_band, n_failed, n_unresolved, depth_used, "
                      "worst_sup_L, samp_L_max, secs; recounted from "
                      "rows[kind=node, band=True, status_nat != SPLIT]",
     lambda p: _e11c_discharge(p, "nat")),
    ("11c-b", "E11", "E11c with the mean-value-form enclosure intersected in "
                     "(variant int): the same discharge at a shallower depth "
                     "with fewer nodes",
     "e11c_lie_deep", "rows[kind=agg, variant=int] -> as 11c-a; recounted from "
                      "rows[kind=node, in_int_tree=True, band=True, "
                      "status_int != SPLIT]",
     lambda p: _e11c_discharge(p, "int")),
    ("11c-c", "E11", "E11c: the band covers the zero level set -- bisection-"
                     "located points on {B_net = 0}, each in a PROVED leaf "
                     "with L_f B below that leaf's certified sup; the largest "
                     "L_f B on the level set; the level set inside X",
     "e11c_lie_deep", "rows[kind=levelset, tree=nat] -> n_points, n_covered, "
                      "n_in_proved_leaf, n_L_below_cert, L_max, all_proved, "
                      "cover_ok; rows[kind=inside] -> n, min_b_lo, n_band",
     _e11c_levelset),
    ("11c-d", "E11", "E11c reproduces E11's depth<=2 tree to 0.0 and "
                     "re-certifies every node from the released checkpoints "
                     "bit for bit (determinism)",
     "e11c_lie_deep", "rows[kind=e11_repro] -> n_e11, n_mine, same_boxes, "
                      "statuses_match, max_abs_diff_leaf, max_abs_diff_grid; "
                      "rows[kind=determinism] -> n_identical / n_total, source",
     _e11c_repro),
    ("11c-e", "E11", "E11c: the recorded gates (E11's four per node plus the "
                     "mean-value-form gates, the level-set cover, the E11 "
                     "reproduction and the determinism pass)",
     "e11c_lie_deep", "meta.checks -> count(True) / count(all)", _e11_gates),
    ("11-f", "E11", "E11b slope ablation: the per-cell headroom E2 part D "
                    "measured, on the cells a verifier actually touches",
     "e11_slope", "rows[kind=gap] -> count(used=True) / n; "
                  "(chord_gap - opt_gap)/opt_gap -> median, max; "
                  "meta.distinct_edge_cells, meta.e2_deg3_subopt",
     _e11_headroom),
    ("11-g", "E11", "E11b NEGATIVE RESULT: what closing that headroom buys "
                    "end to end and what it costs -- neither half is "
                    "reportable without the other",
     "e11_slope", "rows[kind=e1, arm=chord|opt] paired on (eps, pos) -> "
                  "mean(attack_margin - margin), count(status flips), "
                  "sum(secs); rows[kind=cs1] paired on (prop, idx)",
     _e11_end_to_end),
    # ------------------------------------------ E12a-E12d (DESIGN3 sec 1-4)
    ("12a-a", "E12", "E12a Fashion-MNIST: certified fraction of 50 "
                     "correctly-classified images per radius, with its Wilson "
                     "95% interval and the empirical PGD ceiling -- equality "
                     "is decision-completeness at that radius",
     "e12a_fashion", "rows[kind=query] -> count(ROBUST)/n and "
                     "count(attack_margin>0)/n, by eps255",
     _e12a_certified),
    ("12a-b", "E12", "E12a: UNKNOWN count over every query",
     "e12a_fashion", "rows[kind=query] -> count(status==UNKNOWN) / n",
     _e12a_unknown),
    ("12a-c", "E12", "E12a: clean test accuracy of the verified arm on the "
                     "full 10,000-image test set",
     "e12a_fashion", "rows[kind=testpoints].clean_acc_full_test; "
                     "rows[kind=arm].test_acc",
     _e12a_clean),
    ("12a-d", "E12", "E12a: the 32/255 row -- Alter et al.'s grayscale attack "
                     "budget, reported ATTACK-ONLY with no certificate",
     "e12a_fashion", "rows[kind=attack_only] -> n_robust/n, certified; "
                     "rows[kind=attack32].attack_margin",
     _e12a_32),
    ("12a-e", "E12", "E12a: the certified network itself (the efficient-kan "
                     "configuration of the attacked family) and the measured "
                     "cost per query",
     "e12a_fashion", "rows[kind=arm] -> widths, n_params, n_edges, test_acc, "
                     "weights_sha256; rows[kind=query] -> mean(secs_relax + "
                     "secs_lp + secs_bounds + secs_attack + secs_audit) by "
                     "eps255",
     _e12a_net),
    ("12a-f", "E12", "E12a: every FALSIFIED verdict carries a confirmed "
                     "counterexample (Corollary 1, at Fashion-MNIST scale)",
     "e12a_fashion", "rows[kind=query, status=FALSIFIED] -> cex_confirmed, "
                     "witness_source, attack_margin",
     _e12a_witness),
    ("12b-a", "E12", "E12b depth-2 repair: E9's dead configuration against the "
                     "same architecture with layer 2's grid moved to cover the "
                     "measured hidden range (bit-identical layer 1)",
     "e12b_depth2", "rows[kind=diagnosis, column=e9].clean_acc -> "
                    "rows[kind=selection].selected_acc, "
                    "selected_inside_support",
     _e12b_fix),
    ("12b-b", "E12", "E12b: certified fraction per radius on 25 images, "
                     "against the empirical robust set",
     "e12b_depth2", "rows[kind=query] -> count(ROBUST)/n and "
                    "count(attack_margin>0)/n, by eps255",
     _e12b_certified),
    ("12b-c", "E12", "E12b: the star is tighter than IBP and than final-layer-"
                     "elided IBP on every query -- the flip of E10's depth-1 "
                     "finding, per query, not on average",
     "e12b_depth2", "rows[kind=query] -> count(margin > ibp_margin), "
                    "count(margin > ibp_elide_margin)",
     _e12b_ibp),
    ("12b-d", "E12", "E12b: the zero-tail trap at TRAINING time, diagnosed -- "
                     "layer 2's grid, the spline support it induces, and the "
                     "hidden range that misses it entirely (Proposition 1 "
                     "applied to the pre-activations, not to a query box)",
     "e12b_depth2", "rows[kind=diagnosis, column=e9] -> grid_min/grid_max, "
                    "cell_width, support_lo/support_hi, hidden_min/hidden_max, "
                    "inside_support, dead_spline_edges / n_layer2_edges, "
                    "clean_acc",
     _e12b_zero_tail),
    ("12c-a", "E12", "E12c tabular: the degree-1/exact arm's bracket ratio "
                     "against the sqrt(2) ladder step",
     "e12c_tabular", "rows[kind=point, arm=pwl, mode=exact] -> bracket_ratio, "
                     "split by r_cert > 0",
     _e12c_bracket),
    ("12c-b", "E12", "E12c: UNKNOWN over the ladder verdicts, exact arm "
                     "against hybrid (Theorem 1 vs the relaxation)",
     "e12c_tabular", "rows[kind=point].verdicts -> count(UNKNOWN) / n, by "
                     "(arm, mode)",
     _e12c_unknown),
    ("12c-c", "E12", "E12c: what the cubic/hybrid arm gives away, in certified "
                     "radius",
     "e12c_tabular", "rows[kind=point, arm=cubic, mode=hybrid] -> "
                     "max(bracket_ratio)",
     _e12c_hybrid),
    ("12c-d", "E12", "E12c T-D1 GATE FAILURE (drybean standardisation "
                     "tolerance) -- reported verbatim, never weakened; see "
                     "also the soundness matrix",
     "e12c_tabular", "meta.checks[name~'T-D1'] -> passed, detail",
     _e12c_td1),
    ("12d-a", "E12", "E12d drawn gallery: UNKNOWN, truncation and capping over "
                     "every exact-mode verifier call",
     "e12d_gallery", "rows[kind in grid/gallery] -> sum(n_unknown), "
                     "sum(n_verify_calls), count(split_truncated)",
     _e12d_unknown),
    ("12d-b", "E12", "E12d: break witnesses, split into broken-outright and "
                     "bracketed",
     "e12d_gallery", "rows[kind in grid/gallery] -> count(r_break), by "
                     "r_cert > 0; witness_ok",
     _e12d_witness),
    ("12d-c", "E12", "E12d: the radius ladder's step ratio, read off the rung "
                     "values the rows used",
     "e12d_gallery", "rows[kind in grid/gallery] -> sorted distinct "
                     "r_cert/r_break -> consecutive ratios vs 2^(1/4)",
     _e12d_ladder),
    ("12d-d", "E12", "E12d: median certified radius over the annulus grid",
     "e12d_gallery", "rows[kind=grid, net=annulus] -> median(r_cert > 0)",
     lambda p: _e12d_rcert(p, "annulus")),
    ("12d-d2", "E12", "E12d: median certified radius over the moons grid (the "
                      "second drawn net; its own denominator, never pooled "
                      "with the annulus)",
     "e12d_gallery", "rows[kind=grid, net=moons] -> median(r_cert > 0)",
     lambda p: _e12d_rcert(p, "moons")),
    ("12d-f", "E12", "E12d: the two drawn nets and the grids they are drawn "
                     "on",
     "e12d_gallery", "meta.nets[*] -> params, arm, grid_k, test; "
                     "rows[kind=grid] -> count by net",
     _e12d_nets),
    ("12d-g", "E12", "E12d: the fast rung search audited against the full "
                     "ladder -- what the shortcut costs in agreement and what "
                     "it saves in calls and wall clock",
     "e12d_gallery", "rows[kind=audit] -> count(agree), sum(full_calls) / "
                     "sum(fast_calls), sum(full_secs) / sum(fast_secs), "
                     "sum(full_capped)",
     _e12d_audit),
    ("12d-e", "E12", "E12d EXACTNESS, DRAWN: certified margin against the "
                     "screen's attained margin -- in exact mode the star LP's "
                     "minimum IS the true minimum, so a gap is the screen's "
                     "shortfall, never slack in the certificate",
     "e12d_gallery", "rows[kind in grid/gallery] -> count(|attack_margin - "
                     "margin| <= 1e-9) / n; median(attack_margin - margin)",
     _e12d_exactness),
    # --------------------------------------------------- E13 (DESIGN4 sec 1)
    ("13-a", "E13", "E13 CROWN-style on the E10-B1 block shared with E10: "
                    "certified count and bound per method, on identical "
                    "queries",
     "e13_crown", "rows[kind=query, query_set=E10-B1] -> count(ROBUST)/n, "
                  "mean/median(bound), median(secs), by method",
     _e13_b1),
    ("13-b", "E13", "E13: cost per query on the depth ladder",
     "e13_crown", "rows[kind=query, query_set=ladder, method=crown] -> "
                  "median/mean(secs), by depth",
     lambda p: _e13_cost(p, "crown")),
    ("13-c", "E13", "E13: certified fraction on the depth-4 ladder at "
                    "eps=0.10 -- CROWN matches the star carrier there",
     "e13_crown", "rows[kind=query, query_set=ladder, depth=4, eps=0.1] -> "
                  "count(ROBUST)/n, by method",
     lambda p: _e13_depth4(p, 0.10, 4)),
    ("13-d", "E13", "E13: the joint predicate's price, decomposed -- what the "
                    "star's tighten rows buy, what CROWN's tighter "
                    "intermediate boxes reclaim, and the net",
     "e13_crown", "rows[kind=query, query_set=ladder, depth=4, eps=0.1] -> "
                  "mean(bound) for star-approx, star-approx-nt, crown",
     lambda p: _e13_decomp(p, 0.10, 4)),
    ("13-e", "E13", "E13 C-X1: E13's own IBP reproduces E10's cached IBP rows "
                    "on the shared block -- the licence to put the two runs in "
                    "one table",
     "e13_crown", "meta.checks['C-X1_ibp_matches_e10'] -> n_matched, "
                  "n_disagree, max_abs_diff",
     _e13_x1),
    ("13-f", "E13", "E13: the MUST-PASS gates, tallied from the artifact",
     "e13_crown", "meta.checks[*].pass_ -> count(True) / count(gated)",
     _gate_tally),
    ("13-g", "E13", "E13 C-S1: no method's bound exceeds the exact one on the "
                    "queries where an exact answer exists -- the gate that "
                    "makes 'tighter' meaningful across the family",
     "e13_crown", "meta.checks['C-S1_bound_never_exceeds_exact'] -> "
                  "n_compared, n_violations, max_excess, tol",
     lambda p: _e13_gate(p, "C-S1_bound_never_exceeds_exact",
                         ("n_compared", "n_violations", "max_excess", "tol"))),
    ("13-h", "E13", "E13 C-S4: every FALSIFIED verdict's witness re-executed "
                    "through the true network (Corollary 1 across the whole "
                    "E13 run)",
     "e13_crown", "meta.checks['C-S4_witness_reexecution'] -> n_falsified, "
                  "n_with_witness, n_rechecked, n_failed; recounted from "
                  "rows[kind=query, verdict=FALSIFIED].cex_confirmed",
     _e13_witness),
    # --------------------------------------------------- E14 (DESIGN4 sec 2)
    ("14-a", "E14", "E14 reach tubes: the exact arm's certified tube against "
                    "the sampled hull at the final step -- the price of the "
                    "per-step box merge, uncontaminated by relaxation error",
     "e14_reachtube", "rows[kind=tube, arm=pwl/exact/m1, k=30] -> width_ratio",
     _e14_width),
    ("14-b", "E14", "E14: what merging costs and what it buys, on the one arm "
                    "where both are feasible (neither half is reportable "
                    "without the other)",
     "e14_reachtube", "rows[kind=tube, arm=cubic/approx/{m1,mInf}, k=30] -> "
                      "width_phys, n_pred_max; rows[kind=arm].total_secs",
     _e14_merge),
    ("14-c", "E14", "E14: the step at which the whole certified set sits "
                    "inside each target (reach), per arm -- INCLUDING the arm "
                    "that reaches neither, rendered with its stop reason "
                    "rather than dropped",
     "e14_reachtube", "rows[kind=arm, cont=False] -> k_star_T1, k_star_T2, "
                      "avoid_U1, avoid_U2, K_used, stop_reason (every arm, "
                      "no filter on k_star_*)",
     _e14_reach),
    ("14-d", "E14", "E14: the unsafe sets, recounted from the per-step "
                    "certified separations rather than from the arm flags",
     "e14_reachtube", "rows[kind in tube/tube_cont] -> count(hits_U*), "
                      "min(sep_U*)",
     _e14_avoid),
    ("14-e", "E14", "E14 NEGATIVE RESULT: the third avoid claim is REFUTED, "
                    "with a witness re-executed through the true dynamics",
     "e14_reachtube", "rows[kind=u3] -> verdict, witness_source, reexecuted, "
                      "confirmed, depth",
     _e14_u3),
    ("14-f", "E14", "E14 DISCLOSED LIMITATION: continuous-time coverage "
                    "(Proposition 3(b)) is certified only up to the step where "
                    "the inflate-and-check first fires -- and on cubic/hybrid "
                    "that is step 1, i.e. ZERO certified steps. DESIGN4 D62 "
                    "says report it, not widen the ladder",
     "e14_reachtube", "rows[kind=tube_cont] -> count(Hk_certified), max(t) "
                      "over the certified prefix, first k with "
                      "Hk_certified=False, by arm",
     _e14_cont),
    ("14-g", "E14", "E14 R-S1: the containment gate's own denominators -- how "
                    "many trajectories, how many containment tests, how many "
                    "escapes",
     "e14_reachtube", "meta.checks['R-S1_containment'] -> n_traj, n_tests, "
                      "esc, max_excursion; rows[kind in tube/tube_cont] -> "
                      "esc_net + esc_phys",
     _e14_containment),
    ("14-h", "E14", "E14: the MUST-PASS gates, tallied from the artifact",
     "e14_reachtube", "meta.checks[*].pass_ -> count(True) / count(gated)",
     _gate_tally),
    ("14-i", "E14", "E14 NEGATIVE RESULT / NUMERICAL ABORT: one arm stopped "
                    "mid-horizon when float64 gave out. A run that did not "
                    "finish is a measurement of how far "
                    "correlation-preserving propagation gets, not a rendering "
                    "accident -- before this line, `abort`, `stop_reason` and "
                    "`NaN` appeared ZERO times in SUMMARY.md and SUMMARY.json",
     "e14_reachtube", "rows[kind=abort] -> arm, abort_step, abort_reason, "
                      "n_stars_at_abort, n_pred_at_abort; rows[kind=arm, "
                      "numerical_abort=True] -> stop_reason, K_used, "
                      "k_star_T1/T2",
     _e14_abort),
    ("14-j", "E14", "E14: the continuous-time Taylor bloat (Proposition 3(b)) "
                    "and the certified curvature it is computed from",
     "e14_reachtube", "rows[kind in tube/tube_cont] -> max/min/mean(delta_k), "
                      "min/max(M_k), the arm(s) carrying them",
     _e14_bloat),
    ("14-k", "E14", "E14: the relaxed-cubic arms' width penalty at the final "
                    "step -- a different quantity from 14-a, which is the "
                    "exact arm and therefore pure merge cost, so the two are "
                    "never averaged",
     "e14_reachtube", "rows[kind=tube, mode!=exact, k=30] -> width_ratio per "
                      "arm and coordinate",
     _e14_relaxed_width),
]


# ------------------------------------------- S0 / E15 / E16 / E17 (release v2)
# The member x benchmark matrix of Section 6 (Table 2, Table B.2, Fig. 2(b)),
# the first convert-to-ReLU baseline (E16, appendix only; ablation table (Appendix B) row 6 is
# E18, below) and the split-cap sweep.  Every extractor reads rows by kind;
# nothing is re-typed.

_T2_ROB = {"pwl": ["ibp-elide", "crown-best", "star-approx", "star-exact",
                   "exact-milp"],
           "cubic": ["ibp-elide", "crown-best", "pwa-milp-K4", "star-approx",
                     "star-hybrid"]}
_T2_BOX = {"pwl": ["ibp", "crown", "star-approx", "star-exact", "exact-milp"],
           "cubic": ["ibp", "crown", "pwa-milp-K4", "star-approx",
                     "star-hybrid"]}
_T2_784 = ["ibp", "ibp-elide", "crown", "crown-elide", "crown-best",
           "star-approx"]


def _e15_aggs(p, group):
    return [r for r in rows(p) if r.get("kind") == "agg"
            and r.get("group") == group]


def _e15_pooled(p, group, arm):
    ps = [r for r in rows(p) if r.get("kind") == "pooled_f"
          and r.get("group") == group and r.get("arm") == arm]
    return sum(r["n"] for r in ps), sum(r["pooled_f"] for r in ps)


def _e15_group(group, box=False, members=None):
    """One Table 2 row: per arm, N, pooled F and the proved count of each
    member, summed over the group's instances (UCI: 3 datasets; pendulum:
    barrier + controller)."""
    def fn(p):
        ag = _e15_aggs(p, group)
        if not ag:
            raise Missing(f"rows[kind=agg, group={group}]")
        out = []
        for arm in ("pwl", "cubic"):
            a = [r for r in ag if r["arm"] == arm]
            if not a:
                continue
            n, f = _e15_pooled(p, group, arm)
            mem = members or (_T2_BOX if box else _T2_ROB)[arm]
            cells = []
            for mb in mem:
                g = [r for r in a if r["member"] == mb]
                if not g:
                    continue
                if box and any(r.get("n_enclosed") for r in g):
                    wr = [r["mean_width_ratio"] for r in g]
                    cells.append(f"{mb} wr {sum(wr) / len(wr):.3f}")
                else:
                    cells.append(f"{mb} {sum(r['n_proved'] for r in g)}")
            out.append(f"{arm}: N={n} pooled F={f}; " + ", ".join(cells))
        return " || ".join(out)
    return fn


def _e15_784(p):
    out = []
    for inst in ("mnist-d1-cubic", "mnist-d1-pwl", "fashion-fckan-cubic",
                 "mnist-depth2-cubic"):
        a = {r["member"]: r for r in rows(p) if r.get("kind") == "agg"
             and r.get("instance") == inst}
        if not a:
            continue
        pf = [r for r in rows(p) if r.get("kind") == "pooled_f"
              and r.get("instance") == inst][0]
        out.append(f"{inst}: N={pf['n']} F={pf['pooled_f']}; " + ", ".join(
            f"{m} {a[m]['n_proved']}" for m in _T2_784 if m in a))
    if not out:
        raise Missing("rows[kind=agg, group in mnist-d1/fashion/mnist-d2]")
    return " || ".join(out)


def _e15_gates(p):
    cs = [r for r in rows(p) if r.get("kind") == "check"]
    if not cs:
        raise Missing("rows[kind=check]")
    return "; ".join(f"{r['name'].split(' ')[0]} "
                     f"{'PASS' if r['passed'] else 'FAIL'}" for r in cs)


def _e15_g3(p):
    r = [x for x in rows(p) if x.get("kind") == "check"
         and str(x.get("name", "")).startswith("G3")]
    if not r:
        raise Missing("rows[kind=check, name=G3*]")
    r = r[0]
    return (f"{r['n']} degree-1 queries/boxes, {r['n_verdict_mismatch']} "
            f"verdict mismatches; max |MILP res.fun - star margin| "
            f"{r['max_abs_margin_diff']:.2e} (at {r.get('worst')}); max "
            f"|MILP dual bound - star margin| "
            f"{r['max_abs_dual_bound_diff']:.2e}")


def _e15_g7(p):
    r = [x for x in rows(p) if x.get("kind") == "check"
         and str(x.get("name", "")).startswith("G7")]
    if not r:
        raise Missing("rows[kind=check, name=G7*]")
    r = r[0]
    by = ", ".join(f"{k} {v}" for k, v in r["by_instance"].items() if v)
    return (f"{r['n_capped_solves']} capped solves in {r['n_rows_capped']} of "
            f"{r['n_rows']} PWA-MILP rows, {r['n_no_dual']} without a finite "
            f"dual bound ({by})")


def _e15_g6(p):
    r = [x for x in rows(p) if x.get("kind") == "check"
         and str(x.get("name", "")).startswith("G6")]
    if not r:
        raise Missing("rows[kind=check, name=G6*]")
    r = r[0]
    return (f"{r['n_cells']} (source, instance, member) cells, "
            f"{r['n_records']} owner records compared, {r['n_failing']} "
            f"cells failing; max |diff| {r['max_abs']:.2e}; verdict "
            f"differences {r['n_verdict']}")


def _e15_speed(p):
    """Median seconds per query, E15 (parallel load: appendix only)."""
    out = []
    for inst in ("e1-annulus-pwl", "cs5-moons-pwl", "magic-pwl",
                 "drybean-pwl", "wdbc-pwl"):
        a = {r["member"]: r for r in rows(p) if r.get("kind") == "agg"
             and r.get("instance") == inst}
        if "star-exact" in a and "exact-milp" in a:
            out.append(f"{inst} star-exact {a['star-exact']['median_secs']:.3g}"
                       f" s vs exact-milp {a['exact-milp']['median_secs']:.3g}"
                       f" s")
    if not out:
        raise Missing("rows[kind=agg, member in star-exact/exact-milp]")
    return "; ".join(out)


def _e15_fig_a(p):
    it = {r["item"]: r for r in rows(p) if r.get("kind") == "fig_a"}
    if not it:
        raise Missing("rows[kind=fig_a]")
    return (f"x0={it['meta']['x0']}, eps={it['meta']['eps']}, label "
            f"{it['meta']['label']}: IBP u in [{it['ibp']['u_lo']:.2f}, "
            f"{it['ibp']['u_hi']:.2f}]; CROWN-style u in "
            f"[{it['crown']['u_lo']:.2f}, {it['crown']['u_hi']:.2f}]; approx "
            f"{it['star-approx']['stars_out']} star; exact "
            f"{it['star-exact']['stars_out']} stars; exact MILP min margin "
            f"{it['exact-milp']['margin_min']:.4f}; sampled u in "
            f"[{it['samples']['u_min']:.2f}, {it['samples']['u_max']:.2f}]")


def _e16_sizes(p):
    ns = [r for r in rows(p) if r.get("kind") == "net"]
    if not ns:
        raise Missing("rows[kind=net]")
    return "; ".join(
        f"{r['instance']} G={r['grid_G'][0]}: KAN {r['kan_params']} params -> "
        f"{r['relus_shared']} ReLUs {r['relus_shared_per_kan_layer']} "
        f"(unshared {r['relus_unshared']}), {r['params_shared_nnz']} nonzero "
        f"params (x{r['params_shared_nnz'] / r['kan_params']:.1f})"
        for r in ns)


def _e16_gate(prefix):
    def fn(p):
        r = [x for x in rows(p) if x.get("kind") == "check"
             and str(x.get("name", "")).startswith(prefix)]
        if not r:
            raise Missing(f"rows[kind=check, name={prefix}*]")
        r = r[0]
        ex = {k: v for k, v in r.items() if k not in ("kind", "name",
                                                       "failures", "per_net")}
        return f"{'PASS' if r['passed'] else 'FAIL'} " + ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in ex.items() if k != "passed")
    return fn


def _e16_time(p):
    ag = [r for r in rows(p) if r.get("kind") == "agg"]
    if not ag:
        raise Missing("rows[kind=agg]")
    return "; ".join(
        f"{r['instance']}: star x{r['ratio_star_secs']:.2f} "
        f"({r['median_secs_relu_star']:.3g} vs {r['median_secs_kan_star']:.3g}"
        f" s), MILP x{r['ratio_milp_secs']:.2f} "
        f"({r['median_secs_relu_milp']:.3g} vs {r['median_secs_kan_milp']:.3g}"
        f" s)" for r in ag)


def _e16_bounds(p):
    ag = [r for r in rows(p) if r.get("kind") == "agg"
          and "n_proved_exact" in r]
    if not ag:
        raise Missing("rows[kind=agg, n_proved_exact]")
    return "; ".join(
        f"{r['instance']} (n={r['n']}, exact {r['n_proved_exact']}): KAN IBP "
        f"{r['n_proved_kan_ibp']}, KAN CROWN {r['n_proved_kan_crown']}, ReLU "
        f"IBP {r['n_proved_relu_ibp']} (median margin "
        f"{r['median_relu_ibp_margin']:.3g}), ReLU CROWN "
        f"{r['n_proved_relu_crown']}" for r in ag)


def _e17_caps(p):
    ag = [r for r in rows(p) if r.get("kind") == "agg"]
    if not ag:
        raise Missing("rows[kind=agg]")
    return "; ".join(
        f"{r['instance']} S={r['s_max']}: R/F/U {r['n_robust']}/"
        f"{r['n_falsified']}/{r['n_unknown']}, cap reached {r['n_capped']}/"
        f"{r['n']}, mean margin {r['mean_margin']:.3f}, median "
        f"{r['median_secs']:.3g} s" for r in ag)


def _s0_gates(p):
    g = meta(p).get("gates")
    if not g:
        raise Missing("meta.gates")
    return "; ".join(f"{k.split(' ')[0]} {'PASS' if v['passed'] else 'FAIL'}"
                     for k, v in g.items()) + (
        f" ({meta(p).get('n_instances')} instances; worst reference re-run "
        f"|diff| {g['S0-e reference re-run from released files']['worst_absdiff']:.1e}"
        f" over {g['S0-e reference re-run from released files']['n']} queries)")


CLAIMS += [
    ("S0-a", "S0", "Benchmark release v2: the release gates (sha256 of every "
                   "network vs its verifying experiment; props schema; "
                   "concrete query sets; reference member re-run from the "
                   "released files alone)",
     "s0_bench_v2", "meta.gates -> passed; rows[kind=reference_rerun]",
     _s0_gates),
    ("15-a", "E15", "Table 2, annulus: N, pooled F and proved count per "
                    "member, per arm",
     "e15_matrix", "rows[kind=agg, group=annulus] -> n_proved; "
                   "rows[kind=pooled_f] -> pooled_f", _e15_group("annulus")),
    ("15-b", "E15", "Table 2, two-moons", "e15_matrix",
     "rows[kind=agg, group=moons] -> n_proved; rows[kind=pooled_f]",
     _e15_group("moons")),
    ("15-c", "E15", "Table 2, Gaussian-4 (tab4; cubic = seed 0)",
     "e15_matrix", "rows[kind=agg, group=gauss4] -> n_proved; "
                   "rows[kind=pooled_f]", _e15_group("gauss4")),
    ("15-d", "E15", "Table 2, UCI (MAGIC + Dry Bean + WDBC, 80 points x "
                    "rungs 0.01, 0.02, summed)", "e15_matrix",
     "rows[kind=agg, group=uci] -> sum n_proved; rows[kind=pooled_f]",
     _e15_group("uci")),
    ("15-e", "E15", "Table 2, 784 inputs: IBP / IBP-elide / CROWN-style "
                    "(+elide, best) against the owners' approx star, and the "
                    "pooled F", "e15_matrix",
     "rows[kind=agg, instance in mnist-d1-*/fashion/mnist-depth2] -> "
     "n_proved; rows[kind=pooled_f]", _e15_784),
    ("15-f", "E15", "Table 2, pendulum (barrier P1+P2, controller P3)",
     "e15_matrix", "rows[kind=agg, group=pendulum] -> sum n_proved",
     _e15_group("pendulum", box=True)),
    ("15-g", "E15", "Table 2, Lotka-Volterra (R1 Euler image in T + R2 "
                    "positivity; bound-only members use the interval Euler "
                    "step)", "e15_matrix",
     "rows[kind=agg, group=lv] -> n_proved", _e15_group("lv", box=True)),
    ("15-h", "E15", "Table 2, Feynman I.16.6 (|f| <= 1 on 64 boxes)",
     "e15_matrix", "rows[kind=agg, group=feynman] -> n_proved",
     _e15_group("feynman", box=True)),
    ("15-i", "E15", "Table 2, pykan exp(sin(pi x)+y^2): mean certified / "
                    "sampled width ratio per member (enclosure)",
     "e15_matrix", "rows[kind=agg, group=pykan] -> mean_width_ratio",
     _e15_group("pykan", box=True)),
    ("15-j", "E15", "E15 gates G1-G9, verbatim pass/fail", "e15_matrix",
     "rows[kind=check] -> passed", _e15_gates),
    ("15-k", "E15", "E15 G3: exact MILP vs exact star on every degree-1 "
                    "query and box", "e15_matrix",
     "rows[kind=check, name=G3*] -> n, n_verdict_mismatch, "
     "max_abs_margin_diff, max_abs_dual_bound_diff", _e15_g3),
    ("15-l", "E15", "E15 G7: PWA-MILP K=4 solves capped by the node limit "
                    "(10-30 inputs) or the 60 s limit, and whether each "
                    "reports a finite dual bound", "e15_matrix",
     "rows[kind=check, name=G7*]", _e15_g7),
    ("15-m", "E15", "E15 G6: reproduction of the owners' rows (E1, E5, E6, "
                    "E9, E10, E12a-c, E13)", "e15_matrix",
     "rows[kind=check, name=G6*]; rows[kind=repro]", _e15_g6),
    ("15-n", "E15", "E15 (parallel load, appendix only): median seconds per "
                    "query of the exact star vs the exact MILP on degree-1 "
                    "classifiers", "e15_matrix",
     "rows[kind=agg, member in star-exact/exact-milp] -> median_secs",
     _e15_speed),
    ("15-o", "E15", "Fig. 2(b): what each member returns on the degree-1 "
                    "annulus query of fig:reach, in (y0-y1, y0+y1)",
     "e15_matrix", "rows[kind=fig_a]", _e15_fig_a),
    ("16-a", "E16", "Degree-1 KAN -> ReLU conversion: ReLU and parameter "
                    "counts, shared hinges and unshared", "e16_relu",
     "rows[kind=net] -> relus_shared, relus_unshared, params_shared_nnz, "
     "kan_params", _e16_sizes),
    ("16-b", "E16", "E16 equivalence of the conversion (10^4 points, on and "
                    "off the grid)", "e16_relu",
     "rows[kind=check, name=E16-a*]", _e16_gate("E16-a")),
    ("16-c", "E16", "E16 exact ReLU star and big-M ReLU MILP verdicts vs the "
                    "KAN exact verdicts", "e16_relu",
     "rows[kind=check, name=E16-b*]", _e16_gate("E16-b")),
    ("16-d", "E16", "E16 LP / MILP margins on the converted net vs the KAN "
                    "exact star", "e16_relu",
     "rows[kind=check, name=E16-c*]", _e16_gate("E16-c")),
    ("16-e", "E16", "E16 time of exact analysis on the converted net vs the "
                    "KAN-native one (median s/query, same process)",
     "e16_relu", "rows[kind=agg] -> ratio_star_secs, ratio_milp_secs",
     _e16_time),
    ("16-f", "E16", "E16 bound quality: IBP and CROWN on the converted net vs "
                    "the KAN-native members (robustness queries proved)",
     "e16_relu", "rows[kind=agg] -> n_proved_*", _e16_bounds),
    ("16-g", "E16", "E16 soundness of IBP/CROWN on the converted net",
     "e16_relu", "rows[kind=check, name=E16-d*]", _e16_gate("E16-d")),
    ("17-a", "E17", "E17 (appendix): hybrid under split caps S_max in {1, 16, "
                    "256, 4096}", "e17_splitcap",
     "rows[kind=agg] -> n_robust/n_falsified/n_unknown, n_capped, "
     "mean_margin, median_secs", _e17_caps),
    ("17-b", "E17", "E17 gates (soundness; S_max=4096 reproduces E1/E12c; "
                    "non-monotone margins listed)", "e17_splitcap",
     "rows[kind=check]", _e15_gates),
]


# ------------------------------------ E18 (KAN vs the equivalent ReLU network)
# ablation table (Appendix B) row 6 (experiments/tab_section6.py::ab_relu18), Section 6 and the
# ReLU-comparison appendix.  Counts are recomputed from the per-query rows,
# matched on EXACT field values (the substring-tolerant `select` would let
# member `ibp` match `relu-ibp`).  A row whose `secs` exceed the per-query
# limit plus slack (meta T_LIM + T_SLACK) is a timeout, never a proof or a
# falsification: gate E18-o's 8 alpha,beta-CROWN runs are counted that way.

_PROVED18 = ("ROBUST", "PROVED")
_DECIDED18 = _PROVED18 + ("FALSIFIED",)


def _e18_cap(p):
    m = meta(p)
    return float(m.get("T_LIM", 60.0)) + float(m.get("T_SLACK", 5.0))


def _e18_ok(p):
    cap = _e18_cap(p)
    return lambda r: r.get("secs") is None or r["secs"] <= cap


def _e18_q(p, kinds=("query", "box"), **flt):
    return [r for r in rows(p) if r.get("kind") in kinds
            and all(r.get(k) == v for k, v in flt.items())]


def _e18_inputs(p):
    """instance -> input dimension (converted input width minus the
    certified-error inputs of a degree-3 conversion)."""
    out = {r["instance"]: r["relu_widths"][0] - r.get("n_error_inputs", 0)
           for r in rows(p) if r.get("kind") == "net"}
    if not out:
        raise Missing("rows[kind=net] -> relu_widths, n_error_inputs")
    return out


def _e18_nets(p, arm, max_in=None, pykan=False):
    """Instances of ``arm`` (optionally with at most ``max_in`` inputs); the
    pykan enclosure boxes carry no proved count and are left out unless
    ``pykan``."""
    n_in = _e18_inputs(p)
    pk = {r["instance"] for r in _e18_q(p) if r.get("group") == "pykan"}
    return sorted(i for i, n in n_in.items() if i.endswith("-" + arm)
                  and (max_in is None or n <= max_in)
                  and (pykan or i not in pk))


def _e18_gates(p):
    cs = [r for r in rows(p) if r.get("kind") == "check"]
    if not cs:
        raise Missing("rows[kind=check]")
    cap = _e18_cap(p)
    over = sorted(r["secs"] for r in _e18_q(p, kinds=("ablation",),
                                            method="abcrown")
                  if r.get("secs") is not None and r["secs"] > cap)
    o = [r for r in cs if str(r.get("name", "")).startswith("E18-o")]
    return (f"{sum(bool(r['passed']) for r in cs)} of {len(cs)} pass: "
            + "; ".join(f"{r['name'].split(' ')[0]} "
                        f"{'PASS' if r['passed'] else 'FAIL'}" for r in cs)
            + (f". E18-o: n_over={o[0].get('n_over')}; recomputed "
               f"{len(over)} alpha,beta-CROWN ablation runs over "
               f"{cap:.0f} s ({over[0]:.1f}-{over[-1]:.1f} s), counted as "
               f"timeouts" if o and over else ""))


def _e18_complete(p):
    """Degree-1 queries decided by >= 2 of the complete methods, and whether
    their verdicts agree (the quantity gate E18-e counts)."""
    comp = {"star-exact", "exact-milp", "relu-star", "relu-milp", "abcrown"}
    ok = _e18_ok(p)
    byq = {}
    for r in _e18_q(p, arm="pwl"):
        if r.get("member") in comp and r["verdict"] in _DECIDED18 and ok(r):
            byq.setdefault((r["instance"], r["qid"]), {})[r["member"]] = \
                "P" if r["verdict"] in _PROVED18 else "F"
    cmp_ = {k: v for k, v in byq.items() if len(v) >= 2}
    need(cmp_, "pwl query/box rows decided by >= 2 complete methods")
    dis = sum(len(set(v.values())) > 1 for v in cmp_.values())
    n_p = sum(set(v.values()) == {"P"} for v in cmp_.values())
    n_f = sum(set(v.values()) == {"F"} for v in cmp_.values())
    small = set(_e18_nets(p, "pwl", max_in=30))
    s_all = [v for k, v in byq.items() if k[0] in small and len(v) == 5]
    s_p = sum(set(v.values()) == {"P"} for v in s_all)
    g = [r for r in rows(p) if r.get("kind") == "check"
         and str(r.get("name", "")).startswith("E18-e")]
    return (f"{len(cmp_)} degree-1 queries decided by >= 2 complete methods "
            f"on {len({k[0] for k in cmp_})} networks ({n_p} proved, {n_f} "
            f"falsified), {dis} disagreements; on the {len(small)} networks "
            f"with <= 30 inputs all 5 decide {len(s_all)} queries ({s_p} "
            f"proved, {len(s_all) - s_p} falsified)"
            + (f"; gate E18-e n_queries_compared="
               f"{g[0].get('n_queries_compared')} "
               f"{'PASS' if g[0]['passed'] else 'FAIL'}" if g else ""))


def _e18_ibp(arm):
    """Plain IBP proved, native vs converted, on the networks with <= 30
    inputs (pykan boxes excluded); converted degree 3: best over s."""
    def fn(p):
        ok = _e18_ok(p)
        nets = _e18_nets(p, arm, max_in=30)

        def cnt(side, member, verdicts=_PROVED18):
            rs = [r for i in nets
                  for r in _e18_q(p, instance=i, side=side, member=member)]
            need(rs, f"rows[side={side}, member={member}] on {nets}")
            return sum(r["verdict"] in verdicts and ok(r) for r in rs), len(rs)

        k, n = cnt("kan", "ibp")
        if arm == "pwl":
            c, _ = cnt("relu", "relu-ibp")
            f, _ = cnt("relu", "relu-ibp", ("FALSIFIED",))
            conv = f"converted {c} (its {f} decided verdicts are falsified)"
        else:
            per = {s: cnt("relu", f"relu-ibp@s{s}")[0]
                   for s in meta(p).get("S_BOUND", [1, 2, 4, 8])}
            conv = (f"converted best over s {max(per.values())} ("
                    + ", ".join(f"s={s}: {v}" for s, v in per.items()) + ")")
        return (f"native {k} of {n} vs {conv}; {len(nets)} networks with <= "
                f"30 inputs, pykan boxes excluded")
    return fn


def _e18_union(p):
    """Union of proved qids per side over the degree-3 networks with proof
    properties; converted side: every method at every s, plus the
    finer-conversion ablation rows."""
    ok = _e18_ok(p)
    nets = set(_e18_nets(p, "cubic"))
    K, R, Q = {}, {}, {}
    n_over = 0
    for r in rows(p):
        kd, inst = r.get("kind"), r.get("instance")
        if inst not in nets or kd not in ("query", "box", "ablation"):
            continue
        if kd == "ablation" and r.get("side") != "relu":
            continue
        if kd != "ablation" and r.get("side") == "kan":
            Q.setdefault(inst, set()).add(r["qid"])
        if not ok(r):
            n_over += 1
        elif r.get("verdict") in _PROVED18:
            (K if r.get("side") == "kan" else R).setdefault(
                inst, set()).add(r["qid"])
    need(Q, "degree-3 query/box rows")
    e = set()
    uk = sum(len(K.get(i, e)) for i in nets)
    ur = sum(len(R.get(i, e)) for i in nets)
    ok_ = sum(len(K.get(i, e) - R.get(i, e)) for i in nets)
    or_ = sum(len(R.get(i, e) - K.get(i, e)) for i in nets)
    ahead = sum(len(K.get(i, e)) > len(R.get(i, e)) for i in nets)
    return (f"native {uk} vs converted {ur} of {sum(map(len, Q.values()))} "
            f"on {len(nets)} degree-3 networks; {ok_} only native, {or_} only "
            f"converted; native ahead on {ahead} of {len(nets)} networks; "
            f"{n_over} rows over the {_e18_cap(p):.0f} s cap counted as "
            f"timeouts")


def _e18_faster(p):
    n_in = _e18_inputs(p)
    out = []
    for pair in ("exact star", "exact MILP"):
        hs = [r for r in rows(p) if r.get("kind") == "h2h"
              and r.get("pair") == pair and r.get("arm") == "pwl"
              and n_in.get(r["instance"], 10 ** 9) <= 30]
        need(hs, f"rows[kind=h2h, pair={pair}, arm=pwl]")
        slow = sorted(r["instance"] for r in hs
                      if r["median_time_ratio_relu_over_kan"] >= 1)
        out.append(f"converted {pair} faster on {len(hs) - len(slow)} of "
                   f"{len(hs)} (not on {', '.join(slow)})")
    return ("; ".join(out) + " -- median per-query time ratio converted/"
            "native < 1, degree-1 networks with <= 30 inputs incl. pykan")


def _e18_mnist_times(p):
    ok = _e18_ok(p)
    out = []
    for side, mb, lab in (("kan", "ibp-elide", "native IBP+elide"),
                          ("relu", "relu-milp", "converted MILP"),
                          ("relu", "abcrown", "converted alpha,beta-CROWN")):
        rs = need(_e18_q(p, instance="mnist-d1-pwl", side=side, member=mb),
                  f"rows[instance=mnist-d1-pwl, side={side}, member={mb}]")
        med = statistics.median(r["secs"] for r in rs)
        n_p = sum(r["verdict"] in _PROVED18 and ok(r) for r in rs)
        n_f = sum(r["verdict"] == "FALSIFIED" and ok(r) for r in rs)
        out.append(f"{lab} {med:.3f} s ({n_p} proved, {n_f} falsified of "
                   f"{len(rs)})")
    return "; ".join(out) + " -- median s per query, one-layer MNIST (pwl)"


def _e18_ratio_ranges(p):
    out = []
    for pair in ("exact star", "exact MILP"):
        hs = [r for r in rows(p) if r.get("kind") == "h2h"
              and r.get("pair") == pair]
        need(hs, f"rows[kind=h2h, pair={pair}]")
        lo = min(hs, key=lambda r: r["median_time_ratio_relu_over_kan"])
        hi = max(hs, key=lambda r: r["median_time_ratio_relu_over_kan"])
        out.append(f"{pair} x{lo['median_time_ratio_relu_over_kan']:.3g} "
                   f"({lo['instance']}) to "
                   f"x{hi['median_time_ratio_relu_over_kan']:.3g} "
                   f"({hi['instance']}) over {len(hs)} networks")
    return "; ".join(out)


def _e18_stars(p):
    by = {}
    for r in _e18_q(p, arm="pwl"):
        if r.get("member") in ("star-exact", "relu-star") and \
                r.get("stars_out") is not None:
            by.setdefault((r["instance"], r["qid"]), {})[r["member"]] = \
                r["stars_out"]
    both = {k: v for k, v in by.items() if len(v) == 2}
    need(both, "pwl rows with stars_out on both exact stars")
    same = sum(v["star-exact"] == v["relu-star"] for v in both.values())
    return (f"{same} of {len(both)} queries/boxes completed by both exact "
            f"stars have identical star counts ({len({k[0] for k in both})} "
            f"networks)")


def _e18_crown784(p):
    ok = _e18_ok(p)
    K = {r["qid"]: r for r in _e18_q(p, instance="mnist-d1-pwl", side="kan",
                                      member="crown")}
    R = {r["qid"]: r for r in _e18_q(p, instance="mnist-d1-pwl", side="relu",
                                      member="relu-crown")}
    q = sorted(K.keys() & R.keys())
    need(q, "mnist-d1-pwl rows member=crown / relu-crown")

    def dec(r):
        return r["verdict"] in _DECIDED18 and ok(r)

    same = [x for x in q if dec(K[x]) and dec(R[x])
            and K[x]["verdict"] == R[x]["verdict"]]
    n_p = sum(K[x]["verdict"] in _PROVED18 for x in same)
    mk = statistics.median(K[x]["secs"] for x in q)
    mr = statistics.median(R[x]["secs"] for x in q)
    return (f"{len(same)} of {len(q)} queries decided with the same verdict "
            f"on both sides ({n_p} proved, {len(same) - n_p} falsified); "
            f"median {mk:.3f} s native vs {mr:.3f} s converted")


CLAIMS += [
    ("18-a", "E18", "E18 gates, verbatim pass/fail (E18-o: alpha,beta-CROWN "
                    "over its per-query limit in the finer-conversion "
                    "ablation, counted as timeouts)", "e18_relu_compare",
     "rows[kind=check] -> passed; rows[kind=ablation, method=abcrown] -> "
     "secs > meta.T_LIM + meta.T_SLACK", _e18_gates),
    ("18-b", "E18", "Complete methods (native exact star and MILP, converted "
                    "exact star and MILP, alpha,beta-CROWN) agree on every "
                    "decided degree-1 query", "e18_relu_compare",
     "rows[kind in {query, box}, arm=pwl, member in {star-exact, exact-milp, "
     "relu-star, relu-milp, abcrown}] -> verdict (secs <= cap); "
     "rows[kind=check, name=E18-e*]", _e18_complete),
    ("18-c", "E18", "ablation table (Appendix B) row 6: plain IBP proved, native vs converted, "
                    "degree 1 (<= 30 inputs)", "e18_relu_compare",
     "rows[kind in {query, box}, arm=pwl, member in {ibp (kan), relu-ibp "
     "(relu)}] -> count(verdict proved, secs <= cap)", _e18_ibp("pwl")),
    ("18-d", "E18", "ablation table (Appendix B) row 6: plain IBP proved, native vs converted, "
                    "degree 3 (<= 30 inputs; converted: best s)",
     "e18_relu_compare",
     "rows[kind in {query, box}, arm=cubic, member in {ibp (kan), "
     "relu-ibp@s{1,2,4,8} (relu)}] -> count(verdict proved, secs <= cap)",
     _e18_ibp("cubic")),
    ("18-e", "E18", "ablation table (Appendix B) row 6: degree-3 union of proved queries, native "
                    "members vs every converted method at every s (finer-"
                    "conversion ablation included)", "e18_relu_compare",
     "rows[kind in {query, box}] + rows[kind=ablation, side=relu], cubic "
     "networks except pykan -> union of qid with verdict proved and secs <= "
     "cap, per side", _e18_union),
    ("18-f", "E18", "Converted exact star / MILP faster than the native one "
                    "(networks with <= 30 inputs)", "e18_relu_compare",
     "rows[kind=h2h, arm=pwl, pair in {exact star, exact MILP}] -> "
     "median_time_ratio_relu_over_kan < 1; rows[kind=net] -> input width",
     _e18_faster),
    ("18-g", "E18", "One-layer MNIST (784 inputs): native IBP+elide vs the "
                    "converted MILP and alpha,beta-CROWN", "e18_relu_compare",
     "rows[kind=query, instance=mnist-d1-pwl, member in {ibp-elide, "
     "relu-milp, abcrown}] -> median secs, verdict", _e18_mnist_times),
    ("18-h", "E18", "ablation table (Appendix B) row 6: time ratio converted/native of the exact "
                    "star and the exact MILP (min-max over networks)",
     "e18_relu_compare",
     "rows[kind=h2h, pair in {exact star, exact MILP}] -> "
     "min/max median_time_ratio_relu_over_kan", _e18_ratio_ranges),
    ("18-i", "E18", "Native and converted exact stars produce the same "
                    "number of stars", "e18_relu_compare",
     "rows[kind in {query, box}, arm=pwl, member in {star-exact, relu-star}] "
     "-> stars_out, paired on (instance, qid)", _e18_stars),
    ("18-j", "E18", "Plain CROWN on the one-layer MNIST KAN, native vs "
                    "converted", "e18_relu_compare",
     "rows[kind=query, instance=mnist-d1-pwl, member in {crown (kan), "
     "relu-crown (relu)}] -> verdict, median secs", _e18_crown784),
]


# ------------------- E19 (native alpha-CROWN and BaB with beta multipliers)
# The two new members on the Table 2 query set (experiments/e19_native_crown.py
# + alpha_crown_member.py + beta_crown_member.py; audit e19_audit.py).  Every
# proved / falsified / unknown count is recounted from the per-query rows,
# matched on EXACT field values (member `alpha-crown` vs `bab-beta-crown`), and
# compared with the producing script's own `kind=table` row: a disagreement
# raises, so it can only surface as an unresolved claim, never as a number.
# Ceilings are recomputed from E15's pooled_f rows, and the degree-1 agreement
# and the heavy-attack set are recounted from the E19 rows against E15's rows
# and compared with the audit's own totals the same way.

_PROVED19 = ("ROBUST", "PROVED")
_DECIDED19 = _PROVED19 + ("FALSIFIED",)
_MB19 = (("alpha-crown", "alpha-CROWN"), ("bab-beta-crown", "BaB"))
# Groups of the 784-input networks (the `BIG` split of e19_native_crown.py);
# the heavy-attack audit leaves them out.
_BIG19 = ("mnist-d1", "fashion", "mnist-d2")


def _e19_q(p, **flt):
    return [r for r in rows(p) if r.get("kind") in ("query", "box")
            and all(r.get(k) == v for k, v in flt.items())]


def _e19_tables(p, group=None):
    t = [r for r in rows(p) if r.get("kind") == "table"
         and (group is None or r.get("group") == group)]
    return need(t, f"rows[kind=table{', group=' + group if group else ''}]")


def _e19_count(p, t, member):
    """One cell of a `kind=table` row, recounted from the per-query rows of
    its instances; raises if the table row says otherwise."""
    per = {i: _e19_q(p, instance=i, member=member) for i in t["instances"]}
    rs = [r for v in per.values() for r in v]
    need(rs, f"rows[kind in {{query, box}}, member={member}] on "
             f"{t['instances']}")
    c = dict(n=len(rs), P=sum(r["verdict"] in _PROVED19 for r in rs),
             F=sum(r["verdict"] == "FALSIFIED" for r in rs),
             U=sum(r["verdict"] == "UNKNOWN" for r in rs),
             TO=sum(bool(r.get("timed_out")) for r in rs))
    enc = t.get("ceiling") is None
    want = [("n", t.get(member + "_n_done"))]
    if enc:
        wr = [[r["width_ratio"] for r in v if r.get("width_ratio") is not None]
              for v in per.values()]
        need(all(wr), f"width_ratio on every instance of {t['instances']}")
        c["wr"] = statistics.fmean(statistics.fmean(w) for w in wr)
        if abs(c["wr"] - t[member]) > 1e-12:
            raise Missing(f"table row {t['group']}/{t['arm']} {member} "
                          f"{t[member]} != rows recount {c['wr']}")
    else:
        want += [("P", t.get(member)), ("F", t.get(member + "_F")),
                 ("U", t.get(member + "_U"))]
    if member == "bab-beta-crown":
        want.append(("TO", t.get(member + "_timed_out")))
    bad = [f"{k} table {v} != rows {c[k]}" for k, v in want if v != c[k]]
    if bad:
        raise Missing(f"table row {t['group']}/{t['arm']} {member}: "
                      + ", ".join(bad))
    return c


def _e19_row(group):
    """One Table 2 row group, both regimes: N, the ceiling and each new
    member's proved count (falsified, unknown, BaB timeouts); for the pykan
    enclosure the mean certified / sampled width ratio instead."""
    def fn(p):
        out = []
        for t in _e19_tables(p, group):
            enc = t.get("ceiling") is None
            cells = []
            for mb, lab in _MB19:
                c = _e19_count(p, t, mb)
                if enc:
                    cells.append(f"{lab} width ratio {c['wr']:.4f}"
                                 + (f" ({c['TO']} of {c['n']} boxes stopped "
                                    f"at the time limit)" if c["TO"] else ""))
                else:
                    cells.append(f"{lab} {c['P']} (F {c['F']}, U {c['U']}"
                                 + (f", {c['TO']} timeouts"
                                    if mb == "bab-beta-crown" else "") + ")")
            out.append(f"{t['arm']}: N={t['N']}"
                       + ("" if enc else f", ceiling {t['ceiling']}")
                       + "; " + ", ".join(cells))
        return " || ".join(out)
    return fn


def _e19_ceilings(p):
    """Ceiling N - pooled F per row, recomputed from E15's pooled_f rows, and
    the rows on which each member reaches it."""
    pf = {r["instance"]: r for r in rows(_sibling("e15_matrix"))
          if r.get("kind") == "pooled_f"}
    need(pf, "e15_matrix rows[kind=pooled_f]")
    e15cols = ("star-exact", "star-hybrid", "star-approx", "exact-milp",
               "crown-best")
    cells, short = [], {mb: [] for mb, _ in _MB19}
    short["e15"] = []
    n_rows = 0
    for t in _e19_tables(p):
        if t.get("ceiling") is None:
            continue
        miss = [i for i in t["instances"] if i not in pf]
        if miss:
            raise Missing(f"e15_matrix rows[kind=pooled_f, instance in {miss}]")
        n = sum(pf[i]["n"] for i in t["instances"])
        f = sum(pf[i]["pooled_f"] for i in t["instances"])
        if (n, n - f) != (t["N"], t["ceiling"]):
            raise Missing(f"table row {t['group']}/{t['arm']}: N {t['N']}, "
                          f"ceiling {t['ceiling']} != E15 pooled_f {n}, {n - f}")
        n_rows += 1
        name = f"{t['group_name']} {t['arm']}"
        cells.append(f"{name} {n - f} of {n}")
        for mb, _ in _MB19:
            k = _e19_count(p, t, mb)["P"]
            if k != n - f:
                short[mb].append(f"{name} {k - (n - f):+d}")
        best = max(t[c] for c in e15cols if t.get(c) is not None)
        if best != n - f:
            short["e15"].append(f"{name} {best - (n - f):+d}")

    def reach(key):
        s = short[key]
        return (f"{n_rows - len(s)} of {n_rows}"
                + (f" (short: {', '.join(s)})" if s else ""))
    return (f"ceiling N - pooled F (from E15's pooled_f rows; equal to the E19 "
            f"table rows): " + "; ".join(cells) + f". Reached by BaB on "
            f"{reach('bab-beta-crown')}; by alpha-CROWN on "
            f"{reach('alpha-crown')}; by the best E15 column of the E19 table "
            f"row (star exact/hybrid, star approx, exact MILP, CROWN-best) on "
            f"{reach('e15')}")


def _e19_gates(p):
    """Gates (a)-(d) verbatim, the proved / falsified totals they are checked
    over recounted from the per-query rows, and the tally of all gates."""
    g = [r for r in rows(p) if r.get("kind") == "gate"]
    need(g, "rows[kind=gate]")

    def gate(pre):
        for r in g:
            if str(r.get("name", "")).startswith(pre + "_"):
                return r
        raise Missing(f"rows[kind=gate, name={pre}_*]")

    def pf(r):
        return "PASS" if r["passed"] else "FAIL"
    qb = _e19_q(p)
    n_p = sum(r["verdict"] in _PROVED19 for r in qb)
    n_f = sum(r["verdict"] == "FALSIFIED" for r in qb)
    n_a = sum(r["kind"] == "box" or r.get("bound") is not None for r in qb)
    n_cex = sum(r["verdict"] == "FALSIFIED" and r.get("cex_confirmed") is True
                for r in qb)
    a, b, c, c2, d = (gate(x) for x in ("a", "b", "c", "c2", "d"))
    for got, key, r in ((n_a, "n_checked", a), (n_p, "n_proved_checked", b),
                        (n_f, "n_falsified", d)):
        if got != r.get(key):
            raise Missing(f"gate {r['name']} {key}={r.get(key)} != rows "
                          f"recount {got}")
    return (f"{sum(bool(r['passed']) for r in g)} of {len(g)} gates pass. "
            f"(a) {a['name']} {pf(a)}: {a['n_checked']} bounds and boxes "
            f"checked, {a['n_fail']} above the attack margin or outside the "
            f"samples; (b) {b['name']} {pf(b)}: {b['n_proved_checked']} "
            f"proofs ({b['n_pwl_checked']} degree 1), {b['n_fail']} against a "
            f"re-executed E15 counterexample; (c) {c['name']} {pf(c)}: "
            f"{c['n_checked']} alpha-CROWN rows, {c['n_fail']} below E15's "
            f"CROWN ({c['n_queries_optimised_below_chord_before_keep_best']} "
            f"queries where the optimised slopes ended below the chord "
            f"initialisation and the chord bound was kept); (c2) {c2['name']} "
            f"{pf(c2)}: {c2['n_fail']} alpha-CROWN proofs not proved by BaB; "
            f"(d) {d['name']} {pf(d)}: {d['n_falsified']} falsified verdicts, "
            f"{n_cex} with cex_confirmed, {d['n_reexecuted_at_render']} "
            f"counterexamples re-executed on the network at render, "
            f"{d['n_fail']} fail. Recounted from the per-query rows: {n_p} "
            f"proved, {n_f} falsified, {n_a} bounds/boxes. Gates (e)-(g): "
            f"claims 19-n and 19-o")


def _e19_agree(p):
    """Degree-1 agreement of BaB with E15's star exact and exact MILP,
    recounted from the E19 and E15 rows and compared with the audit."""
    a = p.get("exact_agreement") if isinstance(p, dict) else None
    if not isinstance(a, dict):
        raise Missing("exact_agreement")
    E = {(r["instance"], r["qid"], r["member"]): r
         for r in rows(_sibling("e15_matrix"))
         if r.get("kind") in ("query", "box")
         and r.get("member") in ("star-exact", "exact-milp")}
    need(E, "e15_matrix rows[member in {star-exact, exact-milp}]")
    bab = need(_e19_q(_sibling("e19_native_crown"), member="bab-beta-crown",
                      arm="pwl"), "e19_native_crown rows[member=bab-beta-crown, "
                                  "arm=pwl]")
    agree = dis = und = 0
    per, qs, nets, n_pq = {}, set(), set(), 0
    for r in bab:
        for m in ("star-exact", "exact-milp"):
            e = E.get((r["instance"], r["qid"], m))
            if e is None or e["verdict"] not in _DECIDED19:
                continue
            if r["verdict"] not in _DECIDED19:
                und += 1
                continue
            per[m] = per.get(m, 0) + 1
            if (r["instance"], r["qid"]) not in qs:
                qs.add((r["instance"], r["qid"]))
                n_pq += r["verdict"] in _PROVED19
            nets.add(r["instance"])
            if (r["verdict"] in _PROVED19) == (e["verdict"] in _PROVED19):
                agree += 1
            else:
                dis += 1
    got = dict(n_agree=agree, n_disagree=dis, n_bab_undecided=und)
    bad = [f"{k} audit {a.get(k)} != recount {v}" for k, v in got.items()
           if a.get(k) != v]
    if bad:
        raise Missing("; ".join(bad))
    return (f"{agree} comparisons agree, {dis} disagree, {und} undecided by "
            f"BaB: {per.get('star-exact', 0)} vs star exact + "
            f"{per.get('exact-milp', 0)} vs exact MILP, on {len(qs)} degree-1 "
            f"queries and boxes ({n_pq} proved, {len(qs) - n_pq} falsified) "
            f"on {len(nets)} networks; recounted from the E19 BaB rows and "
            f"E15's rows, equal to the audit (gate e "
            f"{'PASS' if a.get('passed') else 'FAIL'})")


def _e19_heavy(p):
    """The heavy-attack audit: the set of new proofs recounted from the rows
    and E15's CROWN rows, compared with the audit; its outcome verbatim."""
    h = p.get("heavy_attack_new_proofs") if isinstance(p, dict) else None
    s = p.get("smallest_certified_margin") if isinstance(p, dict) else None
    if not isinstance(h, dict) or not isinstance(s, dict):
        raise Missing("heavy_attack_new_proofs, smallest_certified_margin")
    E = {(r["instance"], r["qid"], r["member"]): r
         for r in rows(_sibling("e15_matrix"))
         if r.get("kind") in ("query", "box")
         and r.get("member") in ("crown-best", "crown")}
    need(E, "e15_matrix rows[member in {crown-best, crown}]")
    new = {"query": set(), "box": set()}
    big, by = set(), {mb: set() for mb, _ in _MB19}
    for r in _e19_q(_sibling("e19_native_crown")):
        if r["member"] not in by or r["verdict"] not in _PROVED19:
            continue
        ref = "crown-best" if r["kind"] == "query" else "crown"
        e = E.get((r["instance"], r["qid"], ref))
        if e is not None and e["verdict"] in _PROVED19:
            continue
        k = (r["instance"], r["qid"])
        if r["group"] in _BIG19:
            big.add(k)
            continue
        new[r["kind"]].add(k)
        by[r["member"]].add(k)
    if (len(new["query"]), len(new["box"])) != (h.get("n_robust"),
                                                h.get("n_box")):
        raise Missing(f"audit n_robust={h.get('n_robust')}, n_box="
                      f"{h.get('n_box')} != recount {len(new['query'])}, "
                      f"{len(new['box'])}")
    only_bab = len(by["bab-beta-crown"] - by["alpha-crown"])
    sm = ", ".join(f"{k} {v['min_positive_bound']:.3g} ({v['n_below_1e_9']} "
                   f"below 1e-9)" for k, v in s.items())
    return (f"{h['n_robust']} robustness queries + {h['n_box']} boxes proved "
            f"by alpha-CROWN or BaB but not by E15's CROWN-best / CROWN "
            f"({len(by['alpha-crown'])} by alpha-CROWN, {only_bab} by BaB "
            f"only; recounted from the rows, equal to the audit) re-attacked: "
            f"{h['n_violation']} violations, smallest heavy-attack margin "
            f"{h['min_heavy_margin']:.3g} (gate f "
            f"{'PASS' if h.get('passed') else 'FAIL'}); {len(big)} further "
            f"new proof{'' if len(big) == 1 else 's'} on the 784-input "
            f"networks {'is' if len(big) == 1 else 'are'} outside the audit. "
            f"Smallest positive certified margin: {sm}")


def _e19_medians(p):
    """Median seconds per query per Table 2 row, pooled over the row's queries
    (what tab_e19.py prints), with the `kind=table` row's own value -- the
    median of the per-instance medians -- where a row spans several
    instances and the two differ."""
    runs = meta(p).get("runs") or {}
    wk = {st: sorted({r.get("workers") for r in rs if isinstance(r, dict)})
          for st, rs in runs.items() if isinstance(rs, list)}
    out = []
    for t in _e19_tables(p):
        bits = []
        for mb, lab in _MB19:
            v = t.get(mb + "_median_secs")
            if not _isnum(v):
                raise Missing(f"table row {t['group']}/{t['arm']} "
                              f"{mb}_median_secs")
            xs = [r["secs"] for i in t["instances"]
                  for r in _e19_q(p, instance=i, member=mb)
                  if r.get("secs") is not None]
            med = statistics.median(need(xs, f"secs on {t['instances']}"))
            s = f"{lab} {med:.3g}"
            if len(t["instances"]) > 1 and abs(med - v) > 1e-12:
                s += f" (table row {v:.3g})"
            elif len(t["instances"]) == 1 and abs(med - v) > 1e-12:
                raise Missing(f"table row {t['group']}/{t['arm']} "
                              f"{mb}_median_secs {v} != rows median {med}")
            bits.append(s)
        out.append(f"{t['group_name']} {t['arm']}: " + ", ".join(bits))
    return ("median s per query, pooled over the row's queries (in "
            "parentheses: the kind=table row's median of the per-instance "
            "medians, where it differs): " + "; ".join(out)
            + (" -- parallel load, workers per stage: "
               + ", ".join(f"{k} {v}" for k, v in wk.items()) if wk else ""))


def _e19_limits(p):
    """Rows over BaB's per-query time limit, per member and instance: the
    timeouts, the rows decided at the root after the limit had passed, and
    what the counts would be with every such row counted as a timeout."""
    lim = {r.get("time_limit") for r in _e19_q(p, member="bab-beta-crown")}
    lim.discard(None)
    if len(lim) != 1:
        raise Missing(f"one time_limit on the BaB rows (found {sorted(lim)})")
    L = lim.pop()
    out = [f"BaB limit {L:g} s per query (the rows' time_limit), checked "
           f"between subdomains; alpha-CROWN has no limit of its own and is "
           f"listed against the same {L:g} s"]
    for mb, lab in _MB19:
        by = {}
        for r in _e19_q(p, member=mb):
            by.setdefault(r["instance"], []).append(r)
        bits = []
        for inst, rs in sorted(by.items()):
            ov = [r for r in rs if r.get("secs") is not None and r["secs"] > L]
            if not ov:
                continue
            to = sum(bool(r.get("timed_out")) for r in ov)
            root = sum(r.get("n_domains") == 1 and not r.get("timed_out")
                       for r in ov)
            vd = {}
            for r in ov:
                vd[r["verdict"]] = vd.get(r["verdict"], 0) + 1
            ok = sum(r["verdict"] in _PROVED19 and r["secs"] <= L for r in rs)
            has_p = any(r["verdict"] in _PROVED19 for r in rs)
            bits.append(
                f"{inst} {len(ov)} of {len(rs)} rows over {L:g} s "
                f"({min(r['secs'] for r in ov):.1f}-"
                f"{max(r['secs'] for r in ov):.1f} s; "
                + ", ".join(f"{v} {k}" for k, v in sorted(vd.items()))
                + (f"; {to} timed out" if to else "")
                + (f"; {root} decided at the root after the limit"
                   if root else "")
                + (f"; proved within {L:g} s: {ok} of {len(rs)}" if has_p
                   else "") + ")")
        out.append(f"{lab}: " + ("; ".join(bits) if bits
                                 else f"no row over {L:g} s"))
    return ". ".join(out)


CLAIMS += [
    ("19-a", "E19", "Table 2 row annulus: alpha-CROWN and BaB proved counts, "
                    "both regimes", "e19_native_crown",
     "rows[kind in {query, box}, instance in table.instances, member in "
     "{alpha-crown, bab-beta-crown}] -> count(verdict); == rows[kind=table, "
     "group=annulus]", _e19_row("annulus")),
    ("19-b", "E19", "Table 2 row two-moons", "e19_native_crown",
     "per-query rows recounted; == rows[kind=table, group=moons]",
     _e19_row("moons")),
    ("19-c", "E19", "Table 2 row Gaussian-4", "e19_native_crown",
     "per-query rows recounted; == rows[kind=table, group=gauss4]",
     _e19_row("gauss4")),
    ("19-d", "E19", "Table 2 row UCI (MAGIC + Dry Bean + WDBC, summed)",
     "e19_native_crown",
     "per-query rows recounted; == rows[kind=table, group=uci]",
     _e19_row("uci")),
    ("19-e", "E19", "Table 2 row MNIST [784,10], both regimes",
     "e19_native_crown",
     "per-query rows recounted; == rows[kind=table, group=mnist-d1]",
     _e19_row("mnist-d1")),
    ("19-f", "E19", "Table 2 row Fashion-MNIST [784,10]", "e19_native_crown",
     "per-query rows recounted; == rows[kind=table, group=fashion]",
     _e19_row("fashion")),
    ("19-g", "E19", "Table 2 row MNIST [784,16,10] (depth 2)",
     "e19_native_crown",
     "per-query rows recounted; == rows[kind=table, group=mnist-d2]",
     _e19_row("mnist-d2")),
    ("19-h", "E19", "Table 2 row CS1 pendulum (barrier + controller boxes)",
     "e19_native_crown",
     "per-box rows recounted; == rows[kind=table, group=pendulum]",
     _e19_row("pendulum")),
    ("19-i", "E19", "Table 2 row CS3 KAN-ODE (Lotka-Volterra boxes)",
     "e19_native_crown",
     "per-box rows recounted; == rows[kind=table, group=lv]", _e19_row("lv")),
    ("19-j", "E19", "Table 2 row CS4 Feynman I.16.6 boxes",
     "e19_native_crown",
     "per-box rows recounted; == rows[kind=table, group=feynman]",
     _e19_row("feynman")),
    ("19-k", "E19", "Table 2 row CS2 pykan enclosure: mean certified / "
                    "sampled width ratio", "e19_native_crown",
     "rows[kind=box, instance=cs2-toy-*] -> mean width_ratio, timed_out; == "
     "rows[kind=table, group=pykan]", _e19_row("pykan")),
    ("19-l", "E19", "Ceilings (N - pooled F) and the rows on which each "
                    "member reaches them", "e19_native_crown",
     "rows[kind=table] -> N, ceiling, member counts; e15_matrix "
     "rows[kind=pooled_f] -> n, pooled_f", _e19_ceilings),
    ("19-m", "E19", "E19 gates (a)-(d), verbatim, with the totals they are "
                    "checked over", "e19_native_crown",
     "rows[kind=gate] -> passed, n_*; rows[kind in {query, box}] -> "
     "count(verdict), bound, cex_confirmed", _e19_gates),
    ("19-n", "E19", "Degree-1 agreement of BaB with E15's star exact and "
                    "exact MILP (gate e)", "e19_native_crown_audit",
     "exact_agreement -> n_agree, n_disagree, n_bab_undecided; recounted "
     "from e19_native_crown rows[member=bab-beta-crown, arm=pwl] x "
     "e15_matrix rows[member in {star-exact, exact-milp}]", _e19_agree),
    ("19-o", "E19", "Heavy-attack audit of every new proof (uniform samples, "
                    "corners, PGD; gate f) and the smallest certified margin "
                    "(gate g)", "e19_native_crown_audit",
     "heavy_attack_new_proofs, smallest_certified_margin; new-proof set "
     "recounted from e19_native_crown rows x e15_matrix rows[member in "
     "{crown-best, crown}]", _e19_heavy),
    ("19-p", "E19", "Median seconds per query, alpha-CROWN and BaB, per "
                    "Table 2 row (parallel load)", "e19_native_crown",
     "rows[kind in {query, box}, instance in table.instances, member] -> "
     "median secs; rows[kind=table] -> *_median_secs; meta.runs -> workers",
     _e19_medians),
    ("19-q", "E19", "Time-limit exceptions: rows over BaB's per-query limit",
     "e19_native_crown",
     "rows[kind in {query, box}] -> secs > time_limit, timed_out, "
     "n_domains, verdict", _e19_limits),
]


def _has(p, aliases):
    for r in rows(p):
        if field(r, aliases)[0] is not None:
            return True
    return False


def _has_check(p, tokens):
    toks = [_norm(t) for t in tokens]
    for r in rows(p):
        if kind_of(r) not in CHECK_KINDS:
            continue
        _, name = field(r, ["name", "id", "check"])
        if isinstance(name, str) and all(t in _norm(name) for t in toks):
            return True
    return False


def check_value(p, tokens):
    """A named ``kind=check`` row's recorded value -- the shape E4 uses."""
    toks = [_norm(t) for t in tokens]
    out = []
    for r in rows(p):
        if kind_of(r) not in CHECK_KINDS:
            continue
        _, name = field(r, ["name", "id", "check"])
        if not isinstance(name, str) or not all(t in _norm(name)
                                                for t in toks):
            continue
        _, v = field(r, ["value"])
        _, thr = field(r, ["threshold"])
        _, ok = field(r, ["passed", "pass", "ok"])
        out.append(f"{name}: {fnum(v)}"
                   + (f" (threshold {fnum(thr)})" if thr is not None else "")
                   + (f" [{norm_verdict(ok)}]" if ok is not None else ""))
    return "; ".join(need(out, f"kind=check row named like {tokens}"))


def _interval(p, samp=False, **flt):
    rs = select(p, box_kind="out-of-grid", **flt) or select(p, **flt)
    rs = need(rs, f"rows {flt}")
    r = rs[0]
    kl, lo = field(r, ["cert_lo", "lo"])
    kh, hi = field(r, ["cert_hi", "hi"])
    if not _isnum(_first(lo)) or not _isnum(_first(hi)):
        raise Missing(f"cert_lo/cert_hi in rows {flt}")
    out = f"certified [{fnum(_first(lo))}, {fnum(_first(hi))}] (`{kl}`,`{kh}`)"
    if samp:
        _, sl = field(r, ["samp_lo"])
        _, sh = field(r, ["samp_hi"])
        if _isnum(_first(sl)) and _isnum(_first(sh)):
            out += f"; sampled [{fnum(_first(sl))}, {fnum(_first(sh))}]"
    return out


def _first(v):
    return v[0] if isinstance(v, list) and v else v


def _verdict_pair(p, inst="I2"):
    rs = (select(p, instance=inst, box_kind="out-of-grid")
          or select(p, instance=inst))
    out = []
    for r in need(rs, f"rows[instance={inst}]"):
        k, v = field(r, ["verdict", "status", "answer"])
        tag = r.get("propagator", r.get("method", r.get("who", "")))
        if k and v is not None:
            out.append(f"{tag or k}: {v}")
    return "; ".join(need(sorted(set(out)), "verdict fields on the instance"))


def _trained_row(p):
    rs = need(select(p, kind="trained") or select(p, case="trained")
              or select(p, instance="trained"), "rows[kind=trained]")
    r = rs[0]
    bits = []
    for al in (["status", "verdict"], ["sound"], ["stars_out", "stars"],
               ["width_ratio"]):
        k, v = field(r, al)
        if k:
            bits.append(f"{k}={fnum(v) if _isnum(v) else v}")
    return "; ".join(need(bits, "status/sound/stars on the trained row"))


def _e7_pairs(p, keys, limit=10):
    """One line per task off E7's ``headline`` rows, by **exact** field name.

    Substring matching is wrong here: ``ratio`` finds ``param_ratio`` before
    ``ratio_mean``, which would quote the parameter-count ratio as the
    accuracy degradation.
    """
    rs = need(select(p, kind="headline") or select(p, agg=True),
              "kind=headline rows")
    out = []
    for r in rs:
        nk = {_norm(k): k for k in r}
        task = r.get("task", r.get("case", r.get("name", "?")))
        for want in keys:
            k = nk.get(_norm(want))
            if k is not None and _isnum(r[k]):
                out.append(f"{task} {k}={fnum(r[k])}")
    need(out, f"exact field(s) {keys} on the headline rows")
    return "; ".join(out[:limit]) + (f" (+{len(out) - limit} more)"
                                     if len(out) > limit else "")


def _rbf(p):
    bits = []
    ag = select(p, agg=True)
    if ag:
        for al in (["n_sound"], ["n_boxes"], ["mean_width_ratio"],
                   ["n_proved_1_00", "n_proved"], ["cert_max_abs"],
                   ["samp_max_abs"], ["analytic_max_abs"], ["test_rmse"],
                   ["params", "n_params"]):
            k, v = field(ag[0], al)
            if k and _isnum(v):
                bits.append(f"{k}={fnum(v)}")
        if bits:
            return "; ".join(bits)
    rs = need(select(p, agg=False), "per-box rows")
    ratio = vals(rs, ["width_ratio", "ratio"])
    snd = [s for s in (field(r, ["sound"])[1] for r in rs)
           if isinstance(s, bool)]
    if ratio:
        bits.append(f"mean width ratio {sum(ratio) / len(ratio):.6g} "
                    f"(n={len(ratio)})")
    if snd:
        bits.append(f"{sum(snd)} / {len(snd)} sound")
    return "; ".join(need(bits, "width_ratio / sound"))


def _qrows_e6(p):
    return select(p, kind="query") or select(p, agg=False)


def _agree(p):
    ok = tot = 0
    for r in _qrows_e6(p):
        # milp_verdict before milp_status: the latter is a HiGHS return code,
        # not a verdict, and comparing it to a string would be meaningless.
        _, a = field(r, ["milp_verdict", "milp_result", "milp_status"])
        _, b = field(r, ["star_verdict", "star_result", "star_status"])
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        tot += 1
        ok += _norm(a) == _norm(b)
    if not tot:
        raise Missing("milp_verdict / star_verdict string pairs")
    return f"{ok} / {tot} queries agree"


def _milp_speed(p):
    rs = _qrows_e6(p)
    a = need(vals(rs, ["milp_secs", "milp_time", "secs_milp"]), "milp_secs")
    b = need(vals(rs, ["star_secs", "star_time", "secs_star"]), "star_secs")
    # Standard median (mean of the two central order statistics for even n), so
    # a reviewer recomputing with statistics.median / numpy.median gets exactly
    # this number.  The upper-median shortcut sorted(xs)[n//2] shifts the E6
    # ratio from 15.0x to 15.1x on the 560-query set -- small, but the paper
    # quotes it, so it must be the convention everyone else's tooling uses.
    med = lambda xs: float(statistics.median(xs))                # noqa: E731
    ma, mb = med(a), med(b)
    return (f"median MILP {ma:.4g}s vs star {mb:.4g}s per query; "
            f"star/MILP = {mb / ma:.3g}x (n={min(len(a), len(b))} queries)")


def _milp_margin_gap(p):
    rs = _qrows_e6(p)
    d = vals(rs, ["margin_absdiff", "margin_diff", "absdiff", "margin_gap"])
    if d:
        return f"max |milp - star| {max(abs(x) for x in d):.3g} (n={len(d)})"
    gs = []
    for r in rs:
        _, a = field(r, ["milp_margin"])
        _, b = field(r, ["star_margin"])
        if _isnum(a) and _isnum(b):
            gs.append(abs(float(a) - float(b)))
    need(gs, "milp_margin / star_margin pairs")
    return f"max |milp - star| {max(gs):.3g} (n={len(gs)})"


# --------------------------------------------------------- soundness matrix

def norm_verdict(v):
    """Map whatever a script wrote into PASS / FAIL / not run / reported.

    Only booleans and pass/fail words are verdicts.  A **number is not a
    verdict**: ``S6_true_f_corner_extrema_slack: 0.0`` is a measured slack of
    zero (the good outcome), and reading it as falsy printed a FAIL for a
    passing check here until this was fixed.  Numbers and structures are
    rendered as "reported"; the gate itself is invariably a sibling boolean,
    which the matcher prefers and which appears in the matrix either way.
    """
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, dict):
        for k in ("pass", "passed", "ok", "sound", "result", "verdict"):
            for kk in v:
                if _norm(kk) == _norm(k):
                    return norm_verdict(v[kk])
        return f"reported ({len(v)} entries)"
    if v is None:
        return "not run"
    if isinstance(v, list):
        return f"reported (list of {len(v)})"
    if _isnum(v):
        return f"reported (value {fnum(v)})"
    s = _norm(v)
    if s in ("pass", "passed", "ok", "true", "yes", "proved", "holds", "sound"):
        return "PASS"
    if s in ("fail", "failed", "false", "no", "violated", "unsound"):
        return "FAIL"
    if s in ("notrun", "skipped", "na", "none", "nyi"):
        return "not run"
    return str(v)[:40]


def _row_verdict(r):
    """Verdict of a ``kind=check`` row.

    Only genuine pass/fail fields count -- **never** the row's ``value``.
    (Reading ``value`` as a verdict silently renders any nonzero measurement
    as PASS and any zero one as FAIL; it briefly did here.)  A pass field
    present but null means the script measured and reported the quantity
    without gating it, which is a third thing and is labelled as such.
    """
    keys = {_norm(k): k for k in r}
    for al in ("passed", "pass", "ok", "sound", "verdict", "result", "status"):
        k = keys.get(_norm(al))
        if k is not None:
            return ("reported (not gated)" if r[k] is None
                    else norm_verdict(r[k]))
    return "not recorded"


def _row_detail(r):
    bits = []
    for al in ("value", "threshold"):
        k = {_norm(x): x for x in r}.get(al)
        if k is not None and r[k] is not None:
            bits.append(f"{al} {fnum(r[k]) if _isnum(r[k]) else r[k]}")
    return ", ".join(bits)


def checks_of(p):
    """Every check the producing script recorded, wherever it put it:
    ``meta.checks``, a top-level ``checks``, or ``kind=check`` rows.
    Returns ``name -> (verdict, detail)``."""
    out = {}
    for src in (meta(p).get("checks"), (p or {}).get("checks")):
        if isinstance(src, dict):
            for k, v in src.items():
                out[str(k)] = (norm_verdict(v), "")
        elif isinstance(src, list):          # E7 writes a list of dicts
            for e in src:
                if not isinstance(e, dict):
                    continue
                _, name = field(e, ["name", "id", "check"])
                if isinstance(name, str):
                    out[name] = (_row_verdict(e), _row_detail(e)
                                 or str(e.get("detail", ""))[:90])
    for r in rows(p):
        if kind_of(r) not in CHECK_KINDS:
            continue
        name = None
        for al in ("name", "id", "check", "key", "gate"):
            k, v = field(r, [al])
            if k and isinstance(v, str):
                name = v
                break
        if name is not None:
            out[name] = (_row_verdict(r), _row_detail(r))
        else:
            # a kind=checks row that *is* the dict: {"C1_...": true, ...}
            for k, v in r.items():
                if _norm(k) not in ("kind", "row") and not isinstance(v, list):
                    out.setdefault(str(k), (norm_verdict(v), ""))
    for k, v in meta(p).items():
        if _norm(k).startswith("check") and isinstance(v, (bool, str)):
            out.setdefault(k, (norm_verdict(v), ""))
    # Check NAMES are rendered into SUMMARY.md, and a script that folds its own
    # markdown to ASCII need not have folded the JSON it wrote alongside it --
    # E9's `D2b parameter counts match DESIGN2 <section>1.2` carries U+00A7 and
    # made this file the only non-ASCII artifact in results/.  `_norm` strips
    # punctuation before matching, so folding here cannot change which check
    # maps to which id.
    return {_ascii(k): (v, _ascii(d)) for k, (v, d) in out.items()}


def _aslist(v):
    if isinstance(v, list):
        return [float(x) for x in v if _isnum(x)]
    return [float(v)] if _isnum(v) else []


def quads(r):
    """Every **consistently suffixed** (cert_lo, cert_hi, samp_lo, samp_hi)
    quadruple in a row.

    The suffix matters: E5 rows carry both ``cert_lo_net`` and ``cert_lo_raw``,
    and comparing a network-unit bound against a physical-unit sample is
    meaningless (it is what made this aggregator's first run report a spurious
    containment failure on CS4b).  Every consistent quad found is checked, so
    tightening one unit system cannot hide a violation in the other.
    """
    keys = {_norm(k): k for k in r}
    out = []
    for nk in sorted(keys):
        if not nk.startswith("certlo"):
            continue
        sfx = nk[len("certlo"):]
        names = ["certlo" + sfx, "certhi" + sfx, "samplo" + sfx,
                 "samphi" + sfx]
        if not all(n in keys for n in names):
            continue
        vv = [_aslist(r[keys[n]]) for n in names]
        if all(vv) and len({len(v) for v in vv}) == 1:
            out.append((sfx or "(plain)", vv))
    return out


def is_broken_propagator(r):
    """True for the deliberately-broken extrapolating propagator of DESIGN
    sec 5.  Its certified interval failing to contain the sampled one **is**
    the Proposition 1(i) finding, so it must not be counted as a soundness
    failure -- but it is checked in the opposite direction instead (it must
    really fail to contain, or the demonstration is vacuous).  Detection keys
    on the row's own propagator field, not on the experiment id."""
    for al in ("propagator", "method", "variant", "algorithm"):
        k, v = field(r, [al])
        if k is not None and isinstance(v, str) and "extrap" in _norm(v):
            return True
    return False


def match_check(pool, found, aliases):
    """Pick the file's key for a canonical check id.

    Exact hits first, then substring hits in alias order.  Among the
    candidates a **verdict-shaped** value (PASS/FAIL) beats a measurement, and
    if the best candidate is only a measurement its sibling gate
    (``S2_v1_proved_...`` -> ``S2_pass``) is preferred -- a common way for
    these scripts to record "the number" and "did it pass" separately.
    Whatever is not chosen still appears in the matrix as an `(extra)` row, so
    this ranking can never hide a FAIL.
    """
    cands = []
    for al in aliases:
        na = _norm(al)
        if na in pool and pool[na] not in cands:
            cands.append(pool[na])
    for al in aliases:
        na = _norm(al)
        if not na:
            continue
        for k, v in sorted(pool.items()):
            if (na in k or k in na) and v not in cands:
                cands.append(v)
    if not cands:
        return None
    for c in cands:
        if found[c][0] in ("PASS", "FAIL"):
            return c
    m = re.match(r"^([a-z]+\d+)", _norm(cands[0]))
    if m:
        for k, v in sorted(pool.items()):
            if re.fullmatch(m.group(1) + r"(pass|passed|ok)", k) \
                    and found[v][0] in ("PASS", "FAIL"):
                return v
    return cands[0]


def rederive(p):
    """Independent re-check of three properties, computed here from the cached
    rows rather than trusted from the producing script's own ``checks`` dict.

    X1  certified box contains the sampled box (tol 1e-7, as ``common.py``
        uses), over every consistently-suffixed unit system in the row
    X2  certified margin <= attack margin + 1e-6
    X3  no row self-reports ``sound=false``
    (the extrapolating propagator is excluded from all three and audited
    separately: it must be the unsound one.)
    """
    bad1 = tot1 = bad2 = tot2 = bad3 = tot3 = 0
    brk_tot = brk_violating = 0
    ex1 = ex2 = ex3 = None
    for i, r in enumerate(rows(p)):
        if kind_of(r) in CHECK_KINDS:
            continue
        broken = is_broken_propagator(r)
        for sfx, (cl, ch, sl, sh) in quads(r):
            ok = (all(a <= b + 1e-7 for a, b in zip(cl, sl))
                  and all(a >= b - 1e-7 for a, b in zip(ch, sh)))
            if broken:
                brk_tot += 1
                brk_violating += (not ok)
                continue
            tot1 += 1
            if not ok:
                bad1 += 1
                ex1 = ex1 or (f"row {i}{sfx}: cert {cl}..{ch} vs samp "
                              f"{sl}..{sh}")
        if broken:
            continue
        # EXACT field names.  `field` is substring-tolerant, so a row carrying
        # only `attack_margin` resolves BOTH sides to it and X2 compares a
        # number with itself: E6, E10, E12c and E13 rendered a PASS over
        # hundreds-to-thousands of such rows, which is not the gate this row
        # claims to be.  Rows without a `margin` of their own now count as no
        # data, which is the honest state -- those files gate the same property
        # themselves (E6 `attack`, E10 `C1`, E12c `T-S1`, E13 `C-S3`), and
        # those verdicts are in this matrix on their own rows.
        m, am = xfield(r, "margin"), xfield(r, "attack_margin")
        if _isnum(m) and _isnum(am):
            tot2 += 1
            if float(m) > float(am) + 1e-6:
                bad2 += 1
                ex2 = ex2 or f"row {i}: margin {m} > attack_margin {am}"
        _, snd = field(r, ["sound"])
        if isinstance(snd, bool):
            tot3 += 1
            if not snd:
                bad3 += 1
                ex3 = ex3 or f"row {i}: sound=false"
    return ((bad1, tot1, ex1), (bad2, tot2, ex2), (bad3, tot3, ex3),
            (brk_violating, brk_tot))


# ------------------------------------------------------- budgets and figures

# `C.write_md` is read-only and uses `Path.write_text`, i.e. the platform's
# locale encoding (cp1252 here), so everything rendered must be pure ASCII --
# the same constraint E9 and E10 fold their own output under.  DESIGN2 sec 5's
# budget cells carry "<=" and "~" as U+2264 / U+2248, which crashed the write
# rather than mangling it; folding at the point of ingestion keeps the design
# file legible and the rendered summary writable.
_MD_ASCII = str.maketrans({"≤": "<=", "≥": ">=", "≈": "~",
                           "→": "->", "×": "x", "–": "-",
                           "—": "--", "§": "sec ", "…": "...",
                           "‘": "'", "’": "'", "“": '"',
                           "”": '"', "±": "+/-", "−": "-"})


def _ascii(txt):
    txt = str(txt).translate(_MD_ASCII)
    return txt if txt.isascii() else txt.encode("ascii", "replace").decode()


def _budget_table(path, section):
    """The ``| id | script | est. wall clock | ... |`` rows of one design
    section.

    Three columns is the DESIGN/DESIGN2 layout; DESIGN3 sec 6 adds a
    "dominated by" column and DESIGN4 sec 4 adds "est. wall" as well.  The
    budget is the third cell in all four, so the row is accepted on ``>= 3``
    and only that cell is read -- widening the accept is what keeps E12-E14
    from rendering a budget of "--" with their over-budget flag unreachable.
    """
    out = {}
    try:
        txt = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    m = re.search(rf"^##\s*{section}\..*?$(.*?)(?=^##\s|\Z)", txt, re.S | re.M)
    for line in (m.group(1) if m else "").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0].startswith("`"):
            out[cells[0].strip("` ")] = _ascii(cells[2])
    return out


def design_budgets():
    """Budgets parsed out of DESIGN.md sec 16, DESIGN2.md sec 5, DESIGN3.md
    sec 6 and DESIGN4.md sec 4 -- not transcribed.  Each later section is
    titled "additions to" the earlier ones and uses the same leading columns,
    so it is the same parse; without it E9-E14 would render a budget of "--"
    and their over-budget flag would be unreachable."""
    out = _budget_table(DESIGN, 16)
    out.update(_budget_table(DESIGN2, 5))
    out.update(_budget_table(DESIGN3, 6))
    out.update(_budget_table(DESIGN4, 4))
    return out


def budget_secs(s):
    # "<= 75 min (~ 45 min without the stretch arm)" -- DESIGN2 sec 5 states a
    # cap and a parenthetical estimate.  The cap is the budget the run is
    # gated on, so take the FIRST number, which is what this already does; the
    # parenthetical must not become the denominator of the over-budget ratio.
    m = re.search(r"([\d.]+)\s*(min|s\b|sec)", str(s))
    if not m:
        return None
    v = float(m.group(1))
    return v * 60.0 if m.group(2).startswith("min") else v


WALL_KEYS = ["wall_secs", "wall_clock_secs", "wall_clock", "total_secs",
             "elapsed_secs", "runtime_secs", "secs_total", "duration_secs",
             "secs", "seconds", "elapsed", "wall", "runtime", "duration"]


def _to_secs(k, v):
    """A wall-clock field's UNIT is in its name, and not every script uses
    seconds: E10 writes ``meta.wall_min`` in **minutes**, which the substring
    alias ``wall`` finds and which read as seconds turns 21.3 min into 0.36
    min -- an experiment silently reported as 60x under budget.  Minutes and
    hours are converted; anything else is assumed to be seconds, which is what
    every other suffix in ``WALL_KEYS`` says explicitly."""
    nk = _norm(k)
    if nk.endswith("min") or nk.endswith("mins") or nk.endswith("minutes"):
        return float(v) * 60.0
    if nk.endswith("hr") or nk.endswith("hrs") or nk.endswith("hours"):
        return float(v) * 3600.0
    if nk.endswith("ms") or nk.endswith("millis"):
        return float(v) / 1000.0
    return float(v)


def actual_secs(p):
    """Wall clock from the JSON meta; falls back to the row-seconds total."""
    m = meta(p)
    k, v = field(m, WALL_KEYS)
    if _isnum(v):
        return _to_secs(k, v), f"meta.{k}"
    for mk, mv in m.items():
        if isinstance(mv, dict):
            k, v = field(mv, WALL_KEYS)
            if _isnum(v):
                return _to_secs(k, v), f"meta.{mk}.{k}"
    # E19 records one entry per stage run under `meta.runs` ({stage: [{...,
    # wall_secs}]}); the stages ran one after another, so the wall clock is
    # their sum.  Without this the fallback below would sum per-query `secs`
    # measured under parallel load, i.e. core time, not wall clock.
    runs = m.get("runs")
    if isinstance(runs, dict):
        ws = [float(r["wall_secs"]) for rs in runs.values()
              if isinstance(rs, list) for r in rs
              if isinstance(r, dict) and _isnum(r.get("wall_secs"))]
        if ws:
            return sum(ws), f"sum of meta.runs[*].wall_secs ({len(ws)} runs)"
    xs = vals(rows(p), ["secs", "seconds", "time"])
    if xs:
        return sum(xs), f"sum of {len(xs)} row `secs` (meta had none)"
    return None, "no wall-clock field in meta"


def figure_rows():
    out, listed = [], set()
    for fid, stem, by, appears in FIGURE_INVENTORY:
        have = [e for e in ("pdf", "png")
                if (C.FIGURES / f"{stem}.{e}").exists()]
        listed.add(stem)
        out.append(dict(kind="figure", fig_id=fid, stem=stem,
                        path=f"results/figures/{stem}.{{pdf,png}}",
                        formats=", ".join(have) if have else "--",
                        present="both" if len(have) == 2
                        else (f"{have[0]} only" if have else "missing"),
                        produced_by=by, appears_as=appears))
    # `rglob`, not `glob`: DESIGN3/DESIGN4's figures live in
    # `results/figures/tutorial/`, and a top-level-only scan would report every
    # file in that subdirectory as absent from disk while also failing to
    # surface the uninventoried ones.  The key is the path relative to
    # `results/figures` so a stem is unambiguous across subdirectories.
    extra = sorted({f.relative_to(C.FIGURES).with_suffix("").as_posix()
                    for f in C.FIGURES.rglob("*.p*")
                    if f.suffix in (".pdf", ".png")} - listed) \
        if C.FIGURES.exists() else []
    for stem in extra:
        have = [e for e in ("pdf", "png")
                if (C.FIGURES / f"{stem}.{e}").exists()]
        out.append(dict(kind="figure", fig_id="extra", stem=stem,
                        path=f"results/figures/{stem}.{{pdf,png}}",
                        formats=", ".join(have), present="both"
                        if len(have) == 2 else have[0],
                        produced_by="(not in DESIGN sec 15)",
                        appears_as="unlisted -- check whether the paper wants "
                                   "it"))
    return out


# ------------------------------------------------------------------- render

def build(store):
    """All rows for SUMMARY.json.  Pure function of what is on disk."""
    global _STORE
    _STORE = store              # read via `_sibling` (C9, E19); see `_e10_c9`
    claim_rows, matrix_rows, wall_rows = [], [], []

    for cid, group, text, eid, keydesc, fn in CLAIMS:
        p = store.get(eid)
        state = store.state.get(eid, NOT_RUN)
        if p is None:
            value, status = state, state
        else:
            try:
                value, status = fn(p), "ok"
            except Missing as exc:
                value = f"{NOT_FOUND} (looked for: {exc})"
                status = NOT_FOUND
            except Exception as exc:                      # noqa: BLE001
                value = f"{NOT_FOUND} ({type(exc).__name__}: {exc})"
                status = NOT_FOUND
        claim_rows.append(dict(kind="claim", id=cid, group=group, claim=text,
                               value=value, source=f"results/{eid}.json",
                               row_key=keydesc, status=status))

    for eid, label, _script in EXPERIMENTS:
        p = store.get(eid)
        state = store.state.get(eid, NOT_RUN)
        found = checks_of(p) if p is not None else {}
        pool = {_norm(k): k for k in found}
        for cid, desc, aliases in CHECKS.get(eid, []):
            key, detail = None, ""
            verdict = state if p is None else "not recorded"
            if p is not None:
                cand = match_check(pool, found, [cid] + list(aliases))
                if cand is not None:
                    key = cand
                    pool = {k: v for k, v in pool.items() if v != cand}
                    verdict, detail = found[cand]
            matrix_rows.append(dict(kind="check", experiment=label, check=cid,
                                    gates=desc, verdict=verdict,
                                    source=f"results/{eid}.json"
                                    + (f" :: checks[{key}]" if key else "")
                                    + (f" ({detail})" if detail else ""),
                                    exp_id=eid))
        for k in sorted(pool.values()):
            v, detail = found[k]
            matrix_rows.append(dict(
                kind="check", experiment=label, check=f"{k} (extra)",
                gates="extra: recorded by the script, not a DESIGN MUST-PASS "
                      "id -- surfaced so no result hides",
                verdict=v,
                source=f"results/{eid}.json :: checks[{k}]"
                       + (f" ({detail})" if detail else ""), exp_id=eid))
        if p is not None:
            (b1, t1, e1), (b2, t2, e2), (b3, t3, e3), (bv, bt) = rederive(p)
            note = (f" [+{bt} extrapolating-propagator quad(s), {bv} of which "
                    f"do not contain -- the Proposition 1 finding, audited "
                    f"in the opposite direction]" if bt else "")
            matrix_rows.append(dict(
                kind="check", experiment=label, check="X1 (E8 re-derived)",
                gates="certified box contains sampled box, recomputed here "
                      "from the cached rows (tol 1e-7, every unit suffix)",
                verdict=("no data" if not t1 else
                         ("PASS" + note if not b1
                          else f"FAIL ({b1}/{t1}; {e1})")),
                source=f"results/{eid}.json :: rows[cert_*, samp_*]",
                exp_id=eid))
            matrix_rows.append(dict(
                kind="check", experiment=label, check="X2 (E8 re-derived)",
                gates="certified margin <= attack margin + 1e-6, recomputed "
                      "here from the cached rows (both field names matched "
                      "EXACTLY: a file carrying only `attack_margin` is `no "
                      "data`, not a comparison of a number with itself)",
                verdict=("no data" if not t2 else
                         ("PASS" if not b2 else f"FAIL ({b2}/{t2}; {e2})")),
                source=f"results/{eid}.json :: rows[margin, attack_margin]",
                exp_id=eid))
            matrix_rows.append(dict(
                kind="check", experiment=label, check="X3 (E8 re-derived)",
                gates="no row self-reports sound=false (outside the "
                      "deliberately-broken extrapolating propagator)",
                verdict=("no data" if not t3 else
                         ("PASS" if not b3 else f"FAIL ({b3}/{t3}; {e3})")),
                source=f"results/{eid}.json :: rows[sound]", exp_id=eid))
            if bt:
                # Rendered whenever the file carries extrapolating-propagator
                # rows, PASS included: the Proposition 1(i) demonstration is a
                # positive claim of the paper, so its independent confirmation
                # belongs in the matrix as its own row rather than only as a
                # footnote on X1 when it fails.
                matrix_rows.append(dict(
                    kind="check", experiment=label,
                    check="X4 (E8 re-derived)",
                    gates="the extrapolating propagator really is unsound on "
                          "the out-of-grid box (a vacuous demonstration would "
                          "be worse than none)",
                    verdict=(f"PASS ({bv}/{bt} extrapolating quad(s) fail "
                             f"containment, as Proposition 1(i) requires)"
                             if bv else
                             f"FAIL (0/{bt} extrapolating quads violate "
                             f"containment -- nothing is being demonstrated)"),
                    source=f"results/{eid}.json :: rows[propagator~extrap]",
                    exp_id=eid))

    budgets = design_budgets()
    for eid, label, script in EXPERIMENTS + [(ID, "E8", "e8_summary.py")]:
        p = store.get(eid) if eid != ID else None
        btxt = budgets.get(eid, "")
        bsec = budget_secs(btxt)
        if eid == ID:
            act, src = None, "this run (timed below)"
        elif p is None:
            act, src = None, store.state.get(eid, NOT_RUN)
        else:
            act, src = actual_secs(p)
        wall_rows.append(dict(
            kind="wall", experiment=label, script=script, exp_id=eid,
            budget=btxt or "--", budget_secs=bsec,
            actual_secs=act,
            actual=("--" if act is None else f"{act / 60.0:.2f} min"),
            ratio=(None if (act is None or not bsec) else act / bsec),
            over=bool(act is not None and bsec and act > 1.5 * bsec),
            source=src))

    return claim_rows, matrix_rows, wall_rows, figure_rows()


def render(claim_rows, matrix_rows, wall_rows, fig_rows, store, secs):
    n_run = sum(1 for _e, _l, _s in EXPERIMENTS
                if store.state.get(_e) == "ok")
    fails = [r for r in matrix_rows if str(r["verdict"]).startswith("FAIL")]
    unread = [e for e, s in store.state.items() if s.startswith(UNREADABLE)]
    n_ok = sum(1 for r in claim_rows if r["status"] == "ok")
    n_nf = sum(1 for r in claim_rows if r["status"] == NOT_FOUND)

    L = ["# KANverify results summary",
         "",
         "Every number below is read from a `results/*.json` row; nothing here "
         "is re-typed, and this script measures nothing. Each line carries the "
         "file and the row key it came from, so a prose edit never requires "
         "re-measurement and a reviewer can trace any quoted figure to an "
         "artifact.",
         "",
         f"- Generated by `experiments/e8_summary.py` in {secs:.2f} s "
         f"(budget < 1 min).",
         f"- Experiment caches found: **{n_run} / {len(EXPERIMENTS)}**. "
         f"Missing inputs render as \"{NOT_RUN}\" -- expected while the other "
         f"experiments are still landing, not an error.",
         f"- Claim lines resolved: **{n_ok} / {len(claim_rows)}** "
         f"({n_nf} present-but-unresolved).",
         ""]

    # Artifact provenance: which *version* of each cache these numbers came
    # from.  Without this a reader cannot tell a current summary from one
    # rendered before an experiment re-landed.
    stamps = [f"`{e}` {store.stamp[e]}" for e, _l, _s in EXPERIMENTS
              if store.state.get(e) == "ok" and store.stamp.get(e)]
    if stamps:
        L += ["<details><summary>Source artifact versions "
              "(each input's own <code>meta.written</code> stamp)</summary>",
              "", "- " + "\n- ".join(stamps), "", "</details>", ""]
    restale = store.stale()
    if restale:
        L += [f"> **Re-rendered after {len(restale)} input(s) changed:** "
              f"{', '.join('`' + e + '`' for e in restale)} were written after "
              f"the previous `SUMMARY.md`. Those numbers are refreshed here; "
              f"any prose quoting the previous render should be re-checked "
              f"against this one.", ""]
    if fails:
        L += [f"> **{len(fails)} registered check(s) failed** (soundness and "
              f"methodology checks together). Section 2 lists them first, each "
              f"with what it gates; the paper explains every one in its appendix "
              f"on disclosed failed checks. A FAIL is a result, not a rendering "
              f"problem: it is reported here verbatim.", ""]
    if unread:
        L += [f"> **Unreadable cache(s):** {', '.join(sorted(unread))} -- "
              f"most likely a partial write from a still-running experiment. "
              f"Re-run this aggregator when it finishes.", ""]
    if n_nf:
        L += ["> Lines marked \"not found\" mean the JSON exists but this "
              "aggregator could not locate that field; the row key states "
              "what it looked for. Fix the lookup here (never hand-copy the "
              "number).", ""]

    # ------------------------------------------------------- 1. headline
    L += ["## 1. Headline claims",
          "",
          "One line per claim in `theory/kanverify-theory.md` section 8, with "
          "the measured value, its source file and the row key.",
          ""]
    titles = {
        "8.1": "8.1 -- Exact mode: no UNKNOWN, width ratio ~ 1.0, concrete "
               "witnesses (Theorem 1 / Corollary 1)",
        "8.2": "8.2 -- Hybrid gap scaling: slope-2 law and the hybrid:approx "
               "ratio (Corollary 2, Lemmas 6-7)",
        "8.3": "8.3 -- Star count independent of output width (Lemma 4(4))",
        "8.4": "8.4 -- Cost vs grid G, degree, input width, depth (Theorem 4)",
        "8.5": "8.5 -- Zero-tail soundness and the flipped verdict "
               "(Proposition 1)",
        "8.6": "8.6 -- The accuracy cost of degree-1/no-base (Theorem 5 "
               "remark)",
        "8.7": "8.7 -- Case studies and variant bases",
        "P": "Positioning -- MILP baseline (E6), the competitor family (E10) "
             "and the E9/E10 cross-check (not section-8 claims, but the paper "
             "quotes them)",
        "E11": "E11a-E11c -- sound Lie-derivative discharge on the trained "
               "pendulum barriers (Proposition 2), its refinement to the full "
               "discharge of the cubic arm (E11c) and the slope-optimisation "
               "ablation (quoted in the paper and the tutorial)",
        "E12": "E12a-E12d -- Fashion-MNIST, the depth-2 repair, tabular KANs "
               "from the literature, and the drawn gallery (DESIGN3.md sec "
               "1-4; quoted in the paper and the tutorial)",
        "E13": "E13 -- CROWN-style backward linear bounds as a family member "
               "(DESIGN4.md sec 1)",
        "E14": "E14 -- multi-step reach tubes on the CS3 Lotka-Volterra "
               "KAN-ODE (DESIGN4.md sec 2)",
        "S0": "S0 -- benchmark release v2 (the 26 released networks and "
              "their concrete query sets)",
        "E15": "E15 -- the member x benchmark matrix behind Table 2, Table "
               "B.2 and Fig. 2(b) (E15 times: parallel load, appendix only)",
        "E16": "E16 -- the first degree-1 convert-to-ReLU baseline (appendix "
               "only; ablation table (Appendix B) row 6 is E18)",
        "E17": "E17 -- the hybrid split cap S_max (appendix only)",
        "E18": "E18 -- KAN-native verification vs the equivalent ReLU "
               "network (ablation table (Appendix B) row 6, Section 6 and the ReLU-comparison "
               "appendix)",
        "E19": "E19 -- native alpha-CROWN and BaB with beta multipliers for "
               "KANs on the Table 2 query set (the degree-1 agreement and "
               "heavy-attack lines read the E19 audit)",
    }
    cols = [("Claim", "claim", ""), ("Measured", "value", ""),
            ("Source file", "source", ""), ("Row key", "row_key", "")]
    for g in ["8.1", "8.2", "8.3", "8.4", "8.5", "8.6", "8.7", "P",
              "E11", "E12", "E13", "E14", "S0", "E15", "E16", "E17", "E18",
              "E19"]:
        sub = [r for r in claim_rows if r["group"] == g]
        if not sub:
            continue
        L += [f"### {titles[g]}", "",
              md_table([dict(r, claim=f"`{r['id']}` {r['claim']}",
                               source=f"`{r['source']}`",
                               row_key=f"`{r['row_key']}`") for r in sub],
                         cols), ""]

    # ------------------------------------------------------ 2. soundness
    L += ["## 2. Soundness-check matrix",
          "",
          "Experiment x check id -> PASS / FAIL / not run. Check ids and what "
          "they gate come from the MUST-PASS blocks of `experiments/"
          "DESIGN.md`. The `X*` rows are re-derived **here**, from the cached "
          "rows, rather than trusted from the producing script's own `checks` "
          "dict -- an independent read of the same artifact: `X1` certified "
          "box contains sampled box, `X2` certified margin <= attack margin, "
          "`X3` no row self-reports `sound=false`, `X4` (E4 only) the "
          "deliberately-broken extrapolating propagator really is unsound. "
          "Any check id found in a JSON but absent from DESIGN's list is "
          "shown as `(extra)` so a failure cannot hide behind a naming "
          "mismatch, and a value that is a measurement rather than a gate is "
          "shown as `reported`, never as PASS.",
          ""]
    ccols = [("Experiment", "experiment", ""), ("Check", "check", ""),
             ("What it gates", "gates", ""), ("Verdict", "verdict", ""),
             ("Source", "source", "")]
    ordered = ([r for r in matrix_rows if str(r["verdict"]).startswith("FAIL")]
               + [r for r in matrix_rows
                  if not str(r["verdict"]).startswith("FAIL")])
    L += [md_table([dict(r, verdict=(f"**{r['verdict']}**"
                                       if str(r["verdict"]).startswith("FAIL")
                                       else r["verdict"]),
                           source=f"`{r['source']}`") for r in ordered],
                     ccols), ""]
    tally = {}
    for r in matrix_rows:
        v = str(r["verdict"])
        tally[v if v in ("PASS", "not run", "no data", "not recorded")
              else ("FAIL" if v.startswith("FAIL") else "other")] = \
            tally.get(v if v in ("PASS", "not run", "no data", "not recorded")
                      else ("FAIL" if v.startswith("FAIL") else "other"), 0) + 1
    L += ["Tally: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items()))
          + ".", ""]

    # ----------------------------------------------------- 3. wall clock
    L += ["## 3. Wall-clock table",
          "",
          "Budgets are parsed from `experiments/DESIGN.md` section 16 (not "
          "transcribed here); actuals are read from each JSON's `meta`, or "
          "summed from the per-row `secs` when the meta carries no total -- "
          "the `Source` column says which.",
          ""]
    for r in wall_rows:                      # the aggregator's own run
        if r["exp_id"] == ID:
            r.update(actual_secs=round(secs, 3), actual=f"{secs:.2f} s",
                     source="this run",
                     ratio=(secs / r["budget_secs"] if r["budget_secs"]
                            else None))
    wcols = [("Experiment", "experiment", ""), ("Script", "script", ""),
             ("Budget", "budget", ""), ("Actual", "actual", ""),
             ("Actual / budget", "ratio_s", ""), ("Source", "source", "")]
    L += [md_table([dict(r, script=f"`{r['script']}`",
                           ratio_s=("--" if r["ratio"] is None
                                    else f"{r['ratio']:.2f}x"
                                    + (" **OVER 1.5x**" if r["over"] else "")))
                      for r in wall_rows], wcols), ""]
    done = [r for r in wall_rows
            if r["actual_secs"] is not None and r["exp_id"] != ID]
    if done:
        tot = sum(r["actual_secs"] for r in done)
        L += [f"Measured total over the {len(done)} finished experiment(s): "
              f"{tot / 60.0:.1f} min.", ""]
    # "Nothing in this summary reads them" is a claim ABOUT this file, so it is
    # computed from the claim registry rather than asserted: a JSON that any
    # claim line reads is an input by definition, whether or not it is a
    # registered experiment with a wall-clock budget.  (`e9_e10_crosscheck` was
    # listed here as a non-input while the paper quoted it and nothing read it;
    # claim `P10` reads it now, so it moves to the line above.)
    registered = {e for e, _l, _s in EXPERIMENTS}
    read_by_claims = {eid for _c, _g, _t, eid, _k, _f in CLAIMS}
    derived = sorted(read_by_claims - registered)
    if derived:
        L += ["Additional `results/*.json` read by claim lines but not "
              "registered experiments (derived cross-checks; they measure "
              "nothing of their own, so they carry no wall-clock budget): "
              + ", ".join(f"`{s}.json`" for s in derived)
              + ". Each appears in section 1 with its source file and row "
                "key.", ""]
    stray = sorted({f.stem for f in C.RESULTS.glob("*.json")}
                   - registered - read_by_claims - {ID}) \
        if C.RESULTS.exists() else []
    own = [s for s in stray if re.match(r"e2[0-4]_", s)]
    stray = [s for s in stray if s not in own]
    if own:
        L += ["The `results/*.json` of experiments E20 to E24 (Appendix C.11 "
              "to C.15) are summarized in their own reports `results/e2*.md`, "
              "which also list their registered checks; this summary does not "
              "read them: " + ", ".join(f"`{s}.json`" for s in own) + ".", ""]
    if stray:
        L += ["Other `results/*.json` present but **not paper inputs** (smoke "
              "runs, dry runs, the pre-existing sweep): "
              + ", ".join(f"`{s}.json`" for s in stray)
              + ". Nothing in this summary reads them.", ""]

    # -------------------------------------------------------- 4. figures
    L += ["## 4. Figure inventory",
          "",
          "Every figure the paper places, its stem on disk, the script that "
          "produces it and where it appears. `present` is read off the "
          "filesystem; all figures are PDF **and** PNG via `C.save_fig`.",
          ""]
    fcols = [("Id", "fig_id", ""), ("Path", "path", ""),
             ("Present", "present", ""), ("Produced by", "produced_by", ""),
             ("Appears as", "appears_as", "")]
    L += [md_table([dict(r, path=f"`{r['path']}`",
                           produced_by=f"`{r['produced_by']}`"
                           if r["produced_by"].endswith(".py")
                           else r["produced_by"]) for r in fig_rows], fcols),
          ""]
    # Count only inventoried rows: an unlisted `extra` on disk must never pad
    # the numerator and make a missing paper figure read as present.
    inv = [r for r in fig_rows if r["fig_id"] != "extra"]
    have = sum(1 for r in inv if r["present"] == "both")
    gone = [r["stem"] for r in inv if r["present"] != "both"]
    L += [f"{have} / {len(inv)} inventoried figures present in both formats."
          + (f" Not on disk: {', '.join('`' + s + '`' for s in gone)} -- "
             f"produced by an experiment that has not landed yet." if gone
             else ""), "",
          "---", "",
          "Regenerate with `python experiments/e8_summary.py` (render-only by "
          "construction; `--render-only` is accepted and is a no-op). This is "
          "the only script that reads another experiment's output, and it "
          f"reads artifacts, not code, so the other {len(EXPERIMENTS)} stay "
          "independently runnable and can run in parallel.", ""]
    return "\n".join(L)


_PIPE = re.compile(r"(?<!\\)\|")


def self_check(text, claim_rows):
    """The aggregator's own soundness checks -- on the artifact it produces.

    E8 measures nothing, so its failure modes are rendering ones: a value
    containing an unescaped ``|`` silently splits a table row, and a claim
    without a source file is exactly the untraceable number this file exists
    to prevent.  Both are cheap to check and loud when they break.
    """
    bad_tbl, tables, cur = 0, 0, None
    for line in text.splitlines():
        if line.startswith("|"):
            n = len(_PIPE.findall(line)) - 1
            if cur is None:
                cur, tables = n, tables + 1
            elif n != cur:
                bad_tbl += 1
        else:
            cur = None
    ok = [r for r in claim_rows if r["status"] == "ok"]
    no_src = sum(1 for r in claim_rows
                 if not r.get("source") or not r.get("row_key"))
    # a resolved value must carry a measurement: a number, or a verdict
    # (8.5e's headline is "VIOLATED vs ROBUST", which has no digits in it).
    words = ("robust", "violated", "falsified", "proved", "unknown", "true",
             "false", "sound")
    no_num = [r["id"] for r in ok
              if not any(c.isdigit() for c in r["value"])
              and not any(w in r["value"].lower() for w in words)]
    missing_file = [r["id"] for r in ok
                    if not (C.ROOT / r["source"]).exists()]
    return dict(
        tables=tables, malformed_table_rows=bad_tbl,
        claims_without_source=no_src, resolved_without_a_number=no_num,
        resolved_whose_source_file_is_absent=missing_file,
        passed=bool(bad_tbl == 0 and no_src == 0 and not no_num
                    and not missing_file))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--render-only", action="store_true",
                    help="no-op: this script never measures anything")
    ap.parse_args(argv)

    t0 = time.perf_counter()
    store = Store()
    claim_rows, matrix_rows, wall_rows, fig_rows = build(store)
    secs = time.perf_counter() - t0
    text = render(claim_rows, matrix_rows, wall_rows, fig_rows, store, secs)
    sc = self_check(text, claim_rows)
    text += ("\nSelf-check of this file: {tables} rendered tables, "
             "{malformed_table_rows} malformed row(s); "
             "{claims_without_source} claim line(s) missing a source or row "
             "key; {n_num} resolved value(s) carrying no number; {n_file} "
             "resolved value(s) whose source file is absent -> **{verdict}**."
             "\n").format(n_num=len(sc["resolved_without_a_number"]),
                          n_file=len(
                              sc["resolved_whose_source_file_is_absent"]),
                          verdict="PASS" if sc["passed"] else "FAIL", **sc)

    restale = store.stale()          # before write_md bumps SUMMARY.md's mtime
    C.write_md(ID, text)
    found = {e: store.state.get(e, NOT_RUN) for e, _l, _s in EXPERIMENTS}
    fails = [f"{r['experiment']}:{r['check']}" for r in matrix_rows
             if str(r["verdict"]).startswith("FAIL")]
    C.write_rows(ID, claim_rows + matrix_rows + wall_rows + fig_rows,
                 meta=dict(script="experiments/e8_summary.py", measures=False,
                           inputs=found,
                           n_inputs_found=sum(1 for v in found.values()
                                              if v == "ok"),
                           n_claims=len(claim_rows),
                           n_claims_resolved=sum(1 for r in claim_rows
                                                 if r["status"] == "ok"),
                           n_checks=len(matrix_rows), failing_checks=fails,
                           input_written=dict(sorted(store.stamp.items())),
                           inputs_newer_than_previous_summary=restale,
                           self_check=sc, wall_secs=round(secs, 4)))

    print(f"[e8] wrote {C.RESULTS / (ID + '.md')} and "
          f"{C.RESULTS / (ID + '.json')} in {secs:.2f}s")
    print(f"[e8] inputs found: {sum(1 for v in found.values() if v == 'ok')}"
          f"/{len(EXPERIMENTS)}  "
          f"({', '.join(k for k, v in found.items() if v == 'ok') or 'none'})")
    print(f"[e8] claims resolved: "
          f"{sum(1 for r in claim_rows if r['status'] == 'ok')}"
          f"/{len(claim_rows)}")
    print(f"[e8] self-check: {'PASS' if sc['passed'] else 'FAIL'} "
          f"({sc['tables']} tables, {sc['malformed_table_rows']} malformed "
          f"rows, {sc['claims_without_source']} untraceable claims)")
    if fails:
        print(f"[e8] SOUNDNESS FAILURES ({len(fails)}): " + ", ".join(fails))
    else:
        print("[e8] no FAIL verdicts among the checks that have been "
              "recorded so far")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
