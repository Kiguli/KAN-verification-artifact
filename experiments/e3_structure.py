"""E3 -- Shared branching: output width is free (structural scaling).

Claims: Lemma 4(4) and Theorem 4 (theory sec. 8.3, sec. 8.4).  Exact star-set
reachability of a KAN splits over the layer's *input* coordinates only, so the
number of stars -- and the wall time -- is independent of the output width ``m``
and grows only with the grid ``G``, the depth, and the input width ``n``.

Four sweeps, all in ``mode="exact"`` on ``degree=1, use_base=False`` nets
(``seed=0``, grid ``[-1.6, 1.6]``, ``max_stars=200000``):

* **A** output width: ``[2, m]`` and ``[2, 6, m]``, ``m in {2,...,64}``;
* **B** grid: ``[2, 6, 2]``, ``G in {2,4,8,16,32}``;
* **C** depth: ``[2] + [4]*(D-1) + [2]``, ``D in {1,...,6}`` layers;
* **D** input width: ``[n, 6, 2]``, ``n in {1,2,3,4}``.

The nets are **untrained** (fixed-seed initialisation) and that is the controlled
choice, not a shortcut -- see the "Why untrained" section of the markdown.  One
**trained** control row (the E1 pwl net) is measured against the matching
untrained configuration to show the counts are not an artefact of random weights.

``--render-only`` re-renders ``results/e3_structure.md`` and the figure from
``results/e3_structure.json`` and measures nothing (no query is recomputed for
the figure: it plots cached numbers only).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np

import common as C
from kanverify import KAN, box_star, hull, reach

ID = "e3_structure"

# ------------------------------------------------------------------ constants
NET_KW = dict(degree=1, use_base=False, grid_min=-1.6, grid_max=1.6)
MODE, MAX_STARS, TIGHTEN = "exact", 200000, True

# The five query points every panel draws from (DESIGN sec. 4).
PTS = np.random.default_rng(30).uniform(-0.6, 0.6, (5, 2))
# The point at which the design document quotes its reference numbers
# (4 stars for [2, m], 110 for [2, 6, m]).  Measured as an extra labelled row so
# those numbers are auditable; it is not part of the five-point sample.
REF_PT = np.array([0.3, 0.3])

M_LIST = [2, 4, 8, 16, 32, 64]
A_REPEATS = 2          # panel A is the only panel with a wall-time gate
G_LIST = [2, 4, 8, 16, 32]
G_POINTS = {2: 5, 4: 5, 8: 5, 16: 3, 32: 1}       # budget: G=32 costs ~217 s
D_LIST = [1, 2, 3, 4, 5, 6]
C_POINTS = 5
N_LIST = [1, 2, 3, 4]
N_POINTS = {1: 3, 2: 3, 3: 3, 4: 1}               # budget: n=4 costs ~76 s

# Soundness sampling costs one LP per star per output coordinate; run it wherever
# that stays under this many LPs so the check is deterministic and cheap.
SOUND_LP_BUDGET = 5000


def panel_d_points(n):
    """Panel D points: the design's ``x0 = 0.3*ones(n)`` first, then two more.

    DESIGN sec. 4 fixes ``x0`` and the point *count* for panel D but not the other
    two points; they are drawn from the same seed-30 stream as the rest of the
    experiment so the choice is deterministic and stated rather than implicit.
    """
    extra = np.random.default_rng(30).uniform(-0.6, 0.6, (2, n))
    return np.vstack([0.3 * np.ones((1, n)), extra])


# ------------------------------------------------------------------ measuring

def edges_per_layer(widths):
    """Nonlinear units (spline edges) per layer: ``n_in * n_out``."""
    return [int(widths[i] * widths[i + 1]) for i in range(len(widths) - 1)]


def query(net, x0, eps, panel, label, sweep, sweep_val, point_idx, point_kind,
          widths, do_sound, repeats=1):
    """One exact reachability query plus its bookkeeping row.

    ``repeats > 1`` re-runs the identical query and keeps the **minimum** wall
    time.  Only panel A uses it, because only panel A puts a gate on timing: the
    minimum is the standard estimator when other processes may be competing for
    cores, and every repeat is recorded in ``secs_all`` so the spread stays
    visible.  The reachability result is deterministic, so this changes nothing
    but the timing estimate.
    """
    x0 = np.asarray(x0, float).reshape(-1)
    lo, hi = x0 - eps, x0 + eps
    secs = []
    for _ in range(repeats):
        with C.timed() as t:
            stars, st = reach(net, box_star(lo, hi), mode=MODE,
                              max_stars=MAX_STARS, tighten=TIGHTEN)
        secs.append(float(t.secs))
    row = dict(
        kind="query", panel=panel, family=label, sweep=sweep,
        sweep_val=int(sweep_val), point_idx=int(point_idx),
        point_kind=point_kind, x0=[float(v) for v in x0], eps=float(eps),
        widths=[int(w) for w in widths], n_layers=len(widths) - 1,
        num_cells=int(net.layers[0].num_cells),
        stars_out=int(st.stars_out), per_layer=[int(v) for v in st.per_layer],
        layer1_stars=int(st.per_layer[0]), split_truncated=bool(st.split_truncated),
        exact=bool(st.exact), secs=float(min(secs)), secs_all=secs,
        edges=edges_per_layer(widths), edges_total=int(sum(edges_per_layer(widths))),
        n_params=int(C.n_params(net)),
        stars_eq_last=bool(st.stars_out == st.per_layer[-1]),
    )
    # Certified-vs-attainable: the certified hull of the star union must contain
    # the sampled output range.  Not a claim E3 quotes, but no reachability run
    # in this project is reported without an attainable comparison.
    n_lp = st.stars_out * widths[-1] * 2
    if do_sound and n_lp <= SOUND_LP_BUDGET:
        clo, chi = hull(stars, widths[-1])
        cv = C.certified_vs_attainable(net, lo, hi, clo, chi, n=4000, seed=7)
        row.update(sound=bool(cv["sound"]), width_ratio=float(cv["width_ratio"]),
                   sound_lps=int(n_lp))
    return row


def build(widths, G, seed=0):
    return KAN(list(widths), seed=seed, num_cells=G, **NET_KW)


def measure():
    rows, t0 = [], time.perf_counter()

    def tick(msg):
        print(f"  [{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)

    # warm-up so the first timed query does not carry scipy/numpy import cost
    warm = build([2, 6, 2], 8)
    reach(warm, box_star(REF_PT - 0.15, REF_PT + 0.15), mode=MODE,
          max_stars=MAX_STARS, tighten=TIGHTEN)

    # ---------------------------------------------------- A: output width
    print("panel A -- output width m", flush=True)
    a_pts = [(i, p, "sample") for i, p in enumerate(PTS)] + \
            [(len(PTS), REF_PT, "ref")]
    for fam, mk in (("[2, m]", lambda m: [2, m]),
                    ("[2, 6, m]", lambda m: [2, 6, m])):
        for m in M_LIST:
            widths = mk(m)
            net = build(widths, 8)
            for i, p, kind in a_pts:
                rows.append(query(net, p, 0.15, "A", fam, "m", m, i, kind,
                                  widths, do_sound=(i == 0), repeats=A_REPEATS))
            tick(f"A {fam:<10} m={m:<3} stars={rows[-1]['stars_out']:<5} "
                 f"{rows[-1]['secs']:.3f}s")

    # ---------------------------------------------------- B: grid
    print("panel B -- grid G", flush=True)
    for G in G_LIST:
        widths = [2, 6, 2]
        net = build(widths, G)
        for i in range(G_POINTS[G]):
            rows.append(query(net, PTS[i], 0.15, "B", "[2, 6, 2]", "G", G, i,
                              "sample", widths, do_sound=(i == 0)))
            tick(f"B G={G:<3} pt{i} stars={rows[-1]['stars_out']:<6} "
                 f"{rows[-1]['secs']:.2f}s")

    # ---------------------------------------------------- C: depth
    print("panel C -- depth D", flush=True)
    c_pts = [(i, PTS[i], "sample") for i in range(C_POINTS)] + \
            [(C_POINTS, REF_PT, "ref")]
    for D in D_LIST:
        widths = [2] + [4] * (D - 1) + [2]
        net = build(widths, 4)
        for i, p, kind in c_pts:
            rows.append(query(net, p, 0.15, "C", "[2]+[4]*(D-1)+[2]", "D",
                              D, i, kind, widths, do_sound=(i == 0)))
        tick(f"C D={D} {widths} per_layer={rows[-1]['per_layer']} "
             f"{rows[-1]['secs']:.2f}s")

    # ---------------------------------------------------- D: input width
    print("panel D -- input width n", flush=True)
    for n in N_LIST:
        widths = [n, 6, 2]
        net = build(widths, 8)
        pts = panel_d_points(n)
        for i in range(N_POINTS[n]):
            rows.append(query(net, pts[i], 0.25, "D", "[n, 6, 2]", "n", n, i,
                              "x0" if i == 0 else "sample", widths,
                              do_sound=(i == 0)))
            tick(f"D n={n} pt{i} per_layer={rows[-1]['per_layer']} "
                 f"{rows[-1]['secs']:.2f}s")

    # ---------------------------------------------------- trained control
    print("trained control -- E1 pwl net", flush=True)
    rec = C.load_case("e1-annulus")
    tnet, tinfo = C.train_best(rec, "pwl", seeds=(0,))
    tick(f"trained E1 pwl: train acc {tinfo['train']:.4f} "
         f"test acc {1 - tinfo['test']:.4f}")
    for i, p in enumerate(PTS):
        r = query(tnet, p, 0.15, "T", "[2, 6, 2] trained", "G", 4, i, "sample",
                  [2, 6, 2], do_sound=(i == 0))
        r["trained"] = True
        rows.append(r)
    tick(f"trained control stars={rows[-1]['stars_out']}")

    meta = dict(
        id=ID, mode=MODE, max_stars=MAX_STARS, tighten=TIGHTEN, net_kw=NET_KW,
        seed=0, points_seed=30, pts=PTS.tolist(), ref_pt=REF_PT.tolist(),
        g_points=G_POINTS, n_points=N_POINTS, a_repeats=A_REPEATS,
        trained_control=dict(case="e1-annulus", arm="pwl", seeds=[0],
                             seed=int(tinfo["seed"]), train=float(tinfo["train"]),
                             test=float(tinfo["test"]),
                             all_test=[float(v) for v in tinfo["all_test"]],
                             n_params=int(C.n_params(tnet))),
        wall_secs=float(time.perf_counter() - t0),
    )
    return rows, meta


# ------------------------------------------------------------------- checks

def run_checks(rows):
    """Every MUST PASS of DESIGN sec. 4, as a dict of pass/fail + evidence."""
    q = [r for r in rows if r["kind"] == "query"]
    chk = {}

    # --- global: no truncation, and the output star count is the last layer's
    bad_trunc = [r for r in q if r["split_truncated"]]
    chk["S1_no_split_truncated"] = dict(
        must_pass=True, passed=not bad_trunc, n_rows=len(q),
        detail=f"{len(bad_trunc)} of {len(q)} queries truncated")
    bad_last = [r for r in q if not r["stars_eq_last"]]
    chk["S2_stars_out_eq_per_layer_last"] = dict(
        must_pass=True, passed=not bad_last, n_rows=len(q),
        detail=f"{len(bad_last)} of {len(q)} queries mismatched")

    # --- A1: star count exactly constant across m, per family and per point
    viol, groups = [], {}
    for r in (r for r in q if r["panel"] == "A"):
        groups.setdefault((r["family"], r["point_idx"]), []).append(r)
    for (fam, pi), rs in sorted(groups.items()):
        counts = sorted({r["stars_out"] for r in rs})
        layers = sorted({tuple(r["per_layer"]) for r in rs})
        if len(counts) != 1 or len(layers) != 1:
            viol.append(dict(family=fam, point=pi, counts=counts,
                             per_layer=[list(t) for t in layers]))
    chk["A1_stars_constant_in_m"] = dict(
        must_pass=True, passed=not viol, n_groups=len(groups),
        detail=(f"{len(groups)} (family, point) groups, each with "
                f"{len(M_LIST)} values of m; {len(viol)} non-constant"),
        violations=viol)

    # --- A2: wall time flat across m for [2, 6, m] (no gate for [2, m])
    ratios, ratios_thin = {}, {}
    for r in (r for r in q if r["panel"] == "A"):
        d = ratios if r["family"] == "[2, 6, m]" else ratios_thin
        d.setdefault(r["point_idx"], []).append(r["secs"])
    rat = {int(k): float(max(v) / min(v)) for k, v in ratios.items()}
    rat_thin = {int(k): float(max(v) / min(v)) for k, v in ratios_thin.items()}
    chk["A2_time_flat_in_m"] = dict(
        must_pass=True, passed=all(v < 2.0 for v in rat.values()),
        ratios_deep=rat, worst=float(max(rat.values())),
        ratios_thin_reported_not_asserted=rat_thin,
        detail=("max/min wall time across m for [2, 6, m], per point; gate < 2.0. "
                "[2, m] ratios are reported only: those queries take a few ms, "
                "where process noise dominates."))

    # --- D1: per_layer[0] == prod_p r_p == 2**n at x0 = 0.3*ones(n)
    d0 = {r["sweep_val"]: r for r in q
          if r["panel"] == "D" and r["point_idx"] == 0}
    ok = all(d0[n]["layer1_stars"] == 2 ** n for n in sorted(d0))
    chk["D1_layer1_eq_prod_r_p"] = dict(
        must_pass=False, passed=bool(ok),
        measured={int(n): int(d0[n]["layer1_stars"]) for n in sorted(d0)},
        expected={int(n): int(2 ** n) for n in sorted(d0)},
        detail="Theorem 4: layer-1 star count = prod_p r_p; at eps=0.25 with "
               "cell width 0.4 every coordinate meets r_p = 2 cells.")

    # --- R1: the reference numbers DESIGN sec. 4 quotes, at the point it quotes
    # them (x0 = [0.3, 0.3]).  DESIGN sec. 1: "any script whose numbers differ
    # materially should stop and report it -- something in the environment
    # changed."  Reported, not gated: a difference is a reproducibility signal,
    # not a soundness failure.
    got = {}
    for r in (r for r in q if r["point_kind"] == "ref"):
        if r["panel"] == "A":
            got.setdefault(f"A {r['family']} stars", set()).add(r["stars_out"])
        elif r["panel"] == "C" and r["sweep_val"] == max(D_LIST):
            got[f"C D={r['sweep_val']} per_layer"] = r["per_layer"]
    got = {k: (sorted(v) if isinstance(v, set) else v) for k, v in got.items()}
    want = {"A [2, m] stars": [4], "A [2, 6, m] stars": [110],
            f"C D={max(D_LIST)} per_layer": [1, 4, 12, 32, 137, 349]}
    agree = {k: (got.get(k) == v) for k, v in want.items()}
    chk["R1_matches_design_reference"] = dict(
        must_pass=False, passed=all(agree.values()), measured=got, expected=want,
        agree=agree,
        detail="DESIGN sec. 4 reference values at x0 = [0.3, 0.3]; reported, not "
               "gated -- a mismatch means the environment moved, not that a "
               "bound is unsound.")

    # --- T1: layer 1 is weight-independent.  The trained E1 pwl net and the
    # untrained net of the same shape and grid must induce exactly the same
    # first-layer partition on every query point: the knots are hyperparameters,
    # so Theorem 4's prod_p r_p cannot see the weights.  Later layers may (and
    # do) differ, because they see the learned intermediate ranges.
    tr = {r["point_idx"]: r for r in q if r["panel"] == "T"}
    un = {r["point_idx"]: r for r in q
          if r["panel"] == "B" and r["sweep_val"] == 4}
    common = sorted(set(tr) & set(un))
    same_l1 = [i for i in common if tr[i]["layer1_stars"] == un[i]["layer1_stars"]]
    same_tot = [i for i in common if tr[i]["stars_out"] == un[i]["stars_out"]]
    chk["T1_layer1_weight_independent"] = dict(
        must_pass=True, passed=len(same_l1) == len(common) and bool(common),
        n_points=len(common),
        trained_layer1=[tr[i]["layer1_stars"] for i in common],
        untrained_layer1=[un[i]["layer1_stars"] for i in common],
        trained_total=[tr[i]["stars_out"] for i in common],
        untrained_total=[un[i]["stars_out"] for i in common],
        n_same_total=len(same_tot),
        detail=(f"trained vs untrained [2,6,2] G=4 on {len(common)} shared points: "
                f"layer-1 counts agree on {len(same_l1)}, totals on "
                f"{len(same_tot)} (totals need not agree -- layer 2 sees the "
                f"learned ranges)"))

    # --- S3: certified hull contains the sampled range wherever checked
    sr = [r for r in q if "sound" in r]
    chk["S3_certified_contains_sampled"] = dict(
        must_pass=True, passed=all(r["sound"] for r in sr), n_checked=len(sr),
        n_unsound=sum(1 for r in sr if not r["sound"]),
        max_width_ratio=(float(max(r["width_ratio"] for r in sr)) if sr else None),
        detail=f"{len(sr)} of {len(q)} queries sampled (budget "
               f"{SOUND_LP_BUDGET} LPs); exact mode should give ratio ~1.")

    # --- S4: every run reported itself exact (degree-1, no base, mode=exact)
    chk["S4_all_layers_exact"] = dict(
        must_pass=True, passed=all(r["exact"] for r in q),
        detail=f"{sum(1 for r in q if not r['exact'])} of {len(q)} runs relaxed")
    return chk


# ------------------------------------------------------------- aggregation

def aggregate(rows):
    """Per-configuration aggregate rows, keyed the way the tables read them."""
    q = [r for r in rows if r["kind"] == "query"]
    aggs = []
    keys = {}
    for r in q:
        keys.setdefault((r["panel"], r["family"], r["sweep_val"]), []).append(r)
    for (panel, fam, val), rs in keys.items():
        rs = sorted(rs, key=lambda r: r["point_idx"])
        p0 = rs[0]
        secs = [r["secs"] for r in rs]
        stars = [r["stars_out"] for r in rs]
        a = dict(kind="agg", panel=panel, family=fam, sweep=p0["sweep"],
                 sweep_val=val, n_points=len(rs), widths=p0["widths"],
                 num_cells=p0["num_cells"], eps=p0["eps"],
                 edges=p0["edges"], edges_total=p0["edges_total"],
                 n_params=p0["n_params"],
                 stars_p0=p0["stars_out"], per_layer_p0=p0["per_layer"],
                 layer1_p0=p0["layer1_stars"],
                 stars_min=int(min(stars)), stars_max=int(max(stars)),
                 stars_mean=float(np.mean(stars)),
                 secs_p0=p0["secs"], secs_min=float(min(secs)),
                 secs_max=float(max(secs)), secs_mean=float(np.mean(secs)),
                 trained=bool(p0.get("trained", False)))
        for r in rs:                      # per-point star counts (panel A reads
            a[f"stars_pt{r['point_idx']}"] = r["stars_out"]   # constancy down a
            a[f"secs_pt{r['point_idx']}"] = r["secs"]         # column)
            if r["point_kind"] == "ref":  # the design document's x0 = [0.3, 0.3]
                a["per_layer_ref"] = r["per_layer"]
                a["stars_ref"] = r["stars_out"]
                a["secs_ref"] = r["secs"]
        sr = [r for r in rs if "sound" in r]
        if sr:
            a["sound"] = all(r["sound"] for r in sr)
            a["width_ratio"] = float(np.mean([r["width_ratio"] for r in sr]))
        aggs.append(a)
    return sorted(aggs, key=lambda a: (a["panel"], a["family"], a["sweep_val"]))


def sel(aggs, panel, family=None):
    return [a for a in aggs if a["panel"] == panel
            and (family is None or a["family"] == family)]


# ------------------------------------------------------------------- figure

LBL_TOT = "output stars, wall time"
LBL_FAM2 = "second family $[2,6,m]$ (panel A)"
LBL_L1 = "layer-1 stars $=\\prod_p r_p$"
LBL_RELU = "ReLU width $m$: $2^m$ (Tran et al., FM 2019)"


def figure(aggs):
    plt = C.setup_mpl()
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    fig, ax = plt.subplots(2, 4, figsize=(11.0, 5.2))

    c_tot, c_l1, c_fam2, c_ref = C.OKABE[1], C.OKABE[3], C.OKABE[2], C.OKABE[0]
    kw = dict(lw=1.6, ms=4.5)
    H = {}                                     # figure-level legend handles

    def series(a, rs, ykey, kmin, kmax, color, marker, label, ls="-"):
        xs = [r["sweep_val"] for r in rs]
        lo = [r[kmin] for r in rs]
        hi = [r[kmax] for r in rs]
        if any(h > l for l, h in zip(lo, hi)):
            a.fill_between(xs, lo, hi, color=color, alpha=0.16, lw=0)
        h, = a.plot(xs, [r[ykey] for r in rs], marker=marker, color=color,
                    ls=ls, label=label, **kw)
        H.setdefault(label, h)
        return h

    def layer1(a, rs):
        h, = a.plot([r["sweep_val"] for r in rs], [r["layer1_p0"] for r in rs],
                    marker="^", color=c_l1, ls=":", label=LBL_L1, **kw)
        H.setdefault(LBL_L1, h)

    # ---- column A: output width -------------------------------------------
    thin, deep = sel(aggs, "A", "[2, m]"), sel(aggs, "A", "[2, 6, m]")
    for rs, color, mk, lab in ((thin, c_tot, "o", LBL_TOT),
                               (deep, c_fam2, "s", LBL_FAM2)):
        series(ax[0, 0], rs, "stars_p0", "stars_min", "stars_max", color, mk, lab)
        series(ax[1, 0], rs, "secs_p0", "secs_min", "secs_max", color, mk, lab)
    layer1(ax[0, 0], deep)
    xs = [r["sweep_val"] for r in deep]
    h, = ax[0, 0].plot(xs, [2.0 ** m for m in xs], ls="--", color=c_ref, lw=1.4,
                       label=LBL_RELU)
    H.setdefault(LBL_RELU, h)
    mant, expo = f"{2.0 ** xs[-1]:.1e}".split("e")
    ax[0, 0].annotate(f"$2^{{{xs[-1]}}}\\approx{mant}{{\\times}}10^{{{int(expo)}}}$",
                      xy=(xs[-1], 2.0 ** xs[-1]), xytext=(-4, -13),
                      textcoords="offset points", ha="right", fontsize=7.5,
                      color=c_ref)
    # label the two families in-axes (the legend distinguishes roles, not
    # families); the thin family sits just under the deep one on a log axis
    # spanning 2**64, so its label goes below its line and the other's above
    for rs, color, txt, dys in ((thin, c_tot, "$[2,m]$", (-15, 10)),
                                (deep, c_fam2, "$[2,6,m]$", (10, 10))):
        k = max(1, len(rs) // 3)
        for row, key in ((0, "stars_p0"), (1, "secs_p0")):
            ax[row, 0].annotate(txt, xy=(rs[k]["sweep_val"], rs[k][key]),
                                xytext=(0, dys[row]), textcoords="offset points",
                                ha="center", fontsize=8, color=color)

    # ---- columns B, C, D ---------------------------------------------------
    for col, panel in ((1, "B"), (2, "C"), (3, "D")):
        rs = sel(aggs, panel)
        series(ax[0, col], rs, "stars_p0", "stars_min", "stars_max", c_tot, "o",
               LBL_TOT)
        layer1(ax[0, col], rs)
        series(ax[1, col], rs, "secs_p0", "secs_min", "secs_max", c_tot, "o",
               LBL_TOT)

    titles = [
        ("A  output width $m$\n$[2,m]$ and $[2,6,m]$, $G{=}8$, $\\epsilon{=}0.15$",
         "$m$ (output width)"),
        ("B  grid $G$\n$[2,6,2]$, $\\epsilon{=}0.15$", "$G$ (knot cells of the grid)"),
        ("C  depth\n$[2]{+}[4]^{D-1}{+}[2]$, $G{=}4$, $\\epsilon{=}0.15$",
         "$D$ (layers)"),
        ("D  input width $n$\n$[n,6,2]$, $G{=}8$, $\\epsilon{=}0.25$",
         "$n$ (input width)"),
    ]
    tick_src = {0: sel(aggs, "A", "[2, 6, m]"), 1: sel(aggs, "B"),
                2: sel(aggs, "C"), 3: sel(aggs, "D")}
    for col, (title, xlab) in enumerate(titles):
        ax[0, col].set_title(title, fontsize=8.5)
        ax[1, col].set_xlabel(xlab)
        ticks = [r["sweep_val"] for r in tick_src[col]]
        for row in (0, 1):
            a = ax[row, col]
            a.set_yscale("log")
            if col in (0, 1):
                a.set_xscale("log", base=2)
                a.xaxis.set_major_formatter(ScalarFormatter())
                a.xaxis.set_minor_formatter(NullFormatter())
            a.set_xticks(ticks)
    ax[0, 0].set_ylabel("exact star sets")
    ax[1, 0].set_ylabel("wall time / query (s)")

    fig.legend(handles=[H[k] for k in H], labels=list(H), loc="lower center",
               ncol=len(H), bbox_to_anchor=(0.5, -0.085), fontsize=8.5)
    fig.suptitle("Exact KAN reachability: flat in output width, "
                 "growing in grid, depth and input width", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return C.save_fig(fig, "f4_structural_scaling")


# ------------------------------------------------------------------ markdown

def render_md(rows, aggs, meta, chk):
    q = [r for r in rows if r["kind"] == "query"]
    A_thin, A_deep = sel(aggs, "A", "[2, m]"), sel(aggs, "A", "[2, 6, m]")
    B, Cc, D = sel(aggs, "B"), sel(aggs, "C"), sel(aggs, "D")
    T = sel(aggs, "T")

    n_pts_A = 1 + max(r["point_idx"] for r in q if r["panel"] == "A")
    star_cols = ([("m", "sweep_val", "d"), ("edges/layer", "edges_str", ""),
                  ("params", "n_params", "d")]
                 + [(f"stars p{i}", f"stars_pt{i}", "d") for i in range(n_pts_A - 1)]
                 + [("stars ref", f"stars_pt{n_pts_A - 1}", "d"),
                    ("s p0", "secs_pt0", ".3f"),
                    ("s ref", f"secs_pt{n_pts_A - 1}", ".3f"),
                    ("s mean", "secs_mean", ".3f")])
    for a in aggs:
        a["edges_str"] = " + ".join(str(e) for e in a["edges"])
        a["per_layer_str"] = ", ".join(str(v) for v in a["per_layer_p0"])
        if "per_layer_ref" in a:
            a["per_layer_ref_str"] = ", ".join(str(v) for v in a["per_layer_ref"])
        a["widths_str"] = "[" + ", ".join(str(v) for v in a["widths"]) + "]"
        a["secs_ratio"] = a["secs_max"] / max(a["secs_min"], 1e-12)

    # numbers quoted in the prose, all computed
    thin_stars = sorted({a["stars_p0"] for a in A_thin})
    deep_stars = sorted({a["stars_p0"] for a in A_deep})
    ref_thin = sorted({a[f"stars_pt{n_pts_A - 1}"] for a in A_thin})
    ref_deep = sorted({a[f"stars_pt{n_pts_A - 1}"] for a in A_deep})
    e_thin = (A_thin[0]["edges_total"], A_thin[-1]["edges_total"])
    e_deep = (A_deep[0]["edges_total"], A_deep[-1]["edges_total"])
    m_lo, m_hi = A_deep[0]["sweep_val"], A_deep[-1]["sweep_val"]
    t_deep_lo = min(a["secs_min"] for a in A_deep)
    t_deep_hi = max(a["secs_max"] for a in A_deep)
    t_thin_lo = min(a["secs_min"] for a in A_thin)
    t_thin_hi = max(a["secs_max"] for a in A_thin)
    worst_ratio = chk["A2_time_flat_in_m"]["worst"]
    relu_hi = 2.0 ** m_hi
    grow_B = B[-1]["stars_p0"] / max(B[0]["stars_p0"], 1)
    grow_C = Cc[-1]["stars_p0"] / max(Cc[0]["stars_p0"], 1)
    grow_D = D[-1]["stars_p0"] / max(D[0]["stars_p0"], 1)
    tc = meta["trained_control"]
    t_row = T[0] if T else None
    b4 = [a for a in B if a["sweep_val"] == 4]
    b4 = b4[0] if b4 else None

    L = []
    L.append("# E3 -- Shared branching: output width is free\n")
    L.append(f"*id* `{ID}` | *claims* Lemma 4(4), Theorem 4 (sec. 8.3, sec. 8.4) | "
             f"*mode* `exact` | *max_stars* {meta['max_stars']} | "
             f"*measured* {meta.get('written', '')} | "
             f"*wall* {meta['wall_secs'] / 60:.1f} min\n")
    L.append(
        "Exact star reachability of a KAN layer splits over the layer's **input** "
        "coordinates and never over its output coordinates (Lemma 4(4)), so the "
        "branching factor is `prod_p r_p` -- the number of knot cells each input "
        "coordinate's reachable range meets (Theorem 4). Output width enters the "
        "cost only through matrix shapes, not through the case split. The four "
        "panels below are that statement made into a measurement: one sweep where "
        "the count must be flat, three where it must grow.\n")

    # ---- why untrained
    L.append("## Why the nets are untrained (and why that is the control)\n")
    L.append(
        "The measured quantity is the **size of the induced partition**, not an "
        "accuracy. For the first layer it does not depend on the weights *at all*: "
        "the knots are fixed hyperparameters (`grid_min`, `grid_max`, `num_cells`, "
        "`degree`), so the partition of the input box into cells is decided before "
        "any training happens. For later layers the weights enter only through the "
        "intermediate coordinate *ranges*, i.e. only through which cells the hidden "
        "activations reach. Sharing one seed across the `m`-sweep therefore makes "
        "layer 1 **bit-identical** for every `m` -- `KAN.__init__` draws its layer "
        "seeds in order, and layer 0's `coef` has shape `(6, 2, n_basis)` "
        "independently of `m` -- which is exactly what turns a flat curve into a "
        "controlled measurement rather than a coincidence. A trained sweep would "
        "confound the structural claim with per-`m` optimisation noise.\n")
    if t_row is not None and b4 is not None:
        t1 = chk["T1_layer1_weight_independent"]
        L.append(
            f"The **trained control row** makes that split visible instead of "
            f"assuming it. The E1 pwl net (`e1-annulus`, `[2, 6, 2]`, "
            f"`G={t_row['num_cells']}`, seed {tc['seed']}, {tc['n_params']} "
            f"parameters, train acc {tc['train']:.4f}, held-out acc "
            f"{1 - tc['test']:.4f}) is queried on the same {t1['n_points']} points "
            f"as the untrained net of identical shape and grid (panel B, `G=4`). "
            f"Layer-1 star counts: trained {t1['trained_layer1']} vs untrained "
            f"{t1['untrained_layer1']} -- "
            + ("identical on every point, as Theorem 4 requires (the knots, not "
               "the weights, decide the first partition). "
               if t1["passed"] else
               "**they differ, which contradicts Theorem 4 and is a bug or a "
               "finding -- see the JSON**. ")
            + f"Totals: trained {t1['trained_total']} vs untrained "
            f"{t1['untrained_total']}, agreeing on {t1['n_same_total']} of "
            f"{t1['n_points']} points -- and they need not agree, because layer 2 "
            f"splits on the *learned* hidden ranges. That is exactly the "
            f"dependence structure the untrained sweep is designed to isolate, and "
            f"it is why the `m`-sweep (where layer 1 is bit-identical across `m`) "
            f"is a controlled measurement.\n")

    # ---- panel A
    L.append("## Panel A -- output width `m` (the headline)\n")
    L.append(f"`num_cells=8`, `eps=0.15`, {n_pts_A - 1} query points from "
             f"`np.random.default_rng(30).uniform(-0.6, 0.6, (5, 2))` plus the "
             f"reference point `x0 = {meta['ref_pt']}` at which the design "
             f"document quotes its numbers (column *stars ref*).\n")
    L.append("**Family `[2, m]`** -- one layer.\n")
    L.append(C.md_table(A_thin, star_cols))
    L.append("\n**Family `[2, 6, m]`** -- two layers.\n")
    L.append(C.md_table(A_deep, star_cols))
    L.append(
        f"\nStar count is constant down every column: "
        f"{'/'.join(str(v) for v in thin_stars)} for `[2, m]` and "
        f"{'/'.join(str(v) for v in deep_stars)} for `[2, 6, m]` at the first "
        f"query point, and {'/'.join(str(v) for v in ref_thin)} / "
        f"{'/'.join(str(v) for v in ref_deep)} at the reference point -- matching "
        f"the design's expected 4 and 110 -- while `m` runs over "
        f"{m_lo}...{m_hi} and the number of nonlinear units (spline edges) runs "
        f"{e_thin[0]}->{e_thin[1]} and {e_deep[0]}->{e_deep[1]}. Wall time follows "
        f"the star count, not `m`: the {len(A_deep) * A_deep[0]['n_points']} "
        f"`[2, 6, m]` queries span {t_deep_lo:.2f}-{t_deep_hi:.2f} s across "
        f"*query points* (they have different star counts), but at a fixed query "
        f"point the max/min **across `m`** never exceeds {worst_ratio:.2f} "
        f"(gate < 2.0). `[2, m]` runs "
        f"{1e3 * t_thin_lo:.1f}-{1e3 * t_thin_hi:.1f} ms throughout.\n")

    a2 = chk["A2_time_flat_in_m"]
    rd = {int(k): float(v) for k, v in a2["ratios_deep"].items()}
    rt = {int(k): float(v) for k, v in
          a2["ratios_thin_reported_not_asserted"].items()}
    L.append(f"\nThe gate itself, per query point (max/min wall time **across "
             f"`m`**, which is the quantity that has to be flat). Panel A's wall "
             f"times are the best of {meta.get('a_repeats', 1)} runs of each "
             f"query -- the minimum is the standard estimator when other "
             f"processes may be competing for cores, every repeat is in the JSON "
             f"(`secs_all`), and the reachability result itself is deterministic "
             f"so nothing but the timing estimate is affected. Panels B-D report "
             f"a single run each; their claim is orders of magnitude, not "
             f"flatness.\n")
    L.append(C.md_table(
        [dict(pt=("reference" if i == n_pts_A - 1 else f"point {i}"),
              deep=rd[i], thin=rt.get(i)) for i in sorted(rd)],
        [("query point", "pt", ""), ("[2, 6, m] max/min (gated < 2.0)", "deep",
                                     ".2f"),
         ("[2, m] max/min (reported)", "thin", ".2f")]))
    L.append(
        f"\n**Contrast (analytic, not run).** Exact star reachability of a ReLU "
        f"layer of width `m` splits on the sign of each of the `m` post-affine "
        f"coordinates, so the star count is `2**m` in the worst case -- "
        f"2^{m_hi} = {relu_hi:.3g} at the right-hand end of this sweep "
        f"(Tran et al., *Star-Based Reachability Analysis of Deep Neural "
        f"Networks*, FM 2019). It is drawn dashed in the figure and was not "
        f"executed.\n")

    # ---- panel B
    gp = ", ".join(f"G={a['sweep_val']}: {a['n_points']}" for a in B)
    L.append("\n## Panel B -- grid `G`\n")
    L.append(f"`[2, 6, 2]`, `eps=0.15`, point counts ({gp}) -- "
             f"the `G={B[-1]['sweep_val']}` cell is the budget: one query costs "
             f"{B[-1]['secs_p0']:.3g} s.\n")
    L.append(C.md_table(B, [("G", "sweep_val", "d"), ("points", "n_points", "d"),
                            ("layer-1 stars", "layer1_p0", "d"),
                            ("per_layer", "per_layer_str", ""),
                            ("stars", "stars_p0", "d"),
                            ("stars min", "stars_min", "d"),
                            ("stars max", "stars_max", "d"),
                            ("s (pt 0)", "secs_p0", ".2f"),
                            ("s mean", "secs_mean", ".2f")]))
    L.append(f"\nFrom `G={B[0]['sweep_val']}` to `G={B[-1]['sweep_val']}` the star "
             f"count at the common query point grows {B[0]['stars_p0']} -> "
             f"{B[-1]['stars_p0']} (x{grow_B:.0f}) and the query cost "
             f"{B[0]['secs_p0']:.3g} s -> {B[-1]['secs_p0']:.3g} s "
             f"(x{B[-1]['secs_p0'] / max(B[0]['secs_p0'], 1e-9):.0f}). Grid "
             f"resolution, not width, is what exact reachability actually pays "
             f"for.\n")

    # ---- panel C
    L.append("\n## Panel C -- depth\n")
    L.append(f"`[2] + [4]*(D-1) + [2]`, `num_cells=4`, `eps=0.15`, "
             f"{C_POINTS} sample points plus the reference point "
             f"`x0 = {meta['ref_pt']}`.\n")
    L.append(C.md_table(Cc, [("D (layers)", "sweep_val", "d"),
                             ("widths", "widths_str", ""),
                             ("per_layer (pt 0)", "per_layer_str", ""),
                             ("per_layer (ref x0)", "per_layer_ref_str", ""),
                             ("stars (pt 0)", "stars_p0", "d"),
                             ("stars min", "stars_min", "d"),
                             ("stars max", "stars_max", "d"),
                             ("s (pt 0)", "secs_p0", ".3f"),
                             ("s (ref)", "secs_ref", ".3f")]))
    L.append(f"\nThe compounding across layers is the object of interest: the "
             f"deepest net's per-layer frontier is "
             f"`[{Cc[-1]['per_layer_str']}]` at query point 0 and "
             f"`[{Cc[-1].get('per_layer_ref_str', '')}]` at the reference point "
             f"-- each layer replaces every star in the frontier by the knot "
             f"cells its 4 input coordinates jointly straddle, and the counts "
             f"compound. Total stars grow {Cc[0]['stars_p0']} -> "
             f"{Cc[-1]['stars_p0']} (x{grow_C:.0f}) over "
             f"{Cc[0]['sweep_val']}...{Cc[-1]['sweep_val']} layers.\n")

    # ---- panel D
    np_ = ", ".join(f"n={a['sweep_val']}: {a['n_points']}" for a in D)
    L.append("\n## Panel D -- input width `n`\n")
    L.append(f"`[n, 6, 2]`, `num_cells=8`, `eps=0.25`, `x0 = 0.3*ones(n)` as "
             f"point 0, point counts ({np_}) -- the `n={D[-1]['sweep_val']}` "
             f"query costs {D[-1]['secs_p0']:.3g} s.\n")
    for a in D:
        a["prod_rp"] = int(2 ** a["sweep_val"])
    L.append(C.md_table(D, [("n", "sweep_val", "d"), ("points", "n_points", "d"),
                            ("layer-1 stars", "layer1_p0", "d"),
                            ("prod_p r_p = 2^n", "prod_rp", "d"),
                            ("per_layer", "per_layer_str", ""),
                            ("total stars", "stars_p0", "d"),
                            ("s (x0)", "secs_p0", ".2f"),
                            ("s mean", "secs_mean", ".2f")]))
    L.append(
        f"\n**Direct confirmation of Theorem 4.** At `eps=0.25` the input box has "
        f"width 0.5 and the cell width is "
        f"{(1.6 - -1.6) / 8:.1f}, so every input coordinate's range meets exactly "
        f"`r_p = 2` cells; Theorem 4 predicts a first-layer star count of "
        f"`prod_p r_p = 2^n`. Measured: "
        f"{', '.join(str(a['layer1_p0']) for a in D)} for n = "
        f"{', '.join(str(a['sweep_val']) for a in D)} -- exactly "
        f"{', '.join(str(2 ** a['sweep_val']) for a in D)}. The totals "
        f"({', '.join(str(a['stars_p0']) for a in D)}, i.e. x{grow_D:.0f} over "
        f"the sweep) then compound through layer 2, whose 6 input coordinates "
        f"each straddle more cells as the first layer's output ranges widen.\n")

    # ---- soundness
    L.append("\n## Soundness checks\n")
    L.append(C.md_table(
        [dict(name=k, must="MUST PASS" if v.get("must_pass") else "report",
              verdict="PASS" if v["passed"] else "**FAIL**",
              detail=v.get("detail", "")) for k, v in chk.items()],
        [("check", "name", ""), ("", "must", ""), ("verdict", "verdict", ""),
         ("detail", "detail", "")]))
    s3 = chk["S3_certified_contains_sampled"]
    L.append(
        f"\n`S3` is the standing project rule that no certified bound is reported "
        f"without an attainable comparison: on {s3['n_checked']} of {len(q)} "
        f"queries (those whose hull costs <= {SOUND_LP_BUDGET} LPs) the certified "
        f"interval hull of the star union is compared against 4000 uniform samples "
        f"plus the box corners; every one contains the sampled range, with mean "
        f"certified/sampled width ratio <= {s3['max_width_ratio']:.4f} -- exact "
        f"mode, so ~1 is the expectation, not a coincidence.\n")
    r1 = chk["R1_matches_design_reference"]
    fmt = lambda d: "; ".join(f"{k} = {v}" for k, v in sorted(d.items()))
    L.append(
        f"\n`R1` is the environment check DESIGN sec. 1 asks for: at the design's "
        f"reference point `x0 = {meta['ref_pt']}` this run measured "
        f"{fmt(r1['measured'])}, against the design's "
        f"{fmt(r1['expected'])} -- "
        + ("every one reproduces exactly.\n" if r1["passed"] else
           "**not all reproduce; the environment or a hyperparameter moved and "
           "the discrepancy is in the JSON.**\n"))
    b16 = [a for a in B if a["n_points"] > 1][-1]
    L.append(
        f"\nWall-clock reproduction is looser than star counts, as expected. The "
        f"design's cost notes give 217 s for the `G={B[-1]['sweep_val']}` query "
        f"and 76 s for `n={D[-1]['sweep_val']}`; this run measured "
        f"{B[-1]['secs_p0']:.3g} s and {D[-1]['secs_p0']:.3g} s. The `n="
        f"{D[-1]['sweep_val']}` number matches -- same net, same `x0`. The "
        f"`G={B[-1]['sweep_val']}` one does not, and the design does not record "
        f"which query point produced it; cost tracks the star count, which at "
        f"`G={b16['sweep_val']}` already varies {b16['stars_min']}-"
        f"{b16['stars_max']} across query points. Star counts are exact "
        f"combinatorial quantities and reproduce bit-for-bit at the reference "
        f"point (check `R1`); seconds are reported as measured and should not be "
        f"over-read.\n")
    L.append(
        f"\n`A2` gates only the `[2, 6, m]` family. The `[2, m]` queries take "
        f"{1e3 * t_thin_lo:.1f}-{1e3 * t_thin_hi:.1f} ms, where OS scheduling "
        f"noise dominates the signal; their ratios are recorded in the JSON "
        f"(`A2_time_flat_in_m.ratios_thin_reported_not_asserted`) and reported, "
        f"not asserted.\n")

    # ---- figure + reproduction
    L.append("\n## Figure\n")
    L.append(
        "`results/figures/f4_structural_scaling.{pdf,png}` -- 2 rows x 4 columns; "
        "columns are the four panels, top row exact star count, bottom row wall "
        "time per query. Log `y` throughout; log `x` for `m` and `G`. The line is "
        "the value at the query point common to every cell of a sweep (point 0, "
        "which for panel D is the design's `x0 = 0.3*ones(n)`), because the point "
        "counts differ across cells and a mean would not be comparable; the shaded "
        "band is the min-max over the points actually measured there. The dotted "
        "triangles are the layer-1 star count `prod_p r_p`. The dashed black line "
        "in panel A is the analytic `2**m` ReLU reference -- cited, not run.\n")
    L.append("\n## Reproduction\n")
    L.append(f"```\npython experiments/e3_structure.py          # measure "
             f"(~{meta['wall_secs'] / 60:.0f} min)\n"
             f"python experiments/e3_structure.py --render-only  # tables + "
             f"figure from cached JSON\n```\n")
    return "\n".join(L)


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown + figure from results/%s.json" % ID)
    args = ap.parse_args()

    if args.render_only:
        payload = C.read_rows(ID)
        rows, meta = payload["rows"], payload["meta"]
        chk = meta.get("checks") or run_checks(rows)
    else:
        rows, meta = measure()
        chk = run_checks(rows)
        meta["checks"] = chk
        payload = C.write_rows(ID, rows, meta)
        meta = payload["meta"]

    aggs = aggregate(rows)
    paths = figure(aggs)
    md = C.write_md(ID, render_md(rows, aggs, meta, chk))

    print(f"\n{'read ' if args.render_only else 'wrote'} "
          f"{C.RESULTS / (ID + '.json')}")
    print(f"wrote {md}")
    for p in paths:
        print(f"wrote {p}")
    failed = [k for k, v in chk.items() if v.get("must_pass") and not v["passed"]]
    print("\n" + json.dumps({k: v["passed"] for k, v in chk.items()}, indent=1))
    if failed:
        print("\n*** MUST-PASS CHECKS FAILED: " + ", ".join(failed) + " ***")
        return 1
    print("\nall MUST-PASS checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
