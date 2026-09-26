"""Appendix figure (\\label{fig:app-barrier}): the Lie-derivative condition on
the CS1 pendulum barriers, leaf by leaf.

Benchmark: CS1, the KAN4CBC inverted pendulum (Ex. 1), barrier B_net and
controller u_net both [2, 5, 1] KANs, retrained in both regimes; property:
the barrier derivative condition L_f B <= 0 on the zero level set
{B_net = 0}, discharged by the interval test of Proposition prop:lie on the
band cover (16 x 16 boxes over X = [-pi/4, pi/4]^2; the band boxes are those
whose certified B_net range contains 0; a band box that fails is split 2 x 2
and retried).  Drawn at the ICLR text width (5.5 in) and included at
width=\\textwidth, so fonts print at their nominal size (7.0 pt titles and
labels, 6.5 pt ticks, keys and annotations).

  (a) DEGREE 3 + SiLU barrier, hybrid mode: the 292 terminal leaves of the
      depth-3 refinement of its 34 band boxes (e11c_lie_deep node rows,
      variant nat, the run quoted in Appendix app:lie-results).  The 112
      PROVED leaves are filled by their certified sup L_f B (all <= 0; the
      arrow marks the largest, -8.7e-5); the 180 OFF_BAND leaves (certified
      B_net range excludes 0) are grey; the 34 band boxes are outlined;
      B_net = 0 is the contour of E11's 121 x 121 grid of the same network
      (asserted, in (a) and (b): the drawn contour stays inside the band
      boxes and never enters an off-band leaf, so it cannot contradict the
      certificate).
  (b) DEGREE 1 (no base) barrier, exact mode: the 248 terminal leaves of the
      depth-2 refinement of its 32 band boxes (e11_lie leaf rows arm=pwl):
      63 PROVED, 146 OFF_BAND and 39 FAILED leaves (certified sup L_f B > 0,
      filled by that bound on the same scale).  The 8 FAILED leaves in which
      a point of {B_net = 0} (located by bisection between sampled points of
      opposite B sign) has L_f B > 0 (largest: +0.312) are outlined in ink.
      A negative result: no refinement removes a violation attained on the
      level set.
  (c) band boxes discharged (every terminal leaf PROVED or OFF_BAND) against
      the refinement depth: degree 3 reaches 27/34 at depth 2 and 34/34 at
      depth 3; degree 1 reaches 14/32 at depth 2, where its run stops.  The
      two series are offset by +-DODGE/2 in depth so that their equal depth-0
      values (1/34, 1/32) both show.
  (d) per band leaf of the final trees of (a) and (b) (PROVED and FAILED
      leaves): certified sup L_f B (symmetric-log axis, linear within +-0.01)
      against the largest L_f B at the 200 sampled points of the leaf (points
      anywhere in the leaf, not only on the level set); every certified bound
      lies above its sampled maximum (soundness, asserted), i.e. above the
      dashed curve y = x; the shaded half-plane y <= 0 is proved, and ink
      squares mark the 8 violating leaves of (b).

A banner under the key names the benchmark, the networks and the property;
each panel title names the case study and regime (ink) over the mode and
result (grey), as in the other appendix figures.  Checked on every run: no
two text boxes overlap, all text lies inside the figure, and the (b)
subtitle ends >= 0.25 in before the (c) column.

Member colours and markers are Figure 2's (hybrid pink, exact yellow with an
ink edge and a dashed ink line, as in its panel (f)); the leaf fills are a
binned diverging scale around 0 anchored on Figure 2's verdict hues (green:
the proved side, vermillion: not proved), checked on every run to stay
distinguishable under simulated colour-vision deficiency (check_palette).

Reads ONLY results/e11_lie.json, results/e11c_lie_deep.json,
results/e5_cs1_pendulum.json (the net rows, to check that the three
experiments verify the same networks) and benchmarks/index.json (widths).
Nothing is re-verified or recomputed beyond counting and max/min.
Writes results/figures/app_barrier.{pdf,png} and
results/figures/app_barrier_data.json (every plotted value with its source
file, row filter and field).

Usage: python experiments/fig_app_barrier.py [--hires PATH]
(--hires also writes a 600 dpi PNG to PATH for inspection.)
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_data as D  # noqa: E402
from s6_data import C_EXACT, C_FAL, C_ROB, C_STAR, INK, MUT  # noqa: E402

OUT = D.RESULTS / "figures"
STEM = "app_barrier"

W_IN, H_IN = 5.5, 3.02
FS, FS_TICK, FS_SMALL = 7.0, 6.5, 6.5

PROV = D.Prov()

# map window (raw units): the band covers of both barriers span
# x1 in [-0.295, 0.295], x2 in [-0.589, 0.589] (asserted in main)
XW, YW = 0.345, 0.64
MAP_SCALE = 1.50                   # inches per raw unit in (a) and (b)

# binned diverging scale for the certified sup L_f B of a leaf, symmetric
# about 0: three green steps on the proved side (<= 0) and three vermillion
# steps on the other, anchored on Figure 2's verdict hues (the middle steps
# are exactly Robust green and Falsified vermillion).  The outer proved steps
# lean slightly towards blue and the not-proved steps are spread in
# lightness, so that in normal vision and under simulated deuteranopia,
# protanopia and tritanopia (Machado et al. 2009, full severity) EVERY pair of
# the seven fills (six steps and the off-band grey) is >= 10.5 apart in
# 100 x OKLab distance (the two anchors: 11.0, as in Figure 2); asserted by
# check_palette.  In particular the proved and not-proved steps of equal
# magnitude stay apart (a symmetric-lightness scale put < -0.1 and >= 0.1
# only 7.4 apart under protanopia).
EDGES = [-0.1, -0.01, 0.0, 0.01, 0.1]


def _mix(c, other, t):
    a, b = np.array(to_rgb(c)), np.array(to_rgb(other))
    return tuple((1 - t) * a + t * b)


C_BLUE = D.C_IBP                              # only as a tint, never a fill
C_UNDER = _mix(_mix(C_ROB, C_BLUE, 0.50), "black", 0.35)      # < -0.1
C_BINS = [C_ROB,                                              # [-0.1, -0.01)
          _mix(_mix(C_ROB, C_BLUE, 0.40), "white", 0.60),     # [-0.01, 0)
          _mix(C_FAL, "white", 0.50),                         # [0, 0.01)
          C_FAL]                                              # [0.01, 0.1)
C_OVER = _mix(C_FAL, "black", 0.30)                           # >= 0.1
CMAP = ListedColormap(C_BINS)
CMAP.set_under(C_UNDER)
CMAP.set_over(C_OVER)
NORM = BoundaryNorm(EDGES, CMAP.N)
C_OFF = "#efefef"                             # OFF_BAND leaf
C_ROOT = "#8a8a8a"                            # band-box outline

# Machado, Oliveira & Fernandes (2009) dichromacy matrices (severity 1.0),
# applied to linear sRGB
CVD = {"deuteranopia": [[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]],
       "protanopia": [[0.152286, 1.052583, -0.204868],
                      [0.114503, 0.786281, 0.099216],
                      [-0.003882, -0.048116, 1.051998]],
       "tritanopia": [[1.255528, -0.076749, -0.178779],
                      [-0.078411, 0.930809, 0.147602],
                      [0.004733, 0.691367, 0.303900]]}
DE_MIN = 10.5          # every pair of fills, under every simulation


def _oklab(rgb, cvd=None):
    c = np.array(to_rgb(rgb))
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    if cvd is not None:
        lin = np.clip(np.array(CVD[cvd]) @ lin, 0.0, 1.0)
    lms = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                            [0.2119034982, 0.6806995451, 0.1073969566],
                            [0.0883024619, 0.2817188376, 0.6299787005]]) @ lin)
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                     [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ lms


def check_palette():
    """Every pair of the seven leaf fills (six bins and the off-band grey)
    is >= DE_MIN apart (100 x OKLab distance) in normal vision and under each
    simulated dichromacy."""
    fills = dict(zip(["< -0.1", "[-0.1, -0.01)", "[-0.01, 0)", "[0, 0.01)",
                      "[0.01, 0.1)", ">= 0.1", "off band"],
                     [C_UNDER] + C_BINS + [C_OVER, C_OFF]))
    names = list(fills)
    worst = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = min(100 * np.linalg.norm(_oklab(fills[a], m) - _oklab(fills[b], m))
                    for m in [None] + list(CVD))
            assert d >= DE_MIN, (a, b, d)
            worst[f"{a} | {b}"] = round(float(d), 1)
    return dict(min_dE=min(worst.values()), rule=f">= {DE_MIN} for every pair, "
                "normal vision and Machado et al. (2009) deuteranopia, "
                "protanopia, tritanopia, 100 x OKLab distance", closest_pairs=dict(sorted(worst.items(),
                                                        key=lambda t: t[1])[:6]))


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_SMALL,
        "axes.linewidth": 0.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "axes.labelpad": 1.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False,
        "hatch.linewidth": 0.5, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 200, "figure.dpi": 100,
    })


def ax_at(fig, x0, y0, w, h):
    """Axes at (x0, y0, w, h) given in inches from the lower-left corner."""
    return fig.add_axes([x0 / W_IN, y0 / H_IN, w / W_IN, h / H_IN])


# ------------------------------------------------------------------ data

def check_nets():
    """E5, E11 and E11c verify the same barrier and controller networks."""
    keys = ("seed", "test", "raw_test", "mu", "sd", "params")
    for case in ("cs1-barrier", "cs1-ctrl"):
        n5 = D.one("e5_cs1_pendulum", kind="net", case=case, arm="cubic")
        n11 = D.one("e11_lie", kind="net", case=case, arm="cubic")
        n11c = D.one("e11c_lie_deep", kind="net", case=case, arm="cubic")
        assert all(n5[k] == n11[k] == n11c[k] for k in keys), case
        assert n11c["matches_e11_record"] and n11c["sha_matches_npz"], case
        p5 = D.one("e5_cs1_pendulum", kind="net", case=case, arm="pwl")
        p11 = D.one("e11_lie", kind="net", case=case, arm="pwl")
        assert all(p5[k] == p11[k] for k in keys), case
    # the widths and parameter counts of the release (Table B.1)
    idx = {i["name"]: i for i in D.bench_index()["instances"]}
    for arm in ("cubic", "pwl"):
        for case in ("cs1-barrier", "cs1-ctrl"):
            it = idx[f"{case}-{arm}"]
            assert it["widths"] == [2, 5, 1], it
            assert it["params"] == D.one("e11_lie", kind="net", case=case,
                                         arm=arm)["params"], it
    PROV.put("nets", dict(widths=[2, 5, 1], params=dict(cubic=135, pwl=255)),
             "benchmarks/index.json instances cs1-{barrier,ctrl}-{cubic,pwl}",
             field="widths, params",
             net_check="e5_cs1_pendulum / e11_lie / e11c_lie_deep net rows equal "
                       "on " + ",".join(keys) + " (cubic); e5 / e11 equal (pwl)")


def grid(arm):
    g = D.one("e11_lie", kind="grid", arm=arm)
    x = np.array([float(t) for t in g["x"].split()])
    Z = np.array([[float(t) for t in row.split()] for row in g["z"]])
    assert Z.shape == (len(x), len(x)) and g["encoding"].startswith("z[i] = row x1")
    PROV.put(f"{arm}/B_grid", dict(n=len(x), encoding=g["encoding"]),
             D.filt_str("e11_lie", kind="grid", arm=arm), field="x, z",
             drawn_as="the contour B_net = 0")
    return x, Z


def data_cubic():
    """(a): E11c, variant nat, the degree-3 + SiLU barrier in hybrid mode."""
    c = D.one("e11c_lie_deep", kind="agg", variant="nat")
    assert c["discharged"] is True and c["n_failed"] == 0 and c["n_unresolved"] == 0
    nodes = D.rows("e11c_lie_deep", kind="node")
    assert len(nodes) == c["n_nodes"]
    roots = [r for r in nodes if r["depth"] == 0]
    term = [r for r in nodes if r["status_nat"] in ("PROVED", "OFF_BAND")]
    proved = [r for r in term if r["status_nat"] == "PROVED"]
    off = [r for r in term if r["status_nat"] == "OFF_BAND"]
    assert not [r for r in nodes if r["status_nat"] in ("FAILED", "UNRESOLVED")]
    assert len(roots) == c["n_band"] and len(term) == c["n_terminal"]
    assert len(proved) == c["n_proved"] and len(off) == c["n_off_band"]
    assert all(r["band"] and r["L_hi"] <= 0.0 for r in proved)
    assert all(not r["band"] and (r["b_lo"] > 0.0 or r["b_hi"] < 0.0) for r in off)
    # the terminal leaves tile their band box exactly (areas add up)
    for rt in roots:
        a = np.prod(np.subtract(rt["x_hi"], rt["x_lo"]))
        s = sum(np.prod(np.subtract(t["x_hi"], t["x_lo"])) for t in term
                if t["root"] == rt["root"])
        assert abs(a - s) <= 1e-12 * a, rt["root"]
    worst = max(proved, key=lambda r: r["L_hi"])
    assert worst["L_hi"] == c["worst_sup_L"] and worst["root"] == c["worst_root"]
    # the roots are E11's cubic band boxes
    e11_band = {r["idx"]: r for r in D.rows("e11_lie", kind="grid_box",
                                             arm="cubic", band=True)}
    assert {r["root"] for r in roots} == set(e11_band)
    # level-set points: all in PROVED leaves (independent of the grid)
    ls = D.one("e11c_lie_deep", kind="levelset", tree="nat")
    assert ls["all_proved"] and ls["cover_ok"] and ls["L_ok"]
    src = D.filt_str("e11c_lie_deep", kind="node")
    PROV.put("a/leaves", dict(terminal=len(term), proved=len(proved), off_band=len(off),
                              failed=0, band_boxes=len(roots),
                              discharged=c["n_roots_discharged"],
                              depth_used=c["depth_used"], secs=c["secs"]),
             src + " status_nat in {PROVED, OFF_BAND}", reducer="count",
             agg_check="equals e11c_lie_deep agg[variant=nat] n_terminal, n_proved, "
                       "n_off_band, n_band, n_roots_discharged")
    PROV.put("a/leaf_sup_L", [dict(root=r["root"], depth=r["depth"], x_lo=r["x_lo"],
                                   x_hi=r["x_hi"], L_hi=r["L_hi"]) for r in proved],
             src + " status_nat=PROVED", field="x_lo, x_hi, L_hi",
             drawn_as="leaf fill colour (binned: edges %s)" % EDGES,
             bin_counts=bin_counts([r["L_hi"] for r in proved]))
    PROV.put("a/off_band", [dict(root=r["root"], depth=r["depth"], x_lo=r["x_lo"],
                                 x_hi=r["x_hi"]) for r in off],
             src + " status_nat=OFF_BAND", field="x_lo, x_hi", drawn_as="grey leaf")
    PROV.put("a/worst_sup_L", worst["L_hi"], src + " status_nat=PROVED", field="L_hi",
             reducer="max", root=worst["root"], depth=worst["depth"],
             x_lo=worst["x_lo"], x_hi=worst["x_hi"],
             agg_check="equals agg[variant=nat].worst_sup_L", drawn_as="arrow")
    PROV.put("a/levelset_points", dict(n=ls["n_points"], in_proved_leaf=ls["n_in_proved_leaf"]),
             D.filt_str("e11c_lie_deep", kind="levelset", tree="nat"),
             field="n_points, n_in_proved_leaf", note="not drawn (no coordinates); "
             "quoted in the caption")
    return dict(roots=roots, proved=proved, off=off, worst=worst, agg=c)


def bin_counts(vals):
    lab = ["< -0.1", "[-0.1, -0.01)", "[-0.01, 0)", "[0, 0.01)", "[0.01, 0.1)", ">= 0.1"]
    idx = np.digitize(vals, EDGES)
    return {lab[k]: int(np.sum(idx == k)) for k in range(len(lab))}


def data_pwl():
    """(b): E11, the degree-1 no-base barrier in exact mode (depth <= 2)."""
    a = D.one("e11_lie", kind="agg", arm="pwl", mode="exact")
    lv = D.rows("e11_lie", kind="leaf", arm="pwl", mode="exact")
    assert len(lv) == a["n_nodes"]
    roots = [r for r in lv if r["depth"] == 0]
    term = [r for r in lv if r["status"] != "SPLIT"]
    proved = [r for r in term if r["status"] == "PROVED"]
    off = [r for r in term if r["status"] == "OFF_BAND"]
    failed = [r for r in term if r["status"] == "FAILED"]
    assert len(term) == a["n_terminal"] and len(proved) == a["n_proved"]
    assert len(off) == a["n_off_band"] and len(failed) == a["n_failed"]
    assert len(roots) == a["n_band"]
    assert all(r["L_hi"] <= 0.0 for r in proved) and all(r["L_hi"] > 0.0 for r in failed)
    assert all(r["depth"] == 2 for r in failed)       # the depth limit of the run
    for rt in roots:
        ar = np.prod(np.subtract(rt["x_hi"], rt["x_lo"]))
        s = sum(np.prod(np.subtract(t["x_hi"], t["x_lo"])) for t in term
                if t["root"] == rt["root"])
        assert abs(ar - s) <= 1e-12 * ar, rt["root"]
    band = {r["idx"] for r in D.rows("e11_lie", kind="grid_box", arm="pwl", band=True)}
    assert {r["root"] for r in roots} == band
    viol = [r for r in failed if r.get("lvl_violation")]
    assert len(viol) == a["n_lvl_violation"] == a["n_lvl_violation_all"]
    assert all(r["lvl_L"] > 0.0 for r in viol)
    lmax = max(r["lvl_L"] for r in viol)
    assert lmax == a["lvl_L_max"]
    # every witness lies in its leaf
    for r in viol:
        assert all(r["x_lo"][i] <= r["lvl_x"][i] <= r["x_hi"][i] for i in (0, 1))
    src = D.filt_str("e11_lie", kind="leaf", arm="pwl", mode="exact")
    PROV.put("b/leaves", dict(terminal=len(term), proved=len(proved), off_band=len(off),
                              failed=len(failed), band_boxes=len(roots),
                              discharged=a["n_roots_discharged"]),
             src + " status != SPLIT", reducer="count",
             agg_check="equals e11_lie agg[arm=pwl] n_terminal, n_proved, n_off_band, "
                       "n_failed, n_band, n_roots_discharged")
    PROV.put("b/leaf_sup_L", [dict(root=r["root"], depth=r["depth"], x_lo=r["x_lo"],
                                   x_hi=r["x_hi"], L_hi=r["L_hi"], status=r["status"])
                              for r in proved + failed],
             src + " status in {PROVED, FAILED}", field="x_lo, x_hi, L_hi",
             drawn_as="leaf fill colour (binned: edges %s)" % EDGES,
             bin_counts=bin_counts([r["L_hi"] for r in proved + failed]),
             max_failed_L_hi=max(r["L_hi"] for r in failed))
    PROV.put("b/off_band", [dict(root=r["root"], depth=r["depth"], x_lo=r["x_lo"],
                                 x_hi=r["x_hi"]) for r in off],
             src + " status=OFF_BAND", field="x_lo, x_hi", drawn_as="grey leaf")
    PROV.put("b/violations", [dict(root=r["root"], node=r["node"], x_lo=r["x_lo"],
                                   x_hi=r["x_hi"], witness_x=r["lvl_x"],
                                   witness_L=r["lvl_L"], n_levelset_points=r["lvl_n"],
                                   L_hi=r["L_hi"], samp_L_max=r["samp_L_max"])
                              for r in viol],
             src + " status=FAILED, lvl_violation=true",
             field="x_lo, x_hi, lvl_x, lvl_L, lvl_n",
             drawn_as="ink outline of the leaf (panel b); ink square at "
                      "(samp_L_max, L_hi) (panel d)",
             note="lvl_x: a point of {B_net = 0} found by bisection between two "
                  "sampled points of opposite B sign in the leaf; lvl_L: L_f B "
                  "evaluated on the networks there (the largest of the lvl_n such "
                  "points evaluated in the leaf)",
             n=len(viol), n_levelset_points_total=sum(r["lvl_n"] for r in viol),
             roots=sorted({r["root"] for r in viol}))
    PROV.put("b/max_witness_L", lmax, src + " status=FAILED, lvl_violation=true",
             field="lvl_L", reducer="max", agg_check="equals agg[arm=pwl].lvl_L_max")
    assert sum(r["samp_L_max"] > 0 for r in failed) == a["n_attainable"]
    PROV.put("b/failed_sampled_positive", a["n_attainable"], src + " status=FAILED",
             field="samp_L_max", reducer="count(> 0)",
             agg_check="equals agg[arm=pwl].n_attainable")
    return dict(roots=roots, proved=proved, off=off, failed=failed, viol=viol,
                lmax=lmax, agg=a)


def by_depth(roots, term, bad):
    """Per band box, the depth at which it is discharged: the largest depth of
    its terminal leaves, provided none of them is ``bad``."""
    need = {}
    for rt in roots:
        tt = [t for t in term if t["root"] == rt["root"]]
        if any(bad(t) for t in tt):
            continue
        need[rt["root"]] = max(t["depth"] for t in tt)
    return need


def data_depth(dc, dp):
    """(c): band boxes discharged against the refinement depth."""
    need3 = by_depth(dc["roots"], dc["proved"] + dc["off"], lambda t: False)
    assert {str(k): sum(v == k for v in need3.values()) for k in set(need3.values())} \
        == dc["agg"]["roots_by_depth_needed"]
    need1 = by_depth(dp["roots"], dp["proved"] + dp["off"] + dp["failed"],
                     lambda t: t["status"] == "FAILED")
    d3 = list(range(dc["agg"]["depth_used"] + 1))
    d1 = list(range(3))                               # E11's depth limit is 2
    assert D.load("e11_lie")["meta"]["max_depth"] == 2
    cum3 = [sum(v <= d for v in need3.values()) for d in d3]
    cum1 = [sum(v <= d for v in need1.values()) for d in d1]
    # cross-checks against the owners' aggregates
    assert cum3[-1] == dc["agg"]["n_roots_discharged"] == len(dc["roots"])
    e11c3 = D.one("e11_lie", kind="agg", arm="cubic", mode="hybrid")
    assert cum3[2] == e11c3["n_roots_discharged"]      # 27 at E11's depth 2
    assert cum1[-1] == dp["agg"]["n_roots_discharged"]
    assert cum1[0] == dp["agg"]["n_proved_d0"] and cum3[0] == e11c3["n_proved_d0"]
    PROV.put("c/cubic", dict(depth=d3, discharged=cum3, of=len(dc["roots"])),
             D.filt_str("e11c_lie_deep", kind="node") + " (status_nat)",
             reducer="per band box: max depth of its terminal leaves; cumulative count",
             agg_check="equals agg[variant=nat].roots_by_depth_needed; depth 2 "
                       "equals e11_lie agg[arm=cubic].n_roots_discharged")
    PROV.put("c/pwl", dict(depth=d1, discharged=cum1, of=len(dp["roots"])),
             D.filt_str("e11_lie", kind="leaf", arm="pwl", mode="exact"),
             reducer="per band box without a FAILED leaf: max depth of its terminal "
                     "leaves; cumulative count",
             agg_check="depth 2 equals agg[arm=pwl].n_roots_discharged; "
                       "run stopped at meta.max_depth = 2")
    return dict(d3=d3, cum3=cum3, n3=len(dc["roots"]), d1=d1, cum1=cum1,
                n1=len(dp["roots"]))


def data_scatter(dc, dp):
    """(d): certified sup L_f B against the sampled maximum, per band leaf."""
    c = [(r["samp_L_max"], r["L_hi"]) for r in dc["proved"]]
    p = [(r["samp_L_max"], r["L_hi"]) for r in dp["proved"] + dp["failed"]]
    v = [(r["samp_L_max"], r["L_hi"]) for r in dp["viol"]]
    assert all(L >= s for s, L in c + p)               # sound on every leaf
    fl = dp["failed"]
    PROV.put("d/cubic", [dict(root=r["root"], depth=r["depth"], samp_L_max=r["samp_L_max"],
                              L_hi=r["L_hi"]) for r in dc["proved"]],
             D.filt_str("e11c_lie_deep", kind="node") + " status_nat=PROVED",
             field="samp_L_max (x), L_hi (y)", n=len(c),
             n_samples_per_leaf=sorted({r["n_pts"] for r in dc["proved"]}),
             max_samp_L=max(s for s, _ in c))
    PROV.put("d/pwl", [dict(root=r["root"], depth=r["depth"], status=r["status"],
                            samp_L_max=r["samp_L_max"], L_hi=r["L_hi"])
                       for r in dp["proved"] + dp["failed"]],
             D.filt_str("e11_lie", kind="leaf", arm="pwl", mode="exact")
             + " status in {PROVED, FAILED}", field="samp_L_max (x), L_hi (y)", n=len(p),
             n_samples_per_leaf=sorted({r["n_pts"] for r in dp["proved"] + dp["failed"]}),
             failed_with_samp_le_0=sum(r["samp_L_max"] <= 0 for r in fl),
             failed_with_samp_gt_0=sum(r["samp_L_max"] > 0 for r in fl))
    return dict(c=np.array(c), p=np.array(p), v=np.array(v))


# ------------------------------------------------------------------ panels

def rect(ax, r, **kw):
    lo, hi = r["x_lo"], r["x_hi"]
    ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], **kw))


def panel_map(ax, x, Z, roots, leaves, off, viol=()):
    for r in off:
        rect(ax, r, facecolor=C_OFF, edgecolor="none", lw=0, zorder=1)
    for r in leaves:
        rect(ax, r, facecolor=CMAP(NORM(r["L_hi"])), edgecolor="none", lw=0, zorder=2)
    for r in roots:
        rect(ax, r, fill=False, edgecolor=C_ROOT, lw=0.3, zorder=3)
    cs = ax.contour(x, x, Z.T, levels=[0.0], colors=[INK], linewidths=0.5, zorder=4)
    check_contour(cs, roots, off)
    for r in viol:     # the 8 leaves with a violation on {B_net = 0}
        rect(ax, r, fill=False, edgecolor=INK, lw=0.6, zorder=6, joinstyle="miter")
    ax.set_xlim(-XW, XW)
    ax.set_ylim(-YW, YW)
    ax.set_aspect("equal")
    ax.set_xticks([-0.2, 0, 0.2])
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_xlabel(r"$x_1$ (angle, rad)")
    ax.set_ylabel(r"$x_2$ (rate, rad/s)", labelpad=0.5)


def check_contour(cs, roots, off, tol=1e-4):
    """The drawn B_net = 0 (a contour of a 121 x 121 grid) stays inside the
    band boxes and never enters a leaf certified to miss it (off band), up to
    ``tol`` raw units, so the picture cannot contradict the certificate."""
    paths = [q.vertices for q in cs.get_paths() if len(q.vertices) > 1]
    t = np.linspace(0.0, 1.0, 20)[:, None]
    pts = np.vstack([a + (b - a) * t for P in paths for a, b in zip(P[:-1], P[1:])])
    lo = np.array([r["x_lo"] for r in roots])
    hi = np.array([r["x_hi"] for r in roots])
    out = np.min(np.max(np.maximum(np.maximum(lo[None] - pts[:, None], pts[:, None] - hi[None]),
                               0.0), axis=2), axis=1)
    assert out.max() <= tol, out.max()
    lo = np.array([r["x_lo"] for r in off])
    hi = np.array([r["x_hi"] for r in off])
    depth = np.min(np.minimum(pts[:, None] - lo[None], hi[None] - pts[:, None]), axis=2)
    assert depth.max() <= tol, depth.max()
    return float(out.max()), float(depth.max())


DODGE = 0.12     # (c): the two series are drawn 0.12 depth units apart, so
                 # that their equal depth-0 values (1/34 and 1/32) both show


def panel_depth(ax, d):
    y3 = np.array(d["cum3"]) / d["n3"]
    y1 = np.array(d["cum1"]) / d["n1"]
    x3 = np.array(d["d3"]) - DODGE / 2
    x1 = np.array(d["d1"]) + DODGE / 2
    ax.plot(x3, y3, color=C_STAR, lw=0.8, zorder=2)
    ax.plot(x3, y3, ls="none", marker="o", ms=3.4, mfc=C_STAR, mec=C_STAR,
            mew=0.4, zorder=3)
    ax.plot(x1, y1, color=INK, lw=0.7, ls=(0, (3, 1.6)), zorder=2)
    ax.plot(x1, y1, ls="none", marker="o", ms=3.4, mfc=C_EXACT, mec=INK,
            mew=0.45, zorder=4)
    lab = dict(fontsize=FS_SMALL, color=INK)
    ax.text(x3[3] - 0.12, y3[3] + 0.02, f"{d['cum3'][3]}/{d['n3']}", ha="right",
            va="bottom", **lab)
    ax.text(x3[2] - 0.10, y3[2] + 0.05, f"{d['cum3'][2]}/{d['n3']}", ha="right",
            va="bottom", **lab)
    ax.text(x1[2] + 0.13, y1[2], f"{d['cum1'][2]}/{d['n1']}", ha="left", va="center",
            **lab)
    ax.set_xlim(-0.25, 3.3)
    ax.set_ylim(-0.06, 1.24)       # the depth-0 markers clear the spine
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0%", "50%", "100%"])
    ax.set_xlabel(r"refinement depth ($2{\times}2$ splits)")
    ax.set_ylabel("band boxes\ndischarged", labelpad=1.0)


def panel_scatter(ax, d):
    """x linear (the sampled maxima lie within +-0.32), y symmetric-log."""
    ax.set_yscale("symlog", linthresh=0.01, linscale=0.5)
    xl, yl = (-0.33, 0.35), (-0.32, 8.0)
    ax.axhspan(yl[0], 0.0, color=_mix(C_ROB, "white", 0.86), lw=0, zorder=0)
    ax.axhline(0.0, color=INK, lw=0.5, zorder=1)
    ax.axvline(0.0, color=MUT, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
    # the soundness reference: certified bound = sampled maximum (y = x, curved
    # by the symmetric-log vertical axis); every leaf lies on or above it
    xx = np.linspace(xl[0], xl[1], 801)
    ax.plot(xx, xx, color=MUT, lw=0.5, ls=(0, (3, 1.5)), zorder=1.5)
    ax.scatter(d["p"][:, 0], d["p"][:, 1], s=5.5, marker="o", facecolor=C_EXACT,
               edgecolor=INK, lw=0.3, zorder=3)
    ax.scatter(d["c"][:, 0], d["c"][:, 1], s=5.5, marker="o", facecolor=C_STAR,
               edgecolor="white", lw=0.25, zorder=4)
    ax.scatter(d["v"][:, 0], d["v"][:, 1], s=22, marker="s", facecolor="none",
               edgecolor=INK, lw=0.5, zorder=5)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_xticks([-0.2, 0, 0.2])
    ax.set_xticklabels(["$-0.2$", "0", "0.2"])
    ax.yaxis.set_major_locator(FixedLocator([-0.1, 0, 0.1, 1]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["$-0.1$", "0", "0.1", "1"])
    ax.set_xlabel(r"largest sampled $\mathcal{L}_fB$")
    ax.set_ylabel(r"certified $\sup\,\mathcal{L}_fB$", labelpad=0.5)
    ax.text(0.97, 0.05, "proved", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS_SMALL, color=_mix(C_ROB, "black", 0.40), style="italic")


def colourbar(fig, cax):
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax,
                      extend="both", extendfrac=0.2, spacing="uniform",
                      ticks=EDGES)
    cb.ax.set_yticklabels(["$-0.1$", "$-0.01$", "0", "0.01", "0.1"])
    cb.ax.tick_params(labelsize=FS_TICK, width=0.4, length=1.6, pad=1.2)
    cb.outline.set_linewidth(0.4)
    cb.set_label(r"certified $\sup\,\mathcal{L}_fB$ in the leaf", fontsize=FS,
                 labelpad=2.0)
    return cb


def top_legend(fig):
    hs = [(Patch(facecolor=C_OFF, edgecolor="none"), "leaf off the band"),
          (Patch(facecolor="white", edgecolor=C_ROOT, lw=0.5), "band box"),
          (Line2D([], [], color=INK, lw=0.6), r"$B_{\mathrm{net}}=0$"),
          (Patch(facecolor=C_OVER, edgecolor=INK, lw=0.5),
           r"leaf with $\mathcal{L}_fB>0$ on $B_{\mathrm{net}}=0$"),
          (Line2D([], [], color=C_STAR, lw=0.8, marker="o", ms=3.4, mfc=C_STAR,
                  mec=C_STAR), "degree 3 + SiLU, hybrid"),
          (Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 1.6)), marker="o", ms=3.4,
                  mfc=C_EXACT, mec=INK, mew=0.45), "degree 1, no base, exact")]
    fig.legend([h for h, _ in hs], [t for _, t in hs], loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=len(hs), handlelength=1.4,
               handleheight=0.8, handletextpad=0.35, columnspacing=0.9,
               borderaxespad=0.1, fontsize=FS_SMALL, frameon=False)


def check_layout(fig):
    """No two text boxes overlap, and every text lies inside the figure."""
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    fb = fig.bbox
    items = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(rnd)
        items.append((t.get_text(), bb))
        assert fb.x0 - 0.5 <= bb.x0 and bb.x1 <= fb.x1 + 0.5 and             fb.y0 - 0.5 <= bb.y0 and bb.y1 <= fb.y1 + 0.5, ("outside", t.get_text())
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and                     a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5:
                bad.append((items[i][0], items[j][0]))
    assert not bad, bad


# ------------------------------------------------------------------ main

def main():
    style()
    cvd = check_palette()
    check_nets()
    xc, Zc = grid("cubic")
    xp, Zp = grid("pwl")
    dc, dp = data_cubic(), data_pwl()
    # the window holds both band covers
    for dd in (dc, dp):
        lo = np.min([r["x_lo"] for r in dd["roots"]], axis=0)
        hi = np.max([r["x_hi"] for r in dd["roots"]], axis=0)
        assert -XW < lo[0] and hi[0] < XW and -YW < lo[1] and hi[1] < YW, (lo, hi)
    dd_ = data_depth(dc, dp)
    ds = data_scatter(dc, dp)
    # (d)'s axis limits hold every point
    allp = np.vstack([ds["c"], ds["p"]])
    assert allp[:, 0].min() > -0.33 and allp[:, 0].max() < 0.35
    assert allp[:, 1].min() > -0.32 and allp[:, 1].max() < 8.0

    fig = plt.figure(figsize=(W_IN, H_IN))
    top_legend(fig)
    s = MAP_SCALE
    mh, mw = 2.0 * YW * s, 2.0 * XW * s
    yb = 0.32
    ax_a = ax_at(fig, 0.40, yb, mw, mh)
    ax_b = ax_at(fig, 2.09, yb, mw, mh)
    cax = ax_at(fig, 3.20, yb + 0.30, 0.075, mh - 0.60)
    ax_c = ax_at(fig, 4.28, yb + mh - 0.47, 1.19, 0.47)
    ax_d = ax_at(fig, 4.28, yb, 1.19, 0.83)

    panel_map(ax_a, xc, Zc, dc["roots"], dc["proved"], dc["off"])
    w = dc["worst"]
    wy = 0.5 * (w["x_lo"][1] + w["x_hi"][1])
    ax_a.annotate("", xy=(w["x_hi"][0] + 0.004, wy), xytext=(w["x_hi"][0] + 0.08, wy),
                  arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6,
                                  mutation_scale=5, shrinkA=0, shrinkB=0),
                  zorder=7, annotation_clip=False)
    PROV.put("a/arrow_at", dict(x1=w["x_hi"][0], x2=wy), "a/worst_sup_L leaf",
             note="arrow tip at the middle of the leaf's right edge")
    panel_map(ax_b, xp, Zp, dp["roots"], dp["proved"] + dp["failed"], dp["off"],
              viol=dp["viol"])
    colourbar(fig, cax)
    panel_depth(ax_c, dd_)
    panel_scatter(ax_d, ds)

    # banner: the benchmark, the networks and the property
    fig.text(0.02 / W_IN, (yb + mh + 0.37) / H_IN,
             r"$\bf{CS1}$   KAN4CBC pendulum, barrier $B_{\mathrm{net}}$ and controller "
             r"$u_{\mathrm{net}}$ both $[2,5,1]$ KANs.   Property: "
             r"$\mathcal{L}_fB\leq0$ on $\{B_{\mathrm{net}}=0\}$, controller in the loop",
             ha="left", va="bottom", fontsize=FS, color=INK)

    def ftitle(ax, letter, l1, l2, dx=0.0):
        bb = ax.get_position()
        y = bb.y1 + 0.05 / H_IN
        fig.text(bb.x0 + dx / W_IN, y + 0.115 / H_IN, rf"$\bf{{({letter})}}$ {l1}",
                 ha="left", va="bottom", fontsize=FS, color=INK)
        fig.text(bb.x0 + dx / W_IN, y, l2, ha="left", va="bottom",
                 fontsize=FS_SMALL, color=MUT)
    na, nb = dc["agg"], dp["agg"]
    ftitle(ax_a, "a", "CS1, degree 3 + SiLU",
           rf"hybrid: $\mathcal{{L}}_fB\leq0$ on {na['n_roots_discharged']}/{na['n_band']} "
           "band boxes", dx=-0.38)
    ftitle(ax_b, "b", "CS1, degree 1, no base",
           rf"exact: $\mathcal{{L}}_fB\leq0$ on {nb['n_roots_discharged']}/{nb['n_band']} "
           rf"band boxes, {len(dp['viol'])} violating leaves", dx=-0.38)
    ftitle(ax_c, "c", "CS1, both regimes",
           r"$\mathcal{L}_fB\leq0$: band boxes discharged by depth", dx=-0.32)
    ftitle(ax_d, "d", "CS1, both regimes",
           r"$\mathcal{L}_fB\leq0$: certified vs sampled, per leaf", dx=-0.32)
    fig.canvas.draw()      # the (b) subtitle ends well before the (c) column
    r = fig.canvas.get_renderer()
    tb = [t for t in fig.texts if "violating leaves" in t.get_text()][0]
    tc = [t for t in fig.texts if "discharged by depth" in t.get_text()][0]
    gap = (tc.get_window_extent(r).x0 - tb.get_window_extent(r).x1) / fig.dpi
    assert gap >= 0.25, gap
    PROV.put("titles", {"a": f"{na['n_roots_discharged']}/{na['n_band']}",
                        "b": f"{nb['n_roots_discharged']}/{nb['n_band']}, "
                             f"{len(dp['viol'])} leaves"},
             "a/leaves, b/leaves, b/violations")
    check_layout(fig)

    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f"{STEM}.pdf", OUT / f"{STEM}.png"
    meta = {"Title": "Lie-derivative condition on the CS1 pendulum barriers",
            "Author": None, "Subject": None, "Keywords": None,
            "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None}
    fig.savefig(pdf, metadata=meta)
    fig.savefig(png, dpi=200, metadata={"Software": None})
    if "--hires" in sys.argv:        # an inspection render, not an output
        fig.savefig(Path(sys.argv[sys.argv.index("--hires") + 1]), dpi=600)
    plt.close(fig)
    PROV.dump(OUT / f"{STEM}_data.json", meta=dict(
        script="experiments/fig_app_barrier.py", figure="appendix figure "
        "(\\label{fig:app-barrier})", size_in=[W_IN, H_IN],
        palette="experiments/gen_hero_tikz.py COLORS (via s6_data)",
        colour_bins=dict(edges=EDGES, under="< -0.1", over=">= 0.1",
                         colours=[matplotlib.colors.to_hex(c) for c in
                                  [C_UNDER] + C_BINS + [C_OVER]],
                         off_band=C_OFF, cvd_check=cvd),
        window=dict(x1=[-XW, XW], x2=[-YW, YW]),
        drawing=dict(c_dodge=f"degree 3 drawn at depth - {DODGE / 2}, degree 1 at "
                             f"depth + {DODGE / 2} (display offset only)",
                     d_reference="dashed curve y = x (certified bound = sampled "
                                 "maximum); not data"),
        note="every plotted value, with the row filter it was read from; "
             "nothing is re-verified"))
    print(f"wrote {pdf}\nwrote {png}\nwrote {OUT / (STEM + '_data.json')}")


if __name__ == "__main__":
    main()
