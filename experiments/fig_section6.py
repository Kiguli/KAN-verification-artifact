"""Figure 2 of the paper (Section 6): the method family on the benchmark.

Six panels, 2 x 3, drawn at the ICLR text width (5.5 in x 2.33 in) and
included at width=	extwidth, so every font prints at its nominal size
(7.0 pt titles and labels, 6.5 pt ticks, legends and annotations):

  top row -- what each member guarantees, on the annulus task
    (a) verdicts (Robust / Falsified / Unknown) on the same 660 queries per
        arm for IBP (+elide), CROWN (= beta-CROWN), approx and exact|hybrid;
        Falsified segments whose counterexample is the shared attack's
        (witness_source=attack) are hatched: IBP tries its own candidate
        first, so there the attack found it alone; beta-CROWN checks the
        attack point before its own search, so every beta-CROWN
        counterexample is the attack's and its BaB never ran there;
        numbers: Unknown counts (e1_exactness query rows; e13_crown query
        rows, query_set=E1; e19_native_crown query rows
        instance=e1-annulus-<arm> member=bab-beta-crown)
    (b) what the members return on ONE degree-1 query (the pre-registered
        fig:reach box, a falsified query: exact min margin -13.5): the IBP
        box (a diamond in the rotated (u, v) axes), the approx polytope,
        the exact union of stars (= the image), and the MILP's single
        number, drawn as a point ON the u axis (e15_matrix rows
        kind=fig_a).  CROWN is not drawn: the figure's CROWN is beta-CROWN,
        which returns a verdict (and on a falsified query a counterexample)
        but no set; on this query its counterexample would be the shared
        attack's point, which it checks first, and the query is not one of
        E19's (it is not in the E1 query set).  The axis limits are kept
        from when the plain CROWN box was drawn, so every object keeps its
        scale
    (c) proved queries against median time on the 120-query degree-3
        annulus block; IBP is IBP+elide, PWA-MILP at K = 2, 4, 8 left to
        right, dashed: attack ceiling (e10_competitors agg rows bench=B1);
        PWA-MILP is the optimized allocation of Table 2 (E21 dp-opt-relu),
        timed in one process by e21_panel_c_timing (rows kind=agg; the
        uniform-allocation points of the submitted version are no longer
        drawn);
        CROWN is beta-CROWN: proved from e19_native_crown query rows
        (member bab-beta-crown) on the same 120 queries, median time from
        e19_panel_c_timing (one process, one thread, like every other
        point; E19's own times were taken under parallel load), whose
        verdicts and witness sources are checked equal to the E19 rows
  bottom row -- applying the family
    (d) the DEGREE-3 (cubic + SiLU) KAN4CBC pendulum barrier: B_net=0, the
        P1/P2 boxes (all proved, hybrid mode), and the 34 band boxes that
        cover {B_net=0}, every one discharged by E11c's depth-3 refinement
        (L_f B <= 0 proved on every leaf that can meet the level set); with
        D_SHOW_LEAVES the 112 PROVED terminal leaves are drawn as well
        (e5_cs1_pendulum box rows arm=cubic mode=hybrid; e11_lie grid row
        arm=cubic; e11c_lie_deep node, agg and levelset rows, variant nat)
    (e) certified fraction against eps at 784 inputs, with the PGD ceiling
        (grey); large markers approx, small markers IBP (+elide, left) and
        CROWN (= beta-CROWN, right); the panel key names the networks only
        (e15_matrix query rows; approx there is E9/E12a/E12b's; CROWN:
        e19_native_crown query rows member=bab-beta-crown, matched to the
        E15 rows by qid)
    (f) exact output stars per query against output width m and grid G
        (e3_structure query rows, panels A and B)

Member colours and markers are keyed ONCE, in the shared legend on top,
with the verdict colours of (a); only (d) and (e) carry a small own key.
Member labels are the paper's table labels (exact, hybrid, approx, IBP,
CROWN, PWA-MILP, MILP).  CROWN is beta-CROWN (E19 member bab-beta-crown),
as in Table 2's CROWN column, the best of CROWN, alpha-CROWN and
beta-CROWN; Table 8 (tab:native-crown) compares the three, so the figure
draws no separate alpha-CROWN or beta-CROWN entries.

Colours: Figure 1's palette, parsed from gen_hero_tikz.py (see s6_data.py).
Reads ONLY results/*.json.  Writes results/figures/f21_family.{pdf,png},
results/figures/f21_family_data.json (every plotted value with its row
filter) and copies the PDF (+PNG) to the paper build directory given by
--paper-figures (default: the Section 6 working copy).

Usage: python experiments/fig_section6.py [--paper-figures DIR]
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_data as D  # noqa: E402
from s6_data import (C_CROWN, C_EXACT, C_FAL, C_IBP, C_PWA, C_ROB,  # noqa: E402
                     C_STAR, C_UNK, INK, MUT)

OUT = D.RESULTS / "figures"
STEM = "f21_family"
DEFAULT_PAPER = Path("_paper_build") / "build" / "figures"

# the figure's CROWN member: beta-CROWN, E19's member bab-beta-crown (Table 2's
# CROWN column), drawn with CROWN's label, colour and marker
BETA = "bab-beta-crown"

W_IN, H_IN = 5.5, 2.33   # printed at width=	extwidth: scale 1.004
FS, FS_TICK, FS_SMALL = 7.0, 6.5, 6.5
LW = 0.6

PROV = D.Prov()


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


# ------------------------------------------------------------------ (a)

def data_a():
    """R / F(attack-only) / F(own) / U per bar, owners' rows."""
    bars = []
    spec = [("pwl", "IBP+elide", "e13", "ibp-elide", C_IBP, "hollow"),
            ("pwl", "beta-CROWN", "e19", BETA, C_CROWN, "filled"),
            ("pwl", "approx", "e1", "approx", C_STAR, "hollow"),
            ("pwl", "exact", "e1", "exact", C_EXACT, "filled"),
            ("cubic", "IBP+elide", "e13", "ibp-elide", C_IBP, "hollow"),
            ("cubic", "beta-CROWN", "e19", BETA, C_CROWN, "filled"),
            ("cubic", "approx", "e1", "approx", C_STAR, "hollow"),
            ("cubic", "hybrid", "e1", "hybrid", C_STAR, "filled")]
    e15_member = {"ibp-elide": "ibp-elide", "approx": "star-approx",
                  "exact": "star-exact", "hybrid": "star-hybrid"}
    for arm, label, src, key, col, fill in spec:
        if src == "e19":   # the CROWN bar: beta-CROWN, with its own checks
            bars.append(data_a_beta(arm, label, col, fill))
            continue
        if src == "e13":
            filt = dict(kind="query", query_set="E1", arm=arm, method=key)
            rr = D.rows("e13_crown", **filt)
            vk = "verdict"
            srcname = "e13_crown"
        else:
            filt = dict(kind="query", arm=arm, mode=key)
            rr = D.rows("e1_exactness", **filt)
            vk = "status"
            srcname = "e1_exactness"
        n = len(rr)
        R = sum(r[vk] == "ROBUST" for r in rr)
        U = sum(r[vk] == "UNKNOWN" for r in rr)
        F = sum(r[vk] == "FALSIFIED" for r in rr)
        if src == "e13":
            Fatk = sum(r[vk] == "FALSIFIED" and r.get("witness_source") == "attack"
                       for r in rr)
        else:  # the star's own LP witness, re-executed (has_cex & cex_confirmed)
            Fatk = sum(r[vk] == "FALSIFIED" and not (r.get("has_cex") and r.get("cex_confirmed"))
                       for r in rr)
        assert R + U + F == n == 660, (arm, label, R, U, F, n)
        # cross-check against the E15 matrix (reproduction, G6)
        inst = f"e1-annulus-{arm}"
        agg = D.one("e15_matrix", kind="agg", instance=inst, member=e15_member[key])
        assert (agg["n_proved"], agg["n_falsified"], agg["n_unknown"]) == (R, F, U)
        k = f"a/{arm}/{label}"
        src_s = D.filt_str(srcname, **filt)
        PROV.put(k + "/R", R, src_s, field=vk, reducer="count(ROBUST)", denominator=n)
        PROV.put(k + "/F", F, src_s, field=vk, reducer="count(FALSIFIED)", denominator=n)
        PROV.put(k + "/F_attack_only", Fatk, src_s,
                 field="witness_source (e13) | has_cex & cex_confirmed (e1)",
                 reducer="count(FALSIFIED with the witness from the attack only)")
        PROV.put(k + "/U", U, src_s, field=vk, reducer="count(UNKNOWN)", denominator=n,
                 e15_check=f"e15_matrix agg instance={inst} member={e15_member[key]}: equal")
        bars.append(dict(arm=arm, label=label, color=col, fill=fill,
                         R=R, F=F, Fatk=Fatk, U=U, n=n))
    return bars


def data_a_beta(arm, label, col, fill):
    """The CROWN bar of one regime: beta-CROWN (E19 member bab-beta-crown) on
    exactly E1's 660 queries of this arm, matched by (pos, idx, eps, label),
    with the shared attack margin checked equal to E1's.  Hatched =
    witness_source 'attack': bab_margin checks the shared attack point
    before it bounds, so there the attack supplied the counterexample and
    the BaB search did not run."""
    mode = {"pwl": "exact", "cubic": "hybrid"}[arm]
    e1 = {(r["pos"], r["idx"], r["eps"], r["label"]): r
          for r in D.rows("e1_exactness", kind="query", arm=arm, mode=mode)}
    assert len(e1) == 660
    # the same 660 as the other bars of this regime (E1 approx, E13 IBP)
    for other in (D.rows("e1_exactness", kind="query", arm=arm, mode="approx"),
                  D.rows("e13_crown", kind="query", query_set="E1", arm=arm,
                         method="ibp-elide")):
        assert set(e1) == {(r["pos"], r["idx"], r["eps"], r["label"])
                           for r in other}, arm
    inst = f"e1-annulus-{arm}"
    filt = dict(kind="query", instance=inst, member=BETA)
    rr = D.rows("e19_native_crown", **filt)
    keys = {(r["pos"], r["idx"], r["eps"], r["label"]) for r in rr}
    assert len(rr) == len(keys) == 660 and keys == set(e1), arm
    assert all(r["attack_margin"] == e1[(r["pos"], r["idx"], r["eps"],
                                         r["label"])]["attack_margin"]
               for r in rr), (arm, "attack margins differ from E1")
    n = len(rr)
    R = sum(r["verdict"] == "ROBUST" for r in rr)
    U = sum(r["verdict"] == "UNKNOWN" for r in rr)
    F = sum(r["verdict"] == "FALSIFIED" for r in rr)
    assert R + U + F == n == 660, (arm, R, U, F, n)
    assert all(r["cex_confirmed"] for r in rr if r["verdict"] == "FALSIFIED")
    Fatk = sum(r["verdict"] == "FALSIFIED" and r["witness_source"] == "attack"
               for r in rr)
    own = sorted({r["witness_source"] for r in rr
                  if r["verdict"] == "FALSIFIED"} - {"attack"})
    agg = D.one("e19_native_crown", kind="agg", instance=inst, member=BETA)
    assert (agg["n_proved"], agg["n_falsified"], agg["n_unknown"]) == (R, F, U)
    k = f"a/{arm}/{label}"
    src_s = D.filt_str("e19_native_crown", **filt)
    PROV.put(k + "/R", R, src_s, field="verdict", reducer="count(ROBUST)",
             denominator=n, drawn_as="CROWN (Table 2's CROWN column)",
             query_check=f"same 660 (pos, idx, eps, label) as e1_exactness query "
                         f"rows arm={arm} (modes {mode}, approx) and e13_crown "
                         "query rows query_set=E1 method=ibp-elide; attack_margin "
                         "equal to e1_exactness")
    PROV.put(k + "/F", F, src_s, field="verdict", reducer="count(FALSIFIED)",
             denominator=n, note="every one cex_confirmed (re-executed)")
    PROV.put(k + "/F_attack_only", Fatk, src_s, field="witness_source",
             reducer="count(FALSIFIED with witness_source=attack)",
             own_sources=own,
             note="bab_margin checks the shared attack point before bounding: "
                  "the attack supplied the counterexample and the BaB search "
                  "did not run on these queries")
    PROV.put(k + "/U", U, src_s, field="verdict", reducer="count(UNKNOWN)",
             denominator=n, agg_check=f"e19_native_crown agg instance={inst} "
                                      f"member={BETA}: equal")
    return dict(arm=arm, label=label, color=col, fill=fill,
                R=R, F=F, Fatk=Fatk, U=U, n=n)


def panel_a(axs, bars):
    """Two side-by-side stacked-bar blocks (degree 1 | degree 3 + SiLU) that
    share the member rows (labelled once, on the left)."""
    rows = ["IBP", "CROWN", "approx", "exact | hybrid"]
    h = 0.66
    for k, (ax, arm, head) in enumerate(zip(
            axs, ("pwl", "cubic"), ("degree 1", "degree 3 + SiLU"))):
        bb = [b for b in bars if b["arm"] == arm]
        for yy, b in enumerate(bb):
            x = 0
            segs = [(b["R"], C_ROB, None), (b["F"] - b["Fatk"], C_FAL, None),
                    (b["Fatk"], C_FAL, "//////"), (b["U"], C_UNK, None)]
            for w, c, hatch in segs:
                if w <= 0:
                    continue
                ax.add_patch(Rectangle((x, yy - h / 2), w, h, facecolor=c,
                                       edgecolor="white", lw=0.35, hatch=hatch))
                x += w
            ax.text(b["n"] + 14, yy, f"{b['U']}", ha="left", va="center",
                    fontsize=FS_SMALL, color=INK)
            if k == 0:
                ax.text(-0.05, yy, rows[yy], transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=FS_SMALL, color=INK)
        ax.text(0, -0.52, head, ha="left", va="bottom", fontsize=FS_SMALL,
                style="italic", color=MUT)
        ax.set_xlim(0, 660)
        ax.set_ylim(3.45, -1.25)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 330, 660])


# ------------------------------------------------------------------ (b)

def data_b():
    meta = D.one("e15_matrix", kind="fig_a", item="meta")
    samp = D.one("e15_matrix", kind="fig_a", item="samples")
    ibp = D.one("e15_matrix", kind="fig_a", item="ibp")
    # the plain-CROWN box (item=crown) is not drawn: the figure's CROWN is
    # beta-CROWN, which returns no set (module docstring, (b)); confirm that
    # this query has no beta-CROWN row to draw instead (not an E1/E19 query)
    e19_pwl = D.rows("e19_native_crown", kind="query", instance=meta["instance"],
                     member=BETA)
    e1_x0 = {(r["pos"], r["idx"], r["eps"]): r["x0"] for r in D.rows(
        "e1_exactness", kind="query", arm="pwl", mode="exact")}
    assert not any(r["eps"] == meta["eps"] and np.allclose(
        e1_x0[(r["pos"], r["idx"], r["eps"])], meta["x0"], rtol=0, atol=1e-12)
        for r in e19_pwl), "the fig_a query has an E19 row: draw it"
    apx = D.one("e15_matrix", kind="fig_a", item="star-approx")
    ex = D.one("e15_matrix", kind="fig_a", item="star-exact")
    milp = D.one("e15_matrix", kind="fig_a", item="exact-milp")
    # G9 cross-check: the exact polygons equal E1's f1_poly rows
    f1 = D.one("e1_exactness", kind="f1_poly", arm="pwl", mode="exact")
    assert f1["stars_out"] == ex["stars_out"]
    worst = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                for a, b in zip(f1["polys"], ex["polys"]))
    assert worst <= 1e-9, worst
    s = "results/e15_matrix.json rows[kind=fig_a, item={}]"
    u_apx = float(min(np.asarray(p)[:, 0].min() for p in apx["polys"]))
    u_ex = float(min(np.asarray(p)[:, 0].min() for p in ex["polys"]))
    PROV.put("b/query", dict(x0=meta["x0"], eps=meta["eps"], label=meta["label"],
                             instance=meta["instance"], coords=meta["coords"]),
             s.format("meta"))
    PROV.put("b/samples_shown", samp["n"], s.format("samples"), field="n",
             of=samp["of"], u_min=min(samp["u"]), u_max=max(samp["u"]))
    PROV.put("b/ibp_u", [ibp["u_lo"], ibp["u_hi"]], s.format("ibp"), field="u_lo,u_hi")
    PROV.put("b/crown", None, D.filt_str("e19_native_crown", kind="query",
                                         instance=meta["instance"], member=BETA),
             note="not drawn: CROWN is beta-CROWN, which returns a verdict and "
                  "a counterexample but no set; this query (x0, eps above) is "
                  "not among these rows (checked against e1_exactness x0), and "
                  "the plain-CROWN box of e15_matrix fig_a item=crown is no "
                  "longer the figure's CROWN",
             n_matching_rows=0)
    PROV.put("b/approx_stars", apx["stars_out"], s.format("star-approx"),
             field="stars_out", u_min=u_apx)
    PROV.put("b/exact_stars", ex["stars_out"], s.format("star-exact"),
             field="stars_out", u_min=u_ex,
             f1_poly_max_abs_diff=worst)
    PROV.put("b/milp_margin_min", milp["margin_min"], s.format("exact-milp"),
             field="margin_min", reexecuted_u=milp["u_min"]["reexecuted_u"])
    return dict(meta=meta, samp=samp, ibp=ibp, apx=apx, ex=ex,
                milp=milp, u_apx=u_apx, u_ex=u_ex)


def panel_b(ax, d):
    ax.scatter(d["samp"]["u"], d["samp"]["v"], s=0.25, color=MUT, lw=0,
               alpha=0.6, zorder=6, rasterized=False)
    # IBP's box only: CROWN (= beta-CROWN) returns no set, see the docstring
    P = np.asarray(d["ibp"]["uv_polygon"])
    ax.add_patch(Polygon(P, closed=True, fill=False, edgecolor=C_IBP,
                         lw=0.9, zorder=2))
    for P in d["apx"]["polys"]:
        P = np.asarray(P)
        ax.add_patch(Polygon(P, closed=True, facecolor=C_STAR, alpha=0.15,
                             lw=0, zorder=2.5))
        ax.add_patch(Polygon(P, closed=True, fill=False, edgecolor=C_STAR,
                             lw=0.8, ls=(0, (2.2, 1.2)), zorder=3))
    # the exact image is a sliver (|y0+y1| < 1): a yellow stroke under the
    # ink-edged stars keeps its member colour visible at print size
    for P in d["ex"]["polys"]:
        ax.add_patch(Polygon(np.asarray(P), closed=True, facecolor=C_EXACT,
                             edgecolor=C_EXACT, lw=2.0, zorder=4.5,
                             joinstyle="round"))
    for P in d["ex"]["polys"]:
        ax.add_patch(Polygon(np.asarray(P), closed=True, fill=False,
                             edgecolor=INK, lw=0.25, zorder=5))
    ax.axvline(0.0, color=INK, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    # limits as when the plain-CROWN box (u in [-28.1, 52.6]) was drawn, so
    # the remaining objects keep their scale
    ylo, yhi = -44.0, 44.0
    ax.set_ylim(ylo, yhi)
    ax.set_xlim(-31, 57)
    # the MILP returns one number (min u), not a 2-D object: a point ON the
    # u axis, not at some height inside the plot (keyed in the top legend;
    # the star counts and the u=0 boundary are carried by the caption)
    um = d["milp"]["margin_min"]
    ax.plot([um], [ylo], marker="s", ms=3.6, mfc=C_EXACT, mec=INK,
            mew=0.5, zorder=7, clip_on=False)
    ax.set_xticks([-20, 0, 20, 40])
    ax.set_yticks([-40, 0, 40])
    ax.set_xlabel(r"$u=y_0-y_1$ (margin)")
    ax.set_ylabel(r"$y_0+y_1$", labelpad=0.5)


# ------------------------------------------------------------------ (c)

def data_c():
    pts = []
    # IBP is drawn with final-layer elision only, as in Tables 2 and 3 ("on
    # robustness rows IBP uses final-layer elision"); plain IBP proves the
    # same 82/120 here (e10_competitors agg method=ibp) and is not drawn
    spec = [("ibp-elide", "IBP", C_IBP, True),
            ("star-approx", "approx", C_STAR, False),
            ("star-hybrid", "hybrid", C_STAR, True)]
    for m, lab, col, filled in spec:
        a = D.one("e10_competitors", kind="agg", bench="B1", method=m)
        pts.append(dict(key=m, label=lab, color=col, filled=filled,
                        secs=a["median_secs"], proved=a["n_robust"], n=a["n"],
                        sets=m.startswith("star")))
        PROV.put(f"c/{m}", dict(proved=a["n_robust"], median_secs=a["median_secs"]),
                 D.filt_str("e10_competitors", kind="agg", bench="B1", method=m),
                 field="n_robust, median_secs", denominator=a["n"])
    # PWA-MILP: the optimized allocation (Table 2), single-process timing
    pw = []
    for K in (2, 4, 8):
        m = f"pwa-opt-K{K}"
        a = D.one("e21_panel_c_timing", kind="agg", member=m)
        assert a["n"] == 120 and a["n_verdict_agree"] == 120
        pw.append(dict(key=m, label=f"K={K}", color=C_PWA, filled=True,
                       secs=a["median_secs"], proved=a["n_robust"], n=a["n"],
                       sets=False))
        PROV.put(f"c/{m}", dict(proved=a["n_robust"], median_secs=a["median_secs"]),
                 D.filt_str("e21_panel_c_timing", kind="agg", member=m),
                 field="n_robust, median_secs", denominator=a["n"],
                 note="E21 dp-opt-relu, verdicts equal to the E21 rows")
    pts[1:1] = pw
    pts.insert(1, data_c_beta())
    # attack ceiling = queries not falsified by any member (hybrid is complete there)
    hy = D.one("e10_competitors", kind="agg", bench="B1", method="star-hybrid")
    ceiling = hy["n"] - hy["verdicts"].get("FALSIFIED", 0)
    PROV.put("c/ceiling", ceiling, D.filt_str("e10_competitors", kind="agg", bench="B1",
                                              method="star-hybrid"),
             field="n - verdicts.FALSIFIED",
             note="queries with no re-executed counterexample; every falsified "
                  "query carries a confirmed witness (E10 C-gates)")
    return pts, ceiling


def data_c_beta():
    """The CROWN point: beta-CROWN on the same 120 queries (E10 bench B1 =
    E13 query_set E10-B1).  Proved from the E19 query rows; median seconds
    from the single-process re-timing (results/e19_panel_c_timing.json,
    one process, one thread, like the other points), whose verdicts and
    witness sources must equal the E19 rows of the same queries."""
    b1 = D.rows("e10_competitors", kind="query", bench="B1", method="star-hybrid")
    keys = {(r["idx"], r["pos"], r["eps"]): r for r in b1}
    assert len(b1) == len(keys) == 120
    e13 = {(r["idx"], r["pos"], r["eps"]) for r in D.rows(
        "e13_crown", kind="query", query_set="E10-B1", method="crown")}
    assert e13 == set(keys)
    filt = dict(kind="query", instance="e1-annulus-cubic", member=BETA)
    rr = [r for r in D.rows("e19_native_crown", **filt)
          if (r["idx"], r["pos"], r["eps"]) in keys]
    assert len(rr) == 120
    assert all(r["label"] == keys[(r["idx"], r["pos"], r["eps"])]["label"] and
               r["attack_margin"] == keys[(r["idx"], r["pos"], r["eps"])]["attack_margin"]
               for r in rr), "E19 rows differ from E10 B1 in label or attack margin"
    R = sum(r["verdict"] == "ROBUST" for r in rr)
    tfilt = dict(kind="query", instance="e1-annulus-cubic", member=BETA)
    tr = D.rows("e19_panel_c_timing", **tfilt)
    byq = {r["qid"]: r for r in rr}
    assert len(tr) == 120 and {t["qid"] for t in tr} == set(byq)
    assert all(t["verdict"] == byq[t["qid"]]["verdict"] and
               t["witness_source"] == byq[t["qid"]]["witness_source"]
               for t in tr), "re-timed verdicts differ from E19"
    ta = D.one("e19_panel_c_timing", kind="agg", member=BETA)
    ms = D.median([t["secs"] for t in tr])
    assert ms == ta["median_secs"] and ta["n_robust"] == R
    ms_na = D.median([t["secs"] for t in tr if t["witness_source"] != "attack"])
    PROV.put(f"c/{BETA}", dict(proved=R, median_secs=ms),
             D.filt_str("e19_native_crown", **filt) + " restricted to the 120 "
             "(idx, pos, eps) of e10_competitors query rows bench=B1; secs: "
             + D.filt_str("e19_panel_c_timing", **tfilt),
             field="verdict (E19), secs (single-process re-timing)",
             reducer="count(ROBUST), median(secs)", denominator=len(rr),
             drawn_as="CROWN (Table 2's CROWN column)",
             timing_verdicts_equal_e19=True,
             n_witness_attack=sum(t["witness_source"] == "attack" for t in tr),
             median_secs_excluding_attack_witness=ms_na,
             e19_median_secs_parallel=D.median([r["secs"] for r in rr]),
             timing_command=D.load("e19_panel_c_timing")["meta"]["command"])
    return dict(key=BETA, label="CROWN", color=C_CROWN, filled=True,
                secs=ms, proved=R, n=len(rr), sets=False)


def panel_c(ax, pts, ceiling):
    # dashed: the attack ceiling (value in the caption and on the y axis)
    ax.axhline(ceiling, color=MUT, lw=0.6, ls=(0, (3, 2)), zorder=1)
    # PWA-MILP K ladder joined (K = 2, 4, 8 left to right, in the caption)
    pw = [p for p in pts if p["key"].startswith("pwa")]
    ax.plot([p["secs"] for p in pw], [p["proved"] for p in pw], color=C_PWA,
            lw=0.6, zorder=2)
    # members are keyed by colour and marker in the shared legend on top
    for p in pts:
        ax.plot(p["secs"], p["proved"], marker="s" if p["key"].startswith("pwa") else "o",
                ms=3.6, mfc=p["color"] if p["filled"] else "white",
                mec=p["color"], mew=0.9 if not p["filled"] else 0.4, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.004, 2.0)
    ax.set_ylim(79.0, 92.6)
    ax.set_yticks([80, 85, 90])
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1.0]))
    ax.set_xticklabels(["10 ms", "0.1 s", "1 s"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("median time per query")
    ax.set_ylabel("proved (of 120)", labelpad=1.0)


# ------------------------------------------------------------------ (d)

def data_d():
    """The degree-3 (cubic + SiLU, hybrid mode) pendulum barrier: all three
    barrier conditions certified.  Every drawn box is a recorded, certified
    box; nothing is recomputed here."""
    # the barrier network is one and the same in E5, E11 and E11c (same
    # train_best record; E11c also checks its weight hash against the release)
    keys = ("seed", "test", "raw_test", "mu", "sd", "params")
    n5 = D.one("e5_cs1_pendulum", kind="net", case="cs1-barrier", arm="cubic")
    n11 = D.one("e11_lie", kind="net", case="cs1-barrier", arm="cubic")
    n11c = D.one("e11c_lie_deep", kind="net", case="cs1-barrier", arm="cubic")
    assert all(n5[k] == n11[k] == n11c[k] for k in keys), (n5, n11, n11c)
    assert n11c["matches_e11_record"] and n11c["sha_matches_npz"]
    # B_net on a 121 x 121 grid (raw units), written by E11 for this net
    g = D.one("e11_lie", kind="grid", arm="cubic")
    x = np.array([float(t) for t in g["x"].split()])
    Z = np.array([[float(t) for t in row.split()] for row in g["z"]])
    assert Z.shape == (len(x), len(x)), Z.shape
    # P1 (initial box) and P2 (64 unsafe boxes): both sign conditions
    boxes = D.rows("e5_cs1_pendulum", kind="box", case="cs1-barrier", arm="cubic",
                   mode="hybrid")
    assert len(boxes) == 65 and all(r["verdict"] == "PROVED" and r["sound"]
                                    for r in boxes)
    apx = D.rows("e5_cs1_pendulum", kind="box", case="cs1-barrier", arm="cubic",
                 mode="approx")
    assert len(apx) == 65 and all(r["verdict"] == "PROVED" for r in apx)
    nP1 = sum(r["prop"] == "P1" and r["verdict"] == "PROVED" for r in boxes)
    nP2 = sum(r["prop"] == "P2" and r["verdict"] == "PROVED" for r in boxes)
    # Lie-derivative condition: E11c, variant nat (E11's enclosure, refined
    # to depth 3).  Roots = the 34 band boxes of the 16x16 grid (certified
    # B_net range straddles 0); terminal leaves are PROVED (certified
    # sup L_f B <= 0) or OFF_BAND (certified B_net range excludes 0, so the
    # leaf cannot meet the level set and needs no derivative condition)
    c11 = D.one("e11c_lie_deep", kind="agg", variant="nat")
    assert c11["discharged"] is True and c11["n_failed"] == 0 \
        and c11["n_unresolved"] == 0, c11
    nodes = D.rows("e11c_lie_deep", kind="node")
    assert len(nodes) == c11["n_nodes"] == 378
    roots = sorted((r for r in nodes if r["depth"] == 0), key=lambda r: r["root"])
    term = [r for r in nodes if r["status_nat"] in ("PROVED", "OFF_BAND")]
    bad = [r for r in nodes if r["status_nat"] in ("FAILED", "UNRESOLVED")]
    proved = [r for r in term if r["status_nat"] == "PROVED"]
    off = [r for r in term if r["status_nat"] == "OFF_BAND"]
    assert not bad
    assert len(roots) == c11["n_band"] == 34
    assert len(term) == c11["n_terminal"] and len(proved) == c11["n_proved"] \
        and len(off) == c11["n_off_band"]
    assert all(r["band"] and r["L_hi"] <= 0.0 for r in proved)
    assert all((r["b_lo"] > 0.0 or r["b_hi"] < 0.0) and not r["band"] for r in off)
    worst = max(r["L_hi"] for r in proved)
    assert worst == c11["worst_sup_L"], (worst, c11["worst_sup_L"])
    # every root has at least one terminal leaf and none of them failed
    root_ok = {r["root"]: any(t["root"] == r["root"] for t in term) for r in roots}
    assert all(root_ok.values()) and sum(root_ok.values()) == c11["n_roots_discharged"]
    # the roots are E11's cubic band boxes (same boxes, same indices)
    e11_band = {r["idx"]: r for r in D.rows("e11_lie", kind="grid_box", arm="cubic",
                                             band=True)}
    assert set(e11_band) == set(root_ok)
    for r in roots:
        q = e11_band[r["root"]]
        assert np.allclose(q["x_lo"], r["x_lo"], atol=0, rtol=1e-15) and \
            np.allclose(q["x_hi"], r["x_hi"], atol=0, rtol=1e-15)
    # independent of the grid: the level-set points all lie in PROVED leaves,
    # and the level set stays strictly inside X
    ls = D.one("e11c_lie_deep", kind="levelset", tree="nat")
    assert ls["all_proved"] and ls["cover_ok"] and ls["L_ok"], ls
    ins = D.one("e11c_lie_deep", kind="inside")
    assert ins["ok"] and ins["n_band"] == 0, ins
    src_n = "results/e11c_lie_deep.json rows[kind=node]"
    PROV.put("d/B_grid", dict(n=len(x), encoding=g["encoding"]),
             "results/e11_lie.json rows[kind=grid, arm=cubic]", field="x, z",
             net_check="e5/e11/e11c cs1-barrier cubic net rows equal on "
                       + ",".join(keys))
    PROV.put("d/P1_proved", nP1, D.filt_str("e5_cs1_pendulum", kind="box",
             case="cs1-barrier", arm="cubic", mode="hybrid", prop="P1"),
             field="verdict", reducer="count(PROVED)",
             denominator=sum(r["prop"] == "P1" for r in boxes))
    PROV.put("d/P2_proved", nP2, D.filt_str("e5_cs1_pendulum", kind="box",
             case="cs1-barrier", arm="cubic", mode="hybrid", prop="P2"),
             field="verdict", reducer="count(PROVED)",
             denominator=sum(r["prop"] == "P2" for r in boxes),
             approx_check="mode=approx: 65/65 PROVED too")
    PROV.put("d/lie_roots", dict(n=len(roots), discharged=sum(root_ok.values())),
             src_n + " depth=0 (+ terminal leaves: status_nat in {PROVED,OFF_BAND})",
             reducer="count", agg_check="equals agg[variant=nat] n_band, "
             "n_roots_discharged; same boxes as e11_lie grid_box arm=cubic band")
    PROV.put("d/lie_leaves", dict(proved=len(proved), off_band=len(off),
                                  failed=0, unresolved=0, nodes=len(nodes),
                                  depth_used=c11["depth_used"],
                                  by_depth={d_: sum(r["depth"] == d_ for r in proved)
                                            for d_ in range(c11["depth_used"] + 1)}),
             src_n + " status_nat", reducer="count",
             note="drawn only with D_SHOW_LEAVES (off): the PROVED terminal "
                  "leaves; the panel draws the 34 discharged band boxes")
    PROV.put("d/worst_sup_L", worst, src_n + " status_nat=PROVED", field="L_hi",
             reducer="max", agg_check="equals agg[variant=nat].worst_sup_L")
    PROV.put("d/levelset", dict(n_points=ls["n_points"], all_in_proved_leaf=ls["all_proved"],
                                L_max=ls["L_max"]),
             "results/e11c_lie_deep.json rows[kind=levelset, tree=nat]",
             field="n_points, all_proved, L_max")
    return dict(x=x, Z=Z, boxes=boxes, roots=roots, proved=proved,
                nP1=nP1, nP2=nP2, root_ok=root_ok, c11=c11)


# (d): the 34 band boxes that cover {B_net = 0}, all discharged, in one
# green.  D_SHOW_LEAVES also draws the 112 PROVED terminal leaves (darker);
# at print size they sit almost entirely under the level-set line, so they
# are off by default (their counts are in the sidecar and the caption).
D_SHOW_LEAVES = False
D_LITE = matplotlib.colors.to_rgba(C_ROB, 0.30 if D_SHOW_LEAVES else 0.45)
D_LEAF = matplotlib.colors.to_rgba(C_ROB, 0.85)


def panel_d(ax, d):
    for r in d["roots"]:
        lo, hi = r["x_lo"], r["x_hi"]
        ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                               facecolor=D_LITE, edgecolor="white", lw=0.3,
                               zorder=1))
    for r in d["proved"] if D_SHOW_LEAVES else ():
        lo, hi = r["x_lo"], r["x_hi"]
        ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                               facecolor=D_LEAF, edgecolor="none", lw=0,
                               zorder=2))
    for r in d["boxes"]:
        lo, hi = r["x_lo"], r["x_hi"]
        ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                               fill=False, edgecolor=C_ROB,
                               lw=0.9 if r["prop"] == "P1" else 0.45, zorder=3))
    x = d["x"]
    ax.contour(x, x, d["Z"].T, levels=[0.0], colors=[INK], linewidths=0.6,
               zorder=4)
    lim = float(np.pi / 4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_xlabel(r"$x_1$ (angle)")
    ax.set_ylabel(r"$x_2$ (rate)", labelpad=0.5)


def legend_d(fig, ax, d):
    """Key for (d), to the right of its axes: three entries."""
    items = [
        (Rectangle((0, 0), 1, 1, fill=False, edgecolor=C_ROB, lw=0.9),
         f"P1, P2: {d['nP1'] + d['nP2']}/{len(d['boxes'])} proved"),
        (Line2D([], [], color=INK, lw=0.6), r"$B_{\mathrm{net}}=0$"),
        ((Patch(facecolor=D_LITE, edgecolor="none"),
          Patch(facecolor=D_LEAF, edgecolor="none")) if D_SHOW_LEAVES
         else Patch(facecolor=D_LITE, edgecolor="none"),
         rf"$\mathcal{{L}}_fB\leq0$: {sum(d['root_ok'].values())}/"
         f"{len(d['roots'])} proved"),
    ]
    ax.legend([h for h, _ in items], [t for _, t in items], loc="upper left",
              bbox_to_anchor=(1.02, 1.03), handlelength=1.1, handleheight=0.8,
              handletextpad=0.4, labelspacing=0.28, borderaxespad=0.0,
              fontsize=FS_SMALL,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})


# ------------------------------------------------------------------ (e)

NETS_E = [("mnist-d1-cubic", "MNIST", "o", "-"),
          ("mnist-d1-pwl", "MNIST deg. 1", "o", ":"),
          ("fashion-fckan-cubic", "Fashion", "^", "--"),
          ("mnist-depth2-cubic", "MNIST depth 2", "D", "-.")]


def data_e():
    out = []
    for inst, lab, mk, ls in NETS_E:
        rr = D.rows("e15_matrix", kind="query", instance=inst)
        eps = sorted({r["eps255"] for r in rr})
        series = {}
        for m in ("star-approx", "ibp-elide", BETA, "attack"):
            if m == BETA:   # the CROWN markers: beta-CROWN, from E19
                series[m] = data_e_beta(inst, rr, eps)
                continue
            fr = []
            for e in eps:
                q = [r for r in rr if r["member"] == m and r["eps255"] == e]
                if m == "attack":
                    k = sum(r["attack_margin"] > 0 for r in q)
                else:
                    k = sum(r["verdict"] == "ROBUST" for r in q)
                fr.append(k / len(q))
                PROV.put(f"e/{inst}/{m}/{e}", k,
                         D.filt_str("e15_matrix", kind="query", instance=inst,
                                    member=m, eps255=e),
                         field="attack_margin" if m == "attack" else "verdict",
                         reducer="count(attack_margin>0)" if m == "attack"
                         else "count(ROBUST)", denominator=len(q))
            series[m] = fr
        out.append(dict(inst=inst, label=lab, marker=mk, ls=ls, eps=eps, **{
            k.replace("-", "_"): v for k, v in series.items()}))
    # owner cross-check (E9 claim 9b: approx certified 49/45/28/7 of 50, cubic)
    e9 = D.rows("e9_mnist", kind="query", arm="cubic", tighten=True)
    for e, f in zip(out[0]["eps"], out[0]["star_approx"]):
        k = sum(r["status"] == "ROBUST" for r in e9 if r["eps255"] == e)
        assert abs(k / 50 - f) < 1e-12, (e, k, f)
    return out


def data_e_beta(inst, e15_rows, eps):
    """beta-CROWN's certified fraction per radius on the same images: the E19
    query rows of the same instance, matched to the E15 rows by qid (same
    pos, idx, eps, label and shared attack margin; eps255 is E15's)."""
    e15 = {r["qid"]: r for r in e15_rows if r["member"] == "attack"}
    filt = dict(kind="query", instance=inst, member=BETA)
    rr = D.rows("e19_native_crown", **filt)
    assert len(rr) == len(e15) and {r["qid"] for r in rr} == set(e15), inst
    for r in rr:
        q = e15[r["qid"]]
        assert (r["pos"], r["idx"], r["eps"], r["label"]) == \
            (q["pos"], q["idx"], q["eps"], q["label"]), (inst, r["qid"])
        assert r["attack_margin"] == q["attack_margin"], (inst, r["qid"])
    fr = []
    for e in eps:
        q = [r for r in rr if e15[r["qid"]]["eps255"] == e]
        k = sum(r["verdict"] == "ROBUST" for r in q)
        fr.append(k / len(q))
        PROV.put(f"e/{inst}/{BETA}/{e}", k, D.filt_str("e19_native_crown", **filt)
                 + f" with eps255={e} (eps255 of the e15_matrix row of the same qid)",
                 field="verdict", reducer="count(ROBUST)", denominator=len(q),
                 drawn_as="CROWN (Table 2's CROWN column)")
    return fr


def panel_e(ax, series):
    dodge = 2 ** 0.13
    for s in series:
        x = np.array(s["eps"], float)
        ax.plot(x, s["attack"], color="#cfcfcf", lw=2.6, solid_capstyle="round",
                zorder=1)
        ax.plot(x, s["star_approx"], color=C_STAR, lw=0.7, ls=s["ls"], zorder=3)
        ax.plot(x, s["star_approx"], ls="none", marker=s["marker"], ms=3.4,
                mfc="white", mec=C_STAR, mew=0.8, zorder=4)
        ax.plot(x / dodge, s["ibp_elide"], ls="none", marker=s["marker"], ms=2.4,
                mfc=C_IBP, mec=C_IBP, mew=0.3, zorder=4)
        ax.plot(x * dodge, s["bab_beta_crown"], ls="none", marker=s["marker"],
                ms=2.4, mfc=C_CROWN, mec=C_CROWN, mew=0.3, zorder=4)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_xlim(0.72, 11.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"$\varepsilon\cdot255$")
    ax.set_ylabel("certified fraction", labelpad=1.0)
    # the key names the networks only: member colours are the shared legend's
    # (small markers left / right of each approx marker: IBP and CROWN,
    # i.e. beta-CROWN), and
    # the grey PGD ceiling is carried by the caption
    hs = [Line2D([], [], color=C_STAR, lw=0.7, ls=s["ls"], marker=s["marker"],
                 ms=3.0, mfc="white", mec=C_STAR, mew=0.7) for s in series]
    labs = [s["label"] for s in series]
    ax.legend(hs, labs, loc="upper left", bbox_to_anchor=(1.02, 1.03),
              handlelength=1.8, handletextpad=0.35, labelspacing=0.28,
              borderaxespad=0.0, fontsize=FS_SMALL)


# ------------------------------------------------------------------ (f)

def data_f():
    A = D.rows("e3_structure", kind="query", panel="A", family="[2, 6, m]")
    B = D.rows("e3_structure", kind="query", panel="B", family="[2, 6, 2]")

    def summ(rr, key):
        vals = sorted({r["sweep_val"] for r in rr})
        med, lo, hi, n = [], [], [], []
        for v in vals:
            s = [r[key] for r in rr if r["sweep_val"] == v]
            med.append(D.median(s))
            lo.append(min(s))
            hi.append(max(s))
            n.append(len(s))
        return vals, med, lo, hi, n
    am = summ(A, "stars_out")
    bg = summ(B, "stars_out")
    # time ratio across m, per query point (max over points)
    bypt = {}
    for r in A:
        bypt.setdefault(r["point_idx"], []).append(r["secs"])
    tr = max(max(v) / min(v) for v in bypt.values())
    bt = summ(B, "secs")
    edges = summ(A, "edges_total")
    PROV.put("f/m_stars", dict(m=am[0], median=am[1], min=am[2], max=am[3], n=am[4]),
             D.filt_str("e3_structure", kind="query", panel="A", family="[2, 6, m]"),
             field="stars_out", reducer="median/min/max by sweep_val")
    PROV.put("f/G_stars", dict(G=bg[0], median=bg[1], min=bg[2], max=bg[3], n=bg[4]),
             D.filt_str("e3_structure", kind="query", panel="B", family="[2, 6, 2]"),
             field="stars_out", reducer="median/min/max by sweep_val")
    PROV.put("f/m_time_ratio", tr,
             D.filt_str("e3_structure", kind="query", panel="A", family="[2, 6, m]"),
             field="secs", reducer="max over points of max/min over m")
    PROV.put("f/G_secs", dict(G=bt[0], min=bt[2], max=bt[3]),
             D.filt_str("e3_structure", kind="query", panel="B", family="[2, 6, 2]"),
             field="secs", reducer="min/max by sweep_val")
    PROV.put("f/m_edges", dict(m=edges[0], edges=edges[1]),
             D.filt_str("e3_structure", kind="query", panel="A", family="[2, 6, m]"),
             field="edges_total")
    return dict(m=am, G=bg, tr=tr, Gt=bt, edges=edges)


def panel_f(ax, d):
    for key, ls, lab in (("m", "-", "m"), ("G", (0, (3, 1.6)), "G")):
        v, med, lo, hi, _ = d[key]
        ax.fill_between(v, lo, hi, color=C_EXACT, alpha=0.35, lw=0, zorder=1)
        ax.plot(v, med, color=INK, lw=0.7, ls=ls, zorder=2)
        ax.plot(v, med, ls="none", marker="o", ms=3.2, mfc=C_EXACT, mec=INK,
                mew=0.45, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([2, 4, 8, 16, 32, 64]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    ax.set_xlim(1.7, 76)
    ax.set_ylim(1.2, 3.5e4)
    ax.yaxis.set_major_locator(FixedLocator([1e1, 1e2, 1e3, 1e4]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"output width $m$  |  grid $G$")
    ax.set_ylabel("exact stars / query", labelpad=0.5)
    # one-letter direct labels name the two sweeps; the times (within
    # f/m_time_ratio across m, f/G_secs across G) are carried by the caption
    vm, mm = d["m"][0], d["m"][3]
    ax.text(vm[-1], max(mm) * 1.9, "$m$", ha="center", va="bottom",
            fontsize=FS, color=INK)
    vg, mg = d["G"][0], d["G"][1]
    ax.text(vg[-1] * 0.8, mg[-1], "$G$", ha="right", va="center",
            fontsize=FS, color=INK)


# ------------------------------------------------------------------ legend

def top_legend(fig):
    def mk(marker, fc, ec, mew=0.5):
        return Line2D([], [], ls="none", marker=marker, ms=3.8, mfc=fc, mec=ec,
                      mew=mew)
    def pt(fc, hatch=None):
        return Patch(facecolor=fc, edgecolor="white", lw=0.3, hatch=hatch)
    # members (the paper's table labels), then the verdict colours of (a)
    hs = [(mk("o", C_EXACT, INK), "exact"),
          (mk("o", C_STAR, C_STAR), "hybrid"),
          (mk("o", "white", C_STAR, 0.9), "approx"),
          (mk("o", C_IBP, C_IBP), "IBP"),
          (mk("o", C_CROWN, C_CROWN), "CROWN"),
          (mk("s", C_PWA, C_PWA), "PWA-MILP"),
          (mk("s", C_EXACT, INK), "MILP"),
          (Line2D([], [], ls="none"), ""),
          (pt(C_ROB), "Robust"),
          (pt(C_FAL), "Falsified"),
          (pt(C_FAL, "//////"), "(attack)"),
          (pt(C_UNK), "Unknown")]
    fig.legend([h for h, _ in hs], [t for _, t in hs], loc="upper center",
               bbox_to_anchor=(0.5, 1.005), ncol=len(hs), handlelength=0.8,
               handleheight=0.8, handletextpad=0.3, columnspacing=0.95,
               borderaxespad=0.1, fontsize=FS_SMALL, frameon=False)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper-figures", default=str(DEFAULT_PAPER))
    args = ap.parse_args()
    style()

    da, db, (dc, ceiling), dd, de, df = (data_a(), data_b(), data_c(), data_d(),
                                         data_e(), data_f())
    fig = plt.figure(figsize=(W_IN, H_IN))
    top_legend(fig)
    # geometry (inches): two rows of axes, titles above each
    yb1, h1 = 1.45, 0.58     # top row axes
    yb2, h2 = 0.26, 0.73     # bottom row axes (top edge unchanged)
    ax_a = ax_at(fig, 0.70, yb1, 0.44, h1)
    ax_a2 = ax_at(fig, 1.40, yb1, 0.44, h1)
    ax_b = ax_at(fig, 2.40, yb1, 1.10, h1)
    ax_c = ax_at(fig, 3.97, yb1, 1.47, h1)
    ax_d = ax_at(fig, 0.36, yb2, h2, h2)
    ax_e = ax_at(fig, 2.47, yb2, 0.80, h2)
    ax_f = ax_at(fig, 4.57, yb2, 0.87, h2)

    panel_a((ax_a, ax_a2), da)
    panel_b(ax_b, db)
    panel_c(ax_c, dc, ceiling)
    panel_d(ax_d, dd)
    legend_d(fig, ax_d, dd)
    panel_e(ax_e, de)
    panel_f(ax_f, df)

    # titles (placed relative to each axes' top-left in figure coordinates)
    def ftitle(ax, letter, text, dx=0.0):
        bb = ax.get_position()
        fig.text(bb.x0 + dx / W_IN, bb.y1 + 0.06 / H_IN,
                 rf"$\bf{{({letter})}}$ {text}", ha="left", va="bottom",
                 fontsize=FS, color=INK)
    ftitle(ax_a, "a", "Verdicts, same 660 queries per regime", dx=-0.64)
    ftitle(ax_b, "b", "What each member returns", dx=-0.32)
    ftitle(ax_c, "c", "Proved vs cost, 120 degree-3 queries", dx=-0.30)
    ftitle(ax_d, "d", "Degree-3 pendulum barrier", dx=-0.30)
    ftitle(ax_e, "e", "784 inputs: certified vs PGD", dx=-0.30)
    ftitle(ax_f, "f", "Exact mode: stars vs $m$ and $G$", dx=-0.40)

    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f"{STEM}.pdf", OUT / f"{STEM}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})  # byte-stable
    fig.savefig(png, dpi=200, metadata={"Software": None})
    plt.close(fig)
    PROV.dump(OUT / f"{STEM}_data.json", meta=dict(
        script="experiments/fig_section6.py", figure="paper Figure 2 "
        "(\\label{fig:competitors}\\label{fig:results})",
        size_in=[W_IN, H_IN], palette="experiments/gen_hero_tikz.py COLORS",
        crown=f"CROWN is beta-CROWN (e19_native_crown member {BETA}), as in "
              "Table 2's CROWN column; not drawn in (b), which has no beta-CROWN row",
        note="every plotted value, with the row filter it was computed from"))
    dst = Path(args.paper_figures)
    if dst.is_dir():
        shutil.copy2(pdf, dst / pdf.name)
        shutil.copy2(png, dst / png.name)
        print(f"copied to {dst}")
    print(f"wrote {pdf}\nwrote {png}\nwrote {OUT / (STEM + '_data.json')}")


if __name__ == "__main__":
    main()
