"""Appendix figure (fig:app-range): the two output-range benchmarks, per box.

Eight panels in two rows, drawn at the ICLR text width (5.5 in) and included
at width=\\textwidth, so every font prints at its nominal size (7.0 pt
titles and labels, 6.5 pt ticks, legends and annotations).  Style, member
colours, markers and labels are those of Figure 2 (experiments/fig_section6.py).

  top row -- CS4, Feynman I.16.6, [2,5,1] KANs, property V1: |N| <= 1 on
  each box of the 8 x 8 cover of [-0.8, 0.8]^2 (64 boxes)
    (a)-(c) the certified margin 1 - max|N| per box (log colour scale) for
        exact (degree 1, no base), hybrid and approx (degree 3 + SiLU); a
        box whose certified max|N| exceeds 1 is not proved and drawn in the
        Unknown grey of Figure 2 with a white cross (approx: 3 boxes)
    (d) degree 3 + SiLU: the certified max|N| of every member of Table 2's
        CS4 row on the 7 boxes that some member does not prove, against the
        sampled max|N| of the same box and the threshold 1
  bottom row -- CS2, the pykan example exp(sin(pi x1) + x2^2), [2,5,1]
  KANs, property Q1: a certified enclosure of N on each box of the 6 x 6
  cover of [-1, 1]^2 (36 boxes)
    (e)-(g) the width ratio (certified / sampled width) per box for exact,
        hybrid and approx, on a log scale of the excess (ratio - 1)
    (h) the width ratio of every box for every member of Table 2's CS2 row,
        both regimes, on the same scale; the bar is the mean over the 36
        boxes, which is the Table 2 entry

Sources (read only; no verifier is run):
  results/e15_matrix.json   rows[kind=box] (every member but CROWN; the
                            'attack' member row carries the sampled range)
  results/e19_native_crown.json rows[kind=box, member=bab-beta-crown] (CROWN,
                            as in Table 2's CROWN column: beta-CROWN)
  results/e5_cs4_feynman.json, results/e5_cs2_toy.json (owner rows of the
                            star-set modes: cross-checked equal per box)
  results/tab_section6.json (Table 2 cells: counts and means cross-checked)
  benchmarks/props/cs4-feynman-*.json, cs2-toy-*.json (box geometry and the
                            input normalisation)

Writes results/figures/app_range.{pdf,png} and app_range_data.json (every
plotted value with its source file, row filter and field).

Usage: python experiments/fig_app_range.py [--copy-to DIR]
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_data as D  # noqa: E402
from s6_data import (C_CROWN, C_EXACT, C_IBP, C_PWA, C_ROB, C_STAR,  # noqa: E402
                     C_UNK, INK, MUT)

OUT = D.RESULTS / "figures"
STEM = "app_range"
BETA = "bab-beta-crown"      # Table 2's CROWN column (beta-CROWN, E19)

W_IN, H_IN = 5.5, 3.74
FS, FS_TICK, FS_SMALL = 7.0, 6.5, 6.5

PROV = D.Prov()

# member key -> (label, colour, marker, filled); Figure 2's encoding
MEMBER = {
    "star-exact": ("exact", C_EXACT, "o", True),
    "star-hybrid": ("hybrid", C_STAR, "o", True),
    "star-approx": ("approx", C_STAR, "o", False),
    "ibp": ("IBP", C_IBP, "o", True),
    BETA: ("CROWN", C_CROWN, "o", True),
    "pwa-milp-K4": ("PWA-MILP", C_PWA, "s", True),
    "exact-milp": ("MILP", C_EXACT, "s", True),
}
# Table 2's members per regime (its column order: star-set modes, IBP, CROWN,
# MILP / PWA-MILP)
MEMBERS = {"pwl": ["star-exact", "star-approx", "ibp", BETA, "exact-milp"],
           "cubic": ["star-hybrid", "star-approx", "ibp", BETA, "pwa-milp-K4"]}
TAB2 = {"star-exact": "star-exact", "star-hybrid": "star-hybrid",
        "star-approx": "star-approx", "ibp": "ibp", BETA: "crown-family",
        "pwa-milp-K4": "pwa-milp-K4", "exact-milp": "exact-milp"}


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


# ------------------------------------------------------------------ loading

def boxes(inst):
    """Box geometry of an instance's box property in PHYSICAL input units
    (the release stores boxes in the normalised input u; x = c + h u)."""
    P = D.bench_props(inst)
    assert len(P["properties"]) == 1
    prop = P["properties"][0]
    c = np.asarray(P["normalisation"]["input"]["x_center"], float)
    h = np.asarray(P["normalisation"]["input"]["x_halfspan"], float)
    out = {}
    for b in prop["boxes"]:
        out[b["idx"]] = (c + h * np.asarray(b["lo"], float),
                         c + h * np.asarray(b["hi"], float))
    assert sorted(out) == list(range(prop["n_boxes"]))
    return prop, out


def member_rows(inst, member):
    """idx -> box row of one member on one instance (E19 for beta-CROWN)."""
    src = "e19_native_crown" if member == BETA else "e15_matrix"
    filt = dict(kind="box", instance=inst, member=member)
    rr = D.rows(src, **filt)
    by = {int(r["qid"].split("-")[1]): r for r in rr}
    assert len(by) == len(rr), (inst, member)
    return by, D.filt_str(src, **filt)


def tab2(group, arm, member):
    """Table 2's cell (results/tab_section6.json, the generator's sidecar)."""
    return D.load("tab_section6")["items"][f"bench/{group}/{arm}/{TAB2[member]}"]["value"]


def sampled(inst, n):
    """idx -> sampled output range of the box (the 'attack' member row of
    E15; the same range is stored on every member row, checked here)."""
    by, src = member_rows(inst, "attack")
    assert sorted(by) == list(range(n))
    s = {i: tuple(r["samp"]["y"]) for i, r in by.items()}
    for m in set(MEMBERS["pwl"] + MEMBERS["cubic"]):
        if m == BETA or (m == "exact-milp" and "cubic" in inst) or \
                (m in ("pwa-milp-K4", "star-hybrid") and "pwl" in inst) or \
                (m == "star-exact" and "cubic" in inst):
            continue
        mb, _ = member_rows(inst, m)
        assert all(tuple(mb[i]["samp"]["y"]) == s[i] for i in s), (inst, m)
    # beta-CROWN (E19) samples the same boxes: its range equals E15's
    bb, _ = member_rows(inst, BETA)
    assert all(np.allclose(bb[i]["samp"]["y"], s[i], rtol=0, atol=0) for i in s), inst
    return s, src


# ------------------------------------------------------------------ CS4 data

CS4 = {"pwl": "cs4-feynman-pwl", "cubic": "cs4-feynman-cubic"}
E5_MODE = {"star-exact": "exact", "star-hybrid": "hybrid", "star-approx": "approx"}


def data_cs4():
    prop, geo = boxes(CS4["pwl"])
    prop3, geo3 = boxes(CS4["cubic"])
    assert prop["rule"] == prop3["rule"] == "abs_y_le"
    thr = float(prop["threshold"])
    assert thr == float(prop3["threshold"]) == 1.0
    assert all(np.array_equal(geo[i][0], geo3[i][0]) and
               np.array_equal(geo[i][1], geo3[i][1]) for i in geo)
    n = prop["n_boxes"]
    PROV.put("cs4/threshold", thr, f"benchmarks/props/{CS4['pwl']}.json properties[V1]",
             field="threshold", rule=prop["rule"])
    PROV.put("cs4/boxes", {i: [geo[i][0].tolist(), geo[i][1].tolist()] for i in geo},
             f"benchmarks/props/{CS4['pwl']}.json properties[V1].boxes",
             field="lo, hi (normalised u) mapped to x = x_center + x_halfspan * u",
             n=n)
    out = dict(geo=geo, thr=thr, n=n, arms={})
    for arm, inst in CS4.items():
        samp, ssrc = sampled(inst, n)
        smax = {i: max(abs(a), abs(b)) for i, (a, b) in samp.items()}
        PROV.put(f"cs4/{arm}/sampled_max_abs", smax, ssrc, field="samp.y",
                 reducer="max(|lo|, |hi|) per box (same range on every member row)")
        arm_d = dict(inst=inst, samp=smax, members={})
        for m in MEMBERS[arm]:
            by, src = member_rows(inst, m)
            assert sorted(by) == list(range(n)), (inst, m)
            cmax, verdict = {}, {}
            for i, r in by.items():
                lo, hi = r["cert"]["y"]
                cm = max(abs(lo), abs(hi))
                cmax[i] = cm
                verdict[i] = r["verdict"]
                # the recorded certified value of the property: 1 - max|y|
                assert abs(r["bound"] - (thr - cm)) <= 1e-12, (inst, m, i)
                assert (r["verdict"] == "PROVED") == (cm <= thr), (inst, m, i)
                assert r["box_sound"] and cm >= smax[i] - 1e-12, (inst, m, i)
            nP = sum(v == "PROVED" for v in verdict.values())
            assert nP == tab2("feynman", arm, m), (inst, m, nP)
            PROV.put(f"cs4/{arm}/{m}/cert_max_abs", cmax, src, field="cert.y",
                     reducer="max(|lo|, |hi|) per box; margin = 1 - value = bound "
                             "(checked)", drawn_as=MEMBER[m][0])
            PROV.put(f"cs4/{arm}/{m}/n_proved", nP, src, field="verdict",
                     reducer="count(PROVED)", denominator=n,
                     table2_check=f"results/tab_section6.json items[bench/feynman/{arm}/"
                                  f"{TAB2[m]}]: equal")
            arm_d["members"][m] = dict(cmax=cmax, verdict=verdict, n_proved=nP)
        out["arms"][arm] = arm_d
    # owner cross-check: E5's star-set rows are the same boxes and bounds
    for arm, m in (("pwl", "star-exact"), ("cubic", "star-hybrid"), ("cubic", "star-approx")):
        filt = dict(kind="v1_box", widths="[2,5,1]", arm=arm, mode=E5_MODE[m])
        e5 = D.rows("e5_cs4_feynman", **filt)
        by, _ = member_rows(CS4[arm], m)
        assert len(e5) == n
        for r in e5:
            i = 8 * r["i"] + r["j"]
            lo, hi = geo[i]
            assert np.allclose([r["u_lo"], r["v_lo"], r["u_hi"], r["v_hi"]],
                               [lo[0], lo[1], hi[0], hi[1]], rtol=0, atol=1e-12)
            assert [r["cert_lo"], r["cert_hi"]] == by[i]["cert"]["y"], (arm, m, i)
            assert r["proved_1"] == (by[i]["verdict"] == "PROVED")
        cfg = D.one("e5_cs4_feynman", kind="v1_config", widths="[2,5,1]", arm=arm,
                    mode=E5_MODE[m])
        cm = out["arms"][arm]["members"][m]
        assert cfg["cert_max_abs"] == max(cm["cmax"].values())
        assert cfg["n_proved_1"] == cm["n_proved"]
        PROV.put(f"cs4/{arm}/{m}/e5_check", dict(cert_max_abs=cfg["cert_max_abs"],
                                                  n_proved=cfg["n_proved_1"]),
                 D.filt_str("e5_cs4_feynman", **filt) + " and rows[kind=v1_config]",
                 field="cert_lo, cert_hi, proved_1; cert_max_abs, n_proved_1",
                 note="E5 bounds equal the E15 bounds on every box (exactly); the "
                      "paper's CS4 paragraph quotes cert_max_abs")
    # (d): the boxes of the degree-3 network that some member does not prove
    c3 = out["arms"]["cubic"]["members"]
    hard = sorted({i for m in c3 for i, v in c3[m]["verdict"].items() if v != "PROVED"})
    ibp_fail = {i for i, v in c3["ibp"]["verdict"].items() if v != "PROVED"}
    assert set(hard) == ibp_fail
    out["hard"] = hard
    PROV.put("cs4/d/boxes", hard, "cs4/cubic/*/cert_max_abs above",
             reducer="boxes with verdict != PROVED for some member of Table 2's "
                     "degree-3 CS4 row (all are IBP's)",
             centres={i: ((geo[i][0] + geo[i][1]) / 2).round(6).tolist() for i in hard})
    return out


# ------------------------------------------------------------------ CS2 data

CS2 = {"pwl": "cs2-toy-pwl", "cubic": "cs2-toy-cubic"}
E5_CFG = {("pwl", "star-exact"): "pwl G=16 / exact",
          ("cubic", "star-hybrid"): "cubic G=5 / hybrid",
          ("cubic", "star-approx"): "cubic G=5 / approx"}


def data_cs2():
    prop, geo = boxes(CS2["pwl"])
    prop3, geo3 = boxes(CS2["cubic"])
    assert prop["rule"] == prop3["rule"] == "enclosure"
    assert all(np.array_equal(geo[i][0], geo3[i][0]) for i in geo)
    n = prop["n_boxes"]
    PROV.put("cs2/boxes", {i: [geo[i][0].tolist(), geo[i][1].tolist()] for i in geo},
             f"benchmarks/props/{CS2['pwl']}.json properties[Q1].boxes",
             field="lo, hi (normalised u) mapped to x = x_center + x_halfspan * u",
             n=n)
    out = dict(geo=geo, n=n, arms={})
    for arm, inst in CS2.items():
        samp, ssrc = sampled(inst, n)
        arm_d = dict(inst=inst, members={})
        for m in MEMBERS[arm]:
            by, src = member_rows(inst, m)
            assert sorted(by) == list(range(n))
            wr = {}
            for i, r in by.items():
                lo, hi = r["cert"]["y"]
                slo, shi = samp[i]
                w = (hi - lo) / (shi - slo)
                assert abs(w - r["width_ratio"]) <= 1e-9 * w, (inst, m, i)
                assert r["box_sound"] and w >= 1 - 1e-12, (inst, m, i)
                wr[i] = r["width_ratio"]
            mean = float(np.mean([wr[i] for i in range(n)]))
            agg_src = "e19_native_crown" if m == BETA else "e15_matrix"
            agg = D.one(agg_src, kind="agg", instance=inst, member=m)
            assert abs(mean - agg["mean_width_ratio"]) <= 1e-12, (inst, m)
            t2 = tab2("pykan", arm, m)
            assert abs(mean - t2) <= 1e-12, (inst, m, mean, t2)
            capped = set()
            if m == BETA:
                capped = {i for i, r in by.items() if r["timed_out"]}
                assert {f"Q1-{i}" for i in capped} == set(agg["timed_out_qids"])
                assert len(capped) == agg["n_timed_out"]
            PROV.put(f"cs2/{arm}/{m}/width_ratio", wr, src, field="width_ratio",
                     reducer="per box (certified width / sampled width; recomputed "
                             "from cert.y and samp.y: equal)", drawn_as=MEMBER[m][0])
            PROV.put(f"cs2/{arm}/{m}/mean_width_ratio", mean, src,
                     field="width_ratio", reducer="mean over boxes", denominator=n,
                     agg_check=f"{D.filt_str(agg_src, kind='agg', instance=inst, member=m)}"
                               " mean_width_ratio: equal",
                     table2_check=f"results/tab_section6.json items[bench/pykan/{arm}/"
                                  f"{TAB2[m]}]: equal", table2_printed=f"{mean:.2f}")
            if m == BETA:
                PROV.put(f"cs2/{arm}/{m}/capped", sorted(capped), src,
                         field="timed_out", reducer="boxes stopped at the 60 s limit "
                         "(sound enclosure; drawn hollow)", n=len(capped))
            arm_d["members"][m] = dict(wr=wr, mean=mean, capped=capped)
        out["arms"][arm] = arm_d
    for (arm, m), cfg in E5_CFG.items():
        filt = dict(kind="q1_box", config=cfg)
        e5 = D.rows("e5_cs2_toy", **filt)
        by, _ = member_rows(CS2[arm], m)
        assert len(e5) == n
        for r in e5:
            i = 6 * r["ix"] + r["iy"]
            lo, hi = geo[i]
            assert np.allclose([r["x_lo"], r["y_lo"], r["x_hi"], r["y_hi"]],
                               [lo[0], lo[1], hi[0], hi[1]], rtol=0, atol=1e-12)
            assert [r["cert_lo"], r["cert_hi"]] == by[i]["cert"]["y"], (arm, m, i)
        PROV.put(f"cs2/{arm}/{m}/e5_check", True, D.filt_str("e5_cs2_toy", **filt),
                 field="cert_lo, cert_hi",
                 note="E5 bounds equal the E15 bounds on every box (exactly); the "
                      "width ratios differ only through the sampled range")
    return out


# ------------------------------------------------------------------ colours

# CS4 (a)-(c): proved boxes in the Robust green of Figure 2, deeper for a
# larger certified margin; not proved: Figure 2's Unknown grey
CMAP_M = LinearSegmentedColormap.from_list(
    "margin", ["#eef8f4", "#8fd3bb", C_ROB, "#00543d"], N=256)
# CS2 (e)-(g): one neutral slate hue, darker for a looser enclosure
CMAP_W = LinearSegmentedColormap.from_list(
    "width", ["#f7f8fa", "#a9b6c4", "#56697e", "#1c2a38"], N=256)
M_LO, M_HI = 2e-3, 1.0            # certified margin 1 - max|N|
X_LO, X_HI = 1e-4, 1.0            # excess width ratio (ratio - 1)
NORM_M = LogNorm(M_LO, M_HI)
NORM_W = LogNorm(X_LO, X_HI)


# ------------------------------------------------------------------ panels

def heat(ax, geo, vals, cmap, norm, lim, unproved=()):
    for i, (lo, hi) in geo.items():
        if i in unproved:
            ax.add_patch(Rectangle(lo, *(hi - lo), facecolor=C_UNK,
                                   edgecolor="white", lw=0.4, zorder=2))
            # a white cross as a second cue (the grey is close in lightness
            # to the mid greens under red-green colour-vision deficiency)
            c = (lo + hi) / 2
            ax.plot([c[0]], [c[1]], marker="x", ms=3.2, mew=0.7, color="white",
                    zorder=3)
            continue
        ax.add_patch(Rectangle(lo, *(hi - lo), facecolor=cmap(norm(vals[i])),
                               edgecolor="white", lw=0.4, zorder=1))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([-lim, 0, lim])
    ax.set_yticks([-lim, 0, lim])
    t = [f"{-lim:g}".replace("-", "\N{MINUS SIGN}"), "0", f"{lim:g}"]
    ax.set_xticklabels(t)
    ax.set_yticklabels(t)


def panel_cs4_maps(axs, d):
    specs = [(axs[0], "pwl", "star-exact"), (axs[1], "cubic", "star-hybrid"),
             (axs[2], "cubic", "star-approx")]
    for ax, arm, m in specs:
        md = d["arms"][arm]["members"][m]
        margin = {i: d["thr"] - v for i, v in md["cmax"].items()}
        unp = {i for i, v in md["verdict"].items() if v != "PROVED"}
        pos = [v for i, v in margin.items() if i not in unp]
        assert min(pos) > M_LO and max(pos) <= M_HI, (m, min(pos), max(pos))
        heat(ax, d["geo"], margin, CMAP_M, NORM_M, 0.8, unproved=unp)
        PROV.put(f"cs4/{arm}/{m}/drawn_margin", margin,
                 f"cs4/{arm}/{m}/cert_max_abs", reducer="1 - value; colour: "
                 f"log scale [{M_LO}, {M_HI}]", not_proved=sorted(unp))


def panel_cs4_hard(ax, d):
    """Certified max|N| per member on the boxes some member does not prove."""
    c3 = d["arms"]["cubic"]
    order = ["ibp", BETA, "star-approx", "star-hybrid", "pwa-milp-K4"]
    geo = d["geo"]
    cen = {i: (geo[i][0] + geo[i][1]) / 2 for i in d["hard"]}
    # rows grouped by corner ((+,+) first), then by sampled max, descending
    rows = sorted(d["hard"], key=lambda i: (-np.sign(cen[i].sum()),
                                           -c3["samp"][i]))
    XL, XR = 0.90, 1.12
    ax.axvspan(1.0, XR, color="#f2f2f2", lw=0, zorder=0)
    ax.axvline(d["thr"], color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    off = np.linspace(-0.32, 0.32, len(order))
    clipped = []
    for y, i in enumerate(rows):
        s = c3["samp"][i]
        ax.plot([s, s], [y - 0.44, y + 0.44], color=MUT, lw=0.8,
                solid_capstyle="butt", zorder=2)
        for dy, m in zip(off, order):
            lab, col, mk, filled = MEMBER[m]
            v = c3["members"][m]["cmax"][i]
            x = min(v, XR)
            ax.plot([s, x], [y + dy, y + dy], color=col, lw=0.5, alpha=0.55,
                    zorder=2.5, solid_capstyle="butt")
            if v > XR:   # off-scale: a triangle on the right edge, value printed
                clipped.append((i, m, v))
                ax.plot([XR], [y + dy], marker=">", ms=3.0, mfc=col, mec=col,
                        mew=0.4, zorder=4, clip_on=False)
                ax.text(XR - 0.006, y + dy, f"{v:.2f}", ha="right",
                        va="center", fontsize=FS_SMALL, color=INK, zorder=5,
                        bbox=dict(facecolor="#f2f2f2", edgecolor="none", pad=0.3))
                continue
            ax.plot([x], [y + dy], marker=mk, ms=2.7,
                    mfc=col if filled else "white", mec=col if col != C_EXACT else INK,
                    mew=0.4 if filled else 0.7, zorder=4)
    ax.text(1.0 + 0.004, -0.72, "not proved", ha="left", va="center",
            fontsize=FS_SMALL, color=MUT, style="italic")
    ax.set_xlim(XL, XR)
    ax.set_ylim(len(rows) - 0.45, -1.05)
    ax.set_yticks(range(len(rows)))
    lab = []
    for i in rows:
        c = cen[i]
        lab.append("(" + ", ".join(f"{v:.1f}".replace("-", "\N{MINUS SIGN}")
                                   for v in c) + ")")
    ax.set_yticklabels(lab)
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_ylabel(r"box centre $(x_1, x_2)$", labelpad=1.5)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0.9, 0.95, 1.0, 1.05, 1.1])
    ax.set_xticklabels(["0.90", "", "1.00", "", "1.10"])
    ax.set_xlabel(r"certified max $|N|$")
    PROV.put("cs4/d/rows", rows, "cs4/d/boxes", reducer="row order (top to bottom)",
             labels=lab)
    PROV.put("cs4/d/off_scale", [dict(box=i, member=m, value=v) for i, m, v in clipped],
             "cs4/cubic/<member>/cert_max_abs", reducer=f"values above the axis "
             f"limit {XR}, drawn as a triangle at the edge with the value printed")
    PROV.put("cs4/d/axis", [XL, XR], "layout")


def panel_cs2_maps(axs, d):
    specs = [(axs[0], "pwl", "star-exact"), (axs[1], "cubic", "star-hybrid"),
             (axs[2], "cubic", "star-approx")]
    for ax, arm, m in specs:
        wr = d["arms"][arm]["members"][m]["wr"]
        ex = {i: max(v - 1.0, X_LO) for i, v in wr.items()}
        assert max(v - 1.0 for v in wr.values()) <= X_HI, m
        heat(ax, d["geo"], ex, CMAP_W, NORM_W, 1.0)
        PROV.put(f"cs2/{arm}/{m}/drawn_excess", ex, f"cs2/{arm}/{m}/width_ratio",
                 reducer=f"max(ratio - 1, {X_LO}); colour: log scale [{X_LO}, {X_HI}]",
                 n_at_floor=sum(v - 1.0 < X_LO for v in wr.values()))


def panel_cs2_strip(axs, d):
    """Width ratio per box for every member, one block per regime."""
    rowsets = {"pwl": ["ibp", BETA, "star-approx", "star-exact", "exact-milp"],
               "cubic": ["ibp", BETA, "star-approx", "star-hybrid", "pwa-milp-K4"]}
    labels = ["IBP", "CROWN", "approx", "exact | hybrid", "MILP | PWA-MILP"]
    n = d["n"]
    jit = np.array([((7 * i) % 9 - 4) / 4.0 for i in range(n)]) * 0.27
    for k, (ax, arm, head) in enumerate(zip(axs, ("pwl", "cubic"),
                                            ("degree 1, no base", "degree 3 + SiLU"))):
        floor_n = {}
        for y, m in enumerate(rowsets[arm]):
            lab, col, mk, filled = MEMBER[m]
            md = d["arms"][arm]["members"][m]
            xs = np.array([max(md["wr"][i] - 1.0, X_LO) for i in range(n)])
            floor_n[m] = int(sum(md["wr"][i] - 1.0 < X_LO for i in range(n)))
            cap = md["capped"]
            for i in range(n):
                hollow = (not filled) or (i in cap)
                ax.plot([xs[i]], [y + jit[i]], marker=mk, ms=2.2, ls="none",
                        mfc="white" if hollow else col,
                        mec=INK if col == C_EXACT else col,
                        mew=0.55 if hollow else 0.3, alpha=0.9, zorder=3)
            mean = md["mean"]
            ax.plot([mean - 1.0] * 2, [y - 0.40, y + 0.40], color=INK, lw=1.1,
                    solid_capstyle="butt", zorder=4)
            if k == 0:
                ax.text(-0.04, y, labels[y], transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=FS_SMALL, color=INK)
        PROV.put(f"cs2/h/{arm}/n_at_floor", floor_n, f"cs2/{arm}/<member>/width_ratio",
                 reducer=f"boxes with ratio - 1 < {X_LO}, drawn at ratio - 1 = {X_LO} "
                         "(the 1.0001 minor tick)")
        ax.text(0.5, -0.80, head, ha="center", va="bottom", fontsize=FS_SMALL,
                style="italic", color=MUT, transform=ax.get_yaxis_transform())
        ax.set_xscale("log")
        ax.set_xlim(X_LO / 1.8, 8.0)
        ax.set_ylim(4.5, -1.35)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-1, 1.0]))
        ax.xaxis.set_minor_locator(FixedLocator([1e-4, 1e-2]))
        ax.set_xticklabels(["1.001", "1.1", "2"])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
    PROV.put("cs2/h/axis", [X_LO / 1.8, 8.0], "layout",
             note="x = width ratio - 1 on a log scale, labelled with the ratio")


def colorbar(fig, cax, cmap, norm, ticks, labels, label, extend_min=False):
    """Horizontal colour bar; its label sits to the left of the bar."""
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm,
                                          orientation="horizontal",
                                          extend="min" if extend_min else "neither",
                                          extendfrac=0.03)
    cb.outline.set_linewidth(0.4)
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(length=1.6, width=0.4, pad=1.2, labelsize=FS_TICK)
    cax.text(-0.05 if not extend_min else -0.08, 0.5, label,
             transform=cax.transAxes, ha="right", va="center",
             fontsize=FS_SMALL, color=INK)
    return cb


# ------------------------------------------------------------------ legend

def top_legend(fig):
    def mk(marker, fc, ec, mew=0.5):
        return Line2D([], [], ls="none", marker=marker, ms=3.8, mfc=fc, mec=ec,
                      mew=mew)
    hs = [(mk("o", C_EXACT, INK), "exact"),
          (mk("o", C_STAR, C_STAR), "hybrid"),
          (mk("o", "white", C_STAR, 0.9), "approx"),
          (mk("o", C_IBP, C_IBP), "IBP"),
          (mk("o", C_CROWN, C_CROWN), "CROWN"),
          (mk("s", C_PWA, C_PWA), "PWA-MILP"),
          (mk("s", C_EXACT, INK), "MILP"),
          (Line2D([], [], ls="none"), ""),
          ((Patch(facecolor=C_UNK, edgecolor="white", lw=0.3),
            Line2D([], [], ls="none", marker="x", ms=3.0, mew=0.7, color="white")),
           "not proved"),
          (Line2D([], [], color=MUT, lw=0.8, marker="|", ms=5, mew=0.8, ls="none"),
           r"sampled max $|N|$"),
          (Line2D([], [], color=INK, lw=1.1, marker="|", ms=5, mew=1.1, ls="none"),
           "mean")]
    fig.legend([h for h, _ in hs], [t for _, t in hs], loc="upper center",
               bbox_to_anchor=(0.5, 1.005), ncol=len(hs), handlelength=0.8,
               handleheight=0.8, handletextpad=0.3, columnspacing=0.95,
               borderaxespad=0.1, fontsize=FS_SMALL, frameon=False,
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--copy-to", default=None,
                    help="also copy the PDF and PNG into this directory")
    args = ap.parse_args()
    style()
    d4, d2 = data_cs4(), data_cs2()

    fig = plt.figure(figsize=(W_IN, H_IN))
    top_legend(fig)
    # geometry (inches): per row, three heat maps over a horizontal colour
    # bar on the left, and one detail panel on the right; the map pitch
    # (HM + GAP = 1.14 in) holds the longest two-line title with a clear gap
    HM, X0, XM = 0.78, 0.325, 3.385   # heat-map size; left / right edge of maps
    GAP = (XM - X0 - 3 * HM) / 2
    xs = [X0 + k * (HM + GAP) for k in range(3)]
    RL = 3.745                        # left edge of the right-hand titles
    RX4, RX2, RR = 4.125, 4.20, 5.45  # (d) / (h) axes left edge; right edge
    RRH, HG = 5.48, 0.12              # (h): right edge; gap between its blocks
    CBH = 0.055                       # colour-bar thickness
    cb2y = 0.14                       # colour bars (bottom edge)
    y2 = cb2y + CBH + 0.30            # heat maps (bottom edge)
    top2 = y2 + HM
    cb1y = top2 + 0.68
    y1 = cb1y + CBH + 0.30
    top1 = y1 + HM

    a = [ax_at(fig, x, y1, HM, HM) for x in xs]
    e = [ax_at(fig, x, y2, HM, HM) for x in xs]
    d_bot = top2 + 0.33 + 0.13 + 0.32
    ad = ax_at(fig, RX4, d_bot, RR - RX4, top1 - d_bot)
    h_bot = 0.30
    hw = (RRH - RX2 - HG) / 2
    ah = [ax_at(fig, RX2, h_bot, hw, top2 - h_bot),
          ax_at(fig, RX2 + hw + HG, h_bot, hw, top2 - h_bot)]

    panel_cs4_maps(a, d4)
    panel_cs4_hard(ad, d4)
    panel_cs2_maps(e, d2)
    panel_cs2_strip(ah, d2)

    for k, ax in enumerate(a + e):
        ax.set_xlabel(r"$x_1$", labelpad=1.0)
        if k % 3:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"$x_2$", labelpad=0.5)
    ah[0].set_xlabel("width ratio (certified / sampled)")
    ah[0].xaxis.set_label_coords(1.0 + HG / 2 / hw, -0.20 * 0.84 / (top2 - h_bot))

    cbx0, cbw = xs[1], XM - xs[1]
    colorbar(fig, ax_at(fig, cbx0, cb1y, cbw, CBH), CMAP_M, NORM_M,
             [0.01, 0.1, 1.0], ["0.01", "0.1", "1"],
             r"certified margin $1-\max|N|$")
    colorbar(fig, ax_at(fig, cbx0, cb2y, cbw, CBH), CMAP_W, NORM_W,
             [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
             ["1.0001", "1.001", "1.01", "1.1", "2"],
             "width ratio (certified / sampled)", extend_min=True)

    # row banners: the benchmark, the networks and the property
    def banner(y, text):
        fig.text(0.02 / W_IN, y / H_IN, text, ha="left", va="bottom",
                 fontsize=FS, color=INK)
    banner(top1 + 0.33,
           r"$\bf{CS4}$   Feynman I.16.6, $[2,5,1]$ KANs.   Property V1: "
           r"$|N|\leq1$ on each box of the $8\times8$ cover of $[-0.8,0.8]^2$ "
           r"($64$ boxes)")
    banner(top2 + 0.33,
           r"$\bf{CS2}$   pykan example, $[2,5,1]$ KANs.   Property Q1: a certified "
           r"enclosure of $N$ on each box of the $6\times6$ cover of $[-1,1]^2$ "
           r"($36$ boxes)")

    def ftitle(ax, letter, l1, l2=None, dx=0.0, y_top=None):
        bb = ax.get_position()
        y = (bb.y1 if y_top is None else y_top / H_IN) + 0.05 / H_IN
        fig.text(bb.x0 + dx / W_IN, y + (0.115 / H_IN if l2 else 0),
                 rf"$\bf{{({letter})}}$ {l1}", ha="left", va="bottom",
                 fontsize=FS, color=INK)
        if l2:
            fig.text(bb.x0 + dx / W_IN, y, l2, ha="left", va="bottom",
                     fontsize=FS_SMALL, color=MUT)

    # titles: benchmark and regime (line 1); mode, property and result (line 2)
    R1, R3 = "degree 1, no base", "degree 3 + SiLU"
    c4 = {arm: d4["arms"][arm]["members"] for arm in ("pwl", "cubic")}
    ftitle(a[0], "a", f"CS4, {R1}",
           f"exact: V1 proved on {c4['pwl']['star-exact']['n_proved']}/{d4['n']}")
    ftitle(a[1], "b", f"CS4, {R3}",
           f"hybrid: V1 proved on {c4['cubic']['star-hybrid']['n_proved']}/{d4['n']}")
    ftitle(a[2], "c", f"CS4, {R3}",
           f"approx: V1 proved on {c4['cubic']['star-approx']['n_proved']}/{d4['n']}")
    ftitle(ad, "d", f"CS4 V1, {R3}",
           f"the {len(d4['hard'])} boxes that some member does not prove",
           dx=RL - RX4, y_top=top1)
    c2 = {arm: d2["arms"][arm]["members"] for arm in ("pwl", "cubic")}
    ftitle(e[0], "e", f"CS2, {R1}",
           f"exact: Q1, mean ratio {c2['pwl']['star-exact']['mean']:.2f}")
    ftitle(e[1], "f", f"CS2, {R3}",
           f"hybrid: Q1, mean ratio {c2['cubic']['star-hybrid']['mean']:.2f}")
    ftitle(e[2], "g", f"CS2, {R3}",
           f"approx: Q1, mean ratio {c2['cubic']['star-approx']['mean']:.2f}")
    ftitle(ah[0], "h", "CS2 Q1, both regimes",
           "width ratio of every box and every member", dx=RL - RX2,
           y_top=top2)
    for key, arm, m in (("a", "pwl", "star-exact"), ("b", "cubic", "star-hybrid"),
                        ("c", "cubic", "star-approx")):
        PROV.put(f"title/{key}", f"{c4[arm][m]['n_proved']}/{d4['n']}",
                 f"cs4/{arm}/{m}/n_proved",
                 text=f"{MEMBER[m][0]}: V1 proved on {c4[arm][m]['n_proved']}/{d4['n']}",
                 note="Table 2 entry")
    for key, arm, m in (("e", "pwl", "star-exact"), ("f", "cubic", "star-hybrid"),
                        ("g", "cubic", "star-approx")):
        PROV.put(f"title/{key}", f"{c2[arm][m]['mean']:.2f}",
                 f"cs2/{arm}/{m}/mean_width_ratio",
                 text=f"{MEMBER[m][0]}: Q1, mean ratio {c2[arm][m]['mean']:.2f}",
                 note="Table 2 entry")

    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f"{STEM}.pdf", OUT / f"{STEM}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None,
                               "Creator": None, "Producer": None})
    fig.savefig(png, dpi=300, metadata={"Software": None})
    plt.close(fig)
    PROV.dump(OUT / f"{STEM}_data.json", meta=dict(
        script="experiments/fig_app_range.py",
        figure="appendix figure \\label{fig:app-range}", size_in=[W_IN, H_IN],
        palette="experiments/gen_hero_tikz.py COLORS (via s6_data.py)",
        crown=f"CROWN is beta-CROWN (e19_native_crown member {BETA}), as in "
              "Table 2's CROWN column",
        colour_scales=dict(cs4_margin=[M_LO, M_HI], cs2_excess=[X_LO, X_HI]),
        note="every plotted value, with the row filter it was computed from"))
    if args.copy_to:
        dst = Path(args.copy_to)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, dst / pdf.name)
        shutil.copy2(png, dst / png.name)
        print(f"copied to {dst}")
    print(f"wrote {pdf}\nwrote {png}\nwrote {OUT / (STEM + '_data.json')}")


if __name__ == "__main__":
    main()
