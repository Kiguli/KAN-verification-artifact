"""Appendix figure (Appendix B): local robustness on the classifier benchmarks
with 2 to 30 inputs, per task, regime and radius.

Twelve panels, one per (task, regime): the annulus, two-moons and Gaussian-4
tasks and the three UCI datasets (Dry Bean, MAGIC, WDBC), each in the degree-1
no-base and the degree-3 + SiLU regime.  Each pair of panels (the two regimes
of one task) sits under a header that names the task, the network widths and
the property; each panel title names the regime.  Drawn at the ICLR text width
(5.5 in) and included at width=\\textwidth, so every font prints at its
nominal size (7.0 pt titles and labels, 6.5 pt ticks, legend and notes).

In every panel, one group per radius eps (categorical x axis, the released
radii; nothing is interpolated between radii):
  * the grey bar across the group is the ceiling: the fraction of the
    radius's queries WITHOUT a re-executed counterexample (# - F of Table 2,
    per radius), the most any sound method can prove; the tinted rectangle
    above it, up to 1, is the fraction with one (the pooled F of Table 2);
  * one marker per Table 2 member: the fraction of the radius's queries the
    member proves ROBUST.  Degree 1: exact, approx, IBP, CROWN, MILP;
    degree 3 + SiLU: hybrid, approx, IBP, CROWN, PWA-MILP (K = 4), dodged
    left to right in that (Table 2) order.  IBP is IBP + final-layer elision
    and CROWN is beta-CROWN, as in Table 2.

Data (read only; nothing is re-run):
  results/e15_matrix.json   rows[kind=query, instance=<inst>] (member, qid,
                            eps, verdict, cex_confirmed): every member but
                            CROWN, and the pooled F per query (a query is
                            falsified iff some row of that qid, of any member
                            or the attack pseudo-member, is FALSIFIED with
                            cex_confirmed); checked against rows[kind=agg]
                            (n_proved) and rows[kind=pooled_f] (pooled_f)
  results/e19_native_crown.json  rows[kind=query, instance=<inst>,
                            member=bab-beta-crown] (verdict), matched to the
                            E15 rows by qid (same pos, idx, eps, label and
                            attack margin); checked against rows[kind=agg]
  results/tab_section6.json items bench/<group>/<arm>/<member> (Table 2's
                            cells): the per-radius counts must sum to them

Member colours and markers are Figure 2's (s6_data, parsed from
gen_hero_tikz.py); the verdict colour of the tinted region is Figure 2's
Falsified colour.  The 784-input networks are in Figure 2(e) and are not
repeated here.

Writes results/figures/app_robustness.{pdf,png} and
results/figures/app_robustness_data.json (every plotted value with its source
file, row filter, field and reducer).

Usage: python experiments/fig_app_robustness.py
"""

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_data as D  # noqa: E402
from s6_data import (C_CROWN, C_EXACT, C_FAL, C_IBP, C_PWA, C_STAR,  # noqa: E402
                     INK, MUT)

OUT = D.RESULTS / "figures"
STEM = "app_robustness"

BETA = "bab-beta-crown"   # Table 2's CROWN column (E19)

W_IN, H_IN = 5.5, 4.25
FS, FS_TICK, FS_SMALL = 7.0, 6.5, 6.5
C_CEIL = "#cfcfcf"                                   # Figure 2(e)'s ceiling grey
C_FTINT = matplotlib.colors.to_rgba(C_FAL, 0.13)     # falsified region

# (task key in Table 2's sidecar, E15 instance stem, task label, x-axis unit)
TASKS = [("annulus", "e1-annulus", "Annulus", "in"),
         ("moons", "cs5-moons", "Two-moons", "in"),
         ("gauss4", "cs5b-tab4", "Gaussian-4", "in"),
         ("uci", "drybean", "Dry Bean (UCI)", "sd"),
         ("uci", "magic", "MAGIC (UCI)", "sd"),
         ("uci", "wdbc", "WDBC (UCI)", "sd")]
REGIME = {"pwl": "degree 1, no base", "cubic": "degree 3 + SiLU"}

# Table 2's members per regime, in its column order (the dodge order):
# (member key in E15/E19, Table 2 sidecar key, label, colour, face, edge, marker)
MEMBERS = {
    "pwl": [("star-exact", "star-exact", "exact", C_EXACT, C_EXACT, INK, "o"),
            ("star-approx", "star-approx", "approx", C_STAR, "white", C_STAR, "o"),
            ("ibp-elide", "ibp", "IBP", C_IBP, C_IBP, C_IBP, "o"),
            (BETA, "crown-family", "CROWN", C_CROWN, C_CROWN, C_CROWN, "o"),
            ("exact-milp", "exact-milp", "MILP", C_EXACT, C_EXACT, INK, "s")],
    "cubic": [("star-hybrid", "star-hybrid", "hybrid", C_STAR, C_STAR, C_STAR, "o"),
              ("star-approx", "star-approx", "approx", C_STAR, "white", C_STAR, "o"),
              ("ibp-elide", "ibp", "IBP", C_IBP, C_IBP, C_IBP, "o"),
              (BETA, "crown-family", "CROWN", C_CROWN, C_CROWN, C_CROWN, "o"),
              ("pwa-milp-K4", "pwa-milp-K4", "PWA-MILP", C_PWA, C_PWA, C_PWA, "s")],
}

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


# ------------------------------------------------------------------ data

def data_panel(stem, arm):
    """Per-radius counts of one (task, regime): n, pooled F, ceiling and the
    queries each Table 2 member proves.  Every count is recomputed from the
    query rows and checked against the owners' aggregate rows."""
    inst = f"{stem}-{arm}"
    net = D.one("e15_matrix", kind="net", instance=inst)
    qf = dict(kind="query", instance=inst)
    rr = D.rows("e15_matrix", **qf)
    byq = defaultdict(list)
    for r in rr:
        byq[r["qid"]].append(r)
    eps_of = {}
    for qid, v in byq.items():
        es = {r["eps"] for r in v}
        assert len(es) == 1, (inst, qid, es)
        eps_of[qid] = es.pop()
    # the pooled F, per query, exactly as e15_matrix.aggregate defines it
    fal = {qid for qid, v in byq.items()
           if any(r["verdict"] == "FALSIFIED" and r.get("cex_confirmed") for r in v)}
    pf = D.one("e15_matrix", kind="pooled_f", instance=inst)
    assert len(byq) == pf["n"] and len(fal) == pf["pooled_f"], (inst, len(fal), pf)
    # radii: the released property's, in order
    props = [p for p in D.bench_props(inst)["properties"] if p["kind"] == "robust"]
    assert len(props) == 1
    radii = list(props[0]["radii"])
    assert sorted(set(eps_of.values())) == sorted(radii), (inst, radii)
    assert props[0]["n_queries"] == len(byq)
    # beta-CROWN (E19), matched by qid to the E15 attack rows
    atk = {r["qid"]: r for r in rr if r["member"] == "attack"}
    bf = dict(kind="query", instance=inst, member=BETA)
    beta = {r["qid"]: r for r in D.rows("e19_native_crown", **bf)}
    assert set(beta) == set(byq) == set(atk), inst
    for qid, r in beta.items():
        q = atk[qid]
        assert (r["pos"], r["idx"], r["eps"], r["label"]) == \
            (q["pos"], q["idx"], q["eps"], q["label"]), (inst, qid)
        assert r["attack_margin"] == q["attack_margin"], (inst, qid)
    out = dict(inst=inst, arm=arm, widths=net["widths"], radii=radii,
               n=[], F=[], ceil=[], members={})
    for e in radii:
        qs = [q for q in byq if eps_of[q] == e]
        n, f = len(qs), sum(q in fal for q in qs)
        out["n"].append(n)
        out["F"].append(f)
        out["ceil"].append(n - f)
        PROV.put(f"{inst}/eps={e:g}/n", n, D.filt_str("e15_matrix", **qf, member="attack")
                 + f" with eps={e:g}", reducer="count(qid)")
        PROV.put(f"{inst}/eps={e:g}/F", f, D.filt_str("e15_matrix", **qf) + f" with eps={e:g}",
                 field="verdict, cex_confirmed",
                 reducer="count(qid with some row FALSIFIED and cex_confirmed), "
                         "any member or the attack (the pooled F of Table 2)",
                 denominator=n)
        PROV.put(f"{inst}/eps={e:g}/ceiling", n - f, "n - F of this radius",
                 plotted=(n - f) / n, drawn_as="grey ceiling bar; tinted rectangle above it: F/n")
    for key, t2key, lab, *_ in MEMBERS[arm]:
        counts = []
        for e in radii:
            qs = [q for q in byq if eps_of[q] == e]
            if key == BETA:
                vs = [beta[q]["verdict"] for q in qs]
                src = D.filt_str("e19_native_crown", **bf) + (
                    f" with eps={e:g}, matched by qid to e15_matrix query rows")
            else:
                vs = [r["verdict"] for q in qs for r in byq[q] if r["member"] == key]
                assert len(vs) == len(qs), (inst, key, e)
                src = D.filt_str("e15_matrix", **qf, member=key) + f" with eps={e:g}"
            k = sum(v == "ROBUST" for v in vs)
            # a sound member never proves a query with a re-executed counterexample
            proved = [q for q in qs if (beta[q]["verdict"] if key == BETA else
                      next(r["verdict"] for r in byq[q] if r["member"] == key)) == "ROBUST"]
            assert not (set(proved) & fal), (inst, key, e)
            counts.append(k)
            extra = {}
            if key == "pwa-milp-K4":
                extra["queries_capped"] = sum(
                    (r.get("n_capped") or 0) > 0 for q in qs for r in byq[q]
                    if r["member"] == key)
            PROV.put(f"{inst}/eps={e:g}/{lab}", k, src, field="verdict",
                     reducer="count(ROBUST)", denominator=len(qs),
                     plotted=k / len(qs), member=key,
                     drawn_as=("CROWN (Table 2's CROWN column)" if key == BETA
                               else lab), **extra)
        # the per-radius counts sum to the owner's aggregate
        agg = (D.one("e19_native_crown", kind="agg", instance=inst, member=BETA)
               if key == BETA else
               D.one("e15_matrix", kind="agg", instance=inst, member=key))
        assert sum(counts) == agg["n_proved"], (inst, key, counts, agg["n_proved"])
        out["members"][key] = counts
    return out


def check_table2(panels):
    """The per-radius counts, summed over a Table 2 row's instances, equal
    Table 2's cells (results/tab_section6.json)."""
    t2 = D.load("tab_section6")["items"]
    done = {}
    for gkey, *_ in TASKS:
        for arm in ("pwl", "cubic"):
            if (gkey, arm) in done:
                continue
            ps = [p for (g, a), p in panels.items() if g[0] == gkey and a == arm]
            F = sum(sum(p["F"]) for p in ps)
            assert F == t2[f"bench/{gkey}/{arm}/F"]["value"], (gkey, arm, F)
            cells = {"F": F}
            for key, t2key, lab, *_ in MEMBERS[arm]:
                v = sum(sum(p["members"][key]) for p in ps)
                assert v == t2[f"bench/{gkey}/{arm}/{t2key}"]["value"], (gkey, arm, key, v)
                cells[lab] = v
            N = sum(sum(p["n"]) for p in ps)
            assert N == t2[f"bench/{gkey}/N"]["value"]
            cells["#"] = N
            cells["ceiling"] = N - F
            done[(gkey, arm)] = cells
            PROV.put(f"table2/{gkey}/{arm}", cells,
                     f"results/tab_section6.json items bench/{gkey}/{arm}/*",
                     note="sums of this figure's per-radius counts over the Table 2 "
                          "row's instances; asserted equal to Table 2's cells")
    return done


# ------------------------------------------------------------------ drawing

DODGE_PT = 2.75     # spacing of the dodged member markers, points
MS = 2.7            # marker size, points


def y_limits(pair):
    """Lower y limit, shared by the two regimes of a task: the largest
    multiple of 0.05 at least 0.01 below the lowest plotted fraction (a
    little below 0 when a fraction is 0), and the tick step for it."""
    lo = min(c / n for p in pair for cs in list(p["members"].values()) + [p["ceil"]]
             for c, n in zip(cs, p["n"]))
    lo = -0.04 if lo < 0.01 else int((lo - 0.01) * 20 + 1e-9) / 20.0
    span = 1.0 - max(lo, 0.0)
    step = 0.5 if span > 0.8 else 0.25 if span > 0.32 else 0.1 if span > 0.15 else 0.05
    return lo, step


def ticks_for(lo, step):
    t, v = [], 1.0
    while v >= lo - 1e-9:
        t.append(round(v, 4))
        v -= step
    return sorted(t)


def fmt_tick(v):
    return "0" if v == 0 else ("1" if v == 1 else f"{v:g}")


def panel(ax, p, lo, step, width_in):
    """One (task, regime): a group per radius, with the ceiling as a grey bar
    across the group, the counterexample fraction tinted above it, and one
    dodged marker per member (Table 2 order, left to right).  Nothing is
    interpolated between radii."""
    radii = p["radii"]
    n = p["n"]
    ms = MEMBERS[p["arm"]]
    slot_pt = width_in * 72.0 / len(radii)
    # dodge in points: DODGE_PT, reduced where the radius slots are narrow so
    # that the groups (and their tinted rectangles) never touch
    dpt = min(DODGE_PT, (0.86 * slot_pt - MS - 1.0) / (len(ms) - 1))
    d = dpt / slot_pt                                       # dodge, x units
    half = ((len(ms) - 1) / 2 * dpt + MS / 2 + 0.5) / slot_pt
    for x, (c, m) in enumerate(zip(p["ceil"], n)):
        y = c / m
        if c < m:
            ax.add_patch(Rectangle((x - half, y), 2 * half, 1.0 - y, facecolor=C_FTINT,
                                   edgecolor="none", lw=0, zorder=0.5))
        ax.plot([x - half, x + half], [y, y], color=C_CEIL, lw=2.6,
                solid_capstyle="butt", zorder=1)
    for j, (key, _, lab, col, fc, ec, mk) in enumerate(ms):
        off = (j - (len(ms) - 1) / 2) * d
        ys = [c / m for c, m in zip(p["members"][key], n)]
        ax.plot([x + off for x in range(len(radii))], ys, ls="none", marker=mk,
                ms=MS, mfc=fc, mec=ec, mew=0.7 if fc == "white" else 0.4,
                zorder=3 + 0.1 * j, clip_on=False)
    ax.set_xlim(-0.5, len(radii) - 0.5)
    ax.set_ylim(lo, 1.0 + 0.045 * (1.0 - lo))   # room for the markers at 1
    ax.set_xticks(range(len(radii)))
    ax.set_xticklabels([f"{e:g}" for e in radii])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks(ticks_for(lo, step))
    ax.set_yticklabels([fmt_tick(v) for v in ticks_for(lo, step)])


def top_legend(fig):
    def mk(marker, fc, ec, mew=0.4):
        return Line2D([], [], ls="none", marker=marker, ms=3.8, mfc=fc, mec=ec, mew=mew)
    hs = [(mk("o", C_EXACT, INK), "exact"),
          (mk("o", C_STAR, C_STAR), "hybrid"),
          (mk("o", "white", C_STAR, 0.9), "approx"),
          (mk("o", C_IBP, C_IBP), "IBP"),
          (mk("o", C_CROWN, C_CROWN), "CROWN"),
          (mk("s", C_PWA, C_PWA), "PWA-MILP"),
          (mk("s", C_EXACT, INK), "MILP"),
          (Line2D([], [], ls="none"), ""),
          (Line2D([], [], color=C_CEIL, lw=2.6, solid_capstyle="butt"), "ceiling"),
          (Patch(facecolor=C_FTINT, edgecolor="none"), "counterexample found")]
    fig.legend([h for h, _ in hs], [t for _, t in hs], loc="upper center",
               bbox_to_anchor=(0.5, 1.0 + 0.004), ncol=len(hs), handlelength=0.9,
               handleheight=0.8, handletextpad=0.3, columnspacing=0.95,
               borderaxespad=0.1, fontsize=FS_SMALL, frameon=False)


def main():
    style()
    panels = {}
    for t in TASKS:
        for arm in ("pwl", "cubic"):
            panels[(t, arm)] = data_panel(t[1], arm)
    table2 = check_table2(panels)

    fig = plt.figure(figsize=(W_IN, H_IN))
    top_legend(fig)
    # geometry (inches)
    X0, W, G1, G2 = 0.39, 1.125, 0.075, 0.37
    H, PITCH, YB = 0.66, 1.345, 0.32
    col_x = [X0, X0 + W + G1, X0 + 2 * W + G1 + G2, X0 + 3 * W + 2 * G1 + G2]
    letters = iter("abcdefghijkl")
    lims = {}
    for i, t in enumerate(TASKS):
        row, pc = divmod(i, 2)
        yb = YB + (2 - row) * PITCH
        pair = [panels[(t, "pwl")], panels[(t, "cubic")]]
        assert pair[0]["widths"] == pair[1]["widths"] and pair[0]["radii"] == pair[1]["radii"]
        lo, step = y_limits(pair)
        lims[t[1]] = dict(lower=lo, tick_step=step)
        axs = []
        for k, p in enumerate(pair):
            ax = ax_at(fig, col_x[2 * pc + k], yb, W, H)
            panel(ax, p, lo, step, W)
            if k == 1:
                ax.tick_params(axis="y", labelleft=False)
            if 2 * pc + k == 0:
                # the markers, the ceiling bar and the tint are all fractions
                # of the radius's queries
                ax.set_ylabel("fraction of queries", labelpad=1.5)
            # panel title: the regime
            bb = ax.get_position()
            fig.text(bb.x0, bb.y1 + 0.045 / H_IN,
                     rf"$\bf{{({next(letters)})}}$ {REGIME[p['arm']]}",
                     ha="left", va="bottom", fontsize=FS, color=INK)
            axs.append(ax)
        # pair header: task, widths, property; a rule spans the pair
        b0, b1 = axs[0].get_position(), axs[1].get_position()
        wd = "[" + ",".join(str(w) for w in pair[0]["widths"]) + "]"
        yh = b0.y1 + 0.205 / H_IN
        # the task name in bold text (not mathtext, which would set the
        # hyphen of "Two-moons" as a minus), then the widths and the property
        name, _, src = t[2].partition(" (")
        t1 = fig.text(b0.x0, yh, name, ha="left", va="bottom", fontsize=FS,
                      color=INK, weight="bold")
        w1 = t1.get_window_extent(renderer=fig.canvas.get_renderer()).width
        rest = (f" ({src}" if src else "") + f" ${wd}$: local robustness"
        fig.text(b0.x0 + w1 / fig.bbox.width, yh, rest, ha="left", va="bottom",
                 fontsize=FS, color=INK)
        fig.add_artist(Line2D([b0.x0, b1.x1], [yh - 0.028 / H_IN] * 2,
                              transform=fig.transFigure, color=MUT, lw=0.4))
        # x-axis label, once per pair
        xl = (r"$\ell_\infty$ radius $\varepsilon$" if t[3] == "in" else
              r"$\ell_\infty$ radius $\varepsilon$ (standard deviations)")
        fig.text((b0.x0 + b1.x1) / 2, b0.y0 - 0.185 / H_IN, xl, ha="center",
                 va="top", fontsize=FS, color=INK)

    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f"{STEM}.pdf", OUT / f"{STEM}.png"
    # no producer or creator string (anonymity; as the other appendix figures)
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None,
                               "Creator": None, "Producer": None})
    fig.savefig(png, dpi=200, metadata={"Software": None})
    plt.close(fig)
    PROV.dump(OUT / f"{STEM}_data.json", meta=dict(
        script="experiments/fig_app_robustness.py",
        figure="Appendix B figure \\label{fig:app-robustness}: local robustness, "
               "2-30 inputs, per task, regime and radius",
        size_in=[W_IN, H_IN], palette="experiments/gen_hero_tikz.py COLORS (Figure 2)",
        members={a: [m[2] + " = " + m[0] for m in MEMBERS[a]] for a in MEMBERS},
        crown=f"CROWN is beta-CROWN (e19_native_crown member {BETA}), as in "
              "Table 2's CROWN column; IBP is IBP with final-layer elision (ibp-elide)",
        y_axis="fraction of the radius's queries (markers: proved ROBUST; grey bar: "
               "without a re-executed counterexample); lower limit shared by the "
               "two regimes of a task",
        y_lower_limits=lims,
        table2_sums={f"{g}/{a}": v for (g, a), v in table2.items()},
        note="every plotted value, with the row filter it was computed from"))
    print(f"wrote {pdf}\nwrote {png}\nwrote {OUT / (STEM + '_data.json')}")


if __name__ == "__main__":
    main()
