"""Appendix figure: monotone ordering on CS2 (the pykan example).

The property: for consecutive x2-slabs S_j, S_{j+1} of the input square,
    max_{x in S_j} N(x) <= min_{x in S_{j+1}} N(x),     j = 0, ..., 6,
checked as  certified min over S_{j+1}  -  certified max over S_j  >= 0
(e5_cs2_toy.py: verdict PROVED iff cert_gap >= 0).  Two slab families, the
two cells the paper reports (Appendix B, CS2 paragraph):

  touching   S_j = [-0.2, 0.2] x [0.2 + 0.1 j, 0.3 + 0.1 j]    (cell
             'touching/xhalf=0.2', the specified instance; false for the
             target itself, all 21 checks NOT PROVED)
  separated  S_j = [-0.005, 0.005] x [0.2 + 0.1 j, 0.22 + 0.1 j]  (cell
             'separated/xhalf=0.005'; true, all 7 pairs PROVED per mode)

and three configurations: degree-1 no-base [2,5,1] (G=16) in exact mode,
degree-3 + SiLU [2,5,1] (G=5) in hybrid and in approx mode.

Panels, drawn at the ICLR text width (5.5 in) and included at
width=\\textwidth, so every font prints at its nominal size (7.0 pt banner,
titles and labels; 6.5 pt subtitles, ticks, legends and annotations):

  (a) the two slab families on the input square, over the level sets of the
      degree-1 network N (context only: a forward pass of the released
      network benchmarks/nets/cs2-toy-pwl.npz, checked against the recorded
      slab ranges; no verifier is run)
  (b, c) the certified range [min, max] of N on every slab S_j per
      configuration (bars) and the range of the target f (grey), touching |
      separated (e5_cs2_toy q2_slab rows); the sampled ranges are not drawn
      here (they coincide with the bar ends at this scale) but enter (d, e)
  (d, e) the certified gap Delta_j = min_{S_{j+1}} N - max_{S_j} N per pair
      and configuration (bars from 0), the sampled gap (black tick) and the
      target's gap (grey); the ordering is proved iff Delta_j >= 0
      (e5_cs2_toy q2_pair rows)

A banner names the benchmark, the networks and the property; every panel
title names the case study, the regime and the slab family (the layout of
experiments/fig_app_range.py).  Member colours and fills are Figure 2's
(exact: yellow with a dark edge, hybrid: filled pink, approx: hollow pink),
parsed from gen_hero_tikz.py via s6_data.py.  Reads ONLY
results/e5_cs2_toy.json and, for the context of (a) and a consistency check,
the two released networks and their property files (hash-checked; the
degree-3 rows are checked to belong to cs2-toy-cubic by a dense grid that
lies inside both certified ranges and attains the recorded sampled
extremes).  Writes
results/figures/app_monotone.{pdf,png} and results/figures/
app_monotone_data.json (every plotted value with its source row filter and
field).

Usage: python experiments/fig_app_monotone.py
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s6_data as D  # noqa: E402
from s6_data import C_EXACT, C_ROB, C_STAR, INK, MUT  # noqa: E402

OUT = D.RESULTS / "figures"
STEM = "app_monotone"
SRC = "e5_cs2_toy"

W_IN, H_IN = 5.5, 3.14   # printed at width=\textwidth: scale 1.004
FS, FS_TICK, FS_SMALL = 7.0, 6.5, 6.5

# the two cells the paper reports, and the three configurations
CELLS = [("touching", "touching/xhalf=0.2"),
         ("separated", "separated/xhalf=0.005")]
CONFIGS = [("exact", "pwl G=16 / exact"),
           ("hybrid", "cubic G=5 / hybrid"),
           ("approx", "cubic G=5 / approx")]
# drawing: dodge within a slab / pair, face, edge, edge width
DRAW = {"exact": dict(dx=-0.25, fc=C_EXACT, ec=INK, lw=0.45),
        "hybrid": dict(dx=0.0, fc=C_STAR, ec=C_STAR, lw=0.45),
        "approx": dict(dx=0.25, fc="white", ec=C_STAR, lw=0.8)}
BAR_W = 0.19         # member bar width (slab / pair units)
TICK_W = 0.27        # sampled-gap tick width
TGT_W = 0.84         # target band width
C_TGT = "#d4d4d4"    # the target f
C_PROVED = C_ROB     # the Delta >= 0 region, tinted

PROV = D.Prov()


def style():
    """Figure 2's rcParams (experiments/fig_section6.py)."""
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

def data_cells():
    """Slab and pair rows of the two reported cells, checked against each
    other and against the paper's statements, with provenance."""
    out = {}
    for geom, cell in CELLS:
        slabs, pairs = {}, {}
        for mode, cfg in CONFIGS:
            filt = dict(kind="q2_slab", cell=cell, config=cfg)
            ss = sorted(D.rows(SRC, **filt), key=lambda r: r["j"])
            assert [r["j"] for r in ss] == list(range(8)), (cell, cfg)
            assert all(r["mode"] == mode and r["sound"] for r in ss)
            filt_p = dict(kind="q2_pair", cell=cell, config=cfg)
            pp = sorted(D.rows(SRC, **filt_p), key=lambda r: r["j"])
            assert [r["j"] for r in pp] == list(range(7)), (cell, cfg)
            for r in pp:   # a pair is derived from its two slab rows
                a, b = ss[r["j"]], ss[r["j"] + 1]
                assert r["cert_max_lower"] == a["cert_hi"]
                assert r["cert_min_upper"] == b["cert_lo"]
                assert r["samp_max_lower"] == a["samp_hi"]
                assert r["samp_min_upper"] == b["samp_lo"]
                assert r["true_max_lower"] == a["true_hi"]
                assert r["true_min_upper"] == b["true_lo"]
                assert (r["verdict"] == "PROVED") == (r["cert_gap"] >= 0.0)
                assert r["cert_gap"] <= r["samp_gap"] + 1e-7     # check C6
            slabs[mode], pairs[mode] = ss, pp
            src_s = D.filt_str(SRC, **filt)
            src_p = D.filt_str(SRC, **filt_p)
            for r in ss:
                k = f"{geom}/{mode}/slab{r['j']}"
                PROV.put(k + "/cert", [r["cert_lo"], r["cert_hi"]],
                         src_s + f" j={r['j']}", field="[cert_lo, cert_hi]")
                PROV.put(k + "/sampled", [r["samp_lo"], r["samp_hi"]],
                         src_s + f" j={r['j']}", field="[samp_lo, samp_hi]",
                         note="not drawn; the drawn sampled gaps of (d, e) "
                              "are samp_lo(j+1) - samp_hi(j)")
                if mode == "exact":   # the target's range, one per slab
                    PROV.put(f"{geom}/target/slab{r['j']}",
                             [r["true_lo"], r["true_hi"]], src_s + f" j={r['j']}",
                             field="[true_lo, true_hi]")
                    PROV.put(f"{geom}/slab{r['j']}/box",
                             [[-r["x_half"], r["x_half"]], [r["y_lo"], r["y_hi"]]],
                             src_s + f" j={r['j']}",
                             field="[[-x_half, x_half], [y_lo, y_hi]]")
            for r in pp:
                k = f"{geom}/{mode}/pair{r['j']}"
                PROV.put(k + "/cert_gap", r["cert_gap"], src_p + f" j={r['j']}",
                         field="cert_gap", verdict=r["verdict"])
                PROV.put(k + "/samp_gap", r["samp_gap"], src_p + f" j={r['j']}",
                         field="samp_gap")
                if mode == "exact":
                    PROV.put(f"{geom}/target/pair{r['j']}", r["true_gap"],
                             src_p + f" j={r['j']}", field="true_gap",
                             true_holds=r["true_holds"])
            n_proved = sum(r["verdict"] == "PROVED" for r in pp)
            PROV.put(f"{geom}/{mode}/n_proved", n_proved, src_p, field="verdict",
                     reducer="count(PROVED)", denominator=len(pp))
        # hybrid and approx run on the same degree-3 network: same samples
        for a, b in zip(slabs["hybrid"], slabs["approx"]):
            assert (a["samp_lo"], a["samp_hi"]) == (b["samp_lo"], b["samp_hi"])
        out[geom] = dict(cell=cell, slabs=slabs, pairs=pairs,
                         x_half=slabs["exact"][0]["x_half"])

    # the paper's statements (Appendix B, CS2), re-derived from the rows
    t, s = out["touching"], out["separated"]
    assert t["x_half"] == 0.2 and s["x_half"] == 0.005
    t_all = [r for m in t["pairs"] for r in t["pairs"][m]]
    s_all = [r for m in s["pairs"] for r in s["pairs"][m]]
    assert len(t_all) == 21 and all(r["verdict"] == "NOT PROVED" for r in t_all)
    assert all(not r["true_holds"] for r in t_all)
    assert all(r["samp_gap"] < 0 for r in t_all)       # sampled witnesses
    assert all(r["verdict"] == "PROVED" and r["true_holds"] for r in s_all)
    for m in t["pairs"]:
        assert sum(r["verdict"] == "PROVED" for r in s["pairs"][m]) == 7
    best = max(r["true_gap"] for r in t["pairs"]["exact"])
    assert f"{best:.2f}" == "-1.36", best
    PROV.put("touching/target/best_gap", best,
             D.filt_str(SRC, kind="q2_pair", cell=t["cell"],
                        config=CONFIGS[0][1]),
             field="true_gap", reducer="max over j",
             paper="Appendix B, CS2: 'best true gap -1.36'")
    PROV.put("touching/n_checks_not_proved", len(t_all),
             D.filt_str(SRC, kind="q2_pair", cell=t["cell"]),
             field="verdict", reducer="count(NOT PROVED)",
             paper="Appendix B, CS2: 'all 21 checks ... not proved'")
    return out


def net_hash(net):
    """SHA-256 of the float64 bytes of every coef and w_base (the release's
    weights_sha256, as in experiments/mnist.py)."""
    h = hashlib.sha256()
    for ly in net.layers:
        h.update(np.ascontiguousarray(ly.coef, dtype=np.float64).tobytes())
        if ly.use_base:
            h.update(np.ascontiguousarray(ly.w_base, dtype=np.float64).tobytes())
    return h.hexdigest()


XR, YR, NGRID = (-0.3, 0.3), (0.0, 1.0), (241, 401)


def released(name, arm, use_base):
    """The released network `name` (hash- and metadata-checked) as a map
    x -> N(x) in physical units."""
    from kanverify.kan import KAN   # the released-network loader (forward pass)
    net = KAN.load(D.BENCH / "nets" / f"{name}.npz")
    props = D.bench_props(name)
    idx = {i["name"]: i for i in D.bench_index()["instances"]}[name]
    assert net_hash(net) == idx["weights_sha256"], name
    assert idx["widths"] == [2, 5, 1] and idx["arm"] == arm, name
    assert all(ly.use_base == use_base for ly in net.layers), name
    norm = props["normalisation"]
    assert norm["input"]["x_center"] == [0.0, 0.0]
    assert norm["input"]["x_halfspan"] == [1.0, 1.0]
    mu, sd = norm["output"]["mu"][0], norm["output"]["sd"][0]
    meta = D.load(SRC)["meta"]
    assert (mu, sd) == (meta["mu"], meta["sd"])

    def N(X):
        return mu + sd * net.forward(np.asarray(X, float))[:, 0]
    return N, idx["weights_sha256"]


def slab_grid(N, r):
    """N on the dense 201 x 201 grid of the slab of row r."""
    gx = np.linspace(-r["x_half"], r["x_half"], 201)
    gy = np.linspace(r["y_lo"], r["y_hi"], 201)
    A, B = np.meshgrid(gx, gy, indexing="ij")
    return N(np.stack([A.ravel(), B.ravel()], 1))


def check_cubic(cells):
    """The hybrid and approx rows belong to the released degree-3 + SiLU
    network: its dense grid on every slab lies inside both certified ranges
    and attains exactly the recorded sampled extremes."""
    name = "cs2-toy-cubic"
    N, sha = released(name, "cubic", True)
    worst, dev = 0.0, 0.0
    for geom in ("touching", "separated"):
        for rh, ra in zip(cells[geom]["slabs"]["hybrid"],
                          cells[geom]["slabs"]["approx"]):
            v = slab_grid(N, rh)
            for r in (rh, ra):
                worst = max(worst, r["cert_lo"] - v.min(), v.max() - r["cert_hi"])
            dev = max(dev, abs(v.min() - rh["samp_lo"]), abs(v.max() - rh["samp_hi"]))
    assert worst <= 0.0 and dev <= 1e-12, (worst, dev)
    PROV.put("check/cs2-toy-cubic", True,
             f"benchmarks/nets/{name}.npz (forward pass)", weights_sha256=sha,
             check="hybrid and approx rows: a dense 201x201 grid on each of the "
                   "16 slabs lies inside both certified ranges and attains the "
                   f"recorded sampled extremes (max deviation {dev:.1e})")


def data_context(cells):
    """(a): N of the released degree-1 network on the plotted window, from a
    forward pass (context only), checked against the recorded slab rows:
    a dense grid on every slab must lie inside the certified range."""
    name = "cs2-toy-pwl"
    N, sha = released(name, "pwl", False)
    worst = 0.0
    for geom in ("touching", "separated"):
        for r in cells[geom]["slabs"]["exact"]:
            v = slab_grid(N, r)
            worst = max(worst, r["cert_lo"] - v.min(), v.max() - r["cert_hi"])
    assert worst <= 1e-12, worst
    check_cubic(cells)
    gx = np.linspace(*XR, NGRID[0])
    gy = np.linspace(*YR, NGRID[1])
    A, B = np.meshgrid(gx, gy, indexing="ij")
    Z = N(np.stack([A.ravel(), B.ravel()], 1)).reshape(A.shape)
    PROV.put("a/N_grid", dict(x1=list(XR) + [NGRID[0]], x2=list(YR) + [NGRID[1]],
                              min=float(Z.min()), max=float(Z.max())),
             f"benchmarks/nets/{name}.npz (forward pass, output y = mu + sd * z "
             f"from benchmarks/props/{name}.json)",
             field="N on a linspace grid (x1: lo, hi, n; x2: lo, hi, n)",
             weights_sha256=sha,
             check=f"dense 201x201 grid on each of the 16 slabs lies inside the "
                   f"recorded exact-mode certified range (worst excursion "
                   f"{worst:.1e})")
    return dict(x=gx, y=gy, Z=Z)


# ------------------------------------------------------------------ panels

LEVELS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]


def label_points(ctx):
    """One label position per level, on the contour, outside the touching
    slabs: on the margin columns x1 = -/+0.255 (x2 in [0.3, 0.95]), else on
    the row x2 = 0.165 below S_0 (above the key)."""
    x, y, Z = ctx["x"], ctx["y"], ctx["Z"]
    pts = []
    for L in LEVELS:
        found = None
        for x1 in (-0.255, 0.255):
            col = Z[int(np.argmin(np.abs(x - x1)))]
            ok = (y >= 0.3) & (y <= 0.95)
            k = np.nonzero(ok[:-1] & ((col[:-1] - L) * (col[1:] - L) <= 0))[0]
            if len(k):
                i = k[0]
                t = (L - col[i]) / (col[i + 1] - col[i])
                found = (x1, y[i] + t * (y[i + 1] - y[i]))
                break
        if found is None:
            row = Z[:, int(np.argmin(np.abs(y - 0.165)))]
            k = np.nonzero((row[:-1] - L) * (row[1:] - L) <= 0)[0]
            if len(k):
                i = k[0]
                t = (L - row[i]) / (row[i + 1] - row[i])
                found = (x[i] + t * (x[i + 1] - x[i]), 0.165)
        assert found is not None, L
        pts.append(found)
    return pts


def panel_a(ax, ctx, cells):
    cmap = LinearSegmentedColormap.from_list("n", ["#fbfbfb", "#9fb3c4"])
    # filled bands between the drawn level sets (vector, no raster image)
    ax.contourf(ctx["x"], ctx["y"], ctx["Z"].T, levels=[0.3] + LEVELS + [8.0],
                cmap=cmap, norm=LogNorm(0.4, 7.0), zorder=0)
    cs = ax.contour(ctx["x"], ctx["y"], ctx["Z"].T, levels=LEVELS,
                    colors=[MUT], linewidths=0.35, zorder=1)
    ax.clabel(cs, levels=cs.levels, fmt="%g", fontsize=FS_SMALL,
              inline_spacing=1.0, manual=label_points(ctx))
    PROV.put("a/levels", LEVELS, "contour levels of N (plot setting)")
    for r in cells["touching"]["slabs"]["exact"]:
        h = r["x_half"]
        ax.add_patch(Rectangle((-h, r["y_lo"]), 2 * h, r["y_hi"] - r["y_lo"],
                               fill=False, edgecolor=INK, lw=0.6, zorder=3))
    for r in cells["separated"]["slabs"]["exact"]:
        h = r["x_half"]
        ax.add_patch(Rectangle((-h, r["y_lo"]), 2 * h, r["y_hi"] - r["y_lo"],
                               facecolor=INK, edgecolor=INK, lw=0.4, zorder=4))
    for j in (0, 7):
        r = cells["touching"]["slabs"]["exact"][j]
        ax.text(-0.19, 0.5 * (r["y_lo"] + r["y_hi"]), rf"$S_{j}$",
                ha="left", va="center", fontsize=FS_SMALL, color=INK, zorder=5)
    key = [(Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=0.6),
            rf"touching, $|x_1|\leq{cells['touching']['x_half']:g}$"),
           (Rectangle((0, 0), 1, 1, facecolor=INK, edgecolor=INK, lw=0.4),
            rf"separated, $|x_1|\leq{cells['separated']['x_half']:g}$")]
    leg = ax.legend([h for h, _ in key], [t for _, t in key], loc="lower center",
                    handlelength=0.9, handleheight=0.7, handletextpad=0.4,
                    labelspacing=0.2, borderpad=0.25, borderaxespad=0.15,
                    fontsize=FS_SMALL, frameon=True, fancybox=False,
                    framealpha=0.85, edgecolor="none")
    leg.set_zorder(6)
    ax.set_xlim(*XR)
    ax.set_ylim(*YR)
    ax.set_aspect("equal")
    ax.set_xticks([-0.2, 0, 0.2])
    ax.set_xticklabels(["$-0.2$", "0", "0.2"])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$", labelpad=1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


def bar(ax, x, lo, hi, mode, zorder=3):
    d = DRAW[mode]
    ax.add_patch(Rectangle((x + d["dx"] - BAR_W / 2, lo), BAR_W, hi - lo,
                           facecolor=d["fc"], edgecolor=d["ec"], lw=d["lw"],
                           zorder=zorder))


def panel_range(ax, cell, ylim, yticks):
    for j in range(8):
        t = cell["slabs"]["exact"][j]
        ax.add_patch(Rectangle((j - TGT_W / 2, t["true_lo"]), TGT_W,
                               t["true_hi"] - t["true_lo"], facecolor=C_TGT,
                               edgecolor="none", zorder=1))
        for mode, _ in CONFIGS:
            r = cell["slabs"][mode][j]
            bar(ax, j, r["cert_lo"], r["cert_hi"], mode)
    ax.set_xlim(-0.6, 7.6)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(8))
    ax.set_yticks(yticks)
    ax.set_xlabel(r"slab $S_j$")
    ax.set_ylabel(r"$N$ on $S_j$")


def panel_gap(ax, cell, ylim, yticks, fmt):
    ax.axhspan(0, ylim[1], facecolor=C_PROVED, alpha=0.12, lw=0, zorder=0)
    for j in range(7):
        t = cell["pairs"]["exact"][j]
        ax.add_patch(Rectangle((j - TGT_W / 2, 0), TGT_W, t["true_gap"],
                               facecolor=C_TGT, edgecolor="none", zorder=1))
        for mode, _ in CONFIGS:
            r = cell["pairs"][mode][j]
            bar(ax, j, 0.0, r["cert_gap"], mode)
            x = j + DRAW[mode]["dx"]
            ax.plot([x - TICK_W / 2, x + TICK_W / 2],
                    [r["samp_gap"]] * 2, color=INK, lw=0.7,
                    solid_capstyle="butt", zorder=4)
    ax.axhline(0, color=INK, lw=0.5, zorder=2)
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(7))
    ax.set_yticks(yticks)
    ax.set_yticklabels([fmt(v) for v in yticks])
    ax.set_xlabel(r"pair $(S_j, S_{j+1})$")
    ax.set_ylabel(r"gap $\Delta_j$")


def top_legend(fig):
    def pb(mode):
        d = DRAW[mode]
        return Patch(facecolor=d["fc"], edgecolor=d["ec"], lw=d["lw"])
    hs = [(pb("exact"), "exact (degree 1, no base)"),
          (pb("hybrid"), "hybrid (degree 3 + SiLU)"),
          (pb("approx"), "approx (degree 3 + SiLU)"),
          (Line2D([], [], color=INK, lw=0.7), "sampled gap"),
          (Patch(facecolor=C_TGT, edgecolor="none"), r"target $f$"),
          (Patch(facecolor=C_PROVED, alpha=0.12, edgecolor="none"),
           r"proved ($\Delta_j\geq0$)")]
    fig.legend([h for h, _ in hs], [t for _, t in hs], loc="upper center",
               bbox_to_anchor=(0.5, 1.005), ncol=len(hs), handlelength=1.1,
               handleheight=0.8, handletextpad=0.35, columnspacing=0.85,
               borderaxespad=0.1, fontsize=FS_SMALL, frameon=False)


# ------------------------------------------------------------------ main

def main():
    style()
    cells = data_cells()
    ctx = data_context(cells)

    fig = plt.figure(figsize=(W_IN, H_IN))
    top_legend(fig)
    yb, hb = 0.27, 0.80        # bottom row axes
    yt, ht = 1.63, 0.80        # top row axes
    ha = yt + ht - yb          # (a) spans both rows, equal aspect
    wa = ha * (XR[1] - XR[0]) / (YR[1] - YR[0])
    xa = 0.30
    x1c, x2c, wc = 2.08, 3.92, 1.52
    ax_a = ax_at(fig, xa, yb, wa, ha)
    ax_b = ax_at(fig, x1c, yt, wc, ht)
    ax_c = ax_at(fig, x2c, yt, wc, ht)
    ax_d = ax_at(fig, x1c, yb, wc, hb)
    ax_e = ax_at(fig, x2c, yb, wc, hb)

    panel_a(ax_a, ctx, cells)
    panel_range(ax_b, cells["touching"], (0.4, 5.1), [1, 2, 3, 4, 5])
    panel_range(ax_c, cells["separated"], (0.95, 2.45), [1.0, 1.5, 2.0])
    panel_gap(ax_d, cells["touching"], (-3.1, 0.45), [-3, -2, -1, 0],
              lambda v: f"{v:g}".replace("-", "−"))
    panel_gap(ax_e, cells["separated"], (-0.03, 0.25), [0, 0.1, 0.2],
              lambda v: f"{v:g}")

    # (d): the paper's best target gap, at pair 0
    best = PROV.items["touching/target/best_gap"]["value"]
    ax_d.annotate(rf"best target gap ${best:.2f}$",
                  xy=(-0.42, best), xytext=(0.15, -2.55), fontsize=FS_SMALL,
                  color=INK, ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color=MUT, lw=0.5,
                                  shrinkA=1.0, shrinkB=0.5))
    for ax in (ax_d, ax_e):
        ax.text(-0.5, ax.get_ylim()[1], "proved", ha="left", va="top",
                fontsize=FS_SMALL, color=C_PROVED, style="italic")

    # banner (the benchmark, the networks and the property) and panel titles
    # (benchmark, regime, slab family; then what is drawn), as in the other
    # appendix figures (experiments/fig_app_range.py)
    fig.text(0.02 / W_IN, (yt + ht + 0.37) / H_IN,
             r"$\bf{CS2}$   pykan example, $[2,5,1]$ KANs.   Property: monotone "
             r"ordering $\mathrm{max}_{S_j}N\leq\mathrm{min}_{S_{j+1}}N$ for consecutive "
             r"$x_2$-slabs, $j=0,\dots,6$",
             ha="left", va="bottom", fontsize=FS, color=INK)

    def ftitle(ax, letter, l1, l2, dx=0.0):
        bb = ax.get_position()
        y = bb.y1 + 0.05 / H_IN
        fig.text(bb.x0 + dx / W_IN, y + 0.115 / H_IN,
                 rf"$\bf{{({letter})}}$ {l1}", ha="left", va="bottom",
                 fontsize=FS, color=INK)
        fig.text(bb.x0 + dx / W_IN, y, l2, ha="left", va="bottom",
                 fontsize=FS_SMALL, color=MUT)
    n = {g: {m: PROV.items[f"{g}/{m}/n_proved"]["value"] for m, _ in CONFIGS}
         for g in ("touching", "separated")}
    assert all(len(set(v.values())) == 1 for v in n.values())
    nt, ns = n["touching"]["exact"], n["separated"]["exact"]
    ftitle(ax_a, "a", "CS2, degree 1, no base",
           r"the slabs over the level sets of $N$", dx=-0.28)
    ftitle(ax_b, "b", "CS2, both regimes, touching slabs",
           r"certified range of $N$ on each slab", dx=-0.32)
    ftitle(ax_c, "c", "CS2, both regimes, separated slabs",
           r"certified range of $N$ on each slab", dx=-0.32)
    ftitle(ax_d, "d", "CS2, both regimes, touching slabs",
           f"certified gap: {nt}/7 pairs proved in each mode", dx=-0.32)
    ftitle(ax_e, "e", "CS2, both regimes, separated slabs",
           f"certified gap: {ns}/7 pairs proved in each mode", dx=-0.32)

    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f"{STEM}.pdf", OUT / f"{STEM}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None,
                               "Creator": None, "Producer": None})
    fig.savefig(png, dpi=200, metadata={"Software": None})
    plt.close(fig)
    PROV.dump(OUT / f"{STEM}_data.json", meta=dict(
        script="experiments/fig_app_monotone.py",
        figure="appendix figure \\label{fig:app-monotone}: monotone ordering on CS2",
        size_in=[W_IN, H_IN], palette="experiments/gen_hero_tikz.py COLORS",
        property="Delta_j = certified min of N over S_{j+1} - certified max over "
                 "S_j; PROVED iff Delta_j >= 0 (e5_cs2_toy.py)",
        configs={m: c for m, c in CONFIGS}, cells={g: c for g, c in CELLS},
        note="every plotted value, with the row filter it was read from"))
    print(f"wrote {pdf}\nwrote {png}\nwrote {OUT / (STEM + '_data.json')}")


if __name__ == "__main__":
    main()
