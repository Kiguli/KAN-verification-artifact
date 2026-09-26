"""Appendix figure (fig:app-reach): one-step reachability and reach tubes on CS3.

CS3 is the Lotka--Volterra KAN-ODE: a [2, 10, 2] KAN vector field N in
physical units (prey x1, predator x2) and its explicit Euler step
S(x) = x + dt N(x), dt = 0.01.  Four panels, drawn at the ICLR text width
(5.5 in x 4.2 in) and included at width=\\textwidth, so every font prints at
its nominal size (7.0 pt titles and labels, 6.5 pt ticks, legends and
annotations), in Figure 2's style (experiments/fig_section6.py): its fonts,
member colours, markers and labels.

  top row -- one Euler step (Table B.1 properties R1 and R2)
    (a) R1, two sub-axes: the certified image S(X0) of the initial box
        X0 = [0.9, 1.1]^2 inside the target box T = [0.85, 1.15]^2, with the
        network's one-step images of 1,200 sampled x in X0.  Left: the
        degree-1 no-base network, star-set exact (the union of its stars);
        right: the degree-3 + SiLU network, star-set hybrid (its two stars,
        filled; relaxed separately, they overlap in the darker band, whose
        area is recorded) and approx (one star, dashed).  e5_cs3_lv meta.geom
        '<arm>/<mode>'.euler and cloud.<arm>.euler; r1 rows (stars,
        s_cert_lo/hi, s_width_ratio, s_in_T), the polygon hull checked equal
        to s_cert_lo/hi
    (b) R2 (one-step prey positivity) on the 20 sub-boxes of
        [0.05, 0.15] x [0.1, 4.0]: the certified minimum of x1 after the
        step, one dot per sub-box, for every member of Table 2's CS3 row in
        both regimes, in Figure 2(a)'s two-block layout and row order
        (star-set exact, hybrid and degree-3 approx: e5_cs3_lv r2 rows,
        checked equal to the E15 re-run; degree-1 approx, IBP, MILP and
        PWA-MILP: e15_matrix box rows prop=R2; CROWN = beta-CROWN, as in
        Table 2's CROWN column: e19_native_crown box rows prop=R2
        member=bab-beta-crown)
  bottom row -- the 30-step reach tube (E14)
    (c) the tube of star-set exact on the degree-1 network, merged into its
        box hull after every step (arm pwl/exact/m1): the 31 certified
        boxes Omega_k, the target sets T1, T2, the unsafe boxes U1, U2
        (avoidance proved) and U3 (avoidance refuted), 200 of the 2,000
        sampled network-Euler trajectories, and the counterexample
        trajectory that enters U3, re-executed through the network
        (e14_reachtube_vectors.npz box_pwl_exact_m1, T1..U3, traj_net;
        e14_reachtube rows kind=tube/arm/u3).  The boxes are checked equal
        to the tube rows; the reach steps (10, 26) and the U3 intersection
        steps are re-derived from the drawn boxes and checked equal to the
        arm row; the drawn trajectories are checked to stay in the boxes
    (d) width ratio (certified over sampled width) of the tube per step,
        of x1 (top) and x2 (bottom; the y labels name the ratio, since (c)
        plots the state itself on the same numeric range), for the configurations
        merged after every step (exact on degree 1; hybrid, approx on
        degree 3) and never merged (approx completes 30 steps; exact stops
        at step 2 above 400 stars; hybrid completes step 14 and aborts in
        step 15); e14_reachtube tube rows, width_ratio; arm rows (cont=False)
        K_used, stop_reason; abort row

Member colours and markers (exact, hybrid, approx, IBP, CROWN, PWA-MILP,
MILP) are Figure 2's, parsed from gen_hero_tikz.py through s6_data.py, and
keyed once in the shared legend on top.  Set colours follow Figure 2's
verdict colours: green = target reached (proved), grey hatching = unsafe
set avoided (proved), vermillion = unsafe set entered, with a re-executed
counterexample.

Reads ONLY recorded results (results/e5_cs3_lv.json, e14_reachtube.json,
e14_reachtube_vectors.npz, e15_matrix.json, e19_native_crown.json); nothing
is re-verified here.  Writes results/figures/app_reach.{pdf,png} and
results/figures/app_reach_data.json (every plotted value with its source
file, row filter and field).

Usage: python experiments/fig_app_reach.py
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6_data as D  # noqa: E402
from s6_data import (C_CROWN, C_EXACT, C_FAL, C_IBP, C_PWA, C_ROB,  # noqa: E402
                     C_STAR, INK, MUT)

OUT = D.RESULTS / "figures"
STEM = "app_reach"
BETA = "bab-beta-crown"          # the figure's CROWN (Table 2's CROWN column)
E5, E14, E15, E19 = "e5_cs3_lv", "e14_reachtube", "e15_matrix", "e19_native_crown"
NPZ = D.RESULTS / "e14_reachtube_vectors.npz"

W_IN, H_IN = 5.5, 4.20
FS, FS_TICK, FS_SMALL = 7.0, 6.5, 6.5
C_SAMP = "#8a8a8a"               # sampled points / trajectories
C_UNSAFE = "#9a9a9a"             # unsafe sets whose avoidance is proved
HATCH_FAL = matplotlib.colors.to_rgba(C_FAL, 0.55)   # U3 hatch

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


def geom_str(key):
    return f"results/{E5}.json meta.geom['{key}']"


def rect(lo, hi, **kw):
    return Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], **kw)


# ------------------------------------------------------------------ (a)

def data_r1():
    """R1: the certified one-step images, the target T and X0 (E5-CS3)."""
    meta = D.load(E5)["meta"]
    g = meta["geom"]
    assert meta["dt"] == 0.01 and meta["widths"] == [2, 10, 2]
    assert meta["checks"]["all"] is True
    T = np.asarray(g["target"], float)
    X0 = np.asarray(g["r1_box"], float)
    assert np.allclose(T, [[0.85, 0.85], [1.15, 1.15]], rtol=0, atol=0)
    assert np.allclose(X0, [[0.9, 0.9], [1.1, 1.1]], rtol=0, atol=0)
    PROV.put("dt", meta["dt"], f"results/{E5}.json meta", field="dt")
    PROV.put("widths", meta["widths"], f"results/{E5}.json meta", field="widths")
    PROV.put("r1/T", T.tolist(), geom_str("target"))
    PROV.put("r1/X0", X0.tolist(), geom_str("r1_box"))
    out = dict(T=T, X0=X0)
    for arm, mode in (("pwl", "exact"), ("cubic", "hybrid"), ("cubic", "approx")):
        r = D.one(E5, kind="r1", arm=arm, mode=mode)
        net = D.one(E5, kind="net", arm=arm)
        assert net["degree"] == (1 if arm == "pwl" else 3)
        assert net["use_base"] is (arm == "cubic")
        polys = [np.asarray(p, float) for p in g[f"{arm}/{mode}"]["euler"]]
        assert len(polys) == r["stars"], (arm, mode, len(polys), r["stars"])
        allv = np.vstack(polys)
        # the drawn polygons (rounded to 1e-5 in the source) span the
        # certified box of the row
        assert np.allclose(allv.min(0), r["s_cert_lo"], atol=1e-5, rtol=0)
        assert np.allclose(allv.max(0), r["s_cert_hi"], atol=1e-5, rtol=0)
        assert r["s_in_T"] and r["s_sound"] and not r["split_truncated"]
        assert np.all(np.asarray(r["s_cert_lo"]) >= T[0]) and \
            np.all(np.asarray(r["s_cert_hi"]) <= T[1])
        margin = float(min(np.min(np.asarray(r["s_cert_lo"]) - T[0]),
                           np.min(T[1] - np.asarray(r["s_cert_hi"]))))
        k = f"r1/{arm}/{mode}"
        src = D.filt_str(E5, kind="r1", arm=arm, mode=mode)
        PROV.put(k + "/polygons", dict(n=len(polys), n_vertices=int(len(allv)),
                                       hull_lo=allv.min(0), hull_hi=allv.max(0)),
                 geom_str(f"{arm}/{mode}") + "['euler']",
                 note="every star's one-step image, physical units; hull checked "
                      "equal to s_cert_lo/s_cert_hi of " + src)
        PROV.put(k + "/stars", r["stars"], src, field="stars")
        PROV.put(k + "/s_cert", [r["s_cert_lo"], r["s_cert_hi"]], src,
                 field="s_cert_lo, s_cert_hi", s_in_T=r["s_in_T"])
        PROV.put(k + "/s_width_ratio", r["s_width_ratio"], src,
                 field="s_width_ratio")
        PROV.put(k + "/margin_to_T", margin, src + " and " + geom_str("target"),
                 reducer="min over sides of the distance from s_cert to T")
        out[f"{arm}/{mode}"] = dict(polys=polys, row=r, margin=margin)
    # the darker band in the degree-3 sub-axes: the two hybrid stars are
    # relaxed separately and overlap there; their union lies in approx's star
    # (area estimates on a 700 x 700 grid over the certified box)
    from matplotlib.path import Path as MPath
    hyb = [MPath(P) for P in out["cubic/hybrid"]["polys"]]
    apx = MPath(out["cubic/approx"]["polys"][0])
    lo, hi = out["cubic/approx"]["row"]["s_cert_lo"], out["cubic/approx"]["row"]["s_cert_hi"]
    gx, gy = np.linspace(lo[0], hi[0], 700), np.linspace(lo[1], hi[1], 700)
    G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    cell = (gx[1] - gx[0]) * (gy[1] - gy[0])
    i0, i1, ia = hyb[0].contains_points(G), hyb[1].contains_points(G), apx.contains_points(G)
    ov = float((i0 & i1).sum() * cell)
    assert len(hyb) == 2 and ov > 0
    PROV.put("r1/cubic/hybrid/overlap", dict(
        overlap_area=ov, union_area=float((i0 | i1).sum() * cell),
        approx_area=float(ia.sum() * cell),
        union_grid_points_outside_approx=int(((i0 | i1) & ~ia).sum())),
        geom_str("cubic/hybrid") + "['euler'] and " + geom_str("cubic/approx")
        + "['euler']", reducer="grid estimate (700 x 700 over the approx box)",
        note="the two hybrid stars overlap in the darker band of (a, right)")
    for arm in ("pwl", "cubic"):
        cl = np.asarray(g["cloud"][arm]["euler"], float)
        PROV.put(f"r1/{arm}/samples", dict(n=len(cl), lo=cl.min(0), hi=cl.max(0)),
                 geom_str("cloud") + f"['{arm}']['euler']",
                 note="the network's one-step images of 1,200 sampled x in X0")
        out[f"cloud/{arm}"] = cl
    return out


def panel_r1(ax, d, arm, ylabel=True):
    T, X0 = d["T"], d["X0"]
    ax.add_patch(rect(T[0], T[1], facecolor=matplotlib.colors.to_rgba(C_ROB, 0.07),
                      edgecolor=C_ROB, lw=0.9, zorder=1))
    ax.add_patch(rect(X0[0], X0[1], fill=False, edgecolor=INK, lw=0.6,
                      ls=(0, (1.0, 1.2)), zorder=6))
    if arm == "pwl":
        for P in d["pwl/exact"]["polys"]:
            ax.add_patch(Polygon(P, closed=True, facecolor=C_EXACT,
                                 edgecolor=matplotlib.colors.to_rgba(INK, 0.45),
                                 lw=0.12, zorder=2))
    else:
        for P in d["cubic/hybrid"]["polys"]:
            ax.add_patch(Polygon(P, closed=True,
                                 facecolor=matplotlib.colors.to_rgba(C_STAR, 0.30),
                                 edgecolor=C_STAR, lw=0.5, zorder=2))
        for P in d["cubic/approx"]["polys"]:
            ax.add_patch(Polygon(P, closed=True, fill=False, edgecolor=C_STAR,
                                 lw=0.8, ls=(0, (2.2, 1.2)), zorder=3))
    cl = d[f"cloud/{arm}"]
    ax.scatter(cl[:, 0], cl[:, 1], s=0.15, color=INK, lw=0, alpha=0.5, zorder=5)
    ax.text(T[0][0] + 0.008, T[1][1] - 0.008, "$T$", ha="left", va="top",
            fontsize=FS, color=C_ROB)
    ax.text(X0[1][0] - 0.004, X0[1][1] + 0.005, "$X_0$", ha="right",
            va="bottom", fontsize=FS_SMALL, color=INK)
    ax.set_xlim(0.84, 1.16)
    ax.set_ylim(0.84, 1.16)
    ax.set_aspect("equal")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(FixedLocator([0.9, 1.0, 1.1]))
    ax.set_xlabel("prey $x_1$")
    if ylabel:
        ax.set_ylabel("predator $x_2$", labelpad=1.0)


# ------------------------------------------------------------------ (b)

# rows of (b): (label, regime, source, member, colour, marker, fill)
R2_ROWS = [("IBP", "pwl", "e15", "ibp", C_IBP, "o", "filled"),
           ("CROWN", "pwl", "e19", BETA, C_CROWN, "o", "filled"),
           ("approx", "pwl", "e5x", "star-approx", C_STAR, "o", "hollow"),
           ("exact", "pwl", "e5", "exact", C_EXACT, "o", "ink"),
           ("MILP", "pwl", "e15", "exact-milp", C_EXACT, "s", "ink"),
           ("IBP", "cubic", "e15", "ibp", C_IBP, "o", "filled"),
           ("CROWN", "cubic", "e19", BETA, C_CROWN, "o", "filled"),
           ("approx", "cubic", "e5", "approx", C_STAR, "o", "hollow"),
           ("hybrid", "cubic", "e5", "hybrid", C_STAR, "o", "filled"),
           ("PWA-MILP", "cubic", "e15", "pwa-milp-K4", C_PWA, "s", "filled")]


def data_r2():
    """Certified minimum of the prey coordinate of S on the 20 R2 sub-boxes,
    per member and regime.  Star-set modes from E5 (exact, hybrid, approx on
    degree 3); the degree-1 approx row exists only in E15; the E15 star-set
    rows are checked equal to E5's where both exist."""
    out = []
    e5_boxes = {}
    for arm, mode in (("pwl", "exact"), ("cubic", "hybrid"), ("cubic", "approx")):
        rr = sorted(D.rows(E5, kind="r2", arm=arm, mode=mode), key=lambda r: r["box"])
        assert [r["box"] for r in rr] == list(range(20))
        e5_boxes[(arm, mode)] = rr
        agg = D.one(E5, kind="r2_agg", arm=arm, mode=mode)
        assert agg["proved"] == agg["n_boxes"] == 20
        assert min(r["cert_S0_lo"] for r in rr) == agg["min_cert_S0"]
    # the 20 sub-boxes (x_lo, x_hi, y_lo, y_hi), identical across arms
    geo = [(r["x_lo"], r["x_hi"], r["y_lo"], r["y_hi"])
           for r in e5_boxes[("pwl", "exact")]]
    for key, rr in e5_boxes.items():
        assert [(r["x_lo"], r["x_hi"], r["y_lo"], r["y_hi"]) for r in rr] == geo, key
    PROV.put("r2/boxes", dict(n=20, x=[geo[0][0], geo[0][1]],
                              y=[geo[0][2], geo[-1][3]]),
             D.filt_str(E5, kind="r2"), field="x_lo, x_hi, y_lo, y_hi")
    inst = {"pwl": "cs3-lv-pwl", "cubic": "cs3-lv-cubic"}
    e15_star = {("pwl", "exact"): "star-exact", ("cubic", "hybrid"): "star-hybrid",
                ("cubic", "approx"): "star-approx"}
    for lab, arm, src, mem, col, mk, fill in R2_ROWS:
        if src == "e5":
            rr = e5_boxes[(arm, mem)]
            vals = [r["cert_S0_lo"] for r in rr]
            verd = [r["proved"] for r in rr]
            filt = dict(kind="r2", arm=arm, mode=mem)
            srcs = D.filt_str(E5, **filt)
            field = "cert_S0_lo"
            # E15 re-ran the same boxes from the released files: equal
            q = {int(r["qid"].split("-")[1]): r for r in D.rows(
                E15, kind="box", instance=inst[arm], member=e15_star[(arm, mem)],
                prop="R2")}
            assert sorted(q) == list(range(20))
            dev = max(abs(q[i]["bound"] - vals[i]) for i in range(20))
            assert dev <= 1e-6, (arm, mem, dev)
            extra = dict(e15_check=f"{E15} box rows instance={inst[arm]} "
                         f"member={e15_star[(arm, mem)]} prop=R2: max |diff| {dev:.1e}")
        else:
            name = {"e15": E15, "e5x": E15, "e19": E19}[src]
            filt = dict(kind="box", instance=inst[arm], member=mem, prop="R2")
            q = {int(r["qid"].split("-")[1]): r for r in D.rows(name, **filt)}
            assert sorted(q) == list(range(20)), (name, filt)
            vals = [q[i]["bound"] for i in range(20)]
            verd = [q[i]["verdict"] == "PROVED" for i in range(20)]
            assert all(q[i]["cert"]["S0"][0] == q[i]["bound"] for i in range(20))
            srcs = D.filt_str(name, **filt)
            field = "bound (= cert.S0[0])"
            extra = {}
            if src == "e19":
                extra["drawn_as"] = "CROWN (Table 2's CROWN column)"
        assert all(verd) and all(v > 0 for v in vals), (lab, arm)
        PROV.put(f"r2/{arm}/{lab}", dict(values=vals, min=min(vals), max=max(vals),
                                         proved=sum(verd)),
                 srcs, field=field, reducer="per sub-box 0..19; proved = count",
                 denominator=20, **extra)
        out.append(dict(label=lab, arm=arm, color=col, marker=mk, fill=fill,
                        vals=np.asarray(vals), proved=sum(verd)))
    # the attained (sampled) minimum per sub-box, per network
    for arm, mode in (("pwl", "exact"), ("cubic", "hybrid")):
        rr = e5_boxes[(arm, mode)]
        s = [r["samp_S0_lo"] for r in rr]
        PROV.put(f"r2/{arm}/sampled_min", dict(min=min(s), max=max(s)),
                 D.filt_str(E5, kind="r2", arm=arm, mode=mode), field="samp_S0_lo")
    return out


R2_LABELS = ["IBP", "CROWN", "approx", "exact | hybrid", "MILP | PWA-MILP"]


def panel_r2(axs, rows):
    """Two side-by-side blocks (degree 1 | degree 3 + SiLU) sharing five
    member rows in Figure 2(a)'s order (then the MILP member), labelled once
    on the left; one dot per sub-box (vertical jitter for legibility only)."""
    jit = np.random.default_rng(0).uniform(-0.24, 0.24, 20)
    for k, (ax, arm) in enumerate(zip(axs, ("pwl", "cubic"))):
        rr = [r for r in rows if r["arm"] == arm]
        assert len(rr) == len(R2_LABELS)
        # the violating half-line: prey x1 <= 0 after the step
        ax.add_patch(Rectangle((-1.0, -5.0), 1.0, 20.0, facecolor="white",
                               edgecolor=C_UNSAFE, hatch="//////", lw=0.0,
                               zorder=0))
        ax.axvline(0.0, color=C_UNSAFE, lw=0.6, zorder=1)
        for yy, r in enumerate(rr):
            ax.plot(r["vals"], yy + jit, ls="none", marker=r["marker"], ms=2.3,
                    zorder=3, **mkw(r["color"], r["fill"]))
            if k == 0:
                ax.text(-0.10, yy, R2_LABELS[yy], transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=FS_SMALL, color=INK)
        ax.set_xlim(-0.007, 0.056)
        ax.set_ylim(4.55, -0.55)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(FixedLocator([0.0, 0.025, 0.05]))
        ax.set_xticklabels(["0", "0.025", "0.05"])


def mkw(color, fill):
    """Marker style of a member, as in Figure 2."""
    if fill == "ink":
        return dict(mfc=color, mec=INK, mew=0.35)
    if fill == "hollow":
        return dict(mfc="white", mec=color, mew=0.6)
    return dict(mfc=color, mec=color, mew=0.3)


# ------------------------------------------------------------------ (c)

def data_tube():
    z = np.load(NPZ)
    meta = D.load(E14)["meta"]
    assert meta["dt"] == 0.01 and meta["K_used"] == 30
    arm = "pwl/exact/m1"
    B = z["box_pwl_exact_m1"]
    tube = sorted(D.rows(E14, kind="tube", arm=arm), key=lambda r: r["k"])
    assert [r["k"] for r in tube] == list(range(31)) and B.shape == (31, 2, 2)
    for r in tube:
        assert np.allclose(B[r["k"], 0], r["cert_lo_phys"], rtol=0, atol=1e-12)
        assert np.allclose(B[r["k"], 1], r["cert_hi_phys"], rtol=0, atol=1e-12)
        assert r["esc_net"] == 0
    # the discrete-time run (cont=False); the continuous-time re-run of the
    # same arm (cont=True) is a separate row
    a = D.one(E14, kind="arm", arm=arm, cont=False)
    sets = {nm: z[nm] for nm in ("T1", "T2", "U1", "U2", "U3")}
    for nm, v in sets.items():
        assert np.allclose(v, np.asarray(meta[nm], float), rtol=0, atol=0), nm

    def inside(b, t):
        return bool(np.all(b[0] >= t[0]) and np.all(b[1] <= t[1]))

    def meets(b, u):
        return bool(np.all(b[0] < u[1]) and np.all(b[1] > u[0]))
    # reach: first k at which the whole certified box lies in the target
    kT1 = next(k for k in range(31) if inside(B[k], sets["T1"]))
    kT2 = next(k for k in range(31) if inside(B[k], sets["T2"]))
    assert (kT1, kT2) == (a["k_star_T1"], a["k_star_T2"]) == (10, 26)
    # avoid U1, U2: proved by LP on every branch star (arm row); the drawn
    # boxes do not meet them either
    assert a["avoid_U1"] and a["avoid_U2"]
    assert not any(meets(B[k], sets[u]) for k in range(31) for u in ("U1", "U2"))
    hits = [k for k in range(31) if meets(B[k], sets["U3"])]
    assert hits == a["hits_U3_at"]
    w = D.one(E14, kind="u3", arm="pwl")
    assert w["verdict"] == "AVOID-REFUTED" and w["reexecuted"] and w["confirmed"]
    wt = np.asarray(w["traj"], float)
    assert np.allclose(wt[w["witness_k"]], w["witness_x"], rtol=0, atol=0)
    assert inside(np.array([wt[w["witness_k"]]] * 2), sets["U3"])
    assert not any(inside(np.array([p] * 2), sets["U3"]) for p in wt[:w["witness_k"]])
    tr = z["traj_net"]
    n_traj = int(meta["n_traj"])
    # the drawn trajectories stay in the tube (the E14 gate: 0 escapes)
    esc = sum(int(np.any(tr[:, k, :] < B[k, 0] - 1e-12) or
                  np.any(tr[:, k, :] > B[k, 1] + 1e-12)) for k in range(31))
    assert esc == 0, esc
    npz_s = f"results/{NPZ.name}"
    PROV.put("tube/boxes", dict(n=31, k0=B[0], k10=B[10], k26=B[26], k30=B[30]),
             npz_s + " box_pwl_exact_m1",
             tube_check=D.filt_str(E14, kind="tube", arm=arm)
             + ": cert_lo_phys, cert_hi_phys equal")
    for nm, v in sets.items():
        PROV.put(f"tube/{nm}", v.tolist(), npz_s + f" {nm}",
                 meta_check=f"results/{E14}.json meta.{nm}: equal")
    PROV.put("tube/k_star", dict(T1=kT1, T2=kT2),
             D.filt_str(E14, kind="arm", arm=arm, cont=False),
             field="k_star_T1, k_star_T2",
             note="re-derived from the drawn boxes: equal")
    PROV.put("tube/avoid", dict(U1=a["avoid_U1"], U2=a["avoid_U2"],
                                U3_box_meets_at=hits),
             D.filt_str(E14, kind="arm", arm=arm, cont=False),
             field="avoid_U1, avoid_U2, hits_U3_at")
    PROV.put("tube/u3_witness", dict(x0=w["witness_x0"], k=w["witness_k"],
                                     x=w["witness_x"], reexecuted=w["reexecuted"],
                                     confirmed=w["confirmed"],
                                     source=w["witness_source"]),
             D.filt_str(E14, kind="u3", arm="pwl"),
             field="witness_x0, witness_k, witness_x, traj (31 states)")
    PROV.put("tube/trajectories", dict(drawn=len(tr), of=n_traj, steps=tr.shape[1] - 1,
                                       escapes_from_drawn_boxes=esc),
             npz_s + " traj_net", note="network-Euler trajectories of the "
             "degree-1 network; the first 200 of the 2,000 of the containment gate")
    PROV.put("tube/esc_net_total", a["esc_net_total"],
             D.filt_str(E14, kind="arm", arm=arm, cont=False), field="esc_net_total")
    return dict(B=B, sets=sets, kT1=kT1, kT2=kT2, witness=wt, wk=w["witness_k"],
                traj=tr, n_traj=n_traj)


# x from 0.825 so that the visible strip of U1 (x1 <= 0.89) is wide enough
# to carry its label clear of the spine
TUBE_XL, TUBE_YL = (0.825, 1.445), (0.445, 1.135)


def panel_tube(ax, d):
    S = d["sets"]
    for nm in ("T1", "T2"):
        t = S[nm]
        ax.add_patch(rect(t[0], t[1], facecolor=matplotlib.colors.to_rgba(C_ROB, 0.07),
                          edgecolor=C_ROB, lw=0.8,
                          ls="-" if nm == "T1" else (0, (3.0, 1.5)), zorder=0.5))
    for nm in ("U1", "U2"):
        u = S[nm]
        ax.add_patch(rect(u[0], u[1], facecolor="white", edgecolor=C_UNSAFE,
                          hatch="//////", lw=0.6, zorder=0.6))
    u = S["U3"]
    ax.add_patch(rect(u[0], u[1], facecolor="none", edgecolor=HATCH_FAL,
                      hatch="//////", lw=0.0, zorder=0.6))
    ax.add_patch(rect(u[0], u[1], fill=False, edgecolor=C_FAL, lw=0.6, zorder=0.61))
    # sampled trajectories above the boxes' fill, below their edges
    for t in d["traj"]:
        ax.plot(t[:, 0], t[:, 1], color=C_SAMP, lw=0.18, alpha=0.6, zorder=2,
                solid_capstyle="round")
    B = d["B"]
    for k in range(31):
        ax.add_patch(rect(B[k, 0], B[k, 1],
                          facecolor=matplotlib.colors.to_rgba(C_EXACT, 0.22),
                          edgecolor="none", zorder=1))
    marked = (0, d["kT1"], d["kT2"])
    for k in range(31):
        hi = k in marked
        ax.add_patch(rect(B[k, 0], B[k, 1], fill=False, edgecolor=INK,
                          lw=0.75 if hi else 0.18, alpha=1.0 if hi else 0.55,
                          zorder=4 if hi else 3))
    wt, wk = d["witness"], d["wk"]
    ax.plot(wt[:wk + 1, 0], wt[:wk + 1, 1], color=C_FAL, lw=0.9, zorder=6,
            path_effects=[pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()])
    ax.plot(wt[wk:, 0], wt[wk:, 1], color=C_FAL, lw=0.5, ls=(0, (1.5, 1.2)),
            zorder=6)
    ax.plot([wt[wk, 0]], [wt[wk, 1]], marker="X", ms=4.0, mfc=C_FAL, mec="white",
            mew=0.4, zorder=7)
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    kw = dict(fontsize=FS_SMALL, zorder=8, path_effects=halo)
    ax.text(0.5 * (TUBE_XL[0] + S["U1"][1][0]), 1.128, "$U_1$", ha="center",
            va="top", color=INK, **kw)
    ax.text(0.5 * (TUBE_XL[0] + S["U2"][1][0]), 0.452, "$U_2$", ha="center",
            va="bottom", color=INK, **kw)
    ax.text(1.44, 1.128, "$U_3$", ha="right", va="top", color=C_FAL, **kw)
    ax.text(0.946, 0.558, "$T_1$", ha="left", va="bottom", color=C_ROB, **kw)
    ax.text(1.44, 0.452, "$T_2$", ha="right", va="bottom", color=C_ROB, **kw)
    b0, b1, b2 = B[0], B[d["kT1"]], B[d["kT2"]]
    ax.text(b0[0, 0] + 0.006, b0[1, 1] - 0.006, "$k{=}0$", ha="left", va="top",
            color=INK, **kw)
    for b, kk in ((b1, d["kT1"]), (b2, d["kT2"])):
        ax.text(b[1, 0] + 0.005, b[1, 1] - 0.004, f"$k{{=}}{kk}$", ha="left",
                va="top", color=INK, **kw)
    ax.set_xlim(*TUBE_XL)
    ax.set_ylim(*TUBE_YL)
    ax.xaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1, 1.2, 1.3, 1.4]))
    ax.yaxis.set_major_locator(FixedLocator([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]))
    ax.set_xlabel("prey $x_1$")
    ax.set_ylabel("predator $x_2$", labelpad=1.0)


def legend_tube(ax, d):
    items = [
        (Patch(facecolor=matplotlib.colors.to_rgba(C_EXACT, 0.45), edgecolor=INK,
               lw=0.4), "certified box $\\Omega_k$"),
        (Line2D([], [], color=C_SAMP, lw=0.6),
         f"sampled ({len(d['traj'])} of {d['n_traj']:,})"),
        (Patch(facecolor=matplotlib.colors.to_rgba(C_ROB, 0.10), edgecolor=C_ROB,
               lw=0.8), "target: reached"),
        (Patch(facecolor="white", edgecolor=C_UNSAFE, hatch="//////", lw=0.6),
         "unsafe: avoided"),
        (Patch(facecolor="white", edgecolor=C_FAL, hatch="//////", lw=0.6),
         "unsafe: entered"),
        (Line2D([], [], color=C_FAL, lw=0.9, marker="X", ms=3.6, mfc=C_FAL,
                mec="white", mew=0.4), "counterexample"),
    ]
    ax.legend([h for h, _ in items], [t for _, t in items], loc="upper left",
              bbox_to_anchor=(1.03, 1.0), handlelength=1.3, handleheight=0.9,
              handletextpad=0.4, labelspacing=0.5, borderaxespad=0.0,
              fontsize=FS_SMALL)


# ------------------------------------------------------------------ (d)

WR_ARMS = [  # arm, label, colour, marker fill, linestyle, merged
    ("pwl/exact/m1", "exact", C_EXACT, "ink", "-", True),
    ("cubic/hybrid/m1", "hybrid", C_STAR, "filled", "-", True),
    ("cubic/approx/m1", "approx", C_STAR, "hollow", "-", True),
    ("pwl/exact/mInf", "exact", C_EXACT, "ink", (0, (1.2, 1.0)), False),
    ("cubic/hybrid/mInf", "hybrid", C_STAR, "filled", (0, (1.2, 1.0)), False),
    ("cubic/approx/mInf", "approx", C_STAR, "hollow", (0, (1.2, 1.0)), False),
]


def data_wr():
    out = []
    for arm, lab, col, fill, ls, merged in WR_ARMS:
        rr = sorted(D.rows(E14, kind="tube", arm=arm), key=lambda r: r["k"])
        a = D.one(E14, kind="arm", arm=arm, cont=False)
        ks = [r["k"] for r in rr]
        assert ks == list(range(a["K_used"] + 1)), (arm, ks[-1], a["K_used"])
        wr = np.asarray([r["width_ratio"] for r in rr], float)
        stop = None
        if a["stop_reason"] != "K":
            stop = dict(reason=a["stop_reason"], last_k=a["K_used"])
            if a["numerical_abort"]:
                ab = D.one(E14, kind="abort", arm=arm)
                stop["abort_step"] = ab["abort_step"]
        filt = dict(kind="tube", arm=arm)
        PROV.put(f"wr/{arm}", dict(k=ks, x1=wr[:, 0], x2=wr[:, 1]),
                 D.filt_str(E14, **filt), field="width_ratio",
                 stop=stop, stop_source=D.filt_str(E14, kind="arm", arm=arm, cont=False)
                 + " (K_used, stop_reason; abort row: abort_step)")
        out.append(dict(arm=arm, label=lab, color=col, fill=fill, ls=ls,
                        merged=merged, k=np.asarray(ks), wr=wr, stop=stop))
    ex = next(o for o in out if o["arm"] == "pwl/exact/m1")
    assert abs(ex["wr"][30, 0] - 1.0598) < 5e-5 and abs(ex["wr"][30, 1] - 1.0830) < 5e-5
    ap = next(o for o in out if o["arm"] == "cubic/approx/m1")
    an = next(o for o in out if o["arm"] == "cubic/approx/mInf")
    PROV.put("wr/merge_price_approx_k30", (ap["wr"][30] / an["wr"][30] - 1).tolist(),
             D.filt_str(E14, kind="tube",
                        arm="cubic/approx/m1 | cubic/approx/mInf", k=30),
             field="width_ratio", reducer="merged / never merged - 1 (x1, x2); "
             "the sampled width is common to both arms",
             paper="Table B.4: +5.5% (x1), +6.6% (x2)")
    return out


def panel_wr(axs, series):
    for c, ax in enumerate(axs):
        for s in series:
            k, y = s["k"], s["wr"][:, c]
            ax.plot(k, y, color=INK if s["label"] == "exact" else s["color"],
                    lw=0.6 if s["label"] == "exact" else 0.7, ls=s["ls"],
                    zorder=3 if s["merged"] else 2)
            every = [i for i in range(len(k)) if k[i] % 5 == 0 and
                     (s["stop"] is None or k[i] < k[-1])]
            ax.plot(k[every], y[every], ls="none", marker="o",
                    ms=2.4 if s["merged"] else 1.9, zorder=4,
                    **mkw(s["color"], s["fill"]))
            if s["stop"] is not None:
                ax.plot([k[-1]], [y[-1]], ls="none", marker="x", ms=3.2,
                        mec=INK if s["label"] == "exact" else s["color"],
                        mew=0.8, zorder=5)
        ax.set_xlim(-1.0, 31.5)
        ax.set_ylim(0.985, 1.225)
        ax.yaxis.set_major_locator(FixedLocator([1.0, 1.1, 1.2]))
        ax.set_yticklabels(["1.0", "1.1", "1.2"])
        ax.xaxis.set_major_locator(FixedLocator([0, 10, 20, 30]))
        ex = next(s for s in series if s["arm"] == "pwl/exact/m1")
        v = ex["wr"][30, c]
        ax.text(31.6, v, f"{v:.3f}", ha="left", va="center", fontsize=FS_SMALL,
                color=INK, clip_on=False)
    axs[0].set_xticklabels([])
    axs[1].set_xlabel("Euler step $k$")
    # the y quantity is the width ratio of one coordinate (not the state
    # itself, which (c) plots on the same numeric range)
    axs[0].set_ylabel("$x_1$ width ratio", labelpad=1.0)
    axs[1].set_ylabel("$x_2$ width ratio", labelpad=1.0)
    # key of the line styles, inside the empty upper-left corner of the x1
    # axes; the member markers are in the shared legend
    hs = [Line2D([], [], color=MUT, lw=0.7, ls="-"),
          Line2D([], [], color=MUT, lw=0.7, ls=(0, (1.2, 1.0))),
          Line2D([], [], ls="none", marker="x", ms=3.2, mec=MUT, mew=0.8)]
    axs[0].legend(hs, ["merged every step", "never merged", "run stopped"],
                  loc="upper left", bbox_to_anchor=(0.02, 1.0), handlelength=1.6,
                  handletextpad=0.35, labelspacing=0.12, borderaxespad=0.0,
                  fontsize=FS_SMALL)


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
          (Line2D([], [], ls="none", marker="o", ms=1.8, mfc=INK, mec="none",
                  alpha=0.6), "sampled")]
    fig.legend([h for h, _ in hs], [t for _, t in hs], loc="upper center",
               bbox_to_anchor=(0.5, 1.003), ncol=len(hs), handlelength=0.8,
               handleheight=0.8, handletextpad=0.3, columnspacing=0.95,
               borderaxespad=0.1, fontsize=FS_SMALL, frameon=False)


# ------------------------------------------------------------------ main

LV = "Lotka–Volterra KAN-ODE $[2,10,2]$"


def main():
    style()
    d1, d2, dt, dw = data_r1(), data_r2(), data_tube(), data_wr()
    fig = plt.figure(figsize=(W_IN, H_IN))
    top_legend(fig)
    y1, h1 = 2.50, 1.10          # top row axes
    y2, h2 = 0.30, 1.50          # bottom row axes
    ax_a1 = ax_at(fig, 0.40, y1, h1, h1)
    ax_a2 = ax_at(fig, 1.74, y1, h1, h1)
    ax_b1 = ax_at(fig, 3.84, y1, 0.74, h1)
    ax_b2 = ax_at(fig, 4.72, y1, 0.74, h1)
    ax_c = ax_at(fig, 0.40, y2, 1.90, h2)
    # (d) is two stacked axes, 0.64 in each, so that its three-line title
    # block ends below the top of (c)'s title line
    ax_d1 = ax_at(fig, 4.00, y2 + 0.75, 1.20, 0.64)
    ax_d2 = ax_at(fig, 4.00, y2, 1.20, 0.64)

    panel_r1(ax_a1, d1, "pwl")
    panel_r1(ax_a2, d1, "cubic", ylabel=False)
    panel_r2((ax_b1, ax_b2), d2)
    bb1, bb2 = ax_b1.get_position(), ax_b2.get_position()
    fig.text((bb1.x0 + bb2.x1) / 2, (y1 - 0.20) / H_IN,
             "certified minimum of $x_1$ after one step",
             ha="center", va="top", fontsize=FS, color=INK)
    panel_tube(ax_c, dt)
    legend_tube(ax_c, dt)
    panel_wr((ax_d1, ax_d2), dw)

    def ftitle(ax, letter, l1, l2, dx, up=0.0, l3=None):
        """Bold panel letter and title line, then one or two grey lines
        (benchmark, regime); the title line sits 0.155 in (+up) above the
        axes, or 0.27 in (+up) when there are two grey lines."""
        bb = ax.get_position()
        lines = [l2] if l3 is None else [l2, l3]
        base = 0.04 + up
        for j, t in enumerate(reversed(lines)):
            fig.text(bb.x0 + dx / W_IN, bb.y1 + (base + 0.115 * j) / H_IN, t,
                     ha="left", va="bottom", fontsize=FS_SMALL, color=MUT)
        fig.text(bb.x0 + dx / W_IN,
                 bb.y1 + (base + 0.115 * len(lines)) / H_IN,
                 rf"$\bf{{({letter})}}$ {l1}", ha="left", va="bottom",
                 fontsize=FS, color=INK)

    def head(ax, text, dx=0.0):
        bb = ax.get_position()
        fig.text(bb.x0 + dx / W_IN, bb.y1 + 0.035 / H_IN, text, ha="left",
                 va="bottom", fontsize=FS_SMALL, style="italic", color=MUT)
    ftitle(ax_a1, "a", "CS3 R1: one Euler step maps $X_0$ into $T$",
           LV + r", $\Delta t=0.01$", dx=-0.36, up=0.115)
    head(ax_a1, "degree 1, no base: exact")
    head(ax_a2, "degree 3 + SiLU: hybrid, approx")
    ftitle(ax_b1, "b", "CS3 R2: prey $x_1>0$ after one Euler step",
           LV + ", 20 sub-boxes", dx=-0.62, up=0.115)
    head(ax_b1, "degree 1, no base")
    head(ax_b2, "degree 3 + SiLU")
    ftitle(ax_c, "c", "CS3 reach tube, 30 Euler steps: $T_1$, $T_2$ reached; "
           "$U_1$, $U_2$ avoided; $U_3$ refuted",
           LV + ", degree 1, no base: exact, merged every step", dx=-0.36)
    # (d)'s title line on (c)'s baseline: 0.155 in above (c)'s axes top
    bc, bd = ax_c.get_position(), ax_d1.get_position()
    up_d = (bc.y1 - bd.y1) * H_IN + 0.155 - 0.04 - 2 * 0.115
    ftitle(ax_d1, "d", "CS3 reach tube: width ratio per step", LV,
           l3="exact: degree 1; hybrid, approx: degree 3 + SiLU",
           dx=-0.36, up=up_d)

    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f"{STEM}.pdf", OUT / f"{STEM}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None,
                               "Creator": None, "Producer": None})
    fig.savefig(png, dpi=200, metadata={"Software": None})
    plt.close(fig)
    PROV.dump(OUT / f"{STEM}_data.json", meta=dict(
        script="experiments/fig_app_reach.py",
        figure="appendix figure \\label{fig:app-reach}",
        size_in=[W_IN, H_IN], palette="experiments/gen_hero_tikz.py COLORS",
        crown=f"CROWN is beta-CROWN (e19_native_crown member {BETA}), as in "
              "Table 2's CROWN column",
        note="every plotted value, with the row filter it was computed from; "
             "large geometric arrays are recorded by source, count and hull"))
    print(f"wrote {pdf}\nwrote {png}\nwrote {OUT / (STEM + '_data.json')}")


if __name__ == "__main__":
    main()
