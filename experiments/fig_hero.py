"""The paper's hero figure (Figure 1): the verification loop, two rows.

Top row:    A  a trained [2,2] KAN (boxed learned splines, Sigma nodes)
        ->  A' the SAME KAN with every activation box replaced by its
               sound enclosure -- each box bordered in a method color
               (any family member can supply any edge's enclosure)
        ->  V  verdicts: property satisfied (tick) / counterexample
               (cross) / unknown (?), quoting real cached queries.

Bottom row: B  zoom into one activation (lens lines from A): the knot
               vector and the spline's anatomy
        ->  C  how the family encloses one cell (IBP / CROWN-style /
               PWA / split+relax / exact)
        ->  return arrow up into A''s corresponding box: that is how the
               abstracted KAN was built.

Panels A/A'/B/C use a [2,2] cubic KAN trained on the annulus data
(cached, deterministic); verdict chips quote audited E1 rows. Writes
results/figures/tutorial/hero.{pdf,png}.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import common as C  # noqa: E402
from kanverify import KAN  # noqa: E402
from kanverify.relax import silu, relax_cell  # noqa: E402
from kanverify.spline import bspline_basis  # noqa: E402

OUT = ROOT / "results" / "figures" / "tutorial"
CACHE = ROOT / "data" / "hero_cache"

M_IBP, M_CROWN, M_PWA, M_HYB, M_EXACT = (
    "#0072B2", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442")
S_ROBUST, S_FALSIFIED, S_UNKNOWN = "#009E73", "#D55E00", "#767676"
INK, MUT = "#1a1a1a", "#666666"
CELL_A, CELL_B = "#f2f2f2", "#ffffff"


# ------------------------------------------------------------------ data

def get_nets():
    CACHE.mkdir(parents=True, exist_ok=True)
    nets = {}
    p22 = CACHE / "tiny_22_cubic.npz"
    if p22.exists():
        nets["tiny"] = KAN.load(p22)
    else:
        rec = C.load_case("e1-annulus")
        tiny = KAN([2, 2], seed=0, degree=3, num_cells=4, use_base=True,
                   grid_min=-1.6, grid_max=1.6)
        tiny.fit(rec["X"], rec["Y"], epochs=400, lr=0.05)
        tiny.save(p22)
        nets["tiny"] = KAN.load(p22)
    p22p = CACHE / "tiny_22_pwl.npz"
    if p22p.exists():
        nets["tiny_pwl"] = KAN.load(p22p)
    else:
        rec = C.load_case("e1-annulus")
        tp = KAN([2, 2], seed=0, degree=1, num_cells=4, use_base=False,
                 grid_min=-1.6, grid_max=1.6)
        tp.fit(rec["X"], rec["Y"], epochs=400, lr=0.05)
        tp.save(p22p)
        nets["tiny_pwl"] = KAN.load(p22p)
    return nets


def edge_fn(layer, q, p, xs):
    B = bspline_basis(xs, layer.knots, layer.degree)
    y = B @ layer.coef[q, p]
    if layer.use_base:
        y = y + layer.w_base[q, p] * silu(xs)
    return y


def richest_edge(layer):
    xs = np.linspace(layer.grid_min, layer.grid_max, 200)
    best, arg = -1.0, (0, 0)
    for q in range(layer.n_out):
        for p in range(layer.n_in):
            c = np.abs(np.diff(edge_fn(layer, q, p, xs), 2)).sum()
            if c > best:
                best, arg = c, (q, p)
    return arg


def hybrid_band(xs, ys, knots):
    """Per-knot-cell chord bands over the full range (split+relax look)."""
    lo = np.empty_like(ys)
    hi = np.empty_like(ys)
    for i in range(len(knots) - 1):
        m = (xs >= knots[i] - 1e-12) & (xs <= knots[i + 1] + 1e-12)
        if m.sum() < 2:
            continue
        gx, gy = xs[m], ys[m]
        s = (gy[-1] - gy[0]) / (gx[-1] - gx[0] + 1e-12)
        res = gy - (gy[0] + s * (gx - gx[0]))
        lo[m] = gy[0] + s * (gx - gx[0]) + res.min()
        hi[m] = gy[0] + s * (gx - gx[0]) + res.max()
    return lo, hi


def method_band(kind, xs, ys, knots):
    """Whole-range enclosure per method, for the abstracted-KAN boxes."""
    if kind == "ibp":
        return np.full_like(ys, ys.min()), np.full_like(ys, ys.max())
    if kind == "crown":
        s = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
        res = ys - (ys[0] + s * (xs - xs[0]))
        return (ys[0] + s * (xs - xs[0]) + res.min(),
                ys[0] + s * (xs - xs[0]) + res.max())
    if kind == "pwa":
        lo = np.empty_like(ys); hi = np.empty_like(ys)
        n = len(xs)
        for j in range(3):
            sl = slice(j * n // 3, min(n, (j + 1) * n // 3 + 1))
            gx, gy = xs[sl], ys[sl]
            ch = gy[0] + (gy[-1] - gy[0]) * (gx - gx[0]) / (gx[-1] - gx[0])
            err = np.abs(gy - ch).max()
            lo[sl], hi[sl] = ch - err, ch + err
        return lo, hi
    return hybrid_band(xs, ys, knots)          # "hybrid"


# ---------------------------------------------------------- KAN drawing

def draw_kan(fig, rect, net, mode="plain", zoom_qp=None, title=""):
    """The [2,2] KAN. mode='plain': curves. mode='approx': curves +
    per-box enclosures, borders in method colors. Returns box corners in
    fig coords: {(q,p): (x_left, x_right, y_bottom, y_top)}."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.3, 6.3)
    ax.axis("off")
    ly = net.layers[0]

    xin, xbox, xout = 0.75, 4.7, 9.0
    yin = [4.4, 1.6]
    ybox = {(0, 0): 5.15, (0, 1): 3.55, (1, 0): 2.45, (1, 1): 0.85}
    yout = [4.4, 1.6]
    bw, bh = 2.3, 1.30
    box_methods = {(0, 0): ("ibp", M_IBP), (0, 1): ("crown", M_CROWN),
                   (1, 0): ("hybrid", M_HYB), (1, 1): ("pwa", M_PWA)}

    for (q, p), yb in ybox.items():
        ax.annotate("", xy=(xbox - bw / 2 - 0.05, yb),
                    xytext=(xin + 0.30, yin[p]),
                    arrowprops=dict(arrowstyle="-", lw=0.9, color="#aaaaaa"))
        ax.annotate("", xy=(xout - 0.44, yout[q]),
                    xytext=(xbox + bw / 2 + 0.05, yb),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9,
                                    color="#aaaaaa", mutation_scale=8))
    corners = {}
    for (q, p), yb in ybox.items():
        kind, mcol = box_methods[(q, p)]
        hl = (zoom_qp == (q, p))
        ec = mcol if mode == "approx" else (INK if hl else "#999999")
        box = FancyBboxPatch((xbox - bw / 2, yb - bh / 2), bw, bh,
                             boxstyle="round,pad=0.05,rounding_size=0.10",
                             fc="white", ec=ec,
                             lw=1.8 if (hl or mode == "approx") else 1.0,
                             zorder=3)
        ax.add_patch(box)
        gs = np.linspace(ly.grid_min, ly.grid_max, 90)
        ys = edge_fn(ly, q, p, gs)
        if mode == "approx":
            blo, bhi = method_band(kind, gs, ys, ly.knots)
            rmin, rmax = min(ys.min(), blo.min()), max(ys.max(), bhi.max())
        else:
            rmin, rmax = ys.min(), ys.max()
        rng = (rmax - rmin) or 1.0

        def tx(v):
            return xbox - bw / 2 + 0.15 + (bw - 0.30) * (v - gs[0]) / (gs[-1] - gs[0])

        def ty(v):
            return yb - bh / 2 + 0.16 + (bh - 0.34) * (v - rmin) / rng

        if mode == "approx":
            ax.fill_between(tx(gs), ty(blo), ty(bhi), color=mcol,
                            alpha=0.30, lw=0, zorder=4)
            ax.plot(tx(gs), ty(blo), color=mcol, lw=0.7, zorder=4)
            ax.plot(tx(gs), ty(bhi), color=mcol, lw=0.7, zorder=4)
        ax.plot(tx(gs), ty(ys), color=INK if mode == "approx" else M_HYB,
                lw=1.1 if mode == "approx" else 1.5, zorder=5,
                solid_capstyle="round")
        if mode == "plain":
            ax.text(xbox - bw / 2 + 0.13, yb + bh / 2 - 0.10,
                    f"$\\phi_{{{q + 1},{p + 1}}}$", ha="left",
                    va="top", fontsize=6.4, color=MUT, zorder=6)
        # fig-coord corners
        inv = fig.transFigure.inverted()
        (fx0, fy0) = inv.transform(ax.transData.transform(
            (xbox - bw / 2, yb - bh / 2)))
        (fx1, fy1) = inv.transform(ax.transData.transform(
            (xbox + bw / 2, yb + bh / 2)))
        corners[(q, p)] = (fx0, fx1, fy0, fy1)

    for p, y in enumerate(yin):
        ax.add_patch(plt.Circle((xin, y), 0.30, fc="white", ec=INK,
                                lw=1.0, zorder=4))
        ax.text(xin, y, f"$x_{{{p + 1}}}$", ha="center", va="center",
                fontsize=8.0, zorder=5)
    for q, y in enumerate(yout):
        ax.add_patch(plt.Circle((xout, y), 0.40, fc="#f7f7f7", ec=INK,
                                lw=1.2, zorder=4))
        ax.text(xout, y, "$\\Sigma$", ha="center", va="center",
                fontsize=10, zorder=5)
    ax.set_title(title, fontsize=6.8, color=MUT, pad=2)
    if mode == "plain":
        ax.text(5.0, -0.62, r"$z_q = \sum_p \phi_{q,p}(x_p)$",
                ha="center", va="top", fontsize=7.0, color=INK)
    else:
        ax.text(5.0, -0.62,
                r"$s\,x + o_{\min} \leq \phi(x) \leq "
                r"s\,x + o_{\max}$ per edge",
                ha="center", va="top", fontsize=7.0, color=INK)
    return ax, corners


# --------------------------------------------------------- verdict panel

def panel_verdicts(fig, rect):
    ax = fig.add_axes(rect)
    ax.axis("off")
    rows = json.loads((ROOT / "results" / "e1_exactness.json")
                      .read_text())["rows"]
    q_rows = [r for r in rows if r.get("kind") == "query"]

    def pick(arm, mode, status, min_eps=0.0):
        cand = [r for r in q_rows
                if (r["arm"], r["mode"], r["status"]) == (arm, mode, status)
                and r["eps"] >= min_eps]
        return cand[0] if cand else None

    chips = [
        (pick("cubic", "hybrid", "ROBUST"), S_ROBUST, "✓ property satisfied",
         "certified: no violation exists"),
        (pick("cubic", "hybrid", "FALSIFIED", min_eps=0.15), S_FALSIFIED,
         "✗ counterexample", "adversarial witness, re-executed"),
        (pick("cubic", "approx", "UNKNOWN"), S_UNKNOWN, "? unknown",
         "relaxation too loose; split to decide"),
    ]
    for i, (r, col, label, sub) in enumerate(chips):
        y = 0.80 - 0.335 * i
        ax.add_patch(FancyBboxPatch(
            (0.02, y - 0.115), 0.96, 0.26, transform=ax.transAxes,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            fc=col, ec="none", alpha=0.14))
        ax.text(0.07, y + 0.075, label, transform=ax.transAxes,
                fontsize=7.6, color=col, fontweight="bold", va="center")
        eps_s = f"$\\varepsilon$={r['eps']:g}" if r else ""
        ax.text(0.07, -0.035 + y, f"{eps_s}  {sub}", transform=ax.transAxes,
                fontsize=6.0, color=INK, va="center")
    ax.set_title("does $N(\mathcal{B}) \subseteq \Pi$?  "
                 "(real cached queries)", fontsize=6.8, color=MUT, pad=2)
    return ax


# ---------------------------------------------------------------- panel B

def panel_b(fig, rect, net, q, p):
    ax = fig.add_axes(rect)
    ly = net.layers[0]
    kn = ly.knots
    lo, hi = kn[0] - 0.55, kn[-1] + 0.55
    xs = np.linspace(lo, hi, 500)
    ys = edge_fn(ly, q, p, xs)
    for i in range(len(kn) - 1):
        ax.axvspan(kn[i], kn[i + 1],
                   color=CELL_A if i % 2 == 0 else CELL_B, zorder=0)
    for a, b in ((lo, kn[0]), (kn[-1], hi)):
        ax.axvspan(a, b, color="#fbe9e5", zorder=0)
    base = ly.w_base[q, p] * silu(xs)
    ax.plot(xs, base, color=MUT, lw=0.9, ls=(0, (2, 2)), zorder=2)
    ax.plot(xs, ys, color=M_HYB, lw=1.8, zorder=3, solid_capstyle="round")
    for k in kn:
        ax.plot([k, k], [ys.min() - 0.06, ys.min() - 0.02], color=INK,
                lw=0.7, zorder=3)
    ax.set_xlim(lo, hi)
    pad = 0.16 * (ys.max() - ys.min())
    ax.set_ylim(ys.min() - pad, ys.max() + 2.4 * pad)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ytop = ys.max() + 2.0 * pad
    xm = kn[len(kn) // 2]
    ax.annotate("cubic piece per knot cell",
                xy=(xm, np.interp(xm, xs, ys)),
                xytext=((kn[0] + kn[-1]) / 2 - 0.8, ytop), fontsize=6.2,
                color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=MUT))
    ax.annotate("knots: fixed\nbranch points",
                xy=(kn[2], ys.min() - 0.04),
                xytext=(kn[0] + 0.05, ys.min() + 0.25 * pad + 0.2),
                fontsize=6.2, color=INK,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=MUT))
    ax.annotate("$\\equiv 0$ outside\nthe grid",
                xy=(hi - 0.20, base[-6]), xytext=(kn[-2] + 0.05, ytop),
                fontsize=6.2, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=MUT))
    ax.text(kn[0], ys.min() - 0.10 * pad - 0.30, "$t_{-k}$",
            ha="center", va="top", fontsize=6.2, color=INK)
    ax.text(kn[-1], ys.min() - 0.10 * pad - 0.30, "$t_{G+k}$",
            ha="center", va="top", fontsize=6.2, color=INK)
    ax.annotate("$h$", xy=((kn[3] + kn[4]) / 2, ys.min() - 0.02),
                ha="center", va="top", fontsize=6.4, color=INK)
    ax.text(0.5, -0.115, "the zoomed activation $\phi_{q,p}$: "
            "knot vector $t_{-k},\dots,t_{G+k}$, cell width $h$",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6,
            color=MUT)
    return ax


# ---------------------------------------------------------------- panel C

def panel_c(fig, rect, net, net_pwl, q, p, cell=5):
    x0f, wf, hf = rect[0], rect[2], rect[3]
    yb = rect[1]
    names = ["IBP", "CROWN-style", "PWA $K{=}3$", "split+relax",
             "exact (deg-1)"]
    cols = [M_IBP, M_CROWN, M_PWA, M_HYB, M_EXACT]
    ly = net.layers[0]
    kn, poly = ly.pieces()
    cell = min(cell, len(kn) - 2)
    a, b = kn[cell], kn[cell + 1]
    xs = np.linspace(a, b, 120)
    ys = edge_fn(ly, q, p, xs)
    pw = wf / 5.0
    for i, (nm, cl) in enumerate(zip(names, cols)):
        ax = fig.add_axes([x0f + i * pw + 0.13 * pw, yb + 0.26 * hf,
                           0.78 * pw, 0.62 * hf])
        if i < 4:
            fx, fy = xs, ys
        else:
            lyp = net_pwl.layers[0]
            knp = lyp.knots
            cp = min(cell, len(knp) - 2)
            fx = np.linspace(knp[cp], knp[cp + 1], 120)
            fy = edge_fn(lyp, q, p, fx)
        ax.plot(fx, fy, color=INK, lw=1.2, zorder=3)
        lo_, hi_ = fy.min(), fy.max()
        pad = 0.55 * (hi_ - lo_ + 1e-9)
        if i == 0:
            ax.fill_between(fx, lo_, hi_, color=cl, alpha=0.35, lw=0)
        elif i == 1:
            sl, olo, ohi, _, _ = relax_cell(poly[q, p, cell][None, :],
                                            float(kn[cell]),
                                            np.array([ly.w_base[q, p]]),
                                            float(a), float(b))
            ax.fill_between(fx, sl[0] * fx + olo[0], sl[0] * fx + ohi[0],
                            color=cl, alpha=0.35, lw=0)
            for off in (olo[0], ohi[0]):
                ax.plot(fx, sl[0] * fx + off, color=cl, lw=0.8)
        elif i == 2:
            for j in range(3):
                sa, sb = a + j * (b - a) / 3, a + (j + 1) * (b - a) / 3
                gx = np.linspace(sa, sb, 40)
                gy = np.interp(gx, fx, fy)
                ch = gy[0] + (gy[-1] - gy[0]) * (gx - sa) / (sb - sa)
                err = np.abs(gy - ch).max()
                ax.fill_between(gx, ch - err, ch + err, color=cl,
                                alpha=0.35, lw=0)
                for sgn in (-1, 1):
                    ax.plot(gx, ch + sgn * err, color=cl, lw=0.8)
        elif i == 3:
            mid = (a + b) / 2
            for sa, sb in ((a, mid), (mid, b)):
                gx = np.linspace(sa, sb, 40)
                gy = np.interp(gx, fx, fy)
                sl = (gy[-1] - gy[0]) / (sb - sa)
                res = gy - (gy[0] + sl * (gx - sa))
                lo_b = gy[0] + sl * (gx - sa) + res.min()
                hi_b = gy[0] + sl * (gx - sa) + res.max()
                ax.fill_between(gx, lo_b, hi_b, color=cl, alpha=0.45, lw=0)
                ax.plot(gx, lo_b, color=cl, lw=0.8)
                ax.plot(gx, hi_b, color=cl, lw=0.8)
        else:
            ax.plot(fx, fy, color="#8a7d00", lw=2.6, alpha=0.55, zorder=2,
                    solid_capstyle="round")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#dddddd"); s.set_linewidth(0.6)
        ax.set_ylim(lo_ - pad, hi_ + pad)
        ax.text(0.5, -0.13, nm, transform=ax.transAxes, ha="center",
                va="top", fontsize=6.2, color=INK)
    fig.text(x0f + wf / 2, yb + 0.02 * hf,
             "one cell, the method family: each member's enclosure",
             ha="center", fontsize=6.6, color=MUT)


# ------------------------------------------------------- property cards

def get_barrier_net():
    p = CACHE / "cs1_barrier_cubic.npz"
    if p.exists():
        return KAN.load(p), C.load_case("cs1-barrier")
    rec = C.load_case("cs1-barrier")
    net, _ = C.train_best(rec, "cubic")
    net.save(p)
    return KAN.load(p), rec


def panel_properties(fig, rect, e1_net):
    """Row 3: five property classes, each drawn from a REAL proved result
    of this paper (cached artifacts / cached nets; nothing schematic)."""
    from kanverify import box_star, reach
    x0f, y0f, wf, hf = rect
    cw = wf / 5.0

    def card(i, name, formula, tag):
        cx = x0f + i * cw + 0.012
        ccw = cw - 0.024
        axi = fig.add_axes([cx + 0.010, y0f + 0.42 * hf, ccw - 0.020,
                            0.50 * hf])
        axi.set_zorder(3)
        axi.patch.set_alpha(0.0)
        axi.set_xticks([]); axi.set_yticks([])
        for s in axi.spines.values():
            s.set_color("#dddddd"); s.set_linewidth(0.5)
        fig.text(cx + ccw / 2, y0f + 0.33 * hf, name, ha="center",
                 fontsize=6.4, color=INK, fontweight="bold")
        fig.text(cx + ccw / 2, y0f + 0.19 * hf, formula, ha="center",
                 fontsize=5.8, color=INK)
        fig.text(cx + ccw / 2, y0f + 0.06 * hf, tag, ha="center",
                 fontsize=5.4, color=MUT)
        return axi

    # 1. robustness: real reach hull of the E1 cubic net vs the boundary
    axi = card(0, "robustness", r"$y_c>y_j$ on $[x_0\pm\varepsilon]$",
               "E1 net, certified query")
    M = np.array([[1.0, -1.0], [1.0, 1.0]])
    x0q, eps = np.array([0.55, 0.35]), 0.05
    astars, _ = reach(e1_net, box_star(x0q - eps, x0q + eps), mode="approx")
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    P = []
    S = astars[0].affine_map(M)
    for aa in th:
        w = np.array([-np.cos(aa), -np.sin(aa)])
        _, x, _ = S.minimise(w)
        if x is not None:
            P.append(x)
    P = np.array(P)
    axi.fill(P[:, 0], P[:, 1], color=S_ROBUST, alpha=0.25, lw=0)
    axi.plot(np.append(P[:, 0], P[0, 0]), np.append(P[:, 1], P[0, 1]),
             color=S_ROBUST, lw=0.9)
    axi.axvline(0, color=INK, ls="--", lw=0.8)
    axi.set_xlim(min(-2.0, P[:, 0].min() - 1), P[:, 0].max() + 1)

    # 2. output range: CS4 certified |f| bound inside the physical limit
    axi = card(1, "output range", r"$N(\mathcal{B})\subseteq[l,u]$",
               "CS4: $|f|\\leq 1$ certified (light-speed)")
    rows4 = json.loads((ROOT / "results" / "e5_cs4_feynman.json")
                       .read_text())["rows"]
    v1 = [r for r in rows4 if r.get("kind") == "v1_config"
          and r.get("mode") == "exact"][0]
    cm = float(v1["cert_max_abs"])
    axi.set_xlim(0, 1); axi.set_ylim(-1.35, 1.35)
    for yy in (-1, 1):
        axi.axhline(yy, color=S_FALSIFIED, lw=1.0)
    axi.add_patch(plt.Rectangle((0.18, -cm), 0.64, 2 * cm,
                                fc=S_ROBUST, alpha=0.25, ec=S_ROBUST,
                                lw=0.9))
    axi.text(0.5, 1.08, "$\\pm 1$", ha="center", fontsize=5.2,
             color=S_FALSIFIED)
    axi.text(0.5, -0.06, f"$\\pm{cm:.3f}$", ha="center", fontsize=5.2,
             color=INK)

    # 3. barrier: real B_net contour with its zero level set and X_I
    axi = card(2, "barrier certificate",
               r"$B<0$ on $X_I$; $B>0$ on $X_U$; $\mathcal{L}_fB\leq0$",
               "CS1 trained barrier + E11")
    bnet, brec = get_barrier_net()
    g = np.linspace(-1, 1, 60)
    XX, YY = np.meshgrid(g, g)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    BB = (brec["mu"] + brec["sd"] * bnet.forward(pts)[:, 0]).reshape(XX.shape)
    axi.contourf(XX, YY, BB, levels=8, cmap="RdBu_r", alpha=0.55)
    axi.contour(XX, YY, BB, levels=[0.0], colors=[INK], linewidths=1.1)
    r_ = 0.191
    axi.add_patch(plt.Rectangle((-r_, -r_), 2 * r_, 2 * r_, fc="none",
                                ec=S_ROBUST, lw=1.1))

    # 4. ordering: a PROVED exact-mode pair from CS2 (disjoint certified
    #    intervals imply the ordering)
    axi = card(3, "ordering / monotonicity",
               r"$f(x)\leq f(x')$ for $x\preceq x'$",
               "CS2-Q2: proved pair, exact mode")
    rows2 = json.loads((ROOT / "results" / "e5_cs2_toy.json")
                       .read_text())["rows"]
    pr = [r for r in rows2 if r.get("kind") == "q2_pair"
          and r.get("verdict") == "PROVED" and r.get("mode") == "exact"][0]
    lo_max = float(pr["cert_max_lower"])
    up_min = float(pr["cert_min_upper"])
    axi.set_xlim(0, 1)
    pad = 0.6 * (up_min - lo_max)
    axi.set_ylim(lo_max - 6 * pad, up_min + 6 * pad)
    axi.plot([0.12, 0.44], [lo_max, lo_max], color=M_IBP, lw=2.2,
             solid_capstyle="round")
    axi.plot([0.56, 0.88], [up_min, up_min], color=M_CROWN, lw=2.2,
             solid_capstyle="round")
    axi.annotate("", xy=(0.72, up_min - 0.2 * pad),
                 xytext=(0.28, lo_max + 0.2 * pad),
                 arrowprops=dict(arrowstyle="-|>", lw=0.9, color=MUT))
    axi.text(0.28, lo_max - 2.6 * pad, "cert. max $f(x)$", ha="center",
             fontsize=4.8, color=INK)
    axi.text(0.72, up_min + 1.6 * pad, "cert. min $f(x')$", ha="center",
             fontsize=4.8, color=INK)

    # 5. one-step reachability: the real certified CS3 boxes
    axi = card(4, "one-step reachability", r"$x+\Delta t\,N(x)\in T$",
               "CS3 KAN-ODE: certified image in $T$")
    rows3 = json.loads((ROOT / "results" / "e5_cs3_lv.json")
                       .read_text())["rows"]
    r1 = [r for r in rows3 if r.get("kind") == "r1"
          and r.get("mode") == "exact"][0]
    slo, shi = r1["s_cert_lo"], r1["s_cert_hi"]
    T0, T1 = (0.85, 0.85), (1.15, 1.15)
    axi.set_xlim(0.80, 1.20); axi.set_ylim(0.80, 1.20)
    axi.add_patch(plt.Rectangle(T0, T1[0] - T0[0], T1[1] - T0[1],
                                fc="none", ec=S_ROBUST, lw=1.1))
    axi.add_patch(plt.Rectangle((0.9, 0.9), 0.2, 0.2, fc="none",
                                ec=MUT, lw=0.8, ls=(0, (2, 2))))
    axi.add_patch(plt.Rectangle((slo[0], slo[1]), shi[0] - slo[0],
                                shi[1] - slo[1], fc=M_HYB, alpha=0.30,
                                ec=M_HYB, lw=0.9))
    axi.text(1.0, 1.155, "$T$", ha="center", fontsize=5.2, color=S_ROBUST)

    fig.text(x0f + wf / 2, y0f - 0.020,
             "one propagation, many properties---each thumbnail a result "
             "proved in this paper",
             ha="center", fontsize=6.6, color=MUT)


# -------------------------------------------------------------------- main

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nets = get_nets()
    tiny, tiny_pwl = nets["tiny"], nets["tiny_pwl"]
    qB, pB = richest_edge(tiny.layers[0])
    # E1 cubic net for the robustness thumbnail
    p_e1 = CACHE / "e1_cubic.npz"
    if p_e1.exists():
        e1_net = KAN.load(p_e1)
    else:
        rec = C.load_case("e1-annulus")
        e1_net, _ = C.train_best(rec, "cubic")
        e1_net.save(p_e1)
        e1_net = KAN.load(p_e1)

    fig = plt.figure(figsize=(10.6, 7.3))
    # framing boxes: rows 1-2 (the loop) and row 3 (properties)
    fig.patches.append(FancyBboxPatch(
        (0.004, 0.325), 0.992, 0.668,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        fc="none", ec="#bbbbbb", lw=1.1, zorder=0,
        transform=fig.transFigure))
    fig.patches.append(FancyBboxPatch(
        (0.004, 0.020), 0.992, 0.272,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        fc="none", ec="#bbbbbb", lw=1.1, zorder=0,
        transform=fig.transFigure))
    fig.text(0.014, 0.982, "the verification loop", fontsize=7.2,
             color=INK, fontweight="bold", va="top")
    fig.text(0.014, 0.283, "properties verified in this paper",
             fontsize=7.2, color=INK, fontweight="bold", va="top")

    # row 1: KAN -> abstracted KAN -> verdicts
    axA, cA = draw_kan(fig, [0.014, 0.700, 0.300, 0.255], tiny,
                       mode="plain", zoom_qp=(qB, pB),
                       title="the trained KAN")
    axA2, cA2 = draw_kan(fig, [0.360, 0.700, 0.300, 0.255], tiny,
                         mode="approx",
                         title="every activation soundly enclosed "
                               "(any member per edge)")
    panel_verdicts(fig, [0.712, 0.705, 0.272, 0.245])
    # row 2: zoomed activation -> family
    axB = panel_b(fig, [0.040, 0.415, 0.29, 0.20], tiny, qB, pB)
    panel_c(fig, [0.385, 0.390, 0.585, 0.235], tiny, tiny_pwl, qB, pB)
    # row 3: property cards (real artifacts)
    panel_properties(fig, [0.014, 0.048, 0.972, 0.21], e1_net)

    # top-row flow arrows
    fig.patches.append(FancyArrowPatch(
        (0.318, 0.815), (0.356, 0.815), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=10, lw=1.1, color=MUT))
    fig.patches.append(FancyArrowPatch(
        (0.664, 0.815), (0.708, 0.815), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=10, lw=1.1, color=MUT))
    # zoom lens: highlighted box in A -> panel B top corners
    (fx0, fx1, fy0, _) = cA[(qB, pB)]
    bb = axB.get_position()
    for (px0, py0), (px1, py1) in (((fx0, fy0), (bb.x0, bb.y1)),
                                   ((fx1, fy0), (bb.x1, bb.y1))):
        fig.patches.append(FancyArrowPatch(
            (px0, py0), (px1, py1), transform=fig.transFigure,
            arrowstyle="-", lw=0.8, color="#b0b0b0",
            linestyle=(0, (3, 2))))
    # B -> C
    fig.patches.append(FancyArrowPatch(
        (0.335, 0.505), (0.378, 0.505), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=10, lw=1.1, color=MUT))
    # C -> back up into the abstracted KAN's corresponding box
    (gx0, gx1, gy0, gy1) = cA2[(qB, pB)]
    fig.patches.append(FancyArrowPatch(
        (0.560, 0.635), ((gx0 + gx1) / 2, gy0 - 0.004),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=10,
        lw=1.1, color=MUT, connectionstyle="arc3,rad=-0.15",
        linestyle=(0, (5, 2))))
    fig.text(0.618, 0.612, "how each box\nwas built", fontsize=6.0,
             color=MUT, ha="left")
    # loop box -> properties box
    fig.patches.append(FancyArrowPatch(
        (0.50, 0.318), (0.50, 0.296), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=10, lw=1.1, color=MUT))

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"hero.{ext}", dpi=220, bbox_inches="tight")
    print("wrote", OUT / "hero.pdf")


if __name__ == "__main__":
    main()
