"""The verification-regimes diagram: the convexity ladder.

Four columns, one per regime, each showing (top) the shape of a cell piece,
(middle) the verification action on it, (bottom) a contract chip:

  k=1, no base   affine cells               -> exact map        EXACT+COMPLETE
  k=2, no base   parabola cells (convex or  -> chord relaxation SOUND, optimal
                 concave per cell)             (provably optimal)  gap <= M2h^2/8
  k>=3           a cell can inflect inside  -> chord relaxation SOUND, chord
                                               (sound, suboptimal) subopt <= 53%
  + SiLU base    smooth, non-piecewise      -> relaxation only  SOUND, no exact
                                                                  regime at any k

plus an inset: the measured quadratic gap law (E2 rows: gap vs h, log-log,
slope-2 reference) -- real data, not schematic.

Writes results/figures/tutorial/regimes.{pdf,png}. Deterministic; uses the
hero cache nets and cached E2 rows.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from kanverify.relax import silu  # noqa: E402

OUT = ROOT / "results" / "figures" / "tutorial"

C_EXACT, C_OPT, C_SOUND, C_BASE = "#009E73", "#0072B2", "#E69F00", "#CC79A7"
INK, MUT = "#1a1a1a", "#666666"


def chip(fig, x, y, w, color, line1, line2):
    from matplotlib.patches import FancyBboxPatch
    fig.patches.append(FancyBboxPatch(
        (x, y), w, 0.115, boxstyle="round,pad=0.006,rounding_size=0.010",
        fc=color, ec="none", alpha=0.15, transform=fig.transFigure))
    fig.text(x + w / 2, y + 0.078, line1, ha="center", fontsize=6.6,
             color=color, fontweight="bold")
    fig.text(x + w / 2, y + 0.030, line2, ha="center", fontsize=5.6,
             color=INK)


def draw_cells(ax, pieces, color, knots=True):
    """pieces: list of (xs, ys) per cell."""
    allx = np.concatenate([p[0] for p in pieces])
    ally = np.concatenate([p[1] for p in pieces])
    for i, (xs, ys) in enumerate(pieces):
        ax.axvspan(xs[0], xs[-1], color="#f2f2f2" if i % 2 == 0 else "white",
                   zorder=0)
        ax.plot(xs, ys, color=INK, lw=1.4, zorder=3)
    if knots:
        for xs, _ in pieces:
            ax.axvline(xs[0], color="#bbbbbb", lw=0.5, zorder=1)
        ax.axvline(pieces[-1][0][-1], color="#bbbbbb", lw=0.5, zorder=1)
    ax.set_xlim(allx.min(), allx.max())
    pad = 0.35 * (ally.max() - ally.min() + 1e-9)
    ax.set_ylim(ally.min() - pad, ally.max() + pad)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#dddddd"); s.set_linewidth(0.6)


def relax_band(ax, xs, ys, color, split=1):
    """Chord-slope parallel band per (sub-)cell."""
    n = len(xs)
    for j in range(split):
        sl = slice(j * n // split, (j + 1) * n // split)
        gx, gy = xs[sl], ys[sl]
        if len(gx) < 2:
            continue
        s = (gy[-1] - gy[0]) / (gx[-1] - gx[0])
        res = gy - (gy[0] + s * (gx - gx[0]))
        lo = gy[0] + s * (gx - gx[0]) + res.min()
        hi = gy[0] + s * (gx - gx[0]) + res.max()
        ax.fill_between(gx, lo, hi, color=color, alpha=0.30, lw=0)
        ax.plot(gx, lo, color=color, lw=0.7)
        ax.plot(gx, hi, color=color, lw=0.7)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(10.5, 3.4))

    col_x = [0.030, 0.235, 0.440, 0.645]
    col_w = 0.175
    titles = ["$k{=}1$, no base branch", "$k{=}2$, no base branch",
              "$k{\\geq}3$", "$+$ SiLU base branch"]
    colors = [C_EXACT, C_OPT, C_SOUND, C_BASE]

    # representative cell pieces (same knots, degree varying)
    kn = np.linspace(-1, 1, 5)
    for ci, (cx, ttl, col) in enumerate(zip(col_x, titles, colors)):
        ax = fig.add_axes([cx, 0.42, col_w, 0.42])
        pieces = []
        for i in range(4):
            xs = np.linspace(kn[i], kn[i + 1], 60)
            t = (xs - kn[i]) / (kn[i + 1] - kn[i])
            if ci == 0:      # affine pieces, continuous
                y0, y1 = rng.normal(0, .6, 2)
                ys = y0 + (y1 - y0) * t
            elif ci == 1:    # parabola per cell
                a, b_, c_ = rng.normal(0, .6, 3)
                ys = a * (t - 0.5) ** 2 * 2.2 + b_ * t + 0.2 * c_
            else:            # cubic w/ inflection (+ silu for ci=3)
                ys = (rng.normal(0, .5) + 1.2 * np.sin(3.1 * t + i)
                      + 0.6 * (t - 0.5) ** 3 * 8)
                if ci == 3:
                    ys = ys + 1.0 * silu(xs * 2.0)
            pieces.append((xs, ys))
        # enforce continuity by chaining offsets
        for i in range(1, 4):
            off = pieces[i - 1][1][-1] - pieces[i][1][0]
            pieces[i] = (pieces[i][0], pieces[i][1] + off)
        draw_cells(ax, pieces, col)
        # verification action overlay on cell 2
        xs, ys = pieces[1]
        if ci == 0:
            ax.plot(xs, ys, color=col, lw=3.0, alpha=0.55, zorder=2,
                    solid_capstyle="round")
            action = "exact affine map:\nthe set \\it{is} the image"
        elif ci == 1:
            relax_band(ax, xs, ys, col)
            action = "chord relaxation\n(provably optimal: convex/concave)"
        elif ci == 2:
            relax_band(ax, xs, ys, col)
            action = "chord relaxation\n(sound; inflection $\\Rightarrow$ suboptimal)"
        else:
            relax_band(ax, xs, ys, col, split=1)
            action = "relaxation everywhere\n(no exact regime at any $k$)"
        ax.set_title(ttl, fontsize=7.6, color=INK, pad=3)
        fig.text(cx + col_w / 2, 0.345, action.replace("\\it{is}", "is"),
                 ha="center", fontsize=6.0, color=MUT)

    chips = [
        (C_EXACT, "EXACT + COMPLETE", "no relaxation; counterexamples; NP-complete"),
        (C_OPT, "SOUND, optimal gap", "gap $\\leq M_2 h^2/8$ (sharp)"),
        (C_SOUND, "SOUND, chord suboptimal", "gap $\\leq M_2 h^2/8$; "
         "headroom $\\leq 53\\%$, worth $\\sim$0"),
        (C_BASE, "SOUND only", "smooth base branch: relax even at $k{=}1$"),
    ]
    for cx, (col, l1, l2) in zip(col_x, chips):
        chip(fig, cx, 0.13, col_w, col, l1, l2)

    # quadratic-gap inset from real E2 rows
    try:
        rows = json.loads((ROOT / "results" / "e2_splitting.json")
                          .read_text())["rows"]
        pts = [(r["h"], r["gap_max"]) for r in rows
               if r.get("kind") == "sweep" and r.get("part") == "A"
               and r.get("series") == "random" and r.get("h") and
               r.get("gap_max")]
        if pts:
            axg = fig.add_axes([0.858, 0.47, 0.125, 0.37])
            h = np.array([p[0] for p in pts]); g = np.array([p[1] for p in pts])
            axg.loglog(h, g, "o-", ms=2.5, lw=1.0, color=C_OPT)
            href = np.array([h.min(), h.max()])
            axg.loglog(href, g[np.argmax(h)] * (href / h.max()) ** 2,
                       ls=":", lw=0.9, color=MUT)
            axg.set_title("measured gap vs $h$\n(slope $\\to$ 2)",
                          fontsize=6.0, color=MUT, pad=2)
            axg.tick_params(labelsize=4.5, length=1.5)
            for s in axg.spines.values():
                s.set_color("#dddddd"); s.set_linewidth(0.6)
    except Exception as e:  # inset is optional; never fail the figure
        print("gap inset skipped:", e)

    fig.text(0.5, 0.015, "the convexity ladder: what each regime allows, "
             "and what it costs", ha="center", fontsize=7.0, color=MUT)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"regimes.{ext}", dpi=220, bbox_inches="tight")
    print("wrote", OUT / "regimes.pdf")


if __name__ == "__main__":
    main()
