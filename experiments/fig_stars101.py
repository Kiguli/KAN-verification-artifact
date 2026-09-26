"""Star sets from scratch: the tutorial's four-step primer figure.

(a) a box star  (b) exact affine image  (c) halfspace refinement
(d) a knot-cell split: the box cut by x1-cell boundaries, each region a
    star, colored -- the KAN branching primitive.

Writes results/figures/tutorial/stars101.{pdf,png}. Pure geometry, but the
affine map used is the first layer's (A, b) of the hero cubic net on one
knot region, so panel (b) is a real layer action, not an invented matrix.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from kanverify import box_star  # noqa: E402

OUT = ROOT / "results" / "figures" / "tutorial"
BLUE, ORANGE, GREEN, PINK, SKY = ("#0072B2", "#E69F00", "#009E73",
                                  "#CC79A7", "#56B4E9")
INK, MUT = "#1a1a1a", "#666666"


def poly_of(star, n=64):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = []
    for a in th:
        w = np.array([-np.cos(a), -np.sin(a)])
        _, x, _ = star.minimise(w)
        if x is not None:
            P.append(x)
    return np.array(P)


def draw(ax, star, fc, ec, alpha=0.35, lw=1.2, label=None):
    P = poly_of(star)
    ax.fill(P[:, 0], P[:, 1], color=fc, alpha=alpha, lw=0)
    ax.plot(np.append(P[:, 0], P[0, 0]), np.append(P[:, 1], P[0, 1]),
            color=ec, lw=lw, label=label)


def style(ax, title):
    ax.set_title(title, fontsize=7.4, color=INK, pad=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.tick_params(labelsize=5, length=2)
    for s in ax.spines.values():
        s.set_color("#dddddd"); s.set_linewidth(0.6)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 2.5))

    S = box_star([-1.0, -0.5], [1.0, 0.5])
    draw(axes[0], S, BLUE, BLUE)
    axes[0].annotate(r"$\Theta=\langle c,V,P\rangle$"
                     "\n$= \\{c+V\\alpha : C\\alpha\\leq d\\}$",
                     xy=(0, 0), fontsize=6.4, ha="center", color=INK)
    style(axes[0], "(a) a box star: predicate\nvariables = input coords")

    W = np.array([[0.9, 0.5], [-0.4, 1.1]])
    b = np.array([0.2, -0.1])
    T = S.affine_map(W, b)
    draw(axes[1], S, BLUE, BLUE, alpha=0.15, lw=0.7)
    draw(axes[1], T, ORANGE, ORANGE)
    axes[1].annotate("", xy=(0.55, 0.35), xytext=(-0.15, 0.1),
                     arrowprops=dict(arrowstyle="-|>", lw=1.0, color=MUT))
    style(axes[1], "(b) affine map: exact, free\n$W\\Theta+b=\\langle Wc+b,\\,WV,\\,P\\rangle$")

    H = np.array([[1.0, 1.0]])
    g = np.array([0.4])
    R = S.add_constraints(H, g)
    draw(axes[2], S, BLUE, BLUE, alpha=0.12, lw=0.7)
    draw(axes[2], R, GREEN, GREEN)
    xs = np.linspace(-1.1, 1.1, 10)
    axes[2].plot(xs, 0.4 - xs, ls="--", lw=0.9, color=INK)
    axes[2].set_xlim(-1.25, 1.25); axes[2].set_ylim(-0.75, 0.75)
    style(axes[2], "(c) halfspace refinement:\nrows appended to the predicate")

    # (d) knot-cell split on x1 at cells [-1,-.2],[-.2,.6],[.6,1]
    cuts = [-1.0, -0.2, 0.6, 1.0]
    cols = [GREEN, PINK, SKY]
    for i in range(3):
        Ri = S.add_constraints(np.array([[1.0, 0.0], [-1.0, 0.0]]),
                               np.array([cuts[i + 1], -cuts[i]]))
        draw(axes[3], Ri, cols[i], cols[i], alpha=0.35)
    for c in cuts[1:3]:
        axes[3].axvline(c, ls=":", lw=0.9, color=INK)
        axes[3].text(c, 0.58, "knot", fontsize=5.6, ha="center", color=MUT)
    style(axes[3], "(d) knot-cell split: axis-aligned,\nmulti-way, known a priori")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"stars101.{ext}", dpi=220, bbox_inches="tight")
    print("wrote", OUT / "stars101.pdf")


if __name__ == "__main__":
    main()
