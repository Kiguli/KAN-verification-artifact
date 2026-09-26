"""Generate the hero figure (Figure 1) as TikZ with document-native fonts.

Reuses fig_hero.py's cached nets and the cached result JSONs; Python does
ALL coordinate mapping (into figure centimeters) and emits
paper/figures/hero.tikz -- a self-contained tikzpicture whose text is
typeset by LaTeX (\\scriptsize/\\tiny Times at true print size). The only
raster is the barrier field (hero_data/barrier.png), overlaid with vector
level set and boxes.

Layout (cm), width 13.8:
  loop frame y in [2.95, 9.40]
    row 1  (y 6.45-8.80): the [2,3,1] KAN -> the same KAN with every
           activation enclosed (box border = family member colour)
           -> verdicts on real cached E1 queries
    row 2  (y 3.90-5.50): zoom on one edge (knots, cells, zero tails)
           -> how each family member encloses one cell, in the order and
           with the labels of the paper's tables (exact, hybrid, IBP,
           CROWN, alpha-CROWN, beta-CROWN, PWA-MILP); the member names
           carry colour swatches and double as the legend.  The alpha-
           and beta-CROWN thumbnails are computed by the native members
           (alpha_crown_member / beta_crown_member), see native_lines().
  property frame y in [0, 2.62]: five property classes, each tagged
           with the case study that exercises it.

Usage: python experiments/gen_hero_tikz.py [--out FILE] [--data DIR]
Run after fig_hero.py has populated data/hero_cache/.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import fig_hero as FH  # noqa: E402  (reuses caches + helpers)
from kanverify import box_star, reach  # noqa: E402

PAPER_FIGS = ROOT / "paper" / "figures"
DATA = PAPER_FIGS / "hero_data"

# Okabe-Ito (defined as TikZ colors in the preamble of the emitted file);
# Okabe-Ito has no free hue left, so the two native CROWN members take Paul
# Tol's "muted" wine and indigo (worst OKLab dE x100 against every other colour
# here: 19.7 / 20.9 normal vision, 12.8 / 17.0 protan-deutan; 19.9 / 10.5
# between the two).
COLORS = {
    "mibp": "0072B2", "mcrown": "E69F00", "mpwa": "56B4E9",
    "mhyb": "CC79A7", "mexact": "F0E442",
    "malpha": "882255", "mbeta": "332288",
    "srob": "009E73", "sfal": "D55E00", "sunk": "767676",
    "ink": "1a1a1a", "mut": "666666", "cell": "f2f2f2", "tail": "fbe9e5",
}

# the method family: (key used by FH.method_band, colour, legend name), in
# the row order and with the labels of the paper's Table 1: the star-set
# modes, then bound propagation (IBP, CROWN and its two refinements), then
# the MILP member
FAMILY = [("exact", "mexact", "exact"),
          ("hybrid", "mhyb", "hybrid"),
          ("ibp", "mibp", "IBP"),
          ("crown", "mcrown", "CROWN"),
          ("alpha", "malpha", "$\\alpha$-CROWN"),
          ("beta", "mbeta", "$\\beta$-CROWN"),
          ("pwa", "mpwa", "PWA-MILP")]

W = 13.8
T = []          # tikz lines


def emit(s):
    T.append(s)


def path_of(xs, ys):
    return " -- ".join(f"({x:.3f},{y:.3f})" for x, y in zip(xs, ys))


def map_lin(v, lo, hi, a, b):
    v = np.asarray(v, dtype=float)
    return a + (b - a) * (v - lo) / (hi - lo + 1e-15)


def arrow(x0, y0, x1, y1, width="0.8pt", tip="1.6mm", col="mut"):
    emit(f"\\draw[{col},-{{Latex[length={tip}]}},line width={width}] "
         f"({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y1:.3f});")


def sumnode(x, y, r=0.15):
    emit(f"\\draw[thick,fill=black!4] ({x:.3f},{y:.3f}) circle ({r});")
    d = 0.58 * r
    emit(f"\\draw[thick] ({x - d:.3f},{y:.3f}) -- ({x + d:.3f},{y:.3f});")
    emit(f"\\draw[thick] ({x:.3f},{y - d:.3f}) -- ({x:.3f},{y + d:.3f});")


# ------------------------------------------------------------- KAN panels

def kan_panel(x0, y0, w, h, net, mode, zoom=None):
    """Draw a two-layer [2,H,1] KAN. mode='plain': learned curves;
    mode='approx': curves plus per-edge enclosures, box border in the
    colour of the family member supplying that edge's enclosure.
    Returns {(layer, q, p): (x, y, w, h)} box rectangles."""
    L1, L2 = net.layers[0], net.layers[1]
    H = L1.n_out
    gap_in, gap_grp = 0.05, 0.16            # inside a q-pair / between pairs
    bh = (h - H * gap_in - (H - 1) * gap_grp) / (2 * H)
    x_in, x_b1, x_hid = x0 + 0.20, x0 + 1.30, x0 + 2.36
    x_b2, x_out = x0 + 3.18, x0 + w - 0.17
    bw1, bw2 = 1.06, 0.82
    # layer-1 boxes: pair q holds (q,1) above (q,2)
    y1 = {}
    top = y0 + h
    for q in range(H):
        ytop = top - q * (2 * bh + gap_in + gap_grp)
        y1[(q, 0)] = ytop - bh
        y1[(q, 1)] = ytop - 2 * bh - gap_in
    y_hid = [y1[(q, 1)] + bh + gap_in / 2 for q in range(H)]
    y_in = [y0 + 0.66 * h, y0 + 0.34 * h]
    y_out = y0 + h / 2
    # member cycling over the four members that handle degree-3+SiLU
    cyc = ["ibp", "crown", "hybrid", "pwa"]
    colour = {k: c for k, c, _ in FAMILY}
    boxes = []
    for q in range(H):
        for p in range(2):
            boxes.append((0, q, p, x_b1, y1[(q, p)], bw1))
    for q in range(H):
        boxes.append((1, 0, q, x_b2, y_hid[q] - bh / 2, bw2))
    rects = {}
    # connecting lines (drawn first, under boxes)
    for (lay, q, p, xb, yb, bw) in boxes:
        ymid = yb + bh / 2
        if lay == 0:
            emit(f"\\draw[edgeline] ({x_in + 0.16:.3f},{y_in[p]:.3f}) -- "
                 f"({xb - bw / 2:.3f},{ymid:.3f});")
            emit(f"\\draw[edgeline] ({xb + bw / 2:.3f},{ymid:.3f}) -- "
                 f"({x_hid - 0.15:.3f},{y_hid[q]:.3f});")
        else:
            emit(f"\\draw[edgeline] ({x_hid + 0.15:.3f},{y_hid[p]:.3f}) -- "
                 f"({xb - bw / 2:.3f},{ymid:.3f});")
            emit(f"\\draw[edgeline] ({xb + bw / 2:.3f},{ymid:.3f}) -- "
                 f"({x_out - 0.15:.3f},{y_out:.3f});")
    for i, (lay, q, p, xb, yb, bw) in enumerate(boxes):
        ly = L1 if lay == 0 else L2
        gs = edge_range(ly, 90)
        ys = FH.edge_fn(ly, q, p, gs)
        kind = cyc[i % len(cyc)]
        mcol = colour[kind]
        if mode == "approx":
            blo, bhi = FH.method_band(kind, gs, ys, ly.knots)
            rmin, rmax = min(ys.min(), blo.min()), max(ys.max(), bhi.max())
        else:
            rmin, rmax = ys.min(), ys.max()
        pad_y = 0.045
        X = map_lin(gs, gs[0], gs[-1], xb - bw / 2 + 0.06, xb + bw / 2 - 0.06)
        Y = map_lin(ys, rmin, rmax, yb + pad_y, yb + bh - pad_y)
        hl = zoom == (lay, q, p)
        if mode == "approx":
            ec, lw = ("ink", "very thick") if hl else (mcol, "thick")
        else:
            ec, lw = ("ink", "very thick") if hl else ("black!35", "semithick")
        emit(f"\\draw[{lw},{ec},rounded corners=1pt,fill=white] "
             f"({xb - bw / 2:.3f},{yb:.3f}) rectangle "
             f"({xb + bw / 2:.3f},{yb + bh:.3f});")
        if mode == "approx":
            Yl = map_lin(blo, rmin, rmax, yb + pad_y, yb + bh - pad_y)
            Yh = map_lin(bhi, rmin, rmax, yb + pad_y, yb + bh - pad_y)
            emit(f"\\fill[{mcol},opacity=0.30] {path_of(X, Yl)} -- "
                 f"{path_of(X[::-1], Yh[::-1])} -- cycle;")
        emit(f"\\draw[ink,line width=0.6pt] {path_of(X, Y)};")
        rects[(lay, q, p)] = (xb - bw / 2, yb, bw, bh)
    # nodes
    for p, y in enumerate(y_in):
        emit(f"\\draw[semithick,fill=white] ({x_in:.3f},{y:.3f}) "
             f"circle (0.17);")
        emit(f"\\node at ({x_in:.3f},{y:.3f}) {{\\tiny $x_{p + 1}$}};")
    for y in y_hid:
        sumnode(x_hid, y)
    sumnode(x_out, y_out)
    if mode == "plain":
        # the verification problem's objects: input box and output
        emit(f"\\node[anchor=south,inner sep=1pt] at ({x_in:.3f},"
             f"{y_in[0] + 0.20:.3f}) {{\\tiny $\\bm{{x}}\\in\\mathcal{{B}}$}};")
        emit(f"\\node[anchor=north,inner sep=1pt] at ({x_out:.3f},"
             f"{y_out - 0.21:.3f}) {{\\tiny $N(\\bm{{x}})$}};")
    return rects


# --------------------------------------------------------------- zoom panel

def edge_range(ly, n):
    """x-range shown for an edge: the extended grid plus a short piece of each zero tail."""
    kn = ly.knots
    pad = 0.55 * (kn[1] - kn[0])
    return np.linspace(kn[0] - pad, kn[-1] + pad, n)


def zoom_panel(x0, y0, w, h, net, q, p):
    ly = net.layers[0]
    kn = ly.knots
    xs = edge_range(ly, 360)
    lo, hi = xs[0], xs[-1]
    ys = FH.edge_fn(ly, q, p, xs)
    from kanverify.relax import silu
    from kanverify.spline import bspline_basis
    base = ly.w_base[q, p] * silu(xs)
    bumps = bspline_basis(xs, kn, ly.degree) * ly.coef[q, p]   # columns c_i B_{i,k}
    ymin = min(ys.min(), base.min(), bumps.min())
    ymax = max(ys.max(), base.max(), bumps.max())
    pad = 0.12 * (ymax - ymin)

    def MX(v):
        return map_lin(v, lo, hi, x0, x0 + w)

    def MY(v):
        return map_lin(v, ymin - pad, ymax + pad, y0, y0 + h)

    for i in range(len(kn) - 1):
        if i % 2 == 0:
            emit(f"\\fill[cell] ({MX(kn[i]):.3f},{y0:.3f}) rectangle "
                 f"({MX(kn[i + 1]):.3f},{y0 + h:.3f});")
    for a, b in ((lo, kn[0]), (kn[-1], hi)):
        emit(f"\\fill[tail] ({MX(a):.3f},{y0:.3f}) rectangle "
             f"({MX(b):.3f},{y0 + h:.3f});")
    emit(f"\\draw[black!25,line width=0.4pt] ({x0:.3f},{y0:.3f}) rectangle "
         f"({x0 + w:.3f},{y0 + h:.3f});")
    for j in range(bumps.shape[1]):                 # the knots' building blocks
        emit(f"\\draw[black!32,line width=0.35pt] {path_of(MX(xs), MY(bumps[:, j]))};")
    emit(f"\\draw[mut,densely dashed,line width=0.5pt] "
         f"{path_of(MX(xs), MY(base))};")
    emit(f"\\draw[ink,line width=0.9pt] {path_of(MX(xs), MY(ys))};")
    # labels for the three curve types
    jb = int(np.argmax(bumps.max(axis=0)))
    ib = int(np.argmax(bumps[:, jb]))
    emit(f"\\node[anchor=south west,inner sep=0.5pt] at "
         f"({MX(xs[ib]) + 0.04:.3f},{MY(bumps[ib, jb]) + 0.01:.3f}) "
         f"{{\\tiny\\color{{black!55}}$c_iB_{{i,k}}$}};")
    xw = kn[1]
    emit(f"\\node[anchor=north,inner sep=0.5pt] at "
         f"({MX(xw):.3f},{MY(np.interp(xw, xs, base)) - 0.02:.3f}) "
         f"{{\\tiny\\color{{mut}}$w\\,\\mathrm{{silu}}$}};")
    for k in kn:
        emit(f"\\draw[ink,line width=0.5pt] ({MX(k):.3f},{y0:.3f}) -- "
             f"({MX(k):.3f},{y0 + 0.08:.3f});")
    # below the axis: end knots and one cell width
    emit(f"\\node[anchor=north,inner sep=1pt] at ({MX(kn[0]):.3f},"
         f"{y0 - 0.03:.3f}) {{\\tiny $t_{{-k}}$}};")
    emit(f"\\node[anchor=north,inner sep=1pt] at ({MX(kn[-1]):.3f},"
         f"{y0 - 0.03:.3f}) {{\\tiny $t_{{G+k}}$}};")
    i0 = len(kn) // 2 - 1
    ya = y0 - 0.12
    emit(f"\\draw[mut,{{Latex[length=0.9mm]}}-{{Latex[length=0.9mm]}},"
         f"line width=0.4pt] ({MX(kn[i0]):.3f},{ya:.3f}) -- "
         f"({MX(kn[i0 + 1]):.3f},{ya:.3f});")
    emit(f"\\node[anchor=north,inner sep=1pt] at "
         f"({MX((kn[i0] + kn[i0 + 1]) / 2):.3f},{ya - 0.02:.3f}) "
         f"{{\\tiny $h$}};")
    # above the plot: two annotations with leaders
    xpt = (kn[2] + kn[3]) / 2
    xa = MX(xpt)
    emit(f"\\node[anchor=south west,inner sep=1pt] (cp) at ({x0 - 0.02:.3f},"
         f"{y0 + h + 0.06:.3f}) {{\\tiny cubic piece per knot cell}};")
    emit(f"\\draw[mut,line width=0.4pt] (cp.south east) -- "
         f"({xa:.3f},{MY(np.interp(xpt, xs, ys)):.3f});")
    xt = MX((kn[-1] + hi) / 2)
    emit(f"\\node[anchor=south east,inner sep=1pt] (tl) at "
         f"({x0 + w + 0.02:.3f},{y0 + h + 0.06:.3f}) "
         f"{{\\tiny tail: $\\phi=w\\,\\mathrm{{silu}}$}};")
    emit(f"\\draw[mut,line width=0.4pt] ({xt:.3f},{y0 + h + 0.06:.3f}) -- "
         f"({xt:.3f},{y0 + h - 0.10:.3f});")


# ---------------------------------------------------------- family minis

def native_lines(net, q, p, cell):
    """The lines that the native alpha-CROWN and beta-CROWN members put on the
    zoomed layer-1 edge (q, p) when bounding N over B = [a, b]^n, the knot
    cell [a, b] = [t_cell, t_cell+1] in every input.

    Two objectives, N(x) and -N(x) (the lower and the upper bound of N).
    Objective k uses the edge's lower line when its backward coefficient on
    hidden node q is >= 0 and its upper line otherwise, and the member tunes
    only the line it uses; the picture takes the lower line from one objective
    and the upper line from the other (asserted to be the case).  Slopes:
    KANAlpha.run as the members run it (chord initialisation, Adam, the better
    certified bound kept per objective).  Offsets: alpha_crown_member.
    coord_offsets on the whole first-layer batch of coordinate p at those
    slopes -- the same certified call as KANAlpha.certify.

    alpha: the root box, E19.ALPHA_ITERS = 100 steps, the alpha-CROWN member
           as E19 runs it and the appendix states ("Adam, 100 steps"; the
           module default AC.ITERS = 60 is not what the paper reports).
    beta:  the two children of the input split of x_p at BC._split_point
           (the knot of the cell nearest its midpoint, else the midpoint),
           BC.CHILD_ITERS steps each, as beta_crown_member bounds a child.
    Also returns the member's own first branch on this box (its gap score at
    the BaB root, BC.ROOT_ITERS steps), for the log.
    """
    import alpha_crown_member as AC
    import beta_crown_member as BC
    import e19_native_crown as E19
    kn = net.layers[0].knots
    a, b = float(kn[cell]), float(kn[cell + 1])
    lo0 = np.full(net.widths[0], a)
    hi0 = np.full(net.widths[0], b)
    Cm = np.array([[1.0], [-1.0]])

    def lines(lo, hi, iters):
        pr = AC.KANAlpha(net, lo, hi, Cm)
        r = pr.run(iters=iters)
        lam = r["lam_top"][:, q]
        assert (lam[0] >= 0) != (lam[1] >= 0), "both objectives use one line"
        k_lo, k_hi = (0, 1) if lam[0] >= 0 else (1, 0)
        alo = pr.ch0 + pr.sc0 * r["prm"]["lo"]
        ahi = pr.ch0 + pr.sc0 * r["prm"]["hi"]
        Olo, Ohi = AC.coord_offsets(
            pr.pc0[:, p], None if pr.wb0 is None else pr.wb0[:, p], pr.kn0,
            float(lo[p]), float(hi[p]), alo[:, :, p], ahi[:, :, p])
        ln = {"l": float(lo[p]), "u": float(hi[p]),
              "s_lo": float(alo[k_lo, q, p]), "o_lo": float(Olo[k_lo, q]),
              "s_hi": float(ahi[k_hi, q, p]), "o_hi": float(Ohi[k_hi, q]),
              "chord": float(pr.ch0[q, p]), "lb": r["lb"],
              "lb_init": r["lb_init"], "iters": int(iters)}
        gx = np.linspace(ln["l"], ln["u"], 2001)            # sanity, not a proof
        gy = FH.edge_fn(net.layers[0], q, p, gx)
        assert np.all(ln["s_lo"] * gx + ln["o_lo"] <= gy + 1e-12)
        assert np.all(ln["s_hi"] * gx + ln["o_hi"] >= gy - 1e-12)
        return ln, pr, r

    alpha = lines(lo0, hi0, E19.ALPHA_ITERS)[0]
    t, at_knot = BC._split_point(kn, a, b)
    beta = []
    for side in (0, 1):
        lo, hi = lo0.copy(), hi0.copy()
        if side == 0:
            hi[p] = t
        else:
            lo[p] = t
        beta.append(lines(lo, hi, BC.CHILD_ITERS)[0])
    # the member's first branch on B (score of beta_crown_member.bab.settle)
    _, pr, r = lines(lo0, hi0, BC.ROOT_ITERS)
    gT, g0 = BC._gaps(pr, r["prm"], r["lam_top"])
    first = []
    for kk in range(2):
        cands = [(float(gT[kk, hh]), f"z{hh + 1}") for hh in range(gT.shape[1])]
        cands += [(float(g0[kk, :, pp].sum()), f"x{pp + 1}")
                  for pp in range(len(lo0))]
        first.append(max(cands)[1])
    return {"a": a, "b": b, "t": t, "at_knot": at_knot, "alpha": alpha,
            "beta": beta, "first_branch": first}


def family_panel(x0, y0, w, h, net, net_pwl, q, p, cell=2, gap=0.12):
    """One thumbnail per member, all of width (w - (n-1) gap) / n and height
    h, spanning exactly [x0, x0 + w]."""
    ly = net.layers[0]
    kn, poly = ly.pieces()
    cell = min(cell, len(kn) - 2)
    a, b = kn[cell], kn[cell + 1]
    xs = np.linspace(a, b, 90)
    ys = FH.edge_fn(ly, q, p, xs)
    from kanverify.relax import relax_cell
    nat = native_lines(net, q, p, cell)
    for nm_, ln in [("alpha", nat["alpha"])] + [(f"beta{i}", l_)
                                                  for i, l_ in enumerate(nat["beta"])]:
        print(f"  {nm_:6s} ({ln['iters']} steps) x_{p + 1} in "
              f"[{ln['l']:+.3f},{ln['u']:+.3f}]: "
              f"lower {ln['s_lo']:+.4f} x {ln['o_lo']:+.4f}, "
              f"upper {ln['s_hi']:+.4f} x {ln['o_hi']:+.4f} "
              f"(chord {ln['chord']:+.4f}); bounds on N: "
              f"[{ln['lb'][0]:+.4f}, {-ln['lb'][1]:+.4f}] "
              f"(chord init [{ln['lb_init'][0]:+.4f}, {-ln['lb_init'][1]:+.4f}])")
    print(f"  split at {nat['t']:+.3f} (knot: {nat['at_knot']}); member's first "
          f"branch per objective (N, -N): {nat['first_branch']}")
    n = len(FAMILY)
    pwid = (w - (n - 1) * gap) / n
    for i, (kind, cl, nm) in enumerate(FAMILY):
        px = x0 + i * (pwid + gap)
        if kind != "exact":
            fx, fy = xs, ys
        else:
            lyp = net_pwl.layers[0]
            knp = lyp.knots
            cp = min(cell, len(knp) - 2)
            fx = np.linspace(knp[cp], knp[cp + 1], 90)
            fy = FH.edge_fn(lyp, q, p, fx)
        lo_, hi_ = fy.min(), fy.max()
        padv = 0.28 * (hi_ - lo_ + 1e-9)
        ylo, yhi = lo_ - padv, hi_ + padv
        if kind in ("alpha", "beta"):
            # objective-tuned lines can run far outside the curve's padded
            # range (alpha's upper line here: 1.29 against 0.93): widen this
            # thumbnail's y-range to the lines' end values so the whole band,
            # its loosest end included, is drawn rather than clipped.  The
            # curve is then drawn at a smaller vertical scale than its
            # neighbours' (alpha: about 0.68), the band-to-curve proportions
            # are unchanged
            for ln in ([nat["alpha"]] if kind == "alpha" else nat["beta"]):
                ends = [s * x + o for x in (ln["l"], ln["u"])
                        for s, o in ((ln["s_lo"], ln["o_lo"]),
                                     (ln["s_hi"], ln["o_hi"]))]
                ylo, yhi = min(ylo, min(ends)), max(yhi, max(ends))

        def MX(v, _a=fx[0], _b=fx[-1], _px=px, _pw=pwid):
            return map_lin(v, _a, _b, _px + 0.08, _px + _pw - 0.08)

        def MY(v, _lo=ylo, _hi=yhi):
            return map_lin(v, _lo, _hi, y0 + 0.08, y0 + h - 0.08)

        emit(f"\\draw[black!20,line width=0.4pt,fill=white] "
             f"({px:.3f},{y0:.3f}) rectangle ({px + pwid:.3f},{y0 + h:.3f});")
        if kind == "ibp":
            emit(f"\\fill[{cl},opacity=0.30] ({MX(fx[0]):.3f},{MY(lo_):.3f})"
                 f" rectangle ({MX(fx[-1]):.3f},{MY(hi_):.3f});")
        elif kind in ("crown", "hybrid"):
            # the parallel chord band (Lemma "Tightest parallel bounds").
            # Hybrid mode splits only at knots and relaxes each edge inside
            # its knot cell with this same band (kanverify.reach._relax_edges
            # -> parallel_relax), so on one cell it has CROWN's geometry; the
            # two differ in how the band is propagated, not in the band.
            sl, olo, ohi, _, _ = relax_cell(poly[q, p, cell][None, :],
                                            float(kn[cell]),
                                            np.array([ly.w_base[q, p]]),
                                            float(a), float(b))
            Ylo = MY(sl[0] * fx + olo[0])
            Yhi = MY(sl[0] * fx + ohi[0])
            op = 0.40 if kind == "hybrid" else 0.30   # the pink needs more ink
            emit(f"\\fill[{cl},opacity={op:.2f}] {path_of(MX(fx), Ylo)} -- "
                 f"{path_of(MX(fx)[::-1], Yhi[::-1])} -- cycle;")
            emit(f"\\draw[{cl},line width=0.5pt] {path_of(MX(fx), Ylo)};")
            emit(f"\\draw[{cl},line width=0.5pt] {path_of(MX(fx), Yhi)};")
        elif kind == "pwa":
            for j in range(3):
                sa = a + j * (b - a) / 3
                sb = a + (j + 1) * (b - a) / 3
                gx = np.linspace(sa, sb, 30)
                gy = np.interp(gx, fx, fy)
                ch = gy[0] + (gy[-1] - gy[0]) * (gx - sa) / (sb - sa)
                err = np.abs(gy - ch).max()
                emit(f"\\fill[{cl},opacity=0.30] "
                     f"{path_of(MX(gx), MY(ch - err))} -- "
                     f"{path_of(MX(gx)[::-1], MY(ch + err)[::-1])} -- "
                     f"cycle;")
        elif kind in ("alpha", "beta"):
            # the y-range above keeps every line end inside the inner
            # rectangle (0.08 cm margin); the clip is only a guard, 0.04 cm
            # inside the frame so a band can never run into it, and outside
            # the inner rectangle so it does not shave the line strokes
            emit(f"\\begin{{scope}}\\clip ({px + 0.04:.3f},{y0 + 0.04:.3f}) "
                 f"rectangle ({px + pwid - 0.04:.3f},{y0 + h - 0.04:.3f});")
            if kind == "beta":
                xt = float(MX(nat["t"]))
                emit(f"\\draw[black!45,densely dashed,line width=0.4pt] "
                     f"({xt:.3f},{y0:.3f}) -- ({xt:.3f},{y0 + h:.3f});")
            for ln in ([nat["alpha"]] if kind == "alpha" else nat["beta"]):
                gx = np.array([ln["l"], ln["u"]])
                Ylo = MY(ln["s_lo"] * gx + ln["o_lo"])
                Yhi = MY(ln["s_hi"] * gx + ln["o_hi"])
                emit(f"\\fill[{cl},opacity=0.30] {path_of(MX(gx), Ylo)} -- "
                     f"{path_of(MX(gx)[::-1], Yhi[::-1])} -- cycle;")
                emit(f"\\draw[{cl},line width=0.5pt] {path_of(MX(gx), Ylo)};")
                emit(f"\\draw[{cl},line width=0.5pt] {path_of(MX(gx), Yhi)};")
            emit("\\end{scope}")
        else:
            emit(f"\\draw[{cl},line width=2.0pt,opacity=0.75] "
                 f"{path_of(MX(fx), MY(fy))};")
        emit(f"\\draw[ink,line width=0.7pt] {path_of(MX(fx), MY(fy))};")
        # legend: a colour key bar under the panel, the member name below it
        # (an inline swatch made the seven labels touch)
        cx = px + pwid / 2
        emit(f"\\fill[{cl}] ({cx - 0.17:.3f},{y0 - 0.11:.3f}) rectangle "
             f"({cx + 0.17:.3f},{y0 - 0.04:.3f});")
        # anchor=base at one y, so all names share a baseline (with
        # anchor=north, "exact", which has no ascender, sat 0.6 pt higher);
        # y0 - 0.306 is where anchor=north at y0 - 0.12 put the other six
        # (measured from the glyph origins of the typeset PDF)
        emit(f"\\node[anchor=base,inner sep=1pt] at ({cx:.3f},{y0 - 0.306:.3f}) "
             f"{{\\tiny {nm}}};")


# ------------------------------------------------------------- verdict panel

def verdict_panel(x0, y0, w, h):
    rows = json.loads((ROOT / "results" / "e1_exactness.json")
                      .read_text())["rows"]
    q_rows = [r for r in rows if r.get("kind") == "query"]

    def pick(arm, mode, status, min_eps=0.0):
        cand = [r for r in q_rows
                if (r["arm"], r["mode"], r["status"]) == (arm, mode, status)
                and r["eps"] >= min_eps]
        return cand[0] if cand else None

    chips = [
        (pick("cubic", "hybrid", "ROBUST"), "srob",
         "\\ding{51}\\ property satisfied", "certificate: no violation exists"),
        (pick("cubic", "hybrid", "FALSIFIED", 0.15), "sfal",
         "\\ding{55}\\ counterexample", "re-executed on the network"),
        (pick("cubic", "approx", "UNKNOWN"), "sunk",
         "?\\ unknown", "relaxation too loose to decide"),
    ]
    gap = 0.14
    ch = (h - 2 * gap) / 3
    for i, (r, col, lab, sub) in enumerate(chips):
        assert r is not None, "verdict chip lost its backing E1 row"
        cy = y0 + h - (i + 1) * ch - i * gap
        emit(f"\\fill[{col}!12,rounded corners=2pt] "
             f"({x0:.3f},{cy:.3f}) rectangle "
             f"({x0 + w:.3f},{cy + ch:.3f});")
        emit(f"\\fill[{col}] ({x0:.3f},{cy:.3f}) rectangle "
             f"({x0 + 0.06:.3f},{cy + ch:.3f});")
        emit(f"\\node[anchor=west,inner sep=1pt] at "
             f"({x0 + 0.18:.3f},{cy + ch * 0.64:.3f}) "
             f"{{\\scriptsize\\bfseries\\color{{{col}}} {lab}}};")
        emit(f"\\node[anchor=west,inner sep=1pt] at "
             f"({x0 + 0.18:.3f},{cy + ch * 0.28:.3f}) "
             f"{{\\tiny\\color{{mut}} {sub}}};")


# ------------------------------------------------------------ property row

def property_row(x0, y0, w, h, e1_net):
    cw = w / 5.0
    cards = []

    # 1. robustness: reach hull vs decision boundary
    M = np.array([[1.0, -1.0], [1.0, 1.0]])
    x0q, eps = np.array([0.55, 0.35]), 0.05
    astars, _ = reach(e1_net, box_star(x0q - eps, x0q + eps), mode="approx")
    S = astars[0].affine_map(M)
    th = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    P = []
    for aa in th:
        wv = np.array([-np.cos(aa), -np.sin(aa)])
        _, x, _ = S.minimise(wv)
        if x is not None:
            P.append(x)
    P = np.array(P)

    def draw_rob(px, py, pw_, ph_):
        xlo = min(-2, P[:, 0].min() - 1)
        X = map_lin(P[:, 0], xlo, P[:, 0].max() + 1, px + 0.10, px + pw_ - 0.10)
        Y = map_lin(P[:, 1], P[:, 1].min() - 0.5, P[:, 1].max() + 0.5,
                    py + 0.06, py + ph_ - 0.06)
        bx = map_lin(0.0, xlo, P[:, 0].max() + 1, px + 0.10, px + pw_ - 0.10)
        emit(f"\\fill[srob,opacity=0.22] {path_of(X, Y)} -- cycle;")
        emit(f"\\draw[srob,line width=0.6pt] {path_of(X, Y)} -- cycle;")
        emit(f"\\draw[ink,dashed,line width=0.5pt] "
             f"({bx:.3f},{py + 0.06:.3f}) -- ({bx:.3f},{py + ph_ - 0.06:.3f});")
    cards.append(("robustness",
                  "$y_{y^\\ast}>y_j$ on $[\\bm{x}_0\\pm\\varepsilon]$",
                  "annulus KAN", draw_rob))

    # 2. output range: CS4 certified band inside +-1
    rows4 = json.loads((ROOT / "results" / "e5_cs4_feynman.json")
                       .read_text())["rows"]
    v1 = [r for r in rows4 if r.get("kind") == "v1_config"
          and r.get("mode") == "exact"][0]
    cm = float(v1["cert_max_abs"])

    def draw_rng(px, py, pw_, ph_):
        def MYv(v):
            return map_lin(v, -1.35, 1.35, py + 0.04, py + ph_ - 0.04)
        for yy in (-1, 1):
            emit(f"\\draw[sfal,line width=0.6pt] "
                 f"({px + 0.10:.3f},{MYv(yy):.3f}) -- "
                 f"({px + pw_ - 0.10:.3f},{MYv(yy):.3f});")
        emit(f"\\fill[srob,opacity=0.22] "
             f"({px + 0.40:.3f},{MYv(-cm):.3f}) rectangle "
             f"({px + pw_ - 0.40:.3f},{MYv(cm):.3f});")
        emit(f"\\node at ({px + pw_ / 2:.3f},{MYv(0):.3f}) "
             f"{{\\tiny $\\pm{cm:.3f}$}};")
    cards.append(("output range",
                  "$N(\\mathcal{B})\\subseteq[\\underline{y},\\overline{y}]$",
                  "CS4: $|f_{\\mathrm{net}}|\\le1$", draw_rng))

    # 3. barrier: raster field + vector level set + initial set
    bnet, brec = FH.get_barrier_net()
    g = np.linspace(-1, 1, 70)
    XX, YY = np.meshgrid(g, g)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    BB = (brec["mu"] + brec["sd"] * bnet.forward(pts)[:, 0]).reshape(XX.shape)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    DATA.mkdir(parents=True, exist_ok=True)
    figb, axb = plt.subplots(figsize=(2, 1.4))
    axb.contourf(XX, YY, BB, levels=8, cmap="RdBu_r", alpha=0.85)
    axb.set_xticks([]); axb.set_yticks([])
    axb.axis("off")
    figb.subplots_adjust(0, 0, 1, 1)
    figb.savefig(DATA / "barrier.png", dpi=200)
    plt.close(figb)
    cs = plt.contour(XX, YY, BB, levels=[0.0])
    zero_paths = [p.vertices for p in cs.collections[0].get_paths()] \
        if hasattr(cs, "collections") else \
        [p.vertices for p in cs.get_paths()]
    plt.close("all")

    # third barrier condition: L_f B <= 0 on {B = 0}, certified for this
    # cubic barrier under the trained cubic controller (results/e11c_lie_deep)
    # -> the closed-loop flow points into {B < 0} on the level set; drawn as
    # arrows at a few level-set points (direction only, normalised length)
    lie = json.loads((ROOT / "results" / "e11c_lie_deep.json").read_text())
    agg = [r for r in lie["rows"] if r.get("kind") == "agg"
           and r.get("variant") == "nat"][0]
    assert agg["discharged"] and agg["worst_sup_L"] < 0
    from kanverify import KAN
    cnet = KAN.load(ROOT / "benchmarks" / "nets" / "cs1-ctrl-cubic.npz")
    crec = FH.C.load_case("cs1-ctrl")
    XL = FH.C.CS1_XLIM                     # net inputs are x / XL in [-1, 1]
    zp = max(zero_paths, key=len)
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(zp, axis=0).T))]
    at = (np.arange(6) + 0.5) * arc[-1] / 6
    lv = zp[np.minimum(np.searchsorted(arc, at), len(zp) - 1)]
    u_raw = (float(np.ravel(crec["mu"])[0])
             + float(np.ravel(crec["sd"])[0]) * cnet.forward(lv)[:, 0])
    xr = lv * XL
    fdir = np.column_stack([xr[:, 1], 9.8 * np.sin(xr[:, 0]) + u_raw]) / XL
    eh = 1e-6
    gB = np.column_stack([(bnet.forward(lv + e)[:, 0] - bnet.forward(lv - e)[:, 0])
                          / (2 * eh) for e in (np.array([eh, 0.0]),
                                               np.array([0.0, eh]))])
    assert np.all(np.sum(gB * fdir, axis=1) < 0)   # flow enters {B < 0}

    def draw_bar(px, py, pw_, ph_):
        emit(f"\\node[anchor=south west,inner sep=0pt] at "
             f"({px:.3f},{py:.3f}) {{\\includegraphics[width="
             f"{pw_:.3f}cm,height={ph_:.3f}cm]{{figures/hero_data/"
             f"barrier.png}}}};")
        for v in zero_paths:
            X = map_lin(v[:, 0], -1, 1, px, px + pw_)
            Y = map_lin(v[:, 1], -1, 1, py, py + ph_)
            emit(f"\\draw[ink,line width=0.7pt] {path_of(X[::3], Y[::3])};")
        r_ = 0.191
        X0_, X1_ = map_lin(np.array([-r_, r_]), -1, 1, px, px + pw_)
        Y0_, Y1_ = map_lin(np.array([-r_, r_]), -1, 1, py, py + ph_)
        emit(f"\\draw[srob,line width=0.6pt] ({X0_:.3f},{Y0_:.3f}) "
             f"rectangle ({X1_:.3f},{Y1_:.3f});")
        for (u0, v0), (fx, fy) in zip(lv, fdir):
            a0 = map_lin(u0, -1, 1, px, px + pw_)
            b0 = map_lin(v0, -1, 1, py, py + ph_)
            dx, dy = fx * pw_ / 2, fy * ph_ / 2
            s = 0.19 / np.hypot(dx, dy)
            emit(f"\\draw[white,-{{Latex[length=0.9mm]}},line width=0.6pt] "
                 f"({a0:.3f},{b0:.3f}) -- ({a0 + s * dx:.3f},{b0 + s * dy:.3f});")
    cards.append(("barrier conditions",
                  "$B|_{\\mathrm{init}}<0<B|_{\\mathrm{unsafe}}$",
                  "CS1: with $\\mathcal{L}_fB\\le0$", draw_bar))

    # 4. ordering: a proved slab pair (certified max below certified min)
    rows2 = json.loads((ROOT / "results" / "e5_cs2_toy.json")
                       .read_text())["rows"]
    pr = [r for r in rows2 if r.get("kind") == "q2_pair"
          and r.get("verdict") == "PROVED" and r.get("mode") == "exact"][0]
    assert float(pr["cert_min_upper"]) >= float(pr["cert_max_lower"])

    def draw_ord(px, py, pw_, ph_):
        y_lo, y_hi = py + 0.40 * ph_, py + 0.66 * ph_
        xl0, xl1 = px + 0.14, px + 0.44 * pw_
        xr0, xr1 = px + 0.56 * pw_, px + pw_ - 0.14
        emit(f"\\draw[mibp,line width=1.4pt,line cap=round] "
             f"({xl0:.3f},{y_lo:.3f}) -- ({xl1:.3f},{y_lo:.3f});")
        emit(f"\\draw[mcrown,line width=1.4pt,line cap=round] "
             f"({xr0:.3f},{y_hi:.3f}) -- ({xr1:.3f},{y_hi:.3f});")
        emit(f"\\draw[mut,-{{Latex[length=1.1mm]}},line width=0.5pt] "
             f"({xl1 + 0.05:.3f},{y_lo + 0.04:.3f}) -- "
             f"({xr0 - 0.05:.3f},{y_hi - 0.04:.3f});")
        emit(f"\\node[anchor=north,inner sep=1pt] at "
             f"({(xl0 + xl1) / 2:.3f},{y_lo - 0.07:.3f}) "
             f"{{\\tiny max over $S_1$}};")
        emit(f"\\node[anchor=south,inner sep=1pt] at "
             f"({(xr0 + xr1) / 2:.3f},{y_hi + 0.07:.3f}) "
             f"{{\\tiny min over $S_2$}};")
    cards.append(("monotone ordering",
                  "$\\max_{S_1} N\\le\\min_{S_2} N$",
                  "CS2: proved slab pair", draw_ord))

    # 5. one-step reachability: the input box moves under one Euler step and
    # its certified image stays inside the target box T.  Drawn as a
    # schematic: in CS3 (X0 = [0.9,1.1]^2, T = [0.85,1.15]^2, dt = 0.01) the
    # step moves the box by about 10% of its width, which is invisible at card
    # size.  The verified fact it depicts is asserted from the audited row.
    rows3 = json.loads((ROOT / "results" / "e5_cs3_lv.json")
                       .read_text())["rows"]
    r1 = [r for r in rows3 if r.get("kind") == "r1"
          and r.get("mode") == "exact"][0]
    slo, shi = r1["s_cert_lo"], r1["s_cert_hi"]
    assert r1["s_in_T"] and min(slo) >= 0.85 and max(shi) <= 1.15

    def draw_rch(px, py, pw_, ph_):
        def L(u, v):
            return px + u * pw_, py + v * ph_

        def rect(u0, v0, u1, v1):
            a, b = L(u0, v0), L(u1, v1)
            return f"({a[0]:.3f},{a[1]:.3f}) rectangle ({b[0]:.3f},{b[1]:.3f})"
        # target box T
        emit(f"\\fill[srob,opacity=0.06] {rect(0.06, 0.03, 0.94, 0.97)};")
        emit(f"\\draw[srob,line width=0.7pt] {rect(0.06, 0.03, 0.94, 0.97)};")
        tl = L(0.925, 0.955)
        emit(f"\\node[anchor=north east,inner sep=1pt] at "
             f"({tl[0]:.3f},{tl[1]:.3f}) {{\\tiny\\color{{srob}}$T$}};")
        # input box X0 (upper left)
        emit(f"\\fill[black!7] {rect(0.14, 0.50, 0.42, 0.89)};")
        emit(f"\\draw[mut,densely dashed,line width=0.5pt] "
             f"{rect(0.14, 0.50, 0.42, 0.89)};")
        xl = L(0.15, 0.885)
        emit(f"\\node[anchor=north west,inner sep=1pt] at "
             f"({xl[0]:.3f},{xl[1]:.3f}) {{\\tiny\\color{{mut}}$\\mathcal{{B}}$}};")
        # its image under x -> x + dt N(x): a sheared set, lower right
        img = [L(0.60, 0.11), L(0.87, 0.17), L(0.85, 0.53), L(0.58, 0.47)]
        pth = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in img) + " -- cycle"
        emit(f"\\fill[mhyb,opacity=0.30] {pth};")
        emit(f"\\draw[mhyb,line width=0.6pt] {pth};")
        # the step
        a, b = L(0.40, 0.55), L(0.60, 0.36)
        emit(f"\\draw[ink,-{{Latex[length=1.1mm]}},line width=0.6pt] "
             f"({a[0]:.3f},{a[1]:.3f}) to[out=-35,in=150] "
             f"({b[0]:.3f},{b[1]:.3f});")
    cards.append(("one-step reachability", "$\\bm{x}+\\Delta t\\,N(\\bm{x})\\in T$",
                  "CS3: KAN-ODE step", draw_rch))

    for i, (name, formula, tag, drawer) in enumerate(cards):
        cx = x0 + i * cw + 0.10
        ccw = cw - 0.20
        emit(f"\\draw[black!18,fill=black!2,rounded corners=2pt,"
             f"line width=0.5pt] ({cx:.3f},{y0:.3f}) "
             f"rectangle ({cx + ccw:.3f},{y0 + h:.3f});")
        drawer(cx + 0.08, y0 + 1.12, ccw - 0.16, h - 1.22)
        emit(f"\\node[anchor=north] at ({cx + ccw / 2:.3f},"
             f"{y0 + 1.05:.3f}) {{\\scriptsize\\bfseries {name}}};")
        emit(f"\\node[anchor=north] at ({cx + ccw / 2:.3f},"
             f"{y0 + 0.73:.3f}) {{\\tiny {formula}}};")
        emit(f"\\node[anchor=north] at ({cx + ccw / 2:.3f},"
             f"{y0 + 0.42:.3f}) {{\\tiny\\color{{mut}} {tag}}};")


# ------------------------------------------------------- diverse tiny nets

def get_diverse_nets():
    """[2,3,1] KANs whose nine edges carry visually distinct shapes.

    Edges are least-squares spline projections of representative
    activations (waves, parabolas, kinks, steps, bumps), so the schematic
    shows the variety a KAN edge can take. Deterministic and cached like
    fig_hero's nets; the degree-1 no-base sibling backs the exact member.
    """
    from kanverify import KAN
    from kanverify.relax import silu
    from kanverify.spline import bspline_basis
    FH.CACHE.mkdir(parents=True, exist_ok=True)
    targets = {
        (0, 0, 0): lambda x: np.exp(-3.0 * x ** 2) - 0.4,
        (0, 0, 1): lambda x: 0.7 * x ** 2 - 0.35,
        (0, 1, 0): lambda x: 0.8 * np.abs(x) - 0.4,
        (0, 1, 1): lambda x: 0.9 * np.tanh(2.5 * x),
        (0, 2, 0): lambda x: 0.25 * x ** 3 - 0.5 * x,
        (0, 2, 1): lambda x: 0.8 * np.sin(2.2 * x),
        (1, 0, 0): lambda x: 0.6 * np.sin(1.4 * x + 0.5),
        (1, 0, 1): lambda x: -0.5 * x ** 2 + 0.3,
        (1, 0, 2): lambda x: 0.8 * np.tanh(1.5 * x - 0.5),
    }
    out = []
    for name, deg, ub in (("tiny_231_diverse_v2.npz", 3, True),
                          ("tiny_231_diverse_v2_pwl.npz", 1, False)):
        p = FH.CACHE / name
        if not p.exists():
            net = KAN([2, 3, 1], seed=0, degree=deg, num_cells=4,
                      use_base=ub, grid_min=-1.6, grid_max=1.6)
            for (lay, q, pp), f in targets.items():
                ly = net.layers[lay]
                xs = np.linspace(ly.grid_min, ly.grid_max, 240)
                B = bspline_basis(xs, ly.knots, ly.degree)
                y = f(xs)
                if ub:
                    ly.w_base[q, pp] = 0.25
                    y = y - 0.25 * silu(xs)
                ly.coef[q, pp] = np.linalg.lstsq(B, y, rcond=None)[0]
            net.save(p)
        out.append(KAN.load(p))
    return out[0], out[1]


# -------------------------------------------------------------------- main

def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_FIGS / "hero.tikz"))
    ap.add_argument("--data", default=str(DATA),
                    help="directory for barrier.png")
    args = ap.parse_args()
    DATA = Path(args.data)

    tiny, tiny_pwl = get_diverse_nets()
    qB, pB = 2, 1                          # the zoomed edge: bottom layer-1 edge (sine)
    zoom = (0, qB, pB)
    from kanverify import KAN
    e1_net = KAN.load(FH.CACHE / "e1_cubic.npz")

    F1B, F1T = 2.95, 9.40                  # loop frame
    F2B, F2T = 0.00, 2.62                  # property frame
    emit("% AUTO-GENERATED by experiments/gen_hero_tikz.py -- do not edit")
    for k, v in COLORS.items():
        emit(f"\\definecolor{{{k}}}{{HTML}}{{{v}}}")
    emit("\\pgfdeclarelayer{bg}")
    emit("\\pgfsetlayers{bg,main}")
    emit("\\begin{tikzpicture}[x=1cm,y=1cm,"
         "edgeline/.style={black!30,line width=0.45pt},"
         "lens/.style={black!30,densely dashed,line width=0.45pt},"
         "hdr/.style={anchor=north,inner sep=1pt}]")
    # frames with their titles set on the border
    for (yb, yt, title) in ((F1B, F1T, "the verification loop"),
                            (F2B, F2T, "properties verified in this paper")):
        emit(f"\\draw[black!30,rounded corners=3pt,line width=0.7pt] "
             f"(0,{yb:.2f}) rectangle ({W:.2f},{yt:.2f});")
        emit(f"\\node[anchor=west,fill=white,inner xsep=3pt,inner ysep=1pt]"
             f" at (0.30,{yt:.2f}) {{\\scriptsize\\bfseries {title}}};")

    # ---- row 1: KAN -> enclosed KAN -> verdicts
    R1B, R1H = 6.45, 2.35
    AX, AW = 0.30, 4.25
    BX = 5.10
    VX, VW = 9.95, 3.60
    rA = kan_panel(AX, R1B, AW, R1H, tiny, "plain", zoom=zoom)
    kan_panel(BX, R1B, AW, R1H, tiny, "approx", zoom=None)
    verdict_panel(VX, R1B, VW, R1H)
    yh = R1B + R1H + 0.36
    emit(f"\\node[hdr] at ({AX + AW / 2:.3f},{yh:.3f}) "
         f"{{\\scriptsize\\color{{mut}} the KAN to verify}};")
    emit(f"\\node[hdr] at ({BX + AW / 2:.3f},{yh:.3f}) "
         f"{{\\scriptsize\\color{{mut}} every edge soundly enclosed}};")
    emit(f"\\node[hdr] at ({VX + VW / 2:.3f},{yh:.3f}) "
         f"{{\\scriptsize\\color{{mut}} is $N(\\bm{{x}})\\in\\Pi$ for all "
         f"$\\bm{{x}}\\in\\mathcal{{B}}$?}};")
    ymid = R1B + R1H / 2
    arrow(AX + AW + 0.08, ymid, BX - 0.10, ymid)
    arrow(BX + AW + 0.08, ymid, VX - 0.10, ymid)
    yf = R1B - 0.12
    emit(f"\\node[hdr,fill=white,inner sep=1.5pt] at ({AX + AW / 2:.3f},"
         f"{yf:.3f}) {{\\scriptsize $z_q=\\sum_p \\phi_{{q,p}}(x_p)$}};")
    emit(f"\\node[hdr,fill=white,inner sep=1.5pt] at ({BX + AW / 2:.3f},"
         f"{yf:.3f}) {{\\scriptsize $s\\,x+\\underline{{o}}\\le\\phi(x)\\le "
         f"s\\,x+\\overline{{o}}$ per edge}};")

    # ---- row 2: zoom -> family
    R2B, R2H = 3.92, 1.52
    ZX, ZW = 0.55, 4.25
    # seven thumbnails span [FX, FX + FW]; they keep the row height and
    # narrow to fit (1.09 cm wide, from 1.29 cm with five)
    FX, FW = 5.26, 8.36
    zoom_panel(ZX, R2B, ZW, R2H, tiny, qB, pB)
    family_panel(FX, R2B, FW, R2H, tiny, tiny_pwl, qB, pB)
    arrow(ZX + ZW + 0.10, R2B + R2H / 2, FX - 0.06, R2B + R2H / 2)
    yc = R2B - 0.44
    emit(f"\\node[hdr] at ({ZX + ZW / 2:.3f},{yc:.3f}) "
         f"{{\\scriptsize zoomed edge $\\phi_{{q,p}}$: its knots are the "
         f"branch points}};")
    emit(f"\\node[hdr] at ({FX + FW / 2:.3f},{yc:.3f}) "
         f"{{\\scriptsize the method family: how each member encloses one "
         f"knot cell}};")
    # zoom lenses (bg layer: they pass behind panels and labels)
    bx, by, bw_, bh_ = rA[zoom]
    ztop = R2B + R2H + 0.40
    emit("\\begin{pgfonlayer}{bg}")
    emit(f"\\draw[lens] ({bx:.3f},{by:.3f}) -- ({ZX:.3f},{ztop:.3f});")
    emit(f"\\draw[lens] ({bx + bw_:.3f},{by:.3f}) -- "
         f"({ZX + ZW:.3f},{ztop:.3f});")
    emit("\\end{pgfonlayer}")
    # loop -> properties
    arrow(W / 2, F1B - 0.03, W / 2, F2T + 0.04)

    # ---- properties
    property_row(0.15, F2B + 0.10, W - 0.30, F2T - F2B - 0.26, e1_net)
    emit("\\end{tikzpicture}")

    out = Path(args.out)
    out.write_text("\n".join(T), encoding="utf-8")
    print("wrote", out, f"({len(T)} tikz lines)")


if __name__ == "__main__":
    main()
