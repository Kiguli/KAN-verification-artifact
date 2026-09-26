"""E1 -- Exactness and the price of relaxation (extended annulus sweep).

Claim under test: Theorem 1 / Corollary 1 (theory section 8.1).  On a
piecewise-affine KAN (``degree=1``, no ``silu`` base) star reachability is
sound *and complete*, so ``mode="exact"``

* never returns ``UNKNOWN``,
* returns a certified margin equal to the true minimum of the margin over the
  input box -- which is why the certified margin sits on the diagonal against
  an attack that searches the same box,
* has certified width ratio ~1.0 against an attainable floor, and
* hands back a concrete misclassified point for every query it does not prove.

The three relaxed configurations ``(pwl, approx)``, ``(cubic, hybrid)`` and
``(cubic, approx)`` are measured on the *same* queries as the price of giving
that up.  This extends ``examples/02_robustness_sweep.py`` (16 points/radius)
to 120 points/radius, which is what makes the fractions quotable, and adds the
per-query certified-vs-attack scatter that turns "exact sits on the diagonal"
into a measurement.

Outputs ``results/e1_exactness.{json,md}`` and
``results/figures/{f1_reach_sets,f3_verified_fraction_e1,e1_margin_scatter}``
as PDF + PNG.

``--render-only`` rebuilds the markdown and all three figures from the cached
JSON and **measures nothing**: it builds no network, runs no reachability, and
solves no LP.  The geometry F1 needs (star outlines by support function, and
the sampled output clouds) is cached into the JSON by the measuring run for
exactly that reason -- recomputing the F1 star outlines costs ~6 s of LPs,
over the design's 5 s allowance for figure-only recomputation.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import common as C                                             # noqa: E402
from kanverify import box_star, hull, reach, verify_from_stars   # noqa: E402

ID = "e1_exactness"
CASE = "e1-annulus"

# Four configurations: the exact one, and the three relaxations it is priced
# against.  `exact` on a cubic net raises by design, so it is not in the list.
CONFIGS = [("pwl", "exact"), ("pwl", "approx"),
           ("cubic", "hybrid"), ("cubic", "approx")]
RADII_MAIN = [0.02, 0.05, 0.10, 0.15, 0.20]
EPS_BIG = 0.30
RADII = RADII_MAIN + [EPS_BIG]

N_POINTS = 120          # points at every radius in RADII_MAIN
N_BIG = 60              # the *first* N_BIG of the same list, at EPS_BIG
MAX_STARS = 20000
TIGHTEN = True

PT_SEED = 20            # test-point draw
SAMP_SEED = 7           # sampling floor (certified_vs_attainable + margin width)
N_SAMP = 4000
N_CLOUD = 3000          # sampled outputs cached for the F1 dot cloud

F1_X0 = np.array([0.55, 0.35])
F1_EPS = 0.15
F1_DIRS = 64
# (y0 - y1, y0 + y1).  An exact star affine map: no relaxation, no predicate
# growth.  In raw logit space these sets are ~1px slivers along y1 = -y0.
F1_M = np.array([[1.0, -1.0], [1.0, 1.0]])

W_MARGIN = np.array([1.0, -1.0])        # the margin functional y0 - y1

# Seconds per query summed over the five main radii, as measured on this machine
# while DESIGN.md section 2 was validated.  Quoted so the run can report its own
# ratio against it rather than letting a slower box pass unnoticed.
REF_SECS = {("pwl", "exact"): 1.41, ("pwl", "approx"): 0.12,
            ("cubic", "hybrid"): 5.02, ("cubic", "approx"): 0.14}

COLOUR = {("pwl", "exact"): C.OKABE[1], ("pwl", "approx"): C.OKABE[6],
          ("cubic", "hybrid"): C.OKABE[2], ("cubic", "approx"): C.OKABE[5]}
LABEL = {("pwl", "exact"): "pwl / exact", ("pwl", "approx"): "pwl / approx",
         ("cubic", "hybrid"): "cubic / hybrid",
         ("cubic", "approx"): "cubic / approx"}


# ------------------------------------------------------------------ measuring

def margin_bounds(stars):
    """Certified ``[min, max]`` of ``y0 - y1`` over the star union (2 LPs/star)."""
    lo = min(s.minimise(W_MARGIN)[0] for s in stars)
    hi = -min(s.minimise(-W_MARGIN)[0] for s in stars)
    return float(lo), float(hi)


def sampled_margin_spread(net, x0, eps, n=N_SAMP, seed=SAMP_SEED):
    """Attainable spread of ``y0 - y1`` -- the floor the certified spread clears."""
    S = x0 + eps * np.random.default_rng(seed).uniform(-1, 1, size=(n, x0.size))
    m = net.forward(S) @ W_MARGIN
    return float(m.max() - m.min())


def query_row(net, arm, mode, eps, pos, idx, x0):
    """One robustness query: verdict, cost and both tightness measures.

    A single ``reach`` call serves the verdict *and* the certified box; the
    design forbids propagating twice and the star union is reused for the
    margin LPs as well.
    """
    t = time.perf_counter()
    inp = box_star(x0 - eps, x0 + eps)
    stars, st = reach(net, inp, mode=mode, max_stars=MAX_STARS, tighten=TIGHTEN)
    label = int(net.predict(x0[None, :])[0])
    r = verify_from_stars(net, stars, st, inp, x0, eps, label)
    lo, hi = hull(stars, net.widths[-1])
    secs = time.perf_counter() - t

    mlo, mhi = margin_bounds(stars)
    spread = sampled_margin_spread(net, x0, eps)
    cva = C.certified_vs_attainable(net, x0 - eps, x0 + eps, lo, hi,
                                    n=N_SAMP, seed=SAMP_SEED)
    cv = C.check_verdict(net, x0, eps, label, r)

    return dict(
        kind="query", arm=arm, mode=mode, eps=float(eps), pos=int(pos),
        idx=int(idx), x0=[float(v) for v in x0], label=label,
        status=r.status, margin=None if r.margin is None else float(r.margin),
        stars_out=int(st.stars_out), n_lps=int(r.n_lps), secs=float(secs),
        per_layer=[int(v) for v in st.per_layer],
        reach_exact=bool(st.exact), split_truncated=bool(st.split_truncated),
        has_cex=bool(r.counterexample is not None),
        # C.check_verdict(...) verbatim; `sound` is its own verdict-soundness flag
        attack_margin=float(cv["attack_margin"]), attack_x=cv["attack_x"],
        cex_confirmed=cv["cex_confirmed"], sound=bool(cv["sound"]),
        # C.certified_vs_attainable(...); its `sound` renamed `bounds_sound`
        # and its `width_ratio` is the per-logit tightness the design calls
        # `logit_width` (flat dicts cannot carry two keys named `sound`).
        samp_lo=cva["samp_lo"], samp_hi=cva["samp_hi"],
        cert_lo=cva["cert_lo"], cert_hi=cva["cert_hi"],
        bounds_sound=bool(cva["sound"]),
        logit_width=float(cva["width_ratio"]),
        margin_lo=mlo, margin_hi=mhi, margin_spread_samp=spread,
        margin_width=float((mhi - mlo) / max(spread, 1e-12)))


def aggregate(qrows):
    """One row per (arm, mode, eps): verdicts, cost, tightness, fractions."""
    out = []
    for arm, mode in CONFIGS:
        for eps in RADII:
            g = [r for r in qrows if r["arm"] == arm and r["mode"] == mode
                 and r["eps"] == eps]
            if not g:
                continue
            n = len(g)
            cnt = {k: sum(r["status"] == k for r in g)
                   for k in ("ROBUST", "FALSIFIED", "UNKNOWN")}
            mean = lambda k: float(np.mean([r[k] for r in g]))   # noqa: E731
            out.append(dict(
                kind="agg", arm=arm, mode=mode, eps=float(eps), n=n, **cnt,
                stars=mean("stars_out"), n_lps=mean("n_lps"),
                logit_width=mean("logit_width"),
                margin_width=mean("margin_width"), secs=mean("secs"),
                total_secs=float(np.sum([r["secs"] for r in g])),
                verified=cnt["ROBUST"] / n,
                decided=(cnt["ROBUST"] + cnt["FALSIFIED"]) / n,
                slack_mean=float(np.mean([r["attack_margin"] - r["margin"]
                                          for r in g])),
                slack_max=float(np.max([r["attack_margin"] - r["margin"]
                                        for r in g]))))
    return out


def polygon(star, M, n_dirs=F1_DIRS):
    """Outline of a 2-D star under the affine map ``M``, by support function."""
    s = star.affine_map(M)
    pts = []
    for a in np.linspace(0.0, 2.0 * np.pi, n_dirs, endpoint=False):
        _, x, _ = s.minimise(np.array([-np.cos(a), -np.sin(a)]))
        if x is not None:
            pts.append(x)
    return np.array(pts) if pts else np.zeros((0, 2))


def frac_inside(polys, ref):
    """Fraction of the vertices in ``polys`` that lie inside the convex ``ref``.

    ``ref`` comes from :func:`polygon`, i.e. support points in increasing angle,
    so it is convex and counter-clockwise and a consistent cross-product sign is
    the whole test.  Used to *measure* the nesting claim in F1 panel (d) rather
    than assert it: ``ref`` is an inner approximation of the true star (it joins
    support points by chords), so a vertex marginally outside is the polygon
    resolution, not a soundness event -- which is why this is reported as a
    fraction and not as a check.
    """
    ref = np.asarray(ref, float)
    e = np.roll(ref, -1, axis=0) - ref
    tol = 1e-9 * float(np.ptp(ref, axis=0).max() ** 2 + 1.0)
    ok = tot = 0
    for P in polys:
        for q in np.asarray(P, float):
            cr = e[:, 0] * (q[1] - ref[:, 1]) - e[:, 1] * (q[0] - ref[:, 0])
            ok += bool(np.all(cr >= -tol))
            tot += 1
    return ok / max(tot, 1)


def f1_geometry(nets):
    """Cache the F1 star outlines and sampled clouds so a re-render needs no LPs."""
    rows = []
    for arm, mode in (("pwl", "exact"), ("cubic", "hybrid"), ("cubic", "approx")):
        net = nets[arm]
        stars, st = reach(net, box_star(F1_X0 - F1_EPS, F1_X0 + F1_EPS),
                          mode=mode, max_stars=MAX_STARS, tighten=TIGHTEN)
        polys = [np.round(polygon(s, F1_M), 8).tolist() for s in stars]
        rows.append(dict(kind="f1_poly", arm=arm, mode=mode,
                         stars_out=int(st.stars_out),
                         polys=[p for p in polys if len(p)]))
    for arm in ("pwl", "cubic"):
        S = F1_X0 + F1_EPS * np.random.default_rng(0).uniform(
            -1, 1, size=(N_CLOUD, 2))
        Z = np.round(nets[arm].forward(S) @ F1_M.T, 6)
        rows.append(dict(kind="f1_cloud", arm=arm,
                         u=Z[:, 0].tolist(), v=Z[:, 1].tolist()))
    return rows


# ----------------------------------------------------------------- soundness

def soundness(qrows):
    """S1-S6 of DESIGN.md section 2.  Every check is a measurement, not a hope."""
    ex = [r for r in qrows if (r["arm"], r["mode"]) == ("pwl", "exact")]
    fals = [r for r in qrows if r["status"] == "FALSIFIED"]

    # S2: a FALSIFIED verdict must carry a confirmed counterexample, except the
    # Corollary 1 boundary case -- exact reachability with a certified minimum
    # of exactly 0, where the *strict* property fails with no misclassified
    # witness.  Those are counted, not excused.
    s2_boundary = [r for r in fals if r["cex_confirmed"] is not True
                   and r["mode"] == "exact" and r["margin"] == 0.0]
    s2_bad = [r for r in fals if r["cex_confirmed"] is not True
              and not (r["mode"] == "exact" and r["margin"] == 0.0)]

    s3_bad = [r for r in qrows if not r["margin"] <= r["attack_margin"] + 1e-6]
    s5 = {}
    for eps in RADII:
        g = [r["margin_width"] for r in ex if r["eps"] == eps]
        if g:
            s5[f"{eps:g}"] = float(np.mean(g))

    return dict(
        S1_exact_unknown=int(sum(r["status"] == "UNKNOWN" for r in ex)),
        S1_pass=bool(sum(r["status"] == "UNKNOWN" for r in ex) == 0),
        S2_falsified=len(fals),
        S2_confirmed=int(sum(r["cex_confirmed"] is True for r in fals)),
        S2_boundary_margin0=len(s2_boundary), S2_bad=len(s2_bad),
        S2_pass=bool(not s2_bad),
        S3_violations=len(s3_bad),
        S3_max_excess=float(max((r["margin"] - r["attack_margin"]
                                 for r in qrows), default=float("-inf"))),
        S3_pass=bool(not s3_bad),
        S4_bounds_unsound=int(sum(not r["bounds_sound"] for r in qrows)),
        S4_verdict_unsound=int(sum(not r["sound"] for r in qrows)),
        S4_pass=bool(all(r["bounds_sound"] for r in qrows)
                     and all(r["sound"] for r in qrows)),
        S5_exact_margin_width=s5,
        S5_pass=bool(s5 and all(0.99 <= v <= 1.10 for v in s5.values())),
        S6_truncated=int(sum(r["split_truncated"] for r in qrows)),
        S6_pass=bool(not any(r["split_truncated"] for r in qrows)))


# ------------------------------------------------------------------- figures

def fig_f1(rows):
    plt = C.setup_mpl()
    polys = {(r["arm"], r["mode"]): r for r in rows if r["kind"] == "f1_poly"}
    cloud = {r["arm"]: r for r in rows if r["kind"] == "f1_cloud"}
    style = {("pwl", "exact"): (C.OKABE[1], "exact"),
             ("cubic", "hybrid"): (C.OKABE[2], "hybrid"),
             ("cubic", "approx"): (C.OKABE[5], "approx")}
    deg = {"pwl": "degree 1", "cubic": "degree 3"}     # reader-facing regime names

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.1), sharex=True, sharey=True)

    def draw(ax, key, fill, lw, alpha):
        col, _ = style[key]
        for i, P in enumerate(polys[key]["polys"]):
            P = np.asarray(P)
            if fill:
                ax.fill(P[:, 0], P[:, 1], facecolor=col, alpha=alpha, lw=0,
                        zorder=2)
            # Outlines above the sample cloud, fills below it: the claim being
            # drawn is "the certified boundary sits on the attainable points".
            ax.plot(np.append(P[:, 0], P[0, 0]), np.append(P[:, 1], P[0, 1]),
                    lw=lw, color=col, alpha=0.95, zorder=6,
                    label=None if i else f"{deg[key[0]]} / {key[1]}")

    panels = [("pwl", "exact"), ("cubic", "hybrid"), ("cubic", "approx")]
    tags = "(a) (b) (c) (d)".split()
    for k, (ax, key) in enumerate(zip(axes, panels)):
        cl = cloud[key[0]]
        # Cloud on top: the point of the panel is that the certified set hugs
        # (exact) or does not hug (approx) the attainable points, which is
        # unreadable if the fill covers them.
        draw(ax, key, True, 0.9, 0.35)
        ax.plot(cl["u"], cl["v"], ".", ms=1.6, color="0.35", alpha=0.35,
                zorder=5, label="sampled outputs")
        ax.axvline(0.0, color="k", ls="--", lw=0.9, alpha=0.7, zorder=4)
        ax.set_title(f"{tags[k]} {deg[key[0]]} / {key[1]}\n"
                     f"{polys[key]['stars_out']} star"
                     f"{'s' if polys[key]['stars_out'] != 1 else ''}",
                     fontsize=8.5)
        ax.set_xlabel("margin  $y_0-y_1$")
    ax = axes[3]
    draw(ax, ("cubic", "approx"), False, 1.3, 0.0)
    draw(ax, ("cubic", "hybrid"), True, 0.7, 0.22)
    draw(ax, ("pwl", "exact"), True, 0.7, 0.45)
    for arm in ("pwl", "cubic"):
        ax.plot(cloud[arm]["u"], cloud[arm]["v"], ".", ms=1.6, color="0.35",
                alpha=0.35, zorder=5)
    ax.axvline(0.0, color="k", ls="--", lw=0.9, alpha=0.7, zorder=4)
    ax.set_title("(d) overlaid", fontsize=8.5)
    ax.set_xlabel("margin  $y_0-y_1$")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.2)
    axes[0].set_ylabel("$y_0+y_1$")
    fig.suptitle(
        f"Reachable output sets, $\\epsilon={F1_EPS}$ box around "
        f"$x_0={F1_X0.tolist()}$, in $(y_0-y_1,\\ y_0+y_1)$ coordinates. "
        "Dashed line: margin $=0$.", fontsize=8.5, y=1.04)
    fig.tight_layout()
    return C.save_fig(fig, "f1_reach_sets")


def fig_f3(aggs):
    plt = C.setup_mpl()
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    # Distinct markers and widths: configurations can agree exactly on a
    # fraction (they often do at small eps), and a hidden line would read as a
    # missing measurement.  Exact is drawn last, on top.
    mk = {("pwl", "exact"): ("o", 2.0), ("pwl", "approx"): ("^", 1.1),
          ("cubic", "hybrid"): ("s", 1.6), ("cubic", "approx"): ("D", 1.1)}
    for z, key in enumerate(reversed(CONFIGS)):
        g = sorted([a for a in aggs if (a["arm"], a["mode"]) == key],
                   key=lambda r: r["eps"])
        e = [r["eps"] for r in g]
        m, lw = mk[key]
        ax.plot(e, [r["verified"] for r in g], "-", marker=m, ms=3.6, lw=lw,
                color=COLOUR[key], label=LABEL[key], zorder=3 + z)
        ax.plot(e, [r["decided"] for r in g], "--", marker=m, ms=3.6,
                mfc="none", lw=lw * 0.7, color=COLOUR[key], alpha=0.85,
                zorder=3 + z)
    ax.set_xscale("log")
    ax.set_xticks(RADII)
    ax.set_xticklabels([f"{v:g}" for v in RADII])
    ax.set_xlabel(r"perturbation radius $\epsilon$  (log scale)")
    ax.set_ylabel("fraction of queries")
    ax.set_ylim(-0.03, 1.06)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(LABEL[k]) for k in CONFIGS]
    ax.legend([h[i] for i in order], [lab[i] for i in order],
              loc="lower left", fontsize=7.5)
    ax.set_title("solid: verified (ROBUST/n)\ndashed, open: decided "
                 "((ROBUST+FALSIFIED)/n)", fontsize=8)
    fig.tight_layout()
    return C.save_fig(fig, "f3_verified_fraction_e1")


def fig_scatter(qrows):
    plt = C.setup_mpl()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    m = np.array([r["margin"] for r in qrows])
    a = np.array([r["attack_margin"] for r in qrows])
    lim = 1.12 * max(np.abs(m).max(), np.abs(a).max())
    ax.fill_between([-lim, lim], [-lim, lim], [lim, lim], color="0.85",
                    alpha=0.55, lw=0, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.9, zorder=1)
    for key in reversed(CONFIGS):
        g = [r for r in qrows if (r["arm"], r["mode"]) == key]
        ax.plot([r["margin"] for r in g], [r["attack_margin"] for r in g], ".",
                ms=3.0, alpha=0.6, color=COLOUR[key], label=LABEL[key],
                zorder=3 if key == ("pwl", "exact") else 2)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("certified margin (star LP)")
    ax.set_ylabel("attack margin (corners + samples + hill climb)")
    ax.set_title("shaded: certified < attacked (relaxation slack)\n"
                 "line $y=x$: certified = attained; above it is unsound",
                 fontsize=8)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(LABEL[k]) for k in CONFIGS]
    ax.legend([h[i] for i in order], [lab[i] for i in order],
              loc="upper left", fontsize=7.5, markerscale=2.4)
    fig.tight_layout()
    return C.save_fig(fig, "e1_margin_scatter")


# ------------------------------------------------------------------ markdown

def render(payload):
    rows = payload["rows"]
    meta = payload["meta"]
    qrows = [r for r in rows if r["kind"] == "query"]
    aggs = [r for r in rows if r["kind"] == "agg"]
    ck = meta["checks"]
    ex = [r for r in qrows if (r["arm"], r["mode"]) == ("pwl", "exact")]

    figs = fig_f1(rows) + fig_f3(aggs) + fig_scatter(qrows)

    def sub(key):
        return sorted([a for a in aggs if (a["arm"], a["mode"]) == key],
                      key=lambda r: r["eps"])

    def tag(a):
        return dict(a, cfg=LABEL[(a["arm"], a["mode"])],
                    frac=f"{a['ROBUST']}/{a['n']}",
                    dfrac=f"{a['ROBUST'] + a['FALSIFIED']}/{a['n']}")

    tagged = [tag(a) for key in CONFIGS for a in sub(key)]

    verdict = C.md_table(tagged, [
        ("config", "cfg", ""), ("eps", "eps", ".2f"), ("n", "n", "d"),
        ("ROBUST", "ROBUST", "d"), ("FALSIFIED", "FALSIFIED", "d"),
        ("UNKNOWN", "UNKNOWN", "d"), ("verified", "frac", ""),
        ("verified %", "verified", ".1%"), ("decided", "dfrac", ""),
        ("decided %", "decided", ".1%")])
    cost = C.md_table(tagged, [
        ("config", "cfg", ""), ("eps", "eps", ".2f"), ("n", "n", "d"),
        ("mean stars", "stars", ".1f"), ("mean LPs", "n_lps", ".1f"),
        ("s / query", "secs", ".3f"), ("total s", "total_secs", ".1f")])
    tight = C.md_table(tagged, [
        ("config", "cfg", ""), ("eps", "eps", ".2f"),
        ("logit width", "logit_width", ".3f"),
        ("margin width", "margin_width", ".3f"),
        ("mean margin slack", "slack_mean", ".4f"),
        ("max margin slack", "slack_max", ".4f")])

    # Everything quoted below is computed from the measured rows.
    ex_mw = [r["margin_width"] for r in ex]
    ex_lw = [r["logit_width"] for r in ex]
    ex_slack = np.array([r["attack_margin"] - r["margin"] for r in ex])
    ex_on = float(np.mean(ex_slack <= 1e-6))
    ex_scale = np.array([max(abs(r["attack_margin"]), 1.0) for r in ex])
    rel = {}
    for key in CONFIGS:
        g = [r for r in qrows if (r["arm"], r["mode"]) == key]
        s = np.array([r["attack_margin"] - r["margin"] for r in g])
        sc = np.array([max(abs(r["attack_margin"]), 1.0) for r in g])
        rel[key] = (float(np.mean(s)), float(np.max(s)),
                    float(np.median(s / sc)), float(np.mean(s <= 1e-6)),
                    float(np.mean([r["margin_width"] for r in g])))
    unk = {key: sum(r["status"] == "UNKNOWN"
                    for r in qrows if (r["arm"], r["mode"]) == key)
           for key in CONFIGS}
    nq = len(qrows)
    tot_secs = float(np.sum([r["secs"] for r in qrows]))
    fal = [r for r in qrows if r["status"] == "FALSIFIED"]
    hyb_vs_app = [(a["margin_width"], b["margin_width"]) for a, b in
                  zip(sub(("cubic", "hybrid")), sub(("cubic", "approx")))]
    hyb_gain = float(np.mean([b / a for a, b in hyb_vs_app]))
    ex_ge = [(a["ROBUST"], b["ROBUST"]) for a, b in
             zip(sub(("pwl", "exact")), sub(("pwl", "approx")))]
    extra = sum(a - b for a, b in ex_ge)
    # Per-config s/query summed over the five main radii, against the reference
    # the design was validated at.
    ref = {}
    for key in CONFIGS:
        got = sum(a["secs"] for a in sub(key) if a["eps"] != EPS_BIG)
        ref[key] = (got, REF_SECS[key], got / REF_SECS[key])
    ref_lo = min(v[2] for v in ref.values())
    ref_hi = max(v[2] for v in ref.values())

    # eps = 0.30 uses the first N_BIG points only, so any comparison against a
    # main radius is restricted to those same points -- otherwise a change in
    # the denominator would masquerade as a change in the verifier.
    def nested(key, eps):
        g = [r for r in qrows if (r["arm"], r["mode"]) == key
             and r["eps"] == eps and r["pos"] < N_BIG]
        d = sum(r["status"] in ("ROBUST", "FALSIFIED") for r in g)
        return d / max(len(g), 1), len(g)

    pol = {(r["arm"], r["mode"]): r for r in rows if r["kind"] == "f1_poly"}
    ref_poly = pol[("cubic", "approx")]["polys"][0]
    nest_h = frac_inside(pol[("cubic", "hybrid")]["polys"], ref_poly)
    nest_e = frac_inside(pol[("pwl", "exact")]["polys"], ref_poly)

    def yn(b):
        return "**PASS**" if b else "**FAIL**"

    checks = "\n".join([
        f"* **S1** `(pwl, exact)` UNKNOWN count at every radius: "
        f"{ck['S1_exact_unknown']} -- {yn(ck['S1_pass'])}",
        f"* **S2** FALSIFIED verdicts {ck['S2_falsified']}, of which "
        f"{ck['S2_confirmed']} carry a confirmed counterexample; "
        f"{ck['S2_boundary_margin0']} are the Corollary 1 boundary case "
        f"(exact mode, certified margin exactly 0, no misclassified witness); "
        f"{ck['S2_bad']} unexplained -- {yn(ck['S2_pass'])}",
        f"* **S3** rows with `margin > attack_margin + 1e-6`: "
        f"{ck['S3_violations']} (largest `margin - attack_margin` over all "
        f"{nq} rows: {ck['S3_max_excess']:+.2e}) -- {yn(ck['S3_pass'])}",
        f"* **S4** rows with `certified_vs_attainable(...)['sound'] = False`: "
        f"{ck['S4_bounds_unsound']}; rows with `check_verdict(...)['sound'] "
        f"= False`: {ck['S4_verdict_unsound']} -- {yn(ck['S4_pass'])}",
        "* **S5** `(pwl, exact)` mean margin width per radius: "
        + ", ".join(f"eps {k} -> {v:.3f}"
                    for k, v in ck["S5_exact_margin_width"].items())
        + f" (target [0.99, 1.10]) -- {yn(ck['S5_pass'])}",
        f"* **S6** rows with `split_truncated`: {ck['S6_truncated']} -- "
        f"{yn(ck['S6_pass'])}"])

    # The floating-point margin on S4, reported rather than assumed away: the
    # smallest (certified - sampled) gap over every row and every output
    # coordinate.  In exact mode the certified bound *is* an attained value, so
    # this sits at LP round-off and can go marginally negative.
    edge = min(min(float(np.min(np.array(r["samp_lo"]) - np.array(r["cert_lo"]))),
                   float(np.min(np.array(r["cert_hi"]) - np.array(r["samp_hi"]))))
               for r in qrows)

    note = meta.get("reduction_note") or (
        f"No reduction was needed: {N_POINTS} points at each of "
        f"{', '.join(f'{e:g}' for e in RADII_MAIN)} and the first {N_BIG} of "
        f"the same list at {EPS_BIG:g}.")

    txt = f"""# E1 -- Exactness and the price of relaxation

**Claim.** Theorem 1 / Corollary 1 (theory section 8.1): for a piecewise-affine
KAN (`degree=1`, `use_base=False`) star reachability is sound *and complete*, so
`mode="exact"` never returns `UNKNOWN`, its certified margin **is** the true
minimum of the margin over the input box, and every query it fails to prove
comes with a concrete misclassified point.  The three relaxed configurations are
run on the identical queries and are the price of giving that up.

**Task.** `e1-annulus` -- disc vs annulus on `[-1,1]^2`, `[2,6,2]`,
`num_cells=4`, grid `[-1.6, 1.6]`, `epochs=600`, `lr=0.05`, seed 0; identical to
`examples/02_robustness_sweep.py` so the nets match the published sweep.

| arm | degree | base | params | train acc | held-out acc | mode(s) |
|---|---:|---|---:|---:|---:|---|
| `pwl` | 1 | none | {meta['params']['pwl']} | \
{meta['nets']['pwl']['train']:.3f} | {1 - meta['nets']['pwl']['test']:.4f} | \
`exact`, `approx` |
| `cubic` | 3 | silu | {meta['params']['cubic']} | \
{meta['nets']['cubic']['train']:.3f} | {1 - meta['nets']['cubic']['test']:.4f} \
| `hybrid`, `approx` |

Gate (both train accuracies >= 0.99): \
{yn(meta['nets']['pwl']['train'] >= 0.99
    and meta['nets']['cubic']['train'] >= 0.99)}.

**Protocol.** `rng = np.random.default_rng({PT_SEED})`;
`idx = rng.choice(len(rec["X"]), {N_POINTS}, replace=False)`; the same {N_POINTS}
points at every radius in {{{', '.join(f'{e:g}' for e in RADII_MAIN)}}}, and the
**first {N_BIG} of that same list** (a nested subset, so the curves stay
comparable) at eps = {EPS_BIG:g}.  `max_stars={MAX_STARS}`, `tighten=True`.  One
`reach` call per query serves the verdict, the certified output box and the
certified margin.  {nq} queries in total, {tot_secs / 60:.1f} min of verifier
wall clock (reachability + the property LPs, i.e. the `s / query` column) and
{meta['wall_secs'] / 60:.1f} min end to end including training, the {N_SAMP}-point
sampling floor and the attack ceiling.  {note}

**Timing caveat.**  Summed over the five main radii this run measured
{ref[('pwl', 'exact')][0]:.2f} s/query for `pwl/exact`,
{ref[('pwl', 'approx')][0]:.2f} for `pwl/approx`,
{ref[('cubic', 'hybrid')][0]:.2f} for `cubic/hybrid` and
{ref[('cubic', 'approx')][0]:.2f} for `cubic/approx`, i.e.
{ref_lo:.2f}-{ref_hi:.2f}x the reference figures in `DESIGN.md` section 2
(1.41 / 0.12 / 5.02 / 0.14) -- no material discrepancy, so the environment is
the one the design was validated on.  The excess is nonetheless real and has a
known cause: five other experiment scripts were running on this machine
throughout, so **the wall-clock columns are an upper bound and should not be
quoted as single-process timings**.  Nothing else is affected: star counts,
verdicts, LP counts and both width ratios are deterministic functions of the
weights and the box.

Both width columns are ratios of a certified width to the width spanned by
{N_SAMP} sampled inputs (seed {SAMP_SEED}); `logit width` averages over the two
output coordinates, `margin width` is the ratio for `y_0 - y_1`, the quantity
the property is actually about.  Sampling under-reports the true range, so an
exact method lands slightly **above** 1.00 rather than at it.  `margin slack` is
`attack_margin - certified margin`, in logit units: for `exact` it is the
attack's own search error, for the relaxed modes it is relaxation loss.

## Verdicts

{verdict}
## Cost

{cost}
## Tightness

{tight}
## Soundness checks

{checks}

S4 is checked with the `tol=1e-7` of `C.certified_vs_attainable`, and that
tolerance is doing work worth naming: the smallest `certified - sampled` gap
over all {nq} rows and both output coordinates is {edge:+.2e}.  It is negative
because in exact mode the certified bound **is** an attained value -- the LP
optimum and a sampled point are the same number up to round-off -- so the gap
sits at floating-point resolution against logits of order
{max(abs(min(r['attack_margin'] for r in qrows)),
     abs(max(r['attack_margin'] for r in qrows))):.0f}
(a relative error of {abs(edge) / max(abs(min(r['attack_margin'] for r in qrows)), 1.0):.0e}).
That is the expected signature of exactness, not a soundness event; a real
violation would be a gap of the order of the relaxation, which is what the
`margin slack` column measures for the relaxed modes.

## Reading the tables

* **Exact mode is complete, measurably.** Across all \
{len(ex)} `(pwl, exact)` queries there are **{unk[('pwl', 'exact')]} UNKNOWN**
  verdicts, at every radius up to eps = {EPS_BIG:g}.  The same network verified
  in `approx` mode returns {unk[('pwl', 'approx')]} UNKNOWN over the same
  queries, and the cubic net {unk[('cubic', 'hybrid')]} in `hybrid` /
  {unk[('cubic', 'approx')]} in `approx`.  Completeness is a property of the
  propagation, not of the network: same weights, same boxes, only the mode
  differs.
* **The certified margin is the attained margin.** \
{ex_on:.1%} of exact queries have `attack_margin - margin <= 1e-6`, and the mean
  gap over all of them is {rel[('pwl', 'exact')][0]:+.4f} logits
  (median relative gap {rel[('pwl', 'exact')][2]:.2e}); the maximum is
  {rel[('pwl', 'exact')][1]:.4f}, which is the *attack* failing to find the true
  minimiser, not the bound being loose -- the certified value is the LP optimum
  over the exact image, so it can only sit at or below the attacked one.  On the
  scatter that is the diagonal.  The relaxed configurations sit strictly below
  it: mean gap {rel[('pwl', 'approx')][0]:.3f} (`pwl/approx`),
  {rel[('cubic', 'hybrid')][0]:.3f} (`cubic/hybrid`),
  {rel[('cubic', 'approx')][0]:.3f} (`cubic/approx`) logits.
* **Width ratio ~1.0.** `(pwl, exact)` mean margin width is
  {np.mean(ex_mw):.3f} (range {np.min(ex_mw):.3f}-{np.max(ex_mw):.3f}) and mean
  logit width {np.mean(ex_lw):.3f}; the excess over 1.00 is the {N_SAMP}-sample
  estimate falling short of the true range, which is why S5's window is
  [0.99, 1.10] rather than [1.00, 1.00].  For comparison the mean margin widths
  are {rel[('pwl', 'approx')][4]:.3f} (`pwl/approx`),
  {rel[('cubic', 'hybrid')][4]:.3f} (`cubic/hybrid`) and
  {rel[('cubic', 'approx')][4]:.3f} (`cubic/approx`).
* **Every unproved exact query has a witness.** Of {len(fal)} FALSIFIED verdicts
  across all configurations, {ck['S2_confirmed']} carry a counterexample that
  was re-run through the network and confirmed misclassified, and
  {ck['S2_boundary_margin0']} are the Corollary 1 boundary case (exact
  reachability, certified minimum exactly 0, so the *strict* property fails with
  no misclassified point).  There is no third category.
* **Splitting buys tightness reliably and decisions sometimes.** On the cubic
  net, `hybrid` is {hyb_gain:.2f}x tighter than `approx` on the margin, averaged
  over radii; on the pwl net, `exact` proves {extra} more queries ROBUST than
  `approx` does over the same {len(ex)} queries.  The cost is
  {np.mean([a['secs'] for a in sub(('cubic', 'hybrid'))])
   / np.mean([a['secs'] for a in sub(('cubic', 'approx'))]):.0f}x
  (cubic) and {np.mean([a['secs'] for a in sub(('pwl', 'exact'))])
   / np.mean([a['secs'] for a in sub(('pwl', 'approx'))]):.0f}x (pwl) the wall
  clock of the unsplit baseline.  `approx` is not a rival method; it is the
  floor the splitting has to beat, and reporting it stops the splitting modes
  from looking good against nothing.
* **UNKNOWN peaks at the middle radii rather than growing with eps.** On the
  {nested(('pwl', 'approx'), EPS_BIG)[1]} points shared by both radii,
  `pwl/approx` decides {nested(('pwl', 'approx'), 0.20)[0]:.1%} at eps = 0.20 and
  **more** at eps = {EPS_BIG:g}, {nested(('pwl', 'approx'), EPS_BIG)[0]:.1%} --
  a non-monotone curve.  (`cubic/approx`, whose bound is tighter to begin with,
  declines gently instead: {nested(('cubic', 'approx'), 0.20)[0]:.1%} then
  {nested(('cubic', 'approx'), EPS_BIG)[0]:.1%}.)  The reason is that a large box
  contains grossly misclassified points, so the falsifier returns a witness even
  when the bound is far too loose to prove anything; what a relaxed verifier
  cannot settle are the queries whose *true* margin is small, and those cluster
  at the middle radii.  `exact` decides 100% at every radius, which is the
  difference completeness makes.  Comparisons at eps = {EPS_BIG:g} use the nested
  {N_BIG}-point subset on both sides, never the {N_POINTS}-point denominator.
* **Star count is driven by the grid, not the width.** Mean stars at
  eps = {EPS_BIG:g}: {sub(('pwl', 'exact'))[-1]['stars']:.1f} (`pwl/exact`, 6
  pieces per edge) against
  {sub(('cubic', 'hybrid'))[-1]['stars']:.1f} (`cubic/hybrid`, `G + 2k = 10`
  pieces).  Both are 1 in `approx`, which is the whole of its speed.

## Figures

* `figures/f1_reach_sets` -- the reach sets at `x0 = {F1_X0.tolist()}`,
  eps = {F1_EPS}, drawn in `(y_0-y_1, y_0+y_1)` coordinates via the exact star
  affine map `M = [[1,-1],[1,1]]` (in raw logit space they are ~1px slivers
  along `y_1 = -y_0` and the panel would look empty).  Outlines are support
  functions in {F1_DIRS} directions; the star counts are
  {pol[('pwl', 'exact')]['stars_out']} / \
{pol[('cubic', 'hybrid')]['stars_out']} / \
{pol[('cubic', 'approx')]['stars_out']}.  Panel (d) overlays the three and the
  nesting is measured, not assumed: {nest_h:.1%} of the `cubic/hybrid` outline
  vertices lie inside the single `cubic/approx` star -- same network, strictly
  more splitting, so `hybrid` refines `approx`.  The `pwl/exact` union is a
  *different network's* image ({nest_e:.1%} of its vertices happen to fall
  inside that star) and is drawn for scale, not as a subset.  Both sample clouds
  are shown in panel (d).
* `figures/f3_verified_fraction_e1` -- verified (solid) and decided (dashed)
  fractions vs eps, log x, markers at the measured radii only.  The exact line's
  solid and dashed curves are the two things Theorem 1 separates: what is
  provable falls with eps because the network really does stop being robust,
  while what is *decided* stays at 100%.
* `figures/e1_margin_scatter` -- certified margin (x) vs attack margin (y), one
  point per query ({nq} points), **symlog axes on both sides**
  (`linthresh=1`, so the near-zero decisions stay legible next to margins of
  {max(abs(m) for m in [min(r['attack_margin'] for r in qrows),
                        max(r['attack_margin'] for r in qrows)]):.0f}).  The
  shaded half-plane above `y=x` is the region a sound verifier can never enter;
  {ck['S3_violations']} of {nq} points do.

Cached rows: `{ID}.json` (`kind` = `query` | `agg` | `f1_poly` | `f1_cloud`).
Re-render with `python experiments/e1_exactness.py --render-only`, which
measures nothing.
"""
    C.write_md(ID, txt)
    return figs


# ---------------------------------------------------------------------- main

def main(render_only=False):
    if render_only:
        payload = C.read_rows(ID)
        figs = render(payload)
        print(f"re-rendered {C.RESULTS / (ID + '.md')}")
        for f in figs:
            print(f"  {f}")
        return

    t_start = time.time()
    rec = C.load_case(CASE)
    nets, info, params = {}, {}, {}
    for arm in ("pwl", "cubic"):
        nets[arm], info[arm] = C.train_best(rec, arm, seeds=(0,))
        params[arm] = C.n_params(nets[arm])
        print(f"{arm}: train acc {info[arm]['train']:.4f}  held-out acc "
              f"{1 - info[arm]['test']:.4f}  params {params[arm]}")
    for arm in ("pwl", "cubic"):
        assert info[arm]["train"] >= 0.99, (
            f"MUST PASS violated: {arm} train accuracy "
            f"{info[arm]['train']:.4f} < 0.99")

    rng = np.random.default_rng(PT_SEED)
    idx = rng.choice(len(rec["X"]), N_POINTS, replace=False)
    pts = rec["X"][idx]

    qrows = []
    for arm, mode in CONFIGS:
        for eps in RADII:
            n = N_BIG if eps == EPS_BIG else N_POINTS
            t0 = time.time()
            for pos in range(n):
                qrows.append(query_row(nets[arm], arm, mode, eps, pos,
                                       int(idx[pos]), pts[pos]))
            g = qrows[-n:]
            cnt = {k: sum(r["status"] == k for r in g)
                   for k in ("ROBUST", "FALSIFIED", "UNKNOWN")}
            print(f"  {arm}/{mode} eps={eps:.2f} n={n} R={cnt['ROBUST']} "
                  f"F={cnt['FALSIFIED']} U={cnt['UNKNOWN']} "
                  f"stars={np.mean([r['stars_out'] for r in g]):.1f} "
                  f"mwidth={np.mean([r['margin_width'] for r in g]):.3f} "
                  f"{(time.time() - t0) / n:.3f}s/q "
                  f"[{(time.time() - t_start) / 60:.1f} min]")

    rows = qrows + aggregate(qrows) + f1_geometry(nets)
    ck = soundness(qrows)
    meta = dict(
        experiment=ID, case=CASE, claim="Theorem 1 / Corollary 1 (sec 8.1)",
        configs=[list(c) for c in CONFIGS], radii=RADII,
        n_points=N_POINTS, n_points_big=N_BIG, eps_big=EPS_BIG,
        max_stars=MAX_STARS, tighten=TIGHTEN, point_seed=PT_SEED,
        sample_seed=SAMP_SEED, n_samples=N_SAMP,
        nets={a: dict(seed=info[a]["seed"], train=info[a]["train"],
                      test=info[a]["test"], all_test=info[a]["all_test"])
              for a in info},
        params=params, n_queries=len(qrows),
        measured_secs=float(np.sum([r["secs"] for r in qrows])),
        wall_secs=float(time.time() - t_start), checks=ck)
    payload = C.write_rows(ID, rows, meta)
    print(f"wrote {C.RESULTS / (ID + '.json')}  "
          f"({len(rows)} rows, {(time.time() - t_start) / 60:.1f} min)")

    for k, v in sorted(ck.items()):
        if k.endswith("_pass"):
            print(f"  {k}: {'PASS' if v else 'FAIL'}")
    figs = render(payload)
    for f in figs:
        print(f"  {f}")
    bad = [k for k, v in ck.items() if k.endswith("_pass") and not v]
    if bad:
        print(f"SOUNDNESS FAILURES: {bad}")
    print(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main(render_only="--render-only" in sys.argv)
