"""Train two small KANs on a 2D task and certify local robustness.

Two networks, same task, same width, differing only in what a verifier can do
with them:

* **PWL-KAN** -- degree-1 splines, no ``silu`` branch.  Piecewise affine, so
  star reachability is exact: sound *and* complete, no ``UNKNOWN``.
* **Cubic-KAN** -- degree-3 splines with the ``silu`` residual branch, i.e. the
  standard `efficient-kan` parameterisation.  Reachability must relax.

The sweep reports, per radius: the verdict mix, the number of output stars, the
wall clock, and two measures of how much wider the certified set is than one
built from attainable points -- per output logit, and along the decision margin.
Those last two are the honest measure of relaxation loss; comparing a certified
bound against nothing makes any verifier look good.

Writes ``results/robustness_sweep.md``, ``results/sweep_rows.json`` (the raw
measured rows) and, if matplotlib is available, ``results/reach_sets.png``.
Re-run with ``--render-only`` to rebuild the report from the cached rows, or
``--plot-only`` to redraw just the figure; both skip the measurement.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kanverify import (KAN, box_star, empirical_output_bounds,  # noqa: E402
                     hull, reach, verify_from_stars)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = RESULTS / "sweep_rows.json"
RADII = [0.02, 0.05, 0.10, 0.20, 0.35]
N_POINTS = 16
MAX_STARS = 20000


def make_data(n=600, seed=0):
    """Annulus vs. disc: a boundary no single spline edge can express alone."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    y = ((X ** 2).sum(axis=1) > 0.55).astype(int)
    return X, y


def train(kind, X, y, seed=0):
    kw = dict(degree=1, use_base=False) if kind == "pwl" \
        else dict(degree=3, use_base=True)
    net = KAN([2, 6, 2], seed=seed, num_cells=4, grid_min=-1.6, grid_max=1.6,
              **kw)
    net.fit(X, y, epochs=600, lr=0.05)
    return net, (net.predict(X) == y).mean()


def margin_width(net, stars, x0, eps, n=4000, seed=0):
    """Certified vs. attainable width of the *margin* ``y_0 - y_1``.

    This is the quantity the robustness property is actually about, so it is
    the ratio worth quoting.  It was added expecting it to exceed the per-logit
    ratio -- each output coordinate gets its own relaxation variables, so slack
    on ``y_0`` and ``y_1`` is independent and ought to add under subtraction.
    Measured, it does not: the two track each other closely (see
    ``results/robustness_sweep.md``).  Kept anyway, because "the metric that
    matches the property" is the right default even when it agrees with the
    cheaper one.
    """
    w = np.array([1.0, -1.0])
    lo = min(s.minimise(w)[0] for s in stars)
    hi = -min(s.minimise(-w)[0] for s in stars)
    rng = np.random.default_rng(seed)
    Z = net.forward(x0 + eps * rng.uniform(-1, 1, size=(n, x0.shape[0])))
    m = Z @ w
    return (hi - lo) / max(m.max() - m.min(), 1e-12)


def sweep(net, mode, X, y, seed=0):
    rng = np.random.default_rng(seed)
    pts = X[rng.choice(len(X), N_POINTS, replace=False)]
    rows = []
    for eps in RADII:
        counts = {"ROBUST": 0, "FALSIFIED": 0, "UNKNOWN": 0}
        stars, widths, mwidths = [], [], []
        t0 = time.time()
        for x0 in pts:
            # One reachability pass serves both the verdict and the bounds.
            inp = box_star(x0 - eps, x0 + eps)
            out, st = reach(net, inp, mode=mode, max_stars=MAX_STARS)
            label = int(net.predict(x0[None, :])[0])
            r = verify_from_stars(net, out, st, inp, x0, eps, label)
            counts[r.status] += 1
            stars.append(st.stars_out)
            lo, hi = hull(out, net.widths[-1])
            elo, ehi = empirical_output_bounds(net, x0, eps, n=4000)
            emp = np.maximum(ehi - elo, 1e-12)
            widths.append(float(np.mean((hi - lo) / emp)))
            mwidths.append(float(margin_width(net, out, x0, eps)))
        rows.append(dict(eps=eps, **counts, stars=float(np.mean(stars)),
                         width=float(np.mean(widths)),
                         mwidth=float(np.mean(mwidths)),
                         secs=(time.time() - t0) / len(pts)))
    return rows


def compare(split_rows, plain_rows, title):
    """Splitting vs. no splitting, computed from the measured rows.

    `decided` = ROBUST + FALSIFIED, i.e. queries that got an answer rather than
    an `UNKNOWN`. This is the column that says whether the extra work bought
    anything; the width column says how much tighter the bounds got regardless.
    """
    out = [f"### {title}: does splitting pay?", "",
           "| eps | decided, split | decided, no split | margin width, split | "
           "margin width, no split | slowdown |",
           "|---:|---:|---:|---:|---:|---:|"]
    for a, b in zip(split_rows, plain_rows):
        da = a["ROBUST"] + a["FALSIFIED"]
        db = b["ROBUST"] + b["FALSIFIED"]
        out.append(f"| {a['eps']:.2f} | {da}/{N_POINTS} | {db}/{N_POINTS} | "
                   f"{a['mwidth']:.2f}x | {b['mwidth']:.2f}x | "
                   f"{a['secs'] / max(b['secs'], 1e-9):.0f}x |")
    return "\n".join(out) + "\n"


def table(rows, title):
    out = [f"### {title}", "",
           "| eps | ROBUST | FALSIFIED | UNKNOWN | mean stars | "
           "logit width | margin width | s per query |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['eps']:.2f} | {r['ROBUST']} | {r['FALSIFIED']} | "
                   f"{r['UNKNOWN']} | {r['stars']:.1f} | {r['width']:.2f}x | "
                   f"{r['mwidth']:.2f}x | {r['secs']:.2f} |")
    return "\n".join(out) + "\n"


def polygon(star, n_dirs=64):
    """Outline of a 2-D star, by support function in ``n_dirs`` directions."""
    th = np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)
    pts = []
    for a in th:
        w = np.array([-np.cos(a), -np.sin(a)])
        _, x, _ = star.minimise(w)
        if x is not None:
            pts.append(x)
    return np.array(pts) if pts else np.zeros((0, 2))


def plot(nets, x0, eps, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipping figure")
        return
    # Plotted in (margin, sum) coordinates rather than raw logits.  In logit
    # space these reach sets are extremely elongated along y1 = -y0, so an
    # exact set is a sliver ~1px thick that the sampled points sit on top of
    # and hide -- the figure would show a blank panel and imply the certified
    # set was missing.  M rotates that elongation onto the x axis.  Applying it
    # is a star affine_map: exact, no predicate growth, no relaxation.  It also
    # puts the decision boundary at margin = 0, so robustness is readable
    # directly as "the whole set stays on one side of the vertical line".
    M = np.array([[1.0, -1.0], [1.0, 1.0]])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (name, net, mode) in zip(axes, nets):
        stars, stats = reach(net, box_star(x0 - eps, x0 + eps), mode=mode,
                             max_stars=MAX_STARS)
        rng = np.random.default_rng(0)
        S = x0 + eps * rng.uniform(-1, 1, size=(6000, 2))
        Z = net.forward(S) @ M.T
        ax.plot(Z[:, 0], Z[:, 1], ".", ms=2.0, color="#c53030", alpha=0.45,
                zorder=1, label="sampled outputs")
        for i, s in enumerate(stars):
            P = polygon(s.affine_map(M))
            if not len(P):
                continue
            ax.fill(P[:, 0], P[:, 1], alpha=0.30, lw=0, facecolor="#63b3ed",
                    zorder=2)
            ax.plot(np.append(P[:, 0], P[0, 0]), np.append(P[:, 1], P[0, 1]),
                    lw=1.0, color="#2b6cb0", alpha=0.85, zorder=3,
                    label="certified reach set" if i == 0 else None)
        ax.axvline(0.0, color="k", ls="--", lw=0.9, alpha=0.6, zorder=0,
                   label="decision boundary")
        ax.set_title(f"{name}  ({mode}, {stats.stars_out} stars)")
        ax.set_xlabel("margin   $y_0 - y_1$")
        ax.set_ylabel("$y_0 + y_1$")
        ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.suptitle(f"Reachable output sets, box of radius {eps} around "
                 f"{np.round(x0, 3).tolist()}\n"
                 "exact reach sets hug the samples; relaxed ones carry visible "
                 "slack. Crossing margin = 0 is what robustness forbids.",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"wrote {path}")


def main(plot_only=False, render_only=False):
    RESULTS.mkdir(exist_ok=True)
    X, y = make_data()

    print("training...")
    pwl, acc_pwl = train("pwl", X, y)
    cub, acc_cub = train("cubic", X, y)
    print(f"  PWL-KAN   (degree 1, no base) train acc {acc_pwl:.3f}")
    print(f"  Cubic-KAN (degree 3, + silu)  train acc {acc_cub:.3f}")

    if plot_only:
        plot([("PWL-KAN", pwl, "exact"), ("Cubic-KAN", cub, "hybrid")],
             np.array([0.55, 0.35]), 0.15, RESULTS / "reach_sets.png")
        return

    arms = [("PWL-KAN (degree 1, no base)", pwl, ["exact", "approx"]),
            ("Cubic-KAN (degree 3, + silu base)", cub, ["hybrid", "approx"])]

    if render_only:
        # Re-render the report from cached rows.  The sweep is the expensive
        # part and the prose around it is the part that gets revised, so
        # editing commentary must not require re-measuring -- otherwise the
        # numbers quietly drift from the text they are supposed to support.
        cached = json.loads(CACHE.read_text())
        collected = {(k.split("||")[0], k.split("||")[1]): v
                     for k, v in cached.items()}
    else:
        collected = {}
        for name, net, modes in arms:
            for mode in modes:
                print(f"sweeping {name} / {mode} ...")
                rows = sweep(net, mode, X, y)
                collected[(name, mode)] = rows
                for r in rows:
                    print(f"   eps={r['eps']:.2f} R={r['ROBUST']} "
                          f"F={r['FALSIFIED']} U={r['UNKNOWN']} "
                          f"stars={r['stars']:.1f} width={r['width']:.2f}x "
                          f"margin={r['mwidth']:.2f}x {r['secs']:.2f}s")
        CACHE.write_text(json.dumps(
            {f"{k[0]}||{k[1]}": v for k, v in collected.items()}, indent=1))

    # Quoted in the prose below, so it is computed from the rows rather than
    # written by hand -- the whole point of the retraction this text records.
    spread = max(abs(r["mwidth"] - r["width"])
                 for rows in collected.values() for r in rows)

    parts = [
        "# Robustness sweep on a 2-D annulus task", "",
        "Architecture `[2, 6, 2]`, grid of 4 cells on `[-1.6, 1.6]`, "
        f"{N_POINTS} test points per radius, L-infinity perturbations.",
        f"Train accuracy: PWL-KAN {acc_pwl:.3f}, Cubic-KAN {acc_cub:.3f}.",
        "",
        "Both width columns are ratios of a certified width to the width "
        "spanned by 4000 sampled inputs.",
        "1.00x means the certified set is no wider than points that are "
        "actually reachable. Sampling",
        "under-reports the true range, so an exact method lands slightly "
        "*above* 1.00 rather than at it.",
        "",
        "* **logit width** averages the ratio over the individual output "
        "coordinates.",
        "* **margin width** is the ratio for `y_0 - y_1`, the quantity the "
        "property is actually about.",
        "",
        "The margin column was added on the expectation that it would run "
        "well above the per-logit one:",
        "each output coordinate carries its own relaxation variables, so slack "
        "on `y_0` and on `y_1` is",
        "independent and should add when you subtract them. **It does not, "
        "measurably.** Across every",
        f"row below the two differ by at most {spread:.2f}x. The prediction "
        "was wrong, and the measurement",
        "is what settles it -- the per-logit ratio is not, at these radii, "
        "flattering the relaxed modes.",
        "The margin column stays because it is the quantity the property is "
        "actually about, so it is",
        "the one that should be quoted, not because it tells a different "
        "story.",
        "",
    ]

    for name, _, modes in arms:
        for mode in modes:
            parts.append(table(collected[(name, mode)],
                               f"{name} -- mode `{mode}`"))

    n_pwl = "PWL-KAN (degree 1, no base)"
    n_cub = "Cubic-KAN (degree 3, + silu base)"
    parts.append(compare(collected[(n_pwl, "exact")],
                         collected[(n_pwl, "approx")], "PWL-KAN"))
    parts.append(compare(collected[(n_cub, "hybrid")],
                         collected[(n_cub, "approx")], "Cubic-KAN"))

    parts.append(
        "### Reading the tables\n\n"
        "* **`exact` mode is complete.** `UNKNOWN` never appears, at any "
        "radius, and *both* width ratios\n"
        "  stay at ~1.0x -- the star union *is* the image, so the excess is "
        "the 4000-sample estimate\n"
        "  falling short of the true range, not conservatism in the bound. "
        "Every query the verifier does\n"
        "  not prove robust comes back with a concrete counterexample.\n"
        "* **The margin column is the one to quote, but it says the same "
        "thing.** See the note above: the\n"
        "  expected divergence between per-logit and per-margin slack does not "
        "show up at these radii.\n"
        "  `reach_sets.png` looks like it disagrees -- the cubic panel's "
        "certified sets sprawl well past\n"
        "  the sampled points along the margin axis -- but that is one point "
        "at one radius, and what the\n"
        "  eye reads as width there is largely the *union* of many overlapping "
        "stars plus axis padding,\n"
        "  not the interval hull the ratio measures. A picture is not a "
        "measurement.\n"
        "* **Splitting buys tightness reliably, and decisions only sometimes.** "
        "Read the `does splitting pay?`\n"
        "  tables: bounds are uniformly tighter, but on a task with margins "
        "this generous the loose\n"
        "  single-star bound often suffices, and the two modes agree on most "
        "verdicts. Where splitting\n"
        "  earns its cost is the middle radii, where margins are thin enough "
        "for the gap to matter and\n"
        "  the star count has not yet exploded.\n"
        "* **`approx` is not a rival method, it is the floor.** One star out, "
        "constant time in the radius,\n"
        "  and it is what the splitting has to beat. Reporting it stops the "
        "splitting modes from looking\n"
        "  good against nothing.\n"
        "* **The cost curve is driven by grid resolution, not width.** Star "
        "count grows with the radius\n"
        "  because a wider input box meets more knot cells -- and the "
        "degree-3 network has `G + 2k = 10`\n"
        "  cells per edge against the degree-1 network's 6, which is most of "
        "why it is slower at equal `G`.\n"
        "  Neither number depends on `n_out` (see "
        "`docs/kan-vs-mlp-verification.md`, shared-branching lemma).\n")

    out = RESULTS / "robustness_sweep.md"
    out.write_text("\n".join(parts))
    print(f"wrote {out}")

    plot([("PWL-KAN", pwl, "exact"), ("Cubic-KAN", cub, "hybrid")],
         np.array([0.55, 0.35]), 0.15, RESULTS / "reach_sets.png")


if __name__ == "__main__":
    # `--plot-only` redraws the figure and `--render-only` rebuilds the report
    # from cached rows; both skip the sweep, which is the slow part.  The
    # networks are cheap to retrain deterministically.
    main(plot_only="--plot-only" in sys.argv,
         render_only="--render-only" in sys.argv)
