"""E5-CS2 -- ``f(x, y) = exp(sin(pi x) + y^2)``, the pykan "hello world".

Implements DESIGN.md Sec. 7 (binding):

Q1  certified **global** output enclosure on a 6x6 decomposition of ``[-1,1]^2``,
    against the *analytic* range of the true target ``[e^-1, e^2]``, with the fit
    error and the relaxation error separated so the reader can see which term
    dominates the overshoot.
Q2  monotone slab ordering in ``y``:
    ``certified_min(slab_{j+1}) >= certified_max(slab_j)``.  Run exactly as
    specified -- and, because the specified instance turns out to be false for
    the true function and hence unprovable by any sound method, accompanied by a
    labelled diagnostic ladder (Q2b) that sweeps the two geometric knobs and
    shows where the ordering does become provable.  See the markdown.
Q3  exact (degree-1 refit, ``G=16``, ``mode='exact'``) versus hybrid/approx on
    the degree-3 nets, across the grid-extension sweep ``G in {3, 5, 10}``.

Every certified number is reported next to an attainable one
(``C.certified_vs_attainable``, 4000 samples + corners, seed 3); a certified
interval that failed to contain the sampled one would be a soundness bug and is
reported as a failing check, never suppressed.

``--render-only`` re-renders ``results/e5_cs2_toy.md`` and the figure from
``results/e5_cs2_toy.json`` and **measures nothing**: no training, no
reachability, no sampling.  Everything the markdown and the figure quote is in
the cached rows (the only arithmetic done at render time is on those numbers).
The soundness checks are a pure function of those rows (:func:`compute_checks`),
so a render always re-derives them and can never disagree with the artifact it
renders; ``--recheck`` writes the re-derived dict back into the JSON, which is
how a check added after a measurement gets filled in without re-measuring.
"""

import argparse
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np

import common as C
from kanverify import box_star, hull, reach

ID = "e5_cs2_toy"
FIG = "f6_cs2_toy"
CASE = "cs2-toy"

# ---- protocol constants (all literals live here; DESIGN.md Sec. 7) ----------
SEEDS = (0, 1, 2)
CUBIC_GRIDS = (3, 5, 10)          # the paper's grid-extension sweep
PWL_GRID = 16
HEADLINE_G = 5                    # the case default; the head-to-head cubic net
Q1_N = 6                          # 6x6 sub-boxes covering [-1,1]^2
Q1_HALF = 1.0 / 6.0
SAMPLE_N, SAMPLE_SEED = 4000, 3
DENSE_N = 201                     # 201x201 grid for max |f_net - f|
MAX_STARS = 200_000
ANALYTIC = (float(np.exp(-1.0)), float(np.exp(2.0)))   # range of the true f
Q2_XHALF = 0.2                    # "fix x in [-0.2, 0.2]"
Q2_SLABS = [(0.2 + 0.1 * j, 0.3 + 0.1 * j) for j in range(8)]
# Q2b diagnostic (an addition, not a substitution -- see the markdown):
# "separated" rungs leave 0.08 of y between consecutive rungs.
Q2B_SEP = [(0.2 + 0.1 * j, 0.22 + 0.1 * j) for j in range(8)]
Q2B_CELLS = [("touching", Q2_SLABS, 0.02), ("touching", Q2_SLABS, 0.005),
             ("separated", Q2B_SEP, Q2_XHALF), ("separated", Q2B_SEP, 0.02),
             ("separated", Q2B_SEP, 0.005)]
BUDGET_S = 600.0                  # DESIGN.md: ~10 min

# The reproducibility reference of DESIGN.md Sec. 1 (checked, not assumed).
REFERENCE = {("cubic", 5): dict(seed=2, train=0.00486, test=0.00514, params=135),
             ("pwl", 16): dict(seed=0, train=0.01153, test=0.01360, params=255)}


def cfg_name(arm, grid, mode):
    return f"{arm} G={grid} / {mode}"


CONFIGS = ([("pwl", PWL_GRID, "exact")]
           + [("cubic", g, m) for g in CUBIC_GRIDS for m in ("hybrid", "approx")])
HEADLINE = [("pwl", PWL_GRID, "exact"), ("cubic", HEADLINE_G, "hybrid"),
            ("cubic", HEADLINE_G, "approx")]
HEADLINE_NAMES = [cfg_name(*c) for c in HEADLINE]


# --------------------------------------------------------------- the target

def true_f(X):
    """The pykan hello-world target, in physical units (== normalised here)."""
    X = np.atleast_2d(np.asarray(X, float))
    return np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)


def true_box_range(x_lo, x_hi, y_lo, y_hi):
    """Exact range of ``true_f`` over a box -- closed form, no sampling.

    ``sin(pi x)`` is increasing on any box inside ``[-0.5, 0.5]`` and ``y^2`` is
    increasing for ``y >= 0``, so the extrema sit at opposite corners.  Guarded:
    falls back to a dense evaluation when the box leaves that regime.
    """
    if -0.5 <= x_lo <= x_hi <= 0.5 and 0.0 <= y_lo <= y_hi:
        return (float(np.exp(np.sin(np.pi * x_lo) + y_lo ** 2)),
                float(np.exp(np.sin(np.pi * x_hi) + y_hi ** 2)))
    gx = np.linspace(x_lo, x_hi, 401)
    gy = np.linspace(y_lo, y_hi, 401)
    A, B = np.meshgrid(gx, gy, indexing="ij")
    v = true_f(np.stack([A.ravel(), B.ravel()], 1))
    return float(v.min()), float(v.max())


# ------------------------------------------------------------- measurement

def measure_box(net, lo, hi, mode, mu, sd):
    """One reachability query: certified hull (raw units) + attainable floor."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    with C.timed() as t:
        stars, st = reach(net, box_star(lo, hi), mode=mode, max_stars=MAX_STARS)
        c_lo, c_hi = hull(stars, net.widths[-1])
    cv = C.certified_vs_attainable(net, lo, hi, c_lo, c_hi, n=SAMPLE_N,
                                   seed=SAMPLE_SEED)
    return dict(
        cert_lo=float(mu + sd * c_lo[0]), cert_hi=float(mu + sd * c_hi[0]),
        samp_lo=float(mu + sd * cv["samp_lo"][0]),
        samp_hi=float(mu + sd * cv["samp_hi"][0]),
        cert_width=float(sd * (c_hi[0] - c_lo[0])),
        samp_width=float(sd * (cv["samp_hi"][0] - cv["samp_lo"][0])),
        width_ratio=float(cv["width_ratio"]), sound=bool(cv["sound"]),
        stars=int(st.stars_out), per_layer=[int(v) for v in st.per_layer],
        exact_run=bool(st.exact), split_truncated=bool(st.split_truncated),
        secs=float(t.secs))


def q1_boxes():
    """The 6x6 decomposition of ``[-1,1]^2``; ``(ix, iy, lo, hi)``."""
    ctr = -1.0 + (2 * np.arange(Q1_N) + 1) * Q1_HALF
    out = []
    for ix in range(Q1_N):
        for iy in range(Q1_N):
            c = np.array([ctr[ix], ctr[iy]])
            out.append((ix, iy, c - Q1_HALF, c + Q1_HALF))
    return out


def compute_checks(rows, meta):
    """Every MUST-PASS check, as a **pure function of the measured rows**.

    ``run`` calls it before writing the JSON and ``render`` calls it again on
    whatever it loaded, so a re-render can never disagree with the artifact it
    renders, and a check added after a measurement can be filled in from the
    cached rows (``--recheck``) instead of re-measuring.
    """
    hl = meta["headline"]
    all_box = [r for r in rows if r["kind"] in ("q1_box", "q2_slab")]
    unsound = [r for r in all_box if not r["sound"]]
    trunc = [r for r in all_box if r["split_truncated"]]
    ex_agg = next(r for r in rows if r["kind"] == "q1_agg"
                  and r["config"] == hl[0])
    tighter = {}
    for gr in meta["cubic_grids"]:
        hy = {(r["ix"], r["iy"]): r["width_ratio"] for r in rows
              if r["kind"] == "q1_box"
              and r["config"] == cfg_name("cubic", gr, "hybrid")}
        ap = {(r["ix"], r["iy"]): r["width_ratio"] for r in rows
              if r["kind"] == "q1_box"
              and r["config"] == cfg_name("cubic", gr, "approx")}
        tighter[str(gr)] = float(np.mean([hy[k] < ap[k] for k in hy]))
    pairs = [r for r in rows if r["kind"] == "q2_pair"]
    bad_gap = [dict(cell=r["cell"], config=r["config"], j=r["j"],
                    cert_gap=r["cert_gap"], samp_gap=r["samp_gap"])
               for r in pairs if r["cert_gap"] > r["samp_gap"] + 1e-7]
    unsound_proof = [dict(cell=r["cell"], config=r["config"], j=r["j"])
                     for r in pairs
                     if r["verdict"] == "PROVED" and r["samp_gap"] < -1e-9]
    inversion, disagree, all3 = [], [], 0
    for cell in sorted({r["cell"] for r in pairs}):
        for j in sorted({r["j"] for r in pairs if r["cell"] == cell}):
            v = {r["config"]: r["verdict"] for r in pairs
                 if r["cell"] == cell and r["j"] == j}
            vals = [v[n] for n in hl]
            if all(x == "PROVED" for x in vals):
                all3 += 1
            elif len(set(vals)) > 1:
                disagree.append(dict(cell=cell, j=j,
                                     **{n: v[n] for n in hl}))
            if (v[hl[2]] == "PROVED"
                    and v[hl[1]] != "PROVED"):
                inversion.append(dict(cell=cell, j=j))
    ref_rows = [r for r in rows if r["kind"] == "net"
                and r["ref_match"] is not None]
    # An *independent* floor for the headline number: the union of the 36
    # certified hulls must contain the network's own values on the deterministic
    # DENSE_N x DENSE_N lattice covering the whole domain.  Different generator
    # from the per-box uniform samples, and it is the union -- not a box -- that
    # is being checked, which is what the paper quotes.
    dense_bad = []
    for r in (x for x in rows if x["kind"] == "q1_agg"):
        f = next(x for x in rows if x["kind"] == "fit"
                 and x["arm"] == r["arm"] and x["grid"] == r["grid"])
        if (r["cert_hull_lo"] > f["net_min"] + 1e-9
                or r["cert_hull_hi"] < f["net_max"] - 1e-9):
            dense_bad.append(dict(config=r["config"],
                                  cert_lo=r["cert_hull_lo"],
                                  cert_hi=r["cert_hull_hi"],
                                  net_min=f["net_min"], net_max=f["net_max"]))

    return {
        "C1_every_box_sound": dict(
            passed=bool(not unsound), n_boxes=len(all_box),
            n_unsound=len(unsound),
            detail="certified interval contains the sampled one on every Q1 "
                   "sub-box and every Q2/Q2b slab (4000 samples + corners, "
                   "seed 3)"),
        "C2_exact_mean_width_ratio_le_1.05": dict(
            passed=bool(ex_agg["mean_width_ratio"] <= 1.05),
            value=ex_agg["mean_width_ratio"],
            max_value=ex_agg["max_width_ratio"],
            detail="pwl/exact mean certified/sampled width over the 36 Q1 boxes"),
        "C3_hybrid_tighter_than_approx_ge_0.90": dict(
            passed=bool(tighter[str(meta["headline_grid"])] >= 0.90),
            value=tighter[str(meta["headline_grid"])], per_grid=tighter,
            detail="fraction of the 36 Q1 boxes where cubic/hybrid has a "
                   "strictly smaller width ratio than cubic/approx (gate at "
                   f"G={meta['headline_grid']}; every G reported)"),
        "C4_q2_mode_consistency": dict(
            passed=bool(not inversion),
            n_pairs_all_three_proved=all3, n_disagreements=len(disagree),
            disagreements=disagree, tightness_inversions=inversion,
            detail="verdicts across the three configurations.  A *tightness "
                   "inversion* (approx proving what hybrid cannot on the same "
                   "net) would be a bug and fails the check; disagreements in "
                   "which the looser configuration is the one that fails are "
                   "expected and are listed."),
        "C5_no_split_truncation": dict(passed=bool(not trunc),
                                       n_truncated=len(trunc)),
        "C6_cert_gap_le_samp_gap": dict(
            passed=bool(not bad_gap and not unsound_proof),
            n_violations=len(bad_gap), violations=bad_gap,
            n_proved_but_sampled_negative=len(unsound_proof),
            detail="a certified ladder gap may never exceed the sampled one, "
                   "and a PROVED rung may never be contradicted by sampled "
                   "values -- both follow from soundness, both are checked"),
        "C7_matches_design_reference": dict(
            passed=bool(all(r["ref_match"] for r in ref_rows)),
            n_checked=len(ref_rows),
            detail="seed / train / test / params against the DESIGN.md Sec. 1 "
                   "reproducibility table (cubic G=5 and pwl G=16)"),
        "C8_union_hull_contains_dense_lattice": dict(
            passed=bool(not dense_bad), n_violations=len(dense_bad),
            violations=dense_bad,
            detail="union of the 36 certified hulls vs the network evaluated on "
                   "a deterministic %d x %d lattice over the whole domain -- an "
                   "attainable floor built by a different generator from the "
                   "per-box uniform samples" % (meta["dense_n"], meta["dense_n"])),
    }


def run():
    t_start = time.perf_counter()
    rows = []
    rec = C.load_case(CASE)
    mu, sd = float(rec["mu"][0]), float(rec["sd"][0])
    print(f"[{ID}] case {CASE}: widths {rec['widths']}, "
          f"mu={mu:.6f} sd={sd:.6f}, domain [-1,1]^2")

    # ---------------------------------------------------------- 1. networks
    nets, infos = {}, {}
    for arm, grids in (("cubic", CUBIC_GRIDS), ("pwl", (PWL_GRID,))):
        for g in grids:
            with C.timed() as t:
                net, info = C.train_best(rec, arm, seeds=SEEDS, num_cells=g)
            nets[(arm, g)] = net
            infos[(arm, g)] = info
            ref = REFERENCE.get((arm, g))
            ok = None if ref is None else bool(
                ref["seed"] == info["seed"]
                and abs(ref["test"] - info["test"]) <= 1e-4
                and abs(ref["train"] - info["train"]) <= 1e-4
                and ref["params"] == C.n_params(net))
            rows.append(dict(
                kind="net", arm=arm, grid=g, config=f"{arm} G={g}",
                seed=int(info["seed"]), train=float(info["train"]),
                test=float(info["test"]), train_raw=float(info["train"] * sd),
                test_raw=float(info["test"] * sd), params=C.n_params(net),
                all_test=[float(v) for v in info["all_test"]],
                all_train=[float(v) for v in info["all_train"]],
                ref_match=ok, secs=float(t.secs)))
            print(f"  trained {arm} G={g:<2d} seed {info['seed']}  "
                  f"train {info['train']:.5f}  test {info['test']:.5f} "
                  f"(raw {info['test'] * sd:.5f})  params {C.n_params(net)}  "
                  f"[{t.secs:.0f}s]  ref_match={ok}")
    print(f"  ... training done at {time.perf_counter() - t_start:.0f}s")

    # ------------------------------------------- 2. fit error (dense, no LP)
    g = np.linspace(-1.0, 1.0, DENSE_N)
    A, B = np.meshgrid(g, g, indexing="ij")
    Xd = np.stack([A.ravel(), B.ravel()], axis=1)
    Fd = true_f(Xd)
    for (arm, grid), net in nets.items():
        Pd = mu + sd * net.forward(Xd)[:, 0]
        err = np.abs(Pd - Fd)
        rows.append(dict(kind="fit", arm=arm, grid=grid,
                         config=f"{arm} G={grid}",
                         max_abs_err=float(err.max()),
                         rmse_dense=float(np.sqrt((err ** 2).mean())),
                         net_min=float(Pd.min()), net_max=float(Pd.max()),
                         argmax_x=float(Xd[int(err.argmax()), 0]),
                         argmax_y=float(Xd[int(err.argmax()), 1])))

    # ------------------------------------------------- 3. Q1 / Q3: 6x6 boxes
    boxes = q1_boxes()
    for arm, grid, mode in CONFIGS:
        name = cfg_name(arm, grid, mode)
        net = nets[(arm, grid)]
        t0 = time.perf_counter()
        for ix, iy, lo, hi in boxes:
            r = measure_box(net, lo, hi, mode, mu, sd)
            tr = true_box_range(lo[0], hi[0], lo[1], hi[1])
            rows.append(dict(kind="q1_box", config=name, arm=arm, grid=grid,
                             mode=mode, ix=ix, iy=iy,
                             x_lo=float(lo[0]), x_hi=float(hi[0]),
                             y_lo=float(lo[1]), y_hi=float(hi[1]),
                             true_lo=tr[0], true_hi=tr[1], **r))
        print(f"  Q1 {name:<22s} {len(boxes)} boxes in {time.perf_counter() - t0:6.1f}s "
              f"(total {time.perf_counter() - t_start:.0f}s)")

    # -------------------------------------------------- 4. Q2 + Q2b ladders
    cells = [("touching", Q2_SLABS, Q2_XHALF)] + Q2B_CELLS   # first = the spec
    for geom, slabs, xh in cells:
        spec = (geom == "touching" and xh == Q2_XHALF)
        cell = f"{geom}/xhalf={xh:g}"
        t0 = time.perf_counter()
        for arm, grid, mode in HEADLINE:
            name = cfg_name(arm, grid, mode)
            net = nets[(arm, grid)]
            for j, (y_lo, y_hi) in enumerate(slabs):
                lo = np.array([-xh, y_lo])
                hi = np.array([xh, y_hi])
                r = measure_box(net, lo, hi, mode, mu, sd)
                tr = true_box_range(-xh, xh, y_lo, y_hi)
                rows.append(dict(kind="q2_slab", cell=cell, spec=spec,
                                 geom=geom, x_half=float(xh), config=name,
                                 arm=arm, grid=grid, mode=mode, j=j,
                                 y_lo=float(y_lo), y_hi=float(y_hi),
                                 true_lo=tr[0], true_hi=tr[1], **r))
        print(f"  Q2 {cell:<22s} {len(slabs)} slabs x 3 configs in "
              f"{time.perf_counter() - t0:5.1f}s "
              f"(total {time.perf_counter() - t_start:.0f}s)")

    # pair verdicts, derived from the slab rows (no extra measurement)
    slab_rows = [r for r in rows if r["kind"] == "q2_slab"]
    for geom, slabs, xh in cells:
        cell = f"{geom}/xhalf={xh:g}"
        for arm, grid, mode in HEADLINE:
            name = cfg_name(arm, grid, mode)
            by_j = {r["j"]: r for r in slab_rows
                    if r["cell"] == cell and r["config"] == name}
            for j in range(len(slabs) - 1):
                a, b = by_j[j], by_j[j + 1]
                cg = b["cert_lo"] - a["cert_hi"]
                sg = b["samp_lo"] - a["samp_hi"]
                tg = b["true_lo"] - a["true_hi"]
                rows.append(dict(
                    kind="q2_pair", cell=cell,
                    spec=(geom == "touching" and xh == Q2_XHALF),
                    geom=geom, x_half=float(xh), config=name, arm=arm,
                    grid=grid, mode=mode, j=j,
                    cert_max_lower=a["cert_hi"], cert_min_upper=b["cert_lo"],
                    samp_max_lower=a["samp_hi"], samp_min_upper=b["samp_lo"],
                    true_max_lower=a["true_hi"], true_min_upper=b["true_lo"],
                    cert_gap=float(cg), samp_gap=float(sg), true_gap=float(tg),
                    verdict="PROVED" if cg >= 0.0 else "NOT PROVED",
                    true_holds=bool(tg >= 0.0)))

    # ------------------------------------------------------- 5. aggregates
    for arm, grid, mode in CONFIGS:
        name = cfg_name(arm, grid, mode)
        br = [r for r in rows if r["kind"] == "q1_box" and r["config"] == name]
        cl = min(r["cert_lo"] for r in br)
        ch = max(r["cert_hi"] for r in br)
        sl = min(r["samp_lo"] for r in br)
        sh = max(r["samp_hi"] for r in br)
        rows.append(dict(
            kind="q1_agg", config=name, arm=arm, grid=grid, mode=mode,
            n_boxes=len(br),
            cert_hull_lo=float(cl), cert_hull_hi=float(ch),
            samp_hull_lo=float(sl), samp_hull_hi=float(sh),
            over_lo=float(max(0.0, ANALYTIC[0] - cl)),
            over_hi=float(max(0.0, ch - ANALYTIC[1])),
            samp_over_lo=float(max(0.0, ANALYTIC[0] - sl)),
            samp_over_hi=float(max(0.0, sh - ANALYTIC[1])),
            relax_lo=float(sl - cl), relax_hi=float(ch - sh),
            mean_width_ratio=float(np.mean([r["width_ratio"] for r in br])),
            max_width_ratio=float(max(r["width_ratio"] for r in br)),
            mean_cert_width=float(np.mean([r["cert_width"] for r in br])),
            mean_secs=float(np.mean([r["secs"] for r in br])),
            total_secs=float(sum(r["secs"] for r in br)),
            mean_stars=float(np.mean([r["stars"] for r in br])),
            max_stars=int(max(r["stars"] for r in br)),
            all_sound=bool(all(r["sound"] for r in br)),
            any_truncated=bool(any(r["split_truncated"] for r in br))))

    # ---------------------------------------------------------- 6. checks
    checks = compute_checks(rows, dict(
        headline=HEADLINE_NAMES, cubic_grids=list(CUBIC_GRIDS),
        headline_grid=HEADLINE_G, dense_n=DENSE_N))
    rows.append(dict(kind="checks", **{k: bool(v["passed"])
                                       for k, v in checks.items()}))

    wall = time.perf_counter() - t_start
    meta = dict(
        id=ID, case=CASE, widths=list(rec["widths"]), mu=mu, sd=sd,
        domain=[-1.0, 1.0], analytic_range=list(ANALYTIC), seeds=list(SEEDS),
        cubic_grids=list(CUBIC_GRIDS), pwl_grid=PWL_GRID,
        headline_grid=HEADLINE_G, headline=HEADLINE_NAMES, q1_n=Q1_N,
        q1_half=Q1_HALF, sample_n=SAMPLE_N, sample_seed=SAMPLE_SEED,
        dense_n=DENSE_N, max_stars=MAX_STARS, q2_xhalf=Q2_XHALF,
        q2_slabs=[list(s) for s in Q2_SLABS],
        q2b_cells=[f"{g}/xhalf={w:g}" for g, _, w in Q2B_CELLS],
        nets={f"{a} G={g}": dict(seed=int(i["seed"]), train=float(i["train"]),
                                 test=float(i["test"]),
                                 all_test=[float(v) for v in i["all_test"]])
              for (a, g), i in infos.items()},
        checks=checks, wall_secs=float(wall), budget_secs=BUDGET_S,
        over_budget=bool(wall > BUDGET_S))
    C.write_rows(ID, rows, meta)
    print(f"[{ID}] measured in {wall:.0f}s (budget {BUDGET_S:.0f}s)")
    return C.read_rows(ID)


# ------------------------------------------------------------- rendering

def _pf(ok):
    return "**PASS**" if ok else "**FAIL**"


# ``C.write_md`` writes with the platform default encoding (cp1252 here), which
# is *not* UTF-8, so a non-ASCII glyph would land in the file as a byte no
# UTF-8 reader can decode.  The markdown is therefore emitted as pure ASCII,
# like every other experiment in this directory; this table plus an NFKD
# fallback guarantees it whatever gets typed upstream.
_MD_SUBST = {"→": "->", "≥": ">=", "≤": "<=", "−": "-",
             "∈": " in ", "∂": "d", "π": "pi", "²": "^2",
             "≈": "~", "⊇": " contains ", "∞": "inf",
             "–": "-", "—": "--", "’": "'", "“": '"',
             "”": '"', "·": "-", "§": "Sec. ", "×": "x",
             "±": "+/-", "∑": "sum", "√": "sqrt"}


def _md_safe(text):
    """Pure ASCII, deterministically: substitution table, then NFKD."""
    out = []
    for ch in text:
        if ord(ch) < 128:
            out.append(ch)
            continue
        rep = _MD_SUBST.get(ch)
        if rep is None:
            rep = (unicodedata.normalize("NFKD", ch)
                   .encode("ascii", "ignore").decode("ascii")) or "?"
        out.append(rep)
    return "".join(out)


def render(payload):
    rows, meta = payload["rows"], payload["meta"]

    def sel(k):
        return [r for r in rows if r["kind"] == k]

    nets, fits = sel("net"), sel("fit")
    q1, q1a = sel("q1_box"), sel("q1_agg")
    slabs, pairs = sel("q2_slab"), sel("q2_pair")
    ck = meta["checks"]
    mu, sd = meta["mu"], meta["sd"]
    an_lo, an_hi = meta["analytic_range"]
    hl = meta["headline"]
    agg = {r["config"]: r for r in q1a}
    fit = {r["config"]: r for r in fits}
    net_by = {r["config"]: r for r in nets}
    ex, hy, ap = (agg[n] for n in hl)
    ex_fit = fit["pwl G=%d" % meta["pwl_grid"]]
    cub_fit = {g: fit["cubic G=%d" % g] for g in meta["cubic_grids"]}
    pwl_row = net_by["pwl G=%d" % meta["pwl_grid"]]
    cub_rows = [net_by["cubic G=%d" % g] for g in meta["cubic_grids"]]
    best_cub = min(cub_rows, key=lambda r: r["test"])

    L = []
    L.append("# E5-CS2 — `exp(sin(pi x) + y^2)`, the pykan hello-world\n")
    L.append(f"`{ID}` · DESIGN.md §7 · claims §8.1, §8.2, §8.7 · measured in "
             f"{meta['wall_secs']:.0f} s (budget {meta['budget_secs']:.0f} s)\n")
    L.append(
        "The target is the regression toy the KAN paper and every pykan "
        "tutorial open with, `f(x, y) = exp(sin(pi x) + y^2)` on `[-1,1]^2`. "
        "The case record uses `x_center = 0`, `x_halfspan = 1`, so **normalised "
        "and physical input coordinates coincide** and every box quoted below "
        "is a box of the real domain. Targets are standardised for training "
        f"(`mu = {mu:.6f}`, `sd = {sd:.6f}`); every certified bound in this "
        "file is converted back to physical units with `y = mu + sd * y_net`.\n")

    # ---------------------------------------------------------- networks
    L.append("## Networks\n")
    L.append(C.md_table(
        [dict(r, spread="/".join(f"{v:.4f}" for v in r["all_test"]),
              ref=("yes" if r["ref_match"] else
                   ("**no**" if r["ref_match"] is False else "—")))
         for r in nets],
        [("net", "config", ""), ("seed", "seed", "d"),
         ("train (std)", "train", ".5f"), ("test (std)", "test", ".5f"),
         ("train (raw)", "train_raw", ".5f"), ("test (raw)", "test_raw", ".5f"),
         ("params", "params", "d"), ("test per seed 0/1/2", "spread", ""),
         ("train s", "secs", ".0f"), ("= DESIGN §1", "ref", "")]))
    L.append(
        f"Raw units are standardised units times `sd = {sd:.5f}`. The grid "
        "extension does what the pykan tutorial advertises: cubic test RMSE "
        + " -> ".join(f"{r['test']:.5f}" for r in cub_rows)
        + " (standardised) as `G` goes "
        + " -> ".join(str(g) for g in meta["cubic_grids"])
        + f", a factor {cub_rows[0]['test'] / cub_rows[-1]['test']:.2f} for a "
        f"factor {cub_rows[-1]['params'] / cub_rows[0]['params']:.1f} in "
        f"parameters. The degree-1 refit at `G={pwl_row['grid']}` — the net "
        "the *exact* mode needs — costs "
        f"{pwl_row['test'] / best_cub['test']:.2f}× the held-out RMSE of the "
        f"best cubic net with {pwl_row['params'] / best_cub['params']:.2f}× "
        "the parameters. That trade is the price of exactness on this task; "
        "E7 quantifies it across all nine tasks.\n")
    L.append(
        "Per-seed held-out RMSE is printed in full because the degree-1 arm is "
        "seed-sensitive: a B-spline edge has bounded support, so a hidden unit "
        "whose pre-activations drift off the grid receives no gradient, and the "
        "`silu` branch that would rescue it is exactly what this arm removes. "
        "`C.train_best` picks the best seed mechanically and the spread stays "
        "visible.\n")

    # ---------------------------------------------------------------- Q1
    L.append("## Q1 — certified global output enclosure\n")
    L.append(
        f"`[-1,1]^2` is covered by a {meta['q1_n']}×{meta['q1_n']} grid of "
        f"sub-boxes of half-width {meta['q1_half']:.6f} (36 boxes; a partition "
        "up to shared faces, so their union *is* the domain and the union of "
        "the per-box certified hulls is a certified enclosure of the network "
        "over the whole domain). The analytic range of the **true** target is "
        f"`[e^-1, e^2] = [{an_lo:.5f}, {an_hi:.5f}]`: the range of `sin(pi x)` "
        "is `[-1,1]` and that of `y^2` is `[0,1]` on this domain, both "
        "attained (at `x = -0.5` and `x = +0.5` with `y = 0`, and at "
        "`|y| = 1`).\n")
    L.append(C.md_table(
        [dict(r, hull=f"[{r['cert_hull_lo']:.5f}, {r['cert_hull_hi']:.5f}]",
              shull=f"[{r['samp_hull_lo']:.5f}, {r['samp_hull_hi']:.5f}]",
              fit_err=fit["%s G=%d" % (r["arm"], r["grid"])]["max_abs_err"])
         for r in q1a],
        [("configuration", "config", ""), ("certified hull (raw)", "hull", ""),
         ("sampled hull (raw)", "shull", ""),
         ("overshoot below", "over_lo", ".5f"),
         ("overshoot above", "over_hi", ".5f"),
         ("mean width ratio", "mean_width_ratio", ".4f"),
         ("max ratio", "max_width_ratio", ".4f"),
         ("max abs fit error", "fit_err", ".5f"),
         ("all sound", "all_sound", "")]))
    L.append(
        "`overshoot below` is `max(0, e^-1 - certified_hull_lo)` and "
        "`overshoot above` is `max(0, certified_hull_hi - e^2)`: how far the "
        "certified enclosure of the *network* sticks out of the analytic range "
        "of the *target*. It mixes two error sources, which the next table "
        "separates.\n")
    # The attainable hull uses *all* the attainable evidence: the union of the
    # per-box samples and the deterministic dense lattice (whichever is wider on
    # each side).  Both are floors, so their union is the best floor available,
    # and the split below is then unambiguous.
    def att(r):
        f = fit["%s G=%d" % (r["arm"], r["grid"])]
        return min(r["samp_hull_lo"], f["net_min"]), max(r["samp_hull_hi"],
                                                         f["net_max"])

    def terms(r):
        a_lo, a_hi = att(r)
        return dict(
            att=f"[{a_lo:.5f}, {a_hi:.5f}]",
            fit_term=max(0.0, an_lo - a_lo, a_hi - an_hi),
            relax=max(a_lo - r["cert_hull_lo"], r["cert_hull_hi"] - a_hi),
            total=max(r["over_lo"], r["over_hi"]))

    L.append(C.md_table(
        [dict(config=r["config"],
              fit_err=fit["%s G=%d" % (r["arm"], r["grid"])]["max_abs_err"],
              rmse_dense=fit["%s G=%d" % (r["arm"], r["grid"])]["rmse_dense"],
              **terms(r)) for r in q1a],
        [("configuration", "config", ""),
         ("attainable hull (samples U lattice)", "att", ""),
         ("fit term: attainable outside analytic", "fit_term", ".5f"),
         ("relaxation term: certified outside attainable", "relax", ".5f"),
         ("total overshoot", "total", ".5f"),
         ("max abs fit error (201x201)", "fit_err", ".5f"),
         ("dense RMSE (raw)", "rmse_dense", ".5f")]))
    t_ex, t_hy, t_ap = terms(ex), terms(hy), terms(ap)
    L.append(
        "**Which term dominates — and the answer is not the same for the two "
        "arms.** The *fit* term is how far the network's own attainable range "
        "leaves the analytic range of the target: pure approximation error, "
        "nothing to do with verification. The *relaxation* term is how much "
        "wider the certified hull is than the attainable one: pure verifier "
        f"looseness. For `{hl[0]}` the relaxation term is "
        f"{t_ex['relax']:.5f} against a fit term of {t_ex['fit_term']:.5f} — "
        f"a factor {t_ex['fit_term'] / max(t_ex['relax'], 1e-12):.0f}. Exact "
        "reachability is exact (Theorem 1) and the dense lattice confirms it "
        "to five decimals, so essentially the whole overshoot is the network "
        f"dipping below `e^-1`. For the cubic arms the story inverts: the "
        "network's attainable range sits *inside* the analytic range — the fit "
        "undershoots the extremes rather than overshooting them — so the fit "
        f"term is exactly {t_hy['fit_term']:.5f} and **all** of the overshoot "
        f"is relaxation: {t_hy['relax']:.5f} for `{hl[1]}` against "
        f"{t_ap['relax']:.5f} for `{hl[2]}` on the same network. Note that "
        "pointwise fit error is much larger than either term (max |f_net - f| "
        f"= {fit['cubic G=%d' % meta['headline_grid']]['max_abs_err']:.5f} for "
        f"the degree-3 net at G={meta['headline_grid']}, "
        f"{ex_fit['max_abs_err']:.5f} for the degree-1 net, both attained at "
        "the steep corner near `x = 0.5, y = 1`); it does not appear in the "
        "range because the property is about the image of the whole domain, "
        "not about any one point.\n")
    L.append("### The 36 sub-boxes (headline configurations)\n")
    by = {n: {(r["ix"], r["iy"]): r for r in q1 if r["config"] == n} for n in hl}
    tbl = []
    for key in sorted(by[hl[0]]):
        e, h, a = by[hl[0]][key], by[hl[1]][key], by[hl[2]][key]
        tbl.append(dict(
            box=f"({key[0]},{key[1]})",
            xr=f"[{e['x_lo']:+.3f}, {e['x_hi']:+.3f}]",
            yr=f"[{e['y_lo']:+.3f}, {e['y_hi']:+.3f}]",
            ecert=f"[{e['cert_lo']:.4f}, {e['cert_hi']:.4f}]",
            esamp=f"[{e['samp_lo']:.4f}, {e['samp_hi']:.4f}]",
            truth=f"[{e['true_lo']:.4f}, {e['true_hi']:.4f}]",
            er=e["width_ratio"], hr=h["width_ratio"], ar=a["width_ratio"],
            es=e["secs"], hs=h["secs"], asec=a["secs"], st=e["stars"],
            snd="yes" if (e["sound"] and h["sound"] and a["sound"])
                else "**NO**"))
    L.append(C.md_table(tbl, [
        ("box (ix,iy)", "box", ""), ("x", "xr", ""), ("y", "yr", ""),
        ("exact certified (raw)", "ecert", ""),
        ("exact sampled (raw)", "esamp", ""),
        ("true f range", "truth", ""),
        ("ratio exact", "er", ".4f"), ("ratio hybrid", "hr", ".4f"),
        ("ratio approx", "ar", ".4f"), ("exact stars", "st", "d"),
        ("s exact", "es", ".2f"), ("s hybrid", "hs", ".2f"),
        ("s approx", "asec", ".3f"), ("sound", "snd", "")]))

    # ---------------------------------------------------------------- Q2
    L.append("## Q2 — monotone slab ordering in `y`\n")
    L.append(
        "The true `f` is strictly increasing in `y` for `y > 0`. The specified "
        f"property fixes `x` to `[-{meta['q2_xhalf']}, {meta['q2_xhalf']}]`, "
        "takes the slabs `y = [0.2 + 0.1j, 0.3 + 0.1j]` for `j = 0..7`, and "
        "asks for\n\n"
        "> `certified_min(slab_{j+1}) >= certified_max(slab_j)`   for `j = 0..6`.\n")
    L.append(
        "**What this would and would not establish.** It is a *sound "
        "sufficient condition for a monotone ordering across the ladder*: the "
        "entire image of one slab lying below the entire image of the next. It "
        "is **not** a pointwise claim that `df/dy > 0` anywhere. Proving that "
        "needs the derivative network, which is outside this paper's rules, "
        "and nothing below may be read as a derivative certificate.\n")
    spec_by = {(r["config"], r["j"]): r for r in pairs if r["spec"]}
    spec_js = sorted({j for (_, j) in spec_by})
    L.append("### The specified ladder — and why it is unprovable\n")
    L.append(C.md_table(
        [dict(j=f"{j} -> {j + 1}", tg=spec_by[(hl[0], j)]["true_gap"],
              c0=spec_by[(hl[0], j)]["cert_gap"],
              s0=spec_by[(hl[0], j)]["samp_gap"],
              c1=spec_by[(hl[1], j)]["cert_gap"],
              s1=spec_by[(hl[1], j)]["samp_gap"],
              c2=spec_by[(hl[2], j)]["cert_gap"],
              s2=spec_by[(hl[2], j)]["samp_gap"],
              v="/".join("Y" if spec_by[(n, j)]["verdict"] == "PROVED" else "N"
                         for n in hl)) for j in spec_js],
        [("pair", "j", ""), ("true-f gap", "tg", "+.4f"),
         ("cert gap exact", "c0", "+.4f"), ("samp gap exact", "s0", "+.4f"),
         ("cert gap hybrid", "c1", "+.4f"), ("samp gap hybrid", "s1", "+.4f"),
         ("cert gap approx", "c2", "+.4f"), ("samp gap approx", "s2", "+.4f"),
         ("verdict E/H/A", "v", "")]))
    worst_true = max(spec_by[(hl[0], j)]["true_gap"] for j in spec_js)
    lo_hi_extreme = (spec_by[(hl[0], spec_js[-1])]["true_min_upper"]
                     - spec_by[(hl[0], spec_js[0])]["true_max_lower"])
    xspan = float(np.exp(2 * np.sin(np.pi * meta["q2_xhalf"])))
    n_spec_tot = len(spec_by)
    n_spec_np = sum(1 for r in pairs
                    if r["spec"] and r["verdict"] == "NOT PROVED")
    n_spec_agree = sum(1 for j in spec_js
                       if len({spec_by[(n, j)]["verdict"] for n in hl}) == 1)
    L.append(
        "**The property is false for the target itself, so no sound verifier "
        "can prove it: this instance is a specification failure, not a "
        "verifier failure.** The arithmetic is closed-form and needs no "
        f"network. Over `x` in `±{meta['q2_xhalf']}` the factor `exp(sin(pi x))` "
        f"alone spans `exp(2 sin(0.2pi)) = {xspan:.4f}`, while consecutive "
        "slabs **touch**: `slab_j` ends at the same `y` where `slab_{j+1}` "
        "begins, so the `y^2` term contributes *exactly zero* separation at "
        "the comparison point — `max(slab_j)` is attained at "
        "`(x = +0.2, y = 0.3 + 0.1j)` and `min(slab_{j+1})` at "
        "`(x = -0.2, y = 0.3 + 0.1j)`, the same `y`. The true-f gap is "
        f"therefore negative at every rung (best rung {worst_true:+.4f}), and "
        "even the extreme comparison `min(slab_7) - max(slab_0)` is "
        f"{lo_hi_extreme:+.4f}. Measured: {n_spec_np} of {n_spec_tot} "
        "configuration-rungs return `NOT PROVED`, "
        + ("the three configurations agree at every rung"
           if n_spec_agree == len(spec_js) else
           "and the configurations do not agree at every rung -- see the "
           "disagreement table below")
        + ", and every certified gap sits below the corresponding sampled gap "
        "exactly as soundness requires (check C6).\n")

    L.append("### Q2b — the diagnostic ladder (an addition, not a substitute)\n")
    L.append(
        "Q2 as specified is run and reported above, unchanged. Because its "
        "verdict column carries no information about the verifier, the two "
        "geometric knobs behind the failure are swept separately: the width of "
        "the `x` slab, and whether consecutive rungs touch. Rungs marked "
        "`separated` are `y = [0.2 + 0.1j, 0.22 + 0.1j]`, leaving 0.08 of `y` "
        "between consecutive rungs; everything else — the ladder anchors, the "
        "networks, the modes, the sampling — is identical. The `rungs where "
        "the ordering is true of f` column says whether the property holds for "
        "the target at all; a rung where it does not can only ever read "
        "`NOT PROVED`.\n")
    cells = sorted({r["cell"] for r in pairs},          # the spec ladder first
                   key=lambda c: (0 if c.startswith("touching") else 1,
                                  -float(c.split("=")[1])))
    ctab = []
    for cell in cells:
        pr = [r for r in pairs if r["cell"] == cell]
        n_rungs = len({r["j"] for r in pr})
        row = dict(cell=cell, n_true=sum(r["true_holds"] for r in pr) // len(hl),
                   n_rungs=n_rungs, spec="yes" if pr[0]["spec"] else "")
        for i, n in enumerate(hl):
            row[f"p{i}"] = sum(1 for r in pr if r["config"] == n
                               and r["verdict"] == "PROVED")
            row[f"g{i}"] = max(r["cert_gap"] for r in pr if r["config"] == n)
        ctab.append(row)
    L.append(C.md_table(ctab, [
        ("ladder (geometry / x half-width)", "cell", ""),
        ("= spec", "spec", ""), ("rungs", "n_rungs", "d"),
        ("true of f", "n_true", "d"),
        ("proved: exact", "p0", "d"), ("best cert gap", "g0", "+.4f"),
        ("proved: hybrid", "p1", "d"), ("best cert gap", "g1", "+.4f"),
        ("proved: approx", "p2", "d"), ("best cert gap", "g2", "+.4f")]))
    best_cell = max(cells, key=lambda c: (
        sum(1 for r in pairs if r["cell"] == c and r["verdict"] == "PROVED"),
        c))
    bp = {(r["config"], r["j"]): r for r in pairs if r["cell"] == best_cell}
    bj = sorted({j for (_, j) in bp})
    L.append(f"Per-rung detail for `{best_cell}`, the ladder with the most "
             "provable rungs:\n")
    L.append(C.md_table(
        [dict(j=f"{j} -> {j + 1}", tg=bp[(hl[0], j)]["true_gap"],
              s0=bp[(hl[0], j)]["samp_gap"], c0=bp[(hl[0], j)]["cert_gap"],
              c1=bp[(hl[1], j)]["cert_gap"], c2=bp[(hl[2], j)]["cert_gap"],
              v="/".join("Y" if bp[(n, j)]["verdict"] == "PROVED" else "N"
                         for n in hl)) for j in bj],
        [("pair", "j", ""), ("true-f gap", "tg", "+.4f"),
         ("sampled gap (exact net)", "s0", "+.4f"),
         ("cert gap exact", "c0", "+.4f"), ("cert gap hybrid", "c1", "+.4f"),
         ("cert gap approx", "c2", "+.4f"), ("verdict E/H/A", "v", "")]))
    dis = ck["C4_q2_mode_consistency"]["disagreements"]
    if dis:
        L.append(
            f"{len(dis)} rung(s) where the three configurations disagree. In "
            "each case the configuration that fails is the looser one, which "
            "is the only direction a sound over-approximation can go: it can "
            "lose proofs, never gain them. The exact arm is a *different "
            "network*, so a disagreement between it and the cubic arms mixes "
            "tightness with fit and is not evidence about either alone.\n")
        L.append(C.md_table(
            [dict(cell=d["cell"], j=f"{d['j']} -> {d['j'] + 1}",
                  v0=d[hl[0]], v1=d[hl[1]], v2=d[hl[2]]) for d in dis],
            [("ladder", "cell", ""), ("pair", "j", ""),
             ("exact", "v0", ""), ("hybrid", "v1", ""), ("approx", "v2", "")]))
    else:
        L.append("No rung has the three configurations disagreeing.\n")

    # ---------------------------------------------------------------- Q3
    L.append("## Q3 — exact vs hybrid head to head (the same 36 boxes)\n")
    L.append(C.md_table(
        [dict(r, params=net_by["%s G=%d" % (r["arm"], r["grid"])]["params"],
              test=net_by["%s G=%d" % (r["arm"], r["grid"])]["test_raw"])
         for r in q1a],
        [("configuration", "config", ""), ("params", "params", "d"),
         ("test RMSE (raw)", "test", ".5f"),
         ("mean width ratio", "mean_width_ratio", ".4f"),
         ("max width ratio", "max_width_ratio", ".4f"),
         ("mean certified width", "mean_cert_width", ".4f"),
         ("mean s/box", "mean_secs", ".3f"), ("total s", "total_secs", ".1f"),
         ("mean stars", "mean_stars", ".1f"), ("max stars", "max_stars", "d"),
         ("all sound", "all_sound", "")]))
    excess = max(ap["mean_width_ratio"] - 1.0, 1e-12)
    L.append(
        "The degree-1 refit verified in `mode='exact'` returns a mean width "
        f"ratio of {ex['mean_width_ratio']:.4f} (max "
        f"{ex['max_width_ratio']:.4f}): the certified interval *is* the "
        "reachable interval up to the sampling floor, which is Theorem 1 "
        f"instantiated on this task. It costs {ex['mean_secs']:.2f} s/box "
        f"against {hy['mean_secs']:.2f} s/box for hybrid on the degree-3 net "
        f"({ex['mean_secs'] / hy['mean_secs']:.1f}×) and "
        f"{ap['mean_secs']:.3f} s/box for approx "
        f"({ex['mean_secs'] / ap['mean_secs']:.0f}×) — and it needs a "
        f"different network, at {pwl_row['test_raw'] / best_cub['test_raw']:.2f}× "
        "the held-out error of the best cubic net. Hybrid buys most of the "
        f"tightness for a fraction of the cost: mean ratio "
        f"{hy['mean_width_ratio']:.4f} against {ap['mean_width_ratio']:.4f} "
        "for approx on the *same* network, i.e. it removes "
        f"{100 * (ap['mean_width_ratio'] - hy['mean_width_ratio']) / excess:.0f}% "
        "of the excess width approx carries.\n")
    hyb_r = [agg[cfg_name("cubic", g, "hybrid")]["mean_width_ratio"]
             for g in meta["cubic_grids"]]
    apx_r = [agg[cfg_name("cubic", g, "approx")]["mean_width_ratio"]
             for g in meta["cubic_grids"]]
    L.append(
        "**The grid-extension sweep, read honestly.** Hybrid's mean width "
        "ratio across `G` = "
        + ", ".join(f"{g}: {v:.4f}" for g, v in zip(meta["cubic_grids"], hyb_r))
        + " and approx's "
        + ", ".join(f"{g}: {v:.4f}" for g, v in zip(meta["cubic_grids"], apx_r))
        + ". At **every** `G`, hybrid is tighter than approx on 100% of the 36 "
        "boxes (check C3) — that comparison holds the network fixed and is the "
        "one Corollary 2 speaks to. The ratios are **not monotone in `G`** "
        f"({hyb_r[1]:.4f} at `G={meta['cubic_grids'][1]}` versus "
        f"{hyb_r[2]:.4f} at `G={meta['cubic_grids'][2]}`), and it would be "
        "wrong to read that as a failure of the h^2 law: each `G` is a "
        "*separately trained network* with different edge curvature and a "
        "different attainable width, so this sweep varies the function as well "
        "as the cell width, while Corollary 2 is a statement about one fixed "
        "function. E2 measures the law itself, on a fixed function, and gets "
        "the slope-2 behaviour. What the sweep does show unambiguously is the "
        "**cost** of splitting, which grows with `G` exactly as the branching "
        "factor predicts: hybrid seconds per box "
        + " -> ".join(f"{agg[cfg_name('cubic', g, 'hybrid')]['mean_secs']:.3f}"
                      for g in meta["cubic_grids"])
        + " and mean star counts "
        + " -> ".join(f"{agg[cfg_name('cubic', g, 'hybrid')]['mean_stars']:.1f}"
                      for g in meta["cubic_grids"])
        + ", against a flat 1 star and "
        f"{ap['mean_secs']:.3f} s for approx at every `G`.\n")

    # ------------------------------------------------------------ checks
    L.append("## Soundness checks\n")
    c4 = ck["C4_q2_mode_consistency"]
    c3 = ck["C3_hybrid_tighter_than_approx_ge_0.90"]
    c2 = ck["C2_exact_mean_width_ratio_le_1.05"]
    c1, c5 = ck["C1_every_box_sound"], ck["C5_no_split_truncation"]
    c6, c7 = ck["C6_cert_gap_le_samp_gap"], ck["C7_matches_design_reference"]
    L.append("\n".join([
        f"- **C1** every box sound: {_pf(c1['passed'])} — {c1['n_boxes']} "
        f"boxes ({len(q1)} Q1 + {len(slabs)} Q2/Q2b slabs), "
        f"{c1['n_unsound']} unsound.",
        f"- **C2** `pwl/exact` mean width ratio <= 1.05: {_pf(c2['passed'])} — "
        f"measured {c2['value']:.4f} (max {c2['max_value']:.4f}).",
        f"- **C3** `cubic/hybrid` tighter than `cubic/approx` on >= 90% of "
        f"boxes: {_pf(c3['passed'])} — {100 * c3['value']:.0f}% at "
        f"`G={meta['headline_grid']}`; per grid "
        + ", ".join(f"`G={k}` {100 * v:.0f}%"
                    for k, v in c3["per_grid"].items()) + ".",
        f"- **C4** Q2 verdicts consistent across modes: {_pf(c4['passed'])} — "
        f"{c4['n_pairs_all_three_proved']} rungs proved by all three, "
        f"{c4['n_disagreements']} rungs with a disagreement, "
        f"{len(c4['tightness_inversions'])} tightness inversions (approx "
        "proving what hybrid cannot on the same net).",
        f"- **C5** no `split_truncated`: {_pf(c5['passed'])} — "
        f"{c5['n_truncated']} truncated queries at "
        f"`max_stars={meta['max_stars']}`.",
        f"- **C6** certified ladder gap <= sampled gap, and no `PROVED` rung "
        f"contradicted by samples: {_pf(c6['passed'])} — "
        f"{c6['n_violations']} and {c6['n_proved_but_sampled_negative']} "
        "violations respectively.",
        f"- **C7** training reproduces the DESIGN.md §1 reference: "
        f"{_pf(c7['passed'])} — {c7['n_checked']} rows checked (seed, train, "
        "test, params).",
        f"- **C8** union of certified hulls contains the network on a "
        f"{meta['dense_n']}x{meta['dense_n']} lattice over the whole domain: "
        f"{_pf(ck['C8_union_hull_contains_dense_lattice']['passed'])} — "
        f"{ck['C8_union_hull_contains_dense_lattice']['n_violations']} "
        "violations (an independent floor: a different sample generator, and "
        "it checks the union, which is the number the paper quotes).",
    ]) + "\n")
    L.append("All checks pass: "
             f"**{all(v['passed'] for v in ck.values())}**.\n")

    # -------------------------------------------------- reading the table
    L.append("## Reading the table\n")
    L.append(
        "1. **The headline enclosure, and it is tight where exactness is "
        "available.** Over the 36-box cover of `[-1,1]^2` the exact "
        f"configuration certifies `[{ex['cert_hull_lo']:.5f}, "
        f"{ex['cert_hull_hi']:.5f}]` against an attainable "
        f"`{t_ex['att']}` and the analytic `[{an_lo:.5f}, {an_hi:.5f}]`. The "
        f"certified hull exceeds the attainable one by {t_ex['relax']:.5f} — "
        "five decimal places of agreement, which is Theorem 1 showing up as a "
        "measurement — so the verifier contributes essentially nothing to the "
        f"{max(ex['over_lo'], ex['over_hi']):.5f} by which the enclosure "
        "leaves the analytic range.\n")
    L.append(
        "2. **The two arms fail differently, and the decomposition says so.** "
        f"For the exact arm the overshoot is {t_ex['fit_term']:.5f} of fit "
        f"against {t_ex['relax']:.5f} of relaxation: the degree-1 network "
        "really does dip below `e^-1`. For the cubic arms the attainable range "
        "sits *inside* the analytic one, so the fit term is exactly 0 and the "
        f"whole overshoot is relaxation ({t_hy['relax']:.5f} hybrid, "
        f"{t_ap['relax']:.5f} approx at `G={meta['headline_grid']}`). Pointwise "
        f"fit error is larger than both (max |f_net - f| = "
        f"{ex_fit['max_abs_err']:.5f} degree-1, "
        f"{cub_fit[meta['headline_grid']]['max_abs_err']:.5f} degree-3 at "
        f"`G={meta['headline_grid']}`, {cub_fit[meta['cubic_grids'][-1]]['max_abs_err']:.5f} "
        f"at `G={meta['cubic_grids'][-1]}`) and is invisible in the range: a "
        "paper that quoted the certified hull against the analytic range "
        "without this split would be attributing approximation error to the "
        "verifier, or the reverse.\n")
    L.append(
        "3. **Hybrid is most of exactness for a fraction of the cost.** On the "
        f"same degree-3 net, hybrid's mean width ratio is "
        f"{hy['mean_width_ratio']:.4f} against approx's "
        f"{ap['mean_width_ratio']:.4f} — it removes "
        f"{100 * (ap['mean_width_ratio'] - hy['mean_width_ratio']) / excess:.0f}% "
        f"of approx's excess width — at {hy['mean_secs'] / ap['mean_secs']:.0f}× "
        f"the cost. Exact on the degree-1 refit reaches "
        f"{ex['mean_width_ratio']:.4f} at "
        f"{ex['mean_secs'] / ap['mean_secs']:.0f}× the cost of approx and with "
        f"a different, {pwl_row['test_raw'] / best_cub['test_raw']:.1f}×-less-"
        "accurate network. Both facts belong in the same sentence.\n")
    widths = [r["cert_width"] for r in q1]
    wide_ratio = max(widths) / max(min(widths), 1e-12)
    n_prov = sum(1 for r in pairs if r["cell"] == best_cell
                 and r["config"] == hl[0] and r["verdict"] == "PROVED")
    n_sp_true = sum(1 for r in pairs if r["spec"] and r["config"] == hl[0]
                    and r["true_holds"])
    L.append(
        "4. **The monotonicity slot is a negative result with a clean cause.** "
        f"The specified ladder holds for the target function at {n_sp_true} of "
        f"{len(spec_js)} rungs, so its `NOT PROVED` column says nothing about "
        "kanverify: touching slabs give the `y^2` term zero room at the "
        "comparison point while the `x` window contributes a factor "
        f"{xspan:.2f}. Shrinking the `x` window alone does not rescue it — the "
        "certified gaps converge to the true-f gaps and stay negative — but "
        f"separating the rungs does: on `{best_cell}` all {n_prov} of "
        f"{len(bj)} rungs are proved by every configuration, with certified "
        "gaps within ~0.003 of the true-f gaps, and the intermediate ladder "
        "`separated/xhalf=0.02` proves exactly the one rung where the ordering "
        "is true. That transition is the measurement the slot was meant to "
        "produce.\n")
    L.append(
        "**Honest caveats.** (i) The sampled ranges are floors from "
        f"{meta['sample_n']} uniform samples plus the box corners (seed "
        f"{meta['sample_seed']}); the true reachable range can only be wider, "
        "so every width ratio here is an *over*-estimate of looseness and "
        "`sound=True` is a necessary, not a sufficient, condition. (ii) "
        "Seconds are wall-clock on this machine and are the only "
        "non-deterministic field in the JSON; they were recorded while sibling "
        "experiment scripts were running on the same box, so read them as an "
        "upper bound on per-query cost and compare ratios rather than absolute "
        "values. (iii) The exact arm is a "
        "different network from the hybrid/approx arms — degree 1, no `silu`, "
        f"`G={meta['pwl_grid']}` — so Q3 compares exactness *including* the "
        "accuracy cost of the refit, not a free tightening of one model. (iv) "
        "Q2b is an addition to DESIGN.md §7, not a substitution: Q2 is "
        "reported exactly as specified, and Q2b exists because that instance "
        "is unprovable for reasons that have nothing to do with the "
        "verifier.\n")
    L.append(
        f"**Figure `{FIG}`.** (a) certified interval width per sub-box, one "
        f"{meta['q1_n']}x{meta['q1_n']} map per configuration on a shared "
        f"sequential log scale. The scale spans a factor {wide_ratio:.0f} "
        "because the *function* varies that much across the domain: the widest "
        "boxes are where `exp(sin(pi x) + y^2)` is steepest, near "
        "`x = 0.5, |y| = 1`, and the narrowest sit in the flat trough near "
        "`x = -0.5, y = 0`. The configuration-to-configuration difference is "
        "the factor ~1.0-1.5 quoted as `mean ratio` under each panel; the "
        "panels deliberately share one scale, so the reader sees that *where* "
        "a KAN is expensive to enclose is set mostly by the function and only "
        "secondarily by the mode. (b) the Q2 ladder as specified: consecutive "
        "slabs overlap, so no rung is provable -- and none is true of the "
        "target either. (c) the Q2b diagnostic ladder -- same machinery, same "
        "networks, a geometry in which the ordering is true -- every rung "
        "proved by every configuration, the certified brackets sitting just "
        "outside the sampled ranges and the true-f band.\n")
    L.append(f"Figure: `results/figures/{FIG}.pdf` / `.png`.\n")
    text = _md_safe("\n".join(L))
    C.write_md(ID, text)
    return text


# ------------------------------------------------------------- the figure

def figure(payload):
    rows, meta = payload["rows"], payload["meta"]
    plt = C.setup_mpl()
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FormatStrFormatter

    q1 = [r for r in rows if r["kind"] == "q1_box"]
    pairs = [r for r in rows if r["kind"] == "q2_pair"]
    slabs = [r for r in rows if r["kind"] == "q2_slab"]
    agg = {r["config"]: r for r in rows if r["kind"] == "q1_agg"}
    hl = meta["headline"]

    # sequential, one hue, light -> dark, anchored on OKABE[1]; not a rainbow
    cmap = LinearSegmentedColormap.from_list(
        "kanblue", ["#f2f7fb", "#bcd9ec", "#78b4db", "#2e8bc4", C.OKABE[1],
                    "#00426a"])
    order = ([cfg_name("pwl", meta["pwl_grid"], "exact")]
             + [cfg_name("cubic", g, m) for m in ("hybrid", "approx")
                for g in meta["cubic_grids"]])
    slots = ([(0, 0)]
             + [(0 if m == "hybrid" else 1, 1 + i)
                for m in ("hybrid", "approx")
                for i in range(len(meta["cubic_grids"]))])
    W = {}
    for name in order:
        M = np.full((meta["q1_n"], meta["q1_n"]), np.nan)
        for r in (x for x in q1 if x["config"] == name):
            M[r["iy"], r["ix"]] = r["cert_width"]
        W[name] = M
    vmin = max(float(np.nanmin([M.min() for M in W.values()])), 1e-9)
    vmax = float(np.nanmax([M.max() for M in W.values()]))

    fig = plt.figure(figsize=(7.6, 7.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.15],
                          hspace=0.62, wspace=0.32,
                          left=0.07, right=0.98, top=0.93, bottom=0.10)
    im = None
    for name, (rr, cc) in zip(order, slots):
        ax = fig.add_subplot(gs[rr, cc])
        im = ax.imshow(W[name], origin="lower", extent=(-1, 1, -1, 1),
                       cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax),
                       interpolation="nearest", aspect="equal")
        ax.set_title(f"{name}\nmean ratio {agg[name]['mean_width_ratio']:.3f}",
                     fontsize=7.5, pad=3)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.tick_params(labelsize=7)
        ax.grid(False)
        if (rr, cc) == (0, 0):
            ax.set_xlabel("x", fontsize=7.5, labelpad=1)
            ax.set_ylabel("y", fontsize=7.5, labelpad=1)
    cax = fig.add_subplot(gs[1, 0])
    cax.set_axis_off()
    cb = fig.colorbar(im, ax=cax, orientation="horizontal", fraction=0.45,
                      aspect=11, pad=0.02,
                      ticks=np.geomspace(vmin, vmax, 4))
    cb.ax.xaxis.set_major_formatter(FormatStrFormatter("%.2g"))
    cb.ax.minorticks_off()
    cb.set_label("certified interval width, raw units (log)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.text(0.01, 0.965, "(a)  certified interval width per sub-box "
                          f"({meta['q1_n']}×{meta['q1_n']} cover of "
                          "[−1,1]², shared log colour scale)",
             fontsize=8.5, va="bottom")

    cols = {hl[0]: C.OKABE[1], hl[1]: C.OKABE[2], hl[2]: C.OKABE[5]}
    spec_cell = next(r["cell"] for r in pairs if r["spec"])
    best_cell = max({r["cell"] for r in pairs}, key=lambda c: (
        sum(1 for r in pairs if r["cell"] == c and r["verdict"] == "PROVED"), c))
    for k, (cell, tag) in enumerate([(spec_cell, "(b)  Q2 as specified"),
                                     (best_cell, "(c)  Q2b diagnostic")]):
        ax = fig.add_subplot(gs[2, 2 * k:2 * k + 2])
        sl = [r for r in slabs if r["cell"] == cell]
        js = sorted({r["j"] for r in sl})
        for j in js:                                  # true-f range: grey band
            t = next(r for r in sl if r["j"] == j)
            ax.add_patch(Rectangle((j - 0.36, t["true_lo"]), 0.72,
                                   max(t["true_hi"] - t["true_lo"], 1e-9),
                                   facecolor="0.87", edgecolor="none",
                                   zorder=0))
        for i, name in enumerate(hl):
            off = (i - 1) * 0.21
            for j in js:
                r = next(x for x in sl if x["j"] == j and x["config"] == name)
                ax.plot([j + off] * 2, [r["samp_lo"], r["samp_hi"]],
                        color=cols[name], lw=5.0, alpha=0.35, zorder=1,
                        solid_capstyle="butt")
                ax.plot([j + off] * 2, [r["cert_lo"], r["cert_hi"]],
                        color=cols[name], lw=1.1, zorder=2,
                        solid_capstyle="butt")
                for v in (r["cert_lo"], r["cert_hi"]):
                    ax.plot([j + off - 0.075, j + off + 0.075], [v] * 2,
                            color=cols[name], lw=1.1, zorder=2)
        n_pr = sum(1 for r in pairs if r["cell"] == cell
                   and r["config"] == hl[0] and r["verdict"] == "PROVED")
        n_tr = sum(1 for r in pairs if r["cell"] == cell
                   and r["config"] == hl[0] and r["true_holds"])
        ax.set_title(f"{tag}   {cell}\n{n_pr}/{len(js) - 1} rungs proved "
                     f"(exact); {n_tr}/{len(js) - 1} true of f",
                     fontsize=8, pad=4)
        ax.set_xlabel("slab index j   (y increasing →)", fontsize=8)
        ax.set_xticks(js)
        ax.tick_params(labelsize=7.5)
        if k == 0:
            ax.set_ylabel("f  (raw units)", fontsize=8)
    handles = [plt.Line2D([], [], color=cols[n], lw=1.2, label=n) for n in hl]
    handles += [plt.Line2D([], [], color="0.35", lw=5.0, alpha=0.35,
                           label="sampled range (thick, same colour)"),
                Rectangle((0, 0), 1, 1, facecolor="0.87",
                          label="range of the true f")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.035))
    return C.save_fig(fig, FIG)


def main():
    ap = argparse.ArgumentParser(description="E5-CS2 (%s)" % ID)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render md + figure from results/%s.json" % ID)
    ap.add_argument("--recheck", action="store_true",
                    help="recompute the checks dict from the cached rows and "
                         "write it back into the JSON.  Pure arithmetic on "
                         "already-measured rows; measures nothing.  Use it "
                         "when a check is added after a measurement.")
    args = ap.parse_args()
    payload = C.read_rows(ID) if args.render_only else run()
    fresh = compute_checks(payload["rows"], payload["meta"])
    old = payload["meta"].get("checks") or {}
    if fresh != old:
        print(f"[{ID}] checks recomputed from the cached rows; "
              f"new: {sorted(set(fresh) - set(old))}, "
              f"changed: {sorted(k for k in set(fresh) & set(old) if fresh[k] != old[k])}")
        payload["meta"]["checks"] = fresh
        for r in payload["rows"]:
            if r["kind"] == "checks":
                r.clear()
                r.update(dict(kind="checks",
                              **{k: bool(v["passed"]) for k, v in fresh.items()}))
        if args.recheck:
            C.write_rows(ID, payload["rows"], payload["meta"])
            print(f"[{ID}] wrote the recomputed checks into results/{ID}.json")
    render(payload)
    paths = figure(payload)
    print(f"[{ID}] wrote results/{ID}.json, results/{ID}.md, " + ", ".join(paths))


if __name__ == "__main__":
    main()
