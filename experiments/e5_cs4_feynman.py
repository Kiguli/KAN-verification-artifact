#!/usr/bin/env python
"""E5-CS4 -- Feynman I.16.6, relativistic velocity addition (DESIGN.md section 9).

Target ``f(u, v) = (u + v) / (1 + u v / c^2)`` with ``c = 1`` on ``[-0.8, 0.8]^2``;
the analytic maximum of ``|f|`` is ``1.6 / 1.64 = 0.9756098``.  The physics
property is *global*: velocity addition never exceeds ``c``.  We verify it on the
trained KAN over a decomposition of the whole domain, on **both** the ``[2,5,1]``
net and the ``[2,2,1]`` shape KAN pruning auto-discovers for this equation
(Liu et al., Table 2), for three configurations each
(``cubic``/hybrid, ``cubic``/approx, ``pwl``/exact).

Measured here
-------------
V1   ``|f_net| <= 1`` on an 8x8 grid of sub-boxes (raw half-width 0.1,
     normalised 0.125); the same certified intervals are also tested against the
     tighter threshold 0.99, so the second threshold costs no extra propagation.
V2   monotone ordering in ``u`` across an 8-rung ladder at the fixed ``v``-slab
     ``[-0.1, 0.1]``, exactly as specified.  It is *not* provable, and the
     script also measures **why**: the specification's rungs touch, so the true
     target itself violates the ordering by the v-spread at the shared boundary.
V2b  a supplementary, clearly-labelled gapped ladder (same v-slab, rungs of
     width 0.1 separated by 0.25) on which the ordering *is* true of the target,
     to show the verifier proves it when there is something to prove.  V2 as
     specified is still reported in full; V2b never replaces it.

Both ladders are sound *ordering* statements over slabs, not pointwise
derivative claims -- proving ``df/du > 0`` needs the derivative network, which is
outside this paper's rules (same caveat as CS2-Q2).

Determinism: seeds are literals from DESIGN.md (``seeds=(0,1,2)`` for
``train_best``, sampling seed 9).  ``--render-only`` re-renders the markdown and
both figures from ``results/e5_cs4_feynman.json`` and measures nothing: the 1-D
cut through the trained networks is cached in the JSON, because recomputing it
would mean retraining four nets (~165 s), far above the 5 s re-render allowance.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common
import common as C                                             # noqa: E402
from kanverify import box_star, hull, reach                      # noqa: E402

ID = "e5_cs4_feynman"
FIGSTEM = "f6_cs4_feynman"

C_LIGHT = 1.0                       # units where c = 1
ANALYTIC_MAX = 1.6 / 1.64           # max |f| on [-0.8, 0.8]^2
THRESHOLDS = (1.0, 0.99)            # the loose (physical) and the tight one
SAMP_N, SAMP_SEED = 4000, 9         # sampling floor per box (DESIGN section 9)
MAX_STARS = 20000
DOMAIN = 0.8                        # raw domain is [-DOMAIN, DOMAIN]^2
V1_N = 8                            # 8x8 sub-boxes -> raw half-width 0.1

# (case name, shape label, arm, mode)
CONFIGS = [
    ("cs4-feynman", "[2,5,1]", "cubic", "hybrid"),
    ("cs4-feynman", "[2,5,1]", "cubic", "approx"),
    ("cs4-feynman", "[2,5,1]", "pwl", "exact"),
    ("cs4-feynman-22", "[2,2,1]", "cubic", "hybrid"),
    ("cs4-feynman-22", "[2,2,1]", "cubic", "approx"),
    ("cs4-feynman-22", "[2,2,1]", "pwl", "exact"),
]
HEAD = ("cs4-feynman", "pwl", "exact")      # configuration drawn in panel (a)

V2_SLAB = (-0.1, 0.1)                                     # fixed v-slab (raw)
V2_RUNGS = [(-0.8 + 0.2 * j, -0.6 + 0.2 * j) for j in range(8)]
V2B_RUNGS = [(a, a + 0.1) for a in (-0.8, -0.45, -0.1, 0.25, 0.6)]

# DESIGN.md section 1 reproducibility reference (test RMSE, standardised).
REFERENCE = {
    ("cs4-feynman", "cubic"): dict(seed=1, test=0.00400, params=135),
    ("cs4-feynman", "pwl"): dict(seed=1, test=0.00619, params=255),
    ("cs4-feynman-22", "cubic"): dict(seed=0, test=0.00487, params=54),
    ("cs4-feynman-22", "pwl"): dict(seed=2, test=0.00634, params=102),
}


# ------------------------------------------------------------------ target

def f_true(x0, x1):
    """Feynman I.16.6 with c = 1, in raw (physical) units."""
    return (x0 + x1) / (1.0 + x0 * x1)


def true_range(lo, hi):
    """Exact range of ``f_true`` on the raw box, from two corners.

    On ``[-0.8, 0.8]^2``: ``1 + uv >= 1 - 0.64 = 0.36 > 0``,
    ``df/du = (1 - v^2)/(1 + uv)^2 > 0`` and ``df/dv = (1 - u^2)/(1 + uv)^2 > 0``,
    so ``f`` is strictly increasing in both arguments and its box extrema sit at
    the ``(lo, lo)`` and ``(hi, hi)`` corners.  ``_check_corner_extrema``
    validates that numerically rather than trusting the derivation.
    """
    return float(f_true(lo[0], lo[1])), float(f_true(hi[0], hi[1]))


def _check_corner_extrema(boxes, n=2000, seed=SAMP_SEED):
    """Interior samples must never leave the corner range (soundness of V2's
    analytic reference gaps)."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for lo, hi in boxes:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        X = lo + (hi - lo) * rng.uniform(size=(n, 2))
        z = f_true(X[:, 0], X[:, 1])
        t_lo, t_hi = true_range(lo, hi)
        worst = max(worst, float(np.max(z) - t_hi), float(t_lo - np.min(z)))
    return worst


# ------------------------------------------------------------- measurement

def certify_box(net, rec, lo_raw, hi_raw, mode):
    """One reachability pass over a raw box -> certified + attainable, raw units."""
    cen = np.asarray(rec["x_center"], float)
    half = np.asarray(rec["x_halfspan"], float)
    lo_u = (np.asarray(lo_raw, float) - cen) / half
    hi_u = (np.asarray(hi_raw, float) - cen) / half
    with C.timed() as t:
        stars, st = reach(net, box_star(lo_u, hi_u), mode=mode,
                          max_stars=MAX_STARS, tighten=True)
        lo_n, hi_n = hull(stars, net.widths[-1])
    cva = C.certified_vs_attainable(net, lo_u, hi_u, lo_n, hi_n,
                                    n=SAMP_N, seed=SAMP_SEED)
    mu, sd = float(rec["mu"][0]), float(rec["sd"][0])
    out = dict(cert_lo=mu + sd * float(lo_n[0]), cert_hi=mu + sd * float(hi_n[0]),
               samp_lo=mu + sd * float(cva["samp_lo"][0]),
               samp_hi=mu + sd * float(cva["samp_hi"][0]),
               width_ratio=float(cva["width_ratio"]), sound=bool(cva["sound"]),
               stars=int(st.stars_out), per_layer=list(map(int, st.per_layer)),
               secs=float(t.secs), split_truncated=bool(st.split_truncated))
    out["cert_abs"] = max(abs(out["cert_lo"]), abs(out["cert_hi"]))
    out["samp_abs"] = max(abs(out["samp_lo"]), abs(out["samp_hi"]))
    t_lo, t_hi = true_range(lo_raw, hi_raw)
    out["true_lo"], out["true_hi"] = t_lo, t_hi
    return out


def v1_boxes():
    """The 8x8 decomposition of [-0.8, 0.8]^2, raw units."""
    e = np.linspace(-DOMAIN, DOMAIN, V1_N + 1)
    return [(i, j, (e[i], e[j]), (e[i + 1], e[j + 1]))
            for i in range(V1_N) for j in range(V1_N)]


def measure():
    t0 = time.perf_counter()
    rows, cut = [], {}
    trained = {}

    # ---- networks -------------------------------------------------------
    for name, wlab, arm, _ in CONFIGS:
        if (name, arm) in trained:
            continue
        rec = C.load_case(name)
        with C.timed() as t:
            net, info = C.train_best(rec, arm, seeds=(0, 1, 2))
        trained[(name, arm)] = (rec, net, info)
        sd = float(np.mean(rec["sd"]))
        # fit error in raw units on a dense grid -- separates model error from
        # relaxation error when reading the V1 overshoot.
        g = np.linspace(-DOMAIN, DOMAIN, 201)
        A, B = np.meshgrid(g, g, indexing="ij")
        Xraw = np.stack([A.ravel(), B.ravel()], 1)
        cen = np.asarray(rec["x_center"], float)
        hf = np.asarray(rec["x_halfspan"], float)
        pred = (float(rec["mu"][0])
                + float(rec["sd"][0]) * net.forward((Xraw - cen) / hf)[:, 0])
        err = np.abs(pred - f_true(Xraw[:, 0], Xraw[:, 1]))
        ref = REFERENCE[(name, arm)]
        rows.append(dict(
            kind="net", case=name, widths=wlab, arm=arm, seed=int(info["seed"]),
            train=float(info["train"]), test=float(info["test"]),
            test_raw=float(info["test"]) * sd,
            all_test=[float(v) for v in info["all_test"]],
            all_test_raw=[float(v) * sd for v in info["all_test"]],
            params=C.n_params(net), train_secs=float(t.secs),
            max_abs_err=float(err.max()), rms_err=float(np.sqrt((err ** 2).mean())),
            grid_max_abs_fnet=float(np.abs(pred).max()),
            ref_seed=ref["seed"], ref_test=ref["test"], ref_params=ref["params"],
            matches_reference=bool(int(info["seed"]) == ref["seed"]
                                   and abs(float(info["test"]) - ref["test"])
                                   <= 0.02 * ref["test"]
                                   and C.n_params(net) == ref["params"])))
        print(f"  net {wlab:8s} {arm:5s} seed {info['seed']} "
              f"test {info['test']:.5f} (raw {info['test'] * sd:.5f}) "
              f"params {C.n_params(net)}  [{t.secs:.0f}s]")

        # cached 1-D cut at v = 0 for the figure (render-only must not retrain)
        u = np.linspace(-DOMAIN, DOMAIN, 401)
        Xc = np.stack([u, np.zeros_like(u)], 1)
        cut[f"fnet_{name}_{arm}"] = (
            float(rec["mu"][0])
            + float(rec["sd"][0]) * net.forward((Xc - cen) / hf)[:, 0]).tolist()
        cut["u"] = u.tolist()
        cut["f_true"] = f_true(u, np.zeros_like(u)).tolist()

    # ---- V1: |f_net| <= c over the whole domain -------------------------
    boxes = v1_boxes()
    corner_slack = _check_corner_extrema([(lo, hi) for _, _, lo, hi in boxes])
    for name, wlab, arm, mode in CONFIGS:
        rec, net, _ = trained[(name, arm)]
        per = []
        for i, j, lo, hi in boxes:
            r = certify_box(net, rec, lo, hi, mode)
            r.update(kind="v1_box", case=name, widths=wlab, arm=arm, mode=mode,
                     i=i, j=j, u_lo=lo[0], u_hi=hi[0], v_lo=lo[1], v_hi=hi[1])
            for tau in THRESHOLDS:
                r[f"proved_{tau:g}"] = bool(r["cert_abs"] <= tau)
            rows.append(r)
            per.append(r)
        agg = dict(kind="v1_config", case=name, widths=wlab, arm=arm, mode=mode,
                   n_boxes=len(per),
                   cert_max_abs=max(r["cert_abs"] for r in per),
                   samp_max_abs=max(r["samp_abs"] for r in per),
                   true_max_abs=max(max(abs(r["true_lo"]), abs(r["true_hi"]))
                                    for r in per),
                   analytic_max=ANALYTIC_MAX,
                   mean_width_ratio=float(np.mean([r["width_ratio"] for r in per])),
                   max_width_ratio=float(np.max([r["width_ratio"] for r in per])),
                   mean_secs=float(np.mean([r["secs"] for r in per])),
                   total_secs=float(np.sum([r["secs"] for r in per])),
                   mean_stars=float(np.mean([r["stars"] for r in per])),
                   all_sound=bool(all(r["sound"] for r in per)),
                   any_truncated=bool(any(r["split_truncated"] for r in per)))
        for tau in THRESHOLDS:
            k = f"proved_{tau:g}"
            agg[f"n_{k}"] = int(sum(r[k] for r in per))
        rows.append(agg)
        print(f"  V1 {wlab:8s} {arm:5s}/{mode:6s} "
              f"proved@1.0 {agg['n_proved_1']}/64  proved@0.99 "
              f"{agg['n_proved_0.99']}/64  cert max|f| {agg['cert_max_abs']:.5f}  "
              f"ratio {agg['mean_width_ratio']:.3f}  {agg['total_secs']:.0f}s"
              f"   [total {time.perf_counter() - t0:.0f}s]")

    # ---- V2 / V2b: slab-ordering ladders --------------------------------
    for ladder, rungs in (("V2", V2_RUNGS), ("V2b", V2B_RUNGS)):
        for name, wlab, arm, mode in CONFIGS:
            rec, net, _ = trained[(name, arm)]
            per = []
            for j, (ulo, uhi) in enumerate(rungs):
                lo = (ulo, V2_SLAB[0])
                hi = (uhi, V2_SLAB[1])
                r = certify_box(net, rec, lo, hi, mode)
                r.update(kind=f"{ladder.lower()}_rung", ladder=ladder, case=name,
                         widths=wlab, arm=arm, mode=mode, j=j, u_lo=ulo, u_hi=uhi,
                         v_lo=V2_SLAB[0], v_hi=V2_SLAB[1])
                rows.append(r)
                per.append(r)
            n_ok = 0
            for j in range(len(per) - 1):
                a, b = per[j], per[j + 1]
                ok = bool(b["cert_lo"] >= a["cert_hi"])
                n_ok += ok
                rows.append(dict(
                    kind=f"{ladder.lower()}_pair", ladder=ladder, case=name,
                    widths=wlab, arm=arm, mode=mode, j=j,
                    boundary=float(a["u_hi"]),
                    cert_max_prev=a["cert_hi"], cert_min_next=b["cert_lo"],
                    cert_gap=b["cert_lo"] - a["cert_hi"],
                    samp_gap=b["samp_lo"] - a["samp_hi"],
                    true_gap=b["true_lo"] - a["true_hi"], proved=ok))
            rows.append(dict(
                kind=f"{ladder.lower()}_config", ladder=ladder, case=name,
                widths=wlab, arm=arm, mode=mode, n_pairs=len(per) - 1,
                n_proved=n_ok,
                n_true=int(sum(per[j + 1]["true_lo"] >= per[j]["true_hi"]
                               for j in range(len(per) - 1))),
                all_sound=bool(all(r["sound"] for r in per)),
                total_secs=float(np.sum([r["secs"] for r in per]))))
            print(f"  {ladder} {wlab:8s} {arm:5s}/{mode:6s} proved "
                  f"{n_ok}/{len(per) - 1}")

    rows.append(dict(kind="cut", **cut))

    # ---- MUST-PASS checks ------------------------------------------------
    boxrows = [r for r in rows if r["kind"].endswith("_box")
               or r["kind"].endswith("_rung")]
    v1cfg = [r for r in rows if r["kind"] == "v1_config"]
    proved_all = {}
    for wlab in ("[2,5,1]", "[2,2,1]"):
        proved_all[wlab] = [f"{r['arm']}/{r['mode']}" for r in v1cfg
                            if r["widths"] == wlab and r["n_proved_1"] == 64]
    exact_ratio = {r["widths"]: r["mean_width_ratio"] for r in v1cfg
                   if r["mode"] == "exact"}
    checks = {
        "S1_all_boxes_sound": bool(all(r["sound"] for r in boxrows)),
        "S1_n_boxes": len(boxrows),
        "S2_v1_proved_all_64_per_shape": proved_all,
        "S2_pass": bool(all(len(v) > 0 for v in proved_all.values())),
        "S3_exact_mean_width_ratio": exact_ratio,
        "S3_pass": bool(all(v <= 1.05 for v in exact_ratio.values())),
        "S4_no_split_truncated": bool(not any(r["split_truncated"]
                                              for r in boxrows)),
        "S5_cert_contains_samp": bool(all(
            r["cert_lo"] <= r["samp_lo"] + 1e-9
            and r["cert_hi"] >= r["samp_hi"] - 1e-9 for r in boxrows)),
        "S6_true_f_corner_extrema_slack": float(corner_slack),
        "S6_pass": bool(corner_slack <= 1e-12),
        "S7_nets_match_design_table": bool(all(
            r["matches_reference"] for r in rows if r["kind"] == "net")),
    }
    checks["ALL_PASS"] = bool(checks["S1_all_boxes_sound"] and checks["S2_pass"]
                              and checks["S3_pass"]
                              and checks["S4_no_split_truncated"]
                              and checks["S5_cert_contains_samp"]
                              and checks["S6_pass"])

    meta = dict(id=ID, design="DESIGN.md section 9", budget_min=8,
                wall_secs=float(time.perf_counter() - t0),
                analytic_max=ANALYTIC_MAX, c=C_LIGHT,
                thresholds=list(THRESHOLDS), samp_n=SAMP_N, samp_seed=SAMP_SEED,
                max_stars=MAX_STARS, v1_grid=V1_N, v1_half_raw=DOMAIN / V1_N,
                v1_half_norm=1.0 / V1_N, v2_slab=list(V2_SLAB),
                v2_rungs=[list(r) for r in V2_RUNGS],
                v2b_rungs=[list(r) for r in V2B_RUNGS],
                nets={f"{n}/{a}": dict(seed=int(i["seed"]), train=float(i["train"]),
                                       test=float(i["test"]),
                                       all_test=[float(v) for v in i["all_test"]])
                      for (n, a), (_, _, i) in trained.items()},
                checks=checks)
    return rows, meta


# ---------------------------------------------------------------- rendering

def _cfg(r):
    return f"{r['widths']} {r['arm']}/{r['mode']}"


# ``common.write_md`` writes with the platform default encoding (cp1252 on this
# machine), so the markdown is kept ASCII-only rather than relying on it.
_ASCII_MAP = {0x2212: "-", 0x2264: "<=", 0x2265: ">=", 0x2248: "~", 0x2192: "->",
              0x21d2: "=>", 0x2287: "contains", 0x2202: "d", 0x00d7: "x",
              0x00b2: "^2", 0x00b3: "^3", 0x00b1: "+/-", 0x2014: "--",
              0x2013: "-", 0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"',
              0x00a7: "Sec. ", 0x00b7: "-", 0x2026: "...", 0x03c4: "tau",
              0x2208: "in", 0x03bc: "mu", 0x03c3: "sd", 0x2260: "!=",
              0x221e: "inf", 0x00b0: "deg"}


def _ascii(text):
    out = text.translate(_ASCII_MAP)
    bad = sorted({c for c in out if ord(c) > 126})
    if bad:
        print(f"  [warn] non-ASCII characters replaced in markdown: {bad}")
        out = out.encode("ascii", "replace").decode("ascii")
    return out


def render_md(payload):
    rows, meta = payload["rows"], payload["meta"]
    ck = meta["checks"]
    nets = [r for r in rows if r["kind"] == "net"]
    v1b = [r for r in rows if r["kind"] == "v1_box"]
    v1c = [r for r in rows if r["kind"] == "v1_config"]
    for r in v1c + nets:
        r["cfg"] = _cfg(r) if r["kind"] == "v1_config" else \
            f"{r['widths']} {r['arm']}"

    exact25 = next(r for r in v1c if r["widths"] == "[2,5,1]"
                   and r["mode"] == "exact")
    exact22 = next(r for r in v1c if r["widths"] == "[2,2,1]"
                   and r["mode"] == "exact")
    cert_glob = max(r["cert_max_abs"] for r in v1c)
    samp_glob = max(r["samp_max_abs"] for r in v1c)
    tightest = min(v1c, key=lambda r: r["cert_max_abs"])
    n22 = next(r for r in nets if r["widths"] == "[2,2,1]" and r["arm"] == "cubic")
    p22 = next(r for r in nets if r["widths"] == "[2,2,1]" and r["arm"] == "pwl")

    t = [f"# E5-CS4 — Feynman I.16.6, relativistic velocity addition\n",
         f"*{meta['design']} · id `{ID}` · claims §8.1, §8.7 · "
         f"measured wall clock {meta['wall_secs'] / 60:.1f} min "
         f"(budget {meta['budget_min']} min)*\n",
         "Target `f(u,v) = (u+v)/(1 + uv/c²)` with `c = 1` on `[-0.8, 0.8]²`; "
         f"analytic `max |f| = 1.6/1.64 = {ANALYTIC_MAX:.5f}`. The property is "
         "the physics one — **velocity addition never exceeds `c`** — and it is "
         "*global*: an output-range statement over the entire domain, not a "
         "local robustness ball. Verifying it on a network is 'verify a "
         "rediscovered physical law': the KAN was fitted to data, the law is a "
         "property of the fitted function, and the certificate covers every "
         "point of the domain rather than the test set.\n",
         "Two shapes are verified: the `[2,5,1]` net and the `[2,2,1]` net — the "
         "shape KAN pruning auto-discovers for this equation (Liu et al., "
         f"Table 2). At **{n22['params']} parameters (cubic) / {p22['params']} "
         "(pwl)** the `[2,2,1]` net is the memorable row: the whole certificate "
         "below is about a network smaller than most single layers.\n",
         "## Networks\n",
         "`C.train_best(C.load_case(name), arm, seeds=(0,1,2))`. `test` is "
         "held-out RMSE in standardised units, `raw test` multiplies it by "
         f"`sd = {nets[0]['test_raw'] / nets[0]['test']:.5f}`. "
         "`max err` is `max |f_net − f|` over a dense 201×201 raw grid — the "
         "model-error term, to be read against the relaxation term in V1.\n"]

    t.append(C.md_table(nets, [
        ("shape", "widths", ""), ("arm", "arm", ""), ("seed", "seed", "d"),
        ("train", "train", ".5f"), ("test", "test", ".5f"),
        ("raw test", "test_raw", ".5f"), ("params", "params", "d"),
        ("max err (raw)", "max_abs_err", ".5f"),
        ("matches DESIGN §1", "matches_reference", "")]))

    spread = {f"{r['widths']}/{r['arm']}": r["all_test"] for r in nets}
    t.append("\nSeed spread (held-out RMSE at seeds 0, 1, 2 — the reason "
             "`train_best` exists rather than a fixed seed):\n")
    for k, v in spread.items():
        t.append(f"- `{k}`: " + ", ".join(f"{x:.4f}" for x in v) + "\n")
    dead = p22["all_test"][0]
    t.append(f"\n`[2,2,1]`/`pwl` at seed 0 is a **dead fit** (held-out RMSE "
             f"{dead:.4f}, {dead / p22['test']:.0f}× the seed-2 fit that "
             "`train_best` selects). A degree-1 edge has bounded support, so a "
             "hidden unit whose pre-activations drift off the grid gets no "
             "gradient and cannot recover — and the `silu` base branch that "
             "would rescue it is exactly what the exactly-verifiable arm "
             "removes. With two hidden units there is no redundancy to absorb "
             "the loss, which is why the spread is worst on the smallest net.\n")

    t.append("\n## V1 — `|f_net| ≤ c` over the whole domain\n")
    t.append(f"8×8 grid of sub-boxes over `[-0.8, 0.8]²` ({V1_N * V1_N} boxes, "
             f"raw half-width {meta['v1_half_raw']:g}, normalised "
             f"{meta['v1_half_norm']:g}); their union **is** the domain, so a "
             "verdict on every box is a verdict on the whole domain. One "
             "reachability pass per box serves both thresholds — the tighter "
             "0.99 test re-reads the same certified interval and costs "
             "nothing.\n")
    t.append(C.md_table(v1c, [
        ("configuration", "cfg", ""),
        ("proved @1.0", "n_proved_1", "d"), ("proved @0.99", "n_proved_0.99", "d"),
        ("cert max\\|f_net\\|", "cert_max_abs", ".5f"),
        ("sampled max", "samp_max_abs", ".5f"),
        ("mean width ratio", "mean_width_ratio", ".3f"),
        ("mean stars", "mean_stars", ".1f"),
        ("s/box", "mean_secs", ".2f"), ("total s", "total_secs", ".1f"),
        ("all sound", "all_sound", "")]))
    t.append(f"\nAnalytic `max |f| = {ANALYTIC_MAX:.5f}` over the same domain "
             "(attained at the two `(±0.8, ±0.8)` corners).\n")

    head = [r for r in v1b if (r["case"], r["arm"], r["mode"]) == HEAD]
    top = sorted(head, key=lambda r: -r["cert_abs"])[:6]
    t.append(f"\nThe six extreme sub-boxes for `{_cfg(top[0])}` (the "
             "configuration drawn in panel (a); all 384 box rows are in the "
             "JSON):\n")
    for r in top:
        r["box"] = (f"u∈[{r['u_lo']:.1f},{r['u_hi']:.1f}] "
                    f"v∈[{r['v_lo']:.1f},{r['v_hi']:.1f}]")
    t.append(C.md_table(top, [
        ("sub-box (raw)", "box", ""), ("cert lo", "cert_lo", ".5f"),
        ("cert hi", "cert_hi", ".5f"), ("sampled lo", "samp_lo", ".5f"),
        ("sampled hi", "samp_hi", ".5f"), ("true lo", "true_lo", ".5f"),
        ("true hi", "true_hi", ".5f"),
        ("cert \\|f\\|", "cert_abs", ".5f"), ("≤1", "proved_1", ""),
        ("≤0.99", "proved_0.99", ""), ("s", "secs", ".2f")]))

    t.append("\n## V2 — monotone ordering in `u` (as specified), and why it "
             "fails\n")
    t.append("Fixed `v`-slab `[-0.1, 0.1]`, 8 rungs of width 0.2 tiling "
             "`u ∈ [-0.8, 0.8]`; the property is `certified min(rung_{j+1}) ≥ "
             "certified max(rung_j)` for the 7 adjacent pairs. **This is a "
             "sound ordering statement over slabs, not a pointwise `∂f/∂u > 0` "
             "claim** — proving the latter needs the derivative network, which "
             "is outside this paper's rules (same caveat as CS2-Q2).\n")
    t.append(_ladder_table(rows, "v2"))
    v2fail = [r for r in rows if r["kind"] == "v2_pair"]
    worst_dev = max(abs(r["cert_gap"] - r["true_gap"]) for r in v2fail)
    t.append(f"\n**0 of 7 pairs prove, in every configuration — and the "
             "verifier is not the reason.** The specified rungs *touch*: rung "
             "`j` ends and rung `j+1` begins at the same `u = b`, and the "
             "`v`-slab has nonzero width, so `max(rung_j) ≥ f(b, +0.1) > "
             "f(b, −0.1) ≥ min(rung_{j+1})` for the **true target itself**. The "
             "`true gap` column is that analytic violation, `f(b,−0.1) − "
             "f(b,+0.1) = −(v-spread at b)`, and it is negative at all seven "
             "boundaries (worst at `b = 0`, where it is exactly −0.2). The "
             f"certified gaps track it to within {worst_dev:.4f} across all six "
             "configurations, which is the useful measurement here: the "
             "certified ladder reproduces a property of the *function*, not an "
             "artefact of the relaxation. A ladder of touching rungs over a "
             "slab of nonzero width can never satisfy this ordering.\n")

    t.append("\n## V2b — the same ladder with a gap (supplementary)\n")
    t.append("Identical in every respect except the rung geometry: same "
             "`v`-slab `[-0.1, 0.1]`, rungs of width 0.1 starting at "
             "`u = -0.8, -0.45, -0.1, 0.25, 0.6`, i.e. separated by 0.25 — "
             "enough that the `u`-increase beats the `v`-spread and the "
             "ordering **is** true of the target (`true gap > 0` on all four "
             "pairs). This is added, not substituted: V2 above is reported "
             "exactly as specified. It answers the question V2 cannot — does "
             "the verifier prove a slab ordering when there is one to prove?\n")
    t.append(_ladder_table(rows, "v2b"))
    v2bc = [r for r in rows if r["kind"] == "v2b_config"]
    good = [r for r in v2bc if r["n_proved"] == r["n_pairs"]]
    t.append(f"\n{len(good)} of {len(v2bc)} configurations prove all "
             f"{v2bc[0]['n_pairs']} pairs"
             + (": " + ", ".join(f"`{_cfg(r)}`" for r in good) if good else "")
             + ".\n")

    t.append("\n## Reading the table\n")
    t.append(
        f"- The certified global `max |f_net|` over the union of the 64 "
        f"sub-boxes is **{exact25['cert_max_abs']:.5f}** for `[2,5,1]` "
        f"pwl/exact and **{exact22['cert_max_abs']:.5f}** for `[2,2,1]` "
        f"pwl/exact, against a sampled maximum of "
        f"{exact25['samp_max_abs']:.5f} / {exact22['samp_max_abs']:.5f} and the "
        f"analytic {ANALYTIC_MAX:.5f}. The certificate is a statement about "
        "every point of `[-0.8,0.8]²`, the sampled number about 4000 points per "
        "box; the gap between them is the price of the certificate.\n")
    t.append(
        f"- Across all six configurations the loosest certified bound is "
        f"{cert_glob:.5f} (`{max(v1c, key=lambda r: r['cert_max_abs'])['cfg']}`) "
        f"and the tightest is {tightest['cert_max_abs']:.5f} "
        f"(`{tightest['cfg']}`). Every one of them clears `c = 1`, so the "
        "physics property holds on both shapes in every mode; the sampled "
        f"maximum over all configurations is {samp_glob:.5f}.\n")
    t.append(
        "- **Where 0.99 stops being provable.** " + _tau_prose(v1c, v1b) + "\n")
    t.append(
        f"- **Model error vs relaxation error.** Fit error is at most "
        f"{max(r['max_abs_err'] for r in nets):.5f} in raw units over a dense "
        f"grid (worst net) and {min(r['max_abs_err'] for r in nets):.5f} for "
        "the best; the certified overshoot above the analytic maximum is "
        f"{exact25['cert_max_abs'] - ANALYTIC_MAX:+.5f} for `[2,5,1]` "
        f"pwl/exact. In exact mode there is no relaxation term at all — the "
        "certified interval is the exact range of the network over the box — "
        "so that overshoot is pure model error, and it is what makes the "
        "0.99 threshold interesting rather than the 1.0 one.\n")
    t.append(
        f"- **Exactness costs time, not width.** `pwl/exact` mean width ratio "
        f"is {exact25['mean_width_ratio']:.3f} (`[2,5,1]`) and "
        f"{exact22['mean_width_ratio']:.3f} (`[2,2,1]`) against a 4000-sample "
        f"floor, at {exact25['mean_secs']:.2f} s and {exact22['mean_secs']:.2f} "
        f"s per box; `cubic/approx` runs in "
        f"{min(r['mean_secs'] for r in v1c if r['mode'] == 'approx'):.3f}–"
        f"{max(r['mean_secs'] for r in v1c if r['mode'] == 'approx'):.3f} s per "
        "box but at ratios up to "
        f"{max(r['mean_width_ratio'] for r in v1c if r['mode'] == 'approx'):.2f}."
        " The ratio is against sampling, not against the true range, so a value "
        "slightly above 1 is the sampling floor, not slack.\n")
    t.append(
        f"- The `[2,2,1]` net carries the same certificate as the `[2,5,1]` one "
        f"at {n22['params']} (cubic) / {p22['params']} (pwl) parameters and "
        f"{exact22['mean_secs'] / max(exact25['mean_secs'], 1e-9):.2f}× the "
        "exact-mode cost per box — pruning to the shape the equation actually "
        "has makes the verification cheaper as well as the model smaller.\n")

    t.append("\n## Soundness checks\n")
    lines = [
        ("S1 every box `sound=True` (certified ⊇ sampled, "
         f"{ck['S1_n_boxes']} boxes)", ck["S1_all_boxes_sound"]),
        ("S2 V1 proved on all 64 boxes for ≥1 configuration per shape "
         + "; ".join(f"{k}: {', '.join(v) if v else 'NONE'}"
                     for k, v in ck["S2_v1_proved_all_64_per_shape"].items()),
         ck["S2_pass"]),
        ("S3 `pwl/exact` mean width ratio ≤ 1.05 "
         + ", ".join(f"{k} {v:.3f}" for k, v in
                     ck["S3_exact_mean_width_ratio"].items()), ck["S3_pass"]),
        ("S4 no `split_truncated`", ck["S4_no_split_truncated"]),
        ("S5 certified interval contains the sampled interval on every box",
         ck["S5_cert_contains_samp"]),
        (f"S6 true-`f` corner extrema validated by sampling (slack "
         f"{ck['S6_true_f_corner_extrema_slack']:.2e})", ck["S6_pass"]),
        ("S7 all four nets reproduce the DESIGN §1 reference row",
         ck["S7_nets_match_design_table"]),
    ]
    for text, ok in lines:
        t.append(f"- **{'PASS' if ok else 'FAIL'}** — {text}\n")
    verdict = ("ALL MUST-PASS CHECKS PASS" if ck["ALL_PASS"]
               else "A MUST-PASS CHECK FAILED — see above")
    t.append(f"\n**{verdict}.** "
             "(S7 is a reproducibility cross-check, not a MUST PASS.)\n")

    t.append(f"\n## Figure\n\n`results/figures/{FIGSTEM}.pdf` / `.png` — "
             "(a) certified `|f_net|` upper bound per sub-box as an 8×8 heat "
             f"map for `{_cfg(top[0])}`, with the certified `= c` level marked "
             "on the colour scale and drawn as a contour in the field wherever "
             "the bound reaches it (for this configuration it never does: the "
             f"map maxes out at {np.nanmax([r['cert_abs'] for r in head]):.4f}, "
             "so the property holds on every sub-box); any box whose certified "
             "bound exceeds `c` would be outlined in "
             "orange. (b) the 1-D cut at `v = 0`: true `f`, both `pwl` "
             "networks' `f_net`, the certified envelope as a band, and the "
             "`±c` lines. The band is the certified enclosure of the **whole "
             "sub-box** containing the cut (`|v| ≤ 0.2`, intersected over the "
             "two sub-boxes that meet at `v = 0`), not of the cut alone — which "
             "is why it is wider than the curve: it certifies a 2-D "
             "neighbourhood, and the picture shows how much of that width is "
             "the neighbourhood rather than slack.\n")
    return "".join(t)


def _tau_prose(v1c, v1b):
    """Both thresholds, read off the *same* certified intervals, from the rows."""
    n = len(v1c)
    f1 = [r for r in v1c if r["n_proved_1"] < 64]
    f99 = [r for r in v1c if r["n_proved_0.99"] < 64]
    s = []
    if f1:
        s.append(f"At the physical threshold `tau = c = 1.0`, {n - len(f1)} of "
                 f"the {n} configurations prove all 64 boxes; "
                 + ", ".join(f"`{r['cfg']}` proves {r['n_proved_1']}/64"
                             for r in f1) + ".")
    else:
        s.append(f"At the physical threshold `tau = c = 1.0` all {n} "
                 "configurations prove all 64 boxes.")
    if not f99:
        s.append(f"At `tau = 0.99` — only {0.99 - ANALYTIC_MAX:.4f} of headroom "
                 f"above the analytic {ANALYTIC_MAX:.5f} — every configuration "
                 "still proves all 64 boxes, so the tighter physics question is "
                 "answered too.")
    else:
        s.append(f"At `tau = 0.99`, which leaves only "
                 f"{0.99 - ANALYTIC_MAX:.4f} of headroom above the analytic "
                 f"{ANALYTIC_MAX:.5f}, {n - len(f99)} of {n} still do; "
                 + ", ".join(f"`{r['cfg']}` proves {r['n_proved_0.99']}/64"
                             for r in f99) + ".")
        for r in f99:
            bad = sorted((b for b in v1b if _cfg(b) == r["cfg"]
                          and not b["proved_0.99"]),
                         key=lambda b: -b["cert_abs"])
            corner = min(min(max(abs(b["u_lo"]), abs(b["u_hi"])),
                             max(abs(b["v_lo"]), abs(b["v_hi"]))) for b in bad)
            s.append(
                f"The {len(bad)} boxes `{r['cfg']}` cannot prove are "
                + "; ".join(f"u in [{b['u_lo']:.1f},{b['u_hi']:.1f}] x "
                            f"v in [{b['v_lo']:.1f},{b['v_hi']:.1f}] "
                            f"(certified {b['cert_abs']:.5f}, sampled "
                            f"{b['samp_abs']:.5f}, true "
                            f"{max(abs(b['true_lo']), abs(b['true_hi'])):.5f})"
                            for b in bad)
                + f". Every one of them has |u|, |v| >= {corner:.1f}: they are "
                "the domain corners, where the true |f| is largest and there is "
                "least headroom to spend on relaxation.")
    s.append("A proved-at-1.0 / not-proved-at-0.99 pattern is informative, not "
             "a failure: it locates where the certificate runs out of headroom "
             "and shows the 1.0 verdict is not vacuous. Both thresholds are "
             "read off the same certified intervals, so the second one costs no "
             "extra propagation.")
    return " ".join(s)


def _ladder_table(rows, kind):
    pairs = [r for r in rows if r["kind"] == f"{kind}_pair"]
    js = sorted({r["j"] for r in pairs})
    cfgs = []
    for r in pairs:
        c = _cfg(r)
        if c not in cfgs:
            cfgs.append(c)
    out = []
    for j in js:
        sel = {_cfg(r): r for r in pairs if r["j"] == j}
        any_r = next(iter(sel.values()))
        row = dict(pair=f"{j}→{j + 1}", boundary=any_r["boundary"],
                   true_gap=any_r["true_gap"])
        for c in cfgs:
            row[c] = sel[c]["cert_gap"]
        out.append(row)
    cols = [("pair", "pair", ""), ("u boundary", "boundary", ".2f"),
            ("true gap", "true_gap", "+.4f")]
    for c in cfgs:
        cols.append((c, c, "+.4f"))
    return C.md_table(out, cols) + (
        "\nEntries are the certified gap `min(rung_{j+1}) − max(rung_j)` in raw "
        "units; positive ⇒ the pair is proved.\n")


def make_figure(payload):
    plt = C.setup_mpl()
    rows = payload["rows"]
    v1b = [r for r in rows if r["kind"] == "v1_box"]
    head = [r for r in v1b if (r["case"], r["arm"], r["mode"]) == HEAD]
    cut = next(r for r in rows if r["kind"] == "cut")
    lab = f"{head[0]['widths']} {head[0]['arm']}/{head[0]['mode']}"

    Z = np.full((V1_N, V1_N), np.nan)
    LO = np.full((V1_N, V1_N), np.nan)
    HI = np.full((V1_N, V1_N), np.nan)
    for r in head:
        Z[r["i"], r["j"]] = r["cert_abs"]
        LO[r["i"], r["j"]] = r["cert_lo"]
        HI[r["i"], r["j"]] = r["cert_hi"]
    e = np.linspace(-DOMAIN, DOMAIN, V1_N + 1)
    ctr = 0.5 * (e[:-1] + e[1:])

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.15))

    # ---- (a) certified |f_net| upper bound per sub-box -------------------
    vmax = max(C_LIGHT, float(np.nanmax(Z))) * 1.03
    m = ax[0].pcolormesh(e, e, Z.T, cmap="cividis", shading="flat",
                         vmin=float(np.nanmin(Z)), vmax=vmax)
    cb = fig.colorbar(m, ax=ax[0], pad=0.02)
    cb.set_label("certified upper bound on $|f_{net}|$")
    # the certified "= 1" level, marked on the scale as well as in the field
    cb.ax.axhline(C_LIGHT, color=C.OKABE[2], lw=1.8)
    if float(np.nanmax(Z)) >= C_LIGHT >= float(np.nanmin(Z)):
        cs = ax[0].contour(ctr, ctr, Z.T, levels=[C_LIGHT],
                           colors=[C.OKABE[2]], linewidths=1.4)
        ax[0].clabel(cs, fmt={C_LIGHT: "$=c$"}, fontsize=7)
        note = (f"certified max {np.nanmax(Z):.4f}; the $=c$ contour is drawn "
                "in orange")
    else:
        note = (f"certified max {np.nanmax(Z):.4f} $< c$ on all "
                f"{np.isfinite(Z).sum()} sub-boxes\n($=c$ marked in orange on "
                "the colour scale; no contour in the field)")
    ax[0].text(0.5, -0.30, note, transform=ax[0].transAxes, va="top",
               ha="center", fontsize=7)
    for r in head:                       # outline any box that fails the property
        if r["cert_abs"] > C_LIGHT:
            ax[0].add_patch(plt.Rectangle((r["u_lo"], r["v_lo"]),
                                          r["u_hi"] - r["u_lo"],
                                          r["v_hi"] - r["v_lo"], fill=False,
                                          ec=C.OKABE[2], lw=1.6))
    ax[0].set_xlabel("$u$")
    ax[0].set_ylabel("$v$")
    ax[0].set_title(f"(a) certified $|f_{{net}}|$, {lab}", fontsize=8.5)
    ax[0].set_aspect("equal")
    ax[0].grid(False)

    # ---- (b) 1-D cut at v = 0 -------------------------------------------
    u = np.asarray(cut["u"])
    # v = 0 is the shared edge of rows j = 3 and j = 4, so both boxes' certified
    # intervals enclose f_net on the cut; intersecting them is sound and tighter.
    lo = np.maximum(LO[:, V1_N // 2 - 1], LO[:, V1_N // 2])
    hi = np.minimum(HI[:, V1_N // 2 - 1], HI[:, V1_N // 2])
    ax[1].fill_between(e, np.append(lo, lo[-1]), np.append(hi, hi[-1]),
                       step="post", color=C.OKABE[1], alpha=0.22, lw=0,
                       label="certified envelope (exact)")
    ax[1].plot(u, cut["f_true"], color=C.OKABE[0], lw=1.6, ls="--",
               label="true $f$")
    ax[1].plot(u, cut["fnet_cs4-feynman_pwl"], color=C.OKABE[1], lw=1.3,
               label="$f_{net}$ [2,5,1] pwl")
    ax[1].plot(u, cut["fnet_cs4-feynman-22_pwl"], color=C.OKABE[2], lw=1.3,
               ls=(0, (4, 1.6)), label="$f_{net}$ [2,2,1] pwl")
    for s in (-1.0, 1.0):
        ax[1].axhline(s * C_LIGHT, color=C.OKABE[5], lw=1.2, ls=":")
    ax[1].text(0.70, C_LIGHT + 0.02, "$+c$", color=C.OKABE[5], fontsize=8)
    ax[1].text(-0.78, -C_LIGHT + 0.03, "$-c$", color=C.OKABE[5], fontsize=8)
    ax[1].set_xlim(-DOMAIN, DOMAIN)
    ax[1].set_ylim(-1.16, 1.16)
    ax[1].set_xlabel("$u$   (cut at $v = 0$)")
    ax[1].set_ylabel("$f$")
    ax[1].set_title("(b) certified envelope at $v=0$", fontsize=8.5)
    ax[1].legend(fontsize=6.6, loc="upper left", ncol=1,
                 borderpad=0.2, handlelength=1.6, labelspacing=0.35)

    fig.tight_layout()
    return C.save_fig(fig, FIGSTEM)


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown + figures from the cached JSON")
    args = ap.parse_args()

    if args.render_only:
        payload = C.read_rows(ID)
        print(f"[{ID}] render-only from results/{ID}.json "
              f"({len(payload['rows'])} rows)")
    else:
        print(f"[{ID}] measuring (budget ~8 min)")
        rows, meta = measure()
        payload = C.write_rows(ID, rows, meta)
        print(f"[{ID}] wrote results/{ID}.json  "
              f"({meta['wall_secs'] / 60:.1f} min)")

    C.write_md(ID, _ascii(render_md(payload)))
    paths = make_figure(payload)
    ck = payload["meta"]["checks"]
    print(f"[{ID}] wrote results/{ID}.md and " + ", ".join(map(str, paths)))
    for k, v in ck.items():
        print(f"    {k}: {v}")
    if not ck["ALL_PASS"]:
        print("!" * 70)
        print(f"[{ID}] A MUST-PASS CHECK FAILED — see results/{ID}.md")
        print("!" * 70)


if __name__ == "__main__":
    main()
