"""E7 -- The price of verifiability: degree-1/no-base vs degree-3/+silu.

DESIGN.md sec.13 (binding).  Claim: the Theorem 5 remark (theory sec.8.6).

What this measures.  For all nine case-study registry entries, the exactly
verifiable arm (``pwl`` = degree 1, no base) is trained at four grid
resolutions ``G in {5, 8, 16, 24}`` and compared against the standard arm
(``cubic`` = degree 3 + silu) at the case's own ``num_cells`` -- same widths,
same epochs, same lr, same data, seeds ``{0,1,2}`` everywhere.  Comparing at
equal ``G`` would be a straw man (a degree-1 spline needs a finer grid to match
a cubic), so the degree-1 grid is *tuned*, operationally: the reported ``pwl``
configuration is the ``G`` minimising the **mean held-out score over the three
seeds** (``C.heldout``: test RMSE for regression, test error rate for
classification).  No human choice enters, and every ``G`` is kept in the JSON.

Second finding, deliberately not buried: the ``pwl`` arm is markedly
**seed-sensitive**.  A B-spline edge has bounded support, so a hidden unit whose
pre-activations drift outside the grid receives no gradient on its spline part
and cannot recover -- and the ``silu`` base branch, which this arm removes, is
exactly the global path that would otherwise rescue it.  Mean +- std *and* min
over seeds are reported for every configuration.

E7 makes **no certified claims**: it runs no reachability and quotes no bound,
so there is no certified-vs-attainable check to run here.  Its MUST-PASS checks
are the protocol ones (every configuration trains; every number is a 3-seed mean
with its std) plus reproducibility checks against the DESIGN.md sec.1 reference
table, which catch an environment drift that would silently move every number.

Usage
-----
    python experiments/e7_price.py                # measure (~25 min) + render
    python experiments/e7_price.py --render-only  # re-render from the JSON cache

``--render-only`` measures nothing: it reloads ``results/e7_price.json`` and
rebuilds the markdown and both figures.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np                                             # noqa: E402

import common as C                                             # noqa: E402

ID = "e7_price"

TASKS = ["e1-annulus", "cs1-barrier", "cs1-ctrl", "cs2-toy", "cs3-lv",
         "cs4-feynman", "cs4-feynman-22", "cs5-moons", "cs5b-tab4"]
SEEDS = (0, 1, 2)
PWL_G = (5, 8, 16, 24)

# DESIGN.md sec.1 reproducibility reference: (arm, G, seed picked, test, params).
# `test` is the held-out score of the canonical net -- standardised RMSE for
# regression (best of seeds 0,1,2), accuracy for classification (seed 0).
REF = {
    "e1-annulus":     [("cubic", 4, 0, 0.9933, 192), ("pwl", 4, 0, 0.9917, 120)],
    "cs1-barrier":    [("cubic", 5, 1, 0.00454, 135), ("pwl", 16, 0, 0.00624, 255)],
    "cs1-ctrl":       [("cubic", 5, 0, 0.00241, 135), ("pwl", 16, 0, 0.00157, 255)],
    "cs2-toy":        [("cubic", 5, 2, 0.00514, 135), ("pwl", 16, 0, 0.01360, 255)],
    "cs3-lv":         [("cubic", 5, 0, 0.00346, 360), ("pwl", 16, 2, 0.00610, 680)],
    "cs4-feynman":    [("cubic", 5, 1, 0.00400, 135), ("pwl", 16, 1, 0.00619, 255)],
    "cs4-feynman-22": [("cubic", 5, 0, 0.00487, 54), ("pwl", 16, 2, 0.00634, 102)],
    "cs5-moons":      [("cubic", 5, 0, 1.0000, 288), ("pwl", 8, 0, 1.0000, 288)],
    "cs5b-tab4":      [("cubic", 5, 0, 0.9433, 378), ("pwl", 8, 0, 0.9400, 378)],
}
REF_RTOL = 0.02        # regression RMSE: reference quoted to 3 s.f.
REF_ATOL_ACC = 0.002   # classification accuracy, absolute

# The two re-fits used for the byte-level determinism check (cheap: ~12 s).
DETERMINISM = [("cs4-feynman-22", "pwl", 5, 0), ("e1-annulus", "cubic", 4, 0)]


# ------------------------------------------------------------------ measure

def _agg(vals):
    a = np.asarray(vals, dtype=float)
    return (float(a.mean()), float(a.std(ddof=0)), float(a.min()), float(a.max()))


def measure():
    """Train every (task, arm, G, seed) and cache the rows.  ~25 min."""
    t_all = time.perf_counter()
    fits, failures = [], []

    for task in TASKS:
        rec = C.load_case(task)
        is_reg = rec["kind"] == "reg"
        sd = float(np.mean(rec["sd"])) if is_reg else None
        g_cubic = int(rec["arms"]["cubic"]["num_cells"])
        plan = [("cubic", g_cubic)] + [("pwl", g) for g in PWL_G]
        for arm, G in plan:
            for seed in SEEDS:
                try:
                    with C.timed() as t:
                        net, train = C.train_case(rec, arm, seed=seed,
                                                  num_cells=G)
                    held = float(C.heldout(rec, net))
                except Exception as exc:            # MUST PASS S1
                    failures.append(dict(task=task, arm=arm, G=G, seed=seed,
                                         error=repr(exc)))
                    print(f"  !! FAILED {task} {arm} G={G} seed={seed}: {exc!r}")
                    continue
                row = dict(kind="fit", task=task, task_kind=rec["kind"], arm=arm,
                           G=G, seed=seed, n_params=C.n_params(net),
                           secs=round(t.secs, 3), train_score=float(train),
                           heldout_score=held)
                if is_reg:
                    row.update(sd=sd, train_rmse=float(train), test_rmse=held,
                               train_rmse_raw=float(train) * sd,
                               test_rmse_raw=held * sd)
                else:
                    row.update(train_acc=float(train), test_acc=1.0 - held)
                fits.append(row)
            done = [r for r in fits if r["task"] == task and r["arm"] == arm
                    and r["G"] == G]
            if done:
                m, s, mn, _ = _agg([r["heldout_score"] for r in done])
                print(f"  {task:16s} {arm:5s} G={G:2d}  held {m:.5f} +- {s:.5f} "
                      f"(min {mn:.5f})  params {done[0]['n_params']:4d}  "
                      f"[{time.perf_counter() - t_all:6.1f} s]")

    # ---- determinism: the same (task, arm, G, seed) must reproduce exactly
    det = []
    for task, arm, G, seed in DETERMINISM:
        rec = C.load_case(task)
        net, train = C.train_case(rec, arm, seed=seed, num_cells=G)
        ref = [r for r in fits if (r["task"], r["arm"], r["G"], r["seed"])
               == (task, arm, G, seed)][0]
        det.append(dict(task=task, arm=arm, G=G, seed=seed,
                        train_repeat=float(train), held_repeat=float(C.heldout(rec, net)),
                        train_first=ref["train_score"], held_first=ref["heldout_score"],
                        identical=bool(float(train) == ref["train_score"]
                                       and float(C.heldout(rec, net))
                                       == ref["heldout_score"])))

    rows = fits + _configs(fits) + []
    rows += _headlines(rows)
    checks, ref_rows = _checks(rows, failures, det)
    rows += ref_rows
    secs = time.perf_counter() - t_all
    meta = dict(experiment=ID, claim="Theorem 5 remark (theory sec.8.6)",
                tasks=TASKS, seeds=list(SEEDS), pwl_grids=list(PWL_G),
                tuned_G_rule="argmin over G of the mean C.heldout over seeds "
                             "{0,1,2}; ties -> smallest G",
                std_convention="population std (ddof=0) over exactly 3 seeds",
                n_fits=len(fits), n_failures=len(failures), failures=failures,
                determinism=det, checks=checks, wall_secs=round(secs, 1),
                budget_secs=27 * 60, partial=False)
    print(f"\nE7 measurement complete: {len(fits)} fits, {secs / 60:.1f} min "
          f"(budget 27 min)")
    return C.write_rows(ID, rows, meta)


# --------------------------------------------------------------- aggregation

def _configs(fits):
    """One row per (task, arm, G): mean / std / min / max over the seeds."""
    out = []
    keys = []
    for r in fits:
        k = (r["task"], r["arm"], r["G"])
        if k not in keys:
            keys.append(k)
    for task, arm, G in keys:
        sel = sorted([r for r in fits if (r["task"], r["arm"], r["G"])
                      == (task, arm, G)], key=lambda r: r["seed"])
        kind = sel[0]["task_kind"]
        npar = {r["n_params"] for r in sel}
        assert len(npar) == 1, f"{task}/{arm}/G={G}: parameter count varies"
        hm, hs, hmin, hmax = _agg([r["heldout_score"] for r in sel])
        tm, ts, tmin, tmax = _agg([r["train_score"] for r in sel])
        row = dict(kind="config", task=task, task_kind=kind, arm=arm, G=G,
                   n_params=sel[0]["n_params"], n_seeds=len(sel),
                   seeds=[r["seed"] for r in sel],
                   held_seeds=[r["heldout_score"] for r in sel],
                   train_seeds=[r["train_score"] for r in sel],
                   held_mean=hm, held_std=hs, held_min=hmin, held_max=hmax,
                   train_mean=tm, train_std=ts, train_min=tmin, train_max=tmax,
                   spread=float(hmax / hmin) if hmin > 0 else None,
                   secs_total=round(sum(r["secs"] for r in sel), 2))
        if kind == "reg":
            sd = sel[0]["sd"]
            row.update(sd=sd, test_rmse_mean=hm, test_rmse_std=hs,
                       test_rmse_min=hmin,
                       test_rmse_raw_mean=hm * sd, test_rmse_raw_std=hs * sd,
                       test_rmse_raw_min=hmin * sd,
                       train_rmse_mean=tm, train_rmse_std=ts,
                       train_rmse_raw_mean=tm * sd, train_rmse_raw_std=ts * sd)
        else:
            row.update(test_acc_mean=1.0 - hm, test_acc_std=hs,
                       test_acc_max=1.0 - hmin, test_acc_min=1.0 - hmax,
                       train_acc_mean=tm, train_acc_std=ts, train_acc_max=tmax)
        out.append(row)
    return out


def _pick(rows, task, arm, G=None):
    for r in rows:
        if (r["kind"] == "config" and r["task"] == task and r["arm"] == arm
                and (G is None or r["G"] == G)):
            return r
    return None


def _tuned(rows, task):
    """The tuned pwl config: argmin mean held-out over seeds, ties -> small G."""
    cand = [r for r in rows if r["kind"] == "config" and r["task"] == task
            and r["arm"] == "pwl"]
    return sorted(cand, key=lambda r: (r["held_mean"], r["G"]))[0]


def _ratio(pwl, cub):
    """pwl/cubic on the lower-is-better held-out score; None if 0/0-degenerate."""
    if cub > 0:
        return float(pwl / cub)
    return 1.0 if pwl == 0 else float("inf")


def _headlines(rows):
    out = []
    for task in TASKS:
        cub = _pick(rows, task, "cubic")
        pwl = _tuned(rows, task)
        row = dict(kind="headline", task=task, task_kind=cub["task_kind"],
                   cubic_G=cub["G"], cubic_params=cub["n_params"],
                   cubic_held_mean=cub["held_mean"], cubic_held_std=cub["held_std"],
                   cubic_held_min=cub["held_min"], cubic_spread=cub["spread"],
                   pwl_G=pwl["G"], pwl_params=pwl["n_params"],
                   pwl_held_mean=pwl["held_mean"], pwl_held_std=pwl["held_std"],
                   pwl_held_min=pwl["held_min"], pwl_spread=pwl["spread"],
                   ratio_mean=_ratio(pwl["held_mean"], cub["held_mean"]),
                   ratio_min=_ratio(pwl["held_min"], cub["held_min"]),
                   param_ratio=float(pwl["n_params"] / cub["n_params"]))
        if cub["task_kind"] == "reg":
            row.update(sd=cub["sd"],
                       cubic_raw_mean=cub["test_rmse_raw_mean"],
                       cubic_raw_std=cub["test_rmse_raw_std"],
                       cubic_raw_min=cub["test_rmse_raw_min"],
                       pwl_raw_mean=pwl["test_rmse_raw_mean"],
                       pwl_raw_std=pwl["test_rmse_raw_std"],
                       pwl_raw_min=pwl["test_rmse_raw_min"],
                       delta_acc_pts=None)
        else:
            row.update(cubic_acc_mean=cub["test_acc_mean"],
                       cubic_acc_std=cub["test_acc_std"],
                       cubic_acc_max=cub["test_acc_max"],
                       pwl_acc_mean=pwl["test_acc_mean"],
                       pwl_acc_std=pwl["test_acc_std"],
                       pwl_acc_max=pwl["test_acc_max"],
                       delta_acc_pts=100.0 * (cub["test_acc_mean"]
                                              - pwl["test_acc_mean"]),
                       delta_acc_pts_best=100.0 * (cub["test_acc_max"]
                                                   - pwl["test_acc_max"]))
        out.append(row)
    return out


# ------------------------------------------------------------------- checks

def _checks(rows, failures, det):
    """MUST-PASS protocol checks plus the DESIGN sec.1 reproducibility check."""
    fits = [r for r in rows if r["kind"] == "fit"]
    cfgs = [r for r in rows if r["kind"] == "config"]
    expected = sum(1 + len(PWL_G) for _ in TASKS) * len(SEEDS)

    s1 = dict(name="S1 every configuration trains without raising",
              detail=f"{len(fits)}/{expected} fits completed, "
                     f"{len(failures)} failure(s)",
              passed=bool(len(failures) == 0 and len(fits) == expected))

    ok2 = all(c["n_seeds"] == 3 and c["seeds"] == [0, 1, 2]
              and np.isfinite(c["held_mean"]) and np.isfinite(c["held_std"])
              and np.isfinite(c["train_mean"]) and np.isfinite(c["train_std"])
              for c in cfgs)
    s2 = dict(name="S2 every reported number is a 3-seed mean with its std",
              detail=f"{len(cfgs)} configuration rows, all with n_seeds=3, "
                     f"seeds [0,1,2] and finite mean/std",
              passed=bool(ok2 and len(cfgs) == len(TASKS) * (1 + len(PWL_G))))

    s3 = dict(name="S3 determinism: a repeated fit reproduces its score exactly",
              detail="; ".join(f"{d['task']}/{d['arm']}/G={d['G']}/seed={d['seed']}"
                               f" {'identical' if d['identical'] else 'DIFFERS'}"
                               for d in det),
              passed=bool(all(d["identical"] for d in det)))

    # S4/S5: reproduce the DESIGN sec.1 reference table where the configuration
    # is inside this sweep (the annulus pwl reference sits at G=4, which is not).
    ref_rows, p_ok, t_ok, seed_ok, n_seed = [], True, True, 0, 0
    for task, entries in REF.items():
        for arm, G, seed_ref, test_ref, par_ref in entries:
            cfg = _pick(rows, task, arm, G)
            if cfg is None:
                ref_rows.append(dict(kind="reference", task=task, arm=arm, G=G,
                                     measured=None, reference=test_ref,
                                     params_ref=par_ref, params=None,
                                     status="not in sweep"))
                continue
            if cfg["task_kind"] == "reg":         # canonical = best of 3 seeds
                meas = cfg["held_min"]
                rel = abs(meas - test_ref) / max(test_ref, 1e-12)
                ok = rel <= REF_RTOL
                s_meas = cfg["seeds"][int(np.argmin(cfg["held_seeds"]))]
            else:                                  # canonical = seed 0 accuracy
                meas = 1.0 - cfg["held_seeds"][cfg["seeds"].index(0)]
                rel = abs(meas - test_ref)
                ok = rel <= REF_ATOL_ACC
                s_meas = 0
            pok = cfg["n_params"] == par_ref
            p_ok &= pok
            t_ok &= ok
            n_seed += 1
            seed_ok += int(s_meas == seed_ref)
            ref_rows.append(dict(kind="reference", task=task, arm=arm, G=G,
                                 measured=float(meas), reference=float(test_ref),
                                 dev=float(rel), seed_measured=int(s_meas),
                                 seed_reference=int(seed_ref), params=cfg["n_params"],
                                 params_ref=par_ref,
                                 status="ok" if (ok and pok) else "MISMATCH"))
    s4 = dict(name="S4 parameter counts match the DESIGN sec.1 table",
              detail=f"{sum(1 for r in ref_rows if r['params'] is not None)} "
                     f"configurations compared", passed=bool(p_ok))
    s5 = dict(name="S5 canonical held-out scores reproduce the DESIGN sec.1 table",
              detail=f"regression within {REF_RTOL:.0%} rel., classification "
                     f"within {REF_ATOL_ACC} abs.; seed picked agrees on "
                     f"{seed_ok}/{n_seed}", passed=bool(t_ok))
    return [s1, s2, s3, s4, s5], ref_rows


# ------------------------------------------------------------------ figures

def _style(i):
    # Okabe-Ito minus the yellow (#F0E442), which is too low-contrast on white
    # for a 1.6pt line; nine tasks are separated by hue x line style x marker.
    pal, mk = C.OKABE[1:7], ["o", "s", "^", "D", "v", "P", "X"]
    return dict(color=pal[i % len(pal)],          # 6 hues x 3 line styles x
                linestyle=["-", "--", ":"][i // len(pal)],
                marker=mk[i % len(mk)])           # 7 markers: no repeated pair


def figure(rows, meta):
    plt = C.setup_mpl()
    from matplotlib.ticker import NullFormatter
    heads = [r for r in rows if r["kind"] == "headline"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.6),
                                 gridspec_kw=dict(width_ratios=[1.35, 1.0]))

    # ---- (a) relative degradation pwl/cubic, one group per task ------------
    x = np.arange(len(heads))
    w = 0.38
    caps = [h["ratio_mean"] for h in heads if np.isfinite(h["ratio_mean"])]
    top = max(caps + [1.0])
    ax.bar(x - w / 2, np.ones(len(heads)), w, color=C.OKABE[1],
           label="cubic (deg 3 + silu), baseline = 1")
    vals = [min(h["ratio_mean"], top * 1.35) if np.isfinite(h["ratio_mean"])
            else top * 1.35 for h in heads]
    ax.bar(x + w / 2, vals, w, color=C.OKABE[2],
           label="pwl (deg 1, no base), tuned $G$")
    ax.axhline(1.0, color="0.35", lw=0.8, zorder=0)

    def _lab(h, which):
        if h["task_kind"] == "reg":
            return f"{h[which + '_raw_mean']:.3g}"
        return f"{100 * h[which + '_acc_mean']:.1f}%"

    for i, h in enumerate(heads):
        ax.text(x[i] - w / 2, 1.03, _lab(h, "cubic"), ha="center", va="bottom",
                fontsize=6.2, rotation=90, color="0.15")
        r = h["ratio_mean"]
        txt = _lab(h, "pwl") + ("" if np.isfinite(r) else "  (cubic err 0)")
        ax.text(x[i] + w / 2, vals[i] * 1.03, txt, ha="center", va="bottom",
                fontsize=6.2, rotation=90, color="0.15")
        ax.text(x[i] + w / 2, 0.06, f"G={h['pwl_G']}", ha="center", va="bottom",
                fontsize=6.0, color="white", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([h["task"] for h in heads], rotation=35, ha="right",
                       fontsize=7)
    ax.set_ylabel("held-out score relative to cubic\n(RMSE ratio; error-rate "
                  "ratio for classification)")
    ax.set_ylim(0, top * 1.55)
    ax.set_title("(a) price of the exactly-verifiable regime", fontsize=9,
                 loc="left")
    ax.legend(fontsize=7, loc="upper left")

    # ---- (b) held-out score vs G for the pwl arm, cubic baseline = 1 -------
    skipped = []
    for i, task in enumerate(TASKS):
        cub = _pick(rows, task, "cubic")
        base = cub["held_mean"]
        if base <= 0:
            skipped.append(task)
            continue
        cfg = sorted([r for r in rows if r["kind"] == "config"
                      and r["task"] == task and r["arm"] == "pwl"],
                     key=lambda r: r["G"])
        st = _style(i)
        gs = [c["G"] for c in cfg]
        bx.plot(gs, [c["held_mean"] / base for c in cfg], lw=1.6, ms=4.5,
                label=task, **st)
        for c in cfg:
            bx.scatter([c["G"]] * len(c["held_seeds"]),
                       [v / base for v in c["held_seeds"]], s=7,
                       color=st["color"], alpha=0.55, linewidths=0, zorder=3)
    bx.axhline(1.0, color="0.35", lw=0.9, zorder=0)
    bx.text(PWL_G[-1] * 1.02, 1.0, "cubic", fontsize=6.5, color="0.35",
            va="center")
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xticks(list(PWL_G))
    bx.set_xticklabels([str(g) for g in PWL_G])
    bx.xaxis.set_minor_formatter(NullFormatter())     # no 6x10^0 clutter
    bx.set_xlim(PWL_G[0] * 0.88, PWL_G[-1] * 1.14)
    bx.set_xlabel("pwl grid resolution $G$ (num_cells)")
    bx.set_ylabel("held-out score / cubic baseline")
    ttl = "(b) does a finer degree-1 grid buy accuracy?"
    if skipped:
        ttl += "\n" + ", ".join(skipped) + ": cubic baseline = 0, ratio undefined"
    bx.set_title(ttl, fontsize=9, loc="left")
    bx.legend(fontsize=6.4, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              handlelength=2.4, labelspacing=0.4,
              title="dots: individual seeds", title_fontsize=6.4)
    fig.tight_layout()
    return C.save_fig(fig, "f_price_of_verifiability")


# ----------------------------------------------------------------- markdown

def _pm(m, s, d=5):
    return f"{m:.{d}f} +/- {s:.{d}f}"


def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    heads = [r for r in rows if r["kind"] == "headline"]
    cfgs = [r for r in rows if r["kind"] == "config"]
    refs = [r for r in rows if r["kind"] == "reference"]
    checks = meta["checks"]
    figs = figure(rows, meta)

    reg = [h for h in heads if h["task_kind"] == "reg"]
    cls = [h for h in heads if h["task_kind"] == "cls"]
    ratios = [h["ratio_mean"] for h in reg]
    med = float(np.median(ratios))
    worst = max(reg, key=lambda h: h["ratio_mean"])
    best = min(reg, key=lambda h: h["ratio_mean"])
    ratios_min = [h["ratio_min"] for h in reg]
    med_min = float(np.median(ratios_min))
    par = [h["param_ratio"] for h in heads]
    gcount = {g: sum(1 for h in heads if h["pwl_G"] == g) for g in PWL_G}

    # seed spread, arm by arm, over the tuned configurations
    def _spr(arm):
        sel = [(_pick(rows, h["task"], "cubic") if arm == "cubic"
                else _tuned(rows, h["task"])) for h in heads]
        sp = [c["spread"] for c in sel if c["spread"] is not None]
        cv = [c["held_std"] / c["held_mean"] for c in sel if c["held_mean"] > 0]
        return sel, sp, cv

    _, sp_c, cv_c = _spr("cubic")
    _, sp_p, cv_p = _spr("pwl")

    # instability vs grid resolution: the mechanism predicts it grows with G
    per_g = []
    for g in PWL_G:
        sel = [c for c in cfgs if c["arm"] == "pwl" and c["G"] == g]
        cv = [c["held_std"] / c["held_mean"] for c in sel if c["held_mean"] > 0]
        per_g.append(dict(G=g, cv=float(np.mean(cv)) if cv else 0.0,
                          n_dead=sum(1 for c in sel if c["spread"]
                                     and c["spread"] >= 5.0),
                          n_tuned=sum(1 for h in heads if h["pwl_G"] == g),
                          n=len(sel)))
    per_g_md = C.md_table(
        [dict(G=r["G"], cv=f"{r['cv']:.3f}", d=f"{r['n_dead']} / {r['n']}",
              t=f"{r['n_tuned']} / {len(heads)}") for r in per_g],
        [("pwl G", "G", "d"), ("mean std/mean over seeds", "cv", ""),
         ("configs with max/min >= 5", "d", ""), ("tasks tuned to this G", "t", "")])

    # would tuning on the best seed pick a different grid?
    def _tuned_min(task):
        cand = [r for r in cfgs if r["task"] == task and r["arm"] == "pwl"]
        return sorted(cand, key=lambda r: (r["held_min"], r["G"]))[0]

    flip = [(h["task"], h["pwl_G"], _tuned_min(h["task"])["G"]) for h in heads
            if _tuned_min(h["task"])["G"] != h["pwl_G"]]

    def _cubic_ahead(h):
        """Did the cubic arm win this task on 3-seed means?"""
        return (h["ratio_mean"] > 1.0 if h["task_kind"] == "reg"
                else h["delta_acc_pts"] > 0.0)

    matched = [h for h in heads if abs(h["param_ratio"] - 1.0) < 1e-9]

    head_tbl = []
    for h in heads:
        if h["task_kind"] == "reg":
            head_tbl.append(dict(
                task=h["task"], kind="reg",
                cubic=f"{_pm(h['cubic_raw_mean'], h['cubic_raw_std'], 5)}",
                pwl=f"{_pm(h['pwl_raw_mean'], h['pwl_raw_std'], 5)}",
                G=h["pwl_G"], cmp=f"x{h['ratio_mean']:.2f}",
                cmp_best=f"x{h['ratio_min']:.2f}",
                params=f"{h['cubic_params']} -> {h['pwl_params']}",
                pr=f"x{h['param_ratio']:.2f}"))
        else:
            head_tbl.append(dict(
                task=h["task"], kind="cls",
                cubic=f"{100 * h['cubic_acc_mean']:.2f} +/- {100 * h['cubic_acc_std']:.2f}%",
                pwl=f"{100 * h['pwl_acc_mean']:.2f} +/- {100 * h['pwl_acc_std']:.2f}%",
                G=h["pwl_G"], cmp=f"{h['delta_acc_pts']:+.2f} pp",
                cmp_best=f"{h['delta_acc_pts_best']:+.2f} pp",
                params=f"{h['cubic_params']} -> {h['pwl_params']}",
                pr=f"x{h['param_ratio']:.2f}"))
    head_md = C.md_table(head_tbl, [
        ("task", "task", ""), ("kind", "kind", ""),
        ("cubic held-out (mean +/- std, 3 seeds)", "cubic", ""),
        ("pwl held-out (mean +/- std, 3 seeds)", "pwl", ""),
        ("tuned G", "G", "d"),
        ("cost (mean)", "cmp", ""), ("cost (best seed)", "cmp_best", ""),
        ("params", "params", ""), ("param ratio", "pr", "")])

    sweep_tbl = []
    for task in TASKS:
        for c in [_pick(rows, task, "cubic")] + sorted(
                [r for r in cfgs if r["task"] == task and r["arm"] == "pwl"],
                key=lambda r: r["G"]):
            tuned = (c["arm"] == "pwl" and c["G"] == _tuned(rows, task)["G"])
            if c["task_kind"] == "reg":
                tr = _pm(c["train_rmse_raw_mean"], c["train_rmse_raw_std"], 5)
                te = _pm(c["test_rmse_raw_mean"], c["test_rmse_raw_std"], 5)
                st = f"{c['test_rmse_mean']:.5f}"
                bestv = f"{c['test_rmse_raw_min']:.5f}"
            else:
                tr = f"{100 * c['train_acc_mean']:.2f} +/- {100 * c['train_acc_std']:.2f}%"
                te = f"{100 * c['test_acc_mean']:.2f} +/- {100 * c['test_acc_std']:.2f}%"
                st = f"{c['held_mean']:.5f}"
                bestv = f"{100 * c['test_acc_max']:.2f}%"
            sweep_tbl.append(dict(
                task=task, arm=c["arm"] + (" *" if tuned else ""), G=c["G"],
                params=c["n_params"], train=tr, test=te, std_units=st,
                best=bestv, per_seed=" / ".join(f"{v:.4f}" for v in c["held_seeds"]),
                spread="" if c["spread"] is None else f"x{c['spread']:.1f}",
                secs=c["secs_total"]))
    sweep_md = C.md_table(sweep_tbl, [
        ("task", "task", ""), ("arm", "arm", ""), ("G", "G", "d"),
        ("params", "params", "d"),
        ("train (raw RMSE / acc)", "train", ""),
        ("held out (raw RMSE / acc)", "test", ""),
        ("held out, standardised score", "std_units", ""),
        ("per seed 0 / 1 / 2 (standardised)", "per_seed", ""),
        ("best seed", "best", ""), ("max/min over seeds", "spread", ""),
        ("fit s (3 seeds)", "secs", ".1f")])

    spread_tbl = []
    for h in heads:
        for arm, c in (("cubic", _pick(rows, h["task"], "cubic")),
                       ("pwl", _tuned(rows, h["task"]))):
            d = 5 if c["task_kind"] == "reg" else 4
            spread_tbl.append(dict(
                task=h["task"], arm=arm, G=c["G"],
                s0=f"{c['held_seeds'][0]:.{d}f}", s1=f"{c['held_seeds'][1]:.{d}f}",
                s2=f"{c['held_seeds'][2]:.{d}f}",
                mean=f"{c['held_mean']:.{d}f}", std=f"{c['held_std']:.{d}f}",
                mn=f"{c['held_min']:.{d}f}",
                cv=f"{c['held_std'] / c['held_mean']:.2f}" if c["held_mean"] > 0 else "",
                spread="" if c["spread"] is None else f"x{c['spread']:.1f}"))
    spread_md = C.md_table(spread_tbl, [
        ("task", "task", ""), ("arm", "arm", ""), ("G", "G", "d"),
        ("seed 0", "s0", ""), ("seed 1", "s1", ""), ("seed 2", "s2", ""),
        ("mean", "mean", ""), ("std", "std", ""), ("min", "mn", ""),
        ("std/mean", "cv", ""), ("max/min", "spread", "")])

    chk_md = C.md_table([dict(c=c["name"], v="PASS" if c["passed"] else "**FAIL**",
                              d=c["detail"]) for c in checks],
                        [("check", "c", ""), ("result", "v", ""),
                         ("detail", "d", "")])

    ref_md = C.md_table([dict(task=r["task"], arm=r["arm"], G=r["G"],
                              meas="" if r["measured"] is None else f"{r['measured']:.5f}",
                              ref=f"{r['reference']:.5f}",
                              dev="" if r.get("dev") is None else f"{r['dev']:.2e}",
                              seeds="" if r.get("seed_measured") is None else
                              f"{r['seed_measured']} / {r['seed_reference']}",
                              par="" if r["params"] is None else
                              f"{r['params']} / {r['params_ref']}",
                              st=r["status"]) for r in refs],
                        [("task", "task", ""), ("arm", "arm", ""), ("G", "G", "d"),
                         ("measured", "meas", ""), ("DESIGN sec.1", "ref", ""),
                         ("deviation", "dev", ""),
                         ("seed measured / ref", "seeds", ""),
                         ("params measured / ref", "par", ""),
                         ("status", "st", "")])

    worst_seed = max(cfgs, key=lambda c: c["spread"] if c["spread"] else 0.0)
    n_fail = sum(1 for c in checks if not c["passed"])
    dead = [c for c in cfgs if c["arm"] == "pwl" and c["spread"]
            and c["spread"] >= 5.0]

    txt = f"""# E7 -- The price of verifiability

**Claim** Theorem 5 remark (theory sec.8.6) | **script** `experiments/e7_price.py` |
**id** `{ID}` | **budget** 27 min | **measured** {meta['wall_secs'] / 60:.1f} min |
**checks** {len(checks) - n_fail}/{len(checks)} pass

What the exactly-verifiable regime costs in accuracy, measured on all
{len(TASKS)} case-study tasks at matched widths, epochs, learning rate and data.
The `pwl` arm (degree 1, no base -- the arm `mode="exact"` accepts) is given a
**tuned grid**: comparing a degree-1 net to a cubic at equal `G` would be a straw
man, since a piecewise-affine spline needs more cells to reach the same
approximation error. Two findings follow, and the second is not a footnote.
**One:** on the {len(reg)} regression tasks the tuned degree-1 arm costs a median
**x{med:.2f}** in held-out RMSE, ranging x{min(ratios):.2f}-x{max(ratios):.2f};
on the {len(cls)} classification tasks it costs
{min(h['delta_acc_pts'] for h in cls):+.2f} to
{max(h['delta_acc_pts'] for h in cls):+.2f} accuracy points.
**Two:** the degree-1 arm is the {'less' if float(np.mean(cv_p)) > float(np.mean(cv_c)) else 'more'}
stable of the two across seeds -- mean std/mean over seeds
{float(np.mean(cv_p)):.3f} for `pwl` against {float(np.mean(cv_c)):.3f} for
`cubic` -- and the mechanism is architectural, not incidental (below).

## Protocol

- **Tasks** all {len(TASKS)} registry entries: {', '.join('`' + t + '`' for t in TASKS)}.
- **Arms** `cubic` = degree 3 + silu at the case's own `num_cells`
  ({'; '.join(f"{g} on " + ', '.join('`' + h['task'] + '`' for h in heads if h['cubic_G'] == g) for g in sorted({h['cubic_G'] for h in heads}))})
  versus `pwl` = degree 1, no base at `G in {{{', '.join(str(g) for g in PWL_G)}}}`.
  Everything else -- widths, epochs, lr, grid range, train/test split -- is the
  registry's, untouched.
- **Seeds** {{0, 1, 2}} for **every** task, including the classification ones:
  the spread is itself a finding, so no arm is reduced to a single seed here.
  Fits go through `C.train_case(rec, arm, seed=s, num_cells=G)` directly, never
  through `C.train_best`, because E7 reports the whole distribution rather than
  its argmin.
- **Tuned `G`, defined operationally:** the `G` minimising the **mean held-out
  score over the three seeds** (`C.heldout` -- test RMSE for regression, test
  error rate for classification); ties go to the smaller `G`. No human choice
  enters, and every `G` stays in the JSON and in panel (b).
- **Metrics** regression: train and held-out RMSE in standardised *and* raw
  units (raw = standardised x `float(np.mean(rec["sd"]))`; for `cs3-lv` that is
  the mean of the two component scales). Classification: train and held-out
  accuracy. Always `C.n_params`, and always mean +/- std (population std, ddof=0)
  over exactly three seeds, with the min alongside.
- **No certified claims.** E7 runs no reachability and quotes no bound, so there
  is no certified-vs-attainable comparison to make here; its checks are the
  protocol and reproducibility ones below.

## Headline -- cubic (case's own `G`) vs tuned `pwl`

Regression rows quote **raw-unit held-out RMSE** and the cost as the ratio
`pwl / cubic`; classification rows quote **held-out accuracy** and the cost as
`cubic - pwl` in accuracy points. "Best seed" applies the paper's canonical
`C.train_best` rule (best of three seeds) to both arms instead of averaging.

{head_md}
## Full grid sweep

`*` marks the tuned `pwl` configuration. Standardised held-out score is
`C.heldout` (RMSE, or error rate for `cls`) -- the quantity the tuning minimises.

{sweep_md}
## The second finding: the degree-1 arm is seed-sensitive

Held-out score (lower is better; error rate for the classification rows) per
seed, for the cubic arm and the tuned `pwl` arm:

{spread_md}
Averaged over the tasks whose mean score is nonzero (a task where an arm scores
exactly 0 has no defined ratio: {len(cv_c)} of {len(heads)} for cubic,
{len(cv_p)} of {len(heads)} for pwl), the mean coefficient of variation over
seeds is **{float(np.mean(cv_c)):.3f} for cubic** against
**{float(np.mean(cv_p)):.3f} for pwl**, and the mean max/min ratio is
**x{float(np.mean(sp_c)):.2f}** against **x{float(np.mean(sp_p)):.2f}**. The
worst single configuration in the whole sweep is `{worst_seed['task']}` /
`{worst_seed['arm']}` at `G={worst_seed['G']}`, where the best and worst seed
differ by a factor **{worst_seed['spread']:.1f}**
({', '.join(f'{v:.4f}' for v in worst_seed['held_seeds'])} across seeds 0/1/2).
{len(dead)} of the {sum(1 for c in cfgs if c['arm'] == 'pwl')} `pwl`
configurations have a max/min >= 5, against
{sum(1 for c in cfgs if c['arm'] == 'cubic' and c['spread'] and c['spread'] >= 5.0)}
of the {sum(1 for c in cfgs if c['arm'] == 'cubic')} `cubic` ones.
{('Their max/min runs from x%.1f to x%.1f -- the failing seed sits far above its siblings rather than slightly above, which is the signature of a **dead fit** (a unit that stopped receiving gradient) rather than of a merely harder optimisation landscape.' % (min(c['spread'] for c in dead), max(c['spread'] for c in dead))) if dead else 'No configuration in the sweep reached a max/min of 5.'}

The DESIGN sec.13 examples reproduce here at the registry's own `pwl` grid
`G=16` (per-seed held-out score, seeds 0/1/2):
{chr(10).join('- `' + t + '`: ' + ' / '.join(f"{v:.4f}" for v in _pick(rows, t, "pwl", 16)["held_seeds"]) for t in ["cs1-barrier", "cs2-toy", "cs4-feynman-22"] if _pick(rows, t, "pwl", 16))}

**The mechanism is architectural, not incidental.** A B-spline edge has
**bounded support**: outside `[grid_min - k*h, grid_max + k*h]` it is identically
zero, and so is its derivative. A hidden unit whose pre-activations drift off
the grid therefore receives **no gradient on its spline part** and cannot come
back -- the dead unit stays dead for the rest of training. In the `cubic` arm the
`silu` base branch is a globally supported path with a nonzero derivative
everywhere, so gradient still flows and the unit is rescued. The `pwl` arm
removes exactly that branch -- that is what makes it exactly verifiable -- and
with it the recovery path. The resulting spread is a **real cost of the
verifiable regime**, on the optimisation side rather than the approximation
side, and it is why `common.py` selects the canonical net by held-out score over
three seeds rather than fixing one: a single-seed protocol would report an
optimisation failure as an architecture limit.

**The instability scales with the grid, which is what the mechanism predicts.**
A finer grid gives each basis function narrower support and fewer training
points per cell, so more hidden units can drift out of the region where they
still receive gradient -- and none of them can be rescued, because there is no
base branch:

{per_g_md}
That is also why the tuned `G` is not simply the largest one on offer:
{sum(1 for h in heads if h['pwl_G'] == PWL_G[-1])} of {len(heads)} tasks tune to
`G={PWL_G[-1]}`, and the mean held-out score at `G={PWL_G[-1]}` is worse than at
the tuned `G` on {sum(1 for h in heads if _pick(rows, h['task'], 'pwl', PWL_G[-1])['held_mean'] > h['pwl_held_mean'])}
of {len(heads)} tasks.

**The spread is large enough to move the hyperparameter choice.** Tuning on the
best of three seeds instead of on the mean would pick a different `G` on
{len(flip)} of {len(heads)} tasks{' (' + '; '.join(f"`{t}` {a} -> {b}" for t, a, b in flip) + ')' if flip else ''}.
On those tasks the fine grid is the best model *when the fit succeeds* and a
dead one otherwise -- so the selection rule has to be stated, which is why the
mean-over-seeds rule is fixed in advance here and every seed is printed.

## Soundness / protocol checks

{chk_md}
### Reproducibility against the DESIGN sec.1 reference table

Regression rows compare the **best of three seeds** (the canonical
`C.train_best` selection) against the reference `test` column; classification
rows compare the **seed-0** held-out accuracy, which is the canonical rule for
those cases. The annulus `pwl` reference sits at `G=4`, outside this sweep's
`G` grid, so it is listed as not measured rather than compared.

{ref_md}
## Reading the table

- On the {len(reg)} regression tasks the tuned degree-1 arm costs a median
  **x{med:.2f}** in held-out RMSE against the cubic arm on 3-seed means
  (x{med_min:.2f} if both arms use their best seed). The extremes are
  `{best['task']}` at x{best['ratio_mean']:.2f} and `{worst['task']}` at
  x{worst['ratio_mean']:.2f}.
- On the {len(cls)} classification tasks the cost in held-out accuracy is
  {', '.join(f"`{h['task']}` {h['delta_acc_pts']:+.2f} pp" for h in cls)}
  (positive = cubic ahead), on 3-seed means.
- **Tuning matters.** The tuned `G` is
  {', '.join(f"{g} on {n} task(s)" for g, n in gcount.items() if n)}: it is
  {'the same value on every task' if sum(1 for n in gcount.values() if n) == 1 else 'not one value across the board'},
  which is why the sweep is reported rather than one fixed grid. Panel (b) shows
  where the extra cells stop buying accuracy.
- **The gap is not a capacity gap.** The tuned `pwl` nets carry x{min(par):.2f}-
  x{max(par):.2f} the cubic parameter count (mean x{float(np.mean(par)):.2f}):
  {sum(1 for p in par if p > 1.0)} of {len(par)} are the larger model and
  {len(matched)} are **exactly parameter-matched**
  ({', '.join('`' + h['task'] + '`' for h in matched) or 'none'} -- a degree-1
  net at `G=8` has the same coefficient count as a degree-3 net at `G=5` plus its
  base weights). On those like-for-like rows the cubic arm wins
  {sum(1 for h in matched if _cubic_ahead(h))} of {len(matched)}
  ({', '.join('`' + h['task'] + '`' for h in matched if not _cubic_ahead(h)) or 'no'}
  {'goes the other way' if sum(1 for h in matched if not _cubic_ahead(h)) == 1 else 'go the other way'}),
  so the gap is not explained by capacity. What the degree-1 arm buys is
  exactness: `mode="exact"` runs on it, and on the cubic arm it raises.
- **Where the pwl arm wins.** Regression:
  {', '.join(f"`{h['task']}` (x{h['ratio_mean']:.2f})" for h in reg if h['ratio_mean'] < 1.0) or 'none on 3-seed means'};
  classification:
  {', '.join(f"`{h['task']}` ({-h['delta_acc_pts']:+.2f} pp)" for h in cls if h['delta_acc_pts'] < 0) or 'none on 3-seed means'}.
  A lower-degree model on a finer grid is not uniformly worse, and the table
  says so rather than reporting only the average.
- The seed spread above is the honest counterweight: quoting only the best seed
  (the `cost (best seed)` column) makes the verifiable arm look
  {'better' if med_min < med else 'worse'} than the mean column, and both
  columns are printed so neither can be quoted alone.

## Figures

`results/figures/f_price_of_verifiability.pdf` / `.png`

- **(a)** grouped bars, one group per task: cubic (baseline 1) against the tuned
  `pwl` arm, plotted as the **relative degradation** `pwl / cubic` on the
  held-out score so tasks with different units share one axis; the raw held-out
  value (raw RMSE, or accuracy for `cls`) is printed on every bar and the tuned
  `G` inside the `pwl` bar.
- **(b)** held-out score vs `G` for the `pwl` arm, one line per task, each
  normalised to its own cubic baseline = 1, with **all three per-seed points
  scattered** at every `G` so the spread is visible and not only the mean.
  Tasks whose cubic baseline is exactly 0 have no defined ratio and are named in
  the panel title instead of being plotted.

## Wall clock and determinism

{meta['n_fits']} fits, {meta['wall_secs'] / 60:.1f} min total against a 27-min
budget ({meta['n_failures']} failures). All figures and tables re-render from
`results/{ID}.json` with `--render-only`, which measures nothing. Every RNG is
seeded by a literal (seeds {{0,1,2}}; the data seeds live in `common.py`), and
S3 above re-runs two fits to confirm bit-identical scores; the only fields that
change between runs are the timing fields and `meta.written`.
"""
    C.write_md(ID, txt)
    return figs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown and figures from the JSON cache")
    args = ap.parse_args()
    payload = C.read_rows(ID) if args.render_only else measure()
    figs = render(payload)
    n_fail = sum(1 for c in payload["meta"]["checks"] if not c["passed"])
    wrote = [f"results/{ID}.md"] + figs
    if not args.render_only:          # --render-only reads the cache, never writes it
        wrote.insert(0, f"results/{ID}.json")
    print("wrote " + ", ".join(wrote))
    print(f"checks: {len(payload['meta']['checks']) - n_fail}/"
          f"{len(payload['meta']['checks'])} pass")
    if n_fail:
        for c in payload["meta"]["checks"]:
            if not c["passed"]:
                print(f"  FAIL {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
