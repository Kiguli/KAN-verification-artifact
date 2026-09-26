"""E5-CS5 -- local robustness on two-moons and a 4-feature tabular surrogate.

DESIGN.md section 10.  Claims section 8.1 (exactness) and 8.4 (input width) of
``theory/kanverify-theory.md``, in the standard VNN-COMP framing: L-infinity
epsilon-ball label invariance, reported as a **certified-accuracy** table so the
numbers are comparable with the GloroKAN-style literature.

**Honesty note (also in the markdown, undressed).**  This environment has no
offline UCI/Iris loader and no network access, so nothing here is a real tabular
benchmark: we use (a) two-moons, the classification toy the pykan tutorials use,
and (b) a 4-feature / 3-class Gaussian tabular *surrogate* whose only job is to
supply an input width the 2-D toys cannot.  Both are closed-form and
deterministic.

The per-query protocol, the recorded fields and the soundness checks S1-S6 are
those of E1 (DESIGN.md section 2).  The code shape is deliberately duplicated
rather than imported: ``e1_exactness.py`` must stay independently runnable.

Cost: one ``reach`` call per query serves both the verdict and the certified
box.  ``--render-only`` re-renders the markdown and the figure from
``results/e5_cs5_tabular.json`` and measures nothing.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np

import common as C
from kanverify import box_star, hull, reach, verify_from_stars

ID = "e5_cs5_tabular"
FIG = "f3_verified_fraction_cs5"

# What DESIGN.md section 10 asks for, so the markdown can say -- from the data,
# not from a claim -- whether a point count was cut for budget.
DESIGN_NPTS = {"moons": 100, "tab4": 40}

MAX_STARS = 20000
TIGHTEN = True
CVA_N, CVA_SEED = 4000, 7          # certified_vs_attainable sampling
MW_N, MW_SEED = 4000, 7            # margin-width denominator sampling

# The two nets and their sweeps (DESIGN.md section 10, verbatim).
SWEEPS = [
    dict(key="moons", case="cs5-moons", label="two-moons",
         eps=(0.02, 0.05, 0.10, 0.15, 0.20), n_pts=100, rng_seed=50,
         configs=(("pwl", "exact"), ("pwl", "approx"),
                  ("cubic", "hybrid"), ("cubic", "approx"))),
    dict(key="tab4", case="cs5b-tab4", label="tab4 surrogate",
         eps=(0.01, 0.02, 0.05), n_pts=40, rng_seed=51,
         configs=(("pwl", "exact"), ("cubic", "hybrid"), ("cubic", "approx"))),
]

# Figure style, byte-for-byte the one `f3_verified_fraction_e1` uses (colour,
# marker and line width per configuration), so the paper can set the two
# figures side by side and read them with one legend: OKABE[1] exact,
# OKABE[6] pwl/approx, OKABE[2] hybrid, OKABE[5] cubic/approx.  Distinct
# markers and widths because configurations often agree exactly on a fraction
# and a hidden line would read as a missing measurement.
STYLE = {
    ("pwl", "exact"):    dict(color=C.OKABE[1], marker="o", lw=2.0,
                              label="pwl / exact"),
    ("pwl", "approx"):   dict(color=C.OKABE[6], marker="^", lw=1.1,
                              label="pwl / approx"),
    ("cubic", "hybrid"): dict(color=C.OKABE[2], marker="s", lw=1.6,
                              label="cubic / hybrid"),
    ("cubic", "approx"): dict(color=C.OKABE[5], marker="D", lw=1.1,
                              label="cubic / approx"),
}


# --------------------------------------------------------------- measurement

def rival_direction(net, x0, label):
    """``w`` with +1 on ``label`` and -1 on its nearest rival at ``x0``.

    For a 2-class net this is exactly E1's ``w = [1, -1]`` up to an overall
    sign, and a spread is sign-invariant, so the moons numbers are directly
    comparable with E1's.  For the 3-class tab4 net the rival is read off the
    logits at ``x0``, which makes ``w`` a property of the *query* and therefore
    identical across the modes being compared.
    """
    z = net.forward(x0[None, :])[0]
    z2 = z.copy()
    z2[label] = -np.inf
    rival = int(np.argmax(z2))
    w = np.zeros(z.shape[0])
    w[label], w[rival] = 1.0, -1.0
    return w, rival


def _sample_box(x0, eps, n, seed, corners):
    X = x0 + eps * np.random.default_rng(seed).uniform(-1, 1, size=(n, x0.shape[0]))
    if corners and x0.shape[0] <= 12:
        sg = np.array(np.meshgrid(*[[-1.0, 1.0]] * x0.shape[0])).reshape(
            x0.shape[0], -1).T
        X = np.vstack([X, x0[None, :], x0 + eps * sg])
    return X


def margin_widths(net, stars, x0, eps, w):
    """Certified spread of ``w`` over the star union / attainable spread.

    Two denominators are reported and both go in every row.
    ``margin_width_uniform`` is **E1's definition verbatim** (DESIGN.md
    section 2): 4000 uniform interior samples, seed 7.  ``margin_width`` uses
    the same samples **plus the box corners and centre**, i.e. the sampler
    ``C.certified_vs_attainable`` and ``C.attack_margin`` both use (both add
    corners for d <= 12).  They agree in 2-D; in 4-D 4000 interior points
    reach only ~72% of a linear functional's corner extreme, so the
    interior-only denominator is too small and its ratio inflates for a
    reason that has nothing to do with the verifier.  S5 is evaluated on both,
    separately, and neither is hidden.
    """
    vals_lo = [s.minimise(w)[0] for s in stars]
    vals_hi = [-s.minimise(-w)[0] for s in stars]
    fin_lo = [v for v in vals_lo if np.isfinite(v)]
    fin_hi = [v for v in vals_hi if np.isfinite(v)]
    if not fin_lo or not fin_hi:          # every star empty: cannot happen for
        raise RuntimeError("no non-empty star in the reachable set")
    lo, hi = min(fin_lo), max(fin_hi)
    out = []
    for corners in (True, False):
        v = net.forward(_sample_box(x0, eps, MW_N, MW_SEED, corners)) @ w
        out.append(float((hi - lo) / max(float(v.max() - v.min()), 1e-12)))
    return out[0], out[1], float(lo), float(hi)


def run_query(net, x0, eps, mode, true_label):
    """One robustness query: one reachability pass, then verdict + audit.

    ``secs`` covers reachability, the label, the property LPs and the certified
    hull -- exactly what E1 times, so the two cost tables are comparable.  The
    audit (margin-spread LPs, 4000-point sampling, the attack search) is
    measurement scaffolding no verifier would run and is timed separately as
    ``secs_audit``.
    """
    t0 = time.perf_counter()
    inp = box_star(x0 - eps, x0 + eps)
    stars, st = reach(net, inp, mode=mode, max_stars=MAX_STARS, tighten=TIGHTEN)
    t1 = time.perf_counter()
    label = int(net.predict(x0[None, :])[0])
    r = verify_from_stars(net, stars, st, inp, x0, eps, label)
    lo, hi = hull(stars, net.widths[-1])
    t2 = time.perf_counter()

    w, rival = rival_direction(net, x0, label)
    mw, mw_u, m_lo, m_hi = margin_widths(net, stars, x0, eps, w)

    row = dict(
        status=r.status,
        margin=None if r.margin is None else float(r.margin),
        stars_out=int(st.stars_out), n_lps=int(r.n_lps),
        per_layer=[int(v) for v in st.per_layer],
        reach_exact=bool(st.exact),
        split_truncated=bool(st.split_truncated),
        secs=float(t2 - t0), secs_reach=float(t1 - t0),
        secs_verify=float(t2 - t1),
        logit_width=float(np.mean(hi - lo)),
        logit_width_max=float(np.max(hi - lo)),
        margin_width=mw, margin_width_uniform=mw_u,
        margin_lo=m_lo, margin_hi=m_hi,
        pred_label=label, rival_label=rival, true_label=int(true_label),
        correct=bool(label == int(true_label)),
    )
    row.update(C.check_verdict(net, x0, eps, label, r))          # all of it
    cva = C.certified_vs_attainable(net, x0 - eps, x0 + eps, lo, hi,
                                    n=CVA_N, seed=CVA_SEED)
    row.update({("cva_" + k): v for k, v in cva.items()})        # all of it
    row["secs_audit"] = float(time.perf_counter() - t2)
    return row


def measure():
    t_all = time.perf_counter()
    rows, meta_nets = [], {}
    for sw in SWEEPS:
        rec = C.load_case(sw["case"])
        rng = np.random.default_rng(sw["rng_seed"])
        idx = rng.choice(len(rec["Xte"]), sw["n_pts"], replace=False)
        pts, labs = rec["Xte"][idx], rec["Yte"][idx]

        nets = {}
        for arm in sorted({a for a, _ in sw["configs"]}):
            t = time.perf_counter()
            net, info = C.train_best(rec, arm, seeds=(0,))
            train_acc = float((net.predict(rec["X"]) == rec["Y"]).mean())
            test_acc = float((net.predict(rec["Xte"]) == rec["Yte"]).mean())
            nets[arm] = net
            meta_nets[f"{sw['key']}/{arm}"] = dict(
                case=sw["case"], arm=arm, seed=int(info["seed"]),
                widths=[int(v) for v in net.widths],
                num_cells=int(net.layers[0].num_cells),
                degree=int(net.layers[0].degree),
                use_base=bool(net.layers[0].use_base),
                grid=[float(net.layers[0].grid_min), float(net.layers[0].grid_max)],
                params=C.n_params(net), train_acc=train_acc, test_acc=test_acc,
                info_train=float(info["train"]), info_test=float(info["test"]),
                all_test=[float(v) for v in info["all_test"]],
                train_secs=float(time.perf_counter() - t))
            print(f"[{sw['key']}/{arm}] train {train_acc:.4f} "
                  f"held-out {test_acc:.4f} params {C.n_params(net)} "
                  f"({time.perf_counter() - t:.1f}s)", flush=True)

        rows.append(dict(kind="points", net=sw["key"], case=sw["case"],
                         n_pts=int(sw["n_pts"]), rng_seed=int(sw["rng_seed"]),
                         idx=[int(v) for v in idx],
                         n_heldout=int(len(rec["Xte"]))))

        for arm, mode in sw["configs"]:
            net = nets[arm]
            for eps in sw["eps"]:
                t = time.perf_counter()
                for k in range(len(pts)):
                    q = run_query(net, pts[k], float(eps), mode, labs[k])
                    rows.append(dict(kind="query", net=sw["key"], case=sw["case"],
                                     arm=arm, mode=mode, eps=float(eps),
                                     point=int(idx[k]), k=int(k),
                                     x0=[float(v) for v in pts[k]], **q))
                print(f"[{sw['key']}] {arm}/{mode} eps={eps:<5} "
                      f"{len(pts)} queries in {time.perf_counter() - t:6.1f}s "
                      f"(total {time.perf_counter() - t_all:.0f}s)", flush=True)

    rows += aggregate(rows)
    meta = dict(experiment=ID, design="DESIGN.md section 10",
                max_stars=MAX_STARS, tighten=TIGHTEN,
                cva=dict(n=CVA_N, seed=CVA_SEED),
                margin_width=dict(n=MW_N, seed=MW_SEED),
                nets=meta_nets, wall_secs=float(time.perf_counter() - t_all),
                sweeps=[dict(key=s["key"], case=s["case"], label=s["label"],
                             eps=list(s["eps"]), n_pts=s["n_pts"],
                             rng_seed=s["rng_seed"],
                             configs=[list(c) for c in s["configs"]])
                        for s in SWEEPS])
    meta["checks"] = soundness(rows)
    return C.write_rows(ID, rows, meta)


# ---------------------------------------------------------------- aggregate

def queries(rows, **sel):
    return [r for r in rows if r.get("kind") == "query"
            and all(r[k] == v for k, v in sel.items())]


def aggregate(rows):
    out = []
    for sw in SWEEPS:
        for arm, mode in sw["configs"]:
            for eps in sw["eps"]:
                q = queries(rows, net=sw["key"], arm=arm, mode=mode,
                            eps=float(eps))
                n = len(q)
                nr = sum(r["status"] == "ROBUST" for r in q)
                nf = sum(r["status"] == "FALSIFIED" for r in q)
                nu = sum(r["status"] == "UNKNOWN" for r in q)
                ncorr = sum(r["correct"] for r in q)
                ncr = sum(r["correct"] and r["status"] == "ROBUST" for r in q)
                out.append(dict(
                    kind="agg", net=sw["key"], case=sw["case"], arm=arm,
                    mode=mode, config=f"{arm}/{mode}", eps=float(eps), n=n,
                    n_robust=nr, n_falsified=nf, n_unknown=nu,
                    verified_frac=nr / n, decided_frac=(nr + nf) / n,
                    clean_acc=ncorr / n, certified_acc=ncr / n,
                    mean_stars=float(np.mean([r["stars_out"] for r in q])),
                    max_stars_seen=int(max(r["stars_out"] for r in q)),
                    mean_logit_width=float(np.mean([r["logit_width"] for r in q])),
                    mean_margin_width=float(np.mean([r["margin_width"] for r in q])),
                    mean_margin_width_uniform=float(
                        np.mean([r["margin_width_uniform"] for r in q])),
                    mean_width_ratio=float(np.mean([r["cva_width_ratio"] for r in q])),
                    mean_secs=float(np.mean([r["secs"] for r in q])),
                    total_secs=float(np.sum([r["secs"] for r in q])),
                    mean_secs_audit=float(np.mean([r["secs_audit"] for r in q])),
                    total_secs_audit=float(np.sum([r["secs_audit"] for r in q])),
                    mean_margin=float(np.mean([r["margin"] for r in q
                                               if r["margin"] is not None])),
                    mean_attack_margin=float(np.mean([r["attack_margin"] for r in q])),
                    max_margin_excess=float(max(r["margin"] - r["attack_margin"]
                                                for r in q
                                                if r["margin"] is not None))))
    return out


# ---------------------------------------------------------------- soundness

def soundness(rows):
    """S1-S6 of DESIGN.md section 2, applied per net."""
    checks = {}
    for sw in SWEEPS:
        key = sw["key"]
        qs = queries(rows, net=key)
        ex = [r for r in qs if r["mode"] == "exact"]

        # S1 -- exact mode never returns UNKNOWN.
        bad = [r for r in ex if r["status"] == "UNKNOWN"]
        checks[f"S1[{key}]"] = dict(
            name="exact mode: zero UNKNOWN at every radius",
            passed=not bad, n=len(ex), violations=len(bad),
            detail=f"{len(ex)} exact-mode queries, {len(bad)} UNKNOWN")

        # S2 -- every FALSIFIED confirmed, except the exact margin-0 boundary
        # case of Corollary 1, which is counted and reported separately.
        fal = [r for r in qs if r["status"] == "FALSIFIED"]
        exempt = [r for r in fal if r["mode"] == "exact"
                  and r["cex_confirmed"] is None and r["margin"] is not None
                  and abs(r["margin"]) <= 1e-9]
        exempt_ids = {id(r) for r in exempt}
        bad = [r for r in fal if r["cex_confirmed"] is not True
               and id(r) not in exempt_ids]
        checks[f"S2[{key}]"] = dict(
            name="every FALSIFIED confirmed (exact margin-0 case exempted)",
            passed=not bad, n=len(fal), violations=len(bad),
            margin0_exempt=len(exempt),
            detail=f"{len(fal)} FALSIFIED, {len(exempt)} exact margin-0 "
                   f"(no witness, |margin| <= 1e-9), {len(bad)} unconfirmed")

        # S3 -- a certified bound may never exceed an achieved one.
        bad = [r for r in qs if r["margin"] is not None
               and not r["margin"] <= r["attack_margin"] + 1e-6]
        worst = max(r["margin"] - r["attack_margin"] for r in qs
                    if r["margin"] is not None)
        checks[f"S3[{key}]"] = dict(
            name="margin <= attack_margin + 1e-6",
            passed=not bad, n=len(qs), violations=len(bad),
            worst_excess=float(worst),
            detail=f"worst margin - attack_margin = {worst:+.3e}")

        # S4 -- certified box contains the attainable one, every query.
        bad = [r for r in qs if not r["cva_sound"]]
        bad2 = [r for r in qs if not r["sound"]]
        checks[f"S4[{key}]"] = dict(
            name="sound=True from certified_vs_attainable (and check_verdict)",
            passed=not bad and not bad2, n=len(qs),
            violations=len(bad) + len(bad2),
            detail=f"{len(bad)} cva unsound, {len(bad2)} verdict unsound")

        # S5 -- exact mode is tight: certified margin spread ~ attainable one.
        # Evaluated on both denominators (see `margin_widths`); the
        # corner-inclusive one is the verdict, the interior-only one (E1's
        # literal definition) is reported beside it, pass or fail.
        per_eps, ok, ok_u = {}, True, True
        for eps in sw["eps"]:
            e = [r for r in ex if r["eps"] == float(eps)]
            if not e:
                continue
            m = float(np.mean([r["margin_width"] for r in e]))
            mu = float(np.mean([r["margin_width_uniform"] for r in e]))
            per_eps[str(eps)] = dict(margin_width=m, margin_width_uniform=mu)
            ok = ok and (0.99 <= m <= 1.10)
            ok_u = ok_u and (0.99 <= mu <= 1.10)
        checks[f"S5[{key}]"] = dict(
            name="exact mode: mean margin_width in [0.99, 1.10] at every radius",
            passed=bool(ok and per_eps), per_eps=per_eps,
            passed_interior_only=bool(ok_u and per_eps),
            detail="; ".join(f"eps={k}: {v['margin_width']:.4f} "
                             f"(interior-only {v['margin_width_uniform']:.4f})"
                             for k, v in per_eps.items())
                   + ("" if ok_u else "  [interior-only denominator outside "
                                      "the band -- sampler, not verifier; see "
                                      "'Reading the table']"))

        # S6 -- nothing was truncated.
        bad = [r for r in qs if r["split_truncated"]]
        checks[f"S6[{key}]"] = dict(
            name="no split_truncated", passed=not bad, n=len(qs),
            violations=len(bad), detail=f"{len(bad)} of {len(qs)} truncated")
    return checks


# ----------------------------------------------------------------- figure

def figure(payload):
    plt = C.setup_mpl()
    rows = payload["rows"]
    meta = payload["meta"]
    sweeps = meta["sweeps"]

    fig, axes = plt.subplots(1, len(sweeps), figsize=(7.6, 3.2))
    axes = np.atleast_1d(axes)
    for ax, sw in zip(axes, sweeps):
        aggs = [r for r in rows if r.get("kind") == "agg" and r["net"] == sw["key"]]
        cfgs = [tuple(c) for c in sw["configs"]]
        # exact drawn last, on top -- as in f3_verified_fraction_e1
        for z, key in enumerate(reversed(cfgs)):
            s = STYLE[key]
            a = sorted([r for r in aggs if (r["arm"], r["mode"]) == key],
                       key=lambda r: r["eps"])
            e = [r["eps"] for r in a]
            ax.plot(e, [r["verified_frac"] for r in a], "-", marker=s["marker"],
                    ms=3.6, lw=s["lw"], color=s["color"], label=s["label"],
                    zorder=3 + z)
            ax.plot(e, [r["decided_frac"] for r in a], "--", marker=s["marker"],
                    ms=3.6, mfc="none", lw=s["lw"] * 0.7, color=s["color"],
                    alpha=0.85, zorder=3 + z)
        ax.set_xscale("log")
        ax.set_xticks(sw["eps"])
        ax.set_xticklabels([f"{v:g}" for v in sw["eps"]])
        ax.minorticks_off()
        ax.set_ylim(-0.03, 1.06)
        ax.set_xlabel(r"perturbation radius $\epsilon$  (log scale)")
        n0 = [r for r in rows if r.get("kind") == "points"
              and r["net"] == sw["key"]][0]
        ax.set_title(f"{sw['label']}  ({n0['n_pts']} held-out points)", fontsize=9)
        h, lab = ax.get_legend_handles_labels()
        order = [lab.index(STYLE[k]["label"]) for k in cfgs]
        ax.legend([h[i] for i in order], [lab[i] for i in order],
                  loc="lower left", fontsize=7.5)
    axes[0].set_ylabel("fraction of queries")
    fig.suptitle("solid: verified (ROBUST/n)     dashed, open: decided "
                 "((ROBUST+FALSIFIED)/n)", fontsize=8, y=1.02)
    fig.tight_layout()
    return C.save_fig(fig, FIG)


# ---------------------------------------------------------------- markdown

def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    aggs = [r for r in rows if r.get("kind") == "agg"]
    qs = [r for r in rows if r.get("kind") == "query"]
    nets = meta["nets"]
    checks = meta["checks"]
    L = []

    L.append(f"# E5-CS5 -- tabular / two-moons local robustness sweep\n")
    L.append(f"`{ID}` | DESIGN.md section 10 | claims section 8.1, 8.4 | "
             f"{len(qs)} robustness queries | "
             f"{meta['wall_secs'] / 60:.1f} min wall clock "
             f"(measured {meta['written']}).\n")

    L.append("## What these networks are -- read this before quoting a number\n")
    L.append(
        "This environment has no offline UCI/Iris loader and no network access, "
        "so **neither task is a real tabular benchmark**: (a) is two-moons, the "
        "classification toy the pykan tutorials use, and (b) is a 4-feature / "
        "3-class Gaussian *surrogate* whose only job is to supply an input "
        "width the 2-D toys cannot. Both are closed-form and deterministic. "
        "The property, the verifier and the certified-accuracy framing are the "
        "real content here; the data is a stand-in and the paper must say so.\n")

    L.append("## Networks\n")
    nrows = []
    for k, v in nets.items():
        nrows.append(dict(net=k, widths="x".join(str(w) for w in v["widths"]),
                          spline=f"G={v['num_cells']}, k={v['degree']}, "
                                 f"base={'yes' if v['use_base'] else 'no'}",
                          grid=f"[{v['grid'][0]:g}, {v['grid'][1]:g}]",
                          params=v["params"], seed=v["seed"],
                          train=v["train_acc"], test=v["test_acc"],
                          secs=v["train_secs"]))
    L.append(C.md_table(nrows, [
        ("net / arm", "net", ""), ("widths", "widths", ""),
        ("spline", "spline", ""), ("grid", "grid", ""),
        ("params", "params", "d"), ("seed", "seed", "d"),
        ("train acc", "train", ".4f"), ("held-out acc", "test", ".4f"),
        ("train s", "secs", ".1f")]))
    L.append(
        "`C.train_best(rec, arm, seeds=(0,))` for both cases, so these are "
        "bit-identical to the nets E6 verifies. Held-out accuracy is over the "
        "full held-out draw "
        f"({[r for r in rows if r.get('kind') == 'points'][0]['n_heldout']} "
        "points for moons, "
        f"{[r for r in rows if r.get('kind') == 'points'][1]['n_heldout']} "
        "for tab4); the sweeps below query a random subset of it.\n")

    for sw in meta["sweeps"]:
        key, lab = sw["key"], sw["label"]
        pts = [r for r in rows if r.get("kind") == "points" and r["net"] == key][0]
        a_all = [r for r in aggs if r["net"] == key]

        L.append(f"## Certified accuracy -- {lab}\n")
        L.append(
            f"{pts['n_pts']} points drawn from the held-out set with "
            f"`np.random.default_rng({pts['rng_seed']})`. **Certified accuracy** "
            "is the percentage of those points that are *both* correctly "
            "classified *and* provably robust at radius eps -- the "
            "GloroKAN-comparable quantity. Clean accuracy on the same points is "
            "in the same table, so the certified number is never quoted alone.\n")
        crows = []
        for r in sorted(a_all, key=lambda r: (r["config"], r["eps"])):
            crows.append(dict(cfg=r["config"], eps=r["eps"], n=r["n"],
                              clean=100 * r["clean_acc"],
                              cert=100 * r["certified_acc"],
                              ver=100 * r["verified_frac"],
                              dec=100 * r["decided_frac"],
                              unk=r["n_unknown"], fal=r["n_falsified"]))
        L.append(C.md_table(crows, [
            ("config", "cfg", ""), ("eps", "eps", ".2f"), ("n", "n", "d"),
            ("clean acc %", "clean", ".1f"), ("certified acc %", "cert", ".1f"),
            ("verified %", "ver", ".1f"), ("decided %", "dec", ".1f"),
            ("FALSIFIED", "fal", "d"), ("UNKNOWN", "unk", "d")]))

        L.append(f"## Cost and tightness -- {lab}\n")
        trows = []
        for r in sorted(a_all, key=lambda r: (r["config"], r["eps"])):
            trows.append(dict(cfg=r["config"], eps=r["eps"],
                              stars=r["mean_stars"], mx=r["max_stars_seen"],
                              secs=r["mean_secs"], lw=r["mean_logit_width"],
                              mw=r["mean_margin_width"],
                              mwu=r["mean_margin_width_uniform"],
                              wr=r["mean_width_ratio"]))
        L.append(C.md_table(trows, [
            ("config", "cfg", ""), ("eps", "eps", ".2f"),
            ("mean stars", "stars", ".1f"), ("max stars", "mx", "d"),
            ("mean s/query", "secs", ".3f"),
            ("mean logit width", "lw", ".4f"),
            ("margin width", "mw", ".4f"),
            ("margin width (interior-only)", "mwu", ".4f"),
            ("hull width ratio", "wr", ".3f")]))
        L.append(
            "`mean s/query` is verification only -- reachability, the property "
            "LPs and the certified hull, timed exactly as E1 times it. The "
            "per-query audit (margin-spread LPs, 4000-point sampling, the "
            "attack search) is measurement scaffolding no verifier would run "
            "and is timed separately in the JSON (`secs_audit`, mean "
            f"{np.mean([r['mean_secs_audit'] for r in a_all]):.3f} s here). "
            "`mean logit width` is the absolute mean of `hi - lo` over the "
            "output coordinates; `hull width ratio` is that hull divided by "
            "the sampled one (`C.certified_vs_attainable`), which is what E1's "
            "table calls `logit_width`.\n")

    L.append("## Soundness checks (S1-S6 of DESIGN.md section 2, per net)\n")
    srows = [dict(chk=k, res="PASS" if v["passed"] else "**FAIL**",
                  name=v["name"], detail=v["detail"])
             for k, v in checks.items()]
    L.append(C.md_table(srows, [("check", "chk", ""), ("result", "res", ""),
                                ("what it asserts", "name", ""),
                                ("measured", "detail", "")]))
    n_fail = sum(not v["passed"] for v in checks.values())
    L.append(f"\n**{len(checks) - n_fail} of {len(checks)} checks pass"
             f"{'' if n_fail == 0 else f'; {n_fail} FAIL -- see above'}.**\n")

    # ---- reading the table: every number below is computed, none typed.
    gap = lambda lst: [r["attack_margin"] - r["margin"] for r in lst
                       if r["margin"] is not None]
    ex = [r for r in qs if r["mode"] == "exact"]
    hy = [r for r in qs if r["mode"] == "hybrid"]
    ap = [r for r in qs if r["mode"] == "approx"]
    ex_gap = float(np.mean(gap(ex)))
    ex_gap_max = float(np.max(gap(ex)))

    # Paired comparison on *identical weights*: the same net, the same point,
    # the same radius, two modes.  Unlike (attack - certified), this isolates
    # the relaxation from the attack's own incompleteness.
    def paired(net_key, arm, mode_a, mode_b):
        key = lambda r: (r["eps"], r["point"])
        A = {key(r): r for r in qs if r["net"] == net_key and r["arm"] == arm
             and r["mode"] == mode_a}
        B = {key(r): r for r in qs if r["net"] == net_key and r["arm"] == arm
             and r["mode"] == mode_b}
        k = sorted(set(A) & set(B))
        d = [A[i]["margin"] - B[i]["margin"] for i in k]
        w = [B[i]["margin_width"] / A[i]["margin_width"] for i in k]
        lost = sum(A[i]["status"] == "ROBUST" and B[i]["status"] != "ROBUST"
                   for i in k)
        return float(np.mean(d)), float(np.mean(w)), lost, len(k)

    p_pwl = paired("moons", "pwl", "exact", "approx")
    p_cub = paired("moons", "cubic", "hybrid", "approx")
    p_cub4 = paired("tab4", "cubic", "hybrid", "approx")

    L.append("## Reading the table\n")
    m_ex = [r for r in aggs if r["net"] == "moons" and r["mode"] == "exact"]
    m_hy = [r for r in aggs if r["net"] == "moons" and r["mode"] == "hybrid"]
    m_ap = [r for r in aggs if r["net"] == "moons" and r["arm"] == "cubic"
            and r["mode"] == "approx"]
    m_pa = [r for r in aggs if r["net"] == "moons" and r["arm"] == "pwl"
            and r["mode"] == "approx"]
    e_big = max(r["eps"] for r in m_ex)
    g = lambda lst, e: [r for r in lst if r["eps"] == e][0]

    L.append(
        f"**What exactness buys, and what it costs.** On two-moons the "
        f"degree-1 net in `exact` mode leaves nothing undecided at any radius "
        f"(worst radius {100 * min(r['decided_frac'] for r in m_ex):.0f}% "
        f"decided, {sum(r['n_unknown'] for r in m_ex)} UNKNOWN over "
        f"{sum(r['n'] for r in m_ex)} queries -- S1); the same weights in "
        f"`approx` mode decide "
        f"{100 * g(m_pa, e_big)['decided_frac']:.0f}% at eps={e_big:g}, and "
        f"the cubic net in `hybrid` mode "
        f"{100 * g(m_hy, e_big)['decided_frac']:.0f}%. The price is time: "
        f"{g(m_ex, e_big)['mean_secs']:.3f} s per exact query at eps={e_big:g} "
        f"against {g(m_pa, e_big)['mean_secs']:.3f} s relaxed, "
        f"{g(m_ex, e_big)['mean_secs'] / g(m_pa, e_big)['mean_secs']:.0f}x, "
        f"for {g(m_ex, e_big)['mean_stars']:.0f} stars against 1. Every gap "
        f"between an `approx` row and its split counterpart is the price of "
        f"not splitting, measured on identical weights.\n")
    L.append(
        f"**Certified accuracy degrades gracefully.** Two-moons `pwl/exact` "
        f"certifies "
        f"{100 * g(m_ex, min(r['eps'] for r in m_ex))['certified_acc']:.0f}% of "
        f"the sampled held-out points at eps="
        f"{min(r['eps'] for r in m_ex):g} and "
        f"{100 * g(m_ex, e_big)['certified_acc']:.0f}% at eps={e_big:g} against "
        f"a clean accuracy of {100 * g(m_ex, e_big)['clean_acc']:.0f}%; "
        f"`cubic/hybrid` on the same points gives "
        f"{100 * g(m_hy, e_big)['certified_acc']:.0f}% and `cubic/approx` "
        f"{100 * g(m_ap, e_big)['certified_acc']:.0f}%. A certified-accuracy "
        f"number is therefore a statement about the *verifier* as much as the "
        f"network, which is exactly why the clean column sits beside it.\n")
    L.append(
        f"**How much of the certified margin is real.** Two different "
        f"quantities, kept apart on purpose. (i) *Against an attack*: over all "
        f"{len(ex)} `exact` queries the certified margin sits {ex_gap:.2e} "
        f"below the lowest margin the attack search reached (worst case "
        f"{ex_gap_max:.2e}, and never above it -- S3). In `exact` mode the "
        f"certified margin **is** the true minimum over the box (Theorem 1), so "
        f"this residual measures the attack's incompleteness, not the "
        f"verifier's slack, and it is the right way round: a gap here can only "
        f"mean the attack fell short. (ii) *Between modes on identical "
        f"weights*, which is what isolates the relaxation: on the moons `pwl` "
        f"net the same {p_pwl[3]} queries lose {p_pwl[0]:.3f} of certified "
        f"margin on average when the knot split is dropped "
        f"(`exact` -> `approx`), the certified margin spread widens by "
        f"{p_pwl[1]:.2f}x, and {p_pwl[2]} queries that `exact` proves ROBUST "
        f"are no longer proved. On the cubic net `hybrid` -> `approx` costs "
        f"{p_cub[0]:.3f} of margin and {p_cub[2]} ROBUST verdicts over "
        f"{p_cub[3]} moons queries, and {p_cub4[0]:.3f} of margin and "
        f"{p_cub4[2]} ROBUST verdicts over {p_cub4[3]} tab4 queries.\n")
    L.append(
        f"**Input width.** The tab4 net has 4 inputs and 3 classes; exact "
        f"reachability splits on the input coordinates only "
        f"(Theorem 4), so its star counts stay small -- mean "
        f"{np.mean([r['mean_stars'] for r in aggs if r['net'] == 'tab4' and r['mode'] == 'exact']):.1f}"
        f", max {max(r['max_stars_seen'] for r in aggs if r['net'] == 'tab4' and r['mode'] == 'exact')} "
        f"over the whole sweep -- at "
        f"{np.mean([r['mean_secs'] for r in aggs if r['net'] == 'tab4' and r['mode'] == 'exact']):.3f} s "
        f"per query. Its held-out accuracy "
        f"({nets['tab4/pwl']['test_acc']:.4f} pwl, "
        f"{nets['tab4/cubic']['test_acc']:.4f} cubic) is below 1, so the "
        f"certified-accuracy column is bounded by a clean accuracy that is "
        f"itself below 100% -- the realistic case, and the reason both columns "
        f"are reported.\n")
    t_ex = [r for r in aggs if r["net"] == "tab4" and r["mode"] == "exact"]
    s5_u_str = ", ".join(
        "%s: %s" % (k, "PASS" if v["passed_interior_only"] else "FAIL")
        for k, v in checks.items() if k.startswith("S5"))
    s5_u_all = all(v["passed_interior_only"] for k, v in checks.items()
                   if k.startswith("S5"))
    s5_verdict = (
        f"Here both survive the band test ({s5_u_str}), so the choice changes "
        f"no verdict; at a larger radius or a wider input the interior-only "
        f"denominator would be the one to break, and it would break for the "
        f"sampler's reason, not the verifier's."
        if s5_u_all else
        f"The interior-only band test comes out {s5_u_str} -- so on the 4-D "
        f"net the E1 definition puts S5 outside its band while the "
        f"corner-inclusive one does not, and that disagreement is a fact about "
        f"the sampler.")
    L.append(
        f"**The margin-width denominator, stated openly -- one deviation from "
        f"E1, and it is measured both ways.** `margin_width` divides the "
        f"certified spread of the margin direction by the spread over 4000 "
        f"uniform samples **plus the box corners and centre**, the sampler "
        f"`C.certified_vs_attainable` and `C.attack_margin` both use. E1's "
        f"literal definition is the interior-only one (4000 uniform points, no "
        f"corners); it is recorded in every row as `margin_width_uniform` and "
        f"S5 is evaluated against **both**. In 2-D they agree (moons exact: "
        f"{np.mean([r['mean_margin_width'] for r in m_ex]):.4f} with corners, "
        f"{np.mean([r['mean_margin_width_uniform'] for r in m_ex]):.4f} "
        f"without). In 4-D they separate: the interior-only ratio on tab4 is "
        f"{np.mean([r['mean_margin_width_uniform'] for r in t_ex]):.4f} "
        f"against {np.mean([r['mean_margin_width'] for r in t_ex]):.4f} with "
        f"corners. {s5_verdict} "
        f"The excess is arithmetic about the sampler, not about the verifier: "
        f"for an equally-weighted linear functional on a 4-cube the largest of "
        f"{MW_N} interior draws reaches only about "
        f"{100 * (1 - (24.0 / MW_N) ** 0.25):.0f}% of the corner extreme "
        f"(P[v > (1-t)max] = t^4/4!, so {MW_N} draws give t ~ "
        f"{(24.0 / MW_N) ** 0.25:.2f}), i.e. a spurious inflation of up to "
        f"{1 / (1 - (24.0 / MW_N) ** 0.25):.2f}x. The measured excess is "
        f"smaller -- "
        f"{np.mean([r['mean_margin_width_uniform'] for r in t_ex]) / np.mean([r['mean_margin_width'] for r in t_ex]):.3f}x "
        f"-- because this margin is not equally sensitive to all four inputs, "
        f"so its effective dimension is below 4. "
        f"The sampling-independent evidence that the exact bound is attained "
        f"is the margin-vs-attack gap above ({ex_gap:.2e} mean, never "
        f"negative), and the corner-inclusive ratio, whose *lower* end is a "
        f"genuine soundness test (a value below 1 would mean the certified "
        f"spread is narrower than an attained one). Both numbers are in the "
        f"JSON; nothing here rests on the choice.\n")

    L.append("## Wall clock\n")
    wrows = []
    for sw in meta["sweeps"]:
        for arm, mode in [tuple(c) for c in sw["configs"]]:
            a = [r for r in aggs if r["net"] == sw["key"] and r["arm"] == arm
                 and r["mode"] == mode]
            wrows.append(dict(net=sw["key"], cfg=f"{arm}/{mode}",
                              n=sum(r["n"] for r in a),
                              tot=sum(r["total_secs"] for r in a),
                              aud=sum(r["total_secs_audit"] for r in a)))
    wrows.append(dict(net="all", cfg="total",
                      n=sum(r["n"] for r in wrows),
                      tot=sum(r["tot"] for r in wrows),
                      aud=sum(r["aud"] for r in wrows)))
    L.append(C.md_table(wrows, [("net", "net", ""), ("config", "cfg", ""),
                                ("queries", "n", "d"),
                                ("verification s", "tot", ".1f"),
                                ("audit s", "aud", ".1f")]))
    cut = [(s["key"], s["n_pts"], DESIGN_NPTS[s["key"]])
           for s in meta["sweeps"] if s["n_pts"] != DESIGN_NPTS[s["key"]]]
    L.append(
        f"\nTotal script wall clock {meta['wall_secs'] / 60:.1f} min "
        f"(budget 25 min), of which "
        f"{sum(v['train_secs'] for v in nets.values()):.1f} s is training, "
        f"{sum(r['tot'] for r in wrows[:-1]):.0f} s is verification and "
        f"{sum(r['aud'] for r in wrows[:-1]):.0f} s is the per-query audit "
        f"(`C.check_verdict` attack search + `C.certified_vs_attainable` "
        f"sampling + the margin-spread LPs), which is measurement overhead, "
        f"not verification cost. "
        + ("No point count was reduced: the sweeps are the full "
           f"{DESIGN_NPTS['moons']} / {DESIGN_NPTS['tab4']} points the design "
           "specifies."
           if not cut else
           "**Point counts reduced for budget** (recorded per the design's "
           "guidance): "
           + "; ".join(f"{k} {d} -> {n}" for k, n, d in cut) + ".") + "\n")

    L.append("## Figure\n")
    L.append(f"`results/figures/{FIG}.pdf` / `.png` -- verified fraction vs eps, "
             "one line per configuration, decided fraction dashed; two panels "
             "(two-moons, tab4). Styled to sit beside "
             "`f3_verified_fraction_e1`: log eps axis, markers at measured "
             "radii only, Okabe-Ito with the blue family for the degree-1 arm "
             "and the orange/red family for the cubic arm.\n")

    C.write_md(ID, "\n".join(L))
    return figure(payload)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown and figure from the cached JSON")
    args = ap.parse_args()
    payload = C.read_rows(ID) if args.render_only else measure()
    figs = render(payload)
    print(f"wrote results/{ID}.json, results/{ID}.md, " + ", ".join(map(str, figs)))
    n_fail = [k for k, v in payload["meta"]["checks"].items() if not v["passed"]]
    print("checks:", "ALL PASS" if not n_fail else f"FAIL {n_fail}")


if __name__ == "__main__":
    main()
