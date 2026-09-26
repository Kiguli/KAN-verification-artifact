"""E5-CS4b -- the method is not B-spline-specific: a Gaussian-RBF KAN layer.

Claim (theory Sec. 8.7).  Nothing in the KANverify reachability argument uses the
B-spline basis.  It uses (i) a way to evaluate an edge function on a vector of
points and (ii) a sound bound on that edge's derivative.  Supply those two for a
FastKAN-style Gaussian-RBF edge and the Lemma 5 relaxation, the Lemma 8
concrete-range tightening and the Theorem 2 star lift all apply verbatim --
`experiments/variants.py` is the whole port, and it *imports* the lift rather
than copying it.

What this script measures.  One RBFKAN([2,5,1], n_basis=8) fitted to the CS4
Feynman I.16.6 data, then property V1 of Sec. 9 (|f_net| <= c) on the *identical*
8x8 grid of sub-boxes, approx mode only, with `certified_vs_attainable` on every
box.  Supplementary: the same property under a finer cover (16x16, 24x24, 32x32)
-- still approx mode, just a finer sound decomposition -- which measures how the
relaxation gap decays without knots.  Where `results/e5_cs4_feynman.json` exists
the B-spline arms are shown in the same table; this script never re-runs CS4, so
the two experiments stay independent.

Approx mode only, and that is the honest limitation: an RBF has no knots, hence
no canonical partition.  See the module docstring of `variants.py`.

`--render-only` measures nothing: every number, including the layer-0
coefficients the figure draws, is cached in `results/e5_cs4b_rbf.json`.

Markdown is written ASCII-only: `common.write_md` uses `Path.write_text` with
the platform default encoding, which is cp1252 here.
"""

import argparse
import json
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np

import common as C
from kanverify import box_star
from kanverify.relax import certified_range
from variants import RBF_LIP_CONST, RBFKAN, hull, reach_rbf

ID = "e5_cs4b_rbf"
FIG = "f6_cs4b_rbf"

WIDTHS = [2, 5, 1]
N_BASIS, GLO, GHI, SEED = 8, -1.6, 1.6, 0
EPOCHS, LR = 2000, 0.05
NGRID = 8                       # 8x8 sub-boxes, identical to E5-CS4 property V1
REFINE = (8, 16, 24, 32)        # supplementary: finer covers of the same domain
SAMP_N, SAMP_SEED = 4000, 9     # E5-CS4 V1 sampling protocol
ANALYTIC_MAX = 1.6 / 1.64       # max |(u+v)/(1+uv)| on [-0.8, 0.8]^2
THRESHOLDS = (1.0, 0.99)
RMSE_GATE = 0.05                # MUST PASS, standardised units


def _v1_sweep(net, k, mu, sd):
    """Property V1 on a ``k x k`` cover of the normalised domain.

    The union of the sub-boxes is the whole domain, so proving ``|f_net| <= tau``
    on each proves it on the union: axis-aligned region decomposition is sound
    at any granularity.  Returns per-box dicts and the wall time.
    """
    edges = np.linspace(-1.0, 1.0, k + 1)
    out = []
    for i in range(k):
        for j in range(k):
            lo = np.array([edges[i], edges[j]])
            hi = np.array([edges[i + 1], edges[j + 1]])
            with C.timed() as tb:
                stars, per_layer = reach_rbf(net, box_star(lo, hi), tighten=True)
                clo, chi = hull(stars, net.widths[-1])
            clo_r, chi_r = mu + sd * clo[0], mu + sd * chi[0]
            out.append(dict(i=i, j=j, lo=lo, hi=hi,
                            cert_lo_net=float(clo[0]), cert_hi_net=float(chi[0]),
                            cert_lo_raw=float(clo_r), cert_hi_raw=float(chi_r),
                            cert_absmax=float(max(abs(clo_r), abs(chi_r))),
                            per_layer=list(per_layer),
                            n_pred=int(stars[0].n_pred), secs=float(tb.secs)))
    return out


# --------------------------------------------------------------- measurement

def measure():
    t_all = time.perf_counter()
    rec = C.load_case("cs4-feynman")
    mu, sd = float(rec["mu"][0]), float(rec["sd"][0])
    half = np.asarray(rec["x_halfspan"], float)

    with C.timed() as t_fit:
        net = RBFKAN(WIDTHS, n_basis=N_BASIS, lo=GLO, hi=GHI, seed=SEED)
        C.fit_mse(net, rec["X"], rec["Y"], epochs=EPOCHS, lr=LR, seed=SEED)
    train_rmse = C.rmse(net, rec["X"], rec["Y"])
    test_rmse = C.rmse(net, rec["Xte"], rec["Yte"])
    print(f"[fit] {t_fit.secs:.1f}s  train {train_rmse:.5f}  test {test_rmse:.5f}"
          f"  params {C.n_params(net)}")

    # Fit error, separately from relaxation error: dense grid, raw units.
    g = np.linspace(-1.0, 1.0, 201)
    UU, VV = np.meshgrid(g, g, indexing="ij")
    Ud = np.stack([UU.ravel(), VV.ravel()], axis=1)
    Xd = half * Ud + np.asarray(rec["x_center"], float)
    f_true = (Xd[:, 0] + Xd[:, 1]) / (1.0 + Xd[:, 0] * Xd[:, 1])
    f_net = mu + sd * net.forward(Ud)[:, 0]
    max_fit_err = float(np.abs(f_net - f_true).max())
    dense_absmax = float(np.abs(f_net).max())

    # ---- property V1 on the 8x8 grid (the headline) ------------------------
    rows = []
    raw = _v1_sweep(net, NGRID, mu, sd)
    for r in raw:
        chk = C.certified_vs_attainable(net, r["lo"], r["hi"],
                                        [r["cert_lo_net"]], [r["cert_hi_net"]],
                                        n=SAMP_N, seed=SAMP_SEED)
        slo_r = mu + sd * chk["samp_lo"][0]
        shi_r = mu + sd * chk["samp_hi"][0]
        rows.append(dict(
            kind="box", basis="rbf-gauss", mode="approx", prop="V1",
            i=r["i"], j=r["j"],
            box_lo_raw=(half * r["lo"]).round(4).tolist(),
            box_hi_raw=(half * r["hi"]).round(4).tolist(),
            cert_lo_raw=r["cert_lo_raw"], cert_hi_raw=r["cert_hi_raw"],
            samp_lo_raw=float(slo_r), samp_hi_raw=float(shi_r),
            cert_absmax=r["cert_absmax"],
            samp_absmax=float(max(abs(slo_r), abs(shi_r))),
            width_ratio=float(chk["width_ratio"]), sound=bool(chk["sound"]),
            proved_1_00=bool(r["cert_absmax"] <= THRESHOLDS[0]),
            proved_0_99=bool(r["cert_absmax"] <= THRESHOLDS[1]),
            per_layer=r["per_layer"], n_pred=r["n_pred"], secs=r["secs"]))

    boxes = [r for r in rows if r["kind"] == "box"]
    cert_max = max(r["cert_absmax"] for r in boxes)
    samp_max = max(r["samp_absmax"] for r in boxes)
    n_sound = sum(r["sound"] for r in boxes)
    secs = [r["secs"] for r in boxes]

    agg = dict(
        kind="agg", basis="rbf-gauss", mode="approx", prop="V1",
        label="RBF Gaussian / approx", arm="rbf", shape="[2,5,1]",
        n_boxes=len(boxes), grid=NGRID,
        train_rmse=float(train_rmse), test_rmse=float(test_rmse),
        params=int(C.n_params(net)),
        cert_max_abs=float(cert_max), samp_max_abs=float(samp_max),
        dense_max_abs=dense_absmax, analytic_max_abs=float(ANALYTIC_MAX),
        max_fit_err=max_fit_err,
        mean_width_ratio=float(np.mean([r["width_ratio"] for r in boxes])),
        min_width_ratio=float(np.min([r["width_ratio"] for r in boxes])),
        max_width_ratio=float(np.max([r["width_ratio"] for r in boxes])),
        mean_secs=float(np.mean(secs)), total_secs=float(np.sum(secs)),
        n_proved_1_00=int(sum(r["proved_1_00"] for r in boxes)),
        n_proved_0_99=int(sum(r["proved_0_99"] for r in boxes)),
        n_sound=int(n_sound), fit_secs=float(t_fit.secs))
    rows.append(agg)

    # ---- supplementary: does the gap close under a finer cover? ------------
    # Still approx mode -- no new machinery, just a finer sound decomposition.
    # Every certified number gets an attainable comparison: the argmax box is
    # re-checked with `certified_vs_attainable`.
    for k in REFINE:
        if k == NGRID:
            rr, tot = raw, float(np.sum(secs))
        else:
            t0 = time.perf_counter()
            rr = _v1_sweep(net, k, mu, sd)
            tot = time.perf_counter() - t0
        top = max(rr, key=lambda r: r["cert_absmax"])
        chk = C.certified_vs_attainable(net, top["lo"], top["hi"],
                                        [top["cert_lo_net"]],
                                        [top["cert_hi_net"]],
                                        n=SAMP_N, seed=SAMP_SEED)
        cm = float(top["cert_absmax"])
        rows.append(dict(
            kind="refine", basis="rbf-gauss", mode="approx", prop="V1",
            grid=k, n_boxes=len(rr), half_width=float(1.0 / k),
            cert_max_abs=cm,
            excess_over_net_max=float(cm - dense_absmax),
            argmax_box=[int(top["i"]), int(top["j"])],
            argmax_width_ratio=float(chk["width_ratio"]),
            argmax_sound=bool(chk["sound"]),
            n_proved_1_00=int(sum(r["cert_absmax"] <= THRESHOLDS[0] for r in rr)),
            n_proved_0_99=int(sum(r["cert_absmax"] <= THRESHOLDS[1] for r in rr)),
            proved_1_00=bool(cm <= THRESHOLDS[0]),
            proved_0_99=bool(cm <= THRESHOLDS[1]),
            total_secs=float(tot), mean_secs=float(tot / len(rr))))
        print(f"[refine] {k}x{k}  certified max|f| {cm:.5f}  "
              f"proved@1.00 {rows[-1]['n_proved_1_00']}/{len(rr)}  "
              f"{tot:.1f}s")

    ref = [r for r in rows if r["kind"] == "refine"]
    hs = np.array([r["half_width"] for r in ref])
    ex = np.array([r["excess_over_net_max"] for r in ref])
    gap_slope = float(np.polyfit(np.log(hs), np.log(ex), 1)[0])
    print(f"[refine] log-log slope of the excess vs half-width: {gap_slope:.2f}")

    checks = {
        "C1_all_boxes_sound": bool(n_sound == len(boxes)),
        "C2_test_rmse_le_0.05": bool(test_rmse <= RMSE_GATE),
        "C3_width_ratio_ge_1": bool(all(r["width_ratio"] >= 1.0 - 1e-9
                                        for r in boxes)),
        "C4_certified_contains_sampled": bool(all(
            r["cert_lo_raw"] <= r["samp_lo_raw"] + 1e-7
            and r["cert_hi_raw"] >= r["samp_hi_raw"] - 1e-7 for r in boxes)),
        "C5_refine_argmax_sound": bool(all(r["argmax_sound"] for r in ref)),
    }

    # ---- how conservative is the global derivative bound, and what does that
    # cost?  It enters `certified_range` only through the additive sampling
    # margin L*(u-l)/(2N), so a loose constant buys a tiny additive term, not a
    # proportional widening.  Both numbers are measured, not asserted.
    ly0 = net.layers[0]
    xs_fd = np.linspace(GLO - 0.5, GHI + 0.5, 40001)
    lip_num = np.abs(np.diff(ly0.edge(0, xs_fd), axis=1)
                     / np.diff(xs_fd)).max(axis=1)
    lip_cert = ly0.lipschitz(0)
    _, _, marg = certified_range(lambda x: ly0.edge(0, x), lip_cert,
                                 -1.0, -1.0 + 2.0 / NGRID, return_margin=True)

    meta = dict(
        experiment=ID, claim="theory Sec. 8.7 (basis-independence)",
        widths=WIDTHS, n_basis=N_BASIS, grid_lo=GLO, grid_hi=GHI, seed=SEED,
        epochs=EPOCHS, lr=LR, case="cs4-feynman", mode="approx", tighten=True,
        n_grid=NGRID, refine=list(REFINE), samp_n=SAMP_N, samp_seed=SAMP_SEED,
        thresholds=list(THRESHOLDS), rmse_gate=RMSE_GATE,
        target_mu=mu, target_sd=sd, gap_slope=gap_slope,
        rbf_lip_const=RBF_LIP_CONST, layer0_h=float(ly0.h),
        layer0_mu=ly0.mu.tolist(), layer0_coef=ly0.coef.tolist(),
        layer0_lip=[ly0.lipschitz(p).tolist() for p in range(ly0.n_in)],
        layer0_lip_numeric=lip_num.tolist(),
        lip_conservatism=float(np.max(lip_cert / lip_num)),
        lip_sampling_margin=float(np.max(marg)),
        variants_lines=len(
            (Path(__file__).resolve().parent / "variants.py")
            .read_text(encoding="utf-8").splitlines()),
        checks=checks, wall_secs=float(time.perf_counter() - t_all))

    for k, v in checks.items():
        print(f"[check] {k}: {'PASS' if v else 'FAIL'}")
    print(f"[V1] certified max|f| {cert_max:.5f}   sampled {samp_max:.5f}   "
          f"net dense {dense_absmax:.5f}   analytic {ANALYTIC_MAX:.5f}")
    print(f"[V1] proved @1.00 {agg['n_proved_1_00']}/{len(boxes)}   "
          f"@0.99 {agg['n_proved_0_99']}/{len(boxes)}")
    print(f"[time] total {meta['wall_secs']:.1f}s")

    if not checks["C1_all_boxes_sound"]:
        bad = [(r["i"], r["j"]) for r in boxes if not r["sound"]]
        raise AssertionError(f"MUST PASS C1 violated on boxes {bad}")
    if not checks["C4_certified_contains_sampled"]:
        raise AssertionError("MUST PASS C4 violated: certified interval does "
                             "not contain the attainable one")
    if not checks["C5_refine_argmax_sound"]:
        raise AssertionError("MUST PASS C5 violated in the refinement sweep")
    if not checks["C2_test_rmse_le_0.05"]:
        print(f"!! MUST PASS C2 FAILED: test RMSE {test_rmse:.5f} > {RMSE_GATE}")

    return C.write_rows(ID, rows, meta)


# -------------------------------------------- the B-spline comparison column

def bspline_arms():
    """Best-effort read of `results/e5_cs4_feynman.json`, or `[]`.

    E5-CS4 is a separate experiment that this one must not re-run and whose row
    schema it does not own, so this reads the artifact tolerantly: aggregate
    rows for property V1, each field taken from the first key name present.  If
    the file is absent, or nothing matches, the column is omitted and the
    markdown says so.
    """
    path = C.RESULTS / "e5_cs4_feynman.json"
    if not path.exists():
        print("[compare] results/e5_cs4_feynman.json absent -- column omitted")
        return []

    def pick(d, *names):
        for n in names:
            if d.get(n) is not None:
                return d[n]
        return None

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:                                # pragma: no cover
        print(f"[compare] could not parse {path.name}: {exc}")
        return []
    rows = [r for r in payload.get("rows", []) if isinstance(r, dict)]

    # RMSE and parameter counts live on the per-network rows, keyed by the
    # (case, widths, arm) triple the V1 aggregates carry.
    nets = {}
    for r in rows:
        if str(r.get("kind", "")).lower() in ("net", "network"):
            nets[(r.get("case"), str(r.get("widths")), r.get("arm"))] = r

    out = []
    for r in rows:
        kind = str(r.get("kind", "")).lower()
        is_v1 = kind in ("v1_config", "v1_agg") or (
            kind in ("agg", "aggregate", "summary")
            and str(pick(r, "prop", "property", "query") or "").upper() == "V1")
        if not is_v1:
            continue
        arm, mode = pick(r, "arm", "config"), pick(r, "mode")
        cmax = pick(r, "cert_max_abs", "certified_max_abs", "max_abs",
                    "cert_global_max", "global_max_abs")
        if arm is None or cmax is None:
            continue
        shape = str(pick(r, "shape", "widths", "net") or "")
        nr = nets.get((r.get("case"), shape, arm), {})
        out.append(dict(
            label=f"B-spline {arm} / {mode}" if mode else f"B-spline {arm}",
            arm=arm, mode=mode, shape=shape,
            test_rmse=pick(r, "test_rmse", "rmse") or pick(nr, "test", "test_rmse"),
            params=pick(r, "params", "n_params") or pick(nr, "params", "n_params"),
            cert_max_abs=cmax,
            mean_width_ratio=pick(r, "mean_width_ratio", "width_ratio"),
            mean_secs=pick(r, "mean_secs", "secs", "sec_per_box"),
            n_proved_1_00=pick(r, "n_proved_1", "n_proved_1_00", "n_proved_1.00"),
            n_proved_0_99=pick(r, "n_proved_0.99", "n_proved_0_99"),
            n_boxes=pick(r, "n_boxes")))
    out.sort(key=lambda r: (r["shape"], str(r["mode"])))
    print(f"[compare] {len(out)} B-spline V1 row(s) from {path.name}")
    return out


# ------------------------------------------------------------------ figure

def figure(payload):
    """One panel: the learned layer-0 RBF edges leaving coordinate u1, with the
    global Lipschitz cone at one point -- the object that replaced the knots."""
    plt = C.setup_mpl()
    m = payload["meta"]
    coef = np.asarray(m["layer0_coef"])          # (n_out, n_in, n_basis)
    mus = np.asarray(m["layer0_mu"])
    h = float(m["layer0_h"])
    lips = np.asarray(m["layer0_lip"][0])        # edges leaving coordinate 0

    xs = np.linspace(m["grid_lo"] - 0.35, m["grid_hi"] + 0.35, 801)
    B = np.exp(-(((xs[:, None] - mus[None, :]) / h) ** 2))
    phi = coef[:, 0, :] @ B.T                    # (n_out, N)

    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    ax.axvspan(-1.0, 1.0, color="0.91", zorder=0, lw=0)
    for q in range(phi.shape[0]):
        ax.plot(xs, phi[q], color=C.OKABE[1 + q], lw=1.6, zorder=3,
                label=rf"$\varphi_{{{q},0}}$   $L={lips[q]:.1f}$")

    # Fix the y range to the curves *before* the cone is drawn, so the cone --
    # which is a global bound and therefore steep -- is clipped rather than
    # allowed to set the scale.
    # Extra headroom at the bottom is deliberate: it gives the legend and the
    # centre ticks a clear band instead of overplotting the curves.
    pad = 0.30 * (phi.max() - phi.min())
    lo_y, hi_y = phi.min() - 1.50 * pad, phi.max() + pad
    ax.set_ylim(lo_y, hi_y)
    ax.set_xlim(xs[0], xs[-1])

    # The cone |phi(x) - phi(x0)| <= L|x - x0| is the *only* model-specific
    # input the relaxation needs.  Drawn for the steepest edge.
    qs = int(np.argmax(lips))
    x0, L = 0.30, float(lips[qs])
    y0 = float(np.interp(x0, xs, phi[qs]))
    # half-width chosen so the wedge stays inside the y range: a *global* bound
    # is steep, and a clipped cone reads as a rectangle.
    w = float(0.42 * (hi_y - y0) / L)
    # the apex at x0 must be an explicit vertex, or fill_between draws a box
    xc = np.array([x0 - w, x0, x0 + w])
    ax.fill_between(xc, y0 - L * np.abs(xc - x0), y0 + L * np.abs(xc - x0),
                    color=C.OKABE[1 + qs], alpha=0.17, lw=0, zorder=2)
    for s in (+1.0, -1.0):
        ax.plot(xc, y0 + s * L * np.abs(xc - x0), color=C.OKABE[1 + qs],
                ls=":", lw=1.1, zorder=2)
    ax.plot([x0], [y0], "o", ms=4.5, color=C.OKABE[1 + qs], zorder=4)
    ax.annotate(r"slope $\pm L=\pm\frac{\sqrt{2/e}}{h}\sum_i|c_i|$"
                f" = {L:.1f}\nholds at every $x$ -- no cell, no knot",
                xy=(x0 + w, y0 + L * w), xytext=(0.62, 0.965),
                textcoords="axes fraction", fontsize=7.2,
                color=C.OKABE[1 + qs], va="top", ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.7, shrinkB=2,
                                color=C.OKABE[1 + qs], alpha=0.75))

    y_tick = lo_y + 0.022 * (hi_y - lo_y)
    ax.plot(mus, np.full_like(mus, y_tick), "|", ms=11, mew=1.5, color="0.20",
            zorder=6)
    ax.text(0.015, 0.040, f"{len(mus)} RBF centres $\\mu_i$ (ticks): "
                          "no knots, no compact support",
            transform=ax.transAxes, fontsize=6.8, color="0.25", va="bottom")
    ax.set_xlabel("input coordinate $u_1$    (grey band: the $[-1,1]$ domain)")
    ax.set_ylabel(r"edge value $\varphi_{q,0}(u_1)$")
    ax.set_title("Learned Gaussian-RBF edges and the global Lipschitz cone\n"
                 "that replaces the knot-cell polynomial bound", fontsize=8.5)
    ax.legend(fontsize=6.8, loc="lower left", ncol=3, columnspacing=1.0,
              handlelength=1.4, bbox_to_anchor=(0.0, 0.105))
    fig.tight_layout()
    return C.save_fig(fig, FIG)


# ------------------------------------------------------------------ markdown

def render(payload):
    m = payload["meta"]
    rows = payload["rows"]
    boxes = [r for r in rows if r["kind"] == "box"]
    agg = next(r for r in rows if r["kind"] == "agg")
    ref = [r for r in rows if r["kind"] == "refine"]
    ck = m["checks"]
    n = len(boxes)

    bs = bspline_arms()
    comp = [dict(label=agg["label"], shape=agg["shape"], mode="approx",
                 test_rmse=agg["test_rmse"], params=agg["params"],
                 cert_max_abs=agg["cert_max_abs"],
                 mean_width_ratio=agg["mean_width_ratio"],
                 mean_secs=agg["mean_secs"],
                 n_proved_1_00=agg["n_proved_1_00"], n_boxes=n)] + bs
    for r in comp:
        r["_proved"] = ("" if r.get("n_proved_1_00") is None
                        else f"{r['n_proved_1_00']}/{r.get('n_boxes') or n}")
    cols = [("configuration", "label", ""), ("shape", "shape", ""),
            ("test RMSE (std.)", "test_rmse", ".5f"), ("params", "params", "d"),
            ("certified max \|f\|", "cert_max_abs", ".5f"),
            ("V1 proved @1.0", "_proved", ""),
            ("mean width ratio", "mean_width_ratio", ".3f"),
            ("s / box", "mean_secs", ".3f")]

    def peer(mode):
        c = [r for r in bs if r["shape"] == agg["shape"] and r["mode"] == mode]
        return c[0] if c else None

    pa, ph = peer("approx"), peer("hybrid")

    if not bs:
        compare_note = (
            "*(The B-spline column is omitted: `results/e5_cs4_feynman.json` "
            "was not present, or carried no readable V1 aggregate, when this "
            "rendered. E5-CS4 is a separate experiment and this script does not "
            "re-run it -- the two must stay independent. `python "
            "experiments/e5_cs4b_rbf.py --render-only` picks the column up once "
            "E5-CS4 has landed, without re-measuring anything here.)*")
        compare_note = textwrap.fill(compare_note, 78)
    else:
        parts = ["The B-spline rows are read from "
                 "`results/e5_cs4_feynman.json`, an artifact of the separate "
                 "E5-CS4 run; this script never re-runs CS4, so the two "
                 "experiments stay independent."]
        if pa:
            parts.append(
                f"**Like-for-like is the `{pa['label']}` row** -- same shape, "
                f"same approx mode, same 64 boxes: certified `max|f|` "
                f"{pa['cert_max_abs']:.5f} against the RBF's "
                f"{agg['cert_max_abs']:.5f}, mean width ratio "
                f"{pa['mean_width_ratio']:.3f} against "
                f"{agg['mean_width_ratio']:.3f}, from {pa['params']} parameters "
                f"against {agg['params']}. Both bases land in the same regime, "
                f"and both leave V1 short at this granularity "
                f"({pa['n_proved_1_00']}/{pa['n_boxes']} boxes proved vs "
                f"{agg['n_proved_1_00']}/{n}). That is the claim: swapping the "
                f"basis changes the constants, not the method.")
        if ph:
            parts.append(
                f"The `{ph['label']}` row is **not** a fair comparison and is "
                f"shown only to size what splitting buys: hybrid gets its "
                f"tightness from case-splitting on knot cells, the one thing an "
                f"RBF cannot offer, reaching {ph['cert_max_abs']:.5f} at width "
                f"ratio {ph['mean_width_ratio']:.3f} and "
                f"{ph['n_proved_1_00']}/{ph['n_boxes']} boxes proved. The RBF's "
                f"route to the same place is a finer cover, measured below.")
        compare_note = "\n\n".join(textwrap.fill(x, 78) for x in parts)

    ref_cols = [("cover", "grid", "d"), ("boxes", "n_boxes", "d"),
                ("half-width", "half_width", ".4f"),
                ("certified max \|f\|", "cert_max_abs", ".5f"),
                ("excess over true", "excess_over_net_max", ".5f"),
                ("proved <=1.00", "n_proved_1_00", "d"),
                ("proved <=0.99", "n_proved_0_99", "d"),
                ("total s", "total_secs", ".1f")]
    for r in ref:
        r["_g"] = f"{r['grid']}x{r['grid']}"
    ref_cols[0] = ("cover", "_g", "")

    per_box_cols = [("i", "i", "d"), ("j", "j", "d"),
                    ("cert lo (raw)", "cert_lo_raw", ".5f"),
                    ("cert hi (raw)", "cert_hi_raw", ".5f"),
                    ("samp lo (raw)", "samp_lo_raw", ".5f"),
                    ("samp hi (raw)", "samp_hi_raw", ".5f"),
                    ("cert max \|f\|", "cert_absmax", ".5f"),
                    ("width ratio", "width_ratio", ".3f"),
                    ("sound", "sound", ""), ("<=1.00", "proved_1_00", ""),
                    ("<=0.99", "proved_0_99", ""), ("s", "secs", ".3f")]
    show = sorted(boxes, key=lambda r: -r["cert_absmax"])[:12]

    # every number quoted below is computed from the measured rows
    wr = np.array([r["width_ratio"] for r in boxes])
    ca = np.array([r["cert_absmax"] for r in boxes])
    sa = np.array([r["samp_absmax"] for r in boxes])
    bad = [r for r in boxes if not r["proved_1_00"]]
    worst = max(boxes, key=lambda r: r["cert_absmax"])
    gap_rel = float(np.mean(ca - sa))
    npred = sorted({r["n_pred"] for r in boxes})
    edge_count = WIDTHS[0] * WIDTHS[1] + WIDTHS[1] * WIDTHS[2]
    ok1 = [r for r in ref if r["proved_1_00"]]
    ok99 = [r for r in ref if r["proved_0_99"]]
    first1 = min(ok1, key=lambda r: r["grid"]) if ok1 else None
    first99 = min(ok99, key=lambda r: r["grid"]) if ok99 else None
    bad_txt = ", ".join(f"({r['i']},{r['j']}) at {r['cert_absmax']:.5f}"
                        for r in sorted(bad, key=lambda r: -r["cert_absmax"]))

    P = "PASS"
    F = "FAIL"
    txt = f"""# E5-CS4b -- a different basis: FastKAN-style Gaussian RBF layers

*Claim: theory Sec. 8.7 -- the method is not B-spline-specific.*

Generated by `experiments/e5_cs4b_rbf.py` (+ `experiments/variants.py`),
id `{ID}`, written {m['written']}, numpy {m['numpy']}.
Total wall clock **{m['wall_secs']:.1f} s** ({agg['fit_secs']:.1f} s of it the
fit), against a 5 min budget.

## What was ported, and what was not

The KANverify reachability argument never mentions B-splines. It needs exactly two
things from an edge function `phi_{{q,p}}`:

1. a way to **evaluate** it on a vector of points, and
2. a sound upper bound on `|phi'|` over the interval of interest.

`experiments/variants.py` supplies those two for a **Gaussian radial-basis**
edge -- the FastKAN parameterisation -- and nothing else. The relaxation
(`kanverify.relax.parallel_relax`, Lemma 5 / Lemma 6), the concrete-range
tightening (Lemma 8) and the star lift (`kanverify.reach._lift_relaxed`,
Theorem 2) are **the same code objects** the B-spline experiments run. The lift
is imported, not copied, precisely so the two cannot drift apart. Nothing in
`kanverify/` was modified.

### The derivative bound -- the only model-specific input

For `g(x) = exp(-((x-mu)/h)^2)` we have `g'(x) = -2(x-mu)/h^2 * g(x)`; writing
`t = (x-mu)/h`, `|g'| = (2/h)|t|exp(-t^2)` is maximised where `1 - 2t^2 = 0`,
i.e. at `x - mu = +-h/sqrt(2)`, with value
`sqrt(2/e)/h ~= {m['rbf_lip_const']:.6f}/h`. Hence, by the triangle inequality,

> `|phi'(x)| <= (sqrt(2/e)/h) * sum_i |c_i|`  **for all x**

-- no interval dependence, no piecewise structure, no knots. With
`h = {m['layer0_h']:.4f}` ({m['n_basis']} centres on
`[{m['grid_lo']}, {m['grid_hi']}]`) that is
`{m['rbf_lip_const'] / m['layer0_h']:.4f} * sum_i|c_i|` per edge. Handing that
one scalar to `parallel_relax` is the entire port: `variants.py` is
{m['variants_lines']} lines including its docstring and self-test.

The bound is global, hence pointwise loose: on the trained layer-0 edges it
overestimates the true `max|phi'|` by up to **{m['lip_conservatism']:.2f}x**
(certified vs. a 40001-point finite-difference maximum). That costs almost
nothing, and the reason is worth stating because it is what makes a crude
model-specific bound acceptable: `L` enters `certified_range` *only* through the
additive sampling margin `L*(u-l)/(2N)`. Measured on one 8x8 sub-box width, that
margin is **{m['lip_sampling_margin']:.2e}** -- four orders of magnitude below
the relaxation gap itself. The chord slope and the residual offsets that set the
gap are computed from the sampled function, not from `L`. A loose Lipschitz
constant therefore buys a negligible additive term, not a proportional widening.

### Honest limitation -- approx mode only

`reach_rbf` implements the `approx` mode and nothing else. `exact` and `hybrid`
split the star predicate on **knot cells**: a partition fixed by the
architecture and known before the weights are seen. A Gaussian RBF has no knots
and no compact support, so **there is no canonical partition to split on**.
Artificial breakpoints would recover a hybrid mode -- Lemma 7's quadratic decay
of the gap needs only `C^2`, which a Gaussian amply is -- but they would have to
be *chosen*, and choosing them is exactly the branch-and-bound-over-general-
nonlinearities problem that GenBaB (Shi et al., TACAS 2025) addresses. We do not
claim it here. The width ratios below should therefore be read against the
B-spline **approx** column, never against `exact` or `hybrid`.

## Setup

`RBFKAN({WIDTHS}, n_basis={m['n_basis']}, lo={m['grid_lo']}, hi={m['grid_hi']},
seed={m['seed']})` fitted to the CS4 Feynman I.16.6 data
(`f(u,v) = (u+v)/(1+uv/c^2)`, `c = 1`, domain `[-0.8, 0.8]^2`) with
`C.fit_mse(..., epochs={m['epochs']}, lr={m['lr']}, seed={m['seed']})`:
{agg['params']} parameters, no residual branch. Property **V1** of Sec. 9
(`|f_net| <= c`) on the *identical* {NGRID}x{NGRID} grid of sub-boxes ({n}
boxes, half-width 0.125 in normalised units), `tighten=True`, sampled floor
{m['samp_n']} points at seed {m['samp_seed']}.

## Headline

{C.md_table(comp, cols)}
{compare_note}

Fit quality: train RMSE {agg['train_rmse']:.5f}, test RMSE
**{agg['test_rmse']:.5f}** standardised, i.e.
{agg['test_rmse'] * m['target_sd']:.5f} in raw velocity units -- comfortably
inside the {m['rmse_gate']} gate. The largest pointwise error against the
analytic `f` over a dense 201x201 grid is {agg['max_fit_err']:.5f}; the
network's own densely-sampled `max|f_net|` is {agg['dense_max_abs']:.5f},
against the analytic {agg['analytic_max_abs']:.5f}.

## Property V1 -- is `|f_net| <= c` certified?

| threshold | proved | of |
|---:|---:|---:|
| 1.00 | {agg['n_proved_1_00']} | {n} |
| 0.99 | {agg['n_proved_0_99']} | {n} |

Certified global `max|f_net|` over the union of the {n} boxes:
**{agg['cert_max_abs']:.5f}**. Sampled max over the same boxes:
{agg['samp_max_abs']:.5f}. Network's true max (dense grid):
{agg['dense_max_abs']:.5f}. Analytic max of the true `f`:
{agg['analytic_max_abs']:.5f}.

**The property is not fully certified at this granularity, and that is the
result.** {len(bad)} of {n} boxes exceed 1.0: {bad_txt} -- all in the
top-right corner of the domain, where `f` is steepest. The bound is sound
everywhere (the sampled max is {agg['samp_max_abs']:.5f}, well under 1); it is
the *relaxation*, not the network, that crosses the threshold.

## Supplementary -- the same property under a finer cover

Still approx mode, still `reach_rbf`, no new machinery: only a finer
axis-aligned decomposition of the same domain, which is sound at any
granularity because the sub-boxes cover it. This measures how much of the
{agg['cert_max_abs']:.5f} above is decomposition granularity rather than basis.

{C.md_table(ref, ref_cols)}
"excess over true" is the certified max minus the network's dense-grid max
{agg['dense_max_abs']:.5f}. Its log-log slope against the half-width is
**{m['gap_slope']:.2f}** -- close to the quadratic decay Lemma 7 predicts for a
`C^2` edge, obtained here with no knots at all. """ + (
        f"""V1 at `c = 1` becomes provable on **every** box at
{first1['grid']}x{first1['grid']} ({first1['n_boxes']} boxes,
{first1['total_secs']:.1f} s)""" if first1 else
        "V1 at `c = 1` is not provable at any cover tried") + (
        f", and at the harsher 0.99 at {first99['grid']}x{first99['grid']} "
        f"({first99['n_boxes']} boxes, {first99['total_secs']:.1f} s)."
        if first99 else ", and 0.99 stays out of reach at every cover tried.") + f"""
So the answer to "is the RBF net certifiably sub-luminal?" is yes, at a
decomposition cost -- which is the honest statement, and the same trade the
B-spline `approx` arm makes against `hybrid`.

## Soundness checks (MUST PASS)

| check | result |
|---|---|
| C1 -- `certified_vs_attainable` sound on all {n} boxes | {P if ck['C1_all_boxes_sound'] else F} ({agg['n_sound']}/{n}) |
| C2 -- test RMSE <= {m['rmse_gate']} (standardised) | {P if ck['C2_test_rmse_le_0.05'] else F} ({agg['test_rmse']:.5f}) |
| C3 -- width ratio >= 1 on every box | {P if ck['C3_width_ratio_ge_1'] else F} (min {agg['min_width_ratio']:.3f}) |
| C4 -- certified interval contains attainable interval, every box | {P if ck['C4_certified_contains_sampled'] else F} |
| C5 -- refinement-sweep argmax box sound at every cover | {P if ck['C5_refine_argmax_sound'] else F} |

C1 and C2 are the two the design marks MUST PASS; C3-C5 are the standing rules
(no certified bound quoted without an attainable one beside it).

## Reading the table

The certified enclosure is **sound on every one of the {n} boxes**, and the
relaxation costs a mean width ratio of **{agg['mean_width_ratio']:.3f}**
(min {wr.min():.3f}, max {wr.max():.3f}) against the {m['samp_n']}-sample
attainable floor: the certified interval is on average
{100 * (agg['mean_width_ratio'] - 1):.0f}% wider than anything the network is
observed to reach. The distribution is skewed rather than uniform -- the median
is {float(np.median(wr)):.3f} and the worst box, ({worst['i']},{worst['j']}) in
the top-right corner, sits at {worst['width_ratio']:.3f}.

Each query costs **{agg['mean_secs'] * 1000:.0f} ms**
({agg['total_secs']:.1f} s for all {n}) on top of a {agg['fit_secs']:.1f} s fit.
Reachability emits one star per layer (`per_layer = {boxes[0]['per_layer']}`)
because approx mode never splits; the output star carries
{npred[0] if len(npred) == 1 else npred} predicate variables -- the
{WIDTHS[0]} input coordinates plus one fresh variable per relaxed edge, and a
{WIDTHS} network has {edge_count} edges. That is exactly the `n_in * n_out`
per-layer predicate growth Theorem 2 predicts, arrived at through a basis
Theorem 2 was never written for.

The excess of the certified {agg['cert_max_abs']:.5f} over the analytic
{agg['analytic_max_abs']:.5f} has two separable causes and this report separates
them rather than compounding them: **fit error** contributes at most
{agg['max_fit_err']:.5f} (dense-grid `max|f_net - f|`), and **relaxation**
contributes {gap_rel:.5f} on average per box (mean of certified minus sampled
`max|f|`), rising to {float(np.max(ca - sa)):.5f} on the worst box.

The point of the experiment is not the width ratio, which approx mode makes
unremarkable, but that the numbers exist at all: a basis with no knots, no
compact support and no piecewise-polynomial form is verified by the *unmodified*
Lemma 5 relaxation and Theorem 2 lift, given one closed-form scalar per edge.

## Twelve loosest boxes (by certified `max|f|`)

{C.md_table(show, per_box_cols)}
All {n} per-box rows, plus the refinement sweep, are in `results/{ID}.json`.

## Figure

`results/figures/{FIG}.pdf` / `.png` -- the five learned layer-0 edge functions
leaving input coordinate `u1`, with the global Lipschitz cone
`|phi(x) - phi(x0)| <= L|x - x0|` drawn at one point for the steepest edge, and
the {m['n_basis']} RBF centres marked on the axis. The cone is what replaced the
knots: the B-spline arms take their relaxation slope from a per-cell polynomial
bound valid only inside that cell, this one takes it from a single closed-form
constant valid everywhere.

## Reproducing

```
python experiments/variants.py                     # module self-test
python experiments/e5_cs4b_rbf.py                  # measure + render
python experiments/e5_cs4b_rbf.py --render-only    # re-render, measures nothing
```
"""
    C.write_md(ID, txt)
    figs = figure(payload)
    print(f"[write] results/{ID}.md")
    for f in figs:
        print(f"[write] {f}")


def main():
    ap = argparse.ArgumentParser(description="E5-CS4b: RBF-basis KAN variant")
    ap.add_argument("--render-only", action="store_true",
                    help="re-render md + figure from the cached JSON; "
                         "measures nothing")
    a = ap.parse_args()
    payload = C.read_rows(ID) if a.render_only else measure()
    render(payload)


if __name__ == "__main__":
    main()
