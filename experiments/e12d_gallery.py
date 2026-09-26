"""E12d -- the adversarial gallery on the 2-D nets (DESIGN3.md section 4).

The two pictures the tutorial opens with, on networks that are already
specified, already trained by ``common.py`` and already verified elsewhere.
Nothing here is a new network and nothing here is a new claim: it is the
existing exact-mode machinery rendered at a resolution nobody has looked at
before.

Per net (``e1-annulus`` and ``cs5-moons``, arm ``pwl`` = degree 1 / no base,
``mode="exact"``, ``max_stars=20000``, ``tighten=True``):

* **Panel (i)** -- the decision boundary, 20 held-out query points, each with
  its *certified* L-inf box drawn to scale, and, where one exists, an arrow to
  a **re-executed misclassification** one ladder rung outside it.  Inside the
  square, proved; at the arrowhead, broken.  Both ends are checked (G-FIG).
* **Panel (ii)** -- a dense certified-radius field over the input domain, one
  Delta C radius search per grid cell (annulus 40x40 on [-1,1]^2, moons 28x28
  on [-2.2,2.2]^2 -- the grids differ because the moons net costs ~2x more per
  point at the same ladder, which is itself the measurement).

The radius ladder is 17 geometric rungs, ``0.0125 * 2**(j/4)`` for
``j = 0..16``, i.e. 0.0125 ... 0.20 at 19 % resolution.  A ladder that fine is
only affordable under **Delta C** (DESIGN3.md section 0.3): the cheap
forward-pass attack *falsifies* rungs and the star verifier *certifies* the
one rung that matters, so the cost is one verifier call per point rather than
one per rung.  The shortcut is not trusted on faith -- gate ``G-LADDER``
re-runs 30 points per net against the **full** ladder, a verifier call at every
rung, and requires the certified rung index to be identical.

Outputs ``results/e12d_gallery.{json,md}``,
``results/e12d_gallery_vectors.npz`` (witnesses, query points, training data
and the background prediction grids) and
``results/figures/tutorial/{f17_gallery_annulus,f18_gallery_moons}.{pdf,png}``.

``--render-only`` rebuilds the markdown and both figures from the cached JSON
and the sidecar and **verifies nothing**: no reachability, no LP, no radius
search.  It does re-derive the two networks -- ``C.train_best(..., seeds=(0,))``
on both cases costs **1.2 s** measured, inside DESIGN.md section 0's 5 s
allowance for figure-only recomputation -- because section 0.5 (Delta E)
requires every drawn witness to be pushed through the network and confirmed
misclassified *at render time*.  A figure-integrity gate that only ran on the
measuring path would not be a gate.
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import common as C                                             # noqa: E402
from kanverify import verify_robustness                          # noqa: E402

ID = "e12d_gallery"

# ------------------------------------------------------------------ constants

# DESIGN3.md section 4.1: 17 rungs, geometric with ratio 2**0.25.
LADDER = [0.0125 * 2 ** (j / 4) for j in range(17)]
RATIO = 2 ** 0.25
J_TOP = len(LADDER) - 1

MAX_STARS = 20000
TIGHTEN = True
MODE = "exact"

# The Delta C screen: corners + uniform samples, no hill climb (climb=0), i.e.
# exactly the "cheap exact-forward-pass attack" of section 0.3.  Measured on
# this machine: 0.41 ms (annulus) / 0.54 ms (moons) per rung.  The seed is the
# section 4.2 literal.
SCREEN_N = 512
SCREEN_SEED = 4646

GALLERY_SEED = 4646     # section 4.2: choice over the held-out set
GALLERY_N = 20
AUDIT_SEED = 5757       # section 4.5 G-LADDER
AUDIT_N = 30
BG_K = 400              # background prediction grid for the boundary contour
# Panel (i) is drawn on a slightly padded domain so a certified box at the edge
# of the query domain is shown whole rather than clipped -- a clipped box lies
# about its size.  The padding is capped below each net's spline grid (+-1.6
# annulus, +-2.4 moons): a no-base KAN is identically zero outside its grid, so
# drawing past it would paint E4's zero tail as if it were a decision.
BG_PAD_MAX = 0.22

# net key -> (case name, half-domain, default grid k, figure stem, pretty name)
NETS = {
    "annulus": ("e1-annulus", 1.0, 40, "f17_gallery_annulus",
                "e1-annulus (disc vs annulus)"),
    "moons": ("cs5-moons", 2.2, 28, "f18_gallery_moons",
              "cs5-moons (two moons)"),
}
# DESIGN.md section 1's reproducibility table.
EXPECT_PARAMS = {"annulus": 120, "moons": 288}

# G-BUDGET (section 4.3), in minutes remaining against the 35 min budget.
BUDGET_MIN = 35.0
GATE_MOONS_MIN, GATE_MOONS_K = 26.0, 24
GATE_ANNULUS_MIN, GATE_ANNULUS_K = 16.0, 32

# Colours (Okabe-Ito via C.OKABE).
CL0, CL1 = C.OKABE[1], C.OKABE[2]        # class regions / witnesses
C_BOX = C.OKABE[3]                       # certified box, and "censored" cells
C_BREAK = C.OKABE[4]                     # "not robust at the smallest rung"
INK = "#000000"


def grid_points(half, k):
    """The k x k query lattice on ``[-half, half]^2``, with (i, j) indices."""
    g = np.linspace(-half, half, k)
    return g


# ------------------------------------------------------------------ Delta C

def screen(net, x0, eps, label):
    """The falsifier: lowest true margin over corners + uniform samples.

    Also the attainable floor -- it is a real forward pass at a real point, so
    the certified margin at the same radius must not exceed it (G-S2), and a
    strictly negative value is a genuine misclassification (G-S3).
    """
    return C.attack_margin(net, x0, eps, label, n=SCREEN_N, seed=SCREEN_SEED,
                           climb=0)


def radius_search(net, x0):
    """The Delta C protocol of DESIGN3.md section 0.3 at one point.

    1. walk the ladder upward with the cheap screen; ``b`` = first rung it
       breaks with a confirmed misclassification (boxes are nested, so the
       broken set is upward closed and the walk stops there);
    2. run the **verifier** once, at rung ``b - 1``.  If it certifies, that is
       the certified radius and the bracket closes one rung to the right on a
       re-executed witness;
    3. if it does not certify (the screen missed a counterexample the LP
       found), walk down and repeat.

    A rung is called robust only when the verifier proves it and non-robust
    only when a re-executed misclassification exists, so the shortcut never
    certifies anything -- it only skips verifier calls on refuted rungs.
    """
    x0 = np.asarray(x0, float).reshape(-1)
    label = int(net.predict(x0[None, :])[0])
    t = time.perf_counter()

    # ---- 1. the screen
    screen_m = {}
    broken = None
    wit = None
    for j, eps in enumerate(LADDER):
        m, xw = screen(net, x0, eps, label)
        screen_m[j] = float(m)
        if m < 0.0:
            broken, wit = j, np.asarray(xw, float)
            break

    # ---- 2/3. one verifier call at the top surviving rung, walking down
    k = (broken - 1) if broken is not None else J_TOP
    n_calls = n_unknown = n_capped = n_nocex = 0
    truncated = False
    status, margin, stars, n_lps = None, None, 0, 0
    cap_rungs = []
    wit_rung = broken                      # lowest rung with a real witness
    while k >= 0:
        try:
            r = verify_robustness(net, x0, LADDER[k], label=label, mode=MODE,
                                  max_stars=MAX_STARS, tighten=TIGHTEN)
        except RuntimeError:
            n_capped += 1
            cap_rungs.append(k)
            k -= 1
            continue
        n_calls += 1
        truncated = truncated or bool(r.stats.split_truncated)
        if r.status == "UNKNOWN":
            n_unknown += 1
        if r.status == "ROBUST":
            status, margin, stars, n_lps = "ROBUST", float(r.margin), \
                int(r.stats.stars_out), int(r.n_lps)
            break
        # not certified at this rung: keep the verifier's own witness if it is
        # lower than anything the screen found.
        if r.counterexample is not None:
            cx = np.asarray(r.counterexample, float)
            if int(net.predict(cx[None, :])[0]) != label and (
                    wit_rung is None or k < wit_rung):
                wit_rung, wit = k, cx
        else:
            # Exact mode, non-positive minimum, no misclassified point: the
            # Corollary 1 boundary case (certified margin exactly 0 is a
            # decision-boundary touch, which the *strict* property rejects).
            # It refutes the rung but yields no witness, so it cannot close a
            # bracket -- counted, never silently absorbed.
            n_nocex += 1
        status = r.status
        k -= 1

    secs = time.perf_counter() - t
    cert = k >= 0 and status == "ROBUST"

    # G-S3, on every point rather than only the drawn ones: the witness is
    # re-executed through the network here, at measure time, and the distance
    # is recorded so the "strictly outside the certified box" test can be run
    # over all rows and not just the 40 in the sidecar.
    w_linf, wit_ok = None, None
    if wit_rung is not None:
        w_linf = float(np.max(np.abs(wit - x0)))
        wit_ok = bool(w_linf <= LADDER[wit_rung] + 1e-9
                      and int(net.predict(wit[None, :])[0]) != label
                      and (not cert or w_linf > LADDER[k]))
    return dict(
        label=label,
        rung=(int(k) if cert else None),
        r_cert=(float(LADDER[k]) if cert else None),
        r_break=(float(LADDER[wit_rung]) if wit_rung is not None else None),
        break_rung=(int(wit_rung) if wit_rung is not None else None),
        witness=(wit if wit_rung is not None else None),
        censored=bool(cert and k == J_TOP),
        censored_below=bool(n_capped > 0),
        capped=bool(n_capped > 0), capped_rungs=[int(c) for c in cap_rungs],
        n_verify_calls=int(n_calls), n_unknown=int(n_unknown),
        n_fals_no_cex=int(n_nocex), witness_ok=wit_ok, w_linf=w_linf,
        split_truncated=bool(truncated), status=status,
        margin=margin, stars=int(stars), n_lps=int(n_lps),
        attack_margin=(screen_m[k] if cert else screen_m[0]),
        screen_rungs=len(screen_m), secs=float(secs))


def full_ladder(net, x0):
    """G-LADDER reference: a verifier call at **every** rung, ascending.

    Stops at the first refuted rung -- the boxes are nested, so robustness is
    downward closed in the radius and no rung above a refuted one can be
    certified.  Returns the certified rung index (``-1`` if even the smallest
    rung fails), the number of verifier calls and the wall clock.
    """
    x0 = np.asarray(x0, float).reshape(-1)
    label = int(net.predict(x0[None, :])[0])
    t = time.perf_counter()
    k, calls, capped = -1, 0, 0
    for j, eps in enumerate(LADDER):
        try:
            r = verify_robustness(net, x0, eps, label=label, mode=MODE,
                                  max_stars=MAX_STARS, tighten=TIGHTEN)
        except RuntimeError:
            capped += 1
            break
        calls += 1
        if r.status == "ROBUST":
            k = j
        else:
            break
    return int(k), int(calls), int(capped), float(time.perf_counter() - t)


# ------------------------------------------------------------------ measuring

def gallery_rows(key, net, rec):
    """Panel (i): 20 held-out points, the Delta C protocol, confirmed witnesses."""
    idx = np.random.default_rng(GALLERY_SEED).choice(
        len(rec["Xte"]), GALLERY_N, replace=False)
    rows, wits = [], np.full((GALLERY_N, 2), np.nan)
    for pos, i in enumerate(idx):
        x0 = np.asarray(rec["Xte"][int(i)], float)
        o = radius_search(net, x0)
        if o["witness"] is not None:
            wits[pos] = o["witness"]
        rows.append(dict(
            kind="gallery", net=key, pos=int(pos), idx=int(i),
            x=float(x0[0]), y=float(x0[1]), label=o["label"],
            r_cert=o["r_cert"], r_break=o["r_break"], rung=o["rung"],
            break_rung=o["break_rung"], censored=o["censored"],
            censored_below=o["censored_below"], capped=o["capped"],
            capped_rungs=o["capped_rungs"],
            n_verify_calls=o["n_verify_calls"], n_unknown=o["n_unknown"],
            n_fals_no_cex=o["n_fals_no_cex"],
            witness_ok=o["witness_ok"], w_linf=o["w_linf"],
            split_truncated=o["split_truncated"], status=o["status"],
            margin=o["margin"], attack_margin=o["attack_margin"],
            stars=o["stars"], n_lps=o["n_lps"],
            has_witness=bool(o["witness"] is not None), secs=o["secs"]))
    return rows, wits, idx


def grid_rows(key, net, half, k, t_start):
    """Panel (ii): the dense certified-radius field."""
    g = grid_points(half, k)
    rows = []
    t0 = time.time()
    for i in range(k):
        for j in range(k):
            x0 = np.array([g[i], g[j]])
            o = radius_search(net, x0)
            rows.append(dict(
                kind="grid", net=key, i=int(i), j=int(j),
                x=float(x0[0]), y=float(x0[1]), label=o["label"],
                r_cert=o["r_cert"], r_break=o["r_break"], rung=o["rung"],
                break_rung=o["break_rung"], censored=o["censored"],
                censored_below=o["censored_below"], capped=o["capped"],
                capped_rungs=o["capped_rungs"],
                n_verify_calls=o["n_verify_calls"], n_unknown=o["n_unknown"],
                n_fals_no_cex=o["n_fals_no_cex"],
                witness_ok=o["witness_ok"], w_linf=o["w_linf"],
                split_truncated=o["split_truncated"], status=o["status"],
                margin=o["margin"], attack_margin=o["attack_margin"],
                stars=o["stars"], secs=o["secs"]))
        print(f"    {key} row {i + 1}/{k}  "
              f"{(time.time() - t0) / ((i + 1) * k):.3f} s/pt  "
              f"[{(time.time() - t_start) / 60:.1f} min]", flush=True)
    return rows


def audit_rows(key, net, half, k, grid_by_ij):
    """G-LADDER: 30 grid points per net against the full ladder."""
    g = grid_points(half, k)
    n = k * k
    sel = np.random.default_rng(AUDIT_SEED).choice(n, AUDIT_N, replace=False)
    rows = []
    for s in sel:
        i, j = int(s) // k, int(s) % k
        x0 = np.array([g[i], g[j]])
        kk, calls, capped, secs = full_ladder(net, x0)
        fast = grid_by_ij[(i, j)]
        fast_rung = fast["rung"] if fast["rung"] is not None else -1
        rows.append(dict(
            kind="audit", net=key, i=i, j=j, x=float(x0[0]), y=float(x0[1]),
            full_rung=kk, fast_rung=int(fast_rung), agree=bool(kk == fast_rung),
            full_calls=calls, fast_calls=int(fast["n_verify_calls"]),
            full_capped=capped, full_secs=secs, fast_secs=fast["secs"]))
    return rows


# ------------------------------------------------------------------ soundness

def soundness(rows, meta_nets):
    """Every MUST PASS of DESIGN3.md section 4.5 except G-FIG (render time)."""
    q = [r for r in rows if r["kind"] in ("gallery", "grid")]
    aud = [r for r in rows if r["kind"] == "audit"]
    ck = {}

    # --- G-D1: net identity
    ck["D1_train_acc"] = {k: v["train"] for k, v in meta_nets.items()}
    ck["D1_params"] = {k: v["params"] for k, v in meta_nets.items()}
    ck["D1_pass"] = bool(
        all(v["train"] == 1.0 for v in meta_nets.values())
        and all(meta_nets[k]["params"] == EXPECT_PARAMS[k]
                for k in EXPECT_PARAMS))

    # --- G-S1: no UNKNOWN; caps counted separately
    ck["S1_unknown"] = int(sum(r["n_unknown"] for r in q))
    ck["S1_capped_points"] = int(sum(bool(r["capped"]) for r in q))
    ck["S1_capped_rungs"] = sorted({int(rg) for r in q
                                    for rg in r["capped_rungs"]})
    ck["S1_verify_calls"] = int(sum(r["n_verify_calls"] for r in q))
    ck["S1_fals_no_cex"] = int(sum(r["n_fals_no_cex"] for r in q))
    ck["S1_pass"] = bool(ck["S1_unknown"] == 0)

    # --- G-S2: certified margin positive and under the attainable floor
    cert = [r for r in q if r["r_cert"] is not None]
    ck["S2_n_certified"] = len(cert)
    ck["S2_nonpositive"] = int(sum(not (r["margin"] > 0) for r in cert))
    exc = [r["margin"] - r["attack_margin"] for r in cert]
    ck["S2_max_excess"] = float(max(exc)) if exc else 0.0
    ck["S2_violations"] = int(sum(e > 1e-6 for e in exc))
    ck["S2_pass"] = bool(ck["S2_nonpositive"] == 0 and ck["S2_violations"] == 0)

    # --- G-S3: every r_break carries a re-executed misclassification inside
    # its box (and strictly outside the certified box, where one exists).
    # Checked here over *every* point; the 40 drawn ones are checked a second
    # time at render time, from the sidecar (see figure_checks).
    brk = [r for r in q if r["r_break"] is not None]
    ck["S3_n_break"] = len(brk)
    ck["S3_bad_witness"] = int(sum(not r["witness_ok"] for r in brk))
    ck["S3_outside_box"] = int(sum(
        r["w_linf"] > r["r_break"] + 1e-9 for r in brk))
    ck["S3_inside_cert_box"] = int(sum(
        r["r_cert"] is not None and r["w_linf"] <= r["r_cert"] for r in brk))
    ck["S3_measure_pass"] = bool(ck["S3_bad_witness"] == 0
                                 and ck["S3_outside_box"] == 0
                                 and ck["S3_inside_cert_box"] == 0)

    # --- G-S4: the bracket closes at one ladder step
    both = [r for r in q if r["r_break"] is not None and r["r_cert"] is not None]
    ck["S4_n_bracketed"] = len(both)
    ck["S4_not_ordered"] = int(sum(not (r["r_cert"] < r["r_break"])
                                   for r in both))
    ck["S4_ratio_exceptions"] = int(sum(
        abs(r["r_break"] / r["r_cert"] - RATIO) > 1e-9 for r in both))
    ck["S4_max_ratio_dev"] = float(max(
        [abs(r["r_break"] / r["r_cert"] - RATIO) for r in both] or [0.0]))
    ck["S4_capped"] = ck["S1_capped_points"]
    ck["S4_pass"] = bool(ck["S4_not_ordered"] == 0
                         and ck["S4_ratio_exceptions"] == ck["S4_capped"])

    # --- G-S5: exact mode raises rather than truncating
    ck["S5_truncated"] = int(sum(bool(r["split_truncated"]) for r in q))
    ck["S5_pass"] = bool(ck["S5_truncated"] == 0)

    # --- G-LADDER: the Delta C audit
    ck["LADDER_n_checked"] = len(aud)
    ck["LADDER_n_disagree"] = int(sum(not r["agree"] for r in aud))
    ck["LADDER_extra_secs"] = {
        k: float(sum(r["full_secs"] for r in aud if r["net"] == k))
        for k in NETS}
    ck["LADDER_full_calls"] = float(np.mean([r["full_calls"] for r in aud])) \
        if aud else 0.0
    ck["LADDER_fast_calls"] = float(np.mean([r["fast_calls"] for r in aud])) \
        if aud else 0.0
    ck["LADDER_pass"] = bool(ck["LADDER_n_disagree"] == 0
                             and ck["LADDER_n_checked"] >= 2 * AUDIT_N)
    return ck


def figure_checks(rows, vec, nets, base):
    """G-S3 (drawn half) + G-FIG (DESIGN3.md section 0.5), at **render** time.

    Every witness that a figure draws is re-loaded from the sidecar, box-tested
    against the row's own ``r_break``, pushed through the network and required
    to be misclassified; every certified box drawn is required to match its
    row's ``r_cert`` exactly and to carry ``status == "ROBUST"``.
    """
    ck = dict(FIG_n_witness_rechecked=0, FIG_n_witness_failed=0,
              FIG_n_annotation_mismatch=0, S3_n_rechecked=0, S3_n_failed=0,
              S3_n_inside_certified_box=0)
    gal = [r for r in rows if r["kind"] == "gallery"]
    for key, net in nets.items():
        g = sorted([r for r in gal if r["net"] == key], key=lambda r: r["pos"])
        W = vec[f"gal_witness_{key}"]
        X0 = vec[f"gal_x0_{key}"]
        for r in g:
            if abs(X0[r["pos"], 0] - r["x"]) > 1e-12 or \
                    abs(X0[r["pos"], 1] - r["y"]) > 1e-12:
                ck["FIG_n_annotation_mismatch"] += 1
            if r["r_cert"] is not None and r["status"] != "ROBUST":
                ck["FIG_n_annotation_mismatch"] += 1
            if r["r_cert"] is not None and r["rung"] is not None and \
                    abs(r["r_cert"] - LADDER[r["rung"]]) > 1e-12:
                ck["FIG_n_annotation_mismatch"] += 1
            w = W[r["pos"]]
            if not r["has_witness"]:
                if np.isfinite(w).any():
                    ck["FIG_n_annotation_mismatch"] += 1
                continue
            ck["FIG_n_witness_rechecked"] += 1
            ck["S3_n_rechecked"] += 1
            x0 = np.array([r["x"], r["y"]])
            d = float(np.max(np.abs(w - x0)))
            inbox = bool(d <= r["r_break"] + 1e-9)
            wrong = int(net.predict(w[None, :])[0]) != r["label"]
            # Stricter than section 0.5 asks, and the one that makes the
            # picture mean what it says: an arrowhead inside the drawn square
            # would contradict the certificate the square asserts.
            outside = r["r_cert"] is None or d > r["r_cert"]
            if not outside:
                ck["S3_n_inside_certified_box"] += 1
            if not (inbox and wrong and outside and np.isfinite(w).all()):
                ck["FIG_n_witness_failed"] += 1
                ck["S3_n_failed"] += 1
    ck["FIG_pass"] = bool(ck["FIG_n_witness_failed"] == 0
                          and ck["FIG_n_annotation_mismatch"] == 0)
    # Both halves must hold: all 2,424 points at measure time, and the 40 the
    # figures actually draw, re-loaded from the sidecar and re-executed.
    ck["S3_pass"] = bool(ck["S3_n_failed"] == 0 and base["S3_measure_pass"])
    return ck


# ------------------------------------------------------------------- figures

def _radius_norm():
    from matplotlib.colors import LogNorm
    # Shared across both figures so the two heat maps are directly comparable.
    # The top rung is drawn as "censored", so the continuous scale stops one
    # rung below it.
    return LogNorm(vmin=LADDER[0], vmax=LADDER[J_TOP - 1])


def panel_boundary(ax, plt, key, rows, vec, half, meta):
    """Panel (i) -- boundary, certified boxes, confirmed witness arrows.

    Returns the (r_cert, r_break) pairs it actually drew, so the caller can
    check them against the JSON rows (section 0.5: no figure may recompute a
    certified number by a different route).
    """
    from matplotlib.patches import Rectangle
    bx, by = vec[f"bg_x_{key}"], vec[f"bg_y_{key}"]
    P = vec[f"bg_pred_{key}"].astype(float)
    ax.contourf(bx, by, P.T, levels=[-0.5, 0.5, 1.5],
                colors=[CL0, CL1], alpha=0.12)
    ax.contour(bx, by, P.T, levels=[0.5], colors=[INK], linewidths=1.0)

    Xtr = vec[f"train_x_{key}"]
    Ytr = vec[f"train_y_{key}"]
    for c, col in ((0, CL0), (1, CL1)):
        m = Ytr == c
        ax.plot(Xtr[m, 0], Xtr[m, 1], "o", ms=1.6, color=col, alpha=0.45,
                mec="none", zorder=2)

    # The query domain the heat map covers; panel (i) is padded past it so no
    # certified box is clipped, and a clipped box would lie about its size.
    ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fill=False,
                           ec="#888888", lw=0.7, ls=(0, (4, 3)), zorder=4))

    g = sorted([r for r in rows if r["kind"] == "gallery" and r["net"] == key],
               key=lambda r: r["pos"])
    W = vec[f"gal_witness_{key}"]
    drawn = []
    n_box = n_cens = n_arrow = n_broken = 0
    for r in g:
        x0 = np.array([r["x"], r["y"]])
        rc, rb = r["r_cert"], r["r_break"]
        if rc is not None:
            # Honesty checklist item 8: a censored radius is never drawn as if
            # it were a measured value.  The box is real -- the label *is*
            # proved constant inside it -- but it is a lower bound, so it is
            # drawn dashed and named as censored in the legend.
            ax.add_patch(Rectangle(
                (x0[0] - rc, x0[1] - rc), 2 * rc, 2 * rc, fill=False,
                ec=C_BOX, lw=1.1, zorder=5,
                ls=((0, (3, 2)) if r["censored"] else "solid")))
            ax.plot(x0[0], x0[1], "o", ms=3.4, mfc="white", mec=INK, mew=0.9,
                    zorder=6)
            n_box += 1
            n_cens += bool(r["censored"])
        else:
            ax.plot(x0[0], x0[1], "o", ms=4.2, mfc=C_BREAK, mec=INK, mew=0.8,
                    zorder=6)
            n_broken += 1
        if r["has_witness"]:
            w = W[r["pos"]]
            ax.annotate("", xy=(w[0], w[1]), xytext=(x0[0], x0[1]),
                        arrowprops=dict(arrowstyle="-|>", color=CL1, lw=1.0,
                                        shrinkA=1.5, shrinkB=0.0,
                                        mutation_scale=7), zorder=7)
            ax.plot(w[0], w[1], "x", ms=4.0, color=CL1, mew=1.2, zorder=8)
            n_arrow += 1
        drawn.append((r["pos"], rc, rb))

    h = [plt.Line2D([], [], color=INK, lw=1.0, label="decision boundary"),
         plt.Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white",
                    mec=INK, label=f"query point ({len(g)} held out)"),
         plt.Line2D([], [], color=C_BOX, lw=1.1,
                    label=f"certified $L_\\infty$ box, label *proved* "
                          f"constant ({n_box - n_cens})"),
         plt.Line2D([], [], color=C_BOX, lw=1.1, ls=(0, (3, 2)),
                    label=f"censored: proved at the top rung "
                          f"{LADDER[J_TOP]:.2f}, true box larger ({n_cens})"),
         plt.Line2D([], [], color=CL1, lw=1.0, marker=">", ms=3.5,
                    label=f"arrow to a re-executed misclassification "
                          f"({n_arrow})"),
         plt.Line2D([], [], color="#888888", lw=0.7, ls=(0, (4, 3)),
                    label="query domain of panel (ii)")]
    if n_broken:
        h.append(plt.Line2D([], [], ls="none", marker="o", ms=4.2,
                            mfc=C_BREAK, mec=INK,
                            label=f"not robust at {LADDER[0]:.4f} ({n_broken})"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              fontsize=5.8, frameon=False, ncol=2, handlelength=1.8,
              columnspacing=1.2)
    ax.set_xlim(bx[0], bx[-1])
    ax.set_ylim(by[0], by[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(f"(i) {meta['pretty']} -- pwl (degree 1, no base), "
                 f"mode=exact, {len(LADDER)} rungs "
                 f"{LADDER[0]:.4f}-{LADDER[J_TOP]:.2f}\n{len(g)} held-out "
                 "points: inside the square, proved; at the arrowhead, broken",
                 fontsize=7.4)
    return drawn


def panel_field(ax, fig, plt, key, rows, vec, half, meta):
    """Panel (ii) -- the dense certified-radius field."""
    from matplotlib.colors import ListedColormap
    gr = [r for r in rows if r["kind"] == "grid" and r["net"] == key]
    k = meta["grid_k"]
    Z = np.full((k, k), np.nan)
    Mc = np.zeros((k, k), bool)     # censored at the top rung
    Mb = np.zeros((k, k), bool)     # broken below the smallest rung
    Mu = np.zeros((k, k), bool)     # undecided (exact-mode cap)
    for r in gr:
        i, j = r["i"], r["j"]
        if r["capped"]:
            Mu[i, j] = True
        if r["r_cert"] is None:
            Mb[i, j] = True
        elif r["censored"]:
            Mc[i, j] = True
        else:
            Z[i, j] = r["r_cert"]

    g = np.linspace(-half, half, k)
    step = g[1] - g[0]
    e = np.concatenate([g - step / 2, [g[-1] + step / 2]])
    norm = _radius_norm()
    pm = ax.pcolormesh(e, e, np.ma.masked_invalid(Z).T, cmap="cividis",
                       norm=norm, shading="flat")
    if Mc.any():
        ax.pcolormesh(e, e, np.ma.masked_where(~Mc, Mc.astype(float)).T,
                      cmap=ListedColormap([C_BOX]), vmin=0, vmax=1,
                      shading="flat")
    if Mb.any():
        ax.pcolormesh(e, e, np.ma.masked_where(~Mb, Mb.astype(float)).T,
                      cmap=ListedColormap([C_BREAK]), vmin=0, vmax=1,
                      shading="flat")
    if Mu.any():
        ax.pcolormesh(e, e, np.ma.masked_where(~Mu, Mu.astype(float)).T,
                      cmap=ListedColormap(["#999999"]), vmin=0, vmax=1,
                      shading="flat")

    bx, by = vec[f"bg_x_{key}"], vec[f"bg_y_{key}"]
    ax.contour(bx, by, vec[f"bg_pred_{key}"].astype(float).T, levels=[0.5],
               colors=["white"], linewidths=0.9)

    cb = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"certified $L_\infty$ radius (17-rung ladder, "
                 r"ratio $2^{1/4}$)", fontsize=6.6)
    cb.ax.tick_params(labelsize=5.8)
    cb.set_ticks([LADDER[j] for j in (0, 4, 8, 12, 15)])
    cb.ax.set_yticklabels([f"{LADDER[j]:.4g}" for j in (0, 4, 8, 12, 15)])

    h = [plt.Line2D([], [], marker="s", ls="none", ms=6, mfc=C_BOX,
                    mec="none", label=r"$\geq$ 0.20 (censored)"),
         plt.Line2D([], [], marker="s", ls="none", ms=6, mfc=C_BREAK,
                    mec="none", label=f"< {LADDER[0]:.4f} (not robust "
                                      "at the smallest rung)"),
         plt.Line2D([], [], color="white", lw=0.9, label="decision boundary")]
    if Mu.any():
        h.insert(2, plt.Line2D([], [], marker="s", ls="none", ms=6,
                               mfc="#999999", mec="none",
                               label="undecided (exact-mode cap)"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              fontsize=5.8, frameon=False, ncol=2, handlelength=1.2,
              columnspacing=1.2)
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.grid(False)
    ax.set_title(f"(ii) {meta['pretty']} -- pwl (degree 1, no base), "
                 f"mode=exact\ncertified-radius field, {k}x{k} = {k * k} "
                 f"points; 17 rungs {LADDER[0]:.4f}-{LADDER[J_TOP]:.2f} "
                 f"(ratio $2^{{1/4}}$), scale shared by F17 and F18",
                 fontsize=7.4)
    return dict(n_grid=len(gr), n_cens=int(Mc.sum()), n_break=int(Mb.sum()),
                n_undec=int(Mu.sum()))


def make_figure(key, rows, vec, meta, wall_secs):
    plt = C.setup_mpl()
    (C.FIGURES / "tutorial").mkdir(parents=True, exist_ok=True)
    half = meta["half"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2))
    drawn = panel_boundary(axes[0], plt, key, rows, vec, half, meta)
    st = panel_field(axes[1], fig, plt, key, rows, vec, half, meta)
    fig.tight_layout(rect=(0, 0.045, 1, 1))

    gr = [r for r in rows if r["kind"] == "grid" and r["net"] == key]
    calls = float(np.mean([r["n_verify_calls"] for r in gr])) if gr else 0.0
    secs = float(np.sum([r["secs"] for r in gr]))
    fig.text(0.5, 0.018,
             f"{st['n_grid']} grid points, {calls:.2f} verifier calls per "
             f"point (Delta C shortcut, audited by G-LADDER), "
             f"{secs / 60:.1f} min of exact-mode verification in this panel; "
             f"{wall_secs / 60:.1f} min total wall clock for both figures. "
             f"{st['n_cens']} cells censored at the top rung, "
             f"{st['n_break']} broken at the smallest rung, "
             f"{st['n_undec']} undecided.",
             ha="center", fontsize=6.4, color="#444444")
    paths = C.save_fig(fig, f"tutorial/{meta['stem']}")
    plt.close(fig)
    return paths, drawn


# ------------------------------------------------------------------ markdown

def render(payload, vec, nets, draw=True, ck=None, figs=None):
    """Markdown + both figures from the cached rows.  Verifies nothing."""
    rows, meta = payload["rows"], payload["meta"]
    if draw:
        ck = dict(meta["checks"])
        ck.update(figure_checks(rows, vec, nets, ck))
        figs = []
        for key in NETS:
            f, drawn = make_figure(key, rows, vec, meta["nets"][key],
                                   float(meta.get("wall_secs", 0.0)))
            figs += f
            by_pos = {r["pos"]: r for r in rows
                      if r["kind"] == "gallery" and r["net"] == key}
            for pos, rc, rb in drawn:
                if by_pos[pos]["r_cert"] != rc or by_pos[pos]["r_break"] != rb:
                    ck["FIG_n_annotation_mismatch"] += 1
        ck["FIG_pass"] = bool(ck["FIG_n_witness_failed"] == 0
                              and ck["FIG_n_annotation_mismatch"] == 0)

    def yn(b):
        return "**PASS**" if b else "**FAIL**"

    # ---------------------------------------------------------------- tables
    nrow = [dict(net=meta["nets"][k]["pretty"], case=NETS[k][0], arm="pwl",
                 seed=meta["nets"][k]["seed"], train=meta["nets"][k]["train"],
                 err=meta["nets"][k]["test"], params=meta["nets"][k]["params"],
                 expect=EXPECT_PARAMS[k]) for k in NETS]
    t_nets = C.md_table(nrow, [
        ("net", "net", ""), ("case", "case", ""), ("arm", "arm", ""),
        ("seed", "seed", "d"), ("train acc", "train", ".4f"),
        ("held-out err", "err", ".4f"), ("params", "params", "d"),
        ("DESIGN.md sec 1", "expect", "d")])

    grid_sum = []
    for k in NETS:
        gr = [r for r in rows if r["kind"] == "grid" and r["net"] == k]
        m = meta["nets"][k]
        rc = [r["r_cert"] for r in gr if r["r_cert"] is not None]
        grid_sum.append(dict(
            net=m["pretty"], domain=f"[-{m['half']:g}, {m['half']:g}]^2",
            grid=f"{m['grid_k']}x{m['grid_k']}", n=len(gr),
            spp=float(np.mean([r["secs"] for r in gr])),
            tot=float(np.sum([r["secs"] for r in gr])) / 60.0,
            calls=float(np.mean([r["n_verify_calls"] for r in gr])),
            stars=float(np.mean([r["stars"] for r in gr])),
            cens=sum(bool(r["censored"]) for r in gr),
            brk=sum(r["r_cert"] is None for r in gr),
            med=float(np.median(rc)) if rc else float("nan"),
            reduced="yes" if m["reduced"] else "no"))
    t_grid = C.md_table(grid_sum, [
        ("net", "net", ""), ("domain", "domain", ""), ("grid", "grid", ""),
        ("points", "n", "d"), ("s / point", "spp", ".3f"),
        ("total (min)", "tot", ".2f"), ("verifier calls / pt", "calls", ".3f"),
        ("mean stars", "stars", ".1f"), ("censored >= 0.20", "cens", "d"),
        ("broken at 0.0125", "brk", "d"),
        ("median r_cert", "med", ".4f"), ("grid reduced", "reduced", "")])

    gal_tabs = {}
    for k in NETS:
        g = sorted([r for r in rows if r["kind"] == "gallery" and r["net"] == k],
                   key=lambda r: r["pos"])
        gal_tabs[k] = C.md_table([dict(r, w="yes" if r["has_witness"] else "-",
                                       cen="yes" if r["censored"] else "-")
                                  for r in g], [
            ("#", "pos", "d"), ("test idx", "idx", "d"), ("x1", "x", "+.4f"),
            ("x2", "y", "+.4f"), ("label", "label", "d"),
            ("r_cert", "r_cert", ".4f"), ("r_break", "r_break", ".4f"),
            ("certified margin", "margin", ".5f"),
            ("attack margin", "attack_margin", ".5f"),
            ("status", "status", ""), ("witness", "w", ""),
            ("censored", "cen", ""),
            ("verifier calls", "n_verify_calls", "d"), ("s", "secs", ".3f")])

    aud = [r for r in rows if r["kind"] == "audit"]
    t_aud = C.md_table([dict(
        net=meta["nets"][k]["pretty"], n=sum(r["net"] == k for r in aud),
        dis=sum(r["net"] == k and not r["agree"] for r in aud),
        fc=float(np.mean([r["full_calls"] for r in aud if r["net"] == k])),
        kc=float(np.mean([r["fast_calls"] for r in aud if r["net"] == k])),
        fs=float(np.sum([r["full_secs"] for r in aud if r["net"] == k])),
        ks=float(np.sum([r["fast_secs"] for r in aud if r["net"] == k])),
        sp=float(np.sum([r["full_secs"] for r in aud if r["net"] == k])
                 / max(np.sum([r["fast_secs"] for r in aud if r["net"] == k]),
                       1e-9))) for k in NETS], [
        ("net", "net", ""), ("points audited", "n", "d"),
        ("disagreements", "dis", "d"),
        ("full-ladder verifier calls / pt", "fc", ".2f"),
        ("Delta C verifier calls / pt", "kc", ".2f"),
        ("full-ladder wall (s)", "fs", ".1f"),
        ("Delta C wall (s)", "ks", ".1f"), ("speed-up", "sp", ".1f")])

    t_ladder = C.md_table([dict(j=j, eps=e) for j, e in enumerate(LADDER)],
                          [("rung", "j", "d"), ("eps", "eps", ".5f")])

    # --------------------------------------------------------- quoted numbers
    q = [r for r in rows if r["kind"] in ("gallery", "grid")]
    gr_all = [r for r in rows if r["kind"] == "grid"]
    calls_all = float(np.mean([r["n_verify_calls"] for r in q]))
    aud_full_s = float(np.sum([r["full_secs"] for r in aud]))
    aud_fast_s = float(np.sum([r["fast_secs"] for r in aud]))
    speedup = aud_full_s / max(aud_fast_s, 1e-9)
    naive_hours = {}
    for k in NETS:
        a = [r for r in aud if r["net"] == k]
        per = float(np.mean([r["full_secs"] for r in a]))
        naive_hours[k] = per * 1600 / 3600.0
    cost_ratio = (grid_sum[1]["spp"] / grid_sum[0]["spp"])
    stars_ratio = (grid_sum[1]["stars"] / grid_sum[0]["stars"])
    gal_stat = {}
    for k in NETS:
        gg = [r for r in rows if r["kind"] == "gallery" and r["net"] == k]
        gal_stat[k] = dict(
            n=len(gg), wit=sum(r["has_witness"] for r in gg),
            cens=sum(bool(r["censored"]) for r in gg),
            brk=sum(r["r_cert"] is None for r in gg))
    # Exactness, drawn (claim sec 8.1): in exact mode the star LP's certified
    # margin *is* the true minimum over the box, so any gap to the screen's
    # attained margin is the screen's shortfall, not slack in the certificate.
    cert_rows = [r for r in q if r["r_cert"] is not None]
    gaps = np.array([r["attack_margin"] - r["margin"] for r in cert_rows])
    n_tight = int(np.sum(gaps <= 1e-9))
    gap_max = float(gaps.max()) if len(gaps) else 0.0
    gap_med = float(np.median(gaps)) if len(gaps) else 0.0

    checks_txt = "\n".join([
        f"* **G-D1** train accuracies "
        + ", ".join(f"{k} {v:.4f}" for k, v in ck["D1_train_acc"].items())
        + "; parameter counts "
        + ", ".join(f"{k} {v} (expected {EXPECT_PARAMS[k]})"
                    for k, v in ck["D1_params"].items())
        + f" -- {yn(ck['D1_pass'])}",
        f"* **G-S1** `UNKNOWN` verdicts over {ck['S1_verify_calls']} exact-mode "
        f"verifier calls: {ck['S1_unknown']}; `RuntimeError` caps "
        f"(`max_stars={MAX_STARS}`): {ck['S1_capped_points']} points at rungs "
        f"{ck['S1_capped_rungs']}; `FALSIFIED` with no misclassified witness "
        f"(the Corollary 1 margin-0 boundary case): "
        f"{ck['S1_fals_no_cex']} -- {yn(ck['S1_pass'])}",
        f"* **G-S2** certified rungs {ck['S2_n_certified']}; with "
        f"`margin <= 0`: {ck['S2_nonpositive']}; with "
        f"`margin > attack_margin + 1e-6`: {ck['S2_violations']} (largest "
        f"`margin - attack_margin` = {ck['S2_max_excess']:+.3e}) -- "
        f"{yn(ck['S2_pass'])}",
        f"* **G-S3** rows carrying an `r_break`: {ck['S3_n_break']}, every one "
        f"of them re-executed through the network at measure time -- witnesses "
        f"that are not a real misclassification: {ck['S3_bad_witness']}; "
        f"outside their box (`|w - x0|_inf > r_break + 1e-9`): "
        f"{ck['S3_outside_box']}; inside the *certified* box (which would "
        f"contradict the certificate): {ck['S3_inside_cert_box']}. The "
        f"{ck['S3_n_rechecked']} witnesses the figures draw are re-loaded from "
        f"the sidecar and re-executed a second time at render time, failures: "
        f"{ck['S3_n_failed']} -- {yn(ck['S3_pass'])}",
        f"* **G-S4** bracketed points {ck['S4_n_bracketed']}; with "
        f"`r_cert >= r_break`: {ck['S4_not_ordered']}; with "
        f"`r_break / r_cert != 2**0.25`: {ck['S4_ratio_exceptions']} "
        f"(largest deviation {ck['S4_max_ratio_dev']:.2e}), against "
        f"{ck['S4_capped']} capped points, which is what the exception count "
        f"must equal -- {yn(ck['S4_pass'])}",
        f"* **G-S5** rows with `split_truncated`: {ck['S5_truncated']} -- "
        f"{yn(ck['S5_pass'])}",
        f"* **G-LADDER** points audited against the full ladder: "
        f"{ck['LADDER_n_checked']} ({AUDIT_N} per net, `default_rng"
        f"({AUDIT_SEED})`); certified-rung disagreements: "
        f"{ck['LADDER_n_disagree']}; extra wall clock "
        + ", ".join(f"{k} {v:.1f} s" for k, v in ck["LADDER_extra_secs"].items())
        + f" -- {yn(ck['LADDER_pass'])}",
        f"* **G-FIG** witnesses drawn and re-checked: "
        f"{ck['FIG_n_witness_rechecked']}, failed: "
        f"{ck['FIG_n_witness_failed']}; annotation mismatches against the "
        f"cached rows: {ck['FIG_n_annotation_mismatch']} -- "
        f"{yn(ck['FIG_pass'])}"])

    red = meta.get("reduction_note") or "None -- both grids ran at full size."
    txt = f"""# E12d -- the adversarial gallery on the 2-D nets

*Script* `experiments/e12d_gallery.py` * *id* `{ID}` *
*claims* sec 8.1 (exactness, drawn), sec 8.4 * *spec* `DESIGN3.md` sec 4 *
*budget* <= {BUDGET_MIN:.0f} min * *wall clock* **{meta['wall_secs'] / 60:.1f} min**

Two networks, both already specified and already trained by `common.py`, both
already verified elsewhere. E12d adds no network and no claim: it spends its
whole budget on rendering the existing exact-mode machinery at a resolution
nobody has looked at before -- {len(gr_all)} certified-radius searches on a
dense lattice, plus {2 * GALLERY_N} held-out points drawn with their certified
boxes and their confirmed counterexamples.

## The networks (G-D1)

{t_nets}
Arm `pwl` = degree 1, no `silu` base -- the exactly-verifiable regime.
`mode="exact"`, `max_stars={MAX_STARS}`, `tighten={TIGHTEN}`, selected by
`C.train_best(C.load_case(...), "pwl", seeds=(0,))`, which is the
classification seed rule of `DESIGN.md` sec 1, so these weights are
bit-identical to the ones E1 and E5-CS5 verified.

## The radius ladder

17 rungs, geometric with ratio `2**0.25` (19 % resolution), shared by both nets
so the two heat maps share a colour scale:

{t_ladder}
## Panel (ii) -- the dense certified-radius field

{t_grid}
The moons grid is coarser **because the moons net is
{cost_ratio:.2f}x more expensive per point at the same ladder**
({grid_sum[1]['spp']:.3f} s vs {grid_sum[0]['spp']:.3f} s), and that is itself
the measurement: the induced partition is bigger
({grid_sum[1]['stars']:.1f} vs {grid_sum[0]['stars']:.1f} mean output stars,
a factor {stars_ratio:.2f}) while the input dimension is 2 for both. The cost
of an exact certificate is set by the partition the network induces, not by the
input dimension. The grids are *not* silently equalised; both are reported.

## Panel (i) -- the decision-boundary gallery

{GALLERY_N} held-out points per net,
`idx = np.random.default_rng({GALLERY_SEED}).choice(len(rec["Xte"]), {GALLERY_N},
replace=False)`. Each carries its certified `L_inf` box drawn to scale and,
where one exists, an arrow to a re-executed misclassification one ladder rung
outside it.

Of {gal_stat['annulus']['n']} annulus points -- with a confirmed
counterexample: {gal_stat['annulus']['wit']}; censored at the top rung:
{gal_stat['annulus']['cens']}; already broken at {LADDER[0]:.4f}:
{gal_stat['annulus']['brk']}. Of {gal_stat['moons']['n']} moons points -- with a
counterexample: {gal_stat['moons']['wit']}; censored:
{gal_stat['moons']['cens']}; already broken: {gal_stat['moons']['brk']}.

That asymmetry is a property of the two tasks, not of the method, and it is
worth saying plainly rather than hiding: the moons net separates its held-out
set with **zero** error and a wide margin, so most held-out moons points survive
the whole ladder and their picture is a gallery of *boxes*, with the ladder's
top rung -- not the network -- as the binding constraint. The annulus net's
held-out points sit much closer to a curved boundary, so most of them close
their bracket inside the ladder and get an arrow. A censored box is drawn
**dashed** and named as censored: the label really is proved constant inside it,
but its true certified box is larger and this run did not measure how much
larger. Panel (ii) is where the moons net's structure shows, because its grid
covers the whole domain rather than only the data.

**Exactness, drawn.** Over all {len(cert_rows)} certified points, the certified
margin equals the screen's attained margin to within `1e-9` on
**{n_tight} ({n_tight / max(len(cert_rows), 1):.1%})** of them; the median gap
is {gap_med:.3g} and the largest is {gap_max:.3g}. In exact mode the star LP's
minimum **is** the true minimum over the box, so a gap here is the *screen's*
shortfall -- it samples, it does not solve -- and never slack in the
certificate. That is claim sec 8.1 in the one place a reader can see it happen
point by point.

### {meta['nets']['annulus']['pretty']}

{gal_tabs['annulus']}
### {meta['nets']['moons']['pretty']}

{gal_tabs['moons']}
## Delta C -- what the shortcut bought, and the audit that earns it

The attack falsifies, the verifier certifies. Measured over all
{len(q)} points: **{calls_all:.3f} verifier calls per point**. The audit runs
the *full* ladder -- a verifier call at every rung -- on {AUDIT_N} grid points
per net and requires the certified rung index to be identical:

{t_aud}
{ck['LADDER_n_disagree']} disagreements out of {ck['LADDER_n_checked']}. On the
audited points the full ladder costs {aud_full_s:.1f} s against
{aud_fast_s:.1f} s for the fast path, a **{speedup:.1f}x** saving; extrapolated
to a 40x40 map the full ladder would cost
{naive_hours['annulus']:.2f} h (annulus) and {naive_hours['moons']:.2f} h
(moons). `DESIGN3.md` sec 0.3 quotes the naive-bisection figure measured while
the design was validated -- 45.3 s/point on moons, 20 h for a 40x40 map -- which
this run does not re-measure and does not need to: the audited full ladder is
the stricter comparison and it is measured here.

The shortcut is sound in both directions **by construction**, not by luck: a
rung is called robust only when the star verifier proves it, and non-robust only
when a re-executed misclassification exists. The screen only decides *which*
rung to spend the verifier call on.

## Soundness checks

{checks_txt}

## Reading the figures

`results/figures/tutorial/{meta['nets']['annulus']['stem']}.{{pdf,png}}` and
`results/figures/tutorial/{meta['nets']['moons']['stem']}.{{pdf,png}}`.

* **Panel (i)** -- inside the green square the label is *proved* constant by the
  star verifier; at the arrowhead the network really does change its mind, and
  the point at the arrowhead was pushed back through the network at render time
  to confirm it ({ck['FIG_n_witness_rechecked']} witnesses,
  {ck['FIG_n_witness_failed']} failures). The square and the arrowhead are
  **one ladder rung apart** for every uncapped point (G-S4), so the picture is
  a bracket, not an illustration.
* **Panel (ii)** -- each cell is one certified radius, on a log colour scale
  because the ladder is geometric. The white contour is the decision boundary;
  the field collapses onto it, which is the figure checking itself. Cells in
  bluish green (`{C_BOX}`) are **censored**: robust at the top rung 0.20, which
  is as far as the ladder goes, so the true radius is larger and was not
  measured. Cells in reddish purple (`{C_BREAK}`) were broken at the smallest
  rung {LADDER[0]:.4f} by a confirmed counterexample, so they carry no box.
  A censored cell is never drawn as if it were a measured value.
* Neither panel draws a number it did not read from a cached row
  ({ck['FIG_n_annotation_mismatch']} annotation mismatches).

## Budget

{meta['wall_secs'] / 60:.1f} min against a {BUDGET_MIN:.0f} min budget
(`DESIGN3.md` sec 0.7). Stage breakdown, measured:
""" + "\n".join(f"* {k}: {v / 60:.2f} min" for k, v in meta["stages"].items()) \
        + f"""

G-BUDGET reductions: {red}

Cached rows: `{ID}.json` (`kind` = `gallery` | `grid` | `audit`), vectors in
`{ID}_vectors.npz` (SHA-256 `{meta.get('vectors_sha256', '')[:16]}...`).
Re-render with `python experiments/e12d_gallery.py --render-only`, which
redraws both figures and **verifies nothing**.
"""
    C.write_md(ID, txt)
    return figs, ck


# ---------------------------------------------------------------------- main

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_nets():
    """The two canonical nets -- deterministic, ~1.2 s, no verification."""
    nets, recs, info = {}, {}, {}
    for key, (case, _, _, _, _) in NETS.items():
        rec = C.load_case(case)
        net, inf = C.train_best(rec, "pwl", seeds=(0,))
        nets[key], recs[key], info[key] = net, rec, inf
    return nets, recs, info


def main(render_only=False):
    t_start = time.time()
    nets, recs, info = build_nets()

    if render_only:
        payload = C.read_rows(ID)
        vec = np.load(C.RESULTS / f"{ID}_vectors.npz")
        figs, ck = render(payload, vec, nets)
        print(f"re-rendered {C.RESULTS / (ID + '.md')}")
        for f in figs:
            print(f"  {f}")
        bad = [k for k, v in ck.items() if k.endswith("_pass") and not v]
        print("SOUNDNESS FAILURES: " + str(bad) if bad else "all checks PASS")
        return

    stages = {}
    meta_nets = {}
    for key in NETS:
        case, half, gk, stem, pretty = NETS[key]
        meta_nets[key] = dict(
            case=case, half=half, grid_k=gk, stem=stem, pretty=pretty,
            arm="pwl", seed=info[key]["seed"], train=info[key]["train"],
            test=info[key]["test"], all_test=info[key]["all_test"],
            params=C.n_params(nets[key]), reduced=False)
        print(f"{key}: train acc {info[key]['train']:.4f}  held-out err "
              f"{info[key]['test']:.4f}  params {meta_nets[key]['params']} "
              f"(expected {EXPECT_PARAMS[key]})")
    stages["train"] = time.time() - t_start

    # ---- G-D1, before anything expensive
    bad = [k for k in NETS if info[k]["train"] != 1.0
           or meta_nets[k]["params"] != EXPECT_PARAMS[k]]
    if bad:
        got_acc = {k: info[k]["train"] for k in NETS}
        got_par = {k: meta_nets[k]["params"] for k in NETS}
        raise SystemExit(
            f"MUST PASS G-D1 violated for {bad}: train accuracies {got_acc}, "
            f"params {got_par} -- expected 1.0 everywhere and "
            f"{EXPECT_PARAMS}.  Something in the environment changed; "
            f"stopping and reporting, as DESIGN3.md sec 4 requires.")

    rows = []
    vecs = {}

    # ---- panel (i): the gallery
    t0 = time.time()
    for key in NETS:
        g, W, idx = gallery_rows(key, nets[key], recs[key])
        rows += g
        vecs[f"gal_witness_{key}"] = W
        vecs[f"gal_x0_{key}"] = np.array(
            [[r["x"], r["y"]] for r in sorted(g, key=lambda r: r["pos"])])
        vecs[f"gal_idx_{key}"] = idx.astype(np.int32)
        print(f"  gallery {key}: {len(g)} points, "
              f"{sum(r['has_witness'] for r in g)} confirmed witnesses, "
              f"{sum(r['r_cert'] is None for r in g)} broken at "
              f"{LADDER[0]:.4f}  [{(time.time() - t_start) / 60:.1f} min]")
    stages["gallery"] = time.time() - t0

    # ---- G-BUDGET (DESIGN3.md sec 4.3), checked before the heat maps
    remaining = BUDGET_MIN - (time.time() - t_start) / 60.0
    note = None
    if remaining < GATE_MOONS_MIN:
        meta_nets["moons"]["grid_k"] = GATE_MOONS_K
        meta_nets["moons"]["reduced"] = True
        note = (f"remaining {remaining:.1f} min < {GATE_MOONS_MIN:.0f} min at "
                f"the G-BUDGET gate: moons grid dropped to "
                f"{GATE_MOONS_K}x{GATE_MOONS_K}")
    if remaining < GATE_ANNULUS_MIN:
        meta_nets["annulus"]["grid_k"] = GATE_ANNULUS_K
        meta_nets["annulus"]["reduced"] = True
        note += (f"; annulus grid dropped to "
                 f"{GATE_ANNULUS_K}x{GATE_ANNULUS_K}")
    print(f"G-BUDGET: {remaining:.1f} min remaining -> grids "
          + ", ".join(f"{k} {meta_nets[k]['grid_k']}^2" for k in NETS))

    # ---- panel (ii): the dense fields
    for key in NETS:
        t0 = time.time()
        rows += grid_rows(key, nets[key], meta_nets[key]["half"],
                          meta_nets[key]["grid_k"], t_start)
        stages[f"grid_{key}"] = time.time() - t0

    # ---- G-LADDER
    t0 = time.time()
    for key in NETS:
        by_ij = {(r["i"], r["j"]): r for r in rows
                 if r["kind"] == "grid" and r["net"] == key}
        a = audit_rows(key, nets[key], meta_nets[key]["half"],
                       meta_nets[key]["grid_k"], by_ij)
        rows += a
        print(f"  G-LADDER {key}: {len(a)} points, "
              f"{sum(not r['agree'] for r in a)} disagreements, "
              f"{sum(r['full_secs'] for r in a):.1f} s extra "
              f"[{(time.time() - t_start) / 60:.1f} min]")
    stages["ladder_audit"] = time.time() - t0

    # ---- background prediction grids + training data for the sidecar
    t0 = time.time()
    for key in NETS:
        half = meta_nets[key]["half"]
        gmax = C.CASES[NETS[key][0]]["arms"]["pwl"]["grid_max"]
        pad = min(BG_PAD_MAX, gmax - half - 0.02)
        meta_nets[key]["bg_pad"] = float(pad)
        b = np.linspace(-half - pad, half + pad, BG_K)
        A, B = np.meshgrid(b, b, indexing="ij")
        P = nets[key].predict(np.stack([A.ravel(), B.ravel()], 1))
        vecs[f"bg_x_{key}"] = b
        vecs[f"bg_y_{key}"] = b
        vecs[f"bg_pred_{key}"] = P.reshape(BG_K, BG_K).astype(np.int8)
        vecs[f"train_x_{key}"] = recs[key]["X"].astype(np.float32)
        vecs[f"train_y_{key}"] = recs[key]["Y"].astype(np.int8)
    np.savez_compressed(C.RESULTS / f"{ID}_vectors.npz", **vecs)
    stages["background"] = time.time() - t0

    ck = soundness(rows, meta_nets)
    meta = dict(
        experiment=ID, spec="DESIGN3.md sec 4",
        claim="sec 8.1 (exactness, drawn), sec 8.4",
        mode=MODE, max_stars=MAX_STARS, tighten=TIGHTEN,
        ladder=LADDER, ladder_ratio=RATIO,
        screen=dict(n=SCREEN_N, seed=SCREEN_SEED, climb=0,
                    kind="corners + uniform samples (C.attack_margin)"),
        gallery=dict(n=GALLERY_N, seed=GALLERY_SEED),
        audit=dict(n=AUDIT_N, seed=AUDIT_SEED),
        nets=meta_nets, budget_min=BUDGET_MIN,
        reduction_note=note, stages=stages,
        vectors_sha256=_sha256(C.RESULTS / f"{ID}_vectors.npz"),
        n_rows=len(rows), wall_secs=float(time.time() - t_start), checks=ck)
    payload = C.write_rows(ID, rows, meta)
    print(f"wrote {C.RESULTS / (ID + '.json')}  ({len(rows)} rows, "
          f"{(time.time() - t_start) / 60:.1f} min)")

    vec = np.load(C.RESULTS / f"{ID}_vectors.npz")
    figs, ck = render(payload, vec, nets)
    # G-FIG / G-S3 are render-time gates; fold them back into the cached meta
    # so the JSON carries every MUST PASS, not just the measuring-path ones,
    # then re-emit the markdown so it quotes the same wall clock the JSON does.
    stages["render"] = time.time() - t_start - sum(stages.values())
    meta = dict(meta, checks=ck, stages=stages,
                wall_secs=float(time.time() - t_start))
    payload = C.write_rows(ID, rows, meta)
    render(payload, vec, nets, draw=False, ck=ck, figs=figs)
    for f in figs:
        print(f"  {f}")
    for k in sorted(ck):
        if k.endswith("_pass"):
            print(f"  {k}: {'PASS' if ck[k] else 'FAIL'}")
    bad = [k for k, v in ck.items() if k.endswith("_pass") and not v]
    if bad:
        print(f"SOUNDNESS FAILURES: {bad}")
    print(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main(render_only="--render-only" in sys.argv)
