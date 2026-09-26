"""E9 -- a KAN from the literature, at literature scale: certified MNIST.

`DESIGN2.md` §2 (binding).  Claims: theory §8.1 (soundness + tightness against
an attainable floor), §8.4 (Theorem 4's cost law, measured rather than
asserted), §8.6 (the price of verifiability, now at 784 inputs), §8.7 (a KAN
from the literature).

The objection this experiment exists to kill is "your networks are toys".  The
answer is a sound local-robustness certificate on the model family of a TMLR
2025 paper that itself names formal KAN certificates an open problem
(Alter, Lapid & Sipper, arXiv:2408.13809), on that paper's dataset (raw MNIST,
784 inputs, no normalisation), at that paper's threat model
(L-infinity, ``eps in {1,2,4,8}/255``), in the ``efficient-kan`` reference
configuration (``G = 5``, ``k = 3``, SiLU base branch).  We do **not** reproduce
their checkpoints -- we do not have them.

Everything certified here comes out of ``kanverify``'s own relaxation
(``parallel_relax`` / ``certified_range``, default ``tol=1e-10``).  The only new
machinery is *storage*: ``experiments/mnist.py``'s :class:`KANSparseStar`, whose
equality with kanverify's dense path is proved numerically (S1) before any
measurement runs.  Nothing in ``kanverify/`` is modified.

Usage
-----
    python experiments/e9_mnist.py                # measure (<= 75 min) + render
    python experiments/e9_mnist.py --render-only  # re-render from the JSON cache

``--render-only`` measures nothing.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common, mnist

import numpy as np                                             # noqa: E402

import common as C                                             # noqa: E402
import mnist as M                                              # noqa: E402

ID = "e9_mnist"
BUDGET = 75 * 60
EPS255 = [1, 2, 4, 8]
N_IMAGES = 50
N_STRETCH = 20
SEL_SEED = 909              # the literal that draws the test points
ATTACK_SEED = 707           # PGD restarts
SAMPLE_SEED = 505           # the attainable-floor sampler
EXACT_PROBE_CAP = 8 * 60    # what the §2.6c probe is allowed to cost


# ------------------------------------------------------------------ helpers

def _j(o):
    """Cast numpy scalars/arrays so ``json.dumps`` (via C.write_rows) accepts."""
    if isinstance(o, dict):
        return {k: _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_j(v) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    return o


# C.write_md is read-only and uses Path.write_text, i.e. the platform's locale
# encoding (cp1252 here), so the produced markdown must be pure ASCII or it is
# unreadable as UTF-8.  Source stays legible; only the output is folded.
_ASCII = str.maketrans({"§": "sec.", "×": "x", "→": "->",
                        "≤": "<=", "≥": ">=", "–": "--",
                        "—": "--", "‘": "'", "’": "'",
                        "“": '"', "”": '"', "…": "...",
                        "±": "+/-", "·": ".", "−": "-",
                        "×": "x", "ε": "eps", "∞": "inf"})


def _ascii(txt):
    txt = txt.translate(_ASCII)
    if not txt.isascii():
        bad = sorted({c for c in txt if not c.isascii()})
        print(f"  WARNING: non-ASCII survived the fold: {bad}", flush=True)
        txt = txt.encode("ascii", "replace").decode("ascii")
    return txt


def _mean(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def _median(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else None


# ------------------------------------------------------------------ query

def _query(net, x0, eps, label, arm, idx, pieces, knots, deep=None, log=None):
    """One image x one radius: one relaxation pass serves everything.

    Returns ``(rows, extras)`` -- a row per ``tighten`` setting (depth-1) or a
    single row (stretch arm), plus the shared per-query diagnostics.
    """
    n_in = net.layers[0].n_in
    lo = np.maximum(x0 - eps, 0.0)          # the standard image-domain clip: it
    hi = np.minimum(x0 + eps, 1.0)          # only SHRINKS the box, so it is sound
    info = {}

    t0 = time.perf_counter()
    if deep is None:
        layer = net.layers[0]
        A, ol, oh, el, eh = M.relax_layer_sparse(layer, lo, hi, pieces=pieces,
                                                 info=info)
        secs_relax = time.perf_counter() - t0
        stars = {True: M.KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=True),
                 False: M.KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=False)}
        gap2 = None
        hidden = None
        secs_hidden = 0.0
    else:
        l1, l2 = net.layers
        A, ol, oh, el, eh = M.relax_layer_sparse(l1, lo, hi, pieces=pieces,
                                                 info=info)
        secs_relax = time.perf_counter() - t0
        S1 = M.KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=True)
        t1 = time.perf_counter()
        h_lo, h_hi = S1.bounds()            # 32 sparse LPs -- the price of depth
        secs_hidden = time.perf_counter() - t1
        t2 = time.perf_counter()
        i2 = {}
        A2, ol2, oh2, el2, eh2 = M.relax_layer_sparse(l2, h_lo, h_hi,
                                                      pieces=deep, info=i2)
        secs_relax2 = time.perf_counter() - t2
        stars = {True: M.KANSparseStarDeep(S1, A2, ol2, oh2, el2, eh2,
                                           tighten=True)}
        gap2 = float(np.mean(oh2 - ol2))
        hidden = dict(hidden_lo=h_lo.tolist(), hidden_hi=h_hi.tolist(),
                      hidden_width_mean=float(np.mean(h_hi - h_lo)),
                      hidden_width_max=float(np.max(h_hi - h_lo)),
                      secs_hidden_bounds=float(secs_hidden),
                      secs_per_hidden_lp=float(secs_hidden / (2 * l1.n_out)),
                      n_hidden_lp=int(2 * l1.n_out),
                      secs_relax2=float(secs_relax2),
                      gap_layer2_mean=gap2,
                      gap_layer1_mean=float(np.mean(oh - ol)),
                      split_truncated=False)

    r_p = M.region_counts(knots, lo, hi)
    log2_stars = float(np.log2(r_p.astype(float)).sum())
    prod_small = float(np.prod(r_p.astype(float))) if log2_stars < 40 else np.inf
    gap1 = float(np.mean(oh - ol))
    exact_edges = info["exact_edges"]
    E = info["E"]

    # ---- margins (one LP set per tighten setting), then the certified box
    marg, secs_lp, n_lps, xargs = {}, {}, {}, {}
    for tg, S in stars.items():
        t = time.perf_counter()
        m, xa, n = S.margin(label)
        secs_lp[tg] = time.perf_counter() - t
        marg[tg], n_lps[tg], xargs[tg] = m, n, xa

    t = time.perf_counter()
    cert_lo, cert_hi = stars[True].bounds()
    secs_bounds = time.perf_counter() - t

    # ---- the attainable floor (Delta 3's harness; C.attack_margin is unusable
    # at n = 784 and its coordinate climb is a hopeless 784-D attack)
    ainfo = {}
    t = time.perf_counter()
    am, ax = M.attack_margin_hd(net, x0, eps, label, seed=ATTACK_SEED + idx,
                                info=ainfo)
    secs_attack = time.perf_counter() - t
    t = time.perf_counter()
    cva = M.certified_vs_attainable_hd(net, lo, hi, cert_lo, cert_hi,
                                       seed=SAMPLE_SEED + idx,
                                       extra=ainfo["iterates"])
    secs_audit = time.perf_counter() - t
    ax_pred = int(net.predict(ax[None, :])[0])
    ax_linf = float(np.max(np.abs(ax - x0)) / eps)
    ax_vertex = bool(np.all((np.abs(ax - lo) <= 1e-12) | (np.abs(ax - hi) <= 1e-12)))

    rows = []
    for tg, S in stars.items():
        m = marg[tg]
        status, cex, boundary = None, None, False
        if m > 0:
            status = "ROBUST"
        else:
            xa = xargs[tg]
            if xa is not None:
                cand = np.clip(xa, lo, hi)
                if int(net.predict(cand[None, :])[0]) != int(label):
                    status, cex = "FALSIFIED", cand
            if status is None and am < 0:
                status, cex = "FALSIFIED", ax
            if status is None and exact_edges == E:
                # the relaxation was identically exact, so the run IS exact:
                # Corollary 1's margin-0 boundary case, no witness exists
                status, cex, boundary = "FALSIFIED", None, True
            if status is None:
                status = "UNKNOWN"
        v = M.check_verdict_hd(net, x0, eps, int(label), status, m, cex,
                               attack=(am, ax))
        rows.append(_j(dict(
            kind="query", arm=arm, mode="approx", tighten=bool(tg),
            eps255=int(round(eps * 255)), eps=float(eps), idx=int(idx),
            label=int(label), status=status, margin=float(m),
            n_lp=int(n_lps[tg]), secs_relax=float(secs_relax),
            secs_lp=float(secs_lp[tg]),
            secs_bounds=float(secs_bounds if tg else 0.0),
            secs_attack=float(secs_attack),
            secs_audit=float(secs_audit if tg else 0.0),
            exact_edges=int(exact_edges), E=int(E),
            n_groups=int(info["n_groups"]), n_relax_calls=int(info["n_relax_calls"]),
            log2_exact_stars=log2_stars, r_p_max=int(r_p.max()),
            r_p_prod=prod_small, n_straddling=int((r_p > 1).sum()),
            cert_lo=(cert_lo.tolist() if tg else None),
            cert_hi=(cert_hi.tolist() if tg else None),
            attack_margin=float(am), attack_x_linf=ax_linf,
            attack_x_is_vertex=ax_vertex, attack_pred=ax_pred,
            attack_n_forward=int(ainfo["n_forward"]),
            cex_confirmed=v["cex_confirmed"], boundary_exact=bool(boundary),
            sound=bool(v["sound"]),
            box_sound=(bool(cva["sound"]) if tg else None),
            width_ratio=(float(cva["width_ratio"]) if tg else None),
            samp_lo=(cva["samp_lo"] if tg else None),
            samp_hi=(cva["samp_hi"] if tg else None),
            n_sampled=int(cva["n_sampled"]),
            relax_gap_mean=gap1, relax_gap_layer2_mean=gap2,
            nnz=int(S.nnz), n_pred=int(S.n_pred), n_row=int(S.n_row),
            dense_bytes=int(S.dense_bytes),
            **(hidden if (hidden and tg) else {}))))
    return rows


# ------------------------------------------------------------------ measure

def measure():
    t_start = time.perf_counter()
    rows, checks, stages = [], [], []
    # Training is cached (DESIGN2 Delta 2: the cache is a pure speed-up).  A
    # cached arm still COSTS its recorded training wall on a cold run, so it is
    # charged against the budget here -- otherwise the stage gates of §2.9 would
    # fire differently depending on whether the cache happened to be warm, and
    # the reported budget would be a fiction.
    charged = [0.0]

    def elapsed():
        return time.perf_counter() - t_start + charged[0]

    def remaining():
        return BUDGET - elapsed()

    def stamp(name, extra=""):
        el = elapsed()
        stages.append(dict(stage=name, elapsed_secs=float(el),
                           charged_cache_secs=float(charged[0])))
        print(f"[{el / 60:6.2f} min] {name} {extra}", flush=True)
        return el

    # ---------------------------------------------------------- (1) data
    print("[  0.00 min] stage 1: data", flush=True)
    data = M.load_mnist()
    if data is None:
        rows.append(_j(dict(kind="meta", data_available=False,
                            reason="every MNIST mirror failed")))
        checks.append(dict(name="D1 MNIST loads from a public mirror",
                           detail="every mirror failed; E9 without MNIST is not "
                                  "E9 and no substitute dataset was fabricated",
                           passed=False))
        return C.write_rows(ID, rows, meta=dict(
            data_available=False, checks=checks,
            wall_secs=float(time.perf_counter() - t_start)))
    d1 = data["d1"]
    checks.append(dict(
        name="D1 MNIST parses exactly (shapes, IDX magics, pixel range, 256 levels)",
        detail=f"shapes {d1['shapes']}; magics {d1['magics']}; "
               f"min 0.0 max 1.0; {d1['n_distinct']} distinct raw values; "
               f"zero fraction {d1['zero_fraction']:.5f}",
        passed=bool(d1["passed"])))
    stamp("data", f"mirror={data['mirror']} zero_frac={d1['zero_fraction']:.5f}")

    # ------------------------------------------------------ (2) G* selection
    Gstar, gscores = M.select_G(data)
    pwl_arm = "pwl" if Gstar == 5 else "pwl16grid"
    rows.append(_j(dict(kind="gstar", G_star=Gstar, arm=pwl_arm,
                        scores={str(g): gscores[g] for g in gscores},
                        rule="E7's rule, cheap version: higher held-out accuracy "
                             "on 20,000 images / 5 epochs, ties -> smaller G")))
    checks.append(dict(
        name="D2a G* selection recorded both scores and picked the argmax",
        detail="; ".join(f"G={g}: {gscores[g]['test_acc']:.4f}" for g in gscores)
               + f" -> G* = {Gstar}",
        passed=bool(Gstar == max(gscores, key=lambda g: (gscores[g]["test_acc"], -g)))))
    stamp("G* selection", f"G*={Gstar}")

    # -------------------------------------------------- (3) train (never gated)
    net_c, meta_c = M.trained_net("cubic", data)
    net_p, meta_p = M.trained_net(pwl_arm, data)
    for m in (meta_c, meta_p):
        if m["from_cache"]:
            charged[0] += float(m["wall_secs"])
    for m in (meta_c, meta_p):
        rows.append(_j(dict(kind="arm", **{k: v for k, v in m.items()
                                           if k != "iterates"})))
    checks.append(dict(
        name="D2b parameter counts match DESIGN2 §1.2",
        detail=f"cubic {meta_c['n_params']:,} (expected "
               f"{M.ARMS['cubic']['params']:,}, {meta_c['n_edges']:,} edges); "
               f"{pwl_arm} {meta_p['n_params']:,} (expected "
               f"{M.ARMS[pwl_arm]['params']:,})",
        passed=bool(meta_c["n_params"] == M.ARMS["cubic"]["params"]
                    and meta_p["n_params"] == M.ARMS[pwl_arm]["params"]
                    and meta_c["n_edges"] == M.ARMS["cubic"]["edges"])))
    checks.append(dict(
        name="D2c weight cache round-trips bit-for-bit (SHA-256)",
        detail=f"cubic {meta_c['weights_sha256'][:16]}... "
               f"{'OK' if meta_c['cache_roundtrip_ok'] else 'MISMATCH'}; "
               f"{pwl_arm} {meta_p['weights_sha256'][:16]}... "
               f"{'OK' if meta_p['cache_roundtrip_ok'] else 'MISMATCH'}",
        passed=bool(meta_c["cache_roundtrip_ok"] and meta_p["cache_roundtrip_ok"])))
    checks.append(dict(
        name="S8 cubic clean test accuracy >= 0.90",
        detail=f"measured {meta_c['test_acc']:.4f} on the full 10,000-image "
               f"test set ({pwl_arm}: {meta_p['test_acc']:.4f})",
        passed=bool(meta_c["test_acc"] >= 0.90)))
    stamp("train", f"cubic {meta_c['test_acc']:.4f} / {pwl_arm} "
                   f"{meta_p['test_acc']:.4f}")

    # ------------------------------------------ (4) validate_sparse (BLOCKING)
    s1 = M.validate_sparse()
    checks.append(dict(name=s1["name"], detail=s1["detail"], passed=s1["passed"]))
    rows.append(_j(dict(kind="validation", worst_abs_diff=s1["worst"],
                        passed=s1["passed"], rows=s1["rows"])))
    stamp("validate_sparse", f"worst |dense-sparse| = {s1['worst']:.2e}")
    if not s1["passed"]:
        print("S1 FAILED -- the sparse path is only allowed to exist because it "
              "is the same computation.  Nothing downstream runs.", flush=True)
        return C.write_rows(ID, rows, meta=dict(
            data_available=True, checks=checks, blocked_on="S1",
            wall_secs=float(time.perf_counter() - t_start)))

    # ------------------------------------------------------- test points (§2.3)
    pred_c = M.predict_batched(net_c, data["Xte"])
    pred_p = M.predict_batched(net_p, data["Xte"])
    Yte = data["Yte"]
    ok = np.where((pred_c == Yte) & (pred_p == Yte))[0]
    perm = np.random.default_rng(SEL_SEED).permutation(len(ok))
    sel = ok[perm[:N_IMAGES]]
    acc_c = float((pred_c == Yte).mean())
    acc_p = float((pred_p == Yte).mean())
    rows.append(_j(dict(kind="testpoints", n_ok=int(len(ok)), n_sel=int(len(sel)),
                        sel=sel.tolist(), seed=SEL_SEED,
                        clean_acc_cubic=acc_c, clean_acc_pwl=acc_p,
                        pwl_arm=pwl_arm)))
    print(f"    both arms correct on {len(ok)}/10000; {len(sel)} images drawn "
          f"with seed {SEL_SEED}", flush=True)

    pieces_c = net_c.layers[0].pieces()
    pieces_p = net_p.layers[0].pieces()
    knots_c, knots_p = pieces_c[0], pieces_p[0]

    # --------------------------------------------- S6: grouped == ungrouped
    d3 = []
    for arm, net, pcs in (("cubic", net_c, pieces_c), (pwl_arm, net_p, pieces_p)):
        x0 = data["Xte"][sel[0]]
        e = 4 / 255.0
        lo = np.maximum(x0 - e, 0.0)
        hi = np.minimum(x0 + e, 1.0)
        g = M.relax_layer_sparse(net.layers[0], lo, hi, group=True, pieces=pcs)
        u = M.relax_layer_sparse(net.layers[0], lo, hi, group=False, pieces=pcs)
        diff = max(float(np.max(np.abs(a - b))) for a, b in zip(g, u))
        d3.append(dict(arm=arm, idx=int(sel[0]), eps255=4, max_abs_diff=diff,
                       bit_identical=bool(all(np.array_equal(a, b)
                                              for a, b in zip(g, u)))))
    checks.append(dict(
        name="S6 grouped == ungrouped relaxation, bit-for-bit",
        detail="; ".join(f"{d['arm']}: max abs diff = {d['max_abs_diff']:.3e}, "
                         f"{'bit-identical' if d['bit_identical'] else 'DIFFERS'}"
                         for d in d3),
        passed=bool(all(d["bit_identical"] for d in d3))))
    rows.append(_j(dict(kind="grouping", checks=d3)))
    stamp("S6 grouping check")

    # -------------------------------------------- (5) mandatory cubic arm
    print("[stage 5] cubic arm, both tighten settings "
          f"({len(sel)} images x {len(EPS255)} eps)", flush=True)
    for k, idx in enumerate(sel):
        x0 = data["Xte"][idx]
        for e255 in EPS255:
            rows += _query(net_c, x0, e255 / 255.0, int(Yte[idx]), "cubic",
                           int(idx), pieces_c, knots_c)
        if (k + 1) % 10 == 0:
            print(f"    cubic {k + 1}/{len(sel)} images, "
                  f"{elapsed() / 60:.1f} min", flush=True)
    stamp("cubic arm")

    # ------------------------------------------------- (6) pwl verification
    rem = remaining()
    reduced = rem < 12 * 60
    eps_p = [2, 8] if reduced else EPS255
    print(f"[stage 6] {pwl_arm} arm, remaining {rem / 60:.1f} min, "
          f"reduced={reduced}, eps255={eps_p}", flush=True)
    rows.append(_j(dict(kind="gate", stage="pwl", ran=True, reduced=bool(reduced),
                        remaining_secs=float(rem), eps255=eps_p,
                        gate="remaining >= 12 min")))
    for k, idx in enumerate(sel):
        x0 = data["Xte"][idx]
        for e255 in eps_p:
            rows += _query(net_p, x0, e255 / 255.0, int(Yte[idx]), pwl_arm,
                           int(idx), pieces_p, knots_p)
        if (k + 1) % 10 == 0:
            print(f"    {pwl_arm} {k + 1}/{len(sel)} images, "
                  f"{elapsed() / 60:.1f} min", flush=True)
    stamp(f"{pwl_arm} arm")

    # ------------------------------------------------------ (7) exact probe
    probe = _exact_probe(rows, net_p, data, remaining(), pwl_arm)
    rows.append(_j(probe))
    stamp("exact probe", f"attempted={probe['attempted']}")

    # -------------------------------------------------------- (8) stretch arm
    rem = remaining()
    if rem < 25 * 60:
        rows.append(_j(dict(kind="stretch", ran=False,
                            remaining_secs=float(rem),
                            gate="remaining >= 25 min",
                            reason=f"only {rem / 60:.1f} min left of the "
                                   f"{BUDGET / 60:.0f}-min budget")))
        meta_s = None
        print(f"[stage 8] stretch arm SKIPPED ({rem / 60:.1f} min left)",
              flush=True)
    else:
        net_s, meta_s = M.trained_net("cubic16", data)
        if meta_s["from_cache"]:
            charged[0] += float(meta_s["wall_secs"])
        rows.append(_j(dict(kind="arm", **meta_s)))
        sel_s = sel[:N_STRETCH]
        pcs1 = net_s.layers[0].pieces()
        pcs2 = net_s.layers[1].pieces()
        pred_s = M.predict_batched(net_s, data["Xte"])
        acc_s = float((pred_s == Yte).mean())
        # Where do the hidden pre-activations actually land?  Layer 2 inherits
        # grid [0,1] from DESIGN2 §1.2, whose spline support is
        # [grid_min - k h, grid_max + k h]; outside it every layer-2 spline edge
        # is identically zero (Proposition 1) and gets no gradient.  Lemma 1's
        # requirement is about the layer's OWN inputs, and for a hidden layer
        # those are activations, not pixels.  Measured, not assumed:
        kn2 = net_s.layers[1].knots
        H = np.vstack([net_s.layers[0].forward(data["Xte"][i:i + 2000])
                       for i in range(0, 10000, 2000)])
        diag = dict(kind="stretch_diagnosis", arm="cubic16",
                    layer2_support=[float(kn2[0]), float(kn2[-1])],
                    hidden_min=float(H.min()), hidden_max=float(H.max()),
                    hidden_frac_in_support=float(((H >= kn2[0])
                                                  & (H <= kn2[-1])).mean()),
                    hidden_abs_mean=float(np.abs(H).mean()),
                    clean_acc=acc_s, chance=0.1,
                    trains=bool(acc_s > 0.5),
                    note="the depth-2 arm at the DESIGN2 §1.2 grid: measured "
                         "hidden-activation range vs layer 2's spline support")
        rows.append(_j(diag))
        print(f"    cubic16 hidden activations in "
              f"[{H.min():.2f}, {H.max():.2f}] vs layer-2 support "
              f"[{kn2[0]:.2f}, {kn2[-1]:.2f}]; "
              f"{100 * diag['hidden_frac_in_support']:.1f} % inside", flush=True)
        t_stretch = time.perf_counter()
        done, trunc = 0, None
        print(f"[stage 8] stretch arm cubic16 ({len(sel_s)} images x "
              f"{len(EPS255)} eps), clean acc {acc_s:.4f}", flush=True)
        for k, idx in enumerate(sel_s):
            if time.perf_counter() - t_stretch > 25 * 60:
                trunc = done
                break
            x0 = data["Xte"][idx]
            for e255 in EPS255:
                rows += _query(net_s, x0, e255 / 255.0, int(Yte[idx]), "cubic16",
                               int(idx), pcs1, pcs1[0], deep=pcs2)
            done += 1
            if (k + 1) % 5 == 0:
                print(f"    cubic16 {k + 1}/{len(sel_s)} images, "
                      f"{elapsed() / 60:.1f} min", flush=True)
        rows.append(_j(dict(kind="stretch", ran=True, n_images=int(done),
                            truncated_at=trunc, clean_acc=acc_s,
                            n_correct_clean=int((pred_s[sel_s] == Yte[sel_s]).sum()),
                            remaining_secs=float(rem),
                            split_truncated=False,
                            split_truncated_note=(
                                "max_stars truncation CANNOT occur in approx "
                                "mode: approx never splits, so there is no "
                                "frontier to cap.  False by construction, not "
                                "by test."))))
        stamp("stretch arm", f"{done} images" + (f", TRUNCATED at {trunc}"
                                                 if trunc is not None else ""))

    # ---------------------------------------------------------------- checks
    checks += _soundness_checks(rows)

    wall = elapsed()
    wall_real = time.perf_counter() - t_start
    E = M.ARMS["cubic"]["edges"]
    meta = dict(
        data_available=True, mirror=data["mirror"], sha256=data["sha256"],
        d1=d1, arms={a: M.ARMS[a] for a in M.ARMS}, pwl_arm=pwl_arm,
        G_star=Gstar, gstar_scores={str(g): gscores[g] for g in gscores},
        plan=[list(p) for p in M.PLAN], plan20=[list(p) for p in M.PLAN20],
        weights_sha256={meta_c["tag"]: meta_c["weights_sha256"],
                        meta_p["tag"]: meta_p["weights_sha256"],
                        **({meta_s["tag"]: meta_s["weights_sha256"]}
                           if meta_s else {})},
        train_wall_secs={meta_c["tag"]: meta_c["wall_secs"],
                         meta_p["tag"]: meta_p["wall_secs"],
                         **({meta_s["tag"]: meta_s["wall_secs"]}
                            if meta_s else {})},
        train_from_cache={meta_c["tag"]: meta_c["from_cache"],
                          meta_p["tag"]: meta_p["from_cache"],
                          **({meta_s["tag"]: meta_s["from_cache"]}
                             if meta_s else {})},
        clean_acc={"cubic": acc_c, pwl_arm: acc_p},
        dense_bytes=int((2 * 784 + 4 * E) * (784 + E) * 8),
        dense_shape=[2 * 784 + 4 * E, 784 + E],
        seeds=dict(select=SEL_SEED, attack=ATTACK_SEED, sample=SAMPLE_SEED,
                   net=0, plan=[p[2] for p in M.PLAN]),
        eps255=EPS255, n_images=N_IMAGES, n_stretch=N_STRETCH,
        budget_secs=BUDGET, wall_secs=float(wall),
        wall_secs_this_process=float(wall_real),
        charged_cache_secs=float(charged[0]), stages=stages,
        checks=checks)
    return C.write_rows(ID, rows, meta=_j(meta))


def _exact_probe(rows, net_p, data, remaining, pwl_arm):
    """§2.6c: one honest, capped attempt at kanverify's own ``mode='exact'``.

    The query chosen is the ``eps = 1/255`` pwl query with the smallest measured
    ``prod_p r_p``: the *branching* there is trivial, so what the clock measures
    is the **dense predicate** (``Star.bounds`` alone is ``2 x 784 = 1,568`` LPs
    against a ``1568 x 784`` matrix).  Those are different objections and the
    paper must not conflate them.
    """
    cand = [r for r in rows if r.get("kind") == "query" and r["arm"] == pwl_arm
            and r["eps255"] == 1 and r["tighten"]]
    if not cand:
        return dict(kind="exact_probe", attempted=False, capped=True,
                    reason=f"no {pwl_arm} query at eps=1/255 was run "
                           f"(the pwl stage was reduced)")
    best = min(cand, key=lambda r: (r["log2_exact_stars"], r["idx"]))
    prod = best["r_p_prod"]
    base = dict(kind="exact_probe", idx=int(best["idx"]), eps255=1,
                arm=pwl_arm, prod_r_p=prod,
                log2_exact_stars=best["log2_exact_stars"],
                r_p_max=best["r_p_max"], remaining_secs=float(remaining))
    if prod is None or prod > 4:
        return dict(base, attempted=False, capped=True,
                    reason=f"smallest prod_p r_p over the eps=1/255 queries is "
                           f"{prod}, above the gate of 4")
    if remaining < EXACT_PROBE_CAP:
        return dict(base, attempted=False, capped=True,
                    reason=f"only {remaining / 60:.1f} min left; the gate is "
                           f"{EXACT_PROBE_CAP / 60:.0f} min")
    if remaining - EXACT_PROBE_CAP < 25 * 60:
        return dict(base, attempted=False, capped=True,
                    reason=f"running the probe would leave "
                           f"{(remaining - EXACT_PROBE_CAP) / 60:.1f} min, below "
                           f"the stretch arm's 25-min gate; DESIGN2 §2.8 says "
                           f"the stretch arm wins that choice")
    from kanverify.reach import reach
    from kanverify.star import box_star
    x0 = data["Xte"][best["idx"]]
    e = 1 / 255.0
    lo = np.maximum(x0 - e, 0.0)
    hi = np.minimum(x0 + e, 1.0)
    t0 = time.perf_counter()
    try:
        stars, st = reach(net_p, box_star(lo, hi), mode="exact", max_stars=64)
        secs = time.perf_counter() - t0
        n_in = net_p.layers[0].n_in
        # Phase 1 calls Star.bounds on every distinct star of the split
        # frontier, and Star.bounds is 2*n_in LPs against the dense predicate.
        n_lp = 2 * n_in * len(stars)
        sparse = float(best["secs_relax"] + best["secs_lp"])
        return dict(base, attempted=True, capped=False, stars=int(len(stars)),
                    secs=float(secs), n_lp_bounds=int(n_lp), n_in=int(n_in),
                    exact=bool(st.exact), sparse_secs=sparse,
                    speedup=float(secs / max(sparse, 1e-12)),
                    note="Star.bounds alone costs 2 x 784 = 1,568 LPs per "
                         "frontier star against a dense 1568 x 784 predicate")
    except Exception as exc:                                    # noqa: BLE001
        return dict(base, attempted=True, capped=True,
                    secs=float(time.perf_counter() - t0),
                    reason=f"{type(exc).__name__}: {exc}")


def _soundness_checks(rows):
    q = [r for r in rows if r.get("kind") == "query"]
    out = []
    bad = [r for r in q if not (r["margin"] <= r["attack_margin"] + 1e-6)]
    out.append(dict(
        name="S2 certified margin <= attacked margin + 1e-6, every query",
        detail=f"{len(q) - len(bad)}/{len(q)} queries; worst excess "
               f"{max([r['margin'] - r['attack_margin'] for r in q], default=0.0):.3e}",
        passed=bool(not bad)))

    boxed = [r for r in q if r["box_sound"] is not None]
    badb = [r for r in boxed if not r["box_sound"]]
    # The width ratio divides by max(sampled width, 1e-12), so a network whose
    # logits are constant over the box (the cubic16 arm, whose second layer is
    # dead) gives a meaningless 1e8.  Those rows are excluded from the mean and
    # counted, rather than being allowed to swamp it.
    nd = [r for r in boxed
          if float(np.mean(np.asarray(r["samp_hi"])
                           - np.asarray(r["samp_lo"]))) > 1e-9]
    out.append(dict(
        name="S3 certified logit box contains the sampled one (tol 1e-7)",
        detail=f"{len(boxed) - len(badb)}/{len(boxed)} tighten=True queries "
               f"(the certified box is computed for tighten=True only, DESIGN2 "
               f"§2.4); mean width ratio "
               f"{_mean([r['width_ratio'] for r in nd]):.2f} over the "
               f"{len(nd)} queries with a non-degenerate sampled range "
               f"({len(boxed) - len(nd)} excluded: constant logits, so the "
               f"ratio divides by the 1e-12 floor)",
        passed=bool(not badb)))

    fal = [r for r in q if r["status"] == "FALSIFIED"]
    bnd = [r for r in fal if r["boundary_exact"]]
    badf = [r for r in fal if not r["boundary_exact"] and r["cex_confirmed"] is not True]
    out.append(dict(
        name="S4 every FALSIFIED carries a confirmed counterexample",
        detail=f"{len(fal) - len(bnd) - len(badf)}/{len(fal) - len(bnd)} "
               f"witness-bearing FALSIFIED rows confirmed; {len(bnd)} margin-0 "
               f"exact-boundary rows counted separately (Corollary 1)",
        passed=bool(not badf)))

    rob = [r for r in q if r["status"] == "ROBUST"]
    badr = [r for r in rob if not r["attack_margin"] > 0]
    out.append(dict(
        name="S5 every ROBUST query survives the attack (attack_margin > 0)",
        detail=f"{len(rob) - len(badr)}/{len(rob)} ROBUST rows; min attacked "
               f"margin over them "
               f"{min([r['attack_margin'] for r in rob], default=float('nan')):.4f}",
        passed=bool(not badr)))

    pair, viol, worst7 = {}, 0, 0.0
    for r in q:
        pair.setdefault((r["arm"], r["idx"], r["eps255"]), {})[r["tighten"]] = r
    n_pair = 0
    for k, v in pair.items():
        if True in v and False in v:
            n_pair += 1
            d = v[True]["margin"] - v[False]["margin"]
            worst7 = min(worst7, d)
            if d < -1e-9:
                viol += 1
    out.append(dict(
        name="S7 monotone tightening: margin(tighten=True) >= margin(False) - 1e-9",
        detail=f"{n_pair - viol}/{n_pair} paired queries; worst deficit "
               f"{worst7:.3e} (tightening adds predicate constraints, so it can "
               f"only raise a minimum; a violation would be an assembly bug)",
        passed=bool(viol == 0)))

    agg = _aggregate(rows)
    s9 = [a for a in agg if a["certified_fraction"] > a["empirical_robust_fraction"] + 1e-12]
    out.append(dict(
        name="S9 certified fraction never exceeds the empirical robust fraction",
        detail=f"{len(agg) - len(s9)}/{len(agg)} (arm, tighten, eps) cells; "
               f"max excess "
               f"{max([a['certified_fraction'] - a['empirical_robust_fraction'] for a in agg], default=0.0):+.3f}",
        passed=bool(not s9)))

    arms = [r for r in rows if r.get("kind") == "arm"]
    ok10 = all(a["n_params"] == M.ARMS[a["arm"]]["params"] for a in arms)
    out.append(dict(
        name="S10 parameter counts and weights_sha256 recorded per arm",
        detail="; ".join(f"{a['tag']} {a['n_params']:,} params "
                         f"sha {a['weights_sha256'][:12]}..." for a in arms),
        passed=bool(ok10 and all(a.get("weights_sha256") for a in arms))))
    return out


# --------------------------------------------------------------- aggregates

def _aggregate(rows):
    q = [r for r in rows if r.get("kind") == "query"]
    keys = sorted({(r["arm"], r["tighten"], r["eps255"]) for r in q},
                  key=lambda t: (t[0], not t[1], t[2]))
    out = []
    for arm, tg, e in keys:
        g = [r for r in q if r["arm"] == arm and r["tighten"] == tg
             and r["eps255"] == e]
        n = len(g)
        nr = sum(1 for r in g if r["status"] == "ROBUST")
        nf = sum(1 for r in g if r["status"] == "FALSIFIED")
        nu = sum(1 for r in g if r["status"] == "UNKNOWN")
        nb = sum(1 for r in g if r["boundary_exact"])
        emp = sum(1 for r in g if r["attack_margin"] > 0)
        lo95, hi95 = M.wilson(nr, n)
        ratios = [r["margin"] / r["attack_margin"] for r in g
                  if r["attack_margin"] > 1e-12]
        out.append(dict(
            kind="aggregate", arm=arm, tighten=bool(tg), eps255=e,
            eps=e / 255.0, n=n, n_robust=nr, n_falsified=nf, n_unknown=nu,
            n_boundary_exact=nb,
            certified_fraction=nr / n, decided_fraction=(nr + nf) / n,
            empirical_robust_fraction=emp / n,
            wilson_lo=lo95, wilson_hi=hi95,
            margin_mean=_mean([r["margin"] for r in g]),
            margin_median=_median([r["margin"] for r in g]),
            attack_margin_mean=_mean([r["attack_margin"] for r in g]),
            margin_ratio_mean=_mean(ratios),
            gap_mean=_mean([r["attack_margin"] - r["margin"] for r in g]),
            width_ratio_mean=_mean([r["width_ratio"] for r in g]),
            cert_width_mean=_mean([float(np.mean(np.asarray(r["cert_hi"])
                                                 - np.asarray(r["cert_lo"])))
                                   for r in g if r["cert_hi"] is not None]),
            samp_width_mean=_mean([float(np.mean(np.asarray(r["samp_hi"])
                                                 - np.asarray(r["samp_lo"])))
                                   for r in g if r["samp_hi"] is not None]),
            exact_edge_frac=_mean([r["exact_edges"] / r["E"] for r in g]),
            n_groups_mean=_mean([r["n_groups"] for r in g]),
            log2_stars_mean=_mean([r["log2_exact_stars"] for r in g]),
            log2_stars_min=min(r["log2_exact_stars"] for r in g),
            log2_stars_max=max(r["log2_exact_stars"] for r in g),
            r_p_max=max(r["r_p_max"] for r in g),
            secs_relax=_mean([r["secs_relax"] for r in g]),
            secs_lp=_mean([r["secs_lp"] for r in g]),
            secs_bounds=_mean([r["secs_bounds"] for r in g]),
            secs_attack=_mean([r["secs_attack"] for r in g]),
            secs_audit=_mean([r["secs_audit"] for r in g]),
            secs_relax2=_mean([r.get("secs_relax2") for r in g]),
            secs_hidden_bounds=_mean([r.get("secs_hidden_bounds") for r in g]),
            secs_query=_mean([r["secs_relax"] + r["secs_lp"] + r["secs_bounds"]
                              + r["secs_attack"]
                              + (r.get("secs_hidden_bounds") or 0.0)
                              + (r.get("secs_relax2") or 0.0)
                              + r["secs_audit"] for r in g]),
            nnz=g[0]["nnz"], n_pred=g[0]["n_pred"], n_row=g[0]["n_row"]))
    return out


# ------------------------------------------------------------------ figures

def _fig(payload):
    plt = C.setup_mpl()
    agg = _aggregate(payload["rows"])
    q = [r for r in payload["rows"] if r.get("kind") == "query"]
    meta = payload["meta"]
    pwl_arm = meta.get("pwl_arm", "pwl")

    style = [("cubic", True, C.OKABE[1], "o", "cubic, tighten=True"),
             ("cubic", False, C.OKABE[5], "s", "cubic, tighten=False"),
             (pwl_arm, True, C.OKABE[3], "^", f"{pwl_arm} (G*={meta['G_star']})"),
             ("cubic16", True, C.OKABE[2], "D", "cubic16 [784,16,10]")]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    ax = axes[0]
    # drawn back to front so the mandatory arm (cubic/tighten=True) sits on top
    # wherever curves coincide
    for arm, tg, col, mk, lab in reversed(style):
        g = sorted([a for a in agg if a["arm"] == arm and a["tighten"] == tg],
                   key=lambda a: a["eps255"])
        if not g:
            continue
        x = [a["eps255"] for a in g]
        n = g[0]["n"]
        ax.fill_between(x, [a["wilson_lo"] for a in g],
                        [a["wilson_hi"] for a in g], color=col, alpha=0.13,
                        linewidth=0)
        ax.plot(x, [a["empirical_robust_fraction"] for a in g], "--",
                color=col, marker=mk, ms=3.5, lw=1.1, alpha=0.9)
        ax.plot(x, [a["certified_fraction"] for a in g], "-", color=col,
                marker=mk, ms=5, lw=1.7, label=f"{lab}  (n={n})")
    ax.plot([], [], "--", color="0.35", lw=1.1,
            label="dashed: empirical robust fraction (the ceiling)")
    ax.set_xscale("linear")
    ax.set_xticks(EPS255)
    ax.set_xticklabels([str(e) for e in EPS255])
    ax.set_xlabel(r"$\epsilon \times 255$  ($L_\infty$, clipped to $[0,1]$)")
    ax.set_ylabel("fraction of queries")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("(a) certified fraction vs the attainable ceiling\n"
                 "solid: certified; shaded: Wilson 95 % interval", fontsize=9)
    ax.legend(fontsize=6.4, loc="lower left", ncol=1, handlelength=2.4)

    ax = axes[1]
    mks = {1: "o", 2: "s", 4: "^", 8: "D"}
    seen = set()
    for arm, tg, col, _mk, lab in style:
        for e in EPS255:
            g = [r for r in q if r["arm"] == arm and r["tighten"] == tg
                 and r["eps255"] == e]
            if not g:
                continue
            key = (arm, tg)
            ax.scatter([r["attack_margin"] for r in g], [r["margin"] for r in g],
                       s=11, marker=mks[e], facecolors="none", edgecolors=col,
                       linewidths=0.7, alpha=0.8,
                       label=(lab if key not in seen else None))
            seen.add(key)
    allv = ([r["attack_margin"] for r in q] + [r["margin"] for r in q])
    lim = (min(allv), max(allv))
    pad = 0.05 * (lim[1] - lim[0])
    ax.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad], "-",
            color="0.45", lw=0.9, zorder=0, label="y = x (certified = attained)")
    ax.axhline(0.0, color="0.75", lw=0.6, zorder=0)
    ax.set_xlim(lim[0] - pad, lim[1] + pad)
    ax.set_ylim(lim[0] - pad, lim[1] + pad)
    ax.set_xlabel("attacked margin (PGD, attainable)")
    ax.set_ylabel("certified margin (star LP)")
    ax.set_title("(b) certified vs attacked margin, one point per query\n"
                 "linear axes; marker = $\\epsilon$ (o 1, s 2, ^ 4, D 8 /255)",
                 fontsize=9)
    ax.legend(fontsize=6.0, loc="upper left")
    fig.tight_layout()
    return C.save_fig(fig, "f7_mnist_certified")


# ------------------------------------------------------------------- render

def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    if not meta.get("data_available", True):
        C.write_md(ID, _ascii(
            "# E9 -- certified MNIST\n\n**Not run: every MNIST mirror "
            "failed.**  E9 without MNIST is not E9; no substitute dataset "
            "was fabricated.\n"))
        return []
    figs = _fig(payload)
    agg = _aggregate(rows)
    q = [r for r in rows if r.get("kind") == "query"]
    arms = {r["tag"]: r for r in rows if r.get("kind") == "arm"}
    tp = next(r for r in rows if r.get("kind") == "testpoints")
    gs = next(r for r in rows if r.get("kind") == "gstar")
    val = next(r for r in rows if r.get("kind") == "validation")
    probe = next((r for r in rows if r.get("kind") == "exact_probe"), None)
    stretch = next((r for r in rows if r.get("kind") == "stretch"), None)
    gate_p = next((r for r in rows if r.get("kind") == "gate"), None)
    pwl_arm = meta["pwl_arm"]
    checks = meta["checks"]
    npass = sum(1 for c in checks if c["passed"])
    snd_ok = all(c["passed"] for c in checks
                 if c["name"].split()[0] in ("S2", "S3", "S4", "S5", "S9"))
    d1 = meta["d1"]

    def A(arm, tg=True):
        return sorted([a for a in agg if a["arm"] == arm and a["tighten"] == tg],
                      key=lambda a: a["eps255"])

    cub, cubF, pwl, c16 = A("cubic"), A("cubic", False), A(pwl_arm), A("cubic16")
    acc_c = meta["clean_acc"]["cubic"]
    acc_p = meta["clean_acc"][pwl_arm]

    def cert_rows(g, acc):
        return [dict(eps=f"{a['eps255']}/255", n=a["n"], rob=a["n_robust"],
                     fal=a["n_falsified"], unk=a["n_unknown"],
                     cf=a["certified_fraction"],
                     ci=f"[{a['wilson_lo']:.2f}, {a['wilson_hi']:.2f}]",
                     emp=a["empirical_robust_fraction"],
                     dec=a["decided_fraction"],
                     mm=a["margin_mean"], am=a["attack_margin_mean"],
                     gap=a["gap_mean"], wr=a["width_ratio_mean"],
                     ca=acc * a["certified_fraction"],
                     secs=a["secs_query"]) for a in g]

    CERT_COLS = [("eps", "eps", ""), ("n", "n", "d"), ("ROBUST", "rob", "d"),
                 ("FALSIFIED", "fal", "d"), ("UNKNOWN", "unk", "d"),
                 ("certified frac", "cf", ".2f"), ("Wilson 95 %", "ci", ""),
                 ("empirical robust", "emp", ".2f"),
                 ("mean margin", "mm", "+.4f"),
                 ("mean attacked", "am", "+.4f"), ("mean gap", "gap", ".4f"),
                 ("box width ratio", "wr", ".2f"),
                 ("cert. acc. est.", "ca", ".3f"), ("s/query", "secs", ".2f")]

    # --- branching table (§2.6b), pwl arm
    br = []
    for e in sorted({r["eps255"] for r in q if r["arm"] == pwl_arm}):
        g = [r for r in q if r["arm"] == pwl_arm and r["eps255"] == e
             and r["tighten"]]
        l2 = [r["log2_exact_stars"] for r in g]
        br.append(dict(eps=f"{e}/255", lo=min(l2), hi=max(l2),
                       med=float(np.median(l2)),
                       fr_lo=2 ** min(l2), fr_hi=2 ** max(l2),
                       strad=_mean([r["n_straddling"] for r in g]),
                       rmax=max(r["r_p_max"] for r in g)))

    # --- price of verifiability (§2.7): E7's own numbers, read, not typed.
    # E7 claim 8.6a reports held-out score RATIOS (pwl / cubic): error rate for
    # classification, RMSE for regression.  E9's comparable quantity is the
    # error-rate ratio on the full 10,000-image test set.
    e7_cls, e7_reg, e7_note = [], [], ""
    p7 = C.RESULTS / "e7_price.json"
    if p7.exists():
        try:
            h7 = [r for r in json.loads(p7.read_text())["rows"]
                  if r.get("kind") == "headline"]
            e7_cls = sorted([r for r in h7 if r["task_kind"] == "cls"],
                            key=lambda r: r["ratio_mean"])
            e7_reg = sorted([r for r in h7 if r["task_kind"] == "reg"],
                            key=lambda r: r["ratio_mean"])
            e7_note = (", ".join(f"`{r['task']}` {r['ratio_mean']:.2f}"
                                 for r in e7_cls)
                       + " for classification, up to "
                       + f"{e7_reg[-1]['ratio_mean']:.1f}x "
                       + f"(`{e7_reg[-1]['task']}`) for regression")
        except Exception:                                        # noqa: BLE001
            e7_note = "(results/e7_price.json unreadable)"
    else:
        e7_note = "(results/e7_price.json absent -- E7 has not been run here)"
    e9_ratio = (1.0 - acc_p) / max(1.0 - acc_c, 1e-12)

    price = [dict(arm="cubic (degree 3 + SiLU)", par=arms["cubic"]["n_params"],
                  acc=acc_c, dacc=0.0,
                  mm=_mean([a["margin_mean"] for a in cub]),
                  ee=_mean([a["exact_edge_frac"] for a in cub]),
                  secs=_mean([a["secs_query"] for a in cub]),
                  **{f"cf{a['eps255']}": a["certified_fraction"] for a in cub}),
             dict(arm=f"{pwl_arm} (degree 1, no base, G*={meta['G_star']})",
                  par=arms[pwl_arm]["n_params"], acc=acc_p,
                  dacc=(acc_p - acc_c) * 100,
                  mm=_mean([a["margin_mean"] for a in pwl]),
                  ee=_mean([a["exact_edge_frac"] for a in pwl]),
                  secs=_mean([a["secs_query"] for a in pwl]),
                  **{f"cf{a['eps255']}": a["certified_fraction"] for a in pwl})]
    PRICE_COLS = ([("arm", "arm", ""), ("params", "par", ","),
                   ("clean test acc", "acc", ".4f"),
                   ("delta (pts)", "dacc", "+.2f"),
                   ("mean cert. margin", "mm", "+.4f")]
                  + [(f"cert. frac {e}/255", f"cf{e}", ".2f") for e in EPS255]
                  + [("mean exact edges/E", "ee", ".3f"), ("s/query", "secs", ".2f")])

    timing = []
    for a in agg:
        timing.append(dict(cfg=f"{a['arm']}/tighten={a['tighten']}/{a['eps255']}/255",
                           relax=a["secs_relax"], lp=a["secs_lp"],
                           bounds=a["secs_bounds"], hid=a["secs_hidden_bounds"],
                           atk=a["secs_attack"], aud=a["secs_audit"],
                           tot=a["secs_query"]))

    E = M.ARMS["cubic"]["edges"]
    mean_groups = _mean([r["n_groups"] for r in q if r["arm"] == "cubic"])
    gap1 = _mean([a["gap_mean"] for a in cub if a["eps255"] == 1])
    gap8 = _mean([a["gap_mean"] for a in cub if a["eps255"] == 8])
    n_boundary = sum(a["n_boundary_exact"] for a in agg)
    slack = [a for a in agg
             if a["certified_fraction"] < a["empirical_robust_fraction"] - 1e-12]
    n_slack = len(slack)
    n_unknown = sum(a["n_unknown"] for a in agg)
    _boxed = [r for r in q if r["box_sound"] is not None]
    _nd = [r for r in _boxed
           if float(np.mean(np.asarray(r["samp_hi"])
                            - np.asarray(r["samp_lo"]))) > 1e-9]
    n_boxed, n_nondeg = len(_boxed), len(_nd)
    wr_nondeg = _mean([r["width_ratio"] for r in _nd]) or 0.0
    _pairs = [(a, b) for a in cub for b in cubF if a["eps255"] == b["eps255"]]
    abl = max(_pairs, key=lambda t: (t[0]["certified_fraction"]
                                     - t[1]["certified_fraction"],
                                     t[0]["gap_mean"] - t[1]["gap_mean"]))

    txt = f"""# E9 -- a KAN from the literature, certified at literature scale

`DESIGN2.md` §2.  Claims: theory §8.1 (soundness + tightness against an
attainable floor), §8.4 (Theorem 4's cost law, measured), §8.6 (the price of
verifiability at 784 inputs), §8.7 (a literature KAN).
Wall clock **{meta['wall_secs'] / 60:.1f} min** against a
{meta['budget_secs'] / 60:.0f}-min budget
({'over by %.1f min -- see "Timing" below' % (meta['wall_secs'] / 60 - meta['budget_secs'] / 60)
  if meta['wall_secs'] > meta['budget_secs'] else 'within budget'}).
MUST-PASS checks: **{npass}/{len(checks)}**.

## What this is, and what it is not

The architecture is not chosen by us.

1. **Alter, Lapid & Sipper, *On the Robustness of Kolmogorov--Arnold Networks:
   An Adversarial Perspective*, arXiv:2408.13809, TMLR 2025** evaluates
   fully-connected KANs (FCKAN) on **raw MNIST with 784 inputs** under FGSM,
   PGD, C&W, MIM, Square, SimBA, NES and AutoAttack, and closes by naming
   **formal robustness certificates for KANs an open problem**.  E9 is a
   certificate on that paper's model family, on that paper's dataset, at that
   paper's threat model ($L_\\infty$, $\\epsilon \\in \\{{1,2,4,8\\}}/255$).
   **We do not reproduce Alter et al.'s checkpoints -- we do not have them**;
   we train the same architecture family from scratch and say so here, in the
   same sentence in which the paper is cited.
2. The **`efficient-kan` reference implementation**, which is the
   parameterisation `kanverify` follows and the one `notes/kan-literature.md` §6
   records as the de-facto standard: **$G = 5$ cells, order $k = 3$, SiLU base
   branch, $\\varphi(x) = w_b\\,\\mathrm{{silu}}(x) + \\sum_i c_i B_i^{{(3)}}(x)$**,
   8 basis functions per edge.

**Grid range is a documented deviation.**  All arms use
`grid_min=0.0, grid_max=1.0` rather than efficient-kan's nominal $[-1,1]$.
Pixels live in $[0,1]$, so a grid on $[-1,1]$ would put the entire data range
in the left half of the support and waste half the cells (Lemma 1).  With
$G=5$, $k=3$ the spline support is
$[\\text{{grid\\_min}} - kh,\\ \\text{{grid\\_max}} + kh] = [-0.6, 1.6]$, so every
$\\epsilon$-ball used here ($\\epsilon \\le 8/255$, clipped to $[0,1]$) is
**strictly inside the support and the zero tails never bind**.

**Report the accuracy honestly.**  A `[784, 10]` KAN is a **spline GAM**: one
univariate spline per (pixel, class) pair and an unweighted sum, with **zero
interaction terms**.  ~92--94 % is what that model class is worth on MNIST.
This is a spline-GAM classifier, **not a convolutional model**, and none of the
numbers below should be read against CNN accuracies.

## Data (source for this run: `{meta['mirror']}`)

Mirrors, tried in this order, first success wins:
{" ; ".join(f"`{m}`" for m in M.MIRRORS)}.  `cache` means the four `.gz` files
were already on disk from an earlier call to the *same* loader; the SHA-256s
below are the provenance either way.  If **every** mirror had failed, E9 would
have written `data_available=False`, rendered a markdown saying so and exited 0
-- E9 without MNIST is not E9, and no substitute dataset is ever fabricated.


Pixels are `uint8 / 255.0` and nothing else -- **no mean/std normalisation** --
because a KAN edge is identically zero outside its grid and the grid covers
$[0,1]$ exactly.

- shapes {d1['shapes']}, IDX magics {list(d1['magics'].values())}
- `Xtr.min() == 0.0`, `Xtr.max() == 1.0`, **{d1['n_distinct']} distinct raw
  pixel values**
- **zero fraction {d1['zero_fraction']:.5f}** -- the sparsity that makes the
  grouped relaxation pay: {mean_groups:.0f} distinct clipped intervals for 784
  coordinates, on average, over the cubic arm's queries.
- SHA-256 of the four `.gz` files, from `meta.sha256`:
  {chr(10).join("  - `%s`  `%s`" % (k, v) for k, v in meta["sha256"].items())}

## Networks

`G*` chosen mechanically (E7's rule, cheap version: degree-1/no-base at
$G \\in \\{{5, 16\\}}$ on the **first 20,000** training images for 5 epochs, higher
held-out accuracy wins, ties -> smaller $G$).  This is a **cheap proxy**, not
the full run: it trains on a third of the data for half the epochs.

{C.md_table([dict(G=g, acc=v['test_acc'], par=v['n_params'], s=v['secs'])
             for g, v in sorted(gs['scores'].items(), key=lambda kv: int(kv[0]))],
            [("G", "G", ""), ("selector test acc", "acc", ".4f"),
             ("params", "par", ","), ("selector s", "s", ".0f")])}
**G\\* = {meta['G_star']}** -> arm `{pwl_arm}`.

Training is `kanverify`'s own `KAN.fit` (Adam + softmax cross-entropy), `batch=128`
(a full-batch step at 60k x 784 makes `bspline_basis` allocate
`(60000, 784, 11)` float64 = 4.1 GB for the order-0 array alone; batching is a
memory requirement, not a taste), nine epochs on the **full 60,000-image
training set** in three staged calls
`{meta['plan']}` = (lr, epochs, seed).

{C.md_table([dict(arm=t, par=a['n_params'], ed=a['n_edges'],
                  tr=a['train_acc'], te=a['test_acc'], s=a['wall_secs'],
                  sha=a['weights_sha256'][:12] + "...")
             for t, a in arms.items()],
            [("arm", "arm", ""), ("params", "par", ","), ("edges", "ed", ","),
             ("train acc", "tr", ".4f"), ("test acc (10,000)", "te", ".4f"),
             ("train wall s", "s", ".0f"), ("weights SHA-256", "sha", "")])}

## Why a sparse star path exists (§1.4)

kanverify's `_lift_relaxed` builds a dense predicate of shape
`(2 n_in + 4 E, n_in + E)` with `E = n_out * n_in = {E:,}`; at `n_in = 784` that
is **{meta['dense_shape'][0]:,} x {meta['dense_shape'][1]:,} float64 =
{meta['dense_bytes']:,} B ({meta['dense_bytes'] / 2**30:.2f} GiB) for one star**,
before any LP -- and `Star.bounds` would additionally solve `2 x 784 = 1,568`
LPs against it just to recover input coordinate ranges that, for a box, are
known in closed form.  That number is computed in the script and **never
allocated**.  `KANSparseStar` stores the same program sparsely; the precedent is
**SparseImageStar (Tran et al., StarV, CAV 2025)**.  Two structural facts make
it exact rather than an approximation: the input set is a box, so the coordinate
ranges *are* `lo, hi` (zero LPs); and `box_star` makes predicate variable `i`
**be** input coordinate `i` while the lift only *appends*, so the whole
predicate is a box **except** the tighten rows.  The measured program:
**{cub[0]['n_row']:,} rows x {cub[0]['n_pred']:,} columns with
{cub[0]['nnz']:,} non-zeros = {100 * cub[0]['nnz'] / (cub[0]['n_row'] * cub[0]['n_pred']):.3f} %
dense**.  **Nothing in `kanverify/` was modified.**

**S1, blocking and run before any measurement**: on
{len(val['rows'])} configurations (2 arm shapes x 3 seeds x 2 `tighten`
settings, `KAN([10,3])`, `eps=0.05`), every certified bound and every margin
from the sparse path agrees with kanverify's dense `reach(..., mode="approx")` to
**{val['worst_abs_diff']:.2e}** (tolerance 1e-9).  The sparse path is only
allowed to exist because it is the same computation.

## Mode is `approx`, and cannot be otherwise

`hybrid` splits the predicate on knot cells for *every* input coordinate --
$\\prod_p r_p$ stars (Lemma 4(4)), measured below.  `exact` additionally requires
`degree=1, use_base=False`, so it is unavailable for `cubic` at any input width:
`reach_layer` **raises**, and that is correct behaviour, not a bug to work
around.  A *sparse hybrid* -- splitting only on the handful of knot-straddling
coordinates -- would be affordable at the two smallest radii and would close
most of the (already small) gap to the attack; it is **future work, not a
result**, because the frontier reaches $10^{{11}}$ by $\\epsilon = 8/255$ and a
method that works only at the smallest radius is not a contribution.

## Test points (§2.3)

`pred_cubic == Yte & pred_pwl == Yte` gives **{tp['n_ok']:,} / 10,000** images
both arms classify correctly; **{tp['n_sel']}** are drawn from it with
`default_rng({tp['seed']})`.  Intersecting the two correct-sets makes the arms
comparable **on identical inputs**.  Clean accuracies on the full test set:
cubic **{acc_c:.4f}**, `{pwl_arm}` **{acc_p:.4f}**.
The input box is `lo = max(x0 - eps, 0)`, `hi = min(x0 + eps, 1)` -- the
standard image-domain clip.  It only **shrinks** the box, so it is sound, and it
is what every MNIST robustness number in the literature (including Alter et
al.'s) means.

## Certified fractions -- `cubic`, tighten=True (the headline)

{C.md_table(cert_rows(cub, acc_c), CERT_COLS)}
## The tighten ablation -- `cubic`, tighten=False (same 200 queries, **same relaxation**)

{C.md_table(cert_rows(cubF, acc_c), CERT_COLS)}
## `{pwl_arm}` -- the exactly-verifiable sibling, also in approx mode

{C.md_table(cert_rows(pwl, acc_p), CERT_COLS)}
"""

    if c16:
        st = stretch or {}
        hid = [r for r in q if r["arm"] == "cubic16" and r.get("hidden_width_mean")]
        acc_s = st.get("clean_acc")
        dg = next((r for r in rows if r.get("kind") == "stretch_diagnosis"), {})
        if dg and not dg.get("trains", True):
            txt += f"""## Stretch arm `[784, 16, 10]` -- **the network does not train, and here is why**

**Report the measurement, not the story we hoped for.**  Trained by the §1.2
plan at the §1.2 grid, `cubic16` reaches a clean test accuracy of
**{dg['clean_acc']:.4f}** -- *below* the {dg['chance']:.2f} chance level of a
10-class problem.  The certified fractions in the table below are therefore
**cost measurements on a network that has not learned the task**, and no
robustness claim is made from them.  The verification numbers (LP counts, LP
timings, `nnz` growth, hidden-interval widths) are unaffected by the weights and
are the reason the arm is still reported; the *certified fractions* are not.

The cause is measured, not guessed.  `DESIGN2` §1.2 fixes `grid_min = 0.0,
grid_max = 1.0` for **all** arms, justified by Lemma 1 on the ground that
*pixels* live in $[0,1]$.  That argument is about a layer's **own inputs**, and
for a *hidden* layer those inputs are activations, not pixels.  Measured on all
10,000 test images: the layer-1 outputs span
**[{dg['hidden_min']:.2f}, {dg['hidden_max']:.2f}]** (mean absolute value
{dg['hidden_abs_mean']:.2f}) against layer 2's spline support
**[{dg['layer2_support'][0]:.2f}, {dg['layer2_support'][1]:.2f}]**, with only
**{100 * dg['hidden_frac_in_support']:.1f} %** of hidden activations inside it.
Outside that support every layer-2 spline edge is *identically zero*
(Proposition 1) and therefore receives no gradient, so the second layer is
almost entirely dead from initialisation.

This is precisely **E7 §13's hidden-unit death mode**, and it is the same
mechanism §2.7 below invokes -- there stated as the reason the price of
verifiability *cannot* appear at depth 1.  E9 measures both halves: the death
mode is absent at depth 1 (inputs pinned in $[0,1]$ by the data) and dominant at
depth 2 (activations pinned nowhere).  **The price of verifiability is a
function of depth and of where activations land**, and this arm is the
strongest evidence in the experiment for that sentence.  Fixing it would need a
grid chosen for the hidden range -- a change to `DESIGN2` §1.2, not a decision
this runner is permitted to make, and not one that would be honest to make
silently after seeing the result.

"""
        txt += f"""## Stretch arm `[784, 16, 10]` -- the cost of depth (§2.8)

{C.md_table(cert_rows(c16, acc_s or 0.0), CERT_COLS)}
The mandatory arm is **depth-1**, where the margin decomposes into independent
univariate terms and a specialised interval baseline is essentially optimal
(E10 §3.1a measures exactly that).  The stretch arm is the arm where depth --
and the star's advantage with it -- reappears.

- clean test accuracy **{acc_s:.4f}** on 10,000 images
  ({st.get('n_correct_clean')}/{N_STRETCH} of the selected images classified
  correctly), {arms.get('cubic16', {}).get('n_params', 0):,} params,
  {arms.get('cubic16', {}).get('n_edges', 0):,} edges;
  **{st.get('n_images')}** of {N_STRETCH} images certified
  {"(TRUNCATED at %d by the stage's own 25-min cap)" % st['truncated_at']
   if st.get('truncated_at') is not None else "(no truncation)"}.
- **hidden coordinate ranges cost {_mean([r['secs_hidden_bounds'] for r in hid]):.2f} s
  per query = {hid[0]['n_hidden_lp']} sparse LPs at
  {_mean([r['secs_per_hidden_lp'] for r in hid]) * 1000:.0f} ms each.**  That is
  the number the paper should quote for depth at scale, and it is reported
  separately for exactly that reason.
- hidden interval width: mean {_mean([r['hidden_width_mean'] for r in hid]):.3f},
  max {max(r['hidden_width_max'] for r in hid):.3f}.  Layer-1 mean relaxation
  gap {_mean([r['gap_layer1_mean'] for r in hid]):.3e}; layer-2 mean relaxation
  gap {_mean([r['gap_layer2_mean'] for r in hid]):.3e} -- the layer-2 gap is what
  the hidden interval's width buys.
- **The `box width ratio` column above is not readable for this arm and must not
  be quoted.**  With layer 2 dead the network's logits are near-constant over
  the whole box, so the *sampled* range collapses
  (mean sampled logit width {_mean([a['samp_width_mean'] for a in c16]):.2e})
  and the ratio divides by the `1e-12` floor.  The absolute numbers are the
  readable ones: mean certified logit width
  {_mean([a['cert_width_mean'] for a in c16]):.2e}.  The certified box is tight
  in absolute terms; the ratio is an artefact of a degenerate denominator.
- layer 2's generator block is $A_2 V_1$, so its tighten rows are **denser**
  (row $q$ of $V_1$ carries $784 + 784$ non-zeros): the depth-2 program is
  {c16[0]['n_row']:,} x {c16[0]['n_pred']:,} with **{c16[0]['nnz']:,} non-zeros**
  against {cub[0]['nnz']:,} for depth 1.  The growth *is* the measurement.
- **`split_truncated = False` by construction.**  `max_stars` truncation
  **cannot occur in approx mode** -- approx never splits, so there is no
  frontier to cap.  This is not a cap that was tested and not hit.

"""
    elif stretch is not None:
        txt += f"""## Stretch arm `[784, 16, 10]` -- **skipped**

Gate `{stretch.get('gate')}` failed: {stretch.get('reason')}
(`remaining_secs = {stretch.get('remaining_secs', 0):.0f}`).  A skipped stage is
a row in the JSON and a line here, never a silence.

"""

    txt += f"""## Why `exact` is out of reach -- measured, not asserted (§2.6)

**(a) The cubic arm can never be exact, at any input width.**  `degree=3` +
`use_base=True` is not piecewise affine, so `reach_layer` raises on
`mode="exact"`.  One line, no measurement needed.

**(b) The pwl arm: count the branching factor.**  Lemma 4(4) makes the exact
frontier after one layer $\\prod_p r_p$, with $r_p$ the number of pieces of the
global partition that $[lo_p, hi_p]$ meets.  Measured over the
{pwl[0]['n'] if pwl else 0} queries per radius:

{C.md_table(br, [("eps", "eps", ""), ("min log2 prod r_p", "lo", ".1f"),
                 ("median", "med", ".1f"), ("max", "hi", ".1f"),
                 ("frontier (min)", "fr_lo", ".3g"),
                 ("frontier (max)", "fr_hi", ".3g"),
                 ("mean straddling pixels", "strad", ".1f"),
                 ("max r_p", "rmax", "d")])}
The worst case as **theory** is $(G + 2k + 2)^{{784}}$: with $G = {meta['G_star']}$
and $k = {M.ARMS[pwl_arm]['kw']['degree']}$ (this arm's grid) that is
${meta['G_star'] + 2 * M.ARMS[pwl_arm]['kw']['degree'] + 2}^{{784}}$, and
$13^{{784}}$ at the cubic arm's $k = 3$ -- where `exact` is unavailable at any
width anyway, by (a).  The measured exponent as **fact** is the table above.  Most
$\\epsilon$-balls sit inside a single knot cell, so the exponent is the number of
**knot-straddling** pixels, and that number grows with $\\epsilon$.  This is
strictly better and more defensible than a blanket $2^{{784}}$ -- and it is still
fatal at the larger radii: the method is out of reach there for the same reason
a ReLU network's $2^m$ frontier is, and no amount of sparse storage helps.

**(c) One honest attempt, capped.**  """
    if probe is None:
        txt += "No probe row was produced.\n\n"
    elif not probe.get("attempted"):
        txt += (f"`attempted=False`, `capped=True`.  Reason: "
                f"{probe.get('reason')}.  The candidate was test image "
                f"{probe.get('idx')} at $\\epsilon = 1/255$ with "
                f"$\\prod_p r_p = {probe.get('prod_r_p')}$ "
                f"($\\log_2 = {probe.get('log2_exact_stars', 0):.1f}$).\n\n")
    else:
        txt += (f"Ran `reach(net, box_star(lo, hi), mode='exact', max_stars=64)` "
                f"on test image {probe['idx']} at $\\epsilon = 1/255$, the query "
                f"with the smallest measured $\\prod_p r_p = {probe['prod_r_p']:.0f}$: "
                f"**{probe.get('stars', 0)} stars, {probe.get('secs', 0):.1f} s, "
                f"{probe.get('n_lp_bounds', 0):,} bound LPs**, `exact="
                f"{probe.get('exact')}`.  The **same query on the sparse path "
                f"costs {probe.get('sparse_secs', 0):.2f} s** (relaxation + "
                f"margin LPs), a **{probe.get('speedup', 0):.0f}x** difference "
                f"on a query where the branching is trivial.  This is the query "
                f"where the *frontier* is trivial but the *dense predicate* is "
                f"not -- `Star.bounds` alone costs `2 x 784 = 1,568` LPs against "
                f"a `1568 x 784` matrix -- so the measurement separates \"the "
                f"branching explodes\" from \"the dense linear algebra "
                f"explodes\".  They are different objections and the paper must "
                f"not conflate them.\n\n")

    txt += f"""## The price of verifiability at n = 784 (§2.7)

{C.md_table(price, PRICE_COLS)}
Measured delta: **{acc_c:.4f} -> {acc_p:.4f} = {(acc_p - acc_c) * 100:+.2f}
accuracy points at {100 * (1 - arms[pwl_arm]['n_params'] / arms['cubic']['n_params']):.0f} %
{'fewer' if arms[pwl_arm]['n_params'] < arms['cubic']['n_params'] else 'more'}
parameters** ({arms[pwl_arm]['n_params']:,} vs {arms['cubic']['n_params']:,}).

Compared like with like against E7 (`results/e7_price.json`, claim 8.6a, which
reports held-out score **ratios**, `pwl / cubic` -- error rate for
classification, RMSE for regression, both read from that file here and not
typed): {e7_note}.  E9's comparable number is the error-rate ratio on the full
10,000-image test set, **{e9_ratio:.2f}x**
({(1 - acc_p) * 100:.2f} % vs {(1 - acc_c) * 100:.2f} % error).
**E9 extends E7's classification column to 784 inputs
{'and lands inside its range' if e7_cls and e7_cls[0]['ratio_mean'] <= e9_ratio <= e7_cls[-1]['ratio_mean'] else 'with a ratio outside the 2-D range, which the table above shows in full'},
and it does not contradict the regression column.**

**The accuracy price is small; the *robustness* price is not, and it is not a
verification artefact.**  At $\\epsilon = 1/255$ the certified fraction is
{cub[0]['certified_fraction']:.2f} for `cubic` against
{pwl[0]['certified_fraction']:.2f} for `{pwl_arm}`, and the gap widens with
$\\epsilon$ ({cub[2]['certified_fraction']:.2f} vs
{pwl[2]['certified_fraction']:.2f} at 4/255).  That could be the bound's fault
or the network's, and the attainable floor settles it: for `{pwl_arm}` the
certified fraction **equals the empirical robust fraction at every radius**
({", ".join(f"{a['certified_fraction']:.2f} vs {a['empirical_robust_fraction']:.2f}" for a in pwl)}),
so the verifier decides every one of those queries and the missing robustness is
in the **network**, not in the relaxation.  The degree-1/no-base arm buys its
{-(acc_p - acc_c) * 100:.2f}-point accuracy price at a much larger true
robustness cost.  This is a finding about the arm, not about the method, and it
is the kind of thing only a certificate *plus* an attack can separate.

*Mechanism, stated as the reading of E7 + E9 that it is.*  At 784 inputs a
single KAN layer is a spline GAM, so the hidden-unit death mode E7 §13
identified -- a unit whose pre-activations drift off the grid gets no gradient,
and the SiLU branch that would rescue it is exactly what this arm removes --
**cannot occur**: there is no hidden layer, and the inputs are pinned in $[0,1]$
by the data.  The price of verifiability is therefore a function of **depth and
of where activations land**, not of the spline degree as such.  We deliberately
do **not** train a pwl `[784,16,10]` to test that (out of budget, out of scope);
the depth-2 accuracy question is left to E7's existing evidence.

## Soundness audit -- which harness, and why (Delta 3)

`common.py`'s harness **must not** be used at $n = 784$:
`C.certified_vs_attainable` calls `net.forward` on one `(20000, 784)` array and
`bspline_basis` materialises `(20000, 784, 11)` float64 = **1.4 GB**;
`C.attack_margin` runs {40 * 2 * 784:,} single-point forwards per query and its
coordinate climb at step $\\epsilon/4$ is a hopeless attack in 784 dimensions.
E9 therefore uses `experiments/mnist.py`'s replacements: **PGD on the true
margin** (signed-gradient descent from 4 starts x 25 steps against each of the
3 runner-up classes, gradients from kanverify's own exact backward pass, plus 256
uniform points and the two sign corners -- {_mean([r['attack_n_forward'] for r in q]):.0f}
forwards per query, {_mean([a['secs_attack'] for a in agg]):.2f} s), and a
sampling floor of {q[0]['n_sampled']:,} points per query (uniform + both sign
corners + every PGD iterate, which are the points most likely to be extremal).
**The audit is re-implemented, never skipped.**  A full $2^{{784}}$ corner
enumeration is not available and its absence is stated rather than hidden: this
is a **floor**, so `sound=False` would be a proof of unsoundness while
`sound=True` is only a failure to refute.

{C.md_table([dict(name=c["name"], v="PASS" if c["passed"] else "**FAIL**",
                  d=c["detail"]) for c in checks],
            [("check", "name", ""), ("", "v", ""), ("measured", "d", "")])}
*Reading S3's width ratio.*  The ratio divides by
`max(sampled width, 1e-12)`, so a network whose logits are constant over the box
-- the `cubic16` arm, whose second layer is dead -- contributes a meaningless
$10^8$ and swamps the mean quoted in the row above.  Recomputed here from the
cached rows over the {n_nondeg} of {n_boxed} certified boxes with a
non-degenerate sampled range, the mean width ratio is **{wr_nondeg:.2f}**
(`cubic` {_mean([a['width_ratio_mean'] for a in cub]):.2f},
`{pwl_arm}` {_mean([a['width_ratio_mean'] for a in pwl]):.2f}).  The pass/fail
verdict is unaffected: S3 tests containment, not the ratio.

## Timing (measured, per query)

{C.md_table(timing, [("configuration", "cfg", ""), ("relax s", "relax", ".2f"),
                     ("margin LPs s", "lp", ".2f"), ("bound LPs s", "bounds", ".2f"),
                     ("hidden bound LPs s", "hid", ".2f"),
                     ("PGD attack s", "atk", ".2f"),
                     ("sampling audit s", "aud", ".2f"),
                     ("total s", "tot", ".2f")])}
Stage totals (cumulative): {", ".join(f"{s['stage']} {s['elapsed_secs'] / 60:.1f} min"
                                      for s in meta['stages'])}.

**Budget accounting, stated because it is easy to fake.**  Training is cached
(Delta 2: the cache is a pure speed-up, and the SHA-256 round trip catches any
divergence), so this process spent
{meta['wall_secs_this_process'] / 60:.1f} min of real time.  A cached arm still
*costs* its recorded training wall on a cold run, so those walls are **charged
against the budget** ({meta['charged_cache_secs'] / 60:.1f} min charged:
{", ".join(f"{k} {v:.0f} s" for k, v in meta['train_wall_secs'].items())}) and
every gate in §2.9 fired on the charged clock, exactly as it would have on a
cold run.  The **{meta['wall_secs'] / 60:.1f} min** headline is that
cold-run-equivalent total.
{'DESIGN2 §2.8 budgets the stretch arm at ~20 min for its 80 queries and does not budget training the stretch network itself; that network cost %.1f min, which is the whole of the overrun above. The gate of §2.9 was evaluated *before* the stage, as specified, and the stage then cost what it cost.' % (meta['train_wall_secs'].get('cubic16', 0) / 60) if meta['train_wall_secs'].get('cubic16') and meta['wall_secs'] > meta['budget_secs'] else ''}

## Reading the table

- **Soundness is the load-bearing claim and it
  {'held on every query' if snd_ok else '**FAILED** -- read the check table above before anything else'}.**
  {len(q)} queries; the certified margin never exceeded the attacked one (worst
  excess {max([r['margin'] - r['attack_margin'] for r in q]):.2e}, S2), the
  certified logit box always contained the sampled one
  ({sum(1 for r in q if r['box_sound'])} boxes checked, S3), every `ROBUST`
  survived the attack (S5), and the certified fraction never exceeded the
  empirical robust fraction at the same radius (S9).  A failing check is a
  result here, reported and not suppressed: {npass}/{len(checks)} pass.
- **Approx mode is decision-complete here, and that is the strongest number in
  the table.**  A certified fraction *below* the empirical robust fraction is
  exactly the over-approximation's cost, and it is
  {n_slack} of {len(agg)} (arm, tighten, radius) cells:
  {"; ".join(f"`{a['arm']}` tighten={a['tighten']} at {a['eps255']}/255: {a['certified_fraction']:.2f} vs {a['empirical_robust_fraction']:.2f}" for a in slack) or "none"}.
  Everywhere else the star LP certifies **every** point PGD failed to break, so
  `UNKNOWN` is empty ({n_unknown} UNKNOWN verdicts in {len(q)} queries) and the
  relaxation costs nothing in decisions at this scale.
- **Tightness, measured against an attainable floor.**  At
  $\\epsilon = 1/255$ the mean gap between the certified and the attacked margin
  is **{gap1:.4f}**; at $\\epsilon = 8/255$ it is **{gap8:.4f}**.  The certified
  box is on average **{_mean([a['width_ratio_mean'] for a in cub]):.2f}x** the
  width of the sampled one.
- **The tighten ablation is free and it matters.**  Both settings are answered
  from **one** relaxation pass -- only the LP differs -- so the comparison
  isolates Lemma 8's concrete-range rows exactly.  Certified fraction at
  $\\epsilon = {abl[0]['eps255']}/255$ (the radius where it bites hardest):
  {abl[0]['certified_fraction']:.2f} with tightening vs
  {abl[1]['certified_fraction']:.2f} without, mean margin
  {abl[0]['margin_mean']:+.4f} vs {abl[1]['margin_mean']:+.4f}.  Across all four
  radii the mean certified-vs-attacked gap is
  {_mean([a['gap_mean'] for a in cub]):.4f} with tightening against
  {_mean([a['gap_mean'] for a in cubF]):.4f} without, a
  {_mean([a['gap_mean'] for a in cubF]) / max(_mean([a['gap_mean'] for a in cub]), 1e-12):.1f}x
  reduction bought with
  {_mean([a['secs_lp'] for a in cub]) - _mean([a['secs_lp'] for a in cubF]):.2f} s
  more LP time per query.  S7 confirms the direction is monotone on **every**
  paired query.
- **Certified accuracy, with all three numbers and none quoted alone.**  The
  {tp['n_sel']} queries are drawn from the *correctly-classified* set, so the
  certified fraction is a **conditional** probability.  At
  $\\epsilon = {cub[0]['eps255']}/255$: clean accuracy
  {acc_c:.4f} on 10,000 images x certified fraction
  {cub[0]['certified_fraction']:.2f} ({cub[0]['n_robust']}/{cub[0]['n']}, Wilson
  95 % [{cub[0]['wilson_lo']:.2f}, {cub[0]['wilson_hi']:.2f}]) =
  **{acc_c * cub[0]['certified_fraction']:.3f}** certified accuracy, Wilson
  interval [{acc_c * cub[0]['wilson_lo']:.3f}, {acc_c * cub[0]['wilson_hi']:.3f}]
  carried through the product.  This is **not** a measurement on 10,000 images
  and must never be presented as one.
- **{n_boundary} margin-0 exact-boundary rows** (Corollary 1: an exact
  relaxation with a certified minimum of 0 fails the *strict* property with no
  misclassified witness) are counted separately from witness-bearing
  `FALSIFIED` rows, as S4 requires.
- **Grouping is memoisation, and it is checked as such.**  784 coordinates fall
  into {mean_groups:.0f} distinct clipped intervals on average, and `group=True`
  reproduces `group=False` **bit-for-bit** (S6), so the speed-up costs nothing
  in the certificate.
- **The exact-edge fraction is the pwl arm's whole story.**  `{pwl_arm}` relaxes
  {100 * _mean([a['exact_edge_frac'] for a in pwl]):.1f} % of its
  {E:,} edges *exactly* (the affine short-circuit), against
  {100 * _mean([a['exact_edge_frac'] for a in cub]):.1f} % for `cubic`, which is
  why its relaxation costs {_mean([a['secs_relax'] for a in pwl]):.2f} s against
  {_mean([a['secs_relax'] for a in cub]):.2f} s.

## Figures

`results/figures/f7_mnist_certified.pdf` / `.png`

- **(a)** certified fraction vs $\\epsilon \\times 255$ (linear axis, ticks at
  1/2/4/8), solid with markers, Wilson 95 % shaded; **dashed in the same colour**
  is the empirical robust fraction (1 - PGD success) -- the **ceiling** the
  certified curve must sit under, and S9 confirms it does.
- **(b)** certified vs attacked margin, one point per query, colour by
  configuration and marker by $\\epsilon$, with the $y = x$ diagonal drawn.
  **Linear axes** (margins straddle 0, so a log axis is not available).
  {'Every point lies on or below the diagonal; that is S2, drawn.'
   if snd_ok else 'Any point ABOVE the diagonal is an S2 violation -- see the check table.'}

## Reproducibility

Every RNG is seeded with a literal that appears in `DESIGN2.md`: network seed 0,
training plan seeds {meta['seeds']['plan']}, test-point draw
`default_rng({SEL_SEED})`, PGD `default_rng({ATTACK_SEED} + idx)`, sampler
`default_rng({SAMPLE_SEED} + idx)`.  Weights are cached with a SHA-256 of the
concatenated float64 bytes of every `coef` and `w_base` in layer order
({", ".join(f"`{k}` {v[:12]}..." for k, v in meta['weights_sha256'].items())}),
and the cache round trip is checked bit-for-bit.  `--render-only` rebuilds this
file and both figures from `results/{ID}.json` and measures nothing.  No
784-vector is stored in any row: the test-set `idx` reconstructs `x0` exactly
and witnesses are recorded as scalar summaries
(`attack_x_linf`, `attack_x_is_vertex`, `attack_pred`), so the JSON stays
reviewable.
"""
    C.write_md(ID, _ascii(txt))
    return figs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown and figures from the JSON cache")
    args = ap.parse_args()
    payload = C.read_rows(ID) if args.render_only else measure()
    figs = render(payload)
    checks = payload["meta"].get("checks", [])
    n_fail = sum(1 for c in checks if not c["passed"])
    wrote = [f"results/{ID}.md"] + figs
    if not args.render_only:
        wrote.insert(0, f"results/{ID}.json")
    print("wrote " + ", ".join(str(w) for w in wrote))
    print(f"checks: {len(checks) - n_fail}/{len(checks)} pass")
    for c in checks:
        if not c["passed"]:
            print(f"  FAIL {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
