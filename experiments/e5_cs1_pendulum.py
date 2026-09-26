"""E5-CS1 -- pendulum barrier & controller KANs (KAN4CBC, IJCAI 2025).

Design: ``experiments/DESIGN.md`` Section 6 (binding).  Claims: theory Sections
8.1 and 8.7.  Id ``e5_cs1_pendulum``; figure ``f6_cs1_pendulum``.

Scope (repeated verbatim in the markdown, and deliberately not softened): the
system is KAN4CBC's Ex1, the inverted pendulum x1' = x2, x2' = 9.8 sin(x1) + u
on X = [-pi/4, pi/4]^2, with [2,5,1] KANs as controller and barrier template
(their G=5, k=3).  We do not have their weights, so we train our own surrogates
on the same system and verify INPUT-OUTPUT PROPERTIES OF THE TRAINED KANs OVER
OPERATING-REGION BOXES -- reachability of the KAN, not closed-loop
continuous-time invariance.  The Lie-derivative barrier condition
grad(B).f(x,u) <= 0 on {B = 0} needs the derivative network and a non-box set;
both are outside this paper's rules and we say so rather than implying a
closed-loop guarantee.  What we do verify is precisely the part KAN4CBC never
checks: properties of the actual spline network rather than of the pruned
symbolic surrogate its pipeline hands to dReal.

Everything measured is cached in ``results/e5_cs1_pendulum.json``; ``--render-only``
re-renders the markdown and both figure formats from that cache and measures
nothing (the contour grid of B_net is cached with the rows for exactly this
reason).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np
import scipy.linalg as sla

import common as C
from kanverify import box_star, hull, reach

ID = "e5_cs1_pendulum"
FIG = "f6_cs1_pendulum"

XL = C.CS1_XLIM                      # pi/4, the half-span of X in raw units
CONFIGS = (("cubic", "hybrid"), ("cubic", "approx"), ("pwl", "exact"))
MAX_STARS = 200_000
N_SAMP, SAMP_SEED = 4000, 41         # sampling floor per box
P4_SEED, P4_N = 41, 16               # soundness sub-sample of P2 u P3
P1_HALF = 0.191                      # circumscribes X_I: 0.15/(pi/4) = 0.190986
P2_LO, P2_SPLIT = 0.891, 16          # covers |x_i| >= 0.7: 0.7/(pi/4) = 0.891268
P3_N = 8                             # 8x8 grid, half-width 0.125 in u
LIMIT, LIMIT_TIGHT = 14.0, 13.0
GATE = {"cs1-barrier": 0.003, "cs1-ctrl": 0.05}   # raw-unit test RMSE gates
GRID_N = 101                         # contour grid cached for --render-only
TOL = 1e-6                           # raw-unit containment tolerance


# ------------------------------------------------------------------ targets

def bstar(X):
    """B*(x) = x' P x - 0.045, the design barrier, raw units."""
    X = np.atleast_2d(np.asarray(X, float))
    return np.einsum("ni,ij,nj->n", X, C.CS1_P, X) - C.CS1_C


def ustar(X):
    """u*(x) = -9.8 sin(x1) - 4 x1 - 4 x2, the design controller, raw units."""
    X = np.atleast_2d(np.asarray(X, float))
    return -9.8 * np.sin(X[:, 0]) - 4.0 * X[:, 0] - 4.0 * X[:, 1]


def bstar_range(lo, hi):
    """Exact range of B* over an axis-aligned box.

    B* is a strictly convex quadratic with unconstrained minimiser at the
    origin, so its box maximum is attained at a vertex and its box minimum
    either at the origin (if the box contains it) or on a face, where it is a
    1-D quadratic whose vertex we clip to the face.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    verts = np.array([[a, b] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])])
    top = float(bstar(verts).max())
    if lo[0] <= 0.0 <= hi[0] and lo[1] <= 0.0 <= hi[1]:
        return -C.CS1_C, top
    P, best = C.CS1_P, np.inf
    for axis in (0, 1):
        o = 1 - axis
        for v in (lo[axis], hi[axis]):
            a, b = P[o, o], 2.0 * P[axis, o] * v
            t = float(np.clip(-b / (2.0 * a), lo[o], hi[o]))
            x = np.zeros(2)
            x[axis], x[o] = v, t
            best = min(best, float(bstar(x[None, :])[0]))
    return best, top


def ustar_range(lo, hi):
    """Exact range of u* over a box: strictly decreasing in x1 and in x2
    (d/dx1 = -9.8 cos(x1) - 4 < 0 on |x1| <= pi/4), so the extrema are the two
    opposite corners."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return float(ustar(hi[None, :])[0]), float(ustar(lo[None, :])[0])


def design_targets():
    """Re-derive P, the barrier and the design margins; assert, never hard-code."""
    A = np.array([[0.0, 1.0], [-4.0, -4.0]])
    # scipy solves a X + X a^H = q, so a = A' and q = -I gives A'P + PA = -I.
    P = sla.solve_continuous_lyapunov(A.T, -np.eye(2))
    p_err = float(np.abs(P - C.CS1_P).max())
    lyap_res = float(np.abs(A.T @ P + P @ A + np.eye(2)).max())

    xi_lo, xi_hi = np.full(2, -0.15), np.full(2, 0.15)     # box containing X_I
    _, b_xi = bstar_range(xi_lo, xi_hi)
    p1_lo, p1_hi = np.full(2, -P1_HALF * XL), np.full(2, P1_HALF * XL)
    _, b_p1 = bstar_range(p1_lo, p1_hi)                    # the box we verify

    slabs_true, slabs_cover = [], []
    for axis in (0, 1):
        for s_lo, s_hi in ((0.7, XL), (-XL, -0.7)):
            lo, hi = np.full(2, -XL), np.full(2, XL)
            lo[axis], hi[axis] = s_lo, s_hi
            slabs_true.append(bstar_range(lo, hi)[0])
    for b in p2_boxes():
        slabs_cover.append(bstar_range(np.array(b["x_lo"]), np.array(b["x_hi"]))[0])
    b_xu, b_cov = float(min(slabs_true)), float(min(slabs_cover))

    u_lo, u_hi = ustar_range(np.full(2, -XL), np.full(2, XL))
    u_max = max(abs(u_lo), abs(u_hi))
    return dict(P=P.tolist(), p_err=p_err, lyap_res=lyap_res,
                b_max_XI=float(b_xi), b_max_P1=float(b_p1),
                b_min_XU=b_xu, b_min_P2cover=b_cov, u_max=float(u_max))


# -------------------------------------------------------------------- boxes

def _box(prop, idx, u_lo, u_hi, **extra):
    u_lo, u_hi = np.asarray(u_lo, float), np.asarray(u_hi, float)
    return dict(kind="box", prop=prop, idx=idx,
                u_lo=u_lo.tolist(), u_hi=u_hi.tolist(),
                x_lo=(u_lo * XL).tolist(), x_hi=(u_hi * XL).tolist(), **extra)


def p1_boxes():
    """One box, circumscribing X_I = {||x||_2 <= 0.15}: proving the property on
    a superset implies it on X_I (the inscribed box would not)."""
    return [_box("P1", 0, [-P1_HALF, -P1_HALF], [P1_HALF, P1_HALF])]


def p2_boxes():
    """Four slabs covering X_U = X \\ (-0.7,0.7)^2, each cut into 16 equal
    sub-boxes along its long axis -> 64 boxes whose union contains X_U."""
    out, e = [], np.linspace(-1.0, 1.0, P2_SPLIT + 1)
    for axis in (0, 1):
        for sgn in (+1, -1):
            s_lo, s_hi = (P2_LO, 1.0) if sgn > 0 else (-1.0, -P2_LO)
            for i in range(P2_SPLIT):
                lo, hi = [0.0, 0.0], [0.0, 0.0]
                lo[axis], hi[axis] = s_lo, s_hi
                lo[1 - axis], hi[1 - axis] = float(e[i]), float(e[i + 1])
                out.append(_box("P2", len(out), lo, hi,
                                slab=f"u{axis + 1}{'+' if sgn > 0 else '-'}"))
    return out


def p3_boxes():
    """8x8 grid of half-width-0.125 sub-boxes covering the operating region."""
    out, e = [], np.linspace(-1.0, 1.0, P3_N + 1)
    for i in range(P3_N):
        for j in range(P3_N):
            out.append(_box("P3", len(out), [e[i], e[j]], [e[i + 1], e[j + 1]],
                            row=i, col=j))
    return out


# -------------------------------------------------------------- measurement

def certify(net, rec, box, mode):
    """One reachability pass per box; every threshold test reads the same
    certified interval (propagating twice would double the cost for nothing)."""
    lo, hi = np.asarray(box["u_lo"]), np.asarray(box["u_hi"])
    with C.timed() as t:
        stars, st = reach(net, box_star(lo, hi), mode=mode, max_stars=MAX_STARS)
        cl, ch = hull(stars, net.widths[-1])
    cva = C.certified_vs_attainable(net, lo, hi, cl, ch, n=N_SAMP, seed=SAMP_SEED)
    mu, sd = float(rec["mu"][0]), float(rec["sd"][0])
    cert_lo, cert_hi = mu + sd * float(cl[0]), mu + sd * float(ch[0])
    samp_lo = mu + sd * float(cva["samp_lo"][0])
    samp_hi = mu + sd * float(cva["samp_hi"][0])
    return dict(cert_lo=cert_lo, cert_hi=cert_hi, samp_lo=samp_lo,
                samp_hi=samp_hi, cert_lo_net=float(cl[0]),
                cert_hi_net=float(ch[0]), width_ratio=float(cva["width_ratio"]),
                sound=bool(cva["sound"]),
                contains=bool(cert_lo <= samp_lo + TOL and cert_hi >= samp_hi - TOL),
                stars=int(st.stars_out), split_truncated=bool(st.split_truncated),
                secs=float(t.secs))


def measure():
    t0 = time.perf_counter()
    rows = []
    targets = design_targets()
    rows.append(dict(kind="targets", **targets))
    print(f"[targets] P err vs common.CS1_P {targets['p_err']:.2e}, "
          f"Lyapunov residual {targets['lyap_res']:.2e}")
    print(f"[targets] max B* on the X_I box {targets['b_max_XI']:+.6f}, "
          f"min B* on X_U {targets['b_min_XU']:+.6f}, "
          f"max|u*| on X {targets['u_max']:.4f}")

    nets = {}
    for case in ("cs1-barrier", "cs1-ctrl"):
        rec = C.load_case(case)
        for arm in ("cubic", "pwl"):
            with C.timed() as t:
                net, info = C.train_best(rec, arm, seeds=(0, 1, 2))
            sd = float(np.mean(rec["sd"]))
            raw = float(info["test"]) * sd
            rows.append(dict(kind="net", case=case, arm=arm, seed=int(info["seed"]),
                             train=float(info["train"]), test=float(info["test"]),
                             raw_test=raw, gate=GATE[case],
                             gate_pass=bool(raw <= GATE[case]),
                             params=C.n_params(net), sd=sd, mu=float(rec["mu"][0]),
                             all_test=[float(v) for v in info["all_test"]],
                             secs=float(t.secs)))
            print(f"[train] {case:12s} {arm:5s} seed={info['seed']} "
                  f"test={info['test']:.5f} raw={raw:.5f} gate<={GATE[case]} "
                  f"{'PASS' if raw <= GATE[case] else 'FAIL'} ({t.secs:.0f}s)")
            nets[(case, arm)] = (net, rec)

    boxes = {"P1": p1_boxes(), "P2": p2_boxes(), "P3": p3_boxes()}
    for arm, mode in CONFIGS:
        for prop in ("P1", "P2", "P3"):
            case = "cs1-ctrl" if prop == "P3" else "cs1-barrier"
            net, rec = nets[(case, arm)]
            t_prop = time.perf_counter()
            for b in boxes[prop]:
                r = dict(b, arm=arm, mode=mode, case=case, p4=False)
                r.update(certify(net, rec, b, mode))
                tlo, thi = (ustar_range if prop == "P3" else bstar_range)(
                    np.array(b["x_lo"]), np.array(b["x_hi"]))
                r["tgt_lo"], r["tgt_hi"] = tlo, thi
                if prop == "P1":
                    r["verdict"] = "PROVED" if r["cert_hi"] < 0.0 else "NOT PROVED"
                elif prop == "P2":
                    r["verdict"] = "PROVED" if r["cert_lo"] > 0.0 else "NOT PROVED"
                else:
                    r["cert_absmax"] = max(abs(r["cert_lo"]), abs(r["cert_hi"]))
                    r["samp_absmax"] = max(abs(r["samp_lo"]), abs(r["samp_hi"]))
                    r["tgt_absmax"] = max(abs(tlo), abs(thi))
                    r["verdict"] = ("PROVED" if r["cert_absmax"] <= LIMIT
                                    else "NOT PROVED")
                    r["verdict13"] = ("PROVED" if r["cert_absmax"] <= LIMIT_TIGHT
                                      else "NOT PROVED")
                    r["samp_violates13"] = bool(r["samp_absmax"] > LIMIT_TIGHT)
                rows.append(r)
            n = len(boxes[prop])
            done = [r for r in rows if r["kind"] == "box" and r["prop"] == prop
                    and r["arm"] == arm and r["mode"] == mode]
            print(f"[{prop}] {arm}/{mode}: {sum(r['verdict'] == 'PROVED' for r in done)}"
                  f"/{n} proved, {time.perf_counter() - t_prop:5.1f}s "
                  f"(total {time.perf_counter() - t0:5.1f}s)")

    # P4: soundness sub-sample, 16 boxes drawn from P2 u P3 with default_rng(41).
    pool = [i for i, r in enumerate(rows)
            if r["kind"] == "box" and r["prop"] in ("P2", "P3")]
    for k in np.random.default_rng(P4_SEED).choice(len(pool), P4_N, replace=False):
        rows[pool[int(k)]]["p4"] = True

    # Contour grid for figure panel (a); cached so --render-only measures nothing.
    net, rec = nets[("cs1-barrier", "cubic")]
    u = np.linspace(-1.0, 1.0, GRID_N)
    U1, U2 = np.meshgrid(u, u, indexing="ij")
    Z = (float(rec["mu"][0]) + float(rec["sd"][0])
         * net.forward(np.stack([U1.ravel(), U2.ravel()], 1))[:, 0]
         ).reshape(GRID_N, GRID_N)
    rows.append(dict(kind="grid", arm="cubic", case="cs1-barrier", n=GRID_N,
                     x=" ".join(f"{v:.6f}" for v in u * XL),
                     z=[" ".join(f"{v:.6f}" for v in Z[i]) for i in range(GRID_N)],
                     encoding="z[i] = row x1 = x[i], columns x2 = x; B_net raw units"))

    rows += aggregates(rows)
    checks = run_checks(rows, targets)
    wall = time.perf_counter() - t0
    meta = dict(design="DESIGN.md Section 6", claims="theory 8.1, 8.7",
                wall_secs=round(wall, 1), max_stars=MAX_STARS, n_samp=N_SAMP,
                samp_seed=SAMP_SEED, p4_seed=P4_SEED, limit=LIMIT,
                limit_tight=LIMIT_TIGHT, configs=[f"{a}/{m}" for a, m in CONFIGS],
                checks=checks,
                nets={f"{r['case']}/{r['arm']}":
                      dict(seed=r["seed"], train=r["train"], test=r["test"],
                           raw_test=r["raw_test"], all_test=r["all_test"])
                      for r in rows if r["kind"] == "net"})
    print(f"[wall] {wall:.1f}s")
    return C.write_rows(ID, rows, meta)


def aggregates(rows):
    """One row per (property, arm, mode); the tables quote these."""
    out = []
    for arm, mode in CONFIGS:
        for prop in ("P1", "P2", "P3"):
            rs = [r for r in rows if r["kind"] == "box" and r["prop"] == prop
                  and r["arm"] == arm and r["mode"] == mode]
            if not rs:
                continue
            a = dict(kind="agg", prop=prop, arm=arm, mode=mode, n=len(rs),
                     n_proved=sum(r["verdict"] == "PROVED" for r in rs),
                     mean_width_ratio=float(np.mean([r["width_ratio"] for r in rs])),
                     mean_stars=float(np.mean([r["stars"] for r in rs])),
                     mean_secs=float(np.mean([r["secs"] for r in rs])),
                     total_secs=float(np.sum([r["secs"] for r in rs])),
                     all_sound=bool(all(r["sound"] and r["contains"] for r in rs)))
            if prop == "P1":
                a["cert_hi"] = rs[0]["cert_hi"]
                a["samp_hi"] = rs[0]["samp_hi"]
                a["tgt_hi"] = rs[0]["tgt_hi"]
                a["margin"] = -rs[0]["cert_hi"]
            elif prop == "P2":
                k = int(np.argmin([r["cert_lo"] for r in rs]))
                a["cert_lo_min"] = rs[k]["cert_lo"]
                a["samp_lo_at_binding"] = rs[k]["samp_lo"]
                a["samp_lo_min"] = float(min(r["samp_lo"] for r in rs))
                a["tgt_lo_min"] = float(min(r["tgt_lo"] for r in rs))
                a["binding_box"] = rs[k]["idx"]
            else:
                a["n_proved13"] = sum(r["verdict13"] == "PROVED" for r in rs)
                a["cert_absmax"] = float(max(r["cert_absmax"] for r in rs))
                a["samp_absmax"] = float(max(r["samp_absmax"] for r in rs))
                a["tgt_absmax"] = float(max(r["tgt_absmax"] for r in rs))
                a["n_samp_violates13"] = sum(r["samp_violates13"] for r in rs)
            out.append(a)
    return out


def run_checks(rows, targets):
    """MUST-PASS checks of DESIGN.md Section 6.  A failure is a result: it is
    written to the JSON, printed loudly and set as the exit status."""
    box = [r for r in rows if r["kind"] == "box"]
    nets = [r for r in rows if r["kind"] == "net"]
    p3 = [r for r in rows if r["kind"] == "box" and r["prop"] == "P3"]
    ck = {}
    ck["lyapunov_P_1e-12"] = bool(targets["p_err"] <= 1e-12
                                  and targets["lyap_res"] <= 1e-12)
    ck["margin_XI_negative"] = bool(targets["b_max_XI"] < 0.0
                                    and targets["b_max_P1"] < 0.0)
    ck["margin_XU_positive"] = bool(targets["b_min_XU"] > 0.0
                                    and targets["b_min_P2cover"] > 0.0)
    ck["umax_between_limits"] = bool(LIMIT_TIGHT < targets["u_max"] < LIMIT)
    for r in nets:
        ck[f"rmse_gate_{r['case']}_{r['arm']}"] = bool(r["gate_pass"])
    ck["all_boxes_sound"] = bool(all(r["sound"] for r in box))
    ck["certified_contains_sampled"] = bool(all(r["contains"] for r in box))
    ck["no_split_truncated"] = bool(not any(r["split_truncated"] for r in box))
    for arm, mode in (("cubic", "hybrid"), ("pwl", "exact")):
        rs = [r for r in p3 if r["arm"] == arm and r["mode"] == mode]
        ck[f"p3_limit14_all_proved_{arm}_{mode}"] = bool(
            len(rs) == P3_N ** 2 and all(r["verdict"] == "PROVED" for r in rs))
    ck["p3_limit13_not_proved_somewhere"] = bool(
        any(r["verdict13"] == "NOT PROVED" for r in p3))
    ck["p4_sample_size"] = bool(sum(r["p4"] for r in box) == P4_N)
    bad = [k for k, v in ck.items() if not v]
    print("[checks] " + ("ALL PASS" if not bad else "FAILED: " + ", ".join(bad)))
    return ck


# ----------------------------------------------------------------- markdown

SCOPE = """The system is KAN4CBC's Ex1: the inverted pendulum `x1' = x2`,
`x2' = 9.8 sin(x1) + u` on `X = [-pi/4, pi/4]^2`, with `[2,5,1]` KANs used as
controller and barrier template (their grid `G=5`, `k=3`). We do **not** have
their weights, so we train our own controller and barrier surrogates on the same
system and verify **input-output properties of the trained KANs over
operating-region boxes** -- this is reachability of the KAN, *not* closed-loop
continuous-time invariance. The three barrier conditions include a
Lie-derivative condition `grad(B).f(x, u) <= 0` on `{B = 0}`, which needs the
*derivative* network and a non-box set; both are outside this paper's rules and
we say so rather than implying a closed-loop guarantee. What we do verify is
precisely the part KAN4CBC's pipeline never checks: properties of the **actual
spline network** rather than of the pruned symbolic surrogate it hands to
dReal."""


def _bx(r):
    return (f"[{r['x_lo'][0]:+.3f},{r['x_hi'][0]:+.3f}]x"
            f"[{r['x_lo'][1]:+.3f},{r['x_hi'][1]:+.3f}]")


def render_md(payload):
    rows, meta = payload["rows"], payload["meta"]
    tg = next(r for r in rows if r["kind"] == "targets")
    nets = [r for r in rows if r["kind"] == "net"]
    box = [r for r in rows if r["kind"] == "box"]
    agg = [r for r in rows if r["kind"] == "agg"]
    ck = meta["checks"]
    cfg = lambda r: f"{r['arm']}/{r['mode']}"

    def A(prop, arm, mode):
        return next(r for r in agg if r["prop"] == prop and r["arm"] == arm
                    and r["mode"] == mode)

    L = ["# E5-CS1 -- pendulum barrier & controller KANs (KAN4CBC, IJCAI 2025)",
         "",
         f"`results/{ID}.json` | design: {meta['design']} | claims: {meta['claims']} "
         f"| wall clock {meta['wall_secs']:.0f} s | numpy {meta['numpy']} "
         f"| written {meta['written']}",
         "",
         "## Scope -- what is and is not claimed", "", SCOPE, "",
         "Concretely: every row below is a certified enclosure of a **trained "
         "spline network** over an axis-aligned box, obtained by star-set "
         "reachability, and every certified bound is printed next to a sampled "
         "range that is attainable by construction.", ""]

    # ---- targets
    L += ["## System, design targets and margins", "",
          "All of these are re-derived in the script and asserted, not hard-coded.",
          "", C.md_table([
              dict(q="P from A'P + PA = -I (scipy.linalg.solve_continuous_lyapunov)",
                   v=None, s=str(tg["P"])),
              dict(q="max abs(P - common.CS1_P)", v=tg["p_err"],
                   s="required <= 1e-12"),
              dict(q="max abs(A'P + PA + I) (residual)", v=tg["lyap_res"],
                   s="required <= 1e-12"),
              dict(q="max B* over the box [-0.15,0.15]^2 containing X_I",
                   v=tg["b_max_XI"], s="< 0 required"),
              dict(q="max B* over the P1 box (u in [-0.191,0.191]^2)",
                   v=tg["b_max_P1"], s="< 0 required"),
              dict(q="min B* over X_U = X \\ (-0.7,0.7)^2", v=tg["b_min_XU"],
                   s="> 0 required"),
              dict(q="min B* over the 64-box P2 cover of X_U", v=tg["b_min_P2cover"],
                   s="> 0 required (the cover is a superset of X_U)"),
              dict(q="max abs(u*) over X (corners of X; u* is monotone in both x)",
                   v=tg["u_max"], s=f"must lie in ({LIMIT_TIGHT}, {LIMIT})"),
          ], [("quantity", "q", ""), ("value", "v", ".6g"), ("requirement", "s", "")]),
          "",
          f"Note on the design brief: it quotes `max |u*| over X = 13.16`. The exact "
          f"value at the corner `(pi/4, pi/4)` is `9.8 sin(pi/4) + 8(pi/4) = "
          f"{tg['u_max']:.4f}`, which is what the script computes and what the "
          f"tables use. The difference is immaterial to the experiment's design -- "
          f"both numbers sit strictly between the two actuator limits tested "
          f"({LIMIT_TIGHT} and {LIMIT}) -- but it does sharpen P3: because the true "
          f"maximum exceeds {LIMIT_TIGHT}, the tighter property is not merely "
          f"unprovable, it is **false**, and the sampled ranges below exhibit "
          f"witnesses.", ""]

    # ---- nets
    L += ["## Networks", "",
          "`C.train_best(C.load_case(case), arm, seeds=(0,1,2))`: three seeds, best "
          "held-out RMSE, ties to the lowest seed. `test` is held out in "
          "standardised units; `raw` multiplies by the target scale `sd`.", "",
          C.md_table([dict(r, cfg=f"{r['case']}/{r['arm']}",
                           spread=", ".join(f"{v:.4f}" for v in r["all_test"]),
                           gp="PASS" if r["gate_pass"] else "FAIL") for r in nets],
                     [("case / arm", "cfg", ""), ("seed", "seed", "d"),
                      ("params", "params", "d"), ("train", "train", ".5f"),
                      ("test", "test", ".5f"), ("raw test RMSE", "raw_test", ".5f"),
                      ("gate <=", "gate", ".3f"), ("gate result", "gp", ""),
                      ("test per seed 0,1,2", "spread", ""),
                      ("train s", "secs", ".0f")]),
          "", f"Target scales: barrier `sd = "
          f"{next(r['sd'] for r in nets if r['case'] == 'cs1-barrier'):.6f}`, "
          f"controller `sd = "
          f"{next(r['sd'] for r in nets if r['case'] == 'cs1-ctrl'):.6f}`; "
          f"certified network bounds are reported as "
          f"`y = mu + sd * y_net` throughout.", ""]

    # ---- P1
    p1 = [r for r in box if r["prop"] == "P1"]
    L += ["## P1 -- initial-set containment: certified max B_net < 0", "",
          f"One box, `u in [-{P1_HALF}, {P1_HALF}]^2` (raw "
          f"`[{-P1_HALF * XL:+.6f}, {P1_HALF * XL:+.6f}]^2`), the box "
          f"**circumscribing** `X_I = {{||x||_2 <= 0.15}}`: `0.15/(pi/4) = "
          f"{0.15 / XL:.6f} <= {P1_HALF}`, so the box is a superset of `X_I` and "
          f"proving `B_net < 0` on it proves it on `X_I`. (The inscribed box would "
          f"prove nothing about the rest of `X_I`; a superset is the sound "
          f"direction.)", "",
          C.md_table([dict(r, cfg=cfg(r), margin=-r["cert_hi"]) for r in p1],
                     [("config", "cfg", ""), ("certified lo", "cert_lo", "+.6f"),
                      ("certified hi", "cert_hi", "+.6f"),
                      ("sampled lo", "samp_lo", "+.6f"),
                      ("sampled hi", "samp_hi", "+.6f"),
                      ("B* hi (target)", "tgt_hi", "+.6f"),
                      ("margin -cert_hi", "margin", ".6f"),
                      ("verdict", "verdict", ""), ("width ratio", "width_ratio", ".3f"),
                      ("stars", "stars", "d"), ("s", "secs", ".2f")]), ""]

    # ---- P2
    L += ["## P2 -- unsafe-set exclusion: certified min B_net > 0", "",
          f"`X_U = X \\ (-0.7,0.7)^2` is covered by four slabs, "
          f"`u1 in +-[{P2_LO}, 1.0]` (with `u2 in [-1,1]`) and `u2 in +-[{P2_LO}, "
          f"1.0]` (with `u1 in [-1,1]`); `0.7/(pi/4) = {0.7 / XL:.6f} >= {P2_LO}`, so "
          f"the four slabs are an axis-aligned **cover** of `X_U` (their union is a "
          f"superset). Each slab is cut into {P2_SPLIT} equal sub-boxes along its "
          f"long axis, giving {4 * P2_SPLIT} boxes; the property is checked on each. "
          f"Region decomposition into axis-aligned boxes is standard and sound: "
          f"proving the property on every element of a cover proves it on the "
          f"union.", "",
          C.md_table([dict(r, cfg=cfg(r)) for r in agg if r["prop"] == "P2"],
                     [("config", "cfg", ""), ("proved", "n_proved", "d"),
                      ("of", "n", "d"),
                      ("binding box", "binding_box", "d"),
                      ("min certified lo", "cert_lo_min", "+.6f"),
                      ("its sampled lo", "samp_lo_at_binding", "+.6f"),
                      ("min sampled lo over boxes", "samp_lo_min", "+.6f"),
                      ("min B* on the cover", "tgt_lo_min", "+.6f"),
                      ("mean width ratio", "mean_width_ratio", ".3f"),
                      ("mean stars", "mean_stars", ".1f"),
                      ("mean s", "mean_secs", ".3f"), ("total s", "total_secs", ".1f"),
                      ("all sound", "all_sound", "")]), "",
          "The five tightest sub-boxes per configuration (smallest certified lower "
          "bound -- these are the boxes that decide the property):", ""]
    tight = []
    for arm, mode in CONFIGS:
        rs = sorted([r for r in box if r["prop"] == "P2" and r["arm"] == arm
                     and r["mode"] == mode], key=lambda r: r["cert_lo"])[:5]
        tight += [dict(r, cfg=cfg(r), bx=_bx(r)) for r in rs]
    L += [C.md_table(tight,
                     [("config", "cfg", ""), ("slab", "slab", ""), ("box", "idx", "d"),
                      ("raw box", "bx", ""), ("certified lo", "cert_lo", "+.6f"),
                      ("sampled lo", "samp_lo", "+.6f"),
                      ("B* lo (target)", "tgt_lo", "+.6f"),
                      ("verdict", "verdict", ""), ("s", "secs", ".2f")]), ""]

    # ---- P3
    L += [f"## P3 -- actuator limit: certified abs(u_net) <= {LIMIT} (and <= "
          f"{LIMIT_TIGHT})", "",
          f"The whole operating region as an {P3_N}x{P3_N} grid of sub-boxes of "
          f"half-width 0.125 in `u` ({P3_N ** 2} boxes). One reachability pass per "
          f"box; **both** thresholds are tested against the same certified interval, "
          f"so the tighter variant is free. The true `max abs(u*) = "
          f"{tg['u_max']:.4f}` lies strictly between them, so a sound and reasonably "
          f"tight verifier proves {LIMIT} and cannot prove {LIMIT_TIGHT} -- which is "
          f"what makes the {LIMIT} result non-vacuous.", "",
          C.md_table([dict(r, cfg=cfg(r)) for r in agg if r["prop"] == "P3"],
                     [("config", "cfg", ""), (f"proved @{LIMIT}", "n_proved", "d"),
                      (f"proved @{LIMIT_TIGHT}", "n_proved13", "d"), ("of", "n", "d"),
                      ("certified max abs(u_net)", "cert_absmax", ".4f"),
                      ("sampled max abs(u_net)", "samp_absmax", ".4f"),
                      ("max abs(u*) (target)", "tgt_absmax", ".4f"),
                      (f"boxes whose *samples* exceed {LIMIT_TIGHT}",
                       "n_samp_violates13", "d"),
                      ("mean width ratio", "mean_width_ratio", ".3f"),
                      ("mean stars", "mean_stars", ".1f"),
                      ("mean s", "mean_secs", ".3f"), ("total s", "total_secs", ".1f")]),
          "", f"The boxes on which the tighter limit {LIMIT_TIGHT} is not proved "
          f"(certified `abs(u_net)` above it), with the sampled maximum next to each "
          f"so a genuine violation is distinguishable from relaxation slack:", ""]
    fails = [dict(r, cfg=cfg(r), bx=_bx(r),
                  real="yes (attainable)" if r["samp_violates13"] else "no (slack)")
             for r in box if r["prop"] == "P3" and r["verdict13"] == "NOT PROVED"]
    L += [C.md_table(fails,
                     [("config", "cfg", ""), ("box", "idx", "d"), ("raw box", "bx", ""),
                      ("certified max abs(u)", "cert_absmax", ".4f"),
                      ("sampled max abs(u)", "samp_absmax", ".4f"),
                      ("max abs(u*)", "tgt_absmax", ".4f"),
                      (f"> {LIMIT_TIGHT} attained?", "real", ""),
                      (f"verdict @{LIMIT}", "verdict", "")]), ""]

    # ---- P4
    p4 = [r for r in box if r["p4"]]
    L += ["## P4 -- soundness sub-sample", "",
          f"`C.certified_vs_attainable` (corners + {N_SAMP} uniform samples, seed "
          f"{SAMP_SEED}) is in fact run on **every** box above, which is stronger "
          f"than the design's sub-sample; the {P4_N} boxes drawn from P2 u P3 with "
          f"`default_rng({P4_SEED})` are listed here in full. `sound` means the "
          f"certified interval contains the attainable one; `width ratio` is "
          f"certified width / sampled width, so 1.00 is a certified interval with no "
          f"measurable slack.", "",
          C.md_table([dict(r, cfg=cfg(r), bx=_bx(r)) for r in p4],
                     [("prop", "prop", ""), ("config", "cfg", ""), ("box", "idx", "d"),
                      ("raw box", "bx", ""), ("certified lo", "cert_lo", "+.5f"),
                      ("certified hi", "cert_hi", "+.5f"),
                      ("sampled lo", "samp_lo", "+.5f"),
                      ("sampled hi", "samp_hi", "+.5f"),
                      ("width ratio", "width_ratio", ".3f"), ("sound", "sound", ""),
                      ("contains", "contains", "")]), ""]

    # ---- checks
    L += ["## Soundness checks (MUST PASS)", "",
          C.md_table([dict(c=k, v="PASS" if v else "**FAIL**") for k, v in ck.items()],
                     [("check", "c", ""), ("result", "v", "")]), ""]

    # ---- reading
    ph, pe = A("P1", "cubic", "hybrid"), A("P1", "pwl", "exact")
    pa = A("P1", "cubic", "approx")
    q2h, q2e = A("P2", "cubic", "hybrid"), A("P2", "pwl", "exact")
    q3h, q3e, q3a = (A("P3", "cubic", "hybrid"), A("P3", "pwl", "exact"),
                     A("P3", "cubic", "approx"))
    n_sound = sum(r["sound"] and r["contains"] for r in box)
    tot = sum(r["secs"] for r in box)
    L += ["## Reading the tables", "",
          f"1. **The properties hold on the trained networks.** P1 is proved by all "
          f"three configurations: the certified maximum of `B_net` on the box "
          f"circumscribing `X_I` is `{ph['cert_hi']:+.6f}` (cubic/hybrid), "
          f"`{pa['cert_hi']:+.6f}` (cubic/approx) and `{pe['cert_hi']:+.6f}` "
          f"(pwl/exact), against `max B* = {tg['b_max_P1']:+.6f}` for the target "
          f"barrier on the same box. The exact arm reports the *largest* margin, and "
          f"the reason is relaxation, not fit: its certified maximum equals its "
          f"sampled maximum to {abs(pe['cert_hi'] - pe['samp_hi']):.1e} (exact "
          f"reachability returns the true interval hull), whereas cubic/hybrid sits "
          f"{ph['cert_hi'] - ph['samp_hi']:+.6f} above its own sampled maximum -- "
          f"that difference is pure relaxation slack, and it is "
          f"{(ph['cert_hi'] - ph['samp_hi']) / abs(tg['b_max_P1']) * 100:.0f}% of the "
          f"design margin. On a property this tight the mode choice, not the "
          f"architecture, is what decides how much margin survives.",
          "",
          f"2. **P2 is decided by a handful of boxes.** All "
          f"{q2h['n_proved']}/{q2h['n']} sub-boxes are proved by every "
          f"configuration. The binding certified lower bound is "
          f"`{q2h['cert_lo_min']:+.6f}` (cubic/hybrid) and `{q2e['cert_lo_min']:+.6f}` "
          f"(pwl/exact) against `min B* = {tg['b_min_P2cover']:+.6f}` on the same "
          f"cover -- i.e. fit error plus relaxation together consume "
          f"{100 * (tg['b_min_P2cover'] - q2h['cert_lo_min']) / tg['b_min_P2cover']:.1f}% "
          f"(cubic/hybrid) and "
          f"{100 * (tg['b_min_P2cover'] - q2e['cert_lo_min']) / tg['b_min_P2cover']:.1f}% "
          f"(pwl/exact) of the design margin on the boxes that decide the property. "
          f"For the exact arm that shortfall is entirely fit error -- its smallest "
          f"*sampled* lower bound is {q2e['samp_lo_min']:+.6f}, already below "
          f"`min B*` -- while on cubic/hybrid's binding box (box "
          f"{q2h['binding_box']}) the certified bound sits "
          f"{q2h['samp_lo_at_binding'] - q2h['cert_lo_min']:.6f} below that box's "
          f"own sampled floor, which is relaxation slack. "
          f"Shrinking the design margin, or enlarging `X_U`, would flip this "
          f"property, which is why the binding box is quoted rather than the mean.",
          "",
          f"3. **P3 is non-vacuous.** At the {LIMIT} limit, "
          f"{q3h['n_proved']}/{q3h['n']} (cubic/hybrid) and "
          f"{q3e['n_proved']}/{q3e['n']} (pwl/exact) boxes are proved; at "
          f"{LIMIT_TIGHT}, {q3h['n_proved13']}/{q3h['n']} and "
          f"{q3e['n_proved13']}/{q3e['n']}. The certified global maximum of "
          f"`|u_net|` is {q3h['cert_absmax']:.4f} (cubic/hybrid), "
          f"{q3e['cert_absmax']:.4f} (pwl/exact) and {q3a['cert_absmax']:.4f} "
          f"(cubic/approx), against a sampled {q3e['samp_absmax']:.4f} and the "
          f"analytic {tg['u_max']:.4f}. The tighter limit fails on "
          f"{q3h['n'] - q3h['n_proved13']} boxes for cubic/hybrid, and on "
          f"{q3h['n_samp_violates13']} of them the *sampled* range already exceeds "
          f"{LIMIT_TIGHT}: the failure is a true property violation with an "
          f"attainable witness, not verifier looseness.",
          "",
          f"4. **Exactness costs time, not width.** Mean certified/sampled width "
          f"ratio on the P3 grid: {q3e['mean_width_ratio']:.3f} (pwl/exact), "
          f"{q3h['mean_width_ratio']:.3f} (cubic/hybrid), "
          f"{q3a['mean_width_ratio']:.3f} (cubic/approx); mean seconds per box "
          f"{q3e['mean_secs']:.3f}, {q3h['mean_secs']:.3f} and "
          f"{q3a['mean_secs']:.3f} respectively, at {q3e['mean_stars']:.0f}, "
          f"{q3h['mean_stars']:.1f} and {q3a['mean_stars']:.1f} output stars. The "
          f"exact arm's ratio is not exactly 1.000 because the denominator is a "
          f"{N_SAMP}-sample floor, not the true range; it is a lower bound on the "
          f"sampled width, so the ratio is an upper bound on the real slack.",
          "",
          f"5. **Every certified bound is checked against something attainable.** "
          f"{n_sound}/{len(box)} boxes pass `sound` and the raw-unit containment "
          f"test; no box hit `split_truncated`. Total measurement time over all "
          f"{len(box)} boxes: {tot:.1f} s.",
          "",
          "6. **What is not claimed.** Nothing above is a closed-loop guarantee. "
          "P1 and P2 are the two set-containment conditions of a barrier "
          "certificate, checked on the trained network rather than on a symbolic "
          "surrogate; the third (Lie-derivative) condition is not checked, for the "
          "reason given under Scope. P3 is an input-output range property of the "
          "controller network over its operating region.", ""]

    L += ["## Cost", "",
          C.md_table([dict(cfg=cfg(r), **r) for r in agg],
                     [("property", "prop", ""), ("config", "cfg", ""),
                      ("boxes", "n", "d"), ("proved", "n_proved", "d"),
                      ("mean s/box", "mean_secs", ".3f"), ("total s", "total_secs", ".1f"),
                      ("mean stars", "mean_stars", ".1f")]),
          "", "Training: " + ", ".join(f"{r['case']}/{r['arm']} {r['secs']:.0f}s"
                                       for r in nets)
          + f". Whole script {meta['wall_secs']:.0f} s against a design budget of "
          f"about 8 minutes. Every seed is fixed (training seeds 0,1,2; sampling "
          f"seed {SAMP_SEED}; P4 selection `default_rng({P4_SEED})`), so the only "
          f"run-to-run variation in the cached JSON is the wall-clock columns; "
          f"`--render-only` rebuilds this file and both figure formats from the "
          f"cache and measures nothing.", "",
          f"![F6]({FIG}.png) -- figure `results/figures/{FIG}.pdf` / `.png`: "
          f"(a) filled contour of `B_net` (the cubic barrier net) over `X` in raw "
          f"units, with the `B* = 0` contour, the `X_I` box, the four `X_U` slabs, "
          f"and each P2 sub-box tinted by its cubic/hybrid verdict; (b) the "
          f"{P3_N ** 2} P3 boxes for cubic/hybrid: certified `[lo, hi]` of `u_net` "
          f"as bars with the sampled range as a darker inner bar and the "
          f"+-{LIMIT} / +-{LIMIT_TIGHT} limits as horizontal lines.", ""]
    return C.write_md(ID, "\n".join(L) + "\n")


# ------------------------------------------------------------------- figure

def render_fig(payload):
    plt = C.setup_mpl()
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Circle, Rectangle

    rows = payload["rows"]
    g = next(r for r in rows if r["kind"] == "grid")
    x = np.array(g["x"].split(), dtype=float)
    Z = np.array([np.array(s.split(), dtype=float) for s in g["z"]])  # Z[i,j]<->(x_i,x_j)
    p2 = [r for r in rows if r["kind"] == "box" and r["prop"] == "P2"
          and r["arm"] == "cubic" and r["mode"] == "hybrid"]
    p3 = sorted([r for r in rows if r["kind"] == "box" and r["prop"] == "P3"
                 and r["arm"] == "cubic" and r["mode"] == "hybrid"],
                key=lambda r: r["idx"])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.25),
                                 gridspec_kw=dict(width_ratios=[1.0, 1.35]))

    # ---- (a) barrier network over X
    zmin, zmax = float(Z.min()), float(Z.max())
    lv = np.concatenate([np.linspace(zmin, 0.0, 7), np.linspace(0.0, zmax, 9)[1:]])
    cf = ax.contourf(x, x, Z.T, levels=lv, cmap="RdBu_r",
                     norm=TwoSlopeNorm(vmin=zmin, vcenter=0.0, vmax=zmax))
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    Bs = (C.CS1_P[0, 0] * X1 ** 2 + 2 * C.CS1_P[0, 1] * X1 * X2
          + C.CS1_P[1, 1] * X2 ** 2 - C.CS1_C)
    ax.contour(x, x, Bs.T, levels=[0.0], colors=[C.OKABE[0]], linestyles="--",
               linewidths=1.2, zorder=6)
    ax.contour(x, x, Z.T, levels=[0.0], colors=[C.OKABE[4]], linestyles="-",
               linewidths=1.2, zorder=6)
    for r in p2:                                    # P2 cover, tinted by verdict
        col = C.OKABE[3] if r["verdict"] == "PROVED" else C.OKABE[2]
        ax.add_patch(Rectangle((r["x_lo"][0], r["x_lo"][1]),
                               r["x_hi"][0] - r["x_lo"][0],
                               r["x_hi"][1] - r["x_lo"][1], facecolor=col,
                               alpha=0.45, edgecolor="white", linewidth=0.3,
                               zorder=3))
    for s in (+1, -1):                              # X_U slab outlines
        for ax_i in (0, 1):
            lo = [-XL, -XL]
            hi = [XL, XL]
            lo[ax_i], hi[ax_i] = (0.7, XL) if s > 0 else (-XL, -0.7)
            ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                                   fill=False, edgecolor=C.OKABE[0], linewidth=0.8,
                                   zorder=4))
    h = P1_HALF * XL                                # P1 box and X_I
    ax.add_patch(Rectangle((-h, -h), 2 * h, 2 * h, fill=False,
                           edgecolor=C.OKABE[5], linewidth=1.3, zorder=5))
    ax.add_patch(Circle((0, 0), 0.15, fill=False, edgecolor=C.OKABE[5],
                        linestyle=":", linewidth=1.0, zorder=5))
    ax.set_xlim(-XL, XL)
    ax.set_ylim(-XL, XL)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$ (rad)", labelpad=1.5)
    ax.set_ylabel("$x_2$ (rad/s)")
    ax.set_title("(a) $B_{net}$ over $X$, degree 3 / hybrid verdicts", fontsize=9)
    ax.grid(False)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03,
                      ticks=np.concatenate([[zmin], np.linspace(0.0, zmax, 4)]))
    cb.set_label("$B_{net}$ (raw)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.ax.set_yticklabels([f"{v:.2f}" for v in cb.get_ticks()])
    handles = [plt.Line2D([], [], color=C.OKABE[0], ls="--", label="$B^*=0$"),
               plt.Line2D([], [], color=C.OKABE[4], ls="-", label="$B_{net}=0$"),
               plt.Line2D([], [], color=C.OKABE[5], lw=1.3, label="P1 box $\\supset X_I$"),
               plt.Line2D([], [], color=C.OKABE[3], lw=4, alpha=0.5,
                          label="P2 box proved"),
               plt.Line2D([], [], color=C.OKABE[2], lw=4, alpha=0.5,
                          label="P2 box not proved")]
    ax.legend(handles=handles, fontsize=6.2, loc="upper center",
              bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, borderpad=0.2,
              handlelength=1.6, columnspacing=1.0, labelspacing=0.35)

    # ---- (b) actuator limit
    idx = np.arange(len(p3))
    clo = np.array([r["cert_lo"] for r in p3])
    chi = np.array([r["cert_hi"] for r in p3])
    slo = np.array([r["samp_lo"] for r in p3])
    shi = np.array([r["samp_hi"] for r in p3])
    bx.bar(idx, chi - clo, bottom=clo, width=0.86, color=C.OKABE[6], alpha=0.75,
           linewidth=0, label="certified $[lo,hi]$")
    bx.bar(idx, shi - slo, bottom=slo, width=0.40, color=C.OKABE[1], linewidth=0,
           label="sampled range")
    for s in (+1, -1):
        bx.axhline(s * LIMIT, color=C.OKABE[3], ls="--", lw=1.0,
                   label=f"$\\pm{LIMIT:g}$" if s > 0 else None)
        bx.axhline(s * LIMIT_TIGHT, color=C.OKABE[2], ls=":", lw=1.0,
                   label=f"$\\pm{LIMIT_TIGHT:g}$" if s > 0 else None)
    bad = [i for i, r in enumerate(p3) if r["verdict13"] == "NOT PROVED"]
    if bad:
        bx.plot(bad, [LIMIT * 1.06] * len(bad), marker="v", ls="none", ms=3.4,
                color=C.OKABE[2], label=f"not proved @{LIMIT_TIGHT:g}")
    bx.set_xlim(-1, len(p3))
    bx.set_ylim(-LIMIT * 1.62, LIMIT * 1.20)      # headroom for the legend
    bx.set_xlabel(f"P3 sub-box (row-major over the {P3_N}x{P3_N} grid)")
    bx.set_ylabel("$u_{net}$ (raw)")
    bx.set_title("(b) actuator limit, degree 3 / hybrid", fontsize=9)
    bx.legend(fontsize=6.4, ncol=3, loc="lower center", framealpha=0.9,
              frameon=True, borderpad=0.3, columnspacing=1.0, handlelength=1.4)
    fig.tight_layout(w_pad=1.4)
    out = C.save_fig(fig, FIG)
    plt.close(fig)
    return out


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown and figures from the cached JSON")
    a = ap.parse_args()
    payload = C.read_rows(ID) if a.render_only else measure()
    md = render_md(payload)
    figs = render_fig(payload)
    print(f"[write] {C.RESULTS / (ID + '.json')}")
    print(f"[write] {md}")
    for f in figs:
        print(f"[write] {f}")
    bad = [k for k, v in payload["meta"]["checks"].items() if not v]
    if bad:
        print("MUST-PASS FAILURES: " + ", ".join(bad))
        return 1
    print("MUST-PASS: all checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
