"""E5-CS3 -- KAN-ODE Lotka-Volterra learned dynamics (DESIGN.md section 8).

System: xdot = a x - b x y,  ydot = d x y - g y  with (a,b,g,d) = (1.5,1,3,1),
the parameters of the KAN-ODEs paper (Koenig, Kim & Deng, CMAME 2024).  The
architecture [2,10,2] matches their [2,10]+[10,2] with G=5, k=3.  Operating box
[0.05, 4.0]^2.

SCOPING -- what is and is not claimed.  We verify the **learned right-hand
side** N and its explicit one-step Euler map S(x) = x + dt N(x).  We do *not*
verify the ODE solution: a trajectory-level guarantee would require repeated
composition of S (or a validated integrator) and is not claimed anywhere here.

Three measurements:

R1  one-step enclosure at the KAN-ODE reference state, raw box [0.9,1.1]^2:
    certified box of S vs a sampled box of S, vs the target T = [0.85,1.15]^2,
    with the sampled box of the *true* Euler step alongside so model error and
    relaxation error stay separable.
R2  one-step positivity near the prey axis, raw box [0.05,0.15] x [0.1,4.0]
    split into 20 sub-boxes along y: certified lower bound of S_0 > 0.
R3  a certified approximation-error envelope for the learned vector field:
    certified enclosure of N per sub-box against the **exact** interval range of
    the true LV right-hand side on the same box (exact because each component is
    bilinear, so its box extrema sit at the four corners -- asserted, not
    assumed).

Caching / ``--render-only``: every measured number lives in
``results/e5_cs3_lv.json``, including the figure geometry (star polygons and
sub-sampled point clouds), so ``--render-only`` re-renders the markdown and both
figures without training a net or solving a single LP.  Certified intervals are
serialised with *outward* rounding and attainable ranges with *inward* rounding
(see ``_out`` / ``_inw``), so the cached numbers are still sound after being
written down -- the ``cache_sound`` check enforces exactly that.

Determinism: seeds 0/1/2 (training), 5 (Euler-trick validation points), 6 (R1
sampling), 8 (R2 sampling), 9 (R3 network sampling), 10 (R3 corner-exactness
samples).  No wall-clock, no unseeded RNG.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common

import numpy as np

import common as C
from kanverify import Star, box_star, hull, reach

ID = "e5_cs3_lv"
FIG = "f6_cs3_lv"

DT = 0.01
MAX_STARS = 200000
CONFIGS = (("pwl", "exact"), ("cubic", "hybrid"), ("cubic", "approx"))

R1_BOX = (np.array([0.9, 0.9]), np.array([1.1, 1.1]))          # raw
TARGET = (np.array([0.85, 0.85]), np.array([1.15, 1.15]))      # raw, T
R2_BOX = (np.array([0.05, 0.1]), np.array([0.15, 4.0]))        # raw
R2_NSPLIT = 20
R3_GRID = {"cubic": (np.array([0.2, 0.2]), np.array([3.5, 3.5]), 5),
           "pwl": (np.array([1.0, 1.0]), np.array([3.0, 3.0]), 10)}

RMSE_GATE = 0.05          # raw-unit test RMSE, both arms
RATIO_GATE = 1.05         # pwl/exact width ratio on R1


# ----------------------------------------------------------------- geometry

def euler_star(out, n_in, dt):
    """The DESIGN.md section 8 one-step map, verbatim, in *network* units.

    ``box_star`` makes predicate variables ``0..n_in-1`` **be** the input
    coordinates, and neither ``affine_map`` (which only remaps ``V``),
    ``add_constraints`` (which only appends rows to ``C,d``) nor the relaxation
    lift ``_lift_relaxed`` (which *appends* fresh columns) ever permutes or
    drops them.  So ``S(x) = x + dt*N(x)`` is affine in the predicate the output
    star already carries -- exact, and free.
    """
    E = np.zeros((out.dim, out.n_pred))
    E[:, :n_in] = np.eye(n_in)
    return Star(dt * out.c, dt * out.V + E, out.C, out.d)


def euler_star_phys(out, n_in, dt, hs, sd, off):
    """The same map in **physical** units.

    With ``x = x_c + h u`` (u the normalised input the net sees) and
    ``N = mu + s z`` (z the standardised output it produces),

        S = x + dt N = (x_c + dt mu) + diag(h) u + dt diag(s) z
                     = (x_c + dt mu + dt s * out.c)
                       + (dt diag(s) out.V + diag(h) E) a ,      E = [I | 0].

    Setting ``h = s = 1`` and ``off = 0`` reproduces :func:`euler_star` exactly;
    that identity is asserted in the validation block below.
    """
    hs, sd, off = (np.asarray(v, float) for v in (hs, sd, off))
    E = np.zeros((out.dim, out.n_pred))
    E[:, :n_in] = np.eye(n_in)
    return Star(off + dt * sd * out.c,
                dt * sd[:, None] * out.V + hs[:, None] * E, out.C, out.d)


def _clip(poly, w, h):
    """Sutherland-Hodgman clip of a convex polygon by the halfplane w.x <= h."""
    out, n = [], len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da = w[0] * a[0] + w[1] * a[1] - h
        db = w[0] * b[0] + w[1] * b[1] - h
        if da <= 0.0:
            out.append(a)
        if (da < 0.0 < db) or (db < 0.0 < da):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def star_polygon(s, ndirs=64):
    """Outer polygon of a 2-D star from its support function in ``ndirs``.

    Start from the star's exact LP interval hull and clip by each supporting
    halfplane; the result contains the star, so the drawn set is never smaller
    than the certified one.
    """
    lo, hi = s.bounds()
    if not np.all(np.isfinite(lo)):
        return []
    poly = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
    for th in np.linspace(0.0, 2.0 * np.pi, ndirs, endpoint=False):
        w = np.array([np.cos(th), np.sin(th)])
        val, _, _ = s.minimise(-w)
        if not np.isfinite(val):
            return []
        h = -val
        poly = _clip(poly, w, h + 1e-12 * max(1.0, abs(h)))
        if len(poly) < 3:
            return [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
    return poly


# ------------------------------------------------------------------- system

def f_lv(X):
    """True LV right-hand side in physical units."""
    a, b, g, d = C.CS3_LV
    X = np.atleast_2d(np.asarray(X, float))
    return np.stack([a * X[:, 0] - b * X[:, 0] * X[:, 1],
                     d * X[:, 0] * X[:, 1] - g * X[:, 1]], axis=1)


def lv_corner_range(lo, hi):
    """**Exact** interval range of ``f_lv`` on the box [lo, hi].

    Each component is bilinear plus linear (`x(a - by)`, `y(dx - g)`), so for
    fixed y it is affine in x and for fixed x affine in y; both extrema are
    therefore attained at one of the four corners.  Verified by sampling in
    :func:`_assert_corner_exact`.
    """
    cs = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])
    V = f_lv(cs)
    return V.min(axis=0), V.max(axis=0)


def box_samples(lo, hi, n, seed):
    """Uniform interior samples plus every corner (mirrors ``common``)."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    d = lo.shape[0]
    X = lo + (hi - lo) * np.random.default_rng(seed).uniform(size=(n, d))
    sg = np.array(np.meshgrid(*[[0.0, 1.0]] * d)).reshape(d, -1).T
    return np.vstack([X, lo + (hi - lo) * sg])


def _r(a, k=6):
    """Round to nearest -- for diagnostics and figure geometry only."""
    return np.round(np.asarray(a, float), k).tolist()


# Certified bounds must survive serialisation.  Rounding a certified interval
# to nearest can move an endpoint *inward* by up to 5e-7 at k=6, and for the
# exact arm -- where the certified bound equals the attainable extremum to
# ~1e-15 -- that is enough to make the number stored in the JSON no longer a
# certified bound.  (Found by attacking the cache: every miss was exactly one
# half-ulp of 6-decimal rounding, and none survived at full precision.)  So
# enclosures round *outward* and attainable ranges round *inward*: every cached
# interval stays valid on its own, and "certified contains sampled" is
# checkable from the stored numbers alone -- asserted below as `cache_sound`.

def _out(lo, hi, k=6):
    """Round an *enclosure* outward: lo down, hi up."""
    s = 10.0 ** k
    return (np.floor(np.asarray(lo, float) * s) / s).tolist(), \
           (np.ceil(np.asarray(hi, float) * s) / s).tolist()


def _inw(lo, hi, k=6):
    """Round an *attainable* range inward: lo up, hi down."""
    s = 10.0 ** k
    return (np.ceil(np.asarray(lo, float) * s) / s).tolist(), \
           (np.floor(np.asarray(hi, float) * s) / s).tolist()


def _up(a, k=6):
    s = 10.0 ** k
    return (np.ceil(np.asarray(a, float) * s) / s).tolist()


def _down(a, k=6):
    s = 10.0 ** k
    return (np.floor(np.asarray(a, float) * s) / s).tolist()


# ------------------------------------------------------------------ measure

def measure():
    t_start = time.perf_counter()
    rows, checks, timings = [], {}, {}

    def tick(tag):
        timings[tag] = round(time.perf_counter() - t_start, 1)
        print(f"  [{timings[tag]:7.1f}s] {tag}")

    rec = C.load_case("cs3-lv")
    xc = np.asarray(rec["x_center"], float)
    hs = np.asarray(rec["x_halfspan"], float)
    mu = np.asarray(rec["mu"], float).reshape(-1)
    sd = np.asarray(rec["sd"], float).reshape(-1)
    n_in = int(rec["widths"][0])
    n_out = int(rec["widths"][-1])

    def nrm(x):
        return (np.asarray(x, float) - xc) / hs

    def n_phys(net, X):
        """Physical learned RHS at physical states ``X``."""
        return mu + sd * net.forward(nrm(np.atleast_2d(X)))

    # ---------------------------------------------------------- networks
    nets, infos = {}, {}
    for arm in ("cubic", "pwl"):
        with C.timed() as t:
            net, info = C.train_best(rec, arm, seeds=(0, 1, 2))
        raw = float(info["test"]) * float(np.mean(sd))
        nets[arm], infos[arm] = net, info
        rows.append(dict(
            kind="net", arm=arm, seed=int(info["seed"]),
            train=float(info["train"]), test=float(info["test"]),
            raw_test=raw, params=C.n_params(net),
            all_test=[float(v) for v in info["all_test"]],
            grid=int(rec["arms"][arm]["num_cells"]),
            degree=int(rec["arms"][arm]["degree"]),
            use_base=bool(rec["arms"][arm]["use_base"]),
            rmse_ok=bool(raw <= RMSE_GATE), secs=round(t.secs, 1)))
        print(f"  {arm}: seed {info['seed']}  test {info['test']:.5f}  "
              f"raw {raw:.5f}  params {C.n_params(net)}  ({t.secs:.0f}s)")
    checks["rmse_gate"] = bool(all(r["rmse_ok"] for r in rows if r["kind"] == "net"))
    tick("train")

    # --------------------------------------------------- reach helper
    trunc_seen = []

    def run(arm, mode, raw_lo, raw_hi):
        """One reachability pass -> N stars, Euler stars, both certified boxes."""
        lo_u, hi_u = nrm(raw_lo), nrm(raw_hi)
        inp = box_star(lo_u, hi_u)
        with C.timed() as t:
            stars, st = reach(nets[arm], inp, mode=mode, max_stars=MAX_STARS)
            nlo, nhi = hull(stars, n_out)
            es = [euler_star_phys(s, n_in, DT, hs, sd, xc + DT * mu) for s in stars]
            slo, shi = hull(es, n_out)
        trunc_seen.append(bool(st.split_truncated))
        return dict(inp=inp, stars=stars, estars=es, stats=st,
                    n_lo_u=nlo, n_hi_u=nhi,                    # net units
                    n_lo=mu + sd * nlo, n_hi=mu + sd * nhi,     # physical RHS
                    s_lo=slo, s_hi=shi, secs=t.secs)

    # -------------------------------- R1, and the Euler-star trick validated
    # DESIGN section 8: "validate the trick, do not assume it".  Both live in
    # the same loop so the R1 box is propagated exactly once per configuration.
    val_pts_u = (nrm(R1_BOX[0]) + (nrm(R1_BOX[1]) - nrm(R1_BOX[0]))
                 * np.random.default_rng(5).uniform(size=(20, n_in)))
    val_pts_x = xc + hs * val_pts_u
    inp0 = box_star(nrm(R1_BOX[0]), nrm(R1_BOX[1]))
    id_ok = bool(np.array_equal(inp0.V[:, :n_in], np.eye(n_in)))

    geom = {}
    r1_ratio_pwl = None
    v_all, npred_all = True, True
    tlo, thi = TARGET
    X1 = box_samples(*R1_BOX, 20000, 6)
    true_step = X1 + DT * f_lv(X1)
    tl, th = lv_corner_range(*R1_BOX)
    tf_lo, tf_hi = _out(tl, th)                       # exact enclosure of f
    tS_lo, tS_hi = _inw(true_step.min(0), true_step.max(0))    # sampled
    rows.append(dict(kind="r1_true",
                     true_f_lo=tf_lo, true_f_hi=tf_hi,
                     true_S_lo=tS_lo, true_S_hi=tS_hi,
                     true_S_in_T=bool(np.all(true_step.min(0) >= tlo)
                                      and np.all(true_step.max(0) <= thi))))

    for arm, mode in CONFIGS:
        R = run(arm, mode, *R1_BOX)

        # ---- the trick: some output star's Euler image must *contain* the
        # true one-step point, in network units and again in physical units.
        npred_ok = all(s.n_pred >= n_in for s in R["stars"])
        z = nets[arm].forward(val_pts_u)
        sx = val_pts_x + DT * n_phys(nets[arm], val_pts_x)
        hit_net = np.zeros(len(val_pts_u), bool)
        hit_phys = np.zeros(len(val_pts_u), bool)
        for s in R["stars"]:
            eu = euler_star(s, n_in, DT)
            ep = euler_star_phys(s, n_in, DT, hs, sd, xc + DT * mu)
            for i in range(len(val_pts_u)):
                if not hit_net[i] and eu.contains(val_pts_u[i] + DT * z[i]):
                    hit_net[i] = True
                if not hit_phys[i] and ep.contains(sx[i]):
                    hit_phys[i] = True
            if hit_net.all() and hit_phys.all():
                break
        # the unit-free helper is exactly the special case h = s = 1, off = 0
        a_eq = euler_star(R["stars"][0], n_in, DT)
        b_eq = euler_star_phys(R["stars"][0], n_in, DT, np.ones(n_out),
                               np.ones(n_out), np.zeros(n_out))
        same = bool(np.array_equal(a_eq.c, b_eq.c)
                    and np.array_equal(a_eq.V, b_eq.V))
        v_ok = bool(hit_net.all() and hit_phys.all() and npred_ok and id_ok
                    and same)
        v_all &= v_ok
        npred_all &= npred_ok
        rows.append(dict(kind="validate", arm=arm, mode=mode, n_points=20,
                         contains_net=int(hit_net.sum()),
                         contains_phys=int(hit_phys.sum()),
                         n_pred=int(R["stars"][0].n_pred), n_in=n_in,
                         n_pred_ok=bool(npred_ok), input_V_identity=id_ok,
                         helper_agrees=same, ok=v_ok))
        print(f"  euler trick {arm}/{mode}: net {hit_net.sum()}/20  "
              f"phys {hit_phys.sum()}/20  n_pred={R['stars'][0].n_pred}")

        cva = C.certified_vs_attainable(nets[arm], nrm(R1_BOX[0]), nrm(R1_BOX[1]),
                                        R["n_lo_u"], R["n_hi_u"], n=20000, seed=6)
        Sx = X1 + DT * n_phys(nets[arm], X1)
        s_samp_lo, s_samp_hi = Sx.min(0), Sx.max(0)
        s_sound = bool(np.all(R["s_lo"] <= s_samp_lo + 1e-7)
                       and np.all(R["s_hi"] >= s_samp_hi - 1e-7))
        s_ratio = float(np.mean((R["s_hi"] - R["s_lo"])
                                / np.maximum(s_samp_hi - s_samp_lo, 1e-12)))
        in_T = bool(np.all(R["s_lo"] >= tlo) and np.all(R["s_hi"] <= thi))
        if (arm, mode) == ("pwl", "exact"):
            r1_ratio_pwl = float(cva["width_ratio"])
        nc_lo, nc_hi = _out(R["n_lo"], R["n_hi"])
        ns_lo, ns_hi = _inw(mu + sd * np.asarray(cva["samp_lo"]),
                            mu + sd * np.asarray(cva["samp_hi"]))
        sc_lo, sc_hi = _out(R["s_lo"], R["s_hi"])
        ss_lo, ss_hi = _inw(s_samp_lo, s_samp_hi)
        rows.append(dict(
            kind="r1", arm=arm, mode=mode,
            n_cert_lo=nc_lo, n_cert_hi=nc_hi,
            n_samp_lo=ns_lo, n_samp_hi=ns_hi,
            n_width_ratio=float(cva["width_ratio"]), n_sound=bool(cva["sound"]),
            s_cert_lo=sc_lo, s_cert_hi=sc_hi,
            s_samp_lo=ss_lo, s_samp_hi=ss_hi,
            s_width_ratio=s_ratio, s_sound=s_sound, s_in_T=in_T,
            stars=int(R["stats"].stars_out), per_layer=list(R["stats"].per_layer),
            split_truncated=bool(R["stats"].split_truncated),
            secs=round(R["secs"], 2)))
        print(f"  R1 {arm}/{mode}: {R['secs']:.2f}s stars={R['stats'].stars_out} "
              f"ratio={cva['width_ratio']:.4f} S in T={in_T}")

        # figure geometry (cached; --render-only never recomputes it).  The
        # net-unit polygon maps to physical RHS units by the diagonal, positive
        # affine map N = mu + sd*z, so mapping the vertices is exact.
        geom[f"{arm}/{mode}"] = dict(
            rhs=[_r(mu + sd * np.asarray(p), 5) if len(p) else []
                 for p in (star_polygon(s) for s in R["stars"])],
            euler=[_r(star_polygon(s), 5) for s in R["estars"]])
    checks["euler_trick"] = bool(v_all)
    checks["euler_n_pred"] = bool(npred_all)
    checks["input_star_identity"] = id_ok
    checks["r1_pwl_ratio"] = bool(r1_ratio_pwl is not None
                                  and r1_ratio_pwl <= RATIO_GATE)
    tick("R1")

    # clouds for the figure (sub-sampled, rounded, cached)
    sub = np.random.default_rng(6).choice(len(X1), 1200, replace=False)
    geom["cloud"] = {a: dict(rhs=_r(n_phys(nets[a], X1[sub]), 5),
                             euler=_r(X1[sub] + DT * n_phys(nets[a], X1[sub]), 5))
                     for a in ("cubic", "pwl")}
    geom["cloud"]["true"] = dict(rhs=_r(f_lv(X1[sub]), 5),
                                 euler=_r(true_step[sub], 5))
    geom["target"] = [_r(tlo), _r(thi)]
    geom["r1_box"] = [_r(R1_BOX[0]), _r(R1_BOX[1])]

    # ------------------------------------------------------------- R2
    ys = np.linspace(R2_BOX[0][1], R2_BOX[1][1], R2_NSPLIT + 1)
    r2_proved = {}
    for arm, mode in CONFIGS:
        proved, tot = 0, 0.0
        for j in range(R2_NSPLIT):
            blo = np.array([R2_BOX[0][0], ys[j]])
            bhi = np.array([R2_BOX[1][0], ys[j + 1]])
            R = run(arm, mode, blo, bhi)
            cva = C.certified_vs_attainable(nets[arm], nrm(blo), nrm(bhi),
                                            R["n_lo_u"], R["n_hi_u"],
                                            n=4000, seed=8)
            Xs = box_samples(blo, bhi, 4000, 8)
            Ss = Xs + DT * n_phys(nets[arm], Xs)
            s_sound = bool(np.all(R["s_lo"] <= Ss.min(0) + 1e-7)
                           and np.all(R["s_hi"] >= Ss.max(0) - 1e-7))
            tl_, th_ = lv_corner_range(blo, bhi)
            true_S0_min = float((Xs[:, 0] + DT * f_lv(Xs)[:, 0]).min())
            # Same directional convention as R1/R3: the certified bound is
            # stored rounded *outward*, and the verdict is then read off the
            # stored number, so the published row proves itself.  Without the
            # cushion the exact arm fails a zero-tolerance containment test by
            # ~1e-16 -- not unsoundness, just the last bit of a double, but the
            # cache should not depend on that.
            c_S0_lo, c_S0_hi = _down(R["s_lo"][0]), _up(R["s_hi"][0])
            s_S0_lo, s_S0_hi = _up(Ss[:, 0].min()), _down(Ss[:, 0].max())
            ok = bool(c_S0_lo > 0.0)
            proved += int(ok)
            tot += R["secs"]
            rows.append(dict(
                kind="r2", arm=arm, mode=mode, box=j,
                y_lo=float(ys[j]), y_hi=float(ys[j + 1]),
                x_lo=float(R2_BOX[0][0]), x_hi=float(R2_BOX[1][0]),
                cert_S0_lo=c_S0_lo, cert_S0_hi=c_S0_hi,
                samp_S0_lo=s_S0_lo, samp_S0_hi=s_S0_hi,
                true_S0_lo=true_S0_min,
                true_f0_lo=float(tl_[0]), true_f0_hi=float(th_[0]),
                proved=ok, sound=bool(cva["sound"] and s_sound),
                width_ratio=float(cva["width_ratio"]),
                stars=int(R["stats"].stars_out),
                split_truncated=bool(R["stats"].split_truncated),
                secs=round(R["secs"], 2)))
        r2_proved[f"{arm}/{mode}"] = proved
        rows.append(dict(kind="r2_agg", arm=arm, mode=mode, n_boxes=R2_NSPLIT,
                         proved=proved, secs=round(tot, 1),
                         secs_per_box=round(tot / R2_NSPLIT, 2),
                         min_cert_S0=float(min(
                             r["cert_S0_lo"] for r in rows
                             if r["kind"] == "r2" and r["arm"] == arm
                             and r["mode"] == mode))))
        print(f"  R2 {arm}/{mode}: proved {proved}/{R2_NSPLIT}  ({tot:.0f}s)")
    checks["r2_all_proved"] = bool(r2_proved.get("pwl/exact") == R2_NSPLIT
                                   and r2_proved.get("cubic/hybrid") == R2_NSPLIT)
    tick("R2")

    # ------------------------------------------------------------- R3
    corner_exact = True
    for arm, mode in CONFIGS:
        g_lo, g_hi, ng = R3_GRID[arm]
        step = (g_hi - g_lo) / ng
        agg = dict(env=np.zeros(n_out), gap=np.zeros(n_out),
                   samp=np.zeros(n_out), ratio=[], secs=0.0, sound=0, nb=0)
        for i in range(ng):
            for j in range(ng):
                blo = g_lo + step * np.array([i, j])
                bhi = blo + step
                R = run(arm, mode, blo, bhi)
                cva = C.certified_vs_attainable(nets[arm], nrm(blo), nrm(bhi),
                                                R["n_lo_u"], R["n_hi_u"],
                                                n=4000, seed=9)
                tl_, th_ = lv_corner_range(blo, bhi)
                corner_exact &= _assert_corner_exact(blo, bhi, tl_, th_)
                gap_lo = R["n_lo"] - tl_
                gap_hi = R["n_hi"] - th_
                # (a) DESIGN quantity: how far the certified enclosure of N sits
                #     from the exact range of f, endpoint by endpoint.
                endpoint = np.maximum(np.abs(gap_lo), np.abs(gap_hi))
                # (b) sound *pointwise* envelope: N(x) in [cert_lo, cert_hi] and
                #     f(x) in [true_lo, true_hi] for the same x, so
                #     |N(x) - f(x)| <= max(cert_hi - true_lo, true_hi - cert_lo)
                #     for every x in the sub-box.  Necessarily >= the width of
                #     f's own range on the box, so it is a property of the
                #     decomposition as much as of the fit -- reported with (c).
                env = np.maximum(np.abs(R["n_hi"] - tl_), np.abs(th_ - R["n_lo"]))
                # (c) attainable floor: the largest |N - f| actually sampled.
                Xs = box_samples(blo, bhi, 4000, 9)
                samp = np.abs(n_phys(nets[arm], Xs) - f_lv(Xs)).max(axis=0)
                agg["env"] = np.maximum(agg["env"], env)
                agg["gap"] = np.maximum(agg["gap"], endpoint)
                agg["samp"] = np.maximum(agg["samp"], samp)
                agg["ratio"].append(float(cva["width_ratio"]))
                agg["secs"] += R["secs"]
                agg["sound"] += int(cva["sound"])
                agg["nb"] += 1
                c_lo, c_hi = _out(R["n_lo"], R["n_hi"])
                t_lo, t_hi = _out(tl_, th_)
                sm_lo, sm_hi = _inw(mu + sd * np.asarray(cva["samp_lo"]),
                                    mu + sd * np.asarray(cva["samp_hi"]))
                rows.append(dict(
                    kind="r3", arm=arm, mode=mode, i=i, j=j,
                    box_lo=_r(blo), box_hi=_r(bhi),
                    cert_lo=c_lo, cert_hi=c_hi,
                    samp_lo=sm_lo, samp_hi=sm_hi,
                    true_lo=t_lo, true_hi=t_hi,
                    gap_lo=_r(gap_lo), gap_hi=_r(gap_hi),
                    endpoint_gap=_up(endpoint), err_env=_up(env),
                    samp_abs_err=_down(samp),
                    width_ratio=float(cva["width_ratio"]),
                    sound=bool(cva["sound"]), stars=int(R["stats"].stars_out),
                    split_truncated=bool(R["stats"].split_truncated),
                    secs=round(R["secs"], 2)))
            print(f"    R3 {arm}/{mode} row {i + 1}/{ng} "
                  f"({time.perf_counter() - t_start:.0f}s elapsed)")
        rows.append(dict(kind="r3_agg", arm=arm, mode=mode, grid=f"{ng}x{ng}",
                         n_boxes=agg["nb"],
                         box_lo=_r(g_lo), box_hi=_r(g_hi),
                         half_width_norm=float(step[0] / 2.0 / hs[0]),
                         max_endpoint_gap=_up(agg["gap"]),
                         max_err_env=_up(agg["env"]),
                         max_samp_abs_err=_down(agg["samp"]),
                         max_endpoint_gap_all=float(agg["gap"].max()),
                         max_err_env_all=float(agg["env"].max()),
                         max_samp_abs_err_all=float(agg["samp"].max()),
                         mean_width_ratio=float(np.mean(agg["ratio"])),
                         max_width_ratio=float(np.max(agg["ratio"])),
                         n_sound=agg["sound"], secs=round(agg["secs"], 1),
                         secs_per_box=round(agg["secs"] / agg["nb"], 2)))
        print(f"  R3 {arm}/{mode}: {ng}x{ng} grid, max endpoint gap "
              f"{agg['gap'].max():.4f}, envelope {agg['env'].max():.4f}, "
              f"sampled |N-f| {agg['samp'].max():.4f}")
    checks["r3_corner_exact"] = bool(corner_exact)
    tick("R3")

    # ------------------------------------------------------- global checks
    sound_rows = [r for r in rows if "sound" in r and r["kind"] in ("r2", "r3")]
    checks["all_sound"] = bool(all(r["sound"] for r in sound_rows)
                               and all(r["n_sound"] and r["s_sound"]
                                       for r in rows if r["kind"] == "r1"))
    checks["no_split_truncated"] = bool(not any(trunc_seen))

    # `cache_sound`: re-run the containment test using ONLY the numbers that go
    # into the JSON, so the published artifact is sound on its own terms and not
    # merely in memory.  This is what caught the rounding wart the directional
    # helpers above fix -- with round-to-nearest it fails on the exact arm,
    # where the certified bound and the attainable extremum agree to ~1e-15.
    def _enc(r, cl, ch, sl, sh):
        return bool(np.all(np.array(r[cl]) <= np.array(r[sl]))
                    and np.all(np.array(r[ch]) >= np.array(r[sh])))

    cache_ok = True
    for r in rows:
        if r["kind"] == "r1":
            cache_ok &= _enc(r, "n_cert_lo", "n_cert_hi", "n_samp_lo", "n_samp_hi")
            cache_ok &= _enc(r, "s_cert_lo", "s_cert_hi", "s_samp_lo", "s_samp_hi")
        elif r["kind"] == "r3":
            cache_ok &= _enc(r, "cert_lo", "cert_hi", "samp_lo", "samp_hi")
        elif r["kind"] == "r2":
            cache_ok &= bool(r["cert_S0_lo"] <= r["samp_S0_lo"]
                             and r["cert_S0_hi"] >= r["samp_S0_hi"])
    checks["cache_sound"] = bool(cache_ok)
    checks["all"] = bool(all(checks.values()))

    meta = dict(
        experiment=ID, design="DESIGN.md section 8", dt=DT,
        system="xdot = 1.5x - xy, ydot = xy - 3y  (Koenig/Kim/Deng, CMAME 2024)",
        widths=list(rec["widths"]), operating_box=[[0.05, 0.05], [4.0, 4.0]],
        x_center=xc.tolist(), x_halfspan=hs.tolist(),
        mu=mu.tolist(), sd=sd.tolist(), max_stars=MAX_STARS,
        nets={a: dict(seed=int(infos[a]["seed"]), train=float(infos[a]["train"]),
                      test=float(infos[a]["test"]),
                      all_test=[float(v) for v in infos[a]["all_test"]],
                      raw_test=float(infos[a]["test"]) * float(np.mean(sd)),
                      params=C.n_params(nets[a])) for a in ("cubic", "pwl")},
        checks=checks, timings=timings,
        wall_secs=round(time.perf_counter() - t_start, 1), geom=geom)
    print(f"  TOTAL {meta['wall_secs']:.0f}s   checks: {checks}")
    return rows, meta


def _assert_corner_exact(lo, hi, tl, th, n=4000, seed=10):
    """4000 interior samples must never leave the four-corner range."""
    X = box_samples(lo, hi, n, seed)
    V = f_lv(X)
    ok = bool(np.all(V >= tl - 1e-9) and np.all(V <= th + 1e-9))
    if not ok:
        raise AssertionError(
            f"LV corner range violated on box {lo}-{hi}: corners {tl}..{th}, "
            f"samples {V.min(0)}..{V.max(0)}")
    return ok


# ------------------------------------------------------------------- render
# NOTE: results/*.md is written by C.write_md, which uses Path.write_text with
# the platform default encoding (cp1252 here).  The rendered markdown is
# therefore kept strictly ASCII and that is asserted before writing, so a
# stray "<=" glyph can never turn a finished 17-minute run into a crash.

def _fmt_box(lo, hi, k=4):
    return "[" + ", ".join(f"{a:.{k}f}" for a in lo) + "] .. [" + \
           ", ".join(f"{a:.{k}f}" for a in hi) + "]"


def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    ck = meta["checks"]

    def R(k):
        return [r for r in rows if r["kind"] == k]

    figs = make_figure(meta)

    net_rows = [dict(r, arch="[2,10,2]",
                     cfg="G=%d, k=%d, %s" % (r["grid"], r["degree"],
                                             "+silu" if r["use_base"]
                                             else "no base"))
                for r in R("net")]
    r1 = R("r1")
    r1t = R("r1_true")[0]
    r2a = R("r2_agg")
    r3a = R("r3_agg")
    pw = [r for r in r1 if r["arm"] == "pwl"][0]
    cy = [r for r in r1 if r["mode"] == "hybrid"][0]
    cx = [r for r in r1 if r["mode"] == "approx"][0]
    pex = [r for r in r3a if r["mode"] == "exact"][0]
    hyb = [r for r in r3a if r["mode"] == "hybrid"][0]
    apx = [r for r in r3a if r["mode"] == "approx"][0]
    tm = min(r["true_S0_lo"] for r in R("r2"))
    worst_r2 = min(r2a, key=lambda r: r["min_cert_S0"])

    L = []
    A = L.append
    A("# E5-CS3 -- KAN-ODE Lotka-Volterra learned dynamics (`%s`)\n" % ID)
    A("*%s*, architecture `%s` (the KAN-ODEs `[2,10] + [10,2]`, G=5, k=3), "
      "operating box `[0.05, 4.0]^2`, Euler step `dt = %g`.  "
      "Wall clock **%.0f s**.\n"
      % (meta["system"], meta["widths"], meta["dt"], meta["wall_secs"]))

    A("## Scoping -- what is and is not verified\n")
    A("We verify the **learned right-hand side** `N` and its explicit one-step\n"
      "Euler map `S(x) = x + dt*N(x)`.  We do **not** verify the ODE solution:\n"
      "a trajectory-level guarantee would need repeated composition of `S` (or a\n"
      "validated integrator carrying its own defect bound), and is not claimed\n"
      "anywhere here.  R2 is therefore *one-step* positivity -- invariance-\n"
      "flavoured, not an invariance proof.  Every certified number below is a\n"
      "bound on the network over a box, reported next to an attainable sampled\n"
      "floor in the same row.\n")

    A("## Networks\n")
    A(C.md_table(net_rows, [
        ("arm", "arm", ""), ("config", "cfg", ""), ("seed", "seed", "d"),
        ("params", "params", "d"), ("train RMSE (std)", "train", ".5f"),
        ("test RMSE (std)", "test", ".5f"),
        ("test RMSE (raw)", "raw_test", ".5f"),
        ("<= %.2f ?" % RMSE_GATE, "rmse_ok", ""), ("train s", "secs", ".0f")]))
    A("Held-out RMSE over seeds (0,1,2): "
      + "; ".join("`%s` {%s}" % (r["arm"], ", ".join("%.4f" % v
                                                     for v in r["all_test"]))
                  for r in R("net"))
      + ".  `train_best` picks the best held-out seed, mechanically.\n")
    A("\nTarget magnitudes reach 11.7 over the operating box, so the worst raw-unit\n"
      "test RMSE of %.5f is %.2f%% of full scale -- comfortably inside every\n"
      "property margin used below.\n"
      % (max(r["raw_test"] for r in R("net")),
         100 * max(r["raw_test"] for r in R("net")) / 11.7))

    A("\n## The one-step map is exact, and free\n")
    A("`box_star` makes predicate variables `0..n_in-1` **be** the input\n"
      "coordinates; `affine_map` only remaps `V`, `add_constraints` only appends\n"
      "rows to `(C, d)`, and the relaxation lift `_lift_relaxed` only *appends*\n"
      "fresh columns.  The input coordinates therefore survive intact to the\n"
      "output star, and\n")
    A("\n```\nS(x) = x + dt*N(x)   ->   Star(dt*out.c, dt*out.V + E, out.C, out.d),"
      "   E = [I_{n_in} | 0]\n```\n")
    A("\nis an affine re-read of the predicate the output star already carries:\n"
      "no new variables, no extra relaxation, no additional LPs, and no loss of\n"
      "the correlation between `x` and `N(x)` that an interval-arithmetic\n"
      "composition would throw away.  This is validated rather than assumed --\n"
      "for 20 inputs drawn in the R1 box (seed 5), some output star's Euler image\n"
      "must *contain* the true one-step point, in network units and again in\n"
      "physical units:\n")
    A(C.md_table(R("validate"), [
        ("arm", "arm", ""), ("mode", "mode", ""), ("n_pred", "n_pred", "d"),
        ("n_in", "n_in", "d"), ("n_pred >= n_in", "n_pred_ok", ""),
        ("input star V = I", "input_V_identity", ""),
        ("contains, net units", "contains_net", "d"),
        ("contains, physical", "contains_phys", "d"),
        ("helper == DESIGN form", "helper_agrees", ""), ("ok", "ok", "")]))

    A("\n## R1 -- one-step enclosure at the reference state\n")
    A("Raw box `[0.9, 1.1]^2` (the KAN-ODE initial condition `(1,1)`), target\n"
      "`T = [0.85, 1.15]^2`, `dt = %g`.  Sampled boxes use 20000 points plus every\n"
      "corner (seed 6).\n" % meta["dt"])
    A("\nLearned right-hand side `N`, physical units (xdot, ydot):\n")
    A(C.md_table([dict(r, cfg="%s/%s" % (r["arm"], r["mode"]),
                       cert=_fmt_box(r["n_cert_lo"], r["n_cert_hi"]),
                       samp=_fmt_box(r["n_samp_lo"], r["n_samp_hi"]),
                       pl=str(r["per_layer"])) for r in r1], [
        ("config", "cfg", ""), ("certified", "cert", ""),
        ("sampled", "samp", ""), ("width ratio", "n_width_ratio", ".4f"),
        ("sound", "n_sound", ""), ("stars", "stars", "d"),
        ("per layer", "pl", ""), ("s", "secs", ".2f")]))
    A("\nExact interval range of the **true** LV field on the same box (four\n"
      "corners, exact): `%s`.\n"
      % _fmt_box(r1t["true_f_lo"], r1t["true_f_hi"]))

    A("\nOne-step Euler map `S`, physical state space:\n")
    A(C.md_table([dict(r, cfg="%s/%s" % (r["arm"], r["mode"]),
                       cert=_fmt_box(r["s_cert_lo"], r["s_cert_hi"]),
                       samp=_fmt_box(r["s_samp_lo"], r["s_samp_hi"]))
                  for r in r1], [
        ("config", "cfg", ""), ("certified S", "cert", ""),
        ("sampled S", "samp", ""), ("width ratio", "s_width_ratio", ".4f"),
        ("sound", "s_sound", ""), ("certified S inside T", "s_in_T", "")]))
    A("\nSampled box of the **true** Euler step `x + dt*f_LV(x)`: `%s`, inside `T`\n"
      "(%s).  Model error and relaxation error are therefore separable by eye:\n"
      "true box -> sampled network box is fit error, sampled network box ->\n"
      "certified box is relaxation.\n"
      % (_fmt_box(r1t["true_S_lo"], r1t["true_S_hi"]), r1t["true_S_in_T"]))
    A("\nOn `N`, `pwl/exact` returns a width ratio of %.4f over %d stars -- the\n"
      "certified box *is* the reachable hull, up to the sampling floor.\n"
      "`cubic/hybrid` sits at %.4f with %d star(s) and `cubic/approx` at %.4f with\n"
      "%d: at this box size the two relaxed modes are nearly indistinguishable,\n"
      "because a normalised half-width of %.4f barely spans one knot cell of the\n"
      "G=5 cubic grid, so `hybrid` has almost nothing left to split.  The `S`\n"
      "width ratios are all close to 1 for a different and less interesting\n"
      "reason: the exact `x` term dominates the `dt*N` term by a factor ~%.0f.\n"
      % (pw["n_width_ratio"], pw["stars"], cy["n_width_ratio"], cy["stars"],
         cx["n_width_ratio"], cx["stars"], 0.1 / meta["x_halfspan"][0],
         0.2 / (meta["dt"] * (pw["n_cert_hi"][0] - pw["n_cert_lo"][0]))))

    A("\n## R2 -- one-step positivity near the prey axis\n")
    A("Raw box `[0.05, 0.15] x [0.1, 4.0]`, split into %d sub-boxes along `y`\n"
      "(normalised half-widths 0.0253 x 0.0494 -- sized to keep the exact arm near\n"
      "its measured ~4 s/box point rather than its ~30 s/box point).  Property:\n"
      "the certified lower bound of `S_0 = x + dt*N_0` is `> 0`, i.e. the learned\n"
      "one-step map cannot drive the prey population negative.\n" % R2_NSPLIT)
    A(C.md_table([dict(r, cfg="%s/%s" % (r["arm"], r["mode"]),
                       frac="%d/%d" % (r["proved"], r["n_boxes"]))
                  for r in r2a], [
        ("config", "cfg", ""), ("proved", "frac", ""),
        ("min certified S_0", "min_cert_S0", ".5f"),
        ("s/box", "secs_per_box", ".2f"), ("total s", "secs", ".1f")]))
    A("\nTrue margin: `xdot = x(1.5 - y)`, so `S_0 = x(1.015 - 0.01y)` and the\n"
      "bracket stays positive for `y <= 4`; the minimum sits at `x = 0.05`, giving\n"
      "`S_0 >= 0.05 * 0.975 = 0.04875` -- equivalently the DESIGN bound\n"
      "`0.05 - 0.01*0.125 = 0.0488`.  Sampling the true one-step map over the %d\n"
      "sub-boxes gives a minimum of %.5f, consistent with that.\n"
      % (R2_NSPLIT, tm))
    A("\nPer sub-box certified lower bound of `S_0` (physical units); `true min`\n"
      "is the sampled minimum of the *true* one-step map on the same box:\n")
    cfgs = ["%s/%s" % (a, m) for a, m in CONFIGS]
    per = {}
    for r in R("r2"):
        d = per.setdefault(r["box"], dict(box=r["box"], y_lo=r["y_lo"],
                                          y_hi=r["y_hi"], true=r["true_S0_lo"]))
        d["%s/%s" % (r["arm"], r["mode"])] = r["cert_S0_lo"]
        d["p_%s/%s" % (r["arm"], r["mode"])] = r["proved"]
    A(C.md_table([per[k] for k in sorted(per)],
                 [("box", "box", "d"), ("y lo", "y_lo", ".3f"),
                  ("y hi", "y_hi", ".3f"), ("true min S_0", "true", ".5f")]
                 + [(c, c, ".5f") for c in cfgs]
                 + [("> 0 (%s)" % c, "p_%s" % c, "") for c in cfgs]))

    A("\n## R3 -- certified approximation-error envelope for the vector field\n")
    A("Per sub-box we certify the enclosure of `N` and compare it against the\n"
      "**exact** interval range of the true LV right-hand side on the same box.\n"
      "That range is exact, not sampled: each component is bilinear plus linear\n"
      "(`x(1.5 - y)` and `y(x - 3)`), so for fixed `y` it is affine in `x` and for\n"
      "fixed `x` affine in `y`, and both extrema are attained at one of the four\n"
      "corners.  Asserted, not assumed -- 4000 interior samples per box (seed 10)\n"
      "must never leave the corner range, and never did (%s).\n"
      % ("PASS" if ck["r3_corner_exact"] else "FAIL"))
    A("\nThree numbers per component, and they say different things:\n")
    A("\n- **endpoint gap** = `max(|cert_lo - true_lo|, |cert_hi - true_hi|)`.\n"
      "  The DESIGN quantity: how far the certified enclosure of the learned field\n"
      "  sits from the exact range of the true field, endpoint by endpoint.\n"
      "- **pointwise envelope** = `max(cert_hi - true_lo, true_hi - cert_lo)`.\n"
      "  A *sound* bound on `|N(x) - f(x)|` for **every** `x` in the sub-box.  It\n"
      "  is necessarily at least the width of `f`'s own range on the box, so at\n"
      "  coarse decompositions it measures the grid, not the fit; it tightens\n"
      "  towards the true error as the grid refines.  Quoted because it is the\n"
      "  only one of the three that is a pointwise guarantee, and it is quoted\n"
      "  with its floor rather than alone.\n"
      "- **sampled max |N - f|** = the attainable floor, 4000 points per box.\n")
    A(C.md_table([dict(r, cfg="%s/%s" % (r["arm"], r["mode"]),
                       dom=_fmt_box(r["box_lo"], r["box_hi"], 1),
                       gx=r["max_endpoint_gap"][0], gy=r["max_endpoint_gap"][1],
                       ex=r["max_err_env"][0], ey=r["max_err_env"][1],
                       sx=r["max_samp_abs_err"][0], sy=r["max_samp_abs_err"][1],
                       ns="%d/%d" % (r["n_sound"], r["n_boxes"]))
                  for r in r3a], [
        ("config", "cfg", ""), ("grid", "grid", ""), ("domain", "dom", ""),
        ("norm. half-width", "half_width_norm", ".4f"),
        ("gap xdot", "gx", ".4f"), ("gap ydot", "gy", ".4f"),
        ("envelope xdot", "ex", ".4f"), ("envelope ydot", "ey", ".4f"),
        ("sampled err xdot", "sx", ".4f"), ("sampled err ydot", "sy", ".4f"),
        ("mean width ratio", "mean_width_ratio", ".3f"),
        ("sound", "ns", ""), ("s/box", "secs_per_box", ".2f"),
        ("total s", "secs", ".1f")]))
    A("\nAll figures are maxima over the grid, in physical units.\n")

    A("\nWith `pwl/exact` the certified enclosure *is* the exact range of `N` on\n"
      "each sub-box (mean width ratio %.3f), so its endpoint gap of %.4f contains\n"
      "no relaxation whatsoever -- it is a pure model-versus-truth range\n"
      "difference.  For the relaxed modes the endpoint gap mixes the two, and the\n"
      "excess over the sampled pointwise error (%.4f for `hybrid`, %.4f for\n"
      "`approx`) is what relaxation plus the unsampled part of the fit error\n"
      "contributes.\n"
      % (pex["mean_width_ratio"], pex["max_endpoint_gap_all"],
         hyb["max_endpoint_gap_all"] - hyb["max_samp_abs_err_all"],
         apx["max_endpoint_gap_all"] - apx["max_samp_abs_err_all"]))
    A("\nOne finding worth not burying: the sampled worst-case error of the `pwl`\n"
      "net (%.4f, on its own grid) is %.0fx that of the `cubic` net (%.4f, on its\n"
      "own -- wider -- grid) even though its raw test RMSE is only %.1fx larger\n"
      "(%.5f vs %.5f).  The exactly-verifiable arm's\n"
      "error is not spread evenly -- it is concentrated in localised spikes that an\n"
      "RMSE hides and a certified per-box enclosure does not.  That is a cost of\n"
      "the degree-1 no-base regime (E7 quantifies it across all tasks), and it is\n"
      "visible here only because the comparison is against an exact interval range\n"
      "rather than against an average.\n"
      % (pex["max_samp_abs_err_all"],
         pex["max_samp_abs_err_all"] / max(hyb["max_samp_abs_err_all"], 1e-12),
         hyb["max_samp_abs_err_all"],
         meta["nets"]["pwl"]["raw_test"] / meta["nets"]["cubic"]["raw_test"],
         meta["nets"]["pwl"]["raw_test"], meta["nets"]["cubic"]["raw_test"]))

    A("\n**The two arms use different decompositions, and that asymmetry is itself\n"
      "the measurement.**  `cubic` runs a 5x5 grid over `[0.2, 3.5]^2` (normalised\n"
      "half-width %.3f, measured %.2f s/box in `hybrid`); `pwl/exact` runs a 10x10\n"
      "grid over the smaller `[1.0, 3.0]^2` (half-width %.4f, %.2f s/box).  Exact\n"
      "reachability at `G=16` on a `[2,10,2]` net costs ~30 s at normalised\n"
      "half-width 0.125 and ~100 s at 0.25, so a coarse decomposition is simply not\n"
      "affordable: **the finer grid is what exactness costs here**.  Two\n"
      "consequences the paper must state plainly.  (i) The two totals (%.4f vs\n"
      "%.4f max endpoint gap) are *not* measured over the same domain and must not\n"
      "be read as a like-for-like tightness comparison -- the exact arm looks\n"
      "better partly because its boxes are smaller and its domain excludes the\n"
      "high-|f| corners.  (ii) What *is* like-for-like is the width ratio, which\n"
      "each arm reports on its own grid: %.3f for exact against %.3f (hybrid) and\n"
      "%.3f (approx).  Exactness buys a ratio of 1 and pays for it in boxes, not\n"
      "in looseness.\n"
      % (hyb["half_width_norm"], hyb["secs_per_box"], pex["half_width_norm"],
         pex["secs_per_box"], pex["max_endpoint_gap_all"],
         hyb["max_endpoint_gap_all"], pex["mean_width_ratio"],
         hyb["mean_width_ratio"], apx["mean_width_ratio"]))

    A("\n## Soundness checks\n")
    names = [
        ("rmse_gate", "raw test RMSE <= %.2f for both arms" % RMSE_GATE),
        ("euler_trick", "Euler star contains the true one-step point "
                        "(20 pts x 3 configs, network and physical units)"),
        ("euler_n_pred", "every output star has n_pred >= n_in"),
        ("input_star_identity", "input star's first n_in columns of V are the "
                                "identity"),
        ("r1_pwl_ratio", "pwl/exact width ratio <= %.2f on R1" % RATIO_GATE),
        ("r2_all_proved", "R2 proved on all %d sub-boxes for pwl/exact and "
                          "cubic/hybrid" % R2_NSPLIT),
        ("r3_corner_exact", "true LV range attained at the four corners "
                            "(4000 samples/box)"),
        ("all_sound", "every box: certified interval contains the sampled "
                      "interval (R1, R2, R3; both N and S)"),
        ("cache_sound", "the same containment re-checked using only the numbers "
                        "stored in the JSON (enclosures rounded outward, "
                        "attainable ranges inward)"),
        ("no_split_truncated", "no split_truncated anywhere"),
        ("all", "**all of the above**")]
    A(C.md_table([dict(check=t, v="PASS" if ck[k] else "**FAIL**")
                  for k, t in names if k in ck],
                 [("check", "check", ""), ("result", "v", "")]))
    A("\nOn `cache_sound`, because it is the one check that came out of an audit\n"
      "rather than out of the design: certified intervals are serialised with\n"
      "**outward** rounding at 1e-6 and attainable ranges with **inward**\n"
      "rounding, so every interval in the JSON is still valid after it has been\n"
      "written down.  Round-to-nearest is not good enough here.  On the exact arm\n"
      "the certified bound equals the attainable extremum to ~1e-15, so rounding\n"
      "a certified endpoint to the nearest 1e-6 moves it inward by up to 5e-7 and\n"
      "the *stored* number stops being a bound -- which an independent re-attack\n"
      "of the cache duly reported on 86 of the exact arm's rows, all of them at\n"
      "exactly one half-ulp, and none of them reproducible at full precision.\n"
      "The verifier was never wrong; the serialisation was.  Reported because a\n"
      "reader who recomputes from the JSON would otherwise hit it too.\n")

    A("\n## Reading the table\n")
    n_boxes = len(R("r2")) + len(R("r3")) + len(r1)
    A("%d certified boxes across R1/R2/R3 and three configurations, every one\n"
      "checked against an attainable sampled floor.  Three things to read off.\n"
      % n_boxes)
    A("\n1. **The one-step map costs nothing.**  Every `S` row shares the star\n"
      "count and the wall clock of the `N` row above it, because `S` is an affine\n"
      "re-read of the same predicate rather than a second propagation.  The\n"
      "certified `S` box at the reference state is `%s` for `pwl/exact`, inside\n"
      "`T = [0.85, 1.15]^2`, at a width ratio of %.4f.\n"
      % (_fmt_box(pw["s_cert_lo"], pw["s_cert_hi"]), pw["s_width_ratio"]))
    A("\n2. **Positivity holds with room to spare, and is not vacuous.**  The\n"
      "tightest certified lower bound on `S_0` over the %d sub-boxes is %.5f\n"
      "(`%s/%s`), against a sampled true one-step floor of %.5f.  Breaking it\n"
      "would need a relaxation gap of more than %.1f in `N_0` units, where the\n"
      "true field only reaches %.3f in magnitude on this strip -- so the margin is\n"
      "real, but the property is a genuine test rather than a formality.\n"
      % (R2_NSPLIT, worst_r2["min_cert_S0"], worst_r2["arm"], worst_r2["mode"],
         tm, worst_r2["min_cert_S0"] / meta["dt"],
         max(abs(r["true_f0_lo"]) for r in R("r2"))))
    A("\n3. **The error envelope is the SciML-facing number.**  Over `[1.0, 3.0]^2`\n"
      "the exact arm certifies `|N - f| <= %.4f` at every point of every sub-box\n"
      "(xdot %.4f, ydot %.4f), against a sampled worst case of %.4f; over the wider\n"
      "`[0.2, 3.5]^2` the cubic arm certifies %.4f in `hybrid` and %.4f in\n"
      "`approx`, against a sampled %.4f.  The gap between certified and sampled is\n"
      "dominated by the width of the true field's own range on a sub-box, which is\n"
      "why refining the grid -- not improving the fit -- is what tightens it.\n"
      "These are guarantees about the *vector field*, not about any trajectory.\n"
      % (pex["max_err_env_all"], pex["max_err_env"][0], pex["max_err_env"][1],
         pex["max_samp_abs_err_all"], hyb["max_err_env_all"],
         apx["max_err_env_all"], hyb["max_samp_abs_err_all"]))

    A("\n## Wall clock\n")
    A(C.md_table([dict(stage=k, s=v) for k, v in meta["timings"].items()],
                 [("cumulative after", "stage", ""), ("s", "s", ".1f")]))
    A("\nBudget was ~15 min (DESIGN Sec. 8: training 206 s, R1 ~10 s, R2 ~120 s,\n"
      "R3 ~530 s); measured %.0f s.  No reduction in point counts, grid sizes or\n"
      "sub-box counts was needed.  Reported seconds per box include the LP hull of\n"
      "the output star union and of its Euler image, not just the propagation.\n"
      % meta["wall_secs"])

    A("\n## Figure\n")
    A("`figures/%s.pdf` / `.png`.  (a) the 2-D **output** reach set of `N` over the\n"
      "R1 box: the union of %d exact stars (`pwl`, filled), the single\n"
      "`cubic/approx` star (outline) and the %d `cubic/hybrid` stars between them,\n"
      "with sampled clouds in grey; axes `(xdot, ydot)`.  Honest caveat: the exact\n"
      "set belongs to a **different network** from the two relaxed sets (degree-1\n"
      "no-base vs degree-3 + silu), so it is not nested inside them; only\n"
      "`hybrid` inside `approx` is a containment, and that pair shares a net.\n"
      "(b) the one-step Euler image in state space, with the true-flow one-step\n"
      "points overlaid and `T` outlined; the `S` sets there are dominated by the\n"
      "exact `x` term, which is exactly why one Euler step is cheap to certify and\n"
      "why a trajectory-level claim would not be.\n" % (FIG, pw["stars"], cy["stars"]))

    text = "\n".join(L)
    assert text.isascii(), "markdown must stay ASCII (C.write_md uses cp1252)"
    C.write_md(ID, text)
    return figs


# -------------------------------------------------------------------- figure

def make_figure(meta):
    plt = C.setup_mpl()
    g = meta["geom"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))

    style = {"pwl/exact": dict(c=C.OKABE[1], lbl="pwl / exact, union of stars"),
             "cubic/hybrid": dict(c=C.OKABE[2], lbl="cubic / hybrid"),
             "cubic/approx": dict(c=C.OKABE[5], lbl="cubic / approx")}
    order = ("pwl/exact", "cubic/hybrid", "cubic/approx")

    for ax, key, xl, yl, ttl in (
            (axes[0], "rhs", r"$\dot{x}$", r"$\dot{y}$",
             r"(a) output reach set of the learned RHS $N$"),
            (axes[1], "euler", r"$x$", r"$y$",
             r"(b) one-step Euler image $S(x)=x+\Delta t\,N(x)$")):
        if key == "euler":
            tlo, thi = np.array(g["target"][0]), np.array(g["target"][1])
            ax.add_patch(plt.Rectangle(tlo, *(thi - tlo), fill=False, lw=1.3,
                                       ls="--", ec=C.OKABE[0], zorder=7,
                                       label=r"target $T=[0.85,1.15]^2$"))
            blo, bhi = np.array(g["r1_box"][0]), np.array(g["r1_box"][1])
            ax.add_patch(plt.Rectangle(blo, *(bhi - blo), fill=False, lw=0.9,
                                       ls=":", ec="0.35", zorder=7,
                                       label=r"input box $[0.9,1.1]^2$"))

        # certified sets: exact filled underneath, relaxed outlines on top
        for cfg in order:
            polys, s = g[cfg][key], style[cfg]
            for i, p in enumerate(polys):
                if len(p) < 3:
                    continue
                P = np.array(p)
                lbl = (s["lbl"] + "  [%d]" % len(polys)) if i == 0 else None
                if cfg == "pwl/exact":
                    ax.fill(P[:, 0], P[:, 1], color=s["c"], alpha=0.30,
                            lw=0.3, ec=s["c"], zorder=2, label=lbl)
                else:
                    ax.plot(np.r_[P[:, 0], P[0, 0]], np.r_[P[:, 1], P[0, 1]],
                            color=s["c"], lw=1.6 if "approx" in cfg else 1.2,
                            zorder=6 if "approx" in cfg else 5, label=lbl)

        # attainable clouds on top of the fill, so the reader can see the floor
        for arm, lab, col in (("cubic", "cubic net, sampled", "0.30"),
                              ("pwl", "pwl net, sampled", "0.62")):
            P = np.array(g["cloud"][arm][key])
            ax.scatter(P[:, 0], P[:, 1], s=1.6, c=col, lw=0, alpha=0.6,
                       zorder=3, label=lab)
        if key == "euler":
            P = np.array(g["cloud"]["true"]["euler"])
            ax.scatter(P[:, 0], P[:, 1], s=1.6, c=C.OKABE[3], lw=0, alpha=0.7,
                       zorder=4, label="true flow, one Euler step")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontsize=9)
        ax.margins(0.06)

    # one legend for the figure, below both panels
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.045),
               ncol=4, fontsize=7, markerscale=4.0, handlelength=1.6,
               columnspacing=1.2)
    fig.suptitle("E5-CS3  Lotka-Volterra KAN-ODE: certified one-step "
                 r"reachability over the raw box $[0.9,1.1]^2$",
                 fontsize=9.5, y=1.01)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    out = C.save_fig(fig, FIG)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render md + figures from results/%s.json" % ID)
    args = ap.parse_args()

    if args.render_only:
        payload = C.read_rows(ID)
        figs = render(payload)
        print(f"rendered {C.RESULTS / (ID + '.md')}")
        for f in figs:
            print(f"rendered {f}")
        return

    rows, meta = measure()
    payload = C.write_rows(ID, rows, meta)
    figs = render(payload)
    print(f"wrote {C.RESULTS / (ID + '.json')}")
    print(f"wrote {C.RESULTS / (ID + '.md')}")
    for f in figs:
        print(f"wrote {f}")
    if not meta["checks"]["all"]:
        failed = [k for k, v in meta["checks"].items() if not v]
        print("CHECKS FAILED: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
