"""E12c -- tabular KANs from the literature, with exact certified radii.

`experiments/DESIGN3.md` sec.3 (binding).  Claims: theory sec.8.1 (exactness --
on the `pwl/exact` arm the certified radius *is* the true radius, up to one
ladder step), sec.8.4 (Theorem 4's cost law, driven by input width), sec.8.7
(literature KANs on real data).

`DESIGN.md` sec.10 had to say in print that "this environment has no offline
UCI/Iris loader and no network access, so the paper must **not** claim a real
tabular benchmark", and E5-CS5 used a four-feature Gaussian surrogate.  Network
access exists now.  E12c replaces the surrogate with three datasets from
**Poeta, Giobergia, Pastor, Cerquitelli & Baralis, *A Benchmarking Study of
Kolmogorov-Arnold Networks on Tabular Data*, arXiv:2406.14529** -- Gamma
Telescope, Dry Bean and Breast Cancer (WDBC) -- in that paper's
`[n_features, k, n_classes]` shape, and adds what a verification paper can do
that a benchmarking study cannot: a **certified robustness radius per test
point**, exact on the `pwl` arm, with a **confirmed adversarial witness**
immediately outside it.

The measurement this experiment exists for is the *bracket*
`[r_cert, r_break]`: a certificate on the left, a re-executed misclassified
point on the right.  On the exact arm that bracket must close at exactly one
ladder step (ratio sqrt(2)) -- which makes its measured distribution a direct
measurement of decision-completeness.  On the hybrid arm the excess above
sqrt(2) is the relaxation's cost, in the most interpretable unit there is:
how much of the true robustness radius the over-approximation gives away.

Nothing in `kanverify/` is modified; `common.py` and `experiments/mnist.py` are
imported read-only.  `sklearn` is **not installed** in this environment
(checked) and `DESIGN.md` sec.0 forbids adding dependencies, so WDBC is
downloaded from UCI like the other two and the PCA is a bare `np.linalg.svd`.

Usage
-----
    python experiments/e12c_tabular.py                # measure (<= 40 min)
    python experiments/e12c_tabular.py --render-only  # re-render from cache

`--render-only` measures nothing.
"""

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common, mnist

import numpy as np                                             # noqa: E402

import common as C                                             # noqa: E402
import mnist as M                                              # noqa: E402
from kanverify import KAN                                        # noqa: E402
from kanverify.verify import verify_robustness                   # noqa: E402

ID = "e12c_tabular"
BUDGET = 40 * 60
DATA = C.ROOT / "data" / "tabular"
NETS = DATA / "nets"

# ------------------------------------------------------------------ sec.3.4
LADDER = [0.0025 * 2 ** (j / 2) for j in range(9)]
R_MAX = {"magic": 0.04, "drybean": 0.02828, "wdbc": 0.02}
MAX_STARS = 4096
PROBE_CAP = 4.0            # sec.3.4's self-sizing threshold, seconds
PROBE_TRIES = 3

# ------------------------------------------------------------ sec.3.3/3.5
K_GRID = (2, 4, 6, 8, 10)
SEEDS = (0, 1, 2)
EPOCHS, LR, BATCH = 300, 0.05, 256
N_POINTS = 80
SPLIT_SEED = 1234          # sec.3.2
POINT_SEED = 2424          # sec.3.5
AUDIT_SEED = 3535          # sec.3.6
VERIFY_SEED = 0
AUDIT_N = {"pwl": 30, "cubic": 10}
SQRT2 = float(np.sqrt(2.0))

ARMS = {
    "pwl": dict(kw=dict(num_cells=8, degree=1, use_base=False,
                        grid_min=-3.0, grid_max=3.0), mode="exact"),
    "cubic": dict(kw=dict(num_cells=5, degree=3, use_base=True,
                          grid_min=-3.0, grid_max=3.0), mode="hybrid"),
}

# ------------------------------------------------------------------ sec.3.2
_WDBC_BASE = ["radius", "texture", "perimeter", "area", "smoothness",
              "compactness", "concavity", "concave_points", "symmetry",
              "fractal_dimension"]
WDBC_FEATURES = [f"{p}_{b}" for p in ("mean", "se", "worst") for b in _WDBC_BASE]
MAGIC_FEATURES = ["fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym",
                  "fM3Long", "fM3Trans", "fAlpha", "fDist"]

UCI = "https://archive.ics.uci.edu/"
SOURCES = {
    "wdbc": [dict(name="wdbc.data", member=None, bytes=124103,
                  sha16="d606af411f3e5be8",
                  url=UCI + "ml/machine-learning-databases/"
                            "breast-cancer-wisconsin/wdbc.data"),
             dict(name="breast+cancer+wisconsin+diagnostic.zip",
                  member="wdbc.data", bytes=51284, sha16=None,
                  url=UCI + "static/public/17/"
                            "breast+cancer+wisconsin+diagnostic.zip")],
    "magic": [dict(name="magic04.data", member=None, bytes=1477391,
                   sha16="e9314b7ebd4b4b59",
                   url=UCI + "ml/machine-learning-databases/magic/magic04.data"),
              dict(name="magic+gamma+telescope.zip", member="magic04.data",
                   bytes=646639, sha16=None,
                   url=UCI + "static/public/159/magic+gamma+telescope.zip")],
    "drybean": [dict(name="dry+bean+dataset.zip",
                     member="DryBeanDataset/Dry_Bean_Dataset.arff",
                     bytes=4738776, sha16="0a64eff5be87f48c",
                     url=UCI + "static/public/602/dry+bean+dataset.zip")],
}

SPLIT = {"wdbc": (455, 114), "magic": (4000, 1000), "drybean": (4000, 1000)}
# `DESIGN3.md` sec.3.1's measured reference point: k = 6, 300 epochs, seed 0,
# on the splits of sec.3.2.  Re-derived here as a reproduction check, not used
# to select anything.
REF_K6 = {"wdbc": dict(cubic=0.9912, pwl=0.9649),
          "magic": dict(cubic=0.8390, pwl=0.8070),
          "drybean": dict(cubic=0.9220, pwl=0.8960)}
EXPECT = {                       # sec.3.2's MUST-PASS shapes and histograms
    "wdbc": dict(n=569, n_cols=32, n_f=30, hist={"B": 357, "M": 212}),
    "magic": dict(n=19020, n_cols=11, n_f=10, hist={"g": 12332, "h": 6688}),
    "drybean": dict(n=13611, n_cols=17, n_f=16,
                    hist={"BARBUNYA": 1322, "BOMBAY": 522, "CALI": 1630,
                          "DERMASON": 3546, "HOROZ": 1928, "SEKER": 2027,
                          "SIRA": 2636}),
}
PRETTY = {
    "wdbc": {"B": "benign", "M": "malignant"},
    "magic": {"g": "gamma", "h": "hadron"},
}
TITLE = {"wdbc": "Breast Cancer (WDBC)", "magic": "Gamma Telescope",
         "drybean": "Dry Bean"}
ORDER = ["magic", "drybean", "wdbc"]          # by input width: 10 -> 16 -> 30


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


# C.write_md uses Path.write_text, i.e. the platform's locale encoding
# (cp1252 here), so the produced markdown must be pure ASCII.
_ASCII = str.maketrans({"§": "sec.", "×": "x", "→": "->",
                        "≤": "<=", "≥": ">=", "–": "--",
                        "—": "--", "‘": "'", "’": "'",
                        "“": '"', "”": '"', "…": "...",
                        "±": "+/-", "·": ".", "−": "-",
                        "ε": "eps", "∞": "inf", "≈": "~=",
                        "√": "sqrt", "²": "^2"})


def _ascii(txt):
    txt = txt.translate(_ASCII)
    if not txt.isascii():
        bad = sorted({c for c in txt if not c.isascii()})
        print(f"  WARNING: non-ASCII survived the fold: {bad}", flush=True)
        txt = txt.encode("ascii", "replace").decode("ascii")
    return txt


def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def _pct(v, q):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.percentile(v, q)) if v else None


def _mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def _fmt(x, n=4):
    """Format an optional float for prose: a missing measurement says so."""
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


# ----------------------------------------------------------------- download

def _fetch(name, log=print):
    """Mirror loop of `DESIGN3.md` sec.1.2, first success wins.

    Returns ``(payload_bytes, meta)``; ``payload_bytes`` is the delimited text
    (the ARFF member for Dry Bean).  ``meta['ok']`` is False if every mirror
    failed -- in which case that dataset is dropped, never substituted.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    errs = []
    for src in SOURCES[name]:
        dst = DATA / src["name"]
        blob, how = None, None
        if dst.exists():
            blob, how = dst.read_bytes(), "cache"
        else:
            try:
                t0 = time.perf_counter()
                req = urllib.request.Request(
                    src["url"], headers={"User-Agent": "kanverify-e12c/1.0"})
                with urllib.request.urlopen(req, timeout=90) as fh:
                    blob = fh.read()
                dst.write_bytes(blob)
                how = f"{src['url']} in {time.perf_counter() - t0:.1f} s"
            except Exception as exc:                          # noqa: BLE001
                errs.append(f"{src['url']}: {exc!r}")
                continue
        sha = hashlib.sha256(blob).hexdigest()
        if src["sha16"] is not None and sha[:16] != src["sha16"]:
            errs.append(f"{src['url']}: sha16 {sha[:16]} != {src['sha16']}")
            continue
        payload = blob
        if src["member"] is not None:
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                member = src["member"]
                if member not in z.namelist():
                    cand = [m for m in z.namelist()
                            if m.endswith(member.split("/")[-1])]
                    if not cand:
                        errs.append(f"{src['url']}: no member {member}")
                        continue
                    member = cand[0]
                payload = z.read(member)
        log(f"    {name}: {len(blob):,} B  sha {sha[:16]}  from {how}")
        return payload, dict(ok=True, file=src["name"], url=src["url"],
                             bytes=len(blob), bytes_expected=src["bytes"],
                             bytes_ok=bool(len(blob) == src["bytes"]),
                             sha256=sha, sha16_expected=src["sha16"],
                             sha16_ok=bool(src["sha16"] is None
                                           or sha[:16] == src["sha16"]),
                             member=src["member"], source=how, errors=errs)
    log(f"    {name}: ALL MIRRORS FAILED -- " + "; ".join(errs))
    return None, dict(ok=False, errors=errs)


def _parse(name, payload):
    """Raw features, string labels, feature names.  No standardisation yet."""
    if name == "drybean":
        txt = payload.decode("utf-8", "replace")
        lines = txt.splitlines()
        attrs = [ln.strip().split()[1] for ln in lines
                 if ln.strip().upper().startswith("@ATTRIBUTE")]
        i = next(j for j, ln in enumerate(lines)
                 if ln.strip().upper() == "@DATA")
        rows = [ln.split(",") for ln in lines[i + 1:] if ln.strip()]
        feats = attrs[:-1]
        X = np.array([[float(v) for v in r[:-1]] for r in rows])
        lab = [r[-1].strip() for r in rows]
        return X, lab, feats, len(rows[0])
    txt = payload.decode("ascii", "replace")
    rows = [ln.split(",") for ln in txt.strip().splitlines() if ln.strip()]
    if name == "wdbc":                       # col 0 id, col 1 label M/B
        X = np.array([[float(v) for v in r[2:32]] for r in rows])
        lab = [r[1].strip() for r in rows]
        return X, lab, list(WDBC_FEATURES), len(rows[0])
    X = np.array([[float(v) for v in r[:10]] for r in rows])   # magic
    lab = [r[10].strip() for r in rows]
    return X, lab, list(MAGIC_FEATURES), len(rows[0])


def load_tabular(name, log=print):
    """Download, parse, split (rng ``1234``) and standardise with **training**
    mean/std, which puts the radius in units of one training standard deviation
    and makes the physical conversion a single multiplication."""
    payload, dmeta = _fetch(name, log=log)
    if payload is None:
        return None, dmeta
    X, lab, feats, n_cols = _parse(name, payload)
    classes = sorted(set(lab))
    y = np.array([classes.index(v) for v in lab], dtype=int)
    n = len(y)
    hist = {c: int((y == i).sum()) for i, c in enumerate(classes)}
    n_tr, n_te = SPLIT[name]
    perm = np.random.default_rng(SPLIT_SEED).permutation(n)
    itr, ite = perm[:n_tr], perm[n_tr:n_tr + n_te]
    mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-12
    Xtr, Xte = (X[itr] - mu) / sd, (X[ite] - mu) / sd
    exp = EXPECT[name]
    dmeta.update(
        dataset=name, n_rows=n, n_cols=n_cols, n_features=X.shape[1],
        n_classes=len(classes), classes=classes, feature_names=feats,
        label_hist=hist, n_train=n_tr, n_test=n_te,
        rows_ok=bool(n == exp["n"]), cols_ok=bool(n_cols == exp["n_cols"]),
        feat_ok=bool(X.shape[1] == exp["n_f"]),
        hist_ok=bool(hist == exp["hist"]),
        split_ok=bool(n_tr + n_te <= n),
        std_mean_max=float(np.abs(Xtr.mean(0)).max()),
        std_std_dev_max=float(np.abs(Xtr.std(0) - 1.0).max()),
        # T-D1 asks for std 1 to 1e-9 while sec.3.2 prescribes dividing by
        # `sd + 1e-12`.  Those two clauses fight each other on any feature with
        # sd < 1e-3: the epsilon alone forces |std - 1| = 1e-12 / sd.  Record
        # the arithmetic so a failure is diagnosed rather than merely reported.
        sd_min=float(sd.min()), sd_min_feature=feats[int(np.argmin(sd))],
        std_dev_forced_by_eps=float(1e-12 / sd.min()),
        outside3_test=float((np.abs(Xte) > 3.0).mean()),
        outside3_train=float((np.abs(Xtr) > 3.0).mean()))
    data = dict(Xtr=Xtr, ytr=y[itr], Xte=Xte, yte=y[ite], mu=mu, sd=sd,
                classes=classes, feature_names=feats, idx_test=ite)
    log(f"    {name}: {n:,}x{X.shape[1]} {len(classes)} classes, "
        f"split {n_tr}/{n_te}, {100 * dmeta['outside3_test']:.2f} % of "
        f"standardised test features outside [-3,3]")
    return data, dmeta


# ----------------------------------------------------------------- training

def _make(name, arm, k, data, seed):
    return KAN([data["Xtr"].shape[1], k, len(data["classes"])],
               seed=seed, **ARMS[arm]["kw"])


def _train(name, arm, k, data, seed, cache=True, log=print):
    """Train (or load) one net.  Cache round trip checked bit-for-bit."""
    NETS.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{arm}_k{k}_s{seed}"
    npz = NETS / f"{tag}.npz"
    if cache and npz.exists():
        net = KAN.load(npz)
        sha = M.weights_sha256(net)
        meta = json.loads((NETS / f"{tag}.json").read_text())
        meta.update(from_cache=True,
                    cache_roundtrip_ok=bool(sha == meta["weights_sha256"]))
        return net, meta
    net = _make(name, arm, k, data, seed)
    t0 = time.perf_counter()
    net.fit(data["Xtr"], data["ytr"], epochs=EPOCHS, lr=LR, batch=BATCH,
            seed=seed)
    secs = time.perf_counter() - t0
    tr = float((net.predict(data["Xtr"]) == data["ytr"]).mean())
    te = float((net.predict(data["Xte"]) == data["yte"]).mean())
    net.save(npz)
    sha = M.weights_sha256(net)
    meta = dict(tag=tag, dataset=name, arm=arm, k=k, seed=seed,
                widths=[int(w) for w in net.widths], n_params=C.n_params(net),
                train_acc=tr, test_acc=te, secs=float(secs),
                weights_sha256=sha, from_cache=False,
                cache_roundtrip_ok=bool(M.weights_sha256(KAN.load(npz)) == sha))
    (NETS / f"{tag}.json").write_text(json.dumps(meta, indent=1))
    log(f"    {tag}: train {tr:.4f} test {te:.4f} ({secs:.1f} s) "
        f"sha {sha[:12]}")
    return net, meta


# ------------------------------------------------------------------ attacks

def _pgd_margin(net, x0, eps, label, restarts=4, steps=25, seed=0,
                n_uniform=256, n_sign=512):
    """Signed-gradient PGD on the true margin -- the attainable ceiling.

    `C.attack_margin`'s coordinate climb enumerates ``2**d`` corners and is only
    available for ``d <= 12``; `mnist.attack_margin_hd` clips to ``[0,1]``,
    which is the image domain and **wrong** for standardised features.  So this
    is the in-script replacement `DESIGN3.md` sec.3.5 asks for: the same
    signed-gradient descent through kanverify's own ``backward``, box
    ``[x0-eps, x0+eps]`` and no other clipping, plus random *sign corners*
    (the L-inf optimum of a locally affine margin sits at a corner).

    Returns ``(best_margin, best_x)``; a strictly negative margin is a genuine
    counterexample.
    """
    x0 = np.asarray(x0, float).reshape(-1)
    d = x0.shape[0]
    lo, hi = x0 - eps, x0 + eps
    rng = np.random.default_rng(seed)
    z0 = net.forward(x0[None, :])[0]
    order = [int(j) for j in np.argsort(-z0) if int(j) != int(label)]
    js = order[:3]
    best, best_x = np.inf, x0.copy()

    def _upd(X, Z):
        nonlocal best, best_x
        m = Z[:, label].copy()
        Z = Z.copy()
        Z[:, label] = -np.inf
        m = m - Z.max(axis=1)
        i = int(np.argmin(m))
        if float(m[i]) < best:
            best, best_x = float(m[i]), X[i].copy()

    U = np.vstack([x0[None, :], lo[None, :], hi[None, :],
                   x0 + eps * rng.choice([-1.0, 1.0], size=(n_sign, d)),
                   lo + (hi - lo) * rng.uniform(size=(n_uniform, d))])
    _upd(U, net.forward(U))
    step = eps / 4.0
    for j in js:
        X = np.vstack([x0[None, :],
                       lo + (hi - lo) * rng.uniform(size=(restarts - 1, d))])
        for _ in range(steps):
            Z = net.forward(X, cache=True)
            _upd(X, Z)
            dZ = np.zeros_like(Z)
            dZ[:, label] = 1.0
            dZ[:, j] = -1.0
            for ly in reversed(net.layers):
                dZ, _, _ = ly.backward(dZ)
            X = np.clip(X - step * np.sign(dZ), lo, hi)
        _upd(X, net.forward(X))
    return best, best_x


def _screen(net, x0, eps, label, seed):
    """sec.3.5 step 1.  `C.attack_margin` unchanged when ``d <= 12`` (it
    enumerates all box corners and is the strongest floor available)."""
    if np.asarray(x0).size <= 12:
        return C.attack_margin(net, x0, eps, label, seed=seed)
    return _pgd_margin(net, x0, eps, label, seed=seed)


def _confirmed(net, x0, w, eps, label):
    """A witness is only a witness if it is in the box and re-executes to a
    different class.  This is T-S2, applied at the moment of recording."""
    if w is None:
        return False
    w = np.asarray(w, float).reshape(-1)
    return bool(np.max(np.abs(w - x0)) <= eps + 1e-9
                and int(net.predict(w[None, :])[0]) != int(label))


# ---------------------------------------------------------------- verifying

def _verify(net, x0, eps, label, mode):
    """Delta D: an exact-mode cap is a ``RuntimeError`` and means *undecided*."""
    t0 = time.perf_counter()
    try:
        r = verify_robustness(net, x0, eps, label=label, mode=mode,
                              max_stars=MAX_STARS, seed=VERIFY_SEED)
        return r, False, None, time.perf_counter() - t0
    except RuntimeError as exc:                               # noqa: BLE001
        return None, True, str(exc)[:200], time.perf_counter() - t0


def _rungs(name, trimmed=0):
    """sec.3.4's per-dataset truncation.

    `R_MAX` is written in the design as a **rounded print** of a ladder rung
    (`drybean` 0.02828 against the rung 0.028284271...), so the truncation point
    is the rung *nearest* `R_MAX` rather than the last rung below it: an
    absolute tolerance would silently drop drybean's intended top rung.
    """
    top = int(np.argmin([abs(e - R_MAX[name]) for e in LADDER]))
    assert abs(LADDER[top] - R_MAX[name]) <= 1e-3 * R_MAX[name], (
        f"R_MAX[{name}]={R_MAX[name]} is not a ladder rung")
    return LADDER[:max(1, top + 1 - trimmed)]


def certify_point(net, x0, label, rungs, mode, seed):
    """Delta C's ladder search: the attack falsifies, the verifier certifies.

    Sound in both directions -- a rung is called robust only when the verifier
    proves it, and non-robust only when a re-executed misclassification exists.
    The attack only buys skipping verifier calls on already-refuted rungs.
    """
    top = len(rungs) - 1
    screen, witness = {}, {}
    t_screen = t_ver = 0.0
    first_broken = top + 1
    for j, eps in enumerate(rungs):                      # 1. screen upward
        t0 = time.perf_counter()
        m, xa = _screen(net, x0, eps, label, seed=seed + 1000 * j)
        t_screen += time.perf_counter() - t0
        screen[j] = (float(m), xa)
        if m < 0 and _confirmed(net, x0, xa, eps, label):
            witness[j] = xa
            first_broken = j
            break

    k = first_broken - 1                                 # 2. verify, walk down
    verdicts, capped, n_calls, kstar, res = {}, [], 0, -1, None
    while k >= 0:
        r, cap, why, secs = _verify(net, x0, rungs[k], label, mode)
        n_calls += 1
        t_ver += secs
        if cap:
            capped.append(int(k))
            verdicts[k] = "CAPPED"
            k -= 1
            continue
        verdicts[k] = r.status
        if r.status == "ROBUST":
            kstar, res = k, r
            break
        if (r.status == "FALSIFIED" and r.counterexample is not None
                and _confirmed(net, x0, r.counterexample, rungs[k], label)):
            witness[k] = np.asarray(r.counterexample, float)
        k -= 1

    # 3. the bracket.  r_break is the first rung above the certified one that
    #    carries a *confirmed* witness; if none does, ask the verifier once.
    above = sorted(j for j in witness if j > kstar)
    if not above and kstar < top and (kstar + 1) not in verdicts:
        r, cap, why, secs = _verify(net, x0, rungs[kstar + 1], label, mode)
        n_calls += 1
        t_ver += secs
        if cap:
            capped.append(int(kstar + 1))
            verdicts[kstar + 1] = "CAPPED"
        else:
            verdicts[kstar + 1] = r.status
            if (r.counterexample is not None
                    and _confirmed(net, x0, r.counterexample,
                                   rungs[kstar + 1], label)):
                witness[kstar + 1] = np.asarray(r.counterexample, float)
        above = sorted(j for j in witness if j > kstar)

    jb = above[0] if above else None
    return dict(kstar=int(kstar), jb=(None if jb is None else int(jb)),
                r_cert_pred=(0.0 if kstar < 0 else float(rungs[kstar])),
                r_break=(None if jb is None else float(rungs[jb])),
                censored=bool(jb is None), at_top=bool(kstar == top),
                capped_rungs=sorted(set(capped)), verdicts=verdicts,
                n_verify_calls=int(n_calls), screen=screen, witness=witness,
                result=res, secs_screen=float(t_screen),
                secs_verify=float(t_ver))


def full_ladder(net, x0, label, rungs, mode):
    """T-LADDER: a verifier call at **every** rung, no screen.  The certified
    rung index is the highest ``ROBUST`` rung."""
    status, kstar, capped, secs = {}, -1, [], 0.0
    for j, eps in enumerate(rungs):
        r, cap, why, s = _verify(net, x0, eps, label, mode)
        secs += s
        if cap:
            status[j] = "CAPPED"
            capped.append(int(j))
            continue
        status[j] = r.status
        if r.status == "ROBUST":
            kstar = j
    mono = all(status.get(i) == "ROBUST" for i in range(kstar)) if kstar > 0 \
        else True
    return dict(kstar=int(kstar), status={int(k): v for k, v in status.items()},
                capped=capped, monotone=bool(mono), secs=float(secs))


# ================================================================= measure

def measure(limit_points=N_POINTS, only=None, log=print):
    t_start = time.perf_counter()

    def elapsed():
        return time.perf_counter() - t_start

    def stage(msg):
        log(f"[{elapsed() / 60:5.1f} min] {msg}", flush=True)

    names = [n for n in ORDER if only is None or n in only]
    rows, checks, stages, vectors = [], [], [], {}

    # ---------------------------------------------- stage 1: download + parse
    stage("stage 1: download + parse")
    data, dmeta = {}, {}
    for name in names:
        d, m = load_tabular(name, log=log)
        dmeta[name] = m
        rows.append(_j(dict(kind="data", **m)))
        if d is not None:
            data[name] = d
    names = [n for n in names if n in data]
    ok = [dmeta[n] for n in dmeta if dmeta[n].get("ok")]
    checks.append(dict(
        name="T-D1 downloads verified (bytes + SHA-256), parsed shapes and "
             "label histograms match sec.3.2",
        passed=bool(len(data) == len(dmeta) and all(
            m["bytes_ok"] and m["sha16_ok"] and m["rows_ok"] and m["cols_ok"]
            and m["feat_ok"] and m["hist_ok"] and m["split_ok"]
            and m["std_mean_max"] < 1e-9 and m["std_std_dev_max"] < 1e-9
            for m in ok)),
        detail="; ".join(
            f"{m['dataset']} {m['n_rows']}x{m['n_cols']} sha {m['sha256'][:16]} "
            f"hist_ok={m['hist_ok']} max abs train mean "
            f"{m['std_mean_max']:.1e}, max abs train sd-1 "
            f"{m['std_std_dev_max']:.1e} (vs 1e-9; the sec.3.2 epsilon "
            f"1e-12/sd alone forces {m['std_dev_forced_by_eps']:.1e} on "
            f"{m['sd_min_feature']}, sd={m['sd_min']:.3g}), off-grid test "
            f"{100 * m['outside3_test']:.2f}%" for m in ok)
        or "no dataset available"))
    stages.append(dict(stage="download+parse", secs=elapsed(),
                       datasets=list(data)))
    if not data:
        payload = C.write_rows(ID, rows, meta=dict(
            id=ID, data_available=False, checks=checks, stages=stages,
            budget_secs=BUDGET, wall_secs=elapsed()))
        return payload

    # ------------------------------------------------------ stage 2: k* sweep
    stage("stage 2: k* sweep on the cubic arm")
    kstar_of = {}
    for name in names:
        sweep = []
        for k in K_GRID:
            _, m = _train(name, "cubic", k, data[name], 0, log=log)
            sweep.append(m)
            rows.append(_j(dict(kind="ksweep", **m)))
        best = max(sweep, key=lambda m: (m["test_acc"], -m["k"]))
        kstar_of[name] = int(best["k"])
        log(f"    {name}: k* = {best['k']} (test {best['test_acc']:.4f}); "
            f"sweep " + ", ".join(f"k{m['k']}={m['test_acc']:.4f}"
                                  for m in sweep))
    stages.append(dict(stage="ksweep", secs=elapsed(), kstar=dict(kstar_of)))

    # ----------------------------------------------- stage 3: final training
    stage("stage 3: final training, both arms, seeds (0,1,2)")
    nets, tmeta = {}, {}
    for name in names:
        for arm in ("pwl", "cubic"):
            cand = []
            for s in SEEDS:
                net, m = _train(name, arm, kstar_of[name], data[name], s,
                                log=log)
                cand.append((m["test_acc"], -s, net, m))
            best = max(cand, key=lambda t: (t[0], t[1]))
            nets[(name, arm)] = best[2]
            m = dict(best[3], mode=ARMS[arm]["mode"],
                     all_test=[c[3]["test_acc"] for c in cand],
                     all_train=[c[3]["train_acc"] for c in cand],
                     all_secs=[c[3]["secs"] for c in cand],
                     seed_spread=float(max(c[0] for c in cand)
                                       - min(c[0] for c in cand)))
            tmeta[(name, arm)] = m
            rows.append(_j(dict(kind="train", **m)))
            log(f"    {name}/{arm}: k*={kstar_of[name]} best seed {m['seed']} "
                f"test {m['test_acc']:.4f} spread {m['seed_spread']:.4f} "
                f"params {m['n_params']:,}")
    checks.append(dict(
        name="T-D2 both arms train without raising; k* is the argmax of the "
             "recorded sweep; parameter counts and per-seed scores recorded",
        passed=bool(len(nets) == 2 * len(names) and all(
            m["cache_roundtrip_ok"] for m in tmeta.values())),
        detail="; ".join(
            f"{n}/{a} k*={kstar_of[n]} params={tmeta[(n, a)]['n_params']} "
            f"test={tmeta[(n, a)]['test_acc']:.4f} "
            f"seeds={[round(x, 4) for x in tmeta[(n, a)]['all_test']]}"
            for n in names for a in ("pwl", "cubic"))))
    stages.append(dict(stage="training", secs=elapsed()))

    # ------------------------------------------------- stage 4: cost probes
    stage("stage 4: self-sizing cost probes at R_MAX")
    rung_of = {}
    for name in names:
        for arm in ("pwl", "cubic"):
            net = nets[(name, arm)]
            pred = net.predict(data[name]["Xte"])
            ok_i = int(np.where(pred == data[name]["yte"])[0][0])
            x0 = data[name]["Xte"][ok_i]
            lab = int(pred[ok_i])
            trims, probes = 0, []
            while True:
                rg = _rungs(name, trims)
                _, cap, why, secs = _verify(net, x0, rg[-1], lab,
                                            ARMS[arm]["mode"])
                probes.append(dict(rung=float(rg[-1]), secs=float(secs),
                                   capped=bool(cap)))
                log(f"    probe {name}/{arm} eps={rg[-1]:.5f}: {secs:.2f} s"
                    + (" CAPPED" if cap else ""))
                if (secs <= PROBE_CAP and not cap) or trims >= PROBE_TRIES \
                        or len(rg) <= 1:
                    break
                trims += 1
            rung_of[(name, arm)] = _rungs(name, trims)
            rows.append(_j(dict(kind="probe", dataset=name, arm=arm,
                                mode=ARMS[arm]["mode"], test_idx=ok_i,
                                ladder_trimmed=bool(trims > 0), n_trim=trims,
                                rungs=list(rung_of[(name, arm)]),
                                probes=probes)))
    stages.append(dict(stage="probes", secs=elapsed()))

    # ------------------------------------- stages 5/6: certified radii
    sel = {}
    for name in names:
        n_te = len(data[name]["yte"])
        sel[name] = np.random.default_rng(POINT_SEED).permutation(
            n_te)[:min(limit_points, n_te)]
    skipped, reductions = [], []
    prows = {}
    for arm in ("pwl", "cubic"):
        stage(f"stage {'5' if arm == 'pwl' else '6'}: {arm}/"
              f"{ARMS[arm]['mode']} certified radii")
        todo = list(names)
        if arm == "cubic":
            remaining = BUDGET - elapsed()
            if remaining < 12 * 60 and "drybean" in todo:
                todo = [n for n in todo if n != "drybean"]
                skipped.append(dict(stage="cubic/hybrid radii",
                                    dropped="drybean",
                                    remaining_secs=float(remaining),
                                    reason="sec.3.10 gate: remaining < 12 min"))
                log(f"    GATE: remaining {remaining / 60:.1f} min < 12 -- "
                    f"dropping drybean from the hybrid arm")
        for name in todo:
            net, d = nets[(name, arm)], data[name]
            rg = rung_of[(name, arm)]
            mode = ARMS[arm]["mode"]
            out, t0 = [], time.perf_counter()
            for pos, idx in enumerate(sel[name]):
                idx = int(idx)
                x0 = d["Xte"][idx]
                lab = int(net.predict(x0[None, :])[0])
                truth = int(d["yte"][idx])
                r = certify_point(net, x0, lab, rg, mode,
                                  seed=POINT_SEED + 7 * idx)
                # ---- record, with the two soundness audits done here
                s1 = None
                if r["kstar"] >= 0:
                    am = r["screen"][r["kstar"]][0]
                    mg = float(r["result"].margin)
                    s1 = bool(mg > 0 and mg <= am + 1e-6)
                s2 = None
                w = None
                if r["jb"] is not None:
                    w = np.asarray(r["witness"][r["jb"]], float)
                    s2 = _confirmed(net, x0, w, rg[r["jb"]], lab)
                delta = np.zeros_like(x0) if w is None else (w - x0)
                a = np.abs(delta)
                t5 = np.argsort(-a)[:5]
                correct = bool(lab == truth)
                rec = dict(
                    kind="point", dataset=name, arm=arm, mode=mode,
                    idx=idx, pos=int(pos), label=truth, pred=lab,
                    correct=correct,
                    r_cert_pred=r["r_cert_pred"],
                    r_cert=(r["r_cert_pred"] if correct else 0.0),
                    r_break=r["r_break"], censored=r["censored"],
                    at_top=r["at_top"], kstar=r["kstar"], jb=r["jb"],
                    capped_rungs=r["capped_rungs"],
                    n_capped=len(r["capped_rungs"]),
                    n_verify_calls=r["n_verify_calls"],
                    verdicts={str(k): v for k, v in r["verdicts"].items()},
                    margin_at_cert=(None if r["result"] is None
                                    else float(r["result"].margin)),
                    attack_margin_at_cert=(None if r["kstar"] < 0 else
                                           float(r["screen"][r["kstar"]][0])),
                    stars_at_cert=(None if r["result"] is None
                                   else int(r["result"].stats.stars_out)),
                    split_truncated=(None if r["result"] is None else
                                     bool(r["result"].stats.split_truncated)),
                    secs_screen=r["secs_screen"], secs_verify=r["secs_verify"],
                    witness_linf=(None if w is None else float(a.max())),
                    witness_pred=(None if w is None else
                                  int(net.predict(w[None, :])[0])),
                    witness_n_features_moved=(None if w is None else
                                              int((a > 1e-12).sum())),
                    witness_top5_feature_idx=[int(i) for i in t5],
                    witness_top5_delta_std=[float(delta[i]) for i in t5],
                    witness_top5_delta_phys=[float(delta[i] * d["sd"][i])
                                             for i in t5],
                    s1_ok=s1, s2_ok=s2,
                    sound=bool((s1 is not False) and (s2 is not False)))
                rec["bracket_ratio"] = (
                    None if rec["r_break"] is None else
                    float(rec["r_break"] / max(rec["r_cert_pred"], LADDER[0])))
                out.append(rec)
                rows.append(_j(rec))
                vectors.setdefault((name, arm), []).append(
                    (x0.copy(), delta.copy()))
            prows[(name, arm)] = out
            log(f"    {name}/{arm}: {len(out)} points in "
                f"{time.perf_counter() - t0:.0f} s, "
                f"{_mean([o['n_verify_calls'] for o in out]):.2f} verifier "
                f"calls/point, median r_cert "
                f"{_med([o['r_cert'] for o in out])}")
        stages.append(dict(stage=f"radii-{arm}", secs=elapsed(),
                           datasets=list(todo)))

    # ------------------------------------------------ stage 7: T-LADDER audit
    stage("stage 7: T-LADDER audit (verifier at every rung)")
    audit_names = list(names)
    remaining = BUDGET - elapsed()
    if remaining < 6 * 60:
        audit_names = [n for n in names if n == "magic"] or names[:1]
        reductions.append(dict(stage="X-LADDER", kept=audit_names,
                               remaining_secs=float(remaining),
                               reason="sec.3.10 gate: remaining < 6 min"))
        log(f"    GATE: remaining {remaining / 60:.1f} min < 6 -- auditing "
            f"{audit_names} only")
    audit_deadline = elapsed() + max(60.0, min(9 * 60.0,
                                               BUDGET - elapsed() - 180.0))
    for name in audit_names:
        for arm in ("pwl", "cubic"):
            if (name, arm) not in prows:
                continue
            out = prows[(name, arm)]
            want = min(AUDIT_N[arm], len(out))
            pick = np.random.default_rng(AUDIT_SEED).permutation(len(out))[:want]
            net, d, rg = nets[(name, arm)], data[name], rung_of[(name, arm)]
            n_chk = n_dis = n_mono = 0
            t0 = time.perf_counter()
            details = []
            for q, p in enumerate(pick):
                if n_chk >= 10 and elapsed() > audit_deadline:
                    reductions.append(dict(
                        stage="X-LADDER", dataset=name, arm=arm,
                        n_planned=int(want), n_done=int(n_chk),
                        reason="audit time box reached; floor of 10 kept"))
                    break
                rec = out[int(p)]
                x0 = d["Xte"][rec["idx"]]
                fl = full_ladder(net, x0, rec["pred"], rg, ARMS[arm]["mode"])
                n_chk += 1
                n_dis += int(fl["kstar"] != rec["kstar"])
                n_mono += int(not fl["monotone"])
                details.append(dict(idx=rec["idx"], fast=rec["kstar"],
                                    full=fl["kstar"], capped=fl["capped"],
                                    monotone=fl["monotone"],
                                    status=fl["status"], secs=fl["secs"]))
            rows.append(_j(dict(kind="audit", dataset=name, arm=arm,
                                mode=ARMS[arm]["mode"], n_checked=n_chk,
                                n_planned=want, n_disagree=n_dis,
                                n_nonmonotone=n_mono,
                                extra_secs=float(time.perf_counter() - t0),
                                points=details)))
            log(f"    audit {name}/{arm}: {n_chk} points, "
                f"{n_dis} disagreements, {n_mono} non-monotone, "
                f"{time.perf_counter() - t0:.0f} s")
    stages.append(dict(stage="audit", secs=elapsed()))

    # ------------------------------- stage 8: PCA, curves, witnesses, sidecar
    stage("stage 8: PCA, curves, witnesses, sidecar")
    npz = {}
    for name in names:
        d = data[name]
        Xc = d["Xte"] - d["Xte"].mean(0)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        evr = (S[:2] ** 2 / (S ** 2).sum()).tolist()
        scores_all = U * S
        npz[f"{name}_mu"] = d["mu"]
        npz[f"{name}_sd"] = d["sd"]
        npz[f"{name}_pca_components"] = Vt[:2]
        npz[f"{name}_feature_names"] = np.array(d["feature_names"])
        npz[f"{name}_classes"] = np.array(d["classes"])
        rows.append(_j(dict(kind="pca", dataset=name, evr=evr,
                            n_test=int(len(d["yte"])))))
        for arm in ("pwl", "cubic"):
            if (name, arm) not in prows:
                continue
            out = prows[(name, arm)]
            X0 = np.array([v[0] for v in vectors[(name, arm)]])
            DL = np.array([v[1] for v in vectors[(name, arm)]])
            npz[f"{name}_{arm}_x0"] = X0
            npz[f"{name}_{arm}_delta"] = DL
            npz[f"{name}_{arm}_r_cert"] = np.array([o["r_cert"] for o in out])
            npz[f"{name}_{arm}_label"] = np.array([o["label"] for o in out])
            npz[f"{name}_{arm}_pred"] = np.array([o["pred"] for o in out])
            npz[f"{name}_{arm}_idx"] = np.array([o["idx"] for o in out])
            npz[f"{name}_{arm}_witness_pred"] = np.array(
                [-1 if o["witness_pred"] is None else o["witness_pred"]
                 for o in out])
            npz[f"{name}_{arm}_pca_scores"] = scores_all[
                [o["idx"] for o in out]][:, :2]

    C.RESULTS.mkdir(exist_ok=True)
    vpath = C.RESULTS / f"{ID}_vectors.npz"
    np.savez_compressed(vpath, **npz)
    vsha = hashlib.sha256(vpath.read_bytes()).hexdigest()
    log(f"    sidecar {vpath.name}: {vpath.stat().st_size:,} B "
        f"sha {vsha[:16]}")

    # ------------------------------------------------- curves and aggregates
    for name in names:
        for arm in ("pwl", "cubic"):
            if (name, arm) not in prows:
                continue
            out = prows[(name, arm)]
            N = len(out)
            rg = rung_of[(name, arm)]
            clean = sum(1 for o in out if o["correct"])
            cur = [dict(eps=0.0, k=clean, n=N, cert=clean / N,
                        lo=M.wilson(clean, N)[0], hi=M.wilson(clean, N)[1],
                        emp=clean / N, emp_lo=M.wilson(clean, N)[0],
                        emp_hi=M.wilson(clean, N)[1])]
            for e in rg:
                kc = sum(1 for o in out
                         if o["correct"] and o["r_cert"] >= e - 1e-12)
                ke = sum(1 for o in out if o["correct"]
                         and (o["r_break"] is None or o["r_break"] > e + 1e-12))
                lo, hi = M.wilson(kc, N)
                elo, ehi = M.wilson(ke, N)
                cur.append(dict(eps=float(e), k=kc, n=N, cert=kc / N,
                                lo=lo, hi=hi, emp=ke / N, emp_lo=elo,
                                emp_hi=ehi))
            rows.append(_j(dict(kind="curve", dataset=name, arm=arm,
                                mode=ARMS[arm]["mode"], N=N,
                                clean_acc_points=clean / N,
                                clean_acc_full=tmeta[(name, arm)]["test_acc"],
                                points=cur)))
            # bracket distribution
            br = [o["bracket_ratio"] for o in out
                  if o["bracket_ratio"] is not None]
            unc = [o["bracket_ratio"] for o in out
                   if o["bracket_ratio"] is not None and o["n_capped"] == 0]
            rows.append(_j(dict(
                kind="bracket", dataset=name, arm=arm, mode=ARMS[arm]["mode"],
                n_points=N, n=len(br), median=_med(br), p90=_pct(br, 90),
                max=(max(br) if br else None),
                n_above_sqrt2=sum(1 for x in br if x > SQRT2 + 1e-9),
                n_uncapped=len(unc), median_uncapped=_med(unc),
                n_uncapped_above_sqrt2=sum(1 for x in unc if x > SQRT2 + 1e-9),
                n_censored=sum(1 for o in out if o["censored"]),
                n_capped_points=sum(1 for o in out if o["n_capped"] > 0),
                n_split_truncated=sum(1 for o in out
                                      if o.get("split_truncated")),
                mean_verify_calls=_mean([o["n_verify_calls"] for o in out]),
                mean_secs_verify=_mean([o["secs_verify"] for o in out]),
                mean_secs_screen=_mean([o["secs_screen"] for o in out]))))
            # per-class table
            d = data[name]
            for ci, cn in enumerate(d["classes"]):
                sub = [o for o in out if o["label"] == ci]
                if not sub:
                    continue
                rc = [o["r_cert"] for o in sub]
                # The class's most-perturbed feature.  An L-inf witness is a
                # box corner, so |delta| in *sd* units is the same for every
                # feature and ranking by it is a pure tie.  Rank by the move in
                # the feature's own units instead (|delta_j| * sd_j), which is
                # what makes the physical column readable -- and use only the
                # points that actually have a witness, so a fully censored
                # class reports no feature rather than column 0 of a zero
                # matrix (that was a real defect in the first draft).
                W = np.array([np.abs(vectors[(name, arm)][o["pos"]][1])
                              * d["sd"] for o in sub
                              if o["r_break"] is not None])
                fi = int(np.argmax(np.median(W, axis=0))) if len(W) else None
                rows.append(_j(dict(
                    kind="class", dataset=name, arm=arm, cls=int(ci),
                    cls_name=cn, n=len(sub), median_r_cert=_med(rc),
                    q25=_pct(rc, 25), q75=_pct(rc, 75),
                    iqr=(None if not rc else _pct(rc, 75) - _pct(rc, 25)),
                    n_censored=sum(1 for o in sub if o["censored"]),
                    n_correct=sum(1 for o in sub if o["correct"]),
                    n_witnessed=int(len(W)),
                    top_feature=(None if fi is None
                                 else d["feature_names"][fi]),
                    top_feature_idx=fi,
                    median_r_cert_phys=(None if (fi is None
                                                 or _med(rc) is None)
                                        else _med(rc) * float(d["sd"][fi])),
                    feature_sd=(None if fi is None else float(d["sd"][fi])),
                    feature_mu=(None if fi is None else float(d["mu"][fi])))))

    # ------------------------------------------------ witnesses (sec.3.7c)
    for name in names:
        if (name, "pwl") not in prows:
            continue
        d = data[name]
        cand = [o for o in prows[(name, "pwl")]
                if o["correct"] and o["r_break"] is not None]
        if not cand:
            continue
        w = min(cand, key=lambda o: (o["r_break"], o["idx"]))
        dl = vectors[(name, "pwl")][w["pos"]][1]
        a = np.abs(dl)
        order = np.argsort(-a)[:5]
        rows.append(_j(dict(
            kind="witness", dataset=name, arm="pwl", mode="exact",
            idx=w["idx"], pos=w["pos"], label=w["label"], pred=w["pred"],
            witness_pred=w["witness_pred"], r_cert=w["r_cert"],
            r_break=w["r_break"], linf=w["witness_linf"],
            n_moved=w["witness_n_features_moved"],
            pred_name=d["classes"][w["pred"]],
            witness_pred_name=d["classes"][w["witness_pred"]],
            top=[dict(feature=d["feature_names"][int(i)],
                      idx=int(i), delta_std=float(dl[i]),
                      delta_phys=float(dl[i] * d["sd"][i]),
                      mu=float(d["mu"][i]), sd=float(d["sd"][i]))
                 for i in order])))

    # ------------------------------------------------------------- checks
    pts = [r for r in rows if r["kind"] == "point"]
    s1 = [p for p in pts if p["s1_ok"] is not None]
    checks.append(dict(
        name="T-S1 every certified rung: margin > 0 and "
             "margin <= attack_margin + 1e-6",
        passed=bool(all(p["s1_ok"] for p in s1)),
        detail=f"{sum(1 for p in s1 if p['s1_ok'])}/{len(s1)} certified rungs "
               f"clear the attainable floor"))
    s2 = [p for p in pts if p["s2_ok"] is not None]
    checks.append(dict(
        name="T-S2 every r_break carries a witness re-executed through the "
             "network, inside the box, and misclassified",
        passed=bool(all(p["s2_ok"] for p in s2)
                    and len(s2) == sum(1 for p in pts
                                       if p["r_break"] is not None)),
        detail=f"{sum(1 for p in s2 if p['s2_ok'])}/{len(s2)} witnesses "
               f"confirmed; {sum(1 for p in pts if p['censored'])} points "
               f"censored (no break found up to the top rung)"))
    unk = [(p["dataset"], p["idx"], k, v)
           for p in pts if p["mode"] == "exact"
           for k, v in p["verdicts"].items()
           if v == "UNKNOWN"]
    checks.append(dict(
        name="T-S3 the pwl/exact arm returns no UNKNOWN on any uncapped rung "
             "(decision-completeness, Theorem 1)",
        passed=bool(not unk),
        detail=(f"0 UNKNOWN across "
                f"{sum(len(p['verdicts']) for p in pts if p['mode'] == 'exact')}"
                f" exact-mode verdicts; "
                f"{sum(p['n_capped'] for p in pts if p['mode'] == 'exact')} "
                f"capped rungs counted separately")
        if not unk else f"UNKNOWN on uncapped exact rungs: {unk[:8]}"))
    aud = [r for r in rows if r["kind"] == "audit"]
    checks.append(dict(
        name="T-S4 monotonicity on the audited subset: ROBUST at rung k "
             "implies ROBUST at every rung < k",
        passed=bool(aud and sum(a["n_nonmonotone"] for a in aud) == 0),
        detail=f"{sum(a['n_nonmonotone'] for a in aud)} non-monotone ladders "
               f"in {sum(a['n_checked'] for a in aud)} audited points"))
    bad5 = []
    for r in rows:
        if r["kind"] != "curve":
            continue
        for p in r["points"]:
            if p["cert"] > p["emp"] + 1e-12:
                bad5.append((r["dataset"], r["arm"], p["eps"]))
    checks.append(dict(
        name="T-S5 the certified-accuracy curve never exceeds the empirical "
             "curve at the same eps",
        passed=bool(not bad5),
        detail=f"{len(bad5)} violations over "
               f"{sum(len(r['points']) for r in rows if r['kind'] == 'curve')} "
               f"(dataset, arm, eps) cells"))
    le = [p for p in pts if p["r_break"] is not None
          and p["r_cert_pred"] > p["r_break"] + 1e-12]
    ex_bad = [p for p in pts if p["mode"] == "exact" and p["n_capped"] == 0
              and p["bracket_ratio"] is not None
              and p["bracket_ratio"] > SQRT2 + 1e-9]
    ex_cap = [p for p in pts if p["mode"] == "exact" and p["n_capped"] > 0]
    checks.append(dict(
        name="T-S6 r_cert <= r_break everywhere, and bracket ratio <= sqrt(2) "
             "on every uncapped pwl/exact point",
        passed=bool(not le and not ex_bad),
        detail=f"{len(le)} r_cert > r_break; {len(ex_bad)} uncapped exact "
               f"points above sqrt(2); {len(ex_cap)} exact points had a "
               f"capped rung (these are the ones allowed to exceed it)"))
    checks.append(dict(
        name="T-LADDER the fast ladder search agrees with a verifier call at "
             "every rung",
        passed=bool(aud and sum(a["n_disagree"] for a in aud) == 0
                    and all(a["n_checked"] >= 10 for a in aud)),
        detail="; ".join(f"{a['dataset']}/{a['arm']} {a['n_checked']} checked, "
                         f"{a['n_disagree']} disagree, "
                         f"{a['extra_secs']:.0f} s" for a in aud)
               or "no audit ran"))

    meta = dict(
        id=ID, data_available=True, checks=checks, stages=stages,
        datasets=names, kstar=dict(kstar_of), ladder=LADDER, r_max=R_MAX,
        rungs={f"{n}/{a}": list(rung_of[(n, a)]) for (n, a) in rung_of},
        max_stars=MAX_STARS, n_points=int(limit_points),
        epochs=EPOCHS, lr=LR, batch=BATCH, seeds=list(SEEDS),
        k_grid=list(K_GRID),
        seeds_used=dict(split=SPLIT_SEED, points=POINT_SEED,
                        audit=AUDIT_SEED, verify=VERIFY_SEED),
        weights_sha256={f"{n}/{a}": tmeta[(n, a)]["weights_sha256"]
                        for (n, a) in tmeta},
        vectors_sha256=vsha, vectors_bytes=int(vpath.stat().st_size),
        skipped=skipped, reductions=reductions,
        budget_secs=BUDGET, wall_secs=float(elapsed()),
        numpy=np.__version__, python=sys.version.split()[0])
    stage(f"done: {elapsed() / 60:.1f} min of a {BUDGET / 60:.0f} min budget")
    return C.write_rows(ID, rows, meta=meta)


# ================================================================== render

def _load_net(name, arm, kstar, seed):
    tag = f"{name}_{arm}_k{kstar}_s{seed}"
    p = NETS / f"{tag}.npz"
    return KAN.load(p) if p.exists() else None


def _figures(payload, npz):
    plt = C.setup_mpl()
    from matplotlib.colors import LinearSegmentedColormap
    (C.FIGURES / "tutorial").mkdir(parents=True, exist_ok=True)
    meta, rows = payload["meta"], payload["rows"]
    names = meta["datasets"]
    curves = {(r["dataset"], r["arm"]): r for r in rows if r["kind"] == "curve"}
    pca = {r["dataset"]: r for r in rows if r["kind"] == "pca"}
    wits = [r for r in rows if r["kind"] == "witness"]
    COL = {"pwl": C.OKABE[1], "cubic": C.OKABE[2]}
    LBL = {"pwl": "pwl / exact", "cubic": "cubic / hybrid"}
    figs = []

    # ------------------------------------------------ f14 certified accuracy
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.0),
                             sharey=True)
    axes = np.atleast_1d(axes)
    from matplotlib.ticker import NullLocator
    for ax, name in zip(axes, names):
        ticks = set()
        for arm in ("pwl", "cubic"):
            cur = curves.get((name, arm))
            if cur is None:
                continue
            p = [q for q in cur["points"] if q["eps"] > 0]
            e = [q["eps"] for q in p]
            ticks.update(e)
            # the empirical ceiling is drawn first and thicker, so where the
            # two coincide the certified line sits visibly on top of it
            ax.plot(e, [q["emp"] for q in p], "--", lw=2.0, alpha=0.75,
                    color=COL[arm], label=f"{LBL[arm]} empirical ceiling")
            ax.plot(e, [q["cert"] for q in p], "-o", ms=3, lw=1.2,
                    color=COL[arm], label=f"{LBL[arm]} certified")
            ax.fill_between(e, [q["lo"] for q in p], [q["hi"] for q in p],
                            color=COL[arm], alpha=0.18, lw=0)
        ax.set_xscale("log")
        tk = sorted(ticks)
        ax.set_xticks(tk)
        ax.set_xticklabels([f"{t:.4f}".rstrip("0") for t in tk], rotation=60,
                           fontsize=6.5)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r"$\epsilon$  (training sd)", fontsize=8.5)
        ax.set_title(f"{TITLE[name]}  ($k^*={meta['kstar'][name]}$)",
                     fontsize=8.5)
    axes[0].set_ylabel("certified accuracy")
    axes[0].set_ylim(-0.02, 1.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.13),
               fontsize=8)
    fig.tight_layout()
    figs += C.save_fig(fig, "tutorial/f14_tabular_certified")
    plt.close(fig)

    # ------------------------------------------------------------- f15 PCA
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.0))
    axes = np.atleast_1d(axes)
    MARK = ["o", "s", "^", "D", "v", "P", "X"]
    sc = None
    rmax = max([float(np.max(npz[f"{n}_pwl_r_cert"])) for n in names
                if f"{n}_pwl_r_cert" in npz] or [1.0])
    for ax, name in zip(axes, names):
        if f"{name}_pwl_pca_scores" not in npz:
            ax.set_axis_off()
            continue
        S = npz[f"{name}_pwl_pca_scores"]
        rc = npz[f"{name}_pwl_r_cert"]
        pr = npz[f"{name}_pwl_pred"]
        lb = npz[f"{name}_pwl_label"]
        pts = [r for r in rows if r["kind"] == "point"
               and r["dataset"] == name and r["arm"] == "pwl"]
        cens = np.array([p["censored"] for p in pts])
        wrong = pr != lb
        for c in np.unique(pr):
            m = (pr == c) & (~wrong)
            if not m.any():
                continue
            sc = ax.scatter(S[m, 0], S[m, 1], c=rc[m], cmap="cividis",
                            vmin=0.0, vmax=rmax, s=26,
                            marker=MARK[int(c) % len(MARK)],
                            linewidths=np.where(cens[m], 1.4, 0.3),
                            edgecolors="k", zorder=3)
        if wrong.any():
            ax.scatter(S[wrong, 0], S[wrong, 1], facecolors="none",
                       edgecolors="0.45", s=30, linewidths=0.9, zorder=2,
                       label="misclassified ($r_{cert}=0$)")
        if cens.any():
            ax.scatter([], [], facecolors="none", edgecolors="k",
                       linewidths=1.4, s=30,
                       label=r"$\geq r_{max}$ (censored)")
        ev = pca[name]["evr"]
        ax.set_title(f"{TITLE[name]}  "
                     f"({100 * ev[0]:.0f}% / {100 * ev[1]:.0f}% var)",
                     fontsize=8.5)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        if wrong.any() or cens.any():
            ax.legend(fontsize=7, loc="best")
    if sc is not None:
        cb = fig.colorbar(sc, ax=list(axes), fraction=0.03, pad=0.02)
        cb.set_label(r"certified $L_\infty$ radius (training sd)", fontsize=8)
    figs += C.save_fig(fig, "tutorial/f15_tabular_pca")
    plt.close(fig)

    # --------------------------------------------------------- f16 witnesses
    DIV = LinearSegmentedColormap.from_list(
        "okabe_div", [C.OKABE[1], "#ffffff", C.OKABE[2]])
    nw = max(1, len(wits))
    fig, axes = plt.subplots(nw, 1, figsize=(6.4, 2.1 * nw), squeeze=False)
    for ax, w in zip(axes[:, 0], wits):
        name = w["dataset"]
        dl = npz[f"{name}_pwl_delta"][w["pos"]]
        fn = [str(s) for s in npz[f"{name}_feature_names"]]
        # sec.3.8: sorted by |delta|, top 10.  Same sort key and same call as
        # the recorded row's top-5, so the figure's first five rows *are* the
        # table's five -- a figure must not reorder its own record.
        order = np.argsort(-np.abs(dl))[:10][::-1]
        v = dl[order]
        vmax = max(float(np.abs(dl).max()), 1e-12)
        ax.barh(range(len(order)), v, color=DIV((v / (2 * vmax)) + 0.5),
                edgecolor="0.3", linewidth=0.4)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([fn[int(i)] for i in order], fontsize=7)
        if w["r_cert"] > 0:
            ax.axvspan(-w["r_cert"], w["r_cert"], color=C.OKABE[3], alpha=0.16,
                       lw=0, zorder=0)
        ax.axvline(0.0, color="0.3", lw=0.6)
        pn = PRETTY.get(name, {}).get(w["pred_name"], w["pred_name"])
        wn = PRETTY.get(name, {}).get(w["witness_pred_name"],
                                      w["witness_pred_name"])
        cert = (f"certified {w['r_cert']:.5f} sd" if w["r_cert"] > 0
                else "certified at no rung")
        ax.set_title(f"{TITLE[name]} test point #{w['idx']}:  {pn} -> {wn}   "
                     f"({cert}, flips at {w['r_break']:.5f} sd)", fontsize=8.5)
        ax.set_xlabel(r"witness $\delta$ (training sd);"
                      " shaded band = certified radius", fontsize=8)
    for ax in axes[len(wits):, 0]:
        ax.set_axis_off()
    fig.tight_layout()
    figs += C.save_fig(fig, "tutorial/f16_tabular_witness")
    plt.close(fig)
    return figs


def _fig_integrity(payload, npz):
    """Delta E / T-FIG, run at render time so `--render-only` runs it too."""
    meta, rows = payload["meta"], payload["rows"]
    n_re = n_fail = n_mis = 0
    notes = []
    tr = {(r["dataset"], r["arm"]): r for r in rows if r["kind"] == "train"}
    for name in meta["datasets"]:
        for arm in ("pwl", "cubic"):
            key = f"{name}_{arm}_delta"
            if key not in npz or (name, arm) not in tr:
                continue
            net = _load_net(name, arm, meta["kstar"][name],
                            tr[(name, arm)]["seed"])
            if net is None:
                notes.append(f"{name}/{arm}: weight cache missing")
                continue
            if M.weights_sha256(net) != tr[(name, arm)]["weights_sha256"]:
                notes.append(f"{name}/{arm}: weight sha mismatch")
                n_fail += 1
                continue
            X0, DL = npz[f"{name}_{arm}_x0"], npz[key]
            pts = [r for r in rows if r["kind"] == "point"
                   and r["dataset"] == name and r["arm"] == arm]
            for p in pts:
                if p["r_break"] is None:
                    continue
                x0, w = X0[p["pos"]], X0[p["pos"]] + DL[p["pos"]]
                n_re += 1
                if not (np.max(np.abs(w - x0)) <= p["r_break"] + 1e-9
                        and int(net.predict(w[None, :])[0]) != p["pred"]):
                    n_fail += 1
                # the annotated certified radius must come from the row, and
                # the row must have certified at it
                if p["r_cert_pred"] > 0 and p["margin_at_cert"] is None:
                    n_mis += 1
    for r in rows:
        if r["kind"] != "witness":
            continue
        src = [p for p in rows if p["kind"] == "point"
               and p["dataset"] == r["dataset"] and p["arm"] == "pwl"
               and p["idx"] == r["idx"]]
        if not src or abs(src[0]["r_cert"] - r["r_cert"]) > 1e-12 \
                or abs(src[0]["r_break"] - r["r_break"]) > 1e-12:
            n_mis += 1
    return dict(name="T-FIG every figure witness re-executed and confirmed; "
                     "every annotated certified number read from its row",
                passed=bool(n_fail == 0 and n_mis == 0),
                detail=f"n_witness_rechecked={n_re}, n_witness_failed={n_fail},"
                       f" n_annotation_mismatch={n_mis}"
                       + ("; " + "; ".join(notes) if notes else ""))


def render(payload):
    meta, rows = payload["meta"], payload["rows"]
    if not meta.get("data_available", False):
        C.write_md(ID, _ascii(
            f"# E12c -- tabular KANs from the literature\n\n"
            f"**Every mirror failed for every dataset.**  No substitute was "
            f"used ( `DESIGN3.md` sec.3.2: *do not substitute anything* ).\n\n"
            f"```\n{json.dumps(meta.get('checks', []), indent=1)}\n```\n"))
        return []
    vpath = C.RESULTS / f"{ID}_vectors.npz"
    npz = dict(np.load(vpath, allow_pickle=False)) if vpath.exists() else {}
    figs = _figures(payload, npz)
    fig_chk = _fig_integrity(payload, npz)
    checks = [c for c in meta["checks"] if not c["name"].startswith("T-FIG")]
    checks.append(fig_chk)
    meta["checks"] = checks
    npass = sum(1 for c in checks if c["passed"])

    names = meta["datasets"]
    dat = {r["dataset"]: r for r in rows if r["kind"] == "data"}
    tr = {(r["dataset"], r["arm"]): r for r in rows if r["kind"] == "train"}
    sw = {}
    for r in rows:
        if r["kind"] == "ksweep":
            sw.setdefault(r["dataset"], []).append(r)
    cur = {(r["dataset"], r["arm"]): r for r in rows if r["kind"] == "curve"}
    brk = {(r["dataset"], r["arm"]): r for r in rows if r["kind"] == "bracket"}
    cls = [r for r in rows if r["kind"] == "class"]
    wits = [r for r in rows if r["kind"] == "witness"]
    aud = [r for r in rows if r["kind"] == "audit"]
    prb = {(r["dataset"], r["arm"]): r for r in rows if r["kind"] == "probe"}
    pca = {r["dataset"]: r for r in rows if r["kind"] == "pca"}
    pts = [r for r in rows if r["kind"] == "point"]

    def sent(w):
        d = dat[w["dataset"]]
        pn = PRETTY.get(w["dataset"], {}).get(w["pred_name"], w["pred_name"])
        wn = PRETTY.get(w["dataset"], {}).get(w["witness_pred_name"],
                                              w["witness_pred_name"])
        mv = []
        for t in w["top"][:2]:
            verb = "raising" if t["delta_std"] > 0 else "lowering"
            mv.append(f"{verb} `{t['feature']}` by "
                      f"{abs(t['delta_std']):.4f} sd "
                      f"(= {abs(t['delta_phys']):.5g} in the original units)")
        top = meta["rungs"][f"{w['dataset']}/pwl"][-1]
        if w["r_cert"] > 0:
            lead = (f"is classified **{pn}** and is certified robust to any "
                    f"`L-inf` perturbation of **{w['r_cert']:.5f} sd**"
                    + (" -- the top rung of this dataset's ladder"
                       if w["r_cert"] >= top - 1e-12 else ""))
        else:
            lead = (f"is classified **{pn}** and is certified robust at **no "
                    f"rung of the ladder** (`r_cert = 0`: the exact verifier "
                    f"could not certify even the smallest radius, "
                    f"{LADDER[0]} sd)")
        return (f"`{w['dataset']}` test point #{w['idx']} " + lead
                + f".  At **{w['r_break']:.5f} sd** it flips: "
                + " and ".join(mv)
                + f" makes the network say **{wn}** "
                f"({w['n_moved']} of {d['n_features']} features move; "
                f"|delta|_inf = {w['linf']:.5f} sd).  The witness was "
                f"re-executed through the network and confirmed.")

    ex_b = [b for b in brk.values() if b["mode"] == "exact"]
    hy_b = [b for b in brk.values() if b["mode"] == "hybrid"]
    tot_pts = len(pts)
    hw = [(q["hi"] - q["lo"]) / 2 for r in rows if r["kind"] == "curve"
          for q in r["points"]]
    n_cens = sum(1 for p in pts if p["censored"])
    # Does the certified curve *coincide* with the empirical ceiling?  On the
    # exact arm r_break is the rung immediately above r_cert, so `r_cert >= eps`
    # and `r_break > eps` must select the same points at every rung -- the
    # certificate gives away nothing at ladder resolution.  Measured, not
    # assumed.
    coin = {}
    for r in rows:
        if r["kind"] == "curve":
            coin[(r["dataset"], r["arm"])] = (
                sum(1 for q in r["points"] if abs(q["cert"] - q["emp"]) < 1e-12),
                len(r["points"]))
    ex_coin = [v for k, v in coin.items() if k[1] == "pwl"]
    hy_coin = [v for k, v in coin.items() if k[1] == "cubic"]
    unk = {m: sum(1 for p in pts if p["mode"] == m
                  for v in p["verdicts"].values() if v == "UNKNOWN")
           for m in ("exact", "hybrid")}
    nver = {m: sum(len(p["verdicts"]) for p in pts if p["mode"] == m)
            for m in ("exact", "hybrid")}
    k6 = []
    for n in names:
        got = {}
        for r in rows:
            if r["kind"] == "ksweep" and r["dataset"] == n and r["k"] == 6:
                got["cubic"] = r["test_acc"]
        for a in ("pwl", "cubic"):
            if (n, a) in tr and tr[(n, a)]["k"] == 6:
                got[a] = tr[(n, a)]["all_test"][0]        # seed 0
        for a in ("cubic", "pwl"):
            g = got.get(a)
            k6.append(dict(ds=n, arm=a, ref=REF_K6[n][a], got=g,
                           diff=(None if g is None else g - REF_K6[n][a]),
                           note=("" if g is not None else
                                 f"not trained: k* = {meta['kstar'][n]}, and "
                                 f"only the cubic arm is swept over k")))
    k6d = [d["diff"] for d in k6 if d["diff"] is not None]
    k6_txt = (
        "Every value that was re-derivable matches the design's to the printed "
        "four decimals, which is the cheapest available evidence that the "
        "split, the standardisation and the training plan are the ones the "
        "design measured."
        if k6d and max(abs(x) for x in k6d) < 5e-5 else
        f"**These do not all match.**  Largest absolute difference "
        f"{max(abs(x) for x in k6d):.4f} -- the split, the standardisation or "
        f"the training plan is not the one sec.3.1 measured, and every accuracy "
        f"below should be read with that in mind."
        if k6d else "Nothing was re-derivable at `k = 6`.")
    gate_txt = "".join(
        f"- **{tag} (sec.3.10 stage gate):** "
        + "; ".join(f"{k} = {v}" for k, v in s.items()) + "\n"
        for tag, lst in (("Skipped", meta["skipped"]),
                         ("Reduced", meta["reductions"])) for s in lst) \
        or "- No stage gate fired: every dataset and both arms ran at full " \
           "size, and the T-LADDER audit ran at its full planned count.\n"
    txt = f"""# E12c -- tabular KANs from the literature, with exact certified radii

`experiments/DESIGN3.md` sec.3.  Claims sec.8.1 (exactness), sec.8.4 (the cost
law), sec.8.7 (literature KANs on real data).  Wall
**{meta['wall_secs'] / 60:.1f} min** of a **{meta['budget_secs'] / 60:.0f} min**
budget.  MUST-PASS checks: **{npass}/{len(checks)}**.

## What this replaces

`DESIGN.md` sec.10 had to say in print that this environment had "no offline
UCI/Iris loader and no network access, so the paper must **not** claim a real
tabular benchmark", and E5-CS5 certified a four-feature **Gaussian surrogate**.
That admission is now retired.  E12c certifies three real datasets from the
benchmarking study the notes already cite -- Poeta, Giobergia, Pastor,
Cerquitelli & Baralis, *A Benchmarking Study of Kolmogorov-Arnold Networks on
Tabular Data*, arXiv:2406.14529 -- in that paper's `[n_features, k, n_classes]`
shape.

**Why these three of their nine, stated so it is not cherry-picking.**  They are
the members of the suite that (i) are a plain delimited download with no
credentials, (ii) have **continuous** features, so an `L-inf` ball is a
meaningful threat model -- this is what rules out Poker, whose ten features are
card suits and ranks, and a continuous perturbation of a suit index is not a
perturbation of anything -- and (iii) span the input-width range that drives
exact-mode cost, **10 -> 16 -> 30**.

**We do not claim to reproduce their numbers.**  `kanverify.KAN.fit` is plain Adam
+ softmax cross-entropy with no weight decay and no learning-rate schedule,
where they use AdamW at `lr = 1e-2` with exponential decay 0.8 for 10 epochs
over 5 seeds; we train **{meta['epochs']} epochs at `lr = {meta['lr']}`,
`batch = {meta['batch']}`**, subsample the two large datasets, and select over
`k in {{{', '.join(str(k) for k in meta['k_grid'])}}}` rather than all of
`[1,10]`.  The claim is *the same architecture family on the same data*, and the
accuracies below are in the same range as theirs -- nothing stronger.

## 1. Data (T-D1)

{C.md_table([dict(d, sha=d['sha256'][:16],
                  out3=100 * d['outside3_test'],
                  out3tr=100 * d['outside3_train'],
                  nf=d['n_features'], nc=d['n_classes'],
                  split=f"{d['n_train']}/{d['n_test']}")
             for d in (dat[n] for n in names)],
            [("dataset", "dataset", ""), ("file", "file", ""),
             ("bytes", "bytes", ","), ("sha256[:16]", "sha", ""),
             ("rows", "n_rows", ","), ("features", "nf", ""),
             ("classes", "nc", ""), ("train/test", "split", ""),
             ("test off-grid %", "out3", ".2f"),
             ("train off-grid %", "out3tr", ".2f")])}
("off-grid" = the fraction of standardised feature values outside `[-3, 3]`,
i.e. outside both arms' spline grid.)
Split: `perm = np.random.default_rng({meta['seeds_used']['split']}).permutation(n)`,
first `n_train` train, next `n_test` test.  Features are standardised with the
**training** mean and std (`sd + 1e-12`), so every radius below is in units of
**one training standard deviation** and the physical conversion is a single
multiplication, `delta_physical_j = delta_std_j * sd_j`.  Both are reported in
every witness table.

Class indices are the **sorted** label strings:
{'; '.join(f"`{n}` " + ", ".join(f"{i}={c}" for i, c in enumerate(dat[n]['classes'])) for n in names)}.

**One correction to `DESIGN3.md` sec.3.2, made in public.**  That section calls
for "the recorded fraction of standardised **test** features outside `[-3, 3]`"
and quotes as measured `wdbc` 1.26 %, `magic` 1.23 %, `drybean` 1.64 %.  Those
three numbers reproduce here **exactly** -- but as the **training** fractions
({', '.join(f"`{n}` {100 * dat[n]['outside3_train']:.2f} %" for n in names)}),
not the test ones ({', '.join(f"`{n}` {100 * dat[n]['outside3_test']:.2f} %" for n in names)}).
Both columns are therefore printed above.  The quantity the design was reaching
for is unaffected -- it is the same phenomenon at the same order of magnitude on
either split -- but the label on it was wrong, and a tutorial that copies a
number under the wrong heading teaches the wrong habit.

The off-grid columns are not decoration.  Both arms use
`grid_min=-3.0, grid_max=3.0`, and **outside its grid a KAN spline edge is
identically zero** -- on the `pwl` arm (`use_base=False`) there is no residual
branch to rescue it, so those coordinates contribute *nothing at all* to the
logits.  This is sound (Proposition 1: the edge really is the zero function
there, and the verifier propagates exactly that), it is visible in the certified
bounds, and it is **a real property of the model, not an artefact of the
verifier**.  A certificate that says "this feature cannot change the answer" is
correct here, because in this model it cannot.

## 2. Networks (T-D2)

Widths `[n_features, k*, n_classes]`, `grid_min=-3.0, grid_max=3.0`.
`cubic` = `num_cells=5, degree=3, use_base=True` (the efficient-kan default),
verified in **hybrid**; `pwl` = `num_cells=8, degree=1, use_base=False`,
verified in **exact**, where the verdict is decision-complete.

`k*` is chosen mechanically: train the `cubic` arm at each `k`, keep the highest
held-out accuracy, ties -> smaller `k`.

{C.md_table([dict(dataset=n, **{f"k{m['k']}": m['test_acc'] for m in sw[n]},
                  kstar=meta['kstar'][n]) for n in names],
            [("dataset", "dataset", "")]
            + [(f"k={k}", f"k{k}", ".4f") for k in meta['k_grid']]
            + [("k*", "kstar", "")])}
{C.md_table([dict(tr[(n, a)], ds=n,
                  seeds=", ".join(f"{x:.4f}" for x in tr[(n, a)]['all_test']))
             for n in names for a in ("pwl", "cubic")],
            [("dataset", "ds", ""), ("arm", "arm", ""), ("mode", "mode", ""),
             ("k*", "k", ""), ("params", "n_params", ","),
             ("best seed", "seed", ""), ("train", "train_acc", ".4f"),
             ("test (full split)", "test_acc", ".4f"),
             ("per-seed test", "seeds", ""),
             ("spread", "seed_spread", ".4f"),
             ("train s", "secs", ".1f")])}
**Reproduction check against `DESIGN3.md` sec.3.1's own measured row.**  The
design records, as measured on this machine at `k = 6`, 300 epochs, seed 0:
{', '.join(f"`{n}` cubic {REF_K6[n]['cubic']:.4f} / pwl {REF_K6[n]['pwl']:.4f}" for n in names)}.
Re-derived here:

{C.md_table(k6, [("dataset", "ds", ""), ("arm", "arm", ""),
                 ("design sec.3.1", "ref", ".4f"),
                 ("measured here", "got", ".4f"),
                 ("difference", "diff", "+.4f"), ("note", "note", "")])}
{k6_txt}

Every seed's score is printed because the `pwl` arm is markedly seed-sensitive
(`DESIGN.md` sec.13 measured why: a degree-1 no-base edge whose pre-activations
drift off the grid gets no gradient and the `silu` branch that would rescue it is
exactly what this arm removes).  The spread is a finding, not noise to average
away.  There is **no accuracy gate**: a tabular KAN that fits badly is still a
legitimate object to certify, and the certified-accuracy curve carries the clean
accuracy as its `eps = 0` intercept anyway.

## 3. The ladder and its self-sizing (sec.3.4)

`LADDER = [0.0025 * 2 ** (j / 2) for j in range(9)]` (geometric, ratio
`sqrt(2)`), truncated per dataset at `R_MAX`
({', '.join(f"`{k}` {v}" for k, v in meta['r_max'].items() if k in names)}),
`max_stars` = {meta['max_stars']}.
The truncation is sized from measured cost, and the cost is
driven by input width exactly as Theorem 4's `prod_p r_p` says.  Before the main
loop, one query at the top rung on the first correctly-classified test point is
timed; if it exceeds {PROBE_CAP:.0f} s the top rung is dropped and the probe
repeats (at most {PROBE_TRIES} times).

{C.md_table([dict(prb[(n, a)], ds=n,
                  probe=", ".join(f"{p['secs']:.2f} s @ {p['rung']:.5f}"
                                  + (" CAP" if p['capped'] else "")
                                  for p in prb[(n, a)]['probes']),
                  top=prb[(n, a)]['rungs'][-1],
                  nr=len(prb[(n, a)]['rungs']))
             for n in names for a in ("pwl", "cubic") if (n, a) in prb],
            [("dataset", "ds", ""), ("arm", "arm", ""), ("mode", "mode", ""),
             ("rungs", "nr", ""), ("top rung", "top", ".5f"),
             ("trimmed", "ladder_trimmed", ""),
             ("probe timings", "probe", "")])}
## 4. The search: the attack falsifies, the verifier certifies (Delta C)

Per point the ladder is walked upward with a cheap exact-forward-pass attack
(all `2^10` box corners via `C.attack_margin` for `magic`; an in-script PGD with
random sign corners, uniform samples and signed-gradient steps through
`ly.backward` for `drybean` and `wdbc` -- `mnist.attack_margin_hd` clips to
`[0,1]`, the *image* domain, and must not be used on standardised features).
The verifier is then called **once**, at the highest rung the attack could not
break, and walks down on a non-`ROBUST` or capped verdict.  A rung is called
robust only when the **verifier** proves it and non-robust only when a
**re-executed misclassification** exists, so the shortcut is sound in both
directions; T-LADDER below audits that it is also *identical* to the slow path.

{C.md_table([dict(brk[(n, a)], ds=n) for n in names
             for a in ("pwl", "cubic") if (n, a) in brk],
            [("dataset", "ds", ""), ("arm", "arm", ""), ("mode", "mode", ""),
             ("points", "n_points", ""),
             ("verifier calls/point", "mean_verify_calls", ".2f"),
             ("verify s/point", "mean_secs_verify", ".3f"),
             ("screen s/point", "mean_secs_screen", ".3f"),
             ("censored", "n_censored", ""),
             ("points with a capped rung", "n_capped_points", ""),
             ("split_truncated", "n_split_truncated", "")])}
An exact-mode cap raises `RuntimeError` -- `kanverify.reach` refuses to silently
downgrade to relaxation -- and that rung is recorded as **undecided**, never as
non-robust; the certified radius is then a lower bound (`censored_below`).  On
the hybrid arm a cap is a silent downgrade to whole-range relaxation, reported by
`ReachStats.split_truncated`: **a truncated hybrid rung is still a valid
certificate**, only a looser one.

## 5. The measurement this experiment exists for: the bracket

Every point yields `[r_cert, r_break]` -- a certificate on the left, a confirmed
counterexample on the right -- and
`bracket_ratio = r_break / max(r_cert, {LADDER[0]})`.

{C.md_table([dict(brk[(n, a)], ds=n) for n in names
             for a in ("pwl", "cubic") if (n, a) in brk],
            [("dataset", "ds", ""), ("arm", "arm", ""), ("mode", "mode", ""),
             ("n bracketed", "n", ""), ("median", "median", ".4f"),
             ("p90", "p90", ".4f"), ("max", "max", ".4f"),
             ("n > sqrt(2)", "n_above_sqrt2", ""),
             ("n uncapped", "n_uncapped", ""),
             ("uncapped median", "median_uncapped", ".4f"),
             ("uncapped n > sqrt(2)", "n_uncapped_above_sqrt2", "")])}
`sqrt(2) = {SQRT2:.4f}` is one ladder step.  On the **exact** arm the verifier is
decision-complete, so the bracket must close at exactly one step unless a rung
was capped: measured median
{', '.join(f"{b['dataset']} {_fmt(b['median'])}" for b in ex_b) or 'n/a'}, with
{sum(b['n_uncapped_above_sqrt2'] for b in ex_b)} uncapped points above `sqrt(2)`
out of {sum(b['n_uncapped'] for b in ex_b)}.  **That is Theorem 1 measured, not
asserted**: where the exact verifier says "robust at `r`" and an attack flips the
label at `r * sqrt(2)`, the true radius is pinned to a factor-`sqrt(2)` interval
and nothing sharper is available without a finer ladder.

On the **hybrid** arm any excess above `sqrt(2)` is the relaxation's cost in the
most interpretable unit there is -- how much of the true robustness radius the
over-approximation gives away: measured median
{', '.join(f"{b['dataset']} {_fmt(b['median'])}" for b in hy_b) or 'n/a'}, with
{sum(b['n_above_sqrt2'] for b in hy_b)} of {sum(b['n'] for b in hy_b)} points
above one step.  The same incompleteness shows up directly in the verdicts:
`hybrid` returned **{unk['hybrid']} `UNKNOWN`** across {nver['hybrid']} rungs it
was asked about, while `exact` returned **{unk['exact']}** across
{nver['exact']} -- that is T-S3, and it is the whole difference between a sound
verifier and a decision-complete one.

**The honest limit on this measurement: it rests on the points that broke.**
{n_cens} of {tot_pts} (dataset, arm, point) records are **censored** -- no rung
up to the dataset's cost-sized top broke them -- so only
{sum(b['n'] for b in ex_b)} exact and {sum(b['n'] for b in hy_b)} hybrid points
have a right-hand bracket end at all.  The `R_MAX` truncations of sec.3.4 are
sized by *verifier cost*, and on these nets they sit **below** the typical
robustness radius; a censored point's `r_cert` is a lower bound and its bracket
ratio is undefined, not large.  Widening the ladder would need the cost table of
sec.3.4 to move, which is exactly the trade sec.8.4 is about.

## 6. Certified accuracy vs eps (deliverable a)

`cert_acc(eps) = #{{correct and r_cert >= eps}} / N` with `N = {meta['n_points']}`
points per dataset drawn by `default_rng({meta['seeds_used']['points']})` from
the held-out split -- **not** filtered to correctly-classified ones, because the
curve needs the right denominator.  A misclassified point has certified radius
**0 by definition** and `correct=False`; the radius the verifier measured around
the net's *own prediction* at such a point is kept separately as `r_cert_pred`
(that is the quantity the bracket of sec.5 is about).  Wilson 95 % intervals at
`N = {meta['n_points']}` are shaded in the figure -- an
{meta['n_points']}-point fraction is never quoted as if it were a 10,000-point
one.  The dashed **empirical** ceiling
is `#{{correct and r_break > eps}} / N`; the certified curve must sit under it
everywhere (T-S5).

**Look at how far under it sits -- that is the figure's real content.**  On the
`pwl/exact` arm the certified curve coincides with the empirical ceiling at
**{sum(a for a, _ in ex_coin)} of {sum(b for _, b in ex_coin)}** (dataset, eps)
cells; on `cubic/hybrid` at **{sum(a for a, _ in hy_coin)} of
{sum(b for _, b in hy_coin)}**.  The exact arm's certificate therefore gives
away *nothing at all* at the resolution of this ladder -- every point the attack
cannot break is a point the verifier proves -- while the relaxation on the
hybrid arm leaves a visible gap between what is true and what can be shown.
That gap is the same quantity sec.5 reports as a bracket ratio, drawn.

"""
    for n in names:
        rowsx = []
        base = cur.get((n, "pwl")) or cur.get((n, "cubic"))
        for i, p in enumerate(base["points"]):
            r = dict(eps=p["eps"])
            for a in ("pwl", "cubic"):
                c = cur.get((n, a))
                if c is None or i >= len(c["points"]):
                    continue
                q = c["points"][i]
                r[f"{a}_c"] = q["cert"]
                r[f"{a}_ci"] = f"[{q['lo']:.3f}, {q['hi']:.3f}]"
                r[f"{a}_e"] = q["emp"]
            rowsx.append(r)
        txt += (f"**{TITLE[n]}** (clean accuracy on the full held-out split: "
                + ", ".join(f"{a} {tr[(n, a)]['test_acc']:.4f}"
                            for a in ("pwl", "cubic") if (n, a) in tr)
                + f"; on the {meta['n_points']} sampled points: "
                + ", ".join(f"{a} {cur[(n, a)]['clean_acc_points']:.4f}"
                            for a in ("pwl", "cubic") if (n, a) in cur)
                + ")\n\n"
                + C.md_table(rowsx, [
                    ("eps (sd)", "eps", ".5f"),
                    ("pwl/exact certified", "pwl_c", ".3f"),
                    ("Wilson 95 %", "pwl_ci", ""),
                    ("pwl empirical", "pwl_e", ".3f"),
                    ("cubic/hybrid certified", "cubic_c", ".3f"),
                    ("Wilson 95 %", "cubic_ci", ""),
                    ("cubic empirical", "cubic_e", ".3f")]) + "\n")

    txt += "## 7. Median certified radius per class (deliverable b)\n\n"
    txt += C.md_table(
        [dict(c, phys=c["median_r_cert_phys"]) for c in cls],
        [("dataset", "dataset", ""), ("arm", "arm", ""),
         ("class", "cls_name", ""), ("n", "n", ""),
         ("correct", "n_correct", ""),
         ("median r_cert (sd)", "median_r_cert", ".5f"),
         ("IQR", "iqr", ".5f"), ("censored", "n_censored", ""),
         ("with a witness", "n_witnessed", ""),
         ("most-perturbed feature", "top_feature", ""),
         ("median r_cert in its units", "phys", ".5g")])
    txt += f"""
The physical column is the class's median certified radius multiplied by the
training standard deviation of the feature its witnesses move most, so the
column has a meaning: *this class is certified against any change smaller than
that, in that feature's own units*.

Two honest caveats on that column.  (i) An `L-inf` witness is a **box corner**,
so every feature moves by exactly `r_break` **in sd units** and "most perturbed"
is a tie there; it is broken by the move in the feature's *own* units,
`|delta_j| * sd_j`, which is what the column is denominated in.  That makes the
choice largely a function of the feature's spread rather than of the class -- a
property of the `L-inf` threat model, not a discovery about beans.  (ii) A class
all of whose points are censored has **no witness at all**, and then the column
is left empty rather than filled from a zero vector.

## 8. Adversarial examples, in words (deliverable c)

Chosen mechanically: per dataset, the correctly-classified point with the
**smallest positive `r_break`** on the `pwl/exact` arm, ties -> smallest test
index.  Each witness below is the one **recorded during the run** -- not a fresh
attack at render time -- and T-FIG re-executes it from the sidecar.

Read the sign column, not the magnitude one: the `L-inf` optimum of a locally
affine margin sits at a **corner** of the box, so the witness moves *every*
feature by exactly `r_break` and the "top 5 by `|delta|`" is one big tie broken
by feature index.  What the witness tells you is the **direction** each feature
had to move, and -- through `sd_j` -- how large that move is in the units a
domain expert would recognise.  Those are very different numbers: on the
`{wits[0]['dataset']}` witness below, one and the same
{wits[0]['top'][0]['delta_std']:+.5f} sd is
{', '.join(f"{t['delta_phys']:+.4g} in `{t['feature']}`" for t in wits[0]['top'][:3])}.

"""
    for w in wits:
        d = dat[w["dataset"]]
        txt += "> " + sent(w) + "\n\n"
        txt += C.md_table(w["top"], [
            ("feature", "feature", ""), ("delta (sd)", "delta_std", "+.5f"),
            ("delta (original units)", "delta_phys", "+.5g"),
            ("feature mean", "mu", ".5g"), ("feature sd", "sd", ".5g")])
        txt += "\n"

    txt += f"""## 9. PCA scatter (deliverable d)

PCA without `sklearn` (it is not installed, and `DESIGN.md` sec.0 forbids adding
dependencies): `U, S, Vt = np.linalg.svd(Xte_std - Xte_std.mean(0),
full_matrices=False)`, scores are the first two columns of `U * S`.
Explained-variance ratios `S[:2]**2 / (S**2).sum()`:
{', '.join(f"`{n}` {100 * pca[n]['evr'][0]:.1f} % / {100 * pca[n]['evr'][1]:.1f} %" for n in names if n in pca)}.
The scatter uses all {meta['n_points']} points with their recorded radii; it is a
picture of *where the certified margin is thin*.

## 10. MUST-PASS checks

{C.md_table([dict(n=c['name'], v="PASS" if c['passed'] else "**FAIL**",
                  d=c['detail']) for c in checks],
            [("check", "n", ""), ("verdict", "v", ""), ("detail", "d", "")])}
### T-LADDER in detail

{C.md_table(aud, [("dataset", "dataset", ""), ("arm", "arm", ""),
                  ("mode", "mode", ""), ("planned", "n_planned", ""),
                  ("checked", "n_checked", ""),
                  ("disagreements", "n_disagree", ""),
                  ("non-monotone", "n_nonmonotone", ""),
                  ("extra wall s", "extra_secs", ".0f")])}
A shortcut that is not audited is a shortcut that is not trusted: these rows
re-run the **full** ascending ladder with a verifier call at *every* rung and
require the certified rung index to be identical to the fast path's.

## 11. Honest negatives and limitations

- **Not a replication.**  Different optimiser, different epoch budget, different
  `k` grid, subsampled splits.  Same architecture family, same data, same
  `[n_features, k, n_classes]` shape.  Accuracies land in the same range as
  arXiv:2406.14529 reports; that is the whole of the comparison.
- **`N = {meta['n_points']}` points per dataset**, so every certified fraction
  carries a Wilson 95 % interval between +/-{min(hw):.3f} and +/-{max(hw):.3f}
  wide.  The tables print it and the figure shades it; an 80-point fraction is
  never quoted as if it were a 10,000-point one.
- **{n_cens} of {tot_pts}** point/arm records are **censored**: no rung up to the
  dataset's cost-sized top broke them, so their certified radius is a **lower
  bound** and their bracket has no right-hand end.  They are drawn with a heavier
  edge in the PCA panels and excluded from the bracket statistics.  This is the
  single biggest limitation of the run: the exactness claim of sec.5 is measured
  on {sum(b['n'] for b in ex_b)} points, not on {tot_pts / 2:.0f}.
- **T-D1 fails on `drybean`** and the cause is arithmetic in sec.3.2 itself, not
  in the data: T-D1 demands standardised training std within `1e-9` of 1 while
  sec.3.2 prescribes dividing by `sd + 1e-12`, and the epsilon alone forces
  `|std - 1| = 1e-12 / sd`.  On `{dat['drybean']['sd_min_feature'] if 'drybean' in dat else 'n/a'}`
  (`sd = {_fmt(dat['drybean']['sd_min'], 6) if 'drybean' in dat else 'n/a'}`) that is
  `{_fmt(dat['drybean']['std_dev_forced_by_eps'], 12) if 'drybean' in dat else 'n/a'}`,
  and the measured deviation matches that prediction to four significant
  figures on all three datasets.  **The gate has not been weakened** -- it is
  reported as failing, with the reason.  The two clauses are incompatible for
  any feature with `sd < 1e-3`; whoever owns sec.3.2 should either drop the
  epsilon (guarding zero-variance features by hand) or state the tolerance
  relative to the smallest feature sd.
- {f"**{sum(p['n_capped'] for p in pts)} capped rungs** across "
   f"{sum(1 for p in pts if p['n_capped'] > 0)} points, where exact "
   f"reachability needed more than `max_stars = {meta['max_stars']}` branches. "
   f"Capped means **undecided**, never non-robust, and it is the only licence "
   f"for an exact bracket wider than `sqrt(2)`."
   if sum(p['n_capped'] for p in pts) else
   f"**No rung was ever capped.**  Exact reachability never needed more than "
   f"`max_stars = {meta['max_stars']}` branches at these radii, so no exact "
   f"certificate here is `censored_below` for that reason -- which is also why "
   f"the sec.5 bracket has no licence to exceed `sqrt(2)` anywhere, and does "
   f"not."}
- The `pwl` arm is **less accurate** than the `cubic` arm on all three datasets
  ({', '.join(f"{n} {tr[(n, 'pwl')]['test_acc']:.4f} vs {tr[(n, 'cubic')]['test_acc']:.4f}" for n in names if (n, 'pwl') in tr)}).
  That is the price of verifiability, stated in the same table as the
  certificates it buys.
{gate_txt}
## 12. Figures

- `results/figures/tutorial/f14_tabular_certified.pdf` / `.png` -- certified
  accuracy vs `eps` (log x over the ladder), one panel per dataset, `pwl/exact`
  in Okabe-Ito blue and `cubic/hybrid` in vermillion, Wilson bands shaded and the
  empirical ceiling dashed in the same colour.
- `results/figures/tutorial/f15_tabular_pca.pdf` / `.png` -- the PCA scatters,
  coloured by certified radius (`cividis`, colourblind-safe), marker by predicted
  class, censored points with a heavier edge, misclassified points as open grey
  markers at `r_cert = 0`.
- `results/figures/tutorial/f16_tabular_witness.pdf` / `.png` -- one row per
  printed adversarial example: the witness delta over the top-10 features, a
  diverging map built from the two Okabe-Ito ends and **centred at zero**, and
  the certified radius drawn as a symmetric band.

## 13. Reproducibility

Every RNG is seeded with a literal from `DESIGN3.md` sec.3: split
`default_rng({meta['seeds_used']['split']})`, test points
`default_rng({meta['seeds_used']['points']})`, audit sample
`default_rng({meta['seeds_used']['audit']})`, verifier
`seed={meta['seeds_used']['verify']}`, screen `seed = {POINT_SEED} + 7*idx +
1000*rung`.  Network seeds are {list(meta['seeds'])}.  Weights are cached under
`data/tabular/nets/` with a SHA-256 of the concatenated float64 bytes of every
`coef` and `w_base` in layer order and the cache round trip is checked
bit-for-bit.  The witness/PCA vectors live in the sidecar
`results/{ID}_vectors.npz` ({meta['vectors_bytes']:,} B, sha256
`{meta['vectors_sha256'][:16]}...`) so no 30-vector enters the JSON; the JSON
keeps the scalar summaries and the test-set `idx` that reconstructs any vector
exactly.  `--render-only` rebuilds this file and all three figures from
`results/{ID}.json` plus the sidecar and measures nothing.
"""
    C.write_md(ID, _ascii(txt))
    return figs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render markdown and figures from the JSON cache")
    ap.add_argument("--limit-points", type=int, default=N_POINTS,
                    help="developer smoke-test knob; the recorded run uses 80")
    ap.add_argument("--datasets", default=None,
                    help="developer smoke-test knob, comma separated")
    args = ap.parse_args()
    if args.render_only:
        payload = C.read_rows(ID)
    else:
        payload = measure(limit_points=args.limit_points,
                          only=(args.datasets.split(",") if args.datasets
                                else None))
    figs = render(payload)
    if not args.render_only:
        C.write_rows(ID, payload["rows"], meta=payload["meta"])
    checks = payload["meta"].get("checks", [])
    n_fail = sum(1 for c in checks if not c["passed"])
    wrote = [f"results/{ID}.md"] + [str(f) for f in figs]
    if not args.render_only:
        wrote = [f"results/{ID}.json", f"results/{ID}_vectors.npz"] + wrote
    print("wrote " + ", ".join(wrote))
    print(f"checks: {len(checks) - n_fail}/{len(checks)} pass")
    for c in checks:
        if not c["passed"]:
            print(f"  FAIL {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
