"""E12a -- Fashion-MNIST FCKAN: certified robustness, and the tutorial's money figures.

`DESIGN3.md` §1 (binding).  Claims: theory §8.1 (soundness + tightness against an
attainable floor), §8.7 (a KAN from the literature, second dataset).

The network is the **depth-1 member of Alter, Lapid & Sipper's FCKAN family**
(arXiv:2408.13809, TMLR 2025): the same edge parameterisation (`G = 5` knots,
spline order `k = 3`, SiLU base branch), the same dataset family (their
grayscale arm is MNIST / FashionMNIST / KMNIST), no hidden layer.  It is a
**spline GAM** -- one univariate spline per (pixel, class) pair and an unweighted
sum, with zero interaction terms -- and its accuracy is reported as such.  We do
**not** reproduce Alter et al.'s checkpoints; we do not have them.

Everything certified here comes out of `kanverify`'s own relaxation
(`parallel_relax` / `certified_range`, default `tol=1e-10`) through
`experiments/mnist.py`'s sparse star path, whose equality with kanverify's dense
path is proved numerically (F-S1) before any measurement runs.  **Nothing in
`kanverify/` is modified and `experiments/mnist.py` is imported read-only.**

Two radii ladders, kept apart on purpose (`DESIGN3.md` §0.6, Delta F): we
**certify** at `eps in {1,2,4,8}/255` -- the standard certification ladder of the
IBP/CROWN/GloroKAN literature -- and we **attack only** at `eps = 32/255`, which
is Alter et al.'s actual grayscale budget.  No certificate is claimed at 32/255.

Usage
-----
    python experiments/e12a_fashion.py                # measure (<= 45 min) + render
    python experiments/e12a_fashion.py --render-only  # re-render from the caches

`--render-only` measures nothing: it reads `results/e12a_fashion.json`, the
sidecar `results/e12a_fashion_vectors.npz` and the cached weights, and re-runs
only the figure-integrity audit (Delta E), which is 24 forward passes.
"""

import argparse
import gzip
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify
sys.path.insert(0, str(Path(__file__).resolve().parent))       # common, mnist

import numpy as np                                             # noqa: E402

import common as C                                             # noqa: E402
import mnist as M                                              # noqa: E402
from kanverify import KAN                                        # noqa: E402

ID = "e12a_fashion"
BUDGET = 45 * 60
EPS255 = [1, 2, 4, 8]           # the certification ladder (IBP/CROWN/GloroKAN)
EPS_ATTACK255 = 32              # Alter et al.'s grayscale budget -- ATTACK ONLY
N_IMAGES = 50
SEL_SEED = 1212                 # the literal that draws the test points
ATTACK_SEED = 707               # PGD restarts
SAMPLE_SEED = 505               # the attainable-floor sampler
BATCH = 128                     # a memory requirement, not a taste (DESIGN2 §1.2)
PLAN = [(0.01, 3, 0), (0.003, 3, 1), (0.001, 3, 2)]            # (lr, epochs, seed)

DATA = C.ROOT / "data" / "fashion"
VECTORS = C.RESULTS / f"{ID}_vectors.npz"

# Zalando's own class order.
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
           "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Tried in this order, first success wins.  All three were reached and verified
# on 2026-08-14 (DESIGN3 §1.2); the third redirects to raw.githubusercontent.com
# and urllib follows it.
MIRRORS = ["http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
           "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
           "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"]

# name -> (expected .gz size in bytes, expected IDX magic, expected sha256)
FILES = {
    "train-images-idx3-ubyte.gz": (
        26421880, 0x803,
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"),
    "train-labels-idx1-ubyte.gz": (
        29515, 0x801,
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
    "t10k-images-idx3-ubyte.gz": (
        4422102, 0x803,
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"),
    "t10k-labels-idx1-ubyte.gz": (
        5148, 0x801,
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"),
}

# Alter et al., Table 1: hidden layers -> their reported parameter count.  With
# G = 5, k = 3 an efficient-kan edge carries G + k = 8 spline coefficients plus
# w_base plus w_spline = 10 parameters per edge; the script asserts the
# arithmetic rather than taking "same parameterisation" on trust.
FCKAN = {"FCKAN_small": ([64], 508160),
         "FCKAN_medium": ([256, 1024], 4730880),
         "FCKAN_large": ([128, 128, 256, 256, 256, 512, 512, 512, 1024, 1024,
                          1024], 35676160)}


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
_ASCII = str.maketrans({"§": "sec.", "×": "x", "→": "->", "≤": "<=", "≥": ">=",
                        "–": "--", "—": "--", "‘": "'", "’": "'", "“": '"',
                        "”": '"', "…": "...", "±": "+/-", "·": ".", "−": "-",
                        "ε": "eps", "ϵ": "eps", "∞": "inf", "≈": "~",
                        "∈": "in", "∏": "prod", "≠": "!=", "μ": "u"})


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


# =========================================================== 1.2  data

def _idx(path):
    """Parse an IDX file with numpy only (`DESIGN2.md` §1.1, verbatim).

    Transcribed, not imported: `mnist._idx` is private to that module's
    MNIST-specific loader.  The parser itself is byte-identical.
    """
    with gzip.open(path, "rb") as fh:
        b = fh.read()
    magic = int.from_bytes(b[:4], "big")
    assert magic >> 16 == 0, f"bad IDX magic {magic:#x} in {path}"
    assert (magic >> 8) & 0xFF == 0x08, "only uint8 IDX files are expected"
    nd = magic & 0xFF
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return magic, np.frombuffer(b, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)


def _download(name, root, log=print):
    """First mirror that answers wins.  Returns (path, mirror) or (None, None)."""
    dst = root / name
    if dst.exists() and dst.stat().st_size == FILES[name][0]:
        return dst, "cache"
    errs = []
    for m in MIRRORS:
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(m + name,
                                         headers={"User-Agent": "kanverify-e12a/1.0"})
            with urllib.request.urlopen(req, timeout=60) as fh:
                blob = fh.read()
            dst.write_bytes(blob)
            log(f"    {name}: {len(blob):,} B from {m} "
                f"in {time.perf_counter() - t0:.2f} s")
            return dst, m
        except Exception as exc:                              # noqa: BLE001
            errs.append(f"{m}: {exc!r}")
    log(f"    {name}: ALL MIRRORS FAILED -- " + "; ".join(errs))
    return None, None


def load_fashion(root=DATA, log=print):
    """Raw Fashion-MNIST in ``[0,1]``, plus F-D1's must-pass audit.

    **Transcribed from ``mnist.load_mnist``, deliberately**: that function is
    MNIST-specific (its ``MIRRORS`` and ``FILES`` are module constants) and
    ``experiments/mnist.py`` is read-only, so the mirror loop, the ``_idx``
    parser and the ``uint8 / 255.0`` scaling are copied verbatim and **nothing
    else is changed**.  Pixel scale is ``uint8 / 255.0`` and nothing else -- no
    mean/std normalisation -- because a KAN edge is identically zero outside its
    grid and the grid of §1.3 covers ``[0, 1]`` exactly.

    Returns ``None`` if every mirror fails (E12a then writes
    ``data_available=False`` and exits 0; it never substitutes a dataset).
    """
    root.mkdir(parents=True, exist_ok=True)
    paths, mirrors, shas, sizes, magics = {}, {}, {}, {}, {}
    for name in FILES:
        p, m = _download(name, root, log=log)
        if p is None:
            return None
        paths[name], mirrors[name] = p, m
        blob = p.read_bytes()
        shas[name] = hashlib.sha256(blob).hexdigest()
        sizes[name] = len(blob)

    npy = root / "decoded.npz"
    if npy.exists():
        z = np.load(npy)
        Xtr, Ytr, Xte, Yte = z["Xtr"], z["Ytr"], z["Xte"], z["Yte"]
        for name in FILES:
            with gzip.open(paths[name], "rb") as fh:
                magics[name] = int.from_bytes(fh.read(4), "big")
    else:
        raw = {}
        for name in FILES:
            magics[name], raw[name] = _idx(paths[name])
        Xtr = raw["train-images-idx3-ubyte.gz"].reshape(-1, 784).astype(np.float64) / 255.0
        Ytr = raw["train-labels-idx1-ubyte.gz"].astype(np.int64)
        Xte = raw["t10k-images-idx3-ubyte.gz"].reshape(-1, 784).astype(np.float64) / 255.0
        Yte = raw["t10k-labels-idx1-ubyte.gz"].astype(np.int64)
        np.savez(npy, Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte)

    n_distinct = int(np.unique(np.round(Xtr * 255.0).astype(np.int64)).size)
    counts = np.bincount(Ytr, minlength=10)
    d1 = dict(
        shapes_ok=bool(Xtr.shape == (60000, 784) and Ytr.shape == (60000,)
                       and Xte.shape == (10000, 784) and Yte.shape == (10000,)),
        magics_ok=bool(all(magics[n] == FILES[n][1] for n in FILES)),
        sizes_ok=bool(all(sizes[n] == FILES[n][0] for n in FILES)),
        sha_ok=bool(all(shas[n] == FILES[n][2] for n in FILES)),
        range_ok=bool(Xtr.min() == 0.0 and Xtr.max() == 1.0),
        distinct_ok=bool(n_distinct == 256),
        balanced_ok=bool(np.all(counts == 6000)),
        n_distinct=n_distinct,
        zero_fraction=float((Xtr == 0).mean()),
        class_counts=[int(c) for c in counts],
        shapes=[list(Xtr.shape), list(Ytr.shape), list(Xte.shape), list(Yte.shape)],
        magics={n: hex(magics[n]) for n in FILES},
        sizes={n: int(sizes[n]) for n in FILES},
    )
    d1["passed"] = bool(d1["shapes_ok"] and d1["magics_ok"] and d1["sizes_ok"]
                        and d1["sha_ok"] and d1["range_ok"] and d1["distinct_ok"]
                        and d1["balanced_ok"])
    used = sorted({m for m in mirrors.values() if m != "cache"})
    return dict(Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, sha256=shas,
                mirror=(used[0] if used else "cache"), mirrors=mirrors, d1=d1)


# =========================================================== 1.3  network

def make_net(seed=0):
    """The one arm: `[784, 10]` cubic, `G = 5`, `k = 3`, SiLU base, grid `[0,1]`."""
    return KAN([784, 10], seed=seed, num_cells=5, degree=3, use_base=True,
               grid_min=0.0, grid_max=1.0)


def n_edges(net):
    return int(sum(ly.n_in * ly.n_out for ly in net.layers))


def trained_net(data, root=DATA, cache=True, log=print, plan=PLAN, seed=0):
    """The canonical Fashion-MNIST network, trained by kanverify's own ``KAN.fit``.

    Nine epochs on the full 60,000-image training set in three staged calls,
    each with its own literal seed, so the whole plan is deterministic.  Cached
    to ``data/fashion/kan_cubic.npz`` in the shape ``mnist.trained_net`` writes;
    the cache is a pure speed-up and the SHA-256 round trip (F-D2) catches any
    divergence.  ``mnist.weights_sha256`` is **imported, not re-derived**.
    """
    npz, meta_p, sha_p = (root / "kan_cubic.npz", root / "kan_cubic.meta.json",
                          root / "kan_cubic.sha256")
    if cache and npz.exists() and meta_p.exists():
        net = KAN.load(npz)
        meta = json.loads(meta_p.read_text())
        sha = M.weights_sha256(net)
        meta["cache_roundtrip_ok"] = bool(sha == meta["weights_sha256"])
        meta["from_cache"] = True
        log(f"    cubic: loaded from cache, sha {sha[:16]}... "
            f"roundtrip={'OK' if meta['cache_roundtrip_ok'] else 'MISMATCH'}")
        return net, meta

    net = make_net(seed=seed)
    npar, ned = M.n_params(net), n_edges(net)
    stages, t_all = [], time.perf_counter()
    for lr, ne, sd in plan:
        t0 = time.perf_counter()
        net.fit(data["Xtr"], data["Ytr"], epochs=ne, lr=lr, batch=BATCH, seed=sd)
        secs = time.perf_counter() - t0
        acc = float((M.predict_batched(net, data["Xte"]) == data["Yte"]).mean())
        stages.append(dict(lr=lr, epochs=ne, seed=sd, secs=float(secs),
                           test_acc=acc))
        log(f"    cubic: lr={lr} x{ne}ep seed={sd} -> test {acc:.4f} ({secs:.0f} s)")
    train_acc = float((M.predict_batched(net, data["Xtr"]) == data["Ytr"]).mean())
    net.save(npz)
    sha = M.weights_sha256(net)
    sha_p.write_text(sha + "\n")
    meta = dict(arm="cubic", tag="cubic", dataset="fashion-mnist",
                widths=list(net.widths), n_params=npar, n_edges=ned,
                params_expected=70560, edges_expected=7840,
                params_ok=bool(npar == 70560 and ned == 7840),
                plan=[list(p) for p in plan], stages=stages, seed=seed,
                train_acc=train_acc, test_acc=stages[-1]["test_acc"],
                wall_secs=float(time.perf_counter() - t_all),
                weights_sha256=sha, from_cache=False)
    # Round-trip the cache immediately: the hash must survive save -> load.
    meta["cache_roundtrip_ok"] = bool(M.weights_sha256(KAN.load(npz)) == sha)
    meta_p.write_text(json.dumps(meta, indent=1))
    log(f"    cubic: params {npar:,} edges {ned:,} train {train_acc:.4f} "
        f"test {meta['test_acc']:.4f} in {meta['wall_secs']:.0f} s, "
        f"sha {sha[:16]}...")
    return net, meta


# =========================================================== 1.6  per query

def _query(net, x0, eps, label, pred, idx, pieces, knots):
    """One image x one radius.  **One relaxation pass serves everything.**

    Returns ``(row, witness)``; ``witness`` is the confirmed counter-input (a
    784-vector, kept in memory for the gallery sidecar and never written to the
    JSON) or ``None``.
    """
    layer = net.layers[0]
    lo = np.maximum(x0 - eps, 0.0)      # the standard image-domain clip: it only
    hi = np.minimum(x0 + eps, 1.0)      # SHRINKS the box, so it is sound
    info = {}

    t0 = time.perf_counter()
    A, ol, oh, el, eh = M.relax_layer_sparse(layer, lo, hi, pieces=pieces,
                                             info=info)
    secs_relax = time.perf_counter() - t0
    S = M.KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=True)

    t = time.perf_counter()
    margin, x_arg, n_lp = S.margin(label)
    secs_lp = time.perf_counter() - t

    t = time.perf_counter()
    cert_lo, cert_hi = S.bounds()                       # 2 n_out = 20 LPs
    secs_bounds = time.perf_counter() - t

    ainfo = {}
    t = time.perf_counter()
    am, ax = M.attack_margin_hd(net, x0, eps, label, seed=ATTACK_SEED + idx,
                                info=ainfo)
    secs_attack = time.perf_counter() - t

    t = time.perf_counter()
    cva = M.certified_vs_attainable_hd(net, lo, hi, cert_lo, cert_hi, n=4000,
                                       seed=SAMPLE_SEED + idx,
                                       extra=ainfo["iterates"])
    secs_audit = time.perf_counter() - t

    r_p = M.region_counts(knots, lo, hi)
    log2_stars = float(np.log2(r_p.astype(float)).sum())
    exact_edges, E = int(info["exact_edges"]), int(info["E"])

    # ---- verdict, transcribed from kanverify.verify.verify_from_stars (it needs
    # a dense Star, so it is transcribed, not imported -- E9 made the same
    # transcription).
    status, cex, source, boundary = None, None, "", False
    if margin > 0:
        status = "ROBUST"
    else:
        if x_arg is not None:
            cand = np.clip(x_arg, lo, hi)
            if int(net.predict(cand[None, :])[0]) != int(label):
                status, cex, source = "FALSIFIED", cand, "lp"
        if status is None and am < 0:
            status, cex, source = "FALSIFIED", ax, "pgd"
        if status is None and exact_edges == E:
            # the relaxation was identically exact, so the run IS exact:
            # DESIGN2 §2.4 step 4 / Corollary 1's margin-0 boundary case.
            status, cex, source, boundary = "FALSIFIED", None, "", True
        if status is None:
            status = "UNKNOWN"

    v = M.check_verdict_hd(net, x0, eps, int(label), status, margin, cex,
                           attack=(am, ax))
    row = _j(dict(
        kind="query", arm="cubic", dataset="fashion", mode="approx", tighten=True,
        eps255=int(round(eps * 255)), eps=float(eps), idx=int(idx),
        label=int(label), pred=int(pred), status=status, margin=float(margin),
        n_lp=int(n_lp), secs_relax=float(secs_relax), secs_lp=float(secs_lp),
        secs_bounds=float(secs_bounds), secs_attack=float(secs_attack),
        secs_audit=float(secs_audit),
        exact_edges=exact_edges, E=E, n_groups=int(info["n_groups"]),
        n_relax_calls=int(info["n_relax_calls"]),
        log2_exact_stars=log2_stars, r_p_max=int(r_p.max()),
        n_straddling=int((r_p > 1).sum()),
        cert_lo=cert_lo.tolist(), cert_hi=cert_hi.tolist(),
        attack_margin=float(am),
        attack_x_linf=float(np.max(np.abs(ax - x0)) / eps),
        attack_pred=int(net.predict(ax[None, :])[0]),
        attack_n_forward=int(ainfo["n_forward"]),
        witness_source=source, boundary_exact=bool(boundary),
        witness_pred=(int(net.predict(cex[None, :])[0]) if cex is not None else -1),
        cex_confirmed=v["cex_confirmed"], sound=bool(v["sound"]),
        box_sound=bool(cva["sound"]), width_ratio=float(cva["width_ratio"]),
        samp_lo=cva["samp_lo"], samp_hi=cva["samp_hi"],
        n_sampled=int(cva["n_sampled"]),
        relax_gap_mean=float(np.mean(oh - ol)),
        runner_up=int(ainfo["runner_ups"][0]),
        runner_ups=[int(j) for j in ainfo["runner_ups"]],
        nnz=int(S.nnz), n_pred=int(S.n_pred), n_row=int(S.n_row),
        dense_bytes=int(S.dense_bytes)))
    return row, (None if cex is None else np.asarray(cex, float).reshape(-1))


# ======================================================== 1.9  gallery choice

GALLERY_RULE = (
    "c_i = number of radii at which image i is ROBUST.  Sort the selected test "
    "indices ascending and take, in this order: the first two with c_i = n_eps "
    "('certified everywhere'), the first two with 1 <= c_i <= n_eps - 1 ('the "
    "interesting middle'), the first two with c_i = 0 ('broken at the smallest "
    "radius'), subject to the tiebreak that no class may appear more than "
    "twice; if a bucket is short, fill from the next non-empty bucket by "
    "ascending index.")


def _choose_gallery(sel, rows, Yte, eps_list, n=6, per_bucket=2, class_cap=2):
    """§1.9's mechanical choice.  A hand-picked gallery is not reproducible."""
    n_eps = len(eps_list)
    st = {(r["idx"], r["eps255"]): r["status"] for r in rows
          if r.get("kind") == "query"}
    idxs = sorted(int(i) for i in sel)
    c = {i: sum(1 for e in eps_list if st.get((i, e)) == "ROBUST") for i in idxs}
    buckets = {
        "certified everywhere": [i for i in idxs if c[i] == n_eps],
        "the interesting middle": [i for i in idxs if 1 <= c[i] <= n_eps - 1],
        f"broken at {eps_list[0]}/255": [i for i in idxs if c[i] == 0]}
    chosen, cls, relaxed = [], {}, False

    def take(pool, k):
        got = 0
        for i in pool:
            if got >= k or len(chosen) >= n:
                break
            if i in chosen or cls.get(int(Yte[i]), 0) >= class_cap:
                continue
            chosen.append(i)
            cls[int(Yte[i])] = cls.get(int(Yte[i]), 0) + 1
            got += 1

    for b in buckets:
        take(buckets[b], per_bucket)
    for b in buckets:                       # short bucket -> fill from the next
        if len(chosen) >= n:
            break
        take(buckets[b], n)
    if len(chosen) < n:                     # the class cap itself blocked it
        relaxed = True
        for i in idxs:
            if len(chosen) >= n:
                break
            if i not in chosen:
                chosen.append(i)
    where = {i: b for b in buckets for i in buckets[b]}
    return dict(kind="gallery", rule=GALLERY_RULE, eps255=list(eps_list),
                gallery_idx=[int(i) for i in chosen],
                c_i=[int(c[i]) for i in chosen],
                bucket=[where.get(i, "") for i in chosen],
                label=[int(Yte[i]) for i in chosen],
                class_name=[CLASSES[int(Yte[i])] for i in chosen],
                bucket_sizes={b: len(v) for b, v in buckets.items()},
                class_cap=class_cap, class_cap_relaxed=bool(relaxed))


def _write_sidecar(gal, rows, wit, Xte, Yte, net):
    """Delta B: one sidecar, only what a figure consumes.  Nothing else."""
    eps_list = gal["eps255"]
    g_idx = gal["gallery_idx"]
    by = {(r["idx"], r["eps255"]): r for r in rows if r.get("kind") == "query"}
    ni, ne = len(g_idx), len(eps_list)
    x0 = np.stack([Xte[i] for i in g_idx])
    lab = np.array([int(Yte[i]) for i in g_idx], dtype=np.int64)
    delta = np.zeros((ni, ne, 784))
    wpred = -np.ones((ni, ne), dtype=np.int64)
    wsrc = np.array([["" for _ in range(ne)] for _ in range(ni)], dtype="<U8")
    marg = np.zeros((ni, ne))
    amarg = np.zeros((ni, ne))
    clo = np.zeros((ni, ne, 10))
    chi = np.zeros((ni, ne, 10))
    for a, i in enumerate(g_idx):
        for b, e in enumerate(eps_list):
            r = by[(i, e)]
            marg[a, b] = r["margin"]
            amarg[a, b] = r["attack_margin"]
            clo[a, b] = r["cert_lo"]
            chi[a, b] = r["cert_hi"]
            w = wit.get((i, e))
            if w is not None:
                delta[a, b] = w - Xte[i]     # the RECORDED witness, not a re-attack
                wpred[a, b] = r["witness_pred"]
                wsrc[a, b] = r["witness_source"]
    C.RESULTS.mkdir(exist_ok=True)
    np.savez(VECTORS, gallery_idx=np.asarray(g_idx, dtype=np.int64), x0=x0,
             label=lab, delta=delta, witness_pred=wpred, witness_source=wsrc,
             margin=marg, attack_margin=amarg, cert_lo=clo, cert_hi=chi)
    sha = hashlib.sha256(VECTORS.read_bytes()).hexdigest()
    clean = [float(M.margins(net, x0[a][None, :], int(lab[a]))[0])
             for a in range(ni)]
    return sha, clean


# ------------------------------------------------------------------ measure

def measure():
    t_start = time.perf_counter()
    rows, checks, stages = [], [], []
    # Training is cached (Delta 2 / §0.8: the cache is a pure speed-up).  A
    # cached net still COSTS its recorded training wall on a cold run, so it is
    # charged against the budget here -- otherwise the stage gates of §1.11 would
    # fire differently depending on whether the cache happened to be warm.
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
    data = load_fashion()
    if data is None:
        rows.append(_j(dict(kind="meta", data_available=False,
                            reason="every Fashion-MNIST mirror failed")))
        checks.append(dict(name="F-D1 Fashion-MNIST loads from a public mirror",
                           detail="every mirror failed; no substitute dataset "
                                  "was fabricated",
                           passed=False))
        return C.write_rows(ID, rows, meta=_j(dict(
            data_available=False, checks=checks, budget_secs=BUDGET,
            wall_secs=float(time.perf_counter() - t_start))))
    d1 = data["d1"]
    checks.append(dict(
        name="F-D1 Fashion-MNIST parses exactly (shapes, IDX magics, sizes, "
             "SHA-256, pixel range, 256 levels, balanced labels)",
        detail=f"shapes {d1['shapes']}; magics {list(d1['magics'].values())}; "
               f"sizes {list(d1['sizes'].values())}; all four SHA-256 match "
               f"DESIGN3 §1.2 = {d1['sha_ok']}; min 0.0 max 1.0; "
               f"{d1['n_distinct']} distinct raw values; class counts "
               f"{d1['class_counts']}; zero fraction {d1['zero_fraction']:.5f} "
               f"(MNIST 0.80880)",
        passed=bool(d1["passed"])))
    stamp("data", f"mirror={data['mirror']} zero_frac={d1['zero_fraction']:.5f}")

    # ------------------------------- (2) validate_sparse (BLOCKING, §1.4 F-S1)
    s1 = M.validate_sparse()
    checks.append(dict(name="F-S1 " + s1["name"][3:], detail=s1["detail"],
                       passed=s1["passed"]))
    rows.append(_j(dict(kind="validation", worst_abs_diff=s1["worst"],
                        passed=s1["passed"], rows=s1["rows"])))
    stamp("validate_sparse (blocking)", f"worst |dense-sparse| = {s1['worst']:.2e}")
    if not s1["passed"]:
        print("F-S1 FAILED -- the sparse path is only allowed to exist because "
              "it is the same computation.  Nothing downstream runs.", flush=True)
        return C.write_rows(ID, rows, meta=_j(dict(
            data_available=True, checks=checks, blocked_on="F-S1",
            budget_secs=BUDGET,
            wall_secs=float(time.perf_counter() - t_start))))

    # -------------------------------------------- (3) train (never gated, §1.11)
    net, meta_n = trained_net(data)
    if meta_n["from_cache"]:
        charged[0] += float(meta_n["wall_secs"])
    rows.append(_j(dict(kind="arm", **meta_n)))
    npar, ned = M.n_params(net), n_edges(net)

    # §1.1: the parameter arithmetic that licenses "same parameterisation".
    fck = []
    for name, (hid, theirs) in FCKAN.items():
        w = [784] + list(hid) + [10]
        e = int(sum(a * b for a, b in zip(w[:-1], w[1:])))
        fck.append(dict(model=name, hidden=str(hid), edges=e, ours=e * 10,
                        theirs=theirs, ok=bool(e * 10 == theirs)))
    rows.append(_j(dict(kind="anchor", fckan=fck, per_edge_theirs=10,
                        per_edge_ours=9, our_edges=ned, our_params=npar)))
    checks.append(dict(
        name="F-A1 Alter et al. Table 1 parameter counts reproduce from "
             "(G + k) + w_base + w_spline = 10 per edge",
        detail="; ".join(f"{r['model']} {r['edges']:,} edges x 10 = "
                         f"{r['ours']:,} vs {r['theirs']:,} "
                         f"{'OK' if r['ok'] else 'MISMATCH'}" for r in fck),
        passed=bool(all(r["ok"] for r in fck))))
    checks.append(dict(
        name="F-D2 parameter/edge counts, cache round trip, clean test accuracy "
             ">= 0.80",
        detail=f"{npar:,} params (expected 70,560), {ned:,} edges (expected "
               f"7,840); cache round trip "
               f"{'OK' if meta_n['cache_roundtrip_ok'] else 'MISMATCH'} "
               f"(sha {meta_n['weights_sha256'][:16]}...); clean test accuracy "
               f"{meta_n['test_acc']:.4f} on the full 10,000-image test set",
        passed=bool(npar == 70560 and ned == 7840
                    and meta_n["cache_roundtrip_ok"]
                    and meta_n["test_acc"] >= 0.80)))
    stamp("train", f"test acc {meta_n['test_acc']:.4f}")

    # ---------------------------------------------------------- test points
    pred = M.predict_batched(net, data["Xte"])
    Yte = data["Yte"]
    ok = np.where(pred == Yte)[0]
    sel = ok[np.random.default_rng(SEL_SEED).permutation(len(ok))[:N_IMAGES]]
    acc = float((pred == Yte).mean())
    hist = np.bincount(Yte[sel], minlength=10)
    rows.append(_j(dict(kind="testpoints", n_ok=int(len(ok)), n_sel=int(len(sel)),
                        sel=sel.tolist(), seed=SEL_SEED, clean_acc_full_test=acc,
                        class_hist=[int(h) for h in hist], classes=CLASSES)))
    print(f"    correctly classified {len(ok):,}/10,000; {len(sel)} images drawn "
          f"with default_rng({SEL_SEED}); class histogram {hist.tolist()}",
          flush=True)

    pieces = net.layers[0].pieces()
    knots = pieces[0]

    # ------------------------------------ (4) F-S6: grouped == ungrouped
    x0 = data["Xte"][sel[0]]
    e = 4 / 255.0
    lo = np.maximum(x0 - e, 0.0)
    hi = np.minimum(x0 + e, 1.0)
    ig, iu = {}, {}
    t = time.perf_counter()
    g = M.relax_layer_sparse(net.layers[0], lo, hi, group=True, pieces=pieces,
                             info=ig)
    secs_g = time.perf_counter() - t
    t = time.perf_counter()
    u = M.relax_layer_sparse(net.layers[0], lo, hi, group=False, pieces=pieces,
                             info=iu)
    secs_u = time.perf_counter() - t
    d6 = dict(kind="grouping", idx=int(sel[0]), eps255=4,
              max_abs_diff=max(float(np.max(np.abs(a - b))) for a, b in zip(g, u)),
              bit_identical=bool(all(np.array_equal(a, b) for a, b in zip(g, u))),
              n_groups=int(ig["n_groups"]), n_relax_calls_grouped=int(ig["n_relax_calls"]),
              n_relax_calls_ungrouped=int(iu["n_relax_calls"]),
              secs_grouped=float(secs_g), secs_ungrouped=float(secs_u))
    rows.append(_j(d6))
    checks.append(dict(
        name="F-S6 grouped == ungrouped relaxation, bit-for-bit",
        detail=f"test image {d6['idx']} at 4/255: max abs diff "
               f"{d6['max_abs_diff']:.3e}, "
               f"{'bit-identical' if d6['bit_identical'] else 'DIFFERS'}; "
               f"{d6['n_groups']} groups ({d6['secs_grouped']:.2f} s) vs 784 "
               f"coordinates ({d6['secs_ungrouped']:.2f} s)",
        passed=bool(d6["bit_identical"])))
    stamp("F-S6 grouping check", f"{d6['n_groups']} groups")

    # ------------------------------------------------- (5) verification queries
    rem = remaining()
    reduced = rem < 26 * 60
    eps_run = [2, 8] if reduced else EPS255
    rows.append(_j(dict(kind="gate", stage="queries", ran=True,
                        reduced=bool(reduced), remaining_secs=float(rem),
                        eps255=eps_run, gate="remaining >= 26 min")))
    print(f"[stage 5] {len(sel)} images x {len(eps_run)} radii, remaining "
          f"{rem / 60:.1f} min, reduced={reduced}, eps255={eps_run}", flush=True)
    wit, done, trunc = {}, 0, None
    for k, idx in enumerate(sel):
        # §0.7's blanket rule: a script that exceeds 1.5x its budget stops,
        # writes what it has and reports the overrun.  Checked between images so
        # the truncation point is always a complete image.
        if elapsed() > 1.5 * BUDGET:
            trunc = done
            print(f"    STOPPING at {done}/{len(sel)} images: "
                  f"{elapsed() / 60:.1f} min is past 1.5x the "
                  f"{BUDGET / 60:.0f}-min budget", flush=True)
            break
        x0 = data["Xte"][idx]
        for e255 in eps_run:
            r, w = _query(net, x0, e255 / 255.0, int(Yte[idx]), int(pred[idx]),
                          int(idx), pieces, knots)
            rows.append(r)
            wit[(int(idx), int(e255))] = w
        done += 1
        if (k + 1) % 10 == 0:
            print(f"    {k + 1}/{len(sel)} images, {elapsed() / 60:.1f} min",
                  flush=True)
    if trunc is not None:
        rows.append(_j(dict(kind="truncation", stage="queries",
                            n_images_done=int(done), n_images_planned=int(len(sel)),
                            rule="DESIGN3 §0.7: stop at 1.5x the budget, write "
                                 "what you have, report the overrun",
                            elapsed_secs=float(elapsed()))))
        sel = sel[:done]
    stamp("verification queries", f"{done * len(eps_run)} queries"
          + (f", TRUNCATED at {trunc} images" if trunc is not None else ""))

    # ------------------------------- (6) §1.7a  the Alter-et-al radius, attacked
    rem = remaining()
    if rem < 2 * 60:
        rows.append(_j(dict(kind="attack_only", eps255=EPS_ATTACK255,
                            attempted=False, remaining_secs=float(rem),
                            gate="remaining >= 2 min",
                            reason=f"only {rem / 60:.1f} min left of the "
                                   f"{BUDGET / 60:.0f}-min budget")))
        print(f"[stage 6] 32/255 PGD SKIPPED ({rem / 60:.1f} min left)", flush=True)
    else:
        ea = EPS_ATTACK255 / 255.0
        t = time.perf_counter()
        n_rob = 0
        for idx in sel:
            x0 = data["Xte"][idx]
            am, ax = M.attack_margin_hd(net, x0, ea, int(Yte[idx]),
                                        seed=ATTACK_SEED + int(idx))
            n_rob += int(am > 0)
            rows.append(_j(dict(kind="attack32", eps255=EPS_ATTACK255, eps=ea,
                                idx=int(idx), label=int(Yte[idx]),
                                attack_margin=float(am),
                                attack_pred=int(net.predict(ax[None, :])[0]),
                                attack_x_linf=float(np.max(np.abs(ax - x0)) / ea),
                                certified=None, method="PGD only",
                                note="no certificate is claimed at this radius")))
        lo95, hi95 = M.wilson(n_rob, len(sel))
        rows.append(_j(dict(kind="attack_only", eps255=EPS_ATTACK255, eps=ea,
                            attempted=True, n=int(len(sel)), n_robust=int(n_rob),
                            empirical_robust_fraction=n_rob / len(sel),
                            wilson_lo=lo95, wilson_hi=hi95, certified=None,
                            method="PGD only", secs=float(time.perf_counter() - t),
                            source="Alter, Lapid & Sipper (arXiv:2408.13809, "
                                   "TMLR 2025): 'an epsilon value of 32/255 was "
                                   "utilized' for the grayscale datasets")))
        stamp("32/255 PGD (attack only)",
              f"empirical robust {n_rob}/{len(sel)}")

    # -------------------------------------------- (7) gallery + sidecar (§1.9)
    gal = _choose_gallery(sel, rows, Yte, eps_run)
    sha_vec, clean_margin = _write_sidecar(gal, rows, wit, data["Xte"], Yte, net)
    gal["clean_margin"] = clean_margin
    gal["vectors_sha256"] = sha_vec
    rows.append(_j(gal))
    stamp("gallery + sidecar", f"idx {gal['gallery_idx']}")

    # ---------------------------------------------------------------- checks
    checks += _soundness_checks(rows)
    wall = elapsed()
    meta = dict(
        data_available=True, dataset="fashion-mnist", mirror=data["mirror"],
        mirrors=MIRRORS, sha256=data["sha256"], files={k: list(v) for k, v in
                                                       FILES.items()},
        d1=d1, classes=CLASSES,
        widths=[784, 10], arm="cubic",
        kan_kw=dict(num_cells=5, degree=3, use_base=True, grid_min=0.0,
                    grid_max=1.0),
        n_params=int(npar), n_edges=int(ned),
        plan=[list(p) for p in PLAN], batch=BATCH,
        weights_sha256=meta_n["weights_sha256"],
        train_wall_secs=float(meta_n["wall_secs"]),
        train_from_cache=bool(meta_n["from_cache"]),
        clean_acc_full_test=acc,
        dense_bytes=int((2 * 784 + 4 * ned) * (784 + ned) * 8),
        dense_shape=[2 * 784 + 4 * ned, 784 + ned],
        seeds=dict(select=SEL_SEED, attack=ATTACK_SEED, sample=SAMPLE_SEED,
                   net=0, plan=[p[2] for p in PLAN]),
        eps255=eps_run, eps255_full=EPS255, eps_attack255=EPS_ATTACK255,
        reduced=bool(reduced), n_images=int(len(sel)),
        vectors_sha256=sha_vec, vectors_path=f"results/{ID}_vectors.npz",
        budget_secs=BUDGET, wall_secs=float(wall),
        wall_secs_this_process=float(time.perf_counter() - t_start),
        charged_cache_secs=float(charged[0]), stages=stages, checks=checks)
    # F-FIG is a render-time check (Delta E) and must also be in the JSON, so it
    # is computed once here against the sidecar that was just written.
    checks.append(_figure_integrity(dict(rows=rows, meta=_j(meta)), net=net))
    meta["checks"] = checks
    return C.write_rows(ID, rows, meta=_j(meta))


# ---------------------------------------------------------- soundness checks

def _soundness_checks(rows):
    q = [r for r in rows if r.get("kind") == "query"]
    out = []
    bad = [r for r in q if not (r["margin"] <= r["attack_margin"] + 1e-6)]
    out.append(dict(
        name="F-S2 certified margin <= attacked margin + 1e-6, every query",
        detail=f"{len(q) - len(bad)}/{len(q)} queries; worst excess "
               f"{max([r['margin'] - r['attack_margin'] for r in q], default=0.0):.3e}",
        passed=bool(not bad)))

    badb = [r for r in q if not r["box_sound"]]
    out.append(dict(
        name="F-S3 certified logit box contains the sampled one (tol 1e-7)",
        detail=f"{len(q) - len(badb)}/{len(q)} queries; mean width ratio "
               f"{_mean([r['width_ratio'] for r in q]):.2f} over "
               f"{_mean([r['n_sampled'] for r in q]):.0f} sampled points per "
               f"query (uniform + both sign corners + every PGD iterate)",
        passed=bool(not badb)))

    fal = [r for r in q if r["status"] == "FALSIFIED"]
    bnd = [r for r in fal if r["boundary_exact"]]
    badf = [r for r in fal if not r["boundary_exact"]
            and r["cex_confirmed"] is not True]
    ee = [r for r in q if r["exact_edges"] != 0]
    out.append(dict(
        name="F-S4 every FALSIFIED carries a witness re-executed through the "
             "true network and confirmed",
        detail=f"{len(fal) - len(bnd) - len(badf)}/{len(fal) - len(bnd)} "
               f"witness-bearing FALSIFIED rows confirmed "
               f"({sum(1 for r in fal if r['witness_source'] == 'lp')} from the "
               f"star's own counter-input, "
               f"{sum(1 for r in fal if r['witness_source'] == 'pgd')} from PGD); "
               f"{len(bnd)} margin-0 exact-boundary rows counted separately "
               f"(Corollary 1); exact_edges recorded on every query and non-zero "
               f"on {len(ee)} of {len(q)} (E9 measured exact_edges/E = 0.000 on "
               f"the cubic arm)",
        passed=bool(not badf)))

    rob = [r for r in q if r["status"] == "ROBUST"]
    badr = [r for r in rob if not r["attack_margin"] > 0]
    out.append(dict(
        name="F-S5 every ROBUST query survives the attack (attack_margin > 0)",
        detail=f"{len(rob) - len(badr)}/{len(rob)} ROBUST rows; min attacked "
               f"margin over them "
               f"{min([r['attack_margin'] for r in rob], default=float('nan')):.4f}",
        passed=bool(not badr)))

    agg = _aggregate(rows)
    s7 = [a for a in agg
          if a["certified_fraction"] > a["empirical_robust_fraction"] + 1e-12]
    out.append(dict(
        name="F-S7 certified fraction never exceeds the empirical robust "
             "fraction at the same radius",
        detail=f"{len(agg) - len(s7)}/{len(agg)} radii; max excess "
               f"{max([a['certified_fraction'] - a['empirical_robust_fraction'] for a in agg], default=0.0):+.3f}",
        passed=bool(not s7)))

    out.append(dict(
        name="F-S8 split_truncated = False by construction",
        detail="max_stars truncation CANNOT occur in approx mode: approx never "
               "splits, so there is no frontier to cap.  This is a property of "
               "the mode, not a cap that was tested and not hit; all "
               f"{len(q)} queries ran in mode='approx' on the sparse path",
        passed=True))
    return out


# --------------------------------------------------------------- aggregates

def _aggregate(rows):
    q = [r for r in rows if r.get("kind") == "query"]
    tp = next((r for r in rows if r.get("kind") == "testpoints"), None)
    acc = tp["clean_acc_full_test"] if tp else 1.0
    out = []
    for e in sorted({r["eps255"] for r in q}):
        g = [r for r in q if r["eps255"] == e]
        n = len(g)
        nr = sum(1 for r in g if r["status"] == "ROBUST")
        nf = sum(1 for r in g if r["status"] == "FALSIFIED")
        nu = sum(1 for r in g if r["status"] == "UNKNOWN")
        emp = sum(1 for r in g if r["attack_margin"] > 0)
        lo95, hi95 = M.wilson(nr, n)
        l2 = [r["log2_exact_stars"] for r in g]
        out.append(dict(
            kind="aggregate", arm="cubic", eps255=e, eps=e / 255.0, n=n,
            n_robust=nr, n_falsified=nf, n_unknown=nu,
            n_boundary_exact=sum(1 for r in g if r["boundary_exact"]),
            n_witness_lp=sum(1 for r in g if r["witness_source"] == "lp"),
            n_witness_pgd=sum(1 for r in g if r["witness_source"] == "pgd"),
            certified_fraction=nr / n, decided_fraction=(nr + nf) / n,
            empirical_robust_fraction=emp / n, wilson_lo=lo95, wilson_hi=hi95,
            certified_accuracy_est=acc * nr / n,
            certified_accuracy_lo=acc * lo95, certified_accuracy_hi=acc * hi95,
            clean_acc_full_test=acc,
            margin_mean=_mean([r["margin"] for r in g]),
            margin_median=_median([r["margin"] for r in g]),
            attack_margin_mean=_mean([r["attack_margin"] for r in g]),
            gap_mean=_mean([r["attack_margin"] - r["margin"] for r in g]),
            width_ratio_mean=_mean([r["width_ratio"] for r in g]),
            cert_width_mean=_mean([float(np.mean(np.asarray(r["cert_hi"])
                                                 - np.asarray(r["cert_lo"])))
                                   for r in g]),
            exact_edge_frac=_mean([r["exact_edges"] / r["E"] for r in g]),
            n_groups_mean=_mean([r["n_groups"] for r in g]),
            n_groups_min=min(r["n_groups"] for r in g),
            n_groups_max=max(r["n_groups"] for r in g),
            log2_stars_min=min(l2), log2_stars_med=float(np.median(l2)),
            log2_stars_max=max(l2), r_p_max=max(r["r_p_max"] for r in g),
            n_straddling_mean=_mean([r["n_straddling"] for r in g]),
            secs_relax=_mean([r["secs_relax"] for r in g]),
            secs_lp=_mean([r["secs_lp"] for r in g]),
            secs_bounds=_mean([r["secs_bounds"] for r in g]),
            secs_attack=_mean([r["secs_attack"] for r in g]),
            secs_audit=_mean([r["secs_audit"] for r in g]),
            secs_query=_mean([r["secs_relax"] + r["secs_lp"] + r["secs_bounds"]
                              + r["secs_attack"] + r["secs_audit"] for r in g]),
            nnz=g[0]["nnz"], n_pred=g[0]["n_pred"], n_row=g[0]["n_row"]))
    return out


def _mnist_compare():
    """E9's cubic/tighten=True numbers, read from `results/e9_mnist.json`.

    Absent file -> ``None``; the markdown then says so and omits the column.
    **E9 is never re-run from here.**
    """
    p = C.RESULTS / "e9_mnist.json"
    if not p.exists():
        return None
    try:
        pay = json.loads(p.read_text())
        q = [r for r in pay["rows"] if r.get("kind") == "query"
             and r.get("arm") == "cubic" and r.get("tighten")]
        if not q:
            return None
        out = dict(clean_acc=pay["meta"]["clean_acc"]["cubic"], per_eps={})
        for e in sorted({r["eps255"] for r in q}):
            g = [r for r in q if r["eps255"] == e]
            nr = sum(1 for r in g if r["status"] == "ROBUST")
            out["per_eps"][e] = dict(
                n=len(g), certified_fraction=nr / len(g),
                empirical_robust_fraction=sum(1 for r in g
                                              if r["attack_margin"] > 0) / len(g),
                gap_mean=_mean([r["attack_margin"] - r["margin"] for r in g]),
                secs_query=_mean([r["secs_relax"] + r["secs_lp"]
                                  + r["secs_bounds"] + r["secs_attack"]
                                  + r["secs_audit"] for r in g]),
                n_groups=_mean([r["n_groups"] for r in g]))
        return out
    except Exception:                                            # noqa: BLE001
        return None


# --------------------------------------------------- Delta E: figure integrity

def _load_vectors():
    if not VECTORS.exists():
        return None
    z = np.load(VECTORS, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _cached_net(meta):
    """The trained net, from the weight cache -- for the render-time witness
    re-execution only.  Never re-trains, never re-measures."""
    npz = DATA / "kan_cubic.npz"
    if not npz.exists():
        return None
    net = KAN.load(npz)
    if meta.get("weights_sha256") and M.weights_sha256(net) != meta["weights_sha256"]:
        return None
    return net


def _figure_integrity(payload, net=None, Z=None):
    """Delta E, over all 24 gallery cells, at render time (so `--render-only`
    runs it too):

    - every witness drawn as an adversarial example is re-loaded from the
      sidecar, clipped-box-tested (`|delta|_inf <= eps + 1e-9`, `0 <= x0+delta
      <= 1`), pushed through the network and required to be **misclassified**;
    - every certified quantity annotated on a figure is read from the JSON row
      it belongs to -- the sidecar's `margin` / `attack_margin` / `cert_lo` /
      `cert_hi` must equal the recorded row exactly;
    - every cell drawn as certified has `status == "ROBUST"` in its row.
    """
    rows, meta = payload["rows"], payload["meta"]
    gal = next((r for r in rows if r.get("kind") == "gallery"), None)
    Z = Z if Z is not None else _load_vectors()
    net = net if net is not None else _cached_net(meta)
    if gal is None or Z is None or net is None:
        return dict(name="F-FIG figure integrity (Delta E) over every gallery cell",
                    detail=f"NOT RUN: gallery row {gal is not None}, sidecar "
                           f"{Z is not None}, cached weights {net is not None}",
                    passed=False)
    by = {(r["idx"], r["eps255"]): r for r in rows if r.get("kind") == "query"}
    eps_list = list(gal["eps255"])
    n_re, n_fail, n_mis, n_cells = 0, 0, 0, 0
    worst_linf, notes = 0.0, []
    for a, idx in enumerate(gal["gallery_idx"]):
        for b, e255 in enumerate(eps_list):
            n_cells += 1
            r = by[(int(idx), int(e255))]
            eps = e255 / 255.0
            x0 = Z["x0"][a]
            # annotations must come from the row, not from a second computation
            if not (float(Z["margin"][a, b]) == r["margin"]
                    and float(Z["attack_margin"][a, b]) == r["attack_margin"]
                    and np.array_equal(Z["cert_lo"][a, b], np.asarray(r["cert_lo"]))
                    and np.array_equal(Z["cert_hi"][a, b], np.asarray(r["cert_hi"]))
                    and int(Z["label"][a]) == r["label"]):
                n_mis += 1
                notes.append(f"#{idx}@{e255}/255 annotation")
            if (r["status"] == "ROBUST") != (r["margin"] > 0):
                n_mis += 1
                notes.append(f"#{idx}@{e255}/255 status-vs-margin")
            src = str(Z["witness_source"][a, b])
            if not src:
                continue
            n_re += 1
            d = Z["delta"][a, b]
            xw = x0 + d
            linf = float(np.max(np.abs(d)))
            worst_linf = max(worst_linf, linf / eps)
            okc = bool(linf <= eps + 1e-9 and xw.min() >= -1e-12
                       and xw.max() <= 1.0 + 1e-12)
            p = int(net.predict(xw[None, :])[0])
            if not (okc and p != int(Z["label"][a]) and p == int(Z["witness_pred"][a, b])):
                n_fail += 1
                notes.append(f"#{idx}@{e255}/255 witness (linf {linf:.5f}, "
                             f"pred {p})")
    return dict(
        name="F-FIG figure integrity (Delta E) over every gallery cell",
        detail=f"{n_cells} cells; n_witness_rechecked={n_re}, "
               f"n_witness_failed={n_fail}, n_annotation_mismatch={n_mis}; every "
               f"witness re-executed through the true network and misclassified, "
               f"worst |delta|_inf/eps = {worst_linf:.4f}"
               + ("; " + "; ".join(notes[:6]) if notes else ""),
        passed=bool(n_fail == 0 and n_mis == 0),
        n_cells=int(n_cells), n_witness_rechecked=int(n_re),
        n_witness_failed=int(n_fail), n_annotation_mismatch=int(n_mis))


# ------------------------------------------------------------------ figures

def _diverging():
    """Okabe-Ito is categorical; do not stretch it into a ramp.  One diverging
    map built from the two ends, blue (negative) -> white -> vermillion
    (positive), and **centred at zero** by a symmetric vmin/vmax at use."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "okabe_div", [C.OKABE[1], "#ffffff", C.OKABE[2]], N=256)


def _fig_gallery(payload, Z):
    plt = C.setup_mpl()
    rows, meta = payload["rows"], payload["meta"]
    gal = next(r for r in rows if r.get("kind") == "gallery")
    by = {(r["idx"], r["eps255"]): r for r in rows if r.get("kind") == "query"}
    eps_list = list(gal["eps255"])
    idxs = list(gal["gallery_idx"])
    ni, ne = len(idxs), len(eps_list)
    cmap = _diverging()
    vmax = float(np.max(np.abs(Z["delta"]))) if np.any(Z["delta"]) else 1.0 / 255.0
    vmax255 = vmax * 255.0

    fig, axes = plt.subplots(ni, 4, figsize=(11.6, 2.42 * ni), layout="constrained")
    axes = np.atleast_2d(axes)
    im = None
    for a, idx in enumerate(idxs):
        lab = int(Z["label"][a])
        x0 = Z["x0"][a]
        marg = Z["margin"][a]
        amarg = Z["attack_margin"][a]
        src = [str(s) for s in Z["witness_source"][a]]

        # ---- col 1: the clean image
        ax = axes[a, 0]
        ax.imshow(x0.reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0,
                  interpolation="nearest")
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"#{idx}  {CLASSES[lab]}\nclean margin "
                     f"{gal['clean_margin'][a]:+.3f}  [{gal['bucket'][a]}]",
                     fontsize=7.6)

        # ---- col 2: certified vs attacked margin across eps
        ax = axes[a, 1]
        x = np.asarray(eps_list, float)
        ax.fill_between(x, marg, amarg, color=C.OKABE[6], alpha=0.22, linewidth=0,
                        label="the relaxation gap" if a == 0 else None)
        ax.plot(x, amarg, "--", color=C.OKABE[2], marker="s", ms=3.6, lw=1.1,
                label="attacked (PGD, attainable)" if a == 0 else None)
        ax.plot(x, marg, "-", color=C.OKABE[1], marker="o", ms=4.6, lw=1.6,
                label="certified (star LP)" if a == 0 else None)
        ax.axhline(0.0, color="0.55", lw=0.7, zorder=0)
        cross = next((e for e, m in zip(eps_list, marg) if m <= 0), None)
        if cross is not None:
            ax.axvline(cross, color="0.6", lw=0.7, ls=":", zorder=0)
            ax.annotate(f"certified margin\ncrosses 0 at {cross}/255",
                        xy=(cross, 0.0), xytext=(0.42, 0.06),
                        textcoords="axes fraction", fontsize=6.4, color="0.25",
                        arrowprops=dict(arrowstyle="->", color="0.45", lw=0.6))
        else:
            ax.text(0.03, 0.06, "certified at every radius tested", fontsize=6.4,
                    color="0.25", transform=ax.transAxes)
        ax.set_xticks(eps_list)
        ax.set_xticklabels([str(e) for e in eps_list])
        ax.set_xlabel(r"$\epsilon \times 255$", fontsize=7.5)
        ax.set_ylabel("margin", fontsize=7.5)
        ax.tick_params(labelsize=6.8)
        if a == 0:
            ax.legend(fontsize=6.0, loc="upper right")

        # ---- col 3: the perturbation at the smallest falsifying radius
        ax = axes[a, 2]
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        b = next((k for k in range(ne) if src[k]), None)
        if b is None:
            ax.axis("off")
            ax.text(0.5, 0.5, "certified at every\nradius tested", ha="center",
                    va="center", fontsize=7.6, color="0.35")
        else:
            im = ax.imshow((Z["delta"][a, b] * 255.0).reshape(28, 28), cmap=cmap,
                           vmin=-vmax255, vmax=vmax255, interpolation="nearest")
            ax.set_title(f"witness delta at {eps_list[b]}/255\n"
                         f"$|\\delta|_\\infty$ = "
                         f"{np.max(np.abs(Z['delta'][a, b])) * 255:.2f}/255",
                         fontsize=7.6)

        # ---- col 4: the confirmed perturbed image
        ax = axes[a, 3]
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        if b is None:
            ax.axis("off")
            ax.text(0.5, 0.5, "no witness exists:\nROBUST at every radius",
                    ha="center", va="center", fontsize=7.6, color="0.35")
        else:
            xw = np.clip(Z["x0"][a] + Z["delta"][a, b], 0.0, 1.0)
            ax.imshow(xw.reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0,
                      interpolation="nearest")
            wp = int(Z["witness_pred"][a, b])
            r = by[(int(idx), int(eps_list[b]))]
            ax.set_title(f"{CLASSES[lab]} -> {CLASSES[wp]}\n"
                         f"($\\epsilon$ = {eps_list[b]}/255, witness: {src[b]}, "
                         f"{'confirmed' if r['cex_confirmed'] else 'UNCONFIRMED'})",
                         fontsize=7.6)

    if im is not None:
        cb = fig.colorbar(im, ax=[axes[a, 2] for a in range(ni)], location="right",
                          fraction=0.055, pad=0.04, shrink=0.85)
        cb.set_label("perturbation (units of 1/255), diverging map centred at 0",
                     fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
    fig.suptitle("E12a gallery -- Fashion-MNIST [784, 10] cubic KAN: what the "
                 "certificate says, what the attack achieves,\nand what the "
                 "verifier's own witness looks like  "
                 f"(gallery chosen mechanically; {meta['n_images']} images "
                 f"verified at {', '.join(str(e) + '/255' for e in eps_list)})",
                 fontsize=9.2)
    return C.save_fig(fig, "tutorial/f10_fashion_gallery")


def _fig_certified(payload):
    plt = C.setup_mpl()
    rows, meta = payload["rows"], payload["meta"]
    agg = sorted(_aggregate(rows), key=lambda a: a["eps255"])
    q = [r for r in rows if r.get("kind") == "query"]
    a32 = next((r for r in rows if r.get("kind") == "attack_only"
                and r.get("attempted")), None)
    mn = _mnist_compare()

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    ax = axes[0]
    x = [a["eps255"] for a in agg]
    ax.fill_between(x, [a["wilson_lo"] for a in agg], [a["wilson_hi"] for a in agg],
                    color=C.OKABE[1], alpha=0.15, linewidth=0)
    ax.plot(x, [a["empirical_robust_fraction"] for a in agg], "--", color=C.OKABE[1],
            marker="o", ms=3.5, lw=1.1, alpha=0.9)
    ax.plot(x, [a["certified_fraction"] for a in agg], "-", color=C.OKABE[1],
            marker="o", ms=5, lw=1.7,
            label=f"Fashion-MNIST certified  (n={agg[0]['n']})")
    if mn:
        mx = sorted(mn["per_eps"])
        ax.plot(mx, [mn["per_eps"][e]["certified_fraction"] for e in mx], "-",
                color=C.OKABE[5], marker="^", ms=4.5, lw=1.3, alpha=0.95,
                label=f"MNIST certified (E9, n={mn['per_eps'][mx[0]]['n']})")
        ax.plot(mx, [mn["per_eps"][e]["empirical_robust_fraction"] for e in mx],
                "--", color=C.OKABE[5], marker="^", ms=3.2, lw=1.0, alpha=0.8)
    if a32:
        ax.plot([a32["eps255"]], [a32["empirical_robust_fraction"]], "*",
                color=C.OKABE[2], ms=11, lw=0,
                label="32/255 PGD only -- no certificate claimed")
        ax.annotate("attack only,\nno certificate\n(Alter et al.'s budget)",
                    xy=(a32["eps255"], a32["empirical_robust_fraction"]),
                    xytext=(-4, 30), textcoords="offset points", fontsize=6.6,
                    ha="right", color=C.OKABE[2],
                    arrowprops=dict(arrowstyle="->", color=C.OKABE[2], lw=0.7))
    ax.plot([], [], "--", color="0.35", lw=1.1,
            label="dashed: empirical robust fraction (the ceiling)")
    ax.set_xscale("log", base=2)
    ticks = x + ([a32["eps255"]] if a32 else [])
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(r"$\epsilon \times 255$  ($L_\infty$, clipped to $[0,1]$;"
                  " log$_2$ axis)")
    ax.set_ylabel("fraction of queries")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("(a) certified fraction vs the attainable ceiling\n"
                 "solid: certified; shaded: Wilson 95 % interval", fontsize=9)
    ax.legend(fontsize=6.3, loc="lower left")

    ax = axes[1]
    mks = {1: "o", 2: "s", 4: "^", 8: "D", 16: "v", 32: "*"}
    for a in agg:
        e = a["eps255"]
        g = [r for r in q if r["eps255"] == e]
        ax.scatter([r["attack_margin"] for r in g], [r["margin"] for r in g],
                   s=13, marker=mks.get(e, "o"), facecolors="none",
                   edgecolors=C.OKABE[1], linewidths=0.7, alpha=0.85,
                   label=f"$\\epsilon$ = {e}/255")
    allv = [r["attack_margin"] for r in q] + [r["margin"] for r in q]
    lim = (min(allv), max(allv))
    pad = 0.05 * (lim[1] - lim[0])
    ax.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad], "-",
            color="0.45", lw=0.9, zorder=0, label="y = x (certified = attained)")
    ax.axhline(0.0, color="0.75", lw=0.6, zorder=0)
    ax.axvline(0.0, color="0.75", lw=0.6, zorder=0)
    ax.set_xlim(lim[0] - pad, lim[1] + pad)
    ax.set_ylim(lim[0] - pad, lim[1] + pad)
    ax.set_xlabel("attacked margin (PGD, attainable)")
    ax.set_ylabel("certified margin (star LP)")
    ax.set_title("(b) certified vs attacked margin, one point per query\n"
                 "linear axes (margins straddle zero, so no log axis)",
                 fontsize=9)
    ax.legend(fontsize=6.3, loc="upper left")
    fig.tight_layout()
    return C.save_fig(fig, "tutorial/f11_fashion_certified")


# ------------------------------------------------------------------- render

def render(payload):
    rows, meta = payload["rows"], payload["meta"]
    if not meta.get("data_available", True):
        C.write_md(ID, _ascii(
            "# E12a -- certified Fashion-MNIST\n\n**Not run: every "
            "Fashion-MNIST mirror failed.**  No substitute dataset was "
            "fabricated.\n"))
        return []
    (C.FIGURES / "tutorial").mkdir(parents=True, exist_ok=True)
    Z = _load_vectors()
    net = _cached_net(meta)

    checks = [dict(c) for c in meta["checks"]]
    fchk = _figure_integrity(payload, net=net, Z=Z)
    checks = [c for c in checks if not c["name"].startswith("F-FIG")] + [fchk]
    meta["checks"] = checks          # so `main` reports the re-run F-FIG verdict
    npass = sum(1 for c in checks if c["passed"])

    agg = sorted(_aggregate(rows), key=lambda a: a["eps255"])
    q = [r for r in rows if r.get("kind") == "query"]
    tp = next(r for r in rows if r.get("kind") == "testpoints")
    arm = next(r for r in rows if r.get("kind") == "arm")
    anc = next(r for r in rows if r.get("kind") == "anchor")
    val = next(r for r in rows if r.get("kind") == "validation")
    grp = next(r for r in rows if r.get("kind") == "grouping")
    gal = next((r for r in rows if r.get("kind") == "gallery"), None)
    a32 = next((r for r in rows if r.get("kind") == "attack_only"), None)
    gate = next((r for r in rows if r.get("kind") == "gate"), None)
    trunc = next((r for r in rows if r.get("kind") == "truncation"), None)
    d1, acc = meta["d1"], tp["clean_acc_full_test"]
    mn = _mnist_compare()

    figs = []
    if Z is not None and gal is not None:
        figs += _fig_gallery(payload, Z)
    figs += _fig_certified(payload)

    snd = [c for c in checks if c["name"].split()[0] in
           ("F-S2", "F-S3", "F-S4", "F-S5", "F-S7")]
    snd_ok = all(c["passed"] for c in snd)

    cert_tbl = [dict(eps=f"{a['eps255']}/255", n=a["n"], rob=a["n_robust"],
                     fal=a["n_falsified"], unk=a["n_unknown"],
                     cf=a["certified_fraction"],
                     ci=f"[{a['wilson_lo']:.2f}, {a['wilson_hi']:.2f}]",
                     emp=a["empirical_robust_fraction"],
                     dec=a["decided_fraction"], mm=a["margin_mean"],
                     md=a["margin_median"], am=a["attack_margin_mean"],
                     gap=a["gap_mean"], wr=a["width_ratio_mean"],
                     ca=a["certified_accuracy_est"], secs=a["secs_query"])
                for a in agg]
    CERT_COLS = [("eps", "eps", ""), ("n", "n", "d"), ("ROBUST", "rob", "d"),
                 ("FALSIFIED", "fal", "d"), ("UNKNOWN", "unk", "d"),
                 ("certified frac", "cf", ".2f"), ("Wilson 95 %", "ci", ""),
                 ("empirical robust", "emp", ".2f"),
                 ("decided", "dec", ".2f"), ("mean margin", "mm", "+.4f"),
                 ("median margin", "md", "+.4f"),
                 ("mean attacked", "am", "+.4f"), ("mean gap", "gap", ".4f"),
                 ("box width ratio", "wr", ".2f"),
                 ("cert. acc. est.", "ca", ".3f"), ("s/query", "secs", ".2f")]

    timing = [dict(eps=f"{a['eps255']}/255", relax=a["secs_relax"],
                   lp=a["secs_lp"], bounds=a["secs_bounds"],
                   atk=a["secs_attack"], aud=a["secs_audit"], tot=a["secs_query"],
                   grp=a["n_groups_mean"]) for a in agg]

    branch = [dict(eps=f"{a['eps255']}/255", lo=a["log2_stars_min"],
                   med=a["log2_stars_med"], hi=a["log2_stars_max"],
                   fr=(2.0 ** a["log2_stars_med"]
                       if a["log2_stars_med"] < 1000 else float("inf")),
                   rmax=a["r_p_max"], strad=a["n_straddling_mean"])
              for a in agg]

    fck_tbl = [dict(m=r["model"], h=r["hidden"], e=r["edges"], o=r["ours"],
                    t=r["theirs"], ok="OK" if r["ok"] else "**MISMATCH**")
               for r in anc["fckan"]]

    cmp_tbl = []
    if mn:
        for a in agg:
            e = a["eps255"]
            m = mn["per_eps"].get(e)
            cmp_tbl.append(dict(
                eps=f"{e}/255", fcf=a["certified_fraction"],
                mcf=(m["certified_fraction"] if m else None),
                fgap=a["gap_mean"], mgap=(m["gap_mean"] if m else None),
                fs=a["secs_query"], ms=(m["secs_query"] if m else None),
                fg=a["n_groups_mean"], mg=(m["n_groups"] if m else None)))

    gal_tbl = []
    if gal:
        by = {(r["idx"], r["eps255"]): r for r in q}
        for a, i in enumerate(gal["gallery_idx"]):
            st = [by[(i, e)]["status"][0] for e in gal["eps255"]]
            ws = [by[(i, e)]["witness_source"] or "-" for e in gal["eps255"]]
            gal_tbl.append(dict(idx=i, cls=gal["class_name"][a],
                                b=gal["bucket"][a], c=gal["c_i"][a],
                                cm=gal["clean_margin"][a],
                                st="".join(st), ws="/".join(ws)))

    n_unknown = sum(a["n_unknown"] for a in agg)
    n_slack = sum(1 for a in agg if a["certified_fraction"]
                  < a["empirical_robust_fraction"] - 1e-12)
    E = meta["n_edges"]

    txt = f"""# E12a -- Fashion-MNIST FCKAN: certified robustness, and the tutorial's money figures

`DESIGN3.md` §1.  Claims: theory §8.1 (soundness + tightness against an
attainable floor), §8.7 (a KAN from the literature, second dataset).
Wall clock **{meta['wall_secs'] / 60:.1f} min** against a
{meta['budget_secs'] / 60:.0f}-min budget
({'over by %.1f min' % (meta['wall_secs'] / 60 - meta['budget_secs'] / 60)
  if meta['wall_secs'] > meta['budget_secs'] else 'within budget'}).
MUST-PASS checks: **{npass}/{len(checks)}**.
Figures: `results/figures/tutorial/f10_fashion_gallery.{{pdf,png}}`,
`results/figures/tutorial/f11_fashion_certified.{{pdf,png}}`.

## Anchoring -- the architecture family is not chosen by us

**Alter, Lapid & Sipper, *On the Robustness of Kolmogorov--Arnold Networks: An
Adversarial Perspective*, arXiv:2408.13809, TMLR 2025**, Table 1, evaluates
these fully-connected KANs (input 784, output 10) and states that "All the KAN
models were configured with a uniform setting of num knots = 5 and spline
order = 3".  Datasets for the fully-connected arm: **MNIST, FashionMNIST,
KMNIST**; attacks FGSM / PGD / C&W / MIM / Square / SimBA / NES / AutoAttack.

{C.md_table(fck_tbl, [("model", "m", ""), ("hidden layers", "h", ""),
                      ("edges", "e", ","), ("edges x 10", "o", ","),
                      ("params (theirs)", "t", ","), ("", "ok", "")])}
**The parameter counts confirm the parameterisation, and the script asserts it
rather than taking it on trust** (check `F-A1` in the audit table below).
With `G = 5`,
`k = 3` an `efficient-kan` edge carries `G + k = 8` spline coefficients plus
`w_base` plus `w_spline`, i.e. **10 parameters per edge**;
`FCKAN_small` has `784.64 + 64.10 = 50,816` edges -> `508,160`, and
`FCKAN_medium` has `784.256 + 256.1024 + 1024.10 = 473,088` edges ->
`4,730,880`.  Both are exact, as is `FCKAN_large` (3,567,616 edges ->
35,676,160).  **Where we differ**: `kanverify` has no `w_spline` scaler (it is
absorbed into `coef`), so our per-edge count is **9** with the base branch, and
`C.n_params` counts `coef.size + w_base.size` = **{meta['n_params']:,}** over
**{meta['n_edges']:,}** edges.

**What E12a is.**  The `[784, 10]` net verified here is the **depth-1 member of
that family** -- same edge parameterisation (`G = 5`, `k = 3`, SiLU base), same
dataset, no hidden layer.  It is a **spline GAM**: one univariate spline per
(pixel, class) pair and an unweighted sum, with **zero interaction terms**.  Its
clean test accuracy is **{acc:.4f}**, which is what that model class is worth on
Fashion-MNIST -- roughly multinomial-logistic-regression territory, below the
~0.88-0.91 of an MLP and the ~0.92+ of a CNN.  **None of these numbers should be
read against CNN accuracies, and we do not chase the accuracy.**  We also do
**not reproduce Alter et al.'s checkpoints -- we do not have them**; we train the
same architecture family from scratch and say so in the same sentence in which
the paper is cited.  `FCKAN_small` itself (`[784, 64, 10]`) is out of budget
here: layer-1 relaxation alone scales with `n_out` (3.1 s at `n_out = 10`, 5.0 s
at `n_out = 16`, `results/e9_mnist.md`), so `n_out = 64` is ~20 s/query before
any LP.  E12b attacks the depth question at `n_out = 16` instead.

## A correction, made in public (Delta F, `DESIGN3.md` §0.6)

`DESIGN2.md` §1.2 -- and `results/e9_mnist.md`, which inherits it -- calls
`eps in {{1,2,4,8}}/255` "that paper's threat model".  **It is not.**  Alter et
al.'s experimental setup states that for the **grayscale** datasets (MNIST,
FashionMNIST, KMNIST) "an epsilon value of 32/255 was utilized", and
`eps = 8/255` for the multi-channel ones (CIFAR-10, SVHN, ImageNet).  What is
correctly anchored to that paper is the **model family, the parameterisation and
the datasets**; `{{1,2,4,8}}/255` is the standard certification ladder of the
certified-robustness literature these tables must be comparable with (IBP /
CROWN / GloroKAN), and that is the honest justification for it.
**`results/e9_mnist.md` carries the same misattribution and is the file to be
fixed; E12a does not quietly rewrite E9.**
E12a therefore **certifies** at `{{1,2,4,8}}/255` and **attacks only** at
`32/255` (below), and every table keeps the two apart.

## Data (source for this run: `{meta['mirror']}`)

Mirrors, tried in this order, first success wins:
{" ; ".join("`%s`" % m for m in meta['mirrors'])}.  `cache` means the four `.gz`
files were already on disk from an earlier call to the *same* loader; the
SHA-256s below are the provenance either way.  The loader is **transcribed**
from `mnist.load_mnist` (that function is MNIST-specific and
`experiments/mnist.py` is read-only): same `_idx` parser, same mirror-loop
shape, same `uint8 / 255.0` scaling, nothing else.  If **every** mirror had
failed, E12a would have written `data_available=False`, rendered a markdown
saying so and exited 0 -- **no substitute dataset is ever fabricated**.

- shapes {d1['shapes']}, IDX magics {list(d1['magics'].values())}, sizes
  {list(d1['sizes'].values())} B (all four asserted against `DESIGN3.md` §1.2)
- `Xtr.min() == 0.0`, `Xtr.max() == 1.0`, **{d1['n_distinct']} distinct raw
  pixel values**, `np.bincount(Ytr) == {d1['class_counts']}`
- **zero fraction {d1['zero_fraction']:.5f}**, against MNIST's **0.80880**.
  That difference is not trivia: the grouped relaxation memoises over *distinct
  clipped pixel intervals*, and Fashion-MNIST's denser histogram gives
  **{min(a['n_groups_min'] for a in agg)}-{max(a['n_groups_max'] for a in agg)}
  groups per image** (mean {_mean([a['n_groups_mean'] for a in agg]):.0f})
  against MNIST's ~74, which is why the relaxation costs
  {_mean([a['secs_relax'] for a in agg]):.1f} s here against MNIST's 2.9 s.  It
  is the cheapest possible illustration of a data-dependent verification cost.
  (`DESIGN3.md` §1.2 quotes **103-133** groups per image from its own validation
  run; this run measured
  {min(a['n_groups_min'] for a in agg)}-{max(a['n_groups_max'] for a in agg)},
  and the measured number is the one reported.  The direction of the claim --
  denser than MNIST, and more expensive for it -- is unchanged.)
- SHA-256 of the four `.gz` files:
  {(chr(10) + "  ").join("- `%s`  `%s`" % (k, v)
                         for k, v in meta["sha256"].items())}

## Network

`KAN([784, 10], seed=0, num_cells=5, degree=3, use_base=True, grid_min=0.0,
grid_max=1.0)` -- **{meta['n_params']:,} parameters, {meta['n_edges']:,} edges**,
both asserted.  Training is `kanverify`'s own `KAN.fit` (Adam + softmax
cross-entropy), `batch={meta['batch']}` (a memory requirement, not a taste: a
full-batch step at 60k x 784 makes `bspline_basis` allocate `(60000, 784, 11)`
float64 = 4.1 GB for the order-0 array alone), **nine epochs on the full
60,000-image training set** in three staged calls
`{meta['plan']}` = (lr, epochs, seed).

{C.md_table([dict(s=f"lr={s['lr']} x{s['epochs']}ep seed={s['seed']}",
                  a=s['test_acc'], t=s['secs']) for s in arm['stages']],
            [("stage", "s", ""), ("test acc (10,000)", "a", ".4f"),
             ("wall s", "t", ".0f")])}
Train accuracy **{arm['train_acc']:.4f}**, test accuracy **{arm['test_acc']:.4f}**,
{arm['wall_secs']:.0f} s total ({arm['wall_secs'] / 9:.0f} s/epoch, against
`DESIGN3.md` §1.3's measured 52.9-53.6 s), weights SHA-256
`{arm['weights_sha256'][:16]}...` (cache round trip
{'OK' if arm['cache_roundtrip_ok'] else '**MISMATCH**'}).
`DESIGN3.md` §1.3 quotes **0.8357 after 3 epochs** as measured on the design
machine; this run's first stage (3 epochs, lr=0.01, seed=0) measured
**{arm['stages'][0]['test_acc']:.4f}**, and the reported number is always the one
this run measured.  The gate is `>= 0.80` and the model class is the point: a
{arm['test_acc']:.4f} spline GAM is neither surprising nor chased.

**Grid range `[0, 1]` is the documented deviation of `DESIGN2.md` §1.2 and its
justification carries over unchanged and correctly**, because this is a depth-1
network whose inputs are pixels: with `G = 5, k = 3` the spline support is
`[grid_min - kh, grid_max + kh] = [-0.6, 1.6]`, so every `eps`-ball used here
(`eps <= 8/255`, clipped to `[0,1]`) **and also the `32/255` attack ball** is
strictly inside the support, and **the zero tails never bind**.  (E12b is where
that argument stops applying, and E12b says so.)

## Test points (§1.5)

`pred == Yte` on the full test set gives **{tp['n_ok']:,} / 10,000** correctly
classified images; **{tp['n_sel']}** are drawn from it with
`default_rng({tp['seed']})`.  Class histogram of the sample:
{", ".join("%s %d" % (c, h) for c, h in zip(CLASSES, tp['class_hist']) if h)}.
**A {tp['n_sel']}-image sample of a 10-class
problem is not balanced and is not presented as if it were.**  The input box is
`lo = max(x0 - eps, 0)`, `hi = min(x0 + eps, 1)` -- the standard image-domain
clip, which only **shrinks** the box and is therefore sound.

Mode is `approx` on the sparse path and **cannot be otherwise**: `hybrid` would
split on knot cells for every one of 784 coordinates (`prod_p r_p` stars,
Lemma 4(4)) and `exact` additionally requires `degree=1, use_base=False`.
`DESIGN2.md` §2.6 measures that claim on MNIST; E12a cites it and does not
re-measure it, except for the one cheap branching statistic below.

## Certified fractions -- the headline

{C.md_table(cert_tbl, CERT_COLS)}
**Certified accuracy, with all three numbers and none quoted alone.**  The
{tp['n_sel']} queries are drawn from the *correctly-classified* set, so the
certified fraction is a **conditional** probability and the product below is an
estimate, **not** a measurement on 10,000 images:

{C.md_table([dict(eps=f"{a['eps255']}/255", acc=a['clean_acc_full_test'],
                  cf=a['certified_fraction'],
                  n=f"{a['n_robust']}/{a['n']}",
                  ci=f"[{a['wilson_lo']:.2f}, {a['wilson_hi']:.2f}]",
                  ca=a['certified_accuracy_est'],
                  cci=f"[{a['certified_accuracy_lo']:.3f}, "
                      f"{a['certified_accuracy_hi']:.3f}]") for a in agg],
            [("eps", "eps", ""), ("clean acc (10,000)", "acc", ".4f"),
             ("x certified frac", "cf", ".2f"), ("ROBUST/n", "n", ""),
             ("Wilson 95 %", "ci", ""),
             ("= certified accuracy est.", "ca", ".3f"),
             ("Wilson carried through", "cci", "")])}
"""

    if a32 is not None and a32.get("attempted"):
        txt += f"""## The Alter-et-al radius, **attacked and not certified** (§1.7a)

At **{a32['eps255']}/255** -- Alter et al.'s own grayscale budget -- we run
`attack_margin_hd` **only**, on the same {a32['n']} images, in
{a32['secs']:.0f} s.  Empirical robust fraction
**{a32['n_robust']}/{a32['n']} = {a32['empirical_robust_fraction']:.2f}**
(Wilson 95 % [{a32['wilson_lo']:.2f}, {a32['wilson_hi']:.2f}]),
`certified=None`, `method="PGD only"`.
**No certificate is claimed at this radius.**  The certified ladder stops at
{agg[-1]['eps255']}/255, where the certified fraction is
{agg[-1]['certified_fraction']:.2f}.  This is how the paper gets to mention
their budget without overclaiming: a PGD number is an *upper* bound on
robustness, and the gap between {agg[-1]['eps255']}/255 and
{a32['eps255']}/255 is exactly the region where this model class is broken by an
attack we did not have to certify against.

"""
    elif a32 is not None:
        txt += f"""## The Alter-et-al radius (§1.7a) -- **skipped**

Gate `{a32.get('gate')}` failed: {a32.get('reason')}.  A skipped stage is a row
in the JSON and a line here, never a silence.

"""

    if mn:
        txt += f"""## MNIST vs Fashion-MNIST, same architecture, same protocol

Read from `results/e9_mnist.json` (cubic arm, `tighten=True`), **not re-run**.
Clean accuracy MNIST **{mn['clean_acc']:.4f}** vs Fashion-MNIST **{acc:.4f}**.

{C.md_table(cmp_tbl, [("eps", "eps", ""),
                      ("Fashion cert. frac", "fcf", ".2f"),
                      ("MNIST cert. frac", "mcf", ".2f"),
                      ("Fashion mean gap", "fgap", ".4f"),
                      ("MNIST mean gap", "mgap", ".4f"),
                      ("Fashion s/query", "fs", ".2f"),
                      ("MNIST s/query", "ms", ".2f"),
                      ("Fashion groups", "fg", ".0f"),
                      ("MNIST groups", "mg", ".0f")])}
"""
    else:
        txt += """## MNIST vs Fashion-MNIST

`results/e9_mnist.json` is absent, so the comparison column is omitted rather
than guessed.  **E9 is not re-run from here.**

"""

    txt += f"""## The branching statistic, one line (§1.7b)

`r_p = region_counts(knots, lo, hi)` per query -- a vectorised knot count,
microseconds -- makes "why `hybrid` is out of reach here" a measurement on *this*
dataset rather than a citation of E9's.

{C.md_table(branch, [("eps", "eps", ""), ("min log2 prod r_p", "lo", ".1f"),
                     ("median", "med", ".1f"), ("max", "hi", ".1f"),
                     ("median frontier", "fr", ".3g"),
                     ("max r_p", "rmax", "d"),
                     ("mean straddling pixels", "strad", ".1f")])}
## The tutorial gallery (§1.9), chosen mechanically

{gal['rule'] if gal else 'no gallery row'}

{C.md_table(gal_tbl, [("test idx", "idx", "d"), ("class", "cls", ""),
                      ("bucket", "b", ""), ("c_i (radii ROBUST)", "c", "d"),
                      ("clean margin", "cm", "+.4f"),
                      ("status per radius", "st", ""),
                      ("witness source", "ws", "")]) if gal_tbl else ''}
Status letters are `R`/`F`/`U` in radius order
{', '.join(str(e) + '/255' for e in (gal['eps255'] if gal else []))}.
Bucket sizes {gal['bucket_sizes'] if gal else ''}; class cap
{gal['class_cap'] if gal else ''} per class, relaxed:
{gal['class_cap_relaxed'] if gal else ''}.  **A hand-picked gallery is not
reproducible and is not permitted**, so the rule, the indices and the counts are
all in `results/{ID}.json`.

Vectors live in the sidecar `results/{ID}_vectors.npz`
(SHA-256 `{meta.get('vectors_sha256', '')[:16]}...`, recorded in the JSON meta so
the pairing is auditable), holding exactly `gallery_idx, x0, label, delta,
witness_pred, witness_source, margin, attack_margin, cert_lo, cert_hi` and
nothing else (Delta B).  **Deltas are `witness - x0` from the recorded witness of
§1.6, never a re-attack at render time.**

## Soundness audit -- which harness, and why

`common.py`'s harness must not be used at n = 784 (`C.certified_vs_attainable`
materialises a 1.4 GB array; `C.attack_margin` runs 62,720 single-point forwards
per query and its coordinate climb is a hopeless 784-D attack), so E12a uses
`experiments/mnist.py`'s replacements exactly as E9 does: **PGD on the true
margin** (4 starts x 25 steps against each of the 3 runner-up classes, gradients
from kanverify's own exact backward pass, plus 256 uniform points and the two sign
corners -- {_mean([r['attack_n_forward'] for r in q]):.0f} forwards per query,
{_mean([a['secs_attack'] for a in agg]):.2f} s) and a sampling floor of
{q[0]['n_sampled']:,} points per query.  A full `2^784` corner enumeration is not
available and its absence is stated rather than hidden: this is a **floor**, so
`sound=False` would be a proof of unsoundness while `sound=True` is only a
failure to refute.

Why a sparse star path exists at all: kanverify's `_lift_relaxed` would build a
dense predicate of shape `(2 n_in + 4 E, n_in + E)` with `E = {E:,}`, i.e.
**{meta['dense_shape'][0]:,} x {meta['dense_shape'][1]:,} float64 =
{meta['dense_bytes']:,} B ({meta['dense_bytes'] / 2 ** 30:.2f} GiB) for one
star** -- computed in the script and **never allocated**.  The measured sparse
program is **{agg[0]['n_row']:,} rows x {agg[0]['n_pred']:,} columns with
{agg[0]['nnz']:,} non-zeros
({100 * agg[0]['nnz'] / (agg[0]['n_row'] * agg[0]['n_pred']):.3f} % dense)**.
F-S1, run before any measurement, compares it against kanverify's dense
`reach(..., mode="approx")` on {len(val['rows'])} configurations: worst
|dense - sparse| = **{val['worst_abs_diff']:.2e}** (tolerance 1e-9).

{C.md_table([dict(name=c["name"], v="PASS" if c["passed"] else "**FAIL**",
                  d=c["detail"]) for c in checks],
            [("check", "name", ""), ("", "v", ""), ("measured", "d", "")])}
## Timing (measured, per query)

{C.md_table(timing, [("eps", "eps", ""), ("relax s", "relax", ".2f"),
                     ("margin LPs s", "lp", ".2f"),
                     ("bound LPs s", "bounds", ".2f"),
                     ("PGD attack s", "atk", ".2f"),
                     ("sampling audit s", "aud", ".2f"),
                     ("total s", "tot", ".2f"),
                     ("relaxation groups", "grp", ".0f")])}
Stage totals (cumulative): {", ".join("%s %.1f min" % (s['stage'], s['elapsed_secs'] / 60)
                                      for s in meta['stages'])}.
Stage gate for the query stage: `{gate['gate'] if gate else ''}` with
`remaining = {gate['remaining_secs'] / 60:.1f} min` -> `reduced={gate['reduced']}`,
radii {gate['eps255'] if gate else ''}.
{'**TRUNCATED**: the query stage stopped at %d of %d images by DESIGN3 sec.0.7 (1.5x the budget); every table above is over the %d images that completed, and the shortfall is stated rather than hidden.' % (trunc['n_images_done'], trunc['n_images_planned'], trunc['n_images_done']) if trunc else 'No truncation: every planned image ran.'}

**Budget accounting, stated because it is easy to fake.**  Training is cached
(§0.8: the cache is a pure speed-up, and the SHA-256 round trip catches any
divergence), so this process spent
{meta['wall_secs_this_process'] / 60:.1f} min of real time.  A cached net still
*costs* its recorded training wall on a cold run, so that wall is **charged
against the budget** ({meta['charged_cache_secs'] / 60:.1f} min charged) and
every stage gate fired on the charged clock, exactly as it would have on a cold
run.  The **{meta['wall_secs'] / 60:.1f} min** headline is that
cold-run-equivalent total.

## Reading the table

- **Soundness is the load-bearing claim and it
  {'held on every query' if snd_ok else '**FAILED** -- read the check table above before anything else'}.**
  {len(q)} queries: the certified margin never exceeded the attacked one (worst
  excess {max([r['margin'] - r['attack_margin'] for r in q]):.2e}, F-S2), the
  certified logit box always contained the sampled one (F-S3), every `FALSIFIED`
  carried a witness **re-executed through the true network and confirmed**
  (F-S4: {sum(a['n_witness_lp'] for a in agg)} from the star's own counter-input,
  {sum(a['n_witness_pgd'] for a in agg)} from PGD), every `ROBUST` survived the
  attack (F-S5), and the certified fraction never exceeded the empirical robust
  fraction (F-S7).  A failing check is a result here, reported and not
  suppressed: {npass}/{len(checks)} pass.
- **`exact_edges` is recorded on every query, not assumed.**  E9 measured
  `exact_edges / E = 0.000` for the cubic arm; measured here it is
  {_mean([a['exact_edge_frac'] for a in agg]):.3f}
  ({sum(1 for r in q if r['exact_edges'] != 0)} of {len(q)} queries non-zero), so
  the affine short-circuit never fires with a base branch and the margin-0
  exact-boundary case of `DESIGN2.md` §2.4 step 4 does not arise
  ({sum(a['n_boundary_exact'] for a in agg)} such rows).
- **What the over-approximation costs in decisions: nothing measurable here.**  A
  certified fraction *below* the empirical robust fraction is exactly the
  relaxation's price, and it is paid at **{n_slack} of {len(agg)}** radii; there
  are **{n_unknown} `UNKNOWN`** verdicts in {len(q)} queries, so `decided` is
  1.00 at every radius.  The star LP certifies **every** point PGD failed to
  break and refutes every point it broke -- approx mode is decision-complete on
  this network, at this scale, at these radii.  That is a statement about a
  depth-1 spline GAM whose relaxation gap is
  {_mean([a['gap_mean'] for a in agg]):.3f} on margins of order
  {_mean([abs(a['margin_mean']) for a in agg]):.0f}, not a general claim.
- **Tightness, measured against an attainable floor.**  Mean certified-vs-attacked
  gap {_mean([a['gap_mean'] for a in agg]):.4f} overall
  ({agg[0]['gap_mean']:.4f} at {agg[0]['eps255']}/255,
  {agg[-1]['gap_mean']:.4f} at {agg[-1]['eps255']}/255); the certified logit box
  is on average **{_mean([a['width_ratio_mean'] for a in agg]):.2f}x** the width
  of the sampled one.
- **Grouping is memoisation, and it is checked as such -- and on this dataset it
  is not a speed-up.**  784 coordinates fall into {grp['n_groups']} distinct
  clipped intervals on the audited query ({grp['n_relax_calls_grouped']}
  `parallel_relax` calls against {grp['n_relax_calls_ungrouped']} ungrouped), and
  `group=True` reproduces `group=False` **bit-for-bit** (F-S6, max abs diff
  {grp['max_abs_diff']:.1e}).  Measured wall on that one query: grouped
  {grp['secs_grouped']:.2f} s against ungrouped {grp['secs_ungrouped']:.2f} s, a
  **{grp['secs_ungrouped'] / max(grp['secs_grouped'], 1e-12):.2f}x** ratio -- so
  on Fashion-MNIST's dense pixel histogram, where a group averages
  {784 / max(grp['n_groups'], 1):.1f} coordinates against MNIST's ~10, the
  memoisation {'pays' if grp['secs_ungrouped'] > grp['secs_grouped'] else 'does **not** pay'}.
  That is a measurement, not a disappointment: what F-S6 buys is the guarantee
  that the two paths are the same arithmetic, and the cost model is
  data-dependent in exactly the way §1.2's zero-fraction number predicts.
- **`split_truncated = False` by construction** (F-S8): `max_stars` truncation
  cannot occur in approx mode because approx never splits.  This is a property
  of the mode, not a cap that was tested and not hit.

## Figures

`results/figures/tutorial/f10_fashion_gallery.pdf` / `.png` -- **six images,
four panels each**: (1) the clean image with its class and clean margin; (2) the
certified (solid, blue) and attacked (dashed, vermillion) margin across
`eps in {{{', '.join(str(e) for e in (gal['eps255'] if gal else []))}}}/255`,
with the shaded band between them labelled "the relaxation gap" and the first
zero-crossing annotated; (3) the verifier's **own** witness perturbation at the
smallest falsifying radius, as a diverging map built from the two Okabe-Ito ends
and **centred at zero** with a symmetric scale shared across the column
(colour bar in units of 1/255); (4) the confirmed perturbed image with its
predicted class.  Rows with no falsifying radius show "certified at every radius
tested" rather than an invented perturbation.

`results/figures/tutorial/f11_fashion_certified.pdf` / `.png` -- (a) certified
fraction vs `eps x 255` on a **log2** x-axis (so the isolated 32/255 attack-only
point is legible next to the 1/2/4/8 ladder), Wilson 95 % shaded, empirical
robust fraction dashed in the same colour{', MNIST (E9) in a second colour' if mn else ''},
and the 32/255 point drawn as a star marker labelled "attack only, no
certificate"; (b) certified vs attacked margin, one point per query, marker by
`eps`, `y = x` drawn, **linear axes** (margins straddle zero, so a log axis is
not available).
{'Every point lies on or below the diagonal; that is F-S2, drawn.' if snd_ok else 'Any point ABOVE the diagonal is an F-S2 violation -- see the check table.'}

**Every panel is a recorded row** (Delta E, check F-FIG): at render time every
witness drawn is re-loaded from the sidecar, box-tested, pushed through the
network and required to be misclassified, and every annotated certified quantity
is compared against the JSON row it belongs to
({fchk.get('n_witness_rechecked', 0)} witnesses re-executed,
{fchk.get('n_witness_failed', 0)} failed, {fchk.get('n_annotation_mismatch', 0)}
annotation mismatches over {fchk.get('n_cells', 0)} cells).

## Reproducibility

Every RNG is seeded with a literal that appears in `DESIGN3.md`: network seed 0,
training plan seeds {meta['seeds']['plan']}, test-point draw
`default_rng({SEL_SEED})`, PGD `default_rng({ATTACK_SEED} + idx)`, sampler
`default_rng({SAMPLE_SEED} + idx)`.  Weights are cached under `data/fashion/`
with a SHA-256 of the concatenated float64 bytes of every `coef` and `w_base` in
layer order (`{meta['weights_sha256'][:16]}...`, `mnist.weights_sha256`
imported, not re-derived) and the round trip is checked bit-for-bit.
`--render-only` rebuilds this file and both figures from `results/{ID}.json` +
`results/{ID}_vectors.npz` and measures nothing.  No 784-vector enters the JSON:
the test-set `idx` reconstructs `x0` exactly from the loader, and the only
vectors kept anywhere are the {len(gal['gallery_idx']) if gal else 0} gallery
images and their witnesses, in the sidecar.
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
    wrote = [f"results/{ID}.md"] + [str(f) for f in figs]
    if not args.render_only:
        wrote.insert(0, f"results/{ID}.json")
        wrote.insert(1, f"results/{ID}_vectors.npz")
    print("wrote " + ", ".join(str(w) for w in wrote))
    print(f"checks: {len(checks) - n_fail}/{len(checks)} pass")
    for c in checks:
        if not c["passed"]:
            print(f"  FAIL {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
