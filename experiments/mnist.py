"""MNIST at literature scale: loader, canonical nets, and the **sparse** star path.

`DESIGN2.md` §1 (binding).  This is the second and last shared experiment module
(the `variants.py` precedent): it is owned by E9 and imported read-only by E10,
because the loader and the sparse star path are needed by both and two copies
would drift, and because re-training the mandatory MNIST net (~8 min) inside
each script would put E10 over budget.

What is new here, and what is emphatically not
----------------------------------------------
**The relaxation rule is never re-derived.**  Every certified quantity produced
below comes out of ``kanverify.relax.parallel_relax`` / ``certified_range`` --
kanverify's own functions, called with kanverify's own default ``tol=1e-10``.
:func:`relax_layer_sparse` is a *transcription* of ``kanverify.reach._relax_edges``
with the same three branches in the same order; only the storage and the
evaluation order differ, never the arithmetic.  So the sparse path and kanverify's
dense path cannot diverge in the mathematics, and §2.2's
:func:`validate_sparse` proves it numerically on 12 configurations before any
measurement is allowed to run.  **Nothing in ``kanverify/`` is modified.**

Why a sparse path is needed at all
----------------------------------
kanverify's ``_lift_relaxed`` builds a dense predicate matrix of shape
``(2 n_in + 4 E, n_in + E)`` with ``E = n_out * n_in``.  At ``n_in = 784``,
``n_out = 10`` that is ``32,928 x 8,624`` float64 = **2,271,768,576 B (2.27 GB)
for one star**, before any LP is solved -- and ``Star.bounds`` would additionally
solve ``2 * 784 = 1,568`` LPs against it just to recover input coordinate ranges
that, for a box input, are known in closed form.  :class:`KANSparseStar` stores
the same program sparsely.  The precedent is SparseImageStar (Tran et al.,
*StarV*, CAV 2025), which does exactly this for ImageStar analysis of
convolutional networks: generators as a sparse column-stack rather than a dense
matrix.

Delta 3 of `DESIGN2.md` §0: ``common.py``'s soundness harness must not be used
at ``n = 784`` (``C.certified_vs_attainable`` materialises a 1.4 GB array;
``C.attack_margin`` runs 62,720 single-point forwards per query and its
coordinate climb is a hopeless 784-D attack).  §1.3's replacements below are
batched, seeded, and gradient-based.  **The audit is re-implemented, never
skipped.**

Self-test: ``python experiments/mnist.py`` runs §2.2's validation (< 30 s) and
touches no trained network.
"""

import gzip
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # kanverify

from kanverify import KAN                                        # noqa: E402
from kanverify.lpstatus import lp_outcome                        # noqa: E402
from kanverify.relax import (SILU_LIP, certified_range,          # noqa: E402,F401
                           parallel_relax, poly_lipschitz, silu)
from kanverify.spline import eval_piecewise_poly                 # noqa: E402

# `certified_range` is imported for the record: it is the single certification
# primitive underneath `parallel_relax` (sampling + a Lipschitz margin, §1 of
# kanverify/relax.py), and naming it here documents that the sparse path buys its
# soundness from kanverify and not from any argument made in this file.

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mnist"

__all__ = ["ROOT", "DATA", "MIRRORS", "FILES", "ARMS", "GRID", "PLAN", "PLAN20",
           "load_mnist", "trained_net", "select_G", "n_params",
           "forward_batched", "predict_batched", "margins", "attack_margin_hd",
           "certified_vs_attainable_hd", "check_verdict_hd",
           "relax_layer_sparse", "KANSparseStar", "KANSparseStarDeep",
           "region_counts", "validate_sparse", "wilson"]


# =========================================================== 1.1  data

MIRRORS = ["https://ossci-datasets.s3.amazonaws.com/mnist/",
           "https://storage.googleapis.com/cvdf-datasets/mnist/"]

# name -> (expected .gz size in bytes, expected IDX magic)
FILES = {
    "train-images-idx3-ubyte.gz": (9912422, 0x803),
    "train-labels-idx1-ubyte.gz": (28881, 0x801),
    "t10k-images-idx3-ubyte.gz": (1648877, 0x803),
    "t10k-labels-idx1-ubyte.gz": (4542, 0x801),
}


def _idx(path):
    """Parse an IDX file with numpy only (DESIGN2 §1.1, verbatim)."""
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
                                         headers={"User-Agent": "kanverify-e9/1.0"})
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


def load_mnist(root=DATA, log=print):
    """Raw MNIST in ``[0,1]``, plus D1's must-pass audit.

    Pixel scale is ``uint8 / 255.0`` and **nothing else** -- no mean/std
    normalisation -- because a KAN edge is identically zero outside its grid and
    the grid of §1.2 is chosen to cover ``[0, 1]`` exactly.

    Returns ``None`` if every mirror fails (E9 then writes
    ``data_available=False`` and exits 0; it never substitutes a synthetic
    dataset).
    """
    root.mkdir(parents=True, exist_ok=True)
    paths, mirrors, shas, magics = {}, {}, {}, {}
    for name in FILES:
        p, m = _download(name, root, log=log)
        if p is None:
            return None
        paths[name], mirrors[name] = p, m
        shas[name] = hashlib.sha256(p.read_bytes()).hexdigest()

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
    d1 = dict(
        shapes_ok=bool(Xtr.shape == (60000, 784) and Ytr.shape == (60000,)
                       and Xte.shape == (10000, 784) and Yte.shape == (10000,)),
        magics_ok=bool(all(magics[n] == FILES[n][1] for n in FILES)),
        range_ok=bool(Xtr.min() == 0.0 and Xtr.max() == 1.0),
        distinct_ok=bool(n_distinct == 256),
        n_distinct=n_distinct,
        zero_fraction=float((Xtr == 0).mean()),
        shapes=[list(Xtr.shape), list(Ytr.shape), list(Xte.shape), list(Yte.shape)],
        magics={n: hex(magics[n]) for n in FILES},
    )
    d1["passed"] = bool(d1["shapes_ok"] and d1["magics_ok"] and d1["range_ok"]
                        and d1["distinct_ok"])
    used = sorted({m for m in mirrors.values() if m != "cache"})
    return dict(Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, sha256=shas,
                mirror=(used[0] if used else "cache"), mirrors=mirrors, d1=d1)


# ================================================== 1.2  canonical networks

GRID = dict(grid_min=0.0, grid_max=1.0)

# Documented deviation from efficient-kan's nominal [-1, 1], forced by Lemma 1:
# pixels live in [0, 1], and a grid on [-1, 1] would put the whole data range in
# the left half of the support and waste half the cells.  With G=5, k=3 the
# spline support is [grid_min - k h, grid_max + k h] = [-0.6, 1.6], so every
# eps-ball E9 uses (eps <= 8/255, clipped to [0,1]) is strictly inside the
# support and the zero tails never bind.

ARMS = {
    "cubic":     dict(widths=[784, 10], kw=dict(num_cells=5, degree=3, use_base=True),
                      params=70560, edges=7840, role="mandatory"),
    "pwl":       dict(widths=[784, 10], kw=dict(num_cells=5, degree=1, use_base=False),
                      params=47040, edges=7840, role="price-of-verifiability sibling"),
    "cubic16":   dict(widths=[784, 16, 10], kw=dict(num_cells=5, degree=3, use_base=True),
                      params=114336, edges=12704, role="stretch"),
    "pwl16grid": dict(widths=[784, 10], kw=dict(num_cells=16, degree=1, use_base=False),
                      params=133280, edges=7840, role="G* selection only"),
}

PLAN = [(0.01, 3, 0), (0.003, 3, 1), (0.001, 3, 2)]      # (lr, epochs, seed)
PLAN20 = [(0.01, 3, 0), (0.003, 2, 1)]                   # the cheap G* selector
BATCH = 128     # a full-batch step at 60k x 784 makes bspline_basis allocate
                # (60000, 784, 11) float64 = 4.1 GB for the order-0 array alone:
                # batching is a memory requirement, not a taste.


def n_params(net):
    return int(sum(ly.coef.size + (ly.w_base.size if ly.use_base else 0)
                   for ly in net.layers))


def n_edges(net):
    return int(sum(ly.n_in * ly.n_out for ly in net.layers))


def make_net(arm, seed=0, **override):
    a = ARMS[arm]
    return KAN(a["widths"], seed=seed, **dict(a["kw"], **GRID, **override))


def weights_sha256(net):
    """SHA-256 of the concatenated float64 bytes of every coef and w_base."""
    h = hashlib.sha256()
    for ly in net.layers:
        h.update(np.ascontiguousarray(ly.coef, dtype=np.float64).tobytes())
        if ly.use_base:
            h.update(np.ascontiguousarray(ly.w_base, dtype=np.float64).tobytes())
    return h.hexdigest()


def trained_net(arm, data, plan=PLAN, seed=0, root=DATA, cache=True, log=print,
                **override):
    """The canonical network for ``arm``, trained by kanverify's own ``KAN.fit``.

    Nine epochs on the full 60,000-image training set in three staged calls,
    each with its own literal seed, so the whole plan is deterministic.  Cached
    to ``data/mnist/kan_<arm>.npz``; the cache is a pure speed-up and the hash
    check (D2) catches any divergence.
    """
    tag = arm + ("" if not override else
                 "_" + "_".join(f"{k}{v}" for k, v in sorted(override.items())))
    npz, meta_p, sha_p = (root / f"kan_{tag}.npz", root / f"kan_{tag}.meta.json",
                          root / f"kan_{tag}.sha256")
    if cache and npz.exists() and meta_p.exists():
        net = KAN.load(npz)
        meta = json.loads(meta_p.read_text())
        sha = weights_sha256(net)
        meta["cache_roundtrip_ok"] = bool(sha == meta["weights_sha256"])
        meta["from_cache"] = True
        log(f"    {tag}: loaded from cache, sha {sha[:16]}... "
            f"roundtrip={'OK' if meta['cache_roundtrip_ok'] else 'MISMATCH'}")
        return net, meta

    net = make_net(arm, seed=seed, **override)
    npar, ned = n_params(net), n_edges(net)
    stages, t_all = [], time.perf_counter()
    for lr, ne, sd in plan:
        t0 = time.perf_counter()
        net.fit(data["Xtr"], data["Ytr"], epochs=ne, lr=lr, batch=BATCH, seed=sd)
        secs = time.perf_counter() - t0
        acc = float((predict_batched(net, data["Xte"]) == data["Yte"]).mean())
        stages.append(dict(lr=lr, epochs=ne, seed=sd, secs=float(secs),
                           test_acc=acc))
        log(f"    {tag}: lr={lr} x{ne}ep seed={sd} -> test {acc:.4f} "
            f"({secs:.0f} s)")
    train_acc = float((predict_batched(net, data["Xtr"]) == data["Ytr"]).mean())
    test_acc = stages[-1]["test_acc"]
    net.save(npz)
    sha = weights_sha256(net)
    sha_p.write_text(sha + "\n")
    meta = dict(arm=arm, tag=tag, widths=list(net.widths), override=dict(override),
                n_params=npar, n_edges=ned, params_expected=ARMS[arm]["params"],
                params_ok=bool(npar == ARMS[arm]["params"] or bool(override)),
                edges_expected=ARMS[arm]["edges"],
                plan=[list(p) for p in plan], stages=stages, seed=seed,
                train_acc=train_acc, test_acc=test_acc,
                wall_secs=float(time.perf_counter() - t_all),
                weights_sha256=sha, from_cache=False)
    # Round-trip the cache immediately: the hash must survive save -> load.
    meta["cache_roundtrip_ok"] = bool(weights_sha256(KAN.load(npz)) == sha)
    meta_p.write_text(json.dumps(meta, indent=1))
    log(f"    {tag}: params {npar:,} edges {ned:,} train {train_acc:.4f} "
        f"test {test_acc:.4f} in {meta['wall_secs']:.0f} s, sha {sha[:16]}...")
    return net, meta


def select_G(data, grids=(5, 16), n_train=20000, plan=PLAN20, log=print):
    """`G*` by E7's rule, cheap version: degree-1/no-base at each `G` on the
    first ``n_train`` images, higher held-out accuracy wins, ties -> smaller G.

    No human choice enters.  This is a *proxy* for the full 9-epoch/60k run and
    is reported as such.
    """
    sub = dict(Xtr=data["Xtr"][:n_train], Ytr=data["Ytr"][:n_train],
               Xte=data["Xte"], Yte=data["Yte"])
    scores = {}
    for G in grids:
        t0 = time.perf_counter()
        net = KAN([784, 10], seed=0, num_cells=G, degree=1, use_base=False, **GRID)
        for lr, ne, sd in plan:
            net.fit(sub["Xtr"], sub["Ytr"], epochs=ne, lr=lr, batch=BATCH, seed=sd)
        acc = float((predict_batched(net, data["Xte"]) == data["Yte"]).mean())
        scores[G] = dict(test_acc=acc, n_params=n_params(net),
                         secs=float(time.perf_counter() - t0))
        log(f"    G={G}: selector test acc {acc:.4f} "
            f"({scores[G]['secs']:.0f} s, {scores[G]['n_params']:,} params)")
    best = max(grids, key=lambda G: (scores[G]["test_acc"], -G))
    return int(best), scores


# ============================== 1.3  high-dimensional soundness harness

def forward_batched(net, X, bs=2000):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.vstack([net.forward(X[i:i + bs]) for i in range(0, len(X), bs)])


def predict_batched(net, X, bs=2000):
    return np.argmax(forward_batched(net, X, bs=bs), axis=1)


def margins(net, X, label, bs=2000):
    """``z_label - max_{j != label} z_j``, the true margin, batched."""
    Z = forward_batched(net, X, bs=bs).copy()
    m = Z[:, label].copy()
    Z[:, label] = -np.inf
    return m - Z.max(axis=1)


def _margin_of(Z, label):
    Z = Z.copy()
    m = Z[:, label].copy()
    Z[:, label] = -np.inf
    return m - Z.max(axis=1)


def attack_margin_hd(net, x0, eps, label, restarts=4, steps=25, seed=0,
                     n_uniform=256, info=None):
    """PGD on the true margin -- the attainable ceiling every bound must respect.

    ``C.attack_margin``'s coordinate climb is hopeless in 784 dimensions (and
    costs 62,720 single-point forwards per query), so this is Delta 3's
    replacement: signed-gradient descent on ``z_label - z_j`` for each of the
    three runner-up classes, from ``restarts`` starts, step ``eps/4``, projected
    onto the clipped box -- the attack Alter et al. use.  The gradient is
    kanverify's own exact backward pass and costs one forward.

    Returns ``(best_margin, best_x)``; ``info`` (optional dict) receives
    ``n_forward`` and the PGD ``iterates`` (reused as the sampling harness's
    ``extra``, since they are the points most likely to be extremal).
    """
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    d = x0.shape[0]
    lo = np.maximum(x0 - eps, 0.0)
    hi = np.minimum(x0 + eps, 1.0)
    rng = np.random.default_rng(seed)
    step = eps / 4.0

    z0 = net.forward(x0[None, :])[0]
    order = [int(j) for j in np.argsort(-z0) if int(j) != int(label)]
    js = order[:3]

    best, best_x, nf = np.inf, x0.copy(), 0
    iters = []

    def _update(X, Z):
        nonlocal best, best_x
        m = _margin_of(Z, label)
        i = int(np.argmin(m))
        if float(m[i]) < best:
            best, best_x = float(m[i]), X[i].copy()

    for j in js:
        X = np.vstack([x0[None, :],
                       lo + (hi - lo) * rng.uniform(size=(restarts - 1, d))])
        for _ in range(steps):
            Z = net.forward(X, cache=True)
            nf += len(X)
            _update(X, Z)
            iters.append(X.copy())
            dZ = np.zeros_like(Z)
            dZ[:, label] = 1.0
            dZ[:, j] = -1.0
            for ly in reversed(net.layers):
                dZ, _, _ = ly.backward(dZ)          # dZ is now d(margin)/dx
            X = np.clip(X - step * np.sign(dZ), lo, hi)
        Z = net.forward(X)
        nf += len(X)
        _update(X, Z)
        iters.append(X.copy())

    U = np.vstack([lo[None, :], hi[None, :],
                   lo + (hi - lo) * rng.uniform(size=(n_uniform, d))])
    Z = forward_batched(net, U)
    nf += len(U)
    _update(U, Z)
    iters.append(U)

    if info is not None:
        info["n_forward"] = int(nf)
        info["iterates"] = np.vstack(iters)
        info["runner_ups"] = js
    return best, best_x


def certified_vs_attainable_hd(net, lo, hi, cert_lo, cert_hi, n=4000, seed=0,
                               tol=1e-7, extra=None, bs=2000):
    """Certified logit box vs one built from reachable points -- a **floor**.

    Uniform samples in ``[lo, hi]``, the two sign corners, and the PGD iterates
    (``extra``).  A full ``2**784`` corner enumeration is not available and its
    absence is stated rather than hidden: ``sound=False`` is a proof of
    unsoundness, ``sound=True`` is only a failure to refute.  Same dict shape as
    ``C.certified_vs_attainable``.
    """
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    d = lo.shape[0]
    X = lo + (hi - lo) * np.random.default_rng(seed).uniform(size=(n, d))
    X = np.vstack([X, lo[None, :], hi[None, :]])
    if extra is not None and len(extra):
        X = np.vstack([X, np.clip(np.atleast_2d(extra), lo, hi)])
    Z = forward_batched(net, X, bs=bs)
    slo, shi = Z.min(axis=0), Z.max(axis=0)
    cert_lo = np.asarray(cert_lo, float)
    cert_hi = np.asarray(cert_hi, float)
    return dict(samp_lo=slo.tolist(), samp_hi=shi.tolist(),
                cert_lo=cert_lo.tolist(), cert_hi=cert_hi.tolist(),
                n_sampled=int(len(X)),
                width_ratio=float(np.mean((cert_hi - cert_lo)
                                          / np.maximum(shi - slo, 1e-12))),
                sound=bool(np.all(cert_lo <= slo + tol)
                           and np.all(cert_hi >= shi - tol)))


def check_verdict_hd(net, x0, eps, label, status, margin, cex,
                     attack=None, seed=0):
    """The per-query soundness row -- same contract as ``C.check_verdict``.

    ``ROBUST`` must survive the attack; ``FALSIFIED`` must carry a point inside
    the *clipped* box that the network really misclassifies; the certified
    margin may never exceed the attacked one.
    """
    x0 = np.asarray(x0, dtype=float).reshape(-1)
    lo = np.maximum(x0 - eps, 0.0)
    hi = np.minimum(x0 + eps, 1.0)
    if attack is None:
        am, ax = attack_margin_hd(net, x0, eps, label, seed=seed)
    else:
        am, ax = attack
    ok, cex_ok = True, None
    if status == "FALSIFIED" and cex is not None:
        c = np.asarray(cex, dtype=float).reshape(-1)
        cex_ok = bool(np.all(c >= lo - 1e-9) and np.all(c <= hi + 1e-9)
                      and int(net.predict(c[None, :])[0]) != int(label))
        ok = ok and cex_ok
    if status == "ROBUST":
        ok = ok and am > 0
    if margin is not None:
        ok = ok and margin <= am + 1e-6
    return dict(attack_margin=float(am), attack_x=ax, cex_confirmed=cex_ok,
                sound=bool(ok))


# ====================================== 1.4  the sparse relaxation + star

_MAX_BATCH_EDGES = 512
# Cap on E per `parallel_relax` call.  `eval_piecewise_poly` materialises an
# (E, N, deg+1) gather, and N is `certified_range`'s sample count, which at MNIST
# widths and Lipschitz constants sits at its cap n_max = 8192; the zero-pixel
# group alone is 634 coordinates x 10 outputs = 6,340 edges, i.e. a 1.7 GB
# temporary.  Chunking is therefore a memory requirement.  It can only perturb a
# result through `certified_range`'s adaptive
#     n = clip(ceil(max(lip) * width / (2 tol)), 8, n_max),
# whose `max` runs over the batch -- and since n is already at n_max for every
# batch here, the sample grid is identical and the per-edge arithmetic is
# untouched.  That is not asserted: D3 / S6 compares grouped (chunked) against
# ungrouped (one coordinate at a time) **bit-for-bit** on a query per arm.


def _regions(knots, lo, hi):
    """Pieces of the global partition that meet ``[lo, hi]``.

    Transcribed from ``kanverify.reach._regions`` (private there, so copied rather
    than imported -- byte-identical logic, including the rule that a zero-width
    *touch* at a knot is dropped but a positive-width sliver is kept).
    """
    n_cells = len(knots) - 1
    edges = np.concatenate([[-np.inf], knots, [np.inf]])
    degenerate = (hi - lo) <= 0.0
    out = []
    for i in range(len(edges) - 1):
        rlo, rhi = max(edges[i], lo), min(edges[i + 1], hi)
        if rlo > rhi:
            continue
        if not degenerate and (rhi - rlo) <= 0.0:
            continue
        cell = i - 1 if 0 <= i - 1 < n_cells else None
        out.append((float(rlo), float(rhi), cell))
    return out


def region_counts(knots, lo, hi):
    """``r_p`` for every coordinate: pieces of the global partition met by
    ``[lo_p, hi_p]``.  Lemma 4(4)'s exact branching factor is ``prod_p r_p``.

    Vectorised over 784 coordinates; agrees with ``len(_regions(...))``.
    """
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    e = np.concatenate([[-np.inf], np.asarray(knots, float), [np.inf]])
    M = len(e) - 1
    a = np.minimum(np.searchsorted(e, hi, side="left"), M)   # #{i < M : e_i < hi}
    b = np.searchsorted(e, lo, side="right")                 # #{i : e_i <= lo}
    return np.maximum(a - (b - 1), 1).astype(np.int64)


def relax_layer_sparse(layer, lo, hi, group=True, pieces=None, info=None):
    """Relax every edge of ``layer`` over the box ``[lo, hi]`` -- **approx mode**.

    A transcription of ``kanverify.reach._relax_edges``, same three branches in
    the same order:

    1. the true *global* edge function is built from ``layer.pieces()`` +
       ``eval_piecewise_poly`` + ``w_base * silu``, so the spline's zero tails
       are **represented, never extrapolated** (Proposition 1);
    2. the Lipschitz bound is ``max`` over the cells ``[l,u]`` meets of
       ``poly_lipschitz(...)`` plus ``|w_base| * SILU_LIP`` -- identical to
       kanverify;
    3. **the affine short-circuit**: when ``[l,u]`` meets exactly one bounded
       region whose polynomial carries no coefficient of order >= 2 and there is
       no base branch, slope and intercept are read straight off the
       coefficients and ``off_lo == off_hi`` bit-for-bit (all zeros on the two
       unbounded tails).  This is what makes the ``pwl`` arm exact wherever it
       can be;

    otherwise ``parallel_relax(phi, lip, l, u)`` -- kanverify's own function, its
    own default ``tol=1e-10``.

    ``group=True`` is **pure memoisation**: after clipping to ``[0,1]`` a
    coordinate's interval depends only on its raw pixel value, so 784
    coordinates fall into at most 256 distinct intervals and the edges sharing
    one interval are relaxed in a single batched call.  That changes the
    evaluation order, not the arithmetic (D3 checks it bit-for-bit).

    Returns ``(A, off_lo, off_hi, e_lo, e_hi)``, each ``(n_out, n_in)``.
    """
    knots, poly = pieces if pieces is not None else layer.pieces()
    n_out, n_in = layer.n_out, layer.n_in
    deg1 = poly.shape[-1]
    lo = np.asarray(lo, float).reshape(-1)
    hi = np.asarray(hi, float).reshape(-1)
    A = np.zeros((n_out, n_in))
    off_lo = np.zeros((n_out, n_in))
    off_hi = np.zeros((n_out, n_in))
    e_lo = np.zeros((n_out, n_in))
    e_hi = np.zeros((n_out, n_in))

    if group:
        _, inv = np.unique(np.stack([lo, hi], 1), axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        order = np.argsort(inv, kind="stable")
        cuts = np.flatnonzero(np.diff(inv[order])) + 1
        groups = np.split(order, cuts)
    else:
        groups = [np.array([p]) for p in range(n_in)]

    n_calls = 0
    for ps in groups:
        l, u = float(lo[ps[0]]), float(hi[ps[0]])
        regs = _regions(knots, l, u)
        wb_all = layer.w_base[:, ps] if layer.use_base else None

        gen = ps
        if wb_all is None and len(regs) == 1:
            rlo, rhi, cell = regs[0]
            if cell is None:
                continue                       # both tails: everything stays 0
            pcc = poly[:, ps, cell, :]         # (n_out, m, deg+1)
            if deg1 <= 2:
                elig = np.ones(len(ps), bool)
            else:
                elig = ~pcc[:, :, 2:].any(axis=(0, 2))
            if elig.any():
                sel = ps[elig]
                pe = poly[:, sel, cell, :]
                slope = pe[:, :, 1] if deg1 > 1 else np.zeros((n_out, len(sel)))
                intercept = pe[:, :, 0] - slope * float(knots[cell])
                v1 = slope * rlo + intercept
                v2 = slope * rhi + intercept
                A[:, sel] = slope
                off_lo[:, sel] = intercept
                off_hi[:, sel] = intercept
                e_lo[:, sel] = np.minimum(v1, v2)
                e_hi[:, sel] = np.maximum(v1, v2)
            gen = ps[~elig]
        if len(gen) == 0:
            continue

        step = max(1, _MAX_BATCH_EDGES // n_out)
        for s in range(0, len(gen), step):
            sel = gen[s:s + step]
            m = len(sel)
            pc = np.ascontiguousarray(poly[:, sel]).reshape(n_out * m, -1, deg1)
            wb = (np.ascontiguousarray(layer.w_base[:, sel]).reshape(-1)
                  if layer.use_base else None)

            def phi(x, pc=pc, wb=wb):
                x = np.asarray(x, dtype=float)
                out = eval_piecewise_poly(pc, knots, x)          # (E, N)
                if wb is not None:
                    out = out + wb[:, None] * silu(x)[None, :]
                return out

            lip = np.zeros(n_out * m)
            for rlo, rhi, cell in regs:
                if cell is None:
                    continue                    # spline part is zero there
                lip = np.maximum(lip, poly_lipschitz(pc[:, cell, :], rlo, rhi,
                                                     float(knots[cell])))
            if wb is not None:
                lip = lip + np.abs(wb) * SILU_LIP
            sl, ol, oh, cl, ch = parallel_relax(phi, lip, l, u)
            n_calls += 1
            A[:, sel] = sl.reshape(n_out, m)
            off_lo[:, sel] = ol.reshape(n_out, m)
            off_hi[:, sel] = oh.reshape(n_out, m)
            e_lo[:, sel] = cl.reshape(n_out, m)
            e_hi[:, sel] = ch.reshape(n_out, m)

    if info is not None:
        info["n_groups"] = int(len(groups))
        info["n_relax_calls"] = int(n_calls)
        info["exact_edges"] = int((off_hi == off_lo).sum())
        info["E"] = int(n_out * n_in)
    return A, off_lo, off_hi, e_lo, e_hi


class KANSparseStar:
    """Theorem 2's lifted star for one KAN layer over a box, stored sparsely.

    Predicate = ``[x (n_in), delta (E = n_out*n_in, index q*n_in + p)]``;
    ``z_q = sum_p (A[q,p] x_p + delta[q,p])``.
    Precedent: SparseImageStar (Tran et al., *StarV*, CAV 2025) -- same idea,
    different network.

    Two structural facts make this **exact**, not an approximation:

    1. the input set is a **box**, so the coordinate ranges the relaxation needs
       are ``lo, hi`` themselves -- zero LPs, and identical to what
       ``Star.bounds`` would return after 2*784 = 1,568 LPs;
    2. ``box_star`` makes predicate variable ``i`` *be* input coordinate ``i``
       and the lift only *appends* variables, so the delta block is disjoint
       from the input block and the whole predicate is a box **except** for the
       tighten rows.

    Hence the box goes into ``linprog(bounds=...)`` and the sparse ``A_ub``
    carries only the ``2E`` tighten rows, at 2 non-zeros each (0.02 % dense for
    the mandatory arm).  With ``tighten=False`` there is no ``A_ub`` at all and
    the LP is a pure box program -- the ablation is free, because the
    *relaxation* is unchanged and only the LP differs.
    """

    def __init__(self, lo, hi, A, off_lo, off_hi, e_lo, e_hi, tighten=True):
        self.n_out, self.n_in = A.shape
        n_in, E = self.n_in, self.n_out * self.n_in
        self.E, self.tighten = E, bool(tighten)
        self.A = np.asarray(A, float)
        lo = np.asarray(lo, float).reshape(-1)
        hi = np.asarray(hi, float).reshape(-1)

        # ---- assembly (DESIGN2 §1.4, verbatim)
        q, p = np.divmod(np.arange(E), n_in)
        rows = np.repeat(np.arange(E), 2)
        cols = np.empty(2 * E, np.int64)
        vals = np.empty(2 * E)
        cols[0::2] = p
        vals[0::2] = self.A[q, p]
        cols[1::2] = n_in + np.arange(E)
        vals[1::2] = 1.0
        if tighten:
            T = sp.csr_matrix((vals, (rows, cols)), shape=(E, n_in + E))
            self.A_ub = sp.vstack([T, -T], format="csc")
            self.b_ub = np.concatenate([np.asarray(e_hi).reshape(-1),
                                        -np.asarray(e_lo).reshape(-1)])
        else:
            self.A_ub, self.b_ub = None, None
        bl = np.concatenate([lo, np.asarray(off_lo).reshape(-1)])
        bu = np.concatenate([hi, np.asarray(off_hi).reshape(-1)])
        self.box = np.stack([bl, bu], 1)

        self.n_pred = int(n_in + E)
        self.n_row = int(0 if self.A_ub is None else self.A_ub.shape[0])
        self.nnz = int(0 if self.A_ub is None else self.A_ub.nnz)
        # what kanverify's dense _lift_relaxed would have allocated for ONE star,
        # computed and reported, never allocated:
        self.dense_bytes = int((2 * n_in + 4 * E) * (n_in + E) * 8)
        self.n_lp = 0

    def _obj(self, w):
        w = np.asarray(w, float).reshape(-1)
        c = np.empty(self.n_pred)
        c[:self.n_in] = w @ self.A          # c[:n_in] = w @ A
        c[self.n_in:] = np.repeat(w, self.n_in)   # c[n_in+q*n_in : ...] = w[q]
        return c

    def minimise(self, w):
        """``(min, x*)``; ``+inf`` only on a proved-infeasible LP.  Any other
        non-optimal status raises ``kanverify.LPFailure`` (fail closed)."""
        r = linprog(self._obj(w), A_ub=self.A_ub, b_ub=self.b_ub,
                    bounds=self.box, method="highs")
        self.n_lp += 1
        if lp_outcome(r, "KANSparseStar.minimise") == "infeasible":
            return np.inf, None
        return float(r.fun), r.x[:self.n_in].copy()

    def bounds(self):
        """Certified interval hull of the output coordinates: ``2 n_out`` LPs."""
        lo = np.empty(self.n_out)
        hi = np.empty(self.n_out)
        for qq in range(self.n_out):
            w = np.zeros(self.n_out)
            w[qq] = 1.0
            lo[qq] = self.minimise(w)[0]
            hi[qq] = -self.minimise(-w)[0]
        return lo, hi

    def margin(self, label):
        """``min_{j != label} min_S (z_label - z_j)``: ``n_out - 1`` LPs."""
        best, best_x, n = np.inf, None, 0
        for j in range(self.n_out):
            if j == label:
                continue
            w = np.zeros(self.n_out)
            w[label], w[j] = 1.0, -1.0
            v, x = self.minimise(w)
            n += 1
            if v < best:
                best, best_x = v, x
        return best, best_x, n

    def generator(self):
        """The sparse generator ``V`` with ``z = V @ predicate``."""
        n_in, E = self.n_in, self.E
        S = sp.csr_matrix((np.ones(E), (np.repeat(np.arange(self.n_out), n_in),
                                        np.arange(E))), shape=(self.n_out, E))
        return sp.hstack([sp.csr_matrix(self.A), S], format="csr")


class KANSparseStarDeep:
    """The stretch arm: one more KAN layer on top of a :class:`KANSparseStar`.

    Predicate = ``[x, delta1, delta2]``.  ``z2_r = sum_q A2[r,q] z1_q +
    delta2[r,q]`` with ``z1_q`` an affine functional of ``[x, delta1]``, so the
    output generator is ``[A2 @ V1, S2]`` and layer 2's tighten rows are
    **denser** than layer 1's: row ``q`` of ``V1`` carries ``n_in + n_in``
    non-zeros, so each of the ``E2`` rows carries ``2 n_in + 1``.  That growth
    is the measurement, and ``nnz`` reports it.

    ``max_stars`` truncation **cannot occur in approx mode** -- approx never
    splits, so there is no frontier to cap.  What degrades instead is tightness
    through the hidden interval, which the caller reports directly.
    """

    def __init__(self, S1, A2, off2_lo, off2_hi, e2_lo, e2_hi, tighten=True):
        self.n_out, self.n_h = A2.shape
        E2 = self.n_out * self.n_h
        m1 = S1.n_pred
        self.n_in, self.E2, self.tighten = S1.n_in, E2, bool(tighten)
        V1 = S1.generator()                                   # (n_h, m1) sparse
        S2 = sp.csr_matrix((np.ones(E2),
                            (np.repeat(np.arange(self.n_out), self.n_h),
                             np.arange(E2))), shape=(self.n_out, E2))
        self.V = sp.hstack([sp.csr_matrix(np.asarray(A2, float)) @ V1, S2],
                           format="csr")

        blocks, rhs = [], []
        if S1.A_ub is not None:
            blocks.append(sp.hstack([S1.A_ub,
                                     sp.csr_matrix((S1.A_ub.shape[0], E2))]))
            rhs.append(S1.b_ub)
        if tighten:
            rep = np.tile(np.arange(self.n_h), self.n_out)     # q for each row
            T2 = sp.hstack([sp.diags(np.asarray(A2, float).reshape(-1)) @ V1[rep],
                            sp.identity(E2, format="csr")], format="csr")
            blocks += [T2, -T2]
            rhs += [np.asarray(e2_hi).reshape(-1), -np.asarray(e2_lo).reshape(-1)]
        self.A_ub = sp.vstack(blocks, format="csc") if blocks else None
        self.b_ub = np.concatenate(rhs) if rhs else None
        self.box = np.vstack([S1.box,
                              np.stack([np.asarray(off2_lo).reshape(-1),
                                        np.asarray(off2_hi).reshape(-1)], 1)])
        self.n_pred = int(m1 + E2)
        self.n_row = int(0 if self.A_ub is None else self.A_ub.shape[0])
        self.nnz = int(0 if self.A_ub is None else self.A_ub.nnz)
        self.dense_bytes = int(self.n_row * self.n_pred * 8) if self.n_row else 0
        self.n_lp = 0

    def minimise(self, w):
        c = self.V.T @ np.asarray(w, float).reshape(-1)
        r = linprog(np.asarray(c).reshape(-1), A_ub=self.A_ub, b_ub=self.b_ub,
                    bounds=self.box, method="highs")
        self.n_lp += 1
        if lp_outcome(r, "KANSparseStarDeep.minimise") == "infeasible":
            return np.inf, None
        return float(r.fun), r.x[:self.n_in].copy()

    bounds = KANSparseStar.bounds
    margin = KANSparseStar.margin


# ============================================== 1.5 / 2.2  validation

def wilson(k, n, z=1.959963984540054):
    """Wilson 95 % interval for ``k`` successes in ``n`` trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def validate_sparse(verbose=False):
    """§2.2, blocking: the sparse path must be the *same computation*.

    For both arm shapes on ``KAN([10, 3], num_cells=5, grid_min=0, grid_max=1)``,
    for ``seed in {0,1,2}``, for ``tighten in {True, False}``, compare kanverify's
    dense ``reach(..., mode="approx")`` -- interval hull and every pairwise
    margin -- against :class:`KANSparseStar` fed by :func:`relax_layer_sparse`.

    MUST PASS (S1): every bound and every margin agrees to <= 1e-9.
    """
    # §2.2 requires kanverify's dense entry points for the comparison; all three
    # are public (kanverify.reach.__all__ / kanverify.star.__all__ /
    # kanverify.verify.__all__).  Imported here rather than at module scope so the
    # module's own import list stays exactly the one §1 specifies.
    from kanverify.reach import reach
    from kanverify.star import box_star
    from kanverify.verify import hull

    arms = [("cubic-like", dict(degree=3, use_base=True)),
            ("pwl-like", dict(degree=1, use_base=False))]
    rows, worst = [], 0.0
    for name, kw in arms:
        for seed in (0, 1, 2):
            net = KAN([10, 3], seed=seed, num_cells=5, **GRID, **kw)
            layer = net.layers[0]
            x0 = np.random.default_rng(seed + 1).random(10)
            eps = 0.05
            lo = np.maximum(x0 - eps, 0.0)
            hi = np.minimum(x0 + eps, 1.0)
            A, ol, oh, el, eh = relax_layer_sparse(layer, lo, hi)
            for tighten in (True, False):
                stars, _ = reach(net, box_star(lo, hi), mode="approx",
                                 tighten=tighten)
                d_lo, d_hi = hull(stars, 3)
                S = KANSparseStar(lo, hi, A, ol, oh, el, eh, tighten=tighten)
                s_lo, s_hi = S.bounds()
                dev = [float(np.max(np.abs(d_lo - s_lo))),
                       float(np.max(np.abs(d_hi - s_hi)))]
                for lab in range(3):
                    for j in range(3):
                        if j == lab:
                            continue
                        w = np.zeros(3)
                        w[lab], w[j] = 1.0, -1.0
                        dense = min(s.minimise(w)[0] for s in stars)
                        sparse = S.minimise(w)[0]
                        dev.append(abs(dense - sparse))
                m = float(max(dev))
                worst = max(worst, m)
                rows.append(dict(arm=name, seed=seed, tighten=bool(tighten),
                                 max_abs_diff=m, n_stars=len(stars),
                                 dense_bytes=int(S.dense_bytes),
                                 n_pred=S.n_pred, n_row=S.n_row, nnz=S.nnz))
                if verbose:
                    print(f"  {name:11s} seed={seed} tighten={tighten!s:5s} "
                          f"max abs(dense-sparse) = {m:.3e}")
    return dict(name="S1 sparse path == kanverify dense path (approx mode)",
                detail=f"worst abs(dense - sparse) = {worst:.3e} over {len(rows)} "
                       f"configurations (tolerance 1e-9)",
                passed=bool(worst <= 1e-9), worst=float(worst), rows=rows)


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = validate_sparse(verbose=True)
    print(f"\n{res['name']}: {'PASS' if res['passed'] else 'FAIL'}")
    print(f"  {res['detail']}")
    E = 10 * 784
    print(f"  dense star kanverify would build at n_in=784, n_out=10: "
          f"{(2 * 784 + 4 * E)} x {784 + E} float64 = "
          f"{(2 * 784 + 4 * E) * (784 + E) * 8:,} B "
          f"({(2 * 784 + 4 * E) * (784 + E) * 8 / 2**30:.2f} GiB)")
    print(f"  {time.perf_counter() - t0:.1f} s")
