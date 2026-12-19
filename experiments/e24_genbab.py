"""E24 -- GenBaB (alpha,beta-CROWN's branch and bound for general
nonlinearities, Shi et al., TACAS 2025) against the native KAN alpha-CROWN
and beta-CROWN members, on degree-3 + SiLU KANs.

Reviewer question: a general nonlinear verifier equipped with certified
B-spline relaxations -- how does it compare with the native members?

Methods (one fresh process per query and method, 60 s END-TO-END wall-clock
limit enforced from outside by the parent, which kills the child at the
limit; over-limit = TIMEOUT = not proved, identically for every method; the
budget covers interpreter start, imports, loading, the shared attack or
sampler, model building, initialisation and verification)

native members (experiments/alpha_crown_member.py, beta_crown_member.py,
unchanged)
    ``nat-alpha``, ``nat-beta``.
GenBaB-generic (released alpha,beta-CROWN 0.7.0, GenBaB branching
``bab/branching/method: nonlinear``, BBPS heuristic, GenBaB's own branch
points; the KAN in auto_LiRPA's own operators, experiments/e24_ops.py)
    ``gb-gen-c`` (centred truncated-power form + polynomial part),
    ``gb-gen-1`` (one-sided form sum_g a_g relu(x - t_g)^3).
GenBaB + B-spline operator (custom auto_LiRPA operator ``custom::KANEdges``
with the native parallel relaxation: chord-initialised optimisable slopes,
offsets certified per interval)
    ``gb-bs``        shared input node (one split on x_p tightens all m
                     edges leaving it), separate edges in the last layer,
                     GenBaB's uniform (midpoint) branch points, released
                     depth cap;
    ``gb-bs-knot``   + knot-aligned branch points (the native rule);
    ``gb-bs-opt``    + GenBaB's branch-point objective optimised online per
                     edge (the offline lookup tables cannot be built for a
                     parameterised operator);
    ``gb-bs-op``     per-operator branching (every edge reads its own copy of
                     x_p, GenBaB's elementwise view);
    ``gb-bs-comb``   last layer through combined edges (native default);
    ``gb-bs-nocap``  released depth cap (split depth <= #unstable neurons at
                     the root) multiplied by 10;
    ``gb-bs-tuned``  comb + opt + nocap;
    ``gb-bs-nat``    comb + knot + nocap (the native members' choices inside
                     GenBaB);
    ``gb-bs-insplit`` alpha,beta-CROWN input-split BaB with the operator
                     (the released tool's recommended mode for < 20 inputs;
                     <= 30-input instances only);
    ``gb-bs-lip1``   gb-bs with the native first-order offset certificate
                     (small networks only; slow).

Every GenBaB run uses two documented adaptations (e24_ops): an identity
linear node in front of the first layer (GenBaB cannot split the input node)
and no IBP intersection at the final node (it zeroes the slope gradient);
``compare_crown_with_ibp`` stays on for the intermediate nodes, so the hidden
boxes equal the native members' certified per-edge IBP boxes.

Queries: the degree-3 robustness rows up to 30 inputs (E18's paired subset,
40 per instance, ``np.linspace(0, N-1, 40).round()``), every degree-3
case-study box (CS1-CS4) and the 784-input degree-3 MNIST, Fashion-MNIST and
depth-2 MNIST networks (16 per instance, E18's subset).

Registered checks (written to results/e24_genbab_registration.json before
the first run; reported verbatim, failures included):

E24-a  exactness: every encoding equals the KAN, max |N_enc - N_KAN| <=
       1e-9 * max(1, max |N_KAN|) on 10^4 points spanning and exceeding the
       query boxes (generic: also the right-tail cancellation, points beyond
       the grid).
E24-b  operator relaxation: on random intervals (inside, straddling and
       beyond the grid) and random slopes every sampled edge value lies
       between the certified lines and inside the certified range.
E24-c  no query is PROVED by any method while any method, the shared attack,
       the sampler, or E15/E19 holds a re-executed counterexample for it.
E24-d  every FALSIFIED carries a counterexample re-executed on the KAN.
E24-e  audit (outside the time limit): the root alpha-CROWN bound of the
       B-spline operator models and the generic model (auto_LiRPA) is <=
       the attack margin + 1e-6 (robustness) or encloses the 20,000
       samples (boxes); every GenBaB BaB lower bound it reports is <= the
       attainable value.
E24-f  time limit: no row with an end-to-end time above 60 s is counted
       other than TIMEOUT.
E24-g  the native members reproduce the E19 verdict on every query that both
       decide.
E24-h  no child crashed (errors are reported and counted as not proved).
E24-i  determinism: a re-run of two queries per instance and main method
       reproduces every decided verdict (timeouts excluded).

Two versions are kept.  The registered one (c2 offsets as registered) reads
results/e24_genbab_rows.jsonl and results/e24_genbab_gates.json and renders
results/e24_genbab.{json,md}.  The reported one adds the rounding allowance
of the operator's offsets (E24_ROUND=1e-12, see e24_ops) and reads
results/e24_genbab_rows_round.jsonl and results/e24_genbab_gates_round.json
(rendering results/e24_genbab_round.{json,md}); the methods that do not use
the c2 offsets (nat-alpha, nat-beta, gb-gen-c, gb-gen-1, gb-bs-lip1) share
their rows with the registered version.  The audit (E24-e) and the re-run
(E24-i) are shared.  E24_PY is the interpreter of the alpha,beta-CROWN
environment and E24_ABCROWN_DIR its complete_verifier directory.

Usage::

    python experiments/e24_genbab.py gates            # E24-a, E24-b
    python experiments/e24_genbab.py run --methods nat-alpha,nat-beta,gb-bs,gb-gen-c
    python experiments/e24_genbab.py audit            # E24-e
    python experiments/e24_genbab.py rerun            # E24-i
    python experiments/e24_genbab.py render

    # the reported version: the same stages with
    E24_ROUND=1e-12 E24_ROWS=e24_genbab_rows_round.jsonl \\
    E24_GATES=e24_genbab_gates_round.json E24_OUT=e24_genbab_round \\
        python experiments/e24_genbab.py render
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import numpy as np                                               # noqa: E402

ID = "e24_genbab"
ROOT = _HERE.parent
RES = ROOT / "results"
T_LIM = 60.0
SAFETY = 2.0                # child internal limits stop this much early
WORKERS = 4
ENC_TOL = 1e-3              # CS2 enclosure tolerance (relative to sampled span)
N_SUB, N_SUB_784 = 40, 16
PY = os.environ.get("E24_PY", sys.executable)   # the alpha,beta-CROWN environment

ROBUST_SMALL = ["e1-annulus-cubic", "cs5-moons-cubic", "cs5b-tab4-cubic",
                "wdbc-cubic", "magic-cubic", "drybean-cubic"]
BOXES = ["cs1-barrier-cubic", "cs1-ctrl-cubic", "cs2-toy-cubic",
         "cs3-lv-cubic", "cs4-feynman-cubic"]
BIG = ["mnist-d1-cubic", "fashion-fckan-cubic", "mnist-depth2-cubic"]
INSTANCES = ROBUST_SMALL + BOXES + BIG

GB = dict(side="genbab", model="bspline", share=True, combine=False,
          bp="uniform", depth=1, insplit=False, cert="c2")
METHODS = {
    "nat-alpha": dict(side="native", kind="alpha"),
    "nat-beta": dict(side="native", kind="beta"),
    "gb-gen-c": dict(GB, model="generic", form="centered"),
    "gb-gen-1": dict(GB, model="generic", form="onesided"),
    "gb-bs": dict(GB),
    "gb-bs-knot": dict(GB, bp="knot"),
    "gb-bs-opt": dict(GB, bp="opt"),
    "gb-bs-op": dict(GB, share=False),
    "gb-bs-comb": dict(GB, combine=True),
    "gb-bs-nocap": dict(GB, depth=10),
    "gb-bs-tuned": dict(GB, combine=True, bp="opt", depth=10),
    "gb-bs-nat": dict(GB, combine=True, bp="knot", depth=10),
    "gb-bs-insplit": dict(GB, insplit=True),
    "gb-bs-lip1": dict(GB, cert="lip1"),
}
MAIN = ["nat-alpha", "nat-beta", "gb-gen-c", "gb-bs"]
ABLATIONS = ["gb-bs-knot", "gb-bs-opt", "gb-bs-op", "gb-bs-comb",
             "gb-bs-nocap", "gb-bs-tuned", "gb-bs-nat", "gb-gen-1",
             "gb-bs-insplit", "gb-bs-lip1"]
SMALL_ONLY = {"gb-bs-insplit", "gb-bs-lip1"}

ROWS = RES / os.environ.get("E24_ROWS", f"{ID}_rows.jsonl")
RERUN = RES / f"{ID}_rerun.jsonl"
AUDIT = RES / f"{ID}_audit.jsonl"
GATES = RES / os.environ.get("E24_GATES", f"{ID}_gates.json")
REG = RES / f"{ID}_registration.json"
OUT_ID = os.environ.get("E24_OUT", ID)        # render: results/<OUT_ID>.{json,md}
SCRATCH = Path(os.environ.get("E24_SCRATCH", str(
    Path(tempfile.gettempdir()) / "e24_scratch")))


def _f(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray):
        return [float(a) for a in v.reshape(-1)]
    return v


# ====================================================================
#                             queries
# ====================================================================

def _bv():
    import bench_v2 as BV
    return BV


def query_subset(name):
    """E18's paired subset (identical rule and indices)."""
    BV = _bv()
    net, spec, arrays = BV.load(name)
    n = (len(arrays["q_eps"]) if spec["type"] == "cls"
         else len(BV.box_queries(spec)))
    if name in BOXES:
        return list(range(n)), n           # every case-study box
    k = N_SUB_784 if name in BIG else N_SUB
    if n <= k:
        return list(range(n)), n
    return sorted(set(int(v) for v in np.linspace(0, n - 1, k).round())), n


def all_queries():
    out = []
    for name in INSTANCES:
        qis, _ = query_subset(name)
        for qi in qis:
            out.append((name, qi))
    return out


# ====================================================================
#                   child: one (query, method) end to end
# ====================================================================

def _objectives_box(b, funs, samp):
    """The box property as objectives ``C z + A u + d > 0`` (``strict``
    marks the rules that need >; non-strict rules are proved strictly by
    GenBaB, which only accepts strict output constraints).  Mirrors
    beta_crown_member.bab_box."""
    rule, thr, tgt = b["rule"], b["threshold"], b["target"]
    fmap = {fn[0]: fn for fn in funs}
    if rule == "sup_y_lt":
        obj = [("y", -1, thr, True)]
    elif rule == "inf_y_gt":
        obj = [("y", +1, thr, True)]
    elif rule == "abs_y_le":
        obj = [("y", -1, thr, False), ("y", +1, -thr, False)]
    elif rule == "euler_prey_pos":
        obj = [("S0", +1, thr, True)]
    elif rule == "euler_in_T":
        obj = []
        for i in range(len(tgt["lo"])):
            obj += [(f"S{i}", +1, tgt["lo"][i], False),
                    (f"S{i}", -1, tgt["hi"][i], False)]
    elif rule == "enclosure":
        span = samp["y"][1] - samp["y"][0]
        tol = ENC_TOL * span
        obj = [("y", +1, samp["y"][0] - tol, False),
               ("y", -1, samp["y"][1] + tol, False)]
    else:
        raise KeyError(rule)
    Cm = np.array([s * fmap[nm][2] for nm, s, _, _ in obj], float)
    Am = np.array([s * fmap[nm][1] for nm, s, _, _ in obj], float)
    dm = np.array([s * (fmap[nm][3] - sh) for nm, s, sh, _ in obj], float)
    strict = np.array([st for _, _, _, st in obj], bool)
    return Cm, Am, dm, strict


def _enc_proved(cert, samp):
    span = samp["y"][1] - samp["y"][0]
    tol = ENC_TOL * span
    return bool(cert["y"][0] >= samp["y"][0] - tol and
                cert["y"][1] <= samp["y"][1] + tol)


def _obj_vals(net, X, Cm, Am, dm):
    X = np.atleast_2d(np.asarray(X, float))
    return net.forward(X) @ Cm.T + X @ Am.T + dm[None, :]


def child(method, name, qi, out_path, t_launch):
    """Runs in a fresh process.  Writes one JSON row to ``out_path``."""
    t_start = time.time()
    ph = {"t_spawn": t_start - t_launch}
    import bench_v2 as BV
    import e19_native_crown as E19
    cfg = METHODS[method]
    if cfg["side"] == "genbab":
        import e24_ops as O
        O.abc_import()
        O.register()
    else:
        import torch
        torch.set_num_threads(1)
        import alpha_crown_member as AC
        import beta_crown_member as BC
    ph["t_import"] = time.time() - t_start

    def remaining():
        return T_LIM - (time.time() - t_launch) - SAFETY

    t = time.time()
    net, spec, arrays = BV.load(name)
    is_box = spec["type"] != "cls"
    row = dict(instance=name, qi=int(qi), method=method,
               group=BV.group_of(name), kind=("box" if is_box else "robust"))
    if is_box:
        b = BV.box_queries(spec)[qi]
        lo, hi = b["lo"], b["hi"]
        funs = E19._functional(spec, b)
        row.update(qid=b["qid"], rule=b["rule"], prop=b["prop"])
    else:
        q = BV.robust_queries(spec, arrays)[qi]
        lo, hi, label = q["lo"], q["hi"], q["label"]
        row.update(qid=q["qid"], eps=float(q["eps"]), label=int(label))
    ph["t_load"] = time.time() - t

    # ------------------------------------------- shared attack / sampler
    t = time.time()
    if is_box:
        samp = E19._box_samples(net, lo, hi, funs)
        s_bad = E19._box_verdict(b["rule"], b["threshold"], b["target"],
                                 samp, samp)[1]
        Cm, Am, dm, strict = _objectives_box(b, funs, samp)
        row["samp"] = {k: [float(a), float(c)] for k, (a, c) in samp.items()}
        if s_bad:
            row.update(verdict="FALSIFIED", source="sample", cex_reexec=True)
    else:
        am, ax = E19._attack(net, name, q)
        row["attack_margin"] = float(am)
        js, Cm = AC_margin(net, label)
        Am = np.zeros((Cm.shape[0], net.widths[0]))
        dm = np.zeros(Cm.shape[0])
        strict = np.ones(Cm.shape[0], bool)
        if am < 0 and ax is not None:
            xa = np.clip(np.asarray(ax, float), lo, hi)
            if int(net.predict(xa[None])[0]) != int(label):
                row.update(verdict="FALSIFIED", source="attack",
                           cex_reexec=True)
    ph["t_attack"] = time.time() - t

    if row.get("verdict") is None:
        if cfg["side"] == "native":
            _run_native(cfg, row, net, name, lo, hi, is_box,
                        b if is_box else None, funs if is_box else None,
                        samp if is_box else None,
                        label if not is_box else None, remaining, ph)
        else:
            _run_genbab(cfg, row, net, name, lo, hi, Cm, Am, dm, strict,
                        is_box, label if not is_box else None, remaining, ph)
    ph["t_child_total"] = time.time() - t_start
    row["phases"] = ph
    row["t_child_end_since_launch"] = time.time() - t_launch
    tmp = Path(str(out_path) + ".tmp")
    tmp.write_text(json.dumps(row, default=_f))
    os.replace(tmp, out_path)


def AC_margin(net, label):
    import alpha_crown_member as AC
    return AC.margin_objectives(net.widths[-1], label)


def _run_native(cfg, row, net, name, lo, hi, is_box, b, funs, samp, label,
                remaining, ph):
    import alpha_crown_member as AC
    import beta_crown_member as BC
    import e19_native_crown as E19
    t = time.time()
    if cfg["kind"] == "alpha":
        if is_box:
            Cs, As, ds = E19.box_objectives(funs)
            r = AC.alpha_objectives(net, lo, hi, Cs, As, ds, iters=100)
            cert = {fn[0]: (float(r["lb"][2 * i]), float(-r["lb"][2 * i + 1]))
                    for i, fn in enumerate(funs)}
            _box_verdict_row(row, b, cert, samp)
        else:
            r = AC.alpha_margin(net, lo, hi, label, iters=100)
            row["bound"] = float(r["bound"])
            if r["bound"] > 0:
                row["verdict"] = "PROVED"
            else:
                x = np.clip(np.asarray(r["x"], float), lo, hi)
                if int(net.predict(x[None])[0]) != int(label):
                    row.update(verdict="FALSIFIED", source="alpha-argmin",
                               cex_reexec=True)
                else:
                    row["verdict"] = "UNKNOWN"
        row["n_domains"] = 1
    else:
        tl = max(remaining(), 0.5)
        if is_box:
            r = BC.bab_box(net, lo, hi, funs, b, samp, time_limit=tl)
            _box_verdict_row(row, b, r["cert"], samp)
            if (row["verdict"] != "PROVED" and r["verdict"] == "FALSIFIED"
                    and r.get("cex") is not None):
                Cm, Am, dm, strict = _objectives_box(b, funs, samp)
                v = _obj_vals(net, r["cex"], Cm, Am, dm)[0]
                if np.any(np.where(strict, v <= 0, v < 0)):
                    row.update(verdict="FALSIFIED", source="bab",
                               cex_reexec=True, cex=r["cex"])
            row.update(n_domains=int(r["n_domains"]),
                       internal_timeout=bool(r["timed_out"]))
        else:
            r = BC.bab_margin(net, lo, hi, label, time_limit=tl)
            v = {"ROBUST": "PROVED"}.get(r["verdict"], r["verdict"])
            if v == "FALSIFIED":
                cex = np.asarray(r["cex"], float)
                ok = bool(np.all(cex >= lo - 1e-12) and np.all(cex <= hi + 1e-12)
                          and int(net.predict(cex[None])[0]) != int(label))
                if ok:
                    row.update(source=r.get("witness_source"),
                               cex_reexec=True, cex=cex)
                else:
                    v = "UNKNOWN"
                    row["cex_unconfirmed"] = True
            row.update(verdict=v, bound=_f(r.get("bound")),
                       bound_root=_f(r.get("bound_root")),
                       n_domains=int(r["n_domains"]),
                       internal_timeout=bool(r["timed_out"]))
    ph["t_verify"] = time.time() - t


def _box_verdict_row(row, b, cert, samp):
    import e19_native_crown as E19
    row["cert"] = {k: [float(a), float(c)] for k, (a, c) in cert.items()}
    if b["rule"] == "enclosure":
        row["verdict"] = "PROVED" if _enc_proved(cert, samp) else "UNKNOWN"
        y = cert["y"]
        row["width_ratio"] = float((y[1] - y[0]) /
                                   max(samp["y"][1] - samp["y"][0], 1e-12))
        return
    v, _ = E19._box_verdict(b["rule"], b["threshold"], b["target"], cert, samp)
    row["verdict"] = "PROVED" if v == "PROVED" else "UNKNOWN"


def build_genbab_model(cfg, net, Cm, Am, dm):
    """Model + output rows/rhs: prove ``rows @ out > rhs``."""
    import e24_ops as O
    n_in = net.widths[0]
    K = Cm.shape[0]
    combine = (Cm, Am, dm) if cfg["combine"] else None
    if cfg["model"] == "generic":
        m = O.generic_model(net, cfg["form"], combine=combine)
    else:
        m = O.bspline_model(net, cfg["share"], combine=combine,
                            cert=cfg["cert"])
    if combine is not None:
        return m, np.eye(K), np.zeros(K)
    if np.any(Am != 0):
        m = O.relational(m, n_in)
        return m, np.concatenate([Cm, Am], 1), -dm
    return m, Cm, -dm


def _parse_floats(log, key):
    for line in log.splitlines():
        if key in line and "[" in line:
            s = line[line.index("[") + 1:line.rindex("]")]
            try:
                return [float(v) for v in s.replace("[", "").replace(
                    "]", "").split(",") if v.strip()]
            except ValueError:
                return None
    return None


def _run_genbab(cfg, row, net, name, lo, hi, Cm, Am, dm, strict, is_box,
                label, remaining, ph):
    import e24_ops as O
    t = time.time()
    O.install_bp_hook(cfg["bp"])
    O.install_tool_patches(final_ibp=False, depth_factor=cfg["depth"])
    m, rows, rhs = build_genbab_model(cfg, net, Cm, Am, dm)
    big = net.widths[0] >= 784
    c = O.genbab_config(max(remaining(), 1.0), bp=cfg["bp"],
                        batch_size=(16 if big else 64),
                        input_split=cfg["insplit"])
    ph["t_build"] = time.time() - t
    t = time.time()
    r = O.genbab_verify(m, lo, hi, rows, rhs, c, quiet=True)
    ph["t_verify"] = time.time() - t
    st = r["status"].lower()
    row["status_raw"] = r["status"]
    row["n_domains"] = 1 + int(r["n_domains"] or 0)
    row["n_split_rounds"] = r["n_split_rounds"]
    row["root_alpha"] = _parse_floats(r["log_full"], "initial alpha-crown bounds")
    row["root_crown"] = _parse_floats(r["log_full"], "initial CROWN bounds")
    row["bab_lb"] = r.get("bab_lb")
    row["all_node_split"] = "all nodes are split" in r["log_full"]
    if st.startswith("safe") or st == "verified":
        row["verdict"] = "PROVED"
    elif "unsafe" in st or "falsified" in st:
        cex = r["cex"]
        ok = False
        if cex is not None:
            cex = np.clip(np.asarray(cex, float), lo, hi)
            if is_box:
                v = _obj_vals(net, cex, Cm, Am, dm)[0]
                ok = bool(np.any(np.where(strict, v <= 0, v < 0)))
            else:
                ok = int(net.predict(cex[None])[0]) != int(label)
        if ok:
            row.update(verdict="FALSIFIED", source="genbab", cex_reexec=True,
                       cex=cex)
        else:
            row.update(verdict="UNKNOWN", cex_unconfirmed=True)
    else:
        row["verdict"] = "UNKNOWN"
    if is_box and b_rule(row) == "enclosure" and row["verdict"] == "PROVED":
        row["width_ratio_le"] = 1.0 + 2 * ENC_TOL


def b_rule(row):
    return row.get("rule")


# ====================================================================
#                 parent: launch, enforce 60 s, collect
# ====================================================================

def _done_keys(path):
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["method"], r["instance"], r["qi"]))
    return keys


def _load_snapshot():
    try:
        import psutil
        n = sum(1 for p in psutil.process_iter(["name"])
                if (p.info["name"] or "").lower().startswith("python"))
        return dict(cpu=psutil.cpu_percent(interval=0.2), n_python=n)
    except Exception:
        return None


def run(methods, instances=None, workers=WORKERS, out=ROWS, tasks=None):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out)
    if tasks is None:
        qs = [q for q in all_queries()
              if instances is None or q[0] in instances]
        tasks = []
        for i, (name, qi) in enumerate(qs):
            ms = [m for m in methods
                  if not (m in SMALL_ONLY and name in BIG)]
            k = i % max(1, len(ms))
            ms = ms[k:] + ms[:k]                    # rotate the order
            for m in ms:
                if (m, name, qi) not in done:
                    tasks.append((m, name, qi))
    print(f"[e24] {len(tasks)} runs, {workers} workers -> {out.name}",
          flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    running = []
    t0 = time.time()
    n_done = 0
    snap_t = 0.0
    with open(out, "a") as fh:
        while tasks or running:
            while tasks and len(running) < workers:
                m, name, qi = tasks.pop(0)
                op = SCRATCH / f"{m}__{name}__{qi}__{os.getpid()}.json"
                if op.exists():
                    op.unlink()
                ep = Path(str(op) + ".err")
                t_l = time.time()
                p = subprocess.Popen(
                    [PY, "-W", "ignore", str(_HERE / "e24_genbab.py"),
                     "child", m, name, str(qi), str(op), repr(t_l)],
                    stdout=subprocess.DEVNULL, stderr=open(ep, "w"),
                    env=env, cwd=str(ROOT))
                running.append((p, t_l, m, name, qi, op, ep))
            time.sleep(0.02)
            still = []
            for item in running:
                p, t_l, m, name, qi, op, ep = item
                el = time.time() - t_l
                rc = p.poll()
                if rc is None and el <= T_LIM:
                    still.append(item)
                    continue
                killed = False
                if rc is None:
                    p.kill()
                    p.wait()
                    killed = True
                wall = time.time() - t_l
                row = None
                if op.exists() and not killed:
                    row = json.loads(op.read_text())
                if row is None:
                    err = ""
                    try:
                        err = ep.read_text()[-2000:]
                    except Exception:
                        pass
                    row = dict(method=m, instance=name, qi=int(qi),
                               verdict=("TIMEOUT" if killed else "ERROR"),
                               error=None if killed else err)
                    if not killed and rc == 0:
                        row["verdict"] = "ERROR"
                if wall > T_LIM and row.get("verdict") != "TIMEOUT":
                    row["verdict_before_limit"] = row.get("verdict")
                    row["verdict"] = "TIMEOUT"
                row["wall"] = wall
                row["killed"] = killed
                row["returncode"] = rc
                row["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
                fh.write(json.dumps(row, default=_f) + "\n")
                fh.flush()
                for f_ in (op, ep):
                    try:
                        f_.unlink()
                    except Exception:
                        pass
                n_done += 1
            running = still
            if time.time() - snap_t > 300:
                snap_t = time.time()
                s = _load_snapshot()
                with open(RES / f"{ID}_load.jsonl", "a") as lf:
                    lf.write(json.dumps(dict(t=time.strftime(
                        "%Y-%m-%d %H:%M:%S"), snap=s, done=n_done,
                        left=len(tasks))) + "\n")
                print(f"[e24] {n_done} done, {len(tasks)} left, "
                      f"{time.time() - t0:.0f} s, load {s}", flush=True)
    print(f"[e24] finished {n_done} runs in {time.time() - t0:.0f} s",
          flush=True)


def register_checks():
    if REG.exists():
        return
    doc = __doc__
    s = doc[doc.index("Registered checks"):doc.index("Usage::")]
    REG.write_text(json.dumps(dict(
        registered=time.strftime("%Y-%m-%d %H:%M:%S"), checks=s,
        methods=METHODS, main=MAIN, ablations=ABLATIONS, t_lim=T_LIM,
        workers=WORKERS, enc_tol=ENC_TOL,
        queries="E18 subset (40 / 16 per instance), every CS1-CS4 box"),
        indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--methods", default=",".join(MAIN))
    ap.add_argument("--instances", default=None)
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    if a.stage == "child":
        m, name, qi, op, tl = a.rest
        child(m, name, int(qi), op, float(tl))
        return
    if a.stage == "run":
        register_checks()
        inst = None if a.instances is None else a.instances.split(",")
        run(a.methods.split(","), inst, a.workers)
        return
    import e24_stages as S
    getattr(S, a.stage)(a)


if __name__ == "__main__":
    main()
