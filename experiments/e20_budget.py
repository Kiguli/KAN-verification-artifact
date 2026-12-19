"""E20 -- one end-to-end wall-clock budget for every method (rebuttal).

Question (two reviewers): under a *common* end-to-end limit of 60 s, measured
from loading the released network/property files to the verdict and including
every model build, ReLU conversion, relaxation set-up, alpha-CROWN
initialisation and the counterexample attack a method relies on, and enforced
identically for native and converted methods, do the Table 2 and Appendix C.9
(E18) results and the method ranking change?

Harness
-------
* **Workers.**  At most 8 persistent worker processes (OMP/MKL/OPENBLAS = 1,
  ``torch.set_num_threads(1)``): ``native`` workers (Python 3.10, NumPy/SciPy/
  HiGHS + PyTorch 2.12) run the KAN-native members, ``relu`` workers (the
  alpha,beta-CROWN venv, Python 3.11) run the E18 converted-network methods.
  Library import and one warm-up call happen when a worker starts, before it
  takes any job; that per-process cost is recorded and charged to no query.
* **Jobs.**  A native job is one (member, query): the worker loads the released
  files afresh (``bench_v2.load``: net npz, property json, query npz), builds
  what the member needs once per network (the exact MILP's region table), and
  runs the member.  A converted job is one (query, refinement s) with a list
  of methods: the worker loads the released files and converts the network
  with E18's own conversion (instance-wide ranges, as published) -- the
  *prefix* -- and then runs the methods one after the other; the measured
  prefix is charged **in full to every method** of the job.
* **Budget, enforced from outside.**  The parent timestamps, on its own clock,
  the job's dispatch, the end of the prefix and the start and end of every
  method (events streamed by the worker).  Strict end-to-end time of a method
  = prefix + its own run (load / conversion / build / attack / init / verify,
  all of it).  A method whose strict time exceeds 60 s is a **TIMEOUT**, scored
  as not proved, for native and converted methods alike.  The parent kills
  the worker process (``TerminateProcess``) when a method's *own* run exceeds
  60 s -- for native jobs the prefix is milliseconds, so this is the strict
  limit up to the load time; for converted jobs it is the amortised limit
  below -- and re-queues the job's remaining methods in a fresh process (which
  pays the prefix again).  A method that returns after its strict deadline is
  scored TIMEOUT exactly as if it had been killed there.
* **Amortised view (secondary).**  Network load + conversion paid once per
  network: amortised time = own run + prefix / (#queries of that network in the
  method's query set); amortised verdict = the returned verdict when the own
  run is within 60 s.
* **Attacks and samples are paid.**  beta-CROWN tries the attack point first,
  so its jobs run the attack (``common.attack_margin`` /
  ``mnist.attack_margin_hd``, same seeds as E15/E19) before branch and bound.
  The other members prove from their bound alone and consult the attack (box
  queries: the 20,000-point sampler) only to turn a failed proof into a
  re-executed counterexample, so their jobs run it after a failed proof.  The
  soundness checks compare against the attack margins and samples recorded by
  E15 (not timed: that is the checking apparatus, not the method).

beta-CROWN configurations
-------------------------
``bab-beta-crown``           (i) as published (E19: attack, then BaB with its
                             internal 60 s limit checked between subdomains),
                             now under the strict budget.
``bab-beta-crown-anytime``   (ii) NEW configuration: plain CROWN; if it proves,
                             stop.  Else the CROWN candidate and the attack;
                             else E19's BaB (alpha-CROWN root bound, then
                             branching) with its internal limit set to the
                             remaining strict budget minus 3 s.
``abcrown-anytime``          the released alpha,beta-CROWN with its own
                             documented ``bab/timeout`` option set to the
                             remaining strict budget minus 5 s (degree-3
                             conversions, where the prefix is not negligible;
                             on degree-1 conversions it equals the published
                             setting up to the millisecond prefix).

Checks (registered in ``results/e20_budget_registered.json`` before the run):
see ``CHECKS`` below.  Interpreters: ``E20_PY_NATIVE`` (the Python 3.10
environment of E15/E19) and ``E20_PY_RELU`` (the alpha,beta-CROWN environment
of E18); both default to the current interpreter.  Usage::

    python experiments/e20_budget.py register
    python experiments/e20_budget.py run [--phase a|b|c|all] [--workers 8]
    python experiments/e20_budget.py render
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

ROOT = _HERE.parent
RES = ROOT / "results"
ID = "e20_budget"
RUNS = RES / f"{ID}_runs.jsonl"
LOAD = RES / f"{ID}_load.jsonl"
WLOG = RES / f"{ID}_workers.jsonl"
REG = RES / f"{ID}_registered.json"
if os.environ.get("E20_PILOT"):            # smoke tests write elsewhere
    _P = Path(os.environ["E20_PILOT"])
    _P.mkdir(parents=True, exist_ok=True)
    RUNS, LOAD, WLOG = (_P / "runs.jsonl", _P / "load.jsonl",
                        _P / "workers.jsonl")

# interpreters: the native members run under the Python 3.10 environment of
# E15/E19, the converted methods under the alpha,beta-CROWN environment of E18
PY_NATIVE = os.environ.get("E20_PY_NATIVE", sys.executable)
PY_RELU = os.environ.get("E20_PY_RELU", sys.executable)
SCRATCH = Path(os.environ.get(
    "E20_SCRATCH", str(Path(tempfile.gettempdir()) / "e20_scratch")))

BUDGET = 60.0              # strict end-to-end seconds per (method, query)
PREFIX_CAP_NATIVE = 60.0   # a native load longer than the budget is a TIMEOUT
PREFIX_CAP_RELU = 1200.0   # conversion may exceed the budget (amortised view)
ANYTIME_MARGIN = 3.0       # (ii): internal BaB limit = remaining budget - 3 s
ABC_ANYTIME_MARGIN = 5.0
BAB_TIME = 60.0            # (i): E19's internal limit, unchanged
ALPHA_ITERS = 100          # E19
ATTACK_SEED_784 = 707      # E15 / E19
N_SAMP_BOX, SAMP_SEED = 20000, 7
MAX_WORKERS = 8
# depth-2 MNIST conversion takes ~300 s and does not depend on the query
# (instance-wide ranges): it is run literally on the first LITERAL_D2 queries
# per refinement and loaded from that conversion's pickle on the others.
LITERAL_D2 = 2

NATIVE_ROBUST_PWL = ["ibp", "ibp-elide", "crown", "crown-best", "star-exact",
                     "star-approx", "exact-milp", "alpha-crown",
                     "bab-beta-crown", "bab-beta-crown-anytime"]
NATIVE_ROBUST_CUB = ["ibp", "ibp-elide", "crown", "crown-best", "star-hybrid",
                     "star-approx", "pwa-milp-K4", "pwa-opt-K4", "alpha-crown",
                     "bab-beta-crown", "bab-beta-crown-anytime"]
NATIVE_784 = ["ibp", "ibp-elide", "crown", "crown-best", "star-approx",
              "alpha-crown", "bab-beta-crown", "bab-beta-crown-anytime"]
NATIVE_BOX_PWL = ["ibp", "crown", "star-exact", "star-approx", "exact-milp",
                  "alpha-crown", "bab-beta-crown", "bab-beta-crown-anytime"]
NATIVE_BOX_CUB = ["ibp", "crown", "star-hybrid", "star-approx", "pwa-milp-K4",
                  "pwa-opt-K4",
                  "alpha-crown", "bab-beta-crown", "bab-beta-crown-anytime"]
# Amendment (2026-11-10, after registration): member "pwa-opt-K4" is the
# optimized-allocation PWA-MILP of Schwartz et al. as reimplemented in E21
# (variant dp-opt-relu: Bellman-DP breakpoints, knapsack allocation, ReLU-sum
# encoding; K = 4 pieces per edge on average), built and solved by E21's code
# (HiGHS core, presolve off, MIP feasibility tolerance 1e-6 for that encoding,
# dual bound kept, E15's node/time limits per solve) under E20's 60 s
# end-to-end rule.  Added so that Table 2 can report the original method.
# cheap first; the methods most likely to hit the limit last (a kill re-queues
# the job's remaining methods, which then pay the prefix again)
RELU_ORDER = ["relu-ibp", "relu-crown", "lirpa-crown", "relu-astar",
              "lirpa-alpha", "relu-milp", "abcrown", "abcrown-anytime",
              "relu-star"]

CHECKS = [
    ("C1 budget", "no scored (non-TIMEOUT) verdict has a strict end-to-end time "
     "above 60 s on the parent's clock, and every kill happens within 2 s of "
     "its deadline"),
    ("C2 reproduction", "every E20 run of a published configuration that "
     "completes within its kill limit returns the published verdict (E15, E19, "
     "E18 rows; star-approx at 784 inputs: the E9/E12a/E12b verdict), and the "
     "same bound to 1e-9 (relative to max(1,|bound|)) where the member has no "
     "wall-clock-dependent stopping rule; differences are listed"),
    ("C3 soundness", "no certified robustness bound exceeds the E15 attack "
     "margin by more than 1e-6, and every certified box enclosure contains the "
     "E15 sampled range up to 1e-7"),
    ("C4 counterexamples", "every FALSIFIED verdict carries a counterexample "
     "re-executed on the KAN"),
    ("C5 consistency", "no query is ROBUST/PROVED for one run and FALSIFIED "
     "for another (any member, configuration, view)"),
    ("C6 workers", "at most 8 worker processes alive at any time, each with "
     "one thread (env vars and torch.set_num_threads(1) recorded by the "
     "worker)"),
    ("C7 amortised", "amortised proved count >= strict proved count for every "
     "(row, method)"),
    ("C8 certified accuracy", "certified accuracy <= certified robustness of "
     "the prediction for every (row, member); equal on MNIST, Fashion-MNIST "
     "and depth-2 MNIST, whose points are correctly classified"),
    ("C9 coverage", "every planned (method, query) has exactly one scored row "
     "(completed, TIMEOUT or ERROR); every ERROR is listed"),
    ("C10 machine load", "the load log is recorded every 30 s during the "
     "runs; foreign Python processes (other agents) are reported, not "
     "assumed absent"),
]


def _f(v):
    import numpy as np
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray):
        return [_f(x) for x in v.tolist()]
    return v


# =====================================================================
#                              the plan
# =====================================================================

def plan():
    """Every job, with its phase: (a) 784-input rows (native + converted),
    (b) the E18 paired queries up to 30 inputs (native + converted), (c) the
    rest of Table 2 (native)."""
    import bench_v2 as BV
    import numpy as np
    e18 = json.loads((RES / "e18_relu_compare.json").read_text())
    subsets = e18["meta"]["subsets"]
    jobs = []
    for name in BV.INSTANCES:
        net, spec, arrays = BV.load(name)
        big = net.widths[0] >= 784
        pwl = BV.is_pwl_name(name)
        cls = spec["type"] == "cls"
        n = len(arrays["q_eps"]) if cls else len(BV.box_queries(spec))
        paired = set(subsets[name]["selected"])
        if cls:
            ms = NATIVE_784 if big else (NATIVE_ROBUST_PWL if pwl
                                         else NATIVE_ROBUST_CUB)
        else:
            ms = NATIVE_BOX_PWL if pwl else NATIVE_BOX_CUB
        for qi in range(n):
            ph = "a" if big else ("b" if qi in paired else "c")
            for m in ms:
                jobs.append(dict(env="native", phase=ph, name=name, qi=qi,
                                 kind="robust" if cls else "box",
                                 members=[m], n_net=n))
            if big and pwl and qi in paired:
                # E18's KAN star-exact at 784 inputs (cap 4096 stars)
                jobs.append(dict(env="native", phase=ph, name=name, qi=qi,
                                 kind="robust", members=["star-exact-784"],
                                 n_net=len(paired)))
        # converted methods on the paired queries
        if pwl:
            s_vals = [None]
        elif big:
            s_vals = [1, 4]
        else:
            s_vals = [1, 2, 4, 8]
        for k, qi in enumerate(sorted(paired)):
            for s in s_vals:
                ms = relu_methods(name, s, big, pwl, cls, spec, qi)
                if not ms:
                    continue
                conv = "literal"
                if name == "mnist-depth2-cubic" and k >= LITERAL_D2:
                    conv = "cached"
                jobs.append(dict(env="relu", phase="a" if big else "b",
                                 name=name, qi=qi,
                                 kind="robust" if cls else "box", s=s,
                                 members=ms, conv=conv, n_net=len(paired)))
    return jobs


def relu_methods(name, s, big, pwl, cls, spec, qi):
    """E18's methods at refinement s (``relu_robust`` / ``relu_box`` and
    ``relu_methods``), the '-glob' error-box ablation excluded."""
    ms = ["relu-ibp", "relu-crown", "lirpa-crown", "lirpa-alpha"]
    if not big:
        ms.append("relu-astar")
    complete = s is None or s in (1, 4) or big
    if complete:
        if not big or pwl:
            ms += ["relu-star", "relu-milp"]
        abc = True
        if not cls:
            import bench_v2 as BV
            b = BV.box_queries(spec)[qi]
            abc = b["rule"] != "enclosure"
        if abc:
            ms.append("abcrown")
            if not pwl:
                ms.append("abcrown-anytime")
    return [m for m in RELU_ORDER if m in ms]


def job_keys(job):
    out = []
    for m in job["members"]:
        out.append((job["name"], job["qi"], m, job.get("s")))
    return out


# =====================================================================
#                         worker side (common)
# =====================================================================

class Chan:
    """The worker's protocol channel (the original stdout); fd 1 itself is
    sent to the null device so that library prints cannot corrupt it."""

    def __init__(self):
        self.out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
        nul = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nul, 1)
        sys.stdout = open(os.devnull, "w")

    def send(self, **kw):
        self.out.write(json.dumps(kw, default=_f) + "\n")
        self.out.flush()


class Ctx:
    """Per-method stage recorder (worker clock) + remaining strict budget."""

    def __init__(self, chan, prefix_secs):
        self.chan = chan
        self.prefix = prefix_secs
        self.t0 = time.perf_counter()
        self.cur = None
        self.tc = self.t0
        self.stages = {}

    def stage(self, name):
        now = time.perf_counter()
        if self.cur is not None:
            self.stages[self.cur] = self.stages.get(self.cur, 0.0) + now - self.tc
        self.cur, self.tc = name, now
        self.chan.send(ev="stage", stage=name)

    def close(self):
        self.stage("_end")
        self.stages.pop("_end", None)
        return {k: float(v) for k, v in self.stages.items()}

    def left(self):
        """Remaining strict end-to-end budget (prefix charged)."""
        return BUDGET - self.prefix - (time.perf_counter() - self.t0)


def _misclassified(net, x, label):
    import numpy as np
    return int(net.predict(np.asarray(x, float)[None, :])[0]) != int(label)


# =====================================================================
#                       native members (Python 3.10)
# =====================================================================

def native_imports():
    import numpy as np                                      # noqa: F401
    import torch
    torch.set_num_threads(1)
    import bench_v2 as BV                                   # noqa: F401
    import common as C                                      # noqa: F401
    import crown_member as CM                               # noqa: F401
    import alpha_crown_member as AC                         # noqa: F401
    import beta_crown_member as BC                          # noqa: F401
    import e13_crown as E13                                 # noqa: F401
    import e15_matrix as E15                                # noqa: F401
    import e19_native_crown as E19                          # noqa: F401
    import e6_milp as E6                                    # noqa: F401
    import e10_competitors as E10                           # noqa: F401
    import mnist as MN                                      # noqa: F401
    import kanverify                                          # noqa: F401


def native_warmup():
    """One tiny call of each code path (lazy library initialisation), on the
    first annulus query; charged to no query."""
    import bench_v2 as BV
    import crown_member as CM
    import alpha_crown_member as AC
    import beta_crown_member as BC
    net, spec, arrays = BV.load("e1-annulus-cubic")
    q = BV.robust_queries(spec, arrays)[0]
    CM.margin(net, q["lo"], q["hi"], q["label"])
    AC.alpha_margin(net, q["lo"], q["hi"], q["label"], iters=2)
    BC.bab_margin(net, q["lo"], q["hi"], q["label"], time_limit=0.5)


class Robust:
    """Lazy attack + E15's verdict rule for one robustness query."""

    def __init__(self, ctx, net, q):
        self.ctx, self.net, self.q = ctx, net, q
        self.att = None

    def attack(self):
        import numpy as np
        import common as C
        import mnist as MN
        if self.att is None:
            self.ctx.stage("attack")
            q, net = self.q, self.net
            if net.widths[0] >= 784:
                am, ax = MN.attack_margin_hd(net, q["x0"], q["eps"], q["label"],
                                             seed=ATTACK_SEED_784 + q["idx"])
            else:
                am, ax = C.attack_margin(net, q["x0"], q["eps"], q["label"])
            self.att = (float(am), np.asarray(ax, float))
        return self.att

    def verdict(self, bound, own_x=None, own_src=None):
        """E15._robust_verdict with the attack run only when needed."""
        import numpy as np
        q, net = self.q, self.net
        lo, hi, label = q["lo"], q["hi"], q["label"]
        if bound is not None and bound > 0:
            return "ROBUST", None, None
        if own_x is not None:
            x = np.clip(np.asarray(own_x, float), lo, hi)
            if _misclassified(net, x, label):
                return "FALSIFIED", own_src, True
        am, ax = self.attack()
        if am < 0 and ax is not None:
            x = np.clip(ax, lo, hi)
            if _misclassified(net, x, label):
                return "FALSIFIED", "attack", True
        return "UNKNOWN", None, None


def native_robust(m, ctx, net, q, extra):
    import numpy as np
    import bench_v2 as BV
    import crown_member as CM
    import alpha_crown_member as AC
    import beta_crown_member as BC
    import e13_crown as E13
    import e15_matrix as E15
    import e6_milp as E6
    import e10_competitors as E10
    from kanverify import box_star, reach, verify_from_stars
    from kanverify.lpstatus import milp_dual_bound
    R = Robust(ctx, net, q)
    x0, eps, label, lo, hi = q["x0"], q["eps"], q["label"], q["lo"], q["hi"]
    row = {}
    ctx.stage("verify")
    if m in ("ibp", "ibp-elide"):
        olo, ohi, boxes = E13.ibp_boxes(net, lo, hi)
        b = (E13.ibp_margin(olo, ohi, label) if m == "ibp"
             else E13.ibp_elide_margin(net, boxes, label))
        v, src, ok = R.verdict(b)
    elif m in ("crown", "crown-best"):
        stk = CM.crown_stack(net, lo, hi, intermediates="crown")
        mm = CM.margin(net, lo, hi, label, stack=stk)
        if m == "crown-best":
            me = CM.margin(net, lo, hi, label, elide=True, stack=stk)
            best = max(mm["bound"], me["bound"])
            mm = mm if mm["bound"] >= best else me
        b = mm["bound"]
        v, src, ok = R.verdict(b, mm["x"], "crown-argmin")
    elif m.startswith("star-") and m != "star-exact-784" and \
            net.widths[0] < 784:
        mode = m[5:]
        tname = BV.task_arm(extra["name"])[0]
        inp = box_star(lo, hi)
        stars, st = reach(net, inp, mode=mode, max_stars=BV.MAX_STARS[tname],
                          tighten=True)
        r = verify_from_stars(net, stars, st, inp, x0, eps, label)
        cex = r.counterexample
        ok = (None if cex is None else bool(
            E15._in_box(cex, lo, hi) and _misclassified(net, cex, label)))
        v, src, b = r.status, None, r.margin
        if v == "FALSIFIED":
            src = "star" if ok else None
        row.update(stars_out=int(st.stars_out),
                   split_truncated=bool(st.split_truncated))
    elif m == "star-approx":                                 # 784 inputs
        b = BV.approx784_margin(net, lo, hi, label)
        v, src, ok = R.verdict(b)
    elif m == "star-exact-784":
        b, v, src, ok = None, None, None, None
        try:
            inp = box_star(lo, hi)
            stars, st = reach(net, inp, mode="exact", max_stars=4096,
                              tighten=True)
            r = verify_from_stars(net, stars, st, inp, x0, eps, label)
            ok = (None if r.counterexample is None else bool(
                _misclassified(net, r.counterexample, label)))
            v, b = r.status, r.margin
            src = "star" if ok else None
        except RuntimeError as exc:
            v = "UNKNOWN"
            row.update(capped=str(exc)[:200])
    elif m == "exact-milp":
        geo = extra["geo"]
        prob = E6.build_milp(net, geo, x0, eps)
        fun, dual, bx, st_ = np.inf, np.inf, None, 0
        for j in range(net.widths[-1]):
            if j == label:
                continue
            res, _ = E6.solve_margin(prob, label, j)
            st_ = max(st_, int(res.status))
            db = milp_dual_bound(res, "E20.exact-milp")
            if db is None or not np.isfinite(db):
                dual = None
            elif dual is not None:
                dual = min(dual, float(db))
            if res.fun is not None and float(res.fun) < fun:
                fun, bx = float(res.fun), res.x[prob["x_in"]].copy()
        b = dual
        if dual is not None and dual > 0:
            v, src, ok = "ROBUST", None, None
        else:
            # E15: the MILP argmin only (no attack fallback)
            v, src, ok = "UNKNOWN", None, None
            if bx is not None:
                x = np.clip(bx, lo, hi)
                if _misclassified(net, x, label):
                    v, src, ok = "FALSIFIED", "milp-argmin", True
        row.update(milp_status=st_, margin_fun=_f(fun))
    elif m == "pwa-milp-K4":
        bd = E10.build_pwa_milp(net, lo, hi, E15.K_PWA)
        best, bx, capped, nofin = np.inf, None, 0, 0
        for j in range(net.widths[-1]):
            if j == label:
                continue
            r = E15._pwa_solve(bd, E10.milp_margin(bd, label, j), 1,
                               net.widths[0])
            capped += int(r["capped"])
            if r["bound"] is None:
                nofin += 1
                best = None
                break
            if r["bound"] < best:
                best = r["bound"]
                bx = None if r["x"] is None else r["x"][:net.widths[0]]
        b = best
        v, src, ok = R.verdict(best, bx, "pwa-argmin")
        row.update(n_capped=capped, n_no_dual=nofin)
    elif m == "pwa-opt-K4":
        import e21_pwa_opt as E21
        ctx.stage("build")
        bd = E21.build(net, lo, hi, E15.K_PWA, "dp-opt-relu")
        ctx.stage("milp")
        best, bx, capped, nofin = np.inf, None, 0, 0
        for j in range(net.widths[-1]):
            if j == label:
                continue
            r = E21._solve_small(bd, E10.milp_margin(bd, label, j), 1,
                                 net.widths[0])
            capped += int(r["capped"])
            if r["bound"] is None:
                nofin += 1
                best = None
                break
            if r["bound"] < best:
                best = r["bound"]
                bx = None if r["x"] is None else r["x"][:net.widths[0]]
        b = best
        v, src, ok = R.verdict(best, bx, "pwa-argmin")
        row.update(n_capped=capped, n_no_dual=nofin,
                   n_bin=int(bd["n_bin"]), n_pieces=int(bd["n_pieces"]))
    elif m == "alpha-crown":
        r = AC.alpha_margin(net, lo, hi, label, iters=ALPHA_ITERS)
        b = r["bound"]
        v, src, ok = R.verdict(b, r["x"], "alpha-argmin")
        row.update(bound_init=_f(r["bound_init"]))
    elif m == "bab-beta-crown":
        am, ax = R.attack()
        ctx.stage("bab")
        r = BC.bab_margin(net, lo, hi, label, time_limit=BAB_TIME, attack_x=ax)
        v, b, src, ok = _bab_verdict(r, net, lo, hi, label)
        row.update(timed_out_internal=bool(r["timed_out"]),
                   n_domains=int(r["n_domains"]), bound_root=_f(r["bound_root"]))
    elif m == "bab-beta-crown-anytime":
        ctx.stage("crown")
        stk = CM.crown_stack(net, lo, hi, intermediates="crown")
        mm = CM.margin(net, lo, hi, label, stack=stk)
        b = mm["bound"]
        if b > 0:
            v, src, ok, by = "ROBUST", None, None, "crown"
        else:
            v, by = None, None
            x = np.clip(np.asarray(mm["x"], float), lo, hi)
            if _misclassified(net, x, label):
                v, src, ok, by = "FALSIFIED", "crown-argmin", True, "crown"
            if v is None:
                am, ax = R.attack()
                if am < 0 and _misclassified(net, np.clip(ax, lo, hi), label):
                    v, src, ok, by = "FALSIFIED", "attack", True, "attack"
            if v is None:
                T = ctx.left() - ANYTIME_MARGIN
                if T <= 0:
                    v, src, ok, by = "UNKNOWN", None, None, "budget"
                else:
                    ctx.stage("bab")
                    r = BC.bab_margin(net, lo, hi, label, time_limit=T,
                                      attack_x=None)
                    v, b2, src, ok = _bab_verdict(r, net, lo, hi, label)
                    b = b2 if b2 is not None else b
                    by = ("alpha-root" if (v == "ROBUST" and
                                           int(r["n_domains"]) <= 1)
                          else "bab")
                    row.update(n_domains=int(r["n_domains"]),
                               timed_out_internal=bool(r["timed_out"]),
                               bab_time_limit=float(T))
        row.update(decided_by=by)
    else:
        raise KeyError(m)
    row.update(bound=_f(b), verdict=v, witness_source=src, cex_confirmed=ok)
    if R.att is not None:
        row["attack_margin_run"] = R.att[0]
    return row


def _bab_verdict(r, net, lo, hi, label):
    """E19 ``bab_robust``: a FALSIFIED verdict only with a re-executed cex."""
    import numpy as np
    cex = r.get("cex")
    ok = None
    v = r["verdict"]
    if v == "FALSIFIED":
        ok = bool(cex is not None and np.all(cex >= lo - 1e-12)
                  and np.all(cex <= hi + 1e-12)
                  and _misclassified(net, cex, label))
        if not ok:
            v = "UNKNOWN"
    return v, _f(r["bound"]), r.get("witness_source"), ok


class Boxq:
    """Lazy sampler + E15's box verdict rule for one box query."""

    def __init__(self, ctx, net, spec, b):
        import e15_matrix as E15
        self.ctx, self.net, self.b = ctx, net, b
        self.funs = E15._functional(spec, b)
        self.samp = None
        self.sv = None

    def sample(self):
        import e13_crown as E13
        import e15_matrix as E15
        if self.samp is None:
            self.ctx.stage("sample")
            b, net = self.b, self.net
            U = E13.sample_box(net, b["lo"], b["hi"], N_SAMP_BOX, SAMP_SEED)
            Z = net.forward(U)
            samp = {}
            for fn in self.funs:
                v = U @ fn[1] + Z @ fn[2] + fn[3]
                samp[fn[0]] = (float(v.min()), float(v.max()))
            self.samp = samp
            self.sv = E15._box_verdict(b["rule"], b["threshold"], b["target"],
                                       samp, samp)[1]
        return self.samp, self.sv

    def verdict(self, cert, exact_wit_fn=None, extra_cex=False):
        import e15_matrix as E15
        b = self.b
        if b["rule"] == "enclosure":
            return "ENCLOSED", None, None
        v, _ = E15._box_verdict(b["rule"], b["threshold"], b["target"], cert,
                                cert)
        if v is not None:
            return v, None, None
        _, sv = self.sample()
        if sv:
            return "FALSIFIED", "sample", True
        if extra_cex:
            return "FALSIFIED", "bab-reexecuted", True
        if exact_wit_fn is not None and exact_wit_fn(self.samp) is not None:
            return "FALSIFIED", "milp-argmin", True
        return "UNKNOWN", None, None

    def interval(self, zlo, zhi):
        import e15_matrix as E15
        b = self.b
        return {fn[0]: E15._interval_of(fn, b["lo"], b["hi"], zlo, zhi)
                for fn in self.funs}


def native_box(m, ctx, net, spec, b, extra):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    import bench_v2 as BV
    import crown_member as CM
    import alpha_crown_member as AC
    import beta_crown_member as BC
    import e13_crown as E13
    import e15_matrix as E15
    import e19_native_crown as E19
    import e6_milp as E6
    import e10_competitors as E10
    from kanverify import Star, box_star, hull, reach
    from kanverify.lpstatus import milp_dual_bound
    B = Boxq(ctx, net, spec, b)
    funs = B.funs
    lo, hi = b["lo"], b["hi"]
    n_in, n_out = net.widths[0], net.widths[-1]
    row = {}
    wit_fn, extra_cex = None, False
    ctx.stage("verify")
    if m == "ibp":
        zlo, zhi, _ = E13.ibp_boxes(net, lo, hi)
        cert = B.interval(zlo, zhi)
    elif m == "crown":
        zlo, zhi = CM.output_box(net, lo, hi, intermediates="crown")
        cert = B.interval(zlo, zhi)
    elif m.startswith("star-"):
        mode = m[5:]
        tname = BV.task_arm(extra["name"])[0]
        stars, st = reach(net, box_star(lo, hi), mode=mode,
                          max_stars=BV.MAX_STARS[tname], tighten=True)
        if all(not np.any(fn[1]) for fn in funs):
            zlo, zhi = hull(stars, n_out)
            cert = B.interval(zlo, zhi)
        else:
            cert = {}
            for fn in funs:
                _, au, az, cc = fn
                vl, vh = [], []
                for s in stars:
                    E = np.zeros(s.n_pred)
                    E[:n_in] = au
                    w = az @ s.V + E
                    ss = Star(np.array([az @ s.c + cc]), w[None, :], s.C, s.d)
                    l_, h_ = ss.bounds()
                    vl.append(float(l_[0]))
                    vh.append(float(h_[0]))
                cert[fn[0]] = (min(vl), max(vh))
        row.update(stars_out=int(st.stars_out),
                   split_truncated=bool(st.split_truncated))
    elif m == "exact-milp":
        geo = extra["geo"]
        x0 = (lo + hi) / 2.0
        ev = (hi - lo) / 2.0 + E15.MILP_BOX_WIDEN
        prob = E6.build_milp(net, geo, x0, ev)
        con = LinearConstraint(prob["A"], prob["clb"], prob["cub"])
        bnd = Bounds(prob["v_lb"], prob["v_ub"])
        cert, st_, pts = {}, 0, []
        for fn in funs:
            _, au, az, cc = fn
            c = np.zeros(prob["nvar"])
            c[prob["x_in"]] += au
            c[prob["x_out"]] += az
            ends = []
            for sense in (1.0, -1.0):
                res = milp(sense * c, constraints=con,
                           integrality=prob["integ"], bounds=bnd)
                st_ = max(st_, int(res.status))
                db = milp_dual_bound(res, "E20.exact-milp-box")
                if db is None or not np.isfinite(db):
                    ends.append(-sense * np.inf)
                else:
                    ends.append(sense * float(db) + cc)
                if res.x is not None:
                    xs = np.clip(res.x[prob["x_in"]], lo, hi)
                    zz = net.forward(xs[None, :])[0]
                    pts.append((fn[0], float(au @ xs + az @ zz + cc), xs))
            cert[fn[0]] = (ends[0], ends[1])

        def wit_fn(samp):
            # E15's rule, replayed in the order the optimisers were found
            reexec = {k: list(v) for k, v in samp.items()}
            for k, val, xs in pts:
                reexec[k][0] = min(reexec[k][0], val)
                reexec[k][1] = max(reexec[k][1], val)
                rx = {kk: tuple(vv) for kk, vv in reexec.items()}
                if E15._box_verdict(b["rule"], b["threshold"], b["target"],
                                    rx, rx)[1]:
                    return xs
            return None
        row.update(milp_status=st_)
    elif m == "pwa-milp-K4":
        bd = E10.build_pwa_milp(net, lo, hi, E15.K_PWA)
        zlo, zhi = np.full(n_out, -np.inf), np.full(n_out, np.inf)
        capped, nofin = 0, 0
        for qq in range(n_out):
            for sense in (1, -1):
                r = E15._pwa_solve(bd, E10.milp_out(bd, qq), sense, n_in)
                capped += int(r["capped"])
                if r["bound"] is None:
                    nofin += 1
                    continue
                if sense == 1:
                    zlo[qq] = r["bound"]
                else:
                    zhi[qq] = r["bound"]
        cert = B.interval(zlo, zhi)
        row.update(n_capped=capped, n_no_dual=nofin)
    elif m == "pwa-opt-K4":
        import e21_pwa_opt as E21
        ctx.stage("build")
        bd = E21.build(net, lo, hi, E15.K_PWA, "dp-opt-relu")
        ctx.stage("milp")
        zlo, zhi = np.full(n_out, -np.inf), np.full(n_out, np.inf)
        capped, nofin = 0, 0
        for qq in range(n_out):
            for sense in (1, -1):
                r = E21._solve_small(bd, E10.milp_out(bd, qq), sense, n_in)
                capped += int(r["capped"])
                if r["bound"] is None:
                    nofin += 1
                    continue
                if sense == 1:
                    zlo[qq] = r["bound"]
                else:
                    zhi[qq] = r["bound"]
        cert = B.interval(zlo, zhi)
        row.update(n_capped=capped, n_no_dual=nofin,
                   n_bin=int(bd["n_bin"]), n_pieces=int(bd["n_pieces"]))
    elif m == "alpha-crown":
        Cm, Am, dm = E19.box_objectives(funs)
        r = AC.alpha_objectives(net, lo, hi, Cm, Am, dm, iters=ALPHA_ITERS)
        cert = {fn[0]: (float(r["lb"][2 * i]), float(-r["lb"][2 * i + 1]))
                for i, fn in enumerate(funs)}
    elif m == "bab-beta-crown":
        samp, sv = B.sample()
        ctx.stage("bab")
        r = BC.bab_box(net, lo, hi, funs, b, samp, time_limit=BAB_TIME)
        cert = r["cert"]
        extra_cex = bool(r["verdict"] == "FALSIFIED" and r.get("cex") is not None)
        row.update(timed_out_internal=bool(r["timed_out"]),
                   n_domains=int(r["n_domains"]))
    elif m == "bab-beta-crown-anytime":
        ctx.stage("crown")
        zlo, zhi = CM.output_box(net, lo, hi, intermediates="crown")
        cert = B.interval(zlo, zhi)
        v0, _ = E15._box_verdict(b["rule"], b["threshold"], b["target"], cert,
                                 cert)
        by = "crown" if v0 is not None else None
        if v0 is None:
            samp, sv = B.sample()
            if sv:
                by = "sample"
            else:
                T = ctx.left() - ANYTIME_MARGIN
                if T <= 0:
                    by = "budget"
                else:
                    ctx.stage("bab")
                    r = BC.bab_box(net, lo, hi, funs, b, samp, time_limit=T)
                    # keep the tighter end of the two sound enclosures
                    cert = {k: (max(cert[k][0], r["cert"][k][0]),
                                min(cert[k][1], r["cert"][k][1]))
                            for k in cert}
                    extra_cex = bool(r["verdict"] == "FALSIFIED"
                                     and r.get("cex") is not None)
                    by = "bab"
                    row.update(n_domains=int(r["n_domains"]),
                               timed_out_internal=bool(r["timed_out"]),
                               bab_time_limit=float(T))
        row.update(decided_by=by)
    else:
        raise KeyError(m)
    v, src, ok = B.verdict(cert, wit_fn, extra_cex)
    row.update(verdict=v, witness_source=src, cex_confirmed=ok,
               bound=_f(E15._box_bound(b["rule"], b["threshold"], b["target"],
                                       cert)),
               cert={k: [float(a), float(c)] for k, (a, c) in cert.items()})
    return row


def native_job(chan, job):
    import bench_v2 as BV
    import e6_milp as E6
    t0 = time.perf_counter()
    name = job["name"]
    st = {}
    net, spec, arrays = BV.load(name)
    if job["kind"] == "robust":
        q = BV.robust_queries(spec, arrays)[job["qi"]]
    else:
        q = BV.box_queries(spec)[job["qi"]]
    st["load"] = time.perf_counter() - t0
    extra = dict(name=name)
    if any(m == "exact-milp" for m in job["members"]):
        t1 = time.perf_counter()
        extra["geo"] = [E6.region_affine(ly) for ly in net.layers]
        st["build"] = time.perf_counter() - t1
    prefix = time.perf_counter() - t0
    chan.send(ev="prefix", secs=prefix, stages=st)
    for m in job["members"]:
        chan.send(ev="start", m=m)
        ctx = Ctx(chan, prefix)
        if job["kind"] == "robust":
            row = native_robust(m, ctx, net, q, extra)
        else:
            row = native_box(m, ctx, net, spec, q, extra)
        row["stages"] = ctx.close()
        row["qid"] = q["qid"]
        chan.send(ev="result", m=m, row=row)


# =====================================================================
#                  converted methods (Python 3.11 venv)
# =====================================================================

def relu_imports():
    import e18_relu_compare as E18
    if not E18._torch_import():
        raise RuntimeError(E18._TORCH.get("error"))
    if not E18._abc_import():
        raise RuntimeError(E18._TORCH.get("abc_error"))
    import torch
    torch.set_num_threads(1)


def relu_warmup():
    """auto_LiRPA CROWN / alpha-CROWN and alpha,beta-CROWN once on a tiny
    ReLU net (lazy initialisation); charged to no query."""
    import numpy as np
    import e18_relu_compare as E18
    rng = np.random.default_rng(0)
    maps = [(rng.normal(size=(4, 2)), rng.normal(size=4)),
            (rng.normal(size=(2, 4)), rng.normal(size=2))]

    class _R:
        pass
    rn = _R()
    rn.maps, rn.n_x = maps, 2
    torch = E18._TORCH["torch"]
    model = E18.torch_model(rn, False)
    with E18._quiet():
        bm = E18._TORCH["BM"](model, torch.zeros(1, 2, dtype=torch.float64),
                              device="cpu",
                              bound_opts={"optimize_bound_args":
                                          {"iteration": 20}})
    Cm = np.array([[1.0, -1.0]])
    lo, hi = np.array([-0.1, -0.1]), np.array([0.1, 0.1])
    E18.lirpa_bounds(bm, lo, hi, Cm, "CROWN")
    E18.lirpa_bounds(bm, lo, hi, Cm, "alpha-CROWN")
    E18.abcrown_verify(model, lo, hi, Cm, np.array([-1e6]), 5.0)


def _conv_cache_path(name, s):
    return SCRATCH / "conv" / f"{name}_s{s}.pkl"


def relu_prefix(job):
    """Load the released files, convert with E18's own conversion."""
    import pickle
    import bench_v2 as BV
    import e18_relu_compare as E18
    t0 = time.perf_counter()
    name, s = job["name"], job.get("s")
    net, spec, arrays = BV.load(name)
    st = dict(load=time.perf_counter() - t0)
    t1 = time.perf_counter()
    cp = _conv_cache_path(name, s)
    if job.get("conv") == "cached" and cp.exists():
        rn = pickle.loads(cp.read_bytes())
        st["convert_cached_load"] = time.perf_counter() - t1
    else:
        if BV.is_pwl_name(name):
            rn = E18.convert_pwl(net)
        else:
            rng = E18.conversion_ranges(net, E18.all_query_boxes(name, spec,
                                                                 arrays))
            st["ranges"] = time.perf_counter() - t1
            rn = E18.convert_cubic(net, rng, s)
        st["convert"] = time.perf_counter() - t1
        if name == "mnist-depth2-cubic" and not cp.exists():
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(pickle.dumps(rn))
            os.replace(tmp, cp)
    return net, spec, arrays, rn, st, time.perf_counter() - t0


def _lirpa_module(rn, relational):
    import e18_relu_compare as E18
    torch = E18._TORCH["torch"]
    model = E18.torch_model(rn, relational)
    with E18._quiet():
        bm = E18._TORCH["BM"](model, torch.zeros(1, rn.D, dtype=torch.float64),
                              device="cpu",
                              bound_opts={"optimize_bound_args":
                                          {"iteration": 20}})
    return model, bm


def relu_robust_method(m, ctx, net, q, rn, s):
    """One E18 method on one robustness query (``relu_robust``'s block for
    that method, verbatim apart from the per-method split)."""
    import numpy as np
    import e18_relu_compare as E18
    R = Robust(ctx, net, q)
    lo, hi, label = q["lo"], q["hi"], q["label"]
    n_out = net.widths[-1]
    Cm, js = E18._robust_spec(n_out, label)
    n_x = rn.n_x
    row = {}
    ctx.stage("prep")
    vlo, vhi, s_prep = E18.input_box(rn, net, lo, hi, local=True)
    ctx.stage("verify")
    b, own_x, timeout = None, None, False
    if m == "relu-ibp":
        pre_i = E18.ibp(rn.maps, vlo, vhi)
        ol, oh = pre_i[-1]
        b = float(min(ol[label] - oh[j] for j in js))
    elif m == "relu-crown":
        pre_c = E18.crown_pre(rn.maps, vlo, vhi)
        lb, Lam = E18.backward(rn.maps, pre_c, len(rn.maps) - 1, Cm, vlo, vhi)
        jmin = int(np.argmin(lb))
        own_x = np.where(Lam[jmin] >= 0, vlo, vhi)[:n_x]
        b = float(lb.min())
    elif m == "relu-astar":
        pre_c = E18.crown_pre(rn.maps, vlo, vhi)
        clock = E18.Clock(E18.T_LIM - s_prep)
        try:
            st_, nnew = E18.relu_approx_star(rn.maps, vlo, vhi, pre_c, clock)
            best, arg = np.inf, None
            for j in js:
                w = np.zeros(n_out)
                w[label], w[j] = 1.0, -1.0
                v_, a_ = E18.star_min([st_], w, np.zeros(n_x), n_x, clock)
                if v_ < best:
                    best, arg = v_, a_
            b = float(best)
            own_x = None if arg is None else arg[:n_x]
        except E18.Timeout:
            timeout = True
    elif m in ("lirpa-crown", "lirpa-alpha"):
        ctx.stage("build")
        model, bm = _lirpa_module(rn, False)
        ctx.stage("verify")
        lbt, _ = E18.lirpa_bounds(bm, vlo, vhi, Cm,
                                  "CROWN" if m == "lirpa-crown"
                                  else "alpha-CROWN")
        b = float(lbt.min())
    elif m == "relu-star":
        pre_c = E18.crown_pre(rn.maps, vlo, vhi)
        clock = E18.Clock(E18.T_LIM - s_prep)
        try:
            stars, peak = E18.relu_exact_star(rn.maps, vlo, vhi, pre_c, clock)
            best, arg = np.inf, None
            for j in js:
                w = np.zeros(n_out)
                w[label], w[j] = 1.0, -1.0
                v_, a_ = E18.star_min(stars, w, np.zeros(n_x), n_x, clock)
                if v_ < best:
                    best, arg = v_, a_
            b, own_x = float(best), (None if arg is None else arg[:n_x])
            row.update(stars_out=len(stars))
        except E18.Timeout:
            timeout = True
        except RuntimeError as exc:
            timeout = True
            row.update(capped=str(exc)[:200])
    elif m == "relu-milp":
        pre_c = E18.crown_pre(rn.maps, vlo, vhi)
        nI = np.eye(n_out)
        olo, _ = E18.backward(rn.maps, pre_c, len(rn.maps) - 1, nI, vlo, vhi)
        ohi, _ = E18.backward(rn.maps, pre_c, len(rn.maps) - 1, -nI, vlo, vhi)
        clock = E18.Clock(E18.T_LIM - s_prep)
        mo = E18.relu_milp_model(rn.maps, vlo, vhi, pre_c, (olo, -ohi))
        dual, prim, wit, st_all, n_done = np.inf, np.inf, None, 0, 0
        try:
            for j in js:
                w = np.zeros(n_out)
                w[label], w[j] = 1.0, -1.0
                f_, db, x_, st_, nd = E18.relu_milp_min(mo, w, np.zeros(n_x),
                                                        n_x, clock)
                st_all = max(st_all, st_)
                dual = min(dual, db if db is not None else -np.inf)
                if st_ == 0 or (db is not None and db > 0):
                    n_done += 1
                if f_ is not None and f_ < prim:
                    prim, wit = f_, x_
                if st_ != 0 and not (db is not None and db > 0):
                    break
        except E18.Timeout:
            pass
        to = n_done < len(js)
        if to or (st_all != 0 and not dual > 0):
            # E18: a re-executed MILP incumbent still falsifies
            timeout = True
            if wit is not None:
                x = np.clip(np.asarray(wit[:n_x], float), lo, hi)
                if _misclassified(net, x, label):
                    row.update(bound=_f(dual if np.isfinite(dual) else None),
                               verdict="FALSIFIED",
                               witness_source="relu-milp-argmin",
                               cex_confirmed=True, internal_timeout=True)
                    return row
        else:
            b, own_x = float(dual), (None if wit is None else wit[:n_x])
        row.update(milp_status=st_all)
    elif m in ("abcrown", "abcrown-anytime"):
        model = E18.torch_model(rn, False)
        if m == "abcrown":
            T = max(E18.T_LIM - s_prep, 1.0)
        else:
            T = max(ctx.left() - ABC_ANYTIME_MARGIN, 1.0)
        status, secs, doms, cex = E18.abcrown_verify(model, vlo, vhi, Cm,
                                                     np.zeros(len(js)), T)
        kind = E18.abc_status(status)
        row.update(abc_status=status, bab_timeout=float(T), bab_domains=doms)
        if kind == "PROVED":
            row.update(verdict="ROBUST", bound=None, witness_source=None,
                       cex_confirmed=None)
            return row
        v_, src, ok = R.verdict(None, None if cex is None else cex[:n_x],
                                "abcrown-cex")
        if v_ != "FALSIFIED":
            v_ = "TIMEOUT-INTERNAL" if kind == "TIMEOUT" else "UNKNOWN"
        row.update(verdict=v_, bound=None, witness_source=src,
                   cex_confirmed=ok)
        return row
    else:
        raise KeyError(m)
    if timeout and b is None:
        row.update(verdict="TIMEOUT-INTERNAL", bound=None,
                   internal_timeout=True)
        return row
    v, src, ok = R.verdict(b, own_x, m + "-argmin")
    row.update(bound=_f(b), verdict=v, witness_source=src, cex_confirmed=ok)
    return row


def relu_box_method(m, ctx, net, spec, b, rn, s):
    """One E18 method on one box query (``relu_box``'s block)."""
    import numpy as np
    import e15_matrix as E15
    import e18_relu_compare as E18
    B = Boxq(ctx, net, spec, b)
    funs = B.funs
    lo, hi = b["lo"], b["hi"]
    n_out = net.widths[-1]
    n_x = rn.n_x
    row = {}
    ctx.stage("prep")
    vlo, vhi, s_prep = E18.input_box(rn, net, lo, hi, local=True)
    ctx.stage("verify")
    cert, wit_fn, timeout = None, None, False
    if m == "relu-ibp":
        pre_i = E18.ibp(rn.maps, vlo, vhi)
        cert = B.interval(*pre_i[-1])
    elif m in ("relu-crown", "relu-astar", "relu-star", "relu-milp"):
        pre_c = E18.crown_pre(rn.maps, vlo, vhi)
        if m in ("relu-crown", "relu-milp"):
            nI = np.eye(n_out)
            zlo, _ = E18.backward(rn.maps, pre_c, len(rn.maps) - 1, nI, vlo, vhi)
            zhi, _ = E18.backward(rn.maps, pre_c, len(rn.maps) - 1, -nI, vlo,
                                  vhi)
            zhi = -zhi
        if m == "relu-crown":
            cert = B.interval(zlo, zhi)
        elif m in ("relu-astar", "relu-star"):
            clock = E18.Clock(E18.T_LIM - s_prep)
            try:
                if m == "relu-astar":
                    st_, _ = E18.relu_approx_star(rn.maps, vlo, vhi, pre_c,
                                                  clock)
                    stars = [st_]
                else:
                    stars, _ = E18.relu_exact_star(rn.maps, vlo, vhi, pre_c,
                                                   clock)
                cert = {}
                for fn in funs:
                    _, au, az, cc = fn
                    mn, _ = E18.star_min(stars, az, au, n_x, clock)
                    mx, _ = E18.star_min(stars, -az, -au, n_x, clock)
                    cert[fn[0]] = (mn + cc, -mx + cc)
            except (E18.Timeout, RuntimeError) as exc:
                timeout = True
                if isinstance(exc, RuntimeError):
                    row.update(capped=str(exc)[:200])
        else:                                           # relu-milp
            clock = E18.Clock(E18.T_LIM - s_prep)
            mo = E18.relu_milp_model(rn.maps, vlo, vhi, pre_c, (zlo, zhi))
            pts = []
            try:
                cert = {}
                for fn in funs:
                    _, au, az, cc = fn
                    ends = []
                    for sense in (1.0, -1.0):
                        f_, db, x_, st_, nd = E18.relu_milp_min(
                            mo, sense * az, sense * au, n_x, clock)
                        if st_ != 0:
                            raise E18.Timeout()
                        ends.append(sense * db + cc)
                        if x_ is not None:
                            xs = np.clip(x_[:n_x], lo, hi)
                            zz = net.forward(xs[None, :])[0]
                            pts.append((fn[0], float(au @ xs + az @ zz + cc),
                                        xs))
                    cert[fn[0]] = (ends[0], ends[1])
            except E18.Timeout:
                timeout, cert = True, None

            def wit_fn(samp):
                reexec = {k: list(v) for k, v in samp.items()}
                for k, val, xs in pts:
                    reexec[k][0] = min(reexec[k][0], val)
                    reexec[k][1] = max(reexec[k][1], val)
                    rx = {kk: tuple(vv) for kk, vv in reexec.items()}
                    if E15._box_verdict(b["rule"], b["threshold"], b["target"],
                                        rx, rx)[1]:
                        return xs
                return None
    elif m in ("lirpa-crown", "lirpa-alpha"):
        ctx.stage("build")
        model, bm = _lirpa_module(rn, False)
        ctx.stage("verify")
        Cb = np.vstack([np.eye(n_out), -np.eye(n_out)])
        lbt, _ = E18.lirpa_bounds(bm, vlo, vhi, Cb,
                                  "CROWN" if m == "lirpa-crown"
                                  else "alpha-CROWN")
        cert = B.interval(lbt[:n_out], -lbt[n_out:])
    elif m in ("abcrown", "abcrown-anytime"):
        model = E18.torch_model(rn, True)
        rows_, rhs_ = E18.box_linear_spec(b, funs, n_out, n_x)
        if m == "abcrown":
            T = max(E18.T_LIM - s_prep, 1.0)
        else:
            T = max(ctx.left() - ABC_ANYTIME_MARGIN, 1.0)
        status, secs, doms, _ = E18.abcrown_verify(model, vlo, vhi, rows_,
                                                   rhs_, T)
        kind = E18.abc_status(status)
        row.update(abc_status=status, bab_timeout=float(T), bab_domains=doms)
        if kind == "PROVED":
            v = "PROVED"
            src = ok = None
        else:
            _, sv = B.sample()
            if sv:
                v, src, ok = "FALSIFIED", "sample", True
            else:
                v, src, ok = ("TIMEOUT-INTERNAL" if kind == "TIMEOUT"
                              else "UNKNOWN"), None, None
        row.update(verdict=v, bound=None, witness_source=src, cex_confirmed=ok)
        return row
    else:
        raise KeyError(m)
    if cert is None:
        row.update(verdict="TIMEOUT-INTERNAL", bound=None,
                   internal_timeout=bool(timeout))
        return row
    v, src, ok = B.verdict(cert, wit_fn)
    row.update(verdict=v, witness_source=src, cex_confirmed=ok,
               bound=_f(E15._box_bound(b["rule"], b["threshold"], b["target"],
                                       cert)),
               cert={k: [float(a), float(c)] for k, (a, c) in cert.items()})
    return row


def relu_job(chan, job):
    import bench_v2 as BV
    net, spec, arrays, rn, st, prefix = relu_prefix(job)
    if job["kind"] == "robust":
        q = BV.robust_queries(spec, arrays)[job["qi"]]
    else:
        q = BV.box_queries(spec)[job["qi"]]
    chan.send(ev="prefix", secs=prefix, stages=st)
    for m in job["members"]:
        chan.send(ev="start", m=m)
        ctx = Ctx(chan, prefix)
        if job["kind"] == "robust":
            row = relu_robust_method(m, ctx, net, q, rn, job.get("s"))
        else:
            row = relu_box_method(m, ctx, net, spec, q, rn, job.get("s"))
        row["stages"] = ctx.close()
        row["qid"] = q["qid"]
        row.update(n_x=int(rn.n_x), D=int(rn.D))
        chan.send(ev="result", m=m, row=row)


def worker_main(env):
    t0 = time.perf_counter()
    chan = Chan()
    try:
        if env == "native":
            native_imports()
        else:
            relu_imports()
        t_imp = time.perf_counter() - t0
        t1 = time.perf_counter()
        (native_warmup if env == "native" else relu_warmup)()
        t_warm = time.perf_counter() - t1
    except Exception as exc:                                  # noqa: BLE001
        chan.send(ev="fatal", error=f"{type(exc).__name__}: {exc}"[:500])
        return
    import torch
    chan.send(ev="ready", pid=os.getpid(), import_secs=t_imp,
              warmup_secs=t_warm, python=sys.version.split()[0],
              torch=torch.__version__, torch_threads=torch.get_num_threads(),
              omp=os.environ.get("OMP_NUM_THREADS"),
              mkl=os.environ.get("MKL_NUM_THREADS"),
              openblas=os.environ.get("OPENBLAS_NUM_THREADS"))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        try:
            (native_job if env == "native" else relu_job)(chan, job)
        except Exception as exc:                              # noqa: BLE001
            import traceback
            chan.send(ev="error", error=f"{type(exc).__name__}: {exc}"[:500],
                      tb=traceback.format_exc()[-2000:])
        chan.send(ev="done")


# =====================================================================
#                      parent: scheduler + kill
# =====================================================================

class Worker:
    def __init__(self, env, wid, q):
        self.env, self.wid = env, wid
        py = PY_NATIVE if env == "native" else PY_RELU
        envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                    PYTHONIOENCODING="utf-8")
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.errf = open(SCRATCH / f"worker_{env}_{wid}.log", "a")
        self.t_spawn = time.perf_counter()
        self.p = subprocess.Popen([py, str(Path(__file__).resolve()), "worker",
                                   env], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.errf,
                                  env=envv, cwd=str(ROOT), text=True,
                                  encoding="utf-8", bufsize=1)
        self.ready = False
        self.job = None
        threading.Thread(target=self._reader, args=(q,), daemon=True).start()

    def _reader(self, q):
        for line in self.p.stdout:
            line = line.strip()
            if line:
                try:
                    q.put((self, json.loads(line), time.perf_counter()))
                except json.JSONDecodeError:
                    q.put((self, dict(ev="garbage", line=line[:200]),
                           time.perf_counter()))
        q.put((self, dict(ev="eof"), time.perf_counter()))

    def send(self, job):
        self.job = dict(job=job, t_send=time.perf_counter(),
                        wall_send=time.time(), prefix=None, cur=None,
                        t_start=None, done=set(), stage=None, prefix_st=None)
        self.p.stdin.write(json.dumps(job) + "\n")
        self.p.stdin.flush()

    def kill(self):
        try:
            self.p.kill()
        except Exception:                                     # noqa: BLE001
            pass
        try:
            self.errf.close()
        except Exception:                                     # noqa: BLE001
            pass


def _sampler_proc():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([PY_RELU, str(Path(__file__).resolve()),
                             "sampler", str(os.getpid())],
                            stdout=subprocess.DEVNULL,
                            stderr=open(SCRATCH / "sampler.log", "a"),
                            cwd=str(ROOT))


def sampler_main(parent_pid):
    """CPU load and the Python processes present, every 30 s (psutil)."""
    import psutil
    parent_pid = int(parent_pid)
    psutil.cpu_percent(interval=None)
    while True:
        time.sleep(30)
        if not psutil.pid_exists(parent_pid):
            return
        try:
            cpu = psutil.cpu_percent(interval=None)
            wk, foreign, fpids = {}, [], {}
            for p in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
                n = (p.info.get("name") or "").lower()
                if "python" not in n:
                    continue
                cl = " ".join(p.info.get("cmdline") or [])
                if "e20_budget.py" in cl:
                    if " worker " in f" {cl} ":
                        wk[p.info["pid"]] = p.info["ppid"]
                    continue
                fpids[p.info["pid"]] = (p.info["ppid"], cl[-120:])
            # a venv python.exe is a redirector that starts the base
            # interpreter as its child: count a process only if its parent
            # is not itself one of the matched processes
            mine = sum(1 for pid, pp in wk.items() if pp not in wk)
            foreign = [cl for pid, (pp, cl) in fpids.items()
                       if pp not in fpids]
            vm = psutil.virtual_memory()
            rec = dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), cpu_percent=cpu,
                       n_python=mine + len(foreign) + 2, n_e20_workers=mine,
                       n_foreign_python=len(foreign),
                       foreign=sorted(set(foreign))[:12],
                       mem_used_gb=round(vm.used / 2 ** 30, 1),
                       load_cores=round(cpu / 100.0 * psutil.cpu_count(), 1))
            with open(LOAD, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:                                     # noqa: BLE001
            pass


def _done_keys():
    done = set()
    if RUNS.exists():
        for line in RUNS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("verdict") != "ERROR":
                    done.add((r["instance"], r["qi"], r["member"], r.get("s")))
    return done


def run(phases, workers, only=None, members=None, max_q=None):
    import bench_v2 as BV                                   # noqa: F401
    jobs = plan()
    if only:
        jobs = [j for j in jobs if j["name"] in only]
    if members:
        jobs = [dict(j, members=[m for m in j["members"] if m in members])
                for j in jobs]
        jobs = [j for j in jobs if j["members"]]
    if max_q is not None:
        seen = {}
        keep = []
        for j in jobs:
            k = (j["name"], j["env"])
            qs = seen.setdefault(k, [])
            if j["qi"] not in qs:
                if len(qs) >= max_q:
                    continue
                qs.append(j["qi"])
            keep.append(j)
        jobs = keep
    done = _done_keys()
    todo = {}
    for j in jobs:
        if j["phase"] not in phases:
            continue
        ms = [m for m in j["members"]
              if (j["name"], j["qi"], m, j.get("s")) not in done]
        if not ms:
            continue
        jj = dict(j, members=ms)
        todo.setdefault((j["phase"], j["env"]), []).append(jj)
    order = [ph for ph in "abc" if ph in phases]
    n_tot = sum(len(v) for v in todo.values())
    print(f"[e20] {n_tot} jobs to run in phases {order}, {workers} workers",
          flush=True)
    evq = queue.Queue()
    slots = [None] * workers
    t0 = time.perf_counter()
    sampler = _sampler_proc()
    n_res, n_kill, n_jobs, last_print = 0, 0, 0, 0
    fh = open(RUNS, "a")
    wlog = open(WLOG, "a")

    def next_job(env):
        for ph in order:
            lst = todo.get((ph, env))
            if lst:
                return lst.pop(0)
        return None

    def earliest_other(env):
        for ph in order:
            for e in ("native", "relu"):
                if todo.get((ph, e)):
                    return ph, e
        return None

    def requeue(w, job, ms):
        if ms:
            todo.setdefault((job["phase"], w.env), []).insert(
                0, dict(job, members=ms))

    def write_row(w, job, m, row, verdict_override=None, killed=False):
        J = w.job
        prefix = J["prefix"] if J["prefix"] is not None else \
            (time.perf_counter() - J["t_send"])
        own = row.pop("_own", None)
        strict = prefix + own if own is not None else None
        base = dict(instance=job["name"], qi=job["qi"], kind=job["kind"],
                    member=m, s=job.get("s"), env=job["env"],
                    phase=job["phase"], conv=job.get("conv"),
                    n_net=job["n_net"], prefix_secs=prefix,
                    prefix_stages=J["prefix_st"], own_secs=own,
                    strict_secs=strict, killed=killed, pid=w.p.pid,
                    wall_start=J["wall_send"])
        base.update(row)
        if verdict_override:
            base["verdict"] = verdict_override
        fh.write(json.dumps(base, default=_f) + "\n")
        fh.flush()

    try:
        while True:
            # fill free slots
            for i in range(workers):
                w = slots[i]
                if w is not None and (not w.ready or w.job is not None):
                    continue
                if w is None:
                    nxt = earliest_other("native")
                    if nxt is None:
                        continue
                    slots[i] = Worker(nxt[1], i, evq)
                    continue
                job = next_job(w.env)
                if job is None:
                    other = earliest_other(w.env)
                    if other is None:
                        continue
                    w.kill()
                    slots[i] = Worker(other[1], i, evq)
                    continue
                w.send(job)
                n_jobs += 1
            busy = [w for w in slots if w is not None]
            if not any(todo.values()) and all(w.job is None for w in busy
                                              if w.ready):
                if all(w.ready for w in busy):
                    break
            try:
                w, ev, tr = evq.get(timeout=0.05)
            except queue.Empty:
                w, ev = None, None
            if ev is not None and w in slots:
                e = ev.get("ev")
                if e == "ready":
                    w.ready = True
                    wlog.write(json.dumps(dict(ev, env=w.env, slot=w.wid,
                                               spawn_secs=tr - w.t_spawn,
                                               t=time.strftime("%H:%M:%S")))
                               + "\n")
                    wlog.flush()
                elif e == "fatal":
                    print(f"[e20] worker fatal: {ev}", flush=True)
                    raise SystemExit(1)
                elif e == "prefix" and w.job:
                    w.job["prefix"] = tr - w.job["t_send"]
                    w.job["prefix_st"] = ev.get("stages")
                elif e == "start" and w.job:
                    w.job["cur"], w.job["t_start"] = ev["m"], tr
                    w.job["stage"] = None
                elif e == "stage" and w.job:
                    w.job["stage"] = ev["stage"]
                elif e == "result" and w.job:
                    row = ev["row"]
                    row["_own"] = tr - w.job["t_start"]
                    write_row(w, w.job["job"], ev["m"], row)
                    w.job["done"].add(ev["m"])
                    w.job["cur"] = None
                    n_res += 1
                elif e == "error" and w.job:
                    job = w.job["job"]
                    m = w.job["cur"]
                    rest = [x for x in job["members"]
                            if x not in w.job["done"] and x != m]
                    for mm in ([m] if m else []) + \
                            ([] if m else rest):
                        write_row(w, job, mm, dict(
                            verdict="ERROR", error=ev.get("error"),
                            tb=ev.get("tb"),
                            _own=(tr - w.job["t_start"]) if m == mm and
                            w.job["t_start"] else None))
                    if m:
                        requeue(w, job, rest)
                elif e == "done":
                    w.job = None
                elif e == "eof":
                    if w.job is not None:
                        job = w.job["job"]
                        m = w.job["cur"]
                        rest = [x for x in job["members"]
                                if x not in w.job["done"] and x != m]
                        if m:
                            write_row(w, job, m, dict(
                                verdict="ERROR", error="worker died",
                                _own=tr - w.job["t_start"]))
                        requeue(w, job, rest)
                    slots[w.wid] = None
            # deadlines (the parent's clock)
            now = time.perf_counter()
            for i, w in enumerate(slots):
                if w is None or w.job is None:
                    continue
                J = w.job
                job = J["job"]
                if J["prefix"] is None:
                    cap = (PREFIX_CAP_NATIVE if job["env"] == "native"
                           else PREFIX_CAP_RELU)
                    if now - J["t_send"] > cap:
                        w.kill()
                        n_kill += 1
                        for m in job["members"]:
                            write_row(w, job, m, dict(
                                verdict="TIMEOUT", killed_stage="prefix",
                                kill_late=now - J["t_send"] - cap,
                                _own=None), killed=True)
                        slots[i] = None
                    continue
                if J["cur"] is not None and now - J["t_start"] > BUDGET:
                    w.kill()
                    n_kill += 1
                    m = J["cur"]
                    write_row(w, job, m, dict(
                        verdict="TIMEOUT", killed_stage=J["stage"],
                        kill_late=now - J["t_start"] - BUDGET,
                        _own=now - J["t_start"]), killed=True)
                    rest = [x for x in job["members"]
                            if x not in J["done"] and x != m]
                    requeue(w, job, rest)
                    slots[i] = None
            if n_res - last_print >= 500:
                last_print = n_res
                left = sum(len(v) for v in todo.values())
                print(f"[e20] {n_res} results, {n_kill} kills, {left} jobs "
                      f"queued, {time.perf_counter() - t0:8.0f} s",
                      flush=True)
    finally:
        for w in slots:
            if w is not None:
                w.kill()
        sampler.kill()
        fh.close()
        wl = dict(ev="run", phases=order, workers=workers,
                  wall_secs=time.perf_counter() - t0, n_jobs=n_jobs,
                  n_kills=n_kill, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        wlog.write(json.dumps(wl) + "\n")
        wlog.close()
        print(f"[e20] finished: {wl}", flush=True)


def register():
    """Write the registered checks and the plan size before any run."""
    jobs = plan()
    from collections import Counter
    c = Counter((j["phase"], j["env"]) for j in jobs)
    nm = Counter((j["phase"], j["env"]) for j in jobs for _ in j["members"])
    REG.write_text(json.dumps(dict(
        id=ID, registered=time.strftime("%Y-%m-%d %H:%M:%S"),
        budget_secs=BUDGET, max_workers=MAX_WORKERS,
        checks=[dict(id=a, criterion=b) for a, b in CHECKS],
        jobs={f"{k[0]}/{k[1]}": v for k, v in sorted(c.items())},
        method_runs={f"{k[0]}/{k[1]}": v for k, v in sorted(nm.items())},
        configs=dict(
            beta_i="as published (E19): attack, then BaB, internal limit 60 s "
                   "checked between subdomains",
            beta_ii="NEW anytime: plain CROWN, then CROWN candidate + attack, "
                    "then E19 BaB (alpha-CROWN root, then branching) with "
                    "internal limit = remaining budget - 3 s",
            abcrown_anytime="released alpha,beta-CROWN, bab/timeout = "
                            "remaining budget - 5 s (degree-3 conversions)")),
        indent=1))
    print(json.dumps(json.loads(REG.read_text())["method_runs"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "run", "worker", "sampler",
                                    "render", "plan"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--phase", default="all")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--only", default=None)
    ap.add_argument("--members", default=None)
    ap.add_argument("--max-q", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "worker":
        worker_main(a.arg)
    elif a.cmd == "sampler":
        sampler_main(a.arg)
    elif a.cmd == "register":
        register()
    elif a.cmd == "plan":
        jobs = plan()
        print(len(jobs), sum(len(j["members"]) for j in jobs))
    elif a.cmd == "run":
        if not REG.exists() and not os.environ.get("E20_PILOT"):
            raise SystemExit("register the checks first")
        ph = "abc" if a.phase == "all" else a.phase
        run(set(ph), min(a.workers, MAX_WORKERS),
            only=a.only.split(",") if a.only else None,
            members=a.members.split(",") if a.members else None,
            max_q=a.max_q)
    elif a.cmd == "render":
        import e20_render as R
        R.render()


if __name__ == "__main__":
    main()
