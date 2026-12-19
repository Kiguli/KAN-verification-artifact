"""E22's rule for MILP verdicts applied to the optimized PWA-MILP of Table 2.

Table 2's PWA-MILP column is the optimized piece allocation (E21
``dp-opt-relu``, K = 4) run under E20's 60 s end-to-end budget (E20 member
``pwa-opt-K4``).  HiGHS does not expose its search tree, so, as in E22, a
MILP verdict is accepted only if an independent certificate of the same query
is re-established in outward-rounded arithmetic: every proof of
``pwa-opt-K4`` must be a query that E22 proves rigorously (``proves_r``), and
every enclosure it reports must contain a validated sound enclosure of the
same box.  Writes ``results/e22_validate_pwa_opt_budget.json``.

Usage::

    python experiments/e22_validate_pwa_opt_budget.py
"""
import collections
import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"


def _jl(name):
    with open(RES / name, encoding="utf8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


opt = [r for r in _jl("e20_budget_runs.jsonl") if r["member"] == "pwa-opt-K4"]
proved = collections.defaultdict(list)
encl = collections.defaultdict(list)
for r in _jl("e22_validate_rows.jsonl"):
    k = (r.get("instance"), r.get("qid"))
    if r.get("proves_r") and r.get("rule") != "enclosure":
        proved[k].append(r["member"])
    if r.get("rule") == "enclosure" and r.get("sound_r") and r.get("cert_r"):
        encl[k].append((r["member"], r["cert_r"]))

n_proof = n_ok = 0
missing = []
n_enc = n_enc_ok = 0
enc_bad = []
for r in opt:
    k = (r["instance"], r.get("qid"))
    if r["verdict"] in ("ROBUST", "PROVED"):
        n_proof += 1
        if proved.get(k):
            n_ok += 1
        else:
            missing.append(k)
    elif r["verdict"] == "ENCLOSED":
        n_enc += 1
        cert = r["cert"]
        ok_by = []
        for m, cr in encl.get(k, []):
            if all(cert[f][0] <= cr[f][0] and cert[f][1] >= cr[f][1] for f in cert):
                ok_by.append(m)
        if ok_by:
            n_enc_ok += 1
        else:
            enc_bad.append(k)
out = dict(n_proofs=n_proof, n_with_validated_certificate=n_ok, missing=missing[:20],
           n_enclosures=n_enc, n_enclosures_containing_a_validated_enclosure=n_enc_ok,
           enclosures_not_covered=enc_bad)
print(json.dumps(out, indent=1))
with open(RES / "e22_validate_pwa_opt_budget.json", "w") as fh:
    json.dump(out, fh, indent=1)
