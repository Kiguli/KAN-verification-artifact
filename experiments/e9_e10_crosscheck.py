"""Recorded E9-vs-E10 cross-check on the shared MNIST star queries.

The paper cites agreement between two independent implementations of the
sparse-star MNIST verification (E9's and E10's B4b arm). E10 ran before
results/e9_mnist.json existed, so its own C9 check could only match the
weight hashes; this script performs and RECORDS the actual margin
comparison the paper quotes, writing results/e9_e10_crosscheck.json.

Match key: (image index, eps numerator, tighten). Compared fields: verdict
and certified margin. The pass gate is exact agreement on verdicts and
max |margin difference| <= 1e-9 (both implementations are deterministic
float64 over identical weights, SHA-matched in their metas).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def rows_of(path, kind):
    data = json.loads((R / path).read_text())
    return [r for r in data.get("rows", []) if r.get("kind") == kind]


def main():
    e9 = rows_of("e9_mnist.json", "query")
    e10 = json.loads((R / "e10_competitors.json").read_text())["rows"]
    # B4b = E10's independent star-approx run on the E9 MNIST net
    # (weights SHA-matched in both metas); per-query rows carry
    # bound/verdict, the one 'agg' row is skipped.
    e10 = [r for r in e10 if r.get("bench") == "B4b" and
           r.get("method") == "star-approx" and "verdict" in r]

    def key(idx, eps):
        return (int(idx), int(round(float(eps) * 255)))

    have9 = {key(r["idx"], r["eps"]): r for r in e9
             if r.get("arm") == "cubic" and r.get("tighten") is True}

    matches, worst, verdict_mismatch = [], 0.0, 0
    for r in e10:
        k = key(r["idx"], r["eps"])
        if k not in have9:
            continue
        a = have9[k]
        dm = abs(float(a["margin"]) - float(r["bound"]))
        vm = a["status"] != r["verdict"]
        worst = max(worst, dm)
        verdict_mismatch += int(vm)
        matches.append({"idx": k[0], "eps255": k[1],
                        "e9_margin": a["margin"], "e10_bound": r["bound"],
                        "abs_diff": dm,
                        "e9_status": a["status"], "e10_verdict": r["verdict"]})

    out = {
        "meta": {
            "purpose": "recorded cross-check of E9 vs E10 shared MNIST star "
                       "queries (paper Sec. on scale); weights SHA-matched "
                       "in the respective metas",
            "n_matched": len(matches),
            "worst_abs_margin_diff": worst,
            "verdict_mismatches": verdict_mismatch,
            "passed": bool(len(matches) >= 40 and worst <= 1e-9
                           and verdict_mismatch == 0),
        },
        "rows": matches,
    }
    (R / "e9_e10_crosscheck.json").write_text(json.dumps(out, indent=1))
    print(f"matched {len(matches)} queries; worst |margin diff| = {worst:.3e};"
          f" verdict mismatches = {verdict_mismatch};"
          f" PASSED = {out['meta']['passed']}")


if __name__ == "__main__":
    main()
