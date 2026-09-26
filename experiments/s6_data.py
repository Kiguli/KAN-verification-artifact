"""Shared loaders, palette and provenance for the Section 6 generators.

Used by ``experiments/fig_section6.py`` (Figure 2) and
``experiments/tab_section6.py`` (Tables 2, 3, B.1, B.2).  Both scripts read
ONLY cached measurement rows under ``results/*.json`` (plus the benchmark
release metadata ``benchmarks/index.json`` / ``benchmarks/props/*.json`` for
Table B.1); no number is typed by hand.  Every value that lands in a figure or
a table is recorded by :class:`Prov` with its source file, row filter, field
and reducer, and dumped to a JSON sidecar.

The palette is read (not retyped) from ``experiments/gen_hero_tikz.py``'s
``COLORS`` dict, so Figure 1 and the Section 6 floats share one definition.
"""

import ast
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BENCH = ROOT / "benchmarks"


# ------------------------------------------------------------------ palette

def _hero_colors():
    """``COLORS`` of gen_hero_tikz.py, parsed with ast (no import side effects)."""
    src = (ROOT / "experiments" / "gen_hero_tikz.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "COLORS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("COLORS not found in gen_hero_tikz.py")


HERO = _hero_colors()
HEX = {k: "#" + v for k, v in HERO.items()}
# member -> colour (Figure 1's FAMILY mapping)
C_IBP, C_CROWN, C_PWA = HEX["mibp"], HEX["mcrown"], HEX["mpwa"]
C_STAR, C_EXACT = HEX["mhyb"], HEX["mexact"]
C_ROB, C_FAL, C_UNK = HEX["srob"], HEX["sfal"], HEX["sunk"]
INK, MUT = HEX["ink"], HEX["mut"]
MEMBER_HEX = {  # bare hex (for LaTeX \textcolor[HTML])
    "ibp": HERO["mibp"], "crown": HERO["mcrown"], "pwa": HERO["mpwa"],
    "star": HERO["mhyb"], "exact": HERO["mexact"],
    "rob": HERO["srob"], "fal": HERO["sfal"], "unk": HERO["sunk"],
    "ink": HERO["ink"]}


# ------------------------------------------------------------------ loading

@lru_cache(maxsize=None)
def load(name):
    """``results/<name>.json`` as a dict (cached)."""
    with open(RESULTS / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def rows(_src, **filt):
    """Rows of ``results/<name>.json`` whose fields equal ``filt``.

    A filter value may be a set/tuple/list (membership) or a callable
    (predicate on the field value)."""
    out = []
    for r in load(_src)["rows"]:
        ok = True
        for k, v in filt.items():
            x = r.get(k)
            if callable(v):
                ok = v(x)
            elif isinstance(v, (set, tuple, list)):
                ok = x in v
            else:
                ok = x == v
            if not ok:
                break
        if ok:
            out.append(r)
    return out


def one(_src, **filt):
    """The unique row matching ``filt`` (raises otherwise)."""
    r = rows(_src, **filt)
    if len(r) != 1:
        raise LookupError(f"{_src} {filt}: {len(r)} rows")
    return r[0]


@lru_cache(maxsize=None)
def bench_index():
    with open(BENCH / "index.json", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def bench_props(name):
    with open(BENCH / "props" / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def filt_str(_src, **filt):
    parts = []
    for k, v in filt.items():
        if callable(v):
            v = getattr(v, "__doc__", None) or "<predicate>"
        elif isinstance(v, (set, tuple, list)):
            v = "{" + ",".join(map(str, sorted(v, key=str))) + "}"
        parts.append(f"{k}={v}")
    return f"results/{_src}.json rows[" + ", ".join(parts) + "]"


# --------------------------------------------------------------- provenance

class Prov:
    """Per-value provenance: key -> {value, source, field, reducer, ...}."""

    def __init__(self):
        self.items = {}

    def put(self, key, value, source, field=None, reducer=None,
            denominator=None, **extra):
        rec = dict(value=value, source=source)
        if field is not None:
            rec["field"] = field
        if reducer is not None:
            rec["reducer"] = reducer
        if denominator is not None:
            rec["denominator"] = denominator
        rec.update(extra)
        self.items[key] = rec
        return value

    def dump(self, path, meta):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(meta=meta, items=self.items), f, indent=1,
                      sort_keys=False, default=_jsonable)
            f.write("\n")


def _jsonable(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:  # pragma: no cover
        pass
    raise TypeError(type(x))


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None
