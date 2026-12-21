"""Fact engine API for the solver. No language model of any kind.

    from api import fact_candidates, fact_filter
    fact_candidates("Name a country that ranks in its continent's top 5 by population")
      -> [(display, key, popularity, rank or None, pattern), ...]  most sitelinks first; [] when no query
    fact_filter("Name a country that ranks ...", ["Nigeria", "Malta", "Xyzzy"])
      -> array(["pass", "fail", "unknown"])

pass    = the string names an item in the engine's result;
fail    = it names a member of the prompt's class whose relevant facts are all present in the table and
          contradict the prompt (e.g. a known country outside its continent's top 5);
unknown = anything else (not in the table, not a class member, or a fact is missing). Use like spelling rules:
          cull "fail", keep "unknown".

The index loads once per process (FX.load: ~25 s, see fact-engine.md for memory); later calls take
well under a few seconds. Set FX_MAX_SHARDS to load only part of the table (tests).
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fx_exec import Engine, Result  # noqa: E402
from fx_index import FX, norm_key  # noqa: E402
from fx_parse import parse_fact  # noqa: E402

_ENGINE: Engine | None = None
_DISAMBIG = re.compile(r"\s*\([^()]*\)\s*$")  # trailing " (planet)" style disambiguation suffix


def engine() -> Engine:
    global _ENGINE
    if _ENGINE is None:
        ms = os.environ.get("FX_MAX_SHARDS")
        _ENGINE = Engine(FX.load(max_shards=int(ms) if ms else None))
    return _ENGINE


def _query(text: str) -> tuple[dict | None, Result | None]:
    eng = engine()  # first: it registers the label-backed helpers parse_fact uses (case restoration, kinds)
    q = parse_fact(text)
    return q, (eng.run(q) if q else None)


def fact_candidates(text: str, max_terms: int = 5000, views: dict[str, float] | None = None) -> list[tuple]:
    """(display, normalised key, popularity, rank or None, pattern) for the prompt's fact query.

    popularity = number of sitelinks, or sitelinks * (1 + log10(1 + views)) when a views dict
    {normalised key: views} is given (e.g. the project's pageviews for the title)."""
    q, res = _query(text)
    if res is None:
        return []
    fx, out, seen = engine().fx, [], set()
    for r in res.rows[:max_terms]:
        disp = _DISAMBIG.sub("", fx.labels[r] or fx.enwiki[r] or "").strip()  # "Mercury (planet)" -> "Mercury"
        if not disp:
            continue
        k = norm_key(disp)
        if k in seen:
            continue
        seen.add(k)
        pop = float(fx.sitelinks[r])
        if views and k in views:
            pop *= 1.0 + np.log10(1.0 + views[k])
        out.append((disp, k, pop, res.rank.get(int(r)), q["patterns"][0]))
    return out


def fact_query_info(text: str) -> dict | None:
    """What the engine knows about the prompt's query, or None when there is no query.

    {"pattern", "patterns", "v2" (schema v2 sub-patterns used), "closed" (the result is the exact answer set:
    small and complete, e.g. members of a band, provinces of a country, a rank; else open), "n_terms", "n_base"
    (class size before filters), "coverage" ({property: share of class rows that have it}),
    "all_have_property" (every coverage >= 0.9), "why", "resolved" (False: a name or class was not found)}"""
    q, res = _query(text)
    if q is None:
        return None
    if res is None:
        return {"pattern": q["patterns"][0], "patterns": q["patterns"],
                "v2": sorted({f["v2"] for f in q["filters"] if f.get("v2")}), "closed": False, "n_terms": 0,
                "resolved": False}
    return {**res.info, "resolved": True}


def fact_alternates(text: str, max_terms: int = 5000) -> list[list[str]]:
    """Per candidate (same order as fact_candidates without views): label, enwiki title, aliases."""
    _, res = _query(text)
    if res is None:
        return []
    fx = engine().fx
    return [fx.name_strings(r) for r in res.rows[:max_terms] if fx.labels[r] or fx.enwiki[r]]


def _decidable(fx: FX, row: int, filters: list[dict]) -> bool:
    for f in filters:
        k = f["k"]
        if k == "place":
            if not f.get("coarse"):  # sub-national P131 chains are too often incomplete to prove a "fail"
                return False
            props = ["P495", "P27", "P17"] if f.get("mode") == "from" else ["P17", "P30", "P131"]
            if not any(len(fx.p[p].of(row)) for p in props):
                return False
        elif k == "rel":
            if not any(len(fx.p[p].of(row)) for p in f["props"]):
                return False
        elif k in ("num", "num_ref", "rank"):
            if np.isnan(fx.num[f["prop"]][row]):
                return False
        elif k == "time":
            if all(np.isnan(fx.num[p][row]) for p in f["props"]):
                return False
        elif k == "status":
            if np.isnan(fx.num[f["prop"]][row]):  # an absent end date is not evidence
                return False
        elif k == "position":
            if not len(fx.p["P641"].of(row)):
                return False
        elif k not in ("capital",):  # schema v2 kinds (count, currency, award, members, parts): never "fail"
            return False
    return True


def fact_filter(text: str, strings: list[str]) -> np.ndarray:
    """'pass' / 'fail' / 'unknown' per string (see module docstring)."""
    out = np.full(len(strings), "unknown", dtype=object)
    _, res = _query(text)
    if res is None or not strings:
        return out
    fx = engine().fx
    keys = [norm_key(s) for s in strings]
    hits = fx.lookup([k for k in keys if k])
    in_res = set(fx.qid[res.rows].tolist())
    base = set(fx.qid[res.base].tolist()) if res.base is not None else set()
    for i, k in enumerate(keys):
        qs = hits.get(k, [])
        if not qs:
            continue
        if any(q in in_res for q in qs):
            out[i] = "pass"
            continue
        members = [q for q in qs if q in base]
        if members and all(_decidable(fx, fx.row(q), res.filters) for q in members):
            out[i] = "fail"
    return out


if __name__ == "__main__":
    t0 = time.time()
    engine()
    print(f"load {time.time() - t0:.1f}s", flush=True)
    demo = sys.argv[1:] or ["Name a country that ranks in its continent's top 5 by population"]
    for text in demo:
        t1 = time.time()
        c = fact_candidates(text)
        t2 = time.time()
        f = fact_filter(text, [x[0] for x in c[:50]] + ["Malta", "Belgium", "Xyzzy"])
        t3 = time.time()
        print(f"{text[:60]!r}: {len(c)} terms ({t2 - t1:.2f}s), filter of {len(f)} ({t3 - t2:.2f}s) "
              f"-> {dict(zip(*np.unique(f.astype(str), return_counts=True)))}; first {c[:3]}", flush=True)
