"""Checks for solve.py --policy points6 (points6_core, points6_solve.Scorer6; dev history pack).

    python scripts/live/test_points6_solve.py        (loads the points5 dev pack and the fact index: 1-2 min)

Made-up prompts only; no game, site, locked-test or fresh prompt is used.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import points5_adaptive_play as AP5  # noqa: E402
import points6_core as C6  # noqa: E402
from points5_serve import Scorer  # noqa: E402

TRIES = 16
FACT = "Name a country in Europe"
POSITION = "Name a position in baseball"
PLAIN = "Name a fruit that starts with the letter P"
_S6 = {}


def scorer():
    if "s" not in _S6:
        from points6_solve import Scorer6
        _S6["s"] = Scorer6(history="dev", threads=3)
    return _S6["s"]


def all_rejected(prep: dict) -> list[str]:
    st = AP5.start_from(prep)
    out, g = [], AP5.next_guess(st, None)
    while g is not None:
        out.append(g)
        g = AP5.next_guess(st, "rejected")
    return out


def test_missing_index_falls_back() -> None:
    """No slim index -> facts() is None with a reason (fresh process, empty cache dir)."""
    with tempfile.TemporaryDirectory() as d:
        code = ("import sys; sys.path.insert(0, r'%s'); import points6_core as C6; "
                "print(C6.facts() is None, '|', C6.facts_error())" % HERE)
        env = {**os.environ, "FX_CACHE_DIR": d}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(HERE))
        assert r.stdout.startswith("True |") and "no slim fact index" in r.stdout, r.stdout + r.stderr


def test_fallback_equals_points5() -> None:
    """Facts unavailable -> exactly the points5 order and adaptive data (fact prompt and plain prompt)."""
    s6 = scorer()
    keep = s6.use_facts, s6.em
    try:
        s6.use_facts, s6.em = False, None
        for text in (FACT, PLAIN):
            a, b = s6.score(text, TRIES), Scorer.score(s6, text, TRIES)
            assert a["order"] == b["order"] and a["answers"] == b["answers"], text
            assert np.allclose(a["Q"], b["Q"]) and np.allclose(a["adaptive"]["Q"], b["adaptive"]["Q"]), text
            assert a["adaptive"]["answers"] == b["adaptive"]["answers"] and a["adaptive"]["first"] == b["adaptive"]["first"]
    finally:
        s6.use_facts, s6.em = keep


def test_cull_removes_failer_keeps_unknown() -> None:
    s6 = scorer()
    assert s6.use_facts, f"fact index needed for this test: {C6.facts_error()}"
    st = C6.facts().fact_filter(FACT, ["Japan", "Xyzzy Land", "France"])
    assert list(st) == ["fail", "unknown", "pass"], st
    fail = C6.fact_fail(FACT, ["Japan", "Xyzzy Land", "France"])
    assert fail.tolist() == [True, False, False]
    keep = s6.cull_pats
    try:  # the served model enables the cull for no pattern (points6-facts.md); force it for the mechanism
        s6.cull_pats = {C6.query_pattern(FACT)}
        r = s6.score(FACT, TRIES)
    finally:
        s6.cull_pats = keep
    assert r["facts"]["n_fact_fail"] > 0
    assert "Japan" not in r["answers"], "a known failing candidate must be culled"
    status = C6.facts().fact_filter(FACT, r["answers"])
    assert (status == "unknown").sum() > 0, "unknown candidates must stay"


def test_engine_terms_in_guesses() -> None:
    s6 = scorer()
    assert s6.em is not None, s6.why
    r = s6.score(POSITION, TRIES)
    assert r["facts"]["n_terms"] > 0
    src = [int(r["src"][j]) for j in r["order"][:TRIES]]
    assert any(x > 0 for x in src), "engine terms must appear among the guesses"


def test_replanning_never_repeats_and_play_loads() -> None:
    s6 = scorer()
    preps = {}
    for rid, text in (("p1", FACT), ("p2", POSITION), ("p3", PLAIN)):
        r = s6.score(text, TRIES)
        g = all_rejected(r["adaptive"])
        assert len(g) == len(set(g)) == TRIES, (text, len(g), len(set(g)))
        assert g[0] == r["answers"][r["order"][0]], "first adaptive guess = first fixed guess"
        preps[rid] = r["adaptive"]
    import play
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.points6.adaptive.npz"
        AP5.dump(preps, path)
        ad, tries = play.load_adaptive(path, None, None)
        assert ad is not None and tries == TRIES and ad.AP is AP5, "points6 file must route to points5_adaptive_play"
        for rid in preps:
            typed = [ad.next(rid, i, ["zz-fixed"]) for i in range(TRIES)]
            assert rid not in ad.fallback and len(set(typed)) == TRIES, rid


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}", flush=True)
