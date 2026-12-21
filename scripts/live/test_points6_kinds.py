"""Checks for the switched kind-term path of solve.py --policy points6 (KRILLION_FACT_KINDS=1 and
POINTS6_KIND_TERMS=1 -> data/models/points6_kinds3; points6-facts.md, "Kind index providers"; points6_kinds2 stays
loadable through POINTS6_MODEL_DIR).

    python scripts/live/test_points6_kinds.py        (sets both switches itself; loads the dev pack and fact index)

Made-up prompts only; no game, site, locked-test or fresh prompt is used.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.update(KRILLION_FACT_KINDS="1", POINTS6_KIND_TERMS="1")
os.environ.pop("POINTS6_MODEL_DIR", None)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import points6_closed as CL  # noqa: E402
import points6_core as C6  # noqa: E402

TRIES = 16
KIND = "Name a type of noodle"
FACT = "Name a country in Europe"
_S = {}


def scorer():
    if "s" not in _S:
        from points6_solve import Scorer6
        _S["s"] = Scorer6(history="dev", threads=3)
    return _S["s"]


def test_switch_selects_kinds3_and_default_stays() -> None:
    """Both switches -> points6_kinds3 (kind-index config in its kind model); either unset -> data/models/points6;
    POINTS6_MODEL_DIR=points6_kinds2 -> no kind-index config (class lookup only). Fresh processes."""
    assert C6.kinds_on() and C6.MODEL_DIR.name == "points6_kinds3" and CL.REPLAN_PATH.parent == C6.MODEL_DIR
    assert C6.kind_config() is not None
    code2 = (f"import sys; sys.path.insert(0, r'{HERE}'); import points6_core as C6; "
             "print(C6.MODEL_DIR.name, C6.kind_config() is None, C6._kindx_terms('Name a type of noodle', None))")
    env = {**os.environ, "POINTS6_MODEL_DIR": str(C6.MODEL_DIR.parent / "points6_kinds2")}
    r = subprocess.run([sys.executable, "-c", code2], capture_output=True, text=True, env=env, cwd=str(HERE))
    assert r.stdout.strip() == "points6_kinds2 True []", r.stdout + r.stderr
    code = f"import sys; sys.path.insert(0, r'{HERE}'); import points6_core as C6; print(C6.MODEL_DIR.name)"
    for drop in ("KRILLION_FACT_KINDS", "POINTS6_KIND_TERMS"):
        env = {k: v for k, v in os.environ.items() if k != drop}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(HERE))
        assert r.stdout.strip() == "points6", r.stdout + r.stderr


def test_kind_prompt_uses_kind_model_and_factors() -> None:
    s6 = scorer()
    assert s6.use_facts and s6.km is not None and s6.rp is not None, s6.why
    assert C6.kind_query(KIND), "made-up kind prompt is not resolved by the kind lookup"
    r = s6.score(KIND, TRIES)
    f = r["facts"]
    assert isinstance(s6.km, dict) and "_all" in s6.km, type(s6.km)
    assert f["term_source"] in ("kind:wpcat", "kind:med", "kind:fx_kinds") and f["n_terms"] > 0, f
    assert np.array_equal(r["adaptive"]["mult6"], s6.rp.mult_kind(f["term_source"]))
    assert "prio6" not in r["adaptive"]  # no closed-set rule on kind terms
    seq = [r["answers"][j] for j in r["order"][:TRIES]]
    assert len(set(seq)) == len(seq)


def test_unresolved_prompt_is_the_plain_points6_round() -> None:
    """No fact pattern and no kind terms: source None, the points6 round (not the points5 fallback)."""
    s6 = scorer()
    text = "Name something you take to the beach"
    assert C6.engine_terms_src(text)[1] is None
    r = s6.score(text, TRIES)
    assert "fallback" not in r["facts"] or not str(r["facts"]["fallback"] or "").startswith("fact step failed"), r["facts"]
    assert r["facts"]["n_terms"] == 0 and r["facts"]["term_source"] is None, r["facts"]


def test_fact_prompt_uses_fact_model() -> None:
    s6 = scorer()
    r = s6.score(FACT, TRIES)
    assert r["facts"]["term_source"] == "fact" and r["facts"]["n_terms"] > 0
    assert np.array_equal(r["adaptive"]["mult6"], s6.rp.mult(r["facts"]["pattern"]))


def test_second_provider_plugs_in() -> None:
    """A provider appended to KIND_PROVIDERS answers prompts the first leaves; its tag is the source; a tag
    not yet fitted (no factors in replan.json) gives no terms in the solver: the round is the plain one."""
    fake = [("Alpha", "alpha", 10.0, None), ("Beta", "beta", 3.0, None)]
    keep = list(C6.KIND_PROVIDERS)
    C6.KIND_PROVIDERS.append(("toy", lambda text, pat: fake if "zzq" in text else []))
    try:
        text = "Name a zzq thing"
        pat, src, terms = C6.engine_terms_src(text)
        assert (src, terms) == ("kind:toy", fake), (pat, src)
        assert C6.engine_terms_src(FACT)[1] == "fact"
        s6 = scorer()
        assert s6.rp.mult_kind("kind:toy") is None
        r = s6.score(text, TRIES)
        assert r["facts"]["term_source"] is None and r["facts"]["n_terms"] == 0 and not np.any(r["src"])
    finally:
        C6.KIND_PROVIDERS[:] = keep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}", flush=True)
