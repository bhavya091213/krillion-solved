"""Checks for kinds outside the hand class table: "type of X", multi-word kinds, filler adjectives, "X or Y",
origin + kind (plain asserts).

    python scripts/facts/test_fx_kinds.py            parser checks with a stub resolver (no index, a second)
    python scripts/facts/test_fx_kinds.py --engine   also the engine checks (loads the slim index)
    (or python -m pytest on this file; set FX_TEST_ENGINE=1 for the engine checks)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fx_parse as P  # noqa: E402

ENGINE = "--engine" in sys.argv or os.environ.get("FX_TEST_ENGINE") == "1"
if ENGINE:
    os.environ["KRILLION_FACT_KINDS"] = "1"  # the engine checks exercise the opt-in kind lookup

# stub resolver: phrase -> class QIDs (stands in for fx_exec.Engine.kind_qids)
STUB = {"noodle": [1], "noodle dish": [2], "sports injury": [3], "nut butter": [4], "seed butter": [5],
        "martial art": [6], "street food": [7]}


def _with_stub(fn):
    def run():
        old, saved = P._KINDER, dict(P.KINDS)
        P.set_kinder(STUB.get)
        P.KINDS.clear()
        try:
            fn()
        finally:
            P.set_kinder(old)
            P.KINDS.clear()
            P.KINDS.update(saved)
    run.__name__ = fn.__name__
    return run


def _cls(t: str) -> tuple | None:
    q = P.parse_fact(t)
    return None if q is None else (q["cls"], q["patterns"])


@_with_stub
def test_kind_phrasings():
    for t, want in (("Name a type of noodle", ("noodle", ["z_class"])),
                    ("Name a kind of noodle", ("noodle", ["z_class"])),
                    ("Name a sports injury", ("sports injury", ["z_class"])),
                    ("Name a common sports injury", ("sports injury", ["z_class"])),
                    ("Name a popular street food", ("street food", ["z_class"])),
                    ("Name a famous martial art", ("martial art", ["z_class"])),
                    ("Name a Japanese noodle dish", ("noodle dish", ["e_origin"]))):
        for tt in (t, t.lower()):
            assert _cls(tt) == want, (tt, P.parse_fact(tt))
    q = P.parse_fact("name a japanese noodle dish")
    assert q["filters"] == [{"k": "place", "name": "Japan", "mode": "from"}], q


@_with_stub
def test_or_is_a_union():
    for t in ("Name a nut or seed butter", "name a nut or seed butter"):
        q = P.parse_fact(t)
        assert q and P.class_def(q["cls"])["p31"] == [4, 5], (t, q)
    q = P.parse_fact("Name a cat or dog breed")  # two hand classes
    assert q and set(P.class_def(q["cls"])["p31"]) == set(P.CLASSES["cat breed"]["p31"] + P.CLASSES["dog breed"]["p31"])
    assert P.parse_fact("Name a nut or unknownium butter") is None  # every part must resolve


@_with_stub
def test_unresolved_and_stop_words_give_no_query():
    for t in ("Name a thing", "Name a common thing", "Name a type of flurble", "Name a noodle that is red"):
        assert P.parse_fact(t) is None, t


def test_without_resolver_nothing_changes():
    old = P._KINDER
    P.set_kinder(None)
    try:
        assert P.parse_fact("Name a type of noodle") is None
        assert _cls("Name a type of cheese") == ("cheese", ["z_class"])
        assert _cls("Name a Japanese dish") == ("dish", ["e_origin"])
    finally:
        P.set_kinder(old)


def test_dish_from_country_is_origin():
    for t in ("Name a dish from Vietnam", "name a dish from vietnam"):
        q = P.parse_fact(t)
        assert q and q["filters"][0]["mode"] == "from" and q["patterns"] == ["e_origin"], (t, q)
    assert P.parse_fact("Name a city in France")["filters"][0]["mode"] == "in"


# ------------------------------------------------------------------------------------------- engine checks
def engine_checks():
    import api

    def terms(t):
        return {c[0].lower() for c in api.fact_candidates(t)}

    for t, n, some in (("Name a type of noodle", 200, {"udon", "soba"}),
                       ("name a type of noodle", 200, {"udon", "soba"}),
                       ("Name a famous martial art", 300, {"judo", "karate"}),
                       ("Name a kind of knot", 200, {"bowline", "reef knot"}),
                       ("Name a type of cloud", 100, {"cumulus", "cirrus"}),
                       ("Name a Japanese noodle dish", 40, {"ramen", "yakisoba"}),
                       ("name a japanese noodle dish", 40, {"ramen", "yakisoba"}),
                       ("Name a dish from Vietnam", 50, {"pho"}),
                       ("Name a cat or dog breed", 900, {"siamese", "beagle"})):
        got = terms(t)
        assert len(got) >= n and some <= got, (t, len(got), sorted(some - got))
    # too thin in Wikidata (fewer than fx_exec.KIND_MIN_ROWS rows): no query rather than a near-empty list
    for t in ("Name a common sports injury", "name a sports injury", "Name a nut or seed butter"):
        assert api.fact_query_info(t) is None, t
    eng = api.engine()
    assert eng.kind_qids("knot") == [527395]  # the tied knot, not the unit of speed
    assert eng.kind_qids("cloud") == [8074]  # the weather cloud, not cloud computing
    assert eng.kind_qids("object") is None  # too generic
    assert eng.kind_qids("amphibian") is None  # alias of an aircraft class without the head noun; taxa refused
    assert eng.kind_qids("dinosaur") is None  # a taxon: its members are not P31 / P279 children


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    if ENGINE:
        engine_checks()
        print("ok engine_checks")
    print(f"{len(tests) + ENGINE} checks passed")
else:
    if ENGINE:
        def test_engine():
            engine_checks()
