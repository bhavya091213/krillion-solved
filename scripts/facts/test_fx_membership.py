"""Checks for membership phrasings and case restoration of hand-typed prompts (plain asserts).

    python scripts/facts/test_fx_membership.py            parser checks only (no index, a second)
    python scripts/facts/test_fx_membership.py --engine   also the engine checks (loads the index: ~25 s, ~3 GB)
    (or python -m pytest on this file; set FX_TEST_ENGINE=1 for the engine checks)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fx_parse as P  # noqa: E402

ENGINE = "--engine" in sys.argv or os.environ.get("FX_TEST_ENGINE") == "1"

# prompt -> organisation; every phrasing in both the typed case and all lowercase
MEMBERSHIP = {
    "Name a country that is a member of NATO": "NATO",
    "Name a NATO member country": "NATO",
    "Name a member of NATO": "NATO",
    "Name a European Union member state": "European Union",
    "Name a member state of the European Union": "European Union",
    "Name an EU country": "European Union",
    "Name a G7 country": "G7",
    "Name an OPEC member": "OPEC",
    "Name an ASEAN member nation": "ASEAN",
    "Name a BRICS country": "BRICS",
    "Name a Commonwealth country": "Commonwealth of Nations",
    "Name a country in the Schengen Area": "Schengen Area",
}


def _org(q: dict | None) -> str | None:
    if not q or q["cls"] != "country":
        return None
    rel = [f for f in q["filters"] if f["k"] == "rel" and f["props"] == ["P463"]]
    return rel[0]["name"] if len(rel) == 1 and len(q["filters"]) == 1 else None


def test_membership_phrasings():
    for text, org in MEMBERSHIP.items():
        for t in (text, text.lower()):
            q = P.parse_fact(t)
            assert _org(q) == org, (t, q)
            assert q["patterns"] == ["d_relation"], (t, q["patterns"])


def test_member_needs_an_organisation():
    assert P.parse_fact("Name a member state") is None
    assert P.parse_fact("Name a member country of Mars") is None  # not an organisation: no query
    q = P.parse_fact("Name a member of the Beatles")  # a band: still the P527 / P463 group query
    assert q["filters"][0]["k"] == "members", q


def test_cased_prompts_are_not_restored():
    for t in ("Name a country that is a member of NATO", "Name a country in Africa", "Name a city in France"):
        q = P.parse_fact(t)
        assert q is not None and "restored" not in q, (t, q)
    assert P.parse_fact("Name a type of cheese").get("restored") is None


def test_restore_case_tables():
    assert P.restore_case("name a country that is a member of nato") == "name a country that is a member of NATO"
    assert P.restore_case("name a city in france") == "name a city in France"
    assert P.restore_case("name a country in africa") == "name a country in Africa"
    assert P.restore_case("name a country that borders turkey") == "name a country that borders Turkey"
    # grammar and class words stay lowercase whatever the tables hold ("us" is a places key)
    assert P.restore_case("name a country that borders us") == "name a country that borders us"
    assert P.title_name("eu") == "EU" and P.title_name("isle of man") == "Isle of Man"


def test_lowercase_non_membership():
    for t, want in (("name a country in africa", ("country", "place", "Africa")),
                    ("name a city in france", ("city", "place", "France")),
                    ("name a country that borders france", ("country", "rel", ["France"]))):
        q = P.parse_fact(t)
        f = q["filters"][0]
        assert (q["cls"], f["k"], f.get("name") or f.get("names")) == want, (t, q)
        assert q["restored"] and q == {**P.parse_fact(q["restored"]), "restored": q["restored"]}


# ------------------------------------------------------------------------------------------- engine checks
def engine_checks():
    import api

    # organisation -> exact member count expected (org_members table, as of 2025-12)
    counts = {"Name a NATO member country": 32, "name a nato member country": 32,
              "Name a country that is a member of NATO": 32, "name a member of nato": 32,
              "Name a European Union member state": 27, "Name a G7 country": 7, "Name an OPEC member": 12,
              "name a brics country": 10, "Name an ASEAN member": 11, "Name a country in the Schengen Area": 29}
    for t, n in counts.items():
        info = api.fact_query_info(t)
        assert info and info["n_terms"] == n, (t, info and info.get("n_terms"))
    nato = {c[0] for c in api.fact_candidates("name a nato member country")}
    assert {"Sweden", "Finland", "Denmark", "United Kingdom", "Turkey"} <= nato, sorted(nato)
    assert api.fact_query_info("Name an African Union member")["n_terms"] >= 50  # from P463 (no table entry)

    # lowercase names resolved through the label index
    for t, want in (("name a taylor swift song", "Taylor Swift"), ("name a harry potter character", "Harry Potter"),
                    ("name a film directed by christopher nolan", "Christopher Nolan"),
                    ("name a city in georgia", "Georgia"), ("name a country that borders turkey", "Turkey")):
        q = P.parse_fact(t)
        assert q and want in q.get("restored", ""), (t, q)
        assert api.fact_candidates(t), t
    # ambiguity: the most-linked item decides the casing; common nouns stay lowercase
    eng = api.engine()
    assert eng.case_name("turkey") == "Turkey" and eng.case_name("nice") == "Nice"
    assert eng.case_name("cheese") is None and eng.case_name("river") is None
    assert P.parse_fact("name a nice city in france") is None  # "Nice city" is no class: no query, no guess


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
