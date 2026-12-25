"""Checks for the letter-count rules (rules_letters.py) as the live solver sees them (plain asserts).

    python scripts/live/test_rules_letters.py     (or python -m pytest on this file)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import points2_rules as R2  # noqa: E402
import points3_rules as PR  # noqa: E402
import rules_letters as RL  # noqa: E402


def d(text: str) -> list[str]:
    return PR.RuleSet.parse(text).describe()


def test_both_site_wordings():
    for t in ('Name a country with at least two different letters from the word "snow" in its name',
              "Name a country whose name contains at least 2 letters from the word \u201csnow\u201d."):
        rs = PR.RuleSet.parse(t)
        assert rs.literal and not rs.soft and rs.describe() == ["letters_of>=2:snow"], (t, rs.describe())
        # Togo: the o counts once however often it appears
        ok = rs.hard_ok(["Norway", "OMAN", "Chad", "Cuba", "Togo", "The Congo"])
        assert ok.tolist() == [True, True, False, False, False, True]
        assert R2.parse(t) == []


def test_count_variants():
    for t, want in {
        "Name a fruit with at least three distinct letters from the word 'melon'": ">=3:melon",
        "Name a fruit with at least 3 unique letters in the word \u2018melon\u2019 in its name": ">=3:melon",
        "Name a fruit whose name has at most one letter from the word \"melon\"": "<=1:melon",
        "Name a fruit whose name has exactly two letters of the word \"melon\"": "==2:melon",
        "Name a fruit whose name has 2 or more letters from \"melon\"": ">=2:melon",
        "Name a fruit whose name has more than two letters from the word melon": ">=3:melon",
        "Name a fruit whose name has fewer than two letters from the word MELON": "<=1:melon",
        "Name a fruit that shares at least 2 letters with the word \"melon\" in its name": ">=2:melon",
        "Name a fruit that shares two letters with the word \"melon\"": ">=2:melon",
        "Name a fruit with at least two letters in common with the word \"melon\"": ">=2:melon",
        "Name a fruit with at least two of the letters that appear in the word \"melon\"": ">=2:melon",
        "Name a fruit that contains all the letters of the word \"plum\"": ">=4:plum",
        "Name a fruit that contains all of the letters in the word \"apple\"": ">=4:aple",
        "Name a fruit that contains none of the letters in the word \"plum\"": "<=0:plum",
        "Name a fruit that shares no letters with the word \"plum\"": "<=0:plum",
        "Name a fruit without any of the letters in the word \"plum\"": "<=0:plum",
        "Name a fruit that doesn\u2019t contain any letters from the word \u201cplum\u201d": "<=0:plum",
    }.items():
        assert d(t) == ["letters_of" + want], (t, d(t))


def test_predicates():
    ok = PR.RuleSet.parse('Name a fruit that contains none of the letters in the word "plum"').hard_ok
    assert ok(["Fig", "Lime", "A\u00e7a\u00ed", "???"]).tolist() == [True, False, True, False]
    ok = PR.RuleSet.parse('Name a word with exactly two letters from the word "snow"').hard_ok
    assert ok(["son", "on", "noon", "tab"]).tolist() == [False, True, True, False]


def test_unclear_clauses_give_no_rule():
    for t in ('Name a country whose capital contains at least 2 letters from the word "snow"',
              'Name a country with at least 2 letters from the word "snow" or "rain"',
              'Name a country that does not contain at least 2 letters from the word "snow"',
              "Name a country with at least 2 letters from the first half of the alphabet",
              'Name a word with at least 9 letters from the word "snow"'):
        assert d(t) == [] and R2.parse(t) == [], (t, d(t))


def test_length_and_other_rules_unchanged():
    for t, want in {
        "Name a country with 8 or more letters": ["length>=8"],
        "Name a country with at least 8 letters in its name": ["length>=8"],
        "Name an animal whose name is exactly four letters long": ["length==4"],
        "Name an animal whose name has at most 4 letters": ["length<=4"],
        'Name a 3+ letter word you can spell with the letters in "krillion"': ["length>=3", "anagram:krillion"],
        "Name a country with the letter Y in its name": ["contain:y"],
        'Name a country with "and" in its name': ["contain:and"],
        "Name a sovereign country whose English name contains both A and G": ["contain_all:a|g"],
        "Name a country in Africa": [],
    }.items():
        assert d(t) == want and RL.parse(t) == ([], t), (t, d(t))
    # a real length rule next to a letter clause survives
    assert d('Name a five-letter word with at least 2 letters from the word "snow"') == \
        ["length==5", "letters_of>=2:snow"]


def test_letter_in_name():
    for t, want in {
        "Name a country that has a G in its name": ["contain:g"],
        "Name an animal that has an X in its name": ["contain:x"],
        "Name an animal with a \u201cz\u201d in its name": ["contain:z"],
        "Name an animal without an E in its name": ["exclude:e"],
        "Name an animal that doesn't have an E in its name": ["exclude:e"],
        "Name a country whose capital has a G in its name": [],
        "Name an animal with a color in its name": [],
        "Name a vitamin that has a K in it": [],
    }.items():
        assert d(t) == want, (t, d(t))
    ok = PR.RuleSet.parse("Name an animal that has an X in its name").hard_ok(["Fox", "Cow"])
    assert ok.tolist() == [True, False]


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
    print(f"ok ({len(tests)} tests)")
