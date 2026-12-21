"""Checks for rules.py: python -m pytest scripts/experiments/wordrules/test_rules.py (or run directly)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rules as R  # noqa: E402


def kinds(text):
    return [r.describe() for r in R.parse_rules(text)]


def test_parse():
    assert kinds("Name a country that starts with the letter L") == ["start:l"]
    assert kinds("Name a national capital city that starts with A or C") == ["start:a|c"]
    assert kinds("Name a city ending in -ville, -burg, -burgh or -bourg") == ["end:ville|burg|burgh|bourg"]
    assert kinds("Name an animal with a one-word name containing \"ck\"") == ["contain:ck", "one_word"]
    assert kinds("Name a country with 8 or more letters") == ["length>=8"]
    assert kinds("Name a chemical element whose name has 6 or fewer letters") == ["length<=6"]
    assert kinds("Name an animal whose name is exactly four letters long") == ["length==4"]
    assert kinds("Name a chemical element whose symbol is one letter") == []
    assert kinds("Name a country with two syllables (English pronunciation)") == ["syllables==2"]
    assert kinds("Name a sovereign country whose English name contains both A and G") == ["contain_all:a|g"]
    assert kinds("Name a sovereign country whose flag contains both red and white") == []
    assert kinds("Name a collective noun for a group of animals (like 'murder' for crows)") == []
    assert kinds("Name a country whose second letter is O") == ["position:o"]
    assert kinds("Name a word that starts with a silent K") == ["silent_start:k"]
    assert kinds("Name a country whose name ends in an \"ee\" sound (like Italy)") == ["end_sound:IY"]
    assert "anagram:krillion" in kinds('Name a 3+ letter word you can spell with the letters in "krillion"')
    assert kinds("Name a fruit with a double letter") == ["double"]


def test_satisfies():
    s = R.satisfies
    assert s("The Hague", R.Rule("start", ("t",))) and s("The Hague", R.Rule("start", ("h",)))
    assert s("Đà Nẵng", R.Rule("start", ("d",)))
    assert s("Kingston upon Hull", R.Rule("end", ("ton",)))
    assert s("Sri Lanka", R.Rule("length", n=8, op=">="))
    assert not s("Chad", R.Rule("exclude", ("a",)))
    assert s("level", R.Rule("palindrome"))
    assert s("Canada", R.Rule("one_vowel")) and not s("Peru", R.Rule("one_vowel"))
    assert s("Bosnia", R.Rule("position", ("o",), n=2))
    assert s("lion", R.Rule("anagram", ("krillion",), n=3)) and not s("look", R.Rule("anagram", ("krillion",), n=3))
    assert s("apple", R.Rule("double")) and not s("pear", R.Rule("double"))
    assert s("Peru", R.Rule("syllables", n=2)) and s("Romania", R.Rule("syllables", n=3))
    assert s("knight", R.Rule("silent_start", ("k",))) and s("lamb", R.Rule("silent", ("b",)))
    assert s("hokey-pokey", R.Rule("rhyme_pair")) and not s("apple", R.Rule("rhyme_pair"))
    assert s("Italy", R.Rule("end_sound", ("IY",)))


if __name__ == "__main__":
    test_parse()
    test_satisfies()
    print("ok")
