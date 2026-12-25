"""Checkable letter / pattern conditions in a prompt, for the points2 policy.

parse(text) -> list of Rule (kind, value, description). check(rules, answer) -> True when the answer
passes every rule. Only conservative patterns are parsed (a capital or quoted letter, a quoted or hyphen
string, a vowel / consonant, an N-letter length):
  starts / begins / starting with  X | 'xy' | a vowel | a consonant
  ends / ending with | in          X | 'xy' | -xy | a vowel
  contains / containing            'xy' | the letter X
  N-letter / N letters             (letters only, spaces and punctuation ignored)
An answer's leading "the " is ignored for start rules; for start rules any word of the answer may
match when the prompt names people (names are often typed surname-first or with a first name).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import rules_letters as RL

VOWELS = set("aeiou")
NUMBERS = {"three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
Q_OPEN, Q_CLOSE = "['\"\u201c\u2018]", "['\"\u201d\u2019]"
TOKEN = rf"(?:{Q_OPEN}(?P<q>[A-Za-z]{{1,8}}){Q_CLOSE}|-(?P<h>[a-z]{{1,8}})\b|(?P<c>[A-Z])(?![A-Za-z])|(?P<v>vowel|consonant)s?)"
START = re.compile(rf"(?i:\b(?:start|begin)\w*\s+with)\s+(?i:the\s+letters?\s+|an?\s+)?{TOKEN}")
END = re.compile(rf"(?i:\bend\w*\s+(?:with|in))\s+(?i:the\s+letters?\s+|an?\s+)?{TOKEN}")
CONTAIN = re.compile(rf"(?i:\bcontain\w*|\bwith)\s+(?i:the\s+(?:letters?|word|string)\s+)?"
                     rf"(?:{Q_OPEN}(?P<q>[A-Za-z]{{1,10}}){Q_CLOSE}(?!\s*(?i:as|or))|(?<=letter )(?P<c>[A-Z])(?![A-Za-z]))")
LENGTH = re.compile(r"(?i)\b(\d{1,2}|three|four|five|six|seven|eight|nine|ten)[- ]letters?\b")
ALT = re.compile(rf"\s*(?:,\s*or|,|or)\s+(?:{Q_OPEN}([A-Za-z]{{1,8}}){Q_CLOSE}|-([a-z]{{1,8}})\b|([A-Z])(?![A-Za-z]))")
SOUND = re.compile(r"(?i)\s*(sound|syllable)")
PEOPLE = re.compile(r"(?i)\b(person|people|player|actor|actress|singer|artist|author|character|president|"
                    r"king|queen|athlete|celebrit|musician|rapper|composer|scientist|footballer)")


@dataclass(frozen=True)
class Rule:
    kind: str  # start / end / contain / length
    value: str
    any_word: bool = False

    def describe(self) -> str:
        return f"{self.kind}:{self.value}" + (" (any word)" if self.any_word else "")


def _value(m: re.Match) -> str | None:
    for key in ("q", "h", "c", "v"):
        v = m.groupdict().get(key)
        if v:
            return v.lower()
    return None


def parse(text: str) -> list[Rule]:
    text = RL.parse(text)[1]  # letter-count clauses ("2 letters from the word ...") are not name lengths
    rules = []
    people = bool(PEOPLE.search(text))
    for kind, pat in (("start", START), ("end", END), ("contain", CONTAIN)):
        for m in pat.finditer(text):
            v = _value(m)
            if v and SOUND.match(text, m.end()):
                continue
            pos, alts = m.end(), [v] if v else []
            while v and (a := ALT.match(text, pos)):
                alts.append(next(x for x in a.groups() if x).lower())
                pos = a.end()
            v = "|".join(alts)
            if v:
                rules.append(Rule(kind, v, any_word=people and kind == "start"))
    for m in LENGTH.finditer(text):
        n = m.group(1).lower()
        rules.append(Rule("length", str(NUMBERS.get(n, n))))
    return list(dict.fromkeys(rules))


def _clean(answer: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", answer.lower()).strip()


def _starts(s: str, v: str) -> bool:
    if v in ("vowel", "consonant"):
        return bool(s) and s[0].isalpha() and ((s[0] in VOWELS) == (v == "vowel"))
    return s.startswith(v)


def check_one(rule: Rule, answer: str) -> bool:
    if "|" in rule.value:
        return any(check_one(Rule(rule.kind, v, rule.any_word), answer) for v in rule.value.split("|"))
    s = _clean(answer)
    if rule.kind == "start":
        words = [s, s[4:] if s.startswith("the ") else s]
        if rule.any_word:
            words += s.split()
        return any(_starts(w, rule.value) for w in words)
    if rule.kind == "end":
        t = s.replace(" ", "")
        if rule.value in ("vowel", "consonant"):
            return bool(t) and ((t[-1] in VOWELS) == (rule.value == "vowel"))
        return t.endswith(rule.value) or any(w.endswith(rule.value) for w in s.split())
    if rule.kind == "contain":
        return rule.value in s.replace(" ", "") or rule.value in s
    if rule.kind == "length":
        return len(re.sub(r"[^a-z]", "", s)) == int(rule.value)
    return True


def check(rules: list[Rule], answer: str) -> bool:
    return all(check_one(r, answer) for r in rules)
