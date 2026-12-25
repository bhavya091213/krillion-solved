"""Letter-count rules the wordrules engine does not know, used by points3_rules.RuleSet (and points2_rules).

    rules, rest = parse(text)
        rules: LetterRule list. rest: the text without the clauses read here, for the older parsers, so that
        "at least 2 letters from the word 'snow'" is not read again as a name length. No clause: rest is text.

  letters_of  at least / at most / exactly / more than / fewer than N, N or more / N or fewer, all, any, none
              (different | distinct | unique) letters from | of | in the word "W"; shares N letters with "W".
              Counts the DISTINCT letters of W found in the answer. A bare N ("shares two letters with") reads as
              at least N, the weaker condition.
  contain / exclude   has a G in its name / without a G in its name

Clauses about something other than the answer's name ("whose capital contains ..."), negated counts and lists of
several words give no rule; the clause is still removed from `rest`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10}
_N = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"
_QO = _QC = "[\"'\u201c\u201d\u2018\u2019]"
_VERB = r"(?:contain(?:s|ing)?|has|have|having|with|includ(?:es?|ing)|us(?:es?|ing)|shar(?:es?|ing))"
_ADJ = r"(?:(?:different|distinct|unique|separate)\s+)?"
_COUNT = (rf"(?:(?P<ge>at\s+least|no\s+(?:fewer|less)\s+than|(?:a\s+)?minimum\s+of)\s+(?P<n_ge>{_N})"
          rf"|(?P<le>at\s+most|no\s+more\s+than|up\s+to|(?:a\s+)?maximum\s+of)\s+(?P<n_le>{_N})"
          rf"|exactly\s+(?P<n_eq>{_N})|more\s+than\s+(?P<n_gt>{_N})|(?:fewer|less)\s+than\s+(?P<n_lt>{_N})"
          rf"|(?P<n_ge2>{_N})(?:\s+or\s+more|\s*\+)|(?P<n_le2>{_N})\s+or\s+(?:fewer|less)"
          rf"|(?P<all>all|every|each)|(?P<none>none|no)|(?P<any>any)|(?P<bare>{_N}|an?))")
_REL = r"(?:\s+(?:that|which))?(?:\s+(?:are|is|also|appear|occur|found|contained))*"
_WORD = (rf"(?:the\s+)?(?:(?:word|name|phrase|term)\s+)?{_QO}(?P<q>[A-Za-z][A-Za-z -]{{0,30}}){_QC}"
         r"|the\s+word\s+(?P<w>(?!(?:in|that|which|of|for|is|and|or)\b)[A-Za-z]+)")
CLAUSE = re.compile(rf"(?i)(?<![\w-]){_COUNT}\s+(?:of\s+)?(?:the\s+|its\s+)?{_ADJ}letters?{_REL}\s+"
                    rf"(?:in\s+common\s+with|from|of|in|with)\s+(?:{_WORD})")
MORE = re.compile(rf"\s*(?:,|and\b|or\b|/)\s*(?:and\s+|or\s+)?(?:the\s+word\s+)?{_QO}[A-Za-z]")
# a counted set of letters without a readable word ("at least 2 letters from A to M") is not a name length either
OTHER = re.compile(rf"(?i)\b(?:(?:at\s+least|at\s+most|exactly)\s+)?{_N}(?:\s+or\s+(?:more|fewer|less)|\s*\+)?\s+"
                   rf"{_ADJ}letters?\s+(?:from|in\s+common|shared)\b")
IN_NAME = re.compile(rf"\b(?P<v>(?i:has|have|having|with|without|contains?|containing))\s+(?i:an?)\s+(?i:letter\s+)?"
                     rf"(?:(?P<c>[A-Z])|{_QO}(?P<q>[A-Za-z]){_QC})\s+(?i:(?:any\s?where\s+)?in\s+(?:its|their|the)\s+"
                     r"(?:[A-Za-z]+\s+)?(?:name|title|spelling)\b)")
NEGATED = re.compile(rf"(?i)(?:\bnot|n['\u2019]t|\bnever|\bwithout|\bcannot)(?:\s+{_VERB})?\s*$")
HAS_VERB = re.compile(rf"(?i)\b{_VERB}\s*$")
WHOSE = re.compile(r"(?i)\bwhose\s+((?:(?!\bwhose\b).)*)$")
OWN_NAME = re.compile(r"(?i)\b(?:names?|titles?|spellings?)\b")


@dataclass(frozen=True)
class LetterRule:
    kind: str       # letters_of / contain / exclude
    values: tuple   # the word's distinct letters in order, or one letter
    n: int = 0
    op: str = ">="

    def describe(self) -> str:
        v = "".join(self.values)
        return f"letters_of{self.op}{self.n}:{v}" if self.kind == "letters_of" else f"{self.kind}:{v}"

    def ok(self, letters: str) -> bool:
        """letters: the answer folded to a-z only (wordrules fold + letters)."""
        found = sum(c in letters for c in self.values)
        if self.kind == "contain":
            return found > 0
        if self.kind == "exclude":
            return bool(letters) and found == 0
        if not letters:
            return False
        return found >= self.n if self.op == ">=" else found <= self.n if self.op == "<=" else found == self.n


def _num(s: str) -> int:
    return int(s) if s.isdigit() else NUM[s.lower()]


def _about_name(before: str) -> bool:
    m = WHOSE.search(before)
    return m is None or bool(OWN_NAME.search(m.group(1)))


def _bound(m: re.Match, before: str, size: int) -> tuple[str, int] | None:
    """(op, n) of a clause, or None when it is not clear."""
    g = m.groupdict()
    negated = bool(NEGATED.search(before))
    if g["any"]:
        return ("<=", 0) if negated else (">=", 1)
    if negated:
        return None
    if g["all"]:
        return ">=", size
    if g["none"]:
        return "<=", 0
    if g["bare"]:
        return (">=", _num(g["bare"])) if HAS_VERB.search(before) else None
    for key, op, d in (("n_ge", ">=", 0), ("n_ge2", ">=", 0), ("n_le", "<=", 0), ("n_le2", "<=", 0),
                       ("n_eq", "==", 0), ("n_gt", ">=", 1), ("n_lt", "<=", -1)):
        if g[key]:
            return op, _num(g[key]) + d
    return None


def _count_rule(m: re.Match, text: str) -> LetterRule | None:
    before = text[:m.start()]
    if MORE.match(text, m.end()) or not _about_name(before):
        return None
    word = tuple(dict.fromkeys(re.sub(r"[^a-z]", "", (m.group("q") or m.group("w")).lower())))
    b = _bound(m, before, len(word))
    if b is None or b[1] < 0 or (b[0] != "<=" and b[1] > len(word)):  # impossible count: misread
        return None
    return LetterRule("letters_of", word, b[1], b[0])


def _name_rule(m: re.Match, text: str) -> LetterRule | None:
    before = text[:m.start()]
    if not _about_name(before):
        return None
    out = m.group("v").lower() == "without" or bool(NEGATED.search(before))
    return LetterRule("exclude" if out else "contain", ((m.group("c") or m.group("q")).lower(),))


def parse(text: str) -> tuple[list[LetterRule], str]:
    rules = [_count_rule(m, text) for m in CLAUSE.finditer(text)] + [_name_rule(m, text) for m in IN_NAME.finditer(text)]
    rest = OTHER.sub(" ", CLAUSE.sub(" ", text))
    return list(dict.fromkeys(r for r in rules if r is not None)), rest
