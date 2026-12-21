"""Spelling-and-sound rules in krillion prompts, with exact checkers.

    parse_rules(text) -> list[Rule]
    satisfies(term, rule) -> bool          (one rule)
    satisfies_all(term, rules) -> bool
    LITERAL: rule kinds the game applies literally (>= ~97% of accepted dev answers pass; see word-rules.md);
    only these should filter candidates hard.

Semantics (chosen on dev, see analyse.py): accents are folded, case ignored; a leading "the " is dropped;
letter rules look at letters only (spaces, hyphens, digits and punctuation ignored), so "contains X" may
cross a word break; "ends with" also passes when any single word of the answer ends with it (the game
accepts "Kingston Upon Hull"-style long forms of a name); "starts with" passes on any word for prompts about
people (surname-first typing).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

try:
    from . import phon  # type: ignore
except ImportError:  # run as a script from this folder
    import phon  # type: ignore

VOWELS = set("aeiou")
TRANS = str.maketrans({"\u0111": "d", "\u0110": "D", "\u0142": "l", "\u0141": "L", "\u00f8": "o", "\u00d8": "O",
                       "\u00e6": "ae", "\u00c6": "AE", "\u00df": "ss", "\u00fe": "th", "\u00de": "Th", "\u0153": "oe"})
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
       "ten": 10, "eleven": 11, "twelve": 12, "single": 1}
SOUNDS = {"ee": ("IY",), "oo": ("UW",), "ay": ("EY",), "oh": ("OW",), "ah": ("AA",), "eye": ("AY",),
          "ow": ("AW",), "sh": ("SH",), "k": ("K",), "z": ("Z",), "s": ("S",)}
LITERAL = {"start", "end", "contain", "contain_all", "exclude", "length", "palindrome", "one_vowel",
           "position", "anagram", "start_word", "contain_word", "double", "one_word", "silent_start",
           "alliteration"}

Q = "['\"\u201c\u201d\u2018\u2019]"
NUMW = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|single)"
TOK = (rf"(?:the\s+letters?\s+|letters?\s+|an?\s+)?(?:{Q}(?P<q>[A-Za-z]{{1,12}}){Q}|-(?P<h>[a-z]{{1,10}})\b"
       rf"|(?P<c>[A-Z][a-z]?)(?![A-Za-z'\u2019])|(?P<v>vowel|consonant)s?\b)")
ALT = re.compile(rf"\s*(?:,\s*or|,|or|and)\s+(?:the\s+letters?\s+)?(?:{Q}([A-Za-z]{{1,12}}){Q}|-([a-z]{{1,10}})\b"
                 rf"|([A-Z][a-z]?)(?![A-Za-z]))")
PAT = {
    "start": re.compile(rf"(?i:\b(?:starts?|starting|begins?|beginning)\s+with)\s+(?!(?i:the\s+word|a\s+silent)){TOK}"),
    "end": re.compile(rf"(?i:\b(?:ends?|ending)\s+(?:with|in))\s+(?!(?i:an?\s+{Q}?\w+{Q}?\s+sound)){TOK}"),
    "contain": re.compile(rf"(?i:\b(?:contains?|containing|with|has|having|includes?|including))\s+"
                          rf"(?:(?i:the\s+letters?\s+)(?P<c>[A-Z])(?![A-Za-z])|{Q}(?P<q>[A-Za-z]{{1,12}}){Q}"
                          rf"(?!\s*(?i:for|as|or\b)))"),
    "exclude": re.compile(r"(?i:\bwithout\s+(?:the\s+|a\s+|an\s+)?letters?)\s+(?P<c>[A-Z])(?![A-Za-z])"),
    "contain_all": re.compile(r"(?i:\bcontains?|containing|with)\s+both\s+([A-Z])\s+and\s+([A-Z])\b"),
}
START_WORD = re.compile(r"(?i)\bstarts?\s+with\s+the\s+word\s+((?:[A-Z][a-z]+(?:,\s*|\s+or\s+)?)+)")
CONTAIN_WORD = re.compile(rf"(?i)\bwith\s+the\s+word\s+{Q}?([A-Za-z]+){Q}?\s+in\s+(?:its|their|the)\s+name")
LEN_EQ = re.compile(rf"(?i)\b(?:exactly\s+)?{NUMW}[- ]letters?\b(?!\s*(?:or|and)\s+(?:more|fewer|less|longer))"
                    rf"(?!\s+(?:or\s+)?(?:longer|shorter|more|fewer|less)\b)|\b(?:is|be)\s+exactly\s+{NUMW}\s+letters")
LEN_GE = re.compile(rf"(?i)\b{NUMW}\s*(?:\+\s*|\s+or\s+more\s+)[- ]?letters?|\bat\s+least\s+{NUMW}\s+letters"
                    rf"|\b{NUMW}[- ]letters?\s+or\s+(?:more|longer)")
LEN_LE = re.compile(rf"(?i)\b{NUMW}\s+or\s+fewer\s+letters|\b{NUMW}\s+letters?\s+or\s+(?:fewer|less|shorter)"
                    rf"|\bat\s+most\s+{NUMW}\s+letters")
SYLL = re.compile(rf"(?i)\b{NUMW}[- ]syllables?\b")
ONE_WORD = re.compile(r"(?i)\b(?:one|single)[- ]word\b")
POSITION = re.compile(r"(?i)\b(first|second|third|fourth|fifth|last)\s+letter\s+is\s+(?:an?\s+)?([A-Z])\b")
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "last": -1}
ANAGRAM = re.compile(rf"(?i)spell\s+with\s+the\s+letters\s+in\s+{Q}([a-z]+){Q}")
ANAGRAM_MIN = re.compile(rf"(?i)\b{NUMW}\+?\s*letter")
RHYME_WITH = re.compile(rf"(?i)\brhym\w*\s+with\s+{Q}?([A-Za-z]+){Q}?")
RHYME_PAIR = re.compile(r"(?i)\brhyming\s+(?:word\s+)?(?:pair|compound|phrase)")
END_SOUND = re.compile(rf"(?i)\bends?\s+(?:with|in)\s+an?\s+{Q}?([a-z]{{1,4}}){Q}?\s+sound")
SILENT = re.compile(r"(?i)\bsilent\s+([A-Z])\b")
SILENT_START = re.compile(r"(?i)\bstarts?\s+with\s+a\s+silent\s+([A-Z])\b")
PALIN = re.compile(r"(?i)\bpalindrom")
ONE_VOWEL = re.compile(r"(?i)\bonly\s+one\s+vowel")
DOUBLE = re.compile(r"(?i)\bdouble[- ]letters?\b|\brepeated\s+letter|\bdouble\s+[A-Z]\b|\bdouble\s+(?:vowel|consonant)")
NOT_TERM = re.compile(r"(?i)\b(?:symbol|abbreviation|code|initials?)\s+(?:is|has)\b")  # length of something else
ALLIT = re.compile(r"(?i)\balliterat")
LIKE = re.compile(rf"\((?:like|e\.g\.|such as)[^)]*\)|\blike\s+{Q}[^'\"\u201d\u2019]*{Q}")
PEOPLE = re.compile(r"(?i)\b(person|people|player|actor|actress|singer|artist|author|character|president|"
                    r"king|queen|athlete|celebrit|musician|rapper|composer|scientist|footballer|comedian)")


@dataclass(frozen=True)
class Rule:
    kind: str
    values: tuple = ()
    n: int = 0
    op: str = "=="
    any_word: bool = False

    def describe(self) -> str:
        v = "|".join(map(str, self.values))
        return f"{self.kind}{'' if self.kind not in ('length', 'syllables') else self.op + str(self.n)}" \
               f"{':' + v if v else ''}{' (any word)' if self.any_word else ''}"


def _num(s: str) -> int:
    return int(s) if s.isdigit() else NUM[s.lower()]


def _tok(m: re.Match) -> str | None:
    for k in ("q", "h", "c", "v"):
        v = m.groupdict().get(k)
        if v:
            return v.lower()
    return None


def parse_rules(text: str) -> list[Rule]:
    t = LIKE.sub(" ", text)
    rules: list[Rule] = []
    people = bool(PEOPLE.search(t))
    if m := START_WORD.search(t):
        rules.append(Rule("start_word", tuple(w.lower() for w in re.findall(r"[A-Za-z]+", m.group(1)) if w != "or")))
    if m := CONTAIN_WORD.search(t):
        rules.append(Rule("contain_word", (m.group(1).lower(),)))
    if m := PAT["contain_all"].search(t):
        rules.append(Rule("contain_all", (m.group(1).lower(), m.group(2).lower())))
    for kind in ("start", "end", "contain", "exclude"):
        for m in PAT[kind].finditer(t):
            if kind == "contain" and (PAT["contain_all"].match(t, m.start()) or
                                      re.search(r"(?i)(?:start|begin|end)\w*\s*$", t[:m.start()])):
                continue
            v = _tok(m)
            if not v or re.match(r"\s*(?i:sound|syllable)", t[m.end():]):
                continue
            vals, pos = [v], m.end()
            while kind != "contain" and (a := ALT.match(t, pos)):
                vals.append(next(x for x in a.groups() if x).lower())
                pos = a.end()
            rules.append(Rule(kind, tuple(vals), any_word=people and kind == "start"))
    for pat, op in ((LEN_GE, ">="), (LEN_LE, "<=")):
        for m in pat.finditer(t):
            rules.append(Rule("length", n=_num(next(g for g in m.groups() if g)), op=op))
    if not any(r.kind == "length" for r in rules) and not ANAGRAM.search(t) and not NOT_TERM.search(t):
        for m in LEN_EQ.finditer(t):
            rules.append(Rule("length", n=_num(next(g for g in m.groups() if g)), op="=="))
    for m in SYLL.finditer(t):
        rules.append(Rule("syllables", n=_num(m.group(1))))
    if ONE_WORD.search(t):
        rules.append(Rule("one_word"))
    if m := POSITION.search(t):
        rules.append(Rule("position", (m.group(2).lower(),), n=ORD[m.group(1).lower()]))
    if m := ANAGRAM.search(t):
        mn = ANAGRAM_MIN.search(t)
        rules.append(Rule("anagram", (m.group(1).lower(),), n=_num(mn.group(1)) if mn else 1))
    if m := RHYME_WITH.search(t):
        rules.append(Rule("rhyme_with", (m.group(1).lower(),)))
    if RHYME_PAIR.search(t):
        rules.append(Rule("rhyme_pair"))
    if (m := END_SOUND.search(t)) and m.group(1).lower() in SOUNDS:
        rules.append(Rule("end_sound", SOUNDS[m.group(1).lower()]))
    if m := SILENT_START.search(t):
        rules.append(Rule("silent_start", (m.group(1).lower(),)))
    elif m := SILENT.search(t):
        rules.append(Rule("silent", (m.group(1).lower(),)))
    if PALIN.search(t):
        rules.append(Rule("palindrome"))
    if ONE_VOWEL.search(t):
        rules.append(Rule("one_vowel"))
    if DOUBLE.search(t):
        rules.append(Rule("double"))
    if ALLIT.search(t):
        rules.append(Rule("alliteration"))
    return list(dict.fromkeys(rules))


@lru_cache(maxsize=500000)
def fold(term: str, keep_the: bool = False) -> str:
    s = re.sub(r"\([^)]*\)", " ", str(term)).translate(TRANS)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9' -]+", " ", s.replace("&", " and "))
    s = re.sub(r"\s+", " ", s).strip()
    return s[4:] if s.startswith("the ") and not keep_the else s


def letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", s)


def words(s: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9']+", s) if w]


def _starts(s: str, v: str) -> bool:
    if v in ("vowel", "consonant"):
        return bool(s) and (s[0] in VOWELS) == (v == "vowel")
    return s.startswith(v)


def _cmp(x: int, op: str, n: int) -> bool:
    return x == n if op == "==" else x >= n if op == ">=" else x <= n


def satisfies(term: str, rule: Rule) -> bool:
    s = fold(term)
    L, W = letters(s), words(s)
    k, vals = rule.kind, rule.values
    if k == "start":
        heads = [L, letters(fold(term, keep_the=True))] + ([letters(w) for w in W] if rule.any_word else [])
        return any(_starts(h, v) for h in heads for v in vals)
    if k == "end":
        tails = [L] + [letters(w) for w in W]
        return any((t[-1:] in VOWELS) == (v == "vowel") if v in ("vowel", "consonant") and t else t.endswith(v)
                   for t in tails for v in vals)
    if k == "contain":
        return any(v in L for v in vals)
    if k == "contain_all":
        return all(v in L for v in vals)
    if k == "exclude":
        return bool(L) and not any(v in L for v in vals)
    if k == "start_word":
        return any(bool(x) and x[0] in vals for x in (W, words(fold(term, keep_the=True))))
    if k == "contain_word":
        return any(w in vals for w in W)
    if k == "length":
        return _cmp(len(L), rule.op, rule.n)
    if k == "syllables":
        return any(_cmp(x, rule.op, rule.n) for x in phon.syllable_options(s))
    if k == "one_word":
        return len(re.split(r"[ ]+", s)) == 1
    if k == "position":
        i = rule.n - 1 if rule.n > 0 else -1
        return len(L) > abs(i) - (i < 0) and L[i] == vals[0]
    if k == "anagram":
        return len(L) >= rule.n and all(L.count(c) <= vals[0].count(c) for c in set(L))
    if k == "palindrome":
        return len(L) > 1 and L == L[::-1]
    if k == "one_vowel":
        return len(set(L) & VOWELS) == 1
    if k == "double":
        return bool(re.search(r"([a-z])\1", L))
    if k == "alliteration":
        return len(W) > 1 and len({w[0] for w in W}) == 1
    if k == "rhyme_with":
        r = phon.rhymes(phon.last_word(s), vals[0])
        return bool(r)
    if k == "rhyme_pair":
        return _rhyme_pair(s)
    if k == "end_sound":
        return bool(phon.ends_with_sound(s, vals))
    if k == "silent_start":
        return L.startswith(vals[0]) and bool(phon.silent_letter(W[0] if W else s, vals[0]))
    if k == "silent":
        return bool(phon.silent_letter(s, vals[0]))
    return True


def _rhyme_pair(s: str) -> bool:
    parts = [p for p in re.split(r"[ -]+", s) if p]
    if len(parts) < 2:
        return False
    a, b = parts[0], parts[-1]
    core = lambda w: re.sub(r"^[^aeiouy]+", "", w)
    if a != b and core(a) == core(b) and core(a):
        return True
    if len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1:  # ablaut pairs: zigzag, ping-pong
        return True
    return bool(phon.rhymes(a, b))


def satisfies_all(term: str, rules: list[Rule]) -> bool:
    return all(satisfies(term, r) for r in rules)
