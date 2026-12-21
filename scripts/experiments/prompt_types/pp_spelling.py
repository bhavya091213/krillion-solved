"""Spelling and sound rules for prompt_parser.py: regex patterns over the prompt text only."""

from __future__ import annotations

import re

from pp_lexicon import NUM, NUMBER_WORDS

QO, QC = "['\"\u201c\u2018]", "['\"\u201d\u2019]"
# a letter token: quoted string, -suffix, single capital letter, or vowel / consonant
LTOK = (rf"(?:{QO}(?P<q>[A-Za-z][A-Za-z ]{{0,11}}){QC}|-(?P<h>[a-z]{{1,8}})\b|"
        rf"(?P<c>[A-Z])(?![A-Za-z'\u2019])|(?P<v>vowel|consonant)s?|(?P<x>[A-Z][a-z])(?=\s*$))")
LEAD = r"(?:the\s+letters?\s+|the\s+word\s+|the\s+string\s+|an?\s+|the\s+sound\s+)?"
ALT = re.compile(rf"\s*(?:,\s*or|,|or|and)\s+(?:the\s+letter\s+|an?\s+)?(?:{QO}([A-Za-z]{{1,8}}){QC}|-([a-z]{{1,8}})\b|"
                 rf"([A-Z])(?![A-Za-z]))")
SILENT = re.compile(r"(?i)\bsilent\s+([a-z])\b")

PATTERNS = (
    ("starts_with", re.compile(rf"(?i:\b(?:start|begin)\w*\s+with|\bfirst letter (?:is|of)\s*)\s+(?i:{LEAD}){LTOK}")),
    ("ends_with", re.compile(rf"(?i:\bend\w*\s+(?:with|in)|\blast letter is)\s+(?i:{LEAD}){LTOK}")),
    ("contains", re.compile(rf"(?i:\bcontain\w*|\bwith|\bhas|\bhave|\bhaving|\bincludes?|\bincluding)\s+"
                            rf"(?i:both\s+)?(?i:the\s+(?:letters?|word|string)\s+|an?\s+|the\s+)?"
                            rf"(?:{QO}(?P<q>[A-Za-z]{{1,12}}){QC}|(?P<c>[A-Z])(?![A-Za-z'\u2019]))"
                            rf"(?=\s*(?:,|and|or|\(|\.|$|in (?:it|its|their|the)|anywhere|somewhere))")),
    ("not_contains", re.compile(rf"(?i:\bwithout|\bnot containing|\bno|\bdoesn.t (?:contain|have)|"
                                rf"\bdon.t (?:contain|have)|\bnever uses?)\s+(?i:the\s+letters?\s+|an?\s+)?"
                                rf"(?:{QO}(?P<q>[A-Za-z]{{1,8}}){QC}|(?P<c>[A-Z])(?![A-Za-z'\u2019])|"
                                rf"(?i:the letter\s+)(?P<x>[a-z]))")),
)
LETTER_COUNT = re.compile(rf"(?i)\b({NUM})[- ]letters?\b(?!\s+(?:of|in)\s+the alphabet)|"
                          rf"\b(?:exactly|only|at least|at most|more than|fewer than|less than|over|under)\s+"
                          rf"({NUM})\s+letters\b|\b({NUM})\+\s*letters\b")
WORD_COUNT = re.compile(rf"(?i)\b({NUM})[- ]word\b|\b({NUM})\s+words\s+long\b|\bexactly\s+({NUM})\s+words\b")
DOUBLE = re.compile(r"(?i)\bdouble(?:d)?[- ]letters?\b|\b(?:two|2) (?:of the same letters?|identical letters) "
                    r"in a row\b|\brepeated letters?\b|\bdouble [a-z]\b|\bback-to-back letters?\b")
PALIN = re.compile(r"(?i)\bpalindrom")
SAME_LETTER = re.compile(r"(?i)\b(?:starts? and ends? with the same letter|begins? and ends? with the same "
                         r"letter|same (?:first|starting) letter|first (?:and|&) last names? (?:start|begin) "
                         r"with the same letter|alliterat\w*)")
VOWEL_COUNT = re.compile(rf"(?i)\b(?:only|exactly)?\s*({NUM})\s+vowels?\b|\bno vowels\b|\ball (?:five|5) vowels\b|"
                         rf"\bonly one (?:type of )?vowel\b")
ANAGRAM = re.compile(r"(?i)\banagram")
SYMBOL = re.compile(r"(?i)\bsymbol\b")

RHYME = re.compile(rf"(?i)\brhym\w*\s+with\s+(?:{QO})?([A-Za-z]+)|\brhyming\s+(\w+)")
SYLL = re.compile(rf"(?i)\b({NUM})[- ]syllables?\b|\b({NUM})\s+syllables\b|\bsyllables?\b")
SOUND = re.compile(rf"(?i)\bsounds? like\b|\bhomophones?\b|\bpronounced\b|\bsilent\b|\b(?:starts?|begins?|ends?)"
                   rf"\s+with (?:the|an?) {QO}?[a-z]+{QC}? sound\b|\bonomatopoeia\b")


def _val(m: re.Match) -> str | None:
    for key in ("q", "h", "c", "v", "x"):
        v = m.groupdict().get(key)
        if v:
            return v.lower().strip()
    return None


def _num(s: str) -> int:
    s = s.lower().replace(",", "")
    return NUMBER_WORDS.get(s, int(float(s)) if s.replace(".", "").isdigit() else 0)


NAME_HAS = re.compile(r"(?:with|containing|has|have)\s+(?:the word\s+|an?\s+)?((?:[A-Z][a-z]+|colou?r|number|"
                      r"animal|body part|day|month|planet|food)(?:\s+or\s+[A-Z][a-z]+)*)\s+in\s+(?:its|their|the)\s+"
                      r"(?:name|title)")


def _letters(text: str, out: list) -> None:
    spans = []
    for m in NAME_HAS.finditer(text):
        out.append({"type": "name_contains", "arg": m.group(1).replace(" or ", "|")})
        spans.append((m.start(), m.end()))
    for kind, pat in PATTERNS:
        for m in pat.finditer(text):
            v = _val(m)
            if not v:
                continue
            if any(a <= m.start() < b for a, b in spans):
                continue
            spans.append((m.start(), m.end()))
            tail = text[m.end():m.end() + 8].lower()
            if kind != "not_contains" and "sound" in tail:
                continue
            if kind == "contains" and m.group("c") and not re.search(
                    r"(?i)letter|in (?:its|their|the) name|name|word|spell", text):
                continue
            alts, pos = [v], m.end()
            while a := ALT.match(text, pos):
                if kind == "starts_with" and a.group(0).strip().lower().startswith("and"):
                    break
                alts.append(next(x for x in a.groups() if x).lower())
                pos = a.end()
            joiner = "&" if " and " in text[m.end():pos] and kind in ("contains", "not_contains") else "|"
            out.append({"type": kind, "arg": joiner.join(alts)})


START_WORD = re.compile(r"(?i:starts?|begins?)\s+with\s+the\s+words?\s+((?:[A-Z]\w*)(?:,?\s*(?:or\s+)?[A-Z]\w*)*)")
FROM_LETTERS = re.compile(rf"(?i)\bspell\w*\s+(?:\w+\s+)?with\s+(?:only\s+)?the\s+letters\s+(?:in|of|from)\s+{QO}?(\w+)")
LETTER_PLUS = re.compile(rf"(?i)\b({NUM})\+[- ]letters?\b|\b({NUM}) or more letters\b|\b({NUM}) or (?:fewer|less) letters\b")


def spelling_rules(text: str) -> list[dict]:
    out: list[dict] = []
    for m in START_WORD.finditer(text):
        out.append({"type": "starts_with_word", "arg": "|".join(re.findall(r"[A-Z]\w*", m.group(1)))})
    for m in FROM_LETTERS.finditer(text):
        out.append({"type": "letters_from", "arg": m.group(1).lower()})
    for m in LETTER_PLUS.finditer(text):
        out.append({"type": "letter_count", "arg": _num(next(g for g in m.groups() if g)),
                    "cmp": "<=" if m.group(3) else ">="})
    if not any(r["type"] in ("starts_with_word", "letters_from") for r in out):
        _letters(text, out)
    for m in SILENT.finditer(text):
        out.append({"type": "silent_letter", "arg": m.group(1).lower()})
    if not SYMBOL.search(text):
        for m in LETTER_COUNT.finditer(text):
            n = next(g for g in m.groups() if g)
            cmp = re.search(r"(?i)(at least|at most|more than|fewer than|less than|over|under|\+)", m.group(0))
            out.append({"type": "letter_count", "arg": _num(n), "cmp": cmp.group(1).lower() if cmp else "="})
    for m in WORD_COUNT.finditer(text):
        out.append({"type": "word_count", "arg": _num(next(g for g in m.groups() if g))})
    for typ, pat in (("double_letter", DOUBLE), ("palindrome", PALIN), ("same_letter", SAME_LETTER),
                     ("anagram", ANAGRAM)):
        if pat.search(text):
            out.append({"type": typ, "arg": True})
    m = VOWEL_COUNT.search(text)
    if m and re.search(r"(?i)vowel", text):
        out.append({"type": "vowel_count", "arg": m.group(0).strip().lower()})
    return out


def sound_rules(text: str) -> list[dict]:
    out = []
    for m in RHYME.finditer(text):
        out.append({"type": "rhymes_with", "arg": (m.group(1) or m.group(2)).lower()})
    for m in SYLL.finditer(text):
        n = next((g for g in m.groups() if g), None)
        out.append({"type": "syllable_count", "arg": _num(n) if n else None})
    if SOUND.search(text) and not out:
        out.append({"type": "sound", "arg": SOUND.search(text).group(0).lower()})
    return out
