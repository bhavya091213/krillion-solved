"""Deterministic krillion prompt parser: THING + RULES + one primary category. No language model of any kind.

    from prompt_parser import parse
    parse("Name a country in Africa whose name starts with M")
    -> {"thing": "country", "rules": [{"type": "starts_with", "arg": "m"}, {"type": "place", "arg": "Africa"}],
        "category": "spelling", "groups": [...], "executable": True, ...}

Rules come from hand-written regexes and word lists (pp_spelling.py, pp_facts.py, pp_lexicon.py). Each rule is
{"type": ..., "arg": ...} plus optional keys ("cmp", "what", "how", "scope"). Parenthetical clarifications
("(like the Big Mac)", "(no cardio)", "(tagged Comedy on IMDb, 1,000+ votes)") become example / exclude /
include / source / number rules with scope "paren" and do not decide the category (spelling still counts).

Primary category, first match wins: spelling > sound > franchise > opinion > lexical (reported as "other")
> fact > association > type. A prompt with no rule at all is "type" when its thing is a recognisable class.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pp_facts as F  # noqa: E402
import pp_spelling as S  # noqa: E402

GROUP = {
    "starts_with": "spelling", "ends_with": "spelling", "contains": "spelling", "not_contains": "spelling",
    "letter_count": "spelling", "word_count": "spelling", "double_letter": "spelling", "palindrome": "spelling",
    "same_letter": "spelling", "vowel_count": "spelling", "name_contains": "spelling",
    "starts_with_word": "spelling", "letters_from": "spelling", "anagram": "spelling", "silent_letter": "spelling",
    "rhymes_with": "sound", "syllable_count": "sound", "sound": "sound",
    "franchise": "franchise", "creator": "franchise",
    "place": "fact", "era": "fact", "status": "fact", "number": "fact", "award": "fact", "membership": "fact",
    "event": "fact", "property": "fact", "popularity": "fact", "language": "fact",
    "association": "association", "opinion": "opinion", "lexical": "lexical", "domain": "type",
    "example": "qualifier", "exclude": "qualifier", "include": "qualifier", "source": "qualifier",
}
PRIORITY = ("spelling", "sound", "franchise", "opinion", "lexical", "fact", "association", "type")
CATEGORY_NAME = {"lexical": "other"}
# rule types a later step can run as code against a data table (or a word list / pronunciation dictionary)
EXECUTABLE = {"starts_with", "ends_with", "contains", "not_contains", "letter_count", "word_count",
              "double_letter", "palindrome", "same_letter", "vowel_count", "silent_letter", "name_contains", "starts_with_word", "letters_from", "rhymes_with",
              "syllable_count", "place", "era", "status", "number", "award", "membership", "event", "language",
              "franchise", "creator"}

CONTAINER = r"type|kind|variety|varieties|brand|style|breed|species|piece|part|member|unit|shade|form|genre|" \
            r"flavou?r|model|make|cut|sort|item|article|line|family|branch|dish|word|position|term|name|" \
            r"capital|city|nickname|group|team|character|one|first name|verb|language|currency|moon|god"
STOP = re.compile(r"\s+(?:that|which|who|whose|where|when|with|without|from|in|on|at|by|starring|featuring|"
                  r"you|you'd|you're|people|found|used|known|containing|starting|beginning|ending|than|for|"
                  r"to|whose|made|sold|has|have|is|are|was|were|can|could|played|released|kept|typically|"
                  r"commonly|associated|related|rated|born|named|isn't|aren't|not|like|as|during|"
                  r"before|after|since|over|under|first|currently|traditionally|listed|stuck|shaped|recorded|written|sung|"
                  r"directed|performed|created|invented|designed|\w+er than|more than|less than|whose)\b")
OF = re.compile(r"\s+of\s+")
LEAD = re.compile(r"(?i)^(?:name\s+)?(?:(?:one|any|some) of the\s+(?:[\d,]+\s+)?|the\s+|an?\s+|any\s+)?")
PAREN = re.compile(r"\(([^()]*)\)")
EXAMPLE = re.compile(r"(?i)^\s*(?:like|e\.g\.,?|such as|for example|think|as in|ex\.)\s+(.+)$")
EXCLUDE = re.compile(r"(?i)\b(?:no|not|non-|excluding|except|isn't|aren't|without|don.t count|doesn.t count|"
                     r"do not count|does not count|only)\b")
INCLUDE = re.compile(r"(?i)\b(?:counts?|including|includes|any|or|and|either|both|also|living or|real or)\b")
SOURCE = re.compile(r"(?i)\b(IMDb|Wikipedia|Spotify|Billboard|Merriam-Webster|Oxford|Census|Rotten Tomatoes|"
                    r"Guinness|IUCN|FIFA|UNESCO|official|definition)\b")


def _clean(text: str) -> str:
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"\s+", " ", t).strip()
    return re.sub(r"[.!]+$", "", t)


def head_phrase(main: str) -> str:
    """The THING: the noun phrase after the article, cut at the first modifier / relative clause."""
    t = LEAD.sub("", main, count=1).strip()
    t = re.sub(r"(?i)^(?:real|real-life|actual|current|currently|former|famous|well-known)\s+", "", t)
    m = STOP.search(t)
    head = t[:m.start()] if m else t
    parts = OF.split(head)
    keep = parts[0]
    for nxt in parts[1:]:
        if re.search(rf"(?i)(?:^|\s)(?:{CONTAINER})s?$", keep) or (keep.split()[-1][:1].isupper() and nxt[:1].isupper()):
            keep = f"{keep} of {nxt}"
        else:
            break
    return re.sub(r"[,;:]+$", "", keep).strip() or t


def _paren_rules(parens: list[str]) -> list[dict]:
    out = []
    for p in parens:
        for chunk in re.split(r"[;]", p):
            c = chunk.strip()
            if not c:
                continue
            if m := EXAMPLE.match(c):
                out.append({"type": "example", "arg": m.group(1).strip()})
            elif EXCLUDE.search(c):
                out.append({"type": "exclude", "arg": c})
            elif INCLUDE.search(c):
                out.append({"type": "include", "arg": c})
            if m := SOURCE.search(c):
                out.append({"type": "source", "arg": m.group(1)})
            for r in F.fact_rules(c, ""):
                if r["type"] in ("number", "era", "award"):
                    out.append(r)
    for r in out:
        r["scope"] = "paren"
    return out


def _dedupe(rules: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rules:
        key = (r["type"], str(r["arg"]).lower(), r.get("scope", "main"))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _drop_overlaps(rules: list[dict]) -> list[dict]:
    """A place / number / property hit inside a franchise or creator name is not a separate fact."""
    names = " ".join(str(r["arg"]) for r in rules if r["type"] in ("franchise", "creator")).lower()
    spelled = any(GROUP[r["type"]] in ("spelling", "sound") for r in rules)
    out = []
    for r in rules:
        a = str(r["arg"]).lower()
        if r["type"] in ("place", "award", "membership", "event", "status") and a and a in names:
            continue
        if spelled and r["type"] in ("number", "property") and re.search(r"letter|syllable|word|vowel|whose", a):
            continue
        if spelled and r["type"] == "place" and re.fullmatch(r"[a-z]", a):
            continue
        out.append(r)
    return out


WEAK_PROPERTY = {"can", "can't", "cannot", "able to", "produces", "produce", "lives in", "live in", "uses a",
                 "uses an", "use a", "whose", "naturally"}
CLAUSE = re.compile(r"(?i)^(?:that|which|who|whose|where|with|without|having|when)\b")
NEG_CLAUSE = re.compile(r"(?i)\b(?:isn't|aren't|not|never|no)\b")


def _leftover(main: str, thing: str, rules: list[dict]) -> list[dict]:
    """Text after the THING that no specific rule explained: a relative clause is a generic property."""
    i = main.lower().find(thing.lower())
    rest = main[i + len(thing):].strip(" ,") if i >= 0 else ""
    if not rest or any(GROUP[r["type"]] not in ("type", "lexical") for r in rules):
        return []
    if CLAUSE.match(rest):
        how = "negated clause" if NEG_CLAUSE.search(rest) else "clause"
        return [{"type": "property", "arg": rest, "how": how}]
    if re.match(r"(?i)^(?:from|in|of|for|on|at|used|during|related)\b", rest):
        return [{"type": "domain", "arg": rest}]
    return [{"type": "property", "arg": rest, "how": "modifier"}]


def categorise(rules: list[dict]) -> str:
    groups = {GROUP[r["type"]] for r in rules if r.get("scope", "main") == "main"}
    groups |= {GROUP[r["type"]] for r in rules if GROUP[r["type"]] in ("spelling", "sound")}
    for g in PRIORITY:
        if g in groups:
            return CATEGORY_NAME.get(g, g)
    return "type"


def parse(text: str) -> dict:
    """Parse one prompt text into thing, rules, category (see module docstring)."""
    clean = _clean(text)
    parens = PAREN.findall(clean)
    main = re.sub(r"^(?i:name)\s+", "", PAREN.sub(" ", clean)).strip()
    main = re.sub(r"\s+", " ", main).strip(" ,")
    thing = head_phrase(main)
    rules = S.spelling_rules(clean) + S.sound_rules(clean)
    rules += F.fact_rules(main, thing) + F.soft_rules(main, thing)
    rules += _leftover(main, thing, rules)
    if any(r["type"] == "association" for r in rules):
        rules = [r for r in rules if not (r["type"] == "property" and r["arg"] in WEAK_PROPERTY)]
    if any(r["type"] == "lexical" and r["arg"] in ("means", "meaning", "word") for r in rules):
        rules = [r for r in rules if r["type"] != "opinion"]
    rules = _drop_overlaps(_dedupe(rules))
    rules += _paren_rules(parens)
    rules = _dedupe(rules)
    for r in rules:
        r.setdefault("scope", "main")
    category = categorise(rules)
    return {
        "text": text,
        "thing": thing,
        "rules": rules,
        "category": category,
        "groups": sorted({GROUP[r["type"]] for r in rules}),
        "executable": any(r["type"] in EXECUTABLE for r in rules),
    }


if __name__ == "__main__":
    import json
    for arg in sys.argv[1:] or ["Name a country in Africa whose name starts with M"]:
        print(json.dumps(parse(arg), ensure_ascii=False, indent=1))
