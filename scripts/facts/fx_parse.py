"""Fact-prompt parser: prompt text -> structured query over the Wikidata fact index. No language model.

    from fx_parse import parse_fact
    parse_fact("Name a country that ranks in its continent's top 5 by population")
    -> {"thing": "country", "cls": "country", "filters": [{"k": "rank", "prop": "P1082", "n": 5, "group": "P30"}],
        "patterns": ["b_rank"]}

Text only: names (places, people, works, leagues) are resolved later by fx_exec against the table. Returns None
("no query") whenever a part of the prompt is not understood: an unexplained relative clause or modifier means the
answer set is narrower than anything the query could express. Hand-written regexes and fx_data.json only; no
prompt's answers are read here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "experiments" / "prompt_types"))
from prompt_parser import parse as pt_parse  # noqa: E402

DATA = json.loads((HERE / "fx_data.json").read_text(encoding="utf-8"))
CLASSES = DATA["classes"]
NUMW = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9}
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
           "ten": 10, "twenty": 20, "fifty": 50, "hundred": 100}
MORE = r"(?:more than|over|at least|greater than|above|exceeding|in excess of|upwards of|\+)"
LESS = r"(?:less than|fewer than|under|below|at most|no more than)"
NUM = r"(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|bn|k|m|b)?\b\+?"
UNIT_PROP = [(r"people|inhabitants|residents|population|citizens", "P1082"),
             (r"followers|subscribers", "P8687"), (r"speakers", "P1098"),
             (r"square (?:km|kilomet\w+|miles?)|km2|km²|sq\.? ?(?:km|mi)", "P2046"),
             (r"(?:metres|meters|m)\b(?: tall| high)?|feet|ft", "P2044")]
CMP_REF = [(r"(?:bigger|larger|smaller)", "P2046"), (r"(?:more populous|less populous)", "P1082"),
           (r"(?:taller|higher|lower)", "P2044")]
TIME_VERB = {"founded": ["P571"], "established": ["P571"], "formed": ["P571"], "built": ["P571"],
             "opened": ["P571"], "created": ["P571", "P577"], "launched": ["P571", "P577"],
             "started": ["P571"], "introduced": ["P571", "P577"], "incorporated": ["P571"],
             "released": ["P577"], "published": ["P577"], "premiered": ["P577"], "debuted": ["P577"],
             "came out": ["P577"], "aired": ["P577"], "born": ["P569"], "died": ["P570"], "dissolved": ["P576"],
             "from": None, "in": None, "of": None}
WORKS = {"film", "movie", "feature film", "animated film", "animated movie", "song", "single", "album",
         "studio album", "book", "novel", "tv show", "tv series", "television show", "television series",
         "sitcom", "video game", "game", "poem", "painting", "opera", "musical"}
PEOPLE_KEYS = {k for k, v in CLASSES.items() if "occ" in v} | {"person", "someone", "people", "celebrity"}
REL_VERBS = [(r"directed by", ["P57"]), (r"(?:starring|featuring|with) (?=[A-Z])", ["P161"]),
             (r"(?:written|authored) by", ["P50"]), (r"composed by", ["P86"]),
             (r"(?:sung|performed|recorded|released) by", ["P175"]), (r"(?:developed) by", ["P178"]),
             (r"(?:published) by", ["P123"]), (r"(?:created|designed) by", ["P170", "P178", "P50"])]


def _norm(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", s).strip()


def _key(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace(".", "").replace("'s ", "s ")).split())


def _num(x: str, mult: str | None) -> float:
    return float(x.replace(",", "")) * NUMW.get((mult or "").lower(), 1.0)


def _year_range(s: str) -> tuple[int, int] | None:
    s = s.strip().lower()
    if m := re.fullmatch(r"(?:the )?(\d{3})0s", s):
        return int(m.group(1)) * 10, int(m.group(1)) * 10 + 9
    if m := re.fullmatch(r"(?:the )?'?(\d)0s", s):
        d = int(m.group(1))
        y = (1900 if d >= 3 else 2000) + d * 10
        return y, y + 9
    if m := re.fullmatch(r"(?:the )?(\d{1,2})(?:st|nd|rd|th) century", s):
        c = int(m.group(1))
        return (c - 1) * 100 + 1, c * 100
    if m := re.fullmatch(r"(\d{4})", s):
        return int(s), int(s)
    if m := re.fullmatch(r"(\d{4}) (?:or|and|-|to) (\d{4})", s):
        return int(m.group(1)), int(m.group(2))
    return None


# --------------------------------------------------------------------------------------------- the THING
def _strip_prefix(words: str, table: dict) -> tuple[str | None, str]:
    """Longest key of table that starts words (word boundary) -> (key, rest)."""
    for k in sorted(table, key=len, reverse=True):
        if words.startswith(k + " "):
            return k, words[len(k) + 1:]
    return None, words


def _class_of(phrase: str) -> str | None:
    p = re.sub(r"^(?:type|kind|variety|sort|form|style) of ", "", phrase)
    for cand in (p, p[:-1] if p.endswith("s") else p, p[:-2] if p.endswith("es") else p):
        if cand in CLASSES:
            return cand
    return None


# Kinds outside the hand table ("a type of noodle", "a common sports injury", "a nut or seed butter"): the
# phrase is resolved to a Wikidata class by label / alias through a resolver that fx_exec.Engine registers
# (set_kinder; without one nothing changes). Resolved classes are kept in KINDS under the phrase; class_def()
# reads both tables. Filler adjectives are dropped only when the full phrase is not a class itself.
FILLER = re.compile(r"^(?:(?:most |very )?(?:common|commonly known|popular|famous|well known|known|classic|"
                    r"traditional|typical|notable|iconic|everyday) )+")
TYPE_OF = re.compile(r"^(?:types?|kinds?|variet(?:y|ies)|sorts?|forms?|styles?) of ")
KIND_STOP = {"thing", "things", "something", "anything", "object", "item", "example", "word", "name", "one",
             "type", "kind", "sort", "place", "person", "someone", "people", "answer", "term", "noun"}
PLAIN_DEF = {"p31", "sub"}  # hand classes that can join a union with resolved kinds
KINDS: dict[str, dict] = {}
_KINDER = None  # phrase -> list of class QIDs or None; registered by fx_exec.Engine


def set_kinder(fn) -> None:
    global _KINDER
    _KINDER = fn


def class_def(cls: str) -> dict:
    """The class definition of a hand-table class or of a resolved kind (KeyError for neither)."""
    return CLASSES[cls] if cls in CLASSES else KINDS[cls]


def _or_parts(phrase: str) -> list[list[str]]:
    """'nut or seed butter' -> [["nut butter", "seed butter"], ["nut", "seed butter"]]; no 'or' -> [[phrase]]."""
    parts = [p for p in re.split(r"\s+(?:and/)?or\s+", phrase) if p]
    if len(parts) < 2:
        return [[phrase]]
    out = []
    last = parts[-1].split(" ", 1)
    if len(last) == 2 and all(" " not in p for p in parts[:-1]):  # shared head noun: "nut or seed butter"
        out.append([p + " " + last[1] for p in parts[:-1]] + [parts[-1]])
    out.append(parts)
    return out


def _part_def(part: str) -> dict | None:
    c = _class_of(part)
    if c:
        d = CLASSES[c]
        return d if set(d) <= PLAIN_DEF else None
    if part in KIND_STOP:
        return None
    qids = _KINDER(part)
    return {"p31": list(qids), "sub": True} if qids else None


def _dyn_class(phrase: str) -> str | None:
    """Key of KINDS for a phrase resolved by the registered resolver (a union for 'X or Y'), else None."""
    if _KINDER is None or not phrase or phrase in KIND_STOP:
        return None
    if phrase in KINDS:
        return phrase
    for parts in _or_parts(phrase):
        defs = [_part_def(p) for p in parts]
        if all(defs):
            qids = sorted({q for d in defs for q in d["p31"]})
            sub = any(d.get("sub") for d in defs)
            KINDS[phrase] = {"p31": qids, "sub": sub, "dyn": True, "parts": parts}
            return phrase
    return None


def _kind_of(phrase: str) -> str | None:
    """Hand class or resolved kind of a phrase; 'type of', filler adjectives and plurals are tolerated."""
    c = _class_of(phrase)
    if c:
        return c
    p = TYPE_OF.sub("", phrase)
    s = TYPE_OF.sub("", FILLER.sub("", p))
    if s != p and _class_of(s):
        return _class_of(s)
    for cand in dict.fromkeys((p, s)):
        k = _dyn_class(cand)
        if k is None and cand.endswith("s") and " or " not in cand:
            k = _dyn_class(cand[:-1])
        if k:
            return k
    return None


def _thing_kind(words: str) -> dict | None:
    """Last resort for the THING: continent / demonym (hand table) prefix + kind, then the bare kind."""
    w = FILLER.sub("", words)
    k, rest = _strip_prefix(w, DATA["continent_adj"])
    if k and _kind_of(rest):
        return {"cls": _kind_of(rest), "filters": [{"k": "place", "qid": DATA["continent_adj"][k], "mode": "in"}]}
    k, rest = _strip_prefix(w, DATA["demonyms"])
    if k and _kind_of(rest):
        return {"cls": _kind_of(rest), "filters": [{"k": "place", "name": DATA["demonyms"][k], "mode": "from"}]}
    c = _kind_of(words)
    return {"cls": c, "filters": []} if c else None  # no guessed demonyms here ("Batman villain", "human hormone")


def parse_thing(thing: str, hints: list[dict]) -> dict | None:
    """Head noun -> {cls, filters}; prefixes (demonym, continent adjective, league, creator, franchise) become
    filters. None when the remaining head noun is not a known class."""
    words = _key(re.sub(r"(?i)^(?:or former|current or former|current|former|real|living|modern)\s+", "", thing))
    filters: list[dict] = []
    if _class_of(words):
        return {"cls": _class_of(words), "filters": filters}
    if MEMBER_HEAD.match(words):  # "a member state of the EU": the organisation comes in a clause
        return {"cls": "country", "filters": [], "need_org": True}
    k, rest = _strip_prefix(re.sub(r"^the ", "", words), DATA["orgs"])
    if k and MEMBER_HEAD.match(rest) or k and _class_of(rest) in COUNTRYISH:
        return {"cls": "country", "filters": [{"k": "rel", "props": ["P463"], "name": DATA["orgs"][k]}]}
    names = [str(r["arg"]) for r in hints if r["type"] in ("creator", "franchise", "membership")]
    for n in names:  # "Taylor Swift song", "South Park character", "Premier League club"
        nk = _key(n)
        if words.startswith(nk + " ") and _class_of(words[len(nk) + 1:]):
            cls = _class_of(words[len(nk) + 1:])
            rel = _name_rel(cls, n)
            return {"cls": cls, "filters": [rel]} if rel else None
    k, rest = _strip_prefix(words, DATA["leagues"])
    if k and _class_of(rest):
        return {"cls": _class_of(rest), "filters": [{"k": "rel", "props": ["P118"], "name": DATA["leagues"][k]}]}
    k, rest = _strip_prefix(words, DATA["continent_adj"])
    if k and _class_of(rest):
        return {"cls": _class_of(rest), "filters": [{"k": "place", "qid": DATA["continent_adj"][k], "mode": "in"}]}
    k, rest = _strip_prefix(words, DATA["demonyms"])
    if k and _class_of(rest):
        cls = _class_of(rest)
        return {"cls": cls, "filters": [{"k": "place", "name": DATA["demonyms"][k], "mode": "from"}]}
    return _thing_v2(words) or _thing_kind(words)


MEMBER_HEAD = re.compile(r"^(?:current |full )?members?(?: (?:states?|countr(?:y|ies)|nations?))?$")
SHOWS = {"show", "tv show", "tv series", "television show", "television series", "series", "original series",
         "sitcom", "cartoon", "original"}
GAMES = {"game", "video game"}
DEMONYM_RE = re.compile(r"^([a-z]{3,}(?:an|ian|ese|ish|i|ic|ean|ene))$")


def _union_prefix(words: str, table: dict, heads: set[str]) -> tuple[list[str], str] | None:
    """'disney channel nickelodeon or cartoon network show' -> (["Disney Channel", ...], "show") when every listed
    name is a key of table and the head noun is in heads."""
    for h in sorted(heads, key=len, reverse=True):
        if words == h or not words.endswith(" " + h):
            continue
        lst = words[: -len(h) - 1]
        parts = [p.strip() for p in re.split(r"\s*(?:,|\bor\b|\band\b)\s*", lst) if p.strip()]
        if parts and all(p in table for p in parts):
            return [table[p] for p in parts], h
        # no separators survive _key: try a greedy split over the table's keys
        out, rest = [], lst
        while rest:
            k = next((k for k in sorted(table, key=len, reverse=True) if rest == k or rest.startswith(k + " ")), None)
            if k is None:
                break
            out.append(table[k])
            rest = re.sub(r"^(?:or|and)\s+", "", rest[len(k):].strip())
        if out and not rest:
            return out, h
    return None


def _thing_v2(words: str) -> dict | None:
    """Prefixes answered by schema v2 properties: network show, platform game, office holder, P1549 demonym."""
    u = _union_prefix(words, DATA["networks"], SHOWS)
    if u:
        return {"cls": "tv series", "filters": [{"k": "rel", "props": ["P449"], "names": u[0], "v2": "network"}]}
    u = _union_prefix(words, DATA["platforms"], GAMES)
    if u:
        return {"cls": "video game", "filters": [{"k": "rel", "props": ["P400"], "names": u[0], "v2": "platform"}]}
    w = re.sub(r"^(?:former|current|past) ", "", words)
    if w in DATA["offices"]:
        return {"cls": "person", "filters": [{"k": "rel", "props": ["P39"], "name": DATA["offices"][w],
                                              "v2": "office", "closed": True}]}
    head, _, rest = words.partition(" ")
    if rest and _class_of(rest) and DEMONYM_RE.match(head) and head not in DATA["leagues"]:
        # demonym outside the hand table: resolved against P1549 by fx_exec (None on a v1 table)
        return {"cls": _class_of(rest), "filters": [{"k": "place", "demonym": head, "mode": "from", "v2": "demonym"}]}
    return None


def _name_rel(cls: str, name: str) -> dict:
    if cls in ("character", "fictional character", "superhero"):
        return {"k": "rel", "props": ["P1441", "P1080", "P361"], "name": name}
    if cls in ("song", "single", "album", "studio album"):
        return {"k": "rel", "props": ["P175"], "name": name}
    if cls in ("book", "novel", "poem"):
        return {"k": "rel", "props": ["P50"], "name": name}
    if cls in ("film", "movie", "feature film", "animated film", "animated movie"):
        # a person (director / cast) or, on a v2 table, a production company ("a Pixar film")
        return {"k": "rel", "props": ["P57", "P161"], "name": name, "human": True,
                "or_props": ["P272"], "v2_alt": "studio"}
    if cls in ("game", "video game"):
        k = _key(name)
        if k in DATA["platforms"]:
            return {"k": "rel", "props": ["P400"], "name": DATA["platforms"][k], "v2": "platform"}
        return None
    if cls in SHOWS:
        k = _key(name)
        if k in DATA["networks"]:
            return {"k": "rel", "props": ["P449"], "name": DATA["networks"][k], "v2": "network"}
    if cls in ("team", "club", "sports team", "football club", "soccer club", "soccer team"):
        return {"k": "rel", "props": ["P118"], "name": name}
    return {"k": "rel", "props": ["P1441", "P1080", "P361", "P175", "P50", "P118"], "name": name}


# --------------------------------------------------------------------------------------------- clauses
PLACE = r"((?:the )?[A-Z][\w.'-]*(?: (?:of |and )?[A-Z][\w.'-]*)*)"


def _clauses(rest: str, cls: str) -> tuple[list[dict], str]:
    """Filters from the text after the THING; returns (filters, unexplained leftover)."""
    f: list[dict] = []
    r = " " + rest + " "

    def eat(pat: str, fn) -> None:
        nonlocal r
        while m := re.search(pat, r):
            out = fn(m)
            if out is None:
                return
            f.extend(out if isinstance(out, list) else [out])
            r = r[:m.start()] + " " + r[m.end():]

    eat(r"(?i)\b(?:that|which)? ?(?:ranks? )?(?:in|among) (?:its|their) (continent|country)'?s? top[- ](\d+|\w+)"
        r"(?: (?:by|in) (population|area|size))?",
        lambda m: {"k": "rank", "n": int(WORDNUM.get(m.group(2), m.group(2))),
                   "prop": "P2046" if m.group(3) in ("area", "size") else "P1082",
                   "group": "P30" if m.group(1) == "continent" else "P17"})
    eat(r"(?i)\b(?:one of )?the (\d+|\w+) (?:largest|biggest|most populous)(?: \w+)? (?:in|of) (?:its|their|the) "
        r"(continent|country|world)(?: by (population|area))?",
        lambda m: {"k": "rank", "n": int(WORDNUM.get(m.group(1), m.group(1)) if not m.group(1).isdigit()
                                         else m.group(1)),
                   "prop": "P2046" if (m.group(3) or "") == "area" else "P1082",
                   "group": {"continent": "P30", "country": "P17"}.get(m.group(2))})
    eat(rf"(?i)\b(?:with|has|having|of|that has)? ?(?:a )?(?:population|metro population) (?:of )?({MORE}|{LESS}) {NUM}",
        lambda m: {"k": "num", "prop": "P1082", "op": ">" if re.match(MORE, m.group(1), re.I) else "<",
                   "value": _num(m.group(2), m.group(3))})
    eat(rf"(?i)\b(?:with|has|having|that has)? ?({MORE}|{LESS}) {NUM} ([\w ]{{0,20}}?)"
        r"(people|inhabitants|residents|citizens|followers|subscribers|speakers|square kilomet\w+|km2|km²|"
        r"square miles)\b(?: on \w+)?(?: \(within city limits\)| within (?:the )?city limits|"
        r" in (?:its|their) (?:metro area|city limits))?",
        _num_rule)
    eat(r"(?i)\b(?:with|has|having) (?:between )?(\d+(?:\.\d+)?) ?(?:-|to|and) ?(\d+(?:\.\d+)?) (thousand|million|billion) "
        r"(people|inhabitants|residents)\b(?: \(within city limits\)| within (?:the )?city limits)?",
        lambda m: [{"k": "num", "prop": "P1082", "op": ">", "value": _num(m.group(1), m.group(3)) - 1},
                   {"k": "num", "prop": "P1082", "op": "<", "value": _num(m.group(2), m.group(3)) + 1}])
    eat(r"\b(?:that is |that's )?(bigger|larger|smaller|more populous|less populous|taller|higher) than "
        + PLACE + r"(?:,? (?:but|and) (bigger|larger|smaller|more populous|less populous|taller|higher) than "
        + PLACE + r")?(?:,? (?i:by) (?i:area|population|land area|size))?", _cmp_ref)
    eat(r"(?i)\b(?:that (?:was|were|is|are) |which (?:was|were) |first )?(founded|established|formed|built|opened|"
        r"created|launched|started|introduced|incorporated|released|published|premiered|debuted|came out|aired|"
        r"born|died|dissolved) (in|before|after|since|during|between|from) ((?:the )?(?:\d{4}s?|'\d0s|\d0s|"
        r"\d{1,2}(?:st|nd|rd|th) century)(?: (?:or|and|-|to) \d{4})?)", _time_rule)
    eat(r"(?i)\b(?:from|in) (the (?:\d{3}0s|'\d0s|\d{1,2}(?:st|nd|rd|th) century))", lambda m: _time_rule(m, cls))
    eat(r"(?i)\b(?:that|which|who) (?:no longer exists?|(?:has|have) (?:been )?(?:dissolved|disbanded))\b|"
        r"\b(?:defunct|no longer in existence)\b", lambda m: {"k": "status", "prop": "P576", "present": True})
    eat(r"(?i)\b(?:that|which) (?:still exists?|is still (?:active|operating|in operation))\b|\bstill in existence\b",
        lambda m: {"k": "status", "prop": "P576", "present": False})
    eat(r"\bwhere ([A-Z]\w+) is (?:an|the|one of the) official languages?\b",
        lambda m: {"k": "rel", "props": ["P37"], "name": m.group(1) + " language", "alt": m.group(1)})
    _clauses_v2(eat, cls)
    for pat, props in REL_VERBS:
        eat(rf"\b{pat} {PLACE}", lambda m, props=props: {"k": "rel", "props": props, "name": m.group(1)})
    eat(r"\b(?:(?:that|which) (?:is|are) )?(?:an? )?(?:current |full )?member(?: (?:state|country|nation))?s? of "
        + PLACE,
        lambda m: {"k": "rel", "props": ["P463"], "name": _org(m.group(1))})
    if cls in ("character", "fictional character", "superhero"):
        eat(r"\b(?:from|in|of) (?:the )?([A-Z].*)$", lambda m: {"k": "rel", "props": ["P1441", "P1080", "P361"],
                                                               "name": m.group(1).strip(" .")})
    eat(r"\b(in|from|of|on) " + PLACE, lambda m: _in_name(m.group(2), cls, m.group(1)))
    return f, re.sub(r"\s+", " ", r).strip(" ,.")


COUNTRYISH = {"country", "nation", "sovereign state", "landlocked country"}
NAMES = PLACE + r"((?:,? (?:or|and) |, )" + PLACE + r")*"


def _names(s: str) -> list[str]:
    return [re.sub(r"^the ", "", p.strip()) for p in re.split(r",? (?:or|and) |, ", s) if p.strip()]


def _clauses_v2(eat, cls: str) -> None:
    """Clauses answered by schema v2 properties (fx_exec returns None for them on a v1 table)."""
    if cls in COUNTRYISH:
        eat(r"(?i)\b(?:that )?drives? on the (left|right)(?: side)?(?: of the road)?\b",
            lambda m: {"k": "rel", "props": ["P1622"], "qids": DATA["drive_side"][m.group(1).lower()], "first": True,
                       "v2": "drive"})
        eat(r"\b(?:that )?(?:borders|shares (?:a |an )?(?:land |maritime |land or maritime )?border with|bordering|"
            r"neighbou?rs) " + NAMES + r"(?: \(overseas territories count\))?",
            lambda m: {"k": "rel", "props": ["P47"], "names": _names(_border_tail(m.group(0))),
                       "place": True, "v2": "border", "closed": True})
        eat(r"(?i)\b(?:that )?(?:borders|shares (?:a )?(?:land )?borders? with) (more than|over|at least|fewer than|"
            r"less than|exactly) (\d+|\w+) (?:other )?(?:countries|nations)\b",
            lambda m: _count_rule(m, "P47"))
        eat(r"(?i)\b(?:that|which) uses? the (\w+(?: \w+)?)(?: as (?:its|their) currency)?\b",
            lambda m: {"k": "currency", "word": m.group(1).lower(), "v2": "currency"})
        eat(r"(?i)\bwith (?:a )?coastline (?:on|along) the (\w+(?: \w+)?)\b|"
            r"\bwith (?:a |an )?(?!coastline\b)(\w+(?: \w+)?) coastline\b",
            lambda m: _water(m.group(1) or m.group(2)))
    if cls not in PEOPLE_KEYS:  # teams: Wikidata lists "X national football team", the game accepts "X"
        eat(r"(?i)\b(?:that|who|which) (?:has |have )?won (?:the |an? )?(.+?)$", _award_rule)
        return
    eat(r"(?i)\b(?:that|who|which) (?:has |have )?(?:played|competed|participated|took part) (?:in|at) "
        r"(?:the )?((?:\d{4} )?[A-Z][\w' -]*?(?:(?:,? or |, )(?:the )?(?:\d{4} )?[A-Z][\w' -]*?)*)$",
        lambda m: {"k": "rel", "props": ["P1344"], "names": _names(m.group(1)), "v2": "participant"})
    eat(r"(?i)\b(?:that|who|which) (?:has |have )?won (?:the |an? )?(.+?)$", _award_rule)


def _border_tail(s: str) -> str:
    return re.sub(r"(?i)^.*?(?:borders|border with|bordering|neighbou?rs) ", "",
                  re.sub(r" \(overseas territories count\)$", "", s))


def _count_rule(m: re.Match, prop: str) -> dict | None:
    w = m.group(2).lower()
    n = int(w) if w.isdigit() else WORDNUM.get(w)
    if n is None:
        return None
    op = {"more than": ">", "over": ">", "at least": ">=", "fewer than": "<", "less than": "<",
          "exactly": "=="}[m.group(1).lower()]
    return {"k": "count", "prop": prop, "op": op, "value": n, "v2": "border_count"}


def _water(name: str) -> dict | None:
    k = _key(name)
    nm = DATA["waters"].get(k)
    if nm is None:
        return None
    return {"k": "rel", "props": ["P206"], "name": nm, "v2": "coast"}


def _award_rule(m: re.Match) -> dict | None:
    k = _key(m.group(1))
    if k not in DATA["awards"]:
        return None
    return {"k": "award", "name": DATA["awards"][k], "v2": "award"}


def _org(name: str) -> str:
    k = _key(re.sub(r"^the ", "", name))
    return DATA["orgs"].get(k) or DATA["leagues"].get(k) or name


def _num_rule(m: re.Match) -> dict | None:
    unit = m.group(5).lower()
    prop = next(p for pat, p in UNIT_PROP if re.fullmatch(pat, unit) or re.match(pat, unit))
    if m.group(4).strip() and prop != "P8687":
        return None
    return {"k": "num", "prop": prop, "op": ">" if re.match(MORE, m.group(1), re.I) else "<",
            "value": _num(m.group(2), m.group(3))}


def _cmp_ref(m: re.Match) -> list[dict]:
    out = []
    for w, ref in ((m.group(1), m.group(2)), (m.group(3), m.group(4))):
        if not w:
            continue
        prop = next(p for pat, p in CMP_REF if re.fullmatch(pat, w.lower()))
        op = "<" if w.lower() in ("smaller", "less populous", "lower") else ">"
        out.append({"k": "num_ref", "prop": prop, "op": op, "name": re.sub(r"^the ", "", ref)})
    return out


def _time_rule(m: re.Match, cls: str | None = None) -> dict | None:
    if cls is not None or m.lastindex == 1:  # "from the 1990s"
        verb, how, span = "in", "in", m.group(1)
    else:
        verb, how, span = m.group(1).lower(), m.group(2).lower(), m.group(3)
    yr = _year_range(span)
    if yr is None:
        return None
    props = TIME_VERB.get(verb)
    if props is None:
        props = ["P577"] if (cls or "") in WORKS else ["P571"]
    lo, hi = yr
    if how == "before":
        lo, hi = -10_000, yr[0] - 1
    elif how in ("after", "since"):
        lo, hi = (yr[1] + 1 if how == "after" else yr[0]), 10_000
    return {"k": "time", "props": props, "lo": lo, "hi": hi}


def _in_name(name: str, cls: str, prep: str = "in") -> dict:
    """'in X' / 'from X': a place, a league or an organisation, decided by fx_exec when resolving.
    'from X' after a type-of class (a dish, a sport, a resolved kind) is the origin (P495), like a demonym."""
    name = re.sub(r"^the ", "", name)
    k = _key(name)
    if k in DATA["leagues"]:
        return {"k": "rel", "props": ["P118"], "name": DATA["leagues"][k]}
    if k in DATA["orgs"]:
        return {"k": "rel", "props": ["P463"], "name": DATA["orgs"][k]}
    if cls in ("character", "fictional character", "superhero"):
        return {"k": "rel", "props": ["P1441", "P1080", "P361"], "name": name}
    origin = cls in WORKS or cls in PEOPLE_KEYS or (prep.lower() == "from" and bool(class_def(cls).get("sub")))
    return {"k": "place", "name": name, "mode": "from" if origin else "in"}


# --------------------------------------------------------------------------------------------- entry point
NOISE = re.compile(r"(?i)^(?:,|\.|that (?:is|are|was|were)|that's|which is|who is|currently|still|ever|"
                   r"or former|current or former|real|real-life|living|any|by area|by population)$")
POSITION = re.compile(r"(?i)^(?:a |an )?(?:playing )?position (?:in|played in|on a) (?:the )?(?:sport of )?"
                      r"([a-z ]+?)(?: team)?$|^(?:a |an )?([a-z ]+?) (?:playing )?position$")
CAPITAL = re.compile(r"(?i)^(?:the )?(?:current )?(?:national )?capital(?: city)? (?:of|in) (?:an? |the )?(.+?)(?: country| nation)?$|"
                     r"^(?:an? )?(.+?) capital(?: city)?$")


def parse_fact(text: str) -> dict | None:
    """Structured query for a fact prompt, or None when unsure (see module docstring).

    The text is parsed as given. Only when that yields no query and the text has no capital letter after its
    first character (a hand-typed "name a country in africa"), the parse is retried on restore_case(text);
    the query then carries "restored": the text that was parsed."""
    q = _parse_fact(text)
    if q is not None or re.search(r"[A-Z]", _norm(text)[1:]):
        return q
    fixed = restore_case(text)
    if fixed == _norm(text):
        return None
    q = _parse_fact(fixed)
    if q is not None:
        q["restored"] = fixed
    return q


def _parse_fact(text: str) -> dict | None:
    t = _norm(text)
    main = re.sub(r"(?i)^name\s+", "", re.sub(r"\s*\([^()]*\)", "", t)).strip(" .!")
    if re.search(r"(?i)\b(?:letter|starts? with|ends? with|rhymes?|syllables?|spelled|word)\b", main):
        return None
    pt = pt_parse(t)
    q = _special(main)
    if q:
        return q
    th = parse_thing(pt["thing"], pt["rules"])
    if th is None:
        return None
    rest = main
    m = re.search(re.escape(pt["thing"]), main, re.I)
    if m:
        rest = main[m.end():]
    filters, left = _clauses(rest, th["cls"])
    left = re.sub(r"(?i)\b(?:that|which|who) (?:is|are|was|were)\b|\b(?:currently|ever|still|any)\b", " ", left)
    left = re.sub(r"\s+", " ", left).strip(" ,.")
    if left and not NOISE.match(left):
        return None
    filters = th["filters"] + filters
    if th.get("need_org") and not any(x["k"] == "rel" and x["props"] == ["P463"] for x in filters):
        return None
    if re.search(r"(?i)\b(?:former|no longer|defunct|historical|ancient)\b", main) and \
            not re.search(r"(?i)current or former|or former", main):
        filters.append({"k": "status", "prop": "P576", "present": True})
    cdef = class_def(th["cls"])
    if cdef.get("dyn") and any(x["k"] == "status" for x in filters):
        return None  # "historical document", "ancient civilization": the adjective is no P576 fact of a kind
    if cdef.get("needs_rel") and not any(x["k"] == "rel" for x in filters):
        return None
    if cdef.get("needs_place") and not any(x["k"] == "place" for x in filters):
        return None
    for qid in cdef.get("place", []):
        filters.append({"k": "place", "qid": qid, "mode": "in"})
    return {"thing": pt["thing"], "cls": th["cls"], "filters": filters, "patterns": patterns_of(th["cls"], filters)}


# --------------------------------------------------------------------------------------------- case restoration
_NAMER = None  # phrase -> cased name or None; fx_exec.Engine registers one backed by the Wikidata labels
SMALL = {"of", "and", "the", "de", "da", "del", "la", "le", "du", "von", "van", "upon", "on", "in"}
KEEP_LOWER = set("""a an the of in on at by for from to into with without and or nor but not no any some one
one's its it's it their his her this that these those than then as is are was were be been being has have had
do does did name list give tell what which who whom whose where when how s that's there here also only just
very more most less least over under above below between before after since during until about around per
other another each every all both either neither many much few several same different own such
member members state states nation nations country countries sovereign border borders bordering shares share
neighbours neighbors neighbouring neighboring largest biggest smallest tallest highest longest top bottom rank
ranks ranked ranking population populous people inhabitants residents citizens followers subscribers speakers
square km miles mile metres meters feet ft tall high area size capital city cities town position playing
played plays player players winner winners won win wins top currency coastline coast drives drive left right
side road official language languages uses use used directed starring featuring written authored composed
sung performed recorded released developed published created designed founded established formed built
opened launched started introduced incorporated premiered debuted came out aired born died dissolved
disbanded defunct still exist exists existence active operating operation ever currently current former
original constituent real living modern ancient historical type types kind kinds variety sort form style
century decade year years continent world region part parts famous popular well known known common
character characters team teams club clubs league leagues band bands group groups sport sports
landlocked island islands full""".split())
KEEP_LOWER |= {w for k in CLASSES for w in k.split()} | {w for k in TIME_VERB for w in k.split()} | \
    {w for k in WORKS for w in k.split()} | set(WORDNUM) | set(NUMW)


def set_namer(fn) -> None:
    """Register the label-backed namer used by restore_case (fx_exec.Engine does this on construction)."""
    global _NAMER
    _NAMER = fn


def title_name(phrase: str) -> str:
    """'eu' -> 'EU', 'g7' -> 'G7', 'united states' -> 'United States', 'isle of man' -> 'Isle of Man'."""
    k = phrase.strip()
    if len(re.sub(r"[^a-z0-9]", "", k)) <= 3 or re.search(r"\d", k):
        return k.upper()
    return " ".join(w if j and w in SMALL else w[:1].upper() + w[1:] for j, w in enumerate(k.split(" ")))


def _table_name(phrase: str) -> str | None:
    k = _key(phrase)
    v = DATA["orgs"].get(k) or DATA["leagues"].get(k)
    if v:
        return v if _key(v) == k else title_name(phrase)
    return title_name(phrase) if k in DATA["places"] else None


def _cased(phrase: str) -> str | None:
    return _table_name(phrase) or (_NAMER(phrase) if _NAMER else None)


def restore_case(text: str) -> str:
    """Capitalise the names in a lowercase prompt: longest word run first (up to 5 words), a run may not start
    with a grammar / class word (KEEP_LOWER) and a single word may not be one. A run is a name when the hand
    tables (orgs, leagues, places) or the registered namer (most-linked item with that label or alias, its label
    capitalised) know it. Ambiguous words take the casing of the most-linked item: "turkey" -> "Turkey",
    "georgia" -> "Georgia", "nice" -> "Nice"; a word whose top item is a common noun stays lowercase."""
    parts = re.split(r"([\s,?!;:()]+)", _norm(text))
    words, seps = parts[0::2], parts[1::2] + [""]
    i = 1 if words and words[0].lower() in ("name", "list", "give", "tell") else 0
    while i < len(words):
        done = 1
        for n in range(min(5, len(words) - i), 0, -1):
            span = words[i:i + n]
            if any(w != w.lower() or not w for w in span) or any(s != " " for s in seps[i:i + n - 1]):
                continue
            if span[0] in KEEP_LOWER or (n == 1 and (len(span[0]) < 2 or span[-1] in KEEP_LOWER)):
                continue
            if n > 1 and span[-1] in SMALL:
                continue
            cased = _cased(" ".join(span))
            if cased:
                words[i], done = cased, n
                for j in range(i + 1, i + n):
                    words[j] = ""
                for j in range(i, i + n - 1):
                    seps[j] = ""
                break
        i += done
    return "".join(w + s for w, s in zip(words, seps)).strip()


def _special(main: str) -> dict | None:
    body = re.sub(r"(?i)^(?:a|an|the|any|one)\s+", "", main)
    if m := POSITION.match(body):
        sport = (m.group(1) or m.group(2) or "").strip().lower()
        if sport in DATA["sports"]:
            f = [{"k": "position", "sport": DATA["sports"][sport]}]
            return {"thing": "position", "cls": None, "filters": f, "patterns": ["d_relation"]}
    if m := CAPITAL.match(body):
        grp = (m.group(1) or m.group(2) or "").strip()
        g = _key(grp)
        f = None
        if g in DATA["continent_adj"]:
            f = {"k": "place", "qid": DATA["continent_adj"][g], "mode": "in"}
        elif re.match(r"^[A-Z]", grp) or g in DATA["places"]:
            f = {"k": "place", "name": re.sub(r"(?i)^the ", "", grp), "mode": "in"}
        elif g in ("world", "country", "nation", "sovereign state"):
            f = None
        else:
            return None
        fl = [{"k": "capital"}] + ([f] if f else [])
        return {"thing": "capital", "cls": None, "filters": fl, "patterns": patterns_of(None, fl)}
    return _special_v2(body)


MEMBER = re.compile(r"^(?:current |former |original )?(?:band )?member of (?:the (?:band |group )?)?"
                    r"([A-Z][\w.'&!-]*(?: [A-Z0-9][\w.'&!-]*)*)$")
PARTS = re.compile(r"^(?:current |constituent )?(\w+) (?:of|in) (?:the )?([A-Z][\w.'-]*(?: (?:of )?[A-Z][\w.'-]*)*)$")
WINNER = re.compile(r"(?i)^(.+?) (?:winner|laureate|recipient)$|^(?:winner|recipient) of (?:the |an? )?(.+)$")


def _special_v2(body: str) -> dict | None:
    """Thing-less prompts answered by schema v2 properties: members of a group (P527 / P463), the
    administrative parts of a place (P150), winners of an award (P166)."""
    if m := MEMBER.match(body):
        name = m.group(1)
        if _key(name) in DATA["orgs"]:  # "a member of NATO": its member countries
            f = [{"k": "rel", "props": ["P463"], "name": DATA["orgs"][_key(name)]}]
            return {"thing": "member", "cls": "country", "filters": f, "patterns": patterns_of("country", f)}
        if _key(name) in DATA["leagues"]:
            return None
        f = [{"k": "members", "name": name, "v2": "members", "closed": True}]
        return {"thing": "member", "cls": None, "filters": f, "patterns": patterns_of(None, f)}
    if m := PARTS.match(body):
        w = m.group(1).lower()
        w = w[:-1] if w.endswith("s") and w[:-1] in DATA["region_words"] else w
        if w in DATA["region_words"]:
            f = [{"k": "parts", "name": m.group(2), "word": w, "v2": "parts", "closed": True}]
            return {"thing": w, "cls": None, "filters": f, "patterns": patterns_of(None, f)}
    if m := WINNER.match(body):
        k = _key(m.group(1) or m.group(2))
        if k in DATA["awards"]:
            f = [{"k": "award", "name": DATA["awards"][k], "v2": "award"}]
            return {"thing": "winner", "cls": None, "filters": f, "patterns": patterns_of(None, f)}
    return None


ORDER = ["b_rank", "b_number", "d_relation", "c_time", "a_location", "e_origin", "e_occupation", "z_class"]


def patterns_of(cls: str | None, filters: list[dict]) -> list[str]:
    out = set()
    for f in filters:
        k = f["k"]
        if k == "rank":
            out.add("b_rank")
        elif k in ("num", "num_ref"):
            out.add("b_number")
        elif k in ("time", "status"):
            out.add("c_time")
        elif k in ("rel", "position", "members", "award", "currency"):
            out.add("d_relation")
        elif k == "count":
            out.add("b_number")
        elif k == "place":
            out.add("e_origin" if f.get("mode") == "from" else "a_location")
        elif k in ("capital", "parts"):
            out.add("a_location")
    if cls and "occ" in CLASSES.get(cls, {}):
        out.add("e_occupation")
    if not out:
        out.add("z_class")
    return [p for p in ORDER if p in out]


def v2_patterns(q: dict | None) -> list[str]:
    """Names of the schema v2 sub-patterns a query uses (empty for a v1-only query)."""
    if not q:
        return []
    return sorted({f["v2"] for f in q["filters"] if f.get("v2")})
