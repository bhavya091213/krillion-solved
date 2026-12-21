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


def parse_thing(thing: str, hints: list[dict]) -> dict | None:
    """Head noun -> {cls, filters}; prefixes (demonym, continent adjective, league, creator, franchise) become
    filters. None when the remaining head noun is not a known class."""
    words = _key(re.sub(r"(?i)^(?:or former|current or former|current|former|real|living|modern)\s+", "", thing))
    filters: list[dict] = []
    if _class_of(words):
        return {"cls": _class_of(words), "filters": filters}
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
    return None


def _name_rel(cls: str, name: str) -> dict:
    if cls in ("character", "fictional character", "superhero"):
        return {"k": "rel", "props": ["P1441", "P1080", "P361"], "name": name}
    if cls in ("song", "single", "album", "studio album"):
        return {"k": "rel", "props": ["P175"], "name": name}
    if cls in ("book", "novel", "poem"):
        return {"k": "rel", "props": ["P50"], "name": name}
    if cls in ("film", "movie", "feature film", "animated film", "animated movie"):
        return {"k": "rel", "props": ["P57", "P161"], "name": name, "human": True}
    if cls in ("game", "video game"):
        return None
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
        r"square miles)\b(?: on \w+)?(?: \(within city limits\)| in (?:its|their) (?:metro area|city limits))?",
        _num_rule)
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
    for pat, props in REL_VERBS:
        eat(rf"\b{pat} {PLACE}", lambda m, props=props: {"k": "rel", "props": props, "name": m.group(1)})
    eat(r"\b(?:that (?:is|are) )?(?:a )?(?:current )?member(?: state)?s? of " + PLACE,
        lambda m: {"k": "rel", "props": ["P463"], "name": _org(m.group(1))})
    if cls in ("character", "fictional character", "superhero"):
        eat(r"\b(?:from|in|of) (?:the )?([A-Z].*)$", lambda m: {"k": "rel", "props": ["P1441", "P1080", "P361"],
                                                               "name": m.group(1).strip(" .")})
    eat(r"\b(?:in|from|of|on) " + PLACE, lambda m: _in_name(m.group(1), cls))
    return f, re.sub(r"\s+", " ", r).strip(" ,.")


def _org(name: str) -> str:
    k = _key(name)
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


def _in_name(name: str, cls: str) -> dict:
    """'in X' / 'from X': a place, a league or an organisation, decided by fx_exec when resolving."""
    name = re.sub(r"^the ", "", name)
    k = _key(name)
    if k in DATA["leagues"]:
        return {"k": "rel", "props": ["P118"], "name": DATA["leagues"][k]}
    if k in DATA["orgs"]:
        return {"k": "rel", "props": ["P463"], "name": DATA["orgs"][k]}
    if cls in ("character", "fictional character", "superhero"):
        return {"k": "rel", "props": ["P1441", "P1080", "P361"], "name": name}
    return {"k": "place", "name": name, "mode": "from" if cls in WORKS or cls in PEOPLE_KEYS else "in"}


# --------------------------------------------------------------------------------------------- entry point
NOISE = re.compile(r"(?i)^(?:,|\.|that (?:is|are|was|were)|that's|which is|who is|currently|still|ever|"
                   r"or former|current or former|real|real-life|living|any|by area|by population)$")
POSITION = re.compile(r"(?i)^(?:a |an )?(?:playing )?position (?:in|played in|on a) (?:the )?(?:sport of )?"
                      r"([a-z ]+?)(?: team)?$|^(?:a |an )?([a-z ]+?) (?:playing )?position$")
CAPITAL = re.compile(r"(?i)^(?:the )?capital(?: city)? (?:of|in) (?:an? |the )?(.+?)(?: country| nation)?$|"
                     r"^(?:an? )?(.+?) capital(?: city)?$")


def parse_fact(text: str) -> dict | None:
    """Structured query for a fact prompt, or None when unsure (see module docstring)."""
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
    if re.search(r"(?i)\b(?:former|no longer|defunct|historical|ancient)\b", main) and \
            not re.search(r"(?i)current or former|or former", main):
        filters.append({"k": "status", "prop": "P576", "present": True})
    cdef = CLASSES[th["cls"]]
    if cdef.get("needs_rel") and not any(x["k"] == "rel" for x in filters):
        return None
    if cdef.get("needs_place") and not any(x["k"] == "place" for x in filters):
        return None
    for qid in cdef.get("place", []):
        filters.append({"k": "place", "qid": qid, "mode": "in"})
    return {"thing": pt["thing"], "cls": th["cls"], "filters": filters, "patterns": patterns_of(th["cls"], filters)}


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
        elif k in ("rel", "position"):
            out.add("d_relation")
        elif k == "place":
            out.add("e_origin" if f.get("mode") == "from" else "a_location")
        elif k == "capital":
            out.add("a_location")
    if cls and "occ" in CLASSES.get(cls, {}):
        out.add("e_occupation")
    if not out:
        out.add("z_class")
    return [p for p in ORDER if p in out]
