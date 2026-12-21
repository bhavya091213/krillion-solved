"""English Wikipedia category name -> kind labels, and article title -> member label (pure functions, no I/O).

Rules (docs/wiki/experiments/kind-index.md, "Wikipedia categories"):
- maintenance / meta / people / year categories are dropped (`is_meta`);
- "<X> by <Y>" categories are containers: never a kind, but traversed (depth unchanged) to reach sub-kinds;
- the head noun phrase is the text before the first preposition; its last word is singularised;
  the tail is kept ("Cocktails with gin" -> "cocktail with gin");
- "Types of X" (kinds / varieties / forms / styles / shapes ...) -> "type of x", also "x" and "x type" (synonyms);
  a compound whose last head word is type / shape / variety / style / cultivar also registers the rest ("pasta
  shape" -> "pasta", synonym);
- rank: 0 = plural set category ("Noodles"), 1 = "Types of" synonym, 2 = singular topic category ("Pasta").
"""

from __future__ import annotations

import re

META_START = re.compile(
    r"(?i)^(wikipedia|articles?|pages?|all |templates?|users?|user |redirects?|cs1|webarchive|use |short description"
    r"|commons|portal|wikiproject|lists? |list of|stubs?|disambiguation|set index|hidden|tracking|noindexed|accuracy"
    r"|orphan|wikidata|draft|infobox|navigational|citation|coordinates|good articles|featured|vague|unprintworthy"
    r"|uncategori[sz]ed|media |files|images|maintenance|outlines?|glossar|indexes|history of|timeline|works about"
    r"|books about|films about|songs about|years |decades |centuries |people |fictional |ancient |former |defunct "
    r"|establishments|disestablishments|organi[sz]ations|companies|culture of|economy of|geography of|politics of)")
META_ANY = re.compile(
    r"(?i)(stubs$|\barticles\b|\blists\b|templates|wikipedia|\bpeople\b|\bbirths\b|\bdeaths\b|\bcategor|redirects"
    r"|disambiguation|navboxes|infobox|\bimages\b|in fiction|popular culture|\b1\d{3}s?\b|\b20\d{2}s?\b"
    r"|\bcentury\b|\bmillennium\b|\balumni\b|\bemployees\b|\bmembers of\b|\bplayers\b|\bfilmography|\bdiscography"
    r"|\bepisodes\b|\bcharacters\b|\bbooks\b|\bnovels\b|\bfilms\b|\balbums\b|\bsongs\b|\bsingles\b|\bvideo games\b"
    r"|\btelevision\b|\bseasons\b|\bcompetitions\b|\btournaments\b|\belections\b|\bmanga\b|\banime\b)")
TYPES_OF = re.compile(r"(?i)^(types|kinds|varieties|forms|styles|classes|shapes|cuts|cultivars|breeds) of (.+)$")
PREP = re.compile(r"\s(in|of|from|by|with|for|about|on|at|to|named|established|based|associated|originating"
                  r"|described|introduced|containing|using|made|that|which|featuring|without|and|or|per)\s")
COMPOUND_TAIL = {"type", "shape", "variety", "style", "cultivar", "kind"}
IRREGULAR = {"people": "person", "men": "man", "women": "woman", "children": "child", "mice": "mouse",
             "geese": "goose", "teeth": "tooth", "feet": "foot", "fungi": "fungus", "cacti": "cactus",
             "genera": "genus", "knives": "knife", "leaves": "leaf", "wolves": "wolf", "loaves": "loaf",
             "calves": "calf", "halves": "half", "shelves": "shelf", "potatoes": "potato", "tomatoes": "tomato",
             "heroes": "hero", "volcanoes": "volcano", "mangoes": "mango", "dice": "die", "lice": "louse",
             "data": "datum", "criteria": "criterion", "phenomena": "phenomenon", "algae": "alga",
             "larvae": "larva", "nuclei": "nucleus", "radii": "radius", "thieves": "thief", "wives": "wife",
             "lives": "life", "dwarves": "dwarf", "elves": "elf", "scarves": "scarf", "hooves": "hoof"}
NO_SING = ("ss", "us", "is", "ics", "ous", "species", "series", "news", "sushi")
DEMONYM_END = ("an", "ese", "ish", "ian", "ic", "i", "ch")
MEMBER_DROP = re.compile(r"(?i)^(list|lists|index|outline|glossary|timeline|history|bibliography|comparison"
                         r"|overview) of ")
OVERVIEW = re.compile(r"\sin (the )?[A-Z][a-z]")
PAREN = re.compile(r"\s*\([^()]*\)\s*$")


def singularize(word: str) -> str:
    lw = word.lower()
    if lw in IRREGULAR:
        s = IRREGULAR[lw]
        return s.capitalize() if word[:1].isupper() else s
    if len(lw) <= 3 or lw.endswith(NO_SING) or not lw.endswith("s"):
        return word
    if lw.endswith("ies") and len(lw) > 4:
        return word[:-3] + ("Y" if word.isupper() else "y")
    if lw.endswith(("ches", "shes", "xes", "sses", "zzes")):
        return word[:-2]
    return word[:-1]


def is_meta(name: str) -> bool:
    return bool(META_START.match(name) or META_ANY.search(name)) or name[:1].isdigit()


def is_container(name: str) -> bool:
    return " by " in name


def _case(label: str) -> str:
    first = label.split(" ", 1)[0]
    if first[:1].isupper() and (first.lower().endswith(DEMONYM_END) or first[1:2].isupper()):
        return label  # demonym / acronym keeps its capital ("Japanese noodle")
    return label[:1].lower() + label[1:]


def split_head(name: str) -> tuple[str, str]:
    """(head noun phrase, tail starting with its preposition or '')."""
    m = PREP.search(name)
    return (name[:m.start()], name[m.start():]) if m else (name, "")


def head_noun(name: str) -> str:
    """Singular last word of the head phrase, lower case ("French cheeses" -> "cheese")."""
    m = TYPES_OF.match(name)
    if m:
        name = m.group(2)
    head, _ = split_head(name)
    words = head.split()
    return singularize(words[-1]).lower() if words else ""


def head_modifier(name: str) -> str:
    """Head phrase without its last word, lower case ("Fermented foods" -> "fermented"); '' if none."""
    m = TYPES_OF.match(name)
    head, _ = split_head(m.group(2) if m else name)
    return " ".join(head.split()[:-1]).lower()


def _sing(words: list[str]) -> list[str]:
    return words[:-1] + [singularize(words[-1])]


def _coordination(words: list[str], tail: str) -> list[tuple[str, bool, int]]:
    """"Korean soups and stews" -> "Korean soup and stew" + "Korean soup", "Korean stew" (synonyms);
    "Nut and seed butters" -> "nut and seed butter" + "nut butter", "seed butter". [] if the tail goes on."""
    conj, rest = tail.split(None, 1)[0], tail.split(None, 1)[1]
    right = rest.split()
    if not right or PREP.search(f" {rest} "):
        return []
    rank = 0 if singularize(right[-1]) != right[-1] else 2
    full = _case(" ".join(_sing(words) if len(right) == 1 else words) + f" {conj} " + " ".join(_sing(right)))
    if len(right) == 1:
        parts = [_sing(words), words[:-1] + _sing(right)]
    elif len(words) == 1:
        parts = [words + _sing(right)[1:], _sing(right)]
    else:
        return [(full, False, rank)]
    return [(full, False, rank)] + [(_case(" ".join(x)), True, max(rank, 1)) for x in parts]


def category_kinds(name: str) -> list[tuple[str, bool, int]]:
    """Kinds a category name registers: (label, is_synonym, rank). [] for meta / container names."""
    name = name.replace("_", " ").strip()
    if not name or is_meta(name) or is_container(name):
        return []
    m = TYPES_OF.match(name)
    if m:
        pre = singularize(m.group(1)).lower()
        head, tail = split_head(m.group(2))
        words = head.split()
        if not words:
            return []
        base = " ".join(words[:-1] + [singularize(words[-1])]) + tail
        base = _case(base)
        out = [(f"{pre} of {base}", False, 1), (base, True, 1)]
        if not tail:
            out.append((f"{base} {pre}", True, 1))
        return out
    head, tail = split_head(name)
    words = head.split()
    if not words:
        return []
    if tail.startswith((" and ", " or ")):
        coord = _coordination(words, tail)
        if coord:
            return coord
    last = singularize(words[-1])
    rank = 0 if last != words[-1] else 2
    label = _case(" ".join(words[:-1] + [last]) + tail)
    out = [(label, False, rank)]
    if last.lower() in COMPOUND_TAIL and len(words) > 1 and not tail:
        out.append((_case(" ".join(words[:-1])), True, max(rank, 1)))
    return out


def member_label(title: str) -> str | None:
    """Clean article title -> member label, None for list / overview / "X in Y" pages."""
    t = title.replace("_", " ").strip()
    if not t or MEMBER_DROP.match(t) or OVERVIEW.search(t):
        return None
    t = PAREN.sub("", t).strip()
    return t or None
