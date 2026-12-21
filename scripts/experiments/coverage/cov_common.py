"""Shared loaders and normalisers for the coverage-gap analysis (dev prompts only).

Never reads split.json["test"] prompts: dev_prompts() keeps only dev_folds ids.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(r"D:\Dev\krillion-solved")
POOL_DIR = Path(r"D:\Data\krillion-solved\pool\wiki")
OUT = ROOT / "data" / "experiments" / "coverage"
TIER_NAMES = ["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"]
_QUAL = re.compile(r"^(.*\S)\s+\(([^()]*)\)$")
_PUNCT = re.compile(r"[^\w\s]")
_ARTICLE = re.compile(r"^(the|a|an)\s+")


def name_key(text: str) -> str:
    """Same as scripts/pageviews.py name_key (the pool's own key)."""
    return " ".join(text.replace("_", " ").lower().split())


def strip_qualifier(key: str) -> str:
    m = _QUAL.match(key)
    return m.group(1) if m else key


def deaccent(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def norm_key(text: str) -> str:
    """Cheap normaliser: name_key + diacritics, '&'->'and', punctuation/hyphens->space,
    apostrophes dropped, leading article dropped, trailing '(qualifier)' dropped."""
    k = strip_qualifier(name_key(text))
    k = deaccent(k).replace("&", " and ").replace("'", "").replace("\u2019", "").replace(".", "")
    k = _PUNCT.sub(" ", k)
    k = " ".join(k.split())
    k = _ARTICLE.sub("", k)
    return k


def plural_variants(k: str) -> list[str]:
    """Singular/plural guesses on the last word of a normalised key."""
    if not k:
        return []
    head, _, last = k.rpartition(" ")
    pre = head + " " if head else ""
    out = []
    if last.endswith("ies") and len(last) > 4:
        out.append(last[:-3] + "y")
    if last.endswith("es") and len(last) > 3:
        out.append(last[:-2])
    if last.endswith("s") and len(last) > 2:
        out.append(last[:-1])
    else:
        out.append(last + "s")
        out.append(last + "es")
        if last.endswith("y"):
            out.append(last[:-1] + "ies")
    return [pre + w for w in out]


def dev_prompts() -> list[dict]:
    split = json.loads((ROOT / "data/dataset/split.json").read_text(encoding="utf-8"))
    dev = {i for fold in split["dev_folds"] for i in fold}
    test = set(split["test"])
    rows = []
    with open(ROOT / "data/dataset/prompts.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["id"] in dev and r["id"] not in test:
                rows.append(r)
    return rows


def size_group(n: int) -> str:
    return "<100" if n < 100 else ("100-999" if n < 1000 else "1000+")


def pool_strings() -> list[str]:
    return (POOL_DIR / "strings.txt").read_text(encoding="utf-8").split("\n")[:-1]


def en_title_keys() -> set[str]:
    """name_key of every English title (redirects included, no view floor, no junk filter),
    with its trailing '(qualifier)' removed: 'is it in English Wikipedia at all'."""
    keys = set()
    with open(POOL_DIR / "en_titles.tsv", encoding="utf-8") as fh:
        for line in fh:
            t = line.split("\t", 1)[0]
            keys.add(strip_qualifier(name_key(t)))
    return keys


# Prompt groups: first matching pattern wins (order matters).
PROMPT_GROUPS = [
    ("wordplay / letter pattern", r"\bletters?\b|starts? with|ends? (with|in)\b|ending in|begins? with|beginning with"
     r"|contain(s|ing)?\b|rhym|syllable|anagram|spelled|vowel|palindrom|homophone|compound word|-letter"),
    ("words / language", r"\bwords?\b|phrase|slang|idiom|\bverb|adjective|\bnoun|expression|\bterm\b|terms\b|synonym"
     r"|abbreviation|acronym|insult|nickname for|greeting"),
    ("fiction / characters", r"fictional|character|villain|superhero|super hero|cartoon|anime|pok[eé]mon|wizard|monster"
     r"|mythical|mythology|\bgod\b|goddess|muppet|disney princess|protagonist|cryptid|avengers"),
    ("people", r"\bperson\b|someone|\bpeople\b|actor|actress|singer|athlete|player\b|president|author|writer|musician"
     r"|rapper|artist\b|celebrity|scientist|politician|famous|\bwho\b|chef\b|comedian|youtuber|director\b|king\b|queen\b"
     r"|poet\b|philosopher|inventor|explorer|composer|painter|model\b|wrestler|coach|driver\b|pope|serving in"),
    ("film / TV", r"movie|\bfilm|\btv\b|television|\bshow\b|series|sitcom|episode|netflix|pixar|bond film|broadway|musical\b|play\b"),
    ("music", r"\bsong|album|\bband\b|music|instrument|genre|\bdance|opera"),
    ("games / sports", r"video game|\bgame|sport|\bteam|league|olympic|football|basketball|soccer|baseball|hockey|\bnfl\b"
     r"|\bnba\b|\bmlb\b|nhl|tennis|golf|chess|card game|board game|yoga|martial art|wrestling|fencing"),
    ("food / drink", r"food|dish|fruit|vegetable|drink|cocktail|beer|wine|cheese|candy|dessert|snack|spice|sauce|bread"
     r"|cereal|restaurant|cookie|pasta|noodle|meat|soup|cake|pie\b|coffee|tea\b|herb|flour|nut\b|butter|sandwich|ingredient"
     r"|breakfast|chocolate|ice cream|soda|liquor|spirit|condiment|seafood|pastry|salad|chip"),
    ("animals / plants", r"animal|\bbirds?\b|\bfish|\bdog|\bcat\b|breed|insect|mammal|reptile|amphibian|plant|tree\b|trees\b"
     r"|flower|species|\bbug|marsupial|primate|rodent|shark|snake|spider|whale|dinosaur|horse|mushroom|fungus|crop|weed"),
    ("places", r"country|countries|\bcit(y|ies)\b|\bstate\b|states\b|place|capital|river|mountain|island|lake|\btown|landmark"
     r"|bridge|\bpark|street|ocean|\bsea\b|desert|volcano|region|province|county|airport|stadium|university|college"
     r"|building|museum|neighborhood|continent|nation|territor|europe|africa|asia|america"),
    ("science / body / tech", r"chemical|element|disease|bone|organ\b|science|planet|\bstar\b|constellation|mineral|\brock"
     r"|software|programming|\bapp\b|website|computer|math|body|muscle|medic|drug|vitamin|astronom|physics|biology"
     r"|cell\b|gene|virus|protein|tooth|phobia|weather|cloud|gas\b|metal|gem|crystal|unit of|internet|youtube|social media"),
    ("brands / companies / orgs", r"brand|company|companies|\bcar\b|cars\b|vehicle|product|logo|store|chain|airline"
     r"|organization|organisation|news|magazine|newspaper|network|retailer|manufacturer|bank\b|charity|website"),
]
_PROMPT_GROUP_RE = [(g, re.compile(p, re.I)) for g, p in PROMPT_GROUPS]


def prompt_group(text: str) -> str:
    t = text.lower().removeprefix("name ")
    for g, rx in _PROMPT_GROUP_RE:
        if rx.search(t):
            return g
    return "objects / concepts / other"


_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the of or and in on to for from with by name that is not".split())


def prompt_words(text: str) -> frozenset[str]:
    """Same as scripts/pageviews.py prompt_words (content words plus naive singulars)."""
    words = set(_WORD.findall(deaccent(text.lower()))) - _STOP
    return frozenset(words | {w[:-1] for w in words if w.endswith("s") and len(w) > 3})
