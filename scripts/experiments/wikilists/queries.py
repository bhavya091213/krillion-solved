"""Prompt text -> noun-phrase query variants, with plain string rules (no language model)."""

from __future__ import annotations

import re
import unicodedata

LEADS = ("one of the ", "the first name of ", "the name of ", "a type of ", "a kind of ", "a species of ",
         "an ", "a ", "the ", "one ", "some ")
QUALIFIERS = (" that ", " which ", " who ", " whose ", " with ", " without ", " from ", " by ", " in ", " on ",
              " starring ", " featuring ", " recorded ", " released ", " used ", " made ", " starting ",
              " containing ", " where ", " you ", " anywhere ", " smaller ", " larger ", " over ", " built ",
              " associated ", " of ", " for ", " at ", " but ", " like ", " not ", " has ", " can ", " is ", " operates ",
              " borrowed ", " played ", " might ", " naturally ", " feeds ", " to ")
STOP = {"a", "an", "the", "of", "in", "on", "by", "with", "for", "and", "or", "to", "from", "that", "is",
        "list", "lists", "category", "name", "any", "anywhere", "world", "you", "can", "s", "one", "type",
        "types", "kind", "kinds", "something", "someone", "must", "count", "only", "not", "but", "starring",
        "featuring", "recorded", "released", "own", "species", "item", "thing", "member", "brand", "variety"}
SYN = {"movie": "film", "movies": "film", "filmography": "film", "bibliography": "book", "novel": "book",
       "videogame": "game", "tv": "television", "nation": "country", "nations": "country"}
IRREGULAR = {"person": "people", "child": "children", "man": "men", "woman": "women", "mouse": "mice",
             "goose": "geese", "foot": "feet", "tooth": "teeth", "fish": "fish", "sheep": "sheep",
             "deer": "deer", "species": "species", "series": "series", "cactus": "cacti"}


def fold(text: str) -> str:
    """Accents removed, curly quotes straightened."""
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def plural(word: str) -> str:
    w = word.lower()
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w in ("something", "someone", "somebody", "anything") or "'" in w or (w.endswith("s") and not w.endswith("ss")):
        return word  # already plural, or not a countable head
    if re.search(r"(s|x|z|ch|sh)$", w):
        return word + "es"
    if re.search(r"[^aeiou]y$", w):
        return word[:-1] + "ies"
    if w.endswith("fe"):
        return word[:-2] + "ves"
    return word + "s"


def core_phrase(text: str) -> str:
    t = fold(text).strip()
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"[.?!]+$", "", t.strip())
    t = re.sub(r"^name\s+", "", t, flags=re.I)
    t = re.sub(r"\b(that|it|what|who)'s\b", r"\1 is", t, flags=re.I)
    for _ in range(3):
        low = t.lower()
        for lead in LEADS:
            if low.startswith(lead):
                t = t[len(lead):]
                break
    t = re.sub(r"\s+", " ", t).strip(" ,;:-")
    return t


def head_phrase(phrase: str) -> str:
    """Phrase cut before the first qualifier word ("song recorded by Elvis" -> "song")."""
    low = " " + phrase.lower() + " "
    cut = len(low)
    for q in QUALIFIERS:
        i = low.find(q, 1)
        if 0 < i < cut:
            cut = i
    head = phrase[:max(cut - 1, 0)].strip(" ,")
    return head or phrase


def pluralize_phrase(phrase: str, head: str) -> str:
    """Pluralize the last word of the head inside the phrase."""
    if not head:
        return phrase
    words = head.split(" ")
    words[-1] = plural(words[-1])
    return " ".join(words) + phrase[len(head):]


def swap_phrase(phrase: str, head: str) -> str:
    """"characters from Stranger Things" -> "Stranger Things characters" (Wikipedia list naming)."""
    m = re.match(r"(from|in|of|on|at|by) (the |a |an )?(.+)$", phrase[len(head):].strip(), flags=re.I)
    if not m or head == phrase:
        return ""
    obj = re.split(r",| or | and | that | which | who | with ", m.group(3))[0].strip()
    return f"{obj} {pluralize_phrase(head, head)}" if obj and len(obj.split()) <= 4 else ""


def variants(text: str) -> dict:
    phrase = core_phrase(text)
    head = head_phrase(phrase)
    return {
        "phrase": phrase,
        "head": head,
        "plural_phrase": pluralize_phrase(phrase, head),
        "plural_head": pluralize_phrase(head, head),
        "swap": swap_phrase(phrase, head),
        "tokens": content_tokens(phrase),
        "head_tokens": content_tokens(head),
    }


def stem(tok: str) -> str:
    if len(tok) <= 3 or tok.endswith("ss") or tok in ("species", "series"):
        return tok
    if tok.endswith("ies"):
        return tok[:-3] + "y"
    if re.search(r"(x|z|ch|sh|sses)es$", tok) or tok.endswith("sses"):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("us"):
        return tok[:-1]
    return tok


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", fold(text).lower())
    return {SYN.get(t, stem(t)) for t in toks if t not in STOP and len(t) > 1}


def relevance(title: str, v: dict) -> float:
    """How well a list/category title matches the prompt: share of prompt tokens covered, head weighted,
    lightly penalised for extra title tokens."""
    t = re.sub(r"^(category:|lists? of )", "", fold(title).lower())
    tt = content_tokens(t)
    if not tt or not v["tokens"]:
        return 0.0
    cover = len(tt & v["tokens"]) / len(v["tokens"])
    head = len(tt & v["head_tokens"]) / max(len(v["head_tokens"]), 1)
    extra = len(tt - v["tokens"]) / len(tt)
    noun = content_tokens(v["head"].split(" ")[-1]) if v["head"] else set()
    factor = 1.0 if not noun or noun & tt else 0.4  # the head noun itself must appear
    return round(factor * (0.5 * cover + 0.5 * head - 0.25 * extra), 3)
