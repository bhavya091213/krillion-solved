"""Pronunciations from the CMU Pronouncing Dictionary (parsed as untrusted text, never executed).

phones(word) -> list of phoneme lists (stress digits kept) or [] when unknown.
syllables(term) -> int | None: sum over the term's words (CMU vowel count, else a vowel-group guess).
rhyme_part(word) -> tuple of phonemes from the last stressed vowel to the end (stress stripped).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

CMU = Path(r"D:\Data\krillion-solved\wordlists\cmudict\cmudict.dict")
_LINE = re.compile(r"^([a-z0-9'.\-_]+)(?:\(\d+\))?\s+([A-Z0-9 ]+?)\s*(?:#.*)?$")
_D: dict[str, list[list[str]]] | None = None


def _load() -> dict[str, list[list[str]]]:
    global _D
    if _D is None:
        d: dict[str, list[list[str]]] = {}
        with CMU.open(encoding="utf-8", errors="replace") as h:
            for line in h:
                m = _LINE.match(line.strip())
                if m and len(m.group(2)) < 200:
                    d.setdefault(m.group(1), []).append(m.group(2).split())
        _D = d
    return _D


def known(word: str) -> bool:
    return word.lower() in _load()


def phones(word: str) -> list[list[str]]:
    return _load().get(word.lower(), [])


def _guess_syll(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    return max(n, 1)


def word_sylls(word: str) -> set[int]:
    """CMU counts, plus the casual count where an unstressed IY/IH glides into the next vowel (Ro-ma-nia)."""
    ps = phones(word)
    if not ps:
        g = _guess_syll(word)
        return {g, g - len(re.findall(r"[iy][aou]", word.lower()))} - {0}
    out = set()
    for p in ps:
        n = sum(ph[-1].isdigit() for ph in p)
        glide = sum(1 for a, b in zip(p, p[1:]) if a in ("IY0", "IH0") and b[-1].isdigit())
        out |= {n, n - glide}
    return out - {0}


@lru_cache(maxsize=200000)
def syllable_options(term: str) -> frozenset[int]:
    """All syllable counts the term can have (pronunciation variants per word)."""
    words = re.findall(r"[a-z0-9']+", term.lower())
    if not words:
        return frozenset()
    tot = {0}
    for w in words:
        tot = {a + b for a in tot for b in word_sylls(w)}
    return frozenset(tot)


def rhyme_parts(word: str) -> set[tuple[str, ...]]:
    out = set()
    for p in phones(word):
        idx = [i for i, ph in enumerate(p) if ph[-1] in "12"] or [i for i, ph in enumerate(p) if ph[-1].isdigit()]
        if idx:
            out.add(tuple(re.sub(r"\d", "", ph) for ph in p[idx[-1]:]))
    return out


def last_word(term: str) -> str:
    ws = re.findall(r"[a-z']+", term.lower())
    return ws[-1] if ws else ""


def rhymes(a: str, b: str) -> bool | None:
    """True / False when both are in CMU, None when unknown. Identical words do not rhyme."""
    if a.lower() == b.lower():
        return False
    ra, rb = rhyme_parts(a), rhyme_parts(b)
    if not ra or not rb:
        return None
    return bool(ra & rb)


def ends_with_sound(term: str, sound: tuple[str, ...]) -> bool | None:
    ps = phones(last_word(term))
    if not ps:
        return ends_with_sound_spelled(term, sound)
    return any(tuple(re.sub(r"\d", "", x) for x in p[-len(sound):]) == sound for p in ps)


def silent_letter(term: str, letter: str) -> bool | None:
    """The letter is written but its phoneme is absent (rough: B, K, W, H, G, L, T, P, N, D)."""
    ph = {"b": "B", "k": "K", "w": "W", "h": "HH", "g": "G", "l": "L", "t": "T", "p": "P", "n": "N", "d": "D"}
    w = re.sub(r"[^a-z]", "", term.lower())
    if letter not in w or letter not in ph:
        return False
    hits = []
    for x in re.findall(r"[a-z']+", term.lower()):
        if letter not in x:
            continue
        ps = phones(x)
        if ps:  # more written letters than spoken phonemes (ck / kk spelled twice, spoken once, is not silent)
            n_let = len(re.findall(rf"{letter}+", x.replace("ck", "k")))
            hits.append(any(n_let > [re.sub(r"\d", "", y) for y in p].count(ph[letter]) for p in ps))
        elif letter in SILENT_SPELL:
            hits.append(bool(re.search(SILENT_SPELL[letter], x)))
    return any(hits) if hits else None


SILENT_SPELL = {"b": r"mb(?![aeiouy])|mb$|bt", "w": r"wr|^who|[aeo]w(?![aeiouy])|^sword|^answer|two",
                "k": r"^kn|kn", "g": r"^gn|gn$|gn(?![aeiouy])|gh", "p": r"^ps|^pn|^pt|mpt", "h": r"^h(?=onou|our|eir)|gh|rh",
                "l": r"alk|olk|alm|ould", "t": r"stl|ften|tch", "n": r"mn$", "d": r"dge|wednes"}
END_SPELL = {("IY",): r"(?:y|ee|ie|ey|i|ea)$", ("UW",): r"(?:oo|ew|ue|u|ou)$", ("EY",): r"(?:ay|ey|ei|e|et)$",
             ("OW",): r"(?:o|ow|oe|eau|ough)$", ("AY",): r"(?:y|ie|igh|ye|ai)$"}


def ends_with_sound_spelled(term: str, sound: tuple[str, ...]) -> bool:
    pat = END_SPELL.get(tuple(sound))
    return bool(pat and re.search(pat, last_word(term)))
