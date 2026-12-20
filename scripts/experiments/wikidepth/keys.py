"""Forgiving title/answer normalisation shared by the wikidepth scan and features."""

from __future__ import annotations

import re
import unicodedata

VARIANT_PATTERN = re.compile(r"^(.*\S)\s*\(([^()]+)\)$")
_PUNCT = {ord(c): " " for c in "_-–—/\\.,:;!?\"()[]{}*+=|<>~^`@#%$"}
_PUNCT.update({ord("'"): None, ord("’"): None, ord("‘"): None, ord("&"): " and "})
LEADING = frozenset(("the", "a", "an"))


def exact_key(text: str) -> str:
    """Same as scripts/pageviews.py name_key."""
    return " ".join(text.replace("_", " ").lower().split())


def _fold(text: str) -> str:
    if not text.isascii():
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return text


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def fuzzy_key(text: str) -> str:
    """Lower, strip diacritics, &->and, drop punctuation/apostrophes, drop a leading
    article, singularise each word and join without spaces (so hyphen/space/none agree)."""
    words = _fold(text).lower().translate(_PUNCT).split()
    if len(words) > 1 and words[0] in LEADING:
        words = words[1:]
    return "".join(_singular(w) for w in words)


def split_title(title: str) -> tuple[str, str]:
    """Raw title -> (base text, bracket text lowercased) ; bracket '' if none."""
    text = title.replace("_", " ").strip()
    match = VARIANT_PATTERN.match(text)
    if match:
        return match.group(1), match.group(2).lower()
    return text, ""
