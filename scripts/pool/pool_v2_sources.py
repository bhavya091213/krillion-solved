"""Pool v2: source list, gates (tiers) and the key/filter rules shared by the builder, the
embedder, the loader and the evaluation. No language model is involved anywhere.

Data: D:\\Data\\krillion-solved\\pool\\v2\\ (never in git). See docs/wiki/experiments/pool-v2.md.

Keys are the coverage study's cheap normaliser (cov_common.norm_key): lower case, diacritics
stripped, '&'->'and', apostrophes/full stops dropped, other punctuation to spaces, leading
"the/a/an" and trailing "(qualifier)" dropped. One row per distinct key.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "coverage"))
from cov_common import name_key, norm_key, strip_qualifier  # noqa: E402,F401

V2 = Path(r"D:\Data\krillion-solved\pool\v2")
OLD = Path(r"D:\Data\krillion-solved\pool\wiki")
WIKIS = Path(r"D:\Data\krillion-solved\pool\wikis")

# Gates (tier labels). A term's tier is the most permissive (lowest) gate of any source it is in.
DEFAULT, WORD, FOODBRAND, LONGTAIL, LOWVALUE = 0, 1, 2, 3, 4
TIER_NAMES = ["default", "word", "foodbrand", "longtail", "lowvalue"]

TOPIC_HIGH = ["mario", "starwars", "pixar", "nintendo", "dreamworks", "lotr", "transformers", "harrypotter",
              "gameofthrones", "disney", "muppet", "dc", "marvelcinematicuniverse", "memory-alpha", "netflix",
              "seinfeld", "taylorswift", "scoobydoo"]
TOPIC_LOW = ["batman", "breakingbad", "bulbapedia", "cartoonnetwork", "disneychannel", "friends", "ghibli",
             "jamesbond", "looneytunes", "marvel", "monopoly", "pokemon", "roalddahl", "seuss", "shrek", "simpsons",
             "snl", "stephenking", "theoffice", "wiisports"]
FOOD_LANGS = ["wiki_es", "wiki_fr", "wiki_it", "wiki_pt", "wiki_de"]
LOW_WIKIMEDIA = ["simplewiki", "wikispecies", "wikibooks_en", "wikivoyage_en", "wikiquote_en",
                 "wiki_nl", "wiki_pl", "wiki_sv", "wiki_id", "wiki_tr", "wiki_vi"]

# (name, base tier). Bit i of `sources` = SOURCES[i]. Order = build order = embedding priority.
# "wiki_pool" is the old pool (floor 10, junk filter); "en_all" is every English title and redirect
# (no floor, no junk filter); its tier is decided per term by EN_DEFAULT_MIN_VIEWS (see tiers()).
SOURCES: list[tuple[str, int]] = (
    [("wiki_pool", DEFAULT), ("en_all", LONGTAIL),
     ("enable", DEFAULT), ("wordfreq_en", DEFAULT), ("wiktionary_en_multiword", DEFAULT)]
    + [(w, DEFAULT) for w in TOPIC_HIGH]
    + [("wiktionary_en", WORD)]
    + [(w, FOODBRAND) for w in FOOD_LANGS]
    + [(w, LOWVALUE) for w in LOW_WIKIMEDIA + TOPIC_LOW]
)
BIT = {name: i for i, (name, _) in enumerate(SOURCES)}
assert len(SOURCES) <= 64

# en_all terms below the old floor go to the default gate when their best article has at least this
# many monthly views and the key is not junk-shaped; the rest go to the long-tail gate.
EN_DEFAULT_MIN_VIEWS = 5

_LATIN = re.compile(r"^[a-z0-9 \u00c0-\u024f]+$")
_LETTER = re.compile(r"[a-z\u00c0-\u024f]")
MAX_CHARS = 80


def keep_key(nk: str) -> bool:
    """Typeable-term filter for every source except the old pool: 1-80 chars, at least one letter,
    Latin script only (after the normaliser, which strips diacritics)."""
    return 0 < len(nk) <= MAX_CHARS and bool(_LATIN.match(nk)) and bool(_LETTER.search(nk))


_JUNK_PREFIX = re.compile(r"^(lists? of|index of|outline of|glossary of|timeline of|bibliography of|deaths in|"
                          r"main page$|lists? and|table of|comparison of)")
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_JUNK_DATE = re.compile(rf"^(({_MONTHS}) \d{{1,2}}|\d{{1,2}} ({_MONTHS})|({_MONTHS}) \d{{4}})$")
_JUNK_YEAR = re.compile(r"^\d{3,4}s?( bc| ad)?( in | at the | \d{2,4} )|^\d{4}s? ")


def is_junk(nk: str) -> bool:
    """build_pool.is_junk applied to a normalised key (list-of pages, dates, year-led titles)."""
    return bool(_JUNK_PREFIX.match(nk) or _JUNK_DATE.match(nk) or _JUNK_YEAR.match(nk))


def tiers(sources: np.ndarray, views: np.ndarray, junk: np.ndarray,
          en_min_views: int = EN_DEFAULT_MIN_VIEWS) -> np.ndarray:
    """Tier per row: the lowest gate among its sources; en_all counts as DEFAULT only when
    views >= en_min_views and not junk."""
    out = np.full(len(sources), LOWVALUE, np.uint8)
    for name, base in SOURCES:
        has = (sources & np.uint64(1 << BIT[name])) != 0
        if name == "en_all":
            t = np.where((views >= en_min_views) & ~junk, DEFAULT, LONGTAIL).astype(np.uint8)
            out = np.where(has, np.minimum(out, t), out)
        else:
            out = np.where(has, np.minimum(out, np.uint8(base)), out)
    return out


def source_mask(names) -> np.uint64:
    m = 0
    for n in names:
        m |= 1 << BIT[n]
    return np.uint64(m)
