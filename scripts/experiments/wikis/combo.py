"""Gains of candidate merge sets from flags.npz (norm level); new terms = sum over members
(an upper bound, members overlap). Run: .venv/Scripts/python.exe scripts/experiments/wikis/combo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import tier_stats  # noqa: E402
from measure_common import OUT, Answers  # noqa: E402

TOPIC_TOP = ["mario", "starwars", "pixar", "nintendo", "dreamworks", "lotr", "harrypotter", "gameofthrones",
             "transformers", "disney", "muppet", "dc", "marvelcinematicuniverse", "netflix", "seinfeld",
             "taylorswift", "scoobydoo", "memory-alpha", "batman", "bulbapedia"]
SETS = {
    "word lists (enable + wordfreq + wikt multiword)": ["enable", "wordfreq_en", "wiktionary_en_multiword"],
    "wiktionary_en (all)": ["wiktionary_en"],
    "top-20 topic wikis": TOPIC_TOP,
    "recommended: word lists + top-20 topic wikis": ["enable", "wordfreq_en", "wiktionary_en_multiword"] + TOPIC_TOP,
    "recommended + wiktionary_en + es/fr/it/pt": ["enable", "wordfreq_en", "wiktionary_en_multiword", "wiktionary_en",
                                                  "wiki_es", "wiki_fr", "wiki_it", "wiki_pt"] + TOPIC_TOP,
}


def main() -> None:
    ans = Answers()
    flags = dict(np.load(OUT / "flags.npz"))
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    for name, members in SETS.items():
        g = np.logical_or.reduce([flags[m] for m in members])
        st = tier_stats(ans, g)
        new = sum(res[m]["new_terms"] for m in members)
        tot = sum(st[t]["answers"] for t in st)
        print(f"{name}: new<={new:,} " + " ".join(
            f"{t} +{st[t]['answers']:,} ({st[t]['micro']*100:.2f}/{st[t]['macro']*100:.2f})" for t in st)
            + f" perM>={tot / new * 1e6:,.0f}")


if __name__ == "__main__":
    main()
