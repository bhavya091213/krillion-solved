"""English-looking multi-word Wiktionary entries, derived from the downloaded ns0 title list.

The Wiktionary API (category "English multiword terms") is disallowed by robots.txt (/w/), so
this is a proxy: titles of 2-4 words, ASCII letters / hyphen / apostrophe only, every word in
the wordfreq large English list. Out: pool/wikis/wiktionary_en_multiword/titles.txt
Run: .venv/Scripts/python.exe scripts/experiments/wikis/derive_wikt_multiword.py
"""

from __future__ import annotations

import re
from pathlib import Path

from wordfreq import top_n_list

SRC = Path(r"D:\Data\krillion-solved\pool\wikis\wiktionary_en\titles.txt")
DST = Path(r"D:\Data\krillion-solved\pool\wikis\wiktionary_en_multiword")
_OK = re.compile(r"^[A-Za-z][A-Za-z' -]*[A-Za-z]$")


def main() -> None:
    vocab = set(top_n_list("en", 10_000_000, wordlist="large"))
    out = []
    with open(SRC, encoding="utf-8") as fh:
        for line in fh:
            t = line.rstrip("\n")
            words = t.replace("-", " ").split()
            if 2 <= len(words) <= 4 and _OK.match(t) and all(w.lower().strip("'") in vocab for w in words):
                out.append(t)
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "titles.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(len(out))


if __name__ == "__main__":
    main()
