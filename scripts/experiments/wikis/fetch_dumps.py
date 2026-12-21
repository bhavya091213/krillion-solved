"""Fetch Wikimedia `*-latest-all-titles-in-ns0.gz` title lists (HEAD-checked, skip > 1 GB).

Raw file -> D:/Data/krillion-solved/pool/wikis/<source>/raw.gz
Normalised -> titles.txt (one title per line, underscores to spaces, deduplicated).
Downloaded files are untrusted text: only gzip-decoded and split into lines.
Writes downloads.json (url, bytes, licence) next to the sources.
Run: .venv/Scripts/python.exe -I scripts/experiments/wikis/fetch_dumps.py
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import requests

DEST = Path(r"D:\Data\krillion-solved\pool\wikis")
UA = {"User-Agent": "krillion-research/0.1"}
MAX_BYTES = 1 << 30
BASE = "https://dumps.wikimedia.org/{w}/latest/{w}-latest-all-titles-in-ns0.gz"
LICENCE = "CC BY-SA 4.0 / GFDL (Wikimedia dumps; titles)"
SOURCES = {
    "wiktionary_en": "enwiktionary", "wikispecies": "specieswiki", "wikivoyage_en": "enwikivoyage",
    "wikiquote_en": "enwikiquote", "wikibooks_en": "enwikibooks", "simplewiki": "simplewiki",
    "wiki_es": "eswiki", "wiki_fr": "frwiki", "wiki_de": "dewiki", "wiki_it": "itwiki",
    "wiki_pt": "ptwiki", "wiki_nl": "nlwiki", "wiki_pl": "plwiki", "wiki_sv": "svwiki",
    "wiki_id": "idwiki", "wiki_tr": "trwiki", "wiki_vi": "viwiki",
}


def fetch(src: str, wiki: str) -> dict:
    url = BASE.format(w=wiki)
    d = DEST / src
    d.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, headers=UA, timeout=30, allow_redirects=True)
    size = int(head.headers.get("Content-Length", -1))
    rec = {"source": src, "url": url, "bytes": size, "licence": LICENCE, "status": head.status_code}
    if head.status_code != 200 or size > MAX_BYTES:
        rec["skipped"] = "too large" if size > MAX_BYTES else f"HTTP {head.status_code}"
        return rec
    raw = d / "raw.gz"
    if not (raw.exists() and raw.stat().st_size == size):
        with requests.get(url, headers=UA, timeout=120, stream=True) as r:
            r.raise_for_status()
            with open(raw, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        time.sleep(1)
    seen = set()
    with gzip.open(raw, "rt", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            t = line.rstrip("\n").replace("_", " ").strip()
            if i == 0 and t == "page title":
                continue
            if t:
                seen.add(t)
    (d / "titles.txt").write_text("\n".join(sorted(seen)) + "\n", encoding="utf-8")
    rec["titles"] = len(seen)
    return rec


def main() -> None:
    out = []
    for src, wiki in SOURCES.items():
        try:
            rec = fetch(src, wiki)
        except Exception as e:  # report and continue with the next source
            rec = {"source": src, "url": BASE.format(w=wiki), "error": repr(e)}
        print(rec, flush=True)
        out.append(rec)
    (DEST / "downloads_dumps.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
