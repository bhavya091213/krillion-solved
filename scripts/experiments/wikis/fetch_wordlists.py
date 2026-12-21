"""Part C word lists.

1. wiktionary_en_multiword: members of Category:English_multiword_terms on en.wiktionary.org
   (list=categorymembers, ns 0, 500 per request; same politeness, robots check and cache as
   crawl_topic_wikis.py).
2. enable: the ENABLE word list (public domain), one plain-text file.
3. wordfreq_en: wordfreq's English list (already installed locally, no download).
Out: D:/Data/krillion-solved/pool/wikis/<source>/titles.txt (+ raw / cache).
Run: .venv/Scripts/python.exe scripts/experiments/wikis/fetch_wordlists.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crawl_topic_wikis import DEST, allowed, get, robots_rules  # noqa: E402

WIKT_API = "https://en.wiktionary.org/w/api.php"
ENABLE_URL = "https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt"
CAP = 400_000


def wiktionary_multiword() -> dict:
    d = DEST / "wiktionary_en_multiword"
    cache = d / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    u = urlparse(WIKT_API)
    rb = robots_rules(u.netloc)
    probe = u.path + "?action=query&list=categorymembers&format=json"
    if rb is None or not allowed(rb[0], probe):
        return {"source": d.name, "skipped": "robots"}
    titles, cont = [], None
    while len(titles) < CAP:
        params = {"action": "query", "list": "categorymembers", "cmtitle": "Category:English multiword terms",
                  "cmnamespace": 0, "cmlimit": 500, "format": "json", "formatversion": 2}
        if cont:
            params["cmcontinue"] = cont
        f = cache / (hashlib.sha1((cont or "").encode()).hexdigest()[:16] + ".json")
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
        else:
            r = get(WIKT_API, params)
            if r.status_code != 200 or "json" not in r.headers.get("Content-Type", ""):
                return {"source": d.name, "skipped": f"HTTP {r.status_code}", "partial": len(titles)}
            data = r.json()
            f.write_text(json.dumps(data), encoding="utf-8")
        titles += [p["title"] for p in data.get("query", {}).get("categorymembers", [])]
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont:
            break
    titles = sorted(set(titles))
    (d / "titles.txt").write_text("\n".join(titles) + "\n", encoding="utf-8")
    return {"source": d.name, "url": WIKT_API + " (Category:English multiword terms)", "titles": len(titles),
            "licence": "CC BY-SA 4.0 (Wiktionary)", "robots_from": rb[1]}


def enable() -> dict:
    d = DEST / "enable"
    d.mkdir(parents=True, exist_ok=True)
    raw = d / "enable1.txt"
    if not raw.exists():
        r = get(ENABLE_URL)
        r.raise_for_status()
        raw.write_bytes(r.content)
    words = sorted({w.strip() for w in raw.read_text(encoding="utf-8", errors="replace").splitlines() if w.strip()})
    (d / "titles.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    return {"source": "enable", "url": ENABLE_URL, "bytes": raw.stat().st_size, "titles": len(words),
            "licence": "public domain (ENABLE, per repository)"}


def wordfreq_en() -> dict:
    from wordfreq import top_n_list
    d = DEST / "wordfreq_en"
    d.mkdir(parents=True, exist_ok=True)
    words = sorted(set(top_n_list("en", 10_000_000, wordlist="large")))
    (d / "titles.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    return {"source": "wordfreq_en", "url": "local wordfreq package (large en list)", "titles": len(words),
            "licence": "Apache 2.0 code / CC BY-SA 4.0 data (wordfreq)"}


def main() -> None:
    out = []
    for fn in (enable, wordfreq_en, wiktionary_multiword):
        try:
            rec = fn()
        except Exception as e:
            rec = {"source": fn.__name__, "error": repr(e)[:200]}
        print(rec, flush=True)
        out.append(rec)
    (DEST / "wordlists.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
