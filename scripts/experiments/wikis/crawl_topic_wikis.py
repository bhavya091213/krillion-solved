"""Collect namespace-0 page titles (redirects included) from topic wikis via the public
MediaWiki API (action=query&list=allpages, 500 per request).

Politeness: User-Agent "krillion-research/0.1", <= 2 requests/s overall, every reply cached,
stop a wiki at 200,000 titles, skip a wiki whose API refuses or whose robots.txt disallows the
API path. robots.txt is read directly; if the host serves a bot challenge instead of the file,
the latest Wayback Machine copy is read (never the challenge itself).
Replies are untrusted text: parsed as JSON only.

Out: D:/Data/krillion-solved/pool/wikis/<source>/cache/*.json, titles.txt, meta.json;
     D:/Data/krillion-solved/pool/wikis/crawl_topic.json (one record per wiki).
Run: .venv/Scripts/python.exe scripts/experiments/wikis/crawl_topic_wikis.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wiki_list import WIKIS  # noqa: E402

DEST = Path(r"D:\Data\krillion-solved\pool\wikis")
UA = {"User-Agent": "krillion-research/0.1"}
CAP = 200_000
MIN_GAP = 0.55
_last = [0.0]


def get(url: str, params: dict | None = None) -> requests.Response:
    wait = MIN_GAP - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    try:
        return requests.get(url, params=params, headers=UA, timeout=60)
    finally:
        _last[0] = time.time()


def robots_rules(host: str) -> tuple[list[tuple[str, str]], str] | None:
    """(rules for User-agent '*', where read) or None if unreadable."""
    for src, url in (("direct", f"https://{host}/robots.txt"),
                     ("wayback", f"https://web.archive.org/web/2026id_/https://{host}/robots.txt")):
        r = get(url)
        if r.status_code == 200 and "<html" not in r.text[:500].lower():
            return parse_robots(r.text), src
    platform = DEST / "_robots" / "fandom.com.txt"  # Fandom serves one platform-wide robots.txt
    if host.endswith(".fandom.com") and platform.exists():
        return parse_robots(platform.read_text(encoding="utf-8")), "fandom platform copy (Wayback)"
    return None


def parse_robots(text: str) -> list[tuple[str, str]]:
    rules, agents, in_rules = [], set(), False
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        k, v = (s.strip() for s in line.split(":", 1))
        k = k.lower()
        if k == "user-agent":
            if in_rules:
                agents, in_rules = set(), False
            agents.add(v.lower())
        elif k in ("allow", "disallow"):
            in_rules = True
            if "*" in agents and v:
                rules.append((k, v))
    return rules


def allowed(rules: list[tuple[str, str]], path: str) -> bool:
    """Longest matching rule wins, Allow wins ties (Google semantics, '*' and '$' supported)."""
    best = (-1, True)
    for kind, pat in rules:
        rx = "^" + re.escape(pat).replace(r"\*", ".*").replace(r"\$", "$")
        if re.match(rx, path):
            cand = (len(pat), kind == "allow")
            if cand[0] > best[0] or (cand[0] == best[0] and cand[1]):
                best = cand
    return best[1]


def crawl(name: str, api: str) -> dict:
    d = DEST / name
    cache = d / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    u = urlparse(api)
    rec = {"source": name, "api": api}
    rb = robots_rules(u.netloc)
    if rb is None:
        return {**rec, "skipped": "robots.txt unreadable"}
    rules, rec["robots_from"] = rb
    probe = u.path + "?action=query&list=allpages&apnamespace=0&aplimit=500&format=json"
    if not allowed(rules, probe):
        return {**rec, "skipped": "robots.txt disallows API path"}
    titles, cont, n_req = [], None, 0
    while len(titles) < CAP:
        params = {"action": "query", "list": "allpages", "apnamespace": 0, "aplimit": 500,
                  "format": "json", "formatversion": 2}
        if cont:
            params["apcontinue"] = cont
        key = hashlib.sha1((cont or "").encode("utf-8")).hexdigest()[:16]
        f = cache / f"{key}.json"
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
        else:
            r = get(api, params)
            n_req += 1
            ctype = r.headers.get("Content-Type", "")
            if r.status_code != 200 or "json" not in ctype:
                return {**rec, "skipped": f"API refused (HTTP {r.status_code}, {ctype[:30]})",
                        "titles_before_refusal": len(titles)}
            data = r.json()
            if "error" in data:
                return {**rec, "skipped": f"API error {data['error'].get('code')}"}
            f.write_text(json.dumps(data), encoding="utf-8")
        titles += [p["title"] for p in data.get("query", {}).get("allpages", [])]
        cont = data.get("continue", {}).get("apcontinue")
        if not cont:
            break
    titles = sorted(set(titles))[:CAP] if len(titles) >= CAP else sorted(set(titles))
    (d / "titles.txt").write_text("\n".join(titles) + "\n", encoding="utf-8")
    rec.update(titles=len(titles), capped=bool(cont), new_requests=n_req)
    (d / "meta.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main() -> None:
    only = set(sys.argv[1:])
    out_f = DEST / "crawl_topic.json"
    done = {r["source"]: r for r in json.loads(out_f.read_text(encoding="utf-8"))} if out_f.exists() else {}
    for name, api, _cue in WIKIS:
        if only and name not in only:
            continue
        try:
            rec = crawl(name, api)
        except Exception as e:  # record and move on
            rec = {"source": name, "api": api, "skipped": f"error {e!r}"[:200]}
        done[name] = rec
        print(rec, flush=True)
        out_f.write_text(json.dumps(list(done.values()), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
