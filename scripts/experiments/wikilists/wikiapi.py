"""Polite, disk-cached client for the public en.wikipedia MediaWiki API (read-only).

Every reply is cached under D:/Data/krillion-solved/wikilists/cache/ keyed by a hash of the request,
so nothing is fetched twice. At most RATE requests per second; generic User-Agent, no personal details.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

API = "https://en.wikipedia.org/w/api.php"
CACHE = Path(r"D:\Data\krillion-solved\wikilists\cache")
HEADERS = {"User-Agent": "krillion-research/0.1 (non-commercial research script)"}
# Wikimedia allows 10 requests/min to clients whose User-Agent carries no contact details (we add none);
# 200/min needs a contact e-mail or URL in the User-Agent. See mediawiki.org Wikimedia_APIs/Rate_limits.
RATE = 1 / 6.2  # requests per second

_session = requests.Session()
_session.headers.update(HEADERS)
_last = [0.0]
STATS = {"fetched": 0, "cached": 0}


def _key(params: dict) -> str:
    blob = json.dumps(sorted(params.items()), ensure_ascii=True)
    return hashlib.sha1(blob.encode("ascii")).hexdigest()


def get(params: dict) -> dict:
    """One API call (format=json added); cached on disk. Returns {} on persistent failure."""
    params = {**params, "action": params.get("action", "query"), "format": "json", "formatversion": "2"}
    key = _key(params)
    path = CACHE / key[:2] / f"{key}.json"
    if path.exists():
        STATS["cached"] += 1
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(6):
        wait = _last[0] + 1.0 / RATE - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            resp = _session.get(API, params=params, timeout=30)
            if resp.status_code == 429 or resp.status_code >= 500:
                STATS["throttled"] = STATS.get("throttled", 0) + 1
                retry = resp.headers.get("retry-after", "")
                time.sleep(float(retry) + 1 if retry.isdigit() else 5 + 5 * attempt)
                continue
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"  api error ({exc.__class__.__name__}) attempt {attempt}", flush=True)
            time.sleep(2 + 3 * attempt)
            continue
        if "error" in data and data["error"].get("code") == "maxlag":
            time.sleep(5)
            continue
        STATS["fetched"] += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data
    return {}


def search(query: str, ns: int = 0, limit: int = 10) -> list[dict]:
    data = get({"list": "search", "srsearch": query, "srnamespace": str(ns), "srlimit": str(limit),
                "srprop": "size|wordcount"})
    return data.get("query", {}).get("search", [])


def category_members(cat: str, limit: int = 500, ns: str = "0|14") -> list[dict]:
    """Members of a category (one page of up to 500), with namespace numbers."""
    data = get({"list": "categorymembers", "cmtitle": cat, "cmlimit": str(limit), "cmnamespace": ns,
                "cmtype": "page|subcat"})
    return data.get("query", {}).get("categorymembers", [])


def wikitext(title: str) -> str:
    data = get({"action": "parse", "page": title, "prop": "wikitext", "redirects": "1"})
    return data.get("parse", {}).get("wikitext", "") if isinstance(data.get("parse"), dict) else ""


def wikitexts(titles: list[str]) -> dict[str, str]:
    """Current wikitext of up to 50 pages in one call (redirects followed), keyed by the requested title."""
    out: dict[str, str] = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        data = get({"prop": "revisions", "rvprop": "content", "rvslots": "main", "titles": "|".join(chunk),
                    "redirects": "1"})
        q = data.get("query", {})
        fwd = {m["from"]: m["to"] for m in q.get("normalized", []) + q.get("redirects", [])}
        text = {}
        for page in q.get("pages", []):
            revs = page.get("revisions") or []
            if revs:
                text[page["title"]] = revs[0].get("slots", {}).get("main", {}).get("content", "")
        for t in chunk:
            name = t
            for _ in range(3):
                name = fwd.get(name, name)
            out[t] = text.get(name, "")
    return out


def pageviews(titles: list[str]) -> dict[str, int]:
    """Sum of the last ~60 days of views for up to 50 titles per call (PageViewInfo); follows redirects."""
    out: dict[str, int] = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        data = get({"prop": "pageviews", "titles": "|".join(chunk), "redirects": "1"})
        q = data.get("query", {})
        back = {}
        for m in q.get("normalized", []) + q.get("redirects", []):
            back.setdefault(m["to"], []).append(m["from"])
        for page in q.get("pages", []):
            views = page.get("pageviews") or {}
            total = sum(v for v in views.values() if v)
            names = [page.get("title", "")]
            while True:
                more = [f for n in names for f in back.get(n, []) if f not in names]
                if not more:
                    break
                names += more
            for n in names:
                out[n] = total
    return out
