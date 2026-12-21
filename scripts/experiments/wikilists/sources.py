"""Find list articles and categories for a prompt and pull their items (wikitext list items, category members)."""

from __future__ import annotations

import re

import queries as Q
import wikiapi as W

MAX_LISTS = 4
MAX_CATS = 2
MAX_SUBCATS = 2
MAX_CAT_LISTS = 3  # list articles followed from inside a category
MIN_REL = 0.3
LINK = re.compile(r"\[\[([^\[\]|#]+)(?:#[^\[\]|]*)?(?:\|([^\[\]]*))?\]\]")
BOLD = re.compile(r"'''([^'\n]{2,80})'''")
SKIP_NS = re.compile(r"^(file|image|category|template|wikipedia|help|portal|wp|wikt|wiktionary|s|commons|"
                     r"special|user|talk|module|draft|:)\s*:", re.I)
JUNK = re.compile(r"^(lists? of|index of|outline of|glossary of|timeline of|bibliography of|"
                  r"\d{3,4}\b|deaths in)", re.I)
LISTISH = re.compile(r"^(lists? of )|( filmography| discography| bibliography| videography)$", re.I)


def clean_title(title: str) -> str:
    t = Q.fold(title).replace("_", " ")
    t = re.sub(r"\s*\([^)]*\)\s*$", "", t)
    t = re.sub(r"<[^>]+>|\{\{[^}]*\}\}|''+", "", t)
    return re.sub(r"\s+", " ", t).strip(" ,;:-\"'")


def ok_item(name: str) -> bool:
    return (bool(name) and 1 < len(name) <= 60 and not JUNK.match(name) and not SKIP_NS.match(name.lstrip(":"))
            and bool(re.search(r"[A-Za-z]", name)))


def _first_item(line: str) -> str | None:
    """The entry a list line or table row is about: its first link, or its first bold text before any link."""
    m = LINK.search(line)
    b = BOLD.search(line)
    if b and (not m or b.start() < m.start()) and "[[" not in b.group(1):
        return b.group(1)
    while m and SKIP_NS.match(m.group(1).strip().lstrip(":")):
        m = LINK.search(line, m.end())
    return m.group(1) if m else None


def _cells(row_lines: list[str]) -> list[str]:
    """Split a table row's lines into cells ("|" / "!" lines, "||" / "!!" separators, attributes dropped)."""
    cells = []
    for s in row_lines:
        for c in re.split(r"\|\||!!", s[1:]):
            if "|" in c and "[[" not in c.split("|")[0] and "=" in c.split("|")[0]:
                c = c.split("|", 1)[1]  # style="..." | content
            cells.append(c.strip())
    return cells


def _table_items(table: str, noun: set[str]) -> list[str]:
    """One item per row: the column whose header matches the prompt's head noun, else the first linked cell."""
    rows = [r for r in re.split(r"\n\s*\|-[^\n]*", table)]
    col = None
    for r in rows[:3]:
        hdr = [l.strip() for l in r.split("\n") if l.strip().startswith("!")]
        cells = _cells(hdr)
        for i, c in enumerate(cells):
            if noun and Q.content_tokens(re.sub(r"\[\[|\]\]|'''?", "", c)) & noun:
                col = i
                break
        if col is not None:
            break
    out = []
    for r in rows:
        lines = [l.strip() for l in r.split("\n") if l.strip()[:1] in ("|", "!") and not l.strip().startswith("{|")]
        cells = _cells(lines)
        if not cells or (lines and all(l.startswith("!") for l in lines) and not any("[[" in c for c in cells)):
            continue
        got = _first_item(cells[col]) if col is not None and col < len(cells) else None
        if got is None:
            got = next((g for g in (_first_item(c) for c in cells) if g), None)
        if got:
            out.append(got)
    return out


def list_items(text: str, noun: set[str] | None = None) -> list[str]:
    """Items from bullet lines (*, #) and wikitables (one per row) of a list article's wikitext."""
    text = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>|<!--.*?-->", "", text, flags=re.S)
    text = re.split(r"\n==\s*(See also|References|Notes|External links|Further reading|Sources)\s*==",
                    text, flags=re.I)[0]
    items: list[str] = []
    for table in re.findall(r"\{\|.*?\n\|\}", text, flags=re.S):
        items += _table_items(table, noun or set())
    text = re.sub(r"\{\|.*?\n\|\}", "", text, flags=re.S)
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("*") or s.startswith("#"):
            got = _first_item(s)
            if got:
                items.append(got)
    out, seen = [], set()
    for it in items:
        name = clean_title(it)
        if ok_item(name) and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out



def head_noun(v: dict) -> set[str]:
    return Q.content_tokens(v["head"].split(" ")[-1]) or v["head_tokens"]


def _rank_hits(hits, v, lists, cats):
    for rank, hit in enumerate(hits):
        title = hit["title"]
        rel = Q.relevance(title, v) - 0.02 * rank
        if hit.get("ns") == 14:
            cats[title] = max(cats.get(title, -1), rel)
        elif LISTISH.search(title):
            lists[title] = max(lists.get(title, -1), rel)


def find_sources(v: dict) -> dict:
    """Ranked list articles and categories (relevance >= MIN_REL), from 2-3 search calls."""
    lists: dict[str, float] = {}
    cats: dict[str, float] = {}
    _rank_hits(W.search(f"list of {v['plural_phrase']}", 0, 15), v, lists, cats)
    _rank_hits(W.search(v["plural_phrase"], "0|14", 30), v, lists, cats)
    third = v["swap"] or (v["plural_head"] if v["plural_head"] != v["plural_phrase"] else "")
    if third:
        _rank_hits(W.search(third, "0|14", 30), v, lists, cats)
    top_l = sorted(((r, t) for t, r in lists.items() if r >= MIN_REL), reverse=True)[:MAX_LISTS]
    top_c = sorted(((r, t) for t, r in cats.items() if r >= MIN_REL), reverse=True)[:MAX_CATS]
    return {"lists": [(t, r) for r, t in top_l], "cats": [(t, r) for r, t in top_c]}


def _list_triples(titles_rel: list[tuple[str, float]], v: dict, cap: int = 1500) -> list[tuple[str, str, float]]:
    if not titles_rel:
        return []
    texts = W.wikitexts([t for t, _ in titles_rel])
    # a "Lists of ..." page is a list of lists: follow its best "List of ..." links in one more batch
    sub = []
    for title, rel in titles_rel:
        if title.lower().startswith("lists of"):
            links = {m.group(1).strip() for m in LINK.finditer(texts.get(title, ""))
                     if m.group(1).strip().lower().startswith("list of")}
            sub += sorted(((rel * 0.9 * max(Q.relevance(l, v), 0.3), l) for l in links),
                          reverse=True)[:MAX_CAT_LISTS]
    if sub:
        sub = [(l, r) for r, l in sorted(sub, reverse=True)[:MAX_CAT_LISTS] if l not in texts]
        texts.update(W.wikitexts([l for l, _ in sub]))
        titles_rel = [tr for tr in titles_rel if not tr[0].lower().startswith("lists of")] + sub
    out = []
    for title, rel in titles_rel:
        items = list_items(texts.get(title, ""), head_noun(v))
        n = max(len(items), 1)
        out += [(it, title, rel * (1.0 - 0.2 * i / n)) for i, it in enumerate(items[:cap])]
    return out


def expand_category(cat: str, rel: float, v: dict) -> tuple[list, list]:
    """(item, source, weight) from a category's pages and its best subcategories; plus list articles found."""
    out = []
    members = W.category_members(cat)
    subcats = [m["title"] for m in members if m["ns"] == 14]
    cat_lists = sorted(((Q.relevance(m["title"], v), m["title"]) for m in members
                        if m["ns"] == 0 and LISTISH.search(m["title"])), reverse=True)[:MAX_CAT_LISTS]
    out += [(clean_title(m["title"]), cat, rel) for m in members
            if m["ns"] == 0 and not LISTISH.search(m["title"])]
    for sub in sorted(subcats, key=lambda s: -Q.relevance(s, v))[:MAX_SUBCATS]:
        sub_members = W.category_members(sub, ns="0")
        out += [(clean_title(m["title"]), sub, 0.6 * rel) for m in sub_members
                if not LISTISH.search(m["title"])]
        cat_lists += [(Q.relevance(m["title"], v) - 0.1, m["title"]) for m in sub_members
                      if LISTISH.search(m["title"])]
    cat_lists = sorted(cat_lists, reverse=True)[:MAX_CAT_LISTS]
    return out, [(t, 0.8 * rel) for _, t in cat_lists]


def collect(text: str) -> dict:
    """All (item, source, weight) triples for a prompt, plus the sources chosen."""
    v = Q.variants(text)
    src = find_sources(v)
    triples: list[tuple[str, str, float]] = []
    more_lists: list[tuple[str, float]] = []
    for cat, rel in src["cats"]:
        got, found = expand_category(cat, rel, v)
        triples += got
        more_lists += found
    seen = {t for t, _ in src["lists"]}
    extra = [(t, r) for t, r in dict(more_lists).items() if t not in seen][:MAX_CAT_LISTS]
    src["cat_lists"] = extra
    triples += _list_triples(src["lists"] + extra, v)
    triples = [(t, s, w) for t, s, w in triples if ok_item(t)]
    return {"variants": {k: v[k] for k in ("phrase", "head", "plural_phrase", "swap")}, "sources": src,
            "triples": triples}
