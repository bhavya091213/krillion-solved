"""Kind-index providers for points6 (docs/wiki/experiments/points6-facts.md, "Kind index providers").

Bare-class prompts ("name a korean soup") are resolved against the standalone kind index (Wikipedia categories
`wpcat`; medical / anatomy vocabularies mesh, uberon, doid, hpo) through its compact keyed lookup
(scripts/kinds/kind_compact.py; loaded lazily, once). No language model of any kind.

  index_terms(text)     raw provider output for one prompt: tagged terms + guard flags (stored by the data build)
  compose(fx, kx, cfg)  the round's engine terms under a configuration (depth, size cap, clause guard, precedence,
                        medical on/off); used both by the evaluation (on stored rows) and by serving

Terms are 5-tuples (display, loose key, popularity on the sitelinks scale, rank None, tag); tag is "wpcat1"
(category article), "wpcat2" (article of a same-head subcategory), "med" (any medical source) or "fx_kinds"
(the Wikidata class lookup). Popularity: the Wikidata item with the member's loose key and the most sitelinks
(the fact engine's own label / alias / enwiki key table, as the Wikidata provider's sitelinks); a member with no
Wikidata match gets 1 (every wpcat member is an English Wikipedia article, i.e. at least one sitelink).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import config as K

ROOT = K.ROOT
for p in (ROOT / "scripts" / "kinds", ROOT / "scripts" / "facts", ROOT / "scripts" / "experiments" / "prompt_types"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

MED = ("mesh", "uberon", "doid", "hpo")
TAGS = ("fx_kinds", "wpcat1", "wpcat2", "med")
STORE_MAX_KIND = 5000  # kinds above this many members are never stored (wpcat stops at 3,000)
JUNK = re.compile(r"(?i)^(?:list|lists|outline|history|index|glossary|comparison|timeline|types|common|overview)"
                  r" of\b|\bin (?:the )?[A-Z]|[:/]")  # overview pages ("Common injuries in cricket")
PAREN = re.compile(r"\s*\([^()]*\)")
RULE_CATS = {"spelling", "sound", "lexical"}
SOFT_TYPES = {"include", "example", "source", "exclude"}  # parenthetical notes: not a selecting clause
DEFAULT_CFG = dict(depth=2, cap=3000, clause=True, prec="union", med=True)

_CI = {"ci": None}


def index():
    if _CI["ci"] is None:
        import kind_compact
        _CI["ci"] = kind_compact.CompactIndex()
    return _CI["ci"]


def heads(text: str) -> list[str]:
    """Head-phrase variants, most literal first: as parsed; without 'type of' / filler adjectives (fx_parse);
    without a leading demonym / origin word; each also split on 'or' ("nut or seed butter")."""
    import fx_parse
    import prompt_parser
    t = re.sub(r"\([^()]*\)", " ", text)
    ph = prompt_parser.head_phrase(re.sub(r"^(?i:name)\s+", "", re.sub(r"\s+", " ", t).strip().rstrip("?.!")))
    ph = re.sub(r"[^A-Za-z0-9' -]+", " ", ph).strip()
    low = re.sub(r"\s+", " ", ph.lower()).strip()
    out = [low]
    s = fx_parse.TYPE_OF.sub("", fx_parse.FILLER.sub("", fx_parse.TYPE_OF.sub("", low)))
    out.append(s)
    k, rest = fx_parse._strip_prefix(s, fx_parse.DATA["demonyms"])
    if k:
        out.append(rest)
    elif len(ph.split()) > 1 and ph.split()[0][:1].isupper():
        out.append(" ".join(s.split()[1:]))
    full = []
    for h in dict.fromkeys(x for x in out if x):
        full.append(h)
        for parts in fx_parse._or_parts(h)[:1]:
            if len(parts) > 1:
                full += parts
    return [h for h in dict.fromkeys(full) if h and h not in fx_parse.KIND_STOP]


def flags(text: str) -> dict:
    """rule: a spelling / sound / lexical rule (the letters select, not the kind); clause: any other main-clause
    rule of the project's prompt parser (e.g. "in France", "that is red": the clause does the selecting)."""
    import points3_rules as PR
    import prompt_parser
    rs = PR.RuleSet.parse(text)
    p = prompt_parser.parse(text)
    rule = bool(rs.hard or rs.soft) or p["category"] in RULE_CATS
    # clause = words after the head phrase in the main clause ("bone | in the hand"); a modifier inside the head
    # ("Korean soup") is not a clause
    t = re.sub(r"\([^()]*\)", " ", text)
    t = re.sub(r"\s+", " ", re.sub(r"^(?i:name)\s+", "", t.strip().rstrip("?.!"))).strip()
    t = prompt_parser.LEAD.sub("", t, count=1).strip()
    head = prompt_parser.head_phrase(t)
    i = t.lower().find(head.lower())
    rest = re.sub(r"[^A-Za-z0-9]+", " ", t[i + len(head):] if i >= 0 else "").strip()
    return dict(rule=rule, clause=bool(rest), category=p["category"])


def _popularity(keys: list[str]) -> dict[str, float]:
    import points6_core as C6
    api = C6.facts()
    if api is None or not keys:
        return {}
    fx = api.engine().fx
    hits = fx.lookup(keys)
    out = {}
    for k, qs in hits.items():
        rows = fx.rows_of(qs)
        if len(rows):
            out[k] = float(fx.sitelinks[rows].max())
    return out


def index_terms(text: str) -> dict:
    """Raw kind-index terms of a prompt (no guards applied): terms, n_kind (members of the term's kind), the
    matched keys and the guard flags."""
    import points6_core as C6
    norm_key, _ = C6._loose()
    ci = index()
    keys = []
    for h in heads(text):
        keys = ci.resolve(h)
        if keys:
            break
    res = dict(keys=keys, terms=[], n_kind=[], **flags(text))
    if not keys:
        return res
    rows = ci.members(keys, max_kind=STORE_MAX_KIND)
    order = {"wpcat": 0}
    rows.sort(key=lambda r: (order.get(r[0], 1), r[4]))
    seen, terms, nk = set(), [], []
    for s, _, label, _, d, n in rows:
        disp = PAREN.sub("", label).strip()
        if not disp or JUNK.search(label) or len(disp.split()) > 6:
            continue
        k = norm_key(disp)
        if k in seen:
            continue
        seen.add(k)
        tag = ("wpcat1" if d <= 1 else "wpcat2") if s == "wpcat" else "med"
        terms.append([disp, k, 1.0, None, tag])
        nk.append(int(n))
    pop = _popularity([t[1] for t in terms])
    res["terms"] = [(d, k, pop.get(k, 1.0), r, tag) for d, k, _, r, tag in terms]
    res["n_kind"] = nk
    return res


def compose(fx_terms: list[tuple], kx: dict | None, cfg: dict) -> tuple[list[tuple], list[tuple[str, int]]]:
    """Engine terms of the round and, per term, where it came from ("fx", i) or ("kx", i)."""
    fx = [(*t[:4], "fx_kinds") for t in fx_terms]
    src = [("fx", i) for i in range(len(fx))]
    ix, isrc = [], []
    if kx and kx["terms"] and not kx["rule"] and not (cfg["clause"] and kx["clause"]):
        have = {t[1] for t in fx}
        for i, (t, n) in enumerate(zip(kx["terms"], kx["n_kind"])):
            if n > cfg["cap"] or (t[4] == "wpcat2" and cfg["depth"] < 2) or (t[4] == "med" and not cfg["med"]) \
                    or t[1] in have:
                continue
            ix.append(tuple(t))
            isrc.append(("kx", i))
    if fx and (cfg["prec"] == "fx" or not ix):
        return fx, src
    if not fx or cfg["prec"] == "index":
        return ix, isrc
    return fx + ix, src + isrc


def group(terms: list[tuple]) -> str | None:
    """Round source tag: wpcat when any Wikipedia-category term, else med, else fx_kinds."""
    tags = {t[4] for t in terms if len(t) > 4}
    if not terms:
        return None
    if tags & {"wpcat1", "wpcat2"}:
        return "wpcat"
    return "med" if "med" in tags else "fx_kinds"
