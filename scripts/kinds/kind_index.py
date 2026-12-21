"""Lookup API over the kind index part files (index/<source>.parquet).

    lookup("sports injuries")        -> [(source, kind_label, n_members), ...]
    members("part of the head", 2)   -> [{source, kind_label, member_label, member_key, depth}, ...]

Matching: the phrase is normalised with the project's norm_key, then tried as is, with singular/plural
variants (on the head noun, also before "of"), without inner articles ("part of the head" -> "part of head"),
without a leading "type of" / "kind of", and without leading filler adjectives ("common sports injury").
The first variant stage that hits wins; within it all sources are returned, label matches before synonyms.
Part files are loaded lazily, once per process; members() reads only the row groups of the matched keys.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinds_common import INDEX, norm_key, plural_variants  # noqa: E402

FILLER = {"common", "popular", "famous", "well", "known", "typical", "major", "notable", "different", "specific",
          "particular", "certain", "real", "actual", "usual", "frequent", "main", "basic", "standard"}
ILLNESS = {"condition", "disorder", "disease", "illness", "ailment"}  # interchangeable head nouns (last resort)
ALIASES = {"symptom": ["signs and symptoms", "symptoms and signs"], "drug": ["pharmaceutical preparations"],
           "medication": ["pharmaceutical preparations"], "medicine": ["pharmaceutical preparations"]}
_TYPE_OF =re.compile(r"^(?:(?:type|kind|sort|form|variety|example)s? of )+")
_ARTS = re.compile(r"\b(?:the|a|an)\b ")

_KINDS: dict[str, list[tuple[str, str, int, bool]]] | None = None
_PATHS: dict[str, Path] = {}


def _load(index_dir: Path | None = None) -> dict[str, list[tuple[str, str, int, bool]]]:
    global _KINDS
    if _KINDS is not None and index_dir is None:
        return _KINDS
    kinds: dict[str, list[tuple[str, str, int, bool]]] = {}
    paths = {}
    for p in sorted((index_dir or INDEX).glob("*.parquet")):
        t = pq.read_table(p, columns=["source", "kind_key", "kind_label", "kind_is_synonym", "n_members"])
        g = t.group_by(["source", "kind_key", "kind_label", "kind_is_synonym"]).aggregate([("n_members", "max")])
        for s, k, lab, syn, n in zip(*(g[c].to_pylist() for c in
                                       ["source", "kind_key", "kind_label", "kind_is_synonym", "n_members_max"])):
            kinds.setdefault(k, []).append((s, lab, int(n), bool(syn)))
            paths[s] = p
    for v in kinds.values():
        v.sort(key=lambda r: (r[3], -r[2]))
    _KINDS = kinds
    _PATHS.clear()
    _PATHS.update(paths)
    return kinds


def _number_variants(k: str) -> list[str]:
    out = [k] + plural_variants(k)
    head, sep, tail = k.partition(" of ")
    if sep:
        out += [f"{h} of {tail}" for h in plural_variants(head)]
    return list(dict.fromkeys(out))


def candidate_keys(phrase: str) -> list[list[str]]:
    """Variant stages, most literal first."""
    k = norm_key(phrase.lower())
    stages = [[k]]
    stages.append(_number_variants(k))
    k2 = _ARTS.sub("", _TYPE_OF.sub("", k)).strip()
    stages.append(_number_variants(k2))
    words = k2.split()
    while len(words) > 1 and words[0] in FILLER:
        words = words[1:]
    k3 = " ".join(words)
    stages.append(_number_variants(k3))
    alt = []
    for v in _number_variants(k3):
        for a in ALIASES.get(v, []):
            alt += _number_variants(a)
    last = words[-1].rstrip("s") if words else ""
    if last in ILLNESS:
        for w in ILLNESS - {last}:
            alt += _number_variants(" ".join(words[:-1] + [w]))
    stages.append(alt)
    return stages


def match_keys(phrase: str) -> list[str]:
    kinds = _load()
    for stage in candidate_keys(phrase):
        hit = [k for k in stage if k in kinds]
        if hit:
            return hit
    return []


def lookup(phrase: str) -> list[tuple[str, str, int]]:
    """(source, kind_label, n_members) for every kind the phrase resolves to, best first."""
    kinds = _load()
    rows = [r for k in match_keys(phrase) for r in kinds[k]]
    rows.sort(key=lambda r: (r[3], -r[2]))
    seen, out = set(), []
    for s, lab, n, _ in rows:
        if (s, lab) not in seen:
            seen.add((s, lab))
            out.append((s, lab, n))
    return out


def members(phrase: str, max_depth: int | None = None, source: str | None = None) -> list[dict]:
    """Member rows of the kinds the phrase resolves to; one row per (source, kind_label, member_key)."""
    keys = match_keys(phrase)
    if not keys:
        return []
    out, seen = [], set()
    for s, path in sorted(_PATHS.items()):
        if source and s != source:
            continue
        flt = pc.field("kind_key").isin(keys)
        if max_depth is not None:
            flt = flt & (pc.field("depth") <= max_depth)
        t = pq.read_table(path, columns=["source", "kind_label", "member_label", "member_key", "depth"],
                          filters=flt)
        for r in t.sort_by([("depth", "ascending")]).to_pylist():
            key = (r["source"], r["kind_label"], r["member_key"])
            if key not in seen:
                seen.add(key)
                out.append(r)
    return out


def reset(index_dir: Path | None = None) -> None:
    """Reload (tests point this at a fixture folder)."""
    global _KINDS
    _KINDS = None
    if index_dir is not None:
        _load(index_dir)
