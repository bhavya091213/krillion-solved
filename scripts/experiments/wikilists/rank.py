"""Rank collected Wikipedia items into the `wikilists` arm (step 2).

    python scripts/experiments/wikilists/rank.py [--no-views]

Input: D:/Data/krillion-solved/wikilists/collected.json (build.py). Page views come from the local
November-2026 English Wikipedia page-view table already on disk (D:/Data/krillion-solved/pool/wiki/
en_titles.tsv, built by scripts/pool/scan_wiki.py); no network. A name's views are the maximum over
titles that give the same name once a trailing "(qualifier)" is removed.

score = sum over distinct sources of the source weight (title relevance x list-position decay, x0.8 for a
list reached through a category, x0.6 for a subcategory) + VIEW_W * log10(1 + views).
Writes data/experiments/generate/out_wikilists[_noviews]/shard_XX.json ({prompt_id: [best first]}, cap CAP)
and D:/Data/krillion-solved/wikilists/ranked_meta.json. No answers or tiers are read here.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "data" / "experiments" / "generate"
DATA = Path(r"D:\Data\krillion-solved\wikilists")
TITLES = Path(r"D:\Data\krillion-solved\pool\wiki\en_titles.tsv")
CAP = 300
VIEW_W = 0.15


def key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def title_key(title: str) -> str:
    return key(re.sub(r"_\([^)]*\)$", "", title))


def load_views(wanted: set[str]) -> dict[str, int]:
    """One streaming pass over the local title table; max monthly views per wanted name key."""
    out: dict[str, int] = {}
    with TITLES.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            k = title_key(parts[0])
            if k in wanted:
                v = int(parts[2]) + int(parts[3]) + int(parts[4])
                if v > out.get(k, -1):
                    out[k] = v
    return out


def rank_one(triples: list, views: dict[str, int]) -> tuple[list[str], dict]:
    best: dict[str, dict[str, float]] = defaultdict(dict)
    shown: dict[str, str] = {}
    for item, src, w in triples:
        k = key(item)
        if not k:
            continue
        shown.setdefault(k, item)
        best[k][src] = max(best[k].get(src, 0.0), w)
    final = {k: sum(per.values()) + VIEW_W * math.log10(1 + views.get(k, 0)) for k, per in best.items()}
    ranked = sorted(final, key=lambda k: -final[k])[:CAP]
    meta = {shown[k]: {"n_src": len(best[k]), "score": round(final[k], 3), "views": views.get(k, 0)}
            for k in ranked}
    return [shown[k] for k in ranked], meta


def main() -> int:
    use_views = "--no-views" not in sys.argv
    collected = json.loads((DATA / "collected.json").read_text(encoding="utf-8"))
    wanted = {key(t[0]) for row in collected.values() for t in row["triples"]}
    views = load_views(wanted) if use_views else {}
    print(f"{len(collected)} prompts, {len(wanted)} distinct names, {len(views)} with views")
    out_dir = GEN / ("out_wikilists" if use_views else "out_wikilists_noviews")
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: dict[str, dict] = defaultdict(dict)
    meta = {}
    for pid, row in collected.items():
        cands, m = rank_one(row["triples"], views)
        shards[row["shard"]][pid] = cands
        meta[pid] = m
    for name, arm in sorted(shards.items()):
        (out_dir / name).write_text(json.dumps(arm, ensure_ascii=False, indent=0), encoding="utf-8")
    (DATA / ("ranked_meta.json" if use_views else "ranked_meta_noviews.json")).write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
