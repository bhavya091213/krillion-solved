"""Collect Wikipedia list/category items for the 100 benchmark prompts (step 1 of the `wikilists` arm).

    python scripts/experiments/wikilists/build.py

Reads only prompt texts (data/experiments/generate/shards_plain). For each prompt: 2-3 search calls,
category members of the best categories (and of their best subcategories), and one batched wikitext call
for the chosen list articles. Writes D:/Data/krillion-solved/wikilists/collected.json incrementally
({prompt_id: {text, variants, sources, triples, secs, fetched}}), outside the public repo; reruns skip
prompts already collected. No answers or tiers are read here. Ranking is rank.py.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import sources as S
import wikiapi as W

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "data" / "experiments" / "generate"
COLLECTED = Path(r"D:\Data\krillion-solved\wikilists\collected.json")


def main() -> int:
    done = json.loads(COLLECTED.read_text(encoding="utf-8")) if COLLECTED.exists() else {}
    COLLECTED.parent.mkdir(parents=True, exist_ok=True)
    for shard in sorted((GEN / "shards_plain").glob("shard_*.json")):
        for row in json.loads(shard.read_text(encoding="utf-8")):
            if row["id"] in done:
                continue
            t0, f0, th0, c0 = time.time(), W.STATS["fetched"], W.STATS.get("throttled", 0), W.STATS["cached"]
            got = S.collect(row["text"])
            secs = time.time() - t0
            done[row["id"]] = {"text": row["text"], "shard": shard.name, **got, "secs": round(secs, 1),
                               "fetched": W.STATS["fetched"] - f0,
                               "calls": W.STATS["fetched"] - f0 + W.STATS["cached"] - c0,
                               "throttled": W.STATS.get("throttled", 0) - th0}
            COLLECTED.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            src = got["sources"]
            print(f"{row['id']:18s} {len(got['triples']):5d} items {len(src['lists'])}L "
                  f"{len(src['cats'])}C {len(src['cat_lists'])}CL {secs:5.1f}s "
                  f"{done[row['id']]['fetched']:3d} req", flush=True)
    print("api", W.STATS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
