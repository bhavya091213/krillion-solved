"""Blind shards for the candidate-generation benchmark.

Each shard holds development prompts as text only. With --examples, every
prompt also carries the most similar OTHER development prompts with a few of
their top-tier answers (as a live solver could look up from history). The
prompt's own answers are never written.

    data/experiments/generate/shards_ex/shard_XX.json     (with examples)
    data/experiments/generate/shards_plain/shard_XX.json  (text only)

    python scripts/experiments/generate/make_shards.py --prompts 100 --per-shard 20
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "generate"
SEED = 20261221
STRATA = ((0, 100), (100, 1000), (1000, 10**9))
NEIGHBOURS = 4
KRILLION, DEEPCUT, RARE = 5, 4, 3


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=int, default=100)
    parser.add_argument("--per-shard", type=int, default=20)
    args = parser.parse_args()

    split = json.loads((DATASET / "split.json").read_text(encoding="utf-8"))
    dev = {i for fold in split["dev_folds"] for i in fold}
    rows, order = {}, []
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            order.append(row["id"])
            if row["id"] in dev:
                rows[row["id"]] = row
    embeddings = np.load(DATASET / "emb_prompts.npy").astype(np.float32)
    position = {prompt_id: index for index, prompt_id in enumerate(order)}
    dev_ids = sorted(dev)
    dev_matrix = embeddings[[position[i] for i in dev_ids]]

    rng = random.Random(SEED)
    chosen: list[str] = []
    for low, high in STRATA:
        pool = [i for i in dev_ids if low <= len(rows[i]["answers"]) < high]
        rng.shuffle(pool)
        chosen += pool[: args.prompts // len(STRATA) + (1 if low == 100 else 0)]
    chosen = chosen[: args.prompts]
    rng.shuffle(chosen)

    def examples(prompt_id: str) -> list[dict]:
        own = norm(rows[prompt_id]["text"])
        sims = dev_matrix @ embeddings[position[prompt_id]]
        picked = []
        for index in np.argsort(-sims):
            other = rows[dev_ids[index]]
            if other["id"] == prompt_id or norm(other["text"]) == own:
                continue
            tiers = np.asarray(other["tiers"])
            answers = other["answers"]
            local = random.Random(f"{SEED}:{other['id']}")

            def sample(tier: int, count: int) -> list[str]:
                found = [answers[j] for j in np.flatnonzero(tiers == tier)]
                local.shuffle(found)
                return found[:count]

            picked.append({
                "prompt": other["text"],
                "krillion": sample(KRILLION, 2),
                "deep_cuts": sample(DEEPCUT, 4),
                "rare": sample(RARE, 2),
            })
            if len(picked) == NEIGHBOURS:
                break
        return picked

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(chosen), encoding="utf-8")
    for kind in ("ex", "plain"):
        folder = OUT / f"shards_{kind}"
        folder.mkdir(exist_ok=True)
        for number, offset in enumerate(range(0, len(chosen), args.per_shard)):
            shard = []
            for prompt_id in chosen[offset : offset + args.per_shard]:
                item = {"id": prompt_id, "text": rows[prompt_id]["text"]}
                if kind == "ex":
                    item["similar_past_prompts"] = examples(prompt_id)
                shard.append(item)
            (folder / f"shard_{number:02d}.json").write_text(
                json.dumps(shard, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(chosen)} prompts in {number + 1} shards per kind under {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
