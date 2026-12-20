"""Blind shards for chat-model labelling.

Picks development prompts (seeded, stratified by answer-set size), takes each
prompt's top candidates by the trained ranker's out-of-fold score, sorts them
alphabetically and writes them WITHOUT tiers, quips or scores:

    data/experiments/distill/shards/shard_XX.json
        [{"id": ..., "text": ..., "answers": [...]}, ...]

A labeller returns, per prompt, one 0-10 rating per answer in the same order.
The key (which answers are Krillions) is never written here; score.py reads
it from the dataset.

    python scripts/experiments/distill/make_shards.py --prompts 160 --top 60 --per-shard 20
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "distill"
RANKER_SCORES = ROOT / "data" / "experiments" / "combine" / "scores_lm4.npy"
SEED = 20261220
STRATA = ((0, 100, 0.30), (100, 1000, 0.50), (1000, 10**9, 0.20))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=int, default=160)
    parser.add_argument("--top", type=int, default=60)
    parser.add_argument("--per-shard", type=int, default=20)
    parser.add_argument("--skip", type=Path, help="selection.json of an earlier batch to exclude")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    split = json.loads((DATASET / "split.json").read_text(encoding="utf-8"))
    ranges = json.loads((DATASET / "features.json").read_text(encoding="utf-8"))["ranges"]
    dev_ids = [i for fold in split["dev_folds"] for i in fold]
    skip = set(json.loads(args.skip.read_text(encoding="utf-8"))) if args.skip else set()
    scores = np.load(RANKER_SCORES, mmap_mode="r")

    rng = random.Random(f"{SEED}{args.tag}")
    chosen: list[str] = []
    for low, high, share in STRATA:
        pool = sorted(i for i in dev_ids if low <= ranges[i][1] - ranges[i][0] < high and i not in skip)
        rng.shuffle(pool)
        chosen += pool[: round(args.prompts * share)]
    rng.shuffle(chosen)
    wanted = set(chosen)

    rows = {}
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] not in wanted:
                continue
            start, end = ranges[row["id"]]
            order = np.argsort(-np.asarray(scores[start:end]), kind="stable")[: args.top]
            answers = sorted((row["answers"][j] for j in order), key=str.lower)
            rows[row["id"]] = {"id": row["id"], "text": row["text"], "answers": answers}

    shard_dir = OUT / f"shards{args.tag}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    (OUT / f"selection{args.tag}.json").write_text(json.dumps(chosen), encoding="utf-8")
    for number, offset in enumerate(range(0, len(chosen), args.per_shard)):
        shard = [rows[i] for i in chosen[offset : offset + args.per_shard]]
        (shard_dir / f"shard_{number:02d}.json").write_text(json.dumps(shard, ensure_ascii=False, indent=0), encoding="utf-8")
    total = sum(len(r["answers"]) for r in rows.values())
    print(f"{len(chosen)} prompts, {total} answers, {number + 1} shards in {shard_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
