"""Score chat-model ratings against the trained ranker on the labelled prompts.

Reads data/experiments/distill/labels/shard_*.json ({prompt_id: [0-10 rating
per shortlist answer]}) with the matching shards, and reports, on the labelled
development prompts only:

  ranker       the trained ranker's out-of-fold order
  chat         chat ratings (ties broken by the ranker); answers outside the
               shortlist keep the ranker's order below the shortlist
  blend        ranker percentile + w * rating/10, with w picked on the other
               folds of a 5-way split of the labelled prompts (honest), and
               with w picked on all of them (optimistic)

Also writes ratings.npy: one rating per dataset row (NaN where unlabelled).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from harness import HIT_KS, load_labels, prompt_metrics  # noqa: E402

DATASET = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "distill"
RANKER_SCORES = ROOT / "data" / "experiments" / "combine" / "scores_lm4.npy"
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
BUCKETS = ((0, 100, "under 100"), (100, 1000, "100-999"), (1000, 10**9, "1,000+"))


def load_ratings(tag: str = "") -> dict[str, dict[str, float]]:
    ratings: dict[str, dict[str, float]] = {}
    for shard_path in sorted((OUT / f"shards{tag}").glob("shard_*.json")):
        label_path = OUT / f"labels{tag}" / shard_path.name
        if not label_path.exists():
            print(f"missing labels for {shard_path.name}")
            continue
        labels = json.loads(label_path.read_text(encoding="utf-8"))
        for prompt in json.loads(shard_path.read_text(encoding="utf-8")):
            row = labels.get(prompt["id"])
            if row is None or len(row) != len(prompt["answers"]):
                print(f"bad labels for {prompt['id']}")
                continue
            ratings[prompt["id"]] = dict(zip(prompt["answers"], map(float, row)))
    return ratings


def pct(values: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return (order + 1) / len(values)


def main() -> int:
    tags = sys.argv[1:] or [""]
    ratings: dict[str, dict[str, float]] = {}
    for tag in tags:
        ratings.update(load_ratings(tag))
    ranges = json.loads((DATASET / "features.json").read_text(encoding="utf-8"))["ranges"]
    gems = load_labels()
    scores = np.load(RANKER_SCORES, mmap_mode="r")
    full = np.full(len(scores), np.nan, dtype=np.float32)

    ids, base, chat = [], [], []
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] not in ratings:
                continue
            start, end = ranges[row["id"]]
            rated = ratings[row["id"]]
            vector = np.array([rated.get(a, np.nan) for a in row["answers"]], dtype=np.float32)
            full[start:end] = vector
            ids.append(row["id"])
            base.append(pct(np.asarray(scores[start:end])))
            chat.append(vector)
    np.save(OUT / "ratings.npy", full)

    sizes = np.array([ranges[i][1] - ranges[i][0] for i in ids])
    in_shortlist = np.mean([bool((~np.isnan(c))[gems[i]].any()) for i, c in zip(ids, chat)])

    def table(weight: float | None) -> np.ndarray:
        rows = []
        for i, b, c in zip(ids, base, chat):
            rated = np.nan_to_num(c, nan=-1.0)
            if weight is None:  # chat order first, ranker breaks ties and orders the rest
                combined = rated * 10 + b
            else:
                combined = b + weight * np.maximum(rated, 0) / 10
            rows.append(prompt_metrics(combined, gems[i]))
        return np.array(rows)

    def show(name: str, metrics: np.ndarray) -> None:
        cells = " ".join(f"{100 * v:6.1f}" for v in metrics[:, : len(HIT_KS)].mean(axis=0)[:3])
        by_size = " / ".join(
            f"{100 * metrics[(sizes >= lo) & (sizes < hi), 0].mean():.1f}" for lo, hi, _ in BUCKETS
        )
        print(f"  {name:28s} {cells} {metrics[:, -1].mean():6.3f}   top-1 by size: {by_size}")

    tables = {w: table(w) for w in WEIGHTS}
    best_all = max(WEIGHTS, key=lambda w: tables[w][:, -1].mean())
    folds = np.arange(len(ids)) % 5
    nested = np.zeros_like(tables[0.0])
    picks = []
    for fold in range(5):
        train = folds != fold
        w = max(WEIGHTS, key=lambda x: tables[x][train, -1].mean())
        picks.append(w)
        nested[~train] = tables[w][~train]

    print(f"{len(ids)} labelled prompts; sizes " + ", ".join(
        f"{label}: {int(((sizes >= lo) & (sizes < hi)).sum())}" for lo, hi, label in BUCKETS))
    print(f"a Krillion is inside the rated shortlist for {100 * in_shortlist:.1f}% of prompts")
    print(f"  {'':28s}  top-1  top-5 top-10    MRR")
    show("ranker", tables[0.0])
    show("chat ratings first", table(None))
    show(f"blend, w on all ({best_all})", tables[best_all])
    show(f"blend, nested w {picks}", nested)
    delta = nested[:, -1] - tables[0.0][:, -1]
    rng = np.random.default_rng(0)
    boots = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(4000)]
    low, high = np.percentile(boots, [2.5, 97.5])
    print(f"nested blend vs ranker, MRR difference: {delta.mean():+.4f} [{low:+.4f}, {high:+.4f}]")
    d1 = nested[:, 0] - tables[0.0][:, 0]
    boots = [d1[rng.integers(0, len(d1), len(d1))].mean() for _ in range(4000)]
    low, high = np.percentile(boots, [2.5, 97.5])
    print(f"nested blend vs ranker, top-1 difference: {100 * d1.mean():+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
