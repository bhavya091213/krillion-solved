"""Train and score the tree ranker by 5-fold cross-validation.

For each fold a LightGBM ranking model is trained on the other four folds
(all Krillions, a seeded sample of the other answers) and scores every
answer of the held-out prompts. The locked test set is not touched unless
--final is given, which trains on all development prompts and saves a model.

Writes data/dataset/tree_scores.npy: one score per answer (prompts.jsonl
order), NaN where no out-of-fold score exists.

Run: python scripts/train_tree.py [--drop pv_] [--final]
"""

from __future__ import annotations

import argparse
import json
import sys

import lightgbm as lgb
import numpy as np

from baselines import SIZE_BUCKETS, TOP_KS
from build_dataset import DATASET_DIR, GEM, PROMPTS_PATH, SPLIT_PATH
from features import FEATURES_META_PATH, FEATURES_PATH

SCORES_PATH = DATASET_DIR / "tree_scores.npy"
MODEL_PATH = DATASET_DIR / "tree_model.txt"
NEGATIVES_PER_PROMPT = 400
SAMPLE_SEED = 3
PARAMS = {
    "objective": "lambdarank",
    "metric": "None",
    "lambdarank_truncation_level": 20,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "verbose": -1,
    "seed": SAMPLE_SEED,
    "num_threads": 10,
}
ROUNDS = 400


def load_labels() -> dict[str, np.ndarray]:
    labels = {}
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            labels[row["id"]] = np.asarray(row["tiers"]) == GEM
    return labels


def training_set(ids: list[str], features: np.ndarray, ranges: dict, labels: dict, keep: list[int]) -> lgb.Dataset:
    rng = np.random.default_rng(SAMPLE_SEED)
    blocks, targets, groups = [], [], []
    for prompt_id in ids:
        start, _end = ranges[prompt_id]
        gems = labels[prompt_id]
        others = np.flatnonzero(~gems)
        if len(others) > NEGATIVES_PER_PROMPT:
            others = rng.choice(others, NEGATIVES_PER_PROMPT, replace=False)
        chosen = np.sort(np.concatenate([np.flatnonzero(gems), others]))
        blocks.append(np.asarray(features[start + chosen])[:, keep])
        targets.append(gems[chosen].astype(np.int32))
        groups.append(len(chosen))
    return lgb.Dataset(np.vstack(blocks), label=np.concatenate(targets), group=groups)


def hit_table(ids: list[str], scores: np.ndarray, ranges: dict, labels: dict) -> np.ndarray:
    table = np.zeros((len(ids), len(TOP_KS)))
    for i, prompt_id in enumerate(ids):
        start, end = ranges[prompt_id]
        order = np.argsort(-scores[start:end], kind="stable")
        gems = labels[prompt_id]
        table[i] = [gems[order[:k]].any() for k in TOP_KS]
    return table


def report(title: str, ids: list[str], table: np.ndarray, ranges: dict) -> None:
    sizes = np.array([ranges[i][1] - ranges[i][0] for i in ids])
    sources = np.array([i.split("-")[0] for i in ids])
    groups = [("all", np.ones(len(ids), dtype=bool))]
    groups += [(f"source: {s}", sources == s) for s in ("archive", "unlimited")]
    groups += [(f"answer set {label}", (sizes >= low) & (sizes < high)) for low, high, label in SIZE_BUCKETS]
    print(f"\n{title}   hit rate %: " + "  ".join(f"top-{k}" for k in TOP_KS))
    for name, mask in groups:
        if not mask.any():
            continue
        means = table[mask].mean(axis=0)
        error = 1.96 * np.sqrt(means[0] * (1 - means[0]) / mask.sum())
        cells = "  ".join(f"{100 * m:5.1f}" for m in means)
        print(f"  {name:22s} n={int(mask.sum()):4d}  {cells}   (top-1 +/- {100 * error:.1f})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drop", action="append", default=[], help="leave out columns starting with this prefix")
    parser.add_argument("--final", action="store_true", help="also train on all development prompts and save the model")
    args = parser.parse_args()

    for path in (FEATURES_PATH, FEATURES_META_PATH, SPLIT_PATH):
        if not path.exists():
            print(f"Missing {path.name}. Run features.py first.", file=sys.stderr)
            return 1
    meta = json.loads(FEATURES_META_PATH.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    ranges, columns = meta["ranges"], meta["columns"]
    keep = [i for i, name in enumerate(columns) if not any(name.startswith(prefix) for prefix in args.drop)]
    names = [columns[i] for i in keep]
    features = np.load(FEATURES_PATH, mmap_mode="r")
    labels = load_labels()
    folds = split["dev_folds"]
    print(f"{len(names)} features: {', '.join(names)}")

    scores = np.full(len(features), np.nan, dtype=np.float32)
    gain = np.zeros(len(names))
    for index, held_out in enumerate(folds):
        train_ids = [i for j, fold in enumerate(folds) if j != index for i in fold]
        model = lgb.train(PARAMS, training_set(train_ids, features, ranges, labels, keep), num_boost_round=ROUNDS)
        gain += model.feature_importance(importance_type="gain")
        for prompt_id in held_out:
            start, end = ranges[prompt_id]
            scores[start:end] = model.predict(np.asarray(features[start:end])[:, keep])
        print(f"  fold {index + 1}/{len(folds)} done", flush=True)

    dev_ids = [i for fold in folds for i in fold]
    report("tree ranker, cross-validated on development prompts", dev_ids, hit_table(dev_ids, scores, ranges, labels), ranges)
    print("\nfeature importance (share of total gain):")
    for share, name in sorted(zip(gain / gain.sum(), names), reverse=True):
        print(f"  {name:20s} {100 * share:5.1f}%")

    if not args.drop:
        np.save(SCORES_PATH, scores)
    if args.final:
        model = lgb.train(PARAMS, training_set(dev_ids, features, ranges, labels, keep), num_boost_round=ROUNDS)
        model.save_model(str(MODEL_PATH))
        print(f"saved model trained on all development prompts to {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
