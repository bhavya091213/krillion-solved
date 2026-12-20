"""One shared way to score an idea, so every experiment is comparable.

    from harness import evaluate
    result = evaluate({"my_block": array}, label="charm features")

`array` is float32 [all answers, k] in prompts.jsonl row order (the same
order as data/dataset/features.npy); NaN is allowed. The harness adds the
block(s) to the base features, trains the tree ranker with the standard
5-fold cross-validation on the DEVELOPMENT prompts only, prints a table and
returns the metrics plus one out-of-fold score per answer (NaN outside the
development prompts). It never reads the locked test prompts' labels.

Metrics: top-1/5/10 hit rate, recall@50/100, and MRR (mean of 1/rank of the
best-ranked Krillion; smoother than top-1, so better for small differences).

Run alone for the baseline: python scripts/harness.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

from baselines import SIZE_BUCKETS
from build_dataset import GEM, PROMPTS_PATH, SPLIT_PATH
from features import FEATURES_META_PATH, FEATURES_PATH
from train_tree import NEGATIVES_PER_PROMPT, PARAMS, ROUNDS, SAMPLE_SEED

HIT_KS = (1, 5, 10, 50, 100)
DEFAULT_THREADS = 3


def load_labels() -> dict[str, np.ndarray]:
    labels = {}
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            labels[row["id"]] = np.asarray(row["tiers"]) == GEM
    return labels


def prompt_metrics(scores: np.ndarray, gems: np.ndarray) -> list[float]:
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")
    best_rank = int(np.flatnonzero(gems[order])[0]) + 1
    return [float(best_rank <= k) for k in HIT_KS] + [1.0 / best_rank]


def summarise(ids: list[str], table: np.ndarray, ranges: dict) -> dict[str, dict[str, float]]:
    sizes = np.array([ranges[i][1] - ranges[i][0] for i in ids])
    sources = np.array([i.split("-")[0] for i in ids])
    groups = [("all", np.ones(len(ids), dtype=bool))]
    groups += [(f"source: {s}", sources == s) for s in ("archive", "unlimited")]
    groups += [(f"set {label}", (sizes >= low) & (sizes < high)) for low, high, label in SIZE_BUCKETS]
    names = [f"top{k}" if k <= 10 else f"recall{k}" for k in HIT_KS] + ["mrr"]
    return {
        name: {"n": int(mask.sum()), **{m: float(v) for m, v in zip(names, table[mask].mean(axis=0))}}
        for name, mask in groups
        if mask.any()
    }


def print_summary(label: str, summary: dict[str, dict[str, float]]) -> None:
    print(f"\n{label}")
    print(f"  {'group':20s} {'n':>5s}  top-1  top-5 top-10  rec50 rec100    MRR")
    for name, row in summary.items():
        cells = " ".join(f"{100 * row[m]:6.1f}" for m in ("top1", "top5", "top10", "recall50", "recall100"))
        print(f"  {name:20s} {row['n']:5d} {cells} {row['mrr']:6.3f}")
    all_row = summary["all"]
    error = 1.96 * np.sqrt(all_row["top1"] * (1 - all_row["top1"]) / all_row["n"])
    print(f"  (top-1 95% interval on all: +/- {100 * error:.1f} points)", flush=True)


def score_table(scores: np.ndarray, ids: list[str], ranges: dict, labels: dict) -> np.ndarray:
    return np.array([prompt_metrics(scores[ranges[i][0] : ranges[i][1]], labels[i]) for i in ids])


def evaluate(
    blocks: dict[str, np.ndarray] | None = None,
    *,
    label: str = "experiment",
    drop_prefixes: tuple[str, ...] = (),
    params: dict | None = None,
    rounds: int = ROUNDS,
    threads: int = DEFAULT_THREADS,
    negatives: int = NEGATIVES_PER_PROMPT,
    save_scores: Path | None = None,
    quiet: bool = False,
) -> dict:
    """Cross-validate base features (+ extra blocks) on the development prompts."""
    meta = json.loads(FEATURES_META_PATH.read_text(encoding="utf-8"))
    folds = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["dev_folds"]
    ranges, columns = meta["ranges"], meta["columns"]
    base = np.load(FEATURES_PATH, mmap_mode="r")
    keep = [i for i, name in enumerate(columns) if not any(name.startswith(p) for p in drop_prefixes)]
    extra = dict(blocks or {})
    for name, block in extra.items():
        if block.ndim == 1:
            extra[name] = block = block[:, None]
        if len(block) != len(base):
            raise ValueError(f"block {name!r} has {len(block)} rows, expected {len(base)}")
    names = [columns[i] for i in keep] + [f"{n}[{j}]" for n, b in extra.items() for j in range(b.shape[1])]
    labels = load_labels()

    def rows_matrix(rows: np.ndarray) -> np.ndarray:
        parts = [np.asarray(base[rows])[:, keep]] + [np.asarray(b[rows], dtype=np.float32) for b in extra.values()]
        return np.hstack(parts)

    settings = {**PARAMS, **(params or {}), "num_threads": threads}
    scores = np.full(len(base), np.nan, dtype=np.float32)
    gain = np.zeros(len(names))
    for index, held_out in enumerate(folds):
        rng = np.random.default_rng(SAMPLE_SEED)
        picked, targets, groups = [], [], []
        for prompt_id in (i for j, fold in enumerate(folds) if j != index for i in fold):
            start, _ = ranges[prompt_id]
            gems = labels[prompt_id]
            others = np.flatnonzero(~gems)
            if len(others) > negatives:
                others = rng.choice(others, negatives, replace=False)
            chosen = np.sort(np.concatenate([np.flatnonzero(gems), others]))
            picked.append(start + chosen)
            targets.append(gems[chosen].astype(np.int32))
            groups.append(len(chosen))
        train = lgb.Dataset(rows_matrix(np.concatenate(picked)), label=np.concatenate(targets), group=groups)
        model = lgb.train(settings, train, num_boost_round=rounds)
        gain += model.feature_importance(importance_type="gain")
        for prompt_id in held_out:
            start, end = ranges[prompt_id]
            scores[start:end] = model.predict(rows_matrix(np.arange(start, end)))

    dev_ids = [i for fold in folds for i in fold]
    summary = summarise(dev_ids, score_table(scores, dev_ids, ranges, labels), ranges)
    importance = dict(sorted(zip(names, (gain / gain.sum()).tolist()), key=lambda kv: -kv[1]))
    if not quiet:
        print_summary(label, summary)
    if save_scores is not None:
        save_scores.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_scores, scores)
    return {"label": label, "summary": summary, "importance": importance, "scores": scores}


def evaluate_scores(scores: np.ndarray, label: str = "scores", quiet: bool = False) -> dict:
    """Score any ready-made per-answer scores (higher = more likely Krillion) on development prompts."""
    ranges = json.loads(FEATURES_META_PATH.read_text(encoding="utf-8"))["ranges"]
    folds = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["dev_folds"]
    labels = load_labels()
    dev_ids = [i for fold in folds for i in fold]
    summary = summarise(dev_ids, score_table(scores, dev_ids, ranges, labels), ranges)
    if not quiet:
        print_summary(label, summary)
    return {"label": label, "summary": summary}


if __name__ == "__main__":
    result = evaluate(label="baseline: base features only")
    print("\ntop features by gain:")
    for name, share in list(result["importance"].items())[:10]:
        print(f"  {name:22s} {100 * share:5.1f}%")
    sys.exit(0)
