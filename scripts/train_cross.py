"""Fine-tune a small cross-encoder to re-rank the tree ranker's shortlist.

The cross-encoder reads "prompt [SEP] answer" and gives one score. For each
cross-validation fold it is trained on the other folds' prompts (their
Krillions plus the tree ranker's top non-Krillion answers and a few random
ones), then scores the tree's top-K shortlist of the held-out prompts.

Writes data/dataset/cross_scores.npy: one score per answer (prompts.jsonl
order), NaN for answers outside a shortlist.

Run: python scripts/train_cross.py [--device dml|cpu] [--folds 0 1 ...] [--benchmark]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from build_dataset import DATASET_DIR, GEM, PROMPTS_PATH, SPLIT_PATH
from features import FEATURES_META_PATH
from train_tree import SCORES_PATH as TREE_SCORES_PATH

CROSS_SCORES_PATH = DATASET_DIR / "cross_scores.npy"
BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SHORTLIST = 100
TRAIN_HARD_NEGATIVES = 40
TRAIN_RANDOM_NEGATIVES = 12
MAX_TOKENS = 48
EPOCHS = 3
LEARNING_RATE = 3e-5
PROMPTS_PER_STEP = 4
SEED = 5
SCORE_BATCH = 256


def pick_device(name: str):
    if name == "dml":
        import torch_directml

        return torch_directml.device()
    return torch.device("cpu")


def load_rows() -> dict[str, dict]:
    rows = {}
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["id"]] = {
                "text": row["text"],
                "answers": row["answers"],
                "gems": np.asarray(row["tiers"]) == GEM,
            }
    return rows


def shortlist(prompt_id: str, ranges: dict, tree_scores: np.ndarray, size: int) -> np.ndarray:
    start, end = ranges[prompt_id]
    return np.argsort(-tree_scores[start:end], kind="stable")[:size]


def training_list(row: dict, top: np.ndarray, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    gems = np.flatnonzero(row["gems"])
    hard = [i for i in top if not row["gems"][i]][:TRAIN_HARD_NEGATIVES]
    pool = np.setdiff1d(np.flatnonzero(~row["gems"]), hard)
    extra = rng.choice(pool, min(TRAIN_RANDOM_NEGATIVES, len(pool)), replace=False) if len(pool) else []
    chosen = np.concatenate([gems, np.asarray(hard, dtype=np.int64), np.asarray(extra, dtype=np.int64)])
    return [row["answers"][i] for i in chosen], np.arange(len(chosen)) < len(gems)


def logits_for(model, tokenizer, device, prompt: str, answers: list[str]) -> torch.Tensor:
    batch = tokenizer([prompt] * len(answers), answers, truncation=True, max_length=MAX_TOKENS,
                      padding=True, return_tensors="pt")
    batch = {key: value.to(device) for key, value in batch.items()}
    return model(**batch).logits.squeeze(-1)


def listwise_loss(logits: torch.Tensor, is_gem: torch.Tensor) -> torch.Tensor:
    """Negative log of the probability mass the model puts on the Krillions."""
    log_probabilities = torch.log_softmax(logits, dim=0)
    return -torch.logsumexp(log_probabilities[is_gem], dim=0)


def train_fold(train_ids, rows, ranges, tree_scores, tokenizer, device, max_steps=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    tops = {i: shortlist(i, ranges, tree_scores, SHORTLIST + 8) for i in train_ids}
    model.train()
    started, steps, running = time.monotonic(), 0, 0.0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_ids))
        for count, position in enumerate(order, start=1):
            row = rows[train_ids[position]]
            answers, is_gem = training_list(row, tops[train_ids[position]], rng)
            logits = logits_for(model, tokenizer, device, row["text"], answers)
            loss = listwise_loss(logits.float().cpu(), torch.from_numpy(is_gem)) / PROMPTS_PER_STEP
            loss.backward()
            running += float(loss) * PROMPTS_PER_STEP
            if count % PROMPTS_PER_STEP == 0:
                optimizer.step()
                optimizer.zero_grad()
                steps += 1
                if max_steps and steps >= max_steps:
                    return model, (time.monotonic() - started) / (steps * PROMPTS_PER_STEP)
        print(f"    epoch {epoch + 1}: mean loss {running / len(order):.3f}, {time.monotonic() - started:.0f}s", flush=True)
        running = 0.0
    return model, 0.0


@torch.no_grad()
def score_fold(model, held_out, rows, ranges, tree_scores, tokenizer, device, out: np.ndarray) -> None:
    model.eval()
    for prompt_id in held_out:
        row = rows[prompt_id]
        top = shortlist(prompt_id, ranges, tree_scores, SHORTLIST)
        answers = [row["answers"][i] for i in top]
        parts = [logits_for(model, tokenizer, device, row["text"], answers[i : i + SCORE_BATCH]).float().cpu()
                 for i in range(0, len(answers), SCORE_BATCH)]
        out[ranges[prompt_id][0] + top] = torch.cat(parts).numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("dml", "cpu"), default="dml")
    parser.add_argument("--folds", type=int, nargs="*", help="fold numbers to run (default: all)")
    parser.add_argument("--benchmark", action="store_true", help="time 10 training steps and stop")
    args = parser.parse_args()

    for path in (TREE_SCORES_PATH, FEATURES_META_PATH, SPLIT_PATH):
        if not path.exists():
            print(f"Missing {path.name}. Run train_tree.py first.", file=sys.stderr)
            return 1
    ranges = json.loads(FEATURES_META_PATH.read_text(encoding="utf-8"))["ranges"]
    folds = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["dev_folds"]
    tree_scores = np.load(TREE_SCORES_PATH)
    rows = load_rows()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    device = pick_device(args.device)

    if args.benchmark:
        _model, seconds = train_fold(folds[0], rows, ranges, tree_scores, tokenizer, device, max_steps=10)
        per_fold = seconds * sum(len(f) for f in folds[1:]) * EPOCHS / 60
        print(f"{args.device}: {seconds:.2f}s per prompt, about {per_fold:.0f} min per fold")
        return 0

    out = np.load(CROSS_SCORES_PATH) if CROSS_SCORES_PATH.exists() else np.full(len(tree_scores), np.nan, dtype=np.float32)
    for index in args.folds if args.folds else range(len(folds)):
        print(f"fold {index + 1}/{len(folds)}", flush=True)
        train_ids = [i for j, fold in enumerate(folds) if j != index for i in fold]
        model, _ = train_fold(train_ids, rows, ranges, tree_scores, tokenizer, device)
        score_fold(model, folds[index], rows, ranges, tree_scores, tokenizer, device, out)
        np.save(CROSS_SCORES_PATH, out)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
