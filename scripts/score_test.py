"""Score the locked test prompts. Meant to be run ONCE, on the final model only.

    python scripts/score_test.py data/experiments/combine/scores_all.npy --label "combine final"

The scores file holds one score per answer in prompts.jsonl row order (higher =
more likely the Krillion) and must come from models fit on development prompts
only. The result is written to data/test_result.json; the script refuses to
run again while that file exists, so the test set cannot be reused by accident.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from build_dataset import SPLIT_PATH
from common import ROOT
from features import FEATURES_META_PATH
from harness import load_labels, print_summary, score_table, summarise

RESULT_PATH = ROOT / "data" / "test_result.json"


def random_top1(ids: list[str], labels: dict[str, np.ndarray]) -> float:
    """Chance of a uniformly random pick being a Krillion, averaged over prompts."""
    return float(np.mean([labels[i].mean() for i in ids]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores", type=Path)
    parser.add_argument("--label", default="final model")
    args = parser.parse_args()

    if RESULT_PATH.exists():
        print(f"{RESULT_PATH} already exists: the test set has been scored. Not scoring again.")
        return 1

    ranges = json.loads(FEATURES_META_PATH.read_text(encoding="utf-8"))["ranges"]
    test_ids = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["test"]
    labels = load_labels()
    scores = np.load(args.scores)
    total_rows = max(end for _, end in ranges.values())
    if scores.shape != (total_rows,):
        raise ValueError(f"scores has shape {scores.shape}, expected ({total_rows},)")
    for prompt_id in test_ids:
        start, end = ranges[prompt_id]
        if not np.isfinite(scores[start:end]).all():
            raise ValueError(f"non-finite score in test prompt {prompt_id}")

    summary = summarise(test_ids, score_table(scores, test_ids, ranges, labels), ranges)
    chance = random_top1(test_ids, labels)
    print_summary(f"LOCKED TEST: {args.label}", summary)
    print(f"  random pick top-1: {100 * chance:.1f}%")
    result = {"label": args.label, "scores": str(args.scores), "random_top1": chance, "summary": summary}
    RESULT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"written {RESULT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
