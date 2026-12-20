"""Mark which answers the site's curator wrote a quip for.

A quip is a sign that a person found the answer interesting, so it is a
second, larger set of "satisfying answer" examples to TRAIN on. It must never
be a model input: at play time there is no quip, and nearly every Krillion
has one.

Writes data/dataset/quip_flags.npy (bool, one per answer, prompts.jsonl order).

Run: python scripts/quip_labels.py
"""

from __future__ import annotations

import json
import sys

import numpy as np

from build_dataset import DATASET_DIR, GEM, PROMPTS_PATH, REVEALS_DIR, TIERS

QUIP_FLAGS_PATH = DATASET_DIR / "quip_flags.npy"


def quipped_answers() -> dict[str, set[str]]:
    """Prompt id -> answers that carry a quip, read from the raw reveals."""
    result: dict[str, set[str]] = {}
    for path in sorted(REVEALS_DIR.glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for entry in record["reveal"]["rounds"]:
            prompt_id = f"{record['source']}-{int(record['game']):03d}-{entry['round']}"
            result[prompt_id] = {str(a["answer"]) for a in entry["answers"] if a.get("quip")}
    return result


def main() -> int:
    if not PROMPTS_PATH.exists():
        print("Dataset missing. Run scripts/build_dataset.py first.", file=sys.stderr)
        return 1
    quipped = quipped_answers()
    flags, tiers = [], []
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            with_quip = quipped.get(row["id"], set())
            flags.extend(answer in with_quip for answer in row["answers"])
            tiers.extend(row["tiers"])
    flags_array, tiers_array = np.asarray(flags, dtype=bool), np.asarray(tiers)
    np.save(QUIP_FLAGS_PATH, flags_array)
    print(f"{int(flags_array.sum())} of {len(flags_array)} answers have a quip")
    for index, tier in enumerate(TIERS):
        mask = tiers_array == index
        print(f"  {tier:10s} {int(flags_array[mask].sum()):6d} of {int(mask.sum())}")
    extra = int((flags_array & (tiers_array != GEM)).sum())
    print(f"non-Krillion answers with a quip (extra training examples): {extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
