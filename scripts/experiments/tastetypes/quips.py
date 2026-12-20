"""Extract curator quips for DEV prompts only (training targets, never model inputs).

Writes data/experiments/tastetypes/quips_dev.jsonl: one line per quipped answer in a dev prompt:
pid, fold, row (global answer row), answer, quip, is_gem, prompt text.
Run: python quips.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
from build_dataset import REVEALS_DIR  # noqa: E402

DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "tastetypes"
GEM = 5


def main():
    meta = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    ranges = meta["ranges"]
    folds = json.loads((DATA / "split.json").read_text(encoding="utf-8"))["dev_folds"]
    fold_of = {p: i for i, f in enumerate(folds) for p in f}
    quips = {}
    for path in sorted(REVEALS_DIR.glob("*/*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        for entry in rec["reveal"]["rounds"]:
            pid = f"{rec['source']}-{int(rec['game']):03d}-{entry['round']}"
            if pid not in fold_of:
                continue  # test / unscored prompts: never read their quips
            quips[pid] = {str(a["answer"]): str(a["quip"]) for a in entry["answers"] if a.get("quip")}
    n = 0
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as h, (OUT / "quips_dev.jsonl").open("w", encoding="utf-8") as o:
        for line in h:
            row = json.loads(line)
            pid = row["id"]
            if pid not in fold_of or pid not in quips:
                continue
            s, _ = ranges[pid]
            q = quips[pid]
            for i, (a, t) in enumerate(zip(row["answers"], row["tiers"])):
                if a in q:
                    o.write(json.dumps({"pid": pid, "fold": fold_of[pid], "row": s + i, "answer": a,
                                        "quip": q[a], "is_gem": int(t == GEM), "prompt": row["text"]}) + "\n")
                    n += 1
    print(f"{n} quipped dev answers written")


if __name__ == "__main__":
    main()
