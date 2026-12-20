"""Evaluate charm blocks with the shared harness.

Usage: python run.py LABEL block[,block...] [--cols col1,col2] [--save]
Appends a line per run to data/experiments/charm/results.jsonl and prints the top gain columns.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
from harness import evaluate  # noqa: E402

from charm_common import OUT, load_block  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("blocks")
    parser.add_argument("--cols", default="")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="override the tree seed (paired noise checks)")
    args = parser.parse_args()
    wanted = set(filter(None, args.cols.split(",")))
    parts, names = [], []
    for name in filter(lambda b: b != "none", args.blocks.split(",")):
        block, cols = load_block(name)
        keep = [j for j, c in enumerate(cols) if not wanted or c in wanted]
        parts.append(np.asarray(block[:, keep], np.float32))
        names += [f"{name}.{cols[j]}" for j in keep]
    block = np.hstack(parts) if parts else None
    params = {"seed": args.seed} if args.seed is not None else None
    result = evaluate({"charm": block} if parts else None, label=args.label, params=params,
                      save_scores=OUT / "scores.npy" if args.save else None)
    importance = result["importance"]
    mine = {names[int(k[len("charm["):-1])]: v for k, v in importance.items() if k.startswith("charm[")}
    top = sorted(mine.items(), key=lambda kv: -kv[1])[:12]
    print(f"charm share of gain: {100 * sum(mine.values()):.1f}%")
    for k, v in top:
        print(f"  {k:32s} {100 * v:5.2f}%")
    record = {"label": args.label, "blocks": args.blocks, "seed": args.seed, "cols": names,
              "all": result["summary"]["all"], "top_gain": top}
    with (OUT / "results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    if args.save:
        np.save(OUT / "block.npy", block)
        (OUT / "columns.json").write_text(json.dumps(names), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
