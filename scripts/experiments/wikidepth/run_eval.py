"""Score wikidepth column subsets with the shared harness.

  python run_eval.py <mode> <variant-name> <comma-separated column prefixes | all> [save]
Appends one JSON line per run to data/experiments/wikidepth/results.jsonl.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
from harness import evaluate  # noqa: E402

OUT = ROOT / "data" / "experiments" / "wikidepth"


def main() -> int:
    mode, name, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    save = len(sys.argv) > 4 and sys.argv[4] == "save"
    blocks, columns = {}, []
    for m in mode.split("+"):
        cols = json.loads((OUT / f"columns_{m}.json").read_text(encoding="utf-8"))
        block = np.load(OUT / f"block_{m}.npy", mmap_mode="r")
        if spec == "all":
            keep = list(range(len(cols)))
        else:
            wanted = spec.split(",")
            keep = [i for i, c in enumerate(cols) if any(c == w or c.startswith(w + "*") or c.startswith(w) and w.endswith("_") for w in wanted)]
        blocks[m] = np.ascontiguousarray(block[:, keep])
        columns += [f"{m}:{cols[i]}" for i in keep]
    drop = tuple(p for p in os.environ.get("WD_DROP", "").split(",") if p)
    result = evaluate(blocks, label=f"wikidepth {name} ({len(columns)} cols)", drop_prefixes=drop,
                      save_scores=OUT / f"scores_{name}.npy" if save else None)
    top = list(result["importance"].items())[:12]
    print("top gain:", ", ".join(f"{k} {100 * v:.1f}%" for k, v in top))
    with (OUT / "results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"name": name, "columns": columns, "dropped": list(drop), "summary": result["summary"],
                                 "top_gain": top}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
