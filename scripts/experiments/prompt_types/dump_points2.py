"""Per-prompt tiers of the final points2 policy (rules + safe last try, 6+ tries) on the 300 eval prompts.

Re-runs the fold-honest simulation of scripts/live/points2_eval.py (same inputs, same config as the
"F1 rules+fallback6" row) and keeps the per-prompt result instead of only the summary.

    python scripts/experiments/prompt_types/dump_points2.py -> data/experiments/prompt_types/points2_per_prompt.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "live"))

import points2_eval as E  # noqa: E402

OUT = ROOT / "data" / "experiments" / "prompt_types" / "points2_per_prompt.jsonl"


def main() -> None:
    c = E.Ctx()
    a, e = E.ae_variants(c)["base"]
    tiers = E.run(c, a, e, rules=True, fallback=1, fb_min=6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as h:
        for i, p in enumerate(c.prompts):
            row = {"id": c.pack["ids"][p], "fold": int(c.fold[i])}
            row |= {f"tier{t}": int(tiers[t][i]) for t in E.TRIES}
            h.write(json.dumps(row) + "\n")
    print(E.line("F1 rules+fallback6", E.summarise(tiers, None)))


if __name__ == "__main__":
    main()
