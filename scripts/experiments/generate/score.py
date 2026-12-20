"""Score generated candidates against each prompt's true accepted list.

    python scripts/experiments/generate/score.py large_ex small_ex small_plain

Each arm is a folder data/experiments/generate/out_<arm>/shard_XX.json holding
{prompt_id: [candidate, ...]} in the generator's own order (best first).
Reports per arm, on the prompts that arm covered:
  candidates per prompt, share accepted, share deep cut or better,
  Krillion among the candidates (all / first 10 / first 1),
  points per round when the list is typed in order with 1, 3 and 6 tries
  (the first accepted answer ends the round), and the Krillion rate at 6 tries.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "generate"
POINTS = (10, 15, 30, 60, 85, 100)  # plankton, tooclever, schooler, rare, deepcut, krillion
BUCKETS = ((0, 100, "under 100"), (100, 1000, "100-999"), (1000, 10**9, "1,000+"))


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_arm(arm: str) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for path in sorted((OUT / f"out_{arm}").glob("shard_*.json")):
        merged.update(json.loads(path.read_text(encoding="utf-8")))
    return merged


def main() -> int:
    arms = {arm: load_arm(arm) for arm in sys.argv[1:]}
    wanted = set().union(*[set(a) for a in arms.values()]) if arms else set()
    truth: dict[str, dict[str, int]] = {}
    sizes: dict[str, int] = {}
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in wanted:
                table: dict[str, int] = {}
                for answer, tier in zip(row["answers"], row["tiers"]):
                    key = norm(answer)
                    table[key] = max(table.get(key, 0), tier)
                truth[row["id"]] = table
                sizes[row["id"]] = len(row["answers"])

    for arm, generated in arms.items():
        ids = sorted(generated)
        stats = []
        for prompt_id in ids:
            tiers = [truth[prompt_id].get(norm(c), -1) for c in generated[prompt_id]]
            accepted = [t for t in tiers if t >= 0]

            def play(tries: int) -> int:
                return next((POINTS[t] for t in tiers[:tries] if t >= 0), 0)

            stats.append([
                len(tiers),
                len(accepted) / max(len(tiers), 1),
                sum(t >= 4 for t in tiers) / max(len(tiers), 1),
                float(5 in tiers),
                float(5 in tiers[:10]),
                float(tiers[:1] == [5]),
                play(1), play(3), play(6),
                float(next((t for t in tiers[:6] if t >= 0), -1) == 5),
            ])
        table = np.array(stats)
        size = np.array([sizes[i] for i in ids])
        print(f"\n{arm}: {len(ids)} prompts")
        header = "cands  acc%  deep+%  K-any%  K-top10%  K-first%  pts@1  pts@3  pts@6  K@6tries%"
        print(f"  {'group':10s} {'n':>4s}  {header}")
        groups = [("all", np.ones(len(ids), bool))] + [(label, (size >= lo) & (size < hi)) for lo, hi, label in BUCKETS]
        for label, mask in groups:
            if not mask.any():
                continue
            m = table[mask].mean(axis=0)
            print(f"  {label:10s} {int(mask.sum()):4d}  {m[0]:5.0f} {100*m[1]:5.1f} {100*m[2]:7.1f} {100*m[3]:7.1f} "
                  f"{100*m[4]:9.1f} {100*m[5]:9.1f} {m[6]:6.1f} {m[7]:6.1f} {m[8]:6.1f} {100*m[9]:10.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
