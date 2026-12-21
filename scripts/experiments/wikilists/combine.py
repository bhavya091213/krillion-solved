"""Points per size group after points2 re-ordering, over all 100 prompts.

    python scripts/experiments/wikilists/combine.py

points2_gen.py cannot take empty candidate lists, so it ran on out_wikilists_ne (the 70 prompts with at
least one candidate). Here the other 30 prompts score 0 for the wiki-only orders, and for the union order
take the history-only result ("history DP (points policy)"), read from gen_small_plain.json, whose history
DP does not depend on the arm. Truth is used for scoring only (inside points2_gen).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
P2 = ROOT / "data" / "live" / "points2"
BUCKETS = (("all", 0, 10**9), ("under 100", 0, 100), ("100-999", 100, 1000), ("1,000+", 1000, 10**9))
ORDERS = ("generator order", "blend DP (gen only)", "history DP (points policy)", "union blend DP")


def main() -> None:
    wiki = json.loads((P2 / "gen_wikilists_ne.json").read_text(encoding="utf-8"))["rows"]
    hist = json.loads((P2 / "gen_small_plain.json").read_text(encoding="utf-8"))["rows"]
    sel = json.loads((ROOT / "data" / "experiments" / "generate" / "selection.json").read_text(encoding="utf-8"))
    sizes = {}
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            row = json.loads(line)
            if row["id"] in sel:
                sizes[row["id"]] = len(row["answers"])

    def pts(pid, order, tries):
        if pid in wiki:
            return wiki[pid]["res"][str(tries)][order]
        if order in ("history DP (points policy)", "union blend DP"):
            return hist[pid]["res"][str(tries)]["history DP (points policy)"]
        return [0, -1]
    print(f"{'order':28s} {'group':10s} {'n':>3s}  pts@1  pts@3  pts@6  K@6%  none@6%")
    for order in ORDERS:
        for label, lo, hi in BUCKETS:
            ids = [p for p in sel if lo <= sizes[p] < hi]
            r = {t: np.array([pts(p, order, t) for p in ids]) for t in (1, 3, 6)}
            print(f"{order:28s} {label:10s} {len(ids):3d}  {r[1][:, 0].mean():5.1f}  {r[3][:, 0].mean():5.1f}  "
                  f"{r[6][:, 0].mean():5.1f}  {100 * np.mean(r[6][:, 1] == 5):4.1f}  {100 * np.mean(r[6][:, 1] < 0):6.1f}")


if __name__ == "__main__":
    main()
