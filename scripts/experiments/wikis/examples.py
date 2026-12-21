"""Print, per source, the number of Krillions only that source gains, and up to N example
gained Krillions with their prompt (for picking a handful of examples by hand; never publish lists).
Run: .venv/Scripts/python.exe scripts/experiments/wikis/examples.py [N]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_common import OUT, Answers  # noqa: E402


def main() -> None:
    n_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ans = Answers()
    flags = dict(np.load(OUT / "flags.npz"))
    kril = np.zeros(ans.n, bool)
    where = {}
    for p, by_t in ans.per_prompt:
        for i in by_t.get(5, []):
            kril[i] = True
            where.setdefault(i, p["text"])
    stack = np.array([flags[s] & kril for s in flags])
    count = stack.sum(0)
    for s, row in zip(flags, stack):
        ids = np.flatnonzero(row)
        if not len(ids):
            continue
        uniq = int((count[ids] == 1).sum())
        ex = "; ".join(f"{ans.strings[i]} <- {where[i][:45]}" for i in ids[:n_ex])
        print(f"{s:24s} K={len(ids):3d} unique={uniq:3d} | {ex}")
    print("union Krillions gained:", int((count > 0).sum()))


if __name__ == "__main__":
    main()
