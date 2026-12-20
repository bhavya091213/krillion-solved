"""Label-free per-prompt shortlist for the language-model surprise scoring (experiment `surprise`).

All answers for prompts with <= CAP answers; otherwise the CAP answers ranked by
(has a Wikipedia article, pv_best_log, zipf). Prints the shortlist's Krillion recall on dev
prompts (labels used only for that report). Writes shortlist_rows.npy (int64 row ids).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
from harness import load_labels  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "surprise"


def shortlist(cap: int) -> np.ndarray:
    meta = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    col = {c: i for i, c in enumerate(meta["columns"])}
    base = np.load(DATA / "features.npy", mmap_mode="r")
    rows = []
    for s, e in meta["ranges"].values():
        if e - s <= cap:
            rows.append(np.arange(s, e))
            continue
        b = np.asarray(base[s:e])
        key = np.lexsort((-b[:, col["zipf"]], -b[:, col["pv_best_log"]], -b[:, col["pv_has_article"]]))
        rows.append(s + np.sort(key[:cap]))
    return np.concatenate(rows)


def recall_report(rows: np.ndarray, cap: int) -> None:
    meta = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    labels = load_labels()
    inside = np.zeros(meta["ranges"][list(meta["ranges"])[-1]][1], dtype=bool)
    inside[rows] = True
    hit = {"all": [], "big": []}
    for fold in split["dev_folds"]:
        for pid in fold:
            s, e = meta["ranges"][pid]
            g = labels[pid]
            if not g.any():
                continue
            ok = bool(inside[s:e][g].any())
            hit["all"].append(ok)
            if e - s > cap:
                hit["big"].append(ok)
    print(
        f"cap {cap}: {len(rows):,} pairs; dev Krillion recall (any Krillion kept) "
        f"all {100 * np.mean(hit['all']):.1f}% ({len(hit['all'])}), "
        f"prompts > cap {100 * np.mean(hit['big']):.1f}% ({len(hit['big'])})"
    )


if __name__ == "__main__":
    caps = [int(a) for a in sys.argv[1:]] or [400]
    for cap in caps:
        r = shortlist(cap)
        recall_report(r, cap)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"shortlist_rows_{caps[-1]}.npy", r)
