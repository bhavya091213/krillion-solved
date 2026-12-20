"""Shared loading for the satisfaction experiment.

Graded targets (training targets only, never inputs):
  grade 2 = Krillion, grade 1 = quipped non-Krillion, grade 0 = everything else.
Test prompts' tiers are blanked to -1 in the cache so they cannot be used.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
DATASET = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "satisfaction"
OUT.mkdir(parents=True, exist_ok=True)
GEM, DEEPCUT, RARE = 5, 4, 3
N_ROWS = 4353487


def meta():
    m = json.loads((DATASET / "features.json").read_text(encoding="utf-8"))
    split = json.loads((DATASET / "split.json").read_text(encoding="utf-8"))
    return m["ranges"], split["dev_folds"], split["test"]


def prompt_order() -> list[str]:
    ids = []
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as f:
        for line in f:
            ids.append(json.loads(line)["id"])
    return ids


def tiers_dev_only() -> np.ndarray:
    """int8 tier per row; -1 for test prompts (labels never read)."""
    path = OUT / "tiers_dev.npy"
    if path.exists():
        return np.load(path)
    ranges, folds, test = meta()
    test_set = set(test)
    out = np.full(N_ROWS, -1, dtype=np.int8)
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in test_set:
                continue
            s, e = ranges[row["id"]]
            out[s:e] = np.asarray(row["tiers"], dtype=np.int8)
    np.save(path, out)
    return out


def grades() -> np.ndarray:
    """int8 grade per row (2 Krillion, 1 quipped, 0 other, -1 test)."""
    tiers = tiers_dev_only()
    quip = np.load(DATASET / "quip_flags.npy", mmap_mode="r")
    g = np.zeros(N_ROWS, dtype=np.int8)
    g[np.asarray(quip, dtype=bool)] = 1
    g[tiers == GEM] = 2
    g[tiers < 0] = -1
    return g


def load_texts():
    """(prompt texts by id, flat answer list in row order)."""
    texts, answers = {}, []
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts[row["id"]] = row["text"]
            answers.extend(row["answers"])
    return texts, answers


def shortlist_mask_scores(base: np.ndarray, extra: np.ndarray, ranges, ids, w: float) -> np.ndarray:
    """Blend z(base)+w*z(extra) inside rows where extra is finite; elsewhere keep base order below them."""
    out = np.full(N_ROWS, np.nan, dtype=np.float32)
    for pid in ids:
        s, e = ranges[pid]
        b = base[s:e].astype(np.float64)
        x = extra[s:e].astype(np.float64)
        m = np.isfinite(x)
        res = np.empty(e - s)
        if m.sum() >= 2:
            zb = (b[m] - b[m].mean()) / (b[m].std() + 1e-9)
            zx = (x[m] - x[m].mean()) / (x[m].std() + 1e-9)
            res[m] = (1.0 - w) * zb + w * zx  # w=1: extra alone
            lo = res[m].min()
            rest = b[~m]
            if rest.size:
                # keep tree order, strictly below every shortlist row
                r = (rest - rest.max()) / (np.ptp(rest) + 1e-9)
                res[~m] = lo - 1.0 + r
        else:
            res = b
        out[s:e] = res
    return out
