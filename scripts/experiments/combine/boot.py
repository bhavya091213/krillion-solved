"""Paired prompt bootstrap of MRR / recall@50 differences between two OOF score files (dev only).

Run: python boot.py A B [A B ...]  (names of cache/oof_<name>.npy, or 'baseline' = harness tree_scores)
"""
import sys

import numpy as np

import cvlib as C
from harness import score_table

_, tiers = None, C.dev_labels()[0]
gems = {p: tiers[C.RANGES[p][0]:C.RANGES[p][1]] == C.GEM for p in C.DEV_IDS}


def table(name):
    s = np.load(C.DATA / "tree_scores.npy") if name == "baseline" else np.load(C.CACHE / f"oof_{name}.npy")
    return score_table(s, C.DEV_IDS, C.RANGES, gems)


rng = np.random.default_rng(0)
idx = rng.integers(0, len(C.DEV_IDS), (2000, len(C.DEV_IDS)))
args = sys.argv[1:]
for a, b in zip(args[::2], args[1::2]):
    ta, tb = table(a), table(b)
    for col, m in ((5, "mrr"), (3, "r50"), (0, "top1")):
        d = tb[:, col] - ta[:, col]
        bs = d[idx].mean(1)
        print(f"{b} - {a}: {m} {d.mean():+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
              f"  P(<=0) {np.mean(bs <= 0):.3f}")
