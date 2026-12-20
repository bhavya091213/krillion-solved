"""Paired prompt bootstrap (2,000 resamples of the 1,274 dev prompts) between two promptkernel OOF files.

Run: python boot_pk.py A B [A B ...]   (names of data/experiments/promptkernel/cache/oof_<name>.npy)
Same method as combine/boot.py; prints dMRR, d recall@50, d top-1, d top-10 with 95% CIs.
"""
import sys

import numpy as np

import pkcommon as K
from harness import score_table

C = K.C
tiers = C.dev_labels()[0]
gems = {p: tiers[C.RANGES[p][0]:C.RANGES[p][1]] == C.GEM for p in C.DEV_IDS}


def table(name):
    return score_table(np.load(K.OUT / "cache" / f"oof_{name}.npy"), C.DEV_IDS, C.RANGES, gems)


rng = np.random.default_rng(0)
idx = rng.integers(0, len(C.DEV_IDS), (2000, len(C.DEV_IDS)))
args = sys.argv[1:]
for a, b in zip(args[::2], args[1::2]):
    ta, tb = table(a), table(b)
    for col, m in ((5, "mrr"), (3, "r50"), (0, "top1"), (2, "top10")):
        d = tb[:, col] - ta[:, col]
        bs = d[idx].mean(1)
        print(f"{b} - {a}: {m:5s} {d.mean():+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
              f"  P(<=0) {np.mean(bs <= 0):.3f}")
