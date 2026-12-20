"""Paired bootstrap of MRR gain over the tree: python boot.py SCORES.npy"""

import sys

import numpy as np

from common import DATASET, GEM, OUT, meta, tiers_dev_only


def rr(x, ids, ranges, tiers):
    out = []
    for pid in ids:
        s, e = ranges[pid]
        gem = tiers[s:e] == GEM
        if gem.any():
            o = np.argsort(-np.nan_to_num(x[s:e], nan=-np.inf), kind="stable")
            out.append(1 / (np.flatnonzero(gem[o])[0] + 1))
    return np.array(out)


ranges, folds, _ = meta()
tiers = tiers_dev_only()
ids = [p for f in folds for p in f]
base = rr(np.load(DATASET / "tree_scores.npy"), ids, ranges, tiers)
for f in sys.argv[1:]:
    d = rr(np.load(OUT / f), ids, ranges, tiers) - base
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{f}: MRR gain {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  better/worse prompts {(d > 0).sum()}/{(d < 0).sum()}")
