"""Quick metrics on a subset of folds: python foldeval.py FILE.npy [--folds 0] [--blend 0.3]"""

import argparse
import json

import numpy as np

from common import DATASET, GEM, OUT, meta, tiers_dev_only, shortlist_mask_scores


def metrics(x, ids, ranges, tiers):
    top1, mrr, r50 = [], [], []
    for pid in ids:
        s, e = ranges[pid]
        gem = tiers[s:e] == GEM
        if not gem.any():
            continue
        o = np.argsort(-np.nan_to_num(x[s:e], nan=-np.inf), kind="stable")
        rank = np.flatnonzero(gem[o])[0] + 1
        top1.append(rank == 1); mrr.append(1 / rank); r50.append(rank <= 50)
    return f"n {len(mrr)} top1 {100*np.mean(top1):5.1f} r50 {100*np.mean(r50):5.1f} mrr {np.mean(mrr):.4f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--folds", type=int, nargs="*", default=[0])
    ap.add_argument("--blend", type=float, nargs="*", default=[])
    a = ap.parse_args()
    ranges, folds, _ = meta()
    tiers = tiers_dev_only()
    ids = [p for i in a.folds for p in folds[i]]
    tree = np.load(DATASET / "tree_scores.npy")
    x = np.load(OUT / a.file)
    print("tree ", metrics(tree, ids, ranges, tiers))
    print("alone", metrics(x, ids, ranges, tiers))
    for w in a.blend:
        print(f"w={w}", metrics(shortlist_mask_scores(tree, x, ranges, ids, w), ids, ranges, tiers))
