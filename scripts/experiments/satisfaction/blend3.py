"""Grid of 3-way blends: tree + bi-encoder (all rows) + cross-encoder (shortlist).

python blend3.py BI.npy CX.npy [--wb 0.2 0.3] [--wc 0.2 0.3]
base = (1-wb) z(tree) + wb z(bi) within each prompt; then shortlist blend (1-wc) z(base) + wc z(cx).
"""

import argparse

import numpy as np

from common import DATASET, OUT, meta, shortlist_mask_scores
from harness import evaluate_scores
from evalx import row

ap = argparse.ArgumentParser()
ap.add_argument("bi")
ap.add_argument("cx", nargs="+")
ap.add_argument("--wb", type=float, nargs="*", default=[0.2, 0.3, 0.4])
ap.add_argument("--wc", type=float, nargs="*", default=[0.2, 0.3])
ap.add_argument("--save", default="")
a = ap.parse_args()
ranges, folds, _ = meta()
dev = [p for f in folds for p in f]
tree = np.load(DATASET / "tree_scores.npy")
bi = np.load(OUT / a.bi)
cx = np.mean([np.load(OUT / c) for c in a.cx], axis=0) if len(a.cx) > 1 else np.load(OUT / a.cx[0])
for wb in a.wb:
    base = shortlist_mask_scores(tree, bi, ranges, dev, wb)
    for wc in a.wc:
        s = shortlist_mask_scores(base, cx, ranges, dev, wc)
        print(f"wb={wb:<4} wc={wc:<4} {row(evaluate_scores(s, quiet=True))}", flush=True)
        if a.save and len(a.wb) == 1 and len(a.wc) == 1:
            np.save(OUT / a.save, s)
