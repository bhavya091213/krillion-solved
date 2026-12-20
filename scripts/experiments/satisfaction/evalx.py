"""Evaluate satisfaction scores.

shortlist mode (cross-encoder, NaN outside the tree top-100):
  rerank by score alone and blended with tree (z within shortlist), non-shortlist rows below.
full mode (bi-encoder, every row scored): score alone, blend with tree over all rows,
  and optionally the harness tree with the score as an extra block (--harness).

Run: python evalx.py FILE.npy [FILE2.npy ...] [--harness] [--weights 0.2 0.4 ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import DATASET, OUT, meta, shortlist_mask_scores
from harness import evaluate, evaluate_scores


def row(r):
    a = r["summary"]["all"]
    return f"top1 {100*a['top1']:5.1f} top5 {100*a['top5']:5.1f} top10 {100*a['top10']:5.1f} " \
           f"r50 {100*a['recall50']:5.1f} r100 {100*a['recall100']:5.1f} mrr {a['mrr']:.4f}"


def pct_in_prompt(x, ranges, ids):
    out = np.full(len(x), np.nan, dtype=np.float32)
    for pid in ids:
        s, e = ranges[pid]
        v = x[s:e]
        if np.isfinite(v).all():
            out[s:e] = (np.argsort(np.argsort(v)) + 0.5) / (e - s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--weights", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--harness", action="store_true")
    args = ap.parse_args()
    ranges, folds, test = meta()
    dev = [p for f in folds for p in f]
    tree = np.load(DATASET / "tree_scores.npy")
    for f in args.files:
        path = Path(f) if Path(f).is_absolute() else OUT / f
        x = np.load(path)
        name = path.stem
        dev_rows = np.concatenate([np.arange(*ranges[p]) for p in dev[:50]])
        full = np.isfinite(x[dev_rows]).mean() > 0.99
        print(f"\n== {name}  ({'full' if full else 'shortlist'})", flush=True)
        if full:
            r = evaluate_scores(x, quiet=True)
            print(f"  alone        {row(r)}", flush=True)
        for w in args.weights:
            s = shortlist_mask_scores(tree, x, ranges, dev, w)
            r = evaluate_scores(s, quiet=True)
            print(f"  blend w={w:<4} {row(r)}", flush=True)
        if args.harness and full:
            block = np.stack([x, pct_in_prompt(x, ranges, dev + test)], 1).astype(np.float32)
            r = evaluate({"sat": block}, label=name, quiet=True)
            print(f"  harness+blk  {row(r)}", flush=True)
            print(f"  importance sat: {sum(v for k, v in r['importance'].items() if k.startswith('sat')):.3f}", flush=True)


if __name__ == "__main__":
    main()
