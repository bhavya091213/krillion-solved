"""Blend saved out-of-fold score files by per-prompt percentile ranks (equal weights). Exact eval.

Run: python s10_blend.py file1.npy file2.npy ...  (names relative to data/experiments/treetune)
"""
import sys

import numpy as np
from scipy.stats import rankdata

from common import DEV_IDS, OUT, RANGES, Log, dev_labels, report


def prompt_pct(s):
    out = np.full(len(s), np.nan, dtype=np.float32)
    for pid in DEV_IDS:
        a, b = RANGES[pid]
        out[a:b] = rankdata(s[a:b]) / (b - a)
    return out


if __name__ == "__main__":
    tiers, _ = dev_labels()
    log = Log("s10")
    parts = [prompt_pct(np.load(OUT / f)) for f in sys.argv[1:]]
    blend = np.mean(parts, axis=0)
    name = "+".join(f.replace("_oof_", "").replace(".npy", "") for f in sys.argv[1:])
    np.save(OUT / "_blend_last.npy", blend)
    log(report(blend, tiers, name, quiet=True), "blend " + name[:60])
