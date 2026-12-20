"""Set-size handling: separate models per answer-set-size bucket vs one model (capped eval).

Run: python s07_buckets.py name ...   env TT_BASE / TT_ROUNDS / TT_SEEDS / TT_TAG / TT_STRUCT.
"""
import json
import os
import sys

import numpy as np

from common import EVAL_CAP, OUT, RANGES, Log, base_features, dev_labels, fast_report, run_cv, tic

BASE = json.loads(os.environ.get("TT_BASE", "{}"))
ROUNDS = int(os.environ.get("TT_ROUNDS", "400"))
SEEDS = tuple(int(x) for x in os.environ.get("TT_SEEDS", "3").split(","))
X = base_features()
if os.environ.get("TT_STRUCT"):
    all_cols = json.loads((OUT / "columns.json").read_text(encoding="utf-8"))
    cols = [all_cols.index(c) for c in os.environ["TT_STRUCT"].split(",")]
    X = np.hstack([X, np.asarray(np.load(OUT / "block.npy", mmap_mode="r")[:, cols])])
tiers, quips = dev_labels()
log = Log("s07")


def balanced(pid, chosen, lab):
    pos = lab > 0
    return np.where(pos, 1.0 / max(pos.sum(), 1), 1.0 / max((~pos).sum(), 1)).astype(np.float32)


def size(pid):
    return RANGES[pid][1] - RANGES[pid][0]


SPLITS = {
    "one": [(0, 10**9)],
    "three": [(0, 100), (100, 1000), (1000, 10**9)],
    "two": [(0, 100), (100, 10**9)],
    "two_overlap": "overlap",
}

for name in sys.argv[1:] or list(SPLITS):
    t = tic()
    total = np.full(len(X), np.nan, dtype=np.float32)
    if SPLITS[name] == "overlap":
        # small-set model trained on prompts < 300 answers, applied to < 100; big model on >= 60, applied to >= 100
        parts = [((0, 300), (0, 100)), ((60, 10**9), (100, 10**9))]
    else:
        parts = [(b, b) for b in SPLITS[name]]
    for (tlo, thi), (alo, ahi) in parts:
        # train on [tlo,thi), score only prompts in [alo,ahi)
        s = run_cv(X, tiers, quips, params=BASE, rounds=ROUNDS, seeds=SEEDS, eval_cap=EVAL_CAP,
                   weight_fn=balanced if BASE.get("objective") == "binary" else None, sample_seed_follows=True,
                   row_filter=lambda p, lo=tlo, hi=thi: lo <= size(p) < hi)
        for pid in RANGES:
            if alo <= size(pid) < ahi:
                a, b = RANGES[pid]
                total[a:b] = s[a:b]
    log(fast_report(total, tiers), f"buckets:{name} [cap] {os.environ.get('TT_TAG', '')}", t())
