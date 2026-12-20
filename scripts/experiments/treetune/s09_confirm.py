"""Multi-seed confirmation: each seed alone (seed changes LightGBM seed AND the negative sample)
plus the seed-averaged ensemble. Exact harness metrics.

Run: python s09_confirm.py CONFIG [n_seeds]
"""
import json
import os
import sys

import numpy as np

from common import OUT, RANGES, Log, base_features, dev_labels, report, run_cv, tic

tiers, quips = dev_labels()
log = Log("s09")
STRUCT_NAMES = json.loads((OUT / "columns.json").read_text(encoding="utf-8"))
CLUSTER = [n for n in STRUCT_NAMES if n.startswith(("clu_", "fclu_"))]


def balanced(pid, chosen, lab):
    pos = lab > 0
    return np.where(pos, 1.0 / max(pos.sum(), 1), 1.0 / max((~pos).sum(), 1)).astype(np.float32)


BIN = dict(params=dict(objective="binary", num_leaves=7, min_data_in_leaf=200), rounds=300, weight_fn=balanced)
LR = dict(params=dict(num_leaves=7, min_data_in_leaf=200, learning_rate=0.02), rounds=600)
THREE = [(0, 100), (100, 1000), (1000, 10**9)]
TWO = [(0, 100), (100, 10**9)]
CONFIGS = {
    "bin": (BIN, [], False),
    "bin_struct": (BIN, STRUCT_NAMES, False),
    "bin_cluster": (BIN, CLUSTER, False),
    "bin_stack": (BIN, [], True),
    "bin_struct_stack": (BIN, STRUCT_NAMES, True),
    "bin_neg1500": ({**BIN, "negatives": 1500}, [], False),
    "lr_L7": (LR, [], False),
    "lr_L7_struct": (LR, STRUCT_NAMES, False),
    "harness_base": (dict(), [], False),
    "bin_b3": (BIN, [], False, THREE),
    "bin_stack_b3": (BIN, [], True, THREE),
    "bin_stack_b2": (BIN, [], True, TWO),
}


def stack_features(i):
    return np.load(OUT / f"_stack{os.environ.get('TT_STACK_TAG', '')}_fold{i}.npy", mmap_mode="r")[:, :]


def main():
    name = sys.argv[1]
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    cfg, struct_cols, use_stack, *rest = CONFIGS[name]
    buckets = rest[0] if rest else [(0, 10**9)]
    X = base_features()
    if struct_cols:
        block = np.load(OUT / "block.npy", mmap_mode="r")
        X = np.hstack([X, np.asarray(block[:, [STRUCT_NAMES.index(c) for c in struct_cols]])])
    seeds = [3, 11, 12, 13, 14, 15, 16, 17][:n_seeds]
    total = None
    singles = []
    t = tic()
    for seed in seeds:
        s = np.full(len(X), np.nan, dtype=np.float32)
        for lo, hi in buckets:
            part = run_cv(X, tiers, quips, seeds=(seed,), sample_seed_follows=True,
                          fold_features=stack_features if use_stack else None,
                          row_filter=lambda p, lo=lo, hi=hi: lo <= RANGES[p][1] - RANGES[p][0] < hi, **cfg)
            ok = ~np.isnan(part)
            s[ok] = part[ok]
        r = report(s, tiers, "", quiet=True)["all"]
        singles.append([r["top1"], r["recall50"], r["mrr"]])
        total = s.astype(np.float64) if total is None else total + s
        print(f"  {name} seed {seed}: top1 {100*r['top1']:.1f} r50 {100*r['recall50']:.1f} mrr {r['mrr']:.4f} {t()}", flush=True)
    single = np.array(singles)
    avg = (total / len(seeds)).astype(np.float32)
    name += os.environ.get("TT_STACK_TAG", "")
    np.save(OUT / f"_oof_s09_{name}_avg{len(seeds)}.npy", avg)
    summary = report(avg, tiers, f"{name} seed-avg x{len(seeds)}")
    extra = (f"single-seed mean top1 {100*single[:,0].mean():.1f} r50 {100*single[:,1].mean():.1f} "
             f"mrr {single[:,2].mean():.4f} (sd {single[:,2].std():.4f}) {t()}")
    log(summary, f"{name} avg{len(seeds)}", extra)


if __name__ == "__main__":
    main()
