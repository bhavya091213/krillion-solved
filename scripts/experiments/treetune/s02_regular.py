"""Sweep regularisation / capacity / objective with base features (single seed unless noted).

Run: python s02_regular.py name1 name2 ...   (no names = all)
"""
import sys

import numpy as np

from common import EVAL_CAP, TIMES, Log, base_features, dev_labels, fast_report, run_cv, tic, RANGES

X = base_features()
tiers, quips = dev_labels()
log = Log("s02")


def prompt_balanced(pid, chosen, lab):
    """Binary: positives of a prompt sum to 1, negatives sum to 1."""
    pos = lab > 0
    w = np.where(pos, 1.0 / max(pos.sum(), 1), 1.0 / max((~pos).sum(), 1))
    return w.astype(np.float32)


C = {
    "seed11": dict(seeds=(11,)),
    "seed12": dict(seeds=(12,)),
    "leaves7_md200_r300": dict(params=dict(num_leaves=7, min_data_in_leaf=200), rounds=300),
    "leaves15_md100_r300": dict(params=dict(num_leaves=15, min_data_in_leaf=100), rounds=300),
    "leaves7_md200_lr02_r600": dict(params=dict(num_leaves=7, min_data_in_leaf=200, learning_rate=0.02), rounds=600),
    "leaves4_md400_r500": dict(params=dict(num_leaves=4, min_data_in_leaf=400), rounds=500),
    "r150": dict(rounds=150),
    "l2_50": dict(params=dict(lambda_l2=50.0)),
    "ff05": dict(params=dict(feature_fraction=0.5)),
    "trunc50": dict(params=dict(lambdarank_truncation_level=50)),
    "trunc5": dict(params=dict(lambdarank_truncation_level=5)),
    "trunc400": dict(params=dict(lambdarank_truncation_level=400)),
    "xendcg": dict(params=dict(objective="rank_xendcg")),
    "binary_pw": dict(params=dict(objective="binary"), weight_fn=prompt_balanced),
    "binary_pw_small": dict(params=dict(objective="binary", num_leaves=7, min_data_in_leaf=200), rounds=300,
                            weight_fn=prompt_balanced),
    "extra_trees": dict(params=dict(extra_trees=True)),
    "path_smooth": dict(params=dict(path_smooth=50.0)),
    "md200": dict(params=dict(min_data_in_leaf=200)),
}

C["base"] = dict()
names = sys.argv[1:] or list(C)
for name in names:
    t = tic()
    s = run_cv(X, tiers, quips, eval_cap=EVAL_CAP, **C[name])
    log(fast_report(s, tiers), name + " [cap]", f"{t()} {TIMES}")
