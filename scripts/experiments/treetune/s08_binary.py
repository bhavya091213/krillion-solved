"""Binary logloss with per-prompt balanced weights: capacity / regularisation grid (exact eval).

Run: python s08_binary.py name ...   env TT_SEEDS (comma list, averaged), TT_FOLLOW=1 to vary
negative samples with the seed, TT_STRUCT (struct columns to add), TT_TAG.
"""
import json
import os
import sys

import numpy as np

from common import OUT, Log, base_features, dev_labels, fast_report, run_cv, tic

SEEDS = tuple(int(x) for x in os.environ.get("TT_SEEDS", "3").split(","))
FOLLOW = os.environ.get("TT_FOLLOW", "0") == "1"
X = base_features()
if os.environ.get("TT_STRUCT"):
    all_cols = json.loads((OUT / "columns.json").read_text(encoding="utf-8"))
    cols = [all_cols.index(c) for c in os.environ["TT_STRUCT"].split(",")]
    X = np.hstack([X, np.asarray(np.load(OUT / "block.npy", mmap_mode="r")[:, cols])])
tiers, quips = dev_labels()
log = Log("s08")


def balanced(pid, chosen, lab):
    pos = lab > 0
    return np.where(pos, 1.0 / max(pos.sum(), 1), 1.0 / max((~pos).sum(), 1)).astype(np.float32)


def balanced_ratio(r):
    """Positives of a prompt sum to r, negatives to 1."""
    def fn(pid, chosen, lab):
        pos = lab > 0
        return np.where(pos, r / max(pos.sum(), 1), 1.0 / max((~pos).sum(), 1)).astype(np.float32)
    return fn


B = dict(objective="binary", num_leaves=7, min_data_in_leaf=200)
C = {
    "b_L7_r300": dict(params=B, rounds=300),
    "b_L7_lr02_r600": dict(params={**B, "learning_rate": 0.02}, rounds=600),
    "b_L4_r400": dict(params={**B, "num_leaves": 4, "min_data_in_leaf": 400}, rounds=400),
    "b_L3_r600": dict(params={**B, "num_leaves": 3, "min_data_in_leaf": 400}, rounds=600),
    "b_L7_r150": dict(params=B, rounds=150),
    "b_L7_r500": dict(params=B, rounds=500),
    "b_L15_md400_r300": dict(params={**B, "num_leaves": 15, "min_data_in_leaf": 400}, rounds=300),
    "b_L7_et_r400": dict(params={**B, "extra_trees": True}, rounds=400),
    "b_L7_et_r800": dict(params={**B, "extra_trees": True}, rounds=800),
    "b_L7_md800_r300": dict(params={**B, "min_data_in_leaf": 800}, rounds=300),
    "b_L7_l2_50_r300": dict(params={**B, "lambda_l2": 50.0}, rounds=300),
    "b_L7_r300_unw": dict(params=B, rounds=300, weight=None),
    "b_L7_r300_ratio3": dict(params=B, rounds=300, weight=balanced_ratio(3.0)),
    "b_L7_r300_neg1500": dict(params=B, rounds=300, negatives=1500),
    "b_L7_r300_neg3000": dict(params=B, rounds=300, negatives=3000),
    "b_L7_et_r600_neg1500": dict(params={**B, "extra_trees": True}, rounds=600, negatives=1500),
}

for name in sys.argv[1:] or list(C):
    cfg = dict(C[name])
    weight = cfg.pop("weight", balanced)
    t = tic()
    s = run_cv(X, tiers, quips, weight_fn=weight, seeds=SEEDS, sample_seed_follows=FOLLOW, **cfg)
    np.save(OUT / f"_oof_s08_{name}_{os.environ.get('TT_TAG', 'x')}.npy", s)
    log(fast_report(s, tiers), f"{name} {os.environ.get('TT_TAG', '')}", t())
