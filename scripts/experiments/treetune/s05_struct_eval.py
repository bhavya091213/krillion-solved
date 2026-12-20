"""Evaluate structural feature subsets on top of base features (capped eval).

Run: python s05_struct_eval.py name ...   env TT_BASE / TT_ROUNDS / TT_SEEDS / TT_TAG as in s04.
"""
import json
import os
import sys

import numpy as np

from common import EVAL_CAP, OUT, Log, base_features, dev_labels, fast_report, run_cv, tic

BASE = json.loads(os.environ.get("TT_BASE", "{}"))
ROUNDS = int(os.environ.get("TT_ROUNDS", "400"))
SEEDS = tuple(int(x) for x in os.environ.get("TT_SEEDS", "3").split(","))
FOLLOW = os.environ.get("TT_FOLLOW", "0") == "1"
NEG = int(os.environ.get("TT_NEG", "400"))
base = base_features()
struct = np.load(OUT / "block.npy", mmap_mode="r")
names = json.loads((OUT / "columns.json").read_text(encoding="utf-8"))
tiers, quips = dev_labels()
log = Log("s05")

PROMPT = [n for n in names if n.startswith("p_")] + ["pv_z"]
CLUSTER = [n for n in names if n.startswith(("clu_", "fclu_"))]
RANKS = ["art_pv_rank", "art_zipf_rank", "log_n_above_pv", "pv_minus_top10", "zipf_minus_top10",
         "cos_top10proto", "cos_top10proto_pct"]
SUBSETS = {
    "none": [],
    "all": names,
    "prompt": PROMPT,
    "cluster": CLUSTER,
    "ranks": RANKS,
    "ranks+prompt": RANKS + PROMPT,
    "ranks+cluster": RANKS + CLUSTER,
}

for name in sys.argv[1:] or list(SUBSETS):
    cols = [names.index(c) for c in SUBSETS[name]]
    X = np.hstack([base, np.asarray(struct[:, cols], dtype=np.float32)]) if cols else base
    t = tic()
    s = run_cv(X, tiers, quips, params=BASE, rounds=ROUNDS, seeds=SEEDS, negatives=NEG,
               sample_seed_follows=FOLLOW, eval_cap=EVAL_CAP)
    log(fast_report(s, tiers), f"struct:{name} [cap] {os.environ.get('TT_TAG', '')}", t())
    del X
