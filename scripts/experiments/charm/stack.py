"""Step 6: compress the charm columns into one out-of-fold "charm score" (plus its within-prompt rank).

A small LightGBM lambdarank model sees ONLY charm columns (no base features). For each dev fold it
is fitted on the other four dev folds and applied to the held-out fold; test rows get a model
fitted on all dev folds. Writes blk_OUTNAME.npy with [charm_score, charm_score_pct].
Usage: python stack.py OUTNAME block[,block...]
"""

from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np

from charm_common import DATASET, load_block, pct_in_prompt, ranges, save_block

GEM = 5
NEG = 300
PARAMS = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 50,
          "feature_fraction": 0.8, "lambdarank_truncation_level": 20, "verbose": -1, "num_threads": 3}
ROUNDS = 200


def main() -> int:
    out_name, names = sys.argv[1], sys.argv[2].split(",")
    block = np.hstack([np.asarray(load_block(n)[0], np.float32) for n in names])
    meta = json.loads((DATASET / "features.json").read_text())
    rng_of = meta["ranges"]
    folds = json.loads((DATASET / "split.json").read_text())["dev_folds"]
    dev = [i for f in folds for i in f]
    gems = {}
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in set(dev):
                gems[row["id"]] = np.asarray(row["tiers"]) == GEM

    def fit(train_ids):
        rng = np.random.default_rng(7)
        rows, y, groups = [], [], []
        for pid in train_ids:
            s, _ = rng_of[pid]
            g = gems[pid]
            neg = np.flatnonzero(~g)
            if len(neg) > NEG:
                neg = rng.choice(neg, NEG, replace=False)
            pick = np.sort(np.concatenate([np.flatnonzero(g), neg]))
            rows.append(s + pick)
            y.append(g[pick].astype(np.int32))
            groups.append(len(pick))
        return lgb.train(PARAMS, lgb.Dataset(block[np.concatenate(rows)], np.concatenate(y), group=groups), ROUNDS)

    score = np.full(len(block), np.nan, np.float32)
    for k, held in enumerate(folds):
        model = fit([i for j, f in enumerate(folds) if j != k for i in f])
        for pid in held:
            s, e = rng_of[pid]
            score[s:e] = model.predict(block[s:e])
    model = fit(dev)
    devset = set(dev)
    for pid, (s, e) in rng_of.items():
        if pid not in devset:
            score[s:e] = model.predict(block[s:e])
    pct = pct_in_prompt(score, ranges())
    save_block(out_name, np.column_stack([score, pct]), ["charm_score", "charm_score_pct"])
    print(f"{out_name}: done, finite {np.isfinite(score).mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
