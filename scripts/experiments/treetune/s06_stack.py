"""Multi-task stacking: nested out-of-fold predictions of auxiliary targets fed back as features.

For outer fold i (held out): aux values for each training fold j are predicted by an aux model
trained on the folds other than i and j; aux values for fold i come from an aux model trained on
all folds other than i. So no prompt ever sees a model that saw its own labels.
Aux targets: well-known tier (plankton/tooclever/schooler), has-quip, rare tier.

Run: python s06_stack.py build        (builds cache _stack_fold{i}.npy)
     python s06_stack.py eval NAME... (variants: aux3, quip_only, known_rare)
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np

from common import EVAL_CAP, FOLDS, GEM, N, OUT, RANGES, RARE, Log, base_features, dev_labels, fast_report, run_cv, tic

AUX_PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=15, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  verbose=-1, num_threads=3, seed=1)
AUX_ROUNDS = 150
STACK_TAG = os.environ.get("TT_STACK_TAG", "")  # "" = original build; e.g. "b" = rebuild with other seeds
AUX_PARAMS["seed"] = 1 if not STACK_TAG else 7
AUX_NAMES = ["aux_known", "aux_quip", "aux_rare"]


def aux_targets(t, q):
    return [(t <= 2), q, (t == RARE)]


def train_aux(X, tiers, quips, train_folds, rng):
    rows = []
    for j in train_folds:
        for pid in FOLDS[j]:
            s, e = RANGES[pid]
            special = np.flatnonzero(quips[s:e] | (tiers[s:e] == GEM) | (tiers[s:e] <= 2))
            rest = np.arange(e - s)
            pick = rng.choice(rest, min(len(rest), 300), replace=False)
            rows.append(s + np.unique(np.concatenate([special[:300], pick])))
    rows = np.concatenate(rows)
    Xtr = X[rows]
    models = []
    for y in aux_targets(tiers[rows], quips[rows]):
        models.append(lgb.train(AUX_PARAMS, lgb.Dataset(Xtr, label=y.astype(np.int32)), AUX_ROUNDS))
    return models


def predict_into(out, models, X, fold):
    rows = np.concatenate([np.arange(*RANGES[p]) for p in FOLDS[fold]])
    for k, m in enumerate(models):
        out[rows, k] = m.predict(X[rows], raw_score=True)


def build():
    X = base_features()
    tiers, quips = dev_labels()
    t = tic()
    for i in range(5):
        out = np.full((N, len(AUX_NAMES)), np.nan, dtype=np.float32)
        rng = np.random.default_rng(100 + i if not STACK_TAG else 900 + i)
        others = [j for j in range(5) if j != i]
        predict_into(out, train_aux(X, tiers, quips, others, rng), X, i)
        for j in others:
            predict_into(out, train_aux(X, tiers, quips, [k for k in others if k != j], rng), X, j)
        np.save(OUT / f"_stack{STACK_TAG}_fold{i}.npy", out)
        print(f"outer fold {i} built {t()}", flush=True)


def balanced(pid, chosen, lab):
    pos = lab > 0
    return np.where(pos, 1.0 / max(pos.sum(), 1), 1.0 / max((~pos).sum(), 1)).astype(np.float32)


VARIANTS = {"none": [],"aux3": [0, 1, 2], "quip_only": [1], "known_rare": [0, 2]}


def evaluate(names):
    BASE = json.loads(os.environ.get("TT_BASE", "{}"))
    ROUNDS = int(os.environ.get("TT_ROUNDS", "400"))
    SEEDS = tuple(int(x) for x in os.environ.get("TT_SEEDS", "3").split(","))
    X = base_features()
    extra_struct = os.environ.get("TT_STRUCT")
    if extra_struct:
        cols_all = json.loads((OUT / "columns.json").read_text(encoding="utf-8"))
        cols = [cols_all.index(c) for c in extra_struct.split(",")]
        X = np.hstack([X, np.asarray(np.load(OUT / "block.npy", mmap_mode="r")[:, cols])])
    tiers, quips = dev_labels()
    log = Log("s06")
    for name in names:
        cols = VARIANTS[name]
        t = tic()
        s = run_cv(X, tiers, quips, params=BASE, rounds=ROUNDS, seeds=SEEDS, eval_cap=EVAL_CAP,
                   weight_fn=balanced if BASE.get("objective") == "binary" else None,
                   fold_features=(lambda i: np.load(OUT / f"_stack_fold{i}.npy", mmap_mode="r")[:, cols]) if cols else None)
        log(fast_report(s, tiers), f"stack:{name} [cap] {os.environ.get('TT_TAG', '')}", t())


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        evaluate(sys.argv[2:])
