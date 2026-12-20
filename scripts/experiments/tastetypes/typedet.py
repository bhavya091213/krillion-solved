"""Idea 1: per-type taste detectors, nested out of fold (cvlib nesting rule).

Type labels come from k-means on dev quip texts (cluster.py -> quip_type6.npy). Quips and types are
TRAINING TARGETS only. The detector inputs are label-free: base 25 + wd25 + lm4 + answer PCA16 + prompt PCA8.
For type t, the training rows are the prompts (in the fit's training folds) that have a type-t quipped
answer: every quipped answer plus 300 random answers per prompt; label = quip type == t
(Krillions weight 1, quipped non-Krillions 0.5, positives and negatives each sum to 1 per prompt).
Unquipped Krillions are left out of type training (they have no type).
Output per target rows: K raw logits + their max (K + 1 columns).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "combine"))
import cvlib as C  # noqa: E402

OUT = C.EXP / "tastetypes"
TCACHE = OUT / "cache"
TCACHE.mkdir(exist_ok=True)
THREADS = 3
LM4 = "D:/Dev/krillion-solved/data/experiments/surprise/block_lm_distilgpt2.npy:0,1,7,8"
DET_PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=15, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)
DET_ROUNDS = 150


def quip_types(labels_file="quip_type6.npy"):
    """int8 [N]: quip type of each dev quipped answer, -1 elsewhere (non-dev rows are always -1)."""
    rows = np.array([json.loads(x)["row"] for x in (OUT / "quips_dev.jsonl").open(encoding="utf-8")])
    lab = np.load(OUT / labels_file)
    qt = np.full(C.N, -1, np.int8)
    qt[rows] = lab
    return qt


def detector_X():
    parts = [C.base_matrix(), C.load_block("wd25")[0], C.load_block(LM4)[0], C.load_block(str(OUT / "pca" / "block.npy"))[0]]
    return np.hstack(parts)


class Types:
    def __init__(self, X, tiers, qtype, K, tag="k6", seed=1):
        """X may be a zero-arg callable; it is only built when a fit is missing from the cache."""
        self._X, self.tiers, self.qt, self.K, self.tag, self.seed = X, tiers, qtype, K, tag, seed
        self.mem: dict = {}

    @property
    def X(self):
        if callable(self._X):
            self._X = self._X()
        return self._X

    def _fit(self, S):
        path = TCACHE / f"types_{self.tag}_s{self.seed}_{''.join(map(str, S))}.npz"
        if not path.exists():
            t = C.tic()
            rng = np.random.default_rng(self.seed * 1000 + sum(1 << f for f in S))
            models = []
            for k in range(self.K):
                rows, y, w = [], [], []
                for f in S:
                    for pid in C.FOLDS[f]:
                        s, e = C.RANGES[pid]
                        qt, gem = self.qt[s:e], self.tiers[s:e] == C.GEM
                        if not (qt == k).any():
                            continue
                        keep = ~(gem & (qt < 0))  # drop unquipped Krillions (no type)
                        rnd = rng.choice(e - s, min(e - s, 300), replace=False)
                        loc = np.unique(np.concatenate([np.flatnonzero(qt >= 0), rnd]))
                        loc = loc[keep[loc]]
                        lab = qt[loc] == k
                        pw = np.where(gem[loc], 1.0, 0.5)
                        ww = np.where(lab, pw / pw[lab].sum(), 1.0 / max((~lab).sum(), 1))
                        rows.append(s + loc); y.append(lab); w.append(ww)
                rows, y, w = np.concatenate(rows), np.concatenate(y), np.concatenate(w).astype(np.float32)
                params = {**DET_PARAMS, "seed": self.seed + k, "num_threads": THREADS}
                models.append(lgb.train(params, lgb.Dataset(self.X[rows], label=y.astype(np.int32), weight=w), DET_ROUNDS))
            targets = [f for f in range(5) if f not in S] + (["nondev"] if len(S) == 5 else [])
            preds = {}
            for tg in targets:
                r = C.target_rows(tg)
                P = np.empty((len(r), self.K), np.float32)
                for a in range(0, len(r), 500_000):
                    xb = self.X[r[a:a + 500_000]]
                    P[a:a + 500_000] = np.stack([m.predict(xb, raw_score=True) for m in models], 1)
                preds[str(tg)] = P
            np.savez(path, **preds)
            print(f"    types fit {self.tag} folds {S} {t()}", flush=True)
        self.mem[S] = dict(np.load(path))

    def __call__(self, S, target):
        if S not in self.mem:
            self._fit(S)
        P = self.mem[S][str(target)]
        return np.hstack([P, P.max(1, keepdims=True)])


def prefit(tag="k6", labels="quip_type6.npy", K=6):
    """Fit all 15 fold sets used by 5-fold nested CV (5 four-fold + 10 three-fold sets)."""
    from itertools import combinations
    tiers, _ = C.dev_labels()
    T = Types(detector_X(), tiers, quip_types(labels), K, tag)
    for S in list(combinations(range(5), 4)) + list(combinations(range(5), 3)):
        T._fit(S)
    return T


if __name__ == "__main__":
    prefit(*(sys.argv[1:3] if len(sys.argv) > 2 else ()), **({"K": int(sys.argv[3])} if len(sys.argv) > 3 else {}))
