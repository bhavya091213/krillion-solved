"""Load the saved final models (data/models/final) and score a feature matrix.

Input X: [n, 54] = 25 base + 25 wikidepth + 4 LM columns, in meta.json order. The 3 aux logits per
build are computed from the 25 base columns with the 5-fold aux models, appended, and the 10 main
boosters' raw scores are averaged (as pipeline.run does).
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np

import config as K


class FinalModel:
    def __init__(self, path=K.MODELS):
        meta_path = path / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"{meta_path} missing: run python scripts/live/fit_models.py first")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.n_base = len(self.meta["base_cols"])
        self.builds = {}
        for b in self.meta["builds"]:
            aux = [lgb.Booster(model_file=str(path / f"aux_b{b}_{k}.txt")) for k in range(3)]
            main = [lgb.Booster(model_file=str(path / f"main_b{b}_s{s}.txt")) for s in self.meta["seeds"]]
            self.builds[b] = (aux, main)
        self.n_features = len(self.meta["features"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float32)
        if X.shape[1] != self.n_features - 3:
            raise ValueError(f"expected {self.n_features - 3} columns, got {X.shape[1]}")
        out = []
        for aux, main in self.builds.values():
            A = np.stack([m.predict(X[:, :self.n_base], raw_score=True, num_threads=K.THREADS) for m in aux], 1)
            XA = np.hstack([X, A.astype(np.float32)])
            out += [m.predict(XA, raw_score=True, num_threads=K.THREADS) for m in main]
        return np.mean(out, axis=0).astype(np.float32)
