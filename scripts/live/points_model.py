"""Tier models for the points policy.

Two ways to get P(tier group) for a candidate (groups: rejected / common / rare / deep cut / Krillion):
  flat : one 5-class LightGBM on the candidate rows.
  hier : two stages. Stage 1a P(accepted) (binary, all rows); stage 1b P(group | accepted)
         (4-class, accepted rows only, so it learns from the millions of deep cuts vs common answers).
         P(group) = P(accepted) x P(group | accepted).
  +R   : optional stage 2 on top of hier: a logistic regression on accepted rows re-estimates
         P(Krillion | accepted) from [logit of hier's P(Krillion | accepted), saved Krillion ranker raw
         score]. Fitted only on evaluation prompts (the ranker was scored there); the ranker itself saw
         every dev prompt's Krillion labels, so anything using +R is OPTIMISTIC on dev prompts.

All fits use the row weights of points_data.py, so probabilities refer to the capped candidate set.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

import config as K

MODEL_DIR = K.ROOT / "data" / "models" / "points"
BASE = dict(learning_rate=0.1, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=5.0, max_bin=63, verbose=-1, num_threads=K.THREADS, seed=17)
ROUNDS = 200


def _fit(X, y, w, objective, num_class=None):
    params = dict(BASE, objective=objective)
    if num_class:
        params["num_class"] = num_class
    return lgb.train(params, lgb.Dataset(X, label=y, weight=w), ROUNDS)


def fit(kind: str, X, y, w) -> dict:
    if kind == "flat":
        return {"flat": _fit(X, y, w, "multiclass", 5)}
    acc = _fit(X, (y > 0).astype(np.int8), w, "binary")
    m = y > 0
    tier = _fit(X[m], y[m] - 1, w[m], "multiclass", 4)
    return {"acc": acc, "tier": tier}


def predict(models: dict, X) -> np.ndarray:
    """[n, 5] probabilities over rejected / common / rare / deep / Krillion."""
    if "flat" in models:
        return models["flat"].predict(X, num_threads=K.THREADS)
    pa = models["acc"].predict(X, num_threads=K.THREADS)
    pt = models["tier"].predict(X, num_threads=K.THREADS)
    return np.column_stack([1 - pa, pa[:, None] * pt])


def stage2_design(P: np.ndarray, raw: np.ndarray) -> np.ndarray:
    pa = np.clip(P[:, 1:].sum(1), 1e-9, None)
    pk = np.clip(P[:, 4] / pa, 1e-6, 1 - 1e-6)
    return np.column_stack([np.log(pk / (1 - pk)), raw])


def fit_stage2(P, raw, y):
    from sklearn.linear_model import LogisticRegression
    m = y > 0
    lr = LogisticRegression(max_iter=1000).fit(stage2_design(P[m], raw[m]), (y[m] == 4).astype(int))
    return {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def apply_stage2(P, raw, s2) -> np.ndarray:
    z = stage2_design(P, raw) @ np.asarray(s2["coef"]) + s2["intercept"]
    pk_new = 1 / (1 + np.exp(-z))
    pa = P[:, 1:].sum(1)
    rest = P[:, 1:4]
    rest = rest / np.clip(rest.sum(1, keepdims=True), 1e-12, None) * ((1 - pk_new) * pa)[:, None]
    return np.column_stack([P[:, 0], rest, pa * pk_new])


def save(models: dict, kind: str, s2: dict | None, path: Path | None = None) -> None:
    path = path or MODEL_DIR
    path.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        m.save_model(str(path / f"{kind}_{name}.txt"))
    if s2 is not None:
        (path / "stage2.json").write_text(json.dumps(s2, indent=1), encoding="utf-8")


def load(kind: str, path: Path | None = None) -> tuple[dict, dict | None]:
    path = path or MODEL_DIR
    names = ["flat"] if kind == "flat" else ["acc", "tier"]
    missing = [n for n in names if not (path / f"{kind}_{n}.txt").exists()]
    if missing:
        raise SystemExit(f"points models missing in {path}: run python scripts/live/points_eval.py first")
    models = {n: lgb.Booster(model_file=str(path / f"{kind}_{n}.txt")) for n in names}
    s2p = path / "stage2.json"
    return models, (json.loads(s2p.read_text(encoding="utf-8")) if s2p.exists() else None)
