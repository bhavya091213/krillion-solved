"""Target variants for the points2 policy ("score shifting"), and the (a, e) view the sequence DP needs.

Every variant is a LightGBM on the same rows / features / weights as points_model.py (flat):
  multi5      the 5-class flat model (= points policy; oof reused from data/live/points/oof_flat.npy)
  multi5_w    5-class with accepted-group weights sqrt-balanced (rare groups up, common down)
  m4_rc       4 classes, rare merged into common   (rejected / common+rare / deep / Krillion)
  m4_kd       4 classes, Krillion merged into deep (rejected / common / rare / deep+Krillion)
  xent_u1     cross-entropy regression on utility 0 / .15 / .6 / .85 / 1 per group
  xent_u2     same, flat top: 0 / .15 / .6 / .85 / .85
  bin_acc     binary accepted
  bin_deep    binary deep cut or better (all rows)
A policy needs, per candidate, a = P(accepted) and e = expected utility (any units); `ae()` builds
them for each combination evaluated in points2_eval.py.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np

import config as K
import points_model as PM

MODEL_DIR = K.ROOT / "data" / "models" / "points2"
U1 = np.array([0.0, 0.15, 0.6, 0.85, 1.0])
U2 = np.array([0.0, 0.15, 0.6, 0.85, 0.85])
SPECS = {
    "multi5": ("multiclass", 5), "multi5_w": ("multiclass", 5), "m4_rc": ("multiclass", 4), "m4_kd": ("multiclass", 4),
    "xent_u1": ("cross_entropy", None), "xent_u2": ("cross_entropy", None),
    "bin_acc": ("binary", None), "bin_deep": ("binary", None),
}


def target(name: str, y: np.ndarray) -> np.ndarray:
    if name == "m4_rc":
        return np.array([0, 1, 1, 2, 3])[y]
    if name == "m4_kd":
        return np.array([0, 1, 2, 3, 3])[y]
    if name == "xent_u1":
        return U1[y]
    if name == "xent_u2":
        return U2[y]
    if name == "bin_acc":
        return (y > 0).astype(np.float32)
    if name == "bin_deep":
        return (y >= 3).astype(np.float32)
    return y


def weights(name: str, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    if name != "multi5_w":
        return w
    tot = np.bincount(y, weights=w, minlength=5)
    acc = tot[1:].sum()
    mult = np.ones(5)
    mult[1:] = np.sqrt(acc / 4 / tot[1:])  # sqrt of inverse share among accepted groups
    mult[1:] *= acc / (tot[1:] * mult[1:]).sum()  # keep total accepted weight unchanged
    return w * mult[y]


def fit(name: str, X, y, w) -> lgb.Booster:
    objective, ncls = SPECS[name]
    params = dict(PM.BASE, objective=objective)
    if ncls:
        params["num_class"] = ncls
    return lgb.train(params, lgb.Dataset(X, label=target(name, y), weight=weights(name, y, w)), PM.ROUNDS)


def predict(booster: lgb.Booster, X) -> np.ndarray:
    return booster.predict(X, num_threads=K.THREADS)


def group_mix(y: np.ndarray, w: np.ndarray, groups: list[int], value: np.ndarray) -> float:
    """Weighted mean value of the listed groups in the training rows."""
    tot = np.bincount(y, weights=w, minlength=5)[groups]
    return float((tot * value[groups]).sum() / tot.sum())


def save_meta(meta: dict) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
