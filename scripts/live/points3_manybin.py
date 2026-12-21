"""Dedicated binary model "accepted AND common / rare" vs "deep+ or rejected" for ordering the early tries.

Rows: the top candidates per dev prompt (binfeat.npz, points3_binfeat.py: union of the top 300 by P(accepted),
P(deep+) and points-expected value). Features: the 30 points features plus the out-of-fold 5-class P (stacking;
each training row's P comes from a model that left that row's fold out). LightGBM binary, trained per dev fold j
on the other four folds' rows and applied to fold j (fold-honest). Labels use true tiers (training only).

Comparison on the same candidate rows (rule fix applied): the "odds" ordering
log P(deep+) - beta * log(low) with low = 5-class P(common or rare) vs low = binary model b; beta and the
number of safe tries chosen by cross-fitting over folds on P500 (points3_manyrep.cv_pick).

    python scripts/live/points3_manybin.py   -> data/live/points3/manybin.json
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np

import config as K
import history as H
import points3_core as P3
import points3_game as G
import points3_many as PM
import points3_many_core as M
import points3_manyrep as MR
import points3_report as R

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=K.THREADS, seed=7)
ROUNDS = 400
BETAS = (0.5, 1.0, 2.0)
SAFE = (0, 1, 2)
AUC_TOP = (15, 60)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    o = np.argsort(s, kind="stable")
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def train_oof(X, y, fold_row) -> np.ndarray:
    b = np.zeros(len(y))
    for j in range(5):
        tr = fold_row != j
        bst = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr].astype(np.float32)), ROUNDS)
        b[~tr] = bst.predict(X[~tr], num_threads=K.THREADS)
        print(f"  fold {j}: train {tr.sum()} rows, {100 * y[tr].mean():.1f}% low-accepted", flush=True)
    return b


def ordering(Q, low, beta, n, keep):
    key = np.log(Q[:, 3:].sum(1) + M.EPS_DEEP) - beta * np.log(low + M.EPS_LOW)
    if keep is not None:
        key = np.where(keep, key, -np.inf)
    return np.argsort(-key, kind="stable")[:n].tolist()


def main() -> None:
    d = dict(np.load(PM.OUT / "all.npz"))
    f = np.load(PM.OUT / "binfeat.npz")
    X0, row, pi = f["X"], f["row"], f["pi"]
    gidx = d["ptr"][pi] + row
    Pr = d["P"][gidx].astype(np.float32)
    t = d["t"][gidx]
    X = np.hstack([X0, Pr])
    y = (t >= 0) & (t <= 3)
    fold_row = d["fold"][pi]
    b = train_oof(X, y, fold_row)
    leaky = d["leaky"]
    n = len(d["p"])
    tries = PM.TRIES
    cfg = [(src, beta, s) for src in ("5class", "binary") for beta in BETAS for s in SAFE]
    tiers = np.full((len(cfg), len(tries), n), -1, np.int8)
    aucs = {k: {"5class": [], "binary": [], "y": []} for k in AUC_TOP}
    starts = np.r_[0, np.flatnonzero(np.diff(pi)) + 1, len(pi)]
    for a0, a1 in zip(starts[:-1], starts[1:]):
        i = int(pi[a0])
        P = d["P"][gidx[a0:a1]].astype(np.float64)
        ok = d["rule_ok"][gidx[a0:a1]]
        Q = P3.apply_rules(P, ok)
        tt, a = t[a0:a1], Q[:, 1:].sum(1)
        lows = {"5class": Q[:, 1] + Q[:, 2], "binary": b[a0:a1] * np.where(ok, 1.0, P3.RULE_FACTOR)}
        for ci, (src, beta, s) in enumerate(cfg):
            for ti, T in enumerate(tries):
                keep = M.rule_keep(ok, T)
                seq = M._tail(ordering(Q, lows[src], beta, T, keep), a, T, min(s, T - 1), keep)
                tiers[ci, ti, i] = P3.walk(tt, seq, T)
                if not leaky[i] and src == "5class" and beta == 1.0 and s == 0 and T in AUC_TOP:
                    aucs[T]["y"] += y[a0:a1][seq].tolist()
                    for k in ("5class", "binary"):
                        aucs[T][k] += lows[k][seq].tolist()
    out = {"auc_low_on_top_guesses_clean": {}}
    for T, v in aucs.items():
        yy = np.array(v["y"], bool)
        out["auc_low_on_top_guesses_clean"][f"top{T}"] = dict(
            n=len(yy), low_share=float(yy.mean()), auc_5class=auc(yy, np.array(v["5class"])),
            auc_binary=auc(yy, np.array(v["binary"])))
    print(out, flush=True)
    pl = R.pools(dict(p=d["p"], leaky=leaky), H.load())
    names = [f"{src} b{beta:g} s{s}" for src, beta, s in cfg]
    for ti, T in enumerate(tries):
        U = G.units(tiers[:, ti, :])
        for pool in ("clean", "eval300"):
            w, strat = pl[pool], (pl["strat"] if pool == "eval300" else None)
            res = {}
            for src in ("5class", "binary"):
                cand = [k for k, nm in enumerate(names) if nm.startswith(src)]
                pk = MR.cv_pick(U, cand, w, d["fold"])
                res[src] = MR.metrics(U[pk, np.arange(n)], w, strat)
            bd = res["binary"].pop("boot") - res["5class"].pop("boot")
            r = dict(res, d_binary_minus_5class=res["binary"]["p500"] - res["5class"]["p500"], d_se=float(bd.std()))
            out[f"T{T}/{pool}"] = r
            print(f"T{T:<2d} {pool:7s} 5class P500 {100 * r['5class']['p500']:5.1f} mean {r['5class']['mean']:4.0f} "
                  f"| binary P500 {100 * r['binary']['p500']:5.1f} mean {r['binary']['mean']:4.0f} "
                  f"| d {100 * r['d_binary_minus_5class']:+5.1f}+-{100 * r['d_se']:3.1f} "
                  f"| deep {100 * r['5class']['deep']:4.1f}/{100 * r['binary']['deep']:4.1f} "
                  f"com {100 * r['5class']['common']:4.1f}/{100 * r['binary']['common']:4.1f}", flush=True)
    (PM.OUT / "manybin.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
