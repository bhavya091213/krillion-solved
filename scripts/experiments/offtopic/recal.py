"""Cross-fitted topicality recalibration of P(accepted) (step 4, the learned variant of the gates).

A small LightGBM binary model re-estimates P(accepted) of a candidate from the tier model's own output plus
label-free topicality signals the tier model does not see: gap between the top-1 neighbour similarity and the
candidate's best supporting neighbour, membership in the top-1 / top-3 neighbours and the top-3 head-phrase
neighbours, number of neighbours within 0.05 of the top-1 that list it, cosine to the head phrase and to the
top-3 centroid, list-size ratio of its smallest supporting neighbour. Trained on the top-300 rows by expected
points of the prompts in the other four dev folds (labels of training folds only), applied to every row of the
held-out fold: Q[:, 1:] is rescaled so that its sum is the new P(accepted) (tier shares kept). Then the live
points3 ordering at 16 tries; game metric vs baseline.

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\recal.py   -> recal.npz, recal.json
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np

import topic_common as T

NTRAIN = 300
FEATS = ["logit_a", "deep_share", "gap", "top1", "top3", "hret3", "n_close", "cos_head", "cos_c3", "p_top1",
         "size_ratio", "n_support"]
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.9,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=3, verbose=-1)


def features(D, i, rows=None) -> np.ndarray:
    d, tp, pack = D["d"], D["tp"], D["pack"]
    s = T.rows(D, i)
    lo = s.start
    P = d["P"][s].astype(np.float64)
    r = np.arange(len(P)) if rows is None else rows
    P = P[r]
    a = np.clip(P[:, 1:].sum(1), 1e-4, 1 - 1e-4)
    nbs, nb = tp["nbs"][i], tp["nb"][i]
    mem = tp["mem"][lo + r]
    M = ((mem[:, None] >> np.arange(40, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    best = np.where(M, nbs[None, :], -1.0).max(1)
    sizes = pack["sizes"][nb].astype(np.float64)
    smin = np.where(M, sizes[None, :], np.inf).min(1)
    close = nbs >= nbs[0] - 0.05
    X = np.column_stack([
        np.log(a / (1 - a)), P[:, 3:].sum(1) / a, np.where(best > -1, nbs[0] - best, 1.0), M[:, 0], M[:, :3].any(1),
        (tp["hmem"][lo + r] & 7) > 0, (M & close[None, :]).sum(1), tp["cos_head"][lo + r].astype(np.float32),
        tp["cos_c3"][lo + r].astype(np.float32), np.full(len(r), nbs[0]),
        np.where(np.isfinite(smin), np.log10(smin / max(np.median(sizes[:3]), 1)), 9.0), M.sum(1)])
    return X.astype(np.float32)


def top_rows(P: np.ndarray, n: int) -> np.ndarray:
    e = P.astype(np.float64) @ T.UG
    return np.argsort(-e, kind="stable")[:n]


def main() -> None:
    D = T.load()
    d = D["d"]
    n, fold = len(d["p"]), d["fold"]
    tiers = np.empty((2, n), np.int8)
    imp = []
    for j in range(5):
        tr = np.flatnonzero(fold != j)
        Xs, ys = [], []
        for i in tr:
            s = T.rows(D, i)
            r = top_rows(d["P"][s], NTRAIN)
            Xs.append(features(D, i, r)); ys.append((d["t"][s][r] >= 0).astype(np.int8))
        X, y = np.vstack(Xs), np.concatenate(ys)
        bst = lgb.train(PARAMS, lgb.Dataset(X, y, feature_name=FEATS), num_boost_round=300)
        imp.append(bst.feature_importance("gain"))
        print(f"fold {j}: trained on {len(y)} rows, base rate {y.mean():.3f}", flush=True)
        for i in np.flatnonzero(fold == j):
            s = T.rows(D, i)
            P = d["P"][s].astype(np.float64)
            ok, t = d["rule_ok"][s], d["t"][s]
            tiers[0, i] = T.play_round(P, ok, t, 16)[0]
            a = np.clip(P[:, 1:].sum(1), 1e-6, None)
            a_new = bst.predict(features(D, i), num_threads=3)
            Q = P.copy()
            Q[:, 1:] *= (a_new / a)[:, None]
            Q[:, 1:] /= np.maximum(Q[:, 1:].sum(1, keepdims=True), 1.0)  # never above 1
            Q[:, 0] = 1 - Q[:, 1:].sum(1)
            tiers[1, i] = T.play_round(Q, ok, t, 16)[0]
    np.savez(T.OUT / "recal.npz", tiers=tiers)
    imp = np.mean(imp, 0)
    print("gain:", {f: round(float(v / imp.sum()), 3) for f, v in sorted(zip(FEATS, imp), key=lambda x: -x[1])})
    U = T.units(tiers)
    pl, cats = D["pools"], D["cats"]
    is_type = cats == "type"
    rep = {}
    for scope in ("all", "type"):
        u = U[1].copy()
        if scope == "type":
            u[~is_type] = U[0][~is_type]
        r = T.game_metrics(u, pl["clean"], U[0])
        tm = is_type & (pl["clean"] > 0)
        r["type_pts"], r["type_none"] = float(5 * u[tm].mean()), float(np.mean(u[tm] == 0))
        tot, tot0 = 5 * u[pl["games"]].sum(1), 5 * U[0][pl["games"]].sum(1)
        r["games"] = dict(p500=float(np.mean(tot >= 500)), p500_base=float(np.mean(tot0 >= 500)),
                          dmean=float(tot.mean() - tot0.mean()), dmean_se=float(np.std(tot - tot0) / np.sqrt(len(tot))))
        rep[scope] = r
        print(f"recal scope {scope}: P500 {100 * r['p500']:.1f} d {100 * r['d']:+.1f}+-{100 * r['d_se']:.1f} "
              f"mean {r['mean']:.1f} dmean {r['dmean']:+.1f}+-{r['dmean_se']:.1f} none {r['none']:.3f} "
              f"dnone {r['dnone']:+.3f} type pts {r['type_pts']:.1f} none {r['type_none']:.2f} games {r['games']}",
              flush=True)
    base = T.game_metrics(U[0], pl["clean"])
    print(f"baseline P500 {100 * base['p500']:.1f} mean {base['mean']:.1f} none {base['none']:.3f}")
    rep["baseline"], rep["gain"] = base, {f: float(v / imp.sum()) for f, v in zip(FEATS, imp)}
    (T.OUT / "recal.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
