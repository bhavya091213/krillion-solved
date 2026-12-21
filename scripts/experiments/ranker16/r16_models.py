"""Fold-honest alternative tier models on the ranker16 rows (same 30 features, same dev folds).

Each variant is trained per outer dev fold j on the rows of the other four folds and scores fold j's rows.
Saved: data/experiments/ranker16/var_<name>.npz with s (order score per row) and, when the model gives
probabilities, P (5 groups). Rows: r16_common (binfeat set, ~430 per prompt); "top300" = each prompt's top 300
rows by points2 OOF points-expected value (rules applied), the region where the ordering is decided.

    python scripts/experiments/ranker16/r16_models.py name [name ...]
"""

from __future__ import annotations

import sys
import time

import r16_common as C
import lightgbm as lgb
import numpy as np

BASE = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=5.0, max_bin=63, verbose=-1, num_threads=C.THREADS, seed=17)
G_A = [0, 0, 1, 3, 4]
G_B = [0, 0, 1, 3, 3]
G_C = [0, 0, 0.3, 3, 4]
G_N = [0, -0.5, 1, 3, 4]  # accepted common slightly negative: it ends the round early
# name: (objective, train rows, label gains / None, truncation, rounds, extra params)
SPECS = {
    "lr_a16": ("lambdarank", "all", G_A, 16, 400, {}),
    "lr_a50": ("lambdarank", "all", G_A, 50, 400, {}),
    "lr_b16": ("lambdarank", "all", G_B, 16, 400, {}),
    "lr_c16": ("lambdarank", "all", G_C, 16, 400, {}),
    "lr_n16": ("lambdarank", "all", G_N, 16, 400, {}),
    "lr_n50": ("lambdarank", "all", G_N, 50, 400, {}),
    "lr_a16_t300": ("lambdarank", "top300", G_A, 16, 400, {}),
    "xe_a": ("rank_xendcg", "all", G_A, None, 400, {}),
    "bin_deep": ("binary_deep", "all", None, None, 400, {}),
    "bin_low": ("binary_low", "all", None, None, 400, {}),
    "ms300": ("multiclass", "top300", None, None, 400, {}),
    "ms300_big": ("multiclass", "top300", None, None, 800, dict(num_leaves=63, min_data_in_leaf=100,
                                                               learning_rate=0.03)),
    "msall": ("multiclass", "all", None, None, 400, {}),
    "msall_big": ("multiclass", "all", None, None, 800, dict(num_leaves=63, min_data_in_leaf=100,
                                                            learning_rate=0.03)),
    "msall_small": ("multiclass", "all", None, None, 300, dict(num_leaves=15, min_data_in_leaf=500)),
    "ms300_es": ("multiclass", "top300", None, None, 2500, dict(num_leaves=63, min_data_in_leaf=100,
                                                               learning_rate=0.03, es=1)),
    "msall_es": ("multiclass", "all", None, None, 2500, dict(num_leaves=63, min_data_in_leaf=100,
                                                            learning_rate=0.03, es=1)),
}


def rows_mask(r: dict, kind: str) -> np.ndarray:
    if kind == "all":
        return np.ones(len(r["y"]), bool)
    return C.top_mask(r, C.ev_points(r["P2"], r["ok"]), 300)


def params_for(spec) -> tuple[dict, callable]:
    obj, _, gains, trunc, _, extra = spec
    p = dict(BASE, **extra)
    if obj in ("lambdarank", "rank_xendcg"):
        p.update(objective=obj, label_gain=gains)
        if trunc:
            p["lambdarank_truncation_level"] = trunc
        return p, lambda y: y.astype(np.int32)
    if obj == "binary_deep":
        return dict(p, objective="binary"), lambda y: (y >= 3).astype(np.float32)
    if obj == "binary_low":
        return dict(p, objective="binary"), lambda y: np.isin(y, (1, 2)).astype(np.float32)
    return dict(p, objective="multiclass", num_class=5), lambda y: y


def _dataset(r: dict, X: np.ndarray, spec, mask: np.ndarray, lab) -> lgb.Dataset:
    ds = lgb.Dataset(X[mask], label=lab(r["y"][mask]), free_raw_data=False)
    if spec[0] in ("lambdarank", "rank_xendcg"):
        ds.set_group(C.groups_of(r, mask))
    return ds


def fit_fold(r: dict, X: np.ndarray, spec, train: np.ndarray, j: int | None = None):
    """Fixed rounds; with extra {"es": 1}: rounds chosen by early stopping on an inner fold ((j + 1) % 5,
    never the test fold), then refit on all training folds with 1.2x the best round count."""
    params, lab = params_for(spec)
    params = {k: v for k, v in params.items() if k != "es"}
    rounds = spec[4]
    if spec[5].get("es") and j is not None:
        v = (j + 1) % 5
        inner, val = train & (r["rfold"] != v), train & (r["rfold"] == v)
        b = lgb.train(params, _dataset(r, X, spec, inner, lab), rounds,
                      valid_sets=[_dataset(r, X, spec, val, lab)], callbacks=[lgb.early_stopping(50, verbose=False)])
        rounds = max(50, int(1.2 * b.best_iteration))
        print(f"    inner fold {v}: best round {b.best_iteration}, refit {rounds}", flush=True)
    return lgb.train(params, _dataset(r, X, spec, train, lab), rounds)


def run(name: str, r: dict, X: np.ndarray | None = None, Pin: np.ndarray | None = None) -> dict:
    """OOF scores for one variant. Pin = rows' first-stage P to keep outside the trained region (top300)."""
    spec = SPECS[name]
    X = r["X"] if X is None else X
    region = rows_mask(r, spec[1])
    s = np.zeros(len(r["y"]))
    P = None
    t0 = time.time()
    for j in range(5):
        train = region & (r["rfold"] != j)
        Xj = X(j) if callable(X) else X  # stacking: fold-specific first-stage inputs
        b = fit_fold(r, Xj, spec, train, j)
        b.save_model(str(C.OUT / "folds" / f"{name}_f{j}.txt"))
        te = r["rfold"] == j
        pr = b.predict(Xj[te], num_threads=C.THREADS)
        if pr.ndim == 2:
            if P is None:
                P = (r["P2"] if Pin is None else Pin).astype(np.float64).copy()
            keep = region[te]
            Pf = P[te]
            Pf[keep] = pr[keep]
            P[te] = Pf
            s[te] = C.ev_points(Pf, r["ok"][te])
        else:
            s[te] = pr
        print(f"  {name} fold {j}: {train.sum()} rows {time.time() - t0:.0f}s", flush=True)
    out = dict(s=s) if P is None else dict(s=s, P=P.astype(np.float32))
    np.savez(C.OUT / f"var_{name}.npz", **out)
    return out


def combine_binary(r: dict) -> None:
    """bin_deep + bin_low -> 5-group P (splits within deep / low groups by points2's ratios)."""
    pd_ = np.load(C.OUT / "var_bin_deep.npz")["s"]
    pl = np.load(C.OUT / "var_bin_low.npz")["s"]
    tot = np.maximum(pd_ + pl, 1.0)
    pd_, pl = pd_ / tot, pl / tot
    P2 = r["P2"].astype(np.float64)
    low = np.maximum(P2[:, 1] + P2[:, 2], 1e-9)
    deep = np.maximum(P2[:, 3] + P2[:, 4], 1e-9)
    P = np.column_stack([1 - pd_ - pl, pl * P2[:, 1] / low, pl * P2[:, 2] / low,
                         pd_ * P2[:, 3] / deep, pd_ * P2[:, 4] / deep])
    np.savez(C.OUT / "var_bin_combo.npz", P=P.astype(np.float32), s=C.ev_points(P, r["ok"]))
    print("saved var_bin_combo.npz")


def main() -> None:
    (C.OUT / "folds").mkdir(parents=True, exist_ok=True)
    r = C.load_rows()
    for name in sys.argv[1:]:
        if name == "bin_combo":
            combine_binary(r)
        else:
            run(name, r)


if __name__ == "__main__":
    main()
