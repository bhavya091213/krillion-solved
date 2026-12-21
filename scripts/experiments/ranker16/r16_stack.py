"""Stacked second stage: [30 features + first-stage 5-group P] -> tier model on each prompt's top 300 rows.

Nesting (no label leak into the stacker's inputs): for outer test fold j, a training row of fold k != j gets
its first-stage P from a points2-recipe multi5 trained on train.npz without folds j and k (20 models,
`nested`); the test rows of fold j use the usual points2 fold model (all.npz P, trained without fold j).
The top-300 training region is chosen with the same nested P.

    python scripts/experiments/ranker16/r16_stack.py nested        -> nested.npz (20 fits, ~15 min)
    python scripts/experiments/ranker16/r16_stack.py stack_mc stack_lr
"""

from __future__ import annotations

import sys
import time

import r16_common as C
import r16_models as RM
import lightgbm as lgb
import numpy as np

import points_model as PM

RM.SPECS.update({
    "stack_mc": ("multiclass", "top300", None, None, 400, {}),
    "stack_lr": ("lambdarank", "top300", RM.G_A, 16, 400, {}),
    "stack_lr_all": ("lambdarank", "all", RM.G_A, 16, 400, {}),
})


def nested() -> None:
    t0 = time.time()
    r = C.load_rows()
    tr = np.load(C.ROOT / "data" / "live" / "points" / "train.npz")
    X, y, w, fold = tr["X"], tr["y"], tr["w"], tr["fold"]
    params = dict(PM.BASE, objective="multiclass", num_class=5, num_threads=C.THREADS)
    Pn = np.zeros((5, len(r["y"]), 5), np.float16)
    for j in range(5):
        for k in range(5):
            if k == j:
                continue
            m = (fold != j) & (fold != k)
            b = lgb.train(params, lgb.Dataset(X[m], label=y[m], weight=w[m]), PM.ROUNDS)
            te = r["rfold"] == k
            Pn[j, te] = b.predict(r["X"][te], num_threads=C.THREADS)
            print(f"nested j{j} k{k}: {time.time() - t0:.0f}s", flush=True)
    np.savez(C.OUT / "nested.npz", Pn=Pn)


def stack(names: list[str]) -> None:
    r = C.load_rows()
    Pn = np.load(C.OUT / "nested.npz")["Pn"]
    te_all = r["rfold"]

    def first_stage(j: int) -> np.ndarray:
        P = np.where((te_all == j)[:, None], r["P2"], Pn[j].astype(np.float32))
        return P

    def X_of(j: int) -> np.ndarray:
        return np.column_stack([r["X"], np.log(np.clip(first_stage(j), 1e-6, 1))]).astype(np.float32)

    for name in names:
        spec = RM.SPECS[name]
        if spec[1] == "top300":  # region from the fold's own first-stage P (nested for training rows)
            masks = [C.top_mask(r, C.ev_points(first_stage(j), r["ok"]), 300) for j in range(5)]
            run_stack(name, r, X_of, masks)
        else:
            run_stack(name, r, X_of, None)


def run_stack(name: str, r: dict, X_of, masks) -> None:
    spec = RM.SPECS[name]
    s = np.zeros(len(r["y"]))
    P = r["P2"].astype(np.float64).copy() if spec[0] == "multiclass" else None
    t0 = time.time()
    for j in range(5):
        region = masks[j] if masks is not None else np.ones(len(s), bool)
        Xj = X_of(j)
        train = region & (r["rfold"] != j)
        b = RM.fit_fold(r, Xj, spec, train, j)
        b.save_model(str(C.OUT / "folds" / f"{name}_f{j}.txt"))
        te = r["rfold"] == j
        pr = b.predict(Xj[te], num_threads=C.THREADS)
        if pr.ndim == 2:
            Pf = P[te]
            Pf[region[te]] = pr[region[te]]
            P[te] = Pf
            s[te] = C.ev_points(Pf, r["ok"][te])
        else:
            s[te] = pr
        print(f"  {name} fold {j}: {train.sum()} rows {time.time() - t0:.0f}s", flush=True)
    out = dict(s=s) if P is None else dict(s=s, P=P.astype(np.float32))
    np.savez(C.OUT / f"var_{name}.npz", **out)


if __name__ == "__main__":
    args = sys.argv[1:]
    nested() if args == ["nested"] else stack(args)
