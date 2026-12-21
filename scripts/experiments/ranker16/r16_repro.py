"""Step 1: reproduce the points2 fold models (multi5) in new code and check they match.

Same training rows (data/live/points/train.npz: per prompt all accepted rows up to 600 + 1,200 rejected, with
composition weights), same features, same dev folds, same parameters (points_model.BASE, 200 rounds), only the
thread count is 3 instead of 4. Each fold model scores the ranker16 rows of its left-out fold.

    python scripts/experiments/ranker16/r16_repro.py   -> data/experiments/ranker16/var_repro.npz, folds/repro_f<j>.txt
"""

from __future__ import annotations

import time

import r16_common as C  # noqa: F401  (sets sys.path and thread env first)
import lightgbm as lgb
import numpy as np

import points_model as PM


def main() -> None:
    t0 = time.time()
    r = C.load_rows()
    tr = np.load(C.ROOT / "data" / "live" / "points" / "train.npz")
    X, y, w, fold = tr["X"], tr["y"], tr["w"], tr["fold"]
    params = dict(PM.BASE, objective="multiclass", num_class=5, num_threads=C.THREADS)
    (C.OUT / "folds").mkdir(parents=True, exist_ok=True)
    P = np.zeros((len(r["y"]), 5), np.float32)
    for j in range(5):
        m = fold != j
        b = lgb.train(params, lgb.Dataset(X[m], label=y[m], weight=w[m]), PM.ROUNDS)
        b.save_model(str(C.OUT / "folds" / f"repro_f{j}.txt"))
        te = r["rfold"] == j
        P[te] = b.predict(r["X"][te], num_threads=C.THREADS)
        print(f"fold {j}: {m.sum()} train rows, {time.time() - t0:.0f}s", flush=True)
    np.savez(C.OUT / "var_repro.npz", P=P)
    diff = np.abs(P - r["P2"])
    print(f"max |P - P2| {diff.max():.4f}, mean {diff.mean():.6f} (P2 is float16)")


if __name__ == "__main__":
    main()
