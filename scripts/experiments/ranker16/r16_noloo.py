"""Leak check: refit points2 and the best hard-row model WITHOUT the leave-one-out count features.

n_common / n_rare / n_deep / n_kr / share_common / share_kr (global tier counts of the answer minus the own
prompt's label) and log_np (prompts accepting the answer minus the own prompt) are leave-one-out target
encodings: within one answer the value is exactly 1 lower when the row is a positive, and answer-level
features (zipf, pv0-3, lengths) identify the answer, so a high-capacity model can decode the label. In live
play the new prompt is never in the counts, so that signal does not exist there.

    python scripts/experiments/ranker16/r16_noloo.py   -> var_p2_noloo.npz, var_msall_big_noloo.npz
"""

from __future__ import annotations

import time

import r16_common as C
import r16_models as RM
import lightgbm as lgb
import numpy as np

import points_model as PM

LOO_COLS = [6, 12, 13, 14, 15, 16, 17]


def keep_cols(n: int) -> np.ndarray:
    return np.array([k for k in range(n) if k not in LOO_COLS])


def points2_noloo(r: dict) -> None:
    tr = np.load(C.ROOT / "data" / "live" / "points" / "train.npz")
    kc = keep_cols(tr["X"].shape[1])
    X, y, w, fold = tr["X"][:, kc], tr["y"], tr["w"], tr["fold"]
    params = dict(PM.BASE, objective="multiclass", num_class=5, num_threads=C.THREADS)
    P = np.zeros((len(r["y"]), 5), np.float32)
    t0 = time.time()
    for j in range(5):
        m = fold != j
        b = lgb.train(params, lgb.Dataset(X[m], label=y[m], weight=w[m]), PM.ROUNDS)
        te = r["rfold"] == j
        P[te] = b.predict(r["X"][te][:, kc], num_threads=C.THREADS)
        print(f"p2_noloo fold {j} {time.time() - t0:.0f}s", flush=True)
    np.savez(C.OUT / "var_p2_noloo.npz", P=P, s=C.ev_points(P, r["ok"]))


def main() -> None:
    r = C.load_rows()
    points2_noloo(r)
    RM.SPECS["msall_big_noloo"] = RM.SPECS["msall_big"]
    RM.run("msall_big_noloo", r, X=r["X"][:, keep_cols(r["X"].shape[1])])


if __name__ == "__main__":
    main()
