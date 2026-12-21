"""Calibrate ranker scores to 5-group probabilities, per outer fold (so the DP and the safe try can use them).

A ranker score is only comparable within a prompt, so the calibrator sees the score with its prompt context:
  cal1  small multiclass LightGBM on [score, score - prompt max, rank in prompt]
  cal2  cal1 inputs + log points2 OOF P (5 groups)
Fitted for fold j on the out-of-fold scores of the other four folds (each scored by the ranker that left its
fold out; those rankers saw fold j's labels, a second-order leak, noted in the wiki), applied to fold j.

    python scripts/experiments/ranker16/r16_calib.py name [name ...]   -> var_<name>_cal1.npz, var_<name>_cal2.npz
"""

from __future__ import annotations

import sys

import r16_common as C
import lightgbm as lgb
import numpy as np

PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.05, num_leaves=15, min_data_in_leaf=500,
              lambda_l2=5.0, max_bin=127, verbose=-1, num_threads=C.THREADS, seed=5)
ROUNDS = 200


def context(r: dict, s: np.ndarray) -> np.ndarray:
    mx = np.zeros(len(s))
    rank = np.zeros(len(s))
    ptr = r["ptr"]
    for i in range(len(ptr) - 1):
        sl = slice(ptr[i], ptr[i + 1])
        mx[sl] = s[sl].max()
        o = np.argsort(-s[sl], kind="stable")
        rk = np.empty(len(o))
        rk[o] = np.arange(1, len(o) + 1)
        rank[sl] = rk
    return np.column_stack([s, s - mx, np.log(rank)])


def calibrate(r: dict, name: str) -> None:
    s = np.load(C.OUT / f"var_{name}.npz")["s"]
    F1 = context(r, s)
    F2 = np.column_stack([F1, np.log(np.clip(r["P2"], 1e-6, 1))])
    for tag, F in (("cal1", F1), ("cal2", F2)):
        P = np.zeros((len(s), 5))
        for j in range(5):
            tr, te = r["rfold"] != j, r["rfold"] == j
            b = lgb.train(PARAMS, lgb.Dataset(F[tr], label=r["y"][tr]), ROUNDS)
            P[te] = b.predict(F[te], num_threads=C.THREADS)
        np.savez(C.OUT / f"var_{name}_{tag}.npz", P=P.astype(np.float32), s=s)
        print(f"saved var_{name}_{tag}.npz", flush=True)


def main() -> None:
    r = C.load_rows()
    for name in sys.argv[1:]:
        calibrate(r, name)


if __name__ == "__main__":
    main()
