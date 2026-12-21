"""Fold-honest game-level evaluation of round policies for the 500 target (points3).

Input: data/live/points3/all.npz (points3_extend.py: out-of-fold 5-group probabilities for all 1,274 dev prompts).
Step 1 (outcomes): for every prompt, utility in the grid, number of safe tries and try limit, the raw tier the
round ends on (scored against the true list; tiers are used only here). Cached in outcomes.npz.
Step 2 (report, points3_report.py): game metrics on three pools.

    python scripts/live/points3_eval.py      -> data/live/points3/outcomes.npz
"""

from __future__ import annotations

import time

import numpy as np

import config as K
import points3_core as P3
import score_policy as SP

OUT = K.LIVE / "points3"
TRIES = (6, 8, 10)
SAFE = (0, 1, 2, 3)
UG_POINTS = SP.group_utility(SP.UTILITIES["points"])  # [0, 26.1, 60, 85, 100]
C_GRID, R_GRID, K_GRID = (0.0, 8.0, UG_POINTS[1]), (15.0, 35.0, 60.0), (85.0, 100.0)


def utilities() -> list[np.ndarray]:
    return [np.array([0.0, c, r, 85.0, k]) for c in C_GRID for r in R_GRID for k in K_GRID]


def load() -> dict:
    return dict(np.load(OUT / "all.npz"))


def prompt_rows(d: dict, i: int):
    s = slice(d["ptr"][i], d["ptr"][i + 1])
    return d["P"][s].astype(np.float64), d["t"][s], d["rule_ok"][s]


def outcomes(d: dict) -> dict:
    U = utilities()
    n = len(d["p"])
    tiers = np.full((len(U), len(SAFE), len(TRIES), n), -1, np.int8)
    v1 = np.full((len(TRIES), n), -1, np.int8)
    oracle = np.full(n, -1, np.int8)
    oracle400 = np.full(n, -1, np.int8)
    z = np.zeros(n)
    t0 = time.time()
    for i in range(n):
        P, t, ok = prompt_rows(d, i)
        Q = P3.apply_rules(P, ok)
        a = Q[:, 1:].sum(1)
        oracle[i] = t.max()
        top = np.argsort(-(Q @ UG_POINTS), kind="stable")[:400]
        oracle400[i] = t[top].max()
        z[i] = 1 - np.prod(1 - np.sort(a)[::-1][:6])
        for ui, u in enumerate(U):
            seqs = P3.dp_all(a, Q @ u, max(TRIES))
            for si, s in enumerate(SAFE):
                for ti, T in enumerate(TRIES):
                    tiers[ui, si, ti, i] = P3.walk(t, P3.with_safe(seqs[T - s], a, s), T)
        a0 = P[:, 1:].sum(1)
        seqs = P3.dp_all(a0, P @ UG_POINTS, max(TRIES))
        for ti, T in enumerate(TRIES):
            v1[ti, i] = P3.walk(t, seqs[T], T)
        if i % 100 == 0:
            print(f"  {i}/{n} {time.time() - t0:.0f}s", flush=True)
    return dict(tiers=tiers, v1=v1, oracle=oracle, oracle400=oracle400, z=z, U=np.array(U))


def main() -> None:
    d = load()
    o = outcomes(d)
    np.savez(OUT / "outcomes.npz", **o, p=d["p"], fold=d["fold"], leaky=d["leaky"])
    print("saved outcomes.npz")


if __name__ == "__main__":
    main()
