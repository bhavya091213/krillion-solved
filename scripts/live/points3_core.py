"""points3 core: guess sequences aimed at a game total of 500+ (7 rounds), no language model.

A round's guess list is
  1. the first n - n_safe guesses: the sequence DP (points2_eval.dp logic) under a *target utility* per tier group
     [rejected, common, rare, deep, Krillion]; a utility that values common answers near 0 puts long shots
     with a high P(deep or better | accepted) first;
  2. the last n_safe guesses: the highest-P(accepted) candidates not yet used (the "safe" fallback).
The live policy picks (utility, n_safe) per round from a small menu by a game-level table (points3_policy.py).

Shared by points3_eval.py (fold-honest evaluation) and points3_policy.py (live play).
"""

from __future__ import annotations

import numpy as np

RULE_FACTOR = 0.02  # same as points2
POINTS = np.array([10, 15, 30, 60, 85, 100])


def apply_rules(P: np.ndarray, ok: np.ndarray | None) -> np.ndarray:
    if ok is None or ok.all():
        return P
    Q = P.astype(np.float64).copy()
    Q[:, 1:] *= np.where(ok, 1.0, RULE_FACTOR)[:, None]
    Q[:, 0] = 1 - Q[:, 1:].sum(1)
    return Q


def dp_all(a: np.ndarray, e: np.ndarray, n: int, prefilter: int = 400) -> list[list[int]]:
    """Best ordered k-sequence for every k <= n under sum_i prod_{j<i}(1 - a_j) e_i (independence).

    Same algorithm as points2_eval.dp (prefilter by e, sort by e / a, knapsack-style DP), returning seq[k]."""
    cand = np.argsort(-e, kind="stable")[:prefilter]
    cand = cand[(a[cand] > 0) & (e[cand] > 0)]
    cand = cand[np.argsort(e[cand] / a[cand], kind="stable")]
    best, seq = [0.0] + [-np.inf] * n, [[] for _ in range(n + 1)]
    for i in cand.tolist():
        ei, si = float(e[i]), 1.0 - float(a[i])
        for k in range(n, 0, -1):
            if best[k - 1] == -np.inf:
                continue
            val = ei + si * best[k - 1]
            if val > best[k]:
                best[k], seq[k] = val, [i] + seq[k - 1]
    for k in range(1, n + 1):  # fewer useful candidates than k: keep the longest found
        if best[k] == -np.inf:
            seq[k] = seq[k - 1]
    return seq


def with_safe(seq: list[int], a: np.ndarray, n_safe: int) -> list[int]:
    if n_safe <= 0:
        return list(seq)
    used = set(seq)
    extra = [j for j in np.argsort(-a, kind="stable")[:len(seq) + n_safe + 5].tolist() if j not in used]
    return list(seq) + extra[:n_safe]


def sequence(P: np.ndarray, ok: np.ndarray | None, u: np.ndarray, tries: int, n_safe: int) -> list[int]:
    """Guess order (row indices) for one round."""
    Q = apply_rules(P, ok)
    a, e = Q[:, 1:].sum(1), Q @ np.asarray(u, np.float64)
    n_safe = min(n_safe, tries - 1)
    return with_safe(dp_all(a, e, tries - n_safe)[tries - n_safe], a, n_safe)


def walk(t: np.ndarray, seq: list[int], tries: int) -> int:
    """Raw tier (0..5) of the first accepted guess, -1 if none (t = raw tier per row, -1 rejected)."""
    for i in seq[:tries]:
        if t[i] >= 0:
            return int(t[i])
    return -1


def points(tier: int) -> int:
    return 0 if tier < 0 else int(POINTS[tier])
