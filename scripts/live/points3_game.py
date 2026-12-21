"""Game-level arithmetic for the 500 target: round-score pmfs, 7-round convolution, game DP tables.

Scores are kept in units of 5 points (0, 10, 15, 30, 60, 85, 100 -> 0, 2, 3, 6, 12, 17, 20); a 7-round game
reaches at most 140 units; the target 500 = 100 units.
"""

from __future__ import annotations

import numpy as np

ROUNDS = 7
TARGET = 100  # units of 5 points
MAXS = 20 * ROUNDS
UNIT = np.array([2, 3, 6, 12, 17, 20])  # raw tier 0..5


def units(tiers: np.ndarray) -> np.ndarray:
    """Raw tier (-1 none) -> score units."""
    tiers = np.asarray(tiers)
    return np.where(tiers >= 0, UNIT[np.clip(tiers, 0, 5)], 0)


def pmf(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted distribution of round score units (length 21)."""
    p = np.bincount(u, weights=w, minlength=21)[:21]
    return p / p.sum()


def game_dist(p: np.ndarray, rounds: int = ROUNDS) -> np.ndarray:
    d = np.array([1.0])
    for _ in range(rounds):
        d = np.convolve(d, p)
    return d


def summary(d: np.ndarray) -> dict:
    s = np.arange(len(d)) * 5
    c = np.cumsum(d)
    return dict(p500=float(d[TARGET:].sum()), mean=float((s * d).sum()), median=float(s[np.searchsorted(c, 0.5)]))


def table(pmfs: np.ndarray, bin_prob: np.ndarray | None = None) -> np.ndarray:
    """Game DP. pmfs[b, k, x] = P(score x | prompt bin b, level k); bin_prob[b] = P(bin b).

    Returns choice[r, s, b]: the level maximising P(final >= TARGET) with r rounds left (1..7) and s banked units,
    when the round's prompt falls in bin b (bins are observed before guessing)."""
    if pmfs.ndim == 2:
        pmfs = pmfs[None]
    nb, nk, _ = pmfs.shape
    bin_prob = np.ones(nb) / nb if bin_prob is None else bin_prob
    V = (np.arange(MAXS + 21) >= TARGET).astype(float)  # V_0 over states (padded)
    choice = np.zeros((ROUNDS + 1, MAXS + 1, nb), np.int64)
    for r in range(1, ROUNDS + 1):
        Vn = np.zeros_like(V)
        for s in range(MAXS + 1):
            nxt = V[s:s + 21]
            q = pmfs @ nxt  # (nb, nk)
            choice[r, s] = q.argmax(1)
            Vn[s] = float(bin_prob @ q.max(1))
        Vn[MAXS + 1:] = 1.0
        V = Vn
    return choice


def play(score_units: np.ndarray, w: np.ndarray, pick) -> np.ndarray:
    """Exact final-total distribution when each round draws a prompt i with probability w_i and plays level
    pick(r, s)[i] (an int array over prompts). score_units[k, i] = units prompt i scores at level k."""
    w = w / w.sum()
    n = score_units.shape[1]
    idx = np.arange(n)
    d = np.zeros(MAXS + 1)
    d[0] = 1.0
    for r in range(ROUNDS, 0, -1):
        nd = np.zeros_like(d)
        for s in np.flatnonzero(d > 0):
            x = score_units[pick(r, s), idx]
            nd += d[s] * np.bincount(s + x, weights=w, minlength=MAXS + 1)[:MAXS + 1]
        d = nd
    return d
