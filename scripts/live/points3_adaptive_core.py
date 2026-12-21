"""Adaptive guessing core: use each rejection as evidence (docs/wiki/experiments/adaptive-guessing.md).

Per prompt the kept candidates (points3_adaptive_data.py) carry base 5-group probabilities Q (OOF tier model,
rules applied), neighbour-prompt provenance M (which of the 40 neighbours list the candidate) and a unit
embedding. After every rejection an *updater* returns new P(accepted) for the remaining candidates; the tier mix
given acceptance is kept from the base model (Q[:, 1:] scaled). The planner then re-runs the points3 sequence DP
(points-expected utility, 1 safe last try, rule fix) on the updated probabilities for the tries left and submits
its first guess (model-predictive control: the DP is the optimal fixed order under the current beliefs, and with
an identity updater the policy is the fixed-order baseline up to re-planning).

Nothing here sees the evaluated prompt's tiers except `walk`-style scoring in the simulator (accept / reject and
the tier on accept, which ends the round).
"""

from __future__ import annotations

import numpy as np

import points3_core as P3

UG = np.array([0.0, 26.07947382, 60.0, 85.0, 100.0])  # score_policy 'points' per group (points2 / many)
NB = 40
FEATS = ("logit_a", "log_e", "deep_share", "base_rank", "k", "n_src", "pool_only", "src_hit_frac",
         "src_rej_mean", "fresh_w", "cos_max", "cos_mean", "sum_a_rej", "max_a_rej", "nb_top_hit")


class Prompt:
    """Kept candidates of one prompt. t: raw tier per row (-1 rejected), scoring only."""

    def __init__(self, P, ok, t, mem, emb, nbs, ug=UG):
        self.Q = P3.apply_rules(np.asarray(P, np.float64), ok)
        self.a = np.clip(self.Q[:, 1:].sum(1), 1e-6, 1 - 1e-6)
        self.e = self.Q @ ug
        self.ok, self.t = np.asarray(ok, bool), t
        self.M = ((mem[:, None] >> np.arange(NB, dtype=np.uint64)) & np.uint64(1)).astype(bool)
        self.emb = np.asarray(emb, np.float32)
        self.nbs = np.asarray(nbs, np.float32)
        self.rank = np.argsort(np.argsort(-self.e, kind="stable"), kind="stable").astype(np.float32)
        self.ug = ug


def dp_seq(a: np.ndarray, e: np.ndarray, n: int) -> list[int]:
    """Vectorised P3.dp_all(a, e, n)[n] (same order, same strict-improvement tie rule)."""
    cand = np.flatnonzero((a > 0) & (e > 0))
    if len(cand) == 0 or n <= 0:
        return []
    cand = cand[np.argsort(-e[cand], kind="stable")][:400]
    cand = cand[np.argsort(e[cand] / a[cand], kind="stable")]
    V = np.full((len(cand) + 1, n + 1), -np.inf)
    V[0, 0] = 0.0
    for j, i in enumerate(cand.tolist()):
        prev = V[j]
        new = prev.copy()
        val = e[i] + (1.0 - a[i]) * prev[:-1]
        better = val > prev[1:]
        new[1:][better] = val[better]
        new[0] = 0.0
        V[j + 1] = new
    k = n
    while k > 0 and V[-1, k] == -np.inf:
        k -= 1
    seq = []
    for j in range(len(cand), 0, -1):
        if k == 0:
            break
        if V[j, k] != V[j - 1, k]:
            seq.append(int(cand[j - 1]))
            k -= 1
    return seq


def plan(pr: Prompt, a_now: np.ndarray, used: np.ndarray, tries_left: int, safe: int = 1,
         rule_keep: np.ndarray | None = None) -> list[int]:
    """Points3 'many' order (DP + safe tail + rule fix) for the remaining tries on current beliefs."""
    allow = ~used if rule_keep is None else (~used & rule_keep)
    scale = a_now / pr.a
    e_now = pr.e * scale
    s = min(safe, tries_left - 1)
    aa, ee = np.where(allow, a_now, 0.0), np.where(allow, e_now, 0.0)
    head = dp_seq(aa, ee, tries_left - s)
    if s > 0 and allow.any():  # safe tail: never a used row (none allowed -> no tail)
        hs = set(head)
        order = np.argsort(-np.where(allow, a_now, -1.0), kind="stable")
        head = head + [j for j in order[:len(head) + s + 5].tolist() if j not in hs and not used[j]][:s]
    return head


def features(pr: Prompt, rej: list[int], cand: np.ndarray) -> np.ndarray:
    """History features for candidates `cand` given the rejected guesses `rej` (in order)."""
    n = len(cand)
    X = np.zeros((n, len(FEATS)), np.float32)
    a, e = pr.a[cand], pr.e[cand]
    Mc = pr.M[cand]
    n_src = Mc.sum(1)
    X[:, 0] = np.log(a / (1 - a))
    X[:, 1] = np.log(np.maximum(e, 1e-6))
    X[:, 2] = pr.Q[cand, 3:].sum(1) / a
    X[:, 3] = pr.rank[cand]
    X[:, 4] = len(rej)
    X[:, 5] = n_src
    X[:, 6] = n_src == 0
    if rej:
        r = pr.M[rej].sum(0).astype(np.float32)  # rejections credited to each neighbour
        hit = Mc & (r > 0)
        den = np.maximum(n_src, 1)
        X[:, 7] = hit.sum(1) / den
        X[:, 8] = (Mc * r).sum(1) / den
        w = Mc * pr.nbs
        X[:, 9] = np.where(n_src > 0, (w * (r == 0)).sum(1) / np.maximum(w.sum(1), 1e-9), 1.0)
        S = pr.emb[cand] @ pr.emb[rej].T
        X[:, 10] = S.max(1)
        X[:, 11] = S.mean(1)
        ar = pr.a[rej]
        X[:, 12] = ar.sum()
        X[:, 13] = ar.max()
        X[:, 14] = r[0]
    else:
        X[:, 9] = 1.0
    return X


# ---------------------------------------------------------------- updaters: (pr, rej, cand) -> a for cand
def upd_identity(pr, rej, cand):
    return pr.a[cand]


def make_source_factor(f: float):
    """Hand-built: a * f ** (share of the candidate's neighbour sources that supplied a rejected guess)."""
    def upd(pr, rej, cand):
        if not rej or f == 1.0:
            return pr.a[cand]
        r = pr.M[rej].any(0)
        Mc = pr.M[cand]
        share = (Mc & r).sum(1) / np.maximum(Mc.sum(1), 1)
        return pr.a[cand] * f ** share
    return upd


def make_learned(booster):
    def upd(pr, rej, cand):
        if not rej:
            return pr.a[cand]
        X = features(pr, rej, cand)
        z = booster.predict(X, raw_score=True, num_threads=1) + X[:, 0]
        return np.clip(1 / (1 + np.exp(-z)), 1e-6, 1 - 1e-6)
    return upd


def simulate(pr: Prompt, T: int, upd, safe: int = 1) -> tuple[int, int]:
    """(raw tier of the first accepted guess or -1, position 1..T or 0). Re-plans after every rejection."""
    rk = pr.ok if (not pr.ok.all() and int(pr.ok.sum()) >= T) else None
    used = np.zeros(len(pr.a), bool)
    rej: list[int] = []
    for k in range(T):
        cand = np.flatnonzero(~used)
        if len(cand) == 0:
            break
        a_now = pr.a.copy()
        a_now[cand] = upd(pr, rej, cand)
        seq = plan(pr, a_now, used, T - k, safe, rk)
        if not seq:
            break
        g = seq[0]
        if pr.t[g] >= 0:
            return int(pr.t[g]), k + 1
        used[g] = True
        rej.append(g)
    return -1, 0


def fixed(pr: Prompt, T: int, safe: int = 1) -> tuple[int, int]:
    """The fixed-order baseline (order chosen once before the round)."""
    rk = pr.ok if (not pr.ok.all() and int(pr.ok.sum()) >= T) else None
    seq = plan(pr, pr.a, np.zeros(len(pr.a), bool), T, safe, rk)
    for k, g in enumerate(seq[:T]):
        if pr.t[g] >= 0:
            return int(pr.t[g]), k + 1
    return -1, 0
