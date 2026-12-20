"""Graded labels, negative sampling and per-prompt weighting (base features).

Run: python s04_labels.py name1 name2 ...
BASE params can be overridden with env TT_BASE='{"num_leaves": 7, ...}' and TT_ROUNDS.
"""
import json
import os
import sys

import numpy as np

from common import EVAL_CAP, GEM, RARE, RANGES, TIMES, Log, base_features, dev_labels, fast_report, run_cv, tic

BASE = json.loads(os.environ.get("TT_BASE", "{}"))
ROUNDS = int(os.environ.get("TT_ROUNDS", "400"))
SEEDS = tuple(int(x) for x in os.environ.get("TT_SEEDS", "3").split(","))
X = base_features()
tiers, quips = dev_labels()
QUIPS = quips
log = Log("s04")


def graded(gem, quip, rare, other=0):
    def fn(t, q):
        lab = np.full(len(t), other, dtype=np.int32)
        lab[t == RARE] = rare
        lab[q & (t != GEM)] = quip
        lab[t == GEM] = gem
        return lab
    return fn


def sampler_with_quips(pid, rng, tiers, negatives):
    """Gems + all quipped answers + random negatives (same count as baseline)."""
    s, e = RANGES[pid]
    t, q = tiers[s:e], QUIPS[s:e]
    keep = (t == GEM) | q
    others = np.flatnonzero(~keep)
    if len(others) > negatives:
        others = rng.choice(others, negatives, replace=False)
    return np.sort(np.concatenate([np.flatnonzero(keep), others]))


def hard_sampler(frac, pool="rare_or_article"):
    feats_art = X[:, 22] > 0  # pv_has_article

    def fn(pid, rng, tiers, negatives):
        s, e = RANGES[pid]
        t = tiers[s:e]
        gems = t == GEM
        hard = ~gems & ((t == RARE) | feats_art[s:e]) if pool == "rare_or_article" else ~gems & (t == RARE)
        easy = ~gems & ~hard
        hidx, eidx = np.flatnonzero(hard), np.flatnonzero(easy)
        if len(hidx) + len(eidx) <= negatives:
            return np.sort(np.concatenate([np.flatnonzero(gems), hidx, eidx]))
        nh = min(len(hidx), int(frac * negatives))
        ne = min(len(eidx), negatives - nh)
        nh = min(len(hidx), negatives - ne)
        pick = [np.flatnonzero(gems), rng.choice(hidx, nh, replace=False), rng.choice(eidx, ne, replace=False)]
        return np.sort(np.concatenate(pick))
    return fn


def size_weight(power):
    def fn(pid, chosen, lab):
        n = RANGES[pid][1] - RANGES[pid][0]
        return np.full(len(chosen), np.log10(n) ** power, dtype=np.float32)
    return fn


C = {
    "base": dict(),
    "g_k3_q2_r1": dict(label_fn=graded(3, 2, 1), sampler=sampler_with_quips),
    "g_k2_q1": dict(label_fn=graded(2, 1, 0), sampler=sampler_with_quips),
    "g_k2_q1_r1": dict(label_fn=graded(2, 1, 1), sampler=sampler_with_quips),
    "g_k3_q1_r1": dict(label_fn=graded(3, 1, 1), sampler=sampler_with_quips),
    "g_k3_q2": dict(label_fn=graded(3, 2, 0), sampler=sampler_with_quips),
    "g_k2_r1": dict(label_fn=graded(2, 0, 1)),
    "quipsamp_binary": dict(sampler=sampler_with_quips),
    "neg800": dict(negatives=800),
    "neg1500": dict(negatives=1500),
    "neg200": dict(negatives=200),
    "hard50": dict(sampler=hard_sampler(0.5)),
    "hard80": dict(sampler=hard_sampler(0.8)),
    "hardrare50": dict(sampler=hard_sampler(0.5, "rare")),
    "w_small_up": dict(weight_fn=size_weight(-1.0)),
    "w_large_up": dict(weight_fn=size_weight(1.0)),
}

for name in sys.argv[1:] or list(C):
    cfg = dict(C[name])
    t = tic()
    s = run_cv(X, tiers, quips, params=BASE, rounds=ROUNDS, seeds=SEEDS, eval_cap=EVAL_CAP, **cfg)
    log(fast_report(s, tiers), f"{name} [cap] {os.environ.get('TT_TAG', '')}", t())
