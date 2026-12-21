"""Round outcomes of many-tries orderings for every dev prompt (fold-honest OOF probabilities from all.npz).

For every config (points3_many_core spec) and try budget T in TRIES: the guess sequence (row indices, saved) and
the raw tier the round ends on (true tiers used only here, to score). Knob choice happens later in
points3_manyrep.py by cross-fitting over folds.

    python scripts/live/points3_many.py     -> data/live/points3/many.npz   (a few minutes, 4 processes)
"""

from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np

import config as K
import points3_core as P3
import points3_many_core as M
import score_policy as SP

OUT = K.LIVE / "points3"
TRIES = (6, 10, 15, 20, 30, 40, 60)
UG_POINTS = SP.group_utility(SP.UTILITIES["points"])  # [0, 26.1.., 60, 85, 100], as points2
DP_CR = ((8.0, 35.0), (0.0, 0.0), (0.0, 15.0), (-15.0, 0.0), (-30.0, -15.0), (-60.0, -30.0), (-100.0, -60.0))
FLOORS = (0.003, 0.01, 0.03, 0.1, 0.2)
BETAS = (0.0, 0.5, 1.0, 2.0)
SAFE = (0, 1, 2, 3)


def configs() -> list[dict]:
    cs = [dict(name="points2", kind="dp", u=UG_POINTS.tolist(), safe=1, fix=False),
          dict(name="points3_nofix", kind="dp", u=[0, 8, 35, 85, 100], safe=1, fix=False)]
    for c, r in DP_CR:
        cs += [dict(name=f"dp c{c:g} r{r:g} s{s}", fam="dp", kind="dp", u=[0, c, r, 85, 100], safe=s, fix=True)
               for s in SAFE]
    cs += [dict(name=f"cond f{f:g} s{s}", fam="cond", kind="cond", knob=f, safe=s, fix=True)
           for f in FLOORS for s in SAFE]
    cs += [dict(name=f"odds b{b:g} s{s}", fam="odds", kind="odds", knob=b, safe=s, fix=True)
           for b in BETAS for s in SAFE]
    return cs


def one(args):
    i, P, t, ok = args
    Q = P3.apply_rules(P.astype(np.float64), ok)
    cs = configs()
    tiers = np.full((len(cs), len(TRIES)), -1, np.int8)
    seqs = np.full((len(cs), len(TRIES), max(TRIES)), -1, np.int16)
    for ci, c in enumerate(cs):
        groups = {}  # every non-None mask is the same array `ok`: group budgets by mask / no mask
        for T in TRIES:
            kp = M.rule_keep(ok, T) if c["fix"] else None
            groups.setdefault(kp is None, (kp, []))[1].append(T)
        for kp, Ts in groups.values():
            for T, sq in M.sequences(Q, c, Ts, kp).items():
                ti = TRIES.index(T)
                seqs[ci, ti, :len(sq)] = sq
                tiers[ci, ti] = P3.walk(t, sq, T)
    return i, tiers, seqs


def main() -> None:
    t0 = time.time()
    d = np.load(OUT / "all.npz")
    P, t, ok, ptr = d["P"], d["t"], d["rule_ok"], d["ptr"]
    n = len(d["p"])
    cs = configs()
    tiers = np.full((len(cs), len(TRIES), n), -1, np.int8)
    seqs = np.full((len(cs), len(TRIES), n, max(TRIES)), -1, np.int16)
    jobs = ((i, P[ptr[i]:ptr[i + 1]], t[ptr[i]:ptr[i + 1]], ok[ptr[i]:ptr[i + 1]]) for i in range(n))
    with Pool(K.THREADS) as pool:
        for k, (i, ti, sq) in enumerate(pool.imap_unordered(one, jobs, chunksize=4)):
            tiers[:, :, i], seqs[:, :, i] = ti, sq
            if k % 100 == 0:
                print(f"  {k}/{n} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "many.npz", tiers=tiers, seqs=seqs, names=np.array([c["name"] for c in cs]),
             tries=np.array(TRIES), p=d["p"], fold=d["fold"], leaky=d["leaky"])
    print(f"saved many.npz {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
