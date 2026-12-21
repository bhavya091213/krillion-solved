"""Simulated rejection histories for the adaptive-guessing study (dev prompts, fold-honest inputs only).

For every dev prompt three guess sequences of 30 are drawn over its kept candidates:
  type 0  the fixed points3 'many' order (what is played today),
  type 1, 2  perturbed orders: Gumbel-top-k sampling over the top 60 by points-expected value (weight e),
             so the update model also sees rejection histories unlike the fixed order (the adaptive policy
             diverges from it after the first rejection).
For every k in KSET where the first k guesses of a sequence were all rejected (the only histories that occur in
play: the first acceptance ends the round), the TOP_C remaining candidates by e become rows: history features
(points3_adaptive_core.features), base P(accepted), label = accepted, tier group. True tiers are labels only.

    python scripts/live/points3_adaptive_rows.py   -> data/live/points3/adaptive/rows.npz (+ dependence tables)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "3"

import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import config as K  # noqa: E402
import points3_adaptive_core as AC  # noqa: E402

OUT = K.LIVE / "points3" / "adaptive"
KSET = (1, 2, 3, 4, 6, 8, 11, 15, 20, 25)
TOP_C = 60
GROUP = np.array([1, 1, 1, 2, 3, 4])  # raw tier -> group
_D: dict = {}


def load_all() -> dict:
    if not _D:
        d = np.load(K.LIVE / "points3" / "all.npz")
        v = np.load(OUT / "prov.npz")
        _D.update(P=d["P"], t=d["t"], ok=d["rule_ok"], aptr=d["ptr"], **{k: v[k] for k in v.files})
    return _D


def prompt(i: int) -> AC.Prompt:
    D = load_all()
    lo, hi = D["ptr"][i], D["ptr"][i + 1]
    rows = D["row"][lo:hi].astype(np.int64) + D["aptr"][i]
    return AC.Prompt(D["P"][rows], D["ok"][rows], D["t"][rows], D["mem"][lo:hi], D["emb"][lo:hi], D["nbs"][i])


def sequences(pr: AC.Prompt, i: int) -> list[list[int]]:
    seqs = [AC.plan(pr, pr.a, np.zeros(len(pr.a), bool), 30, 1)]
    top = np.argsort(-pr.e, kind="stable")[:60]
    rng = np.random.default_rng(1000 + i)
    for _ in range(2):
        g = np.log(np.maximum(pr.e[top], 1e-9)) + rng.gumbel(size=len(top))
        seqs.append(top[np.argsort(-g)][:30].tolist())
    return seqs


def one(i: int):
    pr = prompt(i)
    out = []
    for st, seq in enumerate(sequences(pr, i)):
        acc = pr.t[seq] >= 0
        first = int(np.argmax(acc)) if acc.any() else len(seq)
        ks = [(k, st) for k in KSET if k <= first and k < len(seq)]
        if st == 0 and first == 0:  # reference: the first guess was ACCEPTED (type 3, never used for training)
            ks = [(1, 3)]
        for k, st2 in ks:
            rej = seq[:k]
            rest = np.setdiff1d(np.arange(len(pr.a)), rej)
            cand = rest[np.argsort(-pr.e[rest], kind="stable")[:TOP_C]]
            X = AC.features(pr, rej, cand)
            tt = pr.t[cand]
            out.append((X, (tt >= 0).astype(np.int8), np.where(tt >= 0, GROUP[np.clip(tt, 0, 5)], 0).astype(np.int8),
                        pr.Q[cand].astype(np.float32), np.full(len(cand), st2, np.int8), np.full(len(cand), i, np.int32)))
    return out


def main() -> None:
    t0 = time.time()
    D = load_all()
    n = len(D["p"])
    parts = []
    with Pool(3) as pool:
        for k, res in enumerate(pool.imap(one, range(n), chunksize=8)):
            parts += res
            if k % 200 == 0:
                print(f"  {k}/{n} {time.time() - t0:.0f}s", flush=True)
    cols = list(zip(*parts))
    pi = np.concatenate(cols[5])
    np.savez(OUT / "rows.npz", X=np.vstack(cols[0]), y=np.concatenate(cols[1]), grp=np.concatenate(cols[2]),
             Q=np.vstack(cols[3]), st=np.concatenate(cols[4]), pi=pi, fold=D["fold"][pi], leaky=D["leaky"][pi],
             feats=np.array(AC.FEATS))
    print(f"saved rows.npz {len(pi)} rows {time.time() - t0:.0f}s", flush=True)
    (OUT / "rows_meta.json").write_text(json.dumps(dict(KSET=KSET, TOP_C=TOP_C, rows=int(len(pi)))), encoding="utf-8")


if __name__ == "__main__":
    main()
