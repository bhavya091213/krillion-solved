"""One pass over a candidate pool: top-M rows per prompt for every query score.

    python retrieve.py wiki      -> D:\\Data\\krillion-solved\\retriever\\top_wiki.npz
    python retrieve.py hist      -> ...\\top_hist.npz   (development answer strings, leave-one-prompt-out:
                                    strings that are answers only of the prompt itself or its twins are blocked)

Scores (columns of SCORES): cosine of each single query; nbr_max = max over the k neighbour centroids;
nbr_soft = neighbour centroids averaged with softmax(prompt similarity / 0.05) weights;
mix = 0.5 lin + 0.5 nbr_soft.
"""

from __future__ import annotations

import sys
import time

import numpy as np

import rcommon as R

SINGLE = ("plain", "ridge", "ridge_hi", "lin", "mlp")
SCORES = SINGLE + ("nbr_max", "nbr_soft", "mix")
M = 10000
CHUNK = 131072
PB = 128


def nbr_weights(sim):
    w = np.exp((sim - sim.max(1, keepdims=True)) / 0.05)
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


def score_block(Qs, Nb, Wn, E):
    """Qs [b, 5, 384], Nb [b, k, 384], Wn [b, k], E [c, 384] -> [b, len(SCORES), c]"""
    b, k = Nb.shape[:2]
    s1 = (Qs.reshape(-1, 384) @ E.T).reshape(b, len(SINGLE), -1)
    sn = (Nb.reshape(-1, 384) @ E.T).reshape(b, k, -1)
    soft = np.einsum("bk,bkc->bc", Wn, sn)
    return np.concatenate([s1, sn.max(1)[:, None], soft[:, None], (0.5 * s1[:, 3] + 0.5 * soft)[:, None]], 1)


def exclusive_rows(D):
    """Per prompt: history rows that are answers of no other development prompt except its twins."""
    owners: dict[int, int] = {}
    for p, rows in enumerate(D["ans_rows"]):
        for r in np.unique(rows).tolist():
            owners[r] = owners.get(r, 0) + 1
    out = []
    for p, rows in enumerate(D["ans_rows"]):
        u = np.unique(rows)
        cnt = np.array([owners[r] for r in u.tolist()])
        twin_has = np.zeros(len(u), int)
        for t in D["twins"][p]:
            twin_has += np.isin(u, D["ans_rows"][t])
        out.append(u[cnt - twin_has <= 1])
    return out


def main() -> None:
    which = sys.argv[1]
    t0 = time.time()
    D = R.load()
    Q = np.load(R.OUT / "queries.npz")
    Qs = np.stack([Q[k] for k in SINGLE], 1).astype(np.float32)
    Nb, Wn = Q["nbr"].astype(np.float32), nbr_weights(Q["nbr_sim"])
    P = len(D["ids"])
    if which == "wiki":
        import wiki_pool
        emb = wiki_pool.load().emb
        allowed, excl = None, None
    else:
        emb = R.answer_emb()
        allowed = np.zeros(len(emb), bool)
        allowed[np.fromiter(D["hstr"].keys(), np.int64)] = True
        excl = exclusive_rows(D)
        print(f"history pool {allowed.sum()} strings {time.time() - t0:.0f}s", flush=True)
    S = len(SCORES)
    best_s = np.full((P, S, 0), -np.inf, np.float32)
    best_i = np.zeros((P, S, 0), np.int32)
    n = len(emb)
    for start in range(0, n, CHUNK):
        E = np.asarray(emb[start:start + CHUNK], np.float32)
        c = len(E)
        new_s = np.empty((P, S, min(M, c)), np.float32)
        new_i = np.empty((P, S, min(M, c)), np.int32)
        for b0 in range(0, P, PB):
            sl = slice(b0, min(P, b0 + PB))
            sc = score_block(Qs[sl], Nb[sl], Wn[sl], E)
            if allowed is not None:
                sc[:, :, ~allowed[start:start + c]] = -np.inf
                for j, p in enumerate(range(sl.start, sl.stop)):
                    ex = excl[p]
                    ex = ex[(ex >= start) & (ex < start + c)] - start
                    sc[j][:, ex] = -np.inf
            if c > M:
                part = np.argpartition(-sc, M - 1, axis=2)[:, :, :M]
            else:
                part = np.broadcast_to(np.arange(c), sc.shape)
            new_s[sl] = np.take_along_axis(sc, part, 2)
            new_i[sl] = part + start
        cs, ci = np.concatenate([best_s, new_s], 2), np.concatenate([best_i, new_i], 2)
        if cs.shape[2] > M:
            part = np.argpartition(-cs, M - 1, axis=2)[:, :, :M]
            cs, ci = np.take_along_axis(cs, part, 2), np.take_along_axis(ci, part, 2)
        best_s, best_i = cs, ci
        print(f"  {start + c}/{n} {time.time() - t0:.0f}s", flush=True)
    order = np.argsort(-best_s, axis=2, kind="stable")
    np.savez(R.BIG / f"top_{which}.npz", idx=np.take_along_axis(best_i, order, 2),
             score=np.take_along_axis(best_s, order, 2).astype(np.float16), scores=np.array(SCORES))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
