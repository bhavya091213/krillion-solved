"""Features for the top candidates of every dev prompt, for the many-tries binary model (points3_manybin.py).

Re-runs the points3_extend.py candidate / feature path (same capped set, same leave-one-prompt-out features)
and keeps the feature rows of the union of the top KEEP candidates by P(accepted), by P(deep or better) and
by points-expected value (rules applied, OOF 5-class P from all.npz). Rows are stored with their row index
inside the prompt's all.npz block so they align with P, t and rule_ok there (checked: same tiers).

    python scripts/live/points3_binfeat.py     -> data/live/points3/binfeat.npz   (about 15 min)
"""

from __future__ import annotations

import time

import numpy as np

import config as K
import accept as A
import candidates as C
import history as H
import points_data as PD
import points_features as PF
import points3_core as P3

OUT = K.LIVE / "points3"
KEEP = 300
UPTS = np.array([0.0, 26.1, 60.0, 85.0, 100.0])


def top_rows(P: np.ndarray, ok: np.ndarray) -> np.ndarray:
    Q = P3.apply_rules(P.astype(np.float64), ok)
    keys = (Q[:, 1:].sum(1), Q[:, 3:].sum(1), Q @ UPTS)
    return np.unique(np.concatenate([np.argsort(-k, kind="stable")[:KEEP] for k in keys]))


def main() -> None:
    t0 = time.time()
    d = np.load(OUT / "all.npz")
    Pall, Tall, OKall, ptr, dev = d["P"], d["t"], d["rule_ok"], d["ptr"], d["p"].tolist()
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    accept = A.load()
    Xs, rows, pidx = [], [], []
    for a in range(0, len(dev), 64):
        chunk = dev[a:a + 64]
        pools = C.pool_top(pack, pemb[chunk], K.N_POOL, [C.exclusive_norms(pack, p) for p in chunk])
        for k, (p, pool) in enumerate(zip(chunk, pools)):
            i = a + k
            s = slice(ptr[i], ptr[i + 1])
            g, _, union = PD.capped_set(pack, pemb, accept, p, pool)
            assert len(g["norms"]) == ptr[i + 1] - ptr[i]
            r = top_rows(Pall[s], OKall[s])
            X = PF.features(pack, tiers, g, p, union)  # full set: rank features depend on all rows
            Xs.append(X[r].astype(np.float32))
            rows.append(r)
            pidx.append(np.full(len(r), i))
        print(f"  {a + len(chunk)}/{len(dev)} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "binfeat.npz", X=np.vstack(Xs), row=np.concatenate(rows), pi=np.concatenate(pidx))
    print(f"saved {sum(len(r) for r in rows)} rows {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
