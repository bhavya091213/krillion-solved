"""Out-of-fold tier probabilities for every dev prompt (not only the 300 evaluation prompts), for game-level play.

Copies the candidate / feature code path of points_data.build (nothing edited) and scores each dev prompt with
the points2 fold model that left its dev fold out (data/live/points2/folds/multi5_f<j>.txt). Features are
leave-one-prompt-out exactly as in training. Caveat recorded per prompt: the acceptance pre-rank model
(accept.py) trained on 700 dev prompts; for those prompts the `acc` feature and the cap ranking saw the prompt's
own answers, so their numbers are optimistic (`leaky` = True). The 300 evaluation prompts are clean.

Stored per candidate row (no features): P (5 groups, float16), raw tier t (-1 rejected, 0..5; scoring only),
rule_ok (prompt rule check). Per prompt: p, ptr, fold, leaky.

    python scripts/live/points3_extend.py     -> data/live/points3/all.npz   (about 10-15 min)
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np

import config as K
import accept as A
import candidates as C
import history as H
import points_data as PD
import points_eval as PE
import points_features as PF
import points2_model as P2
import points2_rules as R

OUT = K.LIVE / "points3"
FOLDS = K.LIVE / "points2" / "folds"


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    accept = A.load()
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    test = set(split["test"])
    fold_of = {p: j for j, f in enumerate(split["dev_folds"]) for p in f}
    dev = sorted(pack["dev_gems"])
    assert not any(pack["ids"][p] in test for p in dev)
    leaky_set = PD.accept_train_prompts(pack)
    boosters = [lgb.Booster(model_file=str(FOLDS / f"multi5_f{j}.txt")) for j in range(5)]
    tmaps = PE.raw_tier_maps(pack, dev)
    Ps, Ts, OK, ptr, folds = [], [], [], [0], []
    print(f"{len(dev)} dev prompts, {len(leaky_set & set(dev))} leaky {time.time() - t0:.0f}s", flush=True)
    for a in range(0, len(dev), 64):
        chunk = dev[a:a + 64]
        pools = C.pool_top(pack, pemb[chunk], K.N_POOL, [C.exclusive_norms(pack, p) for p in chunk])
        for p, pool in zip(chunk, pools):
            g, _, union = PD.capped_set(pack, pemb, accept, p, pool)
            X = PF.features(pack, tiers, g, p, union)
            j = fold_of[pack["ids"][p]]
            Ps.append(P2.predict(boosters[j], X).astype(np.float16))
            Ts.append(np.array([tmaps[p].get(int(n), -1) for n in g["norms"]], np.int8))
            rules = R.parse(pack["texts"][p])
            sid = pack["rep"][g["norms"]].tolist()
            OK.append(np.array([R.check(rules, pack["strings"][s]) for s in sid] if rules else
                               np.ones(len(sid), bool)))
            ptr.append(ptr[-1] + len(sid))
            folds.append(j)
        print(f"  {a + len(chunk)}/{len(dev)} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "all.npz", P=np.vstack(Ps), t=np.concatenate(Ts), rule_ok=np.concatenate(OK),
             p=np.array(dev), ptr=np.array(ptr), fold=np.array(folds),
             leaky=np.array([p in leaky_set for p in dev]))
    print(f"saved {ptr[-1]} rows {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
