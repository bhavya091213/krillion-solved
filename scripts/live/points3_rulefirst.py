"""Rule-first candidates for the dev prompts with a spelling or sound rule (fold-honest, same path as all.npz).

For every dev prompt where points3_rules.RuleSet finds a rule: the points3_extend.py candidate path, except
that hard (literal) rules cull the uncapped history union BEFORE the 10,000 cap (passers ranked by the same
acceptance pre-score), so the cap and the features' within-set columns are computed on rule-passing terms.
Fallback: fewer than MIN_PASS passers -> failers follow the passers (x0.02 later). Soft rules: factor x0.1
stored per row. Scored by the points2 fold model that left the prompt's dev fold out (as all.npz).

Stored: P (raw 5-group model output, float16), t (raw tier, scoring only), fail, soft (factor), p, ptr,
n_pass (passers in the uncapped union), union.

    python scripts/live/points3_rulefirst.py   -> data/live/points3/rulefirst.npz   (a few minutes)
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
import points_eval as PE
import points_features as PF
import points2_model as P2
import points3_extend as X3
import points3_rules as PR
import points_data as PD


def main() -> None:
    t0 = time.time()
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    accept = A.load()
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    fold_of = {p: j for j, f in enumerate(split["dev_folds"]) for p in f}
    test = set(split["test"])
    dev = sorted(pack["dev_gems"])
    rp = [p for p in dev if PR.RuleSet.parse(pack["texts"][p]).any]
    assert not any(pack["ids"][p] in test for p in rp)
    boosters = [lgb.Booster(model_file=str(X3.FOLDS / f"multi5_f{j}.txt")) for j in range(5)]
    tmaps = PE.raw_tier_maps(pack, rp)
    out = dict(P=[], t=[], fail=[], soft=[], ptr=[0], n_pass=[], union=[])
    print(f"{len(rp)} rule prompts {time.time() - t0:.0f}s", flush=True)
    for a in range(0, len(rp), 64):
        chunk = rp[a:a + 64]
        pools = C.pool_top(pack, pemb[chunk], K.N_POOL, [C.exclusive_norms(pack, p) for p in chunk])
        for p, pool in zip(chunk, pools):
            rs = PR.RuleSet.parse(pack["texts"][p])
            g = C.generate(pack, pemb, pemb[p].copy(), cap=0, exclude_prompt=p, pool=pool)
            union = len(g["norms"])
            acc = accept.predict(A.features(pack, g, p), raw_score=True, num_threads=K.THREADS)
            strings = [pack["strings"][s] for s in pack["rep"][g["norms"]].tolist()]
            ok = rs.hard_ok(strings)
            keep, fail = PR.cull_order(ok, acc, PD.CAP)
            g = {**g, **{key: g[key][keep] for key in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
            Xf = PF.features(pack, tiers, g, p, union)
            out["P"].append(P2.predict(boosters[fold_of[pack["ids"][p]]], Xf).astype(np.float16))
            out["t"].append(np.array([tmaps[p].get(int(n), -1) for n in g["norms"]], np.int8))
            out["fail"].append(fail)
            out["soft"].append(rs.soft_factors([strings[i] for i in keep.tolist()]).astype(np.float32))
            out["ptr"].append(out["ptr"][-1] + len(keep))
            out["n_pass"].append(int(ok.sum()))
            out["union"].append(union)
        print(f"  {a + len(chunk)}/{len(rp)} {time.time() - t0:.0f}s", flush=True)
    np.savez(X3.OUT / "rulefirst.npz", P=np.vstack(out["P"]), t=np.concatenate(out["t"]),
             fail=np.concatenate(out["fail"]), soft=np.concatenate(out["soft"]), p=np.array(rp),
             ptr=np.array(out["ptr"]), n_pass=np.array(out["n_pass"]), union=np.array(out["union"]))
    print(f"saved rulefirst.npz {out['ptr'][-1]} rows {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
