"""Fold-honest points6 rounds for the pool7 development prompts (DEV only; locked test and data/fresh never read).

The 382 prompts of data/experiments/pool7/results.json prompt_table (182 primary = archive days 101-156, 200
secondary). For prompts with a fact query the points6 round data is reused from points6_data.py's rounds.pkl
(same fold history and models); for the others the points5 rule-first round is built exactly as points6_data.py
does it (Hist5 of the prompt's fold, accept_f<f>, multi5_hardera_<f>). Answers label rows only.

    python scripts/live/points7_data.py [--threads 3] [--limit N]   -> data/experiments/pool7/rounds7.pkl, data7.log
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

import lightgbm as lgb
import numpy as np

import config as K
import history as H
import points_eval as PE
import points_features as PF
import points4_hist as P4
import points5_hist as P5
import points5_rulefirst as RF
from points6_data import slim

OUT = K.ROOT / "data" / "experiments" / "pool7"


def prompt_table() -> list[dict]:
    return json.loads((OUT / "results.json").read_text(encoding="utf-8"))["prompt_table"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    logf = (OUT / "data7.log").open("w", encoding="utf-8")

    def log(m):
        logf.write(f"[{time.time() - t0:6.0f}s] {m}\n")
        logf.flush()

    pack = H.load()
    ids = {s: i for i, s in enumerate(pack["ids"])}
    pt = prompt_table()
    if a.limit:
        pt = pt[:a.limit]
    have = {r["p"]: r for r in pickle.load(open(K.ROOT / "data" / "experiments" / "points6" / "rounds.pkl", "rb"))["rows"]}
    dev, fold_of = P4.split_info(pack)
    devset = set(dev)
    todo = []
    for x in pt:
        p = ids[x["id"]]
        assert p in devset and fold_of[p] == x["fold"], f"{x['id']} not a dev prompt of fold {x['fold']}"
        todo.append(p)
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    meta = json.loads((P5.MODELS / "meta.json").read_text(encoding="utf-8"))
    cols = [P5.FEATURES.index(f) for f in meta["features"]]
    build = [p for p in todo if p not in have]
    tmaps = PE.raw_tier_maps(pack, build)
    log(f"{len(todo)} prompts: {len(todo) - len(build)} from rounds.pkl, {len(build)} to build")
    res = {p: {**have[p], "from": "points6"} for p in todo if p in have}
    for f in range(5):
        ps = [p for p in build if fold_of[p] == f]
        if not ps:
            continue
        fh = P5.Hist5(pack, tiers, f, a.threads)
        accept = lgb.Booster(model_file=str(P4.MODELS / f"accept_f{f}.txt"))
        model = lgb.Booster(model_file=str(P5.MODELS / f"multi5_hardera_{f}.txt"))
        for p in ps:
            t1 = time.time()
            text = pack["texts"][p]
            ex = fh.excluded(p)
            pool = fh.pool_top(pemb[[p]], K.N_POOL, [fh.exclusive(ex)])[0]
            g = fh.generate(pemb, pemb[p].copy(), ex, pool)
            r5 = RF.score(fh, g, ex, accept, model, cols, text, 16, a.threads, True)
            tm = tmaps[p]
            res[p] = dict(p=int(p), fold=f, text=text, pattern=None, union=len(g["norms"]), n_fail=0, terms=[],
                          term_t_loose=np.zeros(0, np.int8), term_t_strict=np.zeros(0, np.int8), from_="built",
                          r5=slim(r5, np.array([tm.get(int(n), -1) for n in r5["norms"]], np.int8)))
            log(f"p{p} f{f} {len(r5['strings'])} rows {time.time() - t1:.1f}s")
        log(f"fold {f}: {len(ps)} built")
        del fh
    with (OUT / "rounds7.pkl").open("wb") as h:
        pickle.dump(dict(rows=[res[p] for p in todo], order=todo), h, protocol=5)
    log("saved")


if __name__ == "__main__":
    main()
