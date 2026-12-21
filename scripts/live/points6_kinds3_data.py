"""Round data for the kind-index providers (points6-facts.md, "Kind index providers"; DEV only, locked test and
data/fresh never read).

Starts from the kinds arm (<kinds dir>/rounds.pkl, built with KRILLION_FACT_KINDS=1 POINTS6_KIND_TERMS=1: every dev
prompt with a fact query, in its order) and adds, per dev prompt, the raw kind-index terms (points6_kindx.index_terms:
terms, kind sizes, guard flags) with their tiers. Dev prompts with no fact query whose head phrase the kind index
resolves (and no spelling / sound rule) get a new row built exactly as points6_data.py builds one (fold history,
cap and tier models; no fact cull: they have no query), appended after the kinds rows. Answers only label terms.

    set KRILLION_FACT_KINDS=1& set POINTS6_KIND_TERMS=1
    python scripts/live/points6_kinds3_data.py <kinds dir> <out dir> [--threads 3]   -> <out dir>/rounds.pkl, data.log
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

import config as K
import history as H
import points_eval as PE
import points_features as PF
import points4_hist as P4
import points5_hist as P5
import points5_rulefirst as RF
import points6_core as C6
import points6_data as D6
import points6_kindx as X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kinds")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    assert C6.kinds_on(), "set KRILLION_FACT_KINDS=1 and POINTS6_KIND_TERMS=1 (as the kinds arm was built)"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    logf = (out / "data.log").open("w", encoding="utf-8")

    def log(m):
        logf.write(f"[{time.time() - t0:6.0f}s] {m}\n")
        logf.flush()

    with (Path(a.kinds) / "rounds.pkl").open("rb") as h:
        src = pickle.load(h)
    rows = src["rows"]
    have = {r["p"]: r for r in rows}
    api = C6.facts()
    fx = api.engine().fx
    assert len(fx.shards) == src["shards"], "fact table differs from the kinds arm's"
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    dev, fold_of = P4.split_info(pack)
    kx = {}
    for p in dev:
        kx[p] = X.index_terms(pack["texts"][p])
    log(f"kind index: {sum(bool(v['terms']) for v in kx.values())} of {len(dev)} dev prompts resolve")
    new = [p for p in dev if p not in have and kx[p]["terms"] and not kx[p]["rule"]]
    assert all(api.parse_fact(pack["texts"][p]) is None for p in new)
    log(f"new rows: {len(new)}")
    ans = D6.answers_of(set(have) | set(new))
    meta = json.loads((P5.MODELS / "meta.json").read_text(encoding="utf-8"))
    cols = [P5.FEATURES.index(f) for f in meta["features"]]
    tmaps = PE.raw_tier_maps(pack, new)
    added = []
    for f in range(5):
        ps = [p for p in new if fold_of[p] == f]
        if not ps:
            continue
        fh = P5.Hist5(pack, tiers, f, a.threads)
        accept = lgb.Booster(model_file=str(P4.MODELS / f"accept_f{f}.txt"))
        model = lgb.Booster(model_file=str(P5.MODELS / f"multi5_hardera_{f}.txt"))
        for p in ps:
            text = pack["texts"][p]
            ex = fh.excluded(p)
            pool = fh.pool_top(pemb[[p]], K.N_POOL, [fh.exclusive(ex)])[0]
            g = fh.generate(pemb, pemb[p].copy(), ex, pool)
            tm = tmaps[p]
            u_t = np.array([tm.get(int(n), -1) for n in g["norms"]], np.int8)
            r5 = RF.score(fh, g, ex, accept, model, cols, text, 16, a.threads, True)
            row = dict(p=int(p), fold=f, text=text, pattern=C6.query_pattern(text), union=len(g["norms"]),
                       n_fail=0, n_fail_answers=0, n_union_answers=int((u_t >= 0).sum()), terms=[],
                       term_t_loose=np.zeros(0, np.int8), term_t_strict=np.zeros(0, np.int8))
            row["r5"] = D6.slim(r5, np.array([tm.get(int(n), -1) for n in r5["norms"]], np.int8))
            added.append(row)
        log(f"fold {f}: {len(ps)} new rows")
        del fh
    for r in rows + added:
        k = kx.get(r["p"])
        if k and k["terms"]:
            k = dict(k)
            k["t_loose"], k["t_strict"] = D6.term_tiers(k["terms"], *ans[r["p"]])
        r["kx"] = k
    with (out / "rounds.pkl").open("wb") as h:
        pickle.dump(dict(rows=rows + added, shards=src["shards"], frac=src["frac"]), h)
    log(f"saved {len(rows)} + {len(added)} rows")


if __name__ == "__main__":
    main()
