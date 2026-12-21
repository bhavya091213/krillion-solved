"""Fold-honest round data for points6 (DEV prompts with a fact query only; locked test never read).

For every dev prompt where the fact parser returns a query, with the fold's own history (Hist5 split f), cap
model (points4 accept_f<f>) and tier model (multi5_hardera_<f>) exactly as points5_rules_eval.py:
  r5   points5 (rule-first)                         -> fixed order and its row tiers
  r6c  points5 + fact CULL (fact_filter "fail" on the uncapped union, culled like a broken literal rule)
  terms  fact_candidates (display, loose key, sitelinks, rank) with their tiers: loose (fact-engine.md matching:
         cov_common.norm_key + plural variants of the answers) and strict (the pack's casefold key)
Answers are used only to label rows for scoring, never as inputs. Saved for points6_eval.py.

    python scripts/live/points6_data.py [--threads 3] [--limit N]
      -> data/experiments/points6/rounds.pkl, data.log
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
import points3_core as P3
import points4_hist as P4
import points5_hist as P5
import points5_rulefirst as RF
import points6_core as C6

OUT = C6.exp_dir()  # data/experiments/points6 unless POINTS6_EXP_DIR is set
KEEP = ("Q", "ok", "seq", "norms", "strings", "neighbours", "neighbour_sims", "n_pass", "union", "rules")


def slim(r: dict, t: np.ndarray) -> dict:
    d = {k: r[k] for k in KEEP}
    d["seq"] = list(d["seq"])
    d["t"] = t
    d["n_fact_fail"] = int(r.get("n_fact_fail", 0))
    return d


def answers_of(prompts: set[int]) -> dict[int, tuple[list[str], list[int]]]:
    out = {}
    with (K.DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for p, line in enumerate(h):
            if p in prompts:
                row = json.loads(line)
                out[p] = (row["answers"], row["tiers"])
    return out


def term_tiers(terms: list[tuple], answers: list[str], tiers: list[int]) -> tuple[np.ndarray, np.ndarray]:
    norm_key, plural_variants = C6._loose()
    loose: dict[str, int] = {}
    strict: dict[str, int] = {}
    for a, t in zip(answers, tiers):
        k = norm_key(a)
        for v in [k] + plural_variants(k):
            loose[v] = max(loose.get(v, -1), t)
        strict[H.norm_key(a)] = max(strict.get(H.norm_key(a), -1), t)
    tl = np.array([loose.get(t[1], -1) for t in terms], np.int8)
    ts = np.array([strict.get(H.norm_key(t[0]), -1) for t in terms], np.int8)
    return tl, ts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = (OUT / "data.log").open("w", encoding="utf-8")

    def log(m):
        logf.write(f"[{time.time() - t0:6.0f}s] {m}\n")
        logf.flush()

    api = C6.facts()
    if api is None:
        raise SystemExit(f"fact index unavailable: {C6.facts_error()}")
    fx = api.engine().fx
    log(f"fact index: {len(fx.shards)} shards, frac {fx.frac:.3f}")
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    dev, fold_of = P4.split_info(pack)
    meta = json.loads((P5.MODELS / "meta.json").read_text(encoding="utf-8"))
    cols = [P5.FEATURES.index(f) for f in meta["features"]]
    prompts = [p for p in dev if api.parse_fact(pack["texts"][p]) is not None]
    if a.limit:
        prompts = prompts[:a.limit]
    log(f"dev prompts with a fact query: {len(prompts)} of {len(dev)}")
    tmaps = PE.raw_tier_maps(pack, prompts)
    ans = answers_of(set(prompts))
    res = []
    for f in range(5):
        ps = [p for p in prompts if fold_of[p] == f]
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
            tm = tmaps[p]
            u_t = np.array([tm.get(int(n), -1) for n in g["norms"]], np.int8)
            strings_all = [pack["strings"][s] for s in pack["rep"][g["norms"]].tolist()]
            t2 = time.time()
            ffail = C6.fact_fail(text, strings_all)
            t3 = time.time()
            r5 = RF.score(fh, g, ex, accept, model, cols, text, 16, a.threads, True)
            row = dict(p=int(p), fold=f, text=text, pattern=C6.query_pattern(text), union=len(strings_all))
            row["r5"] = slim(r5, np.array([tm.get(int(n), -1) for n in r5["norms"]], np.int8))
            nf = int(ffail.sum()) if ffail is not None else 0
            row.update(n_fail=nf, n_fail_answers=int(((u_t >= 0) & ffail).sum()) if nf else 0,
                       n_union_answers=int((u_t >= 0).sum()))
            if nf:
                r6 = C6.score6(fh, g, ex, accept, model, cols, text, 16, a.threads, ffail)
                row["r6c"] = slim(r6, np.array([tm.get(int(n), -1) for n in r6["norms"]], np.int8))
            t4 = time.time()
            pat, terms = C6.engine_terms(text)
            t5 = time.time()
            row["terms"] = terms
            row["term_t_loose"], row["term_t_strict"] = term_tiers(terms, *ans[p])
            row["sec"] = dict(gen=t2 - t1, filter=t3 - t2, score=t4 - t3, cand=t5 - t4)
            res.append(row)
            log(f"p{p} f{f} {pat} union {len(strings_all)} fail {nf} (answers {row['n_fail_answers']}) "
                f"terms {len(terms)} t5={P3.walk(row['r5']['t'], row['r5']['seq'], 16)} "
                f"filter {t3 - t2:.1f}s cand {t5 - t4:.1f}s")
        log(f"fold {f}: {len(ps)} prompts done")
        del fh
    with (OUT / "rounds.pkl").open("wb") as h:
        pickle.dump(dict(rows=res, shards=len(fx.shards), frac=fx.frac), h)
    try:
        from fx_slim import mem_stats
        log(f"memory {mem_stats()}")
    except ImportError:
        pass
    log("saved")


if __name__ == "__main__":
    main()
