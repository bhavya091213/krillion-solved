"""Fit the final combine config on ALL development prompts once and SAVE the models.

Config = settings_fitall_lm4.json: 25 base + 25 wikidepth + 4 LM columns (block_lm_distilgpt2 cols
0,1,7,8) + 3 nested aux logits; seeds 3,11,12,13,14 x aux builds 1,7. Same recipe as
`final.py --fit-all --block <lm>:0,1,7,8` (pipeline.run), but keeps the boosters instead of scores.
final.py and its outputs (scores*.npy, settings*.json) are not touched.

  main_b{build}_s{seed}.txt   main ranker, trained with nested aux features (aux fold caches)
  aux_b{build}_{k}.txt        aux models (known, quip, rare) fitted on all 5 dev folds: these give
                              the aux features of a NEW prompt, exactly as for locked test rows
  meta.json                   feature names, seeds, builds, params

    python scripts/live/fit_models.py            (about 5 min with 4 threads)
    python scripts/live/fit_models.py --check    (compare saved models with scores_all_lm4.npy)
"""

from __future__ import annotations

import argparse
import json

import config as K  # noqa: F401  (paths, thread caps)
import lightgbm as lgb
import numpy as np

import cvlib as C
import pipeline as P

C.THREADS = K.THREADS
LM_SPEC = str(K.EXP / "surprise" / "block_lm_distilgpt2.npy").replace("\\", "/") + ":0,1,7,8"
CFG = dict(blocks=["wd25", LM_SPEC], fitted=["aux"], select=None)
SEEDS = [3, 11, 12, 13, 14]
BUILDS = [1, 7]
ALL = (0, 1, 2, 3, 4)


def fit_aux(base, tiers, quips, build: int) -> list:
    """Aux._fit for the 5-fold set, same row sampling and seeds, returning the boosters."""
    rng = np.random.default_rng(build * 1000 + sum(1 << f for f in ALL))
    rows = []
    for f in ALL:
        for pid in C.FOLDS[f]:
            s, e = C.RANGES[pid]
            ts, qs = tiers[s:e], quips[s:e]
            special = np.flatnonzero(qs | (ts == C.GEM) | (ts <= 2))
            pick = rng.choice(e - s, min(e - s, 300), replace=False)
            rows.append(s + np.unique(np.concatenate([special[:300], pick])))
    rows = np.concatenate(rows)
    t_, q_ = tiers[rows], quips[rows]
    params = {**C.AUX_PARAMS, "seed": build, "num_threads": C.THREADS}
    Xtr = base[rows]
    return [lgb.train(params, lgb.Dataset(Xtr, label=y.astype(np.int32)), C.AUX_ROUNDS)
            for y in ((t_ <= 2), q_, (t_ == C.RARE))]


def fit() -> None:
    K.MODELS.mkdir(parents=True, exist_ok=True)
    base, tiers, quips = P.shared()
    L, names = P.label_free(CFG["blocks"])
    t = C.tic()
    for build in BUILDS:
        for k, m in enumerate(fit_aux(base, tiers, quips, build)):
            m.save_model(str(K.MODELS / f"aux_b{build}_{k}.txt"))
        make, fnames = P.fitted_maker(CFG["fitted"], build)
        F = make(None)
        for s in SEEDS:
            model, _ = P._train(L, F, C.DEV_IDS, tiers, s, "bin", None)
            model.save_model(str(K.MODELS / f"main_b{build}_s{s}.txt"))
        print(f"  build {build} done {t()}", flush=True)
        del F
    meta = dict(config=CFG, seeds=SEEDS, builds=BUILDS, features=names + fnames, base_cols=C.BASE_COLS,
                rank_params=C.RANK_PARAMS, rank_rounds=C.RANK_ROUNDS, aux_params=C.AUX_PARAMS,
                aux_rounds=C.AUX_ROUNDS, note="aux features of new rows come from aux_b*_k (5-fold fits)")
    (K.MODELS / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved to {K.MODELS} {t()}")


def check(n_prompts: int = 40) -> None:
    """Saved models applied to locked-test rows (label-free) vs scores_all_lm4.npy (same fits)."""
    from models import FinalModel
    fm = FinalModel()
    L, _ = P.label_free(CFG["blocks"])
    ref = np.load(C.OUT / "scores_all_lm4.npy", mmap_mode="r")
    test = [p for p in C.RANGES if p not in set(C.DEV_IDS)][:n_prompts]
    rs = []
    for p in test:
        s, e = C.RANGES[p]
        mine = C.prompt_pct(np.r_[np.zeros(s), fm.predict(L[s:e]), np.zeros(C.N - e)].astype(np.float32), [p])[s:e]
        rs.append(np.corrcoef(mine, ref[s:e])[0, 1])
    print(f"rank agreement with scores_all_lm4 on {len(test)} non-dev prompts: "
          f"min r {min(rs):.4f}, mean r {np.mean(rs):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check() if a.check else fit()
