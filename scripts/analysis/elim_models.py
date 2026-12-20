"""Binary vs tier (multi-class) LightGBM models used as eliminators (out-of-fold).

Models are trained on 4 dev folds and scored on the 5th. Keep-fractions for a
Krillion-retention target are fitted on the other folds' OOF predictions.
Writes data/analysis/elim_models.json and data/analysis/elim_oof_scores.npz.
"""

import json

import lightgbm as lgb
import numpy as np

from elim_common import (OUT_DIR, bucket_masks, load, rank_frac_of_krillion,
                         summarize, survivor_stats, top1_by_score)

DEEP_PER_PROMPT = 300
TARGETS = [0.95, 0.90, 0.80]
# 4 classes: well-known (plankton, tooclever, schooler), rare, deepcut, krillion
TIER_TO_CLASS = np.array([0, 0, 0, 1, 2, 3])
PARAMS = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              num_threads=4, verbose=-1, seed=0)
ROUNDS = 300
RNG = np.random.default_rng(0)


def sample(data, prompts):
    pid, tier = data["pid"], data["tier"]
    in_tr = prompts[pid]
    keep_all = np.flatnonzero(in_tr & (tier != 4))
    deep = np.flatnonzero(in_tr & (tier == 4))
    deep = deep[np.lexsort((RNG.random(len(deep)), pid[deep]))]
    p = pid[deep]
    starts = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    rank = np.arange(len(deep)) - np.repeat(starts, np.diff(np.r_[starts, len(deep)]))
    deep = deep[rank < DEEP_PER_PROMPT]
    n_deep = np.bincount(pid[in_tr & (tier == 4)], minlength=len(data["size"]))
    s_deep = np.bincount(pid[deep], minlength=len(data["size"]))
    idx = np.r_[keep_all, deep]
    w = np.ones(len(idx))
    nd = len(keep_all)
    w[nd:] = n_deep[pid[deep]] / s_deep[pid[deep]]
    w /= data["size"][pid[idx]]  # macro: each prompt carries equal total weight
    return idx, w / w.mean()


def fit_predict(data):
    pfold, fold = data["pfold"], data["fold"]
    n = len(data["pid"])
    p_bin = np.zeros(n, dtype=np.float32)
    p_multi = np.zeros((n, 4), dtype=np.float32)
    gains = np.zeros((2, len(data["names"])))
    for f in range(5):
        idx, w = sample(data, pfold != f)
        X = data["X"][idx]
        yb = data["y"][idx]
        yc = TIER_TO_CLASS[data["tier"][idx]]
        mb = lgb.train({**PARAMS, "objective": "binary"},
                       lgb.Dataset(X, yb, weight=w), ROUNDS)
        mm = lgb.train({**PARAMS, "objective": "multiclass", "num_class": 4},
                       lgb.Dataset(X, yc, weight=w), ROUNDS)
        te = fold == f
        p_bin[te] = mb.predict(data["X"][te])
        p_multi[te] = mm.predict(data["X"][te])
        gains[0] += mb.feature_importance("gain")
        gains[1] += mm.feature_importance("gain")
        print("fold", f, "done", flush=True)
    return p_bin, p_multi, gains


def keep_top_fraction(data, score, q_per_prompt):
    """Keep answers whose within-prompt rank fraction is < q (q per prompt)."""
    pid = data["pid"]
    order = np.lexsort((-score, pid))
    starts = np.flatnonzero(np.r_[True, pid[order][1:] != pid[order][:-1]])
    rank_in = np.arange(len(pid)) - np.repeat(starts, np.diff(np.r_[starts, len(pid)]))
    frac = np.empty(len(pid))
    frac[order] = rank_in / data["size"][pid[order]]
    return frac < q_per_prompt[pid]


def eliminate_report(data, score):
    _, rfrac, m = rank_frac_of_krillion(data, score)
    pf = data["pfold"][m]
    masks = bucket_masks(data)
    out = {}
    for T in TARGETS:
        q = np.zeros(len(data["size"]))
        for f in range(5):
            q_f = np.quantile(rfrac[pf != f], T) + 1e-9
            q[data["pfold"] == f] = q_f
        keep = keep_top_fraction(data, score, q)
        row = {"all": summarize(survivor_stats(data, keep))}
        for name, mk in masks.items():
            row[name] = summarize(survivor_stats(data, keep, mk))
        row["top1_in_survivors"] = top1_by_score(data, score, keep)
        out[T] = row
    return out


def main():
    data = load()
    p_bin, p_multi, gains = fit_predict(data)
    np.savez(OUT_DIR / "elim_oof_scores.npz", p_bin=p_bin, p_multi=p_multi)
    eps = 1e-9
    jitter = 1e-9 * RNG.random(len(p_bin))
    scores = {
        "binary P(k)": p_bin,
        "multi P(k)": p_multi[:, 3],
        "multi -P(wellknown)": -p_multi[:, 0],
        "multi -P(wellknown+rare)": -(p_multi[:, 0] + p_multi[:, 1]),
        "multi -P(deepcut)": -p_multi[:, 2],
        "multi P(k)/(P(k)+P(deep))": p_multi[:, 3] / (p_multi[:, 3] + p_multi[:, 2] + eps),
        "binary*multi geo": np.sqrt(p_bin * p_multi[:, 3]),
    }
    report = {}
    for name, s in scores.items():
        s = s + jitter
        best, _, _ = rank_frac_of_krillion(data, s)
        rep = eliminate_report(data, s)
        rep["top1"] = top1_by_score(data, s)
        rep["recall@10"] = float((best < 10).mean())
        rep["recall@50"] = float((best < 50).mean())
        report[name] = rep
        line = f"{name:>28}: top1={rep['top1']:.4f} R@10={rep['recall@10']:.3f} R@50={rep['recall@50']:.3f}"
        for T in TARGETS:
            a = rep[T]["all"]
            line += f" | T{T:.2f} elim={a['elim_share']:.3f} ret={a['k_ret']:.3f} med={a['med_surv']:.0f} rnd={a['rand_top1']:.4f}"
        print(line)
    print("\n== buckets for 'binary P(k)' and 'multi -P(wellknown+rare)' at T=0.90 ==")
    for name in ("binary P(k)", "multi -P(wellknown+rare)", "multi P(k)"):
        for b, s in report[name][0.90].items():
            if isinstance(s, dict):
                print(f"{name:>26} {b:>9}: elim={s['elim_share']:.3f} ret={s['k_ret']:.3f} "
                      f"med_surv={s['med_surv']:.0f} rand_top1={s['rand_top1']:.4f} base={s['base_top1']:.4f}")
    names = data["names"]
    for k, tag in enumerate(("binary", "multi")):
        top = np.argsort(-gains[k])[:8]
        print(tag, "top gain:", ", ".join(f"{names[j]}={gains[k][j] / gains[k].sum():.2f}" for j in top))
    (OUT_DIR / "elim_models.json").write_text(json.dumps(
        {k: {str(a): b for a, b in v.items()} for k, v in report.items()},
        indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
