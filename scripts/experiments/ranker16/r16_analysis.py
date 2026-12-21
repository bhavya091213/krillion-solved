"""Feature importance and error analysis for a ranker16 variant.

1. Gain importance of the variant's fold models (averaged, shares).
2. Deep+ versus low (common / rare) among accepted rows in each prompt's top 300 (points2 order): univariate
   AUC per feature (oriented, |AUC - 0.5|) and the gain shares of a small binary LightGBM on those rows.
3. Prompts whose first deep+ (by the variant's order score) is beyond rank 50, grouped by prompt-parser
   category and by size stratum, against all prompts (clean pool).

    python scripts/experiments/ranker16/r16_analysis.py <variant>   -> data/experiments/ranker16/analysis_<variant>.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter

import r16_common as C
import r16_evalcore as E
import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(C.ROOT / "scripts" / "experiments" / "prompt_types"))
import history as H  # noqa: E402
import points_features as PF  # noqa: E402
import prompt_parser as PP  # noqa: E402


def auc(y: np.ndarray, s: np.ndarray) -> float:
    o = np.argsort(s, kind="stable")
    rk = np.empty(len(s))
    rk[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def importance(name: str) -> dict:
    files = sorted((C.OUT / "folds").glob(f"{name}_f*.txt"))
    if not files:
        return {}
    imp = np.mean([lgb.Booster(model_file=str(f)).feature_importance("gain") for f in files], 0)
    names = PF.FEATURES + [f"logP_{g}" for g in PF.GROUPS][: max(0, len(imp) - len(PF.FEATURES))]
    imp = imp / imp.sum()
    return dict(sorted(zip(names, imp.round(4).tolist()), key=lambda x: -x[1]))


def deep_vs_low(r: dict) -> dict:
    top = C.top_mask(r, C.ev_points(r["P2"], r["ok"]), 300)
    m = top & (r["y"] > 0)
    X, deep = r["X"][m], r["y"][m] >= 3
    aucs = {n: round(abs(auc(deep, X[:, k]) - 0.5), 3) for k, n in enumerate(PF.FEATURES)}
    params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, verbose=-1,
                  num_threads=C.THREADS, seed=3, feature_fraction=0.8)
    tr = r["rfold"][m] != 0
    b = lgb.train(params, lgb.Dataset(X[tr], deep[tr].astype(np.float32)), 300)
    gain = b.feature_importance("gain")
    gain = gain / gain.sum()
    return dict(rows=int(m.sum()), deep_share=float(deep.mean()),
                heldout_auc_fold0=auc(deep[~tr], b.predict(X[~tr])),
                p2_auc_fold0=auc(deep[~tr], (r["P2"][m][~tr][:, 3:].sum(1) / r["P2"][m][~tr][:, 1:].sum(1))),
                univariate=dict(sorted(aucs.items(), key=lambda x: -x[1])[:12]),
                gain=dict(sorted(zip(PF.FEATURES, gain.round(4).tolist()), key=lambda x: -x[1])[:12]))


def errors(r: dict, s: np.ndarray, pack) -> dict:
    rk = E.ranking(r, s)
    clean = ~r["leaky"]
    far = (rk["first_deep"] > 50) & clean
    cats = [PP.parse(pack["texts"][p])["category"] for p in r["p"]]
    sizes = np.digitize(pack["sizes"][r["p"]], [100, 1000])
    out = {"n_clean": int(clean.sum()), "n_far": int(far.sum())}
    allc, farc = Counter(c for c, k in zip(cats, clean) if k), Counter(c for c, k in zip(cats, far) if k)
    out["by_category"] = {c: dict(n=n, far=farc.get(c, 0), far_rate=round(farc.get(c, 0) / n, 3))
                          for c, n in allc.most_common()}
    out["by_size"] = {lab: dict(n=int((clean & (sizes == k)).sum()), far_rate=round(float(far[sizes == k].sum() /
                      max((clean & (sizes == k)).sum(), 1)), 3)) for k, lab in enumerate(("<100", "100-999", "1k+"))}
    no_deep = np.array([not (r["y"][r["ptr"][i]:r["ptr"][i + 1]] >= 3).any() for i in range(len(r["p"]))])
    out["far_with_no_deep_in_rowset"] = int((far & no_deep).sum())
    acc16 = rk["acc16"].astype(bool)
    out["far_and_nothing_accepted_in_top16"] = int((far & ~acc16).sum())
    ex = [pack["texts"][p] for p in r["p"][far]][:12]
    out["example_prompts"] = ex
    return out


def main() -> None:
    name = sys.argv[1]
    r = C.load_rows()
    pack = H.load()
    s = C.ev_points(r["P2"], r["ok"]) if name == "points2" else np.load(C.OUT / f"var_{name}.npz")["s"]
    res = dict(importance=importance(name), deep_vs_low=deep_vs_low(r), errors=errors(r, s, pack))
    (C.OUT / f"analysis_{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("importance",)}, indent=0)[:1500])
    print(json.dumps(res["deep_vs_low"], indent=0)[:2000])
    e = res["errors"]
    print({k: e[k] for k in ("n_clean", "n_far", "by_size", "far_with_no_deep_in_rowset",
                              "far_and_nothing_accepted_in_top16")})
    print(json.dumps(e["by_category"]))


if __name__ == "__main__":
    main()
