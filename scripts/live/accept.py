"""Acceptance model: P(candidate is in the prompt's accepted list), from history-only signals.

The final Krillion model was trained on true accepted lists, so it never learned to reject
off-topic strings; a generated candidate set is full of them (answers of merely similar prompts).
This small LightGBM supplies the missing factor: live score = main logit + log-odds(accepted).

Features (label-free, leave-one-prompt-out at training time): best neighbour-prompt similarity,
votes among the k neighbours, summed similarity, own cosine to the prompt and its rank in the
candidate set, rank of the best-sim, log number of other prompts accepting the norm, zipf.
Target: the norm is in the held-out prompt's own answer list (answer lists, not tiers or quips).
Training prompts: development prompts not in the end-to-end evaluation sample (e2e.py), so the
end-to-end check stays honest for this part. Test prompts are never used.

    python scripts/live/accept.py      -> data/models/final/accept.txt (+ OOF AUC by dev fold)
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np

import config as K
import candidates as C
import history as H

NAMES = ["best_sim", "votes", "sim_sum", "cos", "cos_rank", "best_sim_rank", "log_np", "zipf"]
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=200,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1,
              num_threads=K.THREADS, seed=5)
ROUNDS = 300
E2E_SEED, E2E_N = 2, 100


def e2e_sample(pack) -> list[int]:
    dev = sorted(pack["dev_gems"])
    return sorted(np.random.default_rng(E2E_SEED).choice(dev, E2E_N, replace=False).tolist())


def _rank(x):
    r = np.empty(len(x), np.float32)
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


def features(pack, g, exclude_prompt=None) -> np.ndarray:
    norms = g["norms"]
    npr = pack["norm_np"][norms].astype(np.float32)
    if exclude_prompt is not None:
        npr = npr - np.isin(norms, H.prompt_norms(pack, exclude_prompt))
    zipf = pack["zipf"][pack["rep"][norms]]
    return np.column_stack([g["best_sim"], g["votes"], g["sim_sum"], g["cos"], _rank(g["cos"]),
                            _rank(g["best_sim"] + 0.01 * g["cos"]), np.log1p(npr), zipf]).astype(np.float32)


def load():
    path = K.MODELS / "accept.txt"
    return lgb.Booster(model_file=str(path)) if path.exists() else None


def main() -> None:
    pack = H.load()
    pemb = np.load(K.DATA / "emb_prompts.npy")
    held = set(e2e_sample(pack))
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    fold_of = {p: j for j, f in enumerate(split["dev_folds"]) for p in f}
    train = [p for p in sorted(pack["dev_gems"]) if p not in held]
    rng = np.random.default_rng(0)
    train = sorted(rng.choice(train, min(700, len(train)), replace=False).tolist())
    pools = C.pool_top(pack, pemb[train], K.N_POOL, [C.exclusive_norms(pack, p) for p in train])
    X, y, grp = [], [], []
    for p, pool in zip(train, pools):
        g = C.generate(pack, pemb, pemb[p].copy(), cap=0, exclude_prompt=p, pool=pool)
        lab = np.isin(g["norms"], H.prompt_norms(pack, p))
        f = features(pack, g, p)
        pos, neg = np.flatnonzero(lab), np.flatnonzero(~lab)
        pick = np.r_[rng.choice(pos, min(len(pos), 400), replace=False) if len(pos) else pos,
                     rng.choice(neg, min(len(neg), 800), replace=False)]
        X.append(f[pick])
        y.append(lab[pick])
        grp.append(np.full(len(pick), fold_of[pack["ids"][p]]))
    X, y, grp = np.vstack(X), np.concatenate(y), np.concatenate(grp)
    print(f"{len(train)} prompts, {len(y)} rows, {100 * y.mean():.1f}% accepted", flush=True)
    from sklearn.metrics import roc_auc_score
    aucs = []
    for j in range(5):
        m = lgb.train(PARAMS, lgb.Dataset(X[grp != j], label=y[grp != j]), ROUNDS)
        aucs.append(roc_auc_score(y[grp == j], m.predict(X[grp == j])))
    print("OOF AUC by dev fold: " + " ".join(f"{a:.3f}" for a in aucs), flush=True)
    m = lgb.train(PARAMS, lgb.Dataset(X, label=y), ROUNDS)
    K.MODELS.mkdir(parents=True, exist_ok=True)
    m.save_model(str(K.MODELS / "accept.txt"))
    imp = m.feature_importance("gain")
    print("gain share: " + ", ".join(f"{n} {v / imp.sum():.2f}" for n, v in zip(NAMES, imp)))


if __name__ == "__main__":
    main()
