"""Model-based leak check on outer fold 0 (points4): can count + answer-identity features alone predict the label?

Same rows (fold-0 training rows from the four other folds, fold-0 evaluation rows), two versions of the 7 count
features: OLD = leave-one-out over ALL dev prompts (tier counts) / all prompts (log_np), as points_features and
accept.py compute them; NEW = fold-honest (history = other folds, minus the row's own prompt for training rows).
Identity features: zipf, pv0-3, n_chars, n_words. LightGBM binary 'accepted', 200 rounds; AUC on fold-0 eval rows.

    python scripts/live/points4_leakdemo.py   -> data/live/points4/leakdemo.json
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

import history as H
import points_features as PF
import points4_hist as P4

IX = {n: i for i, n in enumerate(PF.FEATURES)}
COUNT = ["log_np", "n_common", "n_rare", "n_deep", "n_kr", "share_common", "share_kr"]
IDENT = ["zipf", "pv0", "pv1", "pv2", "pv3", "n_chars", "n_words"]


def old_counts(pack, tiers, norms, y, prompts):
    cnt = tiers["cnt"][norms].astype(np.float32)
    k = y > 0
    cnt[np.flatnonzero(k), y[k] - 1] -= 1
    npr = pack["norm_np"][norms].astype(np.float32) - k  # accepted <=> norm in the prompt's own list
    acc = cnt.sum(1)
    return np.column_stack([np.log1p(npr), np.log1p(cnt), cnt[:, 0] / (acc + 1), cnt[:, 3] / (acc + 1)])


def main() -> None:
    pack = H.load()
    tiers = PF.load_tiers(pack)
    z = np.load(P4.OUT / "fold0.npz")
    rng = np.random.default_rng(0)
    tr = rng.choice(len(z["tr_y"]), 600_000, replace=False)
    ev = rng.choice(len(z["ev_y"]), 600_000, replace=False)
    Xtr, ytr, ntr = z["tr_X"][tr], z["tr_y"][tr], z["tr_norms"][tr]
    Xev, yev, nev = z["ev_X"][ev].astype(np.float32), z["ev_y"][ev], z["ev_norms"][ev]
    ident = [IX[c] for c in IDENT]
    res = {}
    for name, ftr, fev in (
            ("old LOO-all counts + identity", old_counts(pack, tiers, ntr, ytr, None),
             old_counts(pack, tiers, nev, yev, None)),
            ("fold-honest counts + identity", Xtr[:, [IX[c] for c in COUNT]], Xev[:, [IX[c] for c in COUNT]]),
            ("identity only", np.zeros((len(ytr), 0)), np.zeros((len(yev), 0)))):
        A = np.hstack([ftr, Xtr[:, ident]])
        B = np.hstack([fev, Xev[:, ident]])
        params = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=50, verbose=-1,
                      num_threads=1, seed=1)
        m = lgb.train(params, lgb.Dataset(A, label=ytr > 0), 200)
        res[name] = float(roc_auc_score(yev > 0, m.predict(B)))
        print(f"{name}: held-out AUC {res[name]:.4f}", flush=True)
    (P4.OUT / "leakdemo.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
