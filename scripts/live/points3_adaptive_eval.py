"""Train the rejection-update model (fold-honest) and simulate adaptive rounds on every dev prompt.

1. Update model: LightGBM binary 'accepted' on rows.npz histories (types 0-2), init score = logit of the base
   P(accepted), so it learns a correction from the rejection-history features. One model per dev fold j trained
   on the other four folds (upd_f<j>.txt), plus one on all dev prompts for play (upd_all.txt).
   Calibration of the updated P on held-out folds is printed per k.
2. Simulation (true tiers used only to answer accept / reject): for each budget T in TRIES and each config
     fixed          the order fixed before the round (baseline, points3 --utility many)
     replan         re-plan after every rejection without changing beliefs (control)
     src f<x>       hand-built: P(acc) x f ** (share of own neighbour sources that supplied a rejection)
     learned        the update model of the prompt's held-out fold
   the raw tier the round ends on, its position, and the per-step compute time of the adaptive configs.

    python scripts/live/points3_adaptive_eval.py train
    python scripts/live/points3_adaptive_eval.py sim      -> data/live/points3/adaptive/sim.npz
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

import config as K  # noqa: E402
import points3_adaptive_core as AC  # noqa: E402
import points3_adaptive_rows as AR  # noqa: E402

OUT = K.LIVE / "points3" / "adaptive"
TRIES = (6, 10, 16, 30)
FACTORS = (0.85, 0.7, 0.5, 0.3, 0.15)
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=3, seed=1)
ROUNDS = 300


def config_names() -> list[str]:
    return ["fixed", "replan"] + [f"src f{f:g}" for f in FACTORS] + ["learned"]


def train() -> None:
    t0 = time.time()
    r = np.load(OUT / "rows.npz")
    X, y, st, fold, k = r["X"], r["y"], r["st"], r["fold"], r["X"][:, AC.FEATS.index("k")]
    use = st < 3
    init = X[:, 0].astype(np.float64)
    pred = np.full(len(y), np.nan)
    for j in list(range(5)) + ["all"]:
        tr = use & (fold != j) if j != "all" else use
        ds = lgb.Dataset(X[tr], y[tr], init_score=init[tr], feature_name=list(AC.FEATS), free_raw_data=False)
        bst = lgb.train(PARAMS, ds, ROUNDS)
        bst.save_model(str(OUT / (f"upd_f{j}.txt" if j != "all" else "upd_all.txt")))
        if j != "all":
            te = use & (fold == j)
            pred[te] = 1 / (1 + np.exp(-(bst.predict(X[te], raw_score=True) + init[te])))
        print(f"  model {j} {time.time() - t0:.0f}s", flush=True)
    a = 1 / (1 + np.exp(-init))
    for kk in (1, 3, 6, 11, 20):
        for typ, tm in (("fixed", st == 0), ("perturbed", (st == 1) | (st == 2))):
            m = use & tm & (k == kk) & ~r["leaky"]
            if m.any():
                print(f"k {kk:2d} {typ:9s} n {m.sum():7d} O {y[m].sum():6d} E_base {a[m].sum():7.1f} "
                      f"E_upd {pred[m].sum():7.1f} logloss base {ll(y[m], a[m]):.4f} upd {ll(y[m], pred[m]):.4f}")
    imp = bst.feature_importance("gain")
    print("gain (all-dev model):", ", ".join(f"{f} {g / imp.sum():.2f}" for f, g in
                                             sorted(zip(AC.FEATS, imp), key=lambda x: -x[1])))


def ll(y, p) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


_W: dict = {}


def init_worker() -> None:
    AR.load_all()
    _W["bst"] = [lgb.Booster(model_file=str(OUT / f"upd_f{j}.txt")) for j in range(5)]


def one(i: int):
    pr = AR.prompt(i)
    j = int(AR.load_all()["fold"][i])
    ups = [AC.upd_identity] + [AC.make_source_factor(f) for f in FACTORS] + [AC.make_learned(_W["bst"][j])]
    names = config_names()
    tiers = np.full((len(names), len(TRIES)), -1, np.int8)
    pos = np.zeros((len(names), len(TRIES)), np.int8)
    tsum, steps = np.zeros(len(names)), np.zeros(len(names))
    for ti, T in enumerate(TRIES):
        tiers[0, ti], pos[0, ti] = AC.fixed(pr, T)
        for ci, up in enumerate(ups, start=1):
            t1 = time.perf_counter()
            tiers[ci, ti], pos[ci, ti] = AC.simulate(pr, T, up)
            tsum[ci] += time.perf_counter() - t1
            steps[ci] += pos[ci, ti] if pos[ci, ti] > 0 else T
    return i, tiers, pos, tsum, steps


def sim() -> None:
    t0 = time.time()
    D = AR.load_all()
    n = len(D["p"])
    names = config_names()
    tiers = np.full((len(names), len(TRIES), n), -1, np.int8)
    pos = np.zeros((len(names), len(TRIES), n), np.int8)
    tsum, steps = np.zeros(len(names)), np.zeros(len(names))
    with Pool(3, initializer=init_worker) as pool:
        for c, (i, ti, ps, ts, sp) in enumerate(pool.imap_unordered(one, range(n), chunksize=4)):
            tiers[:, :, i], pos[:, :, i] = ti, ps
            tsum += ts
            steps += sp
            if c % 100 == 0:
                print(f"  {c}/{n} {time.time() - t0:.0f}s", flush=True)
    ms = 1000 * tsum / np.maximum(steps, 1)
    print("ms per step:", ", ".join(f"{nm} {m:.2f}" for nm, m in zip(names, ms)))
    np.savez(OUT / "sim.npz", tiers=tiers, pos=pos, names=np.array(names), tries=np.array(TRIES), p=D["p"],
             fold=D["fold"], leaky=D["leaky"], ms_per_step=ms)
    print(f"saved sim.npz {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"train": train, "sim": sim}[sys.argv[1]]()
