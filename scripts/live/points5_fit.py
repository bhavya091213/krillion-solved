"""points5 tier-model candidates, fold-honest, on the points5 rows (points5_build.py).

Variants (multi5, points_model.BASE, 200 rounds):
  ref     30 points features, random rows (the points4 base recipe on the regenerated rows)
  topic   + 4 topic features, random rows
  hard    + 4 topic, hard rows: the top 300 candidates per training prompt by a first-stage model fitted on the
          other inner folds (nested), weight 1, plus the random rows outside that top 300 with their
          inverse-probability weights (an unbiased, variance-reduced sample of the same population)
  hardera hard + era sample weights (1 + 3 (day / 156)^2 for archive prompts, 1 for unlimited)
  eraf    hardera + 3 era features (neighbour list sizes and days)
  <v>_nc  variant v without the 7 answer-tier count columns
OOF predictions -> data/live/points5/oof_<v>.npz (splits 0-4) and oof_<v>_fwd.npz (split fwd), all.npz layout.

    python scripts/live/points5_fit.py --splits 0 1 2 3 4 fwd --variants ref topic hard hardera eraf [--threads 5]
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np

import history as H
import points_model as PM
import points4_build as B4
import points4_hist as P4
import points5_hist as P5

N_HARD = 300
F30 = list(range(30))
F34 = list(range(34))
F37 = list(range(37))
NC = [i for i, n in enumerate(P5.FEATURES) if n in B4.LOO_COLS]
SPEC = dict(ref=(F30, "rand", False), topic=(F34, "rand", False), hard=(F34, "hard", False),
            hardera=(F34, "hard", True), eraf=(F37, "hard", True))


def spec(v: str):
    base = v[:-3] if v.endswith("_nc") else v
    cols, rows, era = SPEC[base]
    if v.endswith("_nc"):
        cols = [c for c in cols if c not in NC]
    return cols, rows, era


def era_weight(pack, p: np.ndarray) -> np.ndarray:
    day = np.array([P5.day_of(pack["ids"][int(x)]) for x in p])
    return np.where(np.isfinite(day), 1 + 3 * (np.nan_to_num(day) / 156.0) ** 2, 1.0)


def fit(X, y, w, threads, rounds=PM.ROUNDS):
    params = dict(PM.BASE, objective="multiclass", num_class=5, num_threads=threads)
    return lgb.train(params, lgb.Dataset(X, label=y, weight=w), rounds)


def hard_mask(name: str, tr: dict, fold_of: dict, threads: int, log) -> np.ndarray:
    """Top N_HARD rows per training prompt by a nested first-stage model (random rows, F34, 100 rounds)."""
    path = P5.OUT / f"hard_{name}.npy"
    if path.exists():
        return np.load(path)
    inner = np.array([fold_of[int(p)] for p in tr["p"]])
    score = np.full(len(tr["y"]), -1.0)
    X = tr["X"]
    for j in np.unique(inner):
        trn = (inner != j) & (tr["wr"] > 0)
        m = fit(X[trn][:, F34].astype(np.float32), tr["y"][trn], tr["wr"][trn], threads, 100)
        sc = (inner == j) & tr["top"]
        P = m.predict(X[sc][:, F34].astype(np.float32), num_threads=threads)
        score[sc] = 1 - P[:, 0]
        log(f"  first stage inner {j} done")
    hard = np.zeros(len(score), bool)
    p = tr["p"]
    order = np.lexsort((-score, p))
    ps = p[order]
    start = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    rank = np.arange(len(ps)) - np.repeat(start, np.diff(np.r_[start, len(ps)]))
    hard[order[(rank < N_HARD) & (score[order] >= 0)]] = True
    np.save(path, hard)
    return hard


def train_rows(v: str, tr: dict, hard: np.ndarray | None, pack):
    cols, rows, era = spec(v)
    if rows == "rand":
        sel = tr["wr"] > 0
        w = tr["wr"].copy()
    else:
        sel = hard | (tr["wr"] > 0)
        w = np.where(hard, 1.0, tr["wr"]).astype(np.float32)
    w = w * (era_weight(pack, tr["p"]) if era else 1.0)
    return cols, sel, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["0", "1", "2", "3", "4"])
    ap.add_argument("--variants", nargs="+", default=["ref"])
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    pack = H.load()
    _, fold_of = P4.split_info(pack)
    t0 = time.time()
    logf = (P5.OUT / "fit.log").open("a", encoding="utf-8")

    def log(msg):
        logf.write(f"[{time.time() - t0:6.0f}s] {msg}\n"); logf.flush()

    preds = {v: {} for v in a.variants}
    evs = {}
    for s in a.splits:
        d = np.load(P5.OUT / f"rows_{s}.npz")
        tr = {k[3:]: d[k] for k in d.files if k.startswith("tr_")}
        ev = {k[3:]: d[k] for k in d.files if k.startswith("ev_")}
        evs[s] = ev
        need_hard = any(spec(v)[1] == "hard" for v in a.variants)
        hard = hard_mask(s, tr, fold_of, a.threads, log) if need_hard else None
        Xe = ev["X"].astype(np.float32)
        for v in a.variants:
            cols, sel, w = train_rows(v, tr, hard, pack)
            m = fit(tr["X"][sel][:, cols].astype(np.float32), tr["y"][sel], w[sel], a.threads)
            m.save_model(str(P5.MODELS / f"multi5_{v}_{s}.txt"))
            preds[v][s] = m.predict(Xe[:, cols], num_threads=a.threads).astype(np.float16)
            log(f"split {s} variant {v}: {int(sel.sum())} rows done")
    groups = [("", [s for s in a.splits if s != "fwd"]), ("_fwd", [s for s in a.splits if s == "fwd"])]
    for suffix, ss in groups:
        if not ss:
            continue
        p = np.concatenate([evs[s]["p"] for s in ss])
        order = np.argsort(p)
        parts = []
        for s in ss:
            ev = evs[s]
            for i in range(len(ev["p"])):
                parts.append((int(ev["p"][i]), s, slice(ev["ptr"][i], ev["ptr"][i + 1])))
        parts.sort(key=lambda x: x[0])
        lens = np.array([sl.stop - sl.start for _, _, sl in parts])
        common = dict(p=np.array([x[0] for x in parts]), ptr=np.r_[0, np.cumsum(lens)],
                      fold=np.array([fold_of[x[0]] for x in parts]),
                      rule_ok=np.concatenate([evs[s]["ok"][sl] for _, s, sl in parts]),
                      t=np.concatenate([evs[s]["t"][sl] for _, s, sl in parts]),
                      y=np.concatenate([evs[s]["y"][sl] for _, s, sl in parts]),
                      norm=np.concatenate([evs[s]["norms"][sl] for _, s, sl in parts]),
                      acc=np.concatenate([evs[s]["acc"][sl] for _, s, sl in parts]))
        assert np.array_equal(np.sort(p), common["p"]) and len(order) == len(parts)
        for v in a.variants:
            P = np.concatenate([preds[v][s][sl] for _, s, sl in parts])
            np.savez(P5.OUT / f"oof_{v}{suffix}.npz", P=P, leaky=np.zeros(len(parts), bool), **common)
    log("saved")


if __name__ == "__main__":
    main()
