"""Leak-free per-fold pipeline (points4): acceptance pre-rank model, candidate cap, tier models, OOF predictions.

For outer dev fold f (history = the other four folds, points4_hist.FoldHistory):
  1. acceptance model: up to 700 history prompts, uncapped candidates from history minus the prompt (and its
     identical-text twins), accept.py features / sampling / parameters  -> data/models/points4/accept_f<f>.txt
  2. every dev prompt: candidates, cap 10,000 by that model, points features (counts from history minus the
     excluded prompts), label. History prompts -> training rows (points_data sampling and weights); fold-f prompts
     -> full evaluation rows (norm id per row, label, raw tier, rule check).
  3. tier models on the training rows, points2 recipe (multi5, points_model.BASE, 200 rounds):
       base    the 30 points features
       noloo   without the 7 answer-tier count columns (n_common .. share_kr, log_np)
       inner   counts of a training row recomputed from history minus the row's own inner fold (x scale to the
               full history size), so count + label is no longer constant per answer; eval rows unchanged
     -> data/models/points4/multi5_<variant>_f<f>.txt
Saved: data/live/points4/fold<f>.npz (eval rows incl. features float16 and P per variant; training rows with
norm ids, prompt, weights).

    python scripts/live/points4_build.py 0 [1 2 3 4] [--threads 5]
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np

import config as K
import accept as A
import history as H
import points_data as PD
import points_eval as PE
import points_features as PF
import points_model as PM
import points2_rules as R
import points4_hist as P4

LOO_COLS = ["log_np", "n_common", "n_rare", "n_deep", "n_kr", "share_common", "share_kr"]
IX = {n: i for i, n in enumerate(PF.FEATURES)}
N_ACC_PROMPTS = 700


def gen_chunks(fh, pemb, prompts):
    """Yield (p, excluded, uncapped g) for prompts, pools computed 64 at a time on the GPU."""
    for a in range(0, len(prompts), 64):
        chunk = prompts[a:a + 64]
        exs = [fh.excluded(p) for p in chunk]
        pools = fh.pool_top(pemb[chunk], K.N_POOL, [fh.exclusive(e) for e in exs])
        for p, e, pool in zip(chunk, exs, pools):
            yield p, e, fh.generate(pemb, pemb[p].copy(), e, pool)


def train_accept(fh, pemb, f, threads, log) -> lgb.Booster:
    rng = np.random.default_rng(100 + f)
    hist = sorted(fh.hist.tolist())
    pick = sorted(rng.choice(hist, min(N_ACC_PROMPTS, len(hist)), replace=False).tolist())
    X, y = [], []
    for p, e, g in gen_chunks(fh, pemb, pick):
        lab = np.isin(g["norms"], H.prompt_norms(fh.pack, p))
        feats = fh.accept_features(g, e)
        pos, neg = np.flatnonzero(lab), np.flatnonzero(~lab)
        sel = np.r_[rng.choice(pos, min(len(pos), 400), replace=False) if len(pos) else pos,
                    rng.choice(neg, min(len(neg), 800), replace=False)]
        X.append(feats[sel])
        y.append(lab[sel])
    X, y = np.vstack(X), np.concatenate(y)
    log(f"accept rows {len(y)} ({100 * y.mean():.1f}% accepted)")
    m = lgb.train(dict(A.PARAMS, num_threads=threads), lgb.Dataset(X, label=y), A.ROUNDS)
    m.save_model(str(P4.MODELS / f"accept_f{f}.txt"))
    return m


def rule_mask(pack, p, norms) -> np.ndarray:
    rules = R.parse(pack["texts"][p])
    sid = pack["rep"][norms].tolist()
    return np.array([R.check(rules, pack["strings"][s]) for s in sid]) if rules else np.ones(len(sid), bool)


def build_rows(fh, pemb, f, accept, threads, log) -> tuple[dict, dict]:
    pack, tiers = fh.pack, fh.tiers
    rng = np.random.default_rng(3 + f)
    ev_set = {p for p in fh.dev if fh.fold_of[p] == f}
    tmaps = PE.raw_tier_maps(pack, sorted(ev_set))
    tr = dict(X=[], y=[], w=[], p=[], norms=[])
    ev = dict(X=[], y=[], norms=[], acc=[], t=[], ok=[], p=[], ptr=[0], union=[])
    t0 = time.time()
    for i, (p, e, g) in enumerate(gen_chunks(fh, pemb, fh.dev)):
        union = len(g["norms"])
        base = fh.accept_features(g, e)
        acc = accept.predict(base, raw_score=True, num_threads=threads).astype(np.float32)
        keep = np.argsort(-acc, kind="stable")[:PD.CAP]
        g = {**g, **{k: g[k][keep] for k in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
        X = fh.point_features(g, e, union, base[keep])
        y = PF.label(pack, tiers, p, g["norms"])
        if p in ev_set:
            ev["X"].append(X); ev["y"].append(y); ev["norms"].append(g["norms"])
            ev["acc"].append(acc[keep]); ev["p"].append(p); ev["ptr"].append(ev["ptr"][-1] + len(y))
            ev["t"].append(np.array([tmaps[p].get(int(n), -1) for n in g["norms"]], np.int8))
            ev["ok"].append(rule_mask(pack, p, g["norms"])); ev["union"].append(union)
        else:
            pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
            sp = rng.choice(pos, min(len(pos), PD.N_POS), replace=False) if len(pos) else pos
            sn = rng.choice(neg, min(len(neg), PD.N_NEG), replace=False)
            w = np.r_[np.full(len(sp), len(pos) / max(len(sp), 1)), np.full(len(sn), len(neg) / max(len(sn), 1))]
            sel = np.r_[sp, sn]
            tr["X"].append(X[sel]); tr["y"].append(y[sel]); tr["w"].append(w.astype(np.float32))
            tr["p"].append(np.full(len(sel), p)); tr["norms"].append(g["norms"][sel])
        if i % 200 == 0:
            log(f"  rows {i}/{len(fh.dev)} {time.time() - t0:.0f}s")
    tr = {k: np.concatenate(v) if k != "X" else np.vstack(v) for k, v in tr.items()}
    ev = {k: (np.vstack(v) if k == "X" else np.array(v) if k in ("p", "ptr", "union") else np.concatenate(v))
          for k, v in ev.items()}
    return tr, ev


def inner_counts(fh, tr: dict) -> np.ndarray:
    """Training features with the 7 count columns recomputed from history minus the row's own inner fold."""
    pack = fh.pack
    X = tr["X"].copy()
    row_fold = np.array([fh.fold_of[int(p)] for p in tr["p"]])
    pp = np.repeat(np.arange(len(pack["ids"])), np.diff(pack["p_ptr"]))
    grp = fh.tiers["p_group"]
    for j in np.unique(row_fold):
        inner = np.zeros(len(pack["ids"]), bool)
        inner[[p for p in fh.hist if fh.fold_of[p] == j]] = True
        m = inner[pp]
        nm = tr["norms"][row_fold == j]
        np_j = np.bincount(pack["p_norm"][m], minlength=len(pack["rep"]))[nm]
        mg = m & (grp > 0)
        cj = np.zeros((len(pack["rep"]), 4), np.int32)
        np.add.at(cj, (pack["p_norm"][mg], grp[mg] - 1), 1)
        scale = len(fh.hist) / (len(fh.hist) - inner.sum())
        cnt = (fh.cnt[nm] - cj[nm]) * scale
        npr = (fh.np[nm] - np_j) * scale
        acc_n = cnt.sum(1)
        r = np.flatnonzero(row_fold == j)
        X[r, IX["log_np"]] = np.log1p(npr)
        X[r, IX["n_common"]:IX["n_kr"] + 1] = np.log1p(cnt)
        X[r, IX["share_common"]] = cnt[:, 0] / (acc_n + 1)
        X[r, IX["share_kr"]] = cnt[:, 3] / (acc_n + 1)
    return X


def fit_multi5(X, y, w, threads) -> lgb.Booster:
    params = dict(PM.BASE, objective="multiclass", num_class=5, num_threads=threads)
    return lgb.train(params, lgb.Dataset(X, label=y, weight=w), PM.ROUNDS)


def run_fold(f: int, threads: int, pack, tiers, pemb) -> None:
    t0 = time.time()
    logf = (P4.OUT / f"build_f{f}.log").open("w", encoding="utf-8")

    def log(msg):
        logf.write(f"[{time.time() - t0:6.0f}s] {msg}\n")
        logf.flush()

    fh = P4.FoldHistory(pack, tiers, f)
    log(f"fold {f}: history {len(fh.hist)} prompts, {int((fh.np > 0).sum())} norms")
    accept = train_accept(fh, pemb, f, threads, log)
    tr, ev = build_rows(fh, pemb, f, accept, threads, log)
    log(f"train rows {len(tr['y'])}, eval prompts {len(ev['p'])} rows {len(ev['y'])}")
    keep = [i for i, n in enumerate(PF.FEATURES) if n not in LOO_COLS]
    Xe = ev["X"]
    P = {}
    for name, Xtr, cols in (("base", tr["X"], None), ("noloo", tr["X"], keep), ("inner", inner_counts(fh, tr), None)):
        b = fit_multi5(Xtr if cols is None else Xtr[:, cols], tr["y"], tr["w"], threads)
        b.save_model(str(P4.MODELS / f"multi5_{name}_f{f}.txt"))
        P[name] = b.predict(Xe if cols is None else Xe[:, cols], num_threads=threads).astype(np.float16)
        log(f"model {name} done")
    ev["X"] = ev["X"].astype(np.float16)
    np.savez(P4.OUT / f"fold{f}.npz", **{f"ev_{k}": v for k, v in ev.items()},
             **{f"P_{k}": v for k, v in P.items()}, **{f"tr_{k}": v for k, v in tr.items()})
    log("saved")
    logf.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folds", type=int, nargs="+")
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    P4.OUT.mkdir(parents=True, exist_ok=True)
    P4.MODELS.mkdir(parents=True, exist_ok=True)
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    for f in a.folds:
        run_fold(f, a.threads, pack, tiers, pemb)


if __name__ == "__main__":
    main()
