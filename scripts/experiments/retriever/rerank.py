"""Recall of the retrieval scores and of a fold-honest LightGBM re-ranker over their union.

    python rerank.py wiki|hist [T]
      -> data/experiments/retriever/recall_<pool>.json, D:\\Data\\krillion-solved\\retriever\\ranked_<pool>.npz

Candidates per prompt: union of the top-T rows (default 3000) of every retrieval score. Features: every score
(re-computed for the whole union), its gap to the prompt's best value, its rank, string shape (length, words,
digits, capitalised share), Wikipedia page views (pv4; history strings looked up by name key) and the number of
training-fold prompts that accepted the string (name key; folds other than the evaluated one only).
Two re-rankers per evaluated fold, trained on the other folds' prompts: "acc" (any accepted) and "deep" (tier >= 4,
Krillions weighted 3x). Labels come only from the evaluated prompt's answer list and are never features.
Recall at N counts distinct name keys of the truth found among the first N distinct candidate keys.
"""

from __future__ import annotations

import json
import sys
import time

import lightgbm as lgb
import numpy as np

import rcommon as R
import retrieve as RT

NS = (500, 2000, 10000)
K_VOTE = 40


def truth(D, p):
    t = {}
    for r, tier in zip(D["ans_rows"][p].tolist(), D["ans_tier"][p].tolist()):
        k = R.name_key(D["hstr"][r])
        t[k] = max(t.get(k, -1), tier)
    return t


def fold_counts(D):
    kid, rows = {}, []
    for p in range(len(D["ids"])):
        ks = {kid.setdefault(R.name_key(D["hstr"][r]), len(kid)) for r in np.unique(D["ans_rows"][p]).tolist()}
        rows.append(np.fromiter(ks, np.int64))
    C = np.zeros((len(kid), 5), np.int16)
    for p, ks in enumerate(rows):
        C[ks, D["fold"][p]] += 1
    return kid, C


def recall(keys_ranked, t, tiers_min):
    want = {k for k, v in t.items() if v >= tiers_min}
    if not want:
        return None
    seen, out, hits = set(), {}, 0
    ns = list(NS)
    for k in keys_ranked:
        if k in seen:
            continue
        seen.add(k)
        hits += k in want
        if len(seen) == ns[0]:
            out[ns.pop(0)] = hits
            if not ns:
                break
    for n in ns:
        out[n] = hits
    return {n: (h, len(want)) for n, h in out.items()}


def string_feats(strings, pv):
    out = np.zeros((len(strings), 4 + 4), np.float32)
    for i, s in enumerate(strings):
        w = s.split()
        out[i, :4] = (len(s), len(w), any(ch.isdigit() for ch in s), np.mean([x[:1].isupper() for x in w]) if w else 0)
    out[:, 4:] = pv
    return out


def build(which, T):
    D = R.load()
    top = np.load(R.BIG / f"top_{which}.npz")
    idx = top["idx"]
    Q = np.load(R.OUT / "queries.npz")
    Qs = np.stack([Q[k] for k in RT.SINGLE], 1).astype(np.float32)
    Nb, Wn = Q["nbr"].astype(np.float32), RT.nbr_weights(Q["nbr_sim"])
    import wiki_pool
    pool = wiki_pool.load()
    emb = pool.emb if which == "wiki" else R.answer_emb()
    text = (lambda r: pool.strings[r]) if which == "wiki" else (lambda r: D["hstr"][r])
    kid, C = fold_counts(D)
    tt = [truth(D, q) for q in range(len(D["ids"]))]
    nbrs = []
    for p in range(len(D["ids"])):
        m = R.train_mask(D, D["fold"][p])
        sims = D["pemb"][m] @ D["pemb"][p]
        o = np.argsort(-sims)[:K_VOTE]
        nbrs.append((np.flatnonzero(m)[o], sims[o]))
    feats, labels, groups, cand = [], [], [], []
    t0 = time.time()
    for p in range(len(D["ids"])):
        u = np.unique(idx[p, :, :T])
        E = np.asarray(emb[u], np.float32)
        sc = RT.score_block(Qs[[p]], Nb[[p]], Wn[[p]], E)[0].T          # [n, S]
        rank = np.full((len(u), sc.shape[1]), RT.M, np.float32)
        for s in range(sc.shape[1]):
            pos = np.searchsorted(u, idx[p, s])
            ok = (pos < len(u)) & (u[np.minimum(pos, len(u) - 1)] == idx[p, s])
            rank[pos[ok], s] = np.flatnonzero(ok)
        strs = [text(r) for r in u.tolist()]
        keys = [R.name_key(s) for s in strs]
        if which == "wiki":
            pv = pool.pv4[u]
        else:
            pr = [pool.index_of(s) for s in strs]
            pv = np.array([pool.pv4[i] if i is not None else np.zeros(4) for i in pr], np.float32)
        cnt = np.array([C[kid[k]] if k in kid else np.zeros(5) for k in keys], np.float32)
        cnt_tr = cnt.sum(1) - cnt[:, D["fold"][p]]
        for tw in D["twins"][p]:          # identical-text prompts in other folds must not leak their list
            if D["fold"][tw] != D["fold"][p]:
                tk = {R.name_key(D["hstr"][r]) for r in np.unique(D["ans_rows"][tw]).tolist()}
                cnt_tr -= np.array([k in tk for k in keys], np.float32)
        V = np.zeros((len(keys), 4), np.float32)   # votes of the K_VOTE most similar training prompts
        for q, sim in zip(*nbrs[p]):
            tq = tt[q]
            hit = np.array([tq.get(k, -1) for k in keys], np.float32)
            V[:, 0] += sim * (hit >= 0); V[:, 1] += hit >= 0
            V[:, 2] = np.maximum(V[:, 2], sim * (hit >= 0)); V[:, 3] += sim * (hit + 1) / 6
        X = np.c_[V, sc, sc - sc.max(0), np.log1p(rank), string_feats(strs, pv), np.log1p(np.maximum(cnt_tr, 0))]
        t = truth(D, p)
        lab = np.array([t.get(k, -1) for k in keys], np.int8)
        feats.append(X.astype(np.float32)); labels.append(lab); groups.append(p); cand.append((u, keys))
        if p % 200 == 0:
            print(f"  features {p} {time.time() - t0:.0f}s", flush=True)
    rowkey = [R.name_key(x) for x in pool.strings] if which == "wiki" else {r: R.name_key(x) for r, x in D["hstr"].items()}
    return D, feats, labels, cand, rowkey


def main() -> None:
    which = sys.argv[1]
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    t0 = time.time()
    D, feats, labels, cand, rowkey = build(which, T)
    top = np.load(R.BIG / f"top_{which}.npz")
    scores = [str(s) for s in top["scores"]]
    tidx = top["idx"]
    P = len(D["ids"])
    pred = {m: [None] * P for m in ("acc", "deep")}
    rng = np.random.default_rng(0)
    for f in range(5):
        tr = np.flatnonzero(R.train_mask(D, f))
        ev = np.flatnonzero(D["fold"] == f)
        Xs, ys = [], []
        for p in tr:
            neg = np.flatnonzero(labels[p] < 0)
            keep = np.r_[np.flatnonzero(labels[p] >= 0), rng.choice(neg, min(len(neg), 1500), replace=False)]
            Xs.append(feats[p][keep]); ys.append(labels[p][keep])
        X, y = np.concatenate(Xs), np.concatenate(ys)
        for m in ("acc", "deep"):
            lab = (y >= 0) if m == "acc" else (y >= 4)
            w = np.where(y == 5, 3.0, 1.0) if m == "deep" else None
            ds = lgb.Dataset(X, lab.astype(int), weight=w)
            bst = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, num_threads=4,
                                 verbose=-1), ds, 300)
            for p in ev:
                pred[m][p] = bst.predict(feats[p], num_threads=4)
        print(f"  fold {f} trained {time.time() - t0:.0f}s", flush=True)
    res = {}
    orders = {s: ("score", i) for i, s in enumerate(scores)}
    orders.update({"rerank_acc": ("pred", "acc"), "rerank_deep": ("pred", "deep")})
    for name, (kind, v) in orders.items():
        agg = {lvl: {n: [0, 0] for n in NS} for lvl in ("krillion", "deep", "any")}
        for p in range(P):
            u, keys = cand[p]
            if kind == "score":
                ranked = [rowkey[r] for r in tidx[p, v].tolist()]   # full top-M list, own order
            else:
                ranked = [keys[i] for i in np.argsort(-pred[v][p], kind="stable")]
            t = truth(D, p)
            for lvl, tmin in (("krillion", 5), ("deep", 4), ("any", 0)):
                r = recall(ranked, t, tmin)
                if r:
                    for n, (h, w) in r.items():
                        agg[lvl][n][0] += h; agg[lvl][n][1] += w
        res[name] = {lvl: {n: a[0] / max(a[1], 1) for n, a in d.items()} for lvl, d in agg.items()}
        r = res[name]
        print(f"{name:12s} K " + " ".join(f"{100 * r['krillion'][n]:5.1f}" for n in NS)
              + "  deep " + " ".join(f"{100 * r['deep'][n]:5.1f}" for n in NS)
              + "  any " + " ".join(f"{100 * r['any'][n]:5.1f}" for n in NS), flush=True)
    (R.OUT / f"recall_{which}.json").write_text(json.dumps(dict(T=T, res=res), indent=1), encoding="utf-8")
    order_acc = [cand[p][0][np.argsort(-pred["acc"][p], kind="stable")][:2000] for p in range(P)]
    order_deep = [cand[p][0][np.argsort(-pred["deep"][p], kind="stable")][:2000] for p in range(P)]
    p_acc = [np.sort(pred["acc"][p])[::-1][:2000] for p in range(P)]
    np.savez(R.BIG / f"ranked_{which}.npz", ids=np.array(D["ids"]), acc=np.array(order_acc, dtype=object),
             deep=np.array(order_deep, dtype=object), p_acc=np.array(p_acc, dtype=object))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
