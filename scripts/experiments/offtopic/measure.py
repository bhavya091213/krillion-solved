"""How often are the live points3 guesses off-topic on dev (steps 2-3 of the off-topic study)?

Baseline = live points3 ordering (sequence DP, points utility, one safe try, rule fix) on the out-of-fold
probabilities of all.npz, at 16 and 6 tries. Per guess: label-free topicality (top-3 neighbour membership,
cosine to the parsed head phrase, head-phrase-retrieval membership) and, for measurement only, whether it is
accepted. Then the characteristics of rejected vs accepted guesses.

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\measure.py  -> data/experiments/offtopic/measure.json, base.npz
"""

from __future__ import annotations

import json

import numpy as np

import topic_common as T

TRIES = (16, 6)


def main() -> None:
    D = T.load()
    d, tp, pack, cats = D["d"], D["tp"], D["pack"], D["cats"]
    n = len(d["p"])
    sizes = pack["sizes"]
    cnt = D["tiers"]["cnt"]
    seqs = np.full((n, 16), -1, np.int64)
    out_t = {}
    for T_ in TRIES:
        tiers = np.empty(n, np.int8)
        for i in range(n):
            s = T.rows(D, i)
            tr, seq = T.play_round(d["P"][s], d["rule_ok"][s], d["t"][s], T_)
            tiers[i] = tr
            if T_ == 16:
                seqs[i, :len(seq)] = seq
        out_t[T_] = tiers
    np.savez(T.OUT / "base.npz", seq16=seqs, tier16=out_t[16], tier6=out_t[6])
    # per-guess table for the 16-try list
    G = []
    for i in range(n):
        s = T.rows(D, i)
        sq = seqs[i][seqs[i] >= 0]
        lo = s.start
        P = d["P"][s].astype(np.float64)
        t = d["t"][s]
        nbs, nb = tp["nbs"][i], tp["nb"][i]
        mem = tp["mem"][lo + sq]
        M = ((mem[:, None] >> np.arange(40, dtype=np.uint64)) & np.uint64(1)).astype(bool)
        best = np.where(M, nbs[None, :], -1).max(1)
        first = np.where(M.any(1), M.argmax(1), 99)
        nbsize = sizes[nb]
        sup_min_size = np.where(M, nbsize[None, :], 10 ** 9).min(1)
        norms = tp["norm"][lo + sq]
        acc_set = int((t >= 0).sum())
        for k, j in enumerate(sq.tolist()):
            G.append(dict(i=i, k=k, acc=int(t[j] >= 0), tier=int(t[j]), a=float(P[j, 1:].sum()),
                          deep=float(P[j, 3:].sum()), top3=bool(M[k, :3].any()), top1=bool(M[k, 0]),
                          first=int(first[k]), gap=float(nbs[0] - best[k]) if best[k] > -1 else 9.0,
                          size_ratio=float(sup_min_size[k] / max(np.median(nbsize[:3]), 1)) if best[k] > -1 else -1,
                          head=int(tp["hmem"][lo + j] & 7 > 0), cos_head=float(tp["cos_head"][lo + j]),
                          cos_c3=float(tp["cos_c3"][lo + j]), np_=int(pack["norm_np"][norms[k]]),
                          n_deep=int(cnt[norms[k], 2] + cnt[norms[k], 3]), n_all=int(cnt[norms[k]].sum()),
                          acc_set=acc_set))
    keys = list(G[0])
    A = {k: np.array([g[k] for g in G]) for k in keys}
    np.savez(T.OUT / "guesses16.npz", **A)
    w = (~d["leaky"])
    res = {"n_prompts": int(n), "n_clean": int(w.sum())}
    # --- step 2: prevalence by category (clean pool and all dev)
    tab = {}
    for c in ["ALL"] + sorted(set(cats.tolist())):
        for poolname, pm in (("clean", w), ("all", np.ones(n, bool))):
            ps = np.flatnonzero(pm & ((cats == c) | (c == "ALL")))
            if len(ps) == 0:
                continue
            gm = np.isin(A["i"], ps)
            g6 = gm & (A["k"] < 6)
            per_p = lambda m, key: np.array([A[key][m & (A["i"] == p)].mean() for p in ps])  # noqa: E731
            acc16 = per_p(gm, "acc")
            row = dict(n=int(len(ps)),
                       pts16=float(np.mean(T.units(out_t[16][ps])) * 5), pts6=float(np.mean(T.units(out_t[6][ps])) * 5),
                       none16=float(np.mean(out_t[16][ps] < 0)), none6=float(np.mean(out_t[6][ps] < 0)),
                       acc_share16=float(acc16.mean()), acc_share6=float(A["acc"][g6].mean()),
                       zero16=float(np.mean(acc16 == 0)),
                       zero16_ge50=float(np.mean((acc16 == 0) & (A["acc_set"][np.searchsorted(A["i"], ps)] >= 50))),
                       top3_share16=float(A["top3"][gm].mean()), top3_share6=float(A["top3"][g6].mean()),
                       head_share16=float(A["head"][gm].mean()),
                       coshead16=float(A["cos_head"][gm].mean()),
                       pred_a16=float(A["a"][gm].mean()))
            tab[f"{c}/{poolname}"] = row
            print(f"{c:12s} {poolname:5s} n={row['n']:4d} pts16 {row['pts16']:5.1f} none16 {row['none16']:.2f} "
                  f"acc16 {row['acc_share16']:.2f} predA16 {row['pred_a16']:.2f} zero16 {row['zero16']:.2f} "
                  f"zero16&>=50 {row['zero16_ge50']:.2f} top3 {row['top3_share16']:.2f}/{row['top3_share6']:.2f} "
                  f"head {row['head_share16']:.2f} cos_head {row['coshead16']:.3f} | pts6 {row['pts6']:.1f}", flush=True)
    res["prevalence"] = tab
    # --- step 3: what rejected guesses have in common (all dev guesses, 16-try lists, excluding the safe try)
    m = A["k"] < 15
    acc, rej = m & (A["acc"] == 1), m & (A["acc"] == 0)
    feats = {}
    for name, f in dict(top1=A["top1"], top3=A["top3"], head8top3=A["head"] == 1,
                        gap_gt_05=A["gap"] > 0.05, gap_gt_10=A["gap"] > 0.10, pool_only=A["gap"] > 5,
                        big_lists_only=A["size_ratio"] > 10, deep_pred_gt_08=A["deep"] > 0.8,
                        a_pred_gt_08=A["a"] > 0.8, generic_np_gt_100=A["np_"] > 100,
                        deep_elsewhere_ge5=A["n_deep"] >= 5, cos_head_lt_05=A["cos_head"] < 0.5).items():
        feats[name] = dict(rej=float(f[rej].mean()), acc=float(f[acc].mean()),
                           acc_rate=float(A["acc"][m & f].mean()) if (m & f).any() else None,
                           acc_rate_not=float(A["acc"][m & ~f].mean()) if (m & ~f).any() else None)
        print(f"  {name:18s} share of rejected {feats[name]['rej']:.2f} of accepted {feats[name]['acc']:.2f} "
              f"acc-rate with {feats[name]['acc_rate']} without {feats[name]['acc_rate_not']}", flush=True)
    # calibration: predicted P(accepted) vs actual, by bucket of predicted deep share
    cal = {}
    for lo_, hi_ in ((0, .5), (.5, .8), (.8, .9), (.9, 1.01)):
        b = m & (A["a"] >= lo_) & (A["a"] < hi_)
        if b.any():
            cal[f"{lo_}-{hi_}"] = dict(n=int(b.sum()), pred=float(A["a"][b].mean()), actual=float(A["acc"][b].mean()))
    res["features"], res["calibration"] = feats, cal
    print("calibration", cal)
    (T.OUT / "measure.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
