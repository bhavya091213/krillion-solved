"""Offline test of topicality gates on the game metric at 16 tries (step 4 of the off-topic study).

Each gate marks candidate rows as off-topic from label-free signals (topic.npz) and keeps a fraction f of their
accepted probability (f = 0: dropped) before the live points3 ordering (sequence DP, points utility, 1 safe
try, rule fix). Families (thresholds x f in {0, 0.1, 0.3}):
  head    cosine to the parsed head phrase < thr
  c3      cosine to the centroid of the top-3 neighbours' answers < thr
  topk    not listed by any of the k most similar neighbour prompts
  floor   best supporting neighbour similarity < top-1 similarity - delta (pool-only rows always gated)
  hret    not listed by any of the top-k prompts retrieved with "Name a <head phrase>"
  topk|head  not (top-k member or cos_head >= thr)
Scope: applied to every prompt, or only to type-only prompts. The (thr, f) of each family is cross-fitted by dev
fold on the clean pool by P500 (a fold's prompts use the choice made on the other four folds).

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\fix_eval.py [--tries 16] -> fixes_T16.npz, fixes_T16.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import topic_common as T

FACTORS = (0.0, 0.1, 0.3)
FAMILIES = {
    "head": [("head", x) for x in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)],
    "c3": [("c3", x) for x in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80)],
    "topk": [("topk", k) for k in (1, 2, 3, 5, 10)],
    "floor": [("floor", x) for x in (0.02, 0.05, 0.08, 0.12, 0.20)],
    "hret": [("hret", k) for k in (1, 3, 8)],
    "topk|head": [("topk|head", (k, x)) for k in (1, 3) for x in (0.50, 0.60)],
}
CONFIGS = [(fam, g, f) for fam, gs in FAMILIES.items() for g in gs for f in FACTORS]
_D: dict = {}


def gate(tp, lo, hi, i, kind, x) -> np.ndarray:
    if kind == "head":
        return tp["cos_head"][lo:hi].astype(np.float32) < x
    if kind == "c3":
        return tp["cos_c3"][lo:hi].astype(np.float32) < x
    mem = tp["mem"][lo:hi]
    if kind == "topk":
        return (mem & np.uint64((1 << x) - 1)) == 0
    if kind == "floor":
        nbs = tp["nbs"][i]
        ok = nbs >= nbs[0] - x
        mask = np.uint64(sum(1 << k for k in range(40) if ok[k]))
        return (mem & mask) == 0
    if kind == "hret":
        return (tp["hmem"][lo:hi] & np.uint8((1 << x) - 1)) == 0
    if kind == "topk|head":
        k, thr = x
        return ((mem & np.uint64((1 << k) - 1)) == 0) & (tp["cos_head"][lo:hi].astype(np.float32) < thr)
    raise ValueError(kind)


def work(args) -> np.ndarray:
    idx, tries = args
    if not _D:
        _D["d"] = dict(np.load(T.K.LIVE / "points3" / "all.npz"))
        _D["tp"] = dict(np.load(T.OUT / "topic.npz"))
    d, tp = _D["d"], _D["tp"]
    out = np.empty((len(CONFIGS) + 1, len(idx)), np.int8)
    for c, i in enumerate(idx):
        lo, hi = int(d["ptr"][i]), int(d["ptr"][i + 1])
        P, ok, t = d["P"][lo:hi], d["rule_ok"][lo:hi], d["t"][lo:hi]
        out[0, c] = T.play_round(P, ok, t, tries)[0]
        cache = {}
        for k, (fam, (kind, x), f) in enumerate(CONFIGS, start=1):
            key = (kind, x)
            if key not in cache:
                cache[key] = gate(tp, lo, hi, i, kind, x)
            out[k, c] = T.play_round(P, ok, t, tries, cache[key], f)[0]
    return out


def cv_pick(U: np.ndarray, cand: list[int], w: np.ndarray, fold: np.ndarray) -> np.ndarray:
    pick = np.zeros(U.shape[1], np.int64)
    for j in range(5):
        m = (fold != j) & (w > 0)
        sc = [T.G.summary(T.G.game_dist(T.G.pmf(U[k, m], w[m])))["p500"] for k in cand]
        pick[fold == j] = cand[int(np.argmax(sc))]
    return pick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    path = T.OUT / f"fixes_T{args.tries}.npz"
    if path.exists():
        tiers = np.load(path)["tiers"]
    else:
        n = len(np.load(T.K.LIVE / "points3" / "all.npz")["p"])
        chunks = [list(range(a, min(a + 40, n))) for a in range(0, n, 40)]
        with ProcessPoolExecutor(args.workers) as ex:
            parts = list(ex.map(work, [(c, args.tries) for c in chunks]))
        tiers = np.concatenate(parts, 1)
        np.savez(path, tiers=tiers, configs=np.array([f"{a}|{b}|{c}" for a, b, c in CONFIGS]))
    D = T.load()
    d, cats, pl = D["d"], D["cats"], D["pools"]
    fold = d["fold"]
    U = T.units(tiers)
    base = U[0]
    is_type = cats == "type"
    rep = {}
    for poolname in ("clean", "games"):
        w = pl["clean"] if poolname == "clean" else pl["all"]
        for scope in ("all", "type"):
            for fam, gs in FAMILIES.items():
                cand = [k for k, c in enumerate(CONFIGS, start=1) if c[0] == fam]
                Us = U.copy()
                if scope == "type":
                    Us[1:, ~is_type] = base[~is_type]
                pick = cv_pick(Us, cand, pl["clean"], fold)  # always tuned on the clean pool
                u = Us[pick, np.arange(len(pick))]
                chosen = [CONFIGS[k - 1] for k in np.unique(pick)]
                if poolname == "clean":
                    r = T.game_metrics(u, w, base)
                else:
                    tot = 5 * u[pl["games"]].sum(1)
                    tot0 = 5 * base[pl["games"]].sum(1)
                    r = dict(p500=float(np.mean(tot >= 500)), mean=float(tot.mean()), d=float(np.mean(tot >= 500) - np.mean(tot0 >= 500)),
                             dmean=float(tot.mean() - tot0.mean()), dmean_se=float(np.std(tot - tot0) / np.sqrt(len(tot))),
                             none=float(np.mean(u[pl["games"]] == 0)))
                tm = is_type & (w > 0)
                r["type_pts"] = float(5 * u[tm].mean())
                r["type_none"] = float(np.mean(u[tm] == 0))
                r["chosen"] = [str(c) for c in chosen]
                rep[f"{poolname}/{scope}/{fam}"] = r
                print(f"{poolname:5s} {scope:4s} {fam:10s} P500 {100 * r['p500']:5.1f} d {100 * r['d']:+5.1f}"
                      f"{'+-%.1f' % (100 * r['d_se']) if 'd_se' in r else ''} mean {r['mean']:5.1f} "
                      f"dmean {r['dmean']:+5.1f}+-{r['dmean_se']:.1f} none {r['none']:.3f} type pts {r['type_pts']:.1f} "
                      f"none {r['type_none']:.2f} chosen {r['chosen'][:3]}", flush=True)
        if poolname == "clean":
            r = T.game_metrics(base, w)
            print(f"baseline clean P500 {100 * r['p500']:.1f}+-{100 * r['se']:.1f} mean {r['mean']:.1f} none {r['none']:.3f} "
                  f"type pts {5 * base[is_type & (w > 0)].mean():.1f}", flush=True)
            rep["clean/baseline"] = r
    # in-sample per config (clean pool), for reading only
    w = pl["clean"]
    rows = []
    for k, c in enumerate(CONFIGS, start=1):
        for scope in ("all", "type"):
            u = U[k].copy()
            if scope == "type":
                u[~is_type] = base[~is_type]
            s = T.G.summary(T.G.game_dist(T.G.pmf(u, w)))
            rows.append(dict(config=str(c), scope=scope, p500=s["p500"], mean=s["mean"], none=float((w * (u == 0)).sum() / w.sum())))
    rep["in_sample"] = rows
    best = sorted(rows, key=lambda r: -r["p500"])[:8]
    for r in best:
        print(f"  in-sample {r['scope']:4s} {r['config']:40s} P500 {100 * r['p500']:.1f} mean {r['mean']:.1f} none {r['none']:.3f}")
    (T.OUT / f"fixes_T{args.tries}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
