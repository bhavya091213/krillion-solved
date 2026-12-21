"""points7 evaluation, fold-honest, DEV only (pool7 rows + points7_data.py rounds; locked test never read).

    python scripts/live/points7_eval.py score   -> OOF pool-term Q (data/experiments/pool7/oof7.npz), top-k table,
                                                   calibration of pool terms and history rows (score7.json)
    python scripts/live/points7_eval.py game    -> points6 vs points7 per round and game level (game7.json)
    python scripts/live/points7_eval.py fit     -> serving model data/models/points7/ (all dev prompts with rows)

Folds: the 5 dev folds of split.json; a prompt's pool rows are scored only by models fitted on the other folds'
prompts. The points6 arm is points6_eval.py's "dp" design (cull + engine terms scored by an EngineModel fitted on
the other folds) with the learned re-planning update (adaptive_prep6), as in points6-facts.md; points7 adds the
best MAX_POOL_ROWS pool terms to that same table and re-runs the same order and re-planning.
"""

from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np
import pyarrow.parquet as pq

import config as K
import history as H
import points3_core as P3
import points5_eval as E
import points6_core as C6
import points6_eval as E6
import points7_core as C7
import points5_rulefirst as RF

OUT = K.ROOT / "data" / "experiments" / "pool7"
PTS = E6.PTS
T = 16
COLS = ["prompt", "label", "flags", "gate", "views", "zipf", "n_words", "display"] + \
    [f"rank_{g}" for g in C7.ROUTES] + [f"sim_{g}" for g in C7.SIMS]


def load_rounds() -> list[dict]:
    return pickle.load(open(OUT / "rounds7.pkl", "rb"))["rows"]


def set_cull(all6: list[dict]) -> None:
    for f in range(5):
        tr = [r for r in all6 if r["fold"] != f]
        E6._ALLOWED[f] = {k for k, v in E6.cull_patterns(tr).items() if v <= E6.CULL_RATIO}


def load_rows() -> tuple[dict, list[dict]]:
    """Per prompt n: dict of column arrays (union order). Plus the rounds (same order as prompt_table)."""
    rounds = load_rounds()
    per = {}
    for name in ("primary", "secondary"):
        t = pq.read_table(OUT / f"rows_{name}.parquet", columns=COLS)
        d = {c: t.column(c).to_numpy(zero_copy_only=False) for c in COLS}
        pr = d["prompt"].astype(np.int64)
        cut = np.flatnonzero(np.diff(pr)) + 1
        for seg in np.split(np.arange(len(pr)), cut):
            per[int(pr[seg[0]])] = {c: d[c][seg] for c in COLS}
    return per, rounds


def matrices(per: dict, rounds: list[dict]) -> dict:
    X, y, n_of = {}, {}, {}
    for n, cols in per.items():
        r = rounds[n]
        rc = E6.base_round(r)
        ctx = C7.context(rc, r["text"], r["pattern"], int((cols["rank_e"] >= 0).sum()))
        X[n], y[n] = C7.term_matrix(cols, ctx), cols["label"].astype(np.int64)
    return dict(X=X, y=y)


def score() -> None:
    t0 = time.time()
    per, rounds = load_rows()
    set_cull(E6.load_rounds()["rows"])
    mx = matrices(per, rounds)
    folds = {n: rounds[n]["fold"] for n in per}
    Q = {}
    for f in range(5):
        tr = [n for n in per if folds[n] != f]
        m = C7.PoolModel.fit(np.vstack([mx["X"][n] for n in tr]), np.concatenate([mx["y"][n] for n in tr]))
        for n in per:
            if folds[n] == f:
                Q[n] = m.predict(mx["X"][n])
        print(f"fold {f} done {time.time() - t0:.0f}s", flush=True)
    ns = sorted(Q)
    np.savez(OUT / "oof7.npz", n=np.array(ns), ptr=np.r_[0, np.cumsum([len(Q[n]) for n in ns])],
             Q=np.vstack([Q[n] for n in ns]).astype(np.float32))
    res = dict(topk={}, calib={})
    for sname, sel in (("primary", [n for n in ns if n < 182]), ("secondary", [n for n in ns if n >= 182])):
        res["topk"][sname] = topk(Q, mx["y"], sel)
        res["calib"][sname] = dict(pool=calib(Q, mx["y"], sel), history=calib_hist(rounds, sel))
    (OUT / "score7.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def topk(Q: dict, y: dict, sel: list[int]) -> dict:
    out = {}
    for k in (5, 20, 100):
        lab = np.concatenate([y[n][np.argsort(-(Q[n] @ RF.UPTS), kind="stable")[:k]] for n in sel])
        rnd = np.concatenate([y[n][:k] for n in sel])  # union order (phase-1 round robin) for reference
        out[k] = dict(acc=round(float((lab >= 0).mean()), 4), deep_plus=round(float((lab >= 4).mean()), 4),
                      rare=round(float((lab == 3).mean()), 4), krillion=round(float((lab == 5).mean()), 4),
                      prompts_any=round(float(np.mean([(y[n][np.argsort(-(Q[n] @ RF.UPTS))[:k]] >= 0).any()
                                                       for n in sel])), 3),
                      union_order_acc=round(float((rnd >= 0).mean()), 4))
    return out


def _bins(p: np.ndarray, hit: np.ndarray, deep_p: np.ndarray, deep: np.ndarray) -> list:
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.01]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b)
        if m.sum():
            out.append(dict(bin=f"{a}-{b}", n=int(m.sum()), pred=round(float(p[m].mean()), 4),
                            obs=round(float(hit[m].mean()), 4), pred_deep=round(float(deep_p[m].mean()), 4),
                            obs_deep=round(float(deep[m].mean()), 4)))
    return out


def calib(Q: dict, y: dict, sel: list[int], top: int = 300) -> dict:
    """Pool terms: all rows and the top rows per prompt (the ones merged)."""
    res = {}
    for name, k in (("all", None), (f"top{top}", top)):
        idx = {n: (np.argsort(-(Q[n] @ RF.UPTS), kind="stable")[:k] if k else np.arange(len(Q[n]))) for n in sel}
        q = np.vstack([Q[n][idx[n]] for n in sel])
        t = np.concatenate([y[n][idx[n]] for n in sel])
        res[name] = _bins(q[:, 1:].sum(1), t >= 0, q[:, 3:].sum(1), t >= 4)
    return res


def calib_hist(rounds: list[dict], sel: list[int], top: int = 300) -> dict:
    """History rows of the points6 base round (OOF tier models), top rows by expected points."""
    q, t = [], []
    for n in sel:
        rc = E6.base_round(rounds[n])
        Qh = np.asarray(rc["Q"], np.float64)
        o = np.argsort(-(Qh @ RF.UPTS), kind="stable")[:top]
        q.append(Qh[o]); t.append(np.asarray(rc["t"])[o])
    q, t = np.vstack(q), np.concatenate(t)
    return {f"top{top}": _bins(q[:, 1:].sum(1), t >= 0, q[:, 3:].sum(1), t >= 4)}


# ---------------------------------------------------------------------------------------------- game level
def game(discs=(1.0, 0.5, 0.25, 0.1)) -> None:
    t0 = time.time()
    per, rounds = load_rows()
    all6 = E6.load_rounds()["rows"]
    set_cull(all6)
    z = np.load(OUT / "oof7.npz")
    Qp = {int(n): z["Q"][z["ptr"][i]:z["ptr"][i + 1]].astype(np.float64) for i, n in enumerate(z["n"])}
    models = {}
    for f in range(5):
        X, y, w = E6.training_set([r for r in all6 if r["fold"] != f], False)
        models[f] = C6.EngineModel.fit(X, y, w)
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    arms = ["p6_fix", "p6_ad"] + [f"p7_{d}_{m}" for d in discs for m in ("fix", "ad")]
    out = {k: np.full(len(rounds), -1, np.int8) for k in arms}
    pool_in16 = {d: [] for d in discs}
    for n, r in enumerate(rounds):
        rc = E6.base_round(r)
        if r["terms"]:
            m6 = C6.merge(rc, r["pattern"], r["terms"], models[r["fold"]], r["text"], T)
            t6 = E6.row_tiers(rc, m6, r, False)
        else:
            m6 = {**rc, "src": np.zeros(len(rc["strings"]), np.int8), "n_hist": len(rc["strings"])}
            t6 = np.asarray(rc["t"], np.int8)
        out["p6_fix"][n] = P3.walk(t6, m6["seq"], T)
        out["p6_ad"][n] = E6.adaptive(m6, t6, pack, emb, True)[0]
        for d in discs:
            if n in per:
                Qn = Qp[n].copy()
                Qn[:, 1:] *= d
                Qn[:, 0] = 1 - Qn[:, 1:].sum(1)
                m7 = C7.merge7(m6, list(per[n]["display"]), Qn, r["text"], T)
                t7 = np.r_[t6, per[n]["label"][m7["pool_idx"]].astype(np.int8)]
                pool_in16[d].append(int(sum(m7["src"][j] == 3 for j in m7["seq"][:T])))
                out[f"p7_{d}_fix"][n] = P3.walk(t7, m7["seq"], T)
                out[f"p7_{d}_ad"][n] = E6.adaptive(m7, t7, pack, emb, True)[0]
            else:
                out[f"p7_{d}_fix"][n], out[f"p7_{d}_ad"][n] = out["p6_fix"][n], out["p6_ad"][n]
        if n % 50 == 0:
            print(f"{n}/{len(rounds)} {time.time() - t0:.0f}s", flush=True)
    folds = np.array([r["fold"] for r in rounds])
    pts = lambda v: np.where(v >= 0, PTS[np.clip(v, 0, 5)], 0).astype(np.float64)
    pick = {}
    for mode in ("fix", "ad"):  # discount chosen per fold on the other folds' prompts (mean points per round)
        out[f"p7_cv_{mode}"] = out[f"p7_{discs[0]}_{mode}"].copy()
        for f in range(5):
            o = folds != f
            d = max(discs, key=lambda d: pts(out[f"p7_{d}_{mode}"][o]).mean())
            pick[f"{mode}{f}"] = d
            out[f"p7_cv_{mode}"][folds == f] = out[f"p7_{d}_{mode}"][folds == f]
    print("cv discount per fold", pick, flush=True)
    np.savez(OUT / "game7.npz", **out)
    res = report(rounds, out, list(discs) + ["cv"], pool_in16)
    res["cv_pick"] = pick
    (OUT / "game7.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def report(rounds: list[dict], out: dict, discs, pool_in16) -> dict:
    nb1 = np.array([float(np.asarray(E6.base_round(r)["neighbour_sims"])[0]) for r in rounds])
    import points3_rules as PR
    lit = np.array([bool(PR.RuleSet.parse(r["text"]).literal) for r in rounds])
    prim = np.arange(len(rounds)) < 182
    groups = dict(primary=prim, secondary=~prim, pooled=np.ones(len(rounds), bool),
                  weak_nb=nb1 < 0.80, rule=lit & (nb1 >= 0.80), rest=~lit & (nb1 >= 0.80))
    pts = lambda v: np.where(v >= 0, PTS[np.clip(v, 0, 5)], 0).astype(np.float64)
    res = dict(pool_in16_mean={str(d): float(np.mean(v)) for d, v in pool_in16.items()}, groups={}, game={})
    for g, msk in groups.items():
        blk = {"n": int(msk.sum())}
        for mode in ("fix", "ad"):
            ref = pts(out[f"p6_{mode}"][msk])
            blk[f"p6_{mode}"] = round(float(ref.mean()), 1)
            for d in discs:
                dv = pts(out[f"p7_{d}_{mode}"][msk]) - ref
                blk[f"p7_{d}_{mode}"] = dict(pts=round(float(ref.mean() + dv.mean()), 1), d=round(float(dv.mean()), 2),
                                             se=round(float(dv.std(ddof=1) / np.sqrt(len(dv))), 2),
                                             changed=int((out[f"p7_{d}_{mode}"][msk] != out[f"p6_{mode}"][msk]).sum()))
        res["groups"][g] = blk
        print(g, json.dumps(blk), flush=True)
    for g in ("primary", "secondary", "pooled"):
        idx = np.flatnonzero(groups[g])
        for mode in ("fix", "ad"):
            for d in discs:
                r = E.paired(out[f"p6_{mode}"][None], out[f"p7_{d}_{mode}"][None], idx, 0)
                res["game"][f"{g} {mode} disc{d}"] = r
                print(f"{g:9s} {mode} disc {d}: P500 {r['ref']['p500'] * 100:.1f} -> {r['var']['p500'] * 100:.1f} "
                      f"({r['d_p500'] * 100:+.2f} +- {r['d_p500_se'] * 100:.2f}), mean {r['ref']['mean']:.1f} -> "
                      f"{r['var']['mean']:.1f} ({r['d_mean']:+.1f} +- {r['d_mean_se']:.1f}), empty "
                      f"{r['none_ref'] * 100:.1f}% -> {r['none_var'] * 100:.1f}%", flush=True)
    return res


def fit(disc: float) -> None:
    per, rounds = load_rows()
    set_cull(E6.load_rounds()["rows"])
    mx = matrices(per, rounds)
    ns = sorted(per)
    m = C7.PoolModel.fit(np.vstack([mx["X"][n] for n in ns]), np.concatenate([mx["y"][n] for n in ns]))
    m.disc = disc
    m.save(extra=dict(trained_on=f"{len(ns)} dev prompts (pool7 primary + secondary rows), "
                                 f"{sum(len(mx['y'][n]) for n in ns)} rows", built=time.strftime("%Y-%m-%d %H:%M")))
    print("saved", C7.MODEL_DIR, "disc", disc)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        score()
    elif cmd == "game":
        game()
    elif cmd == "fit":
        fit(float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
