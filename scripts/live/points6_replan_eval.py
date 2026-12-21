"""Closed sets and engine re-planning for points6: fold-honest fit and evaluation on DEV fact prompts only
(data/experiments/points6/rounds.pkl from points6_data.py; locked test, data/fresh and data/live/day-15* never read).
docs/wiki/experiments/points6-facts.md, "Closed sets and engine re-planning".

    python scripts/live/points6_replan_eval.py rounds   -> data/experiments/points6/replan_eval.json/.npz
    python scripts/live/points6_replan_eval.py game     -> replan_game.json (P(500+), mean game, empty rounds)
    python scripts/live/points6_replan_eval.py fit      -> data/models/points6/replan.json (serving)

Re-planning factors (recalibrating the points5 learned update): along each training prompt's fixed points6 order,
at every step where all earlier guesses were rejected, the remaining engine-only rows' outcomes vs the learned
update's P(accepted) (bucketed by rejected engine-only rows kE and rejected history rows kH, separable fit), and the
remaining history rows' outcomes vs the learned update (bucketed by kE). Ratio of sums, each prompt-step weight 1,
shrunk toward 1 (pooled) or toward pooled (per pattern). Fold-honest: each prompt is scored with factors, engine
model and tier prior fitted on the other four folds.
"""

from __future__ import annotations

import json
import re
import sys
import time

import numpy as np

import config as K
import history as H
import points3_core as P3
import points5_adaptive_play as AP5
import points5_eval as E
import points6_closed as CL
import points6_core as C6
import points6_eval as E6
import points6_replan as RP

OUT = E6.OUT
T = 16
KM = RP.KMAX
TAU_POOL, TAU_PAT = 0.5, 2.0
CLIP = (0.02, 5.0)
# dev prompts whose wording defines an exact set (hand list for the closed-set check; production uses the fact API
# flag or the ranking rule only)
HAND_CLOSED = re.compile(r"\bcountr(y|ies)\b|\bcapital\b|\b(NFL|NBA|MLB) team\b|Premier League club|"
                         r"\bcity\b.*\b(over|more than) [\d,]+ (people|million)", re.I)


def pts_of(t) -> np.ndarray:
    t = np.asarray(t)
    return np.where(t >= 0, E6.PTS[np.clip(t, 0, 5)], 0).astype(np.float64)


def play(prep: dict, t: np.ndarray) -> tuple[int, float]:
    """(raw tier or -1, max ms per step) for one round under the play-time code; asserts no repeated guess."""
    rows = prep.pop("rows")
    st = AP5.start_from(prep)
    g, seen = AP5.next_guess(st, None), set()
    while g is not None:
        assert g not in seen, "re-planning repeated a guess"
        seen.add(g)
        if t[rows[st["last"]]] >= 0:
            return int(t[rows[st["last"]]]), max(st["ms"])
        g = AP5.next_guess(st, "rejected")
    return -1, max(st["ms"]) if st["ms"] else 0.0


def records(m: dict, tm: np.ndarray, pack, emb) -> dict:
    """Per-bucket weighted sums (A = predicted, Y = observed) along three orders (see module docstring)."""
    prep = C6.adaptive_prep6(m, pack, emb, T, "dev")
    rows = prep.pop("rows")
    st = AP5.start_from(prep)
    pr, upd = st["pr"], st["upd"]
    src = np.asarray(m["src"])[rows]
    eng = src == 1
    y = tm[rows] >= 0
    fixed = [int(j) for j in prep["fixed"]]
    eo = np.flatnonzero(eng)
    ho = np.flatnonzero(~eng)
    paths = (fixed, eo[np.argsort(-pr.e[eo], kind="stable")].tolist(), ho[np.argsort(-pr.e[ho], kind="stable")].tolist())
    rE = np.zeros((KM + 1, KM + 1, 2))
    rH = np.zeros((KM + 1, 2))
    for path in paths:  # the fixed order, engine-only rows first, history rows first: every (kE, kH) is seen
        for s in range(min(T, len(path))):
            if s and y[path[s - 1]]:
                break
            rej = path[:s]
            if not rej and path is not fixed:
                continue
            used = np.zeros(len(rows), bool)
            used[rej] = True
            n_e = int(eng[rej].sum()) if rej else 0
            kE, kH = min(n_e, KM), min(len(rej) - n_e, KM)
            cand = np.flatnonzero(~used)
            a = np.zeros(len(rows))
            a[cand] = upd(pr, rej, cand)
            ce = np.flatnonzero(~used & eng)
            if len(ce):
                rE[kE, kH] += [a[ce].mean(), y[ce].mean()]
            ch = np.flatnonzero(~used & ~eng)
            if len(ch):
                rH[kE] += [a[ch].mean(), y[ch].mean()]
    return dict(E=rE, H=rH)


def fit_mult(recs: list[dict], prior: np.ndarray | None = None, tau: float = TAU_POOL) -> np.ndarray:
    """(KM + 2, KM + 1) factors from summed records (layout: points6_replan.mult6). Each cell is a ratio of sums
    shrunk (weight tau) toward its prior: given (per pattern -> pooled), else the cell's kE row pooled (-> 1)."""
    rE = sum(r["E"] for r in recs) if recs else np.zeros((KM + 1, KM + 1, 2))
    rH = sum(r["H"] for r in recs) if recs else np.zeros((KM + 1, 2))
    M = np.ones((KM + 2, KM + 1))
    for kE in range(KM + 1):
        row = (rE[kE, :, 1].sum() - (rE[0, 0, 1] if kE == 0 else 0) + tau) / \
              (rE[kE, :, 0].sum() - (rE[0, 0, 0] if kE == 0 else 0) + tau)
        for kH in range(KM + 1):
            if kE or kH:
                pri = row if prior is None else prior[kE, kH]
                M[kE, kH] = (rE[kE, kH, 1] + tau * pri) / (rE[kE, kH, 0] + tau)
    for k in range(1, KM + 1):
        pri = 1.0 if prior is None else prior[KM + 1, k]
        M[KM + 1, k] = (rH[k, 1] + tau * pri) / (rH[k, 0] + tau)
    return np.clip(M, *CLIP)


def mult_for(recs: list[dict], pats: list[str]) -> dict:
    pooled = fit_mult(recs)
    out = {"pooled": pooled}
    for p in sorted(set(pats)):
        out[p] = fit_mult([r for r, q in zip(recs, pats) if q == p], pooled, TAU_PAT)
    return out


def prior_sets(rows: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Accepted engine terms per dev answer list: (sitelinks, group 1..4)."""
    out = []
    for r in rows:
        tt = np.asarray(r["term_t_loose"])
        acc = np.flatnonzero(tt >= 0)
        if len(acc) >= 1:
            out.append((np.array([r["terms"][j][2] for j in acc]), E6.GROUP[np.clip(tt[acc], 0, 5)]))
    return out


def setup(rows: list[dict]):
    folds = sorted({r["fold"] for r in rows})
    for f in folds:
        tr = [r for r in rows if r["fold"] != f]
        E6._ALLOWED[f] = {k for k, v in E6.cull_patterns(tr).items() if v <= E6.CULL_RATIO}
    models = {}
    for f in folds:
        X, y, w = E6.training_set([r for r in rows if r["fold"] != f], False)
        models[f] = C6.EngineModel.fit(X, y, w)
    return folds, models


def rounds() -> None:
    t0 = time.time()
    rows = E6.load_rounds()["rows"]
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    folds, models = setup(rows)
    idx = [i for i, r in enumerate(rows) if r["terms"]]
    base = {}
    for i in idx:
        r = rows[i]
        rc = E6.base_round(r)
        m = C6.merge(rc, r["pattern"], r["terms"], models[r["fold"]], r["text"], T)
        base[i] = (rc, m, E6.row_tiers(rc, m, r, False))
    recs = {i: records(base[i][1], base[i][2], pack, emb) for i in idx}
    print(f"records {time.time() - t0:.0f}s", flush=True)
    mults = {f: mult_for([recs[i] for i in idx if rows[i]["fold"] != f],
                         [rows[i]["pattern"] for i in idx if rows[i]["fold"] != f]) for f in folds}
    priors = {f: CL.TierPrior.fit(prior_sets([r for r in rows if r["fold"] != f])) for f in folds}
    names = ["p5_fix", "p5_ad", "dp_fix", "dp_ad", "new_pool", "new_pat", "cl_fix", "cl_ad"]
    out = {k: np.full(len(rows), -1, np.int8) for k in names}
    hand = np.zeros(len(rows), bool)
    kills, ms = [], []
    for i, r in enumerate(rows):
        r5 = r["r5"]
        out["p5_fix"][i] = P3.walk(r5["t"], r5["seq"], T)
        out["p5_ad"][i] = E6.adaptive(r5, r5["t"], pack, emb, False)[0]
        if i not in base:
            rc = E6.base_round(r)
            for k in names[2:]:
                out[k][i] = P3.walk(rc["t"], rc["seq"], T) if k.endswith("fix") else out["p5_ad"][i]
            continue
        rc, m, tm = base[i]
        f, pat = r["fold"], r["pattern"]
        out["dp_fix"][i] = P3.walk(tm, m["seq"], T)
        out["dp_ad"][i] = play(C6.adaptive_prep6(m, pack, emb, T, "dev"), tm)[0]
        for k, M in (("new_pool", mults[f]["pooled"]), ("new_pat", mults[f].get(pat, mults[f]["pooled"]))):
            prep = C6.adaptive_prep6(m, pack, emb, T, "dev", ext=dict(mult=M))
            if k == "new_pool":
                kills.append((kill_check(C6.adaptive_prep6(m, pack, emb, T, "dev"), m), kill_check(prep, m)))
            out[k][i], t_ms = play(prep, tm)
            ms.append(t_ms)
        out["cl_fix"][i], out["cl_ad"][i] = out["dp_fix"][i], out["new_pool"][i]
        if HAND_CLOSED.search(r["text"]) and CL.CLOSED_MIN <= len(r["terms"]) <= CL.CLOSED_MAX:
            hand[i] = True
            mc = CL.apply_closed(m, rc, r["terms"], priors[f], r["text"], T)
            out["cl_fix"][i] = P3.walk(tm, mc["seq"], T)
            prep = C6.adaptive_prep6(mc, pack, emb, T, "dev",
                                     ext=dict(mult=mults[f]["pooled"], closed=[CL.CLOSED_M, CL.CLOSED_PI, CL.CLOSED_Q]))
            out["cl_ad"][i], t_ms = play(prep, tm)
            ms.append(t_ms)
    terms = np.array([bool(r["terms"]) for r in rows])
    tE, tH = sum(recs[i]["E"] for i in idx), sum(recs[i]["H"] for i in idx)
    raw = dict(E_ratio=np.round(tE[..., 1] / np.maximum(tE[..., 0], 1e-9), 3).tolist(),
               E_pred=np.round(tE[..., 0], 1).tolist(), H_ratio=np.round(tH[:, 1] / np.maximum(tH[:, 0], 1e-9), 3).tolist(),
               H_pred=np.round(tH[:, 0], 1).tolist())
    res = dict(raw=raw, n_rows=len(rows), n_terms=int(terms.sum()), n_hand=int(hand.sum()),
               hand_prompts=[rows[i]["text"][:60] for i in np.flatnonzero(hand)],
               ms_max=round(float(np.max(ms)), 1), ms_p99=round(float(np.percentile(ms, 99)), 1),
               kill={f"{side}:{key}": round(float(np.median([k[s][key] for k in kills if k[0]])), 3)
                     for s, side in ((0, "old"), (1, "new")) for key in (kills[next(i for i, k in enumerate(kills)
                                                                                      if k[0])][0])},
               mult_all_folds={str(f): {p: np.round(v, 3).tolist() for p, v in mults[f].items()} for f in folds},
               sec=round(time.time() - t0, 1))
    for g, msk in (("all_query", np.ones(len(rows), bool)), ("fact_terms", terms), ("hand_closed", hand)):
        blk = {"n": int(msk.sum())}
        for k, v in out.items():
            blk[k] = dict(acc=round(float((v[msk] >= 0).mean()), 3), pts=round(float(pts_of(v[msk]).mean()), 1))
        for a, b in (("dp_ad", "new_pool"), ("dp_ad", "new_pat"), ("new_pool", "new_pat"), ("dp_fix", "cl_fix"),
                     ("new_pool", "cl_ad"), ("dp_ad", "cl_ad"), ("dp_fix", "dp_ad")):
            d = pts_of(out[b][msk]) - pts_of(out[a][msk])
            blk[f"{b}-{a}"] = dict(d=round(float(d.mean()), 2), se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 2),
                                    changed=int((out[a][msk] != out[b][msk]).sum()))
        res[g] = blk
    (OUT / "replan_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez(OUT / "replan_eval.npz", p=np.array([r["p"] for r in rows]), hand=hand, **out)
    print(json.dumps({k: v for k, v in res.items() if k != "mult_all_folds"})[:3000], flush=True)


def kill_check(prep: dict, m: dict) -> dict | None:
    """P(accepted) multipliers (median per row and P-weighted) on the other engine-only rows / history rows after
    rejecting the best engine-only row, and on the engine-only rows after rejecting the best history row."""
    p = {k: v for k, v in prep.items() if k != "rows"}
    rows = prep["rows"]
    eng = np.flatnonzero(rows >= m["n_hist"])
    his = np.flatnonzero(rows < m["n_hist"])
    if len(eng) < 3 or len(his) < 3:
        return None
    st = AP5.start_from(p)
    pr = st["pr"]
    out = {}
    for tag, j in (("e", int(eng[np.argmax(pr.e[eng])])), ("h", int(his[np.argmax(pr.e[his])]))):
        cand = np.flatnonzero(np.arange(len(rows)) != j)
        a = st["upd"](pr, [j], cand)
        is_eng = rows[cand] >= m["n_hist"]
        for grp, msk in (("eng", is_eng), ("hist", ~is_eng)):
            out[f"{grp}_after_{tag}"] = float(np.median(a[msk] / pr.a[cand][msk]))
            out[f"{grp}_after_{tag}_w"] = float(a[msk].sum() / pr.a[cand][msk].sum())
    return out


def game() -> None:
    ev = np.load(OUT / "replan_eval.npz")
    pack = H.load()
    s = np.load(K.ROOT / "data" / "live" / "points5" / "adaptive_hardera" / "points3" / "adaptive" / "sim.npz")
    names = [str(x) for x in s["names"]]
    ti = list(s["tries"]).index(16)
    p_all = s["p"]
    idx = {int(p): i for i, p in enumerate(p_all)}
    rj = json.loads((K.ROOT / "data" / "live" / "points5" / "rules_eval.json").read_text(encoding="utf-8"))
    base = {"fix": s["tiers"][names.index("fixed")][ti].copy(), "ad": s["tiers"][names.index("learned")][ti].copy()}
    for row in rj["rows"]:
        base["fix"][idx[row["p"]]] = row["new_16"]
        base["ad"][idx[row["p"]]] = row["new_ad16"]
    pq = ev["p"]

    def full(var: str, mode: str) -> np.ndarray:
        v = base[mode].copy()
        for k, p in enumerate(pq):
            v[idx[int(p)]] = ev[var][k]
        return v
    pk = E.pools(pack, p_all)
    res = {}
    for ref, var in (("p5_fix", "dp_fix"), ("p5_ad", "dp_ad"), ("dp_fix", "dp_ad"), ("dp_ad", "new_pool"),
                     ("dp_ad", "new_pat"), ("dp_fix", "new_pool"), ("dp_fix", "cl_fix"), ("new_pool", "cl_ad")):
        a, b = full(ref, "ad" if "ad" in ref or "new" in ref else "fix"), full(var, "ad" if "ad" in var or "new" in var else "fix")
        for pool in ("R", "all"):
            msk = np.flatnonzero(pk["masks"][pool])
            r = E.paired(a[None], b[None], msk, 0)
            res[f"{ref}->{var} {pool}"] = r
            print(f"{ref:8s}->{var:8s} {pool:3s} n={len(msk)}: P500 {r['ref']['p500'] * 100:.1f} -> "
                  f"{r['var']['p500'] * 100:.1f} ({r['d_p500'] * 100:+.2f} +- {r['d_p500_se'] * 100:.2f}), mean "
                  f"{r['ref']['mean']:.1f} -> {r['var']['mean']:.1f} ({r['d_mean']:+.1f} +- {r['d_mean_se']:.1f}), "
                  f"empty {r['none_ref'] * 100:.1f}% -> {r['none_var'] * 100:.1f}%", flush=True)
    (OUT / "replan_game.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def fit() -> None:
    """Serving replan.json: multipliers and tier prior on all dev fact prompts with the serving engine model."""
    rows = E6.load_rounds()["rows"]
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    folds, models = setup(rows)  # fold engine models: each prompt's predictions out of fold, as in evaluation
    recs, pats = [], []
    for r in rows:
        if not r["terms"]:
            continue
        rc = E6.base_round(r)
        m = C6.merge(rc, r["pattern"], r["terms"], models[r["fold"]], r["text"], T)
        recs.append(records(m, E6.row_tiers(rc, m, r, False), pack, emb))
        pats.append(r["pattern"])
    mults = mult_for(recs, pats)
    use = sys.argv[2] if len(sys.argv) > 2 else "pooled"
    prior = CL.TierPrior.fit(prior_sets(rows))
    d = dict(mult={p: np.round(v, 4).tolist() for p, v in mults.items()}, use=use, kmax=KM,
             tier_prior=prior.to_json(), n_edges=list(CL.N_EDGES), u_bins=CL.U_BINS,
             closed=[CL.CLOSED_M, CL.CLOSED_PI, CL.CLOSED_Q], closed_range=[CL.CLOSED_MIN, CL.CLOSED_MAX],
             trained_on=f"{len(recs)} dev fact prompts with engine terms (out-of-fold engine model)",
             built=time.strftime("%Y-%m-%d %H:%M"))
    CL.ReplanModel(d).save()
    print("saved", CL.REPLAN_PATH, json.dumps({k: d[k] for k in ("use",)}), "pooled", d["mult"]["pooled"])


if __name__ == "__main__":
    {"rounds": rounds, "game": game, "fit": fit}[sys.argv[1]]()
