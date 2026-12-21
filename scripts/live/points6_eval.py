"""points6 evaluation, fold-honest, DEV only (reads points6_data.py's rounds.pkl).

Variants per fact-query prompt, 16 tries, fixed order and adaptive (points5 learned update via
points5_adaptive_play, the play-time code):
  p5       points5 (rule-first), as served today
  cull     + fact CULL
  hybrid   cull + points5's first 6 tries, then engine terms in the pattern's order (order per pattern chosen on
           the other folds' prompts); fixed order only (re-planning has no notion of "engine terms after try 6")
  dp       cull + SOURCE: engine terms scored by EngineModel (fitted on the other folds' prompts), all rows
           ordered by the points5 DP; adaptive through adaptive_prep6
Engine-only rows are labelled by loose matching (fact-engine.md); `--strict` labels them by the pack's casefold
key instead (sensitivity check). History rows always use the pack's tiers (as every points5 number).

    python scripts/live/points6_eval.py rounds [--strict]   -> data/experiments/points6/eval[_strict].json/.npz
    python scripts/live/points6_eval.py game [--strict]     -> game-level numbers vs points5 (R and pooled)
    python scripts/live/points6_eval.py fit                 -> data/models/points6/engine_model.json (serving)
"""

from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np

import config as K
import history as H
import points3_core as P3
import points5_adaptive_play as AP5
import points5_eval as E
import points5_rulefirst as RF
import points6_core as C6

OUT = C6.exp_dir()  # data/experiments/points6 unless POINTS6_EXP_DIR is set
PTS = np.array([10, 15, 30, 60, 85, 100])
GROUP = np.array([1, 1, 1, 2, 3, 4])  # raw tier -> Q column
T = 16
DESIGN = "dp"  # kept design, written into the serving model file (see points6-facts.md)


def pts(t) -> float:
    t = np.asarray(t)
    return float(np.where(t >= 0, PTS[np.clip(t, 0, 5)], 0).mean()) if len(t) else float("nan")


def load_rounds() -> dict:
    with (OUT / "rounds.pkl").open("rb") as h:
        return pickle.load(h)


CULL_RATIO = 0.2  # cull a pattern only if its "fail" strings are at most this often answers, relative to the union


def cull_patterns(rows: list[dict]) -> dict[str, float]:
    """Pattern -> answer rate of the culled strings relative to the union's answer rate (on the given prompts)."""
    out = {}
    for pat in sorted({r["pattern"] for r in rows}):
        rs = [r for r in rows if r["pattern"] == pat and r["n_fail"]]
        if not rs:
            continue
        cul = sum(r["n_fail_answers"] for r in rs) / max(sum(r["n_fail"] for r in rs), 1)
        uni = sum(r["n_union_answers"] for r in rs) / max(sum(r["union"] for r in rs), 1)
        out[pat] = cul / max(uni, 1e-9)
    return out


_ALLOWED: dict[int, set] = {}  # fold -> patterns whose cull is used (set by rounds())


def base_round(row: dict) -> dict:
    """The round after the CULL when the cull fired and its pattern is allowed for this fold, else points5."""
    allowed = _ALLOWED.get(row["fold"])
    if "r6c" in row and (allowed is None or row["pattern"] in allowed):
        return row["r6c"]
    return row["r5"]


def term_t(row: dict, strict: bool) -> np.ndarray:
    return np.asarray(row["term_t_strict" if strict else "term_t_loose"], np.int8)


def training_set(rows: list[dict], strict: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    norm_key, _ = C6._loose()
    Xs, ys, ws = [], [], []
    for row in rows:
        terms = row["terms"]
        if not terms:
            continue
        rc = base_round(row)
        hk = {}
        for i, s in enumerate(rc["strings"]):
            hk.setdefault(norm_key(s), i)
        hrow = np.array([hk.get(t[1], -1) for t in terms])
        inh = hrow >= 0
        a = np.clip(np.asarray(rc["Q"])[:, 1:].sum(1), 1e-6, 1 - 1e-6)
        hl = np.where(inh, np.log(a[hrow] / (1 - a[hrow])), 0.0)
        hd = np.where(inh, np.asarray(rc["Q"])[hrow, 3:].sum(1) / a[hrow], 0.0)
        Xs.append(C6.term_features(row["pattern"], terms, hl, hd, inh))
        tt = term_t(row, strict)
        ys.append(np.where(tt >= 0, GROUP[np.clip(tt, 0, 5)], -1))
        ws.append(np.full(len(terms), 1.0 / len(terms)))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)


def row_tiers(rc: dict, m: dict, row: dict, strict: bool) -> np.ndarray:
    """Tier per row of a merged / hybrid table: history rows from the pack, engine-only rows from the terms."""
    n0 = len(rc["strings"])
    tt = term_t(row, strict)
    t = np.full(len(m["strings"]), -1, np.int8)
    t[:n0] = rc["t"]
    ei = m["eng_idx"]
    if isinstance(ei, dict):
        for i, j in ei.items():
            if i >= n0:
                t[i] = tt[j]
    else:
        for i in range(n0, len(t)):
            t[i] = tt[ei[i]]
    return t


def adaptive(m: dict, t: np.ndarray, pack, emb, engine: bool) -> tuple[int, list[int]]:
    """(raw tier or -1, guessed rows) under the learned update; asserts that no guess repeats."""
    prep = (C6.adaptive_prep6(m, pack, emb, T, "dev") if engine else
            {**RF.adaptive_prep(m, pack, emb, T, "dev", "learned"), "rows": None})
    rows = prep.pop("rows")
    if rows is None:
        pos = {s: i for i, s in enumerate(m["strings"])}
        rows = np.array([pos[s] for s in prep["answers"]], np.int64)
    st = AP5.start_from(prep)
    g, seen, out = AP5.next_guess(st, None), set(), []
    while g is not None:
        assert g not in seen, "re-planning repeated a guess"
        seen.add(g)
        out.append(int(rows[st["last"]]))
        if t[rows[st["last"]]] >= 0:
            return int(t[rows[st["last"]]]), out
        g = AP5.next_guess(st, "rejected")
    return -1, out


def choose_orders(rows: list[dict], strict: bool) -> dict[str, str]:
    """Best hybrid order per pattern on the given prompts (mean points), 'obscure' when unseen."""
    best = {}
    for pat in C6.FACT_PATTERNS:
        rs = [r for r in rows if r["pattern"] == pat and r["terms"]]
        if not rs:
            continue
        sc = {}
        for how in C6.ORDERS:
            o = []
            for r in rs:
                rc = base_round(r)
                h = C6.hybrid_order(rc, r["terms"], how, r["text"], T)
                o.append(P3.walk(row_tiers(rc, h, r, strict), h["seq"], T))
            sc[how] = pts(o)
        best[pat] = max(C6.ORDERS, key=lambda k: (sc[k], k == "obscure"))
    return best


def rounds(strict: bool) -> None:
    t0 = time.time()
    d = load_rounds()
    rows = d["rows"]
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    folds = sorted({r["fold"] for r in rows})
    models, orders, ratios = {}, {}, {}
    for f in folds:
        tr = [r for r in rows if r["fold"] != f]
        ratios[f] = cull_patterns(tr)
        _ALLOWED[f] = {k for k, v in ratios[f].items() if v <= CULL_RATIO}
    for f in folds:
        tr = [r for r in rows if r["fold"] != f]
        X, y, w = training_set(tr, strict)
        models[f] = C6.EngineModel.fit(X, y, w)
        orders[f] = choose_orders(tr, strict)
    names = ["p5_fix", "p5_ad", "cull_fix", "cull_ad", "hyb_fix", "dp_fix", "dp_ad", "eng_obscure"]
    out = {k: np.full(len(rows), -1, np.int8) for k in names}
    diag = dict(engine_first=0, engine_in16=[], kill=[])
    for i, r in enumerate(rows):
        r5, rc = r["r5"], base_round(r)
        out["p5_fix"][i] = P3.walk(r5["t"], r5["seq"], T)
        out["p5_ad"][i] = adaptive(r5, r5["t"], pack, emb, False)[0]
        out["cull_fix"][i] = P3.walk(rc["t"], rc["seq"], T)
        out["cull_ad"][i] = out["p5_ad"][i] if rc is r5 else adaptive(rc, rc["t"], pack, emb, False)[0]
        terms = r["terms"]
        if not terms:
            for k in ("hyb_fix", "dp_fix", "dp_ad"):
                out[k][i] = out["cull_ad" if k.endswith("ad") else "cull_fix"][i]
            out["eng_obscure"][i] = -1
            continue
        tt = term_t(r, strict)
        o = C6.term_order(terms, "obscure")
        seenk, hit = set(), -1
        for j in o.tolist():
            if terms[j][1] in seenk:
                continue
            seenk.add(terms[j][1])
            if tt[j] >= 0:
                hit = int(tt[j])
                break
            if len(seenk) >= T:
                break
        out["eng_obscure"][i] = hit
        h = C6.hybrid_order(rc, terms, orders[r["fold"]].get(r["pattern"], "obscure"), r["text"], T)
        out["hyb_fix"][i] = P3.walk(row_tiers(rc, h, r, strict), h["seq"], T)
        m = C6.merge(rc, r["pattern"], terms, models[r["fold"]], r["text"], T)
        tm = row_tiers(rc, m, r, strict)
        out["dp_fix"][i] = P3.walk(tm, m["seq"], T)
        out["dp_ad"][i], guessed = adaptive(m, tm, pack, emb, True)
        diag["engine_in16"].append(int(sum(m["src"][j] > 0 for j in m["seq"][:T])))
        diag["engine_first"] += int(m["src"][m["seq"][0]] > 0)
        diag["kill"].append(kill_check(m, pack, emb))
    res = summarise(rows, out)
    res["diag"] = dict(engine_first=diag["engine_first"], engine_in16_mean=float(np.mean(diag["engine_in16"])),
                       kill=summ_kill(diag["kill"]), orders={str(f): o for f, o in orders.items()},
                       cull_ratio_all=cull_patterns(rows), cull_allowed={str(f): sorted(v) for f, v in _ALLOWED.items()},
                       cull_used=int(sum(base_round(r) is not r["r5"] for r in rows)),
                       sec=round(time.time() - t0, 1))
    tag = "_strict" if strict else ""
    (OUT / f"eval{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez(OUT / f"eval{tag}.npz", p=np.array([r["p"] for r in rows]), **out)
    for k, v in res.items():
        print(k, json.dumps(v) if not isinstance(v, dict) else json.dumps(v)[:400], flush=True)


def kill_check(m: dict, pack, emb) -> dict | None:
    """Learned-update multiplier on the other engine-only rows after rejecting the first engine-only row in the
    plan, vs on history rows (should not collapse the engine rows)."""
    prep = C6.adaptive_prep6(m, pack, emb, T, "dev")
    rows = prep.pop("rows")
    eng = np.flatnonzero(rows >= m["n_hist"])
    if len(eng) < 3:
        return None
    st = AP5.start_from(prep)
    pr = st["pr"]
    j = int(eng[np.argmax(pr.e[eng])])
    cand = np.flatnonzero(np.arange(len(rows)) != j)
    a_new = st["upd"](pr, [j], cand)
    mult = a_new / pr.a[cand]
    is_eng = rows[cand] >= m["n_hist"]
    return dict(eng=float(np.median(mult[is_eng])), hist=float(np.median(mult[~is_eng])))


def summ_kill(ks: list) -> dict:
    ks = [k for k in ks if k]
    return dict(n=len(ks), eng_median=float(np.median([k["eng"] for k in ks])) if ks else None,
                hist_median=float(np.median([k["hist"] for k in ks])) if ks else None,
                eng_min=float(np.min([k["eng"] for k in ks])) if ks else None)


def summarise(rows: list[dict], out: dict) -> dict:
    groups = {"all_query": np.ones(len(rows), bool),
              "fact_terms": np.array([bool(r["terms"]) for r in rows]),
              "cull_used": np.array([base_round(r) is not r["r5"] for r in rows])}
    for pat in C6.FACT_PATTERNS + ("z_class",):
        groups[f"pat_{pat}"] = np.array([r["pattern"] == pat and bool(r["terms"] or pat == "z_class")
                                         for r in rows])
    res = {}
    for g, msk in groups.items():
        if not msk.any():
            continue
        blk = {"n": int(msk.sum())}
        for k, v in out.items():
            vv = v[msk]
            blk[k] = dict(acc=round(float((vv >= 0).mean()), 3), pts=round(pts(vv), 1))
        res[g] = blk
    for k in out:
        if k != "p5_fix" and k != "p5_ad":
            ref = out["p5_ad" if k.endswith("_ad") else "p5_fix"]
            d = np.where(out[k] >= 0, PTS[np.clip(out[k], 0, 5)], 0) - np.where(ref >= 0, PTS[np.clip(ref, 0, 5)], 0)
            res.setdefault("paired_vs_p5_all_query", {})[k] = dict(
                d=round(float(d.mean()), 2), se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 2),
                changed=int((out[k] != ref).sum()))
    res["cull"] = dict(prompts_fired=int(sum("r6c" in r for r in rows)),
                       culled=int(sum(r["n_fail"] for r in rows)),
                       culled_answers=int(sum(r["n_fail_answers"] for r in rows)),
                       union_answers_on_fired=int(sum(r["n_union_answers"] for r in rows if "r6c" in r)))
    return res


# ---------------------------------------------------------------------------------------------- game level
def game(strict: bool) -> None:
    tag = "_strict" if strict else ""
    ev = np.load(OUT / f"eval{tag}.npz")
    pack = H.load()
    s = np.load(K.ROOT / "data" / "live" / "points5" / "adaptive_hardera" / "points3" / "adaptive" / "sim.npz")
    names = [str(x) for x in s["names"]]
    ti = list(s["tries"]).index(16)
    p_all = s["p"]
    base = {"fix": s["tiers"][names.index("fixed")][ti].copy(), "ad": s["tiers"][names.index("learned")][ti].copy()}
    rj = json.loads((K.ROOT / "data" / "live" / "points5" / "rules_eval.json").read_text(encoding="utf-8"))
    idx = {int(p): i for i, p in enumerate(p_all)}
    for row in rj["rows"]:  # rule-first is what points5 serves
        base["fix"][idx[row["p"]]] = row["new_16"]
        base["ad"][idx[row["p"]]] = row["new_ad16"]
    agree = {}
    pq = ev["p"]
    for mode, src in (("fix", "p5_fix"), ("ad", "p5_ad")):
        agree[mode] = float(np.mean([base[mode][idx[int(p)]] == ev[src][k] for k, p in enumerate(pq)]))
        for k, p in enumerate(pq):  # the recomputed points5 outcome (same pipeline as the variants)
            base[mode][idx[int(p)]] = ev[src][k]
    pk = E.pools(pack, p_all)
    res = {"agree_with_stored_points5": agree}
    for var in ("cull_fix", "hyb_fix", "dp_fix", "cull_ad", "dp_ad"):
        mode = "ad" if var.endswith("_ad") else "fix"
        v = base[mode].copy()
        for k, p in enumerate(pq):
            v[idx[int(p)]] = ev[var][k]
        for pool in ("R", "all"):
            msk = pk["masks"][pool]
            r = E.paired(base[mode][None], v[None], np.flatnonzero(msk), 0)
            ch = int(sum(1 for k, p in enumerate(pq) if msk[idx[int(p)]] and ev[var][k] != ev[f"p5_{mode}"][k]))
            nq = int(sum(1 for p in pq if msk[idx[int(p)]]))
            r.update(n_pool=int(msk.sum()), n_query=nq, n_changed=ch)
            res[f"{var} {pool}"] = r
            print(f"{var:8s} {pool:3s} n={msk.sum()} query={nq} changed={ch}: P500 {r['ref']['p500'] * 100:.1f} -> "
                  f"{r['var']['p500'] * 100:.1f} ({r['d_p500'] * 100:+.2f} +- {r['d_p500_se'] * 100:.2f}), mean "
                  f"{r['ref']['mean']:.1f} -> {r['var']['mean']:.1f} ({r['d_mean']:+.1f} +- {r['d_mean_se']:.1f}), "
                  f"empty {r['none_ref'] * 100:.1f}% -> {r['none_var'] * 100:.1f}%", flush=True)
    print("agree", agree)
    (OUT / f"game{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def fit() -> None:
    d = load_rounds()
    ratio = cull_patterns(d["rows"])
    _ALLOWED.update({r["fold"]: {k for k, v in ratio.items() if v <= CULL_RATIO} for r in d["rows"]})
    X, y, w = training_set(d["rows"], False)
    m = C6.EngineModel.fit(X, y, w)
    tr = choose_orders(d["rows"], False)
    m.save(extra=dict(trained_on=f"{len({r['p'] for r in d['rows'] if r['terms']})} dev fact prompts "
                                 f"(fold history, points5 hardera OOF), {len(y)} terms",
                      table_shards=d["shards"], table_frac=d["frac"], hybrid_orders=tr, design=DESIGN,
                      cull_patterns=sorted(k for k, v in ratio.items() if v <= CULL_RATIO),
                      cull_ratio={k: round(v, 3) for k, v in ratio.items()},
                      built=time.strftime("%Y-%m-%d %H:%M")))
    print("saved", C6.MODEL_PATH, "orders", tr)


if __name__ == "__main__":
    strict = "--strict" in sys.argv
    {"rounds": lambda: rounds(strict), "game": lambda: game(strict), "fit": fit}[sys.argv[1]]()
