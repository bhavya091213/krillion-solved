"""Kind lookup refit for points6: kind-term source with its own engine model and re-planning factors, and the
paired comparison against the base arm (DEV only; locked test, data/fresh and data/live/day-15* never read).
docs/wiki/experiments/points6-facts.md, "Kind lookup refit".

    python scripts/live/points6_kinds_compare.py <base exp dir> <treatment exp dir> [<variant npz name>]
      -> <treatment exp dir>/compare.json            (shared-model arm points6_kinds, as first measured)
    python scripts/live/points6_kinds_compare.py rounds2 <base dir> <kinds dir> <out dir>
      -> <out dir>/replan_eval.npz, rows.json, compare.json  (three sources: history, fact, kind; fold-honest)
    python scripts/live/points6_kinds_compare.py forward <base dir> <kinds dir> <out dir> [<last fit day>]
      -> <out dir>/forward_<day>.json  (fit on archive days <= day (default 130), score later archive days;
         dev archive prompts end at day 126, so 130 leaves nothing to score: use 110)
    python scripts/live/points6_kinds_compare.py fit2 <base dir> <kinds dir>
      -> <model dir>/kind_model.json + mult_kind in replan.json (run points6_eval.py fit and
         points6_replan_eval.py fit with POINTS6_EXP_DIR=<base dir>, POINTS6_MODEL_DIR=<model dir> first)

<kinds dir> holds rounds.pkl built with KRILLION_FACT_KINDS=1 POINTS6_KIND_TERMS=1 (points6_data.py). Its rows
are split by source: "kind:fx_kinds" (no fact pattern, terms from a kind provider) and "fact". The fact engine
model, cull patterns, re-planning factors and closed-set prior are fitted on the base arm's prompts only (the
kinds rows of those prompts are identical to the base rows; asserted), so prompts that already had a fact query
are scored exactly as in the base arm. The kind model (same label-free features, C6.KIND_FEATURES; pattern
columns are zero) and its pooled factors are fitted on kind rows only.

A prompt with a fact query in only one arm is scored in the other arm by that arm's points5 path on the same row
(its r5 outcome: p5_fix / p5_ad); other prompts take the stored points5 outcome (points6_replan_eval.game).
Answers are used only to label outcomes and to bucket prompts by engine precision, never as inputs.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import config as K
import history as H
import points3_core as P3
import points5_eval as E
import points5_hist as P5
import points6_closed as CL
import points6_core as C6
import points6_eval as E6
import points6_replan_eval as RE

ARMS = (("fix", "dp_fix", "p5_fix"), ("ad", "new_pool", "p5_ad"))
T = RE.T
KIND_TAG = "kind:fx_kinds"
FWD_DAY = [130]  # last fit day of forward(); game() pool "R>day"


def load(d: Path, npz: str) -> tuple[dict, dict]:
    with (d / "rounds.pkl").open("rb") as h:
        rows = {r["p"]: r for r in pickle.load(h)["rows"]}
    return rows, load_npz(d / npz)


def load_npz(path: Path) -> dict:
    ev = np.load(path)
    return {k: dict(zip(ev["p"].tolist(), ev[k].tolist())) for k in ev.files if k not in ("p", "hand")}


def same_row(a: dict, b: dict) -> bool:
    return (a["r5"]["seq"] == b["r5"]["seq"] and [t[1] for t in a["terms"]] == [t[1] for t in b["terms"]]
            and a["pattern"] == b["pattern"])


def per_prompt(ps: list[int], ra: dict, va: dict, rb: dict, vb: dict, var: str, p5: str) -> tuple[np.ndarray, ...]:
    a = np.array([va[var][p] if p in ra else vb[p5][p] for p in ps], np.int64)
    b = np.array([vb[var][p] if p in rb else va[p5][p] for p in ps], np.int64)
    return a, b


def diff(a: np.ndarray, b: np.ndarray) -> dict:
    d = RE.pts_of(b) - RE.pts_of(a)
    n = len(d)
    return dict(n=n, base=round(float(RE.pts_of(a).mean()), 1) if n else None,
                treat=round(float(RE.pts_of(b).mean()), 1) if n else None,
                d=round(float(d.mean()), 2) if n else None,
                se=round(float(d.std(ddof=1) / np.sqrt(n)), 2) if n > 1 else None,
                acc_base=round(float((a >= 0).mean()), 3) if n else None,
                acc_treat=round(float((b >= 0).mean()), 3) if n else None, changed=int((a != b).sum()))


def precision(r: dict) -> float:
    t = np.asarray(r["term_t_loose"])
    return float((t >= 0).mean()) if len(t) else float("nan")


def report(ra: dict, va: dict, rb: dict, vb: dict, pools: tuple = ("R", "all"), only: set | None = None) -> dict:
    """Paired per-round groups and game-level pools; only: restrict the per-round groups to these prompts."""
    ps = sorted(set(ra) | set(rb))
    if only is not None:
        ps = [p for p in ps if p in only]
    new = [p for p in ps if p not in ra]
    gone = [p for p in ps if p not in rb]
    common = [p for p in ps if p in ra and p in rb]
    differ = [p for p in common if not same_row(ra[p], rb[p])]
    res = dict(n_base=len(ra), n_treat=len(rb), newly_queried=len(new), lost=len(gone), common=len(common),
               common_rows_differ=len(differ), differ_texts=[ra[p]["text"][:60] for p in differ][:10],
               new_with_terms=sum(bool(rb[p]["terms"]) for p in new))
    prec = {p: precision(rb[p]) for p in new}
    for mode, var, p5 in ARMS:
        blk = {}
        groups = {"all_query": ps, "newly_queried": new, "others": [p for p in ps if p not in set(new)]}
        for lo, hi, name in ((-1, 0.1, "prec<0.1"), (0.1, 0.3, "prec0.1-0.3"), (0.3, 2, "prec>0.3")):
            groups[name] = [p for p in new if lo <= prec[p] < hi] if lo >= 0 else [p for p in new if prec[p] < hi]
        groups["new_no_terms"] = [p for p in new if not rb[p]["terms"]]
        for g, gp in groups.items():
            blk[g] = diff(*per_prompt(gp, ra, va, rb, vb, var, p5))
        res[mode] = blk
    res["precision_new"] = dict(median=round(float(np.nanmedian(list(prec.values()))), 3) if prec else None,
                                pooled=round(float(sum((np.asarray(rb[p]["term_t_loose"]) >= 0).sum() for p in new) /
                                                   max(1, sum(len(rb[p]["terms"]) for p in new))), 3))
    res["game"] = game(sorted(set(ra) | set(rb)), ra, va, rb, vb, pools)
    return res


def main() -> None:
    base, treat = Path(sys.argv[1]), Path(sys.argv[2])
    npz = sys.argv[3] if len(sys.argv) > 3 else "replan_eval.npz"
    ra, va = load(base, "replan_eval.npz")
    rb, vb = load(treat, npz)
    res = report(ra, va, rb, vb)
    (treat / "compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def game(ps: list[int], ra: dict, va: dict, rb: dict, vb: dict, pools: tuple = ("R", "all")) -> dict:
    """Pools: names of E.pools masks, or "R>day" (archive days after FWD_DAY[0]). Prompts outside ps take the same
    stored
    points5 outcome in both arms (asserted bit-identical)."""
    pack = H.load()
    s = np.load(K.ROOT / "data" / "live" / "points5" / "adaptive_hardera" / "points3" / "adaptive" / "sim.npz")
    names = [str(x) for x in s["names"]]
    ti = list(s["tries"]).index(16)
    idx = {int(p): i for i, p in enumerate(s["p"])}
    rj = json.loads((K.ROOT / "data" / "live" / "points5" / "rules_eval.json").read_text(encoding="utf-8"))
    day = np.array([P5.day_of(pack["ids"][int(p)]) for p in s["p"]])
    out = {}
    for mode, var, p5 in ARMS:
        b0 = s["tiers"][names.index("fixed" if mode == "fix" else "learned")][ti].copy()
        for row in rj["rows"]:
            b0[idx[row["p"]]] = row["new_16" if mode == "fix" else "new_ad16"]
        a, b = b0.copy(), b0.copy()
        va_, vb_ = per_prompt(ps, ra, va, rb, vb, var, p5)
        for p, x, y in zip(ps, va_, vb_):
            a[idx[p]], b[idx[p]] = x, y
        noq = np.ones(len(a), bool)
        noq[[idx[p] for p in ps]] = False
        assert np.array_equal(a[noq], b[noq]), "no-query prompts differ between arms"
        pk = E.pools(pack, s["p"])
        masks = {**pk["masks"], "R>day": pk["masks"]["R"] & (np.nan_to_num(day) > FWD_DAY[0])}
        for pool in pools:
            msk = np.flatnonzero(masks[pool])
            r = E.paired(a[None], b[None], msk, 0)
            out[f"{mode} {pool}"] = {**r, "n": len(msk)}
            print(f"{mode:3s} {pool:5s} n={len(msk)}: P500 {r['ref']['p500'] * 100:.1f} -> {r['var']['p500'] * 100:.1f}"
                  f" ({r['d_p500'] * 100:+.2f} +- {r['d_p500_se'] * 100:.2f}), mean {r['ref']['mean']:.1f} -> "
                  f"{r['var']['mean']:.1f} ({r['d_mean']:+.1f} +- {r['d_mean_se']:.1f}), empty "
                  f"{r['none_ref'] * 100:.1f}% -> {r['none_var'] * 100:.1f}%", flush=True)
    return out


# ---------------------------------------------------------------------------------------------- three sources
def tagged_rows(base: Path, kinds: Path) -> list[dict]:
    """Kinds-arm rows with source / fact_train tags; asserts the base prompts' rows equal the base arm's, in the
    same relative order (so every fact-side fit sums in the base arm's order)."""
    with (base / "rounds.pkl").open("rb") as h:
        brows = pickle.load(h)["rows"]
    with (kinds / "rounds.pkl").open("rb") as h:
        rows = pickle.load(h)["rows"]
    bmap = {r["p"]: r for r in brows}
    assert [r["p"] for r in rows if r["p"] in bmap] == [r["p"] for r in brows], "base rows missing or reordered"
    for r in rows:
        r["source"] = KIND_TAG if (r["pattern"] not in C6.FACT_PATTERNS and r["terms"]) else "fact"
        r["fact_train"] = r["p"] in bmap
        if r["fact_train"]:
            b = bmap[r["p"]]
            assert same_row(b, r) and r["fold"] == b["fold"] and r.get("n_fail") == b.get("n_fail"), r["text"]
            assert r["source"] == "fact", r["text"]
    return rows


def fit_models(rows: list[dict], train: dict) -> tuple[dict, dict]:
    """train: key -> rows to fit on. Cull patterns (all keys first: training_set reads them per row fold), then the
    fact model on fact_train rows and the kind model on kind rows, per key."""
    for f, tr in train.items():
        E6._ALLOWED[f] = {k for k, v in E6.cull_patterns([r for r in tr if r["fact_train"]]).items()
                          if v <= E6.CULL_RATIO}
    mf, mk = {}, {}
    for f, tr in train.items():
        mf[f] = C6.EngineModel.fit(*E6.training_set([r for r in tr if r["fact_train"]], False))
        kr = [r for r in tr if r["source"] != "fact"]
        mk[f] = C6.EngineModel.fit(*E6.training_set(kr, False)) if kr else None
    return mf, mk


def evaluate(rows: list[dict], key, train: dict, pack, emb, build_key=None) -> dict:
    """Per-row outcomes (p5_fix, p5_ad, dp_fix, dp_ad, new_pool) for rows with key(row) in train; each row is
    scored with models / factors fitted on train[key(row)] (rows of other folds, or earlier days). Rows are merged
    with the models of build_key(row) (default key): the factor fit for key f uses the built rows of train[f], so
    forward() must build its training rows too (before this, its factors were fitted on no records, i.e. all 1)."""
    bk = build_key or key
    mf, mk = fit_models(rows, train)
    built = {}
    for i, r in enumerate(rows):
        f = bk(r)
        if r["terms"] and f in train:
            rc = E6.base_round(r)
            em = mk[f] if r["source"] != "fact" else mf[f]
            m = C6.merge(rc, r["pattern"], r["terms"], em, r["text"], T)
            built[i] = (rc, m, E6.row_tiers(rc, m, r, False))
    recs = {i: RE.records(built[i][1], built[i][2], pack, emb) for i in built}
    tr_idx = {f: {id(r) for r in tr} for f, tr in train.items()}
    mult_f, mult_k = {}, {}
    for f in train:
        fi = [i for i in built if id(rows[i]) in tr_idx[f]]
        mult_f[f] = RE.fit_mult([recs[i] for i in fi if rows[i]["fact_train"]])
        mult_k[f] = RE.fit_mult([recs[i] for i in fi if rows[i]["source"] != "fact"])
    names = ("p5_fix", "p5_ad", "dp_fix", "dp_ad", "new_pool")
    keep = [i for i, r in enumerate(rows) if key(r) in train]
    out = {k: np.full(len(keep), -1, np.int8) for k in names}
    for n, i in enumerate(keep):
        r = rows[i]
        r5 = r["r5"]
        out["p5_fix"][n] = P3.walk(r5["t"], r5["seq"], T)
        out["p5_ad"][n] = E6.adaptive(r5, r5["t"], pack, emb, False)[0]
        if i not in built:
            rc = E6.base_round(r)
            out["dp_fix"][n] = P3.walk(rc["t"], rc["seq"], T)
            out["dp_ad"][n] = out["new_pool"][n] = out["p5_ad"][n]
            continue
        _, m, tm = built[i]
        f = key(r)
        out["dp_fix"][n] = P3.walk(tm, m["seq"], T)
        out["dp_ad"][n] = RE.play(C6.adaptive_prep6(m, pack, emb, T, "dev"), tm)[0]
        M = mult_k[f] if r["source"] != "fact" else mult_f[f]
        out["new_pool"][n] = RE.play(C6.adaptive_prep6(m, pack, emb, T, "dev", ext=dict(mult=M)), tm)[0]
    out["p"] = np.array([rows[i]["p"] for i in keep])
    return dict(out=out, mult_k={str(f): np.round(v, 3).tolist() for f, v in mult_k.items()})


def identity(base: Path, out: dict, ps: set) -> dict:
    """Base-arm prompts: kinds2 outcomes vs the base arm's replan_eval.npz, bit for bit."""
    vb = load_npz(base / "replan_eval.npz")
    res = {}
    for k in ("p5_fix", "p5_ad", "dp_fix", "dp_ad", "new_pool"):
        got = dict(zip(out["p"].tolist(), out[k].tolist()))
        res[k] = sum(got[p] != vb[k][p] for p in ps)
    return res


def as_dicts(rows: list[dict], out: dict) -> tuple[dict, dict]:
    return {r["p"]: r for r in rows}, {k: dict(zip(out["p"].tolist(), v.tolist())) for k, v in out.items() if k != "p"}


def rounds2() -> None:
    base, kinds, dst = (Path(x) for x in sys.argv[2:5])
    t0 = time.time()
    dst.mkdir(parents=True, exist_ok=True)
    rows = tagged_rows(base, kinds)
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    folds = sorted({r["fold"] for r in rows})
    ev = evaluate(rows, lambda r: r["fold"], {f: [r for r in rows if r["fold"] != f] for f in folds}, pack, emb)
    out = ev["out"]
    np.savez(dst / "replan_eval.npz", **out)
    ps_base = {r["p"] for r in rows if r["fact_train"]}
    ident = identity(base, out, ps_base)
    print("identity (mismatches on base prompts):", ident, flush=True)
    (dst / "rows.json").write_text(json.dumps({str(r["p"]): r["source"] for r in rows}), encoding="utf-8")
    ra, va = load(base, "replan_eval.npz")
    rb, vb = as_dicts(rows, out)
    res = dict(identity_mismatch=ident, n_kind=sum(r["source"] != "fact" for r in rows), mult_kind=ev["mult_k"],
               **report(ra, va, rb, vb), sec=round(time.time() - t0, 1))
    (dst / "compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("identity_mismatch", "fix", "ad")}, indent=1)[:4000], flush=True)


def forward() -> None:
    """Fit on archive days <= FWD_DAY, score later archive days (unlimited-mode prompts: neither)."""
    base, kinds, dst = (Path(x) for x in sys.argv[2:5])
    if len(sys.argv) > 5:
        FWD_DAY[0] = int(sys.argv[5])
    rows = tagged_rows(base, kinds)
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    day = {r["p"]: P5.day_of(pack["ids"][r["p"]]) for r in rows}
    key = lambda r: "test" if day[r["p"]] > FWD_DAY[0] else None  # noqa: E731 (NaN > x is False)
    train = {"test": [r for r in rows if day[r["p"]] <= FWD_DAY[0]]}
    ev = evaluate(rows, key, train, pack, emb, build_key=lambda r: "test")  # train rows: in-sample models
    out = ev["out"]
    test = set(out["p"].tolist())
    rb, vb = as_dicts([r for r in rows if r["p"] in test], out)
    ra = {p: r for p, r in rb.items() if r["fact_train"]}  # base arm = the same fact-side fit on base prompts
    va = {k: {p: v[p] for p in ra} for k, v in vb.items()}
    res = dict(n_train=len(train["test"]), n_train_kind=sum(r["source"] != "fact" for r in train["test"]),
               n_test=len(test), n_test_kind=sum(r["source"] != "fact" for r in rb.values()),
               mult_kind=ev["mult_k"], **report(ra, va, rb, vb, pools=("R>day",)), last_fit_day=FWD_DAY[0])
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"forward_{FWD_DAY[0]}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_train", "n_train_kind", "n_test", "n_test_kind", "fix", "ad")},
                     indent=1)[:3000], flush=True)


def fit2() -> None:
    """Serving kind model and factors on all kind rows (factors with each prompt's out-of-fold kind model, as in
    points6_replan_eval.fit), beside the base-arm fact model already in C6.MODEL_DIR."""
    base, kinds = Path(sys.argv[2]), Path(sys.argv[3])
    rows = tagged_rows(base, kinds)
    with (kinds / "rounds.pkl").open("rb") as h:
        shards = pickle.load(h)["shards"]
    fm = json.loads(C6.MODEL_PATH.read_text(encoding="utf-8"))
    assert fm["table_shards"] == shards, "fact model and kinds rounds on different tables"
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    allowed = set(fm["cull_patterns"])
    folds = sorted({r["fold"] for r in rows})
    _, mk = fit_models(rows, {f: [r for r in rows if r["fold"] != f] for f in folds})
    kr = [r for r in rows if r["source"] != "fact"]
    recs = []
    for r in kr:  # out-of-fold kind model and fold cull, as points6_replan_eval.fit
        rc = E6.base_round(r)
        m = C6.merge(rc, r["pattern"], r["terms"], mk[r["fold"]], r["text"], T)
        recs.append(RE.records(m, E6.row_tiers(rc, m, r, False), pack, emb))
    E6._ALLOWED.update({f: allowed for f in folds})  # serving cull (fact model's), as points6_eval.fit
    km = C6.EngineModel.fit(*E6.training_set(kr, False))
    tags = sorted({r["source"].split(":", 1)[1] for r in kr})
    km.save(C6.MODEL_DIR / "kind_model.json",
            extra=dict(table_shards=shards, providers=tags, features=list(C6.KIND_FEATURES),
                       trained_on=f"{len(kr)} dev prompts with kind terms ({', '.join(tags)})",
                       built=time.strftime("%Y-%m-%d %H:%M")))
    rp = CL.ReplanModel.load()
    mult = np.round(RE.fit_mult(recs), 4).tolist()
    rp.d["mult_kind"] = {"all": mult, **{t: mult for t in tags}}
    rp.save()
    print("saved", C6.MODEL_DIR / "kind_model.json", "mult_kind", mult)


# ---------------------------------------------------------------------------------------------- kind index (kinds3)
# Configurations of the kind-index providers (points6_kindx.compose): chosen per test fold on the training folds'
# out-of-fold fixed-order points (never on the test fold). med is always on (18 dev prompts: nothing to choose on).
K3_GRID = [dict(depth=d, cap=c, clause=cl, prec=pr, med=True)
           for d in (1, 2) for c in (300, 3000) for cl in (True, False) for pr in ("fx", "union")]
MIN_GROUP = 20  # training rounds a source group needs for its own re-planning factors (else pooled kind factors)
MIN_TAG = 10    # training prompts a tag needs for its own kind model (else the pooled "_all" model)


def tagged_rows3(base: Path, k3: Path) -> list[dict]:
    """kinds3 rows: the kinds arm's rows (asserted as tagged_rows) plus the new kind-index rows."""
    with (k3 / "rounds.pkl").open("rb") as h:
        rows = pickle.load(h)["rows"]
    with (base / "rounds.pkl").open("rb") as h:
        brows = pickle.load(h)["rows"]
    bmap = {r["p"]: r for r in brows}
    assert [r["p"] for r in rows if r["p"] in bmap] == [r["p"] for r in brows], "base rows missing or reordered"
    for r in rows:
        r["fact_train"] = r["p"] in bmap
        if r["fact_train"]:
            b = bmap[r["p"]]
            assert same_row(b, r) and r["fold"] == b["fold"] and r.get("n_fail") == b.get("n_fail"), r["text"]
    return rows


def compose_row(r: dict, cfg: dict) -> dict:
    import points6_kindx as X
    if r["pattern"] in C6.FACT_PATTERNS:
        return {**r, "source": "fact"}
    terms, src = X.compose(r["terms"], r.get("kx"), cfg)
    if not terms:
        return {**r, "terms": [], "term_t_loose": np.zeros(0, np.int8), "term_t_strict": np.zeros(0, np.int8),
                "source": "fact"}
    kx = r.get("kx") or {}
    tl = np.array([r["term_t_loose"][i] if s == "fx" else kx["t_loose"][i] for s, i in src], np.int8)
    ts = np.array([r["term_t_strict"][i] if s == "fx" else kx["t_strict"][i] for s, i in src], np.int8)
    # _fact: the row as the fact side sees it (a base prompt reached by the index trains the fact model, cull and
    # fact factors exactly as in the base arm, where it had no terms)
    return {**r, "terms": terms, "term_t_loose": tl, "term_t_strict": ts, "source": "kind:" + X.group(terms),
            "_fact": r}


def _sub(r: dict, tag: str) -> dict:
    i = [j for j, t in enumerate(r["terms"]) if (t[4] if len(t) > 4 else "fx_kinds") == tag]
    return {**r, "terms": [r["terms"][j] for j in i], "term_t_loose": np.asarray(r["term_t_loose"])[i],
            "term_t_strict": np.asarray(r["term_t_strict"])[i]}


def kind_models(kr: list[dict]) -> dict | None:
    """Per-tag kind models ("_all" = pooled over every kind term) fitted on kind rows kr."""
    if not kr:
        return None
    out = {"_all": C6.EngineModel.fit(*E6.training_set(kr, False))}
    import points6_kindx as X
    for tag in X.TAGS:
        sub = [s for s in (_sub(r, tag) for r in kr) if s["terms"]]
        if len(sub) >= MIN_TAG:
            out[tag] = C6.EngineModel.fit(*E6.training_set(sub, False))
    return out


def fit_models3(train: dict) -> tuple[dict, dict]:
    for f, tr in train.items():
        E6._ALLOWED[f] = {k for k, v in E6.cull_patterns([r.get("_fact", r) for r in tr if r["fact_train"]]).items()
                          if v <= E6.CULL_RATIO}
    mf, mk = {}, {}
    for f, tr in train.items():
        mf[f] = C6.EngineModel.fit(*E6.training_set([r.get("_fact", r) for r in tr if r["fact_train"]], False))
        mk[f] = kind_models([r for r in tr if r["source"] != "fact"])
    return mf, mk


def group_mult(recs: dict, rows: list[dict], idx: list[int]) -> dict:
    """Re-planning factors per kind source group (own fit with >= MIN_GROUP training rounds, else pooled)."""
    kr = [i for i in idx if rows[i]["source"] != "fact"]
    out = {"all": RE.fit_mult([recs[i] for i in kr]) if kr else None}
    for g in {rows[i]["source"] for i in kr}:
        gi = [i for i in kr if rows[i]["source"] == g]
        out[g.split(":", 1)[1]] = RE.fit_mult([recs[i] for i in gi]) if len(gi) >= MIN_GROUP else out["all"]
    return out


def evaluate3(rows: list[dict], key, train: dict, pack, emb, adaptive: bool = True, score: set | None = None,
              build_key=None) -> dict:
    """evaluate() for composed kinds3 rows: per-tag kind models, per-group factors; adaptive False = fixed only.
    Rows are merged with the models of build_key(row) (default key) so that training rows have records for the
    factor fit (evaluate() / forward() built only scored rows: forward's factors were fitted on nothing, i.e. 1);
    score: keys to output (default all of train)."""
    bk = build_key or key
    mf, mk = fit_models3(train)
    built = {}
    for i, r in enumerate(rows):
        f = bk(r)
        if r["terms"] and f in train:
            rc = E6.base_round(r)
            em = mk[f] if r["source"] != "fact" else mf[f]
            m = C6.merge(rc, r["pattern"], r["terms"], em, r["text"], T)
            built[i] = (rc, m, E6.row_tiers(rc, m, r, False))
    names = ("p5_fix", "p5_ad", "dp_fix", "dp_ad", "new_pool") if adaptive else ("p5_fix", "dp_fix")
    keep = [i for i, r in enumerate(rows) if key(r) in train and (score is None or key(r) in score)]
    out = {k: np.full(len(keep), -1, np.int8) for k in names}
    mults = {}
    if adaptive:
        recs = {i: RE.records(built[i][1], built[i][2], pack, emb) for i in built}
        tr_idx = {f: {id(r) for r in tr} for f, tr in train.items()}
        for f in train:
            if score is not None and f not in score:
                continue
            fi = [i for i in built if id(rows[i]) in tr_idx[f]]
            mults[f] = (RE.fit_mult([recs[i] for i in fi if rows[i]["fact_train"] and rows[i]["source"] == "fact"]),
                        group_mult(recs, rows, fi))
    for n, i in enumerate(keep):
        r = rows[i]
        r5 = r["r5"]
        out["p5_fix"][n] = P3.walk(r5["t"], r5["seq"], T)
        if adaptive:
            out["p5_ad"][n] = E6.adaptive(r5, r5["t"], pack, emb, False)[0]
        if i not in built:
            rc = E6.base_round(r)
            out["dp_fix"][n] = P3.walk(rc["t"], rc["seq"], T)
            if adaptive:
                out["dp_ad"][n] = out["new_pool"][n] = out["p5_ad"][n]
            continue
        _, m, tm = built[i]
        out["dp_fix"][n] = P3.walk(tm, m["seq"], T)
        if adaptive:
            f = key(r)
            out["dp_ad"][n] = RE.play(C6.adaptive_prep6(m, pack, emb, T, "dev"), tm)[0]
            mf_, mg = mults[f]
            M = mg.get(r["source"].split(":", 1)[1], mg["all"]) if r["source"] != "fact" else mf_
            out["new_pool"][n] = RE.play(C6.adaptive_prep6(m, pack, emb, T, "dev", ext=dict(mult=M)), tm)[0]
    out["p"] = np.array([rows[i]["p"] for i in keep])
    return dict(out=out)


def _cfg_name(c: dict) -> str:
    return f"d{c['depth']}_cap{c['cap']}_{'clause' if c['clause'] else 'noclause'}_{c['prec']}"


def rounds3() -> None:
    """rounds3 <base> <kinds2 out dir> <kinds3 dir>: per-fold configuration choice on training folds (fixed
    order), then the full fold-honest evaluation; identity, comparisons vs base and vs kinds2, splits, tier mix."""
    base, k2, k3 = (Path(x) for x in sys.argv[2:5])
    t0 = time.time()
    rows0 = tagged_rows3(base, k3)
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    folds = sorted({r["fold"] for r in rows0})
    pts_cfg = {}
    cache = k3 / "grid.json"
    if cache.exists():
        pts_cfg = {n: (c, {int(p): v for p, v in d.items()}) for n, (c, d) in json.loads(cache.read_text()).items()}
    for c in [c for c in K3_GRID if _cfg_name(c) not in pts_cfg]:
        rows = [compose_row(r, c) for r in rows0]
        ev = evaluate3(rows, lambda r: r["fold"], {f: [r for r in rows if r["fold"] != f] for f in folds}, pack,
                       emb, adaptive=False)["out"]
        pts_cfg[_cfg_name(c)] = (c, dict(zip(ev["p"].tolist(), RE.pts_of(ev["dp_fix"]).tolist())))
        print(f"{_cfg_name(c)}: mean fixed {np.mean(list(pts_cfg[_cfg_name(c)][1].values())):.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    cache.write_text(json.dumps(pts_cfg), encoding="utf-8")
    fold_of = {r["p"]: r["fold"] for r in rows0}
    chosen = {}
    for f in folds:
        sc = {n: np.mean([v for p, v in d.items() if fold_of[p] != f]) for n, (_, d) in pts_cfg.items()}
        chosen[f] = max(sc, key=sc.get)
    print("chosen per fold:", chosen, flush=True)
    outs, rows_by_p = [], {}
    for name in sorted(set(chosen.values())):
        c = pts_cfg[name][0]
        rows = [compose_row(r, c) for r in rows0]
        fs = [f for f in folds if chosen[f] == name]
        ev = evaluate3(rows, lambda r: r["fold"], {f: [r for r in rows if r["fold"] != f] for f in folds}, pack, emb,
                       score=set(fs))
        outs.append(ev["out"])
        rows_by_p.update({r["p"]: r for r in rows if r["fold"] in fs})
    out = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    np.savez(k3 / "replan_eval.npz", **out)
    rb, vb = {p: rows_by_p[p] for p in out["p"].tolist()}, as_dicts([], out)[1]
    ps_base = {p for p, r in rb.items() if r["fact_train"] and r["source"] == "fact"}  # base prompts not reached
    ident = identity(base, out, ps_base)
    ident["n_checked"] = len(ps_base)
    ident["n_base_reached"] = sum(r["fact_train"] and r["source"] != "fact" for r in rb.values())
    print("identity (mismatches on base prompts the kind index does not reach):", ident, flush=True)
    (k3 / "rows.json").write_text(json.dumps({str(p): r["source"] for p, r in rb.items()}), encoding="utf-8")
    ra, va = load(base, "replan_eval.npz")
    r2, v2 = _k2_rows(k2), load_npz(k2 / "replan_eval.npz")
    res = dict(identity_mismatch=ident, chosen=chosen, cfg_means={n: round(float(np.mean(list(d.values()))), 2)
                                                                  for n, (_, d) in pts_cfg.items()},
               vs_base=report(ra, va, rb, vb), vs_kinds2=report(r2, v2, rb, vb),
               split=split3(ra, va, r2, v2, rb, vb), tiers=tier_mix(ra, va, r2, v2, rb, vb),
               sec=round(time.time() - t0, 1))
    (k3 / "compare.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("identity_mismatch", "chosen", "split", "tiers")}, indent=1)[:5000])


def _k2_rows(k2: Path) -> dict:
    """kinds2 rows: the kinds arm's rows (rounds.pkl in points6_kinds, sources in kinds2 rows.json)."""
    src = json.loads((k2 / "rows.json").read_text(encoding="utf-8"))
    with (k2.parent / "points6_kinds" / "rounds.pkl").open("rb") as h:
        rows = {r["p"]: r for r in pickle.load(h)["rows"]}
    return {p: {**r, "source": src[str(p)]} for p, r in rows.items()}


def split3(ra, va, r2, v2, rb, vb) -> dict:
    """Points per round by the kinds3 source group of the prompt, vs base and vs kinds2."""
    out = {}
    groups = {}
    for p, r in rb.items():
        groups.setdefault(r["source"], []).append(p)
    for g, ps in sorted(groups.items()):
        out[g] = {}
        for mode, var, p5 in ARMS:
            out[g][mode] = dict(vs_base=diff(*per_prompt(ps, ra, va, rb, vb, var, p5)),
                                vs_kinds2=diff(*per_prompt(ps, r2, v2, rb, vb, var, p5)))
    return out


TIER_NAMES = ("none", "common", "rare", "deepcut", "krillion")


def tier_mix(ra, va, r2, v2, rb, vb) -> dict:
    """Share of rounds by tier of the first accepted try (common = plankton / too clever / schooler), over the
    prompts any arm touches."""
    ps = sorted(set(ra) | set(r2) | set(rb))
    out = {}
    for mode, var, p5 in ARMS:
        for name, (rx, vx) in (("base", (ra, va)), ("kinds2", (r2, v2)), ("kinds3", (rb, vb))):
            t = np.array([vx[var][p] if p in rx else vb[p5][p] if p in rb else vx[p5].get(p, v2[p5].get(p, -1))
                          for p in ps])
            g = np.select([t < 0, t <= 2, t == 3, t == 4], [0, 1, 2, 3], 4)
            out[f"{mode} {name}"] = {TIER_NAMES[k]: round(float((g == k).mean()), 3) for k in range(5)}
            out[f"{mode} {name}"]["n"] = len(ps)
    return out


def forward3() -> None:
    """forward3 <base> <kinds3 dir> <cfg name> [<last fit day>]: fit on archive days <= day, score later days."""
    base, k3, name = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    if len(sys.argv) > 5:
        FWD_DAY[0] = int(sys.argv[5])
    c = next(c for c in K3_GRID if _cfg_name(c) == name)
    rows = [compose_row(r, c) for r in tagged_rows3(base, k3)]
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    day = {r["p"]: P5.day_of(pack["ids"][r["p"]]) for r in rows}
    key = lambda r: "test" if day[r["p"]] > FWD_DAY[0] else None  # noqa: E731
    train = {"test": [r for r in rows if day[r["p"]] <= FWD_DAY[0]]}
    out = evaluate3(rows, key, train, pack, emb, build_key=lambda r: "test")["out"]  # train rows: in-sample
    test = set(out["p"].tolist())
    rb, vb = as_dicts([r for r in rows if r["p"] in test], out)
    ra = {p: r for p, r in rb.items() if r["fact_train"]}
    va = {k: {p: v[p] for p in ra} for k, v in vb.items()}
    for p, r in ra.items():  # base prompts the index reaches: their base-arm outcome is the plain round's
        if r["source"] != "fact":
            rc = E6.base_round(r["_fact"])
            va["dp_fix"][p] = int(P3.walk(rc["t"], rc["seq"], T))
            va["dp_ad"][p] = va["new_pool"][p] = va["p5_ad"][p]
    res = dict(n_train=len(train["test"]), n_train_kind=sum(r["source"] != "fact" for r in train["test"]),
               n_test=len(test), n_test_kind=sum(r["source"] != "fact" for r in rb.values()),
               **report(ra, va, rb, vb, pools=("R>day",)), last_fit_day=FWD_DAY[0], cfg=name)
    (k3 / f"forward_{FWD_DAY[0]}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("n_train", "n_train_kind", "n_test", "n_test_kind", "fix", "ad")},
                     indent=1)[:3000], flush=True)


def fit3() -> None:
    """fit3 <base> <kinds3 dir> <cfg name>: serving per-tag kind models + per-group factors beside the base-arm
    fact model and replan.json already in C6.MODEL_DIR (copied from points6_kinds2)."""
    base, k3, name = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    c = next(c for c in K3_GRID if _cfg_name(c) == name)
    rows = [compose_row(r, c) for r in tagged_rows3(base, k3)]
    with (k3 / "rounds.pkl").open("rb") as h:
        shards = pickle.load(h)["shards"]
    fm = json.loads(C6.MODEL_PATH.read_text(encoding="utf-8"))
    assert fm["table_shards"] == shards, "fact model and kinds3 rounds on different tables"
    pack = H.load()
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    folds = sorted({r["fold"] for r in rows})
    _, mk = fit_models3({f: [r for r in rows if r["fold"] != f] for f in folds})
    kr = [i for i, r in enumerate(rows) if r["source"] != "fact"]
    recs = {}
    for i in kr:  # out-of-fold kind models, as fit2
        r = rows[i]
        rc = E6.base_round(r)
        m = C6.merge(rc, r["pattern"], r["terms"], mk[r["fold"]], r["text"], T)
        recs[i] = RE.records(m, E6.row_tiers(rc, m, r, False), pack, emb)
    E6._ALLOWED.update({f: set(fm["cull_patterns"]) for f in folds})
    km = kind_models([rows[i] for i in kr])
    mult = {g: (np.round(v, 4).tolist() if v is not None else None) for g, v in group_mult(recs, rows, kr).items()}
    meta = dict(names=C6.EngineModel.NAMES, table_shards=shards, config=c, features=list(C6.KIND_FEATURES),
                tags={t: m.to_json() for t, m in km.items()},
                trained_on=f"{len(kr)} dev prompts with kind terms ({_cfg_name(c)})",
                built=time.strftime("%Y-%m-%d %H:%M"))
    (C6.MODEL_DIR / "kind_model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    rp = CL.ReplanModel.load()
    rp.d["mult_kind"] = mult
    rp.save()
    print("saved", C6.MODEL_DIR / "kind_model.json", "tags", sorted(km), "mult_kind", sorted(mult))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"rounds2": rounds2, "forward": forward, "fit2": fit2, "rounds3": rounds3, "forward3": forward3,
     "fit3": fit3}.get(cmd, main)()
