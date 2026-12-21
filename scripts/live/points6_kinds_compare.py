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


def evaluate(rows: list[dict], key, train: dict, pack, emb) -> dict:
    """Per-row outcomes (p5_fix, p5_ad, dp_fix, dp_ad, new_pool) for rows with key(row) in train; each row is
    scored with models / factors fitted on train[key(row)] (rows of other folds, or earlier days)."""
    mf, mk = fit_models(rows, train)
    built = {}
    for i, r in enumerate(rows):
        f = key(r)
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
    ev = evaluate(rows, key, train, pack, emb)
    out = ev["out"]
    test = set(out["p"].tolist())
    rb, vb = as_dicts([r for r in rows if r["p"] in test], out)
    ra = {p: r for p, r in rb.items() if r["fact_train"]}  # base arm = the same fact-side fit on base prompts
    va = {k: {p: v[p] for p in ra} for k, v in vb.items()}
    res = dict(n_train=len(train["test"]), n_train_kind=sum(r["source"] != "fact" for r in train["test"]),
               n_test=len(test), n_test_kind=sum(r["source"] != "fact" for r in rb.values()),
               **report(ra, va, rb, vb, pools=("R>day",)), last_fit_day=FWD_DAY[0])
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


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"rounds2": rounds2, "forward": forward, "fit2": fit2}.get(cmd, main)()
