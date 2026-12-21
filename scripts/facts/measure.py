"""Measure the fact engine on DEV prompts only (split.json dev_folds; the locked test ids are never read).

Answers are used only to score the engine's output, never to build queries. Per prompt: parse -> query ->
candidates; precision, recall by tier, and a 16-try simulation under simple orderings, compared with the
current model's fold-honest 16-try outcome on the same prompt (ref_outcomes.py, points5 `hardera`).

    python scripts/facts/measure.py [--max-shards N] [--tag NAME]
      -> data/experiments/facts/measure_<tag>.json, prompts_<tag>.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from fx_exec import Engine  # noqa: E402
from fx_index import FX, norm_key, plural_variants  # noqa: E402
from fx_parse import ORDER, parse_fact, pt_parse  # noqa: E402

try:
    from fx_parse import v2_patterns  # noqa: E402
except ImportError:  # an older parser
    def v2_patterns(q):
        return []

OUT = ROOT / "data" / "experiments" / "facts"
UNIT_PTS = np.array([10, 15, 30, 60, 85, 100])  # raw tier 0..5 (plankton .. Krillion)
TRIES = 16
CAP = 50_000


def dev_prompts() -> list[tuple[int, dict]]:
    split = json.loads((ROOT / "data" / "dataset" / "split.json").read_text(encoding="utf-8"))
    dev = {p for f in split["dev_folds"] for p in f} - set(split["test"])
    out = []
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as h:
        for i, line in enumerate(h):
            row = json.loads(line)
            if row["id"] in dev:
                out.append((i, row))
    return out


def cand_keys(fx: FX, rows: np.ndarray) -> dict[int, set[str]]:
    """row -> its normalised name keys (label, aliases, enwiki)."""
    if getattr(fx, "keys", None) is None:  # slim index
        return fx.row_keys(rows)
    q = pa.array(fx.qid[rows].astype(np.uint32))
    sub = fx.keys.filter(pc.is_in(fx.keys["qid"], value_set=q))
    by_q: dict[int, set[str]] = defaultdict(set)
    for k, qq in zip(sub["key"].to_pylist(), sub["qid"].to_pylist()):
        by_q[qq].add(k)
    return {int(r): by_q.get(int(fx.qid[r]), set()) for r in rows}


def answer_map(row: dict) -> dict[str, int]:
    m: dict[str, int] = {}
    for a, t in zip(row["answers"], row["tiers"]):
        k = norm_key(a)
        for v in [k] + plural_variants(k):
            m[v] = max(m.get(v, -1), t)
    return m


def orderings(rows: np.ndarray, sl: np.ndarray) -> dict[str, np.ndarray]:
    ls = np.log1p(sl)
    med = np.median(ls) if len(ls) else 0.0
    return {"popular": np.argsort(-sl, kind="stable"), "mid": np.argsort(np.abs(ls - med), kind="stable"),
            "obscure": np.argsort(sl, kind="stable")}


def simulate(order: np.ndarray, tiers: np.ndarray, keys0: list[str], n: int = TRIES) -> int:
    """Tier of the first accepted term within n distinct guesses (-1 = none)."""
    seen = set()
    for i in order:
        if keys0[i] in seen:
            continue
        seen.add(keys0[i])
        if tiers[i] >= 0:
            return int(tiers[i])
        if len(seen) >= n:
            break
    return -1


def run_prompt(eng: Engine, row: dict) -> dict:
    t0 = time.time()
    q = parse_fact(row["text"])
    rec = {"query": q is not None, "pattern": q["patterns"][0] if q else None,
           "patterns": q["patterns"] if q else [], "v2": v2_patterns(q)}
    res = eng.run(q) if q else None
    rec["resolved"] = res is not None
    if res is not None:
        rec["closed"] = bool(getattr(res, "closed", False))
        rec["info"] = {k: v for k, v in getattr(res, "info", {}).items() if k in ("coverage", "why", "n_base")}
    if res is None:
        rec["sec"] = time.time() - t0
        return rec
    rows = res.rows[:CAP]
    keys = cand_keys(eng.fx, rows)
    amap = answer_map(row)
    tiers = np.array([max((amap.get(k, -1) for k in keys[int(r)]), default=-1) for r in rows], np.int64)
    keys0 = [norm_key(eng.fx.labels[r] or "") for r in rows] if len(rows) <= 5000 else \
        [str(int(eng.fx.qid[r])) for r in rows]
    sl = eng.fx.sitelinks[rows]
    covered = set()
    for r in rows:
        covered |= keys[int(r)]
    rec.update(n=int(len(res.rows)), acc=int((tiers >= 0).sum()),
               acc_tiers=np.bincount(tiers[tiers >= 0], minlength=6).tolist(),
               ans_tiers=np.bincount(np.asarray(row["tiers"]), minlength=6).tolist(),
               rec_tiers=np.bincount([t for a, t in zip(row["answers"], row["tiers"]) if norm_key(a) in covered],
                                     minlength=6).tolist(),
               sim={k: simulate(o, tiers, keys0) for k, o in orderings(rows, sl).items()},
               sim10={k: simulate(o, tiers, keys0, 10) for k, o in orderings(rows, sl).items()},
               sec=time.time() - t0)
    return rec


def unhandled_sig(row: dict) -> str:
    pt = pt_parse(row["text"])
    parts = set()
    for r in pt["rules"]:
        if r.get("scope", "main") != "main" or r["type"] in ("association", "domain"):
            continue
        tag = r["type"]
        if r["type"] == "property":
            tag += ":" + (r.get("how") or "")
        elif r["type"] == "number":
            tag += ":" + (r.get("what") or "?")
        elif r["type"] in ("place", "membership", "event", "award", "status", "era", "language"):
            tag += ":" + (r.get("how") or "name")
        parts.add(tag)
    return "+".join(sorted(parts)) or "none"


def pts(t: np.ndarray) -> float:
    return float(np.where(t >= 0, UNIT_PTS[np.clip(t, 0, 5)], 0).mean()) if len(t) else float("nan")


def summarise(recs: list[dict], ref: dict[int, int], ref6: dict[int, int]) -> dict:
    res = [r for r in recs if r.get("resolved")]
    out = {"n_dev": len(recs), "n_query": sum(r["query"] for r in recs), "n_resolved": len(res)}
    by_cat = Counter((r["category"], r["query"], r.get("resolved", False)) for r in recs)
    out["by_category"] = {f"{c}|q={q}|res={s}": n for (c, q, s), n in sorted(by_cat.items())}

    def block(rs: list[dict]) -> dict:
        if not rs:
            return {"n": 0}
        b = {"n": len(rs), "median_terms": float(np.median([r["n"] for r in rs])),
             "precision_micro": sum(r["acc"] for r in rs) / max(1, sum(min(r["n"], CAP) for r in rs)),
             "precision_macro": float(np.mean([r["acc"] / max(1, min(r["n"], CAP)) for r in rs]))}
        at, rt = np.sum([r["ans_tiers"] for r in rs], 0), np.sum([r["rec_tiers"] for r in rs], 0)
        b["recall_by_tier"] = {n: float(rt[i] / at[i]) if at[i] else None for i, n in
                               enumerate(["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"])}
        b["recall_rare_plus"] = float(rt[3:].sum() / max(1, at[3:].sum()))
        b["accepted_tier_mix"] = (np.sum([r["acc_tiers"] for r in rs], 0) /
                                  max(1, sum(r["acc"] for r in rs))).round(3).tolist()
        rt16 = np.array([ref[r["idx"]] for r in rs])
        rt6 = np.array([ref6[r["idx"]] for r in rs])
        b["model16"] = {"any": float((rt16 >= 0).mean()), "pts": pts(rt16), "rare_plus": float((rt16 >= 3).mean())}
        for k in ("popular", "mid", "obscure"):
            e = np.array([r["sim"][k] for r in rs])
            hyb = np.where(rt6 >= 0, rt6, np.array([r["sim10"][k] for r in rs]))
            b[k] = {"any": float((e >= 0).mean()), "pts": pts(e), "rare_plus": float((e >= 3).mean()),
                    "model6_then_engine10_pts": pts(hyb), "model6_then_engine10_any": float((hyb >= 0).mean())}
        empty = [r for r in rs if ref[r["idx"]] < 0]
        b["model_empty"] = {"n": len(empty)}
        for k in ("popular", "mid", "obscure"):
            e = np.array([r["sim"][k] for r in empty])
            b["model_empty"][k] = {"any": float((e >= 0).mean()) if len(e) else None, "pts": pts(e)}
        return b

    out["all_resolved"] = block(res)
    out["facts_only"] = block([r for r in res if r["pattern"] != "z_class"])
    out["by_pattern"] = {p: block([r for r in res if r["pattern"] == p]) for p in ORDER}
    out["by_pattern_any"] = {p: {"n_query": sum(p in r["patterns"] for r in recs),
                                 "n_resolved": sum(p in r["patterns"] for r in res)} for p in ORDER}
    v2s = sorted({v for r in recs for v in r.get("v2", [])})
    out["by_v2"] = {v: {"n_query": sum(v in r.get("v2", []) for r in recs),
                        "n_resolved": sum(v in r.get("v2", []) for r in res),
                        **block([r for r in res if v in r.get("v2", [])])} for v in v2s}
    out["closed_sets"] = closed_table(res)
    fact_unh = [r for r in recs if r["category"] == "fact" and not r.get("resolved")]
    out["unhandled_fact_signatures"] = Counter(r["sig"] for r in fact_unh).most_common(25)
    out["sec_per_resolved"] = float(np.mean([r["sec"] for r in res])) if res else None
    out["sec_max"] = float(np.max([r["sec"] for r in res])) if res else None
    return out


def closed_table(res: list[dict]) -> dict:
    """How exact the closed sets are: share of the game's accepted answers inside the set (answers covered) and
    share of the set that the game accepts (precision), per prompt then macro-averaged; also open queries."""
    def agg(rs: list[dict]) -> dict:
        if not rs:
            return {"n": 0}
        inside = [sum(r["rec_tiers"]) / max(1, sum(r["ans_tiers"])) for r in rs]
        prec = [r["acc"] / max(1, min(r["n"], CAP)) for r in rs]
        return {"n": len(rs), "median_terms": float(np.median([r["n"] for r in rs])),
                "answers_inside_set": float(np.mean(inside)), "answers_inside_min": float(np.min(inside)),
                "set_accepted": float(np.mean(prec)), "set_accepted_min": float(np.min(prec)),
                "all_answers_inside_share": float(np.mean([x >= 0.999 for x in inside])),
                "set_all_accepted_share": float(np.mean([x >= 0.999 for x in prec]))}
    out = {"closed": agg([r for r in res if r.get("closed")]), "open": agg([r for r in res if not r.get("closed")])}
    whys = sorted({r.get("info", {}).get("why", "?") for r in res if r.get("closed")})
    out["closed_by_why"] = {w: agg([r for r in res if r.get("closed") and r.get("info", {}).get("why") == w])
                            for w in whys}
    out["closed_by_pattern"] = {p: agg([r for r in res if r.get("closed") and r["pattern"] == p]) for p in ORDER
                                if any(r.get("closed") and r["pattern"] == p for r in res)}
    return out


def main() -> None:
    ms = int(sys.argv[sys.argv.index("--max-shards") + 1]) if "--max-shards" in sys.argv else None
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ("all" if ms is None else f"s{ms}")
    t0 = time.time()
    fx = FX.load(max_shards=ms)
    print(f"loaded {len(fx.shards)} shards frac {fx.frac:.3f} in {time.time() - t0:.0f}s", flush=True)
    eng = Engine(fx)
    ref_d = np.load(OUT / "ref_hardera.npz")
    ref = dict(zip(ref_d["p"].tolist(), ref_d["t16"].tolist()))
    ref6 = dict(zip(ref_d["p"].tolist(), ref_d["t6"].tolist()))
    pt_cat = {}
    recs = []
    for n, (i, row) in enumerate(dev_prompts()):
        rec = run_prompt(eng, row)
        rec.update(idx=i, id=row["id"], category=pt_cat.setdefault(i, pt_parse(row["text"])["category"]))
        if not rec.get("resolved"):
            rec["sig"] = unhandled_sig(row)
        recs.append(rec)
        if n % 200 == 0:
            print(f"  {n} prompts {time.time() - t0:.0f}s", flush=True)
    summ = summarise(recs, ref, ref6)
    summ.update(frac=fx.frac, shards=len(fx.shards), tag=tag)
    try:
        from fx_slim import mem_stats
        summ["memory_gb"] = mem_stats()
        print(f"memory {summ['memory_gb']}", flush=True)
    except ImportError:
        pass
    (OUT / f"measure_{tag}.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    with (OUT / f"prompts_{tag}.jsonl").open("w", encoding="utf-8") as h:
        for r in recs:
            h.write(json.dumps(r) + "\n")
    b = summ["facts_only"]
    print(f"done {time.time() - t0:.0f}s: query {summ['n_query']} resolved {summ['n_resolved']} / {summ['n_dev']}; "
          f"facts {b.get('n')}", flush=True)


if __name__ == "__main__":
    main()
