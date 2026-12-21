"""Census of parsed dev prompts + join with points2 results and Wikipedia-pool coverage.

Inputs: data/experiments/prompt_types/parsed.jsonl (run_parse.py), points2_per_prompt.jsonl (dump_points2.py),
data/dataset/prompts.jsonl (answers / tiers: statistics only), data/experiments/coverage/levels.jsonl.

    python scripts/experiments/prompt_types/census.py -> data/experiments/prompt_types/census.json (+ printed tables)
"""

from __future__ import annotations

import collections
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "experiments" / "prompt_types"
POINTS = (10, 15, 30, 60, 85, 100)
PACE = 71.0
CATS = ("type", "fact", "franchise", "spelling", "association", "other", "sound", "opinion")
FACTS = ("place", "era", "status", "number", "award", "membership", "event", "language", "popularity", "property")


def jl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as h:
        return [json.loads(x) for x in h]


def pts(tier: int) -> int:
    return POINTS[tier] if tier >= 0 else 0


def rule_counts(parsed: list[dict]) -> tuple[collections.Counter, collections.Counter, collections.Counter]:
    types, facts, prop_how = collections.Counter(), collections.Counter(), collections.Counter()
    for p in parsed:
        main = [r for r in p["rules"] if r["scope"] == "main"]
        types.update({r["type"] for r in p["rules"]})
        facts.update({r["type"] for r in main if r["type"] in FACTS})
        prop_how.update({r.get("how", r.get("what", "keyword")) for r in main if r["type"] == "property"})
    return types, facts, prop_how


def coverage(rows: dict, levels: dict, ids: list[str]) -> dict:
    """Share of deep-cut (tier 4) and Krillion (tier 5) answers in the pool (levels 1-3) / any en title (1-4)."""
    hit = collections.Counter()
    for i in ids:
        if i not in levels:
            continue
        for t, lv in zip(rows[i]["tiers"], levels[i]):
            for name, tier in (("deep", 4), ("krill", 5)):
                if t == tier:
                    hit[f"{name}_n"] += 1
                    hit[f"{name}_pool"] += 1 <= lv <= 3
                    hit[f"{name}_en"] += 1 <= lv <= 4
    return {k: (hit[f"{k}_pool"] / hit[f"{k}_n"] if hit[f"{k}_n"] else None) for k in ("deep", "krill")} | {
        f"{k}_en": (hit[f"{k}_en"] / hit[f"{k}_n"] if hit[f"{k}_n"] else None) for k in ("deep", "krill")} | {
        "n_deep_answers": hit["deep_n"], "n_krill_answers": hit["krill_n"]}


def main() -> None:
    parsed = jl(OUT / "parsed.jsonl")
    rows = {r["id"]: r for r in jl(ROOT / "data" / "dataset" / "prompts.jsonl")}
    perf = {r["id"]: r for r in jl(OUT / "points2_per_prompt.jsonl")}
    levels = {r["id"]: r["levels"] for r in jl(ROOT / "data" / "experiments" / "coverage" / "levels.jsonl")}
    n = len(parsed)
    by_cat = collections.defaultdict(list)
    for p in parsed:
        by_cat[p["category"]].append(p)
    all_p6 = [pts(perf[p["id"]]["tier6"]) for p in parsed if p["id"] in perf]
    overall = st.mean(all_p6)
    res = {"n": n, "executable_share": sum(p["executable"] for p in parsed) / n, "overall_pts6": overall,
           "categories": {}}
    for c in CATS:
        ps = by_cat.get(c, [])
        if not ps:
            continue
        ev = [perf[p["id"]] for p in ps if p["id"] in perf]
        p6 = [pts(e["tier6"]) for e in ev]
        sizes = [len(rows[p["id"]]["answers"]) for p in ps]
        m6 = st.mean(p6) if p6 else None
        share = len(ps) / n
        res["categories"][c] = {
            "n": len(ps), "share": share, "executable": sum(p["executable"] for p in ps) / len(ps),
            "n_eval": len(ev), "pts1": st.mean([pts(e["tier1"]) for e in ev]) if ev else None,
            "pts6": m6, "none6": sum(e["tier6"] < 0 for e in ev) / len(ev) if ev else None,
            "deep6": sum(e["tier6"] >= 4 for e in ev) / len(ev) if ev else None,
            "median_answers": st.median(sizes),
            "loss": (PACE - (m6 if m6 is not None else overall)) * share,
        } | coverage(rows, levels, [p["id"] for p in ps])
    types, facts, prop_how = rule_counts(parsed)
    res["rule_types"] = dict(types.most_common())
    res["fact_types"] = dict(facts.most_common())
    res["property_how"] = dict(prop_how.most_common())
    (OUT / "census.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{n} dev prompts; executable {res['executable_share']:.1%}; overall pts6 {overall:.1f} on {len(all_p6)}")
    print("cat | n | share | exec | n_eval | pts1 | pts6 | none | deep+ | med ans | deep in pool/en | K in pool/en | loss")
    f = lambda x, pct=False: "-" if x is None else (f"{x:.0%}" if pct else f"{x:.1f}")  # noqa: E731
    for c, r in sorted(res["categories"].items(), key=lambda kv: -kv[1]["loss"]):
        print(f"{c} | {r['n']} | {r['share']:.1%} | {r['executable']:.0%} | {r['n_eval']} | {f(r['pts1'])} | "
              f"{f(r['pts6'])} | {f(r['none6'], 1)} | {f(r['deep6'], 1)} | {r['median_answers']:.0f} | "
              f"{f(r['deep'], 1)}/{f(r['deep_en'], 1)} | {f(r['krill'], 1)}/{f(r['krill_en'], 1)} | {r['loss']:.1f}")
    print("rule types:", res["rule_types"])
    print("fact types (prompts):", res["fact_types"])
    print("property how:", res["property_how"])


if __name__ == "__main__":
    main()
