"""Coverage of rare / deep-cut / Krillion dev answers by pool v2, gated per prompt (dev prompts only;
split.json test ids and data/fresh are never read; answers are used only for this measurement).

    .venv\\Scripts\\python scripts\\pool\\eval_pool_v2.py      -> data/experiments/pool_v2/results.json

Match levels: key = norm_key(answer) is a v2 key; norm = key or a singular/plural variant (the coverage
study's "+norm" level, the level of the other-wikis 89.9% ceiling). The old pool is measured on the same
keys (rows flagged wiki_pool), so old vs v2 is like for like.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, r"D:\Dev\krillion-solved\scripts\experiments\prompt_types")
import pool_v2 as P  # noqa: E402
import pool_v2_sources as S  # noqa: E402
from cov_common import dev_prompts, plural_variants  # noqa: E402
from prompt_parser import parse  # noqa: E402

OUT = S.ROOT / "data" / "experiments" / "pool_v2"
TIERS = {5: "krillion", 4: "deepcut", 3: "rare"}
ALL_GATES = list(S.TIER_NAMES)


def row_flags(pool: P.PoolV2) -> dict[str, np.ndarray]:
    """Per-row bit masks used below. bit g (0-4) = tier g; bit 5 = old pool; bit 6 = embedded;
    bits 8-11 = en_all-only default/long-tail row by view band (0, 1-4, 5-9, junk or >=10 not in old pool)."""
    f = (np.uint32(1) << pool.tier.astype(np.uint32))
    f |= np.where(pool.has_source("wiki_pool"), np.uint32(1 << 5), np.uint32(0))
    f |= np.where(pool.done, np.uint32(1 << 6), np.uint32(0))
    other_default = S.source_mask([n for n, t in S.SOURCES if t == S.DEFAULT and n != "wiki_pool"])
    en_only = pool.has_source("en_all") & ~pool.has_source("wiki_pool") & ((pool.sources & other_default) == 0)
    v = pool.views
    band = np.select([pool.junk | (v >= 10), v <= 0, v <= 4], [3, 0, 1], 2)
    f |= np.where(en_only, np.uint32(1) << (8 + band).astype(np.uint32), np.uint32(0))
    return {"flags": f, "en_only": en_only, "band": band}


def answer_flags(pool: P.PoolV2, flags: np.ndarray, answers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(OR of row flags over the answer's key + plural variants, flags of the exact key row)."""
    keys, owner, is_key = [], [], []
    for i, a in enumerate(answers):
        nk = P.norm_key(a)
        for j, k in enumerate([nk, *plural_variants(nk)]):
            keys.append(k)
            owner.append(i)
            is_key.append(j == 0)
    rows = pool.rows_of_keys(keys)
    owner, is_key = np.array(owner), np.array(is_key)
    hit = rows >= 0
    rf = np.zeros(len(rows), np.uint32)
    rf[hit] = flags[rows[hit]]
    norm = np.zeros(len(answers), np.uint32)
    np.bitwise_or.at(norm, owner, rf)
    exact = np.zeros(len(answers), np.uint32)
    np.bitwise_or.at(exact, owner[is_key], rf[is_key])
    return norm, exact


def tier_bits(gates) -> int:
    return sum(1 << S.TIER_NAMES.index(g) for g in gates)


def main() -> int:
    pool = P.load()
    rf = row_flags(pool)
    prompts = dev_prompts()
    uid: dict[str, int] = {}
    per_prompt = []
    for p in prompts:
        by_t = defaultdict(list)
        for a, t in zip(p["answers"], p["tiers"]):
            if t in TIERS:
                by_t[t].append(uid.setdefault(a, len(uid)))
        parsed = parse(p["text"])
        per_prompt.append((p, parsed, P.gates_for(parsed), {t: np.array(v) for t, v in by_t.items()}))
    norm, exact = answer_flags(pool, rf["flags"], list(uid))
    emb_bit = np.uint32(1 << 6)

    configs = {
        "old pool (floor 10)": lambda g: (1 << 5, False),
        "v2 default gate only": lambda g: (tier_bits(["default"]), False),
        "v2 gated per prompt": lambda g: (tier_bits(g), False),
        "v2 gated, but word gate for every prompt":
            lambda g: (tier_bits(set(g) | {"word"}), False),
        "v2 gated, but foodbrand gate for every prompt":
            lambda g: (tier_bits(set(g) | {"foodbrand"}), False),
        "v2 default+word+foodbrand for every prompt":lambda g: (tier_bits(["default", "word", "foodbrand"]), False),
        "v2 everything on disk (all gates)": lambda g: (tier_bits(ALL_GATES), False),
        "v2 gated per prompt, embedded rows only (now)": lambda g: (tier_bits(g), True),
    }
    results = {"prompts": len(per_prompt), "coverage": {}}
    for name, cfg in configs.items():
        res = {}
        for level, af in (("norm", norm), ("key", exact)):
            for t, tn in TIERS.items():
                cov = tot = 0
                shares = []
                for p, parsed, gates, by_t in per_prompt:
                    if t not in by_t:
                        continue
                    bits, need_emb = cfg(gates)
                    f = af[by_t[t]]
                    ok = (f & np.uint32(bits)) != 0
                    if need_emb:
                        ok &= (f & emb_bit) != 0  # approximate: some matching row is embedded
                    cov += int(ok.sum())
                    tot += len(ok)
                    shares.append(ok.mean())
                res[f"{tn}_{level}"] = [round(100 * cov / tot, 2), round(100 * float(np.mean(shares)), 2), tot]
        results["coverage"][name] = res
        print(name, {k: v[:2] for k, v in res.items() if k.endswith("norm")}, flush=True)

    results["en_bands"] = en_bands(pool, rf, norm, per_prompt)
    results["pool_size"] = pool_sizes(pool, per_prompt)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps({"en_bands": results["en_bands"], "pool_size": results["pool_size"]}, indent=1))
    return 0


def en_bands(pool, rf, norm, per_prompt) -> dict:
    """Answer slots gained over the old pool by en_all-only rows (English titles in no other default source)
    of each view band."""
    names = ["0 views", "1-4 views", "5-9 views", ">=10 or junk-shaped"]
    out = {}
    for b, bn in enumerate(names):
        terms = int((rf["en_only"] & (rf["band"] == b)).sum())
        row = {"terms": terms}
        for t, tn in TIERS.items():
            ids = np.concatenate([by_t[t] for _, _, _, by_t in per_prompt if t in by_t])
            f = norm[ids]
            in_band = (f & np.uint32(1 << (8 + b))) != 0
            covered_else = (f & np.uint32(1 << 5)) != 0  # old pool
            row[tn] = int((in_band & ~covered_else).sum())
        out[bn] = row
    return out


def pool_sizes(pool, per_prompt) -> dict:
    counts = {g: int((pool.tier == i).sum()) for i, g in enumerate(S.TIER_NAMES)}
    emb = {g: int(((pool.tier == i) & pool.done).sum()) for i, g in enumerate(S.TIER_NAMES)}
    by_cat = defaultdict(list)
    for p, parsed, gates, _ in per_prompt:
        by_cat[parsed.get("category", "?")].append(gates)
    out = {"gate_terms": counts, "gate_terms_embedded": emb, "by_category": {}}
    for cat, gl in sorted(by_cat.items(), key=lambda x: -len(x[1])):
        sizes = [sum(counts[g] for g in gates) for gates in gl]
        out["by_category"][cat] = {
            "prompts": len(gl), "word_gate_share": round(np.mean(["word" in g for g in gl]), 3),
            "foodbrand_gate_share": round(np.mean(["foodbrand" in g for g in gl]), 3),
            "mean_pool": int(np.mean(sizes)), "min_pool": int(min(sizes)), "max_pool": int(max(sizes))}
    return out


if __name__ == "__main__":
    sys.exit(main())
