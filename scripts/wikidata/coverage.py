"""Coverage of the Wikidata table against the game, DEV prompts only (never split.json "test", never data/fresh/).

    .venv\\Scripts\\python.exe scripts\\wikidata\\coverage.py [--max-shards N]

1. Share of rare / deep-cut / Krillion answers whose normalised key matches a kept item's label, alias or
   enwiki title (exact key, and exact-or-plural-variant).
2. For the 20 most frequent THINGs among "type" and "fact" prompts (prompt_parser), find_class() top class:
   recall = share of the prompt's accepted answers that are instances of the class (transitive P31/P279),
   precision = share of the class's instance keys that are accepted answers of that prompt (a lower bound:
   the game's lists are not exhaustive). Also the best of the top-5 classes (oracle) for reference.
Answers are used for this measurement only; only aggregate numbers are written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "prompt_types"))

from wd import WD  # noqa: E402  (also puts scripts/experiments/coverage on sys.path)
from cov_common import TIER_NAMES, dev_prompts, norm_key, plural_variants  # noqa: E402
from prompt_parser import parse  # noqa: E402

OUT = Path(r"D:\Dev\krillion-solved\data\experiments\wikidata")
HARD = {3, 4, 5}  # rare, deepcut, krillion


def match(key: str, keys) -> tuple[bool, bool]:
    exact = key in keys
    return exact, exact or any(v in keys for v in plural_variants(key))


def answer_coverage(prompts: list[dict], keys) -> dict:
    tot, ex, pl = Counter(), Counter(), Counter()
    for p in prompts:
        for a, t in zip(p["answers"], p["tiers"]):
            name = TIER_NAMES[t] if 0 <= t < len(TIER_NAMES) else str(t)
            e, v = match(norm_key(a), keys)
            for g in (name, "hard (rare+deepcut+krillion)" if t in HARD else "easy (plankton..schooler)", "all"):
                tot[g] += 1
                ex[g] += e
                pl[g] += v
    return {g: {"n": tot[g], "exact": round(ex[g] / tot[g], 4), "exact_or_plural": round(pl[g] / tot[g], 4)}
            for g in tot}


def head_nouns(prompts: list[dict], wd: WD, top: int = 20) -> dict:
    by_thing: dict[str, list[dict]] = defaultdict(list)
    for p in prompts:
        r = parse(p["text"])
        if r["category"] in ("type", "fact"):
            by_thing[r["thing"].lower()].append(p)
    out = {}
    for thing, ps in sorted(by_thing.items(), key=lambda kv: -len(kv[1]))[:top]:
        cands = wd.find_class(thing, k=5)
        res = {"prompts": len(ps), "classes": [(f"Q{q}", lab, n) for q, lab, n in cands]}
        scored = []
        for q, lab, n in cands:
            keys = wd.row_keys(wd.members(q)) if n <= 3_000_000 else set()
            rec, prec = [], []
            for p in ps:
                ans = {norm_key(a) for a in p["answers"]}
                hit = sum(match(a, keys)[1] for a in ans)
                rec.append(hit / max(len(ans), 1))
                prec.append(len(keys & ans) / max(len(keys), 1))
            scored.append((f"Q{q}", lab, round(sum(rec) / len(rec), 3), round(sum(prec) / len(prec), 4), len(keys)))
        res["top1"] = scored[0] if scored else None
        res["best_of_5_by_recall"] = max(scored, key=lambda s: s[2]) if scored else None
        out[thing] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-shards", type=int, default=None)
    args = ap.parse_args()
    t = time.time()
    wd = WD.load(max_shards=args.max_shards)
    n_keys = wd.keys.num_rows
    print(f"loaded {wd.t.num_rows:,} items, {n_keys:,} (key, item) pairs in {time.time() - t:.0f}s")
    prompts = dev_prompts()
    print(f"{len(prompts)} dev prompts")
    wanted = set()
    for p in prompts:
        for a in p["answers"]:
            k = norm_key(a)
            wanted.add(k)
            wanted.update(plural_variants(k))
    keys = wd.existing_keys(wanted)
    res = {"items": wd.t.num_rows, "key_pairs": n_keys, "answer_coverage": answer_coverage(prompts, keys)}
    for g, v in res["answer_coverage"].items():
        print(f"  {g:32s} n={v['n']:>8} exact={v['exact']:.3f} +plural={v['exact_or_plural']:.3f}")
    res["head_nouns"] = head_nouns(prompts, wd)
    print("\nthing | prompts | top1 class (recall, precision, instance keys) | best of 5 by recall")
    for thing, r in res["head_nouns"].items():
        print(f"  {thing} | {r['prompts']} | {r['top1']} | {r['best_of_5_by_recall']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
