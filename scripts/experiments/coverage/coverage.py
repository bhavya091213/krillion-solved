"""Points 1 and 3: pool coverage of dev answers by tier and answer-set size, before and
after the cheap normaliser; also 'in English Wikipedia at all' (below floor / junk-filtered).

Match levels per answer (first that hits):
  1 exact    pool.index_of(answer)  (name_key; the wiki-pool.md 80.8% figure)
  2 norm     norm_key(answer) equals norm_key of a pool string
  3 plural   singular/plural of the last word, after norm
  4 en_any   in en_titles.tsv (any English title or redirect, no floor, no junk filter)
  0 miss
Writes data/experiments/coverage/levels.jsonl (one row per dev prompt: id, levels list)
and coverage.json (tables).
Run: .venv/Scripts/python.exe scripts/experiments/coverage/coverage.py
"""

from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from cov_common import (OUT, TIER_NAMES, dev_prompts, en_title_keys, name_key, norm_key,
                        plural_variants, pool_strings, size_group)

LEVELS = ["miss", "exact", "norm", "plural", "en_any"]


def level_of(ans: str, exact: set, normset: set, en: set) -> int:
    if name_key(ans) in exact:
        return 1
    nk = norm_key(ans)
    if nk in normset:
        return 2
    if any(v in normset for v in plural_variants(nk)):
        return 3
    if name_key(ans) in en or nk in en:
        return 4
    return 0


def table(prompts, levels, tiers_sel, macro=False):
    """Cumulative coverage share per level for answers whose tier is in tiers_sel."""
    groups = defaultdict(list)  # group -> list of per-prompt arrays of levels
    for p, lv in zip(prompts, levels):
        t = np.array(p["tiers"])
        lv = np.array(lv)
        sel = np.isin(t, tiers_sel)
        if not sel.any():
            continue
        for g in ("all", size_group(len(p["answers"]))):
            groups[g].append(lv[sel])
    out = {}
    for g, arrs in groups.items():
        row = {"n_prompts": len(arrs), "n_answers": int(sum(len(a) for a in arrs))}
        for name, cond in (("exact", lambda a: a == 1),
                           ("norm", lambda a: (a >= 1) & (a <= 2)),
                           ("norm+plural", lambda a: (a >= 1) & (a <= 3)),
                           ("en_any_or_pool", lambda a: a >= 1)):
            if macro:
                row[name] = float(np.mean([cond(a).mean() for a in arrs]))
            else:
                row[name] = float(np.concatenate([cond(a) for a in arrs]).mean())
        out[g] = row
    return out


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = dev_prompts()
    strings = pool_strings()
    exact = {name_key(s) for s in strings}
    normset = {norm_key(s) for s in strings}
    del strings
    print(f"pool keys {len(exact):,} norm keys {len(normset):,} ({time.time()-t0:.0f}s)", flush=True)
    en = en_title_keys()
    en |= {norm_key(k) for k in list(en)}
    print(f"en keys {len(en):,} ({time.time()-t0:.0f}s)", flush=True)

    levels = []
    cache: dict[str, int] = {}
    for p in prompts:
        lv = []
        for a in p["answers"]:
            if a not in cache:
                cache[a] = level_of(a, exact, normset, en)
            lv.append(cache[a])
        levels.append(lv)
    with open(OUT / "levels.jsonl", "w", encoding="utf-8") as fh:
        for p, lv in zip(prompts, levels):
            fh.write(json.dumps({"id": p["id"], "levels": lv}) + "\n")

    res = {}
    sets = {"krillion": [5], "deepcut": [4], "rare": [3], "schooler": [2],
            "plankton+tooclever": [0, 1], "all accepted": [0, 1, 2, 3, 4, 5]}
    for name, ts in sets.items():
        res[name] = {"micro": table(prompts, levels, ts), "macro": table(prompts, levels, ts, macro=True)}
    (OUT / "coverage.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, r in res.items():
        for kind in ("micro", "macro"):
            for g in ("all", "<100", "100-999", "1000+"):
                if g in r[kind]:
                    x = r[kind][g]
                    print(f"{name:20s} {kind:5s} {g:8s} n={x['n_answers']:>8} exact={x['exact']:.3f} "
                          f"norm={x['norm']:.3f} +pl={x['norm+plural']:.3f} en_any={x['en_any_or_pool']:.3f}")
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
