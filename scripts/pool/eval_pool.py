"""Measure the Wikipedia pool on development prompts only (split.json dev_folds).

(a) share of Krillion strings that are in the pool
(b) the same for Krillion strings that appear in no other prompt's answer set
(c) retrieval recall: Krillion among the top-N pool strings by cosine to the prompt
    embedding, N = 500 / 2,000 / 10,000 (all pool strings, and never-seen strings only)
Prints aggregated tables only. Run: .venv\\Scripts\\python scripts\\pool\\eval_pool.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wiki_pool  # noqa: E402
from wiki_pool import name_key  # noqa: E402

DATA = Path(r"D:\Dev\krillion-solved\data\dataset")
NS = (500, 2000, 10000)
GROUP = 128
EXTRA_FLOORS = (50,)
KRILLION = 5


def main() -> int:
    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    dev = {i for fold in split["dev_folds"] for i in fold}
    prompts = [json.loads(line) for line in (DATA / "prompts.jsonl").open(encoding="utf-8")]
    seen_in: dict[str, set[int]] = defaultdict(set)
    for n, row in enumerate(prompts):
        for a in row["answers"]:
            seen_in[name_key(a)].add(n)
    started = time.monotonic()
    pool = wiki_pool.load()
    print(f"pool {len(pool):,} strings (floor {pool.info['floor']}), loaded in {time.monotonic() - started:.1f}s")

    items = []  # (prompt number, key, novel, pool row or -1)
    for n, row in enumerate(prompts):
        if row["id"] not in dev:
            continue
        for a, t in zip(row["answers"], row["tiers"]):
            if t == KRILLION:
                k = name_key(a)
                novel = not (seen_in[k] - {n})
                r = pool.index_of(k)
                items.append((n, k, novel, -1 if r is None else r))
    rows_arr = np.array([it[3] for it in items])
    novel_arr = np.array([it[2] for it in items])
    print(f"\ndev Krillion strings: {len(items)}; novel (in no other prompt): {int(novel_arr.sum())}")
    # number of prompts whose answers contain each pool string (pool.in_past == count > 0)
    count = np.zeros(len(pool), np.int32)
    for k, where in seen_in.items():
        r = pool.index_of(k)
        if r is not None:
            count[r] = len(where)
    own_rows: dict[int, np.ndarray] = {}
    pnums = sorted({it[0] for it in items})
    for n in pnums:
        rr = {pool.index_of(a) for a in prompts[n]["answers"]} - {None}
        own_rows[n] = np.array([r for r in rr if count[r] == 1], np.int64)
    pvec = np.load(DATA / "emb_prompts.npy")
    base_floor = pool.info["floor"]
    configs = [(base_floor, None)] + [(f, pool.floor_mask(f)) for f in EXTRA_FLOORS if f > base_floor]
    table = []
    for floor, allowed in configs:
        ok = rows_arr >= 0
        if allowed is not None:
            ok &= allowed[np.maximum(rows_arr, 0)]
        size = len(pool) if allowed is None else int(allowed.sum())
        print(f"\n== floor {floor}: {size:,} strings ==")
        print(f"(a) Krillion strings in pool: {ok.mean():.1%}")
        print(f"(b) novel Krillion strings in pool: {ok[novel_arr].mean():.1%} ({int(ok[novel_arr].sum())}/{int(novel_arr.sum())})")
        never = count == 0 if allowed is None else (count == 0) & allowed
        print(f"    strings never seen as an answer: {int(never.sum()):,}")
        for exclude in (False, True):
            # exclude: rank among strings unseen in every OTHER prompt = strings seen nowhere
            # plus this prompt's own once-seen strings (the latter are added back per prompt)
            t0 = time.monotonic()
            res, res_s = {}, {}
            for g in range(0, len(pnums), GROUP):
                group = pnums[g:g + GROUP]
                idx, sc = pool.search_many(pvec[group], max(NS), allowed=never if exclude else allowed)
                res.update(zip(group, idx))
                res_s.update(zip(group, sc))
            secs = time.monotonic() - t0
            for label, mask in (("all", np.ones(len(items), bool)), ("novel", novel_arr)):
                ranks = []
                for it, m, good, nov in zip(items, mask, ok, novel_arr):
                    if not m:
                        continue
                    n, r = it[0], it[3]
                    if not good or (exclude and not nov):
                        ranks.append(np.inf)
                    elif not exclude:
                        hits = np.flatnonzero(res[n] == r)
                        ranks.append(hits[0] if len(hits) else np.inf)
                    else:
                        cos = float(np.asarray(pool.emb[r], np.float32) @ pvec[n])
                        own = own_rows[n]
                        if allowed is not None:
                            own = own[allowed[own]]
                        own_cos = np.asarray(pool.emb[np.sort(own)], np.float32) @ pvec[n] if len(own) else np.zeros(0)
                        ranks.append(int((res_s[n] > cos).sum()) + int((own_cos > cos).sum()))
                ranks = np.array(ranks, float)
                table.append((floor, size, label, "never-seen only" if exclude else "all strings", len(ranks),
                              [float(np.mean(ranks < k)) for k in NS], secs))
            print(f"    search ({'never-seen' if exclude else 'all'}) {secs:.0f}s for {len(pnums)} prompts", flush=True)
    print("\n(c) retrieval recall: share of dev Krillion strings in the top-N pool strings by cosine")
    print("| floor | pool size | Krillions | search over | n | " + " | ".join(f"N={n:,}" for n in NS) + " |")
    print("|---|---|---|---|---|" + "---|" * len(NS))
    for floor, size, label, over, n, rec, secs in table:
        print(f"| {floor} | {size:,} | {label} | {over} | {n} | " + " | ".join(f"{r:.1%}" for r in rec) + " |")

    t0 = time.monotonic()
    pool.search(pvec[pnums[0]], 2000)
    print(f"\nsingle-prompt search, top 2000: {time.monotonic() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
