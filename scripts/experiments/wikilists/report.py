"""Extra statistics for the `wikilists` arm (truth used for scoring only).

    python scripts/experiments/wikilists/report.py [arm] [--failures N]

Per answer-set size group: share of prompts where a relevant source was found (code side: a list or
category with title relevance >= 0.5; truth side: a source that contributed >= 3 accepted items),
accepted share and Krillion presence in the full collected pool (before the cap) and in the arm,
requests and seconds per prompt (first, uncached collection). With --failures N prints the first N
prompts that score 0 at 6 tries, with their sources and top candidates, for hand classification
(console only; nothing is written).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "data" / "experiments" / "generate"
DATA = Path(r"D:\Data\krillion-solved\wikilists")
BUCKETS = ((0, 100, "under 100"), (100, 1000, "100-999"), (1000, 10**9, "1,000+"))


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def main() -> int:
    arm_name = next((a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()), "wikilists")
    n_fail = int(sys.argv[sys.argv.index("--failures") + 1]) if "--failures" in sys.argv else 0
    collected = json.loads((DATA / "collected.json").read_text(encoding="utf-8"))
    arm = {}
    for p in sorted((GEN / f"out_{arm_name}").glob("shard_*.json")):
        arm.update(json.loads(p.read_text(encoding="utf-8")))
    truth, sizes = {}, {}
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            row = json.loads(line)
            if row["id"] in arm:
                t = {}
                for a, tier in zip(row["answers"], row["tiers"]):
                    t[norm(a)] = max(t.get(norm(a), -1), tier)
                truth[row["id"]], sizes[row["id"]] = t, len(row["answers"])
    rows = {}
    for pid, cands in arm.items():
        c = collected[pid]
        tt = truth[pid]
        rels = [r for _, r in c["sources"]["lists"] + c["sources"]["cats"]]
        per_src = defaultdict(set)
        pool = set()
        for item, src, _ in c["triples"]:
            k = norm(item)
            pool.add(k)
            if k in tt:
                per_src[src].add(k)
        tiers = [tt.get(norm(x), -1) for x in cands]
        rows[pid] = dict(
            code_found=float(bool(rels) and max(rels) >= 0.5),
            truth_found=float(any(len(s) >= 3 for s in per_src.values())),
            pool=len(pool), pool_acc=sum(k in tt for k in pool) / max(len(pool), 1),
            pool_K=float(any(tt.get(k) == 5 for k in pool)),
            n=len(cands), acc=sum(t >= 0 for t in tiers) / max(len(tiers), 1), K=float(5 in tiers),
            pts6=next(((10, 15, 30, 60, 85, 100)[t] for t in tiers[:6] if t >= 0), 0),
            secs=c["secs"], req=c["fetched"])
    cols = ["code_found", "truth_found", "pool", "pool_acc", "pool_K", "n", "acc", "K", "secs", "req"]
    print(f"{'group':10s} {'n':>3s}  " + "  ".join(f"{c:>11s}" for c in cols))
    groups = [("all", lambda s: True)] + [(lab, lambda s, lo=lo, hi=hi: lo <= s < hi) for lo, hi, lab in BUCKETS]
    for lab, f in groups:
        ids = [p for p in rows if f(sizes[p])]
        if not ids:
            continue
        m = {c: np.mean([rows[p][c] for p in ids]) for c in cols}
        pct = {"code_found", "truth_found", "pool_acc", "pool_K", "acc", "K"}
        print(f"{lab:10s} {len(ids):3d}  " + "  ".join(
            f"{100 * m[c]:10.1f}%" if c in pct else f"{m[c]:11.1f}" for c in cols))
    secs = np.array([rows[p]["secs"] for p in rows])
    req = np.array([rows[p]["req"] for p in rows])
    print(f"seconds/prompt median {np.median(secs):.1f} p90 {np.percentile(secs, 90):.1f}; "
          f"requests/prompt median {np.median(req):.0f} p90 {np.percentile(req, 90):.0f} max {req.max()}")
    if n_fail:
        fails = [p for p in arm if rows[p]["pts6"] == 0][:n_fail]
        for pid in fails:
            c = collected[pid]
            print(f"\n{pid} [{sizes[pid]}] {c['text']}\n  variants {c['variants']}\n  lists {c['sources']['lists']}"
                  f"\n  cats {c['sources']['cats']} cat_lists {c['sources'].get('cat_lists')}"
                  f"\n  pool {rows[pid]['pool']} pool_acc {100 * rows[pid]['pool_acc']:.1f}% "
                  f"first: {arm[pid][:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
