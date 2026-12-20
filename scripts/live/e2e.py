"""End-to-end check on 100 development prompts with leave-one-prompt-out candidates.

Honest parts: candidate recall (no use of the prompt's own list) and the acceptance model (not
trained on these 100 prompts). Optimistic part: the saved Krillion models were fitted on ALL dev
prompts, these 100 included, so top-1 / top-10 are in-sample for the ranker.

    python scripts/live/e2e.py [--cap 10000]   -> data/live/e2e.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import config as K
import accept as A
import candidates as C
import history as H
from solver import Solver


def first_hit(norms_ranked, gems) -> int:
    pos = np.flatnonzero(np.isin(norms_ranked, gems))
    return int(pos[0]) if len(pos) else -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=K.MAX_CANDIDATES)
    args = ap.parse_args()
    S = Solver()
    pack = S.pack
    sample = A.e2e_sample(pack)
    runs = []
    caps = (1000, 2000, 4000, 6000, 10000, 20000)
    rec_cap = {c: [] for c in caps}
    for i, p in enumerate(sample):
        gems = pack["dev_gems"][p]
        g = C.generate(pack, S.pemb, S.pemb[p].copy(), cap=0, exclude_prompt=p)
        acc = S.accept.predict(A.features(pack, g, p), raw_score=True)
        ranked = g["norms"][np.argsort(-acc, kind="stable")]
        h = first_hit(ranked, gems)
        for c in caps:
            rec_cap[c].append(0 <= h < c)
        t = time.time()
        r = S.solve(pack["texts"][p], q=S.pemb[p].copy(), exclude_prompt=p, cap=args.cap)
        wall = time.time() - t
        y = np.isin(r["norms"], gems)
        runs.append(dict(raw=r["raw"], acc=r["acc"], nbk=r["nbk"], y=y, size=int(pack["sizes"][p]), wall=wall,
                         tm=r["timings"], union_hit=h >= 0))
        if i % 10 == 0:
            print(f"  {i}/{len(sample)} prompts, last {wall:.1f}s", flush=True)
    res = {"n": len(sample), "cap": args.cap, "recall_by_cap_accept_prerank": {c: float(np.mean(v)) for c, v in rec_cap.items()},
           "union_recall": float(np.mean([r["union_hit"] for r in runs])),
           "in_candidates": float(np.mean([r["y"].any() for r in runs])), "grid": []}
    print(f"\nunion recall {100 * res['union_recall']:.1f}%; accept pre-rank recall by cap: "
          + " ".join(f"{c}:{100 * v:.1f}" for c, v in res["recall_by_cap_accept_prerank"].items()))
    print(f"Krillion in candidates (cap {args.cap}): {100 * res['in_candidates']:.1f}%")
    print("\nw_accept prior   top1  top10  top50 | top10 by true size <100 / 100-999 / 1k+")
    sizes = np.array([r["size"] for r in runs])
    for wa in (0.0, 0.5, 1.0, 2.0):
        for pr in (0.0, 1.0, 3.0):
            ranks = []
            for r in runs:
                sc = r["raw"] + wa * r["acc"] + pr * r["nbk"]
                ranks.append(first_hit(np.argsort(-sc, kind="stable"), np.flatnonzero(r["y"])))
            ranks = np.array(ranks)
            ok = ranks >= 0
            t1, t10, t50 = (float(np.mean(ok & (ranks < k))) for k in (1, 10, 50))
            by = [float(np.mean((ok & (ranks < 10))[m])) for m in (sizes < 100, (sizes >= 100) & (sizes < 1000), sizes >= 1000)]
            res["grid"].append(dict(w_accept=wa, prior=pr, top1=t1, top10=t10, top50=t50, top10_by_size=by))
            print(f"  {wa:4.1f}   {pr:4.1f}  {100 * t1:5.1f}  {100 * t10:5.1f}  {100 * t50:5.1f} | "
                  + " / ".join(f"{100 * b:.1f}" for b in by))
    walls = np.array([r["wall"] for r in runs])
    tm = {k: float(np.mean([r["tm"][k] for r in runs])) for k in runs[0]["tm"]}
    res.update(wall_mean=float(walls.mean()), wall_p90=float(np.percentile(walls, 90)), timings=tm,
               size_counts=[int((sizes < 100).sum()), int(((sizes >= 100) & (sizes < 1000)).sum()), int((sizes >= 1000).sum())])
    print(f"\nwall per prompt: mean {walls.mean():.1f}s, p90 {np.percentile(walls, 90):.1f}s; parts "
          + ", ".join(f"{k} {v:.1f}s" for k, v in tm.items()))
    (K.LIVE / f"e2e_cap{args.cap}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
