"""Ablation table (paired vs a reference) + paired prompt bootstrap for `tastetypes` (dev only, numpy).
Run: python report.py [--ref wd25_lm4] NAME [NAME ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "combine"))
import cvlib as C  # noqa: E402
from harness import score_table  # noqa: E402

OUT = C.EXP / "tastetypes"
ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--ref", default="wd25_lm4")
a = ap.parse_args()
runs = {}
for line in (OUT / "ablation.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    runs[r["name"]] = r  # last run of a name wins
tiers = C.dev_labels()[0]
gems = {p: tiers[C.RANGES[p][0]:C.RANGES[p][1]] == C.GEM for p in C.DEV_IDS}
ref = runs[a.ref]
rref = np.array(ref["rep_mrr"])
print("| config | MRR mean (sd) | paired d vs ref (sd) | runs d>0 | ens top-1 / top-10 / r50 / MRR | ens top-1 <100 / 100-999 / 1k-10k / >10k |")
print("|---|---|---|---|---|---|")
for n in [a.ref] + a.names:
    r = runs[n]
    d = np.array(r["rep_mrr"]) - rref
    e, z = r["ens"], r["ens_by_size"]
    sz = " / ".join(f"{100*z[g]['top1']:.1f}" for g in ("set under 100", "set 100-999", "set 1k-10k", "set over 10k"))
    print(f"| {n} | {r['mrr_mean']:.4f} ({r['mrr_sd']:.4f}) | {d.mean():+.4f} ({d.std(ddof=1):.4f}) | {(d > 0).sum()} of {len(d)} | "
          f"{100*e['top1']:.1f} / {100*e['top10']:.1f} / {100*e['recall50']:.1f} / {e['mrr']:.4f} | {sz} |")
rng = np.random.default_rng(0)
idx = rng.integers(0, len(C.DEV_IDS), (2000, len(C.DEV_IDS)))
ta = score_table(np.load(OUT / "cache" / f"oof_{a.ref}.npy"), C.DEV_IDS, C.RANGES, gems)
print("\n| comparison | dMRR [95% CI] | d recall@50 [95% CI] | d top-1 [95% CI] |\n|---|---|---|---|")
for n in a.names:
    tb = score_table(np.load(OUT / "cache" / f"oof_{n}.npy"), C.DEV_IDS, C.RANGES, gems)
    cells = []
    for col, mult in ((5, 1), (3, 100), (0, 100)):
        dd = (tb[:, col] - ta[:, col]) * mult
        bs = dd[idx].mean(1)
        fmt = "{:+.4f}" if mult == 1 else "{:+.1f}"
        cells.append(f"{fmt.format(dd.mean())} [{fmt.format(np.percentile(bs, 2.5))}, {fmt.format(np.percentile(bs, 97.5))}]")
    print(f"| {n} vs {a.ref} | " + " | ".join(cells) + " |")
