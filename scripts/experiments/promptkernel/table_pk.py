"""Ablation table for promptkernel: paired per-run MRR difference vs `ref`, ensemble metrics, top-1 by size.

Run: python table_pk.py [REF]   (reads data/experiments/promptkernel/ablation.jsonl; last run per name wins)
"""
import json
import sys

import numpy as np

import pkcommon as K

ref_name = sys.argv[1] if len(sys.argv) > 1 else "ref"
rows = {}
for line in (K.OUT / "ablation.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    rows[r["name"]] = r
ref = np.array(rows[ref_name]["rep_mrr"])
B = ["set under 100", "set 100-999", "set 1k-10k", "set over 10k"]
print("| config | k | MRR mean (sd) | paired d vs ref (sd) | runs d>0 | ens top-1 | ens top-10 | ens r50 | ens MRR | "
      "top-1 <100 / 100-999 / 1k-10k / >10k |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, r in rows.items():
    rep = np.array(r["rep_mrr"])
    d = rep - ref
    e, s = r["ens"], r["ens_by_size_full"]
    k = len(r["features"]) - len(rows[ref_name]["features"])
    print(f"| {name} | {k:+d} | {r['mrr_mean']:.4f} ({r['mrr_sd']:.4f}) | {d.mean():+.4f} ({d.std(ddof=1):.4f}) | "
          f"{(d > 0).sum()} of {len(d)} | {100*e['top1']:.1f} | {100*e['top10']:.1f} | {100*e['recall50']:.1f} | "
          f"{e['mrr']:.4f} | {' / '.join(f'{100*s[b]['top1']:.1f}' for b in B)} |")
