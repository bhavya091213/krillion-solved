"""Print the ablation table with paired deltas vs a reference config (same seeds x builds)."""
import json
import sys

import numpy as np

import cvlib as C

ref_name = sys.argv[1] if len(sys.argv) > 1 else "setup"
rows = {}
for line in (C.OUT / "ablation.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r["n_reps"] > 1:
        rows[r["name"]] = r  # last run of each name wins
ref = np.array(rows[ref_name]["rep_mrr"])
print(f"{'config':16s} reps  MRR mean (sd)    paired dMRR (sd)   r50 mean (sd)   top1 | ensemble MRR  r50  top1 top10 | <100 top1")
for name, r in rows.items():
    rep = np.array(r["rep_mrr"])
    d = f"{(rep - ref).mean():+.4f} ({(rep - ref).std(ddof=1):.4f})" if len(rep) == len(ref) else "      n/a        "
    e, s = r["ens"], r["ens_by_size"]["set under 100"]
    print(f"{name:16s} {r['n_reps']:4d}  {r['mrr_mean']:.4f} ({r['mrr_sd']:.4f})  {d}  {100*r['r50_mean']:5.1f} ({100*r['r50_sd']:.1f})"
          f"   {100*r['top1_mean']:4.1f} |    {e['mrr']:.4f}  {100*e['recall50']:5.1f} {100*e['top1']:4.1f} {100*e['top10']:5.1f} | {100*s['top1']:5.1f}")
