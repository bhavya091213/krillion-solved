"""Country prompts (text contains 'countr'): repeat-Krillion rate and per-model metrics on that subset (dev only).

Run: python country.py ref hist hist4 ...   (names of cache/oof_<name>.npy)
"""
import json
import sys

import numpy as np

import pkcommon as K
import pkfeat as F
from harness import score_table

C = K.C
tiers = C.dev_labels()[0]
texts = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(C.DATA / "prompts.jsonl", encoding="utf-8")}
cty = [p for p in C.DEV_IDS if "countr" in texts[p].lower()]
gems = {p: tiers[C.RANGES[p][0]:C.RANGES[p][1]] == C.GEM for p in cty}
h = F.History(tiers)
flag = np.zeros(C.N, bool)
for i in range(5):  # held-out version: fold i sees the other 4 folds
    flag[C.FOLD_ROWS[i]] = h(tuple(f for f in range(5) if f != i), i)[:, 1] > 0
hit = sum(bool((gems[p] & flag[C.RANGES[p][0]:C.RANGES[p][1]]).any()) for p in cty)
nflag = np.median([flag[C.RANGES[p][0]:C.RANGES[p][1]].sum() for p in cty])
size = np.median([C.SIZE[p] for p in cty])
print(f"dev country prompts {len(cty)} (median {size:.0f} answers); Krillion flagged as a Krillion in another "
      f"allowed dev prompt (held-out version): {hit}; flagged rows per prompt median {nflag:.0f}")
for name in sys.argv[1:]:
    t = score_table(np.load(K.OUT / "cache" / f"oof_{name}.npy"), cty, C.RANGES, gems)
    print(f"  {name:8s} top1 {100*t[:,0].mean():5.1f} top10 {100*t[:,2].mean():5.1f} mrr {t[:,5].mean():.3f}")

# exploratory rule on the same subset: Krillion-history count first, reference model second
ref = C.prompt_pct(np.load(K.OUT / "cache" / "oof_ref.npy"), cty).astype(np.float64)
H = np.zeros((C.N, len(h.NAMES)), np.float32)
for i in range(5):
    H[C.FOLD_ROWS[i]] = h(tuple(f for f in range(5) if f != i), i)
for j, nm in ((1, "hA_krill"), (5, "hA_krill_w"), (6, "hA_krill_maxsim")):
    t = score_table(np.round(H[:, j].astype(np.float64), 4) + 1e-6 * ref, cty, C.RANGES, gems)
    print(f"  rule {nm} then ref: top1 {100*t[:,0].mean():5.1f} top10 {100*t[:,2].mean():5.1f} mrr {t[:,5].mean():.3f}")
