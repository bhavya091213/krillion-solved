"""Are the type detectors type-specific? Held-out-fold detector logits (4-fold fits), dev only.
Prints, per type k, the mean within-prompt percentile of type-k Krillions under each detector,
and the stand-alone MRR / top-10 of each detector column for all Krillions.  Run: python diag_types.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "combine")); sys.path.insert(0, str(HERE))
import cvlib as C  # noqa: E402
import typedet as TT  # noqa: E402

tiers, _ = C.dev_labels()
qt = TT.quip_types()
K = 6
D = np.full((C.N, K + 1), np.nan, np.float32)
for i in range(5):
    S = tuple(f for f in range(5) if f != i)
    P = np.load(TT.TCACHE / f"types_k6_s1_{''.join(map(str, S))}.npz")[str(i)]
    D[C.FOLD_ROWS[i]] = np.hstack([P, P.max(1, keepdims=True)])
pct = np.stack([C.prompt_pct(D[:, j], C.DEV_IDS) for j in range(K + 1)], 1)
gem = tiers == C.GEM
print("rows: Krillions of type k; cols: detector j; cell = mean within-prompt percentile (1 = top)")
print("type   n   " + " ".join(f"det{j}" for j in range(K)) + "  max")
for k in range(K):
    m = gem & (qt == k)
    print(f"{k:4d} {m.sum():4d}  " + " ".join(f"{pct[m, j].mean():.3f}" for j in range(K + 1)))
m = gem & (qt < 0)
print(f"none {m.sum():4d}  " + " ".join(f"{pct[m, j].mean():.3f}" for j in range(K + 1)))
for j in range(K + 1):
    a = C.metrics(D[:, j], tiers)["all"]
    print(f"det {'max' if j == K else j}: alone MRR {a['mrr']:.4f} top10 {100*a['top10']:.1f} r50 {100*a['recall50']:.1f}")
