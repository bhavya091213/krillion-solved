"""Diagnostics on dev: (1) where the reference model already ranks Krillions that the history flag
catches; (2) univariate within-prompt strength of each fitted column (held-out-fold versions only,
i.e. fold i built from the 4 other folds, exactly what a held-out prompt sees); (3) a post-hoc
"boost flagged rows" rule on top of the reference ensemble.

Run: python diag.py [REF_OOF]   (default data/experiments/promptkernel/cache/oof_ref.npy)
"""
import sys
from pathlib import Path

import numpy as np

import pkcommon as K
import pkfeat as F

C = K.C


def held_out(obj):
    out = np.full((C.N, len(obj.NAMES)), np.nan, np.float32)
    for i in range(5):
        out[C.FOLD_ROWS[i]] = obj(tuple(f for f in range(5) if f != i), i)
    return out


def main():
    tiers, _ = C.dev_labels()
    ref_path = Path(sys.argv[1]) if len(sys.argv) > 1 else K.OUT / "cache" / "oof_ref.npy"
    ref = np.load(ref_path)
    h, pk = F.History(tiers), F.PKernel(C.base_matrix(), tiers)
    H, PK = held_out(h), held_out(pk)
    gem = tiers == C.GEM
    base = C.metrics(ref, tiers)["all"]
    print(f"reference {ref_path.name}: mrr {base['mrr']:.4f} top1 {100*base['top1']:.1f}")
    # (1) prompts whose Krillion is flagged (Krillion in another allowed prompt)
    flag = H[:, 1] > 0
    n_hit, ranks, nflag = 0, [], []
    for p in C.DEV_IDS:
        s, e = C.RANGES[p]
        g, f = gem[s:e], flag[s:e]
        if (g & f).any():
            n_hit += 1
            r = ref[s:e]
            best = max(r[g & f])
            ranks.append(int((r > best).sum()) + 1)
            nflag.append(int(f.sum()))
    ranks = np.array(ranks)
    print(f"(1) prompts whose Krillion is flagged (held-out version): {n_hit} of {len(C.DEV_IDS)}; "
          f"ref rank of that Krillion: median {np.median(ranks):.0f}, top-1 {np.mean(ranks == 1):.2f}, "
          f"top-10 {np.mean(ranks <= 10):.2f}; flagged rows per such prompt median {np.median(nflag):.0f}")
    # (2) univariate: per-prompt MRR of each column as a score (both signs, report the better one)
    print("(2) per-column MRR / top-1, column first, ties broken by the reference (float64; held-out versions):")
    pct0 = C.prompt_pct(ref, C.DEV_IDS).astype(np.float64)
    for M, names in ((H, h.NAMES), (PK, pk.NAMES)):
        for j, n in enumerate(names):
            x = np.round(M[:, j].astype(np.float64), 4)
            best = None
            for sgn in (1, -1):
                v = np.where(np.isnan(x), -1e6, sgn * x)
                m = C.metrics(v + 1e-6 * pct0, tiers)["all"]
                if best is None or m["mrr"] > best[1]["mrr"]:
                    best = (sgn, m)
            print(f"    {n:40s} sign {best[0]:+d}  mrr {best[1]['mrr']:.4f}  top1 {100*best[1]['top1']:.1f}")
    # (3) post-hoc boost of flagged rows on top of the reference percentile ranks
    pct = C.prompt_pct(ref, C.DEV_IDS)
    print("(3) ref percentile + b * flag (b tuned on dev, optimistic):")
    for b in (0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
        m = C.metrics(pct + b * flag, tiers)["all"]
        print(f"    b {b:<6} mrr {m['mrr']:.4f} top1 {100*m['top1']:.1f} top10 {100*m['top10']:.1f} r50 {100*m['recall50']:.1f}")


if __name__ == "__main__":
    main()
