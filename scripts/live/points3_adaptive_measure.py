"""Does a rejection carry information? Dependence tables on simulated histories (rows.npz).

For histories of the fixed order (type 0) with the first k guesses rejected, the top 60 remaining candidates by
points-expected value: observed acceptances O vs base-model expectation E = sum P(accepted), split by
  - share of the candidate's neighbour sources that supplied a rejected guess (0 = fresh sources only),
  - max embedding cosine to a rejected guess,
  - 'nothing in common' (source share 0 and cosine < 0.5), pool-only candidates (no neighbour source),
and tier calibration among accepted rows: predicted P(deep+ | accepted) vs observed. SE of O/E: 300 bootstrap
resamples of prompts. Clean (non-leaky) prompts only.

    python scripts/live/points3_adaptive_measure.py  -> data/live/points3/adaptive/measure.json
"""

from __future__ import annotations

import json

import numpy as np

import config as K

OUT = K.LIVE / "points3" / "adaptive"
B = 300


def oe(y, a, pi, mask, rng_seed=7):
    m = np.flatnonzero(mask)
    if len(m) == 0:
        return None
    up, inv = np.unique(pi[m], return_inverse=True)
    O = np.bincount(inv, weights=y[m], minlength=len(up))
    E = np.bincount(inv, weights=a[m], minlength=len(up))
    rng = np.random.default_rng(rng_seed)
    bs = []
    for _ in range(B):
        c = rng.integers(0, len(up), len(up))
        bs.append(O[c].sum() / max(E[c].sum(), 1e-9))
    return dict(n=int(len(m)), prompts=int(len(up)), O=float(O.sum()), E=float(E.sum()),
                oe=float(O.sum() / max(E.sum(), 1e-9)), se=float(np.std(bs)))


def main() -> None:
    r = np.load(OUT / "rows.npz")
    F = r["feats"].tolist()
    X, y, Q, st, pi, leaky, grp = r["X"], r["y"].astype(float), r["Q"], r["st"], r["pi"], r["leaky"], r["grp"]
    a = Q[:, 1:].sum(1).astype(float)
    k = X[:, F.index("k")]
    share, cmax = X[:, F.index("src_hit_frac")], X[:, F.index("cos_max")]
    pool_only = X[:, F.index("pool_only")] > 0
    res = {}
    for typ, tm in (("fixed", st == 0), ("all", st < 3), ("first_accepted_ref", st == 3)):
        for kk in (1, 3, 6, 11):
            if typ == "first_accepted_ref" and kk != 1:
                continue
            base = tm & (k == kk) & ~leaky
            top10 = base & (X[:, F.index("base_rank")] < kk + 10)  # roughly the next 10 guesses by e
            g = dict(all=base, next10=top10,
                     share0=base & ~pool_only & (share == 0), share_lo=base & (share > 0) & (share <= 0.5),
                     share_hi=base & (share > 0.5), pool_only=base & pool_only,
                     cos_lt50=base & (cmax < 0.5), cos_50_60=base & (cmax >= 0.5) & (cmax < 0.6),
                     cos_60_70=base & (cmax >= 0.6) & (cmax < 0.7), cos_ge70=base & (cmax >= 0.7),
                     nothing=base & (share == 0) & (cmax < 0.5))
            res[f"{typ}/k{kk}"] = {nm: oe(y, a, pi, m) for nm, m in g.items()}
            acc = base & (y > 0)
            pd = (Q[acc, 3:].sum(1) / np.maximum(a[acc], 1e-9)).mean() if acc.any() else float("nan")
            res[f"{typ}/k{kk}"]["deep_given_acc"] = dict(pred=float(pd), obs=float((grp[acc] >= 3).mean()),
                                                        n=int(acc.sum()))
    (OUT / "measure.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for key, v in res.items():
        print(key)
        for nm, s in v.items():
            if s is None:
                continue
            if nm == "deep_given_acc":
                print(f"   P(deep+|acc) pred {s['pred']:.3f} obs {s['obs']:.3f} (n {s['n']})")
            else:
                print(f"   {nm:10s} n {s['n']:7d} prompts {s['prompts']:4d} O {s['O']:7.1f} E {s['E']:7.1f} "
                      f"O/E {s['oe']:.2f} +- {s['se']:.2f}")


if __name__ == "__main__":
    main()
