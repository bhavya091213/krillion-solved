"""Leave-one-prompt-out candidate recall on development prompts (the live solver's ceiling).

For a dev prompt p, candidates come from every OTHER prompt (dev or test, as text + answer
strings only): p is never a neighbour and norms found only in p are never candidates. A hit means
some Krillion of p (matched by casefold norm) is in the candidate set.

    python scripts/live/recall.py [--sample 400]
Writes data/live/recall.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import config as K
import candidates as C
import history as H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=400)
    args = ap.parse_args()
    t0 = time.time()
    pack = H.load()
    pemb = np.load(K.DATA / "emb_prompts.npy")
    dev = sorted(pack["dev_gems"])
    gems_all = np.concatenate([pack["dev_gems"][p] for p in dev])
    excl = pack["norm_np"][gems_all] == 1
    p_all_excl = np.mean([np.all(pack["norm_np"][pack["dev_gems"][p]] == 1) for p in dev])
    print(f"dev prompts {len(dev)}; Krillion norms {len(gems_all)}; never in another prompt: "
          f"{100 * excl.mean():.1f}% of Krillions; prompts whose every Krillion is unique to them: "
          f"{100 * p_all_excl:.1f}%", flush=True)
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(dev, min(args.sample, len(dev)), replace=False).tolist())
    NMAX = 20000
    pools = C.pool_top(pack, pemb[sample], NMAX, [C.exclusive_norms(pack, p) for p in sample])
    print(f"pool top-{NMAX} for {len(sample)} prompts {time.time() - t0:.0f}s", flush=True)
    sizes = pack["sizes"]
    res = {"never_elsewhere_krillion_share": float(excl.mean()), "prompts_all_unique": float(p_all_excl),
           "n_sample": len(sample), "grid": [], "capped": []}

    def hit(p, norms):
        return bool(np.isin(pack["dev_gems"][p], norms).any())

    print("\nunion (no cap): k neighbours x N pool -> recall, median / p90 size")
    for k in (0, 5, 10, 20, 40):
        for n in (0, 5000, 20000):
            if k == 0 and n == 0:
                continue
            h, sz = [], []
            for p, pool in zip(sample, pools):
                g = C.generate(pack, pemb, pemb[p].copy(), k=k, n=n, cap=0, exclude_prompt=p,
                               pool=pool) if k else {"norms": pool[0][:n]}
                h.append(hit(p, g["norms"]))
                sz.append(len(g["norms"]))
            row = dict(k=k, n=n, recall=float(np.mean(h)), size_med=float(np.median(sz)),
                       size_p90=float(np.percentile(sz, 90)))
            res["grid"].append(row)
            print(f"  k={k:2d} N={n:5d}  recall {100 * row['recall']:5.1f}%  size med {row['size_med']:7.0f}  "
                  f"p90 {row['size_p90']:7.0f}", flush=True)

    print("\ncapped by pre-rank (k=40, N=20000 union): recall by cap, and by true set size")
    variants = {"full": dict(w_pool=1.0, w_votes=0.02), "no_votes": dict(w_pool=1.0, w_votes=0.0),
                "pool_heavy": dict(w_pool=2.0, w_votes=0.02), "sim_only": dict(w_pool=0.0, w_votes=0.02)}
    unions = [C.generate(pack, pemb, pemb[p].copy(), k=40, n=NMAX, cap=0, exclude_prompt=p, pool=pool)
              for p, pool in zip(sample, pools)]
    for name, kw in variants.items():
        for cap in (1000, 2000, 4000, 6000, 10000, 20000):
            h = []
            for p, g in zip(sample, unions):
                sc = g["best_sim"] + kw["w_pool"] * g["cos"] + kw["w_votes"] * g["votes"]
                h.append(hit(p, g["norms"][np.argsort(-sc, kind="stable")[:cap]]))
            h = np.array(h)
            sz = sizes[sample]
            by = {lab: float(h[(sz >= lo) & (sz < hi)].mean()) for lo, hi, lab in
                  ((0, 100, "<100"), (100, 1000, "100-999"), (1000, 10**9, "1k+"))}
            res["capped"].append(dict(variant=name, cap=cap, recall=float(h.mean()), by_size=by))
            print(f"  {name:10s} cap {cap:5d}: recall {100 * h.mean():5.1f}%  "
                  + "  ".join(f"{k} {100 * v:.1f}" for k, v in by.items()), flush=True)

    # near-duplicate prompts: also bar neighbours with prompt cosine >= 0.97 (stricter LOO)
    h = []
    for p, pool in zip(sample, pools):
        g = C.generate(pack, pemb, pemb[p].copy(), k=K.K_PROMPTS, n=K.N_POOL, cap=K.MAX_CANDIDATES,
                       exclude_prompt=p, pool=pool, exclude_twins=0.97)
        h.append(hit(p, g["norms"]))
    res["default_no_twins"] = float(np.mean(h))
    print(f"\ndefault config, neighbours with cos >= 0.97 also barred: recall {100 * np.mean(h):.1f}%")
    (K.LIVE / "recall.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
