"""Compare cheap pre-rank formulas for capping the candidate union (leave-one-prompt-out, dev only).

Union = answers of the k=40 nearest other prompts + top-20000 pool norms. History-prior terms use
Krillion labels of OTHER development prompts only (never the held-out prompt, never test labels).

    python scripts/live/explore_prerank.py
"""

from __future__ import annotations

import numpy as np

import config as K
import candidates as C
import history as H


def main() -> None:
    pack = H.load()
    pemb = np.load(K.DATA / "emb_prompts.npy")
    dev = sorted(pack["dev_gems"])
    rng = np.random.default_rng(1)  # a different sample than recall.py's
    sample = sorted(rng.choice(dev, 400, replace=False).tolist())
    pools = C.pool_top(pack, pemb[sample], 20000, [C.exclusive_norms(pack, p) for p in sample])
    kr_count = np.zeros(len(pack["rep"]), np.float32)
    for p in dev:
        kr_count[pack["dev_gems"][p]] += 1
    rows = []
    for p, pool in zip(sample, pools):
        g = C.generate(pack, pemb, pemb[p].copy(), k=40, n=20000, cap=0, exclude_prompt=p, pool=pool)
        own = np.isin(g["norms"], H.prompt_norms(pack, p))
        npr = pack["norm_np"][g["norms"]] - own  # prompts accepting it, excluding p
        kc = kr_count[g["norms"]] - np.isin(g["norms"], pack["dev_gems"][p])  # Krillion elsewhere (dev)
        nbk = np.zeros(len(g["norms"]), np.float32)  # Krillion in one of the 40 neighbours
        for q, s in zip(g["neighbours"], g["neighbour_sims"]):
            if q in pack["dev_gems"]:
                nbk[np.isin(g["norms"], pack["dev_gems"][q])] = np.maximum(nbk[np.isin(g["norms"], pack["dev_gems"][q])], s)
        y = np.isin(g["norms"], pack["dev_gems"][p])
        rows.append(dict(g=g, npr=npr, kc=kc, nbk=nbk, y=y, size=pack["sizes"][p]))
    formulas = {
        "best_sim + 0.02 votes": lambda r: r["g"]["best_sim"] + 0.02 * r["g"]["votes"],
        "best_sim + 0.05 votes": lambda r: r["g"]["best_sim"] + 0.05 * r["g"]["votes"],
        "best_sim + 0.1 votes": lambda r: r["g"]["best_sim"] + 0.1 * r["g"]["votes"],
        "sim_sum": lambda r: r["g"]["sim_sum"],
        "sim_sum + 0.5 cos": lambda r: r["g"]["sim_sum"] + 0.5 * r["g"]["cos"],
        "best_sim + 0.05 votes + 0.3 log np": lambda r: r["g"]["best_sim"] + 0.05 * r["g"]["votes"] + 0.3 * np.log1p(r["npr"]),
        "sim_sum + 3 nbk": lambda r: r["g"]["sim_sum"] + 3 * r["nbk"],
        "sim_sum + 1 kc": lambda r: r["g"]["sim_sum"] + 1.0 * np.minimum(r["kc"], 3),
    }
    caps = (500, 1000, 2000, 4000, 6000, 10000)
    print("recall (%) by cap; last column: share of hits whose Krillion is in the first 100")
    for name, f in formulas.items():
        rec = {c: [] for c in caps}
        top100 = []
        for r in rows:
            order = np.argsort(-f(r), kind="stable")
            yr = r["y"][order]
            for c in caps:
                rec[c].append(yr[:c].any())
            top100.append(yr[:100].any())
        print(f"  {name:38s} " + " ".join(f"{c}:{100 * np.mean(v):5.1f}" for c, v in rec.items())
              + f"  top100:{100 * np.mean(top100):5.1f}", flush=True)
    print(f"  (union, no cap: {100 * np.mean([r['y'].any() for r in rows]):.1f}%)")


if __name__ == "__main__":
    main()
