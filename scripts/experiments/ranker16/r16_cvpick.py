"""Honest estimate of "pick the best variant": the variant is chosen per dev fold on the other four folds.

For each fold j, every candidate (variant, policy) is scored on the clean pool of the other folds by its mean
P500 over 6 / 10 / 16 tries; fold j's prompts are then played with the winner. This prices in the selection
among the many variants tried in ranker16 (the bootstrap SE still ignores the choice's own variance).

    python scripts/experiments/ranker16/r16_cvpick.py   -> results.json key "cv_pick|dp" + cvpick.json
"""

from __future__ import annotations

import json
from collections import Counter

import r16_common as C
import r16_eval as RE
import r16_evalcore as E
import numpy as np

import points3_game as G
import points3_manyrep as MR

CANDS = [("ms300", "dp"), ("ms300_big", "dp"), ("ms300_es", "dp"), ("msall", "dp"), ("msall_es", "dp"),
         ("msall_big", "dp"), ("bin_combo", "dp"), ("ens_ms_bin", "dp"), ("stack_mc", "dp"),
         ("lr_a16_cal2", "dp"), ("lr_a50_cal2", "dp"), ("lr_a16", "rank+safe"), ("lr_a50", "rank"),
         ("points2", "dp")]


def main() -> None:
    r = C.load_rows()
    pl = RE.pools(r)
    U = {}
    for n, pol in CANDS:
        if n != "points2" and not (C.OUT / f"var_{n}.npz").exists():
            continue
        P, s, Ps = RE.variant(r, n)
        o = E.outcomes(r, P if P is not None else r["P2"], s, Ps)
        U[(n, pol)] = np.stack([G.units(o[pol][ti]) for ti in range(len(C.TRIES))])
        print(f"outcomes {n} {pol}", flush=True)
    keys = list(U)
    w, fold = pl["clean"], r["fold"]
    pick = np.zeros(len(fold), np.int64)
    chosen = {}
    for j in range(5):
        m = (fold != j) & (w > 0)
        sc = [np.mean([MR.p500(U[k][ti, m], w[m]) for ti in range(len(C.TRIES))]) for k in keys]
        pick[fold == j] = int(np.argmax(sc))
        chosen[j] = "|".join(keys[int(np.argmax(sc))])
    units = {"cv_pick|dp": np.stack([U[keys[k]][:, i] for i, k in enumerate(pick)], 1),
             "points2|dp": U[("points2", "dp")]}
    res_path = C.OUT / "results.json"
    res = json.loads(res_path.read_text())
    for pool in ("clean", "eval300", "games"):
        for ti, T in enumerate(C.TRIES):
            u = {k: v[ti] for k, v in units.items()}
            m = (E.games_metrics(u, pl["games"], "points2|dp") if pool == "games" else
                 E.pool_metrics(u, pl[pool], pl["strat"] if pool == "eval300" else None, "points2|dp"))
            res.setdefault("cv_pick|dp", {})[f"{pool}/T{T}"] = m["cv_pick|dp"]
            v = m["cv_pick|dp"]
            print(f"{pool:7s} T{T:<2d} cv_pick P500 {100 * v['p500']:.1f} d {100 * v['d']:+.1f}+-{100 * v['d_se']:.1f} "
                  f"mean {v['mean']:.0f} dm {v['dm']:+.0f}+-{v['dm_se']:.0f}", flush=True)
    res_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    (C.OUT / "cvpick.json").write_text(json.dumps(dict(chosen=chosen, counts=Counter(chosen.values())), indent=1))
    print("chosen per fold:", chosen)


if __name__ == "__main__":
    main()
