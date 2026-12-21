"""Adaptive vs fixed order: P(game >= 500), mean / median game, round outcomes, paired SEs (sim.npz).

Pools, convolution, bootstrap (300 paired prompt resamples, size strata for eval300) and cross-fitting by dev
fold exactly as points3_manyrep.py. 'src CV' picks the down-weight factor per fold on the other four folds of the
same pool (P500 at that budget). The 152 real games: paired SE of the per-game difference in reaching 500.

    python scripts/live/points3_adaptive_report.py  -> data/live/points3/adaptive/report.json (+ table)
"""

from __future__ import annotations

import json

import numpy as np

import history as H
import points3_game as G
import points3_manyrep as MR
import points3_report as R
import config as K

OUT = K.LIVE / "points3" / "adaptive"


def main() -> None:
    s = dict(np.load(OUT / "sim.npz"))
    names = s["names"].tolist()
    fold = s["fold"]
    pl = R.pools(dict(p=s["p"], leaky=s["leaky"]), H.load())
    src = [i for i, nm in enumerate(names) if nm.startswith("src")]
    rep = dict(ms_per_step=dict(zip(names, s["ms_per_step"].tolist())))
    for ti, T in enumerate(s["tries"].tolist()):
        U = G.units(s["tiers"][:, ti, :])
        for pool in ("clean", "eval300", "games"):
            w = pl["all"] if pool == "games" else pl[pool]
            strat = pl["strat"] if pool == "eval300" else None
            picks = {nm: np.full(U.shape[1], i) for i, nm in enumerate(names)}
            picks["src CV"] = MR.cv_pick(U, src, w, fold)
            res = {}
            for nm, pk in picks.items():
                u = U[pk, np.arange(U.shape[1])]
                if pool == "games":
                    tot = 5 * u[pl["games"]].sum(1)
                    res[nm] = dict(MR.games_metrics(u, pl["games"]), hit=(tot >= 500).astype(float))
                else:
                    res[nm] = MR.metrics(u, w, strat)
            base = res["fixed"]
            for r in res.values():
                r["d"] = r["p500"] - base["p500"]
            if pool == "games":
                hb = base["hit"]
                for r in res.values():
                    r["d_se"] = float(np.std(r["hit"] - hb) / np.sqrt(len(hb)))
                for r in res.values():
                    r.pop("hit")
            else:
                bb = base["boot"]
                for nm, r in res.items():
                    b = r["boot"]
                    r["se"], r["d_se"] = float(b.std()), float((b - bb).std())
                for r in res.values():
                    r.pop("boot")
            for nm, r in res.items():
                extra = "" if pool == "games" else (f"| none {100 * r['none']:4.1f} com {100 * r['common']:4.1f} "
                                                    f"rare {100 * r['rare']:4.1f} deep {100 * r['deep']:4.1f} "
                                                    f"K {100 * r['K']:4.1f}")
                se = r.get("se", 0.0)
                print(f"T{T:<2d} {pool:7s} {nm:9s} P500 {100 * r['p500']:5.1f}+-{100 * se:3.1f} "
                      f"d {100 * r['d']:+5.1f}+-{100 * r['d_se']:3.1f} mean {r['mean']:4.0f} "
                      f"med {r['median']:4.0f} {extra}", flush=True)
            rep[f"T{T}/{pool}"] = res
            if pool == "clean":
                from collections import Counter
                print(f"T{T:<2d} src CV chosen: {Counter(names[i] for i in picks['src CV'][w > 0]).most_common(3)}")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
