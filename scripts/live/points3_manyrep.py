"""Many-tries report: P(game >= 500), mean / median game and round-outcome mix per try budget and ordering.

Input data/live/points3/many.npz (points3_many.py). Pools, bootstrap and cross-fitting as points3_report.py:
any knob (family member and number of safe tries) is chosen per dev fold on the other four folds of the same
pool by P500 at that try budget. Every policy here is static over game state, so P500 is the exact 7-fold
convolution of the round-score pmf (same as points3_game.play with a static picker).

    python scripts/live/points3_manyrep.py   -> data/live/points3/many_report.json (+ printed table)
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

import history as H
import points3_game as G
import points3_many as PM
import points3_report as R

B = 300
FIXED = {"points2": "points2", "points3 (no rule fix)": "points3_nofix", "points3 (rule fix)": "dp c8 r35 s1"}
FAMILIES = {"CV dp-utility family": "dp ", "CV cond P(deep+|acc) floor": "cond ", "CV odds deep/low": "odds ",
            "CV any config": ""}


def p500(u: np.ndarray, w: np.ndarray) -> float:
    return G.summary(G.game_dist(G.pmf(u, w)))["p500"]


def cv_pick(U: np.ndarray, cand: list[int], w: np.ndarray, fold: np.ndarray) -> np.ndarray:
    pick = np.zeros(U.shape[1], np.int64)
    for j in range(5):
        m = (fold != j) & (w > 0)
        sc = [p500(U[k, m], w[m]) for k in cand]
        pick[fold == j] = cand[int(np.argmax(sc))]
    return pick


def boot_p500(u: np.ndarray, w: np.ndarray, strat) -> np.ndarray:
    rng = np.random.default_rng(12345)  # same resamples for every row: paired differences
    idx = np.flatnonzero(w > 0)
    out = []
    for _ in range(B):
        wb = np.zeros_like(w)
        for g in ([idx] if strat is None else [idx[strat[idx] == s] for s in range(3)]):
            c = rng.choice(g, len(g))
            np.add.at(wb, c, w[c])
        out.append(p500(u, wb))
    return np.array(out)


def metrics(u: np.ndarray, w: np.ndarray, strat) -> dict:
    res = G.summary(G.game_dist(G.pmf(u, w)))
    ww = w / w.sum()
    for k, v in dict(none=[0], common=[2, 3, 6], rare=[12], deep=[17], K=[20]).items():
        res[k] = float(ww[np.isin(u, v)].sum())
    res["boot"] = boot_p500(u, w, strat)
    return res


def games_metrics(u: np.ndarray, games: np.ndarray) -> dict:
    tot = 5 * u[games].sum(1)
    p = float(np.mean(tot >= 500))
    return dict(p500=p, se=float(np.sqrt(p * (1 - p) / len(tot))), mean=float(tot.mean()),
                median=float(np.median(tot)))


def main() -> None:
    m = dict(np.load(PM.OUT / "many.npz"))
    names = m["names"].tolist()
    fold = m["fold"]
    pl = R.pools(dict(p=m["p"], leaky=m["leaky"]), H.load())
    rep = {}
    for ti, T in enumerate(m["tries"].tolist()):
        U = G.units(m["tiers"][:, ti, :])
        for pool in ("clean", "eval300", "games"):
            w = pl["all"] if pool == "games" else pl[pool]
            strat = pl["strat"] if pool == "eval300" else None
            picks = {k: np.full(U.shape[1], names.index(v)) for k, v in FIXED.items()}
            chosen = {}
            for k, pre in FAMILIES.items():
                cand = [i for i, nm in enumerate(names) if nm.startswith(pre) and (pre or "fix" not in nm)]
                picks[k] = cv_pick(U, cand, w, fold)
                chosen[k] = Counter(names[i] for i in picks[k][w > 0]).most_common(2)
            res = {}
            for k, pk in picks.items():
                u = U[pk, np.arange(U.shape[1])]
                if pool == "games":
                    res[k] = games_metrics(u, pl["games"])
                    continue
                res[k] = metrics(u, w, strat)
            if pool != "games":
                base = res["points2"]["boot"]
                for k, r in res.items():
                    b = r.pop("boot")
                    r["se"], r["d"], r["d_se"] = float(b.std()), r["p500"] - res["points2"]["p500"], float((b - base).std())
            for k, r in res.items():
                extra = "" if pool == "games" else (f"d {100 * r['d']:+5.1f}+-{100 * r['d_se']:3.1f} | none {100 * r['none']:4.1f} "
                                                    f"com {100 * r['common']:4.1f} rare {100 * r['rare']:4.1f} "
                                                    f"deep {100 * r['deep']:4.1f} K {100 * r['K']:4.1f}")
                print(f"T{T:<2d} {pool:7s} {k:28s} P500 {100 * r['p500']:5.1f}+-{100 * r['se']:3.1f} "
                      f"mean {r['mean']:4.0f} med {r['median']:4.0f} {extra}", flush=True)
            print(f"T{T:<2d} {pool:7s} chosen: {chosen}", flush=True)
            rep[f"T{T}/{pool}"] = dict(rows=res, chosen={k: [list(x) for x in v] for k, v in chosen.items()})
    (PM.OUT / "many_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
