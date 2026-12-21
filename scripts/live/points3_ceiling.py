"""Ceiling analysis for the 500 target: how much can ordering alone buy with the existing candidates?

Per dev prompt (out-of-fold probabilities from all.npz; tiers only to score):
  set6 / set10  best tier among the guesses points2 actually picks (6 / 10 tries) = perfect order of that set
  topN          best tier among the top N candidates by points-expected value (rules applied), N = 6..10,000
Game P(total >= 500) by exact convolution on the clean pool (574 prompts) and the 152 real games.

    python scripts/live/points3_ceiling.py   -> data/live/points3/ceiling.json
"""

from __future__ import annotations

import json

import numpy as np

import points3_core as P3
import points3_eval as E
import points3_game as G

NS = (6, 10, 20, 50, 100, 400, 1000, 10_000)


def main() -> None:
    d = E.load()
    n = len(d["p"])
    best = {f"top{N}": np.full(n, -1) for N in NS} | {"set6": np.full(n, -1), "set10": np.full(n, -1),
                                                     "points2_6": np.full(n, -1)}
    for i in range(n):
        P, t, ok = E.prompt_rows(d, i)
        Q = P3.apply_rules(P, ok)
        o = np.argsort(-(Q @ E.UG_POINTS), kind="stable")
        for N in NS:
            best[f"top{N}"][i] = t[o[:N]].max()
        for T in (6, 10):
            seq = P3.sequence(P, ok, E.UG_POINTS, T, 1)
            best[f"set{T}"][i] = t[seq].max()
            if T == 6:
                best["points2_6"][i] = P3.walk(t, seq, 6)
    clean = (~d["leaky"]).astype(float)
    out = {}
    for k, v in best.items():
        u = G.units(v)
        s = G.summary(G.game_dist(G.pmf(u[clean > 0], clean[clean > 0])))
        s |= dict(pts_round=float(5 * u[clean > 0].mean()), deep_plus=float(np.mean(v[clean > 0] >= 4)),
                  none=float(np.mean(v[clean > 0] < 0)))
        out[k] = s
        print(f"{k:10s} P500 {100 * s['p500']:5.1f} mean {s['mean']:4.0f} pts/rd {s['pts_round']:4.1f} "
              f"deep+ {100 * s['deep_plus']:4.1f}% none {100 * s['none']:4.1f}%")
    # what round distribution would 500 need? scale deep+ share with the rest rejected
    for q in (0.4, 0.5, 0.6, 0.7, 0.8):
        p = np.zeros(21); p[17] = q; p[0] = 1 - q
        out[f"need_deep_{q}"] = G.summary(G.game_dist(p))["p500"]
    print({k: round(v, 3) for k, v in out.items() if k.startswith("need")})
    (E.OUT / "ceiling.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
