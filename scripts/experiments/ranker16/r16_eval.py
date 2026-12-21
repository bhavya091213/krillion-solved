"""Evaluate ranker16 variants against points2 on the three pools at 6, 10 and 16 tries.

    python scripts/experiments/ranker16/r16_eval.py [variant ...]   (default: every var_*.npz)
      -> data/experiments/ranker16/results.json (merged with earlier runs), compact table on stdout

points2 = the all.npz OOF P (rows of the ranker16 set) with the dp policy; every other row is paired against it.
Ranking measures use the variant's order score s (points-expected value for probability models).
"""

from __future__ import annotations

import json
import sys

import r16_common as C
import r16_evalcore as E
import numpy as np

import points3_game as G

POLICIES = ("dp", "rank+safe", "rank")


def pools(r: dict) -> dict:
    path = C.OUT / "pools.npz"
    if not path.exists():
        import history as H
        import points3_report as R
        pl = R.pools(dict(p=r["p"], leaky=r["leaky"]), H.load())
        np.savez(path, clean=pl["clean"], eval300=pl["eval300"], strat=pl["strat"], games=pl["games"])
    return dict(np.load(path))


def variant(r: dict, name: str) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    if name == "points2":
        return r["P2"], C.ev_points(r["P2"], r["ok"]), r["P2"]
    v = np.load(C.OUT / f"var_{name}.npz")
    P = v["P"] if "P" in v.files else None
    return P, v["s"], (P if P is not None else r["P2"])


def main() -> None:
    r = C.load_rows()
    pl = pools(r)
    names = sys.argv[1:] or ["points2"] + sorted(f.stem[4:] for f in C.OUT.glob("var_*.npz"))
    if "points2" not in names:
        names = ["points2"] + names
    res_path = C.OUT / "results.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    units, rks = {}, {}
    for n in names:
        P, s, Ps = variant(r, n)
        o = E.outcomes(r, P if P is not None else r["P2"], s, Ps)
        for pol in POLICIES:
            if P is None and pol == "dp":
                continue
            for ti, T in enumerate(C.TRIES):
                units[(n, pol, T)] = G.units(o[pol][ti])
        rks[n] = E.ranking(r, s)
        print(f"outcomes {n}", flush=True)
    base_rk = rks["points2"]
    for pool in ("clean", "eval300", "games"):
        for T in C.TRIES:
            u = {f"{n}|{pol}": v for (n, pol, TT), v in units.items() if TT == T}
            if pool == "games":
                m = E.games_metrics(u, pl["games"], "points2|dp")
            else:
                m = E.pool_metrics(u, pl[pool], pl["strat"] if pool == "eval300" else None, "points2|dp")
            for k, v in m.items():
                res.setdefault(k, {})[f"{pool}/T{T}"] = v
        if pool != "games":
            for n in names:
                res.setdefault(f"{n}|rank", {})[f"ranking/{pool}"] = E.ranking_summary(
                    rks[n], pl[pool], None if n == "points2" else base_rk)
    ev = pl["eval300"] > 0
    for n in names:  # unweighted points per round on the 300 old evaluation prompts (points2 reference: 39.2)
        k = (n, "dp", 6) if (n, "dp", 6) in units else (n, "rank+safe", 6)
        res.setdefault(f"{n}|{k[1]}", {})["eval300_pts_per_round_unweighted_T6"] = float(5 * units[k][ev].mean())
    res_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for key in sorted(res):
        if key.split("|")[0] not in names:
            continue
        v = res[key]
        line = " ".join(f"{p}:{100 * v[p]['p500']:.1f}({100 * v[p]['d']:+.1f}+-{100 * v[p]['d_se']:.1f})"
                        f"/{v[p]['mean']:.0f}" for p in ("clean/T6", "clean/T16", "eval300/T16", "games/T16") if p in v)
        rk = v.get("ranking/clean")
        extra = (f" | d6 {100 * rk['deep6']:.0f} d16 {100 * rk['deep16']:.0f} d50 {100 * rk['deep50']:.0f} "
                 f"fd {rk['first_deep']:.0f}/{rk['median_first_deep']:.0f} low1st16 {100 * rk['low_first16']:.0f}"
                 if rk else "")
        print(f"{key:28s} {line}{extra}", flush=True)


if __name__ == "__main__":
    main()
