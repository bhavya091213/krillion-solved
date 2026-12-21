"""Honest baseline: points2 policy on the leak-free OOF predictions vs the old (leaky) ones, plus calibration.

Policy = "points2 dp" of ranker16 / target-500: sequence DP under the points utility on the 5-group P with the
x0.02 rule factor, last try = highest P(accepted) not yet used (points3_core, n_safe = 1).
Pools use the OLD leaky flags so both datasets are scored on the same prompts:
  clean    574 dev prompts the old acceptance model never trained on (7 independent draws, exact convolution)
  eval300  the 300 points2 evaluation prompts, reweighted to the dev size mix (bootstrap within size strata)
  all      all 1,274 dev prompts (every prompt is clean in the leak-free data)
  games    the 152 complete dev games in real order
SEs: 300 bootstrap resamples of prompts, the same for both datasets (paired difference new - old).

    python scripts/live/points4_eval.py [variant ...]   (variant: base, noloo, inner -> data/live/points4/all[_v].npz)
    -> data/live/points4/eval.json, calib.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

import config as K
import history as H
import points3_core as P3
import points3_game as G
import points3_report as R

OLD = K.LIVE / "points3" / "all.npz"
NEW = K.LIVE / "points4"
TRIES = (6, 10, 16)
UPTS = np.array([0.0, 26.1, 60.0, 85.0, 100.0])
B = 300


def outcomes(d: dict) -> tuple[np.ndarray, list[list[int]]]:
    n = len(d["p"])
    out = np.full((len(TRIES), n), -1, np.int8)
    seq16 = []
    for i in range(n):
        s = slice(d["ptr"][i], d["ptr"][i + 1])
        Q = P3.apply_rules(d["P"][s].astype(np.float64), d["rule_ok"][s])
        a = Q[:, 1:].sum(1)
        seqs = P3.dp_all(a, Q @ UPTS, max(TRIES))
        for ti, T in enumerate(TRIES):
            sq = P3.with_safe(seqs[T - 1], a, 1)
            out[ti, i] = P3.walk(d["t"][s], sq, T)
            if T == 16:
                seq16.append(sq)
    return out, seq16


def boots(w: np.ndarray, strat) -> list[np.ndarray]:
    rng = np.random.default_rng(12345)
    idx = np.flatnonzero(w > 0)
    groups = [idx] if strat is None else [idx[strat[idx] == k] for k in range(3)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(B)]


def stats(u: np.ndarray, w: np.ndarray) -> dict:
    res = G.summary(G.game_dist(G.pmf(u, w)))
    ww = w / w.sum()
    for k, v in dict(none=[0], common=[2, 3, 6], rare=[12], deep=[17], K=[20]).items():
        res[k] = float(ww[np.isin(u, v)].sum())
    return res


def pool_compare(uo, un, w, strat) -> dict:
    bs = boots(w, strat)
    so, sn = stats(uo, w), stats(un, w)
    bo = np.array([[stats(uo[c], w[c])[k] for k in ("p500", "mean")] for c in bs])
    bn = np.array([[stats(un[c], w[c])[k] for k in ("p500", "mean")] for c in bs])
    return dict(old=so, new=sn, se_new=dict(p500=float(bn[:, 0].std()), mean=float(bn[:, 1].std())),
                d=dict(p500=sn["p500"] - so["p500"], mean=sn["mean"] - so["mean"],
                       p500_se=float((bn[:, 0] - bo[:, 0]).std()), mean_se=float((bn[:, 1] - bo[:, 1]).std())))


def games_compare(uo, un, games) -> dict:
    out = {}
    for k, u in (("old", uo), ("new", un)):
        tot = 5 * u[games].sum(1)
        p = float(np.mean(tot >= 500))
        out[k] = dict(p500=p, se=float(np.sqrt(p * (1 - p) / len(tot))), mean=float(tot.mean()),
                      median=float(np.median(tot)))
    return out


def calib(d: dict, seq16: list[list[int]], mask: np.ndarray) -> dict:
    """Predicted vs observed P(accepted) and P(deep+) by decile (all rows; top 400 by e) and for the 16 guesses."""
    sel = np.repeat(mask, np.diff(d["ptr"]))
    P = d["P"][sel].astype(np.float64)
    t = d["t"][sel]
    acc, deep = t >= 0, t >= 4
    pa, pd = P[:, 1:].sum(1), P[:, 3:].sum(1)
    res = {}
    for name, pr, ob in (("acc", pa, acc), ("deep", pd, deep)):
        qs = np.quantile(pr, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(qs, pr, side="right") - 1, 0, 9)
        res[f"{name}_deciles_all"] = [[float(pr[b == k].mean()), float(ob[b == k].mean())] for k in range(10)]
        edges = [0, 0.001, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01]
        b = np.clip(np.searchsorted(edges, pr, side="right") - 1, 0, len(edges) - 2)
        res[f"{name}_bins"] = [[edges[k], int((b == k).sum()), float(pr[b == k].mean()) if (b == k).any() else None,
                                float(ob[b == k].mean()) if (b == k).any() else None] for k in range(len(edges) - 1)]
    rows = []
    for i in np.flatnonzero(mask):
        s = d["ptr"][i]
        rows += [s + j for j in seq16[i][:16]]
    rows = np.array(rows)
    P16, t16 = d["P"][rows].astype(np.float64), d["t"][rows]
    pa16, pd16 = P16[:, 1:].sum(1), P16[:, 3:].sum(1)
    res["top16"] = dict(n=int(len(rows)), pred_acc=float(pa16.mean()), obs_acc=float((t16 >= 0).mean()),
                        pred_deep=float(pd16.mean()), obs_deep=float((t16 >= 4).mean()))
    qs = np.quantile(pa16, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(qs, pa16, side="right") - 1, 0, 9)
    res["top16_acc_deciles"] = [[float(pa16[b == k].mean()), float((t16[b == k] >= 0).mean())] for k in range(10)]
    qs = np.quantile(pd16, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(qs, pd16, side="right") - 1, 0, 9)
    res["top16_deep_deciles"] = [[float(pd16[b == k].mean()), float((t16[b == k] >= 4).mean())] for k in range(10)]
    return res


def main() -> None:
    variants = sys.argv[1:] or ["base"]
    old = dict(np.load(OLD))
    pack = H.load()
    pl = R.pools(dict(p=old["p"], leaky=old["leaky"]), pack)
    uo_t, seq_o = outcomes(old)
    report, cal = {}, {"old": {k: calib(old, seq_o, m) for k, m in
                               (("clean", ~old["leaky"]), ("all", np.ones(len(old["p"]), bool)))}}
    for v in variants:
        new = dict(np.load(NEW / ("all.npz" if v == "base" else f"all_{v}.npz")))
        assert np.array_equal(new["p"], old["p"])
        un_t, seq_n = outcomes(new)
        rep = {}
        for ti, T in enumerate(TRIES):
            uo, un = G.units(uo_t[ti]), G.units(un_t[ti])
            rep[T] = {name: pool_compare(uo, un, pl[name], pl["strat"] if name == "eval300" else None)
                      for name in ("clean", "eval300", "all")}
            rep[T]["games"] = games_compare(uo, un, pl["games"])
        report[v] = rep
        cal[v] = {k: calib(new, seq_n, m) for k, m in (("clean", ~old["leaky"]), ("all", np.ones(len(new["p"]), bool)))}
        for T in TRIES:
            r = rep[T]
            line = " | ".join(f"{nm} old {r[nm]['old']['p500'] * 100:.1f}/{r[nm]['old']['mean']:.0f} new "
                              f"{r[nm]['new']['p500'] * 100:.1f}/{r[nm]['new']['mean']:.0f} (d {r[nm]['d']['p500'] * 100:+.1f}"
                              f"+-{r[nm]['d']['p500_se'] * 100:.1f})" for nm in ("clean", "eval300", "all"))
            g = r["games"]
            print(f"{v} T{T}: {line} | games old {g['old']['p500'] * 100:.1f}/{g['old']['mean']:.0f} new "
                  f"{g['new']['p500'] * 100:.1f}/{g['new']['mean']:.0f}", flush=True)
    (NEW / "eval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (NEW / "calib.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
