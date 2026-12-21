"""points5 evaluation: points2 policy (DP, points utility, rule factor, 1 safe try) on OOF predictions, by era.

Pools (dev prompts only; every dev prompt is out of fold in the points4/points5 data):
  A1 archive days 1-60, A2 days 61-120, A3 days 121-156, U unlimited mode, R days 101-156 (PRIMARY), all
Game numbers: 7 independent rounds drawn from the pool (exact convolution, points3_game), plus real complete
games of that era in real order. SEs: 300 bootstrap resamples of the pool's prompts, paired between variants.

    python scripts/live/points5_eval.py baseline                -> data/live/points5/era_baseline.json
    python scripts/live/points5_eval.py compare ref v1 v2 ...    (names of data/live/points5/oof_<name>.npz;
                                                                  "p4" / "p4noloo" = points4 all*.npz)
"""

from __future__ import annotations

import json
import sys

import numpy as np

import config as K
import history as H
import points3_core as P3
import points3_game as G
import points5_hist as P5

TRIES = (6, 10, 16)
UPTS = np.array([0.0, 26.1, 60.0, 85.0, 100.0])
B = 300
POOLS = ("R", "A3", "A2", "A1", "U", "all")


def load(name: str) -> dict:
    if name in ("p4", "p4noloo"):
        path = K.LIVE / "points4" / ("all.npz" if name == "p4" else "all_noloo.npz")
    else:
        path = P5.OUT / f"oof_{name}.npz"
    d = np.load(path)
    return {k: d[k] for k in ("p", "ptr", "P", "rule_ok", "t")}


def outcomes(d: dict) -> tuple[np.ndarray, list]:
    n = len(d["p"])
    out = np.full((len(TRIES), n), -1, np.int8)
    rows16 = []
    for i in range(n):
        s = slice(d["ptr"][i], d["ptr"][i + 1])
        Q = P3.apply_rules(d["P"][s].astype(np.float64), d["rule_ok"][s])
        a = Q[:, 1:].sum(1)
        seqs = P3.dp_all(a, Q @ UPTS, max(TRIES))
        for ti, T in enumerate(TRIES):
            sq = P3.with_safe(seqs[T - 1], a, 1)
            out[ti, i] = P3.walk(d["t"][s], sq, T)
            if T == 16:
                rows16.append(d["ptr"][i] + np.array(sq[:16]))
    return out, rows16


def pools(pack, p: np.ndarray) -> dict:
    ids = [pack["ids"][int(x)] for x in p]
    day = np.array([P5.day_of(s) for s in ids])
    arch = np.isfinite(day)
    m = dict(R=arch & (day >= 101), A3=arch & (day >= 121), A2=arch & (day >= 61) & (day <= 120),
             A1=arch & (day <= 60), U=~arch, all=np.ones(len(p), bool))
    games = {}
    for i, s in enumerate(ids):
        games.setdefault(s.rsplit("-", 1)[0], []).append((s.rsplit("-", 1)[1], i))
    full = [[i for _, i in sorted(v)] for v in games.values() if len(v) == 7]
    return dict(masks=m, games=full)


def stats(u: np.ndarray, out: np.ndarray) -> dict:
    w = np.ones(len(u))
    res = G.summary(G.game_dist(G.pmf(u, w)))
    for k, v in dict(none=[-1], common=[0, 1, 2], rare=[3], deep=[4], K=[5]).items():
        res[k] = float(np.isin(out, v).mean())
    return res


def real_games(u: np.ndarray, games: list, mask: np.ndarray) -> dict:
    g = [x for x in games if mask[x].all()]
    if not g:
        return dict(n=0)
    tot = 5 * u[np.array(g)].sum(1)
    p = float(np.mean(tot >= 500))
    return dict(n=len(g), p500=p, se=float(np.sqrt(p * (1 - p) / len(g))), mean=float(tot.mean()))


def era_report(out: np.ndarray, pk: dict) -> dict:
    rep = {}
    for ti, T in enumerate(TRIES):
        u = G.units(out[ti])
        r = {}
        for name in POOLS:
            idx = np.flatnonzero(pk["masks"][name])
            s = stats(u[idx], out[ti][idx])
            rng = np.random.default_rng(7)
            bs = [rng.choice(idx, len(idx)) for _ in range(B)]
            bb = np.array([[G.summary(G.game_dist(G.pmf(u[c], np.ones(len(c)))))[k] for k in ("p500", "mean")]
                           for c in bs])
            s.update(n=int(len(idx)), p500_se=float(bb[:, 0].std()), mean_se=float(bb[:, 1].std()),
                     games=real_games(u, pk["games"], pk["masks"][name]))
            r[name] = s
        rep[T] = r
    return rep


def paired(out_ref: np.ndarray, out_var: np.ndarray, idx: np.ndarray, T_i: int) -> dict:
    ur, uv = G.units(out_ref[T_i]), G.units(out_var[T_i])
    rng = np.random.default_rng(11)
    f = lambda u, c: G.summary(G.game_dist(G.pmf(u[c], np.ones(len(c)))))
    sr, sv = f(ur, idx), f(uv, idx)
    d = []
    for _ in range(B):
        c = rng.choice(idx, len(idx))
        a, b = f(ur, c), f(uv, c)
        d.append((b["p500"] - a["p500"], b["mean"] - a["mean"]))
    d = np.array(d)
    return dict(ref=dict(p500=sr["p500"], mean=sr["mean"]), var=dict(p500=sv["p500"], mean=sv["mean"]),
                d_p500=sv["p500"] - sr["p500"], d_p500_se=float(d[:, 0].std()),
                d_mean=sv["mean"] - sr["mean"], d_mean_se=float(d[:, 1].std()),
                none_ref=float((out_ref[T_i][idx] < 0).mean()), none_var=float((out_var[T_i][idx] < 0).mean()))


def calib16(d: dict, rows16: list, mask: np.ndarray) -> dict:
    rows = np.concatenate([rows16[i] for i in np.flatnonzero(mask)])
    P, t = d["P"][rows].astype(np.float64), d["t"][rows]
    return dict(pred_acc=float(P[:, 1:].sum(1).mean()), obs_acc=float((t >= 0).mean()),
                pred_deep=float(P[:, 3:].sum(1).mean()), obs_deep=float((t >= 4).mean()))


def align(d: dict, p: np.ndarray) -> dict:
    """Restrict an all-layout dict to prompts p (in that order)."""
    pos = {int(x): i for i, x in enumerate(d["p"])}
    sel = [pos[int(x)] for x in p]
    ptr = d["ptr"]
    rows = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in sel])
    lens = np.array([ptr[i + 1] - ptr[i] for i in sel])
    return dict(p=np.asarray(p), ptr=np.r_[0, np.cumsum(lens)], P=d["P"][rows], rule_ok=d["rule_ok"][rows],
                t=d["t"][rows])


def main() -> None:
    pack = H.load()
    if sys.argv[1] == "baseline":
        res = {}
        for name in ("p4", "p4noloo"):
            d = load(name)
            out, rows16 = outcomes(d)
            pk = pools(pack, d["p"])
            res[name] = dict(era=era_report(out, pk),
                             calib16={k: calib16(d, rows16, m) for k, m in pk["masks"].items()})
            np.save(P5.OUT / f"out_{name}.npy", out)
            for T in TRIES:
                r = res[name]["era"][T]
                print(name, T, " | ".join(f"{k} {r[k]['p500'] * 100:.1f}+-{r[k]['p500_se'] * 100:.1f}/{r[k]['mean']:.0f}"
                                          f" none {r[k]['none'] * 100:.0f}" for k in POOLS), flush=True)
        (P5.OUT / "era_baseline.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    if sys.argv[1] == "compare":
        names = sys.argv[2:]
        ds = {n: load(n) for n in names}
        p = ds[names[0]]["p"]
        for n in names[1:]:
            if not np.array_equal(ds[n]["p"], p):
                common = np.array(sorted(set(p.tolist()) & set(ds[n]["p"].tolist())))
                p = common
        ds = {n: align(d, p) for n, d in ds.items()}
        pk = pools(pack, p)
        outs = {}
        res = {}
        for n, d in ds.items():
            outs[n], rows16 = outcomes(d)
            res[n] = dict(calib16={k: calib16(d, rows16, m) for k, m in pk["masks"].items() if m.any()})
        ref = names[0]
        for n in names[1:]:
            res[n]["vs_ref"] = {}
            for ti, T in enumerate(TRIES):
                res[n]["vs_ref"][T] = {k: paired(outs[ref], outs[n], np.flatnonzero(m), ti)
                                       for k, m in pk["masks"].items() if m.sum() > 1}
                for k in ("R", "all"):
                    if k in res[n]["vs_ref"][T]:
                        r = res[n]["vs_ref"][T][k]
                        print(f"{n} vs {ref} T{T} {k}: {r['var']['p500'] * 100:.1f}/{r['var']['mean']:.0f} "
                              f"(d {r['d_p500'] * 100:+.1f}+-{r['d_p500_se'] * 100:.1f}, "
                              f"{r['d_mean']:+.1f}+-{r['d_mean_se']:.1f})", flush=True)
        tag = "_".join(names)[:80]
        (P5.OUT / f"cmp_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
