"""Game-level report for the 500 target from data/live/points3/outcomes.npz (points3_eval.py).

Pools (round outcomes are always out-of-fold; prompts' tiers are used only to score):
  clean    the 574 dev prompts the acceptance pre-rank model never trained on (natural size mix); games are
           bootstrapped as 7 independent draws; P(total >= 500) is computed exactly by convolution.
  eval300  the 300 points2 evaluation prompts (a size-stratified subset of clean), reweighted to the dev size mix.
  games    the 152 complete 7-round dev games, played in order (all prompts; 55% of rounds leaky = optimistic).
Tuning (static config choice, game-DP tables, prompt bins) is cross-fitted by dev fold (folds are whole games):
a prompt in fold j is played with the choice made on the other folds' prompts of the same pool.
SEs: bootstrap over prompts (B=300; within size strata for eval300) or over games.

    python scripts/live/points3_report.py   -> data/live/points3/report.json (+ printed tables)
"""

from __future__ import annotations

import json

import numpy as np

import history as H
import points_data as PD
import points3_eval as E
import points3_game as G

B = 300
TIER_GROUP = np.array([1, 1, 1, 2, 3, 4])  # raw tier -> common / rare / deep / K


def pools(o: dict, pack) -> dict:
    n = len(o["p"])
    ev = set(np.load(PD.OUT / "eval.npz")["p"].tolist())
    sizes = pack["sizes"][o["p"]]
    strat = np.digitize(sizes, [100, 1000])
    is_ev = np.array([p in ev for p in o["p"]])
    share = np.bincount(strat, minlength=3) / n
    w_ev = np.where(is_ev, share[strat] / np.maximum(np.bincount(strat[is_ev], minlength=3)[strat] / is_ev.sum(), 1e-9), 0)
    ids = [pack["ids"][p] for p in o["p"]]
    games = {}
    for i, s in enumerate(ids):
        games.setdefault(s.rsplit("-", 1)[0], []).append((s.rsplit("-", 1)[1], i))
    full = [[i for _, i in sorted(v)] for v in games.values() if len(v) == 7]
    return dict(clean=(~o["leaky"]).astype(float), eval300=w_ev, strat=strat, games=np.array(full),
                all=np.ones(n))


def configs(o: dict, ti: int) -> np.ndarray:
    """units[k, i] for every (utility, safe) config at try index ti, k = ui * len(SAFE) + si."""
    t = o["tiers"][:, :, ti, :]
    return G.units(t.reshape(-1, t.shape[-1]))


def cv_static(units: np.ndarray, w: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Chosen config per prompt (by its fold's training choice)."""
    pick = np.zeros(units.shape[1], np.int64)
    for j in range(5):
        m = (fold != j) & (w > 0)
        scores = [G.summary(G.game_dist(G.pmf(units[k, m], w[m])))["p500"] for k in range(len(units))]
        pick[fold == j] = int(np.argmax(scores))
    return pick


def cv_tables(units, w, fold, z, menu, nbins):
    """Per fold: game-DP table over the menu of configs and prompt bins by z (cutoffs from training folds)."""
    tabs, bins = {}, np.zeros(len(z), np.int64)
    for j in range(5):
        m = (fold != j) & (w > 0)
        cuts = np.quantile(z[m], np.linspace(0, 1, nbins + 1)[1:-1]) if nbins > 1 else np.array([])
        b = np.digitize(z, cuts)
        bins[fold == j] = b[fold == j]
        pm = np.array([[G.pmf(units[k, m & (b == bb)], w[m & (b == bb)]) for k in menu] for bb in range(nbins)])
        bp = np.array([w[m & (b == bb)].sum() for bb in range(nbins)])
        tabs[j] = np.asarray(menu)[G.table(pm, bp / bp.sum())]
    return tabs, bins


def dp_picker(tabs, bins, fold):
    T = np.stack([tabs[j] for j in range(5)])  # (5, r, s, b)
    return lambda r, s: T[fold, r, s, bins]


def static_picker(pick):
    return lambda r, s: pick


def evaluate(units, w, picker, strat=None, rng=None) -> dict:
    res = G.summary(G.play(units, w, picker))
    if rng is not None:
        rng = np.random.default_rng(12345)  # same resamples for every policy: paired differences
        bs = []
        idx = np.flatnonzero(w > 0)
        for _ in range(B):
            wb = np.zeros_like(w)
            groups = [idx] if strat is None else [idx[strat[idx] == s] for s in range(3)]
            for g in groups:
                c = rng.choice(g, len(g))
                np.add.at(wb, c, w[c])
            bs.append(G.summary(G.play(units, wb, picker))["p500"])
        res["se"] = float(np.std(bs))
        res["boot"] = bs
    return res


def round_mix(units, w, picker) -> dict:
    """Round outcome shares under round 1's choice (state 0, 7 left), weighted."""
    k = picker(7, 0)
    u = units[k, np.arange(units.shape[1])]
    w = w / w.sum()
    names = dict(none=[0], common=[2, 3, 6], rare=[12], deep=[17], K=[20])
    out = {n: float(w[np.isin(u, v)].sum()) for n, v in names.items()}
    out["pts"] = float(5 * (w * u).sum())
    return out


def play_games(units, games, picker) -> dict:
    tot = []
    for g in games:
        s = 0
        for r, i in enumerate(g):
            s += int(units[picker(7 - r, s)[i], i])
        tot.append(5 * s)
    tot = np.array(tot)
    p = float(np.mean(tot >= 500))
    return dict(p500=p, se=float(np.sqrt(p * (1 - p) / len(tot))), mean=float(tot.mean()),
                median=float(np.median(tot)), n=len(tot))


def u_index(o: dict, u) -> int:
    return int(np.flatnonzero(np.all(np.isclose(o["U"], u), 1))[0])


def main() -> None:
    o = dict(np.load(E.OUT / "outcomes.npz"))
    pack = H.load()
    pl = pools(o, pack)
    fold, z = o["fold"], o["z"]
    nS = len(E.SAFE)
    up = u_index(o, E.UG_POINTS)
    named = {"points2 (points utility, 1 safe)": up * nS + 1,
             "points utility, no safe": up * nS + 0,
             "deep-first u=0/0/15/85/85, 1 safe": u_index(o, [0, 0, 15, 85, 85]) * nS + 1,
             "deep-first u=0/0/15/85/85, 2 safe": u_index(o, [0, 0, 15, 85, 85]) * nS + 2,
             "u=0/8/35/85/100, 1 safe": u_index(o, [0, 8, 35, 85, 100]) * nS + 1}
    rep = {}
    rng = np.random.default_rng(0)
    for ti, T in enumerate(E.TRIES):
        units = np.vstack([configs(o, ti), G.units(o["v1"][ti])[None]])
        kv1 = len(units) - 1
        menu = list(range(kv1))
        rows = {"v1 points (no rules, no safe)": static_picker(np.full(units.shape[1], kv1))}
        rows |= {k: static_picker(np.full(units.shape[1], v)) for k, v in named.items()}
        for pool in ("clean", "eval300"):
            w = pl[pool]
            strat = pl["strat"] if pool == "eval300" else None
            r = dict(rows)
            r["CV static best (utility, safe)"] = static_picker(cv_static(units[:kv1], w, fold))
            for nb in (1, 3):
                tabs, bins = cv_tables(units, w, fold, z, menu, nb)
                r[f"CV game DP, {nb} prompt bin(s)"] = dp_picker(tabs, bins, fold)
            res = {}
            base = None
            for name, pk in r.items():
                ev = evaluate(units, w, pk, strat, rng) | round_mix(units, w, pk)
                if name.startswith("points2"):
                    base = ev["boot"]
                res[name] = ev
            for name, ev in res.items():
                ev["d_vs_points2"] = ev["p500"] - res[next(k for k in res if k.startswith("points2"))]["p500"]
                ev["d_se"] = float(np.std(np.array(ev.pop("boot")) - np.array(base)))
                print(f"T{T} {pool:7s} {name:38s} P500 {100 * ev['p500']:5.1f} +-{100 * ev['se']:4.1f} "
                      f"d {100 * ev['d_vs_points2']:+5.1f} +-{100 * ev['d_se']:4.1f} mean {ev['mean']:5.0f} "
                      f"med {ev['median']:4.0f} | pts/rd {ev['pts']:4.1f} none {100 * ev['none']:4.1f} "
                      f"com {100 * ev['common']:4.1f} rare {100 * ev['rare']:4.1f} deep {100 * ev['deep']:4.1f} "
                      f"K {100 * ev['K']:4.1f}", flush=True)
            rep[f"T{T}/{pool}"] = res
        wa = pl["all"]
        g = {}
        r = dict(rows)
        r["CV static best (utility, safe)"] = static_picker(cv_static(units[:kv1], wa, fold))
        for nb in (1, 3):
            tabs, bins = cv_tables(units, wa, fold, z, menu, nb)
            r[f"CV game DP, {nb} prompt bin(s)"] = dp_picker(tabs, bins, fold)
        for name, pk in r.items():
            g[name] = play_games(units, pl["games"], pk)
            print(f"T{T} games   {name:38s} P500 {100 * g[name]['p500']:5.1f} +-{100 * g[name]['se']:4.1f} "
                  f"mean {g[name]['mean']:5.0f} med {g[name]['median']:4.0f} (n={g[name]['n']})", flush=True)
        rep[f"T{T}/games"] = g
        if T == 6:
            w = pl["clean"]
            sc = [(G.summary(G.game_dist(G.pmf(units[k], w)))["p500"], k) for k in menu]
            sc.sort(reverse=True)
            rep["grid_T6_clean_in_sample"] = [(float(p), o["U"][k // nS].tolist(), int(k % nS)) for p, k in sc]
            print("in-sample grid top 8 (clean, T6):", [(round(100 * p, 1), o["U"][k // nS].tolist(), k % nS)
                                                       for p, k in sc[:8]])
    ceil = {}
    for name in ("oracle", "oracle400"):
        u = G.units(o[name])
        for pool in ("clean", "eval300", "all"):
            w = pl[pool]
            pk = static_picker(np.zeros(len(u), np.int64))
            ev = G.summary(G.play(u[None], w, pk)) | round_mix(u[None], w, pk)
            ev["no_deep"] = float(w[o[name] < 4].sum() / w.sum())
            ev["no_accept"] = float(w[o[name] < 0].sum() / w.sum())
            ceil[f"{name}/{pool}"] = ev
            print(f"ceiling {name:9s} {pool:7s} P500 {100 * ev['p500']:5.1f} mean {ev['mean']:4.0f} "
                  f"no deep+ in list {100 * ev['no_deep']:4.1f}% none accepted {100 * ev['no_accept']:4.1f}% "
                  f"pts/rd {ev['pts']:4.1f}")
        ceil[f"{name}/games"] = play_games(u[None], pl["games"], static_picker(np.zeros(len(u), np.int64)))
    lk = o["leaky"]
    pts2 = G.units(o["tiers"][up, 1, 0]) * 5
    ceil["points2_pts_per_round_clean_vs_leaky"] = [float(pts2[~lk].mean()), float(pts2[lk].mean())]
    print("points2 pts/round clean vs leaky prompts:", ceil["points2_pts_per_round_clean_vs_leaky"])
    rep["ceiling"] = ceil
    (E.OUT / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
