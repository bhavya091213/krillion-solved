"""Round outcomes, game metrics and ranking measures for ranker16 variants (same harness logic as points3).

Policies (per prompt, on the ranker16 rows only):
  dp         points2's policy on the variant's 5-group P: sequence DP under the points utility, rule factor
             x0.02, last try = highest P(accepted) not yet used (points3_core.sequence, n_safe = 1).
  rank+safe  first T-1 guesses by the variant's order score (rule-failing rows last when at least T pass), last
             try = highest P(accepted) of the safe-try model (calibrated P, or points2 P).
  rank       first T guesses by the order score, no safe try.
Game metrics reuse points3_game / points3_manyrep (exact 7-round convolution, paired bootstrap with the same
resamples for every variant; eval300 resampled within size strata; 152 real games in their real order).
"""

from __future__ import annotations

import r16_common as C
import numpy as np

import points3_core as P3
import points3_game as G
import points3_manyrep as MR

B = 300
CAP_RANK = 500


def _order(score: np.ndarray, ok: np.ndarray, n: int) -> list[int]:
    key = score.astype(np.float64)
    if (~ok).any() and ok.sum() >= n:
        key = np.where(ok, key, -np.inf)
    return np.argsort(-key, kind="stable")[:n].tolist()


def outcomes(r: dict, P: np.ndarray, s: np.ndarray, Psafe: np.ndarray) -> dict:
    """tiers[policy] -> (len(TRIES), n_prompts) raw tier of the round's end (-1 none)."""
    n = len(r["ptr"]) - 1
    out = {k: np.full((len(C.TRIES), n), -1, np.int8) for k in ("dp", "rank+safe", "rank")}
    Tmax = max(C.TRIES)
    for i in range(n):
        sl = slice(r["ptr"][i], r["ptr"][i + 1])
        t, ok = r["t"][sl], r["ok"][sl]
        Q = P3.apply_rules(P[sl].astype(np.float64), ok)
        a = Q[:, 1:].sum(1)
        seqs = P3.dp_all(a, Q @ C.UPTS, Tmax)
        asafe = P3.apply_rules(Psafe[sl].astype(np.float64), ok)[:, 1:].sum(1)
        order = _order(s[sl], ok, Tmax + 8)
        for ti, T in enumerate(C.TRIES):
            out["dp"][ti, i] = P3.walk(t, P3.with_safe(seqs[T - 1], a, 1), T)
            head = order[:T - 1]
            out["rank+safe"][ti, i] = P3.walk(t, P3.with_safe(head, asafe, 1), T)
            out["rank"][ti, i] = P3.walk(t, order[:T], T)
    return out


def ranking(r: dict, s: np.ndarray) -> dict:
    """Per prompt: deep+ in top 6/16/50, rank of first deep+ (capped), first accepted in top 16 is low."""
    n = len(r["ptr"]) - 1
    res = {k: np.zeros(n) for k in ("deep6", "deep16", "deep50", "first_deep", "low_first16", "acc16")}
    for i in range(n):
        sl = slice(r["ptr"][i], r["ptr"][i + 1])
        y = r["y"][sl][_order(s[sl], r["ok"][sl], len(s[sl]))]
        deep = np.flatnonzero(y >= 3)
        fd = deep[0] + 1 if len(deep) else CAP_RANK
        res["first_deep"][i] = min(fd, CAP_RANK)
        for k in (6, 16, 50):
            res[f"deep{k}"][i] = fd <= k
        acc = np.flatnonzero(y[:16] > 0)
        res["acc16"][i] = len(acc) > 0
        res["low_first16"][i] = len(acc) > 0 and y[acc[0]] in (1, 2)
    return res


def _boot_idx(w: np.ndarray, strat: np.ndarray | None) -> list[np.ndarray]:
    rng = np.random.default_rng(12345)
    idx = np.flatnonzero(w > 0)
    groups = [idx] if strat is None else [idx[strat[idx] == k] for k in range(3)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(B)]


def pool_metrics(units: dict, w: np.ndarray, strat, base: str) -> dict:
    """units[name] -> per prompt score units; returns P500 / mean / mix with paired bootstrap SEs vs base."""
    boots = _boot_idx(w, strat)
    res = {}
    for name, u in units.items():
        g = G.summary(G.game_dist(G.pmf(u, w)))
        ww = w / w.sum()
        mix = {k: float(ww[np.isin(u, v)].sum()) for k, v in
               dict(none=[0], low=[2, 3, 6, 12], deep=[17], K=[20]).items()}
        bp = np.array([MR.p500(u[c], w[c]) for c in boots])
        bm = np.array([5 * G.ROUNDS * np.average(u[c], weights=w[c]) for c in boots])
        res[name] = dict(p500=g["p500"], mean=g["mean"], **mix, _bp=bp, _bm=bm)
    for name, v in res.items():
        b = res[base]
        v["se"], v["d"], v["d_se"] = float(v["_bp"].std()), v["p500"] - b["p500"], float((v["_bp"] - b["_bp"]).std())
        v["dm"], v["dm_se"] = v["mean"] - b["mean"], float((v["_bm"] - b["_bm"]).std())
    for v in res.values():
        v.pop("_bp"), v.pop("_bm")
    return res


def games_metrics(units: dict, games: np.ndarray, base: str) -> dict:
    tot = {k: 5 * u[games].sum(1) for k, u in units.items()}
    res = {}
    for k, x in tot.items():
        hit, bhit = (x >= 500).astype(float), (tot[base] >= 500).astype(float)
        res[k] = dict(p500=float(hit.mean()), mean=float(x.mean()), d=float(hit.mean() - bhit.mean()),
                      d_se=float((hit - bhit).std() / np.sqrt(len(x))), dm=float(x.mean() - tot[base].mean()),
                      dm_se=float((x - tot[base]).std() / np.sqrt(len(x))))
    return res


def ranking_summary(rk: dict, w: np.ndarray, base_rk: dict | None) -> dict:
    ww = w / w.sum()
    out = {k: float((ww * v).sum()) for k, v in rk.items()}
    out["median_first_deep"] = float(np.median(rk["first_deep"][w > 0]))
    if base_rk is not None:  # paired SE (iid prompts) of the difference in deep16 / deep50
        for k in ("deep16", "deep50", "low_first16"):
            dlt = rk[k] - base_rk[k]
            out[f"d_{k}_se"] = float(np.sqrt(np.cov(dlt[w > 0], aweights=w[w > 0]) / (w > 0).sum()))
    return out
