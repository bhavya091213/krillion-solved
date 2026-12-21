"""Shared loading and round play for the off-topic experiments (no labels used as inputs; t is for scoring only)."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "3"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "live"))
sys.path.insert(0, str(HERE.parents[1] / "prompt_types"))
import numpy as np  # noqa: E402

import config as K  # noqa: E402

K.THREADS = 3
import history as H  # noqa: E402
import points3_core as P3  # noqa: E402
import points3_game as G  # noqa: E402
import points3_many_core as M  # noqa: E402
import points3_report as R  # noqa: E402
import points_features as PF  # noqa: E402
import score_policy as SP  # noqa: E402
from prompt_parser import parse  # noqa: E402

OUT = K.EXP / "offtopic"
UG = SP.group_utility(SP.UTILITIES["points"])
SPEC = dict(kind="dp", u=UG, safe=1)  # live points3 default ordering ("points"), one safe try


def load() -> dict:
    d = dict(np.load(K.LIVE / "points3" / "all.npz"))
    tp = dict(np.load(OUT / "topic.npz"))
    assert np.array_equal(d["ptr"], tp["ptr"]) and np.array_equal(d["p"], tp["p"])
    pack = H.load()
    cats = np.array([parse(pack["texts"][p])["category"] for p in d["p"]])
    cats = np.where(cats == "lexical", "other", cats)
    return dict(d=d, tp=tp, pack=pack, cats=cats, pools=R.pools(dict(p=d["p"], leaky=d["leaky"]), pack),
                tiers=PF.load_tiers(pack))


def rows(D: dict, i: int) -> slice:
    return slice(int(D["d"]["ptr"][i]), int(D["d"]["ptr"][i + 1]))


def discount(Q: np.ndarray, gate: np.ndarray | None, f: float) -> np.ndarray:
    """Keep a fraction f of the accepted probability of gated rows (gate True = off-topic)."""
    if gate is None or not gate.any() or f >= 1:
        return Q
    Q = Q.copy()
    Q[:, 1:] *= np.where(gate, f, 1.0)[:, None]
    Q[:, 0] = 1 - Q[:, 1:].sum(1)
    return Q


def play_round(P: np.ndarray, ok: np.ndarray, t: np.ndarray, tries: int, gate=None, f: float = 1.0,
               min_left: int = 0) -> tuple[int, list[int]]:
    """Raw tier reached (-1 none) and the guess rows, live points3 ordering on optional gated probabilities.

    A gate that would leave fewer than max(tries, min_left) rows is not applied."""
    Q = P3.apply_rules(P.astype(np.float64), ok)
    if gate is not None and int((~gate).sum()) < max(tries, min_left):
        gate = None
    Q = discount(Q, gate, f)
    keep = M.rule_keep(ok, tries)
    if gate is not None and f == 0:
        keep = ~gate if keep is None else (keep & ~gate if int((keep & ~gate).sum()) >= tries else keep)
    seq = M.sequences(Q, SPEC, [tries], keep)[tries]
    return P3.walk(t, seq, tries), seq


def game_metrics(u: np.ndarray, w: np.ndarray, base_u: np.ndarray | None = None, B: int = 300) -> dict:
    """P500 / mean / median (exact convolution), share none, paired bootstrap SEs vs base_u."""
    res = G.summary(G.game_dist(G.pmf(u, w)))
    ww = w / w.sum()
    res["none"] = float(ww[u == 0].sum())
    rng = np.random.default_rng(12345)
    idx = np.flatnonzero(w > 0)
    bs, bd, bm, bdm = [], [], [], []
    for _ in range(B):
        c = rng.choice(idx, len(idx))
        wb = np.bincount(c, weights=w[c], minlength=len(w))
        s = G.summary(G.game_dist(G.pmf(u, wb)))
        bs.append(s["p500"]); bm.append(s["mean"])
        if base_u is not None:
            s0 = G.summary(G.game_dist(G.pmf(base_u, wb)))
            bd.append(s["p500"] - s0["p500"]); bdm.append(s["mean"] - s0["mean"])
    res["se"], res["mean_se"] = float(np.std(bs)), float(np.std(bm))
    if base_u is not None:
        b0 = G.summary(G.game_dist(G.pmf(base_u, w)))
        res["d"], res["d_se"] = res["p500"] - b0["p500"], float(np.std(bd))
        res["dmean"], res["dmean_se"] = res["mean"] - b0["mean"], float(np.std(bdm))
        res["dnone"] = res["none"] - float(ww[base_u == 0].sum())
    return res


units = G.units
