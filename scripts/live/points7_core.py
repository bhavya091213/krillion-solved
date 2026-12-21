"""points7 core: score pool-v2 terms the points6 candidates miss, and merge them into a points6 round.

Features are label-free: the retrieval columns saved by pool7_eval.py (ranks and cosines per route, flags, gate,
views, zipf, word count), the term's shape, and per-prompt context taken from the points6 round only (nearest
past-prompt similarity, size and strength of the history candidates, literal / soft rule, fact pattern).
Model (PoolModel): binary LightGBM for P(accepted) + 4-class LightGBM for the tier group given accepted
(common = plankton/tooclever/schooler, rare, deep cut, Krillion), combined into the points5 Q layout
[reject, common, rare, deep, Krillion].
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

import config as K
import points3_rules as PR
import points5_rulefirst as RF

MODEL_DIR = K.ROOT / "data" / "models" / "points7"
ROUTES = ["a", "a2", "b", "bkm", "c", "e"]
SIMS = ["a", "a2", "b", "bkm", "c"]
GROUP = np.array([0, 0, 0, 1, 2, 3])  # raw tier -> tier group given accepted
MAX_POOL_ROWS = 300  # pool terms merged per prompt (best by expected points)
NEG_RATE = 0.15  # share of rejected rows kept when fitting the acceptance model (re-weighted)

TERM_COLS = [f"rank_{g}" for g in ROUTES] + [f"sim_{g}" for g in SIMS] + \
    ["n_routes", "gate", "lviews", "zipf", "n_words", "upos", "z_a2", "z_b", "len", "digit", "upper", "lower", "punct"]
CTX_COLS = ["nb1", "nb5", "literal", "soft", "fact", "lhist", "h_e1", "h_acc16", "n_e", "p_words"]
NAMES = TERM_COLS + CTX_COLS


def context(r: dict, text: str, pattern: str | None, n_e: int) -> dict:
    """Per-prompt features from the points6 round r (Q, neighbour_sims) and the text; no labels."""
    Q = np.asarray(r["Q"], np.float64)
    e = Q @ RF.UPTS
    acc = Q[:, 1:].sum(1)
    nbs = np.asarray(r["neighbour_sims"], np.float64)
    rs = PR.RuleSet.parse(text)
    return dict(nb1=float(nbs[0]) if len(nbs) else 0.0, nb5=float(nbs[:5].mean()) if len(nbs) else 0.0,
                literal=float(bool(rs.literal)), soft=float(bool(rs.soft)), fact=float(pattern is not None),
                lhist=float(np.log1p(len(Q))), h_e1=float(e.max()) if len(e) else 0.0,
                h_acc16=float(np.sort(acc)[::-1][:16].mean()) if len(acc) else 0.0, n_e=float(n_e),
                p_words=float(len(text.split())))


def _z(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros(len(x))
    return np.where(ok, (x - x[ok].mean()) / max(x[ok].std(), 1e-6), np.nan)


def term_matrix(cols: dict, ctx: dict) -> np.ndarray:
    """cols: arrays for one prompt's union rows in union order (rank_*, sim_*, flags, gate, views, zipf,
    n_words, display). Returns the feature matrix in NAMES order."""
    n = len(cols["display"])
    disp = list(cols["display"])
    f = {}
    for g in ROUTES:
        rk = np.asarray(cols[f"rank_{g}"], np.float64)
        f[f"rank_{g}"] = np.where(rk >= 0, np.log1p(rk), np.nan)
    for g in SIMS:
        f[f"sim_{g}"] = np.asarray(cols[f"sim_{g}"], np.float64)
    fl = np.asarray(cols["flags"], np.int64)
    f["n_routes"] = np.array([bin(int(x)).count("1") for x in fl], np.float64)
    f["gate"] = np.asarray(cols["gate"], np.float64)
    f["lviews"] = np.log1p(np.maximum(np.asarray(cols["views"], np.float64), 0))
    f["zipf"] = np.asarray(cols["zipf"], np.float64)
    f["n_words"] = np.asarray(cols["n_words"], np.float64)
    f["upos"] = np.log1p(np.arange(n, dtype=np.float64))
    f["z_a2"], f["z_b"] = _z(f["sim_a2"]), _z(f["sim_b"])
    f["len"] = np.array([len(s) for s in disp], np.float64)
    f["digit"] = np.array([any(c.isdigit() for c in s) for s in disp], np.float64)
    f["upper"] = np.array([s[:1].isupper() for s in disp], np.float64)
    f["lower"] = np.array([s == s.lower() for s in disp], np.float64)
    f["punct"] = np.array([any(c in "(),.:'&-/" for c in s) for s in disp], np.float64)
    for k in CTX_COLS:
        f[k] = np.full(n, ctx[k], np.float64)
    return np.column_stack([f[k] for k in NAMES]).astype(np.float32)


class PoolModel:
    P_ACC = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=6)
    P_TIER = dict(objective="multiclass", num_class=4, learning_rate=0.05, num_leaves=15, min_data_in_leaf=50,
                  feature_fraction=0.8, lambda_l2=1.0, verbose=-1, num_threads=6)
    ROUNDS = (400, 200)

    def __init__(self, acc: lgb.Booster, tier: lgb.Booster, disc: float = 1.0):
        self.acc, self.tier, self.disc = acc, tier, disc

    @classmethod
    def fit(cls, X: np.ndarray, label: np.ndarray, seed: int = 0) -> "PoolModel":
        rng = np.random.default_rng(seed)
        pos = label >= 0
        keep = pos | (rng.random(len(label)) < NEG_RATE)
        w = np.where(pos, 1.0, 1.0 / NEG_RATE)[keep]
        acc = lgb.train({**cls.P_ACC, "seed": seed}, lgb.Dataset(X[keep], pos[keep].astype(np.float32), weight=w),
                        cls.ROUNDS[0])
        tier = lgb.train({**cls.P_TIER, "seed": seed}, lgb.Dataset(X[pos], GROUP[label[pos]]), cls.ROUNDS[1])
        return cls(acc, tier)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Q layout [reject, common, rare, deep, Krillion]."""
        if not len(X):
            return np.zeros((0, 5))
        p = np.clip(self.acc.predict(X) * self.disc, 0, 1)
        s = self.tier.predict(X).reshape(len(X), 4)
        return np.column_stack([1 - p, p[:, None] * s])

    def save(self, d: Path = MODEL_DIR, extra: dict | None = None) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.acc.save_model(str(d / "acc.txt"))
        self.tier.save_model(str(d / "tier.txt"))
        (d / "meta.json").write_text(json.dumps(dict(names=NAMES, disc=self.disc, max_pool_rows=MAX_POOL_ROWS,
                                                     **(extra or {})), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, d: Path = MODEL_DIR) -> "PoolModel":
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta.get("names") != NAMES:
            raise ValueError("points7 pool model features differ from the code")
        return cls(lgb.Booster(model_file=str(d / "acc.txt")), lgb.Booster(model_file=str(d / "tier.txt")),
                   float(meta.get("disc", 1.0)))


def merge7(m: dict, strings: list[str], Qn: np.ndarray, text: str, tries: int,
           max_rows: int = MAX_POOL_ROWS) -> dict:
    """Append the best max_rows pool terms (by expected points) to a points6 round m (history + fact rows) and
    re-run the points5 order (rule keep, DP fixed order, passer first), exactly as points6_core.merge does for
    engine rows. Pool rows get src 3; n_hist stays the history row count, so adaptive_prep6 gives them no
    source prompts and a zero embedding (like engine-only rows). Returns the merged round and the kept indices."""
    n0 = len(m["strings"])
    e = np.asarray(Qn, np.float64) @ RF.UPTS
    new = np.argsort(-e, kind="stable")[:max_rows]
    if not len(new):
        return {**m, "pool_idx": np.zeros(0, np.int64)}
    add = [strings[j] for j in new]
    Qa = np.asarray(Qn, np.float64)[new]
    rs = PR.RuleSet.parse(text)
    ok_new = rs.hard_ok(add) if rs.literal else np.ones(len(add), bool)
    Qa = PR.weight(Qa, ~ok_new, rs.soft_factors(add) if rs.soft else np.ones(len(add)))
    Q = np.vstack([np.asarray(m["Q"], np.float64), Qa])
    ok = np.r_[np.asarray(m["ok"], bool), ok_new]
    keep = RF.rule_keep(ok, tries)
    seq = RF.passer_first(RF.fixed_order(Q, keep, tries), ok, Q)
    src = np.asarray(m.get("src", np.zeros(n0, np.int8)), np.int8)
    eng = np.asarray(m.get("eng_idx", np.full(n0, -1, np.int64)), np.int64)
    return {**m, "strings": list(m["strings"]) + add, "Q": Q, "ok": ok, "keep": keep, "seq": seq,
            "src": np.r_[src, np.full(len(add), 3, np.int8)], "eng_idx": np.r_[eng, np.full(len(add), -1, np.int64)],
            "n_hist": int(m.get("n_hist", n0)), "pool_idx": new}
