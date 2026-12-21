"""points6 closed sets and engine re-planning data (docs/wiki/experiments/points6-facts.md, "Closed sets and engine
re-planning"). No language model of any kind.

  query_info(text, pat, terms)  is the fact query a CLOSED set (exact and complete) or OPEN? CLOSED_SOURCE "rank"
                                (default): the local rule only, a ranking query ("top N ... within a group":
                                pattern b_rank or a rank filter); the fact API's flag (fact_query_info(text) ->
                                {"closed": bool, ...}) is recorded but not used. "api": the API flag when it gives
                                one, else the local rule. Closed only with CLOSED_MIN..CLOSED_MAX terms.
  TierPrior                     P(common / rare / deep / Krillion | accepted) of a set member from its popularity
                                percentile within the set and the set size (fitted on dev answer lists: less
                                popular members sit in higher tiers; small lists are nearly all common)
  apply_closed(m, r, ...)       set-first table: members get P(accepted) = CLOSED_M and the tier prior (history
                                rows in the set keep their tier-model split), the fixed order plans the set first
                                (points6_replan.prio_plan), out-of-set history rows follow (not removed), one safe
                                last try
  ReplanModel                   data/models/points6/replan.json: engine re-planning multipliers (per pattern or
                                pooled), the tier prior and the closed-set constants
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import config as K
import points3_adaptive_core as AC
import points3_rules as PR
import points5_rulefirst as RF
import points6_core as C6
import points6_replan as RP

LOG = logging.getLogger("points6")
REPLAN_PATH = C6.MODEL_DIR / "replan.json"  # data/models/points6 unless POINTS6_MODEL_DIR is set
CLOSED_MIN, CLOSED_MAX = 3, 300
# Principled constants, not fitted (no dev prompt has a ranking query): P(a member is accepted | set right) covers
# name mismatches; P(set wrong) covers parse / table errors; P(member accepted | set wrong) ~ an open-set term.
CLOSED_M, CLOSED_PI, CLOSED_Q = 0.8, 0.1, 0.05
# Which signal makes a query set-first: "rank" = ranking queries only (local_closed); "api" = the fact API's
# general closed flag. The API flag was slightly harmful with adaptive play on pooled dev (points6-facts.md).
CLOSED_SOURCE = "rank"
N_EDGES = (8, 20, 60)  # set-size bins: <= 8, 9-20, 21-60, > 60
U_BINS = 5


# ---------------------------------------------------------------------------------------------- closed or open
def _api_flag(api, text: str) -> bool | None:
    fn = getattr(api, "fact_query_info", None)
    if fn is None:
        return None
    info = C6.safe_call(fn, text, what="query info")
    if isinstance(info, dict):
        for key in ("closed", "closed_set", "is_closed", "exact"):
            if key in info and info[key] is not None:
                return bool(info[key])
        kind = str(info.get("kind", info.get("set", ""))).lower()
        if kind in ("closed", "open"):
            return kind == "closed"
    elif isinstance(info, bool):
        return info
    return None


def local_closed(text: str, pat: str | None) -> bool:
    """Local rule: a ranking query (top N within a group) defines its answer set exactly."""
    if pat == "b_rank":
        return True
    api = C6.facts()
    if api is None:
        return False
    q = C6.safe_call(api.parse_fact, text, what="parse")
    return bool(q) and any(f.get("k") == "rank" for f in q.get("filters", []))


def query_info(text: str, pat: str | None, terms: list) -> dict:
    """{"closed": bool, "source": "api" | "rule" | "none", "n": len(terms), "flag", "api_flag", "api_source"}.
    CLOSED_SOURCE "rank": only the local rule (ranking queries) decides set-first; the API flag is recorded only.
    "api": the API flag decides, the local rule when the API gives none (the earlier behaviour)."""
    n = len(terms)
    api = C6.facts()
    api_flag = None if api is None else _api_flag(api, text)
    api_source = "api" if api_flag is not None else "none"
    flag, source = (api_flag, api_source) if CLOSED_SOURCE == "api" else (None, "none")
    if flag is None and pat is not None:
        flag, source = local_closed(text, pat), "rule"
    closed = bool(flag) and CLOSED_MIN <= n <= CLOSED_MAX
    return dict(closed=closed, source=source if flag is not None else "none", n=n, flag=flag,
                api_flag=api_flag, api_source=api_source)


# ---------------------------------------------------------------------------------------------- tier prior
def popularity_pct(sitelinks: np.ndarray) -> np.ndarray:
    """0 = least popular .. 1 = most popular (mid-rank of ties broken stably)."""
    n = len(sitelinks)
    return (np.argsort(np.argsort(sitelinks, kind="stable"), kind="stable") + 0.5) / max(n, 1)


def size_bin(n: int) -> int:
    return int(np.searchsorted(np.asarray(N_EDGES), n, side="left"))


class TierPrior:
    """P(group 1..4 | accepted, popularity bin, set-size bin), counts smoothed toward the size bin's margin."""

    def __init__(self, table: np.ndarray):
        self.table = np.asarray(table, np.float64)  # (size bins, U_BINS, 4)

    @classmethod
    def fit(cls, sets: list[tuple[np.ndarray, np.ndarray]], alpha: float = 2.0) -> "TierPrior":
        """sets: per answer list (sitelinks of its members, group 1..4 of each)."""
        cnt = np.zeros((len(N_EDGES) + 1, U_BINS, 4))
        for sl, grp in sets:
            if len(sl) < 1:
                continue
            u = np.minimum((popularity_pct(np.asarray(sl, np.float64)) * U_BINS).astype(int), U_BINS - 1)
            b = size_bin(len(sl))
            w = 1.0 / len(sl)  # each list counts once per size bin
            for ui, g in zip(u.tolist(), np.asarray(grp).tolist()):
                cnt[b, ui, int(g) - 1] += w
        marg = cnt.sum(1, keepdims=True) + 1e-3
        marg = marg / marg.sum(2, keepdims=True)
        tab = (cnt + alpha * marg / U_BINS) / (cnt.sum(2, keepdims=True) + alpha / U_BINS)
        return cls(tab)

    def split(self, sitelinks: np.ndarray) -> np.ndarray:
        """(n, 4) tier split for the members of one set."""
        sl = np.asarray(sitelinks, np.float64)
        u = popularity_pct(sl)
        tab = self.table[size_bin(len(sl))]
        centres = (np.arange(U_BINS) + 0.5) / U_BINS
        sp = np.stack([np.interp(u, centres, tab[:, g]) for g in range(4)], 1)  # linear between bin centres
        sp[:, 1] += 1e-6 * (1 - u)  # tie-break: among equal splits, the less popular member first
        sp[:, 0] -= 1e-6 * (1 - u)
        return sp / sp.sum(1, keepdims=True)

    def to_json(self) -> list:
        return np.round(self.table, 5).tolist()


# ---------------------------------------------------------------------------------------------- replan model
class ReplanModel:
    """Multipliers (3, KMAX + 1) per pattern and pooled, which to use, tier prior, closed constants."""

    def __init__(self, d: dict):
        self.d = d
        self.prior = TierPrior(np.asarray(d["tier_prior"])) if d.get("tier_prior") is not None else None

    def mult(self, pat: str | None) -> np.ndarray:
        m = self.d["mult"]
        if self.d.get("use", "pooled") == "pattern" and pat in m:
            return np.asarray(m[pat], np.float64)
        return np.asarray(m["pooled"], np.float64)

    def mult_kind(self, src: str) -> np.ndarray | None:
        """Re-planning factors of a kind-term source ("kind:<tag>"): its entry in mult_kind, else None (a provider
        the kind model was not fitted on is not served; "all" = pooled over the fitted providers)."""
        m = (self.d.get("mult_kind") or {}).get(src.split(":", 1)[-1])
        return None if m is None else np.asarray(m, np.float64)

    @property
    def closed(self) -> np.ndarray:
        return np.asarray(self.d.get("closed", [CLOSED_M, CLOSED_PI, CLOSED_Q]), np.float64)

    def save(self, path: Path = REPLAN_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.d, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = REPLAN_PATH) -> "ReplanModel":
        return cls(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------------------------- set-first table
def plan_fixed(Q: np.ndarray, ok: np.ndarray, tries: int, prio: np.ndarray | None) -> list[int]:
    """The fixed order with a priority class (points6_replan.prio_plan on the initial beliefs), passer first."""
    a = np.clip(Q[:, 1:].sum(1), 1e-6, 1 - 1e-6)
    pr = SimpleNamespace(a=a, e=Q @ AC.UG)
    seq = RP.prio_plan(pr, a, np.zeros(len(a), bool), tries, RF.rule_keep(ok, tries), prio)
    return RF.passer_first(seq, ok, Q)


def apply_closed(m: dict, r: dict, terms: list[tuple], prior: TierPrior, text: str, tries: int,
                 m_acc: float = CLOSED_M) -> dict:
    """Closed-set version of a merged table m (points6_core.merge of history round r and the set's terms).
    Members (engine-only rows and history rows named by a term) get P(accepted) = m_acc; engine-only members get
    the tier prior from their popularity within the set, history members keep their own tier-model split. Rule
    weights apply as before; members failing a literal rule lose the priority. Out-of-set history rows keep their
    Q and follow the set."""
    n0 = int(m["n_hist"])
    src, ei = np.asarray(m["src"]), np.asarray(m["eng_idx"])
    Q = np.asarray(m["Q"], np.float64).copy()
    Qh = np.asarray(r["Q"], np.float64)
    split_t = prior.split(np.array([t[2] for t in terms], np.float64))
    mem = src > 0
    rows = np.flatnonzero(mem)
    for i in rows.tolist():
        if i < n0:
            a = Qh[i, 1:].sum()
            sp = Qh[i, 1:] / a if a > 0 else split_t[ei[i]]
        else:
            sp = split_t[ei[i]]
        Q[i, 0], Q[i, 1:] = 1 - m_acc, m_acc * sp
    ok = np.asarray(m["ok"], bool)
    rs = PR.RuleSet.parse(text)
    if len(rows) and (rs.soft or not ok[rows].all()):
        strs = [m["strings"][i] for i in rows.tolist()]
        Q[rows] = PR.weight(Q[rows], ~ok[rows], rs.soft_factors(strs) if rs.soft else np.ones(len(rows)))
    prio = mem & ok
    seq = plan_fixed(Q, ok, tries, prio)
    return {**m, "Q": Q, "seq": seq, "keep": RF.rule_keep(ok, tries), "prio": prio.astype(np.int8)}
