"""points2 policy: the points policy plus prompt rules checked in code and a safe last try.

Same candidates, features and 5-class flat tier model as the points policy (refit as
data/models/points2/multi5.txt; identical training rows). Two changes, both kept because they helped
beyond noise in the fold-honest ablation (docs/wiki/experiments/score-policy.md, "Improving the points
policy"):
  1. rules: letter / pattern conditions parsed from the prompt (points2_rules.py); a candidate that fails
     one keeps 2% of its acceptance and tier probabilities (the rest moves to rejected).
  2. safe fallback: with 6 or more tries, the first tries-1 guesses are the expected-points DP sequence and
     the last guess is the highest-P(accepted) candidate not already used, whatever its tier.

    python scripts/live/solve.py --prompts <file>.json --policy points2
    python scripts/live/score_policy.py --day 157 --policy points2
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np

import points_features as PF
import points2_model as P2
import points2_rules as R
import score_policy as SP
from points2_eval import RULE_FACTOR, dp

FALLBACK_MIN_TRIES = 6


class Points2Policy(SP.PointsPolicy):
    def __init__(self, solver):
        path = P2.MODEL_DIR / "multi5.txt"
        if not path.exists():
            raise SystemExit(f"{path} missing: run python scripts/live/points2_fit.py --final multi5")
        self.S = solver
        self.tiers = PF.load_tiers(solver.pack)
        self.models, self.s2, self.use_ranker = {"flat": lgb.Booster(model_file=str(path))}, None, False
        meta = P2.MODEL_DIR / "meta.json"
        self.meta = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}

    @staticmethod
    def apply_rules(P: np.ndarray, answers: list[str], rules: list) -> tuple[np.ndarray, np.ndarray]:
        ok = np.array([R.check(rules, a) for a in answers]) if rules else np.ones(len(answers), bool)
        f = np.where(ok, 1.0, RULE_FACTOR)
        Q = P.copy()
        Q[:, 1:] *= f[:, None]
        Q[:, 0] = 1 - Q[:, 1:].sum(1)
        return Q, ok

    def guesses(self, text: str, utility: str = "points", tries: int = 6, top: int = 10) -> dict:
        r = self.probabilities(text)
        rules = R.parse(text)
        P, ok = self.apply_rules(r["P"], r["answers"], rules)
        ug = SP.group_utility(SP.UTILITIES[utility])
        a, e = P[:, 1:].sum(1), P @ ug
        k = 1 if tries >= FALLBACK_MIN_TRIES else 0
        seq = dp(a, e, tries - k)
        if k:
            seq += [j for j in np.argsort(-a, kind="stable")[:tries + 1].tolist() if j not in seq][:k]
        extra = [j for j in np.argsort(-e, kind="stable")[:top + tries].tolist() if j not in seq]
        order = (seq + extra)[:max(top, len(seq))]
        expected = SP.expected_points(P, SP.group_utility(SP.UTILITIES["points"]), seq)
        return dict(r, P=P, order=order, expected=expected, utility=utility, tries=tries,
                    rules=[x.describe() for x in rules], n_rule_fail=int((~ok).sum()))
