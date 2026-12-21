"""points3 policy: points2 with a target utility aimed at game totals of 500+ (docs/wiki/experiments/target-500.md).

Same candidates, 5-class tier model (data/models/points2/multi5.txt) and prompt rules as points2. Orderings
(chosen with solve.py's `--utility`, which points3 reinterprets):
  points / target500 (default)  the sequence DP under the target utility 0 / 8 / 35 / 85 / 100 per tier group
                                [rejected, common, rare, deep, Krillion] instead of the game points
                                0 / 26.1 / 60 / 85 / 100;
  many                          the DP under the game points utility (as points2), recommended for 15+ tries:
                                in the many-tries study no deep-cut-first ordering beat it at any budget.
Both keep the last try as the safe highest-P(accepted) fallback (with 6+ tries), as in points2, and both apply
the rule fix: candidates failing a parsed prompt rule are left out of the guess list when at least `tries`
rule-passing candidates exist (before, their x0.02 weight could still put them first).

Measured gains over points2 are within noise; see the wiki page before relying on it.

    python scripts/live/solve.py --prompts <file>.json --policy points3 [--tries 6] [--utility many]
"""

from __future__ import annotations

import numpy as np

import points3_many_core as M
import score_policy as SP
from points2_policy import Points2Policy

TARGET_UTILITY = np.array([0.0, 8.0, 35.0, 85.0, 100.0])
ORDERINGS = {"points": TARGET_UTILITY, "target500": TARGET_UTILITY,
             "many": SP.group_utility(SP.UTILITIES["points"])}
SAFE_TRIES = 1
SAFE_MIN_TRIES = 6


class Points3Policy(Points2Policy):
    def guesses(self, text: str, utility: str = "points", tries: int = 6, top: int = 10) -> dict:
        """`utility` selects the ordering: points / target500 (default) or many (see module docstring)."""
        import points2_rules as R
        if utility not in ORDERINGS:
            raise ValueError(f"points3 --utility must be one of {sorted(ORDERINGS)}, got {utility!r}")
        u = ORDERINGS[utility]
        r = self.probabilities(text)
        rules = R.parse(text)
        P, ok = self.apply_rules(r["P"], r["answers"], rules)  # rule factor already applied to P
        n_safe = SAFE_TRIES if tries >= SAFE_MIN_TRIES else 0
        keep = M.rule_keep(np.asarray(ok, bool), tries)
        seq = M.sequences(P, dict(kind="dp", u=u, safe=n_safe), [tries], keep)[tries]
        e = P @ u
        if keep is not None:
            e = np.where(keep, e, -np.inf)
        extra = [j for j in np.argsort(-e, kind="stable")[:top + tries].tolist() if j not in seq]
        order = (seq + extra)[:max(top, len(seq))]
        expected = SP.expected_points(P, SP.group_utility(SP.UTILITIES["points"]), seq)
        return dict(r, P=P, order=order, expected=expected, utility=f"points3-{utility}", tries=tries,
                    rules=[x.describe() for x in rules], n_rule_fail=int((~np.asarray(ok, bool)).sum()),
                    n_rule_dropped=0 if keep is None else int((~keep).sum()))
