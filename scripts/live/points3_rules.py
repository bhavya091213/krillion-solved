"""Rule-first candidate cull for points3 (docs/wiki/experiments/target-500.md, "Rule-first pipeline").

Imports the spelling-and-sound rule engine from its current location, scripts/experiments/wordrules/
(rules.py + phon.py; docs/wiki/experiments/word-rules.md). The folder is appended to the END of sys.path, so
same-named live modules (scripts/live/candidates.py) keep precedence; only `rules` and `phon` resolve there.

    rs = RuleSet.parse(text)                       # hard (kinds the game applies literally) + soft (sound) rules
    order, fail = cull_order(rs.hard_ok(strings), score, cap, min_pass)
        order: candidate indices to keep (rule-passing first, by `score`), at most `cap`
        fail : True where a kept candidate fails a hard rule (only when fewer than `min_pass` pass)
    f = rs.soft_factors(strings)                   # 1.0, or SOFT_FACTOR = 0.1 for a failed soft rule

Applied BEFORE tier scoring and the candidate cap, so the cap is filled with rule-passing terms. If fewer than
`min_pass` candidates pass the hard rules, the failing ones are kept after the passing ones (graceful fallback)
and are down-weighted x0.02 (FAIL_FACTOR, as points2) and dropped from the guess list by the rule fix when at
least `tries` passing candidates exist.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_WR = Path(__file__).resolve().parents[1] / "experiments" / "wordrules"
if str(_WR) not in sys.path:
    sys.path.append(str(_WR))
import rules as WR  # noqa: E402  (scripts/experiments/wordrules/rules.py)
import rules_letters as RL  # noqa: E402  (scripts/live: letter-count rules, all applied literally)

SOFT_FACTOR = 0.1   # lenient sound rules (syllables, rhyme, end sound, silence): keep 10% of the probability
FAIL_FACTOR = 0.02  # hard-rule failers kept only in the fallback (same factor as points2)
MIN_PASS = 50       # fewer rule-passing candidates than this: keep failers after the passers
# spelling core of soft rules that the game does apply literally ("silent B" words contain a B)
CORE = {"silent": lambda r: [WR.Rule("contain", r.values)], "silent_start": lambda r: [WR.Rule("start", r.values)]}


def _hard(term: str, rule) -> bool:
    if isinstance(rule, RL.LetterRule):
        return rule.ok(WR.letters(WR.fold(term)))
    return WR.satisfies(term, rule)


@dataclass(frozen=True)
class RuleSet:
    hard: tuple
    soft: tuple

    @staticmethod
    def parse(text: str) -> "RuleSet":
        extra, rest = RL.parse(text)
        rules = WR.parse_rules(rest)
        hard = [r for r in rules if r.kind in WR.LITERAL]
        soft = [r for r in rules if r.kind not in WR.LITERAL]
        for r in soft:
            hard += CORE.get(r.kind, lambda _: [])(r)
        hard += extra
        return RuleSet(tuple(dict.fromkeys(hard)), tuple(soft))

    @property
    def literal(self) -> bool:
        """A rule the game applies literally fired (hard cull active)."""
        return bool(self.hard)

    @property
    def any(self) -> bool:
        return bool(self.hard or self.soft)

    def describe(self) -> list[str]:
        return [r.describe() for r in self.hard] + [f"{r.describe()} (soft)" for r in self.soft]

    def hard_ok(self, strings: list[str]) -> np.ndarray:
        if not self.hard:
            return np.ones(len(strings), bool)
        return np.array([all(_hard(s, r) for r in self.hard) for s in strings], bool)

    def soft_factors(self, strings: list[str]) -> np.ndarray:
        if not self.soft:
            return np.ones(len(strings))
        return np.array([1.0 if all(WR.satisfies(s, r) for r in self.soft) else SOFT_FACTOR for s in strings])


def cull_order(ok: np.ndarray, score: np.ndarray, cap: int, min_pass: int = MIN_PASS) -> tuple[np.ndarray, np.ndarray]:
    """Indices to keep (passers by descending score, then failers if fewer than min_pass pass), capped.

    Returns (order, fail) with fail[k] = True when order[k] fails a hard rule."""
    ok = np.asarray(ok, bool)
    score = np.asarray(score)
    pas = np.flatnonzero(ok)
    pas = pas[np.argsort(-score[pas], kind="stable")]
    if len(pas) >= min_pass:
        order = pas[:cap]
    else:
        bad = np.flatnonzero(~ok)
        bad = bad[np.argsort(-score[bad], kind="stable")]
        order = np.r_[pas, bad][:cap].astype(np.int64)
    return order, ~ok[order]


def weight(P: np.ndarray, fail: np.ndarray, soft: np.ndarray) -> np.ndarray:
    """Apply the fallback factor to hard failers and the soft factor; rejected = 1 - accepted."""
    f = np.where(fail, FAIL_FACTOR, 1.0) * soft
    if np.all(f == 1.0):
        return P.astype(np.float64)
    Q = P.astype(np.float64).copy()
    Q[:, 1:] *= f[:, None]
    Q[:, 0] = 1 - Q[:, 1:].sum(1)
    return Q
