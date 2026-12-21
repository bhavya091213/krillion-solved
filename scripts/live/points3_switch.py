"""Per-prompt ordering switch for points3 (docs/wiki/experiments/target-500.md, "Rule-first pipeline").

Two orderings of the same (rule-culled) candidates, both with the safe highest-P(accepted) last try:
  ep  the sequence DP under the game points utility per tier group [rejected, common, rare, deep, Krillion]
      0 / 26.1 / 60 / 85 / 100 (points2's order);
  df  deep-first: the DP under 0 / 0 / 0 / 85 / 100 (an accepted common or rare answer is worth nothing).
The switch plays df when a label-free play-time signal is at or above a threshold (fitted by cross-fitting
over dev folds in points3_rfrep.py). Signals (Q = 5-group probabilities after rules, a = P(accepted)):
  p_any    the model's P(at least one accepted) over the ep sequence of `tries` guesses, 1 - prod(1 - a)
  sum_a    sum of a over the `tries` most likely accepted candidates
  literal  1 if a rule the game applies literally fired (hard cull), else 0
  log_n    log10 of the candidates left after the cull (10,000 cap when no rule)
  deep_gain  the model's P(round ends deep+) under df minus under ep
"""

from __future__ import annotations

import math

import numpy as np

import points3_many_core as M
import score_policy as SP

UTIL = {"ep": SP.group_utility(SP.UTILITIES["points"]), "df": np.array([0.0, 0.0, 0.0, 85.0, 100.0])}
SIGNALS = ("p_any", "sum_a", "literal", "log_n", "deep_gain")
SAFE = 1


def sequences(Q: np.ndarray, tries_list, keep: np.ndarray | None, safe: int = SAFE) -> dict[str, dict[int, list[int]]]:
    """{ordering: {tries: guess rows}} for both orderings."""
    return {k: M.sequences(Q, dict(kind="dp", u=u, safe=safe if max(tries_list) >= 6 else 0), tries_list, keep)
            for k, u in UTIL.items()}


def ends(Q: np.ndarray, seq: list[int]) -> np.ndarray:
    """Model estimate of P(round ends in each group) over `seq` (independence); index 0 = nothing accepted."""
    out, alive = np.zeros(5), 1.0
    for i in seq:
        out[1:] += alive * Q[i, 1:]
        alive *= 1.0 - Q[i, 1:].sum()
    out[0] = alive
    return out


def signals(Q: np.ndarray, seqs: dict[str, list[int]], tries: int, keep: np.ndarray | None,
            literal: bool, n_cand: int) -> dict[str, float]:
    a = Q[:, 1:].sum(1)
    if keep is not None:
        a = np.where(keep, a, 0.0)
    top = np.partition(a, len(a) - tries)[-tries:] if len(a) > tries else a
    e_ep, e_df = ends(Q, seqs["ep"][:tries]), ends(Q, seqs["df"][:tries])
    return dict(p_any=float(1.0 - e_ep[0]), sum_a=float(top.sum()), literal=float(literal),
                log_n=math.log10(max(n_cand, 1)), deep_gain=float(e_df[3:].sum() - e_ep[3:].sum()))


def choose(sig: dict[str, float], rule: tuple[str, float] | None) -> str:
    """'df' when sig[name] >= threshold, else 'ep'. rule None -> 'ep'."""
    if rule is None:
        return "ep"
    name, thr = rule
    return "df" if sig[name] >= thr else "ep"
