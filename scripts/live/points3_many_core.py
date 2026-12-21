"""Many-tries guess orderings for points3 (docs/wiki/experiments/target-500.md, section "Many tries").

With a script submitting guesses, a round may allow 15+ tries; the danger is an accepted common or rare answer
early, which ends the round below a deep cut. Orderings here (Q = 5-group probabilities with rules applied,
groups [rejected, common, rare, deep, Krillion]):

  dp     the sequence DP (points3_core.dp_all) under a utility per group (negative common / rare allowed);
  cond   rank by P(deep+ | accepted) = (Q3 + Q4) / P(accepted) among candidates with P(accepted) >= floor;
  odds   rank by log P(deep+) - beta * log P(common or rare);
each followed by `safe` fallback tries (highest P(accepted) not yet used) at the end of the try budget.
Rule fix (points3 only): candidates failing a parsed prompt rule are dropped when at least `tries`
rule-passing candidates remain (before, a x0.02 weight could still put them first in the DP).
"""

from __future__ import annotations

import numpy as np

import points3_core as P3

EPS_LOW = 1e-4
EPS_DEEP = 1e-9


def rule_keep(ok: np.ndarray | None, tries: int) -> np.ndarray | None:
    """Mask of candidates allowed in the sequence (None = all)."""
    if ok is None or ok.all() or int(ok.sum()) < tries:
        return None
    return ok


def _tail(base: list[int], a: np.ndarray, T: int, safe: int, keep: np.ndarray | None) -> list[int]:
    head = list(base[:T - safe]) if safe > 0 else list(base[:T])
    if safe <= 0:
        return head
    used = set(head)
    order = np.argsort(-np.where(keep, a, -1.0) if keep is not None else -a, kind="stable")
    extra = [j for j in order[:len(head) + safe + 5].tolist() if j not in used]
    return head + extra[:safe]


def rank_key(Q: np.ndarray, kind: str, knob: float) -> np.ndarray:
    a = Q[:, 1:].sum(1)
    deep = Q[:, 3:].sum(1)
    if kind == "cond":
        return np.where(a >= knob, deep / np.maximum(a, 1e-12), -1.0)
    if kind == "odds":
        return np.log(deep + EPS_DEEP) - knob * np.log(Q[:, 1] + Q[:, 2] + EPS_LOW)
    raise ValueError(kind)


def ranked_base(Q: np.ndarray, kind: str, knob: float, n: int, keep: np.ndarray | None) -> list[int]:
    key = rank_key(Q, kind, knob)
    if kind == "cond":  # rows under the floor rank after all others, by P(deep+)
        key = np.where(key > -1, key + 2.0, Q[:, 3:].sum(1))
    if keep is not None:
        key = np.where(keep, key, -np.inf)
    n = min(n, len(key))
    top = np.argpartition(-key, n - 1)[:n]
    return top[np.argsort(-key[top], kind="stable")].tolist()


def sequences(Q: np.ndarray, spec: dict, tries_list, keep: np.ndarray | None) -> dict[int, list[int]]:
    """Guess order for every try budget T in tries_list under one config spec.

    spec: {"kind": "dp", "u": utility (5,), "safe": s} or {"kind": "cond"|"odds", "knob": x, "safe": s}."""
    a = Q[:, 1:].sum(1)
    s = int(spec["safe"])
    nmax = max(tries_list)
    out = {}
    if spec["kind"] == "dp":
        aa, e = a, Q @ np.asarray(spec["u"], np.float64)
        if keep is not None:
            aa, e = np.where(keep, a, 0.0), np.where(keep, e, 0.0)
        seqs = P3.dp_all(aa, e, nmax)
        for T in tries_list:
            ss = min(s, T - 1)
            out[T] = _tail(seqs[T - ss], a, T, ss, keep)
        return out
    base = ranked_base(Q, spec["kind"], float(spec["knob"]), nmax, keep)
    for T in tries_list:
        out[T] = _tail(base, a, T, min(s, T - 1), keep)
    return out
