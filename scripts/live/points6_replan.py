"""Play-time re-planning extension for points6 rounds (docs/wiki/experiments/points6-facts.md, "Closed sets and
engine re-planning"). numpy only; loaded by points5_adaptive_play.start_from when a round carries the optional
points6 keys. Old points5 / points6 files have none of them and play exactly as before.

Optional per-round keys (all written by points6_core.adaptive_prep6):
  src6    int8 per row: 0 history, 1 engine only (no source prompts, zero embedding), 2 history row named by a term
  mult6   float (KMAX + 2, KMAX + 1): recalibration factors on the points5 learned update's P(accepted) after
          rejections (counts capped at KMAX); all ones = exactly the old behaviour
            [kE, kH]    engine-only rows after kE rejected engine-only rows and kH rejected history rows
            [KMAX+1, k] history rows (and history rows named by a term) after k rejected engine-only rows
          The learned update keeps its per-row shape (which ranks the engine rows; a constant multiplier in its
          place played worse on dev) but its level for engine-only rows (a median 0.16x after one rejection: an
          artefact of mem 0 and a zero embedding) is corrected to what the dev outcomes show.
  prio6   int8 per row, present for a CLOSED set: 1 = member of the set. Members are planned before every other
          row (DP within the set, the rest after it, one safe last try over all rows) while the set is believed.
  closed6 float [m, pi, q]: P(a member is accepted | set right), prior P(set wrong), P(a member is accepted |
          set wrong). After kS rejected members, P(set right) = (1-pi)(1-m)^kS / ((1-pi)(1-m)^kS + pi(1-q)^kS);
          members' P(accepted) is scaled by (post + (1 - post) q / m), and the set-first priority is dropped once
          post < 0.5 (then everything is ordered by the DP as in points5).
"""

from __future__ import annotations

import time

import numpy as np

import points3_adaptive_core as AC
import points3_adaptive_play as P3AP

KMAX = 3
NO_MULT = np.ones((KMAX + 2, KMAX + 1))


def has_ext(prep: dict) -> bool:
    return "src6" in prep


def closed_post(kS: int, closed: np.ndarray) -> float:
    m, pi, q = (float(x) for x in closed)
    right, wrong = (1 - pi) * (1 - m) ** kS, pi * (1 - q) ** kS
    return right / max(right + wrong, 1e-300)


def make_update(base_upd, src: np.ndarray, mult: np.ndarray, prio: np.ndarray | None, closed: np.ndarray | None):
    """Updater (pr, rej, cand) -> P(accepted) for cand. base_upd = the points5 learned (or other) update."""
    eng = np.asarray(src) == 1
    mult = np.asarray(mult, np.float64)
    mem = None if prio is None else np.asarray(prio, bool)

    def upd(pr, rej, cand):
        if not rej:
            return pr.a[cand]
        n_e = int(eng[rej].sum())
        k_e, k_h = min(n_e, KMAX), min(len(rej) - n_e, KMAX)
        a = np.array(base_upd(pr, rej, cand), np.float64)
        ce = eng[cand]
        a[ce] *= mult[k_e, k_h]
        a[~ce] *= mult[KMAX + 1, k_e]
        if mem is not None:
            k_s = int(mem[rej].sum())
            post = closed_post(k_s, closed)
            cm = mem[cand]
            a[cm] = pr.a[cand][cm] * (post + (1 - post) * float(closed[2]) / max(float(closed[0]), 1e-9))
        return np.clip(a, 1e-6, 1 - 1e-6)
    return upd


def prio_plan(pr, a_now: np.ndarray, used: np.ndarray, tries_left: int, rule_keep: np.ndarray | None,
              prio: np.ndarray | None, safe: int = 1) -> list[int]:
    """AC.plan with a priority class: the DP over the class's rows first, then over the others for the slots left,
    then the safe last try (highest P(accepted) among all rows not yet in the plan). prio None -> AC.plan."""
    if prio is None:
        return AC.plan(pr, a_now, used, tries_left, safe, rule_keep)
    allow = ~used if rule_keep is None else (~used & rule_keep)
    e_now = pr.e * (a_now / pr.a)
    s = min(safe, tries_left - 1)
    slots = tries_left - s
    p1 = allow & prio
    head = AC.dp_seq(np.where(p1, a_now, 0.0), np.where(p1, e_now, 0.0), min(slots, int(p1.sum())))
    if len(head) < slots:
        rest = allow & ~prio
        hs = set(head)
        rest[list(hs)] = False
        head = head + [j for j in AC.dp_seq(np.where(rest, a_now, 0.0), np.where(rest, e_now, 0.0),
                                            slots - len(head)) if j not in hs]
    if s > 0 and allow.any():  # safe tail: never a used row (none allowed -> no tail)
        hs = set(head)
        order = np.argsort(-np.where(allow, a_now, -1.0), kind="stable")
        head = head + [j for j in order[:len(head) + s + 5].tolist() if j not in hs and not used[j]][:s]
    return head


def extend(state: dict, prep: dict) -> dict:
    """Install the points6 updater / planner on a points5 round state (start_from output)."""
    n = len(state["answers"])
    src = np.asarray(prep["src6"], np.int8).ravel()
    if len(src) != n:
        raise ValueError("src6 length differs from the round's rows")
    mult = np.asarray(prep.get("mult6", NO_MULT), np.float64)
    if mult.shape != NO_MULT.shape:
        raise ValueError(f"mult6 must have shape {NO_MULT.shape}")
    prio = np.asarray(prep["prio6"], bool).ravel() if "prio6" in prep else None
    closed = np.asarray(prep.get("closed6", [0.8, 0.1, 0.05]), np.float64).ravel() if prio is not None else None
    if prio is not None and len(prio) != n:
        raise ValueError("prio6 length differs from the round's rows")
    if state["mode"] != "fixed":
        state["upd"] = make_update(state["upd"], src, mult, prio, closed)
    state.update(src6=src, prio6=prio, closed6=closed, next=next_guess)
    return state


def next_guess(state: dict, last_reply) -> str | None:
    """points3_adaptive_play.next_guess with the priority planner (same reply handling and state)."""
    t0 = time.perf_counter()
    if state["done"]:
        return None
    if state["last"] is not None:
        if not P3AP._is_rejection(last_reply):
            state["done"] = True
            return None
        state["used"][state["last"]] = True
        state["rej"].append(state["last"])
    k = len(state["rej"])
    if k >= state["tries"]:
        state["done"] = True
        return None
    pr, used = state["pr"], state["used"]
    if state["mode"] == "fixed":
        seq = [g for g in state["fixed"] if not used[g]]
    else:
        cand = np.flatnonzero(~used)
        a_now = pr.a.copy()
        a_now[cand] = state["upd"](pr, state["rej"], cand)
        prio = state.get("prio6")
        if prio is not None and closed_post(int(prio[state["rej"]].sum()), state["closed6"]) < 0.5:
            prio = None
        left = P3AP.tries_left(state)
        seq = prio_plan(pr, a_now, used, left, P3AP.rule_keep(state, left), prio)
    if not seq:
        state["done"] = True
        return None
    state["last"] = int(seq[0])
    state["ms"].append(1000 * (time.perf_counter() - t0))
    return state["answers"][state["last"]]
