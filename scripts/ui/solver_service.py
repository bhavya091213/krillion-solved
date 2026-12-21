"""The only UI module that touches the solver (points6, as `solve.py --policy points6 --history all`).

SolverService turns the solver's raw round dict (points6_solve.Scorer6.score) into plain rows for the page:
  - rank_daily(prompt)      -> 16 tries in the solver's expected-points order + a re-planning session
  - replan(session, answer) -> the learned re-planner's next try after a rejection (points5_adaptive_play)
  - rank_puffer(prompt, used, order) -> survival list ("safe": P(accepted) first; "rare": rarest among very
                               likely answers), with used answers removed via the project's answer normaliser
All solver calls run under one lock; raw rounds are cached per normalised prompt.

The engine is injected (RealEngine here, a stub in test_ui_service.py) so the conversion logic is testable fast.
No generative language model is used: the engine is the points6 tree / embedding / rule / fact solver.
"""

from __future__ import annotations

import copy
import os
import logging
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LIVE_DIR = Path(__file__).resolve().parents[1] / "live"
LOG = logging.getLogger("ui.solver")

TIER_NAMES = ("rejected", "common", "rare", "deepcut", "krillion")  # columns of the 5-class tier model's Q
DAILY_TRIES = 16
FACT_WARM_PROMPT = "Name a country in Africa"  # any prompt that triggers a fact query
PUFFER_LIST = 12
RARE_MIN_P = 0.7          # "very likely accepted" floor for the Rare ordering
RARE_MIN_COUNT = 5        # below this many sure answers, Rare ranks by expected points instead
RARE_FLOOR_P = 0.2        # long shots below this are left out of that ranking
CACHE_SIZE = 64
MAX_SESSIONS = 200
LOW_SIM = 0.80            # nearest past prompt below this cosine -> say confidence is low
SOURCES = ("history", "fact engine", "both")


def normalise(text: str) -> str:
    """The project's answer normaliser (scripts/live/score_day.norm): lower case, punctuation folded to spaces."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class ServiceError(ValueError):
    """A user-facing problem (unknown session, answer not in the round...)."""


@dataclass(frozen=True)
class Round:
    """One scored prompt, read-only after construction."""
    text: str
    answers: tuple
    Q: np.ndarray           # (n, 5) tier probabilities, TIER_NAMES order
    order: tuple            # indices of the daily tries, solver order
    src: np.ndarray         # 0 history, 1 fact engine, 2 both
    info: dict
    adaptive: dict          # points5/points6 adaptive round data (copied per session)
    seconds: float


class RealEngine:
    """points6 Scorer (history 'all', as solve.py's default) plus the points5 adaptive re-planner."""

    def __init__(self) -> None:
        if str(LIVE_DIR) not in sys.path:
            sys.path.insert(0, str(LIVE_DIR))
        # hand-typed questions benefit from the wider kind lookup ("type of noodle") and the kind index
        # (Wikipedia categories, medical lists; models data/models/points6_kinds3). The evaluated solve.py
        # path keeps both off: no gain on days 101-156 under adaptive play (points6-facts.md)
        os.environ.setdefault("KRILLION_FACT_KINDS", "1")
        os.environ.setdefault("POINTS6_KIND_TERMS", "1")
        import points5_adaptive_play as AP5
        import points5_rulefirst as RF
        from points6_solve import Scorer6
        self._ap5 = AP5
        self.upts = np.asarray(RF.UPTS, np.float64)
        self.scorer = Scorer6(history="all", encoder="auto")
        self.scorer.warm()
        self._warm_facts()
        self.note = self.scorer.why

    def _warm_facts(self) -> None:
        """The first fact query loads the Wikidata index (about 10 s); pay that at start-up, not in a round."""
        try:
            self.scorer.score(FACT_WARM_PROMPT, DAILY_TRIES, 0)
        except Exception as exc:  # the page still works without facts; report and carry on
            print(f"fact warm-up failed: {exc}", file=sys.stderr)

    def score(self, text: str) -> dict:
        r = self.scorer.score(text, DAILY_TRIES, 0)
        return {**r, "neighbours": self._neighbours(text)}

    def _neighbours(self, text: str, k: int = 3) -> list[dict]:
        s = self.scorer
        nb, sims = s.fh.neighbours(s.pemb, s.embed(text), [], k)
        texts = s.pack["texts"]
        return [dict(text=str(texts[int(i)]), similarity=round(float(x), 3)) for i, x in zip(nb[:k], sims[:k])]

    def start(self, prep: dict) -> dict:
        return self._ap5.start_from(prep)

    def first(self, state: dict) -> str | None:
        return self._ap5.next_guess(state, None)

    def reject(self, state: dict, index: int) -> str | None:
        """Mark row `index` as the rejected guess and ask the re-planner for the next one."""
        state["last"] = int(index)
        return self._ap5.next_guess(state, "rejected")


def _prompt_info(raw: dict) -> dict:
    facts = raw.get("facts") or {}
    nbs = list(raw.get("neighbours") or [])
    best = max((n["similarity"] for n in nbs), default=0.0)
    if best >= 0.95:
        conf = "high: a near-identical prompt is in the history"
    elif best >= LOW_SIM:
        conf = "medium: similar past prompts exist"
    else:
        conf = "low: no close past prompt, the history candidates are a guess"
    return dict(rules=[str(r) for r in (raw.get("rules") or [])], n_rule_pass=int(raw.get("n_pass") or 0),
                fact_query=facts.get("pattern"), fact_terms=int(facts.get("n_terms") or 0),
                fact_culled=int(facts.get("n_fact_fail") or 0), fact_note=facts.get("fallback"),
                closed_set=bool(facts.get("closed", False)), neighbours=nbs, confidence=conf,
                n_candidates=int(raw.get("n_candidates") or len(raw.get("answers") or [])))


def to_round(raw: dict, seconds: float) -> Round:
    answers = tuple(str(a) for a in raw["answers"])
    Q = np.asarray(raw["Q"], np.float64)
    if Q.shape != (len(answers), len(TIER_NAMES)):
        raise ValueError(f"solver returned Q of shape {Q.shape} for {len(answers)} answers")
    src = np.asarray(raw.get("src", np.zeros(len(answers))), np.int8)
    order = tuple(int(j) for j in raw["order"])
    return Round(text=str(raw["text"]), answers=answers, Q=Q, order=order, src=src, info=_prompt_info(raw),
                 adaptive=raw["adaptive"], seconds=round(seconds, 3))


def row(rnd: Round, j: int, upts: np.ndarray) -> dict:
    q = rnd.Q[j]
    p_acc = float(q[1:].sum())
    return dict(answer=rnd.answers[j], p_accept=round(p_acc, 4), expected_points=round(float(q @ upts), 2),
                points_if_accepted=round(float(q[1:] @ upts[1:]) / p_acc, 1) if p_acc > 0 else 0.0,
                tier_probs={t: round(float(x), 4) for t, x in zip(TIER_NAMES, q)},
                source=SOURCES[int(rnd.src[j])] if 0 <= int(rnd.src[j]) < 3 else "history")


def puffer_order(rnd: Round, upts: np.ndarray, used: frozenset, order: str, n: int = PUFFER_LIST) -> list[int]:
    """Row indices for Puffer Party. safe: P(accepted) descending. rare: among answers with P(accepted) >=
    RARE_MIN_P, points if accepted descending; when fewer than RARE_MIN_COUNT clear it, expected points descending."""
    if order not in ("safe", "rare"):
        raise ServiceError("order must be 'safe' or 'rare'")
    p_acc = rnd.Q[:, 1:].sum(axis=1)
    live = np.array([normalise(a) not in used for a in rnd.answers], bool)
    idx = np.flatnonzero(live)
    by_p = idx[np.argsort(-p_acc[idx], kind="stable")]
    if order == "safe":
        return by_p[:n].tolist()
    pool = by_p[p_acc[by_p] >= RARE_MIN_P]
    if len(pool) >= RARE_MIN_COUNT:
        gain = (rnd.Q[pool, 1:] @ upts[1:]) / np.maximum(p_acc[pool], 1e-9)
        return pool[np.argsort(-gain, kind="stable")][:n].tolist()
    # too few sure answers: rank by expected points (P(accepted) x rarity) so common answers do not lead,
    # dropping long shots below RARE_FLOOR_P unless that would leave fewer than RARE_MIN_COUNT
    pool = by_p[p_acc[by_p] >= RARE_FLOOR_P]
    if len(pool) < RARE_MIN_COUNT:
        pool = by_p[:RARE_MIN_COUNT]
    expected = rnd.Q[pool, 1:] @ upts[1:]
    return pool[np.argsort(-expected, kind="stable")][:n].tolist()


class SolverService:
    def __init__(self, engine) -> None:
        self.engine = engine
        self.upts = np.asarray(engine.upts, np.float64)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, Round] = OrderedDict()
        self._sessions: OrderedDict[str, dict] = OrderedDict()

    # -- scoring -------------------------------------------------------------------------------------------
    def _round(self, text: str) -> tuple[Round, bool]:
        key = " ".join(text.casefold().split())
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit, True
            t0 = time.perf_counter()
            rnd = to_round(self.engine.score(text), time.perf_counter() - t0)
            self._cache[key] = rnd
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            return rnd, False

    def rank_daily(self, text: str) -> dict:
        t0 = time.perf_counter()
        rnd, cached = self._round(text)
        rows = [row(rnd, j, self.upts) for j in rnd.order[:DAILY_TRIES]]
        sid = self._new_session(rnd)
        return dict(session=sid, prompt=rnd.text, rows=rows, info=rnd.info, cached=cached,
                    solver_seconds=rnd.seconds, ms=round(1000 * (time.perf_counter() - t0), 1))

    def rank_puffer(self, text: str, used: list[str], order: str = "safe") -> dict:
        t0 = time.perf_counter()
        rnd, cached = self._round(text)
        used_keys = frozenset(normalise(u) for u in used if normalise(u))
        idx = puffer_order(rnd, self.upts, used_keys, order)
        return dict(prompt=rnd.text, order=order, rows=[row(rnd, j, self.upts) for j in idx], info=rnd.info,
                    n_used=len(used_keys), cached=cached, solver_seconds=rnd.seconds,
                    ms=round(1000 * (time.perf_counter() - t0), 1))

    # -- daily re-planning -----------------------------------------------------------------------------------
    def _new_session(self, rnd: Round) -> str:
        with self._lock:
            state = self.engine.start(copy.deepcopy(rnd.adaptive))
            first = self.engine.first(state)
            sid = uuid.uuid4().hex
            self._sessions[sid] = dict(round=rnd, state=state, rejected=(), pending=first, done=first is None)
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
            return sid

    def replan(self, sid: str, rejected: str) -> dict:
        t0 = time.perf_counter()
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                raise ServiceError("unknown or expired session: rank the prompt again")
            rnd, state = sess["round"], sess["state"]
            if sess["done"]:
                raise ServiceError("this round has no tries left")
            names = list(state["answers"])
            key = normalise(rejected)
            match = [a for a in names if normalise(a) == key] if key else []
            if not match:
                raise ServiceError("that answer is not one of this round's candidates")
            rejected = match[0]
            if rejected in sess["rejected"]:
                raise ServiceError("that answer was already marked rejected")
            nxt = self.engine.reject(state, names.index(rejected))
            done = nxt is None
            rej = sess["rejected"] + (rejected,)
            self._sessions[sid] = {**sess, "rejected": rej, "pending": nxt, "done": done}
        return dict(session=sid, rejected=list(rej), next=self._row_for(rnd, nxt), done=done,
                    rest=self._rest(rnd, rej, nxt), ms=round(1000 * (time.perf_counter() - t0), 1))

    def _row_for(self, rnd: Round, answer: str | None) -> dict | None:
        if answer is None:
            return None
        try:
            return row(rnd, rnd.answers.index(answer), self.upts)
        except ValueError:
            return dict(answer=answer, p_accept=None, expected_points=None, tier_probs={}, source="re-planner")

    def _rest(self, rnd: Round, rejected: tuple, nxt: str | None) -> list[dict]:
        """The original order after the re-planner's next try, minus rejected answers (only the NEXT try is
        re-planned; the rest is shown in its original order)."""
        skip = set(rejected) | ({nxt} if nxt else set())
        tries_left = DAILY_TRIES - len(rejected) - (1 if nxt else 0)
        rest = [j for j in rnd.order if rnd.answers[j] not in skip]
        return [row(rnd, j, self.upts) for j in rest[:max(tries_left, 0)]]
