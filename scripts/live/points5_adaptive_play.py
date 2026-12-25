"""Play-time adaptive guessing for points5 rounds (same API as points3_adaptive_play; used by play.py --adaptive).

The per-round data comes from points5_rulefirst.adaptive_prep (solve.py --policy points5 writes it to
<name>.points5.adaptive.npz with points3_adaptive_play.dump). Differences from points3_adaptive_play:
  - 'learned' uses the points5 update model data/models/<points5 | points5_all>/upd_all.txt (by the round's
    `history`), not the points3 one;
  - the first guess is always the stored fixed order's first guess, and 'fixed' replays the stored fixed order
    exactly (solve.py's guesses file);
  - default mode: the one stored in the file ('learned').
Everything else (state, rule fix, re-planning, reply handling) is points3_adaptive_play.next_guess.

    preps = load(path); st = start_from(preps["p1"]); g = next_guess(st, None); g = next_guess(st, "rejected")
"""

from __future__ import annotations

import time

import numpy as np

import config as K
import points3_adaptive_core as AC
import points3_adaptive_play as P3AP

MODEL_DIRS = {"dev": K.ROOT / "data" / "models" / "points5", "all": K.ROOT / "data" / "models" / "points5_all"}
_BOOSTERS: dict = {}

load = P3AP.load
dump = P3AP.dump


def is_points5(preps: dict) -> bool:
    return bool(preps) and all(str(p.get("kind", "")) == "points5" for p in preps.values())


def booster(history: str):
    if history not in _BOOSTERS:
        import lightgbm as lgb
        _BOOSTERS[history] = lgb.Booster(model_file=str(MODEL_DIRS[history] / "upd_all.txt"))
    return _BOOSTERS[history]


def start_from(prep: dict, mode: str | None = None) -> dict:
    """Round state from adaptive_prep() output (numpy + LightGBM only; no pack, encoder or GPU)."""
    mode = mode or str(prep.get("mode", "learned"))
    if mode not in ("learned", "src", "fixed"):
        raise ValueError(f"mode must be learned / src / fixed, got {mode!r}")
    if str(prep.get("kind", "")) != "points5":
        raise ValueError("not a points5 round")
    Q, tries = np.asarray(prep["Q"], np.float64), int(prep["tries"])
    n = len(Q)
    answers = list(prep["answers"])
    if n == 0 or len(answers) != n:
        raise ValueError("empty or inconsistent round data")
    pr = AC.Prompt(Q, np.ones(n, bool), np.full(n, -1, np.int8), np.asarray(prep["mem"], np.uint64),
                   prep["emb"], prep["nbs"])
    pr.ok = np.asarray(prep["ok"], bool)  # Q already carries the rule weights; do not apply them twice
    history = str(prep.get("history", "all"))
    upd = {"learned": lambda: AC.make_learned(booster(history)),
           "src": lambda: AC.make_source_factor(P3AP.src_factor(tries)), "fixed": lambda: AC.upd_identity}[mode]()
    rk = pr.ok if (not pr.ok.all() and int(pr.ok.sum()) >= tries) else None
    fixed = [int(j) for j in np.asarray(prep["fixed"]).ravel().tolist()]
    first = int(prep.get("first", fixed[0] if fixed else -1))
    if not 0 <= first < n or any(not 0 <= j < n for j in fixed):
        raise ValueError("fixed order out of range")
    state = dict(pr=pr, upd=upd, mode=mode, tries=tries, rk=rk, used=np.zeros(n, bool), rej=[], last=None,
                 answers=answers, fixed=fixed, first=first, done=False, ms=[])
    if "src6" in prep:  # optional points6 keys (engine re-planning, closed sets); absent in older files
        import points6_replan
        points6_replan.extend(state, prep)
    return state


def next_guess(state: dict, last_reply) -> str | None:
    """As points3_adaptive_play.next_guess; the first guess is the fixed order's first guess, unless the clock
    (state["fit"]) leaves fewer tries than that order was made for: then it is planned for those."""
    cut = state["mode"] != "fixed" and P3AP.tries_left(state) < state["tries"]
    if not state["done"] and state["last"] is None and not state["rej"] and not cut:
        t0 = time.perf_counter()
        state["last"] = state["first"]
        state["ms"].append(1000 * (time.perf_counter() - t0))
        return state["answers"][state["first"]]
    return state.get("next", P3AP.next_guess)(state, last_reply)
