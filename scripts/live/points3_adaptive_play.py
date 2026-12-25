"""Adaptive guessing at play time: one guess per call, re-planned after every rejection (no language model).

Usage with the points3 policy's output r = Points3Policy.guesses(text, utility="many", tries=T):

    import points3_adaptive_play as AP
    st = AP.start(r, pack=policy.S.pack, emb=policy.S.emb, tries=T, mode="src")   # or "learned" / "fixed"
    g = AP.next_guess(st, None)              # first guess (identical to the fixed order's first guess)
    while g is not None:
        reply = submit(g)                    # 'rejected', or the accepted tier name / index (ends the round)
        g = AP.next_guess(st, reply)

Only accept / reject of our own guesses enters the state; nothing about the prompt's list is used.
Modes: 'learned' (the LightGBM update model upd_all.txt trained on all dev histories), 'src' (hand-built source
down-weight with factor SRC_FACTOR), 'fixed' (no update, no re-plan: the points3 order).
See docs/wiki/experiments/adaptive-guessing.md for the measured effect.
"""

from __future__ import annotations

import time

import numpy as np

import config as K
import points3_adaptive_core as AC

MODEL = K.LIVE / "points3" / "adaptive" / "upd_all.txt"
N_E, N_A = 220, 40  # kept candidates, as in points3_adaptive_data.py
SRC_FACTOR = 0.3  # chosen by cross-fitting at 16 and 30 tries (every fold); 0.15-0.7 tie at 10 tries
SRC_FACTOR_FEW = 0.7  # chosen at 6 tries (0.3 loses there)
_BOOSTER: dict = {}


def src_factor(tries: int) -> float:
    return SRC_FACTOR_FEW if tries <= 7 else SRC_FACTOR


def _booster():
    if "b" not in _BOOSTER:
        import lightgbm as lgb
        _BOOSTER["b"] = lgb.Booster(model_file=str(MODEL))
    return _BOOSTER["b"]


def _keep_rows(P: np.ndarray, keep: np.ndarray | None, must=()) -> np.ndarray:
    a, e = P[:, 1:].sum(1), P @ AC.UG
    if keep is not None:
        a, e = np.where(keep, a, -1), np.where(keep, e, -1)
    top_e = np.argsort(-e, kind="stable")[:N_E]
    s = set(top_e.tolist())
    top_a = [j for j in np.argsort(-a, kind="stable")[:N_E + N_A].tolist() if j not in s][:N_A]
    s |= set(top_a)
    # the policy's own fixed order always stays available: the DP can prefer low-e / low-P(acc) deep candidates
    # outside the top 220 by e (prompts with many near-tied deep candidates), and without them the first adaptive
    # guess would differ from the fixed order's first guess
    extra = [int(j) for j in must if int(j) not in s]
    rows = np.r_[top_e, np.array(top_a, np.int64), np.array(extra, np.int64)]
    return rows[np.argsort(-e[rows], kind="stable")]


def _membership(pack, neighbours, norms) -> np.ndarray:
    mem = np.zeros(len(norms), np.uint64)
    for k, q in enumerate(np.asarray(neighbours)[:AC.NB].tolist()):
        pn = pack["p_norm"][pack["p_ptr"][q]:pack["p_ptr"][q + 1]]
        pos = np.searchsorted(pn, norms)
        hit = (pos < len(pn)) & (pn[np.minimum(pos, len(pn) - 1)] == norms)
        mem |= np.where(hit, np.uint64(1) << np.uint64(k), np.uint64(0))
    return mem


def prepare(r: dict, pack, emb, tries: int) -> dict:
    """Serialisable round data (plain arrays) from points3 guesses() output r (needs P, norms, answers,
    neighbours, neighbour_sims, fail). emb: answer-string embedding matrix (bge-small, indexed by string id)."""
    P = np.asarray(r["P"], np.float64)
    ok = ~np.asarray(r["fail"], bool)
    keep = ok if (not ok.all() and int(ok.sum()) >= tries) else None
    rows = _keep_rows(P, keep, r.get("order", ()))
    norms = np.asarray(r["norms"])[rows].astype(np.int64)
    v = np.asarray(emb[pack["rep"][norms]], np.float32)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return dict(Q=P[rows], ok=ok[rows], mem=_membership(pack, r["neighbours"], norms), emb=v.astype(np.float16),
                nbs=np.asarray(r["neighbour_sims"], np.float32)[:AC.NB], tries=int(tries),
                answers=[r["answers"][i] for i in rows.tolist()])


def start(r: dict, pack, emb, tries: int, mode: str = "src") -> dict:
    return start_from(prepare(r, pack, emb, tries), mode)


def start_from(prep: dict, mode: str = "src") -> dict:
    """Round state from prepare() output (no pack, GPU or solver needed: usable inside play.py)."""
    if mode not in ("learned", "src", "fixed"):
        raise ValueError(f"mode must be learned / src / fixed, got {mode!r}")
    Q, tries = np.asarray(prep["Q"], np.float64), int(prep["tries"])
    n = len(Q)
    pr = AC.Prompt(Q, np.ones(n, bool), np.full(n, -1, np.int8), np.asarray(prep["mem"], np.uint64),
                   prep["emb"], prep["nbs"])
    pr.ok = np.asarray(prep["ok"], bool)  # Q already carries the rule weights; do not apply them twice
    upd = {"learned": lambda: AC.make_learned(_booster()), "src": lambda: AC.make_source_factor(src_factor(tries)),
           "fixed": lambda: AC.upd_identity}[mode]()
    rk = pr.ok if (not pr.ok.all() and int(pr.ok.sum()) >= tries) else None
    fixed_seq = AC.plan(pr, pr.a, np.zeros(n, bool), tries, 1, rk) if mode == "fixed" else None
    return dict(pr=pr, upd=upd, mode=mode, tries=tries, rk=rk, used=np.zeros(n, bool), rej=[], last=None,
                answers=list(prep["answers"]), fixed=fixed_seq, done=False, ms=[])


def dump(preps: dict, path) -> None:
    """Save prepare() outputs keyed by round id (e.g. 'p1') to one .npz for play time."""
    arrs = {}
    for rid, pp in preps.items():
        for k, v in pp.items():
            arrs[f"{rid}|{k}"] = np.array(v) if k != "answers" else np.array(v, dtype=str)
    np.savez(path, **arrs)


def load(path) -> dict:
    z = np.load(path, allow_pickle=False)
    out: dict = {}
    for key in z.files:
        rid, k = key.split("|", 1)
        v = z[key]
        out.setdefault(rid, {})[k] = v.tolist() if k == "answers" else (int(v) if k == "tries" else v)
    return out


def tries_left(state: dict) -> int:
    """Tries to plan for: the budget not yet used, or fewer when the caller says fewer still fit in the round.

    state["fit"] (optional, set by play.py before each call) is how many more tries the clock allows. It only ever
    shrinks the plan, and never below one: while the round is open, one more try costs nothing."""
    left, fit = state["tries"] - len(state["rej"]), state.get("fit")
    return left if fit is None else min(left, max(1, int(fit)))


def rule_keep(state: dict, left: int) -> np.ndarray | None:
    """The rows a plan may use (None = all): the round's own rule mask. A plan cut short by the clock may have
    enough rule-passing rows left where the full budget had not."""
    if state["rk"] is not None or left >= state["tries"] - len(state["rej"]):
        return state["rk"]
    ok = state["pr"].ok
    return ok if (not ok.all() and int((ok & ~state["used"]).sum()) >= left) else None


def next_guess(state: dict, last_reply) -> str | None:
    """The next answer string to submit, or None when the round is over (accepted, or out of tries).

    last_reply: None before the first guess; otherwise the reply to the previous guess: 'rejected' / False / None
    for a rejection, anything else (tier name or index, True) for an acceptance."""
    t0 = time.perf_counter()
    if state["done"]:
        return None
    if state["last"] is not None:
        if not _is_rejection(last_reply):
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
        left = tries_left(state)
        seq = AC.plan(pr, a_now, used, left, 1, rule_keep(state, left))
    if not seq:
        state["done"] = True
        return None
    state["last"] = int(seq[0])
    state["ms"].append(1000 * (time.perf_counter() - t0))
    return state["answers"][state["last"]]


def _is_rejection(reply) -> bool:
    if reply is None or reply is False:
        return True
    if isinstance(reply, str):
        return reply.strip().lower() in ("rejected", "reject", "no", "wrong", "")
    if isinstance(reply, dict):
        return not reply.get("accepted", False)
    return False
