"""Checks for solve.py --policy points5 (points5_rulefirst, points5_adaptive_play, Scorer for both history packs).

    python scripts/live/test_points5_solve.py        (loads both packs: about 1-2 min, 5 CPU threads)

Made-up prompts only; no game, site, locked-test or fresh prompt is used.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import points5_adaptive_play as AP5  # noqa: E402
import points5_rulefirst as RF  # noqa: E402

TRIES = 16
PROMPTS = ("Name a fruit that starts with the letter P", "Name an animal with exactly five letters",
           "Name a famous painter")


def all_rejected(prep: dict) -> tuple[list[int], list[float]]:
    st = AP5.start_from(prep)
    rows, g = [], AP5.next_guess(st, None)
    while g is not None:
        rows.append(st["last"])
        g = AP5.next_guess(st, "rejected")
    return rows, st["ms"]


def test_pure_helpers() -> None:
    ok = np.array([False, True, True, False, True])
    Q = np.array([[0.1, 0.9, 0, 0, 0], [0.8, 0.2, 0, 0, 0], [0.7, 0.1, 0.1, 0.1, 0], [0.2, 0.8, 0, 0, 0],
                  [0.9, 0.1, 0, 0, 0]])
    assert RF.passer_first([0, 3, 2, 1], ok, Q) == [2, 0, 3, 1]
    assert RF.passer_first([0, 3], ok, Q)[0] == 2  # no passer in seq: the best passer by e
    assert RF.passer_first([1, 0], ok, Q) == [1, 0]
    assert RF.rule_keep(ok, 3) is ok and RF.rule_keep(ok, 4) is None and RF.rule_keep(np.ones(3, bool), 1) is None
    seq = RF.fixed_order(Q, RF.rule_keep(ok, 3), 3)
    assert seq and all(ok[j] for j in seq), seq


def check_scorer(history: str) -> dict:
    from points5_serve import Scorer
    t0 = time.time()
    s = Scorer(history=history)
    s.warm()
    load = time.time() - t0
    out = dict(load=load, score=[], ms=[])
    for text in PROMPTS:
        t1 = time.time()
        st = s.score(text, TRIES, 10)
        out["score"].append(time.time() - t1)
        prep, ok, Q = st["adaptive"], st["ok"], st["Q"]
        fixed = [st["answers"][j] for j in st["order"]]
        assert fixed[:len(st["guesses"])] == st["guesses"]
        # first adaptive guess equals the first fixed guess
        g0 = AP5.next_guess(AP5.start_from(prep), None)
        assert g0 == fixed[0], (text, g0, fixed[0])
        # re-planning after every rejection never repeats a guess
        rows, ms = all_rejected(prep)
        out["ms"] += ms[1:]
        assert len(rows) == len(set(rows)) and len(rows) <= TRIES, (text, rows)
        # rule-breaking candidates never guessed when at least TRIES pass (fixed order and adaptive)
        if not ok.all() and int(ok.sum()) >= TRIES:
            assert all(ok[j] for j in st["order"]), text
            assert all(prep["ok"][j] for j in rows), text
        if RF.PR.RuleSet.parse(text).literal and st["n_pass"] >= RF.PR.MIN_PASS:
            assert ok.all() and len(ok) >= TRIES, (text, st["n_pass"])  # failers culled before the cap
        # Scorer.next_guess / reject API on the same state
        st2 = dict(st)
        st2.pop("state", None)
        a = s.next_guess(st2)
        assert a == fixed[0] and s.next_guess(st2) == a
        s.reject(st2, a)
        assert s.next_guess(st2) != a
        print(f"  [{history}] {text!r}: {fixed[:5]} ({out['score'][-1]:.1f}s)")
    del s
    gc.collect()
    return out


def test_both_histories_load_and_plan() -> None:
    for history in ("dev", "all"):
        r = check_scorer(history)
        ms = np.array(r["ms"])
        print(f"ok  history {history}: load {r['load']:.1f}s, score {np.mean(r['score']):.2f}s/prompt, "
              f"next_guess after a rejection mean {ms.mean():.1f} ms, max {ms.max():.1f} ms")
        assert ms.max() < 100


def test_failure_falls_back_to_fixed() -> None:
    import play
    prep = {k: v for k, v in {**_tiny_prep(), "Q": np.zeros((3, 5))}.items()}  # inconsistent: 3 rows, 20 answers
    ad = play.Adaptive({"p1": prep}, TRIES, None, AP5)
    opts = ["fixed-a", "fixed-b", "fixed-c"]
    assert [ad.next("p1", i, opts) for i in range(4)] == opts + [None] and "p1" in ad.fallback
    good = _tiny_prep()
    ad = play.Adaptive({"p1": good}, TRIES, None, AP5)
    first = ad.next("p1", 0, opts)
    assert first == good["answers"][good["first"]]
    ad.states["p1"]["pr"] = None  # break the state mid-round
    assert ad.next("p1", 1, opts) == "fixed-a" and "p1" in ad.fallback


def test_plan_never_repeats_a_used_row() -> None:
    """Fix 3: 4 rows, 8 tries, all rejected -> each row once, then the round ends (was: row 0 again and again)."""
    import points3_adaptive_core as AC
    pr = type("Pr", (), {"a": np.array([.4, .3, .2, .1]), "e": np.array([1., .8, .5, .2])})()
    used, seen = np.zeros(4, bool), []
    for t in range(8):
        seq = AC.plan(pr, pr.a, used, 8 - t, 1, None)
        assert not any(used[j] for j in seq), (t, seq)
        if not seq:
            break
        seen.append(seq[0])
        used[seq[0]] = True
    assert sorted(seen) == [0, 1, 2, 3], seen
    # end to end through points5_adaptive_play: a 4-row round with 8 tries
    prep = {**_tiny_prep(), "tries": 8}
    keep = [int(j) for j in prep["fixed"][:4]]
    prep = {**prep, "Q": prep["Q"][keep], "ok": np.ones(4, bool), "mem": prep["mem"][keep], "emb": prep["emb"][keep],
            "answers": [prep["answers"][j] for j in keep], "first": 0, "fixed": np.arange(4), "mode": "src"}
    st = AP5.start_from(prep)
    out, g = [], AP5.next_guess(st, None)
    while g is not None:
        out.append(g)
        g = AP5.next_guess(st, "rejected")
    assert sorted(out) == sorted(prep["answers"]), out


def _tiny_prep() -> dict:
    rng = np.random.default_rng(0)
    n = 20
    a = rng.uniform(0.05, 0.5, n)
    Q = np.c_[1 - a, a[:, None] * rng.dirichlet(np.ones(4), n)]
    emb = rng.normal(size=(n, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    fixed = np.argsort(-(Q @ RF.UPTS))[:TRIES]
    return dict(Q=Q, ok=np.ones(n, bool), mem=rng.integers(0, 2 ** 40, n, dtype=np.uint64), emb=emb.astype(np.float16),
                nbs=np.linspace(0.9, 0.5, 40).astype(np.float32), tries=TRIES, answers=[f"t{i}" for i in range(n)],
                kind="points5", history="dev", mode="learned", first=int(fixed[0]), fixed=fixed)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
