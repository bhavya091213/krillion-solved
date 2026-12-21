"""Checks for solve.py --policy points7 (points7_core, points7_solve; dev history pack).

    python scripts/live/test_points7_solve.py                      (points5 dev pack + fact index: 1-2 min)
    KRILLION_TEST_POOL=1 python scripts/live/test_points7_solve.py (also the real pool step: index load ~2 min,
                                                                    10.7 GB GPU memory)

Made-up prompts only; no game, site, locked-test or fresh prompt is used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import points5_adaptive_play as AP5  # noqa: E402
import points7_core as C7  # noqa: E402
import points7_solve as S7  # noqa: E402

TRIES = 16
PLAIN = "Name a fruit that starts with the letter P"
OPEN = "Name something you find in a garden shed"
FACT = "Name a country in Europe"
_S = {}


def scorer():
    if "s" not in _S:
        _S["s"] = S7.Scorer7(history="dev", threads=3)
    return _S["s"]


def all_rejected(prep: dict) -> list[str]:
    st = AP5.start_from(prep)
    out, g = [], AP5.next_guess(st, None)
    while g is not None:
        out.append(g)
        g = AP5.next_guess(st, "rejected")
    return out


def _toy_round(n: int = 40) -> dict:
    rng = np.random.default_rng(0)
    a = rng.uniform(0.01, 0.4, n)
    Q = np.column_stack([1 - a, a * 0.7, a * 0.2, a * 0.08, a * 0.02])
    import points5_rulefirst as RF
    ok = np.ones(n, bool)
    return dict(strings=[f"h{i}" for i in range(n)], Q=Q, ok=ok, keep=None, src=np.zeros(n, np.int8),
                n_hist=n, seq=RF.fixed_order(Q, None, TRIES))


def test_merge7_appends_pool_rows() -> None:
    m = _toy_round()
    Qn = np.array([[0.2, 0.2, 0.2, 0.3, 0.1], [0.99, 0.01, 0, 0, 0]])
    m7 = C7.merge7(m, ["pool good", "pool weak"], Qn, OPEN, TRIES)
    assert len(m7["strings"]) == 42 and m7["strings"][:40] == m["strings"]
    assert list(m7["src"][40:]) == [3, 3] and m7["n_hist"] == 40
    assert np.allclose(m7["Q"][:40], m["Q"]), "history rows keep their Q"
    assert len(set(m7["seq"])) == len(m7["seq"]) == TRIES
    assert m7["seq"][0] == 40, "a strong pool term is ordered by the DP like any row"
    assert 41 not in m7["seq"], "a weak pool term stays out of the 16"


def test_merge7_literal_rule_on_pool_rows() -> None:
    m = _toy_round()
    m["strings"] = [f"p{i}" for i in range(40)]
    Qn = np.array([[0.2, 0.2, 0.2, 0.3, 0.1]] * 2)
    m7 = C7.merge7(m, ["Apple", "Plum"], Qn, PLAIN, TRIES)
    assert not m7["ok"][40] and m7["ok"][41], "the literal rule is applied to pool terms"
    assert 40 not in m7["seq"][:TRIES - 1]


def test_merge7_empty() -> None:
    m = _toy_round()
    m7 = C7.merge7(m, [], np.zeros((0, 5)), OPEN, TRIES)
    assert m7["strings"] == m["strings"] and len(m7["pool_idx"]) == 0


def _cols(n: int = 50) -> dict:
    rng = np.random.default_rng(1)
    c = {f"rank_{g}": np.where(rng.random(n) < 0.5, rng.integers(0, 50_000, n), -1) for g in C7.ROUTES}
    c.update({f"sim_{g}": rng.uniform(0.3, 0.9, n).astype(np.float16) for g in C7.SIMS})
    c.update(flags=rng.integers(0, 64, n).astype(np.uint8), gate=rng.integers(0, 5, n), views=rng.integers(0, 1e5, n),
             zipf=rng.uniform(0, 6, n), n_words=rng.integers(1, 4, n), display=[f"Term {i}" for i in range(n)])
    return c


def test_term_matrix_and_model_roundtrip() -> None:
    ctx = dict(nb1=0.9, nb5=0.85, literal=0.0, soft=0.0, fact=0.0, lhist=9.0, h_e1=30.0, h_acc16=0.3, n_e=0.0,
               p_words=5.0)
    X = C7.term_matrix(_cols(), ctx)
    assert X.shape == (50, len(C7.NAMES)) and X.dtype == np.float32
    rng = np.random.default_rng(2)
    Xb = np.vstack([X] * 40)
    y = np.where(rng.random(len(Xb)) < 0.2, rng.integers(0, 6, len(Xb)), -1)
    m = C7.PoolModel.fit(Xb, y)
    Q = m.predict(X)
    assert Q.shape == (50, 5) and np.allclose(Q.sum(1), 1) and (Q >= 0).all()
    with tempfile.TemporaryDirectory() as d:
        m.disc = 0.5
        m.save(Path(d))
        m2 = C7.PoolModel.load(Path(d))
        assert m2.disc == 0.5 and np.allclose(m2.predict(X)[:, 1:].sum(1), np.clip(m.acc.predict(X) * 0.5, 0, 1))
        meta = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
        meta["names"] = meta["names"][:-1]
        (Path(d) / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        try:
            C7.PoolModel.load(Path(d))
            raise AssertionError("a feature mismatch must refuse to load")
        except ValueError:
            pass


def test_split_scorer_equals_points6() -> None:
    s = scorer()
    for text in (PLAIN, OPEN, FACT):
        a = s.score(text, TRIES)  # Scorer6 path
        b = s.finish(s.round6(text, TRIES), TRIES, 0)
        assert a["guesses"] == b["guesses"], text
        assert all_rejected(a["adaptive"]) == all_rejected(b["adaptive"]), text


def _run(prompts: list[dict], d: Path) -> tuple[dict, list]:
    path = d / "t.json"
    path.write_text(json.dumps(prompts), encoding="utf-8")
    args = argparse.Namespace(prompts=path, out=None, history="dev", tries=TRIES, top=0, adaptive=None)
    keep = S7.Scorer7
    S7.Scorer7 = lambda **kw: scorer()  # reuse the loaded scorer
    try:
        assert S7.solve(args, prompts) == 0
    finally:
        S7.Scorer7 = keep
    g = json.loads((d / "t.points7.guesses.json").read_text(encoding="utf-8"))
    sc = json.loads((d / "t.points7.scores.json").read_text(encoding="utf-8"))
    assert (d / "t.points7.adaptive.npz").exists()
    return g, sc


def _points6_guesses(prompts: list[dict]) -> dict:
    return {p["round"]: scorer().score(p["text"], TRIES)["guesses"] for p in prompts}


def test_pool_failure_falls_back_to_points6() -> None:
    prompts = [dict(round="r1", text=PLAIN), dict(round="r2", text=OPEN)]
    keep = S7.PoolStep

    class Broken:
        def __init__(self):
            raise RuntimeError("no index")
    S7.PoolStep = Broken
    try:
        with tempfile.TemporaryDirectory() as d:
            g, sc = _run(prompts, Path(d))
    finally:
        S7.PoolStep = keep
    assert g == _points6_guesses(prompts)
    assert all("no index" in x["facts"]["pool"] for x in sc)


def test_pool_timeout_falls_back_to_points6() -> None:
    prompts = [dict(round="r1", text=OPEN)]
    keep, keep_t = S7.pool_stage, S7.TIMEOUT
    S7.pool_stage = lambda *a: time.sleep(5)
    S7.TIMEOUT = 0.5
    try:
        with tempfile.TemporaryDirectory() as d:
            g, sc = _run(prompts, Path(d))
    finally:
        S7.pool_stage, S7.TIMEOUT = keep, keep_t
    assert g == _points6_guesses(prompts)
    assert "did not finish" in sc[0]["facts"]["pool"]


def test_real_pool_step() -> None:
    if os.environ.get("KRILLION_TEST_POOL") != "1":
        print("skip test_real_pool_step (set KRILLION_TEST_POOL=1)")
        return
    prompts = [dict(round="r1", text=OPEN), dict(round="r2", text=PLAIN)]
    with tempfile.TemporaryDirectory() as d:
        g, sc = _run(prompts, Path(d))
        import play
        ad, tries = play.load_adaptive(Path(d) / "t.points7.adaptive.npz", None, None)
        assert ad is not None and tries == TRIES and ad.AP is AP5
        for rid in ("r1", "r2"):
            typed = [ad.next(rid, i, ["zz-fixed"]) for i in range(TRIES)]
            assert rid not in ad.fallback and len(set(typed)) == TRIES, rid
    for x in sc:
        assert isinstance(x["facts"]["pool"], dict), x["facts"]["pool"]
        assert len({y["answer"] for y in x["guesses"]}) == len(x["guesses"]) >= TRIES
    assert g["r2"] and all(len(v) >= TRIES for v in g.values())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}", flush=True)
