"""Checks for solve.py --policy points6 (points6_core, points6_solve.Scorer6; dev history pack).

    python scripts/live/test_points6_solve.py        (loads the points5 dev pack and the fact index: 1-2 min)

Made-up prompts only; no game, site, locked-test or fresh prompt is used.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import points5_adaptive_play as AP5  # noqa: E402
import points6_core as C6  # noqa: E402
from points5_serve import Scorer  # noqa: E402

TRIES = 16
FACT = "Name a country in Europe"
POSITION = "Name a position in baseball"
PLAIN = "Name a fruit that starts with the letter P"
_S6 = {}


def scorer():
    if "s" not in _S6:
        from points6_solve import Scorer6
        _S6["s"] = Scorer6(history="dev", threads=3)
    return _S6["s"]


def all_rejected(prep: dict) -> list[str]:
    st = AP5.start_from(prep)
    out, g = [], AP5.next_guess(st, None)
    while g is not None:
        out.append(g)
        g = AP5.next_guess(st, "rejected")
    return out


def test_missing_index_falls_back() -> None:
    """No slim index -> facts() is None with a reason (fresh process, empty cache dir)."""
    with tempfile.TemporaryDirectory() as d:
        code = ("import sys; sys.path.insert(0, r'%s'); import points6_core as C6; "
                "print(C6.facts() is None, '|', C6.facts_error())" % HERE)
        env = {**os.environ, "FX_CACHE_DIR": d}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(HERE))
        assert r.stdout.startswith("True |") and "no slim fact index" in r.stdout, r.stdout + r.stderr


def test_fallback_equals_points5() -> None:
    """Facts unavailable -> exactly the points5 order and adaptive data (fact prompt and plain prompt)."""
    s6 = scorer()
    keep = s6.use_facts, s6.em
    try:
        s6.use_facts, s6.em = False, None
        for text in (FACT, PLAIN):
            a, b = s6.score(text, TRIES), Scorer.score(s6, text, TRIES)
            assert a["order"] == b["order"] and a["answers"] == b["answers"], text
            assert np.allclose(a["Q"], b["Q"]) and np.allclose(a["adaptive"]["Q"], b["adaptive"]["Q"]), text
            assert a["adaptive"]["answers"] == b["adaptive"]["answers"] and a["adaptive"]["first"] == b["adaptive"]["first"]
    finally:
        s6.use_facts, s6.em = keep


def test_cull_removes_failer_keeps_unknown() -> None:
    s6 = scorer()
    assert s6.use_facts, f"fact index needed for this test: {C6.facts_error()}"
    st = C6.facts().fact_filter(FACT, ["Japan", "Xyzzy Land", "France"])
    assert list(st) == ["fail", "unknown", "pass"], st
    fail = C6.fact_fail(FACT, ["Japan", "Xyzzy Land", "France"])
    assert fail.tolist() == [True, False, False]
    keep = s6.cull_pats
    try:  # the served model enables the cull for no pattern (points6-facts.md); force it for the mechanism
        s6.cull_pats = {C6.query_pattern(FACT)}
        r = s6.score(FACT, TRIES)
    finally:
        s6.cull_pats = keep
    assert r["facts"]["n_fact_fail"] > 0
    assert "Japan" not in r["answers"], "a known failing candidate must be culled"
    status = C6.facts().fact_filter(FACT, r["answers"])
    assert (status == "unknown").sum() > 0, "unknown candidates must stay"


def test_engine_terms_in_guesses() -> None:
    s6 = scorer()
    assert s6.em is not None, s6.why
    r = s6.score(POSITION, TRIES)
    assert r["facts"]["n_terms"] > 0
    src = [int(r["src"][j]) for j in r["order"][:TRIES]]
    assert any(x > 0 for x in src), "engine terms must appear among the guesses"


def test_replanning_never_repeats_and_play_loads() -> None:
    s6 = scorer()
    preps = {}
    for rid, text in (("p1", FACT), ("p2", POSITION), ("p3", PLAIN)):
        r = s6.score(text, TRIES)
        g = all_rejected(r["adaptive"])
        assert len(g) == len(set(g)) == TRIES, (text, len(g), len(set(g)))
        assert g[0] == r["answers"][r["order"][0]], "first adaptive guess = first fixed guess"
        preps[rid] = r["adaptive"]
    import play
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.points6.adaptive.npz"
        AP5.dump(preps, path)
        ad, tries = play.load_adaptive(path, None, None)
        assert ad is not None and tries == TRIES and ad.AP is AP5, "points6 file must route to points5_adaptive_play"
        for rid in preps:
            typed = [ad.next(rid, i, ["zz-fixed"]) for i in range(TRIES)]
            assert rid not in ad.fallback and len(set(typed)) == TRIES, rid


# ---------------------------------------------------------------------------------- closed sets, engine re-planning
RANKING = "Name a country that ranks in its continent's top 5 by population"
OLD_FILE = HERE.parent.parent / "data" / "experiments" / "points6" / "solve_check" / "madeup.points6.adaptive.npz"


def _toy(n_hist: int = 30, n_set: int = 8, tries: int = TRIES) -> tuple[dict, dict, list]:
    """A merged table: n_hist history rows (the first 3 named by set terms) + engine-only set members."""
    rng = np.random.default_rng(3)
    Qh = np.zeros((n_hist, 5))
    a = rng.uniform(0.05, 0.5, n_hist)
    Qh[:, 3], Qh[:, 4] = a * 0.8, a * 0.2  # deep-heavy history rows: the DP alone would open with them
    Qh[:, 0] = 1 - a
    terms = [(f"Set{j}", f"set{j}", float(10 + 20 * j), j + 1) for j in range(n_set)]
    hist_strings = [f"Hist{i}" for i in range(n_hist)]
    r = dict(strings=hist_strings, Q=Qh, ok=np.ones(n_hist, bool))
    src = np.r_[np.zeros(n_hist, np.int8), np.ones(n_set - 3, np.int8)]
    src[:3] = 2
    ei = np.r_[np.full(n_hist, -1), np.arange(3, n_set)]
    ei[:3] = [0, 1, 2]
    Qe = np.tile([0.8, 0.2, 0.0, 0.0, 0.0], (n_set - 3, 1))
    m = dict(strings=hist_strings + [t[0] for t in terms[3:]], Q=np.vstack([Qh, Qe]), ok=np.ones(n_hist + n_set - 3, bool),
             src=src, eng_idx=ei, n_hist=n_hist)
    return r, m, terms


def test_closed_set_goes_first_and_outside_follows() -> None:
    import points6_closed as CL
    r, m, terms = _toy()
    prior = CL.TierPrior.fit([(np.arange(1.0, 9.0), np.array([4, 3, 2, 2, 1, 1, 1, 1]))] * 5)
    mc = CL.apply_closed(m, r, terms, prior, "Name a toy thing", TRIES)
    seq = mc["seq"]
    members = set(np.flatnonzero(np.asarray(mc["src"]) > 0).tolist())
    assert len(seq) == TRIES and len(set(seq)) == TRIES
    assert set(seq[:len(members)]) == members, "every set member is guessed before any out-of-set candidate"
    assert any(j not in members for j in seq), "out-of-set history candidates follow the set (not dropped)"
    assert len(mc["strings"]) == len(m["strings"]), "nothing is removed"
    eng_only = [j for j in seq[:len(members)] if j >= m["n_hist"]]
    sl = [terms[mc["eng_idx"][j]][2] for j in eng_only]
    assert sl == sorted(sl), "engine-only members: least popular first (higher tiers)"
    plain = C6.RF.fixed_order(np.asarray(m["Q"]), None, TRIES)
    assert plain[0] not in members, "toy check: without the closed rule the DP opens outside the set"


def test_engine_rejection_multiplier_and_old_files() -> None:
    import points6_replan as RP
    _, m, _ = _toy()
    n = len(m["strings"])
    Q = np.asarray(m["Q"])
    rng = np.random.default_rng(1)
    base = dict(Q=Q, ok=np.ones(n, bool), mem=np.zeros(n, np.uint64), emb=rng.normal(size=(n, 8)).astype(np.float16),
                nbs=np.ones(40, np.float32), tries=TRIES, answers=list(m["strings"]), kind="points5", history="dev",
                mode="learned", first=n - 1, fixed=np.arange(n)[::-1][:TRIES])
    mult = np.ones((RP.KMAX + 2, RP.KMAX + 1))
    mult[1, 0], mult[RP.KMAX + 1, 1] = 0.5, 0.9
    st_old, st_new = AP5.start_from(dict(base)), AP5.start_from({**base, "src6": m["src"], "mult6": mult})
    assert "next" not in st_old and "next" in st_new
    eng = np.flatnonzero(np.asarray(m["src"]) == 1)
    j = int(eng[0])
    cand = np.array([i for i in range(n) if i != j])
    pr = st_new["pr"]
    ratio = np.clip(st_new["upd"](pr, [j], cand), 0, None) / st_old["upd"](st_old["pr"], [j], cand)
    ce = np.asarray(m["src"])[cand] == 1
    assert np.allclose(ratio[ce], 0.5, rtol=1e-4), "other engine-only rows: learned update x their factor"
    assert np.allclose(ratio[~ce], 0.9, rtol=1e-4), "history rows: learned update x their factor"
    ones = AP5.start_from({**base, "src6": m["src"], "mult6": np.ones((RP.KMAX + 2, RP.KMAX + 1))})
    assert np.allclose(ones["upd"](ones["pr"], [j], cand), st_old["upd"](st_old["pr"], [j], cand)), \
        "all-ones factors = the old update"
    for st in (st_old, st_new):
        g, out = AP5.next_guess(st, None), []
        while g is not None:
            out.append(g)
            g = AP5.next_guess(st, "rejected")
        assert len(out) == len(set(out)) == TRIES and out[0] == m["strings"][n - 1]
    if OLD_FILE.exists():  # a points6 file written before this change: loads and plays exactly as P3AP does
        import points3_adaptive_play as P3AP
        for rid, prep in AP5.load(OLD_FILE).items():
            assert "src6" not in prep
            a, b = AP5.start_from(prep), AP5.start_from(prep)
            ga, gb = AP5.next_guess(a, None), AP5.next_guess(b, None)
            sa, sb = [ga], [gb]
            for _ in range(TRIES - 1):
                ga, gb = AP5.next_guess(a, "rejected"), P3AP.next_guess(b, "rejected")
                sa.append(ga), sb.append(gb)
            assert sa == sb and len(set(sa)) == TRIES, rid


def test_closed_ranking_prompt_set_first() -> None:
    s6 = scorer()
    assert s6.rp is not None, "data/models/points6/replan.json needed (points6_replan_eval.py fit)"
    r = s6.score(RANKING, TRIES)
    assert r["facts"].get("closed"), r["facts"]
    src = [int(r["src"][j]) for j in r["order"][:TRIES]]
    n_set = int(sum(1 for x in r["src"] if x > 0))
    assert all(x > 0 for x in src[:min(n_set, TRIES - 1)]), "set members first"
    assert "prio6" in r["adaptive"] and "src6" in r["adaptive"]
    g = all_rejected(r["adaptive"])
    assert len(g) == len(set(g)) == TRIES and g[0] == r["answers"][r["order"][0]]


def test_real_model_engine_rejection_multiplier() -> None:
    """Served factors: after the best engine-only row is rejected, the other engine-only rows keep a sensible share
    of their P(accepted) (dev outcomes: about 0.5x; the old learned update alone gave a median 0.16x)."""
    s6 = scorer()
    prep = s6.score("Name a film directed by Steven Spielberg", TRIES)["adaptive"]
    assert "src6" in prep
    st = AP5.start_from(prep)
    pr, eng = st["pr"], np.flatnonzero(np.asarray(prep["src6"]) == 1)
    assert len(eng) >= 3
    j = int(eng[np.argmax(pr.e[eng])])
    others = eng[eng != j]
    med = float(np.median(st["upd"](pr, [j], others) / pr.a[others]))
    assert 0.25 <= med <= 1.2, med


def test_fallback_has_no_points6_keys() -> None:
    """Facts unavailable -> the adaptive data is plain points5 (no src6 / prio6)."""
    s6 = scorer()
    keep = s6.use_facts, s6.em
    try:
        s6.use_facts, s6.em = False, None
        for text in (RANKING, FACT):
            a = s6.score(text, TRIES)["adaptive"]
            assert "src6" not in a and "prio6" not in a, text
    finally:
        s6.use_facts, s6.em = keep


def test_closed_api_flag_recorded_not_used() -> None:
    """Fix 8: set-first only for ranking queries (CLOSED_SOURCE "rank"); the API's closed flag is recorded only.
    A made-up "member of a band" query the API calls closed is NOT set-first; the ranking prompt still is."""
    import points6_closed as CL
    band = "Name a member of the band Queen"
    terms = [("t%d" % i, "t%d" % i, 1.0, None, "d_relation") for i in range(4)]
    keep = CL._api_flag, CL.CLOSED_SOURCE
    CL._api_flag = lambda api, text: True  # the API says "closed" for any query
    try:
        assert CL.CLOSED_SOURCE == "rank"
        qi = CL.query_info(band, "d_relation", terms)
        assert not qi["closed"] and qi["api_flag"] is True and qi["api_source"] == "api", qi
        assert CL.query_info(RANKING, C6.query_pattern(RANKING), terms * 2)["closed"], "ranking stays set-first"
        CL.CLOSED_SOURCE = "api"  # the switch back restores the earlier behaviour
        assert CL.query_info(band, "d_relation", terms)["closed"]
    finally:
        CL._api_flag, CL.CLOSED_SOURCE = keep
    r = scorer().score(band, TRIES)
    assert not r["facts"].get("closed", False), r["facts"]
    print(f"band query facts: closed={r['facts'].get('closed')} api={r['facts'].get('closed_api')} "
          f"({r['facts'].get('closed_api_source')}), pattern {r['facts']['pattern']}")


def test_prio_plan_never_repeats_a_used_row() -> None:
    """Fix 3: 4 rows, 8 tries, all rejected -> each row once, then no plan (was: row 0 again and again)."""
    import points6_replan as R6
    pr = type("Pr", (), {"a": np.array([.4, .3, .2, .1]), "e": np.array([1., .8, .5, .2])})()
    used, seen = np.zeros(4, bool), []
    for t in range(8):
        seq = R6.prio_plan(pr, pr.a, used, 8 - t, None, np.array([True, False, True, False]))
        assert not any(used[j] for j in seq), (t, seq)
        if not seq:
            break
        seen.append(seq[0])
        used[seq[0]] = True
    assert sorted(seen) == [0, 1, 2, 3], seen


def test_model_mismatch_refuses_facts() -> None:
    """Fix 4: stored feature names or table shard count differing from the code / loaded index -> a reason."""
    from points6_solve import Scorer6
    assert C6.facts() is not None, C6.facts_error()
    n = len(C6.facts().engine().fx.shards)
    good = dict(names=list(C6.EngineModel.NAMES), table_shards=n)
    assert Scorer6._model_mismatch(good) is None
    assert "features differ" in Scorer6._model_mismatch({**good, "names": good["names"][:-1]})
    assert "shard" in Scorer6._model_mismatch({**good, "table_shards": n + 1})
    assert "shard" in Scorer6._model_mismatch({k: v for k, v in good.items() if k != "table_shards"})
    meta = json.loads(C6.MODEL_PATH.read_text(encoding="utf-8"))
    s6 = scorer()
    why = Scorer6._model_mismatch(meta)
    print(f"served engine model vs index: {why or 'match'}; scorer: use_facts={s6.use_facts} why={s6.why}")
    if why is not None:  # e.g. while a refit for a new table is in flight: points6 must be points5
        assert not s6.use_facts and s6.em is None and s6.why == why


def test_fact_step_error_rebuilds_round_as_points5() -> None:
    """Fix 4: any error in the per-round fact block -> exactly the points5 round, reason in facts["fallback"]."""
    s6 = scorer()

    def boom(*a, **k):
        raise RuntimeError("simulated fact failure")
    s6._score6 = boom
    try:
        a = s6.score(FACT, TRIES)
    finally:
        del s6._score6
    b = Scorer.score(s6, FACT, TRIES)
    assert a["order"] == b["order"] and a["answers"] == b["answers"] and np.allclose(a["Q"], b["Q"])
    assert a["adaptive"]["answers"] == b["adaptive"]["answers"] and a["adaptive"]["first"] == b["adaptive"]["first"]
    assert "simulated fact failure" in a["facts"]["fallback"] and not a["src"].any()


def test_fact_candidates_strip_disambiguation() -> None:
    """Fix 5: " (planet)" style suffixes leave the display string before the key; empty results are skipped."""
    C6._loose()
    import api
    fx = type("FX", (), dict(labels=["Mercury (planet)", "(film)", None, "Mercury", "Paris (France) "],
                             enwiki=[None, None, "Venus (planet)", None, None], sitelinks=np.arange(5) + 1.0))()
    res = type("Res", (), dict(rows=np.arange(5), rank={}))()
    keep = api._query, api.engine
    api._query = lambda text: ({"patterns": ["pat"]}, res)
    api.engine = lambda: type("E", (), {"fx": fx})()
    try:
        out = api.fact_candidates("any")
    finally:
        api._query, api.engine = keep
    assert [t[0] for t in out] == ["Mercury", "Venus", "Paris"], out
    assert all(len(t) == 5 and t[1] == api.norm_key(t[0]) for t in out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}", flush=True)
