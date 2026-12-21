"""Checks for pop_extract.py, pop_core.py and pop_solve.py (made-up data only; no site, no fresh day).

    python scripts/live/test_pop_solve.py        (a few seconds; also runs under pytest)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pop_core as PC  # noqa: E402
import pop_extract as PE  # noqa: E402
import pop_solve as PS  # noqa: E402

SECRET = "SIGNED-RECEIPT-SENTINEL-0001"
PROMPTS = [{"round": "p1", "text": "Name a fish dish"}, {"round": "p2", "text": "Name a sport"}]


def _pop_entry(as_of: str, p1: dict, p2: dict) -> dict:
    return {"url": "https://example.invalid/api/answer-popularity", "method": "GET", "status": 200,
            "body": {"date": "2026-01-01", "asOf": as_of, "prompts": {"p1": p1, "p2": p2}}}


def _replies() -> list:
    return [
        {"url": "https://example.invalid/api/submit", "method": "POST", "status": 200,
         "body": {"accepted": True, "answer": "Fish pie", "tier": "deepcut", "score": 85, "receipt": SECRET}},
        {"url": "https://example.invalid/api/submit", "method": "POST", "status": 200,
         "body": {"accepted": False, "receipt": SECRET}},
        _pop_entry("2026-01-01T10:00:00Z", {"Fish pie": 1, "Kedgeree": 5}, {"Golf": 9}),
        _pop_entry("2026-01-01T12:00:00Z", {"Fish pie": 2, "Kedgeree": 7, "Paella": 90}, {"Golf": 10, "Polo": 1}),
        {"url": "https://example.invalid/api/answer-popularity", "method": "GET", "status": 500, "body": None},
    ]


def _write(tmp: Path, name: str, data) -> Path:
    path = tmp / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def test_extract_latest_and_no_receipt():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        rp = _write(tmp, "day-7-x.replies.json", _replies())
        pp = _write(tmp, "day-7.json", PROMPTS)
        rec = PE.build(rp, pp)
        text = json.dumps(rec)
        assert SECRET not in text and "receipt" not in text
        assert rec["day"] == 7 and rec["as_of"] == "2026-01-01T12:00:00Z" and rec["snapshots_in_file"] == 2
        p1 = rec["rounds"][0]
        assert p1["text"] == "Name a fish dish" and p1["total"] == 99
        assert [a["answer"] for a in p1["answers"]] == ["Paella", "Kedgeree", "Fish pie"]  # count descending
        assert set(p1["answers"][0]) == {"answer", "count"}
        out = tmp / "day-7.popularity.json"
        assert PE.main([str(rp), "--out", str(out)]) == 0
        assert PE.load_popularity(out)["rounds"][1]["answers"][0] == {"answer": "Golf", "count": 10}
        assert SECRET not in out.read_text(encoding="utf-8")


def test_played_tiers_reads_answer_and_tier_only():
    rows = PE.played_tiers(_replies())
    assert rows == [{"answer": "Fish pie", "tier": "deepcut"}]
    assert SECRET not in json.dumps(rows)


def test_malformed_inputs():
    assert _raises(lambda: PE.snapshots({"not": "a list"}), PE.PopError)
    assert _raises(lambda: PE.snapshots([{"url": "x/api/submit", "status": 200, "body": {}}]), PE.PopError)
    bad_counts = ({"A": -1}, {"A": "3"}, {"A": True}, {"": 2})
    for bad in bad_counts:
        assert _raises(lambda: PE.snapshots([_pop_entry("t", bad, {})]), PE.PopError), bad
    assert _raises(lambda: PE.validate_body({"asOf": "t"}), PE.PopError)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        broken = tmp / "day-3.replies.json"
        broken.write_text("[{", encoding="utf-8")
        assert _raises(lambda: PE.build(broken, tmp / "day-3.json"), PE.PopError)
        rp = _write(tmp, "day-3.replies.json", [_pop_entry("t", {"A": 1}, {"B": 1})])
        three = _write(tmp, "day-3.json", PROMPTS + [{"round": "p3", "text": "Name a tree"}])
        assert _raises(lambda: PE.build(rp, three), PE.PopError)  # popularity lacks p3
        dup = _write(tmp, "dup.json", PROMPTS + PROMPTS[:1])
        assert _raises(lambda: PE.load_prompts(dup), PE.PopError)
        assert _raises(lambda: PE.load_popularity(_write(tmp, "bad.json", {"rounds": [{"round": "p1"}]})), PE.PopError)
        assert PE.main([str(rp), "--out", str(tmp / "o.json")]) == 2  # error code, no traceback
    assert _raises(lambda: PC.features([1, -2]), PC.PopModelError)
    assert _raises(lambda: PC.features([0, 0]), PC.PopModelError)
    assert _raises(lambda: PC.PopModel.from_json({"tables": {}}), PC.PopModelError)
    assert _raises(lambda: PC.fit([([1, 2], ["deepcut", "mystery"])]), PC.PopModelError)


def test_normalisation_matching():
    index = PC.label_index({"answers": [{"answer": "Fish  Pie", "tier": "deepcut"},
                                        {"answer": "Crème brûlée", "tier": "rare"},
                                        {"answer": "The Beatles", "tier": "schooler"},
                                        {"answer": "Pho", "displayAnswer": "Phở bò", "tier": "krillion"}]})
    assert PC.lookup("fish pie", index) == "deepcut"
    assert PC.lookup(" FISH PIE ", index) == "deepcut"
    assert PC.lookup("Creme brulee", index) == "rare"
    assert PC.lookup("beatles", index) == "schooler"
    assert PC.lookup("phở bò", index) == "krillion"
    assert PC.lookup("Paella", index) is None


def test_quantiles():
    q = PC.quantiles(np.array([10, 5, 5, 1]))
    assert q[0] == 0.0 and q[3] == 1.0 and q[1] == q[2] == 0.5


def _toy_model() -> PC.PopModel:
    rng = np.random.default_rng(0)
    rounds = []
    for _ in range(4):
        counts = np.concatenate([rng.integers(5000, 9000, 5), rng.integers(300, 2000, 20), rng.integers(1, 50, 300)])
        tiers = ["schooler"] * 5 + ["rare"] * 20 + ["deepcut"] * 300
        rounds.append((counts.tolist(), tiers))
    return PC.fit(rounds)


def test_ordering():
    model = _toy_model()
    assert PC.PopModel.from_json(json.loads(json.dumps(model.to_json()))) == model
    answers = ["Popular", "Mid", "Rare one", "Ünusual", "Plain", "plain", "Known schooler"]
    counts = [8000, 900, 3, 1, 1, 1, 2]
    rows = PC.order_round(answers, counts, model, tries=16)
    guesses = [r["guess"] for r in rows]
    assert guesses[0] == "Plain" and "plain" not in guesses  # plain ASCII wins the tie; duplicates by key dropped
    assert guesses.index("Ünusual") > guesses.index("Plain")
    assert guesses[-1] == "Popular" and rows[0]["ep"] > rows[-1]["ep"]
    assert all(abs(sum(r["p"]) - 1) < 1e-3 for r in rows)
    known = {PC.strict_key("Popular"): "deepcut", PC.strict_key("Plain"): "schooler"}
    rows = PC.order_round(answers, counts, model, known=known)
    assert rows[0]["guess"] == "Popular" and rows[0]["ep"] == 85
    assert next(r for r in rows if r["guess"] == "Plain")["ep"] == 30
    assert len(PC.order_round(answers, counts, model, tries=3)) == 3
    assert PC.order_round([], [], model) == []
    assert _raises(lambda: PC.order_round(["a"], [1, 2], model), PC.PopModelError)


def test_tier_model_fold_in():
    p_pop = np.array([[0.1, 0.2, 0.7, 0.0], [0.1, 0.2, 0.7, 0.0]])
    p_model = np.array([[0.1, 0.1, 0.7, 0.1], [np.nan] * 4])
    out = PC.with_tier_model(p_pop, p_model)
    assert np.allclose(out[1], p_pop[1]) and np.allclose(out.sum(axis=1), 1)
    assert PC.with_tier_model(p_pop, None) is p_pop


def test_solve_cli_format():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pop = PE.build(_write(tmp, "day-7-x.replies.json", _replies()), _write(tmp, "day-7.json", PROMPTS))
        pop_path = _write(tmp, "day-7.popularity.json", pop)
        model_path = _write(tmp, "model.json", _toy_model().to_json())
        known = _write(tmp, "day-7-x.replies.json", _replies())
        out = tmp / "out" / "day-7.pop.guesses.json"
        rc = PS.main(["solve", "--prompts", str(tmp / "day-7.json"), "--popularity", str(pop_path),
                      "--out", str(out), "--model", str(model_path), "--known", str(known)])
        assert rc == 0
        guesses = json.loads(out.read_text(encoding="utf-8"))
        assert list(guesses) == ["p1", "p2"] and all(isinstance(g, str) for v in guesses.values() for g in v)
        assert guesses["p1"][0] == "Fish pie" and guesses["p2"][0] == "Polo"
        scores = json.loads((tmp / "out" / "day-7.pop.scores.json").read_text(encoding="utf-8"))
        assert scores["rounds"]["p1"]["guesses"][0]["ep"] == 85 and scores["rounds"]["p1"]["known_tiers"] == ["deepcut"]
        assert SECRET not in json.dumps(scores)
        assert PS.main(["solve", "--prompts", str(tmp / "day-7.json"), "--popularity", str(pop_path),
                        "--out", str(out), "--model", str(tmp / "missing.json")]) == 2


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"all {len(tests)} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
