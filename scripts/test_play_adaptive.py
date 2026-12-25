"""Offline check of play.py --adaptive: a fake page and fake replies, no browser, no website.

    .venv\\Scripts\\python.exe scripts\\test_play_adaptive.py      (or python -m pytest on this file)

Replies come from the answer list of one DEV prompt, read at run time from the git-ignored
data/dataset/prompts.jsonl (never a locked test prompt, never data/fresh/). Nothing is embedded here.
Scratch files go to data/live/tests/ (git-ignored, overwritten each run).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE / "live"))
import play  # noqa: E402
import points3_adaptive_play as AP  # noqa: E402
from round_clock import ROUND_S, RoundClock  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "data" / "live" / "tests"
TRIES = 16
N_ROWS, N_FAIL = 60, 5


def dev_answers(n: int = 8) -> tuple[str, list[str]]:
    """Text and accepted answers of the first dev prompt with at least n answers."""
    split = json.loads((ROOT / "data" / "dataset" / "split.json").read_text(encoding="utf-8"))
    dev, test = {p for f in split["dev_folds"] for p in f}, set(split["test"])
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            row = json.loads(line)
            if row["id"] in dev and row["id"] not in test and len(row["answers"]) >= n:
                return row["text"], list(row["answers"])
    raise RuntimeError("no dev prompt found")


def synthetic_prep(seed: int) -> dict:
    """A prepare()-shaped round: 60 rows, the first 5 fail a prompt rule (and look the most attractive)."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.02, 0.4, N_ROWS)
    a[:N_FAIL] = 0.9
    mix = rng.dirichlet(np.ones(4), N_ROWS)
    Q = np.c_[1 - a, a[:, None] * mix]
    ok = np.ones(N_ROWS, bool)
    ok[:N_FAIL] = False
    emb = rng.normal(size=(N_ROWS, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return dict(Q=Q, ok=ok, mem=rng.integers(0, 2 ** 40, N_ROWS, dtype=np.uint64), emb=emb.astype(np.float16),
                nbs=np.linspace(0.9, 0.5, 40).astype(np.float32), tries=TRIES,
                answers=[f"zz-fake-{seed}-{i}" for i in range(N_ROWS)], mode="src")


def rejected_path(prep: dict) -> list[int]:
    """Rows the adaptive policy guesses when every guess is rejected (the path any round follows until accept)."""
    st = AP.start_from(prep, "src")
    rows, g = [], AP.next_guess(st, None)
    while g is not None:
        rows.append(st["last"])
        g = AP.next_guess(st, "rejected")
    return rows


class FakeBox:
    def __init__(self, page: "FakePage") -> None:
        self.page = page
        self.first = self

    def count(self) -> int:
        return 1 if self.page.open else 0

    def fill(self, text: str, timeout: int = 0) -> None:
        self.page.buffer = text

    def press(self, key: str, timeout: int = 0) -> None:
        self.page.submit(self.page.buffer)


class FakeBody:
    def __init__(self, page: "FakePage") -> None:
        self.page = page

    def inner_text(self) -> str:
        return self.page.rounds[self.page.k]["text"] if self.page.open else "game over"


class FakePage:
    """Rounds in order; an answer in the round's accepted set ends it, otherwise the round stays open until
    `limit` submissions or a few idle waits (the round clock running out)."""

    def __init__(self, rounds: list[dict], recorder: "FakeRecorder") -> None:
        self.rounds, self.recorder, self.k, self.buffer, self.idle = rounds, recorder, 0, "", 0
        self.open = True
        self.log: dict[str, list[tuple[str, bool]]] = {r["id"]: [] for r in rounds}

    def locator(self, selector: str):
        return FakeBody(self) if selector == "body" else FakeBox(self)

    def submit(self, text: str) -> None:
        rnd = self.rounds[self.k]
        ok = text in rnd["accepted"]
        self.log[rnd["id"]].append((text, ok))
        self.recorder.submits.append({"request": None, "round": self.recorder.round, "accepted": ok})
        self.idle = 0
        if ok or len(self.log[rnd["id"]]) >= rnd.get("limit", 99):
            self._advance()

    def _advance(self) -> None:
        self.k, self.idle = self.k + 1, 0
        if self.k >= len(self.rounds):
            self.open = False
            self.recorder.reveal = {"done": True}

    def wait_for_timeout(self, ms: int) -> None:
        self.idle += 1
        if self.open and self.idle > 5:
            self._advance()


class FakeRecorder:
    def __init__(self, rounds: list[dict]) -> None:
        self.prompts = [{"id": r["id"], "text": r["text"]} for r in rounds]
        self.reveal = None
        self.round = None
        self.submits: list[dict] = []
        self.typed: list[dict] = []
        self.endings: set[str] = set()

    def has_reply(self, ending: str) -> bool:
        return any(e.endswith(ending) for e in self.endings)


def run(rounds: list[dict], guesses: dict, adaptive_path: Path | None, tries: int | None = TRIES):
    play._click_if_visible = lambda *a, **k: False
    adaptive = None
    if adaptive_path is not None:
        adaptive, tries = play.load_adaptive(adaptive_path, tries, None)
    rec = FakeRecorder(rounds)
    page = FakePage(rounds, rec)
    typed = play.play(page, rec, guesses, tries, adaptive)
    return page.log, typed, adaptive


def build_case() -> tuple[list[dict], dict, Path, dict]:
    text, answers = dev_answers()
    real = iter(answers)
    preps, paths = {}, {}
    for rid, seed in (("p1", 1), ("p2", 2), ("p3", 3), ("p5", 5)):
        preps[rid] = synthetic_prep(seed)
        paths[rid] = rejected_path(preps[rid])
    accept_at = {"p1": 0, "p2": 4, "p5": None}
    for rid, pos in accept_at.items():
        if pos is not None:
            preps[rid]["answers"][paths[rid][pos]] = next(real)
    fixed_real = {rid: next(real) for rid in ("p1", "p2", "p3", "p4", "p5")}
    guesses = {rid: [f"zz-fixed-{rid}-0", f"zz-fixed-{rid}-1", fixed_real[rid]] for rid in fixed_real}
    # p5: next_guess raises on its 3rd call; the fixed list starts with the adaptive first guess (already typed)
    guesses["p5"] = [preps["p5"]["answers"][paths["p5"][0]], "zz-fixed-p5-1", fixed_real["p5"]]
    accepted = set(answers)
    rounds = [dict(id=rid, text=f"{text} [{rid}]", accepted=accepted, limit=TRIES) for rid in
              ("p1", "p2", "p3", "p4", "p5")]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "play_adaptive.adaptive.npz"
    AP.dump(preps, path)  # p4 deliberately absent: no prepared data for that round
    return rounds, guesses, path, dict(preps=preps, paths=paths, fixed_real=fixed_real)


def test_adaptive_end_to_end() -> None:
    rounds, guesses, path, info = build_case()
    preps, paths = info["preps"], info["paths"]
    real_next = AP.next_guess

    def flaky(state, reply):
        if state is adaptive_ref[0].states.get("p5") and reply == "rejected":  # 2nd call of round p5
            raise RuntimeError("simulated failure")
        return real_next(state, reply)

    adaptive_ref: list = [None]
    play._click_if_visible = lambda *a, **k: False
    adaptive, tries = play.load_adaptive(path, TRIES, None)
    assert adaptive is not None and tries == TRIES
    adaptive_ref[0] = adaptive
    adaptive.AP = type("APshim", (), {"start_from": staticmethod(AP.start_from), "next_guess": staticmethod(flaky)})
    rec = FakeRecorder(rounds)
    page = FakePage(rounds, rec)
    typed = play.play(page, rec, guesses, tries, adaptive)
    log = page.log

    def texts(rid):
        return [t for t, _ in log[rid]]

    # accepted on the first try
    assert len(log["p1"]) == 1 and log["p1"][0][1], log["p1"]
    # four rejections, then the adaptive 5th guess is accepted
    assert texts("p2") == [preps["p2"]["answers"][j] for j in paths["p2"][:5]] and log["p2"][-1][1]
    assert not any(ok for _, ok in log["p2"][:4])
    # all rejected: exactly TRIES distinct guesses, none failing the rule, then no more typing
    assert len(log["p3"]) == TRIES and len(set(texts("p3"))) == TRIES and not any(ok for _, ok in log["p3"])
    assert all(preps["p3"]["ok"][j] for j in paths["p3"]), "a rule-failing row was guessed"
    assert texts("p3") == [preps["p3"]["answers"][j] for j in paths["p3"]]
    # round without prepared data: the fixed list, accepted on its 3rd entry
    assert texts("p4") == guesses["p4"] and log["p4"][-1][1]
    # next_guess raising: 1 adaptive guess, then the fixed list without repeating what was already typed
    assert texts("p5") == [guesses["p5"][0], "zz-fixed-p5-1", info["fixed_real"]["p5"]], texts("p5")
    assert log["p5"][-1][1] and "p5" in adaptive.fallback and "p4" in adaptive.fallback
    assert [t["try"] for t in typed if t["round"] == "p3"] == list(range(1, TRIES + 1))


def test_missing_and_unreadable_file_fall_back() -> None:
    rounds, guesses, _, info = build_case()
    bad = OUT / "garbage.adaptive.npz"
    bad.write_bytes(b"not an npz")
    for path in (OUT / "does-not-exist.adaptive.npz", bad):
        log, _, adaptive = run(rounds, guesses, path)
        assert adaptive is None
        for rid in ("p1", "p2", "p3", "p4", "p5"):
            assert [t for t, _ in log[rid]] == guesses[rid] and log[rid][-1][1], (path.name, rid, log[rid])


def test_fixed_path_unchanged() -> None:
    rounds, guesses, _, _ = build_case()
    log, typed, _ = run(rounds, guesses, None, tries=2)  # fixed list, 2 tries: the real 3rd entry is never typed
    assert all([t for t, _ in log[rid]] == guesses[rid][:2] for rid in log)
    assert len(typed) == 10


def test_load_is_fast_and_tries_default() -> None:
    _, _, path, _ = build_case()
    t0 = time.perf_counter()
    adaptive, tries = play.load_adaptive(path, None, None)
    ms = 1000 * (time.perf_counter() - t0)
    assert adaptive is not None and tries == TRIES  # --tries absent: the budget the file was solved for
    print(f"load_adaptive: {ms:.1f} ms")
    assert ms < 1000


def points5_prep(seed: int) -> dict:
    """A points5_rulefirst.adaptive_prep()-shaped round on the synthetic rows (kind points5, learned update of the
    dev-only pack, a stored fixed order that opens with a lower-ranked passer)."""
    prep = synthetic_prep(seed)
    e = prep["Q"] @ np.array([0.0, 26.1, 60.0, 85.0, 100.0])
    passers = [int(j) for j in np.argsort(-e, kind="stable") if prep["ok"][j]]
    fixed = np.array([passers[3]] + passers[:3] + passers[4:TRIES + 1], np.int64)
    return {**prep, "answers": [f"zz-p5-{seed}-{i}" for i in range(N_ROWS)], "mode": "learned", "kind": "points5",
            "history": "dev", "first": int(fixed[0]), "fixed": fixed}


def test_points5_adaptive_end_to_end() -> None:
    import points5_adaptive_play as AP5
    text, answers = dev_answers()
    preps = {rid: points5_prep(seed) for rid, seed in (("q1", 11), ("q2", 12), ("q3", 13))}
    paths = {}
    for rid, pp in preps.items():
        st = AP5.start_from(pp)
        rows, g = [], AP5.next_guess(st, None)
        while g is not None:
            rows.append(st["last"])
            g = AP5.next_guess(st, "rejected")
        paths[rid] = rows
        assert rows[0] == pp["first"], "first adaptive guess must be the fixed first guess"
        assert len(rows) == TRIES and len(set(rows)) == TRIES and all(pp["ok"][j] for j in rows)
    preps["q1"]["answers"][paths["q1"][2]] = answers[0]  # accepted on the 3rd adaptive guess
    fixed_real = answers[1]
    guesses = {rid: [preps[rid]["answers"][paths[rid][0]], f"zz-fixed-{rid}-1", fixed_real] for rid in preps}
    path = OUT / "play_adaptive.points5.adaptive.npz"
    AP5.dump(preps, path)
    rounds = [dict(id=rid, text=f"{text} [{rid}]", accepted=set(answers), limit=TRIES) for rid in preps]
    play._click_if_visible = lambda *a, **k: False
    adaptive, tries = play.load_adaptive(path, None, None)
    assert adaptive is not None and tries == TRIES and adaptive.AP is AP5, "points5 file not routed to points5"
    real_next = AP5.next_guess

    def flaky(state, reply):
        if state is adaptive.states.get("q3") and reply == "rejected":
            raise RuntimeError("simulated failure")
        return real_next(state, reply)

    adaptive.AP = type("AP5shim", (), {"start_from": staticmethod(AP5.start_from), "next_guess": staticmethod(flaky)})
    rec = FakeRecorder(rounds)
    page = FakePage(rounds, rec)
    play.play(page, rec, guesses, tries, adaptive)
    log = page.log
    texts = {rid: [t for t, _ in log[rid]] for rid in log}
    assert texts["q1"] == [preps["q1"]["answers"][j] for j in paths["q1"][:3]] and log["q1"][-1][1], texts["q1"]
    assert texts["q2"] == [preps["q2"]["answers"][j] for j in paths["q2"]] and not any(ok for _, ok in log["q2"])
    assert texts["q3"] == guesses["q3"] and log["q3"][-1][1] and "q3" in adaptive.fallback, texts["q3"]
    ms = [m for st in adaptive.states.values() for m in st["ms"]]
    print(f"points5 next_guess: max {max(ms):.1f} ms over {len(ms)} calls")


def test_model_warmed_before_play_and_failure_cached() -> None:
    """Fix 1: load_adaptive loads the update model (points5: per history; points3: _booster) before any round;
    a failed load turns adaptive off for the game (file budget kept) and is not retried."""
    import points5_adaptive_play as AP5
    path = OUT / "play_adaptive.warm.points5.adaptive.npz"
    AP5.dump({"q1": points5_prep(21), "q2": {**points5_prep(22), "history": "dev"}}, path)
    AP5._BOOSTERS.clear()
    play._WARM_FAILED.clear()
    t0 = time.perf_counter()
    adaptive, tries = play.load_adaptive(path, None, None)
    print(f"load_adaptive with model warm-up (points5): {1000 * (time.perf_counter() - t0):.0f} ms")
    assert adaptive is not None and tries == TRIES and "dev" in AP5._BOOSTERS
    t0 = time.perf_counter()
    adaptive.next("q1", 0, [])
    adaptive.next("q1", 1, [])
    print(f"first two next() calls after warm-up: {1000 * (time.perf_counter() - t0):.1f} ms")
    calls, real = [], AP5.booster

    def broken(history):
        calls.append(history)
        raise OSError("simulated missing model")
    AP5.booster = broken
    try:
        for _ in range(2):
            adaptive, tries = play.load_adaptive(path, None, None)
            assert adaptive is None and tries == TRIES
        assert calls == ["dev"], calls  # second load used the cached failure
        rounds, guesses, _, _ = build_case()
        log, _, _ = run([dict(r, id=k) for r, k in zip(rounds, ("q1", "q2"))],
                        {"q1": guesses["p4"], "q2": guesses["p4"]}, path, None)
        assert all([t for t, _ in log[k]] == guesses["p4"] for k in ("q1", "q2")), log
        assert play.warm_models(AP5, {"r": {"mode": "src"}}, None) is None  # src needs no model
    finally:
        AP5.booster = real
        play._WARM_FAILED.clear()
    called = []
    real3 = AP._booster
    AP._booster = lambda: called.append(1)
    try:
        assert play.warm_models(AP, {"r": {"mode": "learned"}}, None) is None and called == [1]
        assert play.warm_models(AP, {"r": {"mode": "src"}}, None) is None and called == [1]
        assert play.warm_models(AP, {"r": {"mode": "src"}}, "learned") is None and called == [1, 1]
    finally:
        AP._booster = real3


def test_replanner_bad_answers_use_fixed_list() -> None:
    """Fix 2: a non-string / empty / repeated answer, or None with tries left, continues with the fixed list."""
    def shim(replies):
        it = iter(replies)
        return type("APshim", (), {"start_from": staticmethod(lambda prep, mode: {}),
                                   "next_guess": staticmethod(lambda st, reply: next(it))})
    opts = ["f-a", "f-b", "f-c"]
    for bad, why in ((7, "not a non-empty string"), ("", "not a non-empty string"), ("g0", "repeated"),
                     (None, "stopped with tries left")):
        ad = play.Adaptive({"r": {}}, 5, "src", shim(["g0", bad, "never"]))
        got = [ad.next("r", i, opts) for i in range(5)]
        assert got == ["g0", "f-a", "f-b", "f-c", None], (bad, got)
        assert "r" in ad.fallback, bad
    ad = play.Adaptive({"r": {}}, 5, "src", shim(["f-a", "f-b", "f-c", None]))
    assert [ad.next("r", i, opts) for i in range(5)] == opts + [None, None]  # nothing unused left: stop


def test_adaptive_round_matched_by_text() -> None:
    """Fix 7: a round id that differs from the file's is matched by normalised prompt text (optional "text" key)."""
    ad = play.Adaptive({"p1": {"text": "Name a  FRUIT"}, "p2": {}}, TRIES, "src", AP)
    assert ad.key({"id": "abc", "text": "name a fruit"}) == "p1"
    assert ad.key({"id": "p2", "text": "anything"}) == "p2"
    assert ad.key({"id": "zzz", "text": "other"}) == "zzz"  # unknown: id (-> fixed list in next())
    path = OUT / "play_adaptive.text.adaptive.npz"
    AP.dump({"p7": {**synthetic_prep(7), "text": "Name a fruit [x]"}}, path)
    adaptive, _ = play.load_adaptive(path, None, None)
    assert adaptive.key({"id": "site-id", "text": "name a fruit [x]"}) == "p7"


class TimedPage(FakePage):
    """Counts waits, and delivers verdicts as `verdicts` says: "now", "never" or "late" (after the fallback)."""

    def __init__(self, rounds: list[dict], recorder: FakeRecorder, verdicts: str = "now") -> None:
        super().__init__(rounds, recorder)
        self.verdicts, self.waits, self.held = verdicts, [], []

    def submit(self, text: str) -> None:
        shown = self.rounds[self.k]["id"]
        assert self.recorder.round == shown, f"typed for {self.recorder.round} while {shown} was open"
        ok = text in self.rounds[self.k]["accepted"]
        self.log[shown].append((text, ok))
        self.recorder.submits.append({"request": None, "round": shown, "accepted": ok})
        if self.verdicts != "now":
            self.recorder.submits[-1]["accepted"] = None
            self.held.append((len(self.recorder.submits) - 1, ok))
        elif ok:
            self._advance()

    def wait_for_timeout(self, ms: int) -> None:
        self.waits.append(ms)
        if self.verdicts == "late" and sum(self.waits) > play.AFTER_SUBMIT_MS and self.held:
            n, ok = self.held.pop(0)
            self.recorder.submits[n]["accepted"] = ok
        if len(self.waits) > 400:
            self._advance()


def timed_game(accepted: set[str], verdicts: str, n_guesses: int = 4) -> tuple[TimedPage, list[dict]]:
    play._click_if_visible = lambda *a, **k: False
    rounds = [dict(id="r1", text="Name a thing", accepted=accepted)]
    rec = FakeRecorder(rounds)
    page = TimedPage(rounds, rec, verdicts)
    typed = play.play(page, rec, {"r1": [f"g{i}" for i in range(n_guesses)]}, n_guesses)
    return page, typed


def test_reply_sets_the_pause() -> None:
    """A rejection costs only the short settle, an acceptance the full pause."""
    page, typed = timed_game({"g2"}, "now")
    assert page.waits == [play.REJECT_SETTLE_MS] * 2 + [play.AFTER_SUBMIT_MS], page.waits
    assert [t["accepted"] for t in typed] == [False, False, True]


def test_pending_submit_is_waited_for() -> None:
    """A submit without a reply holds the next answer back for PENDING_MAX_MS, not only for the usual pause."""
    page, typed = timed_game(set(), "never", n_guesses=2)
    assert page.waits[:play.PENDING_MAX_MS // play.REPLY_POLL_MS] == [play.REPLY_POLL_MS] * (
        play.PENDING_MAX_MS // play.REPLY_POLL_MS)
    assert typed[0]["accepted"] is None


def test_wait_ends_without_submit_with_the_round_or_with_an_empty_reply() -> None:
    def waited(submits: list[dict], shown: str = "Name a cat") -> int:
        rounds = [dict(id="r1", text="Name a cat", accepted=set()), dict(id="r2", text="Name a dog", accepted=set())]
        rec = FakeRecorder(rounds)
        page = TimedPage(rounds, rec)
        page.k, rec.submits = int(shown != "Name a cat"), submits
        assert play.wait_for_verdict(page, rec, 0, "r1") is None
        return sum(page.waits)

    pending = {"round": "r1", "accepted": None}
    assert waited([]) == play.AFTER_SUBMIT_MS  # Enter sent nothing
    assert waited([pending], "Name a dog") == play.AFTER_SUBMIT_MS  # the round is over
    assert waited([{**pending, "replied": True}]) == 0  # answered, but without a verdict
    assert waited([{**pending, "accepted": True, "auto": True}]) == play.AFTER_SUBMIT_MS  # the page's own submit
    assert waited([pending]) == play.PENDING_MAX_MS


def test_submit_spacing() -> None:
    rec = FakeRecorder([])
    assert play.spacing_wait_ms(rec, 10.0) == 0
    rec.submits = [{"at": 10.0}]
    assert play.spacing_wait_ms(rec, 10.0) == play.MIN_SUBMIT_SPACING_MS
    assert 199 <= play.spacing_wait_ms(rec, 10.1) <= 201 and play.spacing_wait_ms(rec, 10.5) == 0


def test_budget_above_16() -> None:
    """A file solved for 24 tries is played for all 24, whether --tries is given or taken from the file."""
    path = OUT / "play_adaptive.24.adaptive.npz"
    AP.dump({"p1": {**synthetic_prep(4), "tries": 24}}, path)
    for tries in (None, 24):
        log, typed, _ = run([dict(id="p1", text="Name a thing", accepted=set())], {"p1": []}, path, tries)
        assert len(log["p1"]) == 24 == len({t for t, _ in log["p1"]}) and typed[-1]["try"] == 24


def test_typed_survives_an_exception() -> None:
    rounds = [dict(id="r1", text="Name a thing", accepted=set())]
    rec = FakeRecorder(rounds)
    page = TimedPage(rounds, rec)
    page.wait_for_timeout = lambda ms: 1 / 0
    try:
        play.play(page, rec, {"r1": ["g0"]}, 1)
        raise AssertionError("no exception")
    except ZeroDivisionError:
        assert [t["answer"] for t in rec.typed] == ["g0"]


def test_late_acceptance_stops_the_round() -> None:
    """The reply to g0 comes after the fallback pause: nothing further is typed once it says accepted."""
    page, _ = timed_game({"g0"}, "late")
    assert len(page.log["r1"]) <= 2, page.log
    rec = FakeRecorder([dict(id="r1", text="x")])
    rec.submits = [{"round": "r1", "accepted": True}, {"round": "r2", "accepted": False}]
    assert play.round_won(rec, "r1") and not play.round_won(rec, "r2")


def test_never_types_into_the_next_round() -> None:
    """The round turns over while the text goes in: the answer is wiped, not submitted."""
    rounds = [dict(id="r1", text="Name a cat", accepted=set()), dict(id="r2", text="Name a dog", accepted=set())]
    rec = FakeRecorder(rounds)
    page = TimedPage(rounds, rec)
    real_fill = FakeBox.fill

    def slow_fill(box, text, timeout=0):
        real_fill(box, text, timeout)
        if text:
            box.page.k = 1

    FakeBox.fill = slow_fill
    try:
        assert play.enter_answer(page, rec, "r1", "Tabby") is False
    finally:
        FakeBox.fill = real_fill
    assert page.buffer == "" and not rec.submits
    assert play.enter_answer(page, rec, "r1", "Tabby") is False and not rec.submits  # already on r2


class Req:
    method, url = "POST", "https://krillion.io/api/submit"

    def __init__(self, post_data: str | None = None) -> None:
        self.post_data = post_data


class Resp:
    def __init__(self, request: Req, body: object, status: int = 200) -> None:
        self.request, self.url, self._body, self.status = request, request.url, body, status

    def json(self) -> object:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def new_recorder() -> play.Recorder:
    return play.Recorder(type("P", (), {"on": lambda *a: None, "route": lambda *a: None})())


def test_recorder_matches_replies_to_requests() -> None:
    rec, first, second = new_recorder(), Req(), Req()
    rec.round, rec.entering = "p1", True
    rec._on_request(first)
    rec.round = "p2"
    rec._on_request(second)
    rec._on_response(Resp(first, {"accepted": False}))  # late reply of the earlier round
    assert [s["auto"] for s in rec.submits] == [False, True]  # no Enter before the second: sent by the page
    assert [s["accepted"] for s in rec.submits] == [False, None] and rec.replies[0]["round"] == "p1"
    rec._on_response(Resp(second, {"error": "slow down"}))  # no verdict: neither accepted nor rejected
    assert rec.submits[1]["accepted"] is None and rec.replies[1]["round"] == "p2"


def test_page_submit_is_told_apart_by_its_answer() -> None:
    rec = new_recorder()
    rec.round, rec.entering, rec.answer = "p1", True, "Red  Panda"
    rec._on_request(Req('{"answer": ""}'))  # the clock ran out before our own request
    rec._on_request(Req('{"answer": "red panda"}'))
    assert [s["auto"] for s in rec.submits] == [True, False] and not rec.entering
    assert play.carries_answer(Req('{"q": 1}'), "x") is None and play.carries_answer(Req("junk"), "x") is None


def test_enter_that_sends_nothing_is_given_up_on() -> None:
    for press in (lambda *a, **k: None, lambda *a, **k: 1 / 0):  # no request, or an exception
        rounds = [dict(id="r1", text="Name a thing", accepted=set())]
        rec = FakeRecorder(rounds)
        page, real = TimedPage(rounds, rec), FakeBox.press
        play._click_if_visible, FakeBox.press = (lambda *a, **k: False), press
        try:
            play.play(page, rec, {"r1": ["g0"]}, 1)
        finally:
            FakeBox.press = real
        assert rec.entering is False


def test_unreadable_and_missing_replies_leave_a_stub() -> None:
    rec = new_recorder()
    rec.round = "p1"
    requests = [Req(), Req(), Req()]
    for request in requests:
        rec.entering = True
        rec._on_request(request)
    rec._on_response(Resp(requests[0], ValueError("no body")))
    rec._on_failed(requests[1])
    saved = rec.all_replies()
    assert [r["error"] for r in saved] == ["unreadable reply", "request failed", "no reply"]
    assert all(r["round"] == "p1" and r["body"] is None and not r["auto"] for r in saved)
    json.dumps(saved)  # can be written
    other = Req()
    other.url = "https://krillion.io/api/announcements/current"
    rec._on_response(Resp(other, ValueError("not JSON")))
    assert len(rec.replies) == 2


def paced_path(prep: dict, pace: float, clock_aware: bool = True,
               stall: dict[int, float] | None = None) -> tuple[list[str], list[int]]:
    """Answers typed in one 25-second round at `pace` seconds per try, all rejected, and the fits passed on.
    stall: {try index: seconds that try takes instead}."""
    import points5_adaptive_play as AP5
    adaptive = play.Adaptive({"p1": prep}, int(prep["tries"]), None, AP5)
    clock, now, out, fits = RoundClock(), 100.0, [], []
    while now < 100.0 + ROUND_S:
        clock.seen("p1", now)
        fits.append(clock.fit("p1", now))
        answer = adaptive.next("p1", len(out), [], fits[-1] if clock_aware else None)
        if answer is None:
            break
        clock.sent("p1", now)
        out.append(answer)
        now += (stall or {}).get(len(out) - 1, pace)
    assert "p1" not in adaptive.fallback or len(out) == int(prep["tries"])
    return out, fits


def test_round_clock() -> None:
    clock = RoundClock()
    assert clock.fit("p1", 50.0) == 69  # nothing measured: 23 s at the usual 0.33 s
    clock.seen("p1", 50.0)
    clock.seen("p1", 60.0)  # only the first sight of the box starts the clock
    for k in range(3):
        clock.sent("p1", 50.0 + k)
    assert clock.try_seconds() == 0.33 and clock.fit("p1", 52.3) == 62  # two slow tries: only their time is gone
    assert clock.fit("p1", 53.0) == 20  # the third is known before the fourth try goes in
    clock.sent("p1", 53.0)
    assert clock.try_seconds() == 1.0 and clock.fit("p1", 53.0) == 20
    clock.sent("p2", 80.0)  # the gap between two rounds is not a time per try
    assert clock.try_seconds() == 1.0 and clock.fit("p2", 80.0) == 23  # but a slow site's pace carries over
    assert clock.fit("p1", 74.0) == 0 and clock.fit("p1", 99.0) == 0
    for k in range(3):
        clock.sent("p2", 80.1 + 0.1 * k)
    assert clock.try_seconds() == 0.3  # never below the floor, and a site that is fast again is believed


def test_one_stall_does_not_shrink_the_plan() -> None:
    """One reply of 1.5, 3 or 6 s anywhere in a round: fit stays at or above the planned tries left whenever they
    fit at the usual pace, and the next round opens as if nothing had happened."""
    pace, budget = 0.33, 48
    for slow in (1.5, 3.0, 6.0):
        for at in (0, 1, 7, 30, 46):
            clock, now, checked = RoundClock(), 0.0, 0
            for k in range(budget):
                clock.seen("p1", now)
                fit, true = clock.fit("p1", now), int((23.0 - now) / pace + 1e-6)
                assert fit >= min(budget - k, true), (slow, at, k, fit, true)
                checked += true >= budget - k
                clock.sent("p1", now)
                now += slow if k == at else pace
            assert checked >= at + 1
            clock.seen("p2", 100.0)
            assert clock.fit("p2", 100.0) == RoundClock().fit("p2", 100.0) == 69


def test_slow_site_is_recognised() -> None:
    for pace in (0.8, 1.5):
        clock = RoundClock()
        clock.seen("p1", 0.0)
        for k in range(8):
            fit, true = clock.fit("p1", k * pace), int((23.0 - k * pace) / pace + 1e-6)
            assert fit == true if k >= 3 else fit > true, (pace, k, fit, true)
            clock.sent("p1", k * pace)
        clock.seen("p2", 100.0)
        assert clock.fit("p2", 100.0) == int(23.0 / pace + 1e-6)  # known from the start of the next round


def test_clock_not_binding_changes_nothing() -> None:
    """While all 48 tries fit, at the measured pace and after one stall: the same guesses in the same order as without
    a clock, for points5 and points6 rounds, in src mode and in learned mode (the live one, dev-only update model)."""
    paths = {}
    for mode in ("src", "learned"):
        for name, prep in (("p5", points5_prep(1)), ("p6", {**points5_prep(2), "src6": np.zeros(N_ROWS, np.int8)})):
            prep = {**prep, "tries": 48, "mode": mode}
            plain, _ = paced_path(prep, 0.33, clock_aware=False)
            paths[mode, name] = plain
            for stall in (None, {0: 1.5}, {0: 6.0}, {20: 6.0}):
                aware, fits = paced_path(prep, 0.33, stall=stall)
                assert aware == plain and len(aware) == 48, (mode, name, stall)
                assert all(f >= 48 - k for k, f in enumerate(fits))
    assert all(paths["src", n] != paths["learned", n] for n in ("p5", "p6"))  # the two modes really differ
    g = AP.next_guess({**AP.start_from({**synthetic_prep(3)}, "src"), "fit": 99}, None)
    assert g == synthetic_prep(3)["answers"][rejected_path(synthetic_prep(3))[0]]


def test_fixed_list_plays_its_safe_end_on_the_last_try() -> None:
    options = [f"g{k}" for k in range(6)]
    assert play.fixed_guess(options, ["g0"], 6, None) == play.fixed_guess(options, ["g0"], 6, 2) == "g1"
    assert play.fixed_guess(options, ["g0"], 6, 1) == play.fixed_guess(options, ["g0"], 6, 0) == "g5"
    assert play.fixed_guess(options, ["g0"], 4, 1) == "g3"  # the end within the budget
    assert play.fixed_guess(options, ["g0", "g5"], 6, 0) == "g4" and play.fixed_guess(options, options, 6, 0) is None
    adaptive = play.Adaptive({}, 6, None, AP)
    assert [adaptive.next("p1", k, options, fit) for k, fit in enumerate((5, 2, 1, 0))] == ["g0", "g1", "g5", "g4"]
    real = play.RoundClock.fit
    play._click_if_visible = lambda *a, **k: False
    try:
        for safe_tail, expected in ((True, ["g0", "g1", "g5", "g4"]), (False, ["g0", "g1", "g2", "g3"])):
            left = iter((3, 2, 1, 0))
            play.RoundClock.fit = lambda self, rid, now: next(left)
            rounds = [dict(id="p1", text="Name a thing", accepted={expected[-1]})]
            rec = FakeRecorder(rounds)
            page = FakePage(rounds, rec)
            typed = play.play(page, rec, {"p1": options}, 6, None, safe_tail=safe_tail)
            assert [t["answer"] for t in typed] == expected, typed
    finally:
        play.RoundClock.fit = real


def test_clock_binding_replans_for_what_fits() -> None:
    """With `fit` tries left the guess is the one a plan made for exactly that budget gives, not a cut-off plan."""
    import points5_adaptive_play as AP5
    for ext in ({}, {"src6": np.zeros(N_ROWS, np.int8)}):
        prep = {**points5_prep(1), "tries": 48, "mode": "src", "ok": np.ones(N_ROWS, bool), **ext}
        differs = 0
        for fit in (1, 5, 12):
            state = AP5.start_from(prep, "src")
            AP5.next_guess(state, None)
            for _ in range(3):
                AP5.next_guess(state, "rejected")
            small = {**state, "used": state["used"].copy(), "rej": list(state["rej"]), "tries": len(state["rej"]) + 1 + fit}
            long = {**state, "used": state["used"].copy(), "rej": list(state["rej"])}
            state["fit"] = fit
            guess = AP5.next_guess(state, "rejected")
            assert guess == AP5.next_guess(small, "rejected")
            differs += guess != AP5.next_guess(long, "rejected")
        assert differs  # the smaller budget really changes the plan
        first = AP5.start_from(prep, "src")
        first["fit"] = 5  # known before the first try (the pace of earlier rounds)
        only5 = P3plan(first, 5)
        assert AP5.next_guess(first, None) == first["answers"][only5]


def P3plan(state: dict, tries: int) -> int:
    import points3_adaptive_core as AC
    pr = state["pr"]
    return AC.plan(pr, pr.a, np.zeros(len(pr.a), bool), tries, 1, None)[0]


def test_clock_never_stops_an_open_round() -> None:
    """A slow round keeps typing until the round ends, also inside the safety margin; the budget still holds."""
    prep = {**points5_prep(1), "tries": 48, "mode": "src"}
    out, fits = paced_path(prep, 1.05)
    assert len(out) == len(set(out)) == 24 and fits[-1] == 0 and fits[3] == 18
    fast, _ = paced_path({**prep, "tries": 6}, 0.33)
    assert len(fast) == 6


def test_rule_keep_when_the_plan_shrinks() -> None:
    st = AP.start_from({**synthetic_prep(1), "tries": 58}, "src")  # 55 rows pass the rules: too few for 58 tries
    assert st["rk"] is None and AP.rule_keep(st, 58) is None
    st["fit"] = 20
    keep = AP.rule_keep(st, AP.tries_left(st))
    assert AP.tries_left(st) == 20 and keep is not None and not keep[:N_FAIL].any()
    st["fit"] = 0
    assert AP.tries_left(st) == 1


def test_play_passes_the_clock_on() -> None:
    """play() hands the re-planner a fit, and records it per try."""
    path = OUT / "play_adaptive.48.adaptive.npz"
    AP.dump({"p1": {**synthetic_prep(4), "tries": 48}}, path)
    _, typed, adaptive = run([dict(id="p1", text="Name a thing", accepted=set())], {"p1": []}, path, None)
    assert len(typed) == 48 and all(0 <= t["fit"] <= 76 for t in typed)
    assert adaptive.states["p1"]["fit"] == typed[-1]["fit"]


def test_signed_out_game_ends_without_reveal() -> None:
    rounds = [dict(id="r1", text="Name a thing", accepted={"g0"})]
    rec = FakeRecorder(rounds)
    page = TimedPage(rounds, rec)
    page._advance = lambda: (setattr(page, "open", False),
                             rec.endings.update({"/api/today/complete", "/api/answer-popularity"}))
    typed = play.play(page, rec, {"r1": ["g0"]}, 1, expect_reveal=False)
    assert len(typed) == 1 and rec.reveal is None
    rec.endings = {"/api/today/complete"}
    assert not play.signed_out_finished(rec, None, 0.0) and not play.signed_out_finished(rec, 100.0, 105.0)
    assert play.signed_out_finished(rec, 100.0, 100.1 + play.POPULARITY_GRACE_SECONDS)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
