"""Offline tests of daily_run.py, daily_ledger.py and fresh.py: no network, no browser, no models.

    .venv\\Scripts\\python.exe scripts\\test_daily_run.py

Solver and player are stubs, and every path points into a temporary folder: data/ is never touched.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import daily_ledger as L  # noqa: E402
import daily_run as D  # noqa: E402
import fresh  # noqa: E402

DAY = 900
ROUNDS = [f"p{i}" for i in range(1, 8)]
PROMPTS = [{"id": rid, "text": f"Name a thing {rid}"} for rid in ROUNDS]
API = "https://krillion.io/api"


def submit(rid: str | None, score: int = 0, tier: str | None = None) -> dict:
    body = {"accepted": tier is not None, "receipt": "SECRET-TOKEN"}
    if tier:
        body.update(answer="x", tier=tier, score=score)
    tag = {"round": rid} if rid else {}
    return {"url": f"{API}/submit", "method": "POST", "status": 200, "body": body, **tag}


def game(day: int = DAY, tagged: bool = True, complete: bool = True) -> list[dict]:
    """p1 won on try 1, p2 on try 3, p3 never (2 tries), p4 to p7 on try 1."""
    def rid(name: str) -> str | None:
        return name if tagged else None
    replies = [{"url": f"{API}/today", "method": "GET", "status": 200, "body": {"dayNumber": day, "prompts": PROMPTS}},
               submit(rid("p1"), 100, "krillion"), submit(rid("p2")), submit(rid("p2")), submit(rid("p2"), 85, "deepcut"),
               submit(rid("p3")), submit(rid("p3"))]
    replies += [submit(rid(r), 60, "rare") for r in ("p4", "p5", "p6", "p7")]
    done = {"url": f"{API}/today/complete", "method": "POST", "status": 200, "body": {"betterThan": 97.5}}
    return [*replies, done] if complete else replies


def today(hours_left: float = 10) -> dict:
    resets = datetime.now(timezone.utc) + timedelta(hours=hours_left)
    return {"dayNumber": DAY, "date": "2030-01-01", "resetsAt": resets.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            "prompts": PROMPTS}


@contextmanager
def sandbox(hours_left: float = 10, finishes: bool = True, dies: dict[int, str] | None = None):
    """Temporary data folders, and stubs that write what solve.py and play.py would. Yields (folder, commands).
    dies: {n: "before" or "after"} ends the whole run during play n, before or after the game has finished."""
    commands: list[list[str]] = []
    open_records: list[list[dict]] = []

    def dying(name: str) -> KeyboardInterrupt:
        (D.LIVE_DIR / f"{name}.replies.json").write_text(json.dumps(game()), encoding="utf-8")
        (D.LIVE_DIR / f"{name}.reveal.json").write_text('{"a": 1}', encoding="utf-8")
        return KeyboardInterrupt()

    saved = (D.LIVE_DIR, D.RUNS_PATH, D.ARCHIVE_REVEALS, D.fetch_today, D.run_logged,
             fresh.LIVE_DIR, fresh.FRESH_DIR, fresh.INDEX_PATH)

    def stub(command: list[str], log, timeout_s: int) -> int:
        commands.append(command)
        if "solve.py" in command[0]:
            policy, stem = command[command.index("--policy") + 1], Path(command[command.index("--prompts") + 1]).stem
            for ending in ("guesses.json", "adaptive.npz"):
                (D.LIVE_DIR / f"{stem}.{policy}.{ending}").write_text(f"solve {len(commands)}", encoding="utf-8")
        else:
            name, archive = command[command.index("--name") + 1], command[1] == "archive"
            open_records.append([r for r in ledger() if not L.is_finished(r)])
            if dies and len(open_records) in dies:
                raise KeyboardInterrupt if dies[len(open_records)] == "before" else dying(name)
            replies = game(complete=finishes)
            (D.LIVE_DIR / f"{name}.replies.json").write_text(json.dumps(replies), encoding="utf-8")
            (D.LIVE_DIR / f"{name}.typed.json").write_text("[]", encoding="utf-8")
            (D.LIVE_DIR / f"{name}.reveal.json").write_text('{"a": 1}' if archive else "null", encoding="utf-8")
        assert all(open_records), "a play began without its started record"
        return 0

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        D.LIVE_DIR = fresh.LIVE_DIR = root / "live"
        fresh.FRESH_DIR = root / "fresh"
        D.RUNS_PATH, fresh.INDEX_PATH = root / "fresh" / "runs.json", root / "fresh" / "index.json"
        D.ARCHIVE_REVEALS = root / "reveals"
        D.LIVE_DIR.mkdir()
        D.fetch_today, D.run_logged = lambda: today(hours_left), stub
        try:
            yield root, commands
        finally:
            (D.LIVE_DIR, D.RUNS_PATH, D.ARCHIVE_REVEALS, D.fetch_today, D.run_logged,
             fresh.LIVE_DIR, fresh.FRESH_DIR, fresh.INDEX_PATH) = saved


def ledger() -> list[dict]:
    return L.load_ledger(D.RUNS_PATH)


def test_result_from_replies() -> None:
    result = L.compute_result(game(), ROUNDS, 16)
    assert result["score"] == 425 and result["better_than"] == 97.5
    assert result["tiers"] == ["krillion", "deepcut", None, "rare", "rare", "rare", "rare"], result["tiers"]
    assert result["tries_used"] == [1, 3, 2, 1, 1, 1, 1] and not result["rounds_inferred"]


def test_result_from_untagged_replies() -> None:
    """Files written before replies carried their round: the score holds, a lost round is flagged as uncertain."""
    lost = L.compute_result(game(tagged=False), ROUNDS, 16)
    assert lost["score"] == 425 and lost["rounds_inferred"]
    won = [submit(None), *(submit(None, 60, "rare") for _ in ROUNDS)]
    result = L.compute_result(won, ROUNDS, 16)
    assert result["tries_used"] == [2, 1, 1, 1, 1, 1, 1] and not result["rounds_inferred"]
    ran_out = [*(submit(None, 60, "rare") for _ in range(5)), *(submit(None) for _ in range(17)), submit(None, 85, "deepcut")]
    result = L.compute_result(ran_out, ROUNDS, 16)  # 16 tries and the page's own submit, then the last round
    assert result["tiers"][5:] == [None, "deepcut"] and result["tries_used"][5:] == [16, 1] and result["rounds_inferred"]


def test_submit_sent_by_the_page_is_not_a_try() -> None:
    replies = [submit("p1"), {**submit("p1"), "auto": True}, submit("p2", 60, "rare")]
    assert L.compute_result(replies, ROUNDS, 16)["tries_used"][:2] == [1, 1]


def test_played_day() -> None:
    archive = {"url": f"{API}/archive/5", "method": "GET", "status": 200, "body": {"game": 5, "prompts": PROMPTS}}
    assert L.played_day(game()) == DAY and L.played_day([*game(), archive]) == 5 and L.played_day([]) is None


def test_prompts_file() -> None:
    assert D.to_prompts_file(PROMPTS)[0] == {"round": "p1", "text": "Name a thing p1"}
    for bad in (None, [], [{"id": "p1"}], ["p1"]):
        try:
            D.to_prompts_file(bad)
        except D.DailyRunError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_reset_margin() -> None:
    now = datetime(2030, 1, 1, 4, 44, tzinfo=timezone.utc)
    D.check_time_left("2030-01-01T05:00:00.000Z", now, D.FULL_MARGIN)
    try:
        D.check_time_left("2030-01-01T05:00:00.000Z", now + timedelta(minutes=2), D.FULL_MARGIN)
        raise AssertionError("started too late")
    except D.DailyRunError as exc:
        assert "not started" in str(exc)
    with sandbox(hours_left=0.1) as (_, commands):
        assert D.main(["today"]) == 1 and commands == [] and ledger() == []


def test_second_run_adds_no_second_first_play() -> None:
    with sandbox() as (root, commands):
        assert D.main(["today"]) == 0 and D.main(["today", "--pop-replay"]) == 0
        assert [r["kind"] for r in ledger()] == ["first"] and len(commands) == 2
        record = ledger()[0]
        assert record["score"] == 425 and record["name"] == f"day-{DAY}-first" and record["tries_budget"] == D.TRIES
        assert D.main(["today", "--force"]) == 0
        assert [r["forced"] for r in ledger()] == [False, True] and ledger()[0] == record
        assert ledger()[1]["name"] == f"day-{DAY}-first-2"
        assert "first plays: 1 played" in L.report(ledger())


def test_kinds_stay_apart() -> None:
    with sandbox() as (root, commands):
        assert D.main(["today", "--pop-replay"]) == 0
        assert [(r["kind"], r["policy"]) for r in ledger()] == [("first", "points6"), ("pop-replay", "pop")]
        blind = commands[0]
        assert all(c[c.index("--tries") + 1] == str(D.TRIES) for c in commands)  # solver and player share one budget
        assert all(r["tries_budget"] == r["solver_options"]["tries"] == D.TRIES for r in ledger())
        assert "--replies" not in blind and not any("popularity" in part for part in blind)
        assert "--adaptive" in commands[1] and "--signed-out" in commands[1] and "--adaptive" not in commands[3]
        text = L.report(ledger())
        assert "first plays: 1 played, mean score 425.0, 500+ in 0" in text and "pop-replay" in text
        index = json.loads(fresh.INDEX_PATH.read_text(encoding="utf-8"))
        assert index[0]["score"] == 425 and len(index[0]["submissions"]) == 10 and not index[0]["reveal_captured"]
        assert f"day-{DAY}-pop.replies.json" in index[0]["files"] and f"day-{DAY}.daily.log" in index[0]["files"]
        assert "SECRET" not in json.dumps(index) + json.dumps(ledger())
        assert "SECRET" not in (D.LIVE_DIR / f"day-{DAY}.daily.log").read_text(encoding="utf-8")
    try:
        L.with_record([{"day": 1, "kind": "first"}], {"day": 1, "kind": "first"})
        raise AssertionError("second first play accepted")
    except ValueError:
        pass


def test_tries_option_reaches_solver_player_and_ledger() -> None:
    with sandbox() as (root, commands):
        assert D.main(["today", "--pop-replay", "--tries", "16"]) == 0
        assert len(commands) == 4 and all(c[c.index("--tries") + 1] == "16" for c in commands)
        assert all(r["tries_budget"] == r["solver_options"]["tries"] == 16 for r in ledger())
    for bad in ("0", "-3", "x"):
        try:
            D.parse_args(["today", "--tries", bad])
            raise AssertionError(f"--tries {bad} accepted")
        except SystemExit:
            pass


def test_import_budget() -> None:
    """A round lost after 17 rejections (16 tries and the page's own submit) ends there in an old, untagged game;
    tagged games need no guess about it; --tries given wins."""
    lost = [submit(None) for _ in range(17)] + [submit(None, 100, "krillion")]
    old = [r for r in game(tagged=False, complete=False) if not r["url"].endswith("/submit")]
    end = [r for r in game() if r["url"].endswith("/complete")]
    ids = [p["id"] for p in L.played_game(old)["prompts"]]
    for argv, replies, budget, winner in ((["today"], old + lost + end, 16, 1),
                                          (["today", "--tries", "48"], old + lost + end, 48, 0)):
        with sandbox():
            (D.LIVE_DIR / f"day-{DAY}-first.replies.json").write_text(json.dumps(replies), encoding="utf-8")
            assert D.main(argv) == 0
            record = ledger()[0]
            assert record["imported"] and record["tries_budget"] == budget
            assert [bool(t) for t in record["tiers"]] == [k == winner for k in range(len(ids))], record["tiers"]
    with sandbox():
        (D.LIVE_DIR / f"day-{DAY}-first.replies.json").write_text(json.dumps(game()), encoding="utf-8")
        assert D.main(["today"]) == 0 and ledger()[0]["tries_budget"] == D.TRIES


def test_kind_terms_only_for_points6() -> None:
    saved = {name: os.environ.get(name) for name in D.KIND_TERMS_ENV}
    try:
        for argv, on in (([], True), (["--no-kind-terms"], False), (["--policy", "points7"], False),
                         (["--policy", "points5"], False)):
            for name in D.KIND_TERMS_ENV:
                os.environ[name] = "0"  # a value left in the shell must not decide
            with sandbox():
                assert D.main(["today", *argv]) == 0
                assert [os.environ.get(n) for n in D.KIND_TERMS_ENV] == ["1" if on else None] * 2, argv
                assert all((n in ledger()[0]["solver_options"]) == on for n in D.KIND_TERMS_ENV)
                text = (D.LIVE_DIR / f"day-{DAY}.daily.log").read_text(encoding="utf-8")
                assert text.count("kind terms") == 1 and f"kind terms {'on' if on else 'off'}" in text
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


def test_solver_default_is_the_daily_budget() -> None:
    """solve.py without --tries plans for the budget daily_run.py plays (read from the source: importing it loads
    the whole solver)."""
    tree = ast.parse((Path(D.__file__).parent / "live" / "solve.py").read_text(encoding="utf-8"))
    names = ("DAILY_TRIES", "POP_TRIES", "OLD_TRIES", "default_tries")
    keep = [n for n in tree.body if getattr(n, "name", None) in names
            or (isinstance(n, ast.Assign) and n.targets[0].id in names)]
    scope: dict = {}
    exec(compile(ast.Module(keep, []), "solve.py", "exec"), scope)
    assert D.TRIES == 48
    assert {p: scope["default_tries"](p) for p in ("points5", "points6", "points7", "pop", "points3")} == {
        "points5": 48, "points6": 48, "points7": 48, "pop": 16, "points3": 6}


def test_first_play_made_by_hand_is_recorded_not_replayed() -> None:
    with sandbox() as (_, commands):
        path = D.LIVE_DIR / f"day-{DAY}-first.replies.json"
        path.write_text(json.dumps(game(tagged=False)), encoding="utf-8")
        assert D.main(["today"]) == 0
        assert commands == [] and ledger()[0]["imported"] and ledger()[0]["score"] == 425
        assert ledger()[0]["tries_budget"] == 16
    with sandbox() as (_, commands):  # a game of another day under this name is an error, not a result
        path = D.LIVE_DIR / f"day-{DAY}-first.replies.json"
        path.write_text(json.dumps(game(day=DAY - 1)), encoding="utf-8")
        assert D.main(["today"]) == 1 and ledger() == []


def test_unfinished_game_is_not_recorded_and_is_kept() -> None:
    with sandbox(finishes=False) as (_, commands):
        assert D.main(["today"]) == 1 and [r["status"] for r in ledger()] == ["started"]
        assert D.main(["today"]) == 1
        assert len(list(D.LIVE_DIR.glob("*.incomplete-*.replies.json"))) == 1
        assert [r["attempt"] for r in ledger()] == [1, 2] and not fresh.INDEX_PATH.exists()
        text = L.report(ledger())
        assert "first (not finished)" in text and "first plays: none" in text


def interrupted(*argv: str) -> None:
    try:
        D.main(list(argv))
    except KeyboardInterrupt:
        return
    raise AssertionError("the run was not interrupted")


def test_crashed_first_play_makes_the_next_one_a_retry() -> None:
    with sandbox(dies={1: "before"}) as (_, commands):
        interrupted("today")
        assert [(r["status"], r["score"], r["attempt"]) for r in ledger()] == [("started", None, 1)]
        assert L.find_play(ledger(), DAY, ("first",)) is None
        assert D.main(["today"]) == 0 and D.main(["today"]) == 0  # the third run has nothing to do
        old, new = ledger()
        assert len(commands) == 4 and old["status"] == "started" and ".incomplete-" in old["name"]
        assert (new["kind"], new["forced"], new["retry"], new["attempt"]) == ("first", False, True, 2)
        assert new["name"] == f"day-{DAY}-first" and all((D.LIVE_DIR / f).exists() for f in old["files"] + new["files"])
        assert not any("incomplete" in f for f in fresh.read_json(fresh.INDEX_PATH)[0]["files"])
        clean = {**new, "day": 1, "score": 525, "retry": False, "attempt": 1}
        text = L.report([*ledger(), clean])
        assert "first (retry, attempt 2)" in text and "first plays: 2 played, mean score 475.0" in text
        assert "first plays without retries: 1 played, mean score 525.0" in text


def test_finished_play_of_a_dead_run_is_recorded_not_replayed() -> None:
    with sandbox(dies={1: "after"}) as (_, commands):
        interrupted("today")
        assert D.main(["today"]) == 0 and len(commands) == 2
        record, = ledger()
        assert record["score"] == 425 and L.is_finished(record) and not record["retry"] and record["finished"]
        assert fresh.read_json(fresh.INDEX_PATH)[0]["score"] == 425  # the copy to data/fresh/ is caught up too


def test_lock_stops_a_second_run() -> None:
    with sandbox() as (_, commands):
        path = D.RUNS_PATH.with_name(D.LOCK_NAME)
        with D.run_lock():
            assert D.main(["today"]) == 1 and D.main(["archive", "--day", "5"]) == 1 and commands == []
            assert D.main(["report"]) == 0
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import daily_ledger as L; from pathlib import Path\n"
                    "try:\n with L.run_lock(Path(sys.argv[2])): sys.exit(0)\nexcept L.LockedError: sys.exit(7)")
            command = [sys.executable, "-c", code, str(D.SCRIPTS), str(path)]
            assert subprocess.run(command).returncode == 7
        assert path.exists() and subprocess.run(command).returncode == 0 and D.main(["today"]) == 0  # file left, lock gone


def test_forced_and_dry_runs_keep_the_recorded_files() -> None:
    with sandbox() as (_, commands):
        assert D.main(["today", "--pop-replay"]) == 0
        kept = {f: (D.LIVE_DIR / f).read_bytes() for r in ledger() for f in r["files"]}
        assert f"day-{DAY}-first.guesses.json" in kept and f"day-{DAY}-first.adaptive.npz" in kept
        assert commands[1][commands[1].index("--guesses") + 1].endswith(f"day-{DAY}-first.guesses.json")
        shared = (D.LIVE_DIR / f"day-{DAY}.points6.guesses.json").read_bytes()
        assert D.main(["today", "--force", "--dry-run"]) == 0 and D.main(["today", "--force", "--pop-replay"]) == 0
        assert {f: (D.LIVE_DIR / f).read_bytes() for f in kept} == kept
        assert (D.LIVE_DIR / f"day-{DAY}.points6.guesses.json").read_bytes() == shared
        assert [r["name"].removeprefix(f"day-{DAY}-") for r in ledger()] == ["first", "pop", "first-2", "pop-2"]
        row = fresh.read_json(fresh.INDEX_PATH)[0]
        assert all(f in row["files"] for r in ledger() for f in r["files"])
        assert (fresh.FRESH_DIR / f"day-{DAY}" / f"day-{DAY}.points6.guesses.json").read_bytes() == shared
    hand = [{"files": [f"day-{DAY}.points6.guesses.json"]}]  # an imported play points to the day's own files
    assert D.solve_stem(DAY, "points6", False, hand) != f"day-{DAY}" == D.solve_stem(DAY, "points7", False, hand)


def test_failed_copy_to_fresh_is_caught_up() -> None:
    with sandbox() as (_, commands):
        real, fresh.add = fresh.add, lambda *a: 1 / 0
        try:
            assert D.main(["today"]) == 1 and len(ledger()) == 1 and not fresh.INDEX_PATH.exists()
        finally:
            fresh.add = real
        assert D.main(["today"]) == 0 and len(commands) == 2
        assert fresh.read_json(fresh.INDEX_PATH)[0]["score"] == 425 and not list(fresh.FRESH_DIR.glob("*.tmp"))
        before = fresh.INDEX_PATH.stat().st_mtime_ns
        assert D.main(["today"]) == 0 and fresh.INDEX_PATH.stat().st_mtime_ns == before  # nothing missing: untouched
        assert fresh.lacks(DAY + 1, []) and not fresh.lacks(DAY, ["not-in-live.json"])


def test_one_accepted_answer_counts_per_round() -> None:
    twice = [submit("p1", 85, "deepcut"), submit("p1", 60, "rare"), submit("p2", 60, "rare")]
    result = L.compute_result(twice, ROUNDS, 16)
    assert result["score"] == 145 and result["tiers"][:2] == ["deepcut", "rare"] and result["double_accept"]
    assert [b["score"] for b in fresh.counted_accepts(twice)] == [85, 60]
    plain = L.compute_result(game(), ROUNDS, 16)
    assert not plain["double_accept"] and not plain["score_uncertain"]


def test_unreadable_replies_mark_the_score_uncertain() -> None:
    stub = {**submit("p3"), "body": None, "error": "unreadable reply"}
    assert L.compute_result([*game(), stub], ROUNDS, 16)["score_uncertain"]
    assert L.compute_result([*game(), {**stub, "body": {"error": "slow down"}, "status": 429}], ROUNDS, 16)["score_uncertain"]
    empty = [r for r in game() if not r["url"].endswith("/submit")]
    assert L.compute_result(empty, ROUNDS, 16)["score_uncertain"]
    assert "(score uncertain)" in L.flags({"score_uncertain": True}) and fresh.counted_accepts([stub]) == []


def test_archive_play_of_a_dead_run_is_imported() -> None:
    opened = {"url": f"{API}/archive/{DAY}", "method": "GET", "status": 200,
              "body": {"game": DAY, "date": "2029-12-31", "prompts": PROMPTS}}
    args = D.parse_args(["archive", "--day", str(DAY)])
    with sandbox() as (_, commands):  # no ledger record at all
        for part, value in (("replies", [opened, *game()[1:]]), ("reveal", {"a": 1})):
            (D.LIVE_DIR / f"day-{DAY}-archive.{part}.json").write_text(json.dumps(value), encoding="utf-8")
        dry = D.parse_args(["archive", "--day", str(DAY), "--dry-run"])
        assert D.run_archive(dry, lambda day: 1 / 0) == 0 and ledger() == []
        assert D.run_archive(args, lambda day: 1 / 0) == 0 and commands == []
        record, = ledger()
        assert (record["kind"], record["date"], record["score"], record["imported"]) == ("archive-first", "2029-12-31", 425, True)
        assert fresh.read_json(fresh.INDEX_PATH)[0]["source"] == "archive"
    with sandbox(dies={1: "after"}) as (_, commands):  # stopped between the game and the ledger
        try:
            D.run_archive(args, lambda day: opened["body"])
        except KeyboardInterrupt:
            pass
        assert D.run_archive(args, lambda day: 1 / 0) == 0 and len(commands) == 2
        assert [(r["score"], r["retry"], r["status"]) for r in ledger()] == [(425, False, "finished")]
        assert fresh.read_json(fresh.INDEX_PATH)[0]["reveal_captured"]


def test_dry_run_only_solves() -> None:
    with sandbox() as (_, commands):
        assert D.main(["today", "--dry-run"]) == 0
        assert len(commands) == 1 and "solve.py" in commands[0][0] and ledger() == []


def test_archive() -> None:
    url = f"{API}/archive/{DAY}"
    body = {"game": DAY, "date": "2029-12-31", "prompts": PROMPTS}
    assert D.archive_payload(url, 200, body, DAY) == body
    assert D.archive_payload(url, 402, {"error": "locked"}, DAY) is None
    assert D.archive_payload(f"{API}/today", 200, body, DAY) is None
    assert D.archive_payload(f"{url}/submit", 200, body, DAY) is None
    with sandbox() as (_, commands):
        args = D.parse_args(["archive", "--day", str(DAY), "--dry-run"])
        assert D.run_archive(args, lambda day: body) == 0 and len(commands) == 1
        args = D.parse_args(["archive", "--day", str(DAY)])
        assert D.run_archive(args, lambda day: body) == 0
        assert commands[-1][1:4] == ["archive", "--game", str(DAY)] and "--signed-out" not in commands[-1]
        assert ledger()[0]["kind"] == "archive-first" and ledger()[0]["date"] == "2029-12-31"
        assert fresh.read_json(fresh.INDEX_PATH)[0]["reveal_captured"]
        assert "first plays: none\narchive first plays: 1 played" in L.report(ledger())
        assert D.run_archive(args, lambda day: 1 / 0) == 0 and len(ledger()) == 1  # nothing opened again
    with sandbox() as (root, commands):
        D.ARCHIVE_REVEALS.mkdir()
        (D.ARCHIVE_REVEALS / f"archive-{DAY}.json").write_text("{}", encoding="utf-8")
        try:
            D.run_archive(D.parse_args(["archive", "--day", str(DAY)]), lambda day: 1 / 0)
            raise AssertionError("played a development day")
        except D.DailyRunError as exc:
            assert "development data" in str(exc)


def test_fresh_keeps_old_days_working() -> None:
    with sandbox():
        for name, value in ((f"day-{DAY}.json", []), (f"day-{DAY}.replies.json", game(tagged=False)),
                            (f"day-{DAY}-points6.replies.json", []), (f"day-{DAY}-test1.replies.json", [])):
            (D.LIVE_DIR / name).write_text(json.dumps(value), encoding="utf-8")
        record = fresh.add(DAY, "2030-01-01", "daily")
        assert record["score"] == 425 and record["files"] == [f"day-{DAY}.json", f"day-{DAY}.replies.json"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for test_name, test in list(globals().items()):
        if test_name.startswith("test_") and callable(test):
            test()
            print(f"ok  {test_name}")
