"""Play a day end to end and record it: prompts, blind solve, play, result, ledger, data/fresh/.

    python scripts/daily_run.py today [--pop-replay] [--force] [--dry-run] [--policy points6]
    python scripts/daily_run.py archive --day N [--dry-run]
    python scripts/daily_run.py report

`today` plays signed out, in a throwaway browser. `archive` plays a past day on the signed-in account (one play per
day). Every play is one record in data/fresh/runs.json; see docs/wiki/daily-run.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import daily_ledger as L
import fresh
from common import ROOT, SITE

LIVE_DIR = ROOT / "data" / "live"
RUNS_PATH = ROOT / "data" / "fresh" / "runs.json"
LOCK_NAME = "daily_run.lock"  # next to the ledger
ARCHIVE_REVEALS = ROOT / "data" / "reveals" / "archive"  # days in the development data; names only, never written
SCRIPTS = Path(__file__).resolve().parent
USER_AGENT = "krillion-research/0.1"
POLICIES = ("points5", "points6", "points7")
SOLVER_ENV = ("KRILLION_KIND", "KRILLION_FACT_KINDS", "POINTS6_KIND_TERMS")  # opt-in switches worth recording
TRIES = 48  # default budget per round for the solver and the player; --tries overrides it
UNTAGGED_TRIES = 16  # budget of the hand-played games from before play.py wrote each reply's round
# Kind terms (Wikipedia category members, Wikidata classes, medical lists) are on for scored games: at 48 tries
# they add +12.9 +/- 2.7 points per game on pooled dev and -0.2 +/- 5.0 on days 101-156 (try-budget.md)
KIND_TERMS_ENV = ("KRILLION_FACT_KINDS", "POINTS6_KIND_TERMS")
KIND_TERMS_POLICY = "points6"  # points7 would score these terms with the fact model, which was not fitted for them
FULL_MARGIN = timedelta(minutes=15)  # solving plus playing
PLAY_MARGIN = timedelta(minutes=8)  # playing only
SOLVE_TIMEOUT_S = 45 * 60
PLAY_TIMEOUT_S = 12 * 60
FETCH_ATTEMPTS, FETCH_PAUSE_S = 4, 20
ARCHIVE_PROMPTS_WAIT_MS = 15_000
SOLVER_PARTS = ("guesses.json", "adaptive.npz", "scores.json")  # copied for each play
PLAY_PARTS = ("replies.json", "typed.json", "reveal.json")


class DailyRunError(RuntimeError):
    """The run cannot go on; the message says why."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class RunLog:
    """Prints and appends to data/live/day-<N>.daily.log. Lines that mention a receipt are never written."""

    def __init__(self, day: int) -> None:
        self.path = LIVE_DIR / f"day-{day}.daily.log"

    def __call__(self, text: str) -> None:
        line = "(line withheld)" if "receipt" in text.lower() else text
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp(utc_now())} {line}\n")


def logged(log: RunLog, body: Callable[[], int]) -> int:
    """Run a command's body; a failure also goes into the day's log before it ends the program."""
    try:
        return body()
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise


# ---- pure parts ------------------------------------------------------------------------------------------------

def to_prompts_file(prompts: object) -> list[dict]:
    """The site's prompts ({id, text}) as the list the solver reads ({round, text})."""
    if not isinstance(prompts, list) or not prompts:
        raise DailyRunError("the site returned no prompts")
    if not all(isinstance(p, dict) and p.get("id") and isinstance(p.get("text"), str) for p in prompts):
        raise DailyRunError("the site's prompts have an unexpected shape")
    return [{"round": p["id"], "text": p["text"]} for p in prompts]


def check_time_left(resets_at: str, now: datetime, margin: timedelta) -> None:
    resets = datetime.fromisoformat(resets_at.replace("Z", "+00:00"))
    if now + margin > resets:
        raise DailyRunError(f"not started: the game changes at {stamp(resets)}, less than "
                            f"{int(margin.total_seconds() // 60)} minutes from now ({stamp(now)})")


def play_name(base: str, ledger: list[dict]) -> str:
    """`base`, or base-2, base-3 ... when the ledger already refers to files of that name."""
    taken = {r["name"] for r in ledger}
    return next(n for n in (base, *(f"{base}-{k}" for k in range(2, 1000))) if n not in taken)


def apply_kind_terms(wanted: bool, policy: str) -> str:
    """Set (or clear) the kind-term switches for the solver and player subprocesses, which inherit them. A value
    already in the environment is replaced. Returns the setting in words, for the log."""
    on = wanted and policy == KIND_TERMS_POLICY
    for name in KIND_TERMS_ENV:
        if on:
            os.environ[name] = "1"
        else:
            os.environ.pop(name, None)
    if on:
        return "kind terms on"
    return "kind terms off (--no-kind-terms)" if not wanted else f"kind terms off (only {KIND_TERMS_POLICY} uses them)"


def solver_options(tries: int) -> dict:
    return {"adaptive": "learned", "tries": tries, **{k: os.environ[k] for k in SOLVER_ENV if k in os.environ}}


def solve_stem(day: int, policy: str, forced: bool, ledger: list[dict]) -> str:
    """Name of the prompts file to solve from; the solver names its outputs after it. A forced run, or one whose
    outputs a recorded play already points to, gets its own name so that it replaces nothing."""
    recorded = {name for r in ledger for name in r["files"]}
    return f"day-{day}-forced" if forced or f"day-{day}.{policy}.guesses.json" in recorded else f"day-{day}"


def make_record(day: int, date: str | None, kind: str, policy: str, options: dict, name: str, result: dict,
                files: list[str], commit: str | None, started: str | None, finished: str, forced: bool,
                tries: int, imported: bool = False) -> dict:
    return {"day": day, "date": date, "kind": kind, "policy": policy, "solver_options": options, "commit": commit,
            "tries_budget": tries, **result, "started": started, "finished": finished, "forced": forced,
            "imported": imported, "attempt": 1, "retry": False, "status": "finished", "name": name, "files": files}


def started_record(ledger: list[dict], day: int, date: str | None, kind: str, policy: str, options: dict, name: str,
                   files: list[str], commit: str | None) -> dict:
    """The record of a play about to begin. Earlier plays of this kind that never finished make it a retry."""
    forced = L.find_play(ledger, day, (kind,)) is not None
    earlier = [r for r in L.unfinished_plays(ledger, day) if r["kind"] == kind and r["forced"] == forced]
    return {"day": day, "date": date, "kind": kind, "policy": policy, "solver_options": options, "commit": commit,
            "tries_budget": options["tries"], "score": None, "tiers": [], "tries_used": [], "better_than": None,
            "started": stamp(utc_now()), "finished": None, "forced": forced, "imported": False,
            "attempt": len(earlier) + 1, "retry": bool(earlier), "status": L.STARTED, "name": name, "files": files}


# ---- steps -----------------------------------------------------------------------------------------------------

def fetch_today() -> dict:
    request = urllib.request.Request(f"{SITE}/api/today", headers={"User-Agent": USER_AGENT})
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                today = json.load(response)
            break
        except (OSError, ValueError) as exc:  # the PC may just have woken up without a network
            if attempt == FETCH_ATTEMPTS:
                raise DailyRunError(f"cannot fetch {SITE}/api/today: {type(exc).__name__}: {exc}") from exc
            time.sleep(FETCH_PAUSE_S)
    if not isinstance(today, dict) or not isinstance(today.get("dayNumber"), int) or "resetsAt" not in today:
        raise DailyRunError("/api/today has an unexpected shape")
    return today


def git_commit() -> str | None:
    done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() or None


def run_logged(command: list[str], log: RunLog, timeout_s: int) -> int:
    """Run a project script with this Python, copying its output to the log. Returns the exit code."""
    log("$ python " + " ".join(command))
    process = subprocess.Popen([sys.executable, "-X", "utf8", *command], cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, "PYTHONUNBUFFERED": "1"})
    timer = threading.Timer(timeout_s, process.kill)
    timer.start()
    try:
        for line in process.stdout:
            log("  " + line.rstrip())
        code = process.wait()
    finally:
        timed_out = not timer.is_alive()
        timer.cancel()
    if timed_out and code != 0:
        log(f"stopped after {timeout_s} s")
    return code


def write_prompts(stem: str, prompts: list[dict]) -> None:
    L.write_json_atomic(LIVE_DIR / f"{stem}.json", prompts)


def stem_for(day: int, policy: str, forced: bool) -> str:
    """solve_stem, with the day's prompts in place under that name."""
    stem = solve_stem(day, policy, forced, L.load_ledger(RUNS_PATH))
    if stem != f"day-{day}":
        write_prompts(stem, json.loads((LIVE_DIR / f"day-{day}.json").read_text(encoding="utf-8")))
    return stem


def solve(day: int, policy: str, log: RunLog, tries: int, forced: bool = False) -> tuple[Path, Path]:
    """Blind solve: the solver gets the prompts file and nothing else about the day."""
    stem = stem_for(day, policy, forced)
    command = ["scripts/live/solve.py", "--prompts", f"data/live/{stem}.json", "--policy", policy,
               "--adaptive", "learned", "--tries", str(tries)]
    started = time.time()
    code = run_logged(command, log, SOLVE_TIMEOUT_S)
    outputs = (LIVE_DIR / f"{stem}.{policy}.guesses.json", LIVE_DIR / f"{stem}.{policy}.adaptive.npz")
    require_outputs("the solver", code, outputs, started)
    return outputs


def solve_popularity(day: int, replies: Path, log: RunLog, tries: int, forced: bool = False) -> Path:
    stem = stem_for(day, "pop", forced)
    command = ["scripts/live/solve.py", "--prompts", f"data/live/{stem}.json", "--policy", "pop",
               "--replies", str(replies), "--tries", str(tries)]
    started = time.time()
    code = run_logged(command, log, SOLVE_TIMEOUT_S)
    guesses = LIVE_DIR / f"{stem}.pop.guesses.json"
    require_outputs("the popularity solver", code, (guesses,), started)
    return guesses


def require_outputs(who: str, code: int, outputs: tuple[Path, ...], started: float) -> None:
    if code != 0:
        raise DailyRunError(f"{who} failed with exit code {code}")
    stale = [p.name for p in outputs if not p.exists() or p.stat().st_mtime < started - 2]
    if stale:
        raise DailyRunError(f"{who} did not write {', '.join(stale)}")


def move_aside(name: str, log: RunLog) -> str:
    """Keep files of an earlier attempt under a new name instead of overwriting them. Returns that name."""
    aside = f"{name}.incomplete-{utc_now().strftime('%Y%m%dT%H%M%S%fZ')}"
    for part in (*PLAY_PARTS, *SOLVER_PARTS):
        path = LIVE_DIR / f"{name}.{part}"
        if path.exists():
            path.replace(LIVE_DIR / f"{aside}.{part}")
            log(f"kept an earlier unfinished {path.name} as {aside}.{part}")
    return aside


def set_aside_unfinished(day: int, kind: str, log: RunLog) -> list[dict]:
    """Free the names of this day's plays of this kind that never finished; their records stay. Returns the ledger."""
    ledger = L.load_ledger(RUNS_PATH)
    for old in L.unfinished_plays(ledger, day):
        if old["kind"] != kind or ".incomplete-" in old["name"]:
            continue
        aside = move_aside(old["name"], log)
        record = {**old, "name": aside, "files": [p.name for p in sorted(LIVE_DIR.glob(f"{aside}.*"))]}
        ledger = L.replaced(ledger, old["name"], record)
        L.write_json_atomic(RUNS_PATH, ledger)
        log(f"the {kind} play started {old['started']} did not finish; the next one is marked as a retry")
    return ledger


def keep_inputs(name: str, inputs: tuple[Path, ...]) -> tuple[Path, ...]:
    """Copy the solver's outputs to this play's own names, so that a later solve cannot replace them."""
    stem = inputs[0].name.removesuffix(".guesses.json")
    copies = []
    for part in SOLVER_PARTS:
        source = inputs[0].with_name(f"{stem}.{part}")
        if source in inputs or (part == "scores.json" and source.exists()):
            copies.append(Path(shutil.copy2(source, LIVE_DIR / f"{name}.{part}")))
    return tuple(copies)


def read_result(day: int, name: str, tries: int = TRIES) -> dict | None:
    """The result of a finished play of this day, or None if there is no finished game in its replies file."""
    replies = fresh.read_json(LIVE_DIR / f"{name}.replies.json")
    if replies is None or not L.is_complete(replies):
        return None
    if L.played_day(replies) != day:
        raise DailyRunError(f"{name}.replies.json is a game of day {L.played_day(replies)}, not day {day}; not recorded")
    return L.compute_result(replies, [p["id"] for p in L.played_game(replies)["prompts"]], tries)


def play_files(name: str, inputs: tuple[Path, ...]) -> list[str]:
    outputs = [LIVE_DIR / f"{name}.{part}" for part in PLAY_PARTS]
    return [p.name for p in (*inputs, *outputs) if p.exists()]


def finish_record(name: str, result: dict, finished: str) -> dict:
    """Turn the started record of this name into a finished one, in a freshly read ledger."""
    ledger = L.load_ledger(RUNS_PATH)
    begun = next(r for r in ledger if r["name"] == name and not L.is_finished(r))
    inputs = tuple(LIVE_DIR / file for file in begun["files"])
    record = {**begun, **result, "finished": finished, "status": "finished", "files": play_files(name, inputs),
              "forced": L.find_play(ledger, begun["day"], (begun["kind"],)) is not None}
    L.write_json_atomic(RUNS_PATH, L.replaced(ledger, name, record))
    return record


def written_at(name: str) -> str:
    return stamp(datetime.fromtimestamp((LIVE_DIR / f"{name}.replies.json").stat().st_mtime, timezone.utc))


def recover_finished(day: int, log: RunLog) -> list[dict]:
    """Record the games that ended although the run died before writing their result."""
    recovered = []
    for begun in L.unfinished_plays(L.load_ledger(RUNS_PATH), day):
        result = read_result(day, begun["name"], begun["tries_budget"])
        if result is not None:
            recovered.append(finish_record(begun["name"], result, written_at(begun["name"])))
            log("recorded a finished play that a stopped run had left; " + describe(recovered[-1]))
    return recovered


def play_and_record(day: int, date: str | None, kind: str, policy: str, base_name: str, inputs: tuple[Path, ...],
                    source_args: list[str], log: RunLog, options: dict) -> dict:
    """Play with prepared guesses (and the adaptive file, if there is one). The ledger holds a started record from
    before the game opens, and the finished one afterwards."""
    # an interrupted run's game may have ended by itself while this run was solving
    done = next((r for r in recover_finished(day, log) if r["kind"] == kind and not r["forced"]), None)
    if done is not None:
        return done
    ledger = set_aside_unfinished(day, kind, log)
    name = play_name(base_name, ledger)
    move_aside(name, log)
    kept = keep_inputs(name, inputs)
    command = ["scripts/play.py", *source_args, "--guesses", str(kept[0]), "--tries", str(options["tries"]),
               "--name", name]
    if len(inputs) > 1:
        command += ["--adaptive", str(kept[1])]
    begun = started_record(ledger, day, date, kind, policy, options, name, [p.name for p in kept], git_commit())
    L.write_json_atomic(RUNS_PATH, L.with_record(ledger, begun))
    code = run_logged(command, log, PLAY_TIMEOUT_S)
    result = read_result(day, name, options["tries"])
    if result is None:
        raise DailyRunError(f"the game {name} did not finish (play.py exit code {code}); it stays in the ledger as "
                            "started, and the next run plays again, marked as a retry")
    record = finish_record(name, result, stamp(utc_now()))
    log(describe(record))
    if code != 0:
        log(f"warning: play.py ended with exit code {code} after the game had finished")
    return record


def describe(record: dict) -> str:
    return (f"day {record['day']} {record['kind']}{L.flags(record)}: score {record['score']}, better than {record['better_than']}%, "
            f"tiers {record['tiers']}, tries {record['tries_used']}")


def import_unrecorded(day: int, date: str | None, kind: str, policy: str, name: str, log: RunLog,
                      tries: int | None) -> dict | None:
    """Record a finished first play made by hand (files present, not in the ledger) instead of playing over it.
    tries: the budget given with --tries; None = TRIES, or UNTAGGED_TRIES for replies without rounds."""
    ledger = L.load_ledger(RUNS_PATH)
    known = L.find_play(ledger, day, (kind,)) or any(r["name"] == name for r in ledger)
    if tries is None:
        tagged = L.rounds_tagged(fresh.read_json(LIVE_DIR / f"{name}.replies.json") or [])
        tries = TRIES if tagged else UNTAGGED_TRIES
    result = None if known else read_result(day, name, tries)
    if result is None:
        return None
    # its own copies of the solver's files if it has them, else the day's
    stems = (name, f"day-{day}.{policy}")
    stem = next((s for s in stems if (LIVE_DIR / f"{s}.guesses.json").exists()), stems[1])
    inputs = tuple(LIVE_DIR / f"{stem}.{part}" for part in SOLVER_PARTS)
    record = make_record(day, date, kind, policy, {"note": "played by hand, options not recorded"}, name, result,
                         play_files(name, inputs), None, None, written_at(name), forced=False, tries=tries,
                         imported=True)
    L.write_json_atomic(RUNS_PATH, L.with_record(ledger, record))
    log("recorded the first play already made by hand; " + describe(record))
    return record


def keep_fresh(day: int, date: str | None, source: str, log: RunLog) -> None:
    """Copy the day into data/fresh/ if an earlier run recorded a play but did not get that far."""
    plays = [r for r in L.load_ledger(RUNS_PATH) if r["day"] == day and L.is_finished(r)]
    if fresh.lacks(day, [name for r in plays for name in r["files"]]):
        fresh.add(day, date, source)
        log(f"day {day}: data/fresh/ was missing files of a recorded play; added")


def require_reveal(day: int, name: str) -> None:
    if fresh.read_json(LIVE_DIR / f"{name}.reveal.json") is None:
        raise DailyRunError(f"day {day} is played and recorded, but its reveal was not captured")


def run_lock():
    return L.run_lock(RUNS_PATH.with_name(LOCK_NAME))


# ---- commands --------------------------------------------------------------------------------------------------

def run_today(args: argparse.Namespace) -> int:
    with run_lock():
        today = fetch_today()
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        log = RunLog(today["dayNumber"])
        log(f"policy {args.policy}, {args.tries} tries, " + apply_kind_terms(not args.no_kind_terms, args.policy))
        return logged(log, lambda: today_steps(args, today, log))


def today_steps(args: argparse.Namespace, today: dict, log: RunLog) -> int:
    day, date = today["dayNumber"], today["date"]
    write_prompts(f"day-{day}", to_prompts_file(today.get("prompts")))
    if args.dry_run:
        return dry_run_today(args, day, log)
    recover_finished(day, log)
    known = L.find_play(L.load_ledger(RUNS_PATH), day, ("first",))
    if known and not args.force:
        log(f"day {day} already has a first play (score {known['score']}); nothing to do (--force plays again)")
        keep_fresh(day, date, "daily", log)
        return 0
    first = import_unrecorded(day, date, "first", args.policy, f"day-{day}-first", log, args.given_tries)
    if first is None or args.force:
        check_time_left(today["resetsAt"], utc_now(), FULL_MARGIN)
        inputs = solve(day, args.policy, log, args.tries, args.force)
        check_time_left(today["resetsAt"], utc_now(), PLAY_MARGIN)
        first = play_and_record(day, date, "first", args.policy, f"day-{day}-first", inputs,
                                ["daily", "--signed-out"], log, solver_options(args.tries))
    fresh.add(day, date, "daily")
    if args.pop_replay:
        replay_by_popularity(today, first, log, args.tries, args.force)
        fresh.add(day, date, "daily")
    return 0


def dry_run_today(args: argparse.Namespace, day: int, log: RunLog) -> int:
    known = L.find_play(L.load_ledger(RUNS_PATH), day, ("first",))
    if not args.force and (known or read_result(day, f"day-{day}-first") is not None):
        log(f"day {day} was already played; dry run stops here")
        return 0
    solve(day, args.policy, log, args.tries, args.force)
    log("dry run: solved, not played")
    return 0


def replay_by_popularity(today: dict, first: dict, log: RunLog, tries: int, forced: bool) -> None:
    day = today["dayNumber"]
    check_time_left(today["resetsAt"], utc_now(), PLAY_MARGIN)
    guesses = solve_popularity(day, LIVE_DIR / f"{first['name']}.replies.json", log, tries, forced)
    check_time_left(today["resetsAt"], utc_now(), PLAY_MARGIN)
    play_and_record(day, today["date"], "pop-replay", "pop", f"day-{day}-pop", (guesses,),
                    ["daily", "--signed-out"], log, {"tries": tries, "popularity_from": first["name"]})


def archive_payload(url: str, status: int, body: object, day: int) -> dict | None:
    """The archive reply for this very day, if this is it. The page may also load today's prompts: not those."""
    if url.split("?")[0] != f"{SITE}/api/archive/{day}" or status != 200 or not isinstance(body, dict):
        return None
    if not isinstance(body.get("prompts"), list) or body.get("game", day) != day:
        return None
    return body


def capture_archive_prompts(day: int) -> dict:
    """Open the archive signed in, choose the day and read its prompts. Clicks no start button."""
    from dive import choose_archive_day
    from play import SETTLE_MS
    from session import signed_in_context
    captured: list[dict] = []
    statuses: list[int] = []

    def on_response(response) -> None:
        if response.url.split("?")[0] != f"{SITE}/api/archive/{day}":
            return
        statuses.append(response.status)
        try:
            payload = archive_payload(response.url, response.status, response.json(), day)
        except Exception:  # not JSON, or the body is gone: the status is reported below
            return
        if payload is not None:
            captured.append(payload)

    with signed_in_context() as context:
        page = context.pages[0] if context.pages else context.new_page()
        page.on("response", on_response)
        page.goto(f"{SITE}/archive", wait_until="domcontentloaded")
        page.wait_for_timeout(SETTLE_MS)
        choose_archive_day(page, day)
        for _ in range(ARCHIVE_PROMPTS_WAIT_MS // 250):
            if captured:
                break
            page.wait_for_timeout(250)
    if not captured:
        raise DailyRunError(f"no prompts for archive day {day} (replies seen: {statuses or 'none'}); a 402 means "
                            "the saved sign-in is not active, none means the prompts load only after the start button")
    return captured[0]


def check_archive_day_is_new(day: int) -> None:
    if (ARCHIVE_REVEALS / f"archive-{day}.json").exists():
        raise DailyRunError(f"day {day} is in the development data (data/reveals/archive), so it is not a fresh game")
    if any(row["day"] == day for row in fresh.read_json(fresh.INDEX_PATH) or []):
        raise DailyRunError(f"day {day} is already in data/fresh/index.json, so this would not be a first play")


def run_archive(args: argparse.Namespace, capture: Callable[[int], dict] = capture_archive_prompts) -> int:
    with run_lock():
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        log = RunLog(args.day)
        log(f"policy {args.policy}, {args.tries} tries, " + apply_kind_terms(not args.no_kind_terms, args.policy))
        return logged(log, lambda: archive_steps(args, capture, log))


def archive_steps(args: argparse.Namespace, capture: Callable[[int], dict], log: RunLog) -> int:
    day, name = args.day, f"day-{args.day}-archive"
    if not args.dry_run:
        recover_finished(day, log)
    known = L.find_play(L.load_ledger(RUNS_PATH), day, L.FIRST_KINDS)
    if known:
        log(f"day {day} already has a first play ({known['kind']}, score {known['score']}); nothing to do")
        if known["kind"] == "archive-first" and not args.dry_run:
            keep_fresh(day, known["date"], "archive", log)
        return 0
    check_archive_day_is_new(day)
    if read_result(day, name) is not None:  # a finished game that is not in the ledger: never open the day again
        if args.dry_run:
            log(f"day {day} was already played; dry run stops here")
            return 0
        date = L.played_game(fresh.read_json(LIVE_DIR / f"{name}.replies.json")).get("date")
        record = import_unrecorded(day, date, "archive-first", args.policy, name, log, args.given_tries)
    else:
        payload = capture(day)
        date = payload.get("date")
        write_prompts(f"day-{day}", to_prompts_file(payload["prompts"]))
        inputs = solve(day, args.policy, log, args.tries)
        if args.dry_run:
            log("dry run: solved, not played")
            return 0
        record = play_and_record(day, date, "archive-first", args.policy, name, inputs,
                                 ["archive", "--game", str(day)], log, solver_options(args.tries))
    fresh.add(day, date, "archive")
    require_reveal(day, record["name"])
    return 0


def run_report(args: argparse.Namespace) -> int:
    print(L.report(L.load_ledger(RUNS_PATH)))
    return 0


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    today = commands.add_parser("today", help="play today's game signed out")
    today.add_argument("--pop-replay", action="store_true", help="then play again ordered by the day's answer counts")
    today.add_argument("--force", action="store_true", help="play even if the day has a first play (marked forced)")
    today.set_defaults(run=run_today)
    archive = commands.add_parser("archive", help="play a past day on the signed-in account")
    archive.add_argument("--day", type=int, required=True)
    archive.set_defaults(run=run_archive)
    for sub in (today, archive):
        sub.add_argument("--dry-run", action="store_true", help="solve but do not play")
        sub.add_argument("--policy", choices=POLICIES, default="points6")
        sub.add_argument("--tries", type=positive, default=None, help=f"budget per round (default {TRIES})")
        sub.add_argument("--no-kind-terms", action="store_true",
                         help="solve without the kind index terms (only points6 uses them)")
    commands.add_parser("report", help="print the ledger").set_defaults(run=run_report)
    args = parser.parse_args(argv)
    if args.command != "report":
        args.given_tries, args.tries = args.tries, args.tries or TRIES
    return args


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    try:
        return args.run(args)
    except Exception as exc:  # one clear line for the scheduled run's log, and a failing exit code
        print(f"{stamp(utc_now())} daily_run {args.command} failed: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
