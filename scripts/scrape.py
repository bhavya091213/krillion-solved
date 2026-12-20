"""Collect Krillion answer sets: finish dives and save each one's reveal.

For every game in the chosen range that is not saved yet, opens it in a tab of
the signed-in browser (typing nothing; each round times out), then stores the
reveal the site loads: every accepted answer per prompt, with its tier.
Several tabs play different games at the same time.

Output: data/reveals/<source>/<source>-NNN.json (git-ignored). Safe to re-run;
saved games are skipped.

Usage:
  python scripts/scrape.py archive --start 1 --end 10 --max 10
  python scripts/scrape.py unlimited --max 200 --tabs 4
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import BrowserContext
from playwright.sync_api import Error as PlaywrightError

from common import ROOT
from dive import SOURCES, Capture, DiveError, DiveRun, Source
from session import NotSignedInError, is_signed_in, signed_in_context

REVEALS_DIR = ROOT / "data" / "reveals"
EXPECTED_ROUNDS = 7
DEFAULT_TABS = 4
MAX_TABS = 12
DEFAULT_STAGGER_RANGE = (4.0, 9.0)
MAX_CONSECUTIVE_FAILURES = 3
LOOP_STEP_MS = 500
SETTLE_AFTER_REVEAL_MS = 1500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=sorted(SOURCES))
    parser.add_argument("--start", type=int, default=1, help="first game number")
    parser.add_argument("--end", type=int, default=None, help="last game number (default: newest)")
    parser.add_argument("--max", type=int, default=5, help="most games to play in this run")
    parser.add_argument("--tabs", type=int, default=DEFAULT_TABS, help="games played at once")
    parser.add_argument("--pause-min", type=float, default=DEFAULT_STAGGER_RANGE[0],
                        help="shortest wait between opening two games, seconds")
    parser.add_argument("--pause-max", type=float, default=DEFAULT_STAGGER_RANGE[1])
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    args = parser.parse_args()
    if args.start < 1 or args.max < 1 or args.pause_min < 0 or args.pause_max < args.pause_min:
        parser.error("check --start, --max and the pause range")
    if args.end is not None and args.end < args.start:
        parser.error("--end must not be smaller than --start")
    if not 1 <= args.tabs <= MAX_TABS:
        parser.error(f"--tabs must be between 1 and {MAX_TABS}")
    return args


def reveal_path(source: Source, game: int) -> Path:
    return REVEALS_DIR / source.name / f"{source.name}-{game:03d}.json"


def validate(capture: Capture, source: Source, game: int) -> dict:
    """Check the captured reveal looks complete and return the record to store."""
    label = f"{source.name} #{game}"
    reveal = capture.reveal if isinstance(capture.reveal, dict) else {}
    rounds = reveal.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != EXPECTED_ROUNDS:
        raise DiveError(f"{label}: reveal has no {EXPECTED_ROUNDS} rounds.")
    for position, entry in enumerate(rounds, start=1):
        answers = entry.get("answers") if isinstance(entry, dict) else None
        if not isinstance(answers, list) or not answers:
            raise DiveError(f"{label}: round {position} has no answers.")
        if not all(
            isinstance(a, dict) and isinstance(a.get("answer"), str) and a.get("tier")
            for a in answers
        ):
            raise DiveError(f"{label}: round {position} has malformed answers.")
    return {
        "source": source.name,
        "game": game,
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": capture.meta,
        "reveal": reveal,
    }


def save(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)


def describe(record: dict) -> str:
    rounds = record["reveal"]["rounds"]
    return f"{sum(len(r['answers']) for r in rounds)} answers across {len(rounds)} prompts"


class Scrape:
    """Keeps up to `tabs` games playing at once until the range or the budget runs out."""

    def __init__(self, context: BrowserContext, source: Source, args: argparse.Namespace) -> None:
        self.context = context
        self.source = source
        self.args = args
        self.next_game = args.start
        self.end: int | None = args.end
        self.opened = 0
        self.saved = 0
        self.consecutive_failures = 0
        self.active: list[DiveRun] = []
        self.next_open_at = 0.0

    def _next_unsaved_game(self) -> int | None:
        while self.end is None or self.next_game <= self.end:
            game = self.next_game
            self.next_game += 1
            if not reveal_path(self.source, game).exists():
                return game
        return None

    def _may_open(self) -> bool:
        if self.opened >= self.args.max or len(self.active) >= self.args.tabs:
            return False
        # Until the newest game number is known, play one game at a time to learn it.
        if self.end is None and self.active:
            return False
        return time.monotonic() >= self.next_open_at

    def _open_one(self) -> bool:
        game = self._next_unsaved_game()
        if game is None:
            return False
        run = DiveRun(self.context.new_page(), self.source, game)
        self.opened += 1
        self.active.append(run)
        self.next_open_at = time.monotonic() + random.uniform(self.args.pause_min, self.args.pause_max)
        try:
            run.open()
        except (DiveError, PlaywrightError) as exc:
            self._fail(run, exc)
        return True

    def _finish(self, run: DiveRun) -> None:
        run.page.wait_for_timeout(SETTLE_AFTER_REVEAL_MS)  # let the completion calls go out
        record = validate(run.capture, self.source, run.game)
        save(record, reveal_path(self.source, run.game))
        self.saved += 1
        self.consecutive_failures = 0
        last = (run.capture.meta or {}).get("lastGame")
        if self.end is None and isinstance(last, int):
            self.end = last
        print(f"saved {run.label}: {describe(record)} in {run.elapsed():.0f}s", flush=True)
        self._retire(run)

    def _fail(self, run: DiveRun, exc: Exception) -> None:
        self.consecutive_failures += 1
        print(f"FAILED {run.label}: {exc}", flush=True)
        self._retire(run)

    def _retire(self, run: DiveRun) -> None:
        if run not in self.active:
            return
        self.active.remove(run)
        run.close()
        try:
            run.page.close()
        except PlaywrightError as exc:
            print(f"  (could not close tab for {run.label}: {exc})", flush=True)

    def _step_all(self) -> None:
        for run in list(self.active):
            try:
                if run.step():
                    self._finish(run)
            except (DiveError, PlaywrightError) as exc:
                self._fail(run, exc)

    def run(self) -> int:
        keeper = self.context.pages[0]  # stays open so the browser never has zero tabs
        more_to_open = True
        while self.active or more_to_open:
            if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                print("Stopping after repeated failures.", file=sys.stderr)
                return 1
            if more_to_open and self.opened >= self.args.max:
                more_to_open = False
            if more_to_open and self._may_open():
                more_to_open = self._open_one()
            self._step_all()
            keeper.wait_for_timeout(LOOP_STEP_MS)
        return 0


def main() -> int:
    args = parse_args()
    source = SOURCES[args.source]
    try:
        with signed_in_context(headless=not args.headed) as context:
            page = context.pages[0] if context.pages else context.new_page()
            if not is_signed_in(page):
                print("Not signed in. Run: python scripts/login.py", file=sys.stderr)
                return 2
            scrape = Scrape(context, source, args)
            started = time.monotonic()
            code = scrape.run()
    except NotSignedInError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    minutes = (time.monotonic() - started) / 60
    print(f"Done: {scrape.saved} new game(s) saved under {REVEALS_DIR / source.name} in {minutes:.1f} min.")
    return code


if __name__ == "__main__":
    sys.exit(main())
