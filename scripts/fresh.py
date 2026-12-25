"""Keep every freshly played game in one place: data/fresh/.

A "fresh" game is one played from prompt text alone, after the models were
built: it is in no training, validation or test split. Its files must stay out
of data/reveals/, because build_dataset.py would fold anything there into the
development set.

    python scripts/fresh.py add 158 --date 2026-12-20 --source daily
    python scripts/fresh.py list

`add` copies the day's files from data/live/ (prompts, every set of guesses,
what was typed, the game's replies, the reveal if captured) into
data/fresh/day-<N>/ and rewrites data/fresh/index.json, one record per game.
Run it again after a late reveal arrives; it refreshes the record.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from common import ROOT

LIVE_DIR = ROOT / "data" / "live"
FRESH_DIR = ROOT / "data" / "fresh"
INDEX_PATH = FRESH_DIR / "index.json"
SUFFIXES = (
    ".json",  # prompts
    ".guesses.json",  # trained solver
    ".scores.json",
    ".chat.json",  # chat model, first briefing
    ".chat2.json",  # chat model, re-briefed
    ".play.json",  # the order actually queued for typing
    ".typed.json",
    ".replies.json",
    ".reveal.json",
    ".popularity.json",
    ".daily.log",
)
# daily_run.py: one set of files per policy, and one per play (-first, -pop, -archive, and -first-2 ... if forced)
PATTERNS = (
    ".points*.*",
    ".pop.*",
    "-first*.json",
    "-first*.npz",
    "-pop*.json",
    "-archive*.json",
    "-archive*.npz",
)
# The play whose answers and score stand for the day: the first one, never a popularity replay.
FIRST_PLAYS = ("-first", "", "-archive")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def submissions(replies: list[dict] | None) -> list[dict]:
    """Each answer the game judged, in order, without the signed receipts."""
    rows = []
    for reply in replies or []:
        body = reply.get("body") or {}
        if reply.get("method") == "POST" and reply.get("url", "").endswith("/submit"):
            rows.append({k: body[k] for k in ("accepted", "answer", "tier", "score", "quip", "correction") if k in body})
    return rows


def counted_accepts(replies: list[dict] | None) -> list[dict]:
    """The accepted answers that count: one per round, the first (older files do not name the round)."""
    kept: list[dict] = []
    rounds: set[str] = set()
    for reply in replies or []:
        body, round_id = reply.get("body"), reply.get("round")
        if not submissions([reply]) or not isinstance(body, dict) or not body.get("accepted") or round_id in rounds:
            continue
        kept.append(body)
        if round_id:
            rounds.add(round_id)
    return kept


def write_index(rows: list[dict]) -> None:
    temp = INDEX_PATH.with_name(INDEX_PATH.name + ".tmp")
    temp.write_text(json.dumps(sorted(rows, key=lambda row: row["day"]), indent=1), encoding="utf-8")
    os.replace(temp, INDEX_PATH)


def lacks(day: int, names: list[str]) -> bool:
    """Whether the index misses this day, or one of these files that is there to copy."""
    row = next((row for row in read_json(INDEX_PATH) or [] if row["day"] == day), None)
    return row is None or any(name not in row["files"] and (LIVE_DIR / name).is_file() for name in names)


def day_files(day: int) -> list[Path]:
    """Every file of the day to keep, without the temporary and unfinished ones."""
    named = [LIVE_DIR / f"day-{day}{suffix}" for suffix in SUFFIXES]
    matched = [path for pattern in PATTERNS for path in sorted(LIVE_DIR.glob(f"day-{day}{pattern}"))]
    kept = [p for p in dict.fromkeys(named + matched) if p.is_file() and p.suffix != ".tmp"]
    return [p for p in kept if ".incomplete-" not in p.name]


def first_non_empty(folder: Path, day: int, ending: str):
    """The first of the day's plays that has this file with something in it."""
    found = (read_json(folder / f"day-{day}{play}{ending}") for play in FIRST_PLAYS)
    return next((value for value in found if value), None)


def add(day: int, date: str | None, source: str) -> dict:
    target = FRESH_DIR / f"day-{day}"
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for origin in day_files(day):
        shutil.copy2(origin, target / origin.name)
        copied.append(origin.name)
    if not copied:
        raise FileNotFoundError(f"no files for day {day} in {LIVE_DIR}")

    replies = first_non_empty(target, day, ".replies.json")
    accepted = counted_accepts(replies)
    reveal = first_non_empty(target, day, ".reveal.json")
    record = {
        "day": day,
        "date": date,
        "source": source,
        "prompts": read_json(target / f"day-{day}.json"),
        "submissions": submissions(replies),
        "score": sum(row.get("score", 0) for row in accepted),
        "krillions_hit": sum(row.get("tier") == "krillion" for row in accepted),
        "reveal_captured": bool(reveal),
        "files": copied,
    }
    write_index([row for row in (read_json(INDEX_PATH) or []) if row["day"] != day] + [record])
    return record


def show() -> None:
    for row in read_json(INDEX_PATH) or []:
        reveal = "reveal saved" if row["reveal_captured"] else "NO reveal yet"
        print(f"day {row['day']} ({row['date']}, {row['source']}): score {row['score']}, "
              f"Krillions {row['krillions_hit']}/{len(row['prompts'] or [])}, {reveal}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    add_parser = commands.add_parser("add")
    add_parser.add_argument("day", type=int)
    add_parser.add_argument("--date")
    add_parser.add_argument("--source", choices=("daily", "archive"), default="daily")
    commands.add_parser("list")
    args = parser.parse_args()
    if args.command == "add":
        add(args.day, args.date, args.source)
    show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
