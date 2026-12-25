"""The ledger of played days (data/fresh/runs.json) and the result of one play. No network, no browser.

One record per play. Kinds are kept apart: "first" (today's game, prompt text only), "archive-first" (a past day,
prompt text only) and "pop-replay" (a second play ordered by the day's answer counts, never a first play).

A record is written with status "started" before the game opens and replaced by the finished record afterwards. One
that stays "started" is a play that crashed or timed out; the next play of that day and kind is marked as a retry.
Records without a status (older files) are finished.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

KINDS = ("first", "pop-replay", "archive-first")
FIRST_KINDS = ("first", "archive-first")
TARGET_SCORE = 500
STARTED = "started"


class LockedError(RuntimeError):
    """Another run holds the lock."""


@contextmanager
def run_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on this file. The operating system drops it when the process ends, however it ends,
    so a leftover lock file blocks nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            _lock(handle)
        except OSError as exc:
            raise LockedError(f"another daily_run is at work (it holds {path}); not started") from exc
        yield  # closing the file releases the lock


def _lock(handle) -> None:
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def load_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ledger, list):
        raise ValueError(f"{path} is not a list of records")
    return ledger


def is_finished(record: dict) -> bool:
    return record.get("status") != STARTED


def find_play(ledger: list[dict], day: int, kinds: tuple[str, ...]) -> dict | None:
    """The day's counted (finished, not forced) play of one of these kinds, if recorded."""
    return next((r for r in ledger if r["day"] == day and r["kind"] in kinds and is_finished(r)
                 and not r.get("forced")), None)


def unfinished_plays(ledger: list[dict], day: int) -> list[dict]:
    return [r for r in ledger if r["day"] == day and not is_finished(r)]


def with_record(ledger: list[dict], record: dict) -> list[dict]:
    """A new ledger with the record added. A second play of the same day and kind must be marked forced."""
    if record["kind"] not in KINDS:
        raise ValueError(f"unknown kind {record['kind']!r}")
    if not record.get("forced") and find_play(ledger, record["day"], (record["kind"],)):
        raise ValueError(f"day {record['day']} already has a {record['kind']} record")
    return [*ledger, record]


def replaced(ledger: list[dict], name: str, record: dict) -> list[dict]:
    """A new ledger where this record takes the place of the started record of that name."""
    return with_record([r for r in ledger if is_finished(r) or r["name"] != name], record)


def is_complete(replies: list[dict]) -> bool:
    return any(r["status"] == 200 and r["url"].endswith("/complete") for r in replies)


def played_game(replies: list[dict]) -> dict:
    """The reply that opened the game played: /api/archive/<N> gives game, /api/today gives dayNumber. An archive
    page may load today's prompts too, and a daily page may reload after the day changes, so archive and earliest win."""
    bodies = [r["body"] for r in replies if isinstance(r["body"], dict) and isinstance(r["body"].get("prompts"), list)]
    games = [b for b in bodies if "game" in b] + [b for b in bodies if "game" not in b and "dayNumber" in b]
    return games[0] if games else {}


def played_day(replies: list[dict]) -> int | None:
    game = played_game(replies)
    return game.get("game", game.get("dayNumber"))


def _submits(replies: list[dict]) -> list[dict]:
    return [r for r in replies if r["method"] == "POST" and r["url"].endswith("/submit")]


def _judged(replies: list[dict]) -> list[dict]:
    return [r for r in _submits(replies) if isinstance(r["body"], dict) and isinstance(r["body"].get("accepted"), bool)]


def rounds_tagged(replies: list[dict]) -> bool:
    """False for files from before play.py wrote each reply's round."""
    return all(r.get("round") for r in _judged(replies))


def _with_rounds(judged: list[dict], round_ids: list[str], budget: int) -> tuple[list[tuple[str, dict]], bool]:
    """Pair each judged answer with its round. Files from before play.py tagged replies have no round: there the
    round moves on at each acceptance, or after more rejections than the budget (the page sends one submit itself
    when the clock runs out). That is only certain when every round was won."""
    if rounds_tagged(judged):
        return [(r["round"], r["body"]) for r in judged], False
    pairs, k, tries = [], 0, 0
    for reply in judged:
        pairs.append((round_ids[min(k, len(round_ids) - 1)], reply["body"]))
        tries += 1
        if reply["body"]["accepted"] or tries > budget:
            k, tries = k + 1, 0
    return pairs, True


def compute_result(replies: list[dict], round_ids: list[str], budget: int) -> dict:
    """Score, tier and tries per round (in round order) and betterThan, from the game's own replies. A round counts
    one accepted answer, its first; double_accept says there was another. score_uncertain says a submit has no
    readable verdict, or the game ended without any."""
    judged = _judged(replies)
    pairs, inferred = _with_rounds(judged, round_ids, budget)
    typed = [rid for (rid, _), reply in zip(pairs, judged) if not reply.get("auto")]
    accepted = [(rid, body) for rid, body in pairs if body["accepted"]]
    won = dict(reversed(accepted))  # the first of a round wins
    better = [r["body"]["betterThan"] for r in replies
              if r["url"].endswith("/complete") and isinstance(r["body"], dict) and "betterThan" in r["body"]]
    return {
        "score": sum(body.get("score", 0) for body in won.values()),
        "tiers": [won[rid].get("tier") if rid in won else None for rid in round_ids],
        "tries_used": [min(typed.count(rid), budget) for rid in round_ids],
        "better_than": better[-1] if better else None,
        "rounds_inferred": inferred and len(won) < len(round_ids),
        "double_accept": len(accepted) > len(won),
        "score_uncertain": len(judged) < len(_submits(replies)) or (is_complete(replies) and not judged),
    }


def summary_line(name: str, records: list[dict]) -> str:
    scores = [r["score"] for r in records]
    if not scores:
        return f"{name}: none"
    hits = sum(s >= TARGET_SCORE for s in scores)
    return f"{name}: {len(scores)} played, mean score {sum(scores) / len(scores):.1f}, {TARGET_SCORE}+ in {hits}"


def flags(record: dict) -> str:
    """What a reader must know about this play, e.g. " (retry, attempt 2)"; empty for a plain one."""
    notes = [("forced", record.get("forced")), ("not finished", not is_finished(record)),
             (f"retry, attempt {record.get('attempt')}", record.get("retry")),
             ("score uncertain", record.get("score_uncertain")), ("two accepted in a round", record.get("double_accept"))]
    return "".join(f" ({text})" for text, applies in notes if applies)


def averages(name: str, plays: list[dict]) -> list[str]:
    """All counted plays, and once more without the retried ones if there are any."""
    clean = [r for r in plays if not r.get("retry")]
    lines = [summary_line(name, plays)]
    return lines if len(clean) == len(plays) else [*lines, summary_line(f"{name} without retries", clean)]


def report(ledger: list[dict]) -> str:
    """The ledger as a table, then the first plays only. Forced and unfinished plays are listed, never averaged."""
    header = ("day", "date", "kind", "policy", "commit", "score", "tiers", "betterThan")
    rows = [header]
    for r in sorted(ledger, key=lambda r: (r["day"], str(r["started"] or r["finished"]))):
        score, better = (str(r[key]) if is_finished(r) else "-" for key in ("score", "better_than"))
        rows.append((str(r["day"]), str(r["date"]), r["kind"] + flags(r), r["policy"], str(r["commit"]), score,
                     " ".join(t or "-" for t in r["tiers"]), better))
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    table = ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows]
    counted = [r for r in ledger if is_finished(r) and not r.get("forced")]
    return "\n".join([*table, "",
                      *averages("first plays", [r for r in counted if r["kind"] == "first"]),
                      *averages("archive first plays", [r for r in counted if r["kind"] == "archive-first"])])
