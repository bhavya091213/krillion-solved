"""Extract the same-day answer-popularity list from a saved replies file.

    python scripts/live/pop_extract.py data/fresh/day-159/day-159-points6.replies.json [--prompts P] [--out O]

A replies file is a JSON list of {url, method, status, body} written by the game runner. The
/api/answer-popularity body is {date, asOf, prompts: {p1: {answer: count, ...}, ...}}. The latest
snapshot (by asOf) in the file is kept. Only prompt id / text, answer, count and the snapshot time are
written: nothing else from the replies (in particular no receipt or token string from /api/submit) is
read beyond the popularity entries, copied or printed.

Default output: data/fresh/day-<N>/day-<N>.popularity.json next to the replies file, prompts from
day-<N>.json in the same folder.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

POP_PATH = "/api/answer-popularity"
ROUNDS = tuple(f"p{i}" for i in range(1, 8))
_DAY = re.compile(r"day-(\d+)")


class PopError(ValueError):
    """Malformed replies, popularity body or prompts file."""


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PopError(f"missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise PopError(f"not valid JSON: {path} ({exc.msg} at line {exc.lineno})") from exc


def day_of(path: Path) -> int:
    match = _DAY.search(path.name) or _DAY.search(path.parent.name)
    if not match:
        raise PopError(f"cannot read the day number from {path}")
    return int(match.group(1))


def load_prompts(path: Path) -> tuple[dict, ...]:
    """Prompts file: list of {round, text}. Returns an immutable tuple of dicts in file order."""
    data = _load_json(path)
    if not isinstance(data, list) or not data:
        raise PopError(f"prompts file is not a non-empty list: {path}")
    out = []
    for row in data:
        if not isinstance(row, dict) or not isinstance(row.get("round"), str) or not isinstance(row.get("text"), str):
            raise PopError(f"prompt row without string round/text in {path}")
        out.append({"round": row["round"], "text": row["text"]})
    if len({r["round"] for r in out}) != len(out):
        raise PopError(f"duplicate round ids in {path}")
    return tuple(out)


def validate_body(body) -> dict:
    """Check one popularity body; return {round: {answer: count}} (new dicts)."""
    if not isinstance(body, dict):
        raise PopError("popularity body is not an object")
    if not isinstance(body.get("asOf"), str) or not isinstance(body.get("prompts"), dict):
        raise PopError("popularity body lacks asOf (string) or prompts (object)")
    prompts = {}
    for rid, answers in body["prompts"].items():
        if not isinstance(answers, dict):
            raise PopError(f"popularity for {rid} is not an object")
        clean = {}
        for answer, count in answers.items():
            if not isinstance(answer, str) or not answer.strip():
                raise PopError(f"empty answer in {rid}")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise PopError(f"count for an answer in {rid} is not a non-negative integer")
            clean[answer] = count
        prompts[rid] = clean
    return prompts


def snapshots(replies) -> list[dict]:
    """All valid popularity snapshots in a replies list, oldest first. Reads popularity entries only."""
    if not isinstance(replies, list):
        raise PopError("replies file is not a JSON list")
    found = []
    for entry in replies:
        if not isinstance(entry, dict) or POP_PATH not in str(entry.get("url", "")):
            continue
        if entry.get("status") != 200:
            continue
        body = entry.get("body")
        found.append({"date": body.get("date") if isinstance(body, dict) else None,
                      "as_of": body.get("asOf") if isinstance(body, dict) else None,
                      "prompts": validate_body(body)})
    if not found:
        raise PopError("no answer-popularity reply with status 200 in the replies file")
    return sorted(found, key=lambda s: s["as_of"])


def played_tiers(replies) -> list[dict]:
    """[{answer, tier}] of accepted /api/submit replies, in order. Only the answer and tier fields are read."""
    if not isinstance(replies, list):
        raise PopError("replies file is not a JSON list")
    out = []
    for entry in replies:
        if not isinstance(entry, dict):
            continue
        body = entry.get("body")
        if ("/api/submit" in str(entry.get("url", "")) and isinstance(body, dict) and body.get("accepted") is True
                and isinstance(body.get("answer"), str) and isinstance(body.get("tier"), str)):
            out.append({"answer": body["answer"], "tier": body["tier"]})
    return out


def build(replies_path: Path, prompts_path: Path) -> dict:
    """The popularity record for one day (latest snapshot)."""
    snaps = snapshots(_load_json(replies_path))
    latest = snaps[-1]
    prompts = load_prompts(prompts_path)
    missing = [p["round"] for p in prompts if p["round"] not in latest["prompts"]]
    if missing:
        raise PopError(f"popularity lacks rounds {missing}")
    rounds = []
    for p in prompts:
        counts = latest["prompts"][p["round"]]
        rows = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        rounds.append({"round": p["round"], "text": p["text"], "total": sum(counts.values()),
                       "answers": [{"answer": a, "count": c} for a, c in rows]})
    return {"day": day_of(replies_path), "date": latest["date"], "as_of": latest["as_of"],
            "source": replies_path.name, "snapshots_in_file": len(snaps), "rounds": rounds}


def load_popularity(path: Path) -> dict:
    """Read and validate a .popularity.json file written by build()."""
    data = _load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("rounds"), list):
        raise PopError(f"popularity file lacks a rounds list: {path}")
    for rnd in data["rounds"]:
        if not isinstance(rnd, dict) or not isinstance(rnd.get("round"), str) or not isinstance(rnd.get("answers"), list):
            raise PopError(f"bad round entry in {path}")
        for row in rnd["answers"]:
            if (not isinstance(row, dict) or not isinstance(row.get("answer"), str)
                    or isinstance(row.get("count"), bool) or not isinstance(row.get("count"), int)):
                raise PopError(f"bad answer row in {rnd['round']} of {path}")
    return data


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replies", type=Path)
    ap.add_argument("--prompts", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    try:
        day = day_of(args.replies)
        prompts = args.prompts or args.replies.parent / f"day-{day}.json"
        out = args.out or args.replies.parent / f"day-{day}.popularity.json"
        if "reveals" in out.parts:
            raise PopError("refusing to write under data/reveals/")
        record = build(args.replies, prompts)
    except PopError as exc:
        print(f"pop_extract: {exc}", file=sys.stderr)
        return 2
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    sizes = ", ".join(f"{r['round']} {len(r['answers'])}/{r['total']}" for r in record["rounds"])
    print(f"wrote {out} (as of {record['as_of']}; answers/picks: {sizes})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
