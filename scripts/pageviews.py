"""Attach English Wikipedia page views to every answer.

Reads one monthly page-view file published by Wikimedia
(dumps.wikimedia.org/other/pageview_complete/monthly/...-user.bz2), keeps the
English Wikipedia titles that match an answer, and writes
data/dataset/pageviews.npy: one row per answer (prompts.jsonl order) with

  0 log10(1 + views of the article titled exactly like the answer)
  1 log10(1 + views of the most viewed article with that name, counting
    "Name (something)" variants)
  2 number of such variants
  3 1 if any article matched
  4 log10(1 + views of the variant whose bracket shares a word with the
    prompt), e.g. "Mercury (planet)" for "Name a planet"; 0 if none

Matching is by title only, ignoring case. It is a rough stand-in for proper
entity linking.

Run: python scripts/pageviews.py [path-to-bz2]
"""

from __future__ import annotations

import bz2
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from build_dataset import DATASET_DIR, PROMPTS_PATH

DEFAULT_DUMP = Path(r"D:\Data\krillion-solved\wikipedia\pageviews-202611-user.bz2")
MATCHES_PATH = DATASET_DIR / "pageviews_titles.json"
PAGEVIEWS_PATH = DATASET_DIR / "pageviews.npy"
WIKI_PREFIX = b"en.wikipedia "
VARIANT_PATTERN = re.compile(r"^(.*\S)\s+\(([^()]+)\)$")
WORD_PATTERN = re.compile(r"[a-z0-9]+")
STOP_WORDS = frozenset("a an the of or and in on to for from with by name that is not".split())
PROGRESS_EVERY_LINES = 50_000_000


def name_key(text: str) -> str:
    return " ".join(text.replace("_", " ").lower().split())


def split_title(title: str) -> tuple[str, str]:
    """'Mercury (planet)' -> ('mercury', 'planet'); 'Mercury' -> ('mercury', '')."""
    key = name_key(title)
    match = VARIANT_PATTERN.match(key)
    return (match.group(1), match.group(2)) if match else (key, "")


def scan_dump(dump: Path, wanted: set[str]) -> dict[str, dict[str, int]]:
    """Views per wanted name, keyed by bracket text ('' = the plain title)."""
    found: dict[str, dict[str, int]] = {}
    started = time.monotonic()
    with bz2.open(dump, "rb") as handle:
        for number, line in enumerate(handle):
            if number and number % PROGRESS_EVERY_LINES == 0:
                print(f"  {number // 1_000_000}M lines, {len(found)} names matched, {time.monotonic() - started:.0f}s", flush=True)
            if not line.startswith(WIKI_PREFIX):
                continue
            parts = line.split(b" ")
            if len(parts) < 5:
                continue
            try:
                title = parts[1].decode("utf-8")
                views = int(parts[4])
            except (UnicodeDecodeError, ValueError):
                continue
            whole = name_key(title)
            base, bracket = split_title(title)
            # A title like "Help! (album)" may itself be an answer; count it both ways.
            for name, variant in {(whole, ""), (base, bracket)}:
                if name in wanted:
                    slot = found.setdefault(name, {})
                    slot[variant] = slot.get(variant, 0) + views
    return found


def prompt_words(text: str) -> frozenset[str]:
    words = set(WORD_PATTERN.findall(text.lower())) - STOP_WORDS
    return frozenset(words | {w[:-1] for w in words if w.endswith("s") and len(w) > 3})


def answer_row(views: dict[str, int] | None, words: frozenset[str]) -> tuple[float, float, float, float, float]:
    if not views:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    matching = [count for bracket, count in views.items() if bracket and words & set(WORD_PATTERN.findall(bracket))]
    return (
        float(np.log10(1 + views.get("", 0))),
        float(np.log10(1 + max(views.values()))),
        float(sum(1 for bracket in views if bracket)),
        1.0,
        float(np.log10(1 + max(matching))) if matching else 0.0,
    )


def main() -> int:
    dump = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DUMP
    if not PROMPTS_PATH.exists():
        print("Dataset missing. Run scripts/build_dataset.py first.", file=sys.stderr)
        return 1
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]

    if MATCHES_PATH.exists():
        found = json.loads(MATCHES_PATH.read_text(encoding="utf-8"))
        print(f"using saved matches for {len(found)} names")
    else:
        if not dump.exists():
            print(f"Page-view file not found: {dump}", file=sys.stderr)
            return 1
        wanted = {name_key(answer) for row in rows for answer in row["answers"]}
        print(f"scanning {dump.name} for {len(wanted)} distinct names...", flush=True)
        found = scan_dump(dump, wanted)
        temporary = MATCHES_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
        temporary.replace(MATCHES_PATH)

    table = np.zeros((sum(len(r["answers"]) for r in rows), 5), dtype=np.float32)
    position = 0
    for row in rows:
        words = prompt_words(row["text"])
        for answer in row["answers"]:
            table[position] = answer_row(found.get(name_key(answer)), words)
            position += 1
    np.save(PAGEVIEWS_PATH, table)
    print(f"{100 * float(table[:, 3].mean()):.1f}% of answers matched an article; wrote {PAGEVIEWS_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
