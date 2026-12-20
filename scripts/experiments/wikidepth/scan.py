"""One pass over the monthly page-view dump with a forgiving key.

Collects, for every answer's fuzzy key (see keys.py):
  en[key][bracket] = [desktop, mobile-web, mobile-app] views on en.wikipedia
  other[key] = [language bitmask, total views] over every non-English Wikipedia
               whose plain title has the same fuzzy key (no-download sitelink stand-in)
Writes data/experiments/wikidepth/scan.pkl.

Run: .venv/Scripts/python scripts/experiments/wikidepth/scan.py
"""

from __future__ import annotations

import bz2
import json
import pickle
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keys import fuzzy_key, split_title  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
DUMP = Path(r"D:\Data\krillion-solved\wikipedia\pageviews-202611-user.bz2")
OUT = ROOT / "data" / "experiments" / "wikidepth" / "scan.pkl"
CHUNK = 16 << 20
ACCESS = {b"desktop": 0, b"mobile-web": 1, b"mobile-app": 2}


def reader(q: queue.Queue) -> None:
    with bz2.open(DUMP, "rb") as handle:
        while True:
            data = handle.read(CHUNK)
            q.put(data)
            if not data:
                return


def main() -> int:
    wanted: set[str] = set()
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            for answer in json.loads(line)["answers"]:
                wanted.add(fuzzy_key(answer))
    wanted.discard("")
    print(f"{len(wanted)} distinct fuzzy keys", flush=True)

    en: dict[str, dict[str, list[int]]] = {}
    other: dict[str, list[int]] = {}
    langs: dict[bytes, int] = {}
    q: queue.Queue = queue.Queue(maxsize=6)
    threading.Thread(target=reader, args=(q,), daemon=True).start()
    started = time.monotonic()
    carry = b""
    lines = 0
    last_project = b""
    mode = 0  # 0 skip, 1 en, 2 other wikipedia
    bit = 0
    while True:
        data = q.get()
        if not data:
            break
        block = (carry + data).split(b"\n")
        carry = block.pop()
        lines += len(block)
        for line in block:
            sp = line.find(b" ")
            project = line[:sp]
            if project != last_project:
                last_project = project
                if project == b"en.wikipedia":
                    mode = 1
                elif project.endswith(b".wikipedia"):
                    mode = 2
                    bit = 1 << langs.setdefault(project, len(langs))
                else:
                    mode = 0
            if not mode:
                continue
            parts = line.split(b" ")
            if len(parts) < 5:
                continue
            try:
                title = parts[1].decode("utf-8")
                views = int(parts[4])
            except (UnicodeDecodeError, ValueError):
                continue
            if mode == 1:
                slot_index = ACCESS.get(parts[3], 0)
                base, bracket = split_title(title)
                whole_key = fuzzy_key(title)
                pairs = {(whole_key, ""), (fuzzy_key(base), bracket)}
                for name, variant in pairs:
                    if name in wanted:
                        slots = en.setdefault(name, {})
                        counts = slots.get(variant)
                        if counts is None:
                            counts = slots[variant] = [0, 0, 0]
                        counts[slot_index] += views
            else:
                if not title.isascii() and ord(title[0]) >= 0x250:
                    continue
                key = fuzzy_key(title)
                if key in wanted:
                    entry = other.get(key)
                    if entry is None:
                        other[key] = [bit, views]
                    else:
                        entry[0] |= bit
                        entry[1] += views
        if lines // 25_000_000 != (lines - len(block)) // 25_000_000:
            print(f"  {lines // 1_000_000}M lines, project {last_project[:20]!r}, en {len(en)}, other {len(other)}, "
                  f"{time.monotonic() - started:.0f}s", flush=True)
    print(f"done: {lines} lines, en {len(en)}, other {len(other)}, langs {len(langs)}, "
          f"{time.monotonic() - started:.0f}s", flush=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump({"en": en, "other": other, "langs": {k.decode(): v for k, v in langs.items()}}, handle, protocol=5)
    tmp.replace(OUT)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
