"""One pass over the monthly page-view dump for the Wikipedia candidate pool.

Writes, under D:\\Data\\krillion-solved\\pool\\wiki\\:
  en_titles.tsv   every English Wikipedia main-namespace title seen in the month:
                  title \\t page_id (-1 = null) \\t desktop \\t mobile-web \\t mobile-app
                  (consecutive lines of the same title are summed; a title can still
                  appear twice if the dump splits it, the builder sums again)
  other_keys.bin  raw packed records (np.fromfile / np.memmap with OTHER_DTYPE), one row per non-English Wikipedia title whose first
                  character is Latin-ish (same rule as wikidepth/scan.py):
                  h (uint64 blake2b-8 of wikidepth fuzzy_key(title)), lang (uint16), views (uint32)
  other_langs.json  project name -> lang index
  scan.log        progress (when run with output redirected)

Single decompression thread plus one parsing thread; about 50 minutes.
Run: .venv\\Scripts\\python scripts\\pool\\scan_wiki.py
"""

from __future__ import annotations

import bz2
import hashlib
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "wikidepth"))
from keys import fuzzy_key  # noqa: E402

DUMP = Path(r"D:\Data\krillion-solved\wikipedia\pageviews-202611-user.bz2")
OUT = Path(r"D:\Data\krillion-solved\pool\wiki")
CHUNK = 16 << 20
ACCESS = {b"desktop": 0, b"mobile-web": 1, b"mobile-app": 2}
OTHER_DTYPE = np.dtype([("h", "<u8"), ("lang", "<u2"), ("views", "<u4")])
OTHER_BUFFER = 2_000_000

# English namespaces (and their aliases); compared lower-case, before the first ':'.
EN_NAMESPACES = frozenset(s.lower() for s in (
    "Talk User User_talk Wikipedia Wikipedia_talk WP WT Project Project_talk File File_talk Image "
    "Image_talk MediaWiki MediaWiki_talk Template Template_talk Help Help_talk Category Category_talk "
    "Portal Portal_talk Draft Draft_talk TimedText TimedText_talk Module Module_talk Special Media "
    "Book Book_talk Education_Program Education_Program_talk Gadget Gadget_talk Gadget_definition "
    "Gadget_definition_talk Topic MOS Event Event_talk"
).split())


def key_hash(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")


def is_main_namespace(title: str) -> bool:
    colon = title.find(":")
    return colon <= 0 or title[:colon].lower() not in EN_NAMESPACES


def reader(q: queue.Queue) -> None:
    with bz2.open(DUMP, "rb") if DUMP.suffix == ".bz2" else DUMP.open("rb") as handle:
        while True:
            data = handle.read(CHUNK)
            q.put(data)
            if not data:
                return


class OtherWriter:
    """Buffers (hash, lang, views) rows and appends them to a raw file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle = path.open("wb")
        self.buffer = np.empty(OTHER_BUFFER, OTHER_DTYPE)
        self.used = 0
        self.total = 0

    def add(self, h: int, lang: int, views: int) -> None:
        self.buffer[self.used] = (h, lang, min(views, 0xFFFFFFFF))
        self.used += 1
        if self.used == OTHER_BUFFER:
            self.flush()

    def flush(self) -> None:
        self.buffer[: self.used].tofile(self.handle)
        self.total += self.used
        self.used = 0

    def close(self) -> int:
        self.flush()
        self.handle.close()
        return self.total


def main() -> int:
    global DUMP, OUT
    if len(sys.argv) > 2:  # test hook: scan_wiki.py <dump> <outdir>
        DUMP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    en_tmp = OUT / "en_titles.tsv.tmp"
    raw_tmp = OUT / "other_keys.raw.tmp"
    en_out = en_tmp.open("w", encoding="utf-8", newline="\n")
    other = OtherWriter(raw_tmp)
    langs: dict[str, int] = {}

    q: queue.Queue = queue.Queue(maxsize=6)
    threading.Thread(target=reader, args=(q,), daemon=True).start()
    started = time.monotonic()
    carry = b""
    lines = en_titles = 0
    last_project = b""
    mode = 0  # 0 skip, 1 en, 2 other wikipedia
    lang = 0
    # current aggregation state (consecutive same-title lines)
    cur_title: bytes | None = None
    cur_counts = [0, 0, 0]
    cur_pid = -1

    def emit() -> None:
        nonlocal en_titles
        if cur_title is None:
            return
        try:
            title = cur_title.decode("utf-8")
        except UnicodeDecodeError:
            return
        if mode_of_cur == 1:
            if is_main_namespace(title) and "\t" not in title:
                en_out.write(f"{title}\t{cur_pid}\t{cur_counts[0]}\t{cur_counts[1]}\t{cur_counts[2]}\n")
                en_titles += 1
        else:
            if not title.isascii() and ord(title[0]) >= 0x250:
                return
            key = fuzzy_key(title)
            if key:
                other.add(key_hash(key), lang_of_cur, sum(cur_counts))

    mode_of_cur = 0
    lang_of_cur = 0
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
                emit()
                cur_title = None
                last_project = project
                if project == b"en.wikipedia":
                    mode = 1
                elif project.endswith(b".wikipedia"):
                    mode = 2
                    lang = langs.setdefault(project.decode(), len(langs))
                else:
                    mode = 0
            if not mode:
                continue
            parts = line.split(b" ")
            if len(parts) < 5:
                continue
            try:
                views = int(parts[4])
            except ValueError:
                continue
            title_b = parts[1]
            if title_b != cur_title:
                emit()
                cur_title = title_b
                cur_counts = [0, 0, 0]
                cur_pid = -1
                mode_of_cur = mode
                lang_of_cur = lang
            cur_counts[ACCESS.get(parts[3], 0)] += views
            if cur_pid < 0 and parts[2] != b"null":
                try:
                    cur_pid = int(parts[2])
                except ValueError:
                    pass
        if lines // 25_000_000 != (lines - len(block)) // 25_000_000:
            print(f"  {lines // 1_000_000}M lines, project {last_project[:20]!r}, en titles {en_titles}, "
                  f"other rows {other.total + other.used}, {time.monotonic() - started:.0f}s", flush=True)
    emit()
    en_out.close()
    total_other = other.close()
    en_tmp.replace(OUT / "en_titles.tsv")
    raw_tmp.replace(OUT / "other_keys.bin")
    (OUT / "other_langs.json").write_text(json.dumps(langs), encoding="utf-8")
    print(f"done: {lines} lines, en titles {en_titles}, other rows {total_other}, langs {len(langs)}, "
          f"{time.monotonic() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
