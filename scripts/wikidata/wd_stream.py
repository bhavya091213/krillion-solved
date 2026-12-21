"""Stream the (possibly still growing, multi-member) gzip dump as blobs of complete lines.

The raw file is opened read-only and never written, moved or locked. A trailing partial line (or a
partial deflate block at the current end of a growing file) is held back until more bytes arrive.
"""

from __future__ import annotations

import os
import time
import zlib
from dataclasses import dataclass, field

READ_SIZE = 1 << 22  # 4 MiB compressed per read
IDLE = "IDLE"
# every member of the dump starts with this gzip header (deflate, no flags, mtime 0)
MEMBER_SIG = b"\x1f\x8b\x08\x00\x00\x00\x00\x00"


@dataclass
class StreamState:
    compressed_read: int = 0
    lines_seen: int = 0          # complete lines passed (skipped or yielded)
    finished: bool = False       # reached the final size and the end of the gzip stream
    waits: int = 0
    resyncs: list = field(default_factory=list)  # (bad chunk offset, resume offset)
    checkpoints: list = field(default_factory=list)  # (member offset, dump lines before it)
    started: float = field(default_factory=time.time)


def parse_patch(spec: str) -> tuple[int, str]:
    """'<start offset>:<path>' -> (start, path). The offset may contain '_' or ',' separators."""
    off, sep, path = spec.partition(":")
    if not sep or not path:
        raise ValueError(f"--patch expects <start offset>:<path>, got {spec!r}")
    return int(off.replace("_", "").replace(",", "")), path


class OverlayFile:
    """Read-only view of the raw file in which byte ranges are replaced by patch files.

    patches: [(start offset, path)]; patch i covers [start, start + size of the patch file). The raw file
    and the patch files are opened read-only; nothing is written. Supports the seek / read / size calls
    the streamer uses."""

    def __init__(self, raw_path, patches: list[tuple[int, str]]):
        self.raw = open(raw_path, "rb")
        self.patches = []
        for start, path in sorted(patches):
            fh = open(path, "rb")
            size = os.fstat(fh.fileno()).st_size
            if size == 0:
                raise ValueError(f"empty patch file {path}")
            if self.patches and start < self.patches[-1][1]:
                raise ValueError(f"patch {path} overlaps the previous patch")
            self.patches.append((start, start + size, fh))
        self.pos = 0

    def seek(self, off: int) -> None:
        self.pos = off

    def tell(self) -> int:
        return self.pos

    def size(self) -> int:
        return os.fstat(self.raw.fileno()).st_size

    def read(self, n: int) -> bytes:
        out = []
        end = self.pos + n
        while self.pos < end:
            patch = next(((s, e, fh) for s, e, fh in self.patches if s <= self.pos < e), None)
            if patch is not None:
                s, e, fh = patch
                fh.seek(self.pos - s)
                data = fh.read(min(end, e) - self.pos)
            else:
                nxt = min((s for s, _, _ in self.patches if s > self.pos), default=end)
                self.raw.seek(self.pos)
                data = self.raw.read(min(end, nxt) - self.pos)
            if not data:
                break
            out.append(data)
            self.pos += len(data)
        return b"".join(out)

    def close(self) -> None:
        self.raw.close()
        for _, _, fh in self.patches:
            fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_source(path, patches: list[tuple[int, str]] | None = None):
    """The raw file (plain read-only handle) or an OverlayFile when patches are given."""
    return OverlayFile(path, patches) if patches else open(path, "rb")


def source_size(fh) -> int:
    return fh.size() if isinstance(fh, OverlayFile) else os.fstat(fh.fileno()).st_size


def _valid_member(fh, off: int) -> bool:
    fh.seek(off)
    probe = fh.read(1 << 20)
    d = zlib.decompressobj(31)
    try:
        d.decompress(probe)
    except zlib.error:
        return False
    return True


def _resync(fh, start: int, follow: bool, poll_s: float, state: "StreamState"):
    """Generator: find the first offset > start where a gzip member that decompresses cleanly begins.
    Yields IDLE while waiting for a growing file; returns the offset (or None without --follow at EOF)."""
    pos = start + 1
    window = 8 << 20
    while True:
        fh.seek(pos)
        buf = fh.read(window + len(MEMBER_SIG))
        if len(buf) < len(MEMBER_SIG) + (1 << 20):
            if not follow:
                return None
            state.waits += 1
            yield IDLE
            time.sleep(poll_s)
            continue
        i = buf.find(MEMBER_SIG)
        while i >= 0:
            if _valid_member(fh, pos + i):
                return pos + i
            i = buf.find(MEMBER_SIG, i + 1)
        pos += window


def _nth_newline(buf: bytes, n: int) -> int:
    """Index just after the n-th newline in buf (n >= 1)."""
    pos = -1
    for _ in range(n):
        pos = buf.index(b"\n", pos + 1)
    return pos + 1


def iter_blobs(path, final_size: int, skip_lines: int, batch_bytes: int, follow: bool,
               state: StreamState, poll_s: float = 30.0, log=print, start_offset: int = 0,
               start_lines: int = 0, patches: list[tuple[int, str]] | None = None):
    """Yield (start_line, blob) for complete lines after the first skip_lines lines.

    In follow mode, yields IDLE (a str) each time it waits for the file to grow.
    start_offset / start_lines: resume from a checkpoint (first byte of a gzip member that begins at a
    line start, and the number of dump lines before it). Each such member start seen is appended to
    state.checkpoints as (offset, lines_before).
    patches: [(start offset, patch file)] byte ranges read from the patch files instead of the raw file."""
    dec = zlib.decompressobj(31)
    pending = b""
    pieces: list[bytes] = []
    psize = 0

    def at_member_start(off: int, out: list) -> None:
        tail = next((b for b in reversed([pending, *pieces, *out]) if b), b"\n")
        if tail.endswith(b"\n"):
            n = pending.count(b"\n") + sum(p.count(b"\n") for p in pieces) + sum(o.count(b"\n") for o in out)
            state.checkpoints.append((off, state.lines_seen + n))

    with open_source(path, patches) as fh:
        fh.seek(start_offset)
        state.compressed_read = start_offset
        state.lines_seen = start_lines
        while True:
            chunk = fh.read(READ_SIZE)
            if not chunk:
                size = source_size(fh)
                if state.compressed_read >= final_size and dec.eof and not dec.unused_data:
                    state.finished = True
                    break
                if not follow:
                    break
                if size > state.compressed_read:
                    continue
                state.waits += 1
                yield IDLE
                time.sleep(poll_s)
                continue
            chunk_start = state.compressed_read
            state.compressed_read += len(chunk)
            raw_len = len(chunk)
            out = []
            corrupt = False
            try:
                while chunk:
                    out.append(dec.decompress(chunk))
                    if dec.eof:
                        chunk = dec.unused_data
                        if chunk or state.compressed_read < final_size:
                            dec = zlib.decompressobj(31)
                            at_member_start(chunk_start + raw_len - len(chunk), out)
                    else:
                        chunk = b""
            except zlib.error as exc:
                corrupt = True
                log(f"corrupt gzip data in chunk at {chunk_start:,}: {exc}; resyncing to the next member")
            for o in out:
                if o:
                    pieces.append(o)
                    psize += len(o)
            if corrupt:
                # keep complete lines already decompressed, drop the truncated last line of the bad member
                pending = b"".join([pending, *pieces])
                pieces, psize = [], 0
                pending = pending[:pending.rfind(b"\n") + 1]
                off = yield from _resync(fh, chunk_start, follow, poll_s, state)
                if off is None:
                    log("no valid gzip member after the corruption (yet); stopping")
                    break
                state.resyncs.append((chunk_start, off))
                log(f"resynced at offset {off:,} (skipped {off - chunk_start:,} compressed bytes)")
                fh.seek(off)
                state.compressed_read = off
                dec = zlib.decompressobj(31)
                continue
            if len(pending) + psize < batch_bytes:
                continue
            pending = b"".join([pending, *pieces])
            pieces, psize = [], 0
            cut = pending.rfind(b"\n") + 1
            if cut == 0:
                continue
            blob, pending = pending[:cut], pending[cut:]
            n = blob.count(b"\n")
            if state.lines_seen + n <= skip_lines:
                state.lines_seen += n
                continue
            if state.lines_seen < skip_lines:
                blob = blob[_nth_newline(blob, skip_lines - state.lines_seen):]
                n = blob.count(b"\n")
                state.lines_seen = skip_lines
            start = state.lines_seen
            state.lines_seen += n
            yield start, blob
    # flush the remaining complete lines
    pending = b"".join([pending, *pieces])
    cut =pending.rfind(b"\n") + 1
    if cut:
        blob = pending[:cut]
        n = blob.count(b"\n")
        if state.lines_seen + n > skip_lines:
            if state.lines_seen < skip_lines:
                blob = blob[_nth_newline(blob, skip_lines - state.lines_seen):]
                state.lines_seen = skip_lines
            start = state.lines_seen
            state.lines_seen += blob.count(b"\n")
            yield start, blob
        else:
            state.lines_seen += n
    if state.finished and pending[cut:].strip() not in (b"", b"]"):
        log(f"warning: {len(pending) - cut} trailing bytes without newline at end of dump")
