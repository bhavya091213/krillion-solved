"""Streaming, resumable Wikidata dump extractor (works while the dump is still downloading).

    .venv\\Scripts\\python.exe scripts\\wikidata\\extract.py [--follow] [--workers 3] [--limit-lines N]

One process decompresses the gzip (zlib.decompressobj, multi-member aware) and cuts it into blobs
of complete lines; a small process pool parses them with orjson; results are reassembled in dump
order and written as Parquet shards (part-NNNNN.parquet for kept items, aux-NNNNN.parquet for the
class-tree stubs of dropped items) under D:\\Data\\krillion-solved\\wikidata\\table\\.
progress.json records lines_done and the shard list; a restart re-decompresses from the beginning
and skips the first lines_done lines without parsing them.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from wd_parse import parse_batch  # noqa: E402
from wd_schema import FINAL_SIZE, LOG_DIR, RAW, SHARD_ROWS  # noqa: E402
from wd_shards import ShardBuilder, load_progress, save_progress  # noqa: E402
from wd_stream import IDLE, StreamState, iter_blobs  # noqa: E402

IDLE_FLUSH_ROWS = 100_000
IDLE_FLUSH_S = 600


def make_logger(path: Path | None):
    fh = open(path, "a", encoding="utf-8", buffering=1) if path else None

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        if fh:
            fh.write(line + "\n")
    return log


class Stats:
    def __init__(self, state: StreamState, prog: dict):
        self.state = state
        self.t0 = time.time()
        self.lines_parsed = 0
        self.kept = 0
        self.aux = 0
        self.bad = 0
        self.busy_s = 0.0       # wall time not spent waiting for the download
        self.busy_bytes = 0     # compressed bytes read while busy
        self.base_lines = prog["lines_done"]
        self.kept_before = sum(s["rows"] for s in prog["shards"])

    def snapshot(self) -> dict:
        el = max(time.time() - self.t0, 1e-9)
        return {
            "compressed_read": self.state.compressed_read, "lines_seen": self.state.lines_seen,
            "lines_parsed_this_run": self.lines_parsed, "kept_this_run": self.kept,
            "kept_total": self.kept_before + self.kept, "aux_this_run": self.aux, "bad": self.bad,
            "elapsed_s": round(el), "waits": self.state.waits, "resyncs": list(self.state.resyncs),
            "entities_per_s_busy": round(self.lines_parsed / max(self.busy_s, 1e-9)),
            "compressed_mb_per_s_busy": round(self.busy_bytes / 1e6 / max(self.busy_s, 1e-9), 2),
        }


def run(args) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = make_logger(Path(args.log) if args.log else LOG_DIR / "extract.log")
    prog = load_progress()
    if prog.get("done"):
        log("progress.json says the dump is fully extracted; nothing to do")
        return 0
    state = StreamState()
    stats = Stats(state, prog)
    builder = ShardBuilder(prog)
    skip = prog["lines_done"]
    known = {int(o): int(n) for o, n in prog.get("checkpoints", [])}
    start_off, start_lines = max(((o, n) for o, n in known.items() if n <= skip), key=lambda c: c[1], default=(0, 0))
    log(f"start: skip {skip:,} lines (seek to checkpoint offset {start_off:,} = line {start_lines:,}), "
        f"{len(prog['shards'])} shards already written, follow={args.follow}, workers={args.workers}")
    inflight: collections.deque = collections.deque()
    last_log = time.time()
    busy_mark, bytes_mark = time.time(), start_off
    skipping_logged = False

    def snap() -> dict:
        """Throughput snapshot; also records the gzip-member checkpoints for fast resume."""
        known.update({o: n for o, n in state.checkpoints})
        prog["checkpoints"] = sorted(known.items())
        return stats.snapshot()

    def drain_one():
        fut, end_line = inflight.popleft()
        main, aux, n, bad = fut.result()
        stats.lines_parsed += n
        stats.kept += main.num_rows
        stats.aux += aux.num_rows
        stats.bad += bad
        builder.add(main, aux, end_line)
        if builder.rows >= SHARD_ROWS:
            name = builder.flush(snap())
            log(f"wrote {name} (lines to {builder.start_line:,})")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in iter_blobs(RAW, FINAL_SIZE, skip, args.batch_mb << 20, args.follow, state, args.poll, log,
                               start_offset=start_off, start_lines=start_lines):
            if item == IDLE:
                stats.busy_s += time.time() - busy_mark
                stats.busy_bytes += state.compressed_read - bytes_mark
                while inflight:
                    drain_one()
                if builder.rows >= IDLE_FLUSH_ROWS or (builder.rows and time.time() - builder.last_flush > IDLE_FLUSH_S):
                    name = builder.flush(snap())
                    log(f"idle flush {name}")
                if state.waits % 10 == 1:
                    log(f"waiting for download: read {state.compressed_read / 1e9:.2f} GB  {stats.snapshot()}")
                busy_mark, bytes_mark = time.time() + args.poll, state.compressed_read
                continue
            start, blob = item
            if not skipping_logged and skip:
                log(f"skip done at {state.compressed_read / 1e9:.2f} GB compressed, {time.time() - stats.t0:.0f}s")
                skipping_logged = True
            end_line = start + blob.count(b"\n")
            inflight.append((pool.submit(parse_batch, blob), end_line))
            while len(inflight) >= args.workers * 2:
                drain_one()
            if time.time() - last_log > args.log_every:
                last_log = time.time()
                s = stats.snapshot()
                s["entities_per_s_busy"] = round(stats.lines_parsed / max(stats.busy_s + time.time() - busy_mark, 1e-9))
                s["compressed_mb_per_s_busy"] = round((stats.busy_bytes + state.compressed_read - bytes_mark) / 1e6
                                                      / max(stats.busy_s + time.time() - busy_mark, 1e-9), 2)
                log(f"progress {s}")
            if args.limit_lines and state.lines_seen - skip >= args.limit_lines:
                log(f"--limit-lines {args.limit_lines} reached")
                break
        while inflight:
            drain_one()
    stats.busy_s += max(time.time() - busy_mark, 0)
    stats.busy_bytes += state.compressed_read - bytes_mark
    name = builder.flush(snap())
    if name:
        log(f"final flush {name}")
    if state.finished and not args.limit_lines:
        prog["done"] = True
        save_progress(prog)
        log("dump fully extracted")
    log(f"end {stats.snapshot()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--follow", action="store_true", help="keep waiting for the file to grow to its final size")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch-mb", type=int, default=16, help="decompressed MiB per parser batch")
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between size checks in follow mode")
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--limit-lines", type=int, default=0, help="stop after this many new lines (testing)")
    ap.add_argument("--log", default="", help="log file (default logs/extract.log)")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
