"""Shard accumulation, atomic Parquet writes and the resumable progress file."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from wd_schema import PROGRESS, TABLE_DIR, arrow_schema


def load_progress() -> dict:
    if PROGRESS.exists():
        return json.loads(PROGRESS.read_text(encoding="utf-8"))
    return {"lines_done": 0, "shards": [], "done": False}


def save_progress(prog: dict) -> None:
    tmp = PROGRESS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(prog, indent=1), encoding="utf-8")
    os.replace(tmp, PROGRESS)


def _write(tables: list, kind: str, path: Path) -> int:
    table = pa.concat_tables(tables) if tables else arrow_schema(kind).empty_table()
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=3)
    os.replace(tmp, path)
    return table.num_rows


class ShardBuilder:
    """Collects worker tables in dump order and writes main/aux shards at batch boundaries."""

    def __init__(self, prog: dict):
        self.prog = prog
        self.main: list = []
        self.aux: list = []
        self.rows = 0
        self.start_line = prog["lines_done"]
        self.end_line = prog["lines_done"]
        self.last_flush = time.time()

    def add(self, main, aux, end_line: int) -> None:
        if main.num_rows:
            self.main.append(main)
        if aux.num_rows:
            self.aux.append(aux)
        self.rows += main.num_rows
        self.end_line = end_line

    def flush(self, stats: dict) -> str | None:
        if self.end_line == self.start_line:
            return None
        idx = len(self.prog["shards"])
        name = f"part-{idx:05d}"
        TABLE_DIR.mkdir(parents=True, exist_ok=True)
        n_main = _write(self.main, "main", TABLE_DIR / f"{name}.parquet")
        n_aux = _write(self.aux, "aux", TABLE_DIR / f"aux-{idx:05d}.parquet")
        self.prog["shards"].append({"name": name, "start_line": self.start_line, "end_line": self.end_line,
                                    "rows": n_main, "aux_rows": n_aux, "written": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.prog["lines_done"] = self.end_line
        self.prog["stats"] = stats
        save_progress(self.prog)
        self.main, self.aux = [], []
        self.rows = 0
        self.start_line = self.end_line
        self.last_flush = time.time()
        return name
