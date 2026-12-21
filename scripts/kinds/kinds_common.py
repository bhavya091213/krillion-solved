"""Shared pieces of the kind index: paths, schema, key normalising, tree expansion and the part-file writer.

A part file holds one row per (kind key, member key) with the member's depth below the kind (1 = direct).
Synonyms / entry terms of a kind repeat its member rows under the synonym's key with kind_is_synonym=True.
Downloaded files are data only: the builders parse them and never execute anything from them.
"""
from __future__ import annotations

import os
import re
import sys
from collections import deque
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "coverage"))
from cov_common import norm_key, plural_variants  # noqa: E402,F401

DATA = Path(os.environ.get("KINDS_DATA", r"D:\Data\krillion-solved\kinds"))
RAW = DATA / "raw"
INDEX = DATA / "index"

MAX_MEMBERS = 20_000   # broader kinds (whole trees such as "Anatomy") are not stored
SCHEMA = pa.schema([
    ("source", pa.string()), ("kind_key", pa.string()), ("kind_label", pa.string()),
    ("kind_is_synonym", pa.bool_()), ("member_key", pa.string()), ("member_label", pa.string()),
    ("depth", pa.int16()), ("n_members", pa.int32()),
])
_DIGIT = re.compile(r"\d")


def uninvert(label: str) -> str:
    """MeSH style 'Injuries, Athletic' -> 'Athletic Injuries', 'Muscle, Smooth, Vascular' -> 'Vascular Smooth
    Muscle'; labels with digits (chemical names) or more than three parts are left alone."""
    s = label.strip()
    parts = [p.strip() for p in s.split(",")]
    if len(parts) == 1 or len(parts) > 3 or _DIGIT.search(s) or not all(parts):
        return s
    return " ".join(reversed(parts))


def kind_keys(label: str, synonyms: list[str]) -> list[tuple[str, str, bool]]:
    """(key, label, is_synonym) for a kind: its label first, then distinct synonym keys (inverted forms both ways)."""
    out, seen = [], set()
    main = uninvert(label)
    for i, lab in enumerate([label] + list(synonyms)):
        for form in dict.fromkeys([uninvert(lab), lab]):
            k = norm_key(form)
            if k and k not in seen:
                seen.add(k)
                out.append((k, form, i > 0 or form != main))
    return out


def descendants(children: dict[str, list[str]], start: list[str], cap: int = MAX_MEMBERS) -> dict[str, int] | None:
    """Breadth-first closure: node -> minimal depth (start nodes have depth 1). None when it passes cap."""
    depth = {s: 1 for s in start}
    q = deque(start)
    while q:
        n = q.popleft()
        d = depth[n] + 1
        for c in children.get(n, ()):
            if c not in depth:
                depth[c] = d
                if len(depth) > cap:
                    return None
                q.append(c)
    return depth


class PartWriter:
    """Buffers rows and writes the part file sorted by kind_key (so lookups can prune row groups)."""

    def __init__(self, source: str):
        self.source = source
        self.cols: dict[str, list] = {f.name: [] for f in SCHEMA}
        self.tables: list[pa.Table] = []
        self.kinds = 0

    def add_kind(self, label: str, synonyms: list[str], members: dict[str, int], member_label: dict[str, str],
                 self_key: str | None = None) -> None:
        best: dict[str, tuple[int, str]] = {}
        for m, d in members.items():
            lab = member_label.get(m)
            k = norm_key(lab) if lab else ""
            if k and k != self_key and (k not in best or d < best[k][0]):
                best[k] = (d, lab)
        if not best:
            return
        self.kinds += 1
        n = len(best)
        items = sorted(best.items(), key=lambda kv: (kv[1][0], kv[0]))
        for key, lab, syn in kind_keys(label, synonyms):
            c = self.cols
            c["source"] += [self.source] * n
            c["kind_key"] += [key] * n
            c["kind_label"] += [lab] * n
            c["kind_is_synonym"] += [syn] * n
            c["member_key"] += [k for k, _ in items]
            c["member_label"] += [v[1] for _, v in items]
            c["depth"] += [min(v[0], 32767) for _, v in items]
            c["n_members"] += [n] * n
        if len(self.cols["source"]) >= 500_000:
            self._flush()

    def _flush(self) -> None:
        if self.cols["source"]:
            self.tables.append(pa.table(self.cols, schema=SCHEMA))
        self.cols = {f.name: [] for f in SCHEMA}

    def close(self) -> Path:
        INDEX.mkdir(parents=True, exist_ok=True)
        self._flush()
        t = pa.concat_tables(self.tables) if self.tables else SCHEMA.empty_table()
        self.tables = []
        t = t.sort_by([("kind_key", "ascending"), ("depth", "ascending"), ("member_key", "ascending")])
        path = INDEX / f"{self.source}.parquet"
        pq.write_table(t, path, row_group_size=65_536, compression="zstd")
        print(f"{self.source}: {self.kinds} kinds, {t.num_rows} rows, "
              f"{len(set(t['kind_key'].to_pylist()))} kind keys -> {path}", flush=True)
        return path
