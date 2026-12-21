"""Compact keyed lookup over the kind index part files, for serving (points6 kind providers).

kind_index.py loads every kind key by grouping all part rows (17.7M for wpcat: slow and several GB). This builds
one small key file, index/compact/keys.parquet (source, kind_key, kind_label, kind_is_synonym, n_members, row_lo,
row_hi: the key's row span in its sorted part file), and reads members by row group. The part files and
kind_index.py are not changed; resolution uses kind_index.candidate_keys (pure string variants).

    python scripts/kinds/kind_compact.py            -> D:/Data/krillion-solved/kinds/index/compact/keys.parquet
    CompactIndex().resolve("common sports injury")  -> ["sports injury"]
    CompactIndex().members(["sports injury"])       -> [(source, kind_label, member_label, member_key, depth), ...]
"""
from __future__ import annotations

import bisect
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kinds_common import INDEX  # noqa: E402
import kind_index  # noqa: E402

COMPACT = INDEX / "compact"
KEYS = COMPACT / "keys.parquet"


def build() -> None:
    t0 = time.time()
    COMPACT.mkdir(parents=True, exist_ok=True)
    parts = []
    for p in sorted(INDEX.glob("*.parquet")):
        t = pq.read_table(p, columns=["source", "kind_key", "kind_label", "kind_is_synonym", "n_members"])
        kk = t["kind_key"]
        assert pc.all(pc.greater_equal(kk.slice(1), kk.slice(0, len(kk) - 1))).as_py(), f"{p.name} not sorted"
        idx = pa.array(np.arange(len(t), dtype=np.int64))
        t = t.append_column("row", idx)
        g = t.group_by(["source", "kind_key", "kind_label", "kind_is_synonym"]).aggregate(
            [("n_members", "max"), ("row", "min"), ("row", "max")])
        parts.append(g.rename_columns(["source", "kind_key", "kind_label", "kind_is_synonym", "n_members",
                                       "row_lo", "row_hi"]))
        print(f"{p.name}: {len(t):,} rows, {len(g):,} kinds ({time.time() - t0:.0f}s)", flush=True)
    pq.write_table(pa.concat_tables(parts), KEYS)
    print("saved", KEYS, f"{time.time() - t0:.0f}s")


class CompactIndex:
    """kind_key -> [(source, kind_label, n_members, is_synonym, row_lo, row_hi)]; members read by row group."""

    def __init__(self, keys: Path = KEYS, index_dir: Path = INDEX):
        t = pq.read_table(keys)
        self.kinds: dict[str, list[tuple]] = {}
        for s, k, lab, syn, n, lo, hi in zip(*(t[c].to_pylist() for c in t.column_names)):
            self.kinds.setdefault(k, []).append((s, lab, int(n), bool(syn), int(lo), int(hi) + 1))
        self.files: dict[str, pq.ParquetFile] = {}
        self.starts: dict[str, list[int]] = {}
        for s in {r[0] for v in self.kinds.values() for r in v}:
            f = pq.ParquetFile(index_dir / f"{s}.parquet")
            md = f.metadata
            self.files[s] = f
            self.starts[s] = list(np.cumsum([0] + [md.row_group(i).num_rows for i in range(md.num_row_groups)]))

    def resolve(self, phrase: str) -> list[str]:
        for stage in kind_index.candidate_keys(phrase):
            hit = [k for k in stage if k in self.kinds]
            if hit:
                return hit
        return []

    def kinds_of(self, keys: list[str]) -> list[tuple]:
        return [r for k in keys for r in self.kinds.get(k, ())]

    def members(self, keys: list[str], sources: set[str] | None = None, max_depth: int | None = None,
                max_kind: int | None = None) -> list[tuple]:
        """(source, kind_label, member_label, member_key, depth, n_members), one per (source, member_key), shallowest
        first; kinds above max_kind members are skipped."""
        out, seen = [], {}
        for k in keys:
            for s, lab, n, _, lo, hi in self.kinds.get(k, ()):
                if (sources and s not in sources) or (max_kind and n > max_kind):
                    continue
                st = self.starts[s]
                g0, g1 = bisect.bisect_right(st, lo) - 1, bisect.bisect_right(st, hi - 1) - 1
                t = self.files[s].read_row_groups(list(range(g0, g1 + 1)),
                                                  columns=["kind_label", "member_label", "member_key", "depth"])
                t = t.slice(lo - st[g0], hi - lo)
                for kl, ml, mk, d in zip(*(t[c].to_pylist() for c in t.column_names)):
                    if kl != lab or (max_depth is not None and d > max_depth):
                        continue
                    j = seen.get((s, mk))
                    if j is None:
                        seen[(s, mk)] = len(out)
                        out.append((s, lab, ml, mk, int(d), n))
                    elif d < out[j][4]:
                        out[j] = (s, lab, ml, mk, int(d), n)
        return out


if __name__ == "__main__":
    build()
