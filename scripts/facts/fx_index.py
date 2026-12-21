"""Compact cached fact index over the Wikidata table (scripts/wikidata). No language model of any kind.

Per committed shard (table/progress.json) three small files are cached under
D:/Data/krillion-solved/wikidata/cache/facts/ (rebuilt only when the source shard is newer):

  ent-NNNNN.parquet   items with >= 1 sitelink: qid, label, enwiki, alt (<= 4 aliases), n_sitelinks,
                      the fact properties (lists of QIDs), quantities and years
  edge-NNNNN.parquet  every P279 / P131 edge of the shard (all items + aux stubs): prop, child, parent
  keys-NNNNN.parquet  normalised name keys (cov_common.norm_key of label, aliases, enwiki) of the ent rows

FX.load() concatenates the shards listed in progress.json, so a newer (fuller) table needs no code change.

    python scripts/facts/fx_index.py build [--max-shards N]   # refresh the per-shard cache
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "coverage"))
from cov_common import norm_key, plural_variants  # noqa: E402

pa.set_cpu_count(3)
pa.set_io_thread_count(3)

_WD_ROOT = Path(r"D:\Data\krillion-solved\wikidata")


def _v2_ready(root: Path = _WD_ROOT) -> bool:
    """True only for a COMPLETE v2 slim index: table_v2/progress.json says done, its shard count equals its
    part-*.parquet file count, and cache/facts_v2/slim/n<shards:05d> (fx_slim.slim_dir) holds that many shards."""
    try:
        prog = json.loads((root / "table_v2" / "progress.json").read_text(encoding="utf-8"))
        n = len(prog["shards"]) if isinstance(prog["shards"], list) else int(prog["shards"])
        if prog.get("done") is not True or n <= 0 or len(list((root / "table_v2").glob("part-*.parquet"))) != n:
            return False
        slim = root / "cache" / "facts_v2" / "slim" / f"n{n:05d}"
        meta = json.loads((slim / "meta.json").read_text(encoding="utf-8"))
        return len(meta["shards"]) == n
    except Exception:  # noqa: BLE001 (missing or partial files: not ready, use v1)
        return False


# The complete v2 table and its cache are the default once they exist; v1 is the fallback.
_V2_READY = _v2_ready()
TABLE_DIR = Path(os.environ.get("WD_TABLE_DIR", str(_WD_ROOT / ("table_v2" if _V2_READY else "table"))))
CACHE_DIR = Path(os.environ.get("FX_CACHE_DIR", str(_WD_ROOT / "cache" / ("facts_v2" if _V2_READY else "facts"))))

LIST_PROPS = ["P31", "P279", "P361", "P17", "P30", "P131", "P495", "P27", "P106", "P641", "P413", "P54",
              "P118", "P463", "P166", "P175", "P161", "P57", "P50", "P86", "P170", "P178", "P123", "P136",
              "P1441", "P1080", "P674", "P37", "P36", "P1376", "P407", "P364", "P105"]
NUM_PROPS = ["P1082", "P2046", "P2044", "P2142", "P8687"]
TIME_PROPS = ["P571", "P577", "P576", "P569", "P570"]
EDGE_PROPS = ["P279", "P131"]
# schema v2 columns (table_v2): cached only when the source table has them, so a v1 table still builds
V2_LIST_PROPS = ["P527", "P150", "P47", "P38", "P1622", "P206", "P39", "P1344", "P272", "P400", "P449", "P264",
                 "P171"]
V2_NUM_PROPS = ["P2048", "P2043", "P2067"]
STR_PROPS = ["P1549"]  # demonyms (English strings); P1843 common names go into the key index only


def table_columns(table_dir: Path = TABLE_DIR) -> set[str]:
    names = _shard_names(table_dir, 1)
    return set(pq.read_schema(table_dir / f"{names[0]}.parquet").names) if names else set()


def cached_props(cache_dir: Path = CACHE_DIR) -> tuple[list[str], list[str], list[str]]:
    """(list props, number / time props, string props) present in the cached ent files of cache_dir."""
    fs = sorted(cache_dir.glob("ent-*.parquet"))
    names = set(pq.read_schema(fs[0]).names) if fs else set()
    return ([p for p in LIST_PROPS + V2_LIST_PROPS if p in names],
            [p for p in NUM_PROPS + V2_NUM_PROPS + TIME_PROPS if p in names],
            [p for p in STR_PROPS if p in names])


def _shard_names(table_dir: Path, max_shards: int | None = None) -> list[str]:
    prog = json.loads((table_dir / "progress.json").read_text(encoding="utf-8"))
    return [s["name"] for s in prog["shards"]][:max_shards]


def _fresh(dst: Path, src: Path) -> bool:
    return dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime


def _write(t: pa.Table, dst: Path) -> None:
    tmp = dst.with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, dst)


def _edges(t: pa.Table, prop: str) -> pa.Table:
    col = t[prop].combine_chunks()
    par = pc.list_flatten(col)
    idx = pc.list_parent_indices(col)
    child = pc.take(t["qid"].combine_chunks(), idx)
    return pa.table({"prop": pa.array(np.full(len(par), int(prop[1:]), np.uint16)), "child": child,
                     "parent": par.cast(pa.uint32())})


def _keys(ent: pa.Table) -> pa.Table:
    d = ent.select(["qid", "label", "enwiki", "alt"]).to_pydict()
    ks, qs = [], []
    for q, lab, ew, alt in zip(d["qid"], d["label"], d["enwiki"], d["alt"]):
        seen = set()
        for s in (lab, ew, *(alt or ())):
            k = norm_key(s) if s else ""
            if k and k not in seen:
                seen.add(k)
                ks.append(k)
                qs.append(q)
    return pa.table({"key": pa.array(ks, pa.string()), "qid": pa.array(qs, pa.uint32())})


def _common_name_keys(ent: pa.Table, have: pa.Table) -> pa.Table:
    """Keys of the P1843 English common names that are not already a key of the same item."""
    d = ent.select(["qid", "P1843"]).to_pydict()
    old = set(zip(have["key"].to_pylist(), have["qid"].to_pylist()))
    ks, qs = [], []
    for q, names in zip(d["qid"], d["P1843"]):
        for s in names or ():
            k = norm_key(s) if s else ""
            if k and (k, q) not in old:
                old.add((k, q))
                ks.append(k)
                qs.append(q)
    return pa.table({"key": pa.array(ks, pa.string()), "qid": pa.array(qs, pa.uint32())})


def build_shard(name: str, table_dir: Path = TABLE_DIR, cache_dir: Path = CACHE_DIR) -> bool:
    """Refresh the cache files of one shard; True when something was rebuilt."""
    num = name.split("-")[1]
    src, aux = table_dir / f"{name}.parquet", table_dir / f"aux-{num}.parquet"
    ent_p, edge_p, key_p = (cache_dir / f"{k}-{num}.parquet" for k in ("ent", "edge", "keys"))
    if _fresh(ent_p, src) and _fresh(edge_p, src) and _fresh(key_p, src):
        return False
    have = set(pq.read_schema(src).names)
    extra = [p for p in V2_LIST_PROPS + V2_NUM_PROPS + STR_PROPS + ["P1843"] if p in have]
    cols = ["qid", "label", "aliases", "enwiki", "n_sitelinks"] + LIST_PROPS + NUM_PROPS + TIME_PROPS + extra
    t = pq.read_table(src, columns=cols)
    edges = [_edges(t, p) for p in EDGE_PROPS]
    if aux.exists():
        a = pq.read_table(aux, columns=["qid", "P279"])
        edges.append(_edges(a, "P279"))
    _write(pa.concat_tables(edges), edge_p)
    ent = t.filter(pc.greater_equal(t["n_sitelinks"], 1))
    alt = pc.list_slice(ent["aliases"].combine_chunks(), 0, 4)
    ent = ent.drop(["aliases"]).append_column("alt", alt)
    keys = _keys(ent)
    if "P1843" in ent.column_names:  # English common names (v2): name keys only, not display strings
        keys = pa.concat_tables([keys, _common_name_keys(ent, keys)])
        ent = ent.drop(["P1843"])
    _write(ent, ent_p)
    _write(keys, key_p)
    return True


def build(max_shards: int | None = None, table_dir: Path = TABLE_DIR, cache_dir: Path = CACHE_DIR) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    names = _shard_names(table_dir, max_shards)
    t0, n = time.time(), 0
    for i, nm in enumerate(names):
        if build_shard(nm, table_dir, cache_dir):
            n += 1
            print(f"built {nm} ({i + 1}/{len(names)}) {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} rebuilt, {len(names)} shards, {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------- loaded index
class CSR:
    """A list<uint32> column as (ptr, vals), plus a lazily built reverse index value -> rows."""

    def __init__(self, col: pa.ChunkedArray):
        arr = col.combine_chunks()
        self.vals = pc.list_flatten(arr).to_numpy(zero_copy_only=False).astype(np.int64)
        lens = pc.list_value_length(arr).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
        del arr
        self.ptr = np.r_[0, np.cumsum(lens)]
        self._rev: tuple[np.ndarray, np.ndarray] | None = None

    def of(self, row: int) -> np.ndarray:
        return self.vals[self.ptr[row]:self.ptr[row + 1]]

    def first(self) -> np.ndarray:
        """First value per row (-1 when empty); preferred-rank values come first in the table."""
        out = np.full(len(self.ptr) - 1, -1, np.int64)
        has = self.ptr[1:] > self.ptr[:-1]
        out[has] = self.vals[self.ptr[:-1][has]]
        return out

    def rows(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.ptr) - 1), np.diff(self.ptr))

    def rows_with(self, qids) -> np.ndarray:
        """Rows whose list contains any of qids."""
        if self._rev is None:
            o = np.argsort(self.vals, kind="stable")
            self._rev = (self.vals[o], self.rows()[o])
        sv, sr = self._rev
        out = []
        for q in set(int(x) for x in qids):
            lo, hi = np.searchsorted(sv, q, "left"), np.searchsorted(sv, q, "right")
            out.append(sr[lo:hi])
        return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


class FX:
    def __init__(self, ent: pa.Table, edges: pa.Table, keys: pa.Table, shards: list[str], frac: float):
        self.shards, self.frac = shards, frac
        self.qid = ent["qid"].to_numpy().astype(np.int64)
        self._order = np.argsort(self.qid, kind="stable")
        self._sorted = self.qid[self._order]
        self.labels = Lazy(ent["label"])
        self.enwiki = Lazy(ent["enwiki"])
        self.alt = Lazy(ent["alt"])
        self.sitelinks = ent["n_sitelinks"].to_numpy(zero_copy_only=False).astype(np.int64)
        self.p = {p: CSR(ent[p]) for p in LIST_PROPS}
        self.num = {p: ent[p].to_numpy(zero_copy_only=False).astype(np.float32) for p in NUM_PROPS + TIME_PROPS}
        self.edges = {}
        prop = edges["prop"].to_numpy()
        ch, pr = edges["child"].to_numpy().astype(np.int64), edges["parent"].to_numpy().astype(np.int64)
        for p in EDGE_PROPS:
            m = prop == int(p[1:])
            o = np.argsort(pr[m], kind="stable")
            self.edges[p] = (pr[m][o], ch[m][o])
        self.keys = keys

    @classmethod
    def load(cls, max_shards: int | None = None, table_dir: Path = TABLE_DIR,
             cache_dir: Path = CACHE_DIR) -> "FX":
        """The slim memory-mapped index (fx_slim.py) unless FX_FULL=1 (old in-memory load, 13-15 GB)."""
        if os.environ.get("FX_FULL") != "1":
            import fx_slim
            return fx_slim.load(max_shards, table_dir, cache_dir)
        names = _shard_names(table_dir, max_shards)
        nums = [n.split("-")[1] for n in names]
        ok = [n for n in nums if (cache_dir / f"keys-{n}.parquet").exists()]
        ent = pa.concat_tables([pq.read_table(cache_dir / f"ent-{n}.parquet") for n in ok])
        edges = pa.concat_tables([pq.read_table(cache_dir / f"edge-{n}.parquet") for n in ok])
        keys = pa.concat_tables([pq.read_table(cache_dir / f"keys-{n}.parquet") for n in ok])
        prog = json.loads((table_dir / "progress.json").read_text(encoding="utf-8"))
        done = {s["name"].split("-")[1]: s for s in prog["shards"]}
        lines = sum(done[n]["end_line"] - done[n]["start_line"] for n in ok)
        st = prog.get("stats", {})
        # dump lines expected in total, extrapolated from the share of compressed bytes read so far
        total = st.get("lines_seen", 1) / max(st.get("compressed_read", 1) / 157_851_532_969, 1e-9)
        frac = 1.0 if prog.get("done") else lines / total
        return cls(ent, edges, keys, [f"part-{n}" for n in ok], frac)

    # ------------------------------------------------------------------ lookups
    def rows_of(self, qids) -> np.ndarray:
        qs = np.asarray(list(qids), dtype=np.int64)
        if not len(qs):
            return np.zeros(0, np.int64)
        i = np.searchsorted(self._sorted, qs).clip(0, len(self._sorted) - 1)
        return self._order[i[self._sorted[i] == qs]]

    def row(self, qid: int) -> int | None:
        r = self.rows_of([qid])
        return int(r[0]) if len(r) else None

    def lookup(self, keys: list[str]) -> dict[str, list[int]]:
        if not keys:
            return {}
        sub = self.keys.filter(pc.is_in(self.keys["key"], value_set=pa.array(list(set(keys)), pa.string())))
        out: dict[str, list[int]] = {}
        for k, q in zip(sub["key"].to_pylist(), sub["qid"].to_pylist()):
            out.setdefault(k, []).append(q)
        return out

    def by_name(self, text: str, plurals: bool = False) -> list[int]:
        """Rows whose label / alias / enwiki key equals the text's key, most sitelinks first."""
        k = norm_key(text)
        wanted = [k] + (plural_variants(k) if plurals else [])
        hits = self.lookup(wanted)
        qs = hits.get(k) or [q for v in wanted[1:] for q in hits.get(v, ())]
        rows = np.unique(self.rows_of(qs))
        return rows[np.argsort(-self.sitelinks[rows], kind="stable")].tolist()

    def descendants(self, qids, prop: str = "P279", max_nodes: int = 400_000) -> set[int]:
        par, chi = self.edges[prop]
        seen = set(int(q) for q in qids)
        stack = list(seen)
        while stack and len(seen) < max_nodes:
            q = stack.pop()
            lo, hi = np.searchsorted(par, q, "left"), np.searchsorted(par, q, "right")
            for c in chi[lo:hi].tolist():
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return seen

    def instances(self, class_qids, exclude=()) -> np.ndarray:
        """Rows with P31 in the P279 closure of class_qids (minus the closure of exclude)."""
        cl = self.descendants(class_qids) - (self.descendants(exclude) if exclude else set())
        return self.p["P31"].rows_with(cl)

    def name_strings(self, row: int) -> list[str]:
        out = [self.labels[row]]
        if self.enwiki[row] and self.enwiki[row] not in out:
            out.append(self.enwiki[row])
        out += [a for a in (self.alt[row] or ()) if a not in out]
        return [s for s in out if s]


class Lazy:
    """Row access to an Arrow column without materialising millions of Python strings."""

    def __init__(self, col: pa.ChunkedArray):
        self.arr = col.combine_chunks()

    def __getitem__(self, row) -> object:
        return self.arr[int(row)].as_py()

    def __len__(self) -> int:
        return len(self.arr)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        ms = int(sys.argv[sys.argv.index("--max-shards") + 1]) if "--max-shards" in sys.argv else None
        build(ms)
