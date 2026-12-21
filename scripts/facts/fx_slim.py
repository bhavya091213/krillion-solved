"""Slim, memory-mapped fact index (same interface as fx_index.FX). No language model of any kind.

The per-shard cache (fx_index.py build) is consolidated once into flat, compact numpy files under
<FX_CACHE_DIR>/slim/n<shards>/. Opening takes well under a second; each array is read into RAM on first use
(SlimFX.prefetch() reads them all: about 2.5-2.8 GB, 3-40 s depending on the disk cache). FX_MMAP=1 maps them
instead, which is slow on a busy hard disk because queries touch pages at random. Row order is exactly the old FX row order (shards in
progress.json order), so every query returns the same rows as the full in-memory index.

  meta.json                         shards, dump-line count, build time
  qid.npy / order.npy / qsorted.npy row -> QID (uint32), argsort, sorted QIDs
  sitelinks.npy                     uint16
  L_<P>.rows/ptr/vals.npy           list property: non-empty rows only (sparse CSR)
  L_<P>.rv/rr.npy                   reverse index: sorted values and their rows
  N_<P>.rows/vals.npy               float32 quantities / years, non-missing rows only
  E_<P>.par/chi.npy                 P279 / P131 edges sorted by parent (stable, old order)
  S_<label|enwiki|alt>.bin/off.npy  UTF-8 blobs + offsets (alt: up to 4 aliases joined by \\x1f)
  K.h/q.npy                         blake2b-64 of each name key (sorted, stable) and its QID

    python scripts/facts/fx_slim.py build [--max-shards N]    # after fx_index.py build; ~3-6 min
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fx_index import (CACHE_DIR, EDGE_PROPS, FX, LIST_PROPS, NUM_PROPS, TABLE_DIR, TIME_PROPS,  # noqa: E402
                      _shard_names, cached_props, norm_key)

SEP = "\x1f"


def khash(keys: list[str]) -> np.ndarray:
    return np.array([int.from_bytes(hashlib.blake2b(k.encode("utf-8"), digest_size=8).digest(), "little")
                     for k in keys], dtype=np.uint64)


def _ok_shards(max_shards: int | None, table_dir: Path, cache_dir: Path) -> list[str]:
    nums = [n.split("-")[1] for n in _shard_names(table_dir, max_shards)]
    return [n for n in nums if (cache_dir / f"keys-{n}.parquet").exists()]


def slim_dir(n: int, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / "slim" / f"n{n:05d}"


# ---------------------------------------------------------------------------------------------- build
def _save(d: Path, name: str, a: np.ndarray) -> None:
    np.save(d / f"{name}.npy", np.ascontiguousarray(a))


def _blob(strs: list[str | None]) -> tuple[np.ndarray, np.ndarray]:
    enc = [(s or "").encode("utf-8") for s in strs]
    off = np.zeros(len(enc) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in enc])
    return np.frombuffer(b"".join(enc), np.uint8), off


def build(max_shards: int | None = None, table_dir: Path = TABLE_DIR, cache_dir: Path = CACHE_DIR) -> Path:
    t0 = time.time()
    ok = _ok_shards(max_shards, table_dir, cache_dir)
    d = slim_dir(len(ok), cache_dir)
    tmp = d.with_name(d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    acc: dict[str, list] = {k: [] for k in ["qid", "sl", "label", "enwiki", "alt", "kh", "kq", "edge"]}
    list_props, num_props, str_props = cached_props(cache_dir)  # v2 columns only when the cache has them
    lst = {p: ([], [], []) for p in list_props}  # rows, lens, vals
    num = {p: [] for p in num_props}
    sparse_str = {p: ([], []) for p in str_props}  # rows, joined strings (non-empty rows only)
    base = 0
    for i, n in enumerate(ok):
        ent = pq.read_table(cache_dir / f"ent-{n}.parquet")
        m = ent.num_rows
        acc["qid"].append(ent["qid"].to_numpy().astype(np.uint32))
        acc["sl"].append(ent["n_sitelinks"].to_numpy(zero_copy_only=False).astype(np.uint16))
        acc["label"].append(_blob(ent["label"].to_pylist()))
        acc["enwiki"].append(_blob(ent["enwiki"].to_pylist()))
        acc["alt"].append(_blob([SEP.join(a) if a else None for a in ent["alt"].to_pylist()]))
        for p in list_props:
            arr = ent[p].combine_chunks()
            lens = pc.list_value_length(arr).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
            nz = np.flatnonzero(lens)
            lst[p][0].append((nz + base).astype(np.uint32))
            lst[p][1].append(lens[nz])
            lst[p][2].append(pc.list_flatten(arr).to_numpy(zero_copy_only=False).astype(np.uint32))
        for p in num_props:
            num[p].append(ent[p].to_numpy(zero_copy_only=False).astype(np.float32))
        for p in str_props:
            for r, v in enumerate(ent[p].to_pylist()):
                if v:
                    sparse_str[p][0].append(r + base)
                    sparse_str[p][1].append(SEP.join(v))
        del ent
        k = pq.read_table(cache_dir / f"keys-{n}.parquet")
        acc["kh"].append(khash(k["key"].to_pylist()))
        acc["kq"].append(k["qid"].to_numpy().astype(np.uint32))
        e = pq.read_table(cache_dir / f"edge-{n}.parquet")
        acc["edge"].append((e["prop"].to_numpy(), e["child"].to_numpy().astype(np.uint32),
                            e["parent"].to_numpy().astype(np.uint32)))
        base += m
        if i % 20 == 0:
            print(f"  read {i + 1}/{len(ok)} shards, {base:,} rows, {time.time() - t0:.0f}s", flush=True)
    qid = np.concatenate(acc.pop("qid"))
    order = np.argsort(qid, kind="stable").astype(np.uint32)
    _save(tmp, "qid", qid)
    _save(tmp, "order", order)
    _save(tmp, "qsorted", qid[order])
    _save(tmp, "sitelinks", np.concatenate(acc.pop("sl")))
    del order
    for s in ("label", "enwiki", "alt"):
        parts = acc.pop(s)
        shift = np.cumsum([0] + [len(b) for b, _ in parts[:-1]])
        b = np.concatenate([b for b, _ in parts])
        off = np.concatenate([parts[0][1][:1]] + [o[1:] + sh for (_, o), sh in zip(parts, shift)])
        assert off[-1] < 2 ** 32
        off = off.astype(np.uint32)
        _save(tmp, f"S_{s}.bin", b)
        _save(tmp, f"S_{s}.off", off)
    for p, (rows, strs) in sparse_str.items():
        _save(tmp, f"X_{p}.rows", np.asarray(rows, np.uint32))
        b, off = _blob(strs)
        _save(tmp, f"S_{p}.bin", b)
        _save(tmp, f"S_{p}.off", off.astype(np.uint32))
    for p in list_props:
        rows, lens, vals = (np.concatenate(x) for x in lst.pop(p))
        ptr = np.zeros(len(rows) + 1, np.int64)
        ptr[1:] = np.cumsum(lens)
        assert ptr[-1] < 2 ** 32
        ptr = ptr.astype(np.uint32)
        _save(tmp, f"L_{p}.rows", rows)
        _save(tmp, f"L_{p}.ptr", ptr)
        _save(tmp, f"L_{p}.vals", vals)
        o = np.argsort(vals, kind="stable")
        _save(tmp, f"L_{p}.rv", vals[o])
        _save(tmp, f"L_{p}.rr", np.repeat(rows, lens)[o])
        del rows, lens, vals, ptr, o
    for p in num_props:
        x = np.concatenate(num.pop(p))
        nz = np.flatnonzero(~np.isnan(x))
        _save(tmp, f"N_{p}.rows", nz.astype(np.uint32))
        _save(tmp, f"N_{p}.vals", x[nz])
        del x, nz
    kh, kq = np.concatenate(acc.pop("kh")), np.concatenate(acc.pop("kq"))
    o = np.argsort(kh, kind="stable")
    _save(tmp, "K.h", kh[o])
    _save(tmp, "K.q", kq[o])
    del kh, kq, o
    prop = np.concatenate([e[0] for e in acc["edge"]])
    ch = np.concatenate([e[1] for e in acc["edge"]])
    pr = np.concatenate([e[2] for e in acc.pop("edge")])
    for p in EDGE_PROPS:
        msk = prop == int(p[1:])
        o = np.argsort(pr[msk], kind="stable")
        _save(tmp, f"E_{p}.par", pr[msk][o])
        _save(tmp, f"E_{p}.chi", ch[msk][o])
    meta = {"shards": ok, "rows": int(base), "table_dir": str(table_dir), "built": time.strftime("%Y-%m-%d %H:%M"),
            "build_s": round(time.time() - t0, 1), "list_props": list_props, "num_props": num_props,
            "str_props": str_props}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if d.exists():  # never delete: move the old copy aside
        d.rename(d.with_name(d.name + f".old{int(time.time())}"))
    tmp.rename(d)
    print(f"slim index {d}: {base:,} rows, {len(ok)} shards, {time.time() - t0:.0f}s", flush=True)
    return d


def mem_stats() -> dict:
    """Process memory in GB (Windows): working set (includes mapped file pages touched, which the OS can
    drop), private commit, and their peaks. Empty dict elsewhere."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = PMC()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        f = k32.K32GetProcessMemoryInfo
        f.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        f(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        g = 2 ** 30
        return dict(ws=round(c.WorkingSetSize / g, 2), peak_ws=round(c.PeakWorkingSetSize / g, 2),
                    private=round(c.PagefileUsage / g, 2), peak_private=round(c.PeakPagefileUsage / g, 2))
    except Exception:  # noqa: BLE001 (diagnostics only)
        return {}


# ---------------------------------------------------------------------------------------------- loaded
MMAP = os.environ.get("FX_MMAP") == "1"  # default: read every array into RAM (~2.5 GB, sequential reads)


def _mm(d: Path, name: str) -> np.ndarray:
    return np.load(d / f"{name}.npy", mmap_mode="r" if MMAP else None)


_LOCK = threading.RLock()


class _Lazy:
    """Arrays named in self._spec ({attr: file stem}) are read from self._dir on first access (thread-safe)."""

    def __getattr__(self, name):
        spec = self.__dict__.get("_spec", {})
        if name not in spec:
            raise AttributeError(name)
        with _LOCK:
            if name not in self.__dict__:
                self.__dict__[name] = _mm(self.__dict__["_dir"], spec[name])
        return self.__dict__[name]

    def prefetch(self) -> None:
        for k in self._spec:
            getattr(self, k)


class SparseNum(_Lazy):
    """A float32 column stored as (non-NaN rows, values); indexing by row or row array gives NaN when absent."""

    def __init__(self, d: Path, p: str):
        self._dir, self._spec = d, {"rows": f"N_{p}.rows", "vals": f"N_{p}.vals"}

    def __getitem__(self, rows):
        scalar = np.ndim(rows) == 0
        r = np.atleast_1d(np.asarray(rows, np.int64)).astype(np.uint32)
        i = np.searchsorted(self.rows, r).clip(0, max(len(self.rows) - 1, 0))
        out = np.full(len(r), np.nan, np.float32)
        if len(self.rows):
            hit = self.rows[i] == r
            out[hit] = self.vals[i[hit]]
        return out[0] if scalar else out


class MCSR(_Lazy):
    """Sparse CSR of a list property (memory-mapped) with a prebuilt reverse index; FX.CSR interface."""

    def __init__(self, d: Path, p: str, n_rows: int):
        self._dir, self.n_rows = d, n_rows
        self._spec = {"nz": f"L_{p}.rows", "ptr": f"L_{p}.ptr", "_vals": f"L_{p}.vals", "rv": f"L_{p}.rv",
                      "rr": f"L_{p}.rr"}

    def _pos(self, row: int) -> int:
        i = int(np.searchsorted(self.nz, np.uint32(row)))  # same dtype: no full-array cast per call
        return i if i < len(self.nz) and int(self.nz[i]) == row else -1

    def of(self, row: int) -> np.ndarray:
        i = self._pos(int(row))
        if i < 0:
            return np.zeros(0, np.int64)
        return np.asarray(self._vals[int(self.ptr[i]):int(self.ptr[i + 1])], dtype=np.int64)

    @property
    def vals(self) -> np.ndarray:
        return np.asarray(self._vals, dtype=np.int64)

    def rows(self) -> np.ndarray:
        """Row of each value, aligned with vals."""
        return np.repeat(np.asarray(self.nz, dtype=np.int64), np.diff(np.asarray(self.ptr)))

    def first(self) -> np.ndarray:
        out = np.full(self.n_rows, -1, np.int64)
        if len(self.nz):
            out[np.asarray(self.nz)] = np.asarray(self._vals)[np.asarray(self.ptr[:-1])]
        return out

    def rows_with(self, qids) -> np.ndarray:
        qs = np.array(sorted(q for q in set(int(x) for x in qids) if 0 <= q <= 0xFFFFFFFF), np.uint32)
        los, his = np.searchsorted(self.rv, qs, "left"), np.searchsorted(self.rv, qs, "right")
        out = []
        for lo, hi in zip(los.tolist(), his.tolist()):
            if hi > lo:
                out.append(np.asarray(self.rr[lo:hi], dtype=np.int64))
        return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


class MStr(_Lazy):
    def __init__(self, d: Path, name: str, split: bool = False):
        self._dir, self._spec, self.split = d, {"b": f"S_{name}.bin", "off": f"S_{name}.off"}, split

    def __getitem__(self, row) -> object:
        r = int(row)
        s = bytes(self.b[int(self.off[r]):int(self.off[r + 1])]).decode("utf-8")
        if not s:
            return None
        return s.split(SEP) if self.split else s

    def __len__(self) -> int:
        return len(self.off) - 1


class SparseStr(_Lazy):
    """A list<string> column on its non-empty rows only: rows (uint32, sorted) and the joined strings."""

    def __init__(self, d: Path, p: str):
        self._dir, self._spec = d, {"rows": f"X_{p}.rows"}
        self.s = MStr(d, p, split=True)
        self._index: dict[str, np.ndarray] | None = None

    def __getitem__(self, row) -> list[str]:
        i = int(np.searchsorted(self.rows, np.uint32(int(row))))
        if i < len(self.rows) and int(self.rows[i]) == int(row):
            return self.s[i] or []
        return []

    def rows_named(self, key: str) -> np.ndarray:
        """Rows with a value whose norm_key equals key (index built on first use)."""
        if self._index is None:
            idx: dict[str, list[int]] = {}
            for i, r in enumerate(np.asarray(self.rows).tolist()):
                for v in self.s[i] or ():
                    idx.setdefault(norm_key(v), []).append(r)
            self._index = {k: np.array(sorted(set(v)), np.int64) for k, v in idx.items()}
        return self._index.get(key, np.zeros(0, np.int64))


class _Edges(_Lazy):
    def __init__(self, d: Path):
        self._dir = d
        self._spec = {f"{p}.{k}": f"E_{p}.{k}" for p in EDGE_PROPS for k in ("par", "chi")}

    def __getitem__(self, p: str):
        return getattr(self, f"{p}.par"), getattr(self, f"{p}.chi")


class SlimFX(_Lazy, FX):
    def __init__(self, d: Path, frac: float):  # noqa: D107 (FX.__init__ deliberately not called)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.dir, self.shards, self.frac = d, [f"part-{n}" for n in meta["shards"]], frac
        self._dir = d
        self._spec = {"qid": "qid", "_order": "order", "_sorted": "qsorted", "sitelinks": "sitelinks",
                      "_kh": "K.h", "_kq": "K.q"}
        n = int(meta["rows"])
        self.labels, self.enwiki, self.alt = MStr(d, "label"), MStr(d, "enwiki"), MStr(d, "alt", split=True)
        # older slim dirs have no prop lists in meta.json: the v1 columns
        self.p = {p: MCSR(d, p, n) for p in meta.get("list_props", LIST_PROPS)}
        self.num = {p: SparseNum(d, p) for p in meta.get("num_props", NUM_PROPS + TIME_PROPS)}
        self.strs = {p: SparseStr(d, p) for p in meta.get("str_props", [])}
        self.edges = _Edges(d)
        self.keys = None  # the Arrow key table of the full index does not exist here: use lookup / row_keys

    def prefetch(self) -> float:
        """Read every array now (arrays are otherwise read on first use); returns seconds."""
        t0 = time.time()
        super().prefetch()
        for x in (self.edges, self.labels, self.enwiki, self.alt, *self.p.values(), *self.num.values(),
                  *self.strs.values()):
            x.prefetch()
        return time.time() - t0

    def rows_of(self, qids) -> np.ndarray:
        qs = np.asarray(list(qids), dtype=np.int64)
        qs = qs[(qs >= 0) & (qs <= 0xFFFFFFFF)].astype(np.uint32)
        if not len(qs):
            return np.zeros(0, np.int64)
        i = np.searchsorted(self._sorted, qs).clip(0, len(self._sorted) - 1)
        return np.asarray(self._order[i[self._sorted[i] == qs]], dtype=np.int64)

    def descendants(self, qids, prop: str = "P279", max_nodes: int = 400_000) -> set[int]:
        """FX.descendants, breadth-wise with vectorised same-dtype lookups (same set when under max_nodes)."""
        par, chi = self.edges[prop]
        seen = set(int(q) for q in qids)
        front = [q for q in seen if 0 <= q <= 0xFFFFFFFF]
        while front and len(seen) < max_nodes:
            f = np.array(front, np.uint32)
            los, his = np.searchsorted(par, f, "left"), np.searchsorted(par, f, "right")
            nxt = []
            for lo, hi in zip(los.tolist(), his.tolist()):
                if hi > lo:
                    for c in np.asarray(chi[lo:hi]).tolist():
                        if c not in seen:
                            seen.add(c)
                            nxt.append(c)
            front = nxt
        return seen

    def lookup(self, keys: list[str]) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        ks = sorted(k for k in set(keys) if k)
        if not ks:
            return out
        h = khash(ks)
        los, his = np.searchsorted(self._kh, h, "left"), np.searchsorted(self._kh, h, "right")
        for k, lo, hi in zip(ks, los.tolist(), his.tolist()):
            if hi > lo:
                out[k] = [int(q) for q in self._kq[lo:hi]]
        return out

    def row_keys(self, rows) -> dict[int, set[str]]:
        """row -> normalised name keys (label, enwiki, aliases): the same keys the key index holds."""
        return {int(r): {k for k in (norm_key(s) for s in self.name_strings(r)) if k} for r in rows}


def find(max_shards: int | None = None, table_dir: Path = TABLE_DIR, cache_dir: Path = CACHE_DIR
         ) -> tuple[Path | None, bool]:
    """(slim dir, exact): the dir built from exactly the currently cached shards, else the largest older one."""
    ok = _ok_shards(max_shards, table_dir, cache_dir)
    d = slim_dir(len(ok), cache_dir)
    if (d / "meta.json").exists() and json.loads((d / "meta.json").read_text(encoding="utf-8"))["shards"] == ok:
        return d, True
    root = cache_dir / "slim"
    cands = sorted(p for p in root.glob("n?????") if (p / "meta.json").exists()) if root.exists() else []
    cands = [p for p in cands if int(p.name[1:]) <= len(ok)]
    return (cands[-1], False) if cands else (None, False)


def load(max_shards: int | None = None, table_dir: Path = TABLE_DIR, cache_dir: Path = CACHE_DIR) -> SlimFX:
    d, exact = find(max_shards, table_dir, cache_dir)
    if d is None:
        raise FileNotFoundError(f"no slim fact index under {cache_dir / 'slim'}: run fx_slim.py build")
    if not exact:
        print(f"fx_slim: using older slim index {d.name} (run fx_slim.py build to refresh)", file=sys.stderr)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    prog = json.loads((table_dir / "progress.json").read_text(encoding="utf-8"))
    done = {s["name"].split("-")[1]: s for s in prog["shards"]}
    lines = sum(done[n]["end_line"] - done[n]["start_line"] for n in meta["shards"] if n in done)
    st = prog.get("stats", {})
    total = st.get("lines_seen", 1) / max(st.get("compressed_read", 1) / 157_851_532_969, 1e-9)
    return SlimFX(d, 1.0 if prog.get("done") and exact else lines / total)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build(int(sys.argv[sys.argv.index("--max-shards") + 1]) if "--max-shards" in sys.argv else None)
