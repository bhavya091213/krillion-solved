"""Cached normalised-name keys per shard: keys/keys-NNNNN.parquet with (key: string, qid: uint32).

Keys are cov_common.norm_key of the label, every alias and the enwiki title. Building them is the slow part
of loading (pure Python, ~15 s per million items), so each shard's keys are computed once and cached.
Lookups then run as Arrow hash joins (pc.is_in) rather than through a Python dict, which keeps memory
manageable on the full dump.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from cov_common import norm_key


def shard_keys(table_dir: Path, name: str, text_cols: tuple[str, ...] = ()) -> pa.Table:
    """Keys of one shard; text_cols (list<string> columns such as P1843 common names) are indexed too."""
    kdir = Path(table_dir) / "keys"
    src = Path(table_dir) / f"{name}.parquet"
    dst = kdir / f"keys-{name.split('-')[1]}.parquet"
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return pq.read_table(dst)
    t = pq.read_table(src, columns=["qid", "label", "aliases", "enwiki", *text_cols]).to_pydict()
    extra = list(zip(*(t[c] for c in text_cols))) if text_cols else [()] * len(t["qid"])
    ks: list[str] = []
    qs: list[int] = []
    cache: dict[str, str] = {}
    for q, lab, als, ew, ex in zip(t["qid"], t["label"], t["aliases"], t["enwiki"], extra):
        seen = set()
        for s in (lab, ew, *(als or ()), *(v for vs in ex for v in (vs or ()))):
            if not s:
                continue
            k = cache.get(s)
            if k is None:
                k = norm_key(s)
                if len(cache) < 2_000_000:
                    cache[s] = k
            if k and k not in seen:
                seen.add(k)
                ks.append(k)
                qs.append(q)
    out = pa.table({"key": pa.array(ks, pa.string()), "qid": pa.array(qs, pa.uint32())})
    kdir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    pq.write_table(out, tmp, compression="zstd")
    os.replace(tmp, dst)
    return out


def load_keys(table_dir: Path, names: list[str], text_cols: tuple[str, ...] = ()) -> pa.Table:
    return pa.concat_tables([shard_keys(table_dir, n, text_cols) for n in names])


def lookup(keys: pa.Table, wanted: list[str]) -> dict[str, list[int]]:
    """{key: [qid, ...]} for the wanted keys that exist."""
    if not wanted:
        return {}
    mask = pc.is_in(keys["key"], value_set=pa.array(list(set(wanted)), pa.string()))
    sub = keys.filter(mask).to_pydict()
    out: dict[str, list[int]] = {}
    for k, q in zip(sub["key"], sub["qid"]):
        out.setdefault(k, []).append(q)
    return out


def qids_to_rows(sorted_qids: np.ndarray, order: np.ndarray, qids) -> np.ndarray:
    qs = np.asarray(list(qids), dtype=np.int64)
    if not len(qs) or not len(sorted_qids):
        return np.zeros(0, dtype=np.int64)
    i = np.searchsorted(sorted_qids, qs).clip(0, len(sorted_qids) - 1)
    return order[i[sorted_qids[i] == qs]]
