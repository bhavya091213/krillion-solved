"""Shared helpers for the charm experiment: paths, CSR aggregation, per-prompt ranks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
DATASET = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "charm"
CACHE = OUT / "cache"


def load_csr() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ptr [A+1], ids [T], owner [T] (distinct-answer index of each token)."""
    ptr = np.load(CACHE / "tok_ptr.npy")
    ids = np.load(CACHE / "tok_ids.npy")
    owner = np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), np.diff(ptr))
    return ptr, ids, owner


def agg(values: np.ndarray, owner: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Per-answer mean / min / max / count of finite token values (NaN where none)."""
    ok = np.isfinite(values)
    v, o = values[ok].astype(np.float64), owner[ok]
    count = np.bincount(o, minlength=n).astype(np.float32)
    total = np.bincount(o, weights=v, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (total / count).astype(np.float32)
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    np.minimum.at(lo, o, v)
    np.maximum.at(hi, o, v)
    lo[count == 0] = np.nan
    hi[count == 0] = np.nan
    return {"mean": mean, "min": lo.astype(np.float32), "max": hi.astype(np.float32), "count": count}


def ranges() -> list[tuple[int, int]]:
    meta = json.loads((DATASET / "features.json").read_text(encoding="utf-8"))
    return sorted(tuple(r) for r in meta["ranges"].values())


def pct_in_prompt(column: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    """Percentile rank of each row inside its prompt; NaN stays NaN (ranked among finite values)."""
    out = np.full(len(column), np.nan, dtype=np.float32)
    for start, end in spans:
        x = column[start:end]
        ok = np.isfinite(x)
        if ok.sum() < 2:
            continue
        ordered = np.sort(x[ok])
        below = np.searchsorted(ordered, x[ok], side="left")
        upto = np.searchsorted(ordered, x[ok], side="right")
        seg = out[start:end]
        seg[ok] = (below + upto) / 2.0 / ok.sum()
    return out


def save_block(name: str, block: np.ndarray, columns: list[str]) -> None:
    np.save(OUT / f"blk_{name}.npy", block.astype(np.float32))
    (OUT / f"blk_{name}.json").write_text(json.dumps(columns), encoding="utf-8")


def load_block(name: str) -> tuple[np.ndarray, list[str]]:
    return np.load(OUT / f"blk_{name}.npy", mmap_mode="r"), json.loads((OUT / f"blk_{name}.json").read_text())
