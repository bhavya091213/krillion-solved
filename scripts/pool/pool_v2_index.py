"""Compact int8 index of the embedded pool v2 rows, for GPU brute-force retrieval (pool_v2_retrieve.py).

One sequential pass over emb.npy (26.8 GB float16 on the spinning disk) writes, under pool/v2/index/:
  emb_i8.npy  int8 [n_embedded, 384]  x8 = round(x / scale) clipped to +-127 (per-dimension scale)
  rows.npy    int32 [n_embedded]      pool v2 row of each index row (ascending)
  scale.npy   float32 [384]           per-dimension scale (max |x| over the first 2M embedded rows / 127 * 1.05)
  build.json  counts, timings, quantisation check (cosine of int8 vs float16 on a sample)
A query q scores row i as  sum_d (q_d * scale_d) * x8_id, i.e. the float16 cosine up to rounding.
Existing files under pool/v2 are only read.

    .venv\\Scripts\\python scripts\\pool\\pool_v2_index.py build
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_v2_sources as S  # noqa: E402

INDEX = S.V2 / "index"
DIM = 384
CHUNK = 1_000_000


def build() -> int:
    INDEX.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = np.load(S.V2 / "done.npy")
    rows = np.flatnonzero(done).astype(np.int32)
    emb = np.load(S.V2 / "emb.npy", mmap_mode="r")
    n = len(rows)
    print(f"embedded rows {n:,} of {len(done):,}", flush=True)
    first = rows[min(2_000_000, n) - 1]
    head = np.asarray(emb[: first + 1], np.float32)[done[: first + 1]]
    scale = (np.abs(head).max(0) * 1.05 / 127).astype(np.float32)
    del head
    np.save(INDEX / "scale.npy", scale)
    np.save(INDEX / "rows.npy", rows)
    out = np.lib.format.open_memmap(INDEX / "emb_i8.npy", mode="w+", dtype=np.int8, shape=(n, DIM))
    w = 0
    rng = np.random.default_rng(0)
    cos = []
    for a in range(0, len(done), CHUNK):
        b = min(a + CHUNK, len(done))
        m = done[a:b]
        if not m.any():
            continue
        x = np.asarray(emb[a:b], np.float32)[m]
        q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)
        out[w:w + len(q)] = q
        s = rng.choice(len(q), min(200, len(q)), replace=False)
        d = q[s].astype(np.float32) * scale
        cos.append((d * x[s]).sum(1) / np.linalg.norm(d, axis=1) / np.linalg.norm(x[s], axis=1))
        w += len(q)
        print(f"[{time.time() - t0:5.0f}s] rows {b:,} written {w:,}", flush=True)
    out.flush()
    del out
    cos = np.concatenate(cos)
    info = {"n": int(n), "dim": DIM, "seconds": round(time.time() - t0), "cos_min": float(cos.min()),
            "cos_mean": float(cos.mean()), "cos_p001": float(np.quantile(cos, 0.001))}
    (INDEX / "build.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(info, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(build() if sys.argv[1:] == ["build"] else print(__doc__) or 1)
