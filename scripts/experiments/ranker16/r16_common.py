"""Shared paths, row table and helpers for the ranker16 experiment (docs/wiki/experiments/ranker16.md).

Row table (data/experiments/ranker16/rows.npz, built once from existing files, nothing recomputed):
  the binfeat rows of every dev prompt (points3_binfeat.py: union of the top 300 candidates by P(accepted),
  P(deep+) and points-expected value under the points2 OOF model; about 430 rows per prompt) with
  X (30 points features), P2 (points2 out-of-fold 5-group P), t (raw tier, -1 rejected; labels/scoring only),
  y (group 0 rejected .. 4 Krillion), ok (prompt rule check), pi (prompt index into all.npz), row (row inside
  the prompt's 10,000 capped candidates), and per prompt ptr / fold / leaky / p.
Every model here re-ranks only these rows; rows outside them are never in points2's top 300 by any key.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"D:\Dev\krillion-solved")
for _p in (ROOT / "scripts" / "live", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import os  # noqa: E402

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "3"

import numpy as np  # noqa: E402

THREADS = 3
OUT = ROOT / "data" / "experiments" / "ranker16"
LIVE3 = ROOT / "data" / "live" / "points3"
GROUP_OF_TIER = np.array([1, 1, 1, 2, 3, 4], np.int8)
UPTS = np.array([0.0, 26.1, 60.0, 85.0, 100.0])  # points utility per group, as points2 (26.1 = common mix)
TRIES = (6, 10, 16)


def build_rows() -> None:
    d = np.load(LIVE3 / "all.npz")
    b = np.load(LIVE3 / "binfeat.npz")
    pi, row = b["pi"], b["row"]
    assert np.all(np.diff(pi) >= 0), "binfeat rows must be grouped by prompt"
    g = d["ptr"][pi] + row
    t = d["t"][g]
    y = np.where(t >= 0, GROUP_OF_TIER[np.clip(t, 0, 5)], 0).astype(np.int8)
    ptr = np.r_[0, np.cumsum(np.bincount(pi, minlength=len(d["p"])))]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "rows.npz", X=b["X"], P2=d["P"][g].astype(np.float32), t=t, y=y, ok=d["rule_ok"][g],
             pi=pi, row=row, ptr=ptr, fold=d["fold"], leaky=d["leaky"], p=d["p"])
    print(f"rows: {len(pi)}, prompts {len(d['p'])}, min/med/max per prompt "
          f"{np.diff(ptr).min()}/{int(np.median(np.diff(ptr)))}/{np.diff(ptr).max()}")


def load_rows() -> dict:
    if not (OUT / "rows.npz").exists():
        build_rows()
    r = dict(np.load(OUT / "rows.npz"))
    r["rfold"] = r["fold"][r["pi"]]
    return r


def ev_points(P: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Points-expected value with the x0.02 rule factor (points2's DP value)."""
    Q = P[:, 1:] * np.where(ok, 1.0, 0.02)[:, None]
    return Q @ UPTS[1:]


def top_mask(r: dict, key: np.ndarray, k: int) -> np.ndarray:
    """Rows among the top k of their prompt by key."""
    m = np.zeros(len(key), bool)
    ptr = r["ptr"]
    for i in range(len(ptr) - 1):
        s = key[ptr[i]:ptr[i + 1]]
        m[ptr[i] + np.argsort(-s, kind="stable")[:k]] = True
    return m


def groups_of(r: dict, mask: np.ndarray) -> np.ndarray:
    """Group sizes (per prompt, prompt order) of the masked rows, for LightGBM ranking."""
    c = np.bincount(r["pi"][mask], minlength=len(r["ptr"]) - 1)
    return c[c > 0]


if __name__ == "__main__":
    build_rows()
