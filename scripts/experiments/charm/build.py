"""Step 3: build the label-free charm blocks for groups 1 (incongruity), 3 (word norms), 4 (name shape).

Writes data/experiments/charm/blk_{incong,norms,shape}.npy (+ .json column names), all
float32 [4353487, k] in prompts.jsonl row order. Uses no labels.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from charm_common import CACHE, DATASET, agg, load_csr, ranges, save_block


def incongruity(lex, ids, owner, n, rows, phrase_zipf):
    z = lex[ids, 0]
    a = agg(z, owner, n)
    unknown = np.bincount(owner, weights=(z == 0), minlength=n).astype(np.float32)
    common = np.bincount(owner, weights=(z >= 4), minlength=n).astype(np.float32)
    words = np.maximum(a["count"], 1)
    per_answer = {
        "wz_mean": a["mean"], "wz_unknown": unknown, "wz_common_share": common / words,
        "wz_rare_share": np.bincount(owner, weights=(z < 2.5), minlength=n).astype(np.float32) / words,
    }
    cols = {k: v[rows] for k, v in per_answer.items()}
    cols["gap_mean"] = cols["wz_mean"] - phrase_zipf
    cols["gap_min"] = a["min"][rows] - phrase_zipf
    cols["gap_max"] = a["max"][rows] - phrase_zipf
    return cols


def norms(lex, names, ids, owner, n, ptr, rows):
    cols = {}
    words = np.maximum(np.diff(ptr), 1).astype(np.float32)
    last = np.where(np.diff(ptr) > 0, ids[np.maximum(ptr[1:] - 1, 0)], -1)
    for j, name in enumerate(names):
        if name == "zipf":
            continue
        a = agg(lex[ids, j], owner, n)
        cols[f"{name}_mean"] = a["mean"][rows]
        cols[f"{name}_max"] = a["max"][rows]
        if name in ("concrete", "valence", "known"):
            cols[f"{name}_min"] = a["min"][rows]
        if name in ("humor", "concrete"):
            head = np.where(last >= 0, lex[np.maximum(last, 0), j], np.nan)
            cols[f"{name}_head"] = head[rows]
        if name in ("humor", "concrete", "valence"):
            cols[f"{name}_cover"] = (a["count"] / words)[rows]
    return cols


def shape(ptr, ids, rows, spans):
    meta = np.load(CACHE / "ans_meta.npy")
    names = json.loads((CACHE / "ans_meta.json").read_text())
    cols = {k: meta[rows, j] for j, k in enumerate(names)}
    nw = np.diff(ptr)[rows]
    first = np.where(nw > 0, ids[np.minimum(ptr[:-1], len(ids) - 1)][rows], -1)
    last = np.where(nw > 0, ids[np.maximum(ptr[1:] - 1, 0)][rows], -1)
    head_n = np.full(len(rows), np.nan, np.float32)
    mod_n = np.full(len(rows), np.nan, np.float32)
    for start, end in spans:
        multi = nw[start:end] > 1
        if not multi.any():
            continue
        for src, dst in ((last, head_n), (first, mod_n)):
            seg = src[start:end]
            uniq, inv, cnt = np.unique(seg[multi], return_inverse=True, return_counts=True)
            out = dst[start:end]
            out[multi] = cnt[inv]
    size = np.empty(len(rows), np.float32)
    for start, end in spans:
        size[start:end] = end - start
    cols["head_log_count"] = np.log1p(head_n)
    cols["head_share"] = head_n / size
    cols["mod_log_count"] = np.log1p(mod_n)
    cols["head_minus_mod"] = cols["head_log_count"] - cols["mod_log_count"]
    return cols


def stack(cols: dict) -> tuple[np.ndarray, list[str]]:
    return np.column_stack([np.asarray(v, np.float32) for v in cols.values()]), list(cols)


def main() -> int:
    ptr, ids, owner = load_csr()
    n = len(ptr) - 1
    rows = np.load(DATASET / "emb_index.npy")
    spans = ranges()
    lex = np.load(CACHE / "word_lex.npy")
    lex_names = json.loads((CACHE / "word_lex.json").read_text())
    base = np.load(DATASET / "features.npy", mmap_mode="r")
    base_cols = json.loads((DATASET / "features.json").read_text())["columns"]
    phrase_zipf = np.asarray(base[:, base_cols.index("zipf")], np.float32)

    for name, cols in (
        ("incong", incongruity(lex, ids, owner, n, rows, phrase_zipf)),
        ("norms", norms(lex, lex_names, ids, owner, n, ptr, rows)),
        ("shape", shape(ptr, ids, rows, spans)),
    ):
        block, names = stack(cols)
        save_block(name, block, names)
        finite = np.isfinite(block).mean(axis=0)
        print(f"{name}: {block.shape[1]} cols; finite share min {finite.min():.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
