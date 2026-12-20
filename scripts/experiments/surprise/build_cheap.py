"""Cheap, label-free surprise features for every answer row (experiment `surprise`).

"Obvious answers" of a prompt = its top 10% by pv_best_log (clipped to 3..200 answers).
Surprise = how far an answer sits from those obvious answers / from the prompt, and
how its recognition rank compares to its typicality rank.

Output: data/experiments/surprise/block_cheap.npy (float32 [N, k]) + columns_cheap.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "surprise"

COLUMNS = [
    "obv_cent_cos",        # cosine to centroid of obvious answers (self excluded)
    "obv_cent_cos_pct",    # rank in prompt
    "obv_max_cos",         # cosine to nearest obvious answer (self excluded)
    "obv_max_cos_pct",
    "gap_pv_vs_centroid",  # pv_best_pct - cos_centroid_pct  (recognised but atypical)
    "gap_pv_vs_obv",       # pv_best_pct - obv_cent_cos_pct
    "gap_pv_vs_prompt",    # pv_best_pct - cos_prompt_pct
    "gap_pv_vs_obvmax",    # pv_best_pct - obv_max_cos_pct
    "prod_pv_x_unprompt",  # pv_best_pct * (1 - cos_prompt_pct)
    "prod_pv_x_unobv",     # pv_best_pct * (1 - obv_cent_cos_pct)
    "prod_pvlog_x_unobvmax",  # pv_best_log * (1 - obv_max_cos_pct)
    "cosprompt_minus_obv",    # cos_prompt - mean cos_prompt of the obvious answers
]


def pct_rank(x: np.ndarray) -> np.ndarray:
    n = len(x)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = (np.arange(n, dtype=np.float32) + 1) / n
    return ranks


def prompt_block(emb: np.ndarray, base: np.ndarray, col: dict) -> np.ndarray:
    n = len(emb)
    pv_log = base[:, col["pv_best_log"]]
    pv_pct = base[:, col["pv_best_pct"]]
    cp = base[:, col["cos_prompt"]]
    cp_pct = base[:, col["cos_prompt_pct"]]
    cc_pct = base[:, col["cos_centroid_pct"]]
    k = int(np.clip(round(0.1 * n), 3, 200))
    k = min(k, max(n - 1, 1))
    obv = np.argsort(-pv_log, kind="stable")[:k]
    is_obv = np.zeros(n, dtype=bool)
    is_obv[obv] = True
    oe = emb[obv]
    total = oe.sum(axis=0)
    # centroid cosine, self excluded for obvious members
    sims_tot = emb @ total
    self_dot = np.einsum("ij,ij->i", emb, emb)
    num = sims_tot - np.where(is_obv, self_dot, 0.0)
    # norm of (total - self) for members, ||total|| otherwise
    tot_norm2 = float(total @ total)
    norm2 = np.where(is_obv, tot_norm2 - 2 * sims_tot + self_dot, tot_norm2)
    cent_cos = num / np.sqrt(np.maximum(norm2, 1e-9))
    # nearest obvious answer, self excluded
    max_cos = np.empty(n, dtype=np.float32)
    pos_in_obv = {int(r): j for j, r in enumerate(obv)}
    for s in range(0, n, 20000):
        sims = emb[s : s + 20000] @ oe.T
        for r in range(s, min(s + 20000, n)):
            j = pos_in_obv.get(r)
            if j is not None:
                sims[r - s, j] = -1.0
        max_cos[s : s + 20000] = sims.max(axis=1) if k > 1 or not is_obv.any() else sims.max(axis=1)
    cent_pct = pct_rank(cent_cos)
    max_pct = pct_rank(max_cos)
    obv_cp_mean = float(cp[obv].mean())
    out = np.stack(
        [
            cent_cos,
            cent_pct,
            max_cos,
            max_pct,
            pv_pct - cc_pct,
            pv_pct - cent_pct,
            pv_pct - cp_pct,
            pv_pct - max_pct,
            pv_pct * (1 - cp_pct),
            pv_pct * (1 - cent_pct),
            pv_log * (1 - max_pct),
            cp - obv_cp_mean,
        ],
        axis=1,
    ).astype(np.float32)
    return out


def main() -> None:
    meta = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    col = {c: i for i, c in enumerate(meta["columns"])}
    base = np.load(DATA / "features.npy", mmap_mode="r")
    emb_all = np.load(DATA / "emb_answers.npy", mmap_mode="r")
    emb_index = np.load(DATA / "emb_index.npy", mmap_mode="r")
    block = np.full((len(base), len(COLUMNS)), np.nan, dtype=np.float32)
    for t, (pid, (s, e)) in enumerate(meta["ranges"].items()):
        idx = np.asarray(emb_index[s:e])
        order = np.argsort(idx)
        emb = np.empty((e - s, emb_all.shape[1]), dtype=np.float32)
        emb[order] = np.asarray(emb_all[idx[order]], dtype=np.float32)
        block[s:e] = prompt_block(emb, np.asarray(base[s:e]), col)
        if t % 200 == 0:
            print(f"{t} prompts", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "block_cheap.npy", block)
    (OUT / "columns_cheap.json").write_text(json.dumps(COLUMNS, indent=1), encoding="utf-8")
    print("done", block.shape, np.isnan(block).mean(axis=0).round(4).tolist())


if __name__ == "__main__":
    main()
