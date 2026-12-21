"""Shared data for the trained-retriever experiment (development prompts only).

Locked test prompts are skipped entirely: their texts, answers and answer strings are never read into
any structure here (the history pool is built from development answer strings only).

    D = load()   # dict, cached in data/experiments/retriever/dev.pkl
    D["ids"], D["texts"], D["fold"] (int per prompt), D["pemb"] float32 [P, 384]
    D["ans_rows"][p]  int64 rows into emb_answers.npy (= history string ids) of prompt p's answers
    D["ans_tier"][p]  int8 tiers aligned to ans_rows
    D["hstr"]         dict history string id -> display string (development strings only)
    D["twins"][p]     indices of other prompts with identical text (case/space-insensitive)
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "retriever"
BIG = Path(r"D:\Data\krillion-solved\retriever")
OUT.mkdir(parents=True, exist_ok=True)
BIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "scripts" / "pool"))
POINTS = np.array([10, 15, 30, 60, 85, 100])


def name_key(text: str) -> str:
    return " ".join(str(text).replace("_", " ").lower().split())


def _build() -> dict:
    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    fold_of = {p: j for j, f in enumerate(split["dev_folds"]) for p in f}
    test = set(split["test"])
    index = np.load(DATA / "emb_index.npy", mmap_mode="r")
    pemb_all = np.load(DATA / "emb_prompts.npy")
    ids, texts, fold, prow, ans_rows, ans_tier, hstr = [], [], [], [], [], [], {}
    pos = 0
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for i, line in enumerate(h):
            row = json.loads(line)
            n = len(row["answers"])
            if row["id"] in fold_of and row["id"] not in test:
                rows = np.asarray(index[pos:pos + n], np.int64)
                ids.append(row["id"]); texts.append(row["text"]); fold.append(fold_of[row["id"]]); prow.append(i)
                ans_rows.append(rows); ans_tier.append(np.asarray(row["tiers"], np.int8))
                for r, a in zip(rows.tolist(), row["answers"]):
                    hstr.setdefault(r, a)
            pos += n
    keys = [name_key(t) for t in texts]
    by_key: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        by_key.setdefault(k, []).append(i)
    twins = [[j for j in by_key[k] if j != i] for i, k in enumerate(keys)]
    return dict(ids=ids, texts=texts, fold=np.asarray(fold), pemb=pemb_all[prow].astype(np.float32),
                ans_rows=ans_rows, ans_tier=ans_tier, hstr=hstr, twins=twins)


def load() -> dict:
    path = OUT / "dev.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    d = _build()
    path.write_bytes(pickle.dumps(d, protocol=4))
    return d


def train_mask(D: dict, f: int) -> np.ndarray:
    """Prompts usable for training when evaluating fold f: other folds, minus texts identical to a fold-f text."""
    m = D["fold"] != f
    for i in np.flatnonzero(D["fold"] == f):
        m[D["twins"][i]] = False
    return m


def answer_emb() -> np.ndarray:
    return np.load(DATA / "emb_answers.npy", mmap_mode="r")


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
