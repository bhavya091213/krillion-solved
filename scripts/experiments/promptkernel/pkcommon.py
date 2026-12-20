"""Shared data for `promptkernel`: normalised answer ids, row -> prompt index, prompt similarity.

All of this is label-free. Labels come from combine's cvlib.dev_labels() (dev rows only; every
non-dev row is -1 there, so locked test labels are never read).
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "combine"))
import cvlib as C  # noqa: E402

C.THREADS = 4  # shared machine: at most 4 CPU threads per job
OUT = C.EXP / "promptkernel"
OUT.mkdir(parents=True, exist_ok=True)

PIDS = list(C.RANGES)                       # prompts.jsonl order (same as emb_prompts rows)
PIDX = {p: i for i, p in enumerate(PIDS)}
_ART = re.compile(r"^(the|a|an)\s+")
_NON = re.compile(r"[^0-9a-z]+")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()
    s = _ART.sub("", s)
    return _NON.sub("", s)


def answer_ids() -> np.ndarray:
    """int32 [N]: id of the normalised answer string (same id = same string across prompts)."""
    path = OUT / "aid.npy"
    if path.exists():
        return np.load(path)
    aid = np.empty(C.N, dtype=np.int32)
    vocab: dict[str, int] = {}
    with (C.DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            row = json.loads(line)
            s, e = C.RANGES[row["id"]]
            aid[s:e] = [vocab.setdefault(norm(a), len(vocab)) for a in row["answers"]]
    np.save(path, aid)
    print(f"answer ids: {len(vocab)} distinct normalised strings")
    return aid


def row_prompt() -> np.ndarray:
    """int16 [N]: prompt index (prompts.jsonl order) of every row."""
    out = np.empty(C.N, dtype=np.int16)
    for p, (s, e) in C.RANGES.items():
        out[s:e] = PIDX[p]
    return out


def prompt_sim() -> np.ndarray:
    """float32 [P, P] cosine similarity of prompt embeddings (diagonal set to -1)."""
    E = np.load(C.DATA / "emb_prompts.npy").astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    S = E @ E.T
    np.fill_diagonal(S, -1.0)
    return S


def fold_of_prompt() -> np.ndarray:
    """int8 [P]: dev fold of each prompt, -1 for non-dev."""
    f = np.full(len(PIDS), -1, dtype=np.int8)
    for j, fold in enumerate(C.FOLDS):
        for p in fold:
            f[PIDX[p]] = j
    return f
