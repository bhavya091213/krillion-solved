"""Shared loaders for the opinion-prompt study (dev prompts only; locked test ids are never returned)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "opinion"
POINTS = np.array([10, 15, 30, 60, 85, 100], float)
SUBS = "abcdef"


def norm(s: str) -> str:
    return " ".join(s.casefold().split())


def load() -> dict:
    """dev rows (with answer-row offsets into pageviews.npy / zipf.npz), labels, prompt embeddings."""
    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    dev, test = {p for f in split["dev_folds"] for p in f}, set(split["test"])
    rows, pos = [], 0
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for i, line in enumerate(h):
            r = json.loads(line)
            n = len(r["answers"])
            if r["id"] in dev and r["id"] not in test:
                r["row"], r["off"] = i, pos
                r["tiers"] = np.asarray(r["tiers"], int)
                rows.append(r)
            pos += n
    labels = json.loads((OUT / "labels.json").read_text(encoding="utf-8"))
    for r in rows:
        r["sub"] = labels[r["id"]]
    pv = np.load(DATA / "pageviews.npy", mmap_mode="r")
    for r in rows:
        r["pv"] = np.asarray(pv[r["off"]:r["off"] + len(r["answers"])], np.float32)
    emb = np.load(DATA / "emb_prompts.npy", mmap_mode="r")
    E = np.asarray(emb[[r["row"] for r in rows]], np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return dict(rows=rows, E=E)


def policy() -> dict:
    p = OUT / "points2_tiers.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
