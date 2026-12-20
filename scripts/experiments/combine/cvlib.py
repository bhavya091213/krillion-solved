"""Shared machinery for the `combine` experiment.

Label-free feature blocks, nested out-of-fold fitted features (auxiliary stack, lift tables),
the prompt-balanced binary ranker, and harness-identical metrics.

Nesting rule (both fitted feature kinds): for an outer fold i, training fold j's values come from a
fit on the dev folds other than i and j; fold i's values come from a fit on the 4 folds other than
i. For --fit-all, dev fold j's values come from a fit on the other 4 folds and every non-dev row's
values from a fit on all 5 dev folds. Every fit is identified by its set of training folds, so a fit
is computed once and reused wherever the same fold set is needed. No prompt's features are ever
shaped by its own labels or by a model that trained on its labels.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
from harness import score_table, summarise  # noqa: E402
from train_tree import PARAMS as LR_PARAMS, ROUNDS as LR_ROUNDS  # noqa: E402

DATA = ROOT / "data" / "dataset"
EXP = ROOT / "data" / "experiments"
OUT = EXP / "combine"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
GEM, RARE = 5, 3
THREADS = 6

META = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
RANGES = META["ranges"]
BASE_COLS = META["columns"]
FOLDS = json.loads((DATA / "split.json").read_text(encoding="utf-8"))["dev_folds"]
DEV_IDS = [p for f in FOLDS for p in f]
N = max(e for _, e in RANGES.values())
SIZE = {p: e - s for p, (s, e) in RANGES.items()}

RANK_PARAMS = dict(objective="binary", metric="None", learning_rate=0.05, num_leaves=7, min_data_in_leaf=200,
                   feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)
RANK_ROUNDS = 300
NEGATIVES = 400
AUX_PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=15, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1)
AUX_ROUNDS = 150
AUX_NAMES = ["aux_known", "aux_quip", "aux_rare"]


def tic():
    t = time.time()
    return lambda: f"{time.time() - t:.0f}s"


def rows_of(pids) -> np.ndarray:
    return np.concatenate([np.arange(*RANGES[p]) for p in pids]) if pids else np.zeros(0, np.int64)


FOLD_ROWS = [rows_of(f) for f in FOLDS]
_dev = set(DEV_IDS)
NONDEV_ROWS = rows_of([p for p in RANGES if p not in _dev])


def target_rows(target) -> np.ndarray:
    return NONDEV_ROWS if target == "nondev" else FOLD_ROWS[target]


# ---------------------------------------------------------------- labels (dev prompts only)

def dev_labels() -> tuple[np.ndarray, np.ndarray]:
    """int8 tiers and bool quip flags; every non-dev row is -1 / False (test labels never read)."""
    tp, qp = CACHE / "dev_tiers.npy", CACHE / "dev_quips.npy"
    if tp.exists():
        return np.load(tp), np.load(qp)
    tiers = np.full(N, -1, dtype=np.int8)
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            row = json.loads(line)
            if row["id"] in _dev:
                s, e = RANGES[row["id"]]
                tiers[s:e] = row["tiers"]
    qall = np.load(DATA / "quip_flags.npy", mmap_mode="r")
    quips = np.zeros(N, dtype=bool)
    for f in FOLD_ROWS:
        quips[f] = qall[f]
    np.save(tp, tiers)
    np.save(qp, quips)
    return tiers, quips


def metrics(scores: np.ndarray, tiers: np.ndarray) -> dict:
    gems = {p: tiers[RANGES[p][0]:RANGES[p][1]] == GEM for p in DEV_IDS}
    return summarise(DEV_IDS, score_table(scores, DEV_IDS, RANGES, gems), RANGES)


def prompt_pct(scores: np.ndarray, pids=None) -> np.ndarray:
    """Per-prompt percentile rank in (0, 1], higher = better; NaN stays NaN."""
    out = np.full(N, np.nan, dtype=np.float32)
    for p in (pids if pids is not None else RANGES):
        s, e = RANGES[p]
        x = scores[s:e]
        if np.isnan(x).all():
            continue
        order = np.argsort(np.nan_to_num(x, nan=-np.inf), kind="stable")
        r = np.empty(e - s, dtype=np.float32)
        r[order] = np.arange(1, e - s + 1, dtype=np.float32) / (e - s)
        out[s:e] = r
    return out


# ---------------------------------------------------------------- label-free blocks

def _cols(path: Path, names_path: Path | None, pick) -> tuple[np.ndarray, list[str]]:
    arr = np.load(path, mmap_mode="r")
    if arr.ndim == 1:
        arr = arr[:, None]
    names = (json.loads(names_path.read_text(encoding="utf-8")) if names_path and names_path.exists()
             else [])
    if len(names) != arr.shape[1]:  # missing or mismatched columns.json: generic names
        names = [f"{path.stem}[{j}]" for j in range(arr.shape[1])]
    idx = list(range(arr.shape[1])) if pick is None else [p if isinstance(p, int) else names.index(p) for p in pick]
    if len(arr) != N:
        raise ValueError(f"{path} has {len(arr)} rows, expected {N}")
    return np.asarray(arr[:, idx], dtype=np.float32), [f"{path.parent.name}:{names[j]}" for j in idx]


WD8 = ["wd_mobile_share", "wd_app_share", "wd_desktop_log", "wd_langs", "wd_langs_views_log",
       "wd_langs_rank_matched", "wd_langs_z", "wd_langs_any"]
BUILTIN = {
    # surprise: only the 12 label-free "cheap" columns; its 4 lift columns were fitted on the harness
    # folds (not nested) and are rebuilt here by `lift` with proper nesting.
    "surprise": (EXP / "surprise" / "block.npy", EXP / "surprise" / "columns.json", list(range(12))),
    "charm": (EXP / "charm" / "block.npy", EXP / "charm" / "columns.json", None),
    "wd8": (EXP / "wikidepth" / "block.npy", EXP / "wikidepth" / "columns.json", WD8),
    "wd25": (EXP / "wikidepth" / "block.npy", EXP / "wikidepth" / "columns.json", None),
}


def load_block(spec: str) -> tuple[np.ndarray, list[str]]:
    """'surprise' | 'charm' | 'wd8' | 'wd25' | 'random20' | path.npy[:col,col,...] (label-free only)."""
    if spec == "random20":
        rng = np.random.default_rng(20)
        return rng.standard_normal((N, 20), dtype=np.float32), [f"random[{j}]" for j in range(20)]
    if spec in BUILTIN:
        return _cols(*BUILTIN[spec])
    path, _, cols = spec.partition(".npy:") if ".npy:" in spec else (spec, "", "")
    path = path if path.endswith(".npy") else path + ".npy"
    path = Path(path)
    pick = [int(c) if c.isdigit() else c for c in cols.split(",")] if cols else None
    return _cols(path, path.with_name("columns.json"), pick)


def base_matrix() -> np.ndarray:
    return np.asarray(np.load(DATA / "features.npy", mmap_mode="r"), dtype=np.float32)


# ---------------------------------------------------------------- nested fitted features

def nested(fit_apply, outer, k: int) -> np.ndarray:
    """[N, k] fitted features for outer fold `outer` (None = fit-all). fit_apply(train_folds, target)."""
    out = np.full((N, k), np.nan, dtype=np.float32)
    T = [f for f in range(5) if f != outer]
    for j in T:
        out[FOLD_ROWS[j]] = fit_apply(tuple(f for f in T if f != j), j)
    out[target_rows(outer if outer is not None else "nondev")] = fit_apply(tuple(T), outer if outer is not None else "nondev")
    return out


class Aux:
    """Auxiliary-target stack (treetune s06 recipe), cached on disk per (build seed, training folds)."""

    def __init__(self, X: np.ndarray, tiers, quips, seed: int, tag: str = ""):
        self.X, self.tiers, self.quips, self.seed, self.tag = X, tiers, quips, seed, tag
        self.mem: dict = {}

    def _fit(self, S: tuple) -> None:
        path = CACHE / f"aux{self.tag}_s{self.seed}_{''.join(map(str, S))}.npz"
        if not path.exists():
            t = tic()
            rng = np.random.default_rng(self.seed * 1000 + sum(1 << f for f in S))
            rows = []
            for f in S:
                for pid in FOLDS[f]:
                    s, e = RANGES[pid]
                    ts, qs = self.tiers[s:e], self.quips[s:e]
                    special = np.flatnonzero(qs | (ts == GEM) | (ts <= 2))
                    pick = rng.choice(e - s, min(e - s, 300), replace=False)
                    rows.append(s + np.unique(np.concatenate([special[:300], pick])))
            rows = np.concatenate(rows)
            t_, q_ = self.tiers[rows], self.quips[rows]
            params = {**AUX_PARAMS, "seed": self.seed, "num_threads": THREADS}
            Xtr = self.X[rows]
            models = [lgb.train(params, lgb.Dataset(Xtr, label=y.astype(np.int32)), AUX_ROUNDS)
                      for y in ((t_ <= 2), q_, (t_ == RARE))]
            targets = [f for f in range(5) if f not in S] + (["nondev"] if len(S) == 5 else [])
            preds = {}
            for tg in targets:
                r = target_rows(tg)
                preds[str(tg)] = np.stack([m.predict(self.X[r], raw_score=True) for m in models], 1).astype(np.float32)
            np.savez(path, **preds)
            print(f"    aux fit seed {self.seed} folds {S}: {len(rows)} rows {t()}", flush=True)
        self.mem[S] = dict(np.load(path))

    def __call__(self, S: tuple, target):
        if S not in self.mem:
            self._fit(S)
        return self.mem[S][str(target)]


class Lift:
    """Recognition x surprise lift tables (surprise eval_cheap recipe: 10x10 grid of pv_best_pct by
    a surprise rank, prompt-weighted, shrunk to the overall rate), refitted per fold set."""

    NB, PRIOR = 10, 20.0
    NAMES = ["lift_pv_x_1-cos_prompt_pct", "lift_pv_x_1-cos_centroid_pct",
             "lift_pv_x_1-obv_cent_cos_pct", "lift_pv_x_1-obv_max_cos_pct"]

    def __init__(self, base: np.ndarray, tiers):
        sur = np.load(EXP / "surprise" / "block.npy", mmap_mode="r")
        col = {c: i for i, c in enumerate(BASE_COLS)}
        b = lambda x: np.clip((np.nan_to_num(x, nan=0.0) * self.NB).astype(int), 0, self.NB - 1)  # noqa: E731
        rx = b(base[:, col["pv_best_pct"]])
        surprises = [1 - base[:, col["cos_prompt_pct"]], 1 - base[:, col["cos_centroid_pct"]],
                     1 - np.asarray(sur[:, 1]), 1 - np.asarray(sur[:, 3])]
        self.cells = [(rx * self.NB + b(s)).astype(np.int16) for s in surprises]
        self.w = np.zeros(N)
        self.y = (tiers == GEM).astype(np.float64)
        for p in DEV_IDS:
            s, e = RANGES[p]
            self.w[s:e] = 1.0 / (e - s)
        self.mem: dict = {}

    def _tables(self, S: tuple) -> list[np.ndarray]:
        if S not in self.mem:
            r = np.concatenate([FOLD_ROWS[f] for f in S])
            w, wy = self.w[r], (self.w * self.y)[r]
            out = []
            for c in self.cells:
                wt = np.bincount(c[r], weights=w, minlength=self.NB ** 2)
                wyt = np.bincount(c[r], weights=wy, minlength=self.NB ** 2)
                rate = wyt.sum() / wt.sum()
                out.append(np.log(((wyt + self.PRIOR * rate * 0.01) / (wt + self.PRIOR * 0.01)) / rate))
            self.mem[S] = out
        return self.mem[S]

    def __call__(self, S: tuple, target):
        r = target_rows(target)
        return np.stack([t[c[r]] for t, c in zip(self._tables(S), self.cells)], 1).astype(np.float32)


# ---------------------------------------------------------------- rankers

def sample_rows(pids, tiers, rng, negatives=NEGATIVES):
    picked, labels, weights, groups = [], [], [], []
    for pid in pids:
        s, e = RANGES[pid]
        gems = tiers[s:e] == GEM
        others = np.flatnonzero(~gems)
        if len(others) > negatives:
            others = rng.choice(others, negatives, replace=False)
        chosen = np.sort(np.concatenate([np.flatnonzero(gems), others]))
        lab = gems[chosen]
        picked.append(s + chosen)
        labels.append(lab.astype(np.int32))
        weights.append(np.where(lab, 1.0 / max(lab.sum(), 1), 1.0 / max((~lab).sum(), 1)).astype(np.float32))
        groups.append(len(chosen))
    return np.concatenate(picked), np.concatenate(labels), np.concatenate(weights), groups


def train_ranker(Xtr, y, w, groups, seed, kind="bin"):
    if kind == "bin":
        params = {**RANK_PARAMS, "seed": seed, "num_threads": THREADS}
        return lgb.train(params, lgb.Dataset(Xtr, label=y, weight=w), RANK_ROUNDS)
    params = {**LR_PARAMS, "seed": seed, "num_threads": THREADS}  # harness lambdarank baseline
    return lgb.train(params, lgb.Dataset(Xtr, label=y, group=groups), LR_ROUNDS)
