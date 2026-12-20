"""Shared CV machinery for the treetune experiment.

Mirrors scripts/harness.py exactly (same folds, same negative sampling RNG,
same scoring) but lets the caller change labels, weights, objectives,
negative sampling and features. Only development prompts' labels are ever read
for training; test-prompt labels are masked to -1 when the label cache is built.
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

from harness import score_table, summarise, print_summary  # noqa: E402
from train_tree import PARAMS, ROUNDS, NEGATIVES_PER_PROMPT, SAMPLE_SEED  # noqa: E402

DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "treetune"
OUT.mkdir(parents=True, exist_ok=True)
GEM = 5
RARE, DEEP = 3, 4

META = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
RANGES = META["ranges"]
COLUMNS = META["columns"]
SPLIT = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
FOLDS = SPLIT["dev_folds"]
DEV_IDS = [i for f in FOLDS for i in f]
PROMPT_IDS = list(RANGES.keys())
N = max(e for _, e in RANGES.values())


def dev_labels() -> tuple[np.ndarray, np.ndarray]:
    """int8 tiers and bool quip flags, with every non-dev row set to -1 / False."""
    tpath, qpath = OUT / "_dev_tiers.npy", OUT / "_dev_quips.npy"
    if tpath.exists():
        return np.load(tpath), np.load(qpath)
    dev = set(DEV_IDS)
    tiers = np.full(N, -1, dtype=np.int8)
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in dev:
                s, e = RANGES[row["id"]]
                tiers[s:e] = row["tiers"]
    quips = np.load(DATA / "quip_flags.npy", mmap_mode="r")
    q = np.zeros(N, dtype=bool)
    for pid in DEV_IDS:
        s, e = RANGES[pid]
        q[s:e] = quips[s:e]
    np.save(tpath, tiers)
    np.save(qpath, q)
    return tiers, q


def gem_dict(tiers: np.ndarray) -> dict:
    return {pid: tiers[RANGES[pid][0]:RANGES[pid][1]] == GEM for pid in DEV_IDS}


def base_features() -> np.ndarray:
    return np.asarray(np.load(DATA / "features.npy", mmap_mode="r"), dtype=np.float32)


def report(scores: np.ndarray, tiers: np.ndarray, label: str, quiet: bool = False) -> dict:
    gems = gem_dict(tiers)
    summary = summarise(DEV_IDS, score_table(scores, DEV_IDS, RANGES, gems), RANGES)
    if not quiet:
        print_summary(label, summary)
    return summary


def line(summary: dict, label: str) -> str:
    a = summary["all"]
    b = [summary.get(k, {}).get("top1", float("nan")) for k in ("set under 100", "set 100-999")]
    return (f"{label:48s} top1 {100*a['top1']:5.1f} top5 {100*a['top5']:5.1f} top10 {100*a['top10']:5.1f} "
            f"r50 {100*a['recall50']:5.1f} r100 {100*a['recall100']:5.1f} mrr {a['mrr']:.4f} "
            f"| t1<100 {100*b[0]:4.1f} t1 100-999 {100*b[1]:4.1f}")


def default_sampler(pid, rng, tiers, negatives):
    s, e = RANGES[pid]
    t = tiers[s:e]
    gems = t == GEM
    others = np.flatnonzero(~gems)
    if len(others) > negatives:
        others = rng.choice(others, negatives, replace=False)
    return np.sort(np.concatenate([np.flatnonzero(gems), others]))


def binary_label(t, q):
    return (t == GEM).astype(np.int32)


def run_cv(
    X: np.ndarray,
    tiers: np.ndarray,
    quips: np.ndarray,
    *,
    params: dict | None = None,
    rounds: int = ROUNDS,
    negatives: int = NEGATIVES_PER_PROMPT,
    label_fn=binary_label,
    sampler=default_sampler,
    weight_fn=None,
    seeds=(SAMPLE_SEED,),
    sample_seed_follows: bool = False,
    threads: int = 3,
    row_filter=None,
    fold_features=None,
    eval_cap: int | None = None,
) -> np.ndarray:
    """Out-of-fold scores averaged over seeds (NaN outside dev).

    label_fn(tiers_chosen, quips_chosen) -> int labels (gain levels or 0/1).
    weight_fn(pid, chosen, labels) -> per-row weights or None.
    fold_features(index) -> extra matrix [N, k] (or None) for fold-dependent stacked features.
    row_filter(pid) -> bool, train only on these prompts (e.g. a set-size bucket).
    """
    scores = np.zeros(N, dtype=np.float64)
    counted = np.zeros(N, dtype=np.float32)
    for seed in seeds:
        settings = {**PARAMS, **(params or {}), "num_threads": threads, "seed": seed}
        for index, held_out in enumerate(FOLDS):
            extra = fold_features(index) if fold_features else None
            rng = np.random.default_rng(seed if sample_seed_follows else SAMPLE_SEED)
            picked, targets, groups, weights = [], [], [], []
            for pid in (i for j, f in enumerate(FOLDS) if j != index for i in f):
                if row_filter is not None and not row_filter(pid):
                    continue
                s, _ = RANGES[pid]
                chosen = sampler(pid, rng, tiers, negatives)
                lab = label_fn(tiers[s + chosen], quips[s + chosen])
                picked.append(s + chosen)
                targets.append(lab)
                groups.append(len(chosen))
                if weight_fn is not None:
                    weights.append(weight_fn(pid, chosen, lab))
            rows = np.concatenate(picked)
            Xtr = X[rows] if extra is None else np.hstack([X[rows], extra[rows]])
            ds = lgb.Dataset(Xtr, label=np.concatenate(targets),
                             group=groups if settings["objective"] != "binary" else None,
                             weight=np.concatenate(weights) if weights else None)
            t0 = time.time()
            model = lgb.train(settings, ds, num_boost_round=rounds)
            TIMES['train'] += time.time() - t0
            t0 = time.time()
            held_rows = np.concatenate([eval_rows(p, tiers, eval_cap) for p in held_out
                                        if row_filter is None or row_filter(p)] or [np.zeros(0, int)])
            if len(held_rows):
                Xte = X[held_rows] if extra is None else np.hstack([X[held_rows], extra[held_rows]])
                scores[held_rows] += model.predict(Xte, raw_score=True)
                counted[held_rows] += 1
            TIMES['predict'] += time.time() - t0
    out = np.full(N, np.nan, dtype=np.float32)
    ok = counted > 0
    out[ok] = (scores[ok] / counted[ok]).astype(np.float32)
    return out


EVAL_CAP = None  # prediction turned out cheap (training dominates); exact eval everywhere
TIMES = {'train': 0.0, 'predict': 0.0}


def eval_rows(pid: str, tiers: np.ndarray, cap: int | None) -> np.ndarray:
    """Absolute rows of a held-out prompt to score. With a cap, big prompts are scored on
    all gems + a fixed random sample of `cap` others (same sample for every config)."""
    s, e = RANGES[pid]
    if cap is None or e - s <= cap:
        return np.arange(s, e)
    t = tiers[s:e]
    gems = np.flatnonzero(t == GEM)
    others = np.flatnonzero(t != GEM)
    if len(others) <= cap:
        return np.arange(s, e)
    rng = np.random.default_rng(int(s) % (2**31))
    return s + np.sort(np.concatenate([gems, rng.choice(others, cap, replace=False)]))


def fast_report(scores: np.ndarray, tiers: np.ndarray, label: str = "", quiet: bool = True) -> dict:
    """Metrics from capped scoring: estimated rank = 1 + (#sampled others above best gem) * (others / sampled)."""
    dev_rows = np.concatenate([np.arange(*RANGES[p]) for p in DEV_IDS])
    if not np.isnan(scores[dev_rows]).any():
        return report(scores, tiers, label, quiet=quiet)
    table = []
    for pid in DEV_IDS:
        s, e = RANGES[pid]
        sc, t = scores[s:e], tiers[s:e]
        ok = ~np.isnan(sc)
        gem = (t == GEM) & ok
        if not gem.any():
            table.append([0.0] * 6)  # never happens for dev prompts with gems
            continue
        best = sc[gem].max()
        neg = ok & (t != GEM)
        factor = (t != GEM).sum() / max(neg.sum(), 1)
        rank = 1 + (sc[neg] > best).sum() * factor
        table.append([float(rank <= k) for k in (1, 5, 10, 50, 100)] + [1.0 / rank])
    summary = summarise(DEV_IDS, np.array(table), RANGES)
    if not quiet:
        print_summary(label, summary)
    return summary


class Log:
    """Append result lines to a results file and stdout."""

    def __init__(self, name: str):
        self.path = OUT / f"results_{name}.txt"

    def __call__(self, summary: dict, label: str, extra: str = "") -> None:
        text = line(summary, label) + (f"  {extra}" if extra else "")
        print(text, flush=True)
        with self.path.open("a", encoding="utf-8") as h:
            h.write(text + "\n")


def tic():
    t = time.time()
    return lambda: f"{time.time() - t:.0f}s"
