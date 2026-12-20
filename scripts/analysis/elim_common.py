"""Shared loading and per-prompt metrics for the elimination analysis (dev only)."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "analysis" / "elim_dev.npz"
OUT_DIR = ROOT / "data" / "analysis"
KRILL = 5
BUCKETS = [(0, 100, "<100"), (100, 1000, "100-999"), (1000, 10000, "1k-10k"),
           (10000, 10**9, ">10k")]


def load():
    d = np.load(CACHE)
    data = {k: d[k] for k in d.files}
    pid = data["pid"]
    data["names"] = [str(n) for n in data["names"]]
    data["y"] = (data["tier"] == KRILL).astype(np.int8)
    data["size"] = np.bincount(pid)
    data["nk"] = np.bincount(pid, weights=data["y"]).astype(int)
    data["pfold"] = np.zeros(len(data["size"]), dtype=np.int8)
    data["pfold"][pid] = data["fold"]
    data["parchive"] = np.zeros(len(data["size"]), dtype=np.int8)
    data["parchive"][pid] = data["archive"]
    # Prompts with no Krillion are excluded from every Krillion metric.
    data["has_k"] = data["nk"] > 0
    return data


def col(data, name):
    return data["X"][:, data["names"].index(name)]


def survivor_stats(data, keep, prompts_mask=None):
    """Per-prompt survival metrics for a boolean keep mask over answers.

    Returns dict of per-prompt arrays restricted to prompts with a Krillion.
    """
    pid, y = data["pid"], data["y"]
    n_p = len(data["size"])
    surv = np.bincount(pid, weights=keep, minlength=n_p)
    ksurv = np.bincount(pid, weights=keep & (y == 1), minlength=n_p)
    m = data["has_k"].copy()
    if prompts_mask is not None:
        m &= prompts_mask
    size, nk = data["size"][m], data["nk"][m]
    s, ks = surv[m], ksurv[m]
    return {
        "kept_frac": s / size,
        "surv": s,
        "k_retained": ks > 0,  # at least one Krillion survives
        "rand_top1": np.where(s > 0, ks / np.maximum(s, 1), 0.0),
        "base_top1": nk / size,
    }


def summarize(st):
    return {
        "elim_share": 1 - st["kept_frac"].mean(),
        "k_ret": st["k_retained"].mean(),
        "med_surv": float(np.median(st["surv"])),
        "rand_top1": st["rand_top1"].mean(),
        "base_top1": st["base_top1"].mean(),
    }


def bucket_masks(data):
    size = data["size"]
    out = {name: (size >= lo) & (size < hi) for lo, hi, name in BUCKETS}
    out["archive"] = data["parchive"] == 1
    out["unlimited"] = data["parchive"] == 0
    return out


def top1_by_score(data, score, keep=None):
    """Mean per-prompt top-1 hit (ties broken by worst case-free random: first max)."""
    pid, y = data["pid"], data["y"]
    s = score.astype(np.float64).copy()
    if keep is not None:
        s[~keep] = -np.inf
    order = np.lexsort((-s, pid))
    first = np.r_[True, pid[order][1:] != pid[order][:-1]]
    best = order[first]
    hits = np.zeros(len(data["size"]))
    hits[pid[best]] = y[best]
    return hits[data["has_k"]].mean()


def rank_frac_of_krillion(data, score):
    """Per prompt: best Krillion's rank fraction (0 = top) under score desc."""
    pid, y = data["pid"], data["y"]
    order = np.lexsort((-score, pid))
    starts = np.flatnonzero(np.r_[True, pid[order][1:] != pid[order][:-1]])
    pos = np.empty(len(pid), dtype=np.int64)
    rank_in = np.arange(len(pid)) - np.repeat(starts, np.diff(np.r_[starts, len(pid)]))
    pos[order] = rank_in
    big = np.iinfo(np.int64).max
    best = np.full(len(data["size"]), big)
    np.minimum.at(best, pid[y == 1], pos[y == 1])
    m = data["has_k"]
    return best[m], best[m] / data["size"][m], m
