"""Label-free structural features per prompt from embeddings + page views already on disk.

Writes data/experiments/treetune/block.npy (float32 [N, k]) and columns.json.
Covers every prompt (dev and test); uses no labels.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import json
import warnings

import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import KMeans

from common import COLUMNS, DATA, N, OUT, RANGES, tic

warnings.filterwarnings("ignore")
COL = {c: i for i, c in enumerate(COLUMNS)}
NAMES = [
    "art_pv_rank", "art_zipf_rank", "log_n_above_pv", "pv_minus_top10", "zipf_minus_top10",
    "cos_top10proto", "cos_top10proto_pct",
    "clu_logsize", "clu_share", "clu_size_pct", "clu_mean_pv", "clu_mean_pv_pct", "clu_pv_rank",
    "clu_zipf_rank", "clu_cos", "clu_cos_rank", "clu_art_share",
    "fclu_logsize", "fclu_pv_rank", "fclu_singleton",
    "p_share_article", "p_median_pv", "p_std_pv", "p_disp", "pv_z", "p_top10_pv",
]
SAMPLE = 4000
rng = np.random.default_rng(0)


def pct(x: np.ndarray) -> np.ndarray:
    """Rank in [0,1], 1 = largest; ties averaged."""
    if len(x) <= 1:
        return np.full(len(x), 0.5, dtype=np.float32)
    return ((rankdata(x) - 1) / (len(x) - 1)).astype(np.float32)


def group_pct(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    out = np.full(len(values), 0.5, dtype=np.float32)
    order = np.argsort(labels, kind="stable")
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    for g in np.split(order, bounds):
        out[g] = pct(values[g])
    return out


def cluster(E: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(E)
    if k < 2 or n < 4:
        return np.zeros(n, dtype=np.int32), E.mean(0, keepdims=True)
    fit = E if n <= SAMPLE else E[rng.choice(n, SAMPLE, replace=False)]
    km = KMeans(n_clusters=k, n_init=2, max_iter=60, random_state=0).fit(fit)
    C = km.cluster_centers_.astype(np.float32)
    if n <= SAMPLE:
        return km.labels_.astype(np.int32), C
    lab = np.empty(n, dtype=np.int32)
    for s in range(0, n, 50000):
        lab[s:s + 50000] = np.argmax(E[s:s + 50000] @ C.T, axis=1)
    return lab, C


def prompt_block(F: np.ndarray, E: np.ndarray) -> np.ndarray:
    n = len(F)
    out = np.full((n, len(NAMES)), np.nan, dtype=np.float32)
    o = {name: i for i, name in enumerate(NAMES)}
    pv, zipf, art = F[:, COL["pv_best_log"]], F[:, COL["zipf"]], F[:, COL["pv_has_article"]] > 0
    if art.sum() >= 1:
        out[art, o["art_pv_rank"]] = pct(pv[art])
        out[art, o["art_zipf_rank"]] = pct(zipf[art])
    sorted_pv = np.sort(pv)
    out[:, o["log_n_above_pv"]] = np.log1p(n - np.searchsorted(sorted_pv, pv, side="right"))
    top = np.argsort(-pv, kind="stable")[: max(1, n // 10)]
    out[:, o["pv_minus_top10"]] = pv - pv[top].mean()
    out[:, o["zipf_minus_top10"]] = zipf - zipf[top].mean()
    proto = E[top].mean(0)
    proto /= np.linalg.norm(proto) + 1e-9
    cp = E @ proto
    out[:, o["cos_top10proto"]] = cp
    out[:, o["cos_top10proto_pct"]] = pct(cp)

    k = int(np.clip(round(np.sqrt(n / 4)), 2, 50))
    lab, C = cluster(E, k)
    sizes = np.bincount(lab, minlength=len(C)).astype(np.float32)
    mean_pv = np.bincount(lab, weights=pv, minlength=len(C)) / np.maximum(sizes, 1)
    art_share = np.bincount(lab, weights=art.astype(float), minlength=len(C)) / np.maximum(sizes, 1)
    out[:, o["clu_logsize"]] = np.log(sizes[lab])
    out[:, o["clu_share"]] = sizes[lab] / n
    out[:, o["clu_size_pct"]] = pct(sizes[lab])
    out[:, o["clu_mean_pv"]] = mean_pv[lab]
    out[:, o["clu_mean_pv_pct"]] = pct(mean_pv[lab])
    out[:, o["clu_pv_rank"]] = group_pct(pv, lab)
    out[:, o["clu_zipf_rank"]] = group_pct(zipf, lab)
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    cc = np.einsum("ij,ij->i", E, Cn[lab])
    out[:, o["clu_cos"]] = cc
    out[:, o["clu_cos_rank"]] = group_pct(cc, lab)
    out[:, o["clu_art_share"]] = art_share[lab]

    kf = int(np.clip(round(np.sqrt(n)), 2, 200))
    flab, _ = cluster(E, kf)
    fs = np.bincount(flab, minlength=flab.max() + 1).astype(np.float32)
    out[:, o["fclu_logsize"]] = np.log(fs[flab])
    out[:, o["fclu_pv_rank"]] = group_pct(pv, flab)
    out[:, o["fclu_singleton"]] = (fs[flab] <= 1).astype(np.float32)

    med, sd = np.median(pv), pv.std() + 1e-6
    out[:, o["p_share_article"]] = art.mean()
    out[:, o["p_median_pv"]] = med
    out[:, o["p_std_pv"]] = sd
    out[:, o["p_disp"]] = F[:, COL["cos_centroid"]].mean()
    out[:, o["pv_z"]] = (pv - med) / sd
    out[:, o["p_top10_pv"]] = pv[top].mean()
    return out


def main() -> None:
    feats = np.load(DATA / "features.npy", mmap_mode="r")
    emb = np.load(DATA / "emb_answers.npy", mmap_mode="r")
    eidx = np.load(DATA / "emb_index.npy", mmap_mode="r")
    block = np.lib.format.open_memmap(OUT / "block.npy", mode="w+", dtype=np.float32, shape=(N, len(NAMES)))
    t = tic()
    for j, (pid, (s, e)) in enumerate(RANGES.items()):
        F = np.asarray(feats[s:e], dtype=np.float32)
        idx = np.asarray(eidx[s:e])
        uniq, inv = np.unique(idx, return_inverse=True)
        E = np.asarray(emb[uniq], dtype=np.float32)[inv]
        block[s:e] = prompt_block(F, E)
        if j % 200 == 0:
            print(f"  {j}/{len(RANGES)} {t()}", flush=True)
    block.flush()
    (OUT / "columns.json").write_text(json.dumps(NAMES), encoding="utf-8")
    print("done", t())


if __name__ == "__main__":
    main()
