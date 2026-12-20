"""Label-free blocks for `tastetypes`.

gap/block.npy  (Idea 2, "recognised but not recalled"): recognition = Wikipedia page-view percentile in the
               prompt (pv_best_pct) and word familiarity (zipf_pct); recall = distilgpt2 conditional log-prob
               percentiles (lm_total_pct, lm_mean_pct) and embedding closeness percentiles (cos_prompt_pct,
               cos_centroid_pct). Differences, products, within-prompt rank of the gap, and the same for
               answers that have a Wikipedia article only.
pca/block.npy  answer-embedding PCA 16 + prompt-embedding PCA 8 (detector inputs only).
Run: python blocks.py [gap] [pca]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "tastetypes"
META = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
RANGES, COLS = META["ranges"], META["columns"]
N = max(e for _, e in RANGES.values())


def pct_in_prompt(x: np.ndarray) -> np.ndarray:
    """Per-prompt percentile rank in (0, 1] (higher value = higher pct); NaN rows stay NaN and are not ranked."""
    out = np.full(N, np.nan, dtype=np.float32)
    for s, e in RANGES.values():
        v = x[s:e]
        ok = np.flatnonzero(~np.isnan(v))
        if len(ok) == 0:
            continue
        r = np.empty(len(ok), dtype=np.float32)
        r[np.argsort(v[ok], kind="stable")] = np.arange(1, len(ok) + 1) / len(ok)
        out[s + ok] = r
    return out


def gap_block():
    base = np.load(DATA / "features.npy", mmap_mode="r")
    c = {n: i for i, n in enumerate(COLS)}
    g = lambda n: np.asarray(base[:, c[n]], dtype=np.float32)  # noqa: E731
    lm = np.load(OUT.parent / "surprise" / "block_lm_distilgpt2.npy", mmap_mode="r")
    pv, zf, art = g("pv_best_pct"), g("zipf_pct"), g("pv_has_article") > 0
    cp, cc = g("cos_prompt_pct"), g("cos_centroid_pct")
    lmT, lmM = np.asarray(lm[:, 7], np.float32), np.asarray(lm[:, 8], np.float32)
    recall = np.nanmean(np.stack([lmT, lmM, cp, cc]), axis=0)
    recog = (pv + zf) / 2
    gap = pv - recall
    cols = {
        "gap_pv_lmT": pv - lmT, "gap_pv_lmM": pv - lmM, "gap_pv_cosP": pv - cp, "gap_pv_cosC": pv - cc,
        "gap_zipf_lmM": zf - lmM,
        "prod_pv_notrecall": pv * (1 - recall), "prod_recog_notrecall": recog * (1 - recall),
        "gap_comp": gap, "gap_comp_rank": pct_in_prompt(gap),
        "recall_comp_rank": pct_in_prompt(recall), "gap_recog_rank": pct_in_prompt(recog - recall),
    }
    pv_a = pct_in_prompt(np.where(art, g("pv_best_log"), np.nan))
    rec_a = pct_in_prompt(np.where(art, recall, np.nan))
    gap_a = pv_a - rec_a
    cols.update({"art_gap": gap_a, "art_gap_rank": pct_in_prompt(gap_a),
                 "art_prod": pv_a * (1 - rec_a)})
    names = list(cols)
    block = np.stack([cols[n] for n in names], 1).astype(np.float32)
    (OUT / "gap").mkdir(exist_ok=True)
    np.save(OUT / "gap" / "block.npy", block)
    (OUT / "gap" / "columns.json").write_text(json.dumps(names), encoding="utf-8")
    print("gap block", block.shape, "nan share", np.isnan(block).mean(0).round(2).tolist())


def pca_block(ka=16, kp=8):
    from sklearn.decomposition import PCA
    EA = np.load(DATA / "emb_answers.npy", mmap_mode="r")
    idx = np.load(DATA / "emb_index.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(len(EA), 200_000, replace=False))
    pa = PCA(ka, random_state=0).fit(np.asarray(EA[samp], np.float32))
    proj = np.empty((len(EA), ka), np.float32)
    for a in range(0, len(EA), 400_000):
        proj[a:a + 400_000] = pa.transform(np.asarray(EA[a:a + 400_000], np.float32))
    ans = proj[np.asarray(idx)]
    del proj
    EP = np.load(DATA / "emb_prompts.npy")
    pp = PCA(kp, random_state=0).fit_transform(EP).astype(np.float32)
    pro = np.empty((N, kp), np.float32)
    for i, (s, e) in enumerate(RANGES.values()):  # ranges are in prompts.jsonl order
        pro[s:e] = pp[i]
    (OUT / "pca").mkdir(exist_ok=True)
    np.save(OUT / "pca" / "block.npy", np.hstack([ans, pro]))
    (OUT / "pca" / "columns.json").write_text(json.dumps([f"ans_pc{j}" for j in range(ka)] + [f"prm_pc{j}" for j in range(kp)]),
                                              encoding="utf-8")
    print("pca block done; answer PCA var", pa.explained_variance_ratio_.sum().round(3))


if __name__ == "__main__":
    which = sys.argv[1:] or ["gap", "pca"]
    if "gap" in which:
        gap_block()
    if "pca" in which:
        pca_block()
