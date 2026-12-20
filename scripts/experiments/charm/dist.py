"""Step 4: group 2, internal semantic distance from per-word bge-small embeddings.

Per distinct answer: pairwise cosine between its words (first 6 words), cosine of first vs last
word, and cosine between the whole-answer embedding and each of its words (how compositional
the name is). Per row: cosine between each word and the prompt embedding (mean/max/min,
modifier = first word, head = last word). Writes blk_dist.npy (+ .json). No labels used.
"""

from __future__ import annotations

import sys

import numpy as np

from charm_common import CACHE, DATASET, agg, load_csr, ranges, save_block

MAX_WORDS = 6
CHUNK = 1_000_000


def rowdot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a.astype(np.float32), b.astype(np.float32))


def answer_level(ptr, ids, owner, wemb, aemb):
    n = len(ptr) - 1
    nw = np.diff(ptr)
    # whole-answer vs word cosine, chunked over tokens
    aw = np.empty(len(ids), np.float32)
    for s in range(0, len(ids), CHUNK):
        e = min(s + CHUNK, len(ids))
        o = owner[s:e]
        order = np.argsort(o, kind="stable")  # owner is already sorted; keeps mmap reads sequential
        aw[s:e] = rowdot(wemb[ids[s:e]], aemb[o[order]])[np.argsort(order)]
    a = agg(aw, owner, n)
    single = nw <= 1
    aw_mean, aw_min = a["mean"], a["min"]
    # pairwise cosine among first MAX_WORDS words
    total = np.zeros(n)
    count = np.zeros(n)
    low = np.full(n, np.inf)
    first_last = np.full(n, np.nan, np.float32)
    multi = np.flatnonzero(nw > 1)
    for i in range(MAX_WORDS):
        for j in range(i + 1, MAX_WORDS):
            sel = multi[nw[multi] > j]
            if not len(sel):
                continue
            for s in range(0, len(sel), CHUNK):
                part = sel[s:s + CHUNK]
                c = rowdot(wemb[ids[ptr[part] + i]], wemb[ids[ptr[part] + j]])
                total[part] += c
                count[part] += 1
                low[part] = np.minimum(low[part], c)
    for s in range(0, len(multi), CHUNK):
        part = multi[s:s + CHUNK]
        first_last[part] = rowdot(wemb[ids[ptr[part]]], wemb[ids[ptr[part + 1] - 1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        pair_mean = (total / count).astype(np.float32)
    low[count == 0] = np.nan
    return {
        "pair_cos_mean": pair_mean, "pair_cos_min": low.astype(np.float32), "first_last_cos": first_last,
        "ans_word_cos_mean": np.where(single, np.nan, aw_mean).astype(np.float32),
        "ans_word_cos_min": np.where(single, np.nan, aw_min).astype(np.float32),
    }


def row_level(ptr, ids, rows, wemb, prompts, spans):
    names = ("wp_cos_mean", "wp_cos_max", "wp_cos_min", "wp_cos_mod", "wp_cos_head", "wp_head_minus_mod")
    out = np.full((len(rows), len(names)), np.nan, np.float32)
    for p, (start, end) in enumerate(spans):
        ans = rows[start:end]
        nw = np.diff(ptr)[ans]
        has = nw > 0
        idx = np.flatnonzero(has)
        tok_owner = np.repeat(idx, nw[idx])
        tok = ids[np.concatenate([np.arange(ptr[a], ptr[a + 1]) for a in ans[idx]])] if len(idx) else np.zeros(0, int)
        uniq, inv = np.unique(tok, return_inverse=True)
        sims = (wemb[uniq].astype(np.float32) @ prompts[p]).astype(np.float32)[inv]
        a = agg(sims, tok_owner, end - start)
        seg = out[start:end]
        seg[:, 0], seg[:, 1], seg[:, 2] = a["mean"], a["max"], a["min"]
        first_pos = np.concatenate([[0], np.cumsum(nw[idx])[:-1]]).astype(int) if len(idx) else np.zeros(0, int)
        last_pos = first_pos + nw[idx] - 1
        multi = nw[idx] > 1
        seg[idx[multi], 3] = sims[first_pos[multi]]
        seg[idx[multi], 4] = sims[last_pos[multi]]
        seg[:, 5] = seg[:, 4] - seg[:, 3]
    return dict(zip(names, out.T))


def main() -> int:
    ptr, ids, owner = load_csr()
    wemb = np.load(CACHE / "word_emb.npy")
    aemb = np.load(DATASET / "emb_answers.npy", mmap_mode="r")
    rows = np.load(DATASET / "emb_index.npy")
    prompts = np.load(DATASET / "emb_prompts.npy")
    spans = ranges()
    import json
    ids_order = json.loads((DATASET / "features.json").read_text())["ranges"]
    order = sorted(ids_order, key=lambda k: ids_order[k][0])
    # emb_prompts is in prompts.jsonl order, which is also row order
    assert [tuple(ids_order[k]) for k in order] == spans
    per_answer = answer_level(ptr, ids, owner, wemb, aemb)
    print("answer-level done", flush=True)
    cols = {k: v[rows] for k, v in per_answer.items()}
    cols.update(row_level(ptr, ids, rows, wemb, prompts, spans))
    block = np.column_stack(list(cols.values())).astype(np.float32)
    save_block("dist", block, list(cols))
    print("dist:", block.shape, "finite share", np.round(np.isfinite(block).mean(axis=0), 2).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
