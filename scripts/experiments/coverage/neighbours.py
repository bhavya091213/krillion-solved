"""Point 5: how often is a pool title close to the prompt (bge-small cosine top-1000) NOT an
accepted answer, and which cheap features separate accepted from rejected neighbours.
Dev prompts only. 'in_other' = the string is an accepted answer of some OTHER dev prompt
(the pool's own in_past flag leaks the prompt's own answers, so it is not used).
Writes data/experiments/coverage/neighbours.json.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

import numpy as np

from cov_common import OUT, ROOT, dev_prompts, norm_key, size_group

sys.path.insert(0, str(ROOT / "scripts" / "pool"))
import wiki_pool  # noqa: E402

TOP = 1000
BATCH = 128


def auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ties
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = sums[inv] / cnt[inv]
    pos = y.sum()
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def band(values, edges, labels, y):
    out = {}
    idx = np.digitize(values, edges)
    for b, lab in enumerate(labels):
        m = idx == b
        if m.any():
            out[lab] = {"n": int(m.sum()), "accepted": float(y[m].mean())}
    return out


def main() -> None:
    prompts = dev_prompts()
    all_ids = [json.loads(l)["id"] for l in open(ROOT / "data/dataset/prompts.jsonl", encoding="utf-8")]
    row_of = {i: k for k, i in enumerate(all_ids)}
    pvecs = np.load(ROOT / "data/dataset/emb_prompts.npy")[[row_of[p["id"]] for p in prompts]].astype(np.float32)
    pool = wiki_pool.load()
    print("pool loaded", flush=True)
    answer_sets = [{norm_key(a) for a in p["answers"]} for p in prompts]
    owners = defaultdict(int)
    for s in answer_sets:
        for k in s:
            owners[k] += 1

    feats = defaultdict(list)
    for start in range(0, len(prompts), BATCH):
        idx, cos = pool.search_many(pvecs[start:start + BATCH], TOP)
        for j in range(len(idx)):
            p = prompts[start + j]
            acc = answer_sets[start + j]
            rows = idx[j]
            keys = [norm_key(pool.strings[i]) for i in rows]
            y = np.array([k in acc for k in keys])
            feats["y"].append(y)
            feats["rank"].append(np.arange(1, TOP + 1))
            feats["cos"].append(cos[j])
            feats["views"].append(pool.pv4[rows, 1])
            feats["exact_views"].append(pool.pv4[rows, 0])
            feats["words"].append(np.array([len(k.split()) for k in keys]))
            feats["qualifier"].append(pool.best_bracket[rows] != 0)
            feats["digit"].append(np.array([bool(re.search(r"\d", pool.strings[i])) for i in rows]))
            feats["comma_colon"].append(np.array([("," in pool.strings[i]) or (":" in pool.strings[i]) for i in rows]))
            feats["in_other"].append(np.array([owners.get(k, 0) - (k in acc) > 0 for k in keys]))
            feats["size"].append(np.full(TOP, len(p["answers"])))
        print(f"{start + len(idx)}/{len(prompts)}", flush=True)
    F = {k: np.concatenate(v) for k, v in feats.items()}
    y = F["y"]
    res = {"n_neighbours": int(len(y)), "accepted_overall": float(y.mean())}
    res["by_rank"] = band(F["rank"], [11, 51, 201], ["1-10", "11-50", "51-200", "201-1000"], y)
    res["by_views_log10"] = band(F["views"], [1.5, 2.5, 3.5, 4.5], ["<30/mo", "30-300", "300-3k", "3k-30k", ">30k"], y)
    res["by_words"] = band(F["words"], [2, 3, 4], ["1", "2", "3", "4+"], y)
    res["by_size_group"] = {g: {"n": int(m.sum()), "accepted": float(y[m].mean())}
                            for g in ("<100", "100-999", "1000+")
                            for m in [np.array([size_group(s) == g for s in F["size"][::TOP]]).repeat(TOP)]}
    for flag in ("qualifier", "digit", "comma_colon", "in_other"):
        m = F[flag]
        res[f"flag_{flag}"] = {"share": float(m.mean()), "accepted_if_true": float(y[m].mean()),
                               "accepted_if_false": float(y[~m].mean())}
    res["auc"] = {k: auc(F[k].astype(float) * (-1 if k in ("rank", "words") else 1), y)
                  for k in ("cos", "rank", "views", "exact_views", "words", "in_other")}
    top50 = F["rank"] <= 50
    res["top50_by_views_log10"] = band(F["views"][top50], [1.5, 2.5, 3.5, 4.5],
                                       ["<30/mo", "30-300", "300-3k", "3k-30k", ">30k"], y[top50])
    res["top50_in_other"] = {"accepted_if_true": float(y[top50 & F["in_other"]].mean()),
                             "accepted_if_false": float(y[top50 & ~F["in_other"]].mean()),
                             "share_true": float(F["in_other"][top50].mean())}
    (OUT / "neighbours.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
