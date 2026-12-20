"""Build a cached dev-only answer table for the elimination analysis.

Reads only prompts listed in split.json "dev_folds". Test prompts are skipped
before their labels are looked at. Output: data/analysis/elim_dev.npz
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "analysis" / "elim_dev.npz"


def within_prompt_pct(values, pid):
    """Rank-percentile (0..1) of each value within its prompt."""
    out = np.empty(len(values), dtype=np.float32)
    starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    ends = np.r_[starts[1:], len(pid)]
    for s, e in zip(starts, ends):
        v = values[s:e]
        order = np.argsort(np.argsort(v, kind="stable"), kind="stable")
        out[s:e] = order / max(e - s - 1, 1)
    return out


def main():
    split = json.loads((DS / "split.json").read_text(encoding="utf-8"))
    fold_of = {p: f for f, ids in enumerate(split["dev_folds"]) for p in ids}
    meta = json.loads((DS / "features.json").read_text(encoding="utf-8"))
    cols = meta["columns"]
    ranges = meta["ranges"]
    feats = np.load(DS / "features.npy", mmap_mode="r")
    pv = np.load(DS / "pageviews.npy", mmap_mode="r")

    rows, tiers, pids, folds, srcs = [], [], [], [], []
    pv_rows = []
    prompt_ids = []
    offset = 0
    with open(DS / "prompts.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            n = len(rec["answers"])
            start = offset
            offset += n
            pid = rec["id"]
            if pid not in fold_of:
                continue  # test or dropped: never read its tiers
            s, e = ranges[pid]
            assert e - s == n and s == start, (pid, s, e, start, n)
            k = len(prompt_ids)
            prompt_ids.append(pid)
            rows.append(np.asarray(feats[s:e], dtype=np.float32))
            pv_rows.append(np.asarray(pv[s:e], dtype=np.float32))
            tiers.append(np.asarray(rec["tiers"], dtype=np.int8))
            pids.append(np.full(n, k, dtype=np.int32))
            folds.append(np.full(n, fold_of[pid], dtype=np.int8))
            srcs.append(np.full(n, rec["source"] == "archive", dtype=np.int8))

    X = np.concatenate(rows)
    P = np.concatenate(pv_rows)
    pid = np.concatenate(pids)
    extra = {
        "pv_exact_pct": within_prompt_pct(P[:, 0], pid),
        "pv_best_pct": within_prompt_pct(P[:, 1], pid),
        "pv_ctx_pct": within_prompt_pct(P[:, 4], pid),
    }
    names = cols + ["pv_exact", "pv_best", "pv_variants", "pv_any", "pv_ctx"]
    names += list(extra)
    X = np.hstack([X, P, np.column_stack(list(extra.values()))]).astype(np.float32)
    np.savez(
        OUT, X=X, names=np.array(names), tier=np.concatenate(tiers), pid=pid,
        fold=np.concatenate(folds), archive=np.concatenate(srcs),
        prompt_ids=np.array(prompt_ids),
    )
    print("prompts", len(prompt_ids), "answers", len(pid), "features", len(names))


if __name__ == "__main__":
    main()
