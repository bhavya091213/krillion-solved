"""Write retriever candidate arms for the 100 benchmark prompts (data/experiments/generate/selection.json).

    python make_arm.py [N]   -> data/experiments/generate/out_retr_{hist,wiki,mix}/shard_XX.json  (N best, default 50)

Each list is the fold-honest "acc" re-ranker order (rerank.py), distinct name keys, best first.
retr_mix merges the history and Wikipedia lists by re-ranker probability.
"""

from __future__ import annotations

import json
import sys

import numpy as np

import rcommon as R

GEN = R.ROOT / "data" / "experiments" / "generate"


def lists(which, D, pool):
    z = np.load(R.BIG / f"ranked_{which}.npz", allow_pickle=True)
    text = (lambda r: pool.strings[r]) if which == "wiki" else (lambda r: D["hstr"][r])
    out = {}
    for pid, rows, pa in zip(z["ids"].tolist(), z["acc"], z["p_acc"]):
        out[pid] = [(text(int(r)), float(p)) for r, p in zip(rows[:500], pa[:500])]
    return out


def dedupe(pairs, n):
    seen, out = set(), []
    for s, _ in pairs:
        k = R.name_key(s)
        if k not in seen:
            seen.add(k); out.append(s)
        if len(out) == n:
            break
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    sel = json.loads((GEN / "selection.json").read_text(encoding="utf-8"))
    D = R.load()
    known = set(D["ids"])
    assert all(p in known for p in sel), "selection contains a non-development prompt"
    import wiki_pool
    pool = wiki_pool.load()
    H, W = lists("hist", D, pool), lists("wiki", D, pool)
    arms = {"retr_hist": {p: dedupe(H[p], n) for p in sel},
            "retr_wiki": {p: dedupe(W[p], n) for p in sel},
            "retr_mix": {p: dedupe(sorted(H[p] + W[p], key=lambda x: -x[1]), n) for p in sel}}
    for arm, d in arms.items():
        folder = GEN / f"out_{arm}"
        folder.mkdir(exist_ok=True)
        for s in range(5):
            part = {p: d[p] for p in sel[s * 20:(s + 1) * 20]}
            (folder / f"shard_{s:02d}.json").write_text(json.dumps(part, ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
        print(arm, len(d), "prompts")


if __name__ == "__main__":
    main()
