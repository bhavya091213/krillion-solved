"""Idea A, raw phenomenon on development prompts only (no model, no test labels).

How often is a prompt's Krillion a string that was the Krillion in ANOTHER dev prompt, against
the same rate for non-Krillion answers, and how does that depend on prompt similarity?
Writes data/experiments/promptkernel/rawstats.json and prints aggregated tables.
"""

from __future__ import annotations

import json

import numpy as np

import pkcommon as K

C = K.C


def pairs_by_answer(rows: np.ndarray, aid: np.ndarray, rp: np.ndarray):
    """All (row a, row b) pairs of dev rows that share a normalised answer and sit in different prompts."""
    order = rows[np.argsort(aid[rows], kind="stable")]
    a_sorted = aid[order]
    starts = np.flatnonzero(np.r_[True, a_sorted[1:] != a_sorted[:-1]])
    counts = np.diff(np.r_[starts, len(order)])
    multi = counts > 1
    A, B = [], []
    for st, c in zip(starts[multi], counts[multi]):
        g = order[st:st + c]
        i, j = np.meshgrid(g, g, indexing="ij")
        i, j = i.ravel(), j.ravel()
        keep = rp[i] != rp[j]
        A.append(i[keep])
        B.append(j[keep])
    return np.concatenate(A), np.concatenate(B)


def main():
    aid, rp = K.answer_ids(), K.row_prompt()
    tiers, _ = C.dev_labels()
    S = K.prompt_sim()
    dev = C.rows_of(C.DEV_IDS)
    a, b = pairs_by_answer(dev, aid, rp)
    print(f"dev rows {len(dev)}, cross-prompt same-string pairs {len(a)}")
    gem = tiers == C.GEM
    sim = S[rp[a], rp[b]]
    n = C.N
    seen = np.zeros(n, bool); seen[a] = True
    gem_else = np.zeros(n, bool); gem_else[a[gem[b]]] = True
    max_gem_sim = np.full(n, -1.0, np.float32)
    np.maximum.at(max_gem_sim, a[gem[b]], sim[gem[b]])
    rd_else = np.zeros(n, bool); rd_else[a[(tiers[b] == 3) | (tiers[b] == 4)]] = True
    is_g = gem[dev]
    out = {"dev_rows": int(len(dev)), "pairs": int(len(a)), "krillion_rows": int(is_g.sum())}

    def rate(mask):
        m = mask[dev]
        return dict(krill=float(m[is_g].mean()), other=float(m[~is_g].mean()),
                    p_krill_given=float(is_g[m].mean()) if m.any() else None, n_rows=int(m.sum()))

    out["base_p_krill"] = float(is_g.mean())
    out["appears_in_other_prompt"] = rate(seen)
    out["krillion_in_other_prompt"] = rate(gem_else)
    out["rare_or_deepcut_in_other_prompt"] = rate(rd_else)
    out["krillion_elsewhere_by_max_sim"] = {}
    for lo, hi in ((-1, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
        m = gem_else & (max_gem_sim >= lo) & (max_gem_sim < hi)
        out["krillion_elsewhere_by_max_sim"][f"{lo:.1f}-{hi:.1f}"] = rate(m)
    # prompt level: share of dev prompts whose Krillion was a Krillion somewhere else, and how
    # sharp the flag is inside a prompt (flagged rows per prompt, top-1 if we picked a flagged row)
    pr = {"prompts": 0, "with_repeat_krillion": 0, "flagged_rows_in_those": [], "prompts_with_any_flag": 0,
          "flag_precision_per_prompt": []}
    for p in C.DEV_IDS:
        s, e = C.RANGES[p]
        g, f = gem[s:e], gem_else[s:e]
        pr["prompts"] += 1
        pr["with_repeat_krillion"] += int((g & f).any())
        if f.any():
            pr["prompts_with_any_flag"] += 1
            pr["flag_precision_per_prompt"].append(float((g & f).sum() / f.sum()))
            if (g & f).any():
                pr["flagged_rows_in_those"].append(int(f.sum()))
    out["prompt_level"] = dict(
        prompts=pr["prompts"], with_repeat_krillion=pr["with_repeat_krillion"],
        prompts_with_any_flag=pr["prompts_with_any_flag"],
        mean_flag_precision=float(np.mean(pr["flag_precision_per_prompt"])),
        median_flagged_rows_when_hit=float(np.median(pr["flagged_rows_in_those"])) if pr["flagged_rows_in_those"] else None)
    (K.OUT / "rawstats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
