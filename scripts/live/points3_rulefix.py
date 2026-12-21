"""Effect of the points3 rule fix (drop candidates failing a parsed prompt rule when enough others pass).

Compares many.npz configs "points3_nofix" (rule-failing candidates only down-weighted x0.02) and
"dp c8 r35 s1" (same utility and safe try, rule fix) on the dev prompts where a rule was parsed and at least
one candidate fails it. Reports per try budget: points per round, outcome mix, how often a rule-failing
candidate is guessed, and how often it is the first guess.

    python scripts/live/points3_rulefix.py   -> data/live/points3/rulefix.json
"""

from __future__ import annotations

import json

import numpy as np

import points3_game as G
import points3_many as PM


def main() -> None:
    d = np.load(PM.OUT / "all.npz")
    m = dict(np.load(PM.OUT / "many.npz"))
    names = m["names"].tolist()
    ok, ptr = d["rule_ok"], d["ptr"]
    n = len(m["p"])
    has = np.array([not ok[ptr[i]:ptr[i + 1]].all() for i in range(n)])
    out = {"n_prompts_with_failing_candidates": int(has.sum()), "n_clean": int((has & ~m["leaky"]).sum())}
    for nm in ("points3_nofix", "dp c8 r35 s1"):
        ci = names.index(nm)
        for ti, T in enumerate(m["tries"].tolist()):
            sq = m["seqs"][ci, ti][has][:, :T]
            fails, first = [], []
            for row, i in zip(sq, np.flatnonzero(has)):
                r = row[row >= 0]
                okp = ok[ptr[i]:ptr[i + 1]]
                fails.append(int((~okp[r]).sum()))
                first.append(bool(len(r) and not okp[r[0]]))
            tiers = m["tiers"][ci, ti][has]
            u = G.units(tiers)
            out[f"{nm}/T{T}"] = dict(pts_per_round=float(5 * u.mean()), deep_plus=float((tiers >= 4).mean()),
                                     low=float(((tiers >= 0) & (tiers <= 3)).mean()), none=float((tiers < 0).mean()),
                                     mean_rule_fail_guesses=float(np.mean(fails)), first_fails=float(np.mean(first)))
            print(nm, T, {k: round(v, 3) for k, v in out[f"{nm}/T{T}"].items()}, flush=True)
    (PM.OUT / "rulefix.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
