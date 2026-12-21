"""Extra orders on the arrays evaluate.py saved (no model calls): a fold-honest prior for strings outside history.

The tier model never saw strings without history, and it over-rates them (union+rules is not better than
hist+rules). Here such a string's P(accepted) and tier mix come from a bin table fitted on the other dev folds'
rule prompts only: bin = (source: wiki / words, history norm outside the candidate set or not, zipf bin,
cosine-to-prompt quartile within the prompt's extra strings). Orders added to eval.json's:
  union prior              history rows from the tier model, extra rows from the bin prior, DP + safe last try
  union prior deep-first   same, DP on (0, 0, 0, 85, 100)
  hist deep-first + prior fallback  history deep-first DP for 5 tries, then the best-prior extra string

    python scripts/experiments/wordrules/variants.py  -> data/experiments/wordrules/eval2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as EV  # noqa: E402

ZB = EV.ZBINS


def bins(z):
    d = np.load(z)
    if len(d["zipf"]) == 0:
        return d, np.zeros(0, np.int64)
    zb = np.searchsorted(ZB, d["zipf"], side="right") - 1
    r = np.argsort(np.argsort(d["cos"], kind="stable"), kind="stable") / max(len(d["cos"]) - 1, 1)
    cb = np.minimum((r * 4).astype(int), 3)
    return d, (d["src"].astype(np.int64) * 6 + zb) * 4 + cb


def fit_prior(items, fold):
    n, acc, grp = np.zeros(96), np.zeros(96), np.zeros((96, 5))
    for d, b in items:
        if int(d["fold"]) == fold or not len(b):
            continue
        t = d["ta"][int(d["nh"]):]
        np.add.at(n, b, 1)
        ok = t >= 0
        np.add.at(acc, b[ok], 1)
        np.add.at(grp, (b[ok], EV.GROUP[t[ok]]), 1)
    rate = (acc + 0.5) / (n + 20)
    mix = (grp + 0.2) / (grp.sum(1, keepdims=True) + 1)
    return rate, mix


def main() -> None:
    rows = json.loads((EV.OUT / "eval.json").read_text(encoding="utf-8"))
    items = {pid: bins(EV.ARR / f"{pid}.npz") for pid in rows}
    priors = {f: fit_prior(items.values(), f) for f in range(5)}
    for pid, (d, b) in items.items():
        nh = int(d["nh"])
        PA, fa, ta = d["PA"], d["fa"], d["ta"]
        rate, mix = priors[int(d["fold"])]
        Pu = np.zeros((len(ta), 5))
        Pu[:nh] = PA[:nh]
        if len(b):
            Pu[nh:, 1:] = rate[b][:, None] * mix[b][:, 1:] / mix[b][:, 1:].sum(1, keepdims=True)
            Pu[nh:, 0] = 1 - rate[b]
        a, e, dv = Pu[:, 1:].sum(1) * fa, (Pu @ EV.UG) * fa, (Pu @ EV.VD) * fa
        res = rows[pid]["res"]
        for tries in EV.TRIES:
            o = {}
            if len(ta):
                o["union prior"] = ta[EV.seq_policy(a, e, tries)]
                o["union prior deep-first"] = ta[EV.seq_policy(a, dv, tries)]
                hseq = EV.E2.dp(a[:nh], dv[:nh], tries - 1) if nh and tries > 1 else []
                if nh and tries == 1:
                    hseq = EV.E2.dp(a[:nh], dv[:nh], 1)
                ext = [nh + int(np.argmax(dv[nh:] / np.maximum(a[nh:], 1e-9)))] if len(ta) > nh and tries > 1 else []
                o["hist deep-first + prior fallback"] = ta[list(hseq) + ext]
            res[str(tries)].update({k: list(EV.play(v, tries)) for k, v in o.items()})
    (EV.OUT / "eval2.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
    print("wrote", EV.OUT / "eval2.json")


if __name__ == "__main__":
    main()
