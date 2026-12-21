"""Why many tries stop helping: where rounds end on a common / rare answer and what the model believed.

Inputs many.npz (sequences per config and try budget) and all.npz (OOF 5-group P, rule checks; true tiers used
only to score). Clean pool only (the 574 prompts the acceptance pre-rank never trained on).

    python scripts/live/points3_manydiag.py "<config name>" [...]   -> data/live/points3/many_diag.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

import points3_core as P3
import points3_many as PM

DIAG_T = (15, 30, 60)
POS_BINS = (1, 2, 4, 6, 11, 16, 21, 31, 41, 61)
CAL_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.01)
CAL_TOP = (5, 15)


def low_tier(t):
    return (t >= 0) & (t <= 3)


def end_info(Q, t, seq, T):
    """(position 1-based, row) of the guess that ends the round, or (0, -1)."""
    for k, r in enumerate(seq[:T]):
        if r >= 0 and t[r] >= 0:
            return k + 1, int(r)
    return 0, -1


def diag_config(d, m, ci, clean):
    names = m["names"].tolist()
    out = {"config": names[ci]}
    tries = m["tries"].tolist()
    for T in DIAG_T:
        ti = tries.index(T)
        ends = {"low": [], "deep": []}
        for i in clean:
            s = slice(d["ptr"][i], d["ptr"][i + 1])
            Q = P3.apply_rules(d["P"][s].astype(np.float64), d["rule_ok"][s])
            t = d["t"][s]
            pos, r = end_info(Q, t, m["seqs"][ci, ti, i], T)
            if r < 0:
                continue
            a = Q[r, 1:].sum()
            rec = (pos, float(a), float(Q[r, 3:].sum() / a), float((Q[r, 1] + Q[r, 2]) / a), int(np.argmax(Q[r, 1:])))
            ends["low" if t[r] <= 3 else "deep"].append(rec)
        res = {}
        for k, v in ends.items():
            v = np.array(v) if v else np.zeros((0, 5))
            h = np.histogram(v[:, 0], bins=POS_BINS)[0] if len(v) else []
            res[k] = dict(n=len(v), share=len(v) / len(clean),
                          pos_hist={f"{POS_BINS[j]}-{POS_BINS[j + 1] - 1}": int(c) for j, c in enumerate(h)},
                          pos_median=float(np.median(v[:, 0])) if len(v) else None,
                          mean_p_acc=float(v[:, 1].mean()) if len(v) else None,
                          mean_p_deep_given_acc=float(v[:, 2].mean()) if len(v) else None,
                          mean_p_low_given_acc=float(v[:, 3].mean()) if len(v) else None,
                          argmax_group_share={g: float((v[:, 4] == gi).mean()) for gi, g in
                                              enumerate(("common", "rare", "deep", "K"))} if len(v) else None)
        out[f"T{T}"] = res
    return out


def calibration(d, m, ci, clean):
    """On the first k guesses of the T=60 sequence: P(accepted) and P(low | accepted) predicted vs observed."""
    ti = m["tries"].tolist().index(60)
    out = {}
    for k in CAL_TOP:
        pa, ya, pl, yl = [], [], [], []
        for i in clean:
            s = slice(d["ptr"][i], d["ptr"][i + 1])
            Q = P3.apply_rules(d["P"][s].astype(np.float64), d["rule_ok"][s])
            t = d["t"][s]
            rows = m["seqs"][ci, ti, i, :k]
            rows = rows[rows >= 0]
            a = Q[rows, 1:].sum(1)
            pa += a.tolist()
            ya += (t[rows] >= 0).tolist()
            acc = t[rows] >= 0
            pl += ((Q[rows, 1] + Q[rows, 2]) / a)[acc].tolist()
            yl += low_tier(t[rows])[acc].tolist()
        pa, ya, pl, yl = map(np.array, (pa, ya, pl, yl))
        tab = []
        for lo, hi in zip(CAL_BINS[:-1], CAL_BINS[1:]):
            sel = (pl >= lo) & (pl < hi)
            if sel.sum():
                tab.append(dict(bin=f"{lo:.1f}-{min(hi, 1):.1f}", n=int(sel.sum()), pred=float(pl[sel].mean()),
                                obs=float(yl[sel].mean())))
        out[f"top{k}"] = dict(n_guesses=len(pa), pred_acc=float(pa.mean()), obs_acc=float(ya.mean()),
                              n_accepted=int(ya.sum()), pred_low_given_acc=float(pl.mean()),
                              obs_low_given_acc=float(yl.mean()), low_calibration=tab)
    return out


def main() -> None:
    d = dict(np.load(PM.OUT / "all.npz"))
    m = dict(np.load(PM.OUT / "many.npz"))
    names = m["names"].tolist()
    clean = np.flatnonzero(~m["leaky"])
    rep = {}
    for nm in sys.argv[1:] or ["points2"]:
        ci = names.index(nm)
        rep[nm] = dict(ends=diag_config(d, m, ci, clean), calibration=calibration(d, m, ci, clean))
        print(json.dumps(rep[nm]), flush=True)
    (PM.OUT / "many_diag.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
