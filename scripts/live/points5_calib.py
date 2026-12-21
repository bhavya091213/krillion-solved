"""Out-of-fold isotonic recalibration of P(accepted) and of the deep+ share, for a points5 OOF file.

For the prompts of outer fold f, both maps are fitted on the other four folds' OOF rows: the top 200 rows per
prompt by P(accepted). Map 1: P(acc) -> observed accepted. Map 2: P(deep+) / P(acc) -> observed deep+ among the
accepted rows. Below the fitted P(acc) range the map is a constant ratio (no flattening of the tail). Inside the
accepted mass the common:rare and deep:Krillion proportions are kept. The forward split (oof_<v>_fwd) gets maps
fitted on the fold OOF rows of its own history prompts (archive days < 121 and unlimited).

    python scripts/live/points5_calib.py <variant> [...]   -> oof_<v>_cal.npz (+ oof_<v>_cal_fwd.npz)
"""

from __future__ import annotations

import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression

import history as H
import points5_hist as P5

TOP = 200


def top_rows(d: dict, prompts_mask: np.ndarray) -> np.ndarray:
    pa = 1 - d["P"][:, 0].astype(np.float64)
    out = []
    for i in np.flatnonzero(prompts_mask):
        s, e = d["ptr"][i], d["ptr"][i + 1]
        out.append(s + np.argsort(-pa[s:e])[:TOP])
    return np.concatenate(out)


def fit_maps(d: dict, rows: np.ndarray):
    P = d["P"][rows].astype(np.float64)
    t = d["t"][rows]
    pa = 1 - P[:, 0]
    m1 = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=1.0).fit(pa, (t >= 0).astype(float))
    acc = t >= 0
    r = P[acc, 3:].sum(1) / np.maximum(pa[acc], 1e-9)
    m2 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(r, (t[acc] >= 4).astype(float))
    return m1, m2, float(pa.min())


def apply_maps(P: np.ndarray, maps) -> np.ndarray:
    m1, m2, lo = maps
    P = P.astype(np.float64)
    pa = 1 - P[:, 0]
    ratio_lo = m1.predict([lo])[0] / max(lo, 1e-9)
    pa2 = np.where(pa >= lo, m1.predict(np.clip(pa, lo, 1)), pa * ratio_lo)
    r = P[:, 3:].sum(1) / np.maximum(pa, 1e-12)
    r2 = m2.predict(np.clip(r, 0, 1))
    lowmass = np.maximum(P[:, 1:3].sum(1), 1e-12)
    highmass = np.maximum(P[:, 3:].sum(1), 1e-12)
    out = np.empty_like(P)
    out[:, 0] = 1 - pa2
    out[:, 1:3] = P[:, 1:3] / lowmass[:, None] * (pa2 * (1 - r2))[:, None]
    out[:, 3:] = P[:, 3:] / highmass[:, None] * (pa2 * r2)[:, None]
    return out.astype(np.float16)


def main() -> None:
    pack = H.load()
    for v in sys.argv[1:]:
        d = dict(np.load(P5.OUT / f"oof_{v}.npz"))
        rows_of = np.repeat(np.arange(len(d["p"])), np.diff(d["ptr"]))
        P = d["P"].copy()
        for f in range(5):
            maps = fit_maps(d, top_rows(d, d["fold"] != f))
            sel = d["fold"][rows_of] == f
            P[sel] = apply_maps(d["P"][sel], maps)
        np.savez(P5.OUT / f"oof_{v}_cal.npz", **{**d, "P": P})
        fwd = P5.OUT / f"oof_{v}_fwd.npz"
        if fwd.exists():
            day = np.array([P5.day_of(pack["ids"][int(x)]) for x in d["p"]])
            maps = fit_maps(d, top_rows(d, ~(day >= 121)))
            e = dict(np.load(fwd))
            np.savez(P5.OUT / f"oof_{v}_cal_fwd.npz", **{**e, "P": apply_maps(e["P"], maps)})
        print("calibrated", v, flush=True)


if __name__ == "__main__":
    main()
