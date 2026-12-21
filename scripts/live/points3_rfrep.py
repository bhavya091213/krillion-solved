"""Report for the rule-first pipeline and the per-prompt ordering switch (input rfeval.npz).

Rows: points2, p3many (current points3 --utility many), rf_ep (+ rule-first cull), rf_df (deep-first
everywhere), literal->df (deep-first exactly when a literal rule fired, nothing fitted), and the switch
"df when signal >= threshold" with the threshold (and, for "CV any signal", the signal too) chosen per dev fold
on the other four folds of the same pool by P500 at that try budget. Pools as points3_report (clean, eval300,
games) plus the rule prompts alone (switch fitted on the full pool, evaluated on rule prompts; P500 there is
a 7-round convolution over rule prompts only). Paired bootstrap SEs vs points2 and vs p3many.

    python scripts/live/points3_rfrep.py   -> data/live/points3/rfrep.json (+ printed table)
"""

from __future__ import annotations

import json

import numpy as np

import history as H
import points3_game as G
import points3_manyrep as MR
import points3_report as R
import points3_rfeval as E

QS = np.linspace(0, 100, 41)


def fit_threshold(s: np.ndarray, u_ep: np.ndarray, u_df: np.ndarray, w: np.ndarray, m: np.ndarray):
    """Best (P500, threshold) on rows m; threshold inf = never deep-first (listed first: ties keep ep)."""
    cands = [np.inf] + sorted(set(np.percentile(s[m], QS).tolist()), reverse=True)
    best = (-1.0, np.inf)
    for thr in cands:
        u = np.where(s >= thr, u_df, u_ep)
        v = MR.p500(u[m], w[m])
        if v > best[0] + 1e-12:
            best = (v, thr)
    return best


def cv_switch(S: np.ndarray, names: list[str], u_ep, u_df, w, fold):
    """Per-prompt 'use df' mask, chosen signals and thresholds per fold."""
    use = np.zeros(len(u_ep), bool)
    chosen = []
    for j in range(5):
        m = (fold != j) & (w > 0)
        fits = [(fit_threshold(S[k], u_ep, u_df, w, m), k) for k in range(len(names))]
        (v, thr), k = max(fits, key=lambda x: x[0][0])
        use[fold == j] = S[k][fold == j] >= thr
        chosen.append((names[k], round(float(thr), 4)))
    return use, chosen


def main() -> None:
    e = dict(np.load(E.OUT / "rfeval.npz"))
    cfgs, sigs = e["cfgs"].tolist(), e["signals"].tolist()
    fold, rule, lit = e["fold"], e["is_rule"], e["literal"]
    pl = R.pools(dict(p=e["p"], leaky=e["leaky"]), H.load())
    rep = {}
    for ti, T in enumerate(e["tries"].tolist()):
        U = {c: G.units(e["tiers"][k, ti]) for k, c in enumerate(cfgs)}
        S = e["sig"][:, ti, :]
        for pool in ("clean", "eval300", "games"):
            w = pl["all"] if pool == "games" else pl[pool]
            rows = {"points2": U["points2"], "p3many": U["p3many"], "rf_ep (b)": U["rf_ep"], "rf_df": U["rf_df"],
                    "literal->df": np.where(lit, U["rf_df"], U["rf_ep"])}
            chosen = {}
            for k, nm in enumerate(sigs):
                use, ch = cv_switch(S[k:k + 1], [nm], U["rf_ep"], U["rf_df"], w, fold)
                rows[f"switch {nm}"], chosen[nm] = np.where(use, U["rf_df"], U["rf_ep"]), (ch, _share(use, w, rule))
            use, ch = cv_switch(S, sigs, U["rf_ep"], U["rf_df"], w, fold)
            rows["switch CV any (c)"], chosen["any"] = np.where(use, U["rf_df"], U["rf_ep"]), (ch, _share(use, w, rule))
            subsets = [(pool, w, pl["strat"] if pool == "eval300" else None)]
            if pool != "games":
                subsets.append((f"{pool}/rule", w * rule, None))
            else:
                subsets.append(("all/rule", rule.astype(float), None))
            for name, ww, strat in subsets:
                res = {}
                for k, u in rows.items():
                    if name == "games":
                        res[k] = MR.games_metrics(u, pl["games"])
                    else:
                        res[k] = MR.metrics(u, ww, strat)
                        res[k]["pts"] = float(5 * (u * ww).sum() / ww.sum())
                if name != "games":
                    for ref in ("points2", "p3many", "rf_ep (b)"):
                        base = res[ref]["boot"]
                        for k, r in res.items():
                            r[f"d_{ref}"] = r["p500"] - res[ref]["p500"]
                            r[f"d_{ref}_se"] = float((r["boot"] - base).std())
                    for r in res.values():
                        r["se"] = float(r.pop("boot").std())
                for k, r in res.items():
                    line = f"T{T:<2d} {name:13s} {k:22s} P500 {100 * r['p500']:5.1f}+-{100 * r['se']:3.1f} " \
                           f"mean {r['mean']:4.0f} med {r['median']:4.0f}"
                    if name != "games":
                        line += (f" | d2 {100 * r['d_points2']:+5.1f}+-{100 * r['d_points2_se']:3.1f} "
                                 f"dB {100 * r['d_rf_ep (b)']:+5.1f}+-{100 * r['d_rf_ep (b)_se']:3.1f} | pts {r['pts']:4.1f} "
                                 f"none {100 * r['none']:4.1f} com {100 * r['common']:4.1f} rare {100 * r['rare']:4.1f} "
                                 f"deep {100 * r['deep']:4.1f} K {100 * r['K']:4.1f}")
                    print(line, flush=True)
                rep[f"T{T}/{name}"] = res
            m = w > 0
            full = {nm: fit_threshold(S[k], U["rf_ep"], U["rf_df"], w, m)[1] for k, nm in enumerate(sigs)}
            chosen["full_pool_fit"] = full
            print(f"T{T:<2d} {pool} chosen: {chosen}", flush=True)
            rep[f"T{T}/{pool}/chosen"] = chosen
    (E.OUT / "rfrep.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")


def _share(use, w, rule):
    """Share of pool prompts switched to deep-first: rule prompts / other prompts."""
    m = w > 0
    return [round(float(use[m & rule].mean()), 3) if (m & rule).any() else None,
            round(float(use[m & ~rule].mean()), 3)]


if __name__ == "__main__":
    main()
