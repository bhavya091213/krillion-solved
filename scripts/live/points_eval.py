"""Fold-honest evaluation of the points policy on development prompts, then the final fits.

1. Tier models (flat and hier, points_model.py) are fitted 5 times, once per dev fold left out, on
   the training rows of points_data.py; each evaluation prompt is scored by the fit that excluded its
   fold, so its own tiers are never seen by the model scoring it (its features are leave-one-prompt-
   out too). Stage 2 (+R) is fitted on evaluation prompts of the other folds.
2. Simulated play: each policy emits a guess sequence; walk it against the prompt's true accepted
   list (casefold norm match) with a try limit of 1, 3 or 6; the round scores the game points of the
   first accepted guess, 0 if none.
3. Final models on all rows -> data/models/points/.

    python scripts/live/points_eval.py      -> data/live/points/sim.json (+ printed tables)
Honest: candidates, acceptance model on these prompts, flat / hier. Optimistic: anything using the
saved Krillion ranker (solver order, +R), because that ranker saw every dev prompt's Krillions.
"""

from __future__ import annotations

import json
import time

import numpy as np

import config as K
import history as H
import points_data as PD
import points_features as PF
import points_model as PM
import score_policy as SP

OUT = PD.OUT
TRIES = (1, 3, 6)
POINTS = np.array(SP.UTILITIES["points"])


def raw_tier_maps(pack, prompts) -> dict:
    """prompt -> {norm: raw tier 0..5} (best tier when several strings share a norm)."""
    want = set(prompts)
    sid_of = {s: i for i, s in enumerate(pack["strings"])}
    out = {}
    with (K.DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for p, line in enumerate(h):
            if p not in want:
                continue
            row = json.loads(line)
            m = {}
            for a, t in zip(row["answers"], row["tiers"]):
                n = int(pack["norm_of"][sid_of[a]])
                if n not in m or POINTS[t] > POINTS[m[n]]:
                    m[n] = t
            out[p] = m
    return out


def oof(kind, tr, ev) -> np.ndarray:
    path = OUT / f"oof_{kind}.npy"
    if path.exists():
        return np.load(path)
    P = np.zeros((len(ev["y"]), 5))
    row_fold = np.repeat(ev["fold"], np.diff(ev["ptr"]))
    for j in range(5):
        t = time.time()
        m = tr["fold"] != j
        models = PM.fit(kind, tr["X"][m], tr["y"][m], tr["w"][m])
        r = row_fold == j
        P[r] = PM.predict(models, ev["X"][r])
        print(f"  {kind} fold {j}: {m.sum()} rows {time.time() - t:.0f}s", flush=True)
    np.save(path, P)
    return P


def oof_stage2(P, raw, ev) -> np.ndarray:
    out = P.copy()
    row_fold = np.repeat(ev["fold"], np.diff(ev["ptr"]))
    for j in range(5):
        s2 = PM.fit_stage2(P[row_fold != j], raw[row_fold != j], ev["y"][row_fold != j])
        out[row_fold == j] = PM.apply_stage2(P[row_fold == j], raw[row_fold == j], s2)
    return out


def walk(norms, order, tmap, tries):
    for i in order[:tries]:
        t = tmap.get(int(norms[i]))
        if t is not None:
            return int(t)
    return -1


def simulate(name, policy, ev, tmaps, sizes) -> dict:
    """policy(a, b, tries) -> ordered row indices (relative to the prompt's slice)."""
    res = {}
    for tries in TRIES:
        tiers, exp = [], []
        for i, p in enumerate(ev["p"]):
            a, b = ev["ptr"][i], ev["ptr"][i + 1]
            order, e = policy(a, b, tries)
            tiers.append(walk(ev["norms"][a:b], order, tmaps[p], tries))
            exp.append(e)
        tiers = np.array(tiers)
        pts = np.where(tiers >= 0, POINTS[np.clip(tiers, 0, 5)], 0)
        strata = {lab: float(pts[(sizes >= lo) & (sizes < hi)].mean()) for (lo, hi), lab in
                  zip(PD.STRATA, ("<100", "100-999", "1k+"))}
        res[tries] = dict(mean=float(pts.mean()), dive=float(7 * pts.mean()),
                          se=float(pts.std(ddof=1) / np.sqrt(len(pts))),
                          share={n: float(np.mean(tiers == k)) for k, n in enumerate(SP.TIER_NAMES)} |
                          {"none": float(np.mean(tiers < 0))},
                          by_size=strata, expected=float(np.nanmean(exp)) if exp[0] is not None else None)
    r6 = res[6]
    print(f"{name:22s} " + "  ".join(f"{t}: {res[t]['mean']:5.1f}" for t in TRIES) +
          f" | 6 tries K {100 * r6['share']['krillion']:4.1f}% deep {100 * r6['share']['deepcut']:4.1f}% "
          f"rare {100 * r6['share']['rare']:4.1f}% common "
          f"{100 * (r6['share']['plankton'] + r6['share']['tooclever'] + r6['share']['schooler']):4.1f}% "
          f"none {100 * r6['share']['none']:4.1f}%"
          + (f" | E[pts] {r6['expected']:.1f}" if r6["expected"] is not None else ""), flush=True)
    return res


def order_policy(score):
    def f(a, b, tries):
        return np.argsort(-score[a:b], kind="stable")[:tries].tolist(), None
    return f


def dp_policy(P, utility):
    ug = SP.group_utility(SP.UTILITIES[utility])

    def f(a, b, tries):
        seq, ev_ = SP.best_sequence(P[a:b], ug, tries)
        return seq, (SP.expected_points(P[a:b], SP.group_utility(SP.UTILITIES["points"]), seq))
    return f


def eu_policy(P, utility):
    e = P @ SP.group_utility(SP.UTILITIES[utility])

    def f(a, b, tries):
        o = np.argsort(-e[a:b], kind="stable")[:tries].tolist()
        return o, SP.expected_points(P[a:b], SP.group_utility(SP.UTILITIES["points"]), o)
    return f


def familiar_policy(ev, pack):
    zipf = pack["zipf"][pack["rep"][ev["norms"]]]

    def f(a, b, tries):
        top = np.argsort(-ev["acc"][a:b], kind="stable")[:300]
        return top[np.argsort(-zipf[a:b][top], kind="stable")][:tries].tolist(), None
    return f


def main() -> None:
    t0 = time.time()
    pack = H.load()
    tr = dict(np.load(OUT / "train.npz"))
    ev = dict(np.load(OUT / "eval.npz"))
    rk = OUT / "ranker.npz"
    raw = np.load(rk)["raw"] if rk.exists() else None
    tmaps = raw_tier_maps(pack, ev["p"].tolist())
    sizes = pack["sizes"][ev["p"]]
    print(f"train {len(tr['y'])} rows, eval {len(ev['p'])} prompts / {len(ev['y'])} rows; "
          f"eval label mix {np.bincount(ev['y'], minlength=5)}", flush=True)
    P = {k: oof(k, tr, ev) for k in ("flat", "hier")}
    from sklearn.metrics import roc_auc_score
    acc_y = ev["y"] > 0
    print("OOF AUC accepted: accept-model " + f"{roc_auc_score(acc_y, ev['acc']):.3f}" +
          "".join(f", {k} {roc_auc_score(acc_y, v[:, 1:].sum(1)):.3f}" for k, v in P.items()))
    m = acc_y
    for k, v in P.items():
        pa = v[m, 1:].sum(1)
        print(f"  {k}: AUC deep-or-better | accepted "
              f"{roc_auc_score(ev['y'][m] >= 3, (v[m, 3] + v[m, 4]) / pa):.3f}; Krillion | accepted "
              f"{roc_auc_score(ev['y'][m] == 4, v[m, 4] / pa):.3f}; calibration: mean P(acc) "
              f"{v[:, 1:].sum(1).mean():.4f} vs rate {acc_y.mean():.4f}")
    if raw is not None:
        P["hier+R"] = oof_stage2(P["hier"], raw, ev)
        v = P["hier+R"]
        print(f"  hier+R: Krillion | accepted AUC {roc_auc_score(ev['y'][m] == 4, v[m, 4] / v[m, 1:].sum(1)):.3f}"
              f" (ranker raw alone {roc_auc_score(ev['y'][m] == 4, raw[m]):.3f})")
    print(f"\nsimulated play, {len(ev['p'])} dev prompts; mean points per round at 1 / 3 / 6 tries")
    pol = {}
    if raw is not None:
        pol["solver (K-ranked)*"] = order_policy(raw + ev["acc"])
    pol["acceptance-only"] = order_policy(ev["acc"])
    pol["familiar"] = familiar_policy(ev, pack)
    for k in P:
        star = "*" if "+R" in k else ""
        pol[f"{k} P(acc) order{star}"] = order_policy(P[k][:, 1:].sum(1))
        pol[f"{k} EU points{star}"] = eu_policy(P[k], "points")
        pol[f"{k} DP points{star}"] = dp_policy(P[k], "points")
        pol[f"{k} DP kheavy{star}"] = dp_policy(P[k], "kheavy")
        pol[f"{k} DP deep{star}"] = dp_policy(P[k], "deep")
    results = {name: simulate(name, f, ev, tmaps, sizes) for name, f in pol.items()}
    (OUT / "sim.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\n* uses the saved Krillion ranker (saw dev labels): optimistic. {time.time() - t0:.0f}s")
    print("final fits on all rows ...", flush=True)
    s2 = PM.fit_stage2(P["hier"], raw, ev["y"]) if raw is not None else None
    for k in ("flat", "hier"):
        PM.save(PM.fit(k, tr["X"], tr["y"], tr["w"]), k, s2 if k == "hier" else None)
    meta = dict(features=PF.FEATURES, groups=PF.GROUPS, rounds=PM.ROUNDS, params=PM.BASE,
                n_train_rows=int(len(tr["y"])), stage2=s2, eval_prompts=len(ev["p"]))
    (PM.MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved models to {PM.MODEL_DIR} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
