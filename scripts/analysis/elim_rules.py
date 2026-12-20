"""Single-feature elimination rules and a greedy elimination cascade (out-of-fold).

Every threshold is fitted on 4 dev folds and measured on the 5th.
Writes data/analysis/elim_rules.json and prints compact tables.
"""

import json

import numpy as np

from elim_common import (OUT_DIR, bucket_masks, col, load, summarize,
                         survivor_stats, top1_by_score)

LOSSES = [0.01, 0.02, 0.05, 0.10]
BINARY_RULES = [("pv_any", "==", 0), ("zipf_unknown", "==", 1),
                ("has_digit", "==", 1), ("has_punct", "==", 1),
                ("non_ascii", "==", 1), ("words", ">=", 4), ("words", ">=", 3)]
STEP_LOSS = 0.005
MAX_TRAIN_LOSS = 0.30
SAMPLE_PER_PROMPT = 200
TARGETS = [0.95, 0.90, 0.80]
RNG = np.random.default_rng(0)


def elim_mask(x, direction, t):
    return x < t if direction == "low" else x > t


def single_rules(data):
    folds = data["fold"]
    y = data["y"]
    res = []
    for name in data["names"]:
        x = col(data, name)
        for direction in ("low", "high"):
            for L in LOSSES:
                elim = np.zeros(len(x), dtype=bool)
                for f in range(5):
                    tr = (folds != f) & (y == 1)
                    q = L if direction == "low" else 1 - L
                    t = np.quantile(x[tr], q)
                    te = folds == f
                    elim[te] = elim_mask(x[te], direction, t)
                s = summarize(survivor_stats(data, ~elim))
                res.append({"feat": name, "dir": direction, "L": L,
                            "elim": s["elim_share"], "k_lost": 1 - s["k_ret"]})
    for name, op, v in BINARY_RULES:
        x = col(data, name)
        elim = (x == v) if op == "==" else (x >= v)
        s = summarize(survivor_stats(data, ~elim))
        res.append({"feat": f"{name}{op}{v}", "dir": "fixed", "L": None,
                    "elim": s["elim_share"], "k_lost": 1 - s["k_ret"]})
    return res


def train_sample(data, train_prompts):
    """Per-prompt subsample with macro weights (each prompt counts equally)."""
    pid, y = data["pid"], data["y"]
    in_tr = train_prompts[pid]
    idx_k = np.flatnonzero(in_tr & (y == 1))
    non = np.flatnonzero(in_tr & (y == 0))
    keys = RNG.random(len(non))
    order = np.lexsort((keys, pid[non]))
    non = non[order]
    p_of = pid[non]
    starts = np.flatnonzero(np.r_[True, p_of[1:] != p_of[:-1]])
    rank = np.arange(len(non)) - np.repeat(starts, np.diff(np.r_[starts, len(non)]))
    non = non[rank < SAMPLE_PER_PROMPT]
    n_prompts = train_prompts.sum()
    n_non_p = data["size"] - data["nk"]
    sampled_p = np.bincount(pid[non], minlength=len(data["size"]))
    w_non = (n_non_p[pid[non]] / data["size"][pid[non]]) / sampled_p[pid[non]] / n_prompts
    w_k = 1.0 / data["nk"][pid[idx_k]] / n_prompts
    idx = np.r_[non, idx_k]
    return idx, np.r_[w_non, np.zeros(len(idx_k))], np.r_[np.zeros(len(non)), w_k]


def best_cut(x, w_e, w_k, direction, budget):
    """Threshold maximizing eliminated weight with Krillion weight <= budget."""
    if direction == "high":
        x = -x
    o = np.argsort(x, kind="stable")
    xs, ce, ck = x[o], np.cumsum(w_e[o]), np.cumsum(w_k[o])
    # cut after position i is only valid where the next value differs
    valid = np.r_[xs[1:] != xs[:-1], True]
    ok = valid & (ck <= budget + 1e-12)
    if not ok.any():
        return None, 0.0, 0.0
    i = np.flatnonzero(ok)[np.argmax(ce[ok])]
    t = xs[i + 1] if i + 1 < len(xs) else xs[i] + 1
    t = -t if direction == "high" else t
    return t, ce[i], ck[i]


def greedy_cascade(data, train_prompts):
    idx, w_e, w_k = train_sample(data, train_prompts)
    X = data["X"][idx]
    alive = np.ones(len(idx), dtype=bool)
    rules, lost = [], 0.0
    while lost < MAX_TRAIN_LOSS:
        best = None
        for j, name in enumerate(data["names"]):
            for direction in ("low", "high"):
                t, e, k = best_cut(X[alive, j], w_e[alive], w_k[alive],
                                   direction, STEP_LOSS)
                if t is not None and (best is None or e > best[3]):
                    best = (j, direction, t, e, k)
        if best is None or best[3] <= 1e-6:
            break
        j, direction, t, e, k = best
        alive &= ~elim_mask(X[:, j], direction, t)
        lost += k
        rules.append((j, direction, float(t), lost))
    return rules


def run_cascade(data):
    folds, pid = data["fold"], data["pid"]
    pfold = data["pfold"]
    masks = bucket_masks(data)
    keep_at = {T: np.ones(len(pid), dtype=bool) for T in TARGETS}
    rule_log = {}
    for f in range(5):
        rules = greedy_cascade(data, (pfold != f) & data["has_k"])
        te = folds == f
        Xte = data["X"][te]
        alive = np.ones(te.sum(), dtype=bool)
        for T in TARGETS:
            n_steps = sum(1 for r in rules if r[3] <= 1 - T + 1e-9)
            a = np.ones(te.sum(), dtype=bool)
            for j, d, t, _ in rules[:n_steps]:
                a &= ~elim_mask(Xte[:, j], d, t)
            keep_at[T][te] = a
        rule_log[f] = [(data["names"][j], d, round(t, 3), round(l, 3))
                       for j, d, t, l in rules[:12]]
    out = {}
    for T in TARGETS:
        row = {"all": summarize(survivor_stats(data, keep_at[T]))}
        for name, m in masks.items():
            row[name] = summarize(survivor_stats(data, keep_at[T], m))
        out[T] = row
    return out, rule_log, keep_at


ORDERINGS = ["zipf", "pv_best", "pv_exact", "cos_prompt", "chars",
             "neighbour_sim_pct", "cos_centroid_pct", "zipf_pct", "pv_best_pct"]


def ordering_among_survivors(data, keep):
    res = {}
    for name in ORDERINGS:
        x = col(data, name)
        for sign, tag in ((1, "desc"), (-1, "asc")):
            res[f"{name} {tag}"] = top1_by_score(data, sign * x + 1e-6 * RNG.random(len(x)), keep)
    return res


def main():
    data = load()
    print("prompts with Krillion:", int(data["has_k"].sum()))
    rules = single_rules(data)
    print("\n== single rules (OOF), sorted by elim at fitted loss ==")
    for L in [0.02, 0.05]:
        top = sorted([r for r in rules if r["L"] == L], key=lambda r: -r["elim"])[:8]
        for r in top:
            print(f"L={L:.2f} {r['feat']:>18} {r['dir']:>4}  elim={r['elim']:.3f}  k_lost={r['k_lost']:.3f}")
    for r in rules:
        if r["dir"] == "fixed":
            print(f"fixed {r['feat']:>18}  elim={r['elim']:.3f}  k_lost={r['k_lost']:.3f}")

    cascade, rule_log, keep_at = run_cascade(data)
    print("\n== greedy cascade (OOF) ==")
    for T, row in cascade.items():
        for name, s in row.items():
            print(f"target {T:.2f} {name:>9}: elim={s['elim_share']:.3f} k_ret={s['k_ret']:.3f} "
                  f"med_surv={s['med_surv']:.0f} rand_top1={s['rand_top1']:.4f} base={s['base_top1']:.4f}")
    print("fold0 first rules:", rule_log[0][:8])
    orders = {}
    for T in TARGETS:
        o = ordering_among_survivors(data, keep_at[T])
        best = sorted(o.items(), key=lambda kv: -kv[1])[:4]
        orders[T] = o
        print(f"target {T:.2f} best orderings among survivors:",
              ", ".join(f"{k}={v:.4f}" for k, v in best))
    o_all = ordering_among_survivors(data, None)
    print("no elimination, best orderings:",
          ", ".join(f"{k}={v:.4f}" for k, v in sorted(o_all.items(), key=lambda kv: -kv[1])[:4]))
    (OUT_DIR / "elim_rules.json").write_text(json.dumps(
        {"single": rules, "cascade": {str(k): v for k, v in cascade.items()},
         "rules_fold": rule_log, "orderings": {str(k): v for k, v in orders.items()},
         "orderings_no_elim": o_all}, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
