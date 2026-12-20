"""Can the tier model re-order language-model candidates? (points2, idea 4)

For each prompt a generator arm covered (data/experiments/generate/out_<arm>/shard_*.json, best first):
features for the generated strings are built leave-one-prompt-out exactly as for history candidates
(strings missing from the history pool get an all-zero history block: no counts, no neighbours), and they
are scored by the fold model that did not see the prompt's fold (data/live/points2/folds/multi5_f<j>.txt).
Matching against the truth follows scripts/experiments/generate/score.py (lower-case, non-alphanumerics
to spaces). The generator-rank prior (acceptance and points by rank) is cross-fitted by dev fold.

Orders compared at 1 / 3 / 6 tries: generator order; tier-model DP over the generated strings; a blend
(logit average of model and rank-prior acceptance, model's value-if-accepted); history DP (points policy
on its own candidates); and the union of generated and history candidates.

    python scripts/live/points2_gen.py small_ex [large_ex small_plain]  -> data/live/points2/gen_<arm>.json
"""

from __future__ import annotations

import json
import re
import sys
import time

import lightgbm as lgb
import numpy as np

import config as K
import accept as A
import candidates as C
import history as H
import points_data as PD
import points_features as PF
import points2_eval as E
import points2_rules as R

GEN = K.ROOT / "data" / "experiments" / "generate"
FOLDS = E.OUT / "folds"
POINTS = np.array([10, 15, 30, 60, 85, 100])
UG = E.UG
RANK_BINS = np.array([0, 1, 2, 3, 5, 8, 12, 20, 35, 10**6])


def gnorm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_arm(arm):
    d = {}
    for p in sorted((GEN / f"out_{arm}").glob("shard_*.json")):
        d.update(json.loads(p.read_text(encoding="utf-8")))
    return d


def truth_tables(ids):
    out = {}
    with (K.DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            row = json.loads(line)
            if row["id"] in ids:
                t = {}
                for a, tier in zip(row["answers"], row["tiers"]):
                    t[gnorm(a)] = max(t.get(gnorm(a), -1), tier)
                out[row["id"]] = t
    return out


def build_rows(pack, tiers, pemb, accept, p, strings, nkey):
    """Features for history candidates (capped set) + generated strings. Returns X, labels-free meta."""
    pool = C.pool_top(pack, pemb[[p]], K.N_POOL, [C.exclusive_norms(pack, p)])[0]
    g = C.generate(pack, pemb, pemb[p].copy(), cap=0, exclude_prompt=p, pool=pool)
    union = len(g["norms"])
    acc = accept.predict(A.features(pack, g, p), raw_score=True, num_threads=K.THREADS)
    keep = np.argsort(-acc, kind="stable")[:PD.CAP]
    pos_union = {int(n): i for i, n in enumerate(g["norms"].tolist())}
    keep_set = set(keep.tolist())
    gen_norm = [nkey.get(H.norm_key(s)) for s in strings]
    extra = sorted({n for n in gen_norm if n is not None and pos_union.get(n) not in keep_set})
    idx_u = [pos_union[n] for n in extra if n in pos_union]
    out_u = np.array([n for n in extra if n not in pos_union], np.int64)
    cols = ("best_sim", "cos", "votes", "sim_sum")
    gg = {k: np.r_[g[k][keep], g[k][idx_u]] for k in ("norms",) + cols}
    gg["norms"] = np.r_[gg["norms"], out_u].astype(np.int64)
    for k in ("best_sim", "votes", "sim_sum"):
        gg[k] = np.r_[gg[k], np.zeros(len(out_u), np.float32)]
    gg["cos"] = np.r_[gg["cos"], C.norm_cos(pack, out_u, pemb[p].copy()) if len(out_u) else []].astype(np.float32)
    gg["neighbours"], gg["neighbour_sims"] = g["neighbours"], g["neighbour_sims"]
    X = PF.features(pack, tiers, gg, p, union)
    row_of = {int(n): i for i, n in enumerate(gg["norms"].tolist())}
    gen_row = [row_of.get(n) if n is not None else None for n in gen_norm]
    return X, gg["norms"], len(keep), gen_row


def unknown_rows(X, strings):
    Z = np.zeros((len(strings), X.shape[1]), np.float32)
    Z[:, -2] = [len(s) for s in strings]
    Z[:, -1] = [s.count(" ") + 1 for s in strings]
    Z[:, 24:28] = X[0, 24:28]  # prompt-level columns are known
    return Z


def rank_prior(per, folds):
    """Cross-fitted P(accepted) and E[points | accepted] by generator rank bin."""
    out = {}
    for j in set(folds.values()):
        acc = np.zeros(len(RANK_BINS) - 1)
        n = np.zeros_like(acc)
        for pid, tiers in per.items():
            if folds[pid] == j:
                continue
            b = np.searchsorted(RANK_BINS, np.arange(len(tiers)), side="right") - 1
            np.add.at(n, b, 1)
            np.add.at(acc, b, np.asarray(tiers) >= 0)
        out[j] = (acc + 1) / (n + 10)
    return out


def play(seq_tiers, tries):
    return next((int(POINTS[t]) for t in seq_tiers[:tries] if t >= 0), 0), \
        next((t for t in seq_tiers[:tries] if t >= 0), -1)


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def main() -> None:
    t0 = time.time()
    arms = sys.argv[1:] or ["small_ex"]
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    accept = A.load()
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    fold_of = {p: j for j, f in enumerate(split["dev_folds"]) for p in f}
    models = {j: lgb.Booster(model_file=str(FOLDS / f"multi5_f{j}.txt")) for j in range(5)}
    nkey = {}
    for i, s in enumerate(pack["strings"]):
        nkey.setdefault(H.norm_key(s), int(pack["norm_of"][i]))
    pidx = {pid: i for i, pid in enumerate(pack["ids"])}
    for arm in arms:
        gen = load_arm(arm)
        truth = truth_tables(set(gen))
        gen_tiers = {pid: [truth[pid].get(gnorm(s), -1) for s in lst] for pid, lst in gen.items()}
        prior = rank_prior(gen_tiers, {pid: fold_of[pid] for pid in gen})
        rows = {}
        for n_done, (pid, strings) in enumerate(gen.items()):
            p, j = pidx[pid], fold_of[pid]
            strings = list(dict.fromkeys(strings))
            X, norms, n_hist, gen_row = build_rows(pack, tiers, pemb, accept, p, strings, nkey)
            P = models[j].predict(X, num_threads=K.THREADS)
            unk = [i for i, r in enumerate(gen_row) if r is None]
            Pg = np.zeros((len(strings), 5))
            Pg[[i for i, r in enumerate(gen_row) if r is not None]] = P[[r for r in gen_row if r is not None]]
            if unk:
                Pg[unk] = models[j].predict(unknown_rows(X, [strings[i] for i in unk]), num_threads=K.THREADS)
            tt = np.array([truth[pid].get(gnorm(s), -1) for s in strings])
            hist_t = np.array([truth[pid].get(gnorm(pack["strings"][pack["rep"][n]]), -1) for n in norms[:n_hist]])
            a_m, e_m = Pg[:, 1:].sum(1), Pg @ UG
            b = np.searchsorted(RANK_BINS, np.arange(len(strings)), side="right") - 1
            a_g = prior[j][b]
            a_b = 1 / (1 + np.exp(-(0.5 * logit(a_m) + 0.5 * logit(a_g))))
            e_b = a_b * e_m / np.maximum(a_m, 1e-9)
            Ph = P[:n_hist]
            hist_only = np.array([i for i in range(n_hist) if i not in set(r for r in gen_row if r is not None)])
            u_a = np.r_[a_b, Ph[hist_only, 1:].sum(1)]
            u_e = np.r_[e_b, Ph[hist_only] @ UG]
            u_t = np.r_[tt, hist_t[hist_only]]
            rules = R.parse(pack["texts"][p])
            fr = np.array([1.0 if R.check(rules, x) else E.RULE_FACTOR for x in strings]) if rules else np.ones(len(strings))
            a_r, e_r = a_b * fr, e_b * fr

            def with_fallback(a, e, tries):
                seq = E.dp(a, e, tries - 1 if tries >= 6 else tries)
                if tries >= 6:
                    seq += [j for j in np.argsort(-a, kind="stable")[:tries + 1].tolist() if j not in seq][:1]
                return seq
            res = {}
            for tries in E.TRIES:
                orders = {
                    "generator order": tt,
                    "tier model DP (gen only)": tt[E.dp(a_m, e_m, tries)],
                    "tier model P(acc) order": tt[np.argsort(-a_m, kind="stable")],
                    "blend DP (gen only)": tt[E.dp(a_b, e_b, tries)],
                    "blend DP + rules + fallback": tt[with_fallback(a_r, e_r, tries)],
                    "history DP (points policy)": hist_t[E.dp(Ph[:, 1:].sum(1), Ph @ UG, tries)],
                    "union blend DP": u_t[E.dp(u_a, u_e, tries)],
                    "gen first 3, then history DP": np.r_[tt[:3], hist_t[E.dp(Ph[:, 1:].sum(1), Ph @ UG, 3)]],
                }
                res[tries] = {k: play(v, tries) for k, v in orders.items()}
            rows[pid] = dict(res=res, n_gen=len(strings), n_unknown=len(unk))
            if n_done % 10 == 0:
                print(f"  {arm} {n_done}/{len(gen)} {time.time() - t0:.0f}s", flush=True)
        names = list(next(iter(rows.values()))["res"][6])
        summary = {}
        base6 = np.array([rows[p]["res"][6]["generator order"][0] for p in rows])
        print(f"\n{arm}: {len(rows)} prompts; unknown strings {sum(r['n_unknown'] for r in rows.values())}"
              f" of {sum(r['n_gen'] for r in rows.values())}")
        for nm in names:
            pts = {t: np.array([rows[p]["res"][t][nm][0] for p in rows]) for t in E.TRIES}
            t6 = np.array([rows[p]["res"][6][nm][1] for p in rows])
            d = pts[6] - base6
            summary[nm] = dict(pts1=pts[1].mean(), pts3=pts[3].mean(), pts6=pts[6].mean(), K6=float(np.mean(t6 == 5)),
                               none6=float(np.mean(t6 < 0)), d6=float(d.mean()),
                               ci6=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))))
            s = summary[nm]
            print(f"  {nm:30s} {s['pts1']:5.1f} {s['pts3']:5.1f} {s['pts6']:5.1f}  K@6 {100 * s['K6']:4.1f}%"
                  f"  none {100 * s['none6']:4.1f}%  d6 vs gen {s['d6']:+5.1f} +-{s['ci6']:4.1f}")
        (E.OUT / f"gen_{arm}.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1,
                                                         default=float), encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
