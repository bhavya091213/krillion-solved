"""Steps 2-3 of the opinion-prompt study: what accepted lists look like per sub-type, how predictable the
rare+ answers are from other dev prompts, and how the final points2 policy does per sub-type.

    python scripts/experiments/opinion/profile.py  -> data/experiments/opinion/profile.json (+ printed tables)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from wordfreq import zipf_frequency

import load as L

sys.path.insert(0, str(L.ROOT / "scripts" / "pool"))
K_NEIGH = 10


def is_named(ans: str) -> bool:
    """Cheap named-entity heuristic: 2+ words all capitalised, or one word that is not common English."""
    toks = [t for t in ans.replace("-", " ").split() if t[:1].isalpha()]
    if not toks:
        return False
    if len(toks) >= 2:
        return all(t[0].isupper() for t in toks if len(t) > 3 or t is toks[0])
    return zipf_frequency(toks[0].lower(), "en") < 2.5


def list_stats(rows, in_pool) -> dict:
    sizes, mix, wiki, single, named = [], np.zeros(6), [], [], []
    pv_tier = defaultdict(list)     # log10 views (best variant) per tier
    rank_tier = defaultdict(list)   # within-prompt view percentile per tier (1 = most viewed)
    for r in rows:
        t, pv = r["tiers"], r["pv"]
        sizes.append(len(t))
        mix += np.bincount(t, minlength=6)
        wiki += [in_pool(a) for a in r["answers"]]
        single += [len(a.split()) == 1 for a in r["answers"]]
        named += [is_named(a) for a in r["answers"]]
        v = pv[:, 1]
        pct = (rankdata(v) - 0.5) / len(v)  # average rank for ties (unmatched = 0 views)
        for k in range(6):
            m = t == k
            pv_tier[k] += v[m].tolist()
            rank_tier[k] += pct[m].tolist()
    return dict(n=len(rows), median_size=float(np.median(sizes)) if sizes else 0,
                tier_mix=(mix / max(mix.sum(), 1)).round(3).tolist(),
                wiki=float(np.mean(wiki)) if wiki else 0, single=float(np.mean(single)) if single else 0,
                named=float(np.mean(named)) if named else 0,
                med_log_views={k: round(float(np.median(v)), 2) for k, v in pv_tier.items() if v},
                matched_share={k: round(float(np.mean(np.array(v) > 0)), 2) for k, v in pv_tier.items() if v},
                view_pct={k: round(float(np.mean(v)), 3) for k, v in rank_tier.items() if v})


def predictability(rows, E) -> dict:
    """Share of each prompt's rare+ answers that appear (any tier) in other dev prompts / top-10 neighbours.
    Prompts with the same text are excluded from a prompt's own history."""
    sets = [{L.norm(a) for a in r["answers"]} for r in rows]
    count = defaultdict(int)
    for s in sets:
        for a in s:
            count[a] += 1
    text = [L.norm(r["text"]) for r in rows]
    same = defaultdict(list)
    for i, t in enumerate(text):
        same[t].append(i)
    S = E @ E.T
    out = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        dup = same[text[i]]
        hi = {L.norm(a) for a, t in zip(r["answers"], r["tiers"]) if t >= 3}
        deep = {L.norm(a) for a, t in zip(r["answers"], r["tiers"]) if t >= 4}
        allv = sets[i]
        excl = defaultdict(int)
        for j in dup:
            for a in sets[j]:
                excl[a] += 1
        seen = lambda a: count[a] - excl[a] > 0
        s = S[i].copy()
        s[dup] = -9
        nb = np.argsort(-s)[:K_NEIGH]
        nbu = set().union(*[sets[j] for j in nb])
        g = out[r["sub"]]
        if hi:
            g["rare+_any"].append(np.mean([seen(a) for a in hi]))
            g["rare+_nb10"].append(np.mean([a in nbu for a in hi]))
        if deep:
            g["deep+_any"].append(np.mean([seen(a) for a in deep]))
            g["deep+_nb10"].append(np.mean([a in nbu for a in deep]))
        g["all_any"].append(np.mean([seen(a) for a in allv]))
        g["nb10_sim"].append(float(s[nb].mean()))
    return {k: {m: [round(float(np.mean(v)), 3), len(v)] for m, v in g.items()} for k, g in out.items()}


def policy_by_sub(rows, pol) -> dict:
    out = {}
    for sub in L.SUBS + "*":
        t6 = np.array([pol[r["id"]]["6"] for r in rows if r["id"] in pol and (sub == "*" or r["sub"] == sub)])
        if not len(t6):
            continue
        pts = np.where(t6 >= 0, L.POINTS[np.clip(t6, 0, 5)], 0)
        out[sub] = dict(n=len(t6), pts6=round(float(pts.mean()), 1), none=round(float(np.mean(t6 < 0)), 3),
                        deep_plus=round(float(np.mean(t6 >= 4)), 3), rare=round(float(np.mean(t6 == 3)), 3))
    return out


def main() -> None:
    import wiki_pool
    d = L.load()
    rows, E = d["rows"], d["E"]
    pool = wiki_pool.load()
    in_pool = lambda a: pool.index_of(a) is not None
    stats = {s: list_stats([r for r in rows if r["sub"] == s], in_pool) for s in L.SUBS}
    soft = [r for r in rows if r["sub"] in "acde"]
    stats["acde"] = list_stats(soft, in_pool)
    pred = predictability(rows, E)
    pol = policy_by_sub(rows, L.policy())
    res = dict(stats=stats, pred=pred, policy=pol)
    (L.OUT / "profile.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for s, v in stats.items():
        print(s, json.dumps(v))
    for s, v in pred.items():
        print("pred", s, json.dumps(v))
    for s, v in pol.items():
        print("policy", s, json.dumps(v))


if __name__ == "__main__":
    main()
