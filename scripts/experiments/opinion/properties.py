"""Steps 4-5 of the opinion-prompt study: recurring properties in dev prompt texts, a cross-class transfer test
for the most frequent ones, and the popularity position of answers by tier (overrated / underrated proxy).

    python scripts/experiments/opinion/properties.py  -> data/experiments/opinion/properties.json
"""

from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
from scipy.stats import rankdata

import load as L

PROPS = {
    "colour": r"\b(gr[ae]y|green|blue|pink|red|yellow|white|black|orange|purple|golden|brown|colou?r\w*)\b",
    "size/weight": r"\b(bigger|smaller|larger|longer|heavier|weighs?|big|small|huge|tiny|metric ton)\b",
    "occasion/holiday": r"\b(halloween|christmas|thanksgiving|birthday|wedding|holiday|party|celebrat\w*|ceremony)\b",
    "kids/childhood/school": r"\b(kids?|children|child|baby|school|playground|toys?|camp)\b",
    "home/household": r"\b(household|home|house|kitchen|bathroom|room|fridge|wallet|keyring|backyard)\b",
    "body/health": r"\b(body|bodily|medical|disease|injury|symptom|health\w*|first.aid)\b",
    "fear/danger": r"\b(scary|scared|fear|phobia|danger\w*|venomous|poisonous|creepy|weapon|defend)\b",
    "money/luxury": r"\b(luxury|expensive|costs?|pay|money|cash|billionaire|fancy|\$)\b",
    "classic/tradition": r"\b(classic|traditional\w*|tradition|retro|old.fashioned|nostalg\w*)\b",
    "naturally/natural": r"\b(naturally|natural)\b",
    "popularity/evaluative": r"\b(popular\w*|top|best|worst|favou?rite|overrated|underrated|famous|most)\b",
    "emotion/feeling": r"\b(feel|emotion\w*|happy|sad|angry|tired|love|endearment)\b",
    "comfort": r"\b(comfort\w*|cozy|cosy)\b",
    "annoyance/habit": r"\b(annoy\w*|habit|pet peeve|irritat\w*)\b",
    "taste/food quality": r"\b(delicious|spicy|sweet\w*|sour|bitter|tasty|gross)\b",
}
STOP = set("a an the name any one of or and that is which who whose with in on to for from by you your people "
           "living real life type kind variety species".split())
N_CTRL = 30


def class_token(text: str, prop_re: re.Pattern) -> str:
    body = re.sub(r"\(.*?\)", "", text.lower())
    words = [w for w in re.findall(r"[a-z]+", prop_re.sub(" ", body)) if w not in STOP]
    w = words[0] if words else "?"
    return w[:-1] if w.endswith("s") and len(w) > 3 else w


def transfer(rows, prop: str, rng) -> dict:
    """Do answers of same-property, different-class prompts cover a prompt's rare+ answers better than
    answers of the same number of random non-property prompts?"""
    pr = re.compile(PROPS[prop], re.I)
    G = [i for i, r in enumerate(rows) if pr.search(r["text"])]
    out_g = [i for i in range(len(rows)) if i not in set(G)]
    sets = [{L.norm(a) for a in r["answers"]} for r in rows]
    hi = [{L.norm(a) for a, t in zip(r["answers"], r["tiers"]) if t >= 3} for r in rows]
    cls = {i: class_token(rows[i]["text"], pr) for i in G}
    rec, prec, rec_c, prec_c, n_used, pairs = [], [], [], [], 0, Counter()
    for b in G:
        donors = [j for j in G if cls[j] != cls[b] and L.norm(rows[j]["text"]) != L.norm(rows[b]["text"])]
        if not donors or not hi[b]:
            continue
        n_used += 1
        U = set().union(*[sets[j] for j in donors])
        rec.append(len(hi[b] & U) / len(hi[b]))
        prec.append(len(sets[b] & U) / len(U))
        rc, pc = [], []
        for _ in range(N_CTRL):
            ctrl = rng.choice(out_g, size=len(donors), replace=False)
            Uc = set().union(*[sets[j] for j in ctrl])
            rc.append(len(hi[b] & Uc) / len(hi[b]))
            pc.append(len(sets[b] & Uc) / len(Uc))
        rec_c.append(np.mean(rc))
        prec_c.append(np.mean(pc))
        pairs[cls[b]] += 1
    f = lambda v: round(float(np.mean(v)), 4) if v else None
    return dict(prompts=len(G), used=n_used, rare_recall=f(rec), rare_recall_ctrl=f(rec_c),
                precision=f(prec), precision_ctrl=f(prec_c), classes=dict(pairs.most_common(12)))


def popularity_by_tier(rows) -> dict:
    """Within-prompt pageview percentile (1 = most viewed answer of the list) by tier group."""
    out = {}
    for sub in L.SUBS:
        g = {"common(0-2)": [], "rare(3)": [], "deep(4)": [], "krillion(5)": []}
        for r in (x for x in rows if x["sub"] == sub):
            v = r["pv"][:, 1]
            pct = (rankdata(v) - 0.5) / len(v)  # average rank for ties (unmatched = 0 views)
            for k, name in ((0, "common(0-2)"), (1, "common(0-2)"), (2, "common(0-2)"), (3, "rare(3)"),
                            (4, "deep(4)"), (5, "krillion(5)")):
                g[name] += pct[r["tiers"] == k].tolist()
        out[sub] = {k: [round(float(np.mean(v)), 3), len(v)] for k, v in g.items() if v}
    return out


def top_matched_tier(rows) -> dict:
    """Among each list's 10 / 25 most viewed answers (with a Wikipedia match): share by tier group."""
    out = {}
    for sub in L.SUBS:
        acc = {10: Counter(), 25: Counter()}
        for r in (x for x in rows if x["sub"] == sub):
            v = r["pv"][:, 1]
            order = np.argsort(-v, kind="stable")
            for k in acc:
                acc[k].update(np.minimum(r["tiers"][order[:k]], 5).tolist())
        out[sub] = {k: {t: round(c[t] / max(sum(c.values()), 1), 3) for t in range(6)} for k, c in acc.items()}
    return out


def main() -> None:
    rows = L.load()["rows"]
    rng = np.random.default_rng(20261220)
    counts = {}
    for p, rx in PROPS.items():
        pr = re.compile(rx, re.I)
        hits = [r for r in rows if pr.search(r["text"])]
        counts[p] = dict(n=len(hits), soft=sum(r["sub"] in "abcde" for r in hits),
                         by_sub=dict(Counter(r["sub"] for r in hits)))
    ranked = sorted(counts, key=lambda p: -counts[p]["n"])
    trans = {p: transfer(rows, p, rng) for p in ranked[:3]}
    res = dict(counts=counts, transfer=trans, popularity_by_tier=popularity_by_tier(rows),
               top_viewed_tiers=top_matched_tier(rows),
               evaluative_prompts=[r["text"] for r in rows if re.search(
                   r"\b(overrated|underrated|best|worst|favou?rite|most popular)\b", r["text"], re.I)])
    (L.OUT / "properties.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for p in ranked:
        print(f"{p:24s} {counts[p]}")
    for p, v in trans.items():
        print("transfer", p, json.dumps(v))
    for s, v in res["popularity_by_tier"].items():
        print("pop", s, v)
    for s, v in res["top_viewed_tiers"].items():
        print("top", s, v)
    print("evaluative:", res["evaluative_prompts"])


if __name__ == "__main__":
    main()
