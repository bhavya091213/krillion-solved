"""Tier profile over dev folds only (never touches the test split)."""
import json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "dataset"
TIERS = ["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"]

split = json.loads((D / "split.json").read_text(encoding="utf-8"))
dev = set(i for f in split["dev_folds"] for i in f)
pv = np.load(D / "pageviews.npy")

prompts, off = [], 0
with open(D / "prompts.jsonl", encoding="utf-8") as fh:
    for line in fh:
        p = json.loads(line)
        n = len(p["answers"])
        if p["id"] in dev:
            prompts.append((p, off))
        off += n
assert off == len(pv), (off, len(pv))

def words(s): return s.split()
PROPS = {
 "digit": lambda a, t: any(c.isdigit() for c in a),
 "apostrophe": lambda a, t: "'" in a or "\u2019" in a,
 "hyphen": lambda a, t: "-" in a,
 "parenthesis": lambda a, t: "(" in a or ")" in a,
 "non-ASCII": lambda a, t: any(ord(c) > 127 for c in a),
 "single word": lambda a, t: len(words(a)) == 1,
 "4+ words": lambda a, t: len(words(a)) >= 4,
 "title case (2+w)": lambda a, t: len(words(a)) >= 2 and all(w[:1].isupper() for w in words(a)),
 "lower after 1st": lambda a, t: len(a) > 1 and a[1:] == a[1:].lower() and a[1:] != "" and any(c.isalpha() for c in a[1:]) and not a[:1].islower() or (len(a)>1 and a[1:]==a[1:].lower() and a[:1].isupper()),
 "starts 'The '": lambda a, t: a.startswith("The "),
 "possessive 's": lambda a, t: "'s" in a or "\u2019s" in a,
 "shares word w/ prompt": None,
 "len<=6": lambda a, t: len(a) <= 6,
 "len>=25": lambda a, t: len(a) >= 25,
}
def wset(s): return {w for w in re.findall(r"\w+", s.lower()) if len(w) >= 4}
PROPS["shares word w/ prompt"] = lambda a, t: bool(wset(a) & wset(t))
# simplify lower-after-first definition
PROPS["lower after 1st"] = lambda a, t: len(a) > 1 and a[1:] == a[1:].lower() and any(c.isalpha() for c in a)

out = []
P = out.append
# collect per-answer rows
rows = []  # (tier, ans, prompt text, matched, logpv, prompt idx)
for pi, (p, o) in enumerate(prompts):
    for j, (a, t) in enumerate(zip(p["answers"], p["tiers"])):
        rows.append((t, a, p["text"], pv[o + j, 3] > 0, pv[o + j, 1], pi))
P(f"dev prompts: {len(prompts)}  answers: {len(rows)}")
P("\nA. Per-tier profile")
P(f"{'tier':10s} {'n':>8s} {'wiki%':>6s} {'pv p10':>7s} {'p50':>6s} {'p90':>6s} {'medLen':>6s} {'medWords':>8s}")
for ti, name in enumerate(TIERS):
    r = [x for x in rows if x[0] == ti]
    if not r: P(f"{name:10s} {0:8d}"); continue
    m = np.array([x[3] for x in r]); v = np.array([x[4] for x in r])[m]
    q = np.percentile(v, [10, 50, 90]) if len(v) else [np.nan]*3
    P(f"{name:10s} {len(r):8d} {100*m.mean():6.1f} {q[0]:7.2f} {q[1]:6.2f} {q[2]:6.2f} "
      f"{np.median([len(x[1]) for x in r]):6.1f} {np.median([len(words(x[1])) for x in r]):8.1f}")

def share(tier_set, prop):
    f = PROPS[prop]; vals = []
    for p, o in prompts:
        hit = [f(a, p["text"]) for a, t in zip(p["answers"], p["tiers"]) if t in tier_set]
        if hit: vals.append(np.mean(hit))
    return float(np.mean(vals)) if vals else float("nan")

P("\nB. Surface properties (macro-avg over prompts), sorted by krillion/deepcut ratio")
P(f"{'property':22s} {'krill':>7s} {'deep':>7s} {'pl+sc+ra':>8s} {'ratio':>7s}")
tab = []
for prop in PROPS:
    k, d, c = share({5}, prop), share({4}, prop), share({0, 2, 3}, prop)
    tab.append((k / d if d > 0 else float("inf"), prop, k, d, c))
for r, prop, k, d, c in sorted(tab, key=lambda x: -x[0]):
    P(f"{prop:22s} {k:7.3f} {d:7.3f} {c:8.3f} {r:7.2f}")

P("\nC. Page-view rank of krillion among Wikipedia-matched answers (0=most viewed, 1=least)")
def pct(x): return " ".join(f"p{q}={v:.3f}" for q, v in zip([10,25,50,75,90], np.percentile(x, [10,25,50,75,90]))) if len(x) else "n/a"
fr, nomatch, nk = [], 0, 0
buckets = {"<100": [], "100-999": [], "1000-9999": [], ">=10000": []}
bn = {k: [0, 0] for k in buckets}
for p, o in prompts:
    ks = [j for j, t in enumerate(p["tiers"]) if t == 5]
    if not ks: continue
    n = len(p["answers"])
    b = "<100" if n < 100 else "100-999" if n < 1000 else "1000-9999" if n < 10000 else ">=10000"
    m = pv[o:o+n, 3] > 0; v = pv[o:o+n, 1]
    for j in ks:
        nk += 1; bn[b][0] += 1
        if not m[j]: nomatch += 1; bn[b][1] += 1; continue
        mv = v[m]
        rank = (mv > v[j]).sum() + 0.5 * ((mv == v[j]).sum() - 1)  # ties: mid-rank
        f = rank / (len(mv) - 1) if len(mv) > 1 else 0.0
        fr.append(f); buckets[b].append(f)
P(f"krillions: {nk}, with match: {len(fr)}, no Wikipedia match: {nomatch/nk:.3f}")
P("all: " + pct(fr))
for b in buckets:
    P(f"{b:10s} krillions={bn[b][0]:5d} nomatch={bn[b][1]/max(bn[b][0],1):.3f} matched={len(buckets[b]):5d} " + pct(buckets[b]))
print("\n".join(out))
