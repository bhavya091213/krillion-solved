"""Follow-up breakdowns for the off-topic study: twin prompts, the dev 'dog breed' prompt, confident misses."""
from __future__ import annotations
import numpy as np
import topic_common as T

D = T.load()
d, tp, pack, cats = D["d"], D["tp"], D["pack"], D["cats"]
A = dict(np.load(T.OUT / "guesses16.npz"))
b = dict(np.load(T.OUT / "base.npz"))
n = len(d["p"]); clean = ~d["leaky"]
top1 = tp["nbs"][:, 0]
u16 = T.units(b["tier16"]) * 5
print("by top-1 neighbour similarity (all dev):")
for lo, hi in ((0, .85), (.85, .9), (.9, .95), (.95, 1.01)):
    ps = np.flatnonzero((top1 >= lo) & (top1 < hi))
    g = np.isin(A["i"], ps) & (A["k"] < 6)
    print(f"  {lo}-{hi}: n={len(ps)} pts16 {u16[ps].mean():.1f} none16 {np.mean(b['tier16'][ps] < 0):.2f} "
          f"top6 in top1-nbr {A['top1'][g].mean():.2f} top6 acc {A['acc'][g].mean():.2f} predA {A['a'][g].mean():.2f}")
# confident misses: top-6 guesses with predicted a > 0.5
g6 = A["k"] < 6
conf = g6 & (A["a"] > 0.5)
print(f"top-6 guesses with a>0.5: {conf.sum()} of {g6.sum()}; accepted {A['acc'][conf].mean():.2f}; "
      f"prompts with >=1 rejected such guess: {len(np.unique(A['i'][conf & (A['acc'] == 0)]))}")
for nm, f in dict(top3=A["top3"], gap05=A["gap"] > .05, big=A["size_ratio"] > 10, coslt55=A["cos_head"] < .55).items():
    m1, m0 = conf & f, conf & ~f
    print(f"  confident & {nm}: n={m1.sum()} acc {A['acc'][m1].mean() if m1.any() else float('nan'):.2f} | not: n={m0.sum()} acc {A['acc'][m0].mean() if m0.any() else float('nan'):.2f}")
# dev prompts about dog breeds
for i, p in enumerate(d["p"]):
    tx = pack["texts"][p]
    if "dog breed" in tx.lower() or "breed of dog" in tx.lower():
        sq = b["seq16"][i][b["seq16"][i] >= 0]
        s = T.rows(D, i)
        norms = tp["norm"][s][sq]
        ans = [pack["strings"][pack["rep"][x]] for x in norms]
        acc = (d["t"][s][sq] >= 0).astype(int)
        print(f"\n[{tx}] top1 {tp['nbs'][i][0]:.3f} {pack['texts'][tp['nb'][i][0]]} | tier16 {b['tier16'][i]} | accepted flags {acc.tolist()}")
        print("   guesses:", ans[:8])
