"""Causes of empty 16-try rounds by prompt category (measurement only: list size and tiers are truth)."""
from __future__ import annotations
import numpy as np
import topic_common as T

D = T.load()
d, tp, pack, cats = D["d"], D["tp"], D["pack"], D["cats"]
A = dict(np.load(T.OUT / "guesses16.npz"))
b = dict(np.load(T.OUT / "base.npz"))
none = b["tier16"] < 0
top1 = tp["nbs"][:, 0]
size = pack["sizes"][d["p"]]
nbsize = np.median(pack["sizes"][tp["nb"][:, :3]], 1)
for c in ("type", "fact", "franchise", "association", "ALL"):
    m = (cats == c) | (c == "ALL")
    print(f"\n{c} n={m.sum()} none16 {none[m].mean():.2f}")
    for nm, key, edges in (("top1 sim", top1, (0, .85, .9, 1.01)), ("true list size", size, (0, 100, 300, 1000, 1e9)),
                           ("nbr/true size ratio", nbsize / np.maximum(size, 1), (0, .5, 2, 8, 1e9))):
        cells = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mm = m & (key >= lo) & (key < hi)
            cells.append(f"[{lo:g},{hi:g}) n={mm.sum()} none {none[mm].mean() if mm.any() else float('nan'):.2f}")
        print(f"  {nm:20s} " + " | ".join(cells))
    # guess-level calibration within category
    g = np.isin(A["i"], np.flatnonzero(m)) & (A["k"] < 15)
    print(f"  top-15 guesses: predicted P(acc) {A['a'][g].mean():.3f} actual {A['acc'][g].mean():.3f}; "
          f"predicted P(deep+) {A['deep'][g].mean():.3f}, actual deep+ {np.mean(A['tier'][g] >= 4):.3f}")
