"""Blend a main OOF ensemble with a lambdarank member, by set size (under 100 answers / the rest).
Weights are chosen on dev CV, so treat the best cell as mildly optimistic.

Run: python blends2.py MAIN MEMBER [MEMBER ...]   (cache/oof_<name>.npy)
"""
import sys

import numpy as np

import cvlib as C
import pipeline as P

_, tiers, _ = P.shared()
oof = lambda n: np.load(C.CACHE / f"oof_{n}.npy")  # noqa: E731


def show(label, s):
    m = C.metrics(s, tiers)
    a, b, c = m["all"], m["set under 100"], m["set 100-999"]
    print(f"  {label:36s} mrr {a['mrr']:.4f} r50 {100*a['recall50']:5.1f} top1 {100*a['top1']:4.1f} "
          f"top10 {100*a['top10']:5.1f} | <100 t1 {100*b['top1']:4.1f} mrr {b['mrr']:.3f} | 100-999 mrr {c['mrr']:.3f}",
          flush=True)


main = oof(sys.argv[1])
print(sys.argv[1])
show("alone", main)
for name in sys.argv[2:]:
    x = oof(name)
    for ws, wl in ((0.5, 0), (0.75, 0), (0, 0.2), (0, 0.35), (0.5, 0.2), (0.75, 0.2), (0.75, 0.35), (0.5, 0.5)):
        show(f"{name} small {ws} / rest {wl}", P.size_blend(main, x, ws, wl))
