"""Post-hoc blends of saved out-of-fold scores (dev only). Weights are picked on dev CV: mildly optimistic.

Run: python blends.py MAIN [MAIN2 ...]   (names of cache/oof_<name>.npy)
"""
import sys

import numpy as np

import cvlib as C
import pipeline as P

_, tiers, _ = P.shared()
oof = lambda n: np.load(C.CACHE / f"oof_{n}.npy")  # noqa: E731
ext = {n: np.load(C.EXP / n / "scores.npy") for n in ("surprise", "charm")}


def show(label, s):
    m = C.metrics(s, tiers)
    a, b = m["all"], m["set under 100"]
    print(f"  {label:44s} mrr {a['mrr']:.4f} r50 {100*a['recall50']:5.1f} top1 {100*a['top1']:4.1f} "
          f"top10 {100*a['top10']:5.1f} | <100 top1 {100*b['top1']:4.1f} mrr {b['mrr']:.3f}", flush=True)


for main in sys.argv[1:]:
    x = oof(main)
    print(main)
    show("alone", x)
    lr = oof("lr_base")
    for w in (0.25, 0.5, 0.75):
        show(f"small sets: + lambdarank base w={w}", P.small_set_blend(x, lr, w))
    for w in (0.25, 0.5):
        show(f"all sets: + lambdarank base w={w}", P.rank_blend([x, lr], [1 - w, w]))
    for n, s in ext.items():
        for w in (0.2, 0.4):
            show(f"+ {n} harness scores w={w}", P.rank_blend([x, s], [1 - w, w]))
    show("+ surprise & charm scores 0.2 each", P.rank_blend([x, ext["surprise"], ext["charm"]], [0.6, 0.2, 0.2]))
show("feature-set bag: setup+charm+surprise+both", P.rank_blend([oof(n) for n in ("setup", "charm", "surprise", "both")], [1, 1, 1, 1]))
show("feature-set bag: setup+both", P.rank_blend([oof(n) for n in ("setup", "both")], [1, 1]))
