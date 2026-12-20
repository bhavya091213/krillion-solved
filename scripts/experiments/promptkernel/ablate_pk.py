"""Ablation for `promptkernel` on top of combine's final config (setup + wd25 + lm4), same 10 runs.

Run: python ablate_pk.py NAME [NAME ...] [--seeds 3,11,12,13,14] [--builds 1,7]
Appends to data/experiments/promptkernel/ablation.jsonl, saves replicate-mean OOF logits to
data/experiments/promptkernel/cache/oof_<NAME>.npy. Uses combine's pipeline unchanged, except that
pipeline.fitted_maker is extended with two more nested fitted kinds: "hist" (idea A) and "pk" (B).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import pkcommon as K
import pkfeat as F

C = K.C
import ablate as A  # noqa: E402  (combine's summarize)
import pipeline as P  # noqa: E402

CACHE = K.OUT / "cache"
CACHE.mkdir(exist_ok=True)
LM4 = "D:/Dev/krillion-solved/data/experiments/surprise/block_lm_distilgpt2.npy:0,1,7,8"
REF = dict(blocks=["wd25", LM4], fitted=["aux"])
HIST_KRILL = [1, 5, 6, 8]  # hA_krill, hA_krill_w, hA_krill_maxsim, hA_krill_share


def cfg(extra, **kw):
    return {**REF, "fitted": REF["fitted"] + extra, **kw}


CONFIGS = {
    "ref": REF,
    "hist": cfg(["hist"]),
    "hist4": cfg(["hist4"]),
    "pk": cfg(["pk"]),
    "pk_kde": cfg(["pk_kde"]),
    "hist_pk": cfg(["hist", "pk"]),
    "hist4_pk": cfg(["hist4", "pk"]),
}

_orig = P.fitted_maker


class Cols:
    """Column subset of a fitted-feature object (same contract)."""

    def __init__(self, obj, idx):
        self.obj, self.idx = obj, idx
        self.NAMES = [obj.NAMES[i] for i in idx]

    def __call__(self, S, target):
        return self.obj(S, target)[:, self.idx]


def extra_maker(kind):
    key = ("pk_obj", kind)
    if key not in P._CACHE:
        base, tiers, _ = P.shared()
        if kind.startswith("hist"):
            h = P._CACHE.setdefault(("pk_obj", "hist_full"), F.History(tiers))
            P._CACHE[key] = h if kind == "hist" else Cols(h, HIST_KRILL)
        else:
            pk = P._CACHE.setdefault(("pk_obj", "pk_full"), F.PKernel(base, tiers))
            P._CACHE[key] = pk if kind == "pk" else Cols(pk, [len(F.PKernel.PCT) + i for i in (0, 1)])
    return P._CACHE[key]


def fitted_maker(fitted, build, aux_blocks=()):
    std = [f for f in fitted if f in ("aux", "lift")]
    make0, names = _orig(std, build, aux_blocks)
    extras = [extra_maker(f) for f in fitted if f not in ("aux", "lift")]
    names = names + [n for e in extras for n in e.NAMES]

    def make(outer):
        parts = [make0(outer)] if std else []
        parts += [C.nested(e, outer, len(e.NAMES)) for e in extras]
        return np.hstack(parts) if parts else None
    return make, names


P.fitted_maker = fitted_maker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--seeds", default="3,11,12,13,14")
    ap.add_argument("--builds", default="1,7")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    builds = [int(x) for x in a.builds.split(",")]
    _, tiers, _ = P.shared()
    for name in a.names:
        t = C.tic()
        res = P.run(CONFIGS[name], seeds, builds)
        s = A.summarize(res, tiers)
        ens = C.metrics(res["mean"], tiers)
        s["ens_by_size_full"] = {g: {k: round(v[k], 4) for k in ("top1", "top10", "recall50", "mrr")}
                                 for g, v in ens.items() if g.startswith("set")}
        s.update(name=name, cfg=CONFIGS[name], seeds=seeds, builds=builds, secs=t(), threads=C.THREADS,
                 features=res["names"])
        np.save(CACHE / f"oof_{name}.npy", res["mean"])
        with (K.OUT / "ablation.jsonl").open("a", encoding="utf-8") as h:
            h.write(json.dumps(s) + "\n")
        e = s["ens"]
        print(f"{name:10s} reps {s['n_reps']:2d} mrr {s['mrr_mean']:.4f} (sd {s['mrr_sd']:.4f}) "
              f"r50 {100*s['r50_mean']:.1f} top1 {100*s['top1_mean']:.1f} | ens mrr {e['mrr']:.4f} "
              f"r50 {100*e['recall50']:.1f} top1 {100*e['top1']:.1f} top10 {100*e['top10']:.1f} {t()}", flush=True)


if __name__ == "__main__":
    main()
