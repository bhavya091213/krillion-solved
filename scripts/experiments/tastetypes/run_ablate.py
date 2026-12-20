"""Paired 10-run ablation for `tastetypes` on top of combine's wd25_lm4 config (3 threads).

Run: python run_ablate.py NAME [NAME ...]   (configs below; same seeds 3,11,12,13,14 x aux builds 1,7)
Appends to data/experiments/tastetypes/ablation.jsonl and saves cache/oof_<NAME>.npy here
(never touches combine's scores*/settings* files; reads combine's cached aux fits).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "combine"))
import cvlib as C  # noqa: E402
import pipeline as P  # noqa: E402
from ablate import summarize  # noqa: E402  (combine's ablate.py)

sys.path.insert(0, str(HERE))
import typedet as TT  # noqa: E402

C.THREADS = 3
OUT = C.EXP / "tastetypes"
LM4 = TT.LM4
GAP = str(OUT / "gap" / "block.npy")
BASE = ["wd25", LM4]
CONFIGS = {
    "wd25_lm4": dict(blocks=BASE, fitted=["aux"]),
    "types6": dict(blocks=BASE, fitted=["aux", "types:k6:quip_type6.npy:6"]),
    "types6_maxonly": dict(blocks=BASE, fitted=["aux", "typesmax:k6:quip_type6.npy:6"]),
    "gap": dict(blocks=BASE + [GAP], fitted=["aux"]),
    "gap_art": dict(blocks=BASE + [GAP + ":11,12,13"], fitted=["aux"]),
    "types6_gap": dict(blocks=BASE + [GAP], fitted=["aux", "types:k6:quip_type6.npy:6"]),
}

_orig = P.fitted_maker
_TYPES: dict = {}


def fitted_maker(fitted, build, aux_blocks=()):
    std = [f for f in fitted if not f.startswith("types")]
    make0, names = _orig(std, build, aux_blocks)
    extra = []
    for f in fitted:
        if f.startswith("types"):
            kind, tag, lab, K = f.split(":")
            K = int(K)
            if tag not in _TYPES:
                tiers, _ = C.dev_labels()
                _TYPES[tag] = TT.Types(TT.detector_X, tiers, TT.quip_types(lab), K, tag)
            m = _TYPES[tag]
            if kind == "typesmax":
                extra.append((lambda S, tg, m=m: m(S, tg)[:, -1:], 1))
                names = names + [f"{tag}_max"]
            else:
                extra.append((m, K + 1))
                names = names + [f"{tag}_t{k}" for k in range(K)] + [f"{tag}_max"]

    def make(outer):
        parts = [make0(outer)] if make0(outer) is not None else []
        parts += [C.nested(m, outer, k) for m, k in extra]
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
    (OUT / "cache").mkdir(exist_ok=True)
    for name in a.names:
        t = C.tic()
        res = P.run(CONFIGS[name], seeds, builds)
        s = summarize(res, tiers)
        s.update(name=name, cfg=CONFIGS[name], seeds=seeds, builds=builds, secs=t(), names=res["names"][-20:])
        np.save(OUT / "cache" / f"oof_{name}.npy", res["mean"])
        np.save(OUT / "cache" / f"reps_{name}.npy", np.array([C.metrics(r, tiers)["all"]["mrr"] for r in res["reps"]]))
        with (OUT / "ablation.jsonl").open("a", encoding="utf-8") as h:
            h.write(json.dumps(s) + "\n")
        e = s["ens"]
        print(f"{name:16s} mrr {s['mrr_mean']:.4f} (sd {s['mrr_sd']:.4f}) r50 {100*s['r50_mean']:.1f} | ens mrr {e['mrr']:.4f} "
              f"top1 {100*e['top1']:.1f} top10 {100*e['top10']:.1f} r50 {100*e['recall50']:.1f} {t()}", flush=True)


if __name__ == "__main__":
    main()
