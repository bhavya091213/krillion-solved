"""combine: final reproducible pipeline.

(a) 5-fold CV on development prompts (harness folds and metrics), writes out-of-fold
    per-prompt percentile scores to data/experiments/combine/scores.npy (NaN outside dev).
(b) --fit-all: trains everything on ALL development prompts and writes per-prompt percentile
    scores for EVERY row to data/experiments/combine/scores_all.npy. Non-dev (locked test) rows
    get features and scores only from models fitted on dev prompts; dev rows are in-sample.
    No metric is computed or printed in this mode.

Model: prompt-balanced binary LightGBM (7 leaves, min 200 rows/leaf, 300 rounds, lr 0.05) on
base features + label-free blocks + nested-OOF fitted features (aux stack, lift tables), averaged
over seeds x aux builds. Optional extras, each one argument:
  --block SPEC        add a label-free (or properly nested) feature block: a path to an [N, k] .npy
                      (columns.json beside it names columns; 'path.npy:c1,c2' picks some), or a
                      short name: surprise | charm | wd8 | wd25 | satisfaction
  --blend SPEC:W      rank-average a ready-made score file with weight W (main model weight 1).
                      Dev rows must be out-of-fold; for --fit-all it must cover every row.
                      'satisfaction:W' = data/experiments/satisfaction/scores.npy
  --small-lr W        for prompts under 100 answers, mix in the harness lambdarank model's ranks.

Examples:
  python final.py                                   # CV with the final settings
  python final.py --fit-all                         # scores_all.npy
  python final.py --block satisfaction              # re-run CV with a new block
  python final.py --blend satisfaction:0.3 --fit-all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import cvlib as C
import pipeline as P
from harness import print_summary

FINAL = dict(blocks=["wd25"], fitted=["aux"], select=None)  # chosen by ablate.py (see wiki)
SMALL_LR = 0.0
SEEDS = [3, 11, 12, 13, 14]
BUILDS = [1, 7]
SAT = C.EXP / "satisfaction"


def block_spec(spec: str) -> str:
    if spec == "satisfaction":
        path = SAT / "block.npy"
        if not path.exists():
            raise SystemExit(f"{path} does not exist yet")
        return str(path)
    if spec in C.BUILTIN or spec == "random20":
        return spec
    path = Path(spec.split(".npy:")[0].removesuffix(".npy") + ".npy")
    if not path.exists():
        raise SystemExit(f"block file not found: {path}")
    return spec


def blend_spec(spec: str) -> tuple[np.ndarray, float]:
    path, _, w = spec.rpartition(":")
    path = SAT / "scores.npy" if path == "satisfaction" else Path(path)
    if not path.exists():
        raise SystemExit(f"score file not found: {path}")
    arr = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32).reshape(-1)
    if len(arr) != C.N:
        raise SystemExit(f"{path} has {len(arr)} rows, expected {C.N}")
    return arr, float(w)


def build(args, fit_all: bool):
    cfg = {**FINAL, "blocks": FINAL["blocks"] + [block_spec(b) for b in args.block]}
    if args.select is not None:
        cfg["select"] = args.select if args.select > 0 else None
    seeds = [int(x) for x in args.seeds.split(",")]
    builds = [int(x) for x in args.builds.split(",")]
    main = P.run(cfg, seeds, builds, fit_all=fit_all)
    score = C.prompt_pct(main["mean"])
    parts = {"main": main}
    if args.small_lr > 0:
        lr = P.run(dict(blocks=[], fitted=[], kind="lr"), seeds, builds, fit_all=fit_all)
        score = P.small_set_blend(main["mean"], lr["mean"], args.small_lr)
        parts["lr"] = lr
    for spec in args.blend:
        arr, w = blend_spec(spec)
        score = P.rank_blend([score, arr], [1.0, w])
    return cfg, seeds, builds, score, parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-all", action="store_true")
    ap.add_argument("--block", action="append", default=[])
    ap.add_argument("--blend", action="append", default=[])
    ap.add_argument("--small-lr", type=float, default=SMALL_LR)
    ap.add_argument("--select", type=float, default=None, help="in-fold gain-share threshold; 0 = off")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--builds", default=",".join(map(str, BUILDS)))
    ap.add_argument("--tag", default="", help="suffix for output file names (default: none)")
    args = ap.parse_args()
    t = C.tic()
    cfg, seeds, builds, score, parts = build(args, args.fit_all)
    settings = dict(config=cfg, small_lr=args.small_lr, blend=args.blend, seeds=seeds, builds=builds,
                    rank_params=C.RANK_PARAMS, rank_rounds=C.RANK_ROUNDS, negatives=C.NEGATIVES,
                    aux_params=C.AUX_PARAMS, aux_rounds=C.AUX_ROUNDS, features=parts["main"]["names"])
    if args.fit_all:
        score = np.asarray(score, dtype=np.float32)
        np.save(C.OUT / f"scores_all{args.tag}.npy", score)
        (C.OUT / f"settings_fitall{args.tag}.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
        print(f"wrote scores_all{args.tag}.npy: {np.isfinite(score).sum()} finite of {C.N} rows {t()}")
        return
    _, tiers, _ = P.shared()
    dev = C.rows_of(C.DEV_IDS)
    out = np.full(C.N, np.nan, dtype=np.float32)
    out[dev] = score[dev]
    np.save(C.OUT / f"scores{args.tag}.npy", out)
    reps = np.array([[C.metrics(r, tiers)["all"][m] for m in ("mrr", "recall50", "top1")]
                     for r in parts["main"]["reps"]])
    summary = C.metrics(out, tiers)
    print_summary(f"combine final (CV, {len(reps)} replicates ensembled)", summary)
    print(f"  single replicate: mrr {reps[:,0].mean():.4f} (sd {reps[:,0].std(ddof=1):.4f}) "
          f"r50 {100*reps[:,1].mean():.1f} top1 {100*reps[:,2].mean():.1f}  {t()}")
    settings["dev_cv"] = {k: round(v, 4) for k, v in summary["all"].items() if k != "n"}
    (C.OUT / f"settings{args.tag}.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
