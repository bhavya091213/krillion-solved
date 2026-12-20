"""Ablation for `combine`: treetune setup x surprise / charm / wikidepth blocks, multi-seed.

Run: python ablate.py NAME [NAME ...] [--seeds 3,11,12,13,14] [--builds 1,7]
Appends one JSON line per config to data/experiments/combine/ablation.jsonl and saves the
replicate-mean out-of-fold logits to cache/oof_<NAME>.npy.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import cvlib as C
import pipeline as P

AUX = ["aux"]
SUR = ["surprise"]
CONFIGS = {
    "bin_noaux": dict(blocks=[], fitted=[]),
    "setup": dict(blocks=[], fitted=AUX),
    "setup_random20": dict(blocks=["random20"], fitted=AUX),
    "surprise_cheap": dict(blocks=SUR, fitted=AUX),
    "surprise": dict(blocks=SUR, fitted=AUX + ["lift"]),
    "charm": dict(blocks=["charm"], fitted=AUX),
    "both": dict(blocks=SUR + ["charm"], fitted=AUX + ["lift"]),
    "both_noaux": dict(blocks=SUR + ["charm"], fitted=["lift"]),
    "both_wd8": dict(blocks=SUR + ["charm", "wd8"], fitted=AUX + ["lift"]),
    "setup_wd8": dict(blocks=["wd8"], fitted=AUX),
    "charm_wd8": dict(blocks=["charm", "wd8"], fitted=AUX),
    "surprise_wd8": dict(blocks=SUR + ["wd8"], fitted=AUX + ["lift"]),
    "setup_wd25": dict(blocks=["wd25"], fitted=AUX),
    "both_wd25": dict(blocks=SUR + ["charm", "wd25"], fitted=AUX + ["lift"]),
    "both_sel": dict(blocks=SUR + ["charm"], fitted=AUX + ["lift"], select=0.002),
    "both_wd8_sel": dict(blocks=SUR + ["charm", "wd8"], fitted=AUX + ["lift"], select=0.002),
    "setup_wd25_sel": dict(blocks=["wd25"], fitted=AUX, select=0.002),
    "setup_wd25_auxwd": dict(blocks=["wd25"], fitted=AUX, aux_blocks=["wd25"]),
    "wd25_charm": dict(blocks=["wd25", "charm"], fitted=AUX),
    "wd25_surprise_cheap": dict(blocks=["wd25", "surprise"], fitted=AUX),
    "wd25_lift": dict(blocks=["wd25"], fitted=AUX + ["lift"]),
    "wd25_noaux": dict(blocks=["wd25"], fitted=[]),
    "wd25_lm": dict(blocks=["wd25", "D:/Dev/krillion-solved/data/experiments/surprise/block_lm_distilgpt2.npy"], fitted=AUX),
    "wd25_lm4": dict(blocks=["wd25", "D:/Dev/krillion-solved/data/experiments/surprise/block_lm_distilgpt2.npy:0,1,7,8"], fitted=AUX),
    "lr_base": dict(blocks=[], fitted=[], kind="lr"),
    "lr_both": dict(blocks=SUR + ["charm"], fitted=["lift"], kind="lr"),
    "lr_wd25": dict(blocks=["wd25"], fitted=[], kind="lr"),
    "lr_wd25_surprise": dict(blocks=["wd25"] + SUR, fitted=["lift"], kind="lr"),
    "lr_surprise": dict(blocks=SUR, fitted=["lift"], kind="lr"),
    "lr_surprise_cheap": dict(blocks=SUR, fitted=[], kind="lr"),
    "lr_both_wd8": dict(blocks=SUR + ["charm", "wd8"], fitted=["lift"], kind="lr"),
}


def summarize(res, tiers):
    rows = []
    for r in res["reps"]:
        a = C.metrics(r, tiers)["all"]
        rows.append([a["mrr"], a["recall50"], a["top1"], a["top10"]])
    rows = np.array(rows)
    ens = C.metrics(res["mean"], tiers)
    return {
        "n_reps": len(rows),
        "mrr_mean": rows[:, 0].mean(), "mrr_sd": rows[:, 0].std(ddof=1) if len(rows) > 1 else 0.0,
        "r50_mean": rows[:, 1].mean(), "r50_sd": rows[:, 1].std(ddof=1) if len(rows) > 1 else 0.0,
        "top1_mean": rows[:, 2].mean(), "top10_mean": rows[:, 3].mean(),
        "rep_mrr": rows[:, 0].round(4).tolist(),
        "ens": {k: round(v, 4) for k, v in ens["all"].items() if k != "n"},
        "ens_by_size": {g: {"top1": round(v["top1"], 3), "mrr": round(v["mrr"], 3)}
                        for g, v in ens.items() if g.startswith("set")},
    }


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
        s = summarize(res, tiers)
        s.update(name=name, cfg=CONFIGS[name], seeds=seeds, builds=builds, secs=t())
        if "kept_share" in res:
            s["dropped"] = [k for k, v in res["kept_share"].items() if v < 0.5]
        np.save(C.CACHE / f"oof_{name}.npy", res["mean"])
        with (C.OUT / "ablation.jsonl").open("a", encoding="utf-8") as h:
            h.write(json.dumps(s) + "\n")
        e = s["ens"]
        print(f"{name:16s} reps {s['n_reps']:2d} mrr {s['mrr_mean']:.4f} (sd {s['mrr_sd']:.4f}) "
              f"r50 {100*s['r50_mean']:.1f} (sd {100*s['r50_sd']:.1f}) top1 {100*s['top1_mean']:.1f} | "
              f"ens mrr {e['mrr']:.4f} r50 {100*e['recall50']:.1f} top1 {100*e['top1']:.1f} "
              f"top10 {100*e['top10']:.1f} | <100 t1 {100*s['ens_by_size']['set under 100']['top1']:.1f} {t()}",
              flush=True)


if __name__ == "__main__":
    main()
