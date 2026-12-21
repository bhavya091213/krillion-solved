"""Evaluate the popularity policy on day 158 (leave one prompt out) and check day-159 played labels.

    python scripts/live/pop_eval.py [--scorer none|dev|all] [--early data/fresh/day-158/day-158.replies.json]

Prints counts and tiers only (no answer lists). Writes data/experiments/pop/eval.json.
--early solves from the earliest snapshot in that replies file (the tables are still fitted on the latest).
Day-159 labels come from the accepted /api/submit replies of the day's plays: only the answer and tier
fields are read; receipts are never read or printed.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pop_core as PC  # noqa: E402
import pop_extract as PE  # noqa: E402
import pop_solve as PS  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "data" / "experiments" / "pop"
TIER_ORDER = ("plankton", "tooclever", "schooler", "rare", "deepcut", "krillion")


def variant(model: PC.PopModel, which: str) -> PC.PopModel:
    """Same model with one table used twice (share only / quantile only)."""
    if which == "share":
        return PC.PopModel(model.share, PC.Table("quant", model.share.edges, model.share.probs), model.class_points)
    if which == "quant":
        return PC.PopModel(PC.Table("log_share", model.quant.edges, model.quant.probs), model.quant, model.class_points)
    return model


def predict_variant(model: PC.PopModel, which: str, f: dict) -> np.ndarray:
    if which == "share":
        return model.share.predict(f["log_share"])
    if which == "quant":
        return model.quant.predict(f["quant"])
    return model.predict(f)


def lopo(rounds: list[dict], early: dict | None, split) -> dict:
    conf = {w: np.zeros((4, 4), np.int64) for w in ("share", "quant", "mix")}
    nll = {w: [] for w in conf}
    per = []
    for k, held in enumerate(rounds):
        model = PS.fit_model([r for j, r in enumerate(rounds) if j != k])
        f = PC.features(held["counts"])
        lab = np.array([PC.TIER_CLASS[t] for t in held["tiers"]])
        for w in conf:
            p = predict_variant(model, w, f)
            np.add.at(conf[w], (lab, p.argmax(axis=1)), 1)
            nll[w].append(float(-np.mean(np.log(np.clip(p[np.arange(len(lab)), lab], 1e-9, 1)))))
        answers, counts = held["answers"], held["counts"]
        if early is not None:
            snap = early["prompts"][held["round"]]
            answers, counts = list(snap), list(snap.values())
        p_model, info = split.split(held["text"], answers) if split else (None, {})
        rows = PC.order_round(answers, counts, model, p_model, PS.P_ACCEPT, 16)
        tier_of = dict(zip(held["answers"], held["tiers"]))
        index = None
        tiers = []
        for r in rows[:5]:
            t = tier_of.get(r["guess"])
            if t is None:
                index = index or PC.label_index({"answers": [{"answer": a, "tier": t2}
                                                             for a, t2 in zip(held["answers"], held["tiers"])]})
                t = PC.lookup(r["guess"], index) or "not listed"
            tiers.append(t)
        per.append({"round": held["round"], "n": len(held["answers"]), "first_count": rows[0]["count"],
                    "first_ep": rows[0]["ep"], "tiers_first5": tiers, "points_first": PC.TIER_POINTS.get(tiers[0], 0),
                    "scorer": info})
    return {"confusion": {w: c.tolist() for w, c in conf.items()},
            "nll": {w: round(float(np.mean(v)), 4) for w, v in nll.items()}, "per_prompt": per,
            "game_first": sum(p["points_first"] for p in per)}


def day159_labels() -> list[dict]:
    """(round, answer, tier) of accepted guesses in day-159 plays where every round was accepted."""
    seen, out = set(), []
    for f in sorted(glob.glob(str(ROOT / "data" / "fresh" / "day-159" / "day-159-*.replies.json"))):
        acc = [(r["answer"], r["tier"]) for r in PE.played_tiers(PE._load_json(Path(f)))]
        if len(acc) != 7:  # rounds cannot be aligned when a round had no accepted guess
            continue
        for k, (a, t) in enumerate(acc):
            key = (f"p{k + 1}", PC.strict_key(a))
            if key not in seen:
                seen.add(key)
                out.append({"round": key[0], "answer": a, "tier": t})
    return out


def check_159(model: PC.PopModel) -> list[dict]:
    pop = PE.load_popularity(ROOT / "data" / "fresh" / "day-159" / "day-159.popularity.json")
    by = {r["round"]: r for r in pop["rounds"]}
    out = []
    for lab in day159_labels():
        rnd = by[lab["round"]]
        keys = [PC.strict_key(r["answer"]) for r in rnd["answers"]]
        counts = [r["count"] for r in rnd["answers"]]
        f = PC.features(counts)
        i = keys.index(PC.strict_key(lab["answer"])) if PC.strict_key(lab["answer"]) in keys else None
        if i is None:
            out.append({"round": lab["round"], "tier": lab["tier"], "listed": False})
            continue
        p = model.predict({k: v[i:i + 1] for k, v in f.items()})[0]
        out.append({"round": lab["round"], "tier": lab["tier"], "listed": True, "rank": i + 1, "n": len(keys),
                    "share_pct": round(counts[i] / sum(counts) * 100, 4),
                    "pred": PC.CLASSES[int(p.argmax())], "p_true": round(float(p[PC.TIER_CLASS[lab["tier"]]]), 3)})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", choices=("none", "dev", "all"), default="none")
    ap.add_argument("--early", type=Path)
    args = ap.parse_args(argv)
    try:
        rounds = PS.labelled_rounds(PS.TRAIN)
        early = PE.snapshots(PE._load_json(args.early))[0] if args.early else None
        split = PS.TierSplit(args.scorer) if args.scorer != "none" else None
        res = lopo(rounds, early, split)
        res["early_as_of"] = early["as_of"] if early else None
        res["scorer"] = args.scorer
        res["check_159"] = check_159(PS.fit_model(rounds))
    except (PC.PopModelError, PE.PopError) as exc:
        print(f"pop_eval: {exc}", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"eval_{args.scorer}" + ("_early" if early else "")
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("NLL per answer (LOPO):", res["nll"])
    print("confusion (rows true common/rare/deep/kr, cols predicted), mix:")
    for name, row in zip(PC.CLASSES, res["confusion"]["mix"]):
        print(f"  {name:8s} {row}")
    for p in res["per_prompt"]:
        print(f"  {p['round']} n={p['n']:6d} first count {p['first_count']:4d} ep {p['first_ep']:.1f} "
              f"tiers {p['tiers_first5']} {p['scorer'] or ''}")
    print("game total (first guess):", res["game_first"])
    print("day-159 played labels:")
    for c in res["check_159"]:
        print("  ", c)
    print(f"wrote {OUT / (tag + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
