"""Guesses from a day's answer-popularity list (replay after the day's first play). No language model.

    python scripts/live/pop_solve.py fit   [--train data/fresh/day-158] [--model data/models/pop/model.json]
    python scripts/live/pop_solve.py solve --prompts data/fresh/day-159/day-159.json
           --popularity data/fresh/day-159/day-159.popularity.json --out data/live/day-159.pop.guesses.json
           [--model ...] [--scorer none|dev|all] [--tries 16] [--known data/fresh/day-159/day-159-*.replies.json]

`fit` builds the tiny count -> tier tables from a labelled day (popularity file + reveal). `solve` writes a
guesses file in the points6 format ({"p1": [guess, ...], ...}) and <out stem>.scores.json with the expected
points, count and class probabilities of every guess. --scorer loads points5_serve.Scorer (about a minute)
and folds its tier split into the popularity estimate; the default is none.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pop_core as PC  # noqa: E402
import pop_extract as PE  # noqa: E402

ROOT = HERE.parents[1]
MODEL = ROOT / "data" / "models" / "pop" / "model.json"
TRAIN = ROOT / "data" / "fresh" / "day-158"
P_ACCEPT = 1.0  # day 158: every listed answer was accepted (59,072 of 59,072)


def labelled_rounds(day_dir: Path) -> list[dict]:
    """[{round, text, answers, counts, tiers}] for a day with popularity and reveal files."""
    day = PE.day_of(day_dir)
    pop = PE.load_popularity(day_dir / f"day-{day}.popularity.json")
    reveal = PE._load_json(day_dir / f"day-{day}.reveal.json")
    rev = {r.get("round"): r for r in reveal.get("rounds", [])} if isinstance(reveal, dict) else {}
    out = []
    for rnd in pop["rounds"]:
        if rnd["round"] not in rev:
            raise PC.PopModelError(f"reveal lacks {rnd['round']}")
        index = PC.label_index(rev[rnd["round"]])
        answers = [r["answer"] for r in rnd["answers"]]
        tiers = [PC.lookup(a, index) for a in answers]
        if any(t is None for t in tiers):
            raise PC.PopModelError(f"{rnd['round']}: {sum(t is None for t in tiers)} listed answers not in the reveal")
        out.append({"round": rnd["round"], "text": rnd["text"], "answers": answers,
                    "counts": [r["count"] for r in rnd["answers"]], "tiers": tiers})
    return out


def fit_model(rounds: list[dict]) -> PC.PopModel:
    return PC.fit([(r["counts"], r["tiers"]) for r in rounds])


def load_model(path: Path) -> PC.PopModel:
    try:
        return PC.PopModel.from_json(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise PC.PopModelError(f"no pop model at {path}; run `pop_solve.py fit` first") from exc


class TierSplit:
    """The points5 tier model's P(class | accepted) for listed answers it has among its candidates."""

    def __init__(self, history: str):
        from points5_serve import Scorer
        t0 = time.time()
        self.scorer = Scorer(history=history, encoder="auto")
        self.load_s = time.time() - t0

    def split(self, text: str, answers: list[str]) -> tuple[np.ndarray, dict]:
        t0 = time.time()
        r = self.scorer.score(text, tries=16)
        q = np.asarray(r["Q"], np.float64)
        acc = q[:, 1:] / np.clip(q[:, 1:].sum(axis=1, keepdims=True), 1e-9, None)
        row = {}
        for i, s in enumerate(r["answers"]):
            row.setdefault(PC.strict_key(s), i)
        out = np.full((len(answers), len(PC.CLASSES)), np.nan)
        hits = 0
        for j, a in enumerate(answers):
            i = row.get(PC.strict_key(a))
            if i is not None:
                out[j] = acc[i]
                hits += 1
        return out, {"known": hits, "candidates": len(r["answers"]), "seconds": round(time.time() - t0, 1)}


def known_tiers(pop: dict, replies_paths: list[Path]) -> dict:
    """round -> {strict key: tier} from our own accepted guesses that day. An answer is assigned to the one
    round whose popularity list holds it; answers listed in several rounds (or none) are skipped."""
    keys = {r["round"]: {PC.strict_key(a["answer"]) for a in r["answers"]} for r in pop["rounds"]}
    out = {rid: {} for rid in keys}
    for path in replies_paths:
        for row in PE.played_tiers(PE._load_json(path)):
            k = PC.strict_key(row["answer"])
            hits = [rid for rid, ks in keys.items() if k in ks]
            if len(hits) == 1 and row["tier"] in PC.TIER_CLASS:
                out[hits[0]][k] = row["tier"]
    return out


def solve_day(prompts: tuple, pop: dict, model: PC.PopModel, tries: int, split: TierSplit | None,
              known: dict | None = None) -> tuple[dict, dict]:
    by_round = {r["round"]: r for r in pop["rounds"]}
    known = known or {}
    guesses, scores = {}, {"as_of": pop.get("as_of"), "source": pop.get("source"), "p_accept": P_ACCEPT,
                           "scorer": split is not None, "rounds": {}}
    for p in prompts:
        rnd = by_round.get(p["round"])
        if rnd is None or not rnd["answers"]:
            print(f"pop_solve: no popularity for {p['round']}; round left empty", file=sys.stderr)
            guesses[p["round"]], scores["rounds"][p["round"]] = [], {"text": p["text"], "reason": "no popularity"}
            continue
        answers = [r["answer"] for r in rnd["answers"]]
        counts = [r["count"] for r in rnd["answers"]]
        p_model, info = (split.split(p["text"], answers) if split else (None, {}))
        kn = known.get(p["round"], {})
        rows = PC.order_round(answers, counts, model, p_model, P_ACCEPT, tries, known=kn)
        guesses[p["round"]] = [r["guess"] for r in rows]
        scores["rounds"][p["round"]] = {"text": p["text"], "n_answers": len(answers), "picks": int(sum(counts)),
                                        "scorer": info, "known_tiers": sorted(kn.values()), "guesses": rows}
    return guesses, scores


def cmd_fit(args) -> int:
    rounds = labelled_rounds(args.train)
    model = fit_model(rounds)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    doc = {**model.to_json(), "trained_on": str(args.train.name), "n_prompts": len(rounds),
           "n_answers": sum(len(r["answers"]) for r in rounds)}
    args.model.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {args.model} from {len(rounds)} prompts, {doc['n_answers']} answers")
    return 0


def cmd_solve(args) -> int:
    prompts = PE.load_prompts(args.prompts)
    pop = PE.load_popularity(args.popularity)
    model = load_model(args.model)
    split = TierSplit(args.scorer) if args.scorer != "none" else None
    known = known_tiers(pop, args.known) if args.known else None
    guesses, scores = solve_day(prompts, pop, model, args.tries, split, known)
    if split:
        scores["scorer_load_s"] = round(split.load_s, 1)
    if "reveals" in args.out.parts:
        raise PC.PopModelError("refusing to write under data/reveals/")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(guesses, ensure_ascii=False, indent=1), encoding="utf-8")
    sp = args.out.with_name(args.out.name.replace(".guesses.json", "") + ".scores.json")
    sp.write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8")
    for rid, s in scores["rounds"].items():
        if s.get("guesses"):
            g = s["guesses"][0]
            print(f"{rid}: first guess count {g['count']}, expected points {g['ep']:.1f} ({s['n_answers']} listed)")
    print(f"wrote {args.out} and {sp}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--train", type=Path, default=TRAIN)
    f.add_argument("--model", type=Path, default=MODEL)
    s = sub.add_parser("solve")
    s.add_argument("--prompts", type=Path, required=True)
    s.add_argument("--popularity", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model", type=Path, default=MODEL)
    s.add_argument("--scorer", choices=("none", "dev", "all"), default="none")
    s.add_argument("--tries", type=int, default=16)
    s.add_argument("--known", type=Path, nargs="*", help="replies files of the day's plays: accepted answers "
                   "keep their tier (answer and tier fields only)")
    args = ap.parse_args(argv)
    try:
        return cmd_fit(args) if args.cmd == "fit" else cmd_solve(args)
    except (PC.PopModelError, PE.PopError) as exc:
        print(f"pop_solve: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
