"""Live Krillion solver: prompt text only -> best guesses.

    python scripts/live/solve.py --prompts data/live/<name>.json --top 10 [--out data/live/<name>.guesses.json]

Input: JSON list of {"round": "p1", "text": "Name a ..."}.
Output:
  --out (default data/live/<name>.guesses.json): {round: [guess, ...]}, the format play.py reads.
  <out stem>.scores.json: per round the prompt, top guesses with model score and rank, candidate count,
  the 3 most similar past prompts and timings.
Options: --cap (candidates kept, default 10000), --k (neighbour prompts, 40), --prior W (boost
candidates that were a Krillion in a similar past dev prompt; off by default), --no-lm.
--policy points: maximise expected game points instead (score_policy.py): the first `--tries` guesses
are the expected-points-optimal sequence under `--utility` (points / kheavy / deep), then the next best
by expected value. Default --policy krillion is unchanged.
--policy points2: the points policy plus prompt rules checked in code and a safe last try
(points2_policy.py); writes <name>.points2.guesses.json.
--policy points3 --adaptive src: also writes <out stem>.adaptive.npz for play.py --adaptive (adaptive guessing).
--policy pop --replies <replies of an earlier play>: replay ordered by the day's answer-popularity list
(pop_solve.py); writes <name>.pop.guesses.json. Not a first play: the list exists only after a completed game.
--policy points5 [--history all|dev]: leak-free points5 model with the rule-first cull (points5_solve.py); writes
<name>.points5.guesses.json and always <name>.points5.adaptive.npz (learned update; --adaptive overrides the mode).
Nothing here contacts a website.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config as K
from solver import Solver

DAILY_TRIES = 48  # points5 / points6 / points7: about what fits in a 25-second round (docs/wiki/experiments/try-budget.md)
POP_TRIES = 16
OLD_TRIES = 6  # points / points2 / points3


def default_tries(policy: str) -> int:
    if policy in ("points5", "points6", "points7"):
        return DAILY_TRIES
    return POP_TRIES if policy == "pop" else OLD_TRIES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cap", type=int, default=K.MAX_CANDIDATES)
    ap.add_argument("--k", type=int, default=K.K_PROMPTS)
    ap.add_argument("--prior", type=float, default=0.0)
    ap.add_argument("--no-lm", action="store_true")
    ap.add_argument("--w-accept", type=float, default=1.0, help="weight of the acceptance log-odds")
    ap.add_argument("--policy", default="krillion", choices=["krillion", "points", "points2", "points3", "points5", "points6", "points7", "pop"])
    ap.add_argument("--replies", type=Path, nargs="+", default=None,
                    help="pop only: replies files of the day's earlier plays (play.py output); the newest "
                         "popularity list in the last file is used, and accepted answers keep their tier")
    ap.add_argument("--utility", default="points",
                    help="points policy: points / kheavy / deep; points3: points (=many, default) / target500 / deep / switch")
    ap.add_argument("--tries", type=int, default=None,
                    help=f"tries per round to plan for (default: {DAILY_TRIES} for points5 / points6 / points7, "
                         f"{POP_TRIES} for pop, {OLD_TRIES} for the older points policies)")
    ap.add_argument("--kind", default="flat", choices=["hier", "flat"], help="points policy: tier model")
    ap.add_argument("--adaptive", default=None, choices=["src", "learned", "fixed"],
                    help="points3 / points5 / points6: also write <out stem>.adaptive.npz for play.py --adaptive "
                         "(re-plan after each rejection, points3_adaptive_play.py); the guesses file stays the "
                         "fixed fallback")
    ap.add_argument("--history", default="all", choices=["all", "dev"],
                    help="points5 only: history pack (all = every prompt's answer list, dev = dev prompts only)")
    ap.add_argument("--kind-features", action="store_true",
                    help="points5 / points6: serve the kind-feature packs (points5_kind_serve.py; same as "
                         "KRILLION_KIND=1); off by default")
    args = ap.parse_args()
    if args.tries is None:
        args.tries = default_tries(args.policy)
    if args.tries < 1:
        ap.error("--tries must be at least 1")
    if args.kind_features:
        import os
        os.environ["KRILLION_KIND"] = "1"
    if args.adaptive and args.policy not in ("points3", "points5", "points6", "points7"):
        ap.error("--adaptive needs --policy points3, points5 or points6")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
        assert isinstance(prompts, list) and all("text" in p for p in prompts)
    except (OSError, ValueError, AssertionError) as exc:
        print(f"cannot read prompts from {args.prompts}: expected a list of {{round, text}} ({exc})", file=sys.stderr)
        return 1
    if args.policy == "pop":  # replay from the day's answer-popularity list (pop_solve.py); needs one earlier play
        if not args.replies:
            ap.error("--policy pop needs --replies <replies file of an earlier play of the same day>")
        import pop_extract
        import pop_solve
        pop_path = args.prompts.with_name(args.prompts.stem + ".popularity.json")
        latest, latest_asof = args.replies[-1], ""
        for rp in args.replies:  # the replies file whose popularity snapshot has the latest asOf
            try:
                asof = str(pop_extract.snapshots(pop_extract._load_json(rp))[-1]["as_of"] or "")
            except Exception:  # noqa: BLE001 (a file without a usable snapshot is skipped)
                continue
            if asof >= latest_asof:
                latest, latest_asof = rp, asof
        code = pop_extract.main([str(latest), "--prompts", str(args.prompts), "--out", str(pop_path)])
        if code:
            return code
        out = args.out or args.prompts.with_name(args.prompts.stem + ".pop.guesses.json")
        return pop_solve.main(["solve", "--prompts", str(args.prompts), "--popularity", str(pop_path),
                               "--out", str(out), "--tries", str(args.tries), "--known", *map(str, args.replies)])
    if args.policy in ("points5", "points6"):  # own models and history; no Solver needed
        from points5_solve import solve
        if args.policy == "points6":  # points5 + the fact engine (points6_solve.py)
            from points6_solve import solve
        return solve(args, prompts)
    if args.policy == "points7":  # points6 + scored pool-v2 terms; falls back to points6 (points7_solve.py)
        from points7_solve import solve
        return solve(args, prompts)
    out = args.out or args.prompts.with_name(args.prompts.stem + ".guesses.json")
    solver = Solver(use_lm=not args.no_lm)
    pack = solver.pack
    if args.policy in ("points", "points2", "points3"):
        return solve_points(args, prompts, solver, out)
    guesses, details = {}, []
    for i, p in enumerate(prompts):
        rnd = p.get("round") or f"p{i + 1}"
        r = solver.solve(p["text"], cap=args.cap, k=args.k, prior=args.prior, w_accept=args.w_accept)
        top = list(zip(r["answers"][:args.top], r["score"][:args.top].tolist()))
        guesses[rnd] = [a for a, _ in top]
        similar = [(pack["texts"][j], round(float(s), 3)) for j, s in zip(r["neighbours"][:3], r["neighbour_sims"][:3])]
        details.append(dict(round=rnd, text=p["text"], n_candidates=len(r["answers"]),
                            guesses=[dict(rank=j + 1, answer=a, score=round(s, 4)) for j, (a, s) in enumerate(top)],
                            similar_past_prompts=similar,
                            timings={k: round(v, 2) for k, v in r["timings"].items()}))
        print(f"\n[{rnd}] {p['text']}  ({len(r['answers'])} candidates, {r['timings']['total']:.1f}s)")
        print(f"   nearest past prompt: {similar[0][0]} (cos {similar[0][1]})")
        for j, (a, s) in enumerate(top):
            print(f"   {j + 1:2d}. {a}   ({s:+.3f})")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(guesses, indent=1, ensure_ascii=False), encoding="utf-8")
    side = out.with_name(out.name.replace(".guesses.json", "") + ".scores.json") if out.name.endswith(".guesses.json") \
        else out.with_suffix(".scores.json")
    side.write_text(json.dumps(details, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out} and {side}")
    return 0


def solve_points(args, prompts, solver, out) -> int:
    if args.out is None:  # never overwrite the Krillion policy's guesses file
        out = args.prompts.with_name(args.prompts.stem + f".{args.policy}.guesses.json")
    if args.policy == "points3":  # target-500 utility (points3_policy.py)
        from points3_policy import Points3Policy
        pol = Points3Policy(solver)
    elif args.policy == "points2":
        from points2_policy import Points2Policy
        pol = Points2Policy(solver)
    else:
        from score_policy import PointsPolicy
        pol = PointsPolicy(solver, args.kind, use_ranker=not args.no_lm)
    guesses, details, preps = {}, [], {}
    for i, p in enumerate(prompts):
        rnd = p.get("round") or f"p{i + 1}"
        r = pol.guesses(p["text"], args.utility, args.tries, args.top)
        guesses[rnd] = [r["answers"][j] for j in r["order"]]
        if args.adaptive:
            import points3_adaptive_play as AP
            preps[rnd] = {**AP.prepare(r, solver.pack, solver.emb, args.tries), "mode": args.adaptive,
                          "text": p["text"]}
        details.append(dict(round=rnd, text=p["text"], policy=args.policy, utility=args.utility, tries=args.tries,
                            expected_points=round(r["expected"], 2), n_candidates=len(r["answers"]),
                            guesses=[dict(rank=k + 1, answer=r["answers"][j],
                                          p_accept=round(float(r["P"][j, 1:].sum()), 4),
                                          p_tiers=[round(float(x), 4) for x in r["P"][j]])
                                     for k, j in enumerate(r["order"])],
                            seconds=round(r["seconds"], 2)))
        print(f"\n[{rnd}] {p['text']}  ({len(r['answers'])} candidates, E[points] {r['expected']:.1f}, "
              f"{r['seconds']:.1f}s)")
        for k, j in enumerate(r["order"]):
            print(f"   {k + 1:2d}. {r['answers'][j]}   P(acc) {r['P'][j, 1:].sum():.2f}  P(K) {r['P'][j, 4]:.3f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(guesses, indent=1, ensure_ascii=False), encoding="utf-8")
    side = out.with_name(out.name.replace(".guesses.json", "") + ".scores.json") if out.name.endswith(".guesses.json") \
        else out.with_suffix(".scores.json")
    side.write_text(json.dumps(details, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out} and {side}")
    if args.adaptive:
        import points3_adaptive_play as AP
        stem = out.name[:-len(".guesses.json")] if out.name.endswith(".guesses.json") else out.stem
        npz = out.with_name(stem + ".adaptive.npz")
        AP.dump(preps, npz)
        print(f"wrote {npz} (play.py --adaptive {npz}; mode {args.adaptive}, {args.tries} tries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
