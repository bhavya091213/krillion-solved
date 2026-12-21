"""solve.py --policy points5: the leak-free points5 tier model (refit-points5.md) with the rule-first cull.

    python scripts/live/solve.py --prompts data/live/<name>.json --policy points5 --tries 16 [--history all|dev]
      -> <name>.points5.guesses.json   fixed order (the fallback play.py types without --adaptive)
         <name>.points5.scores.json    per round: rules, P(accepted), tier probabilities, timings
         <name>.points5.adaptive.npz   per round data for play.py --adaptive (learned update, points5_adaptive_play)
--history all (default): data/models/points5_all, every prompt's answer list as history (as trained);
--history dev: data/models/points5, dev-only history. --adaptive overrides the stored mode (default learned).
Nothing here contacts a website.
"""

from __future__ import annotations

import json
import time

import points5_adaptive_play as AP5
from points5_serve import Scorer


def solve(args, prompts: list[dict]) -> int:
    t0 = time.time()
    out = args.out or args.prompts.with_name(args.prompts.stem + ".points5.guesses.json")
    scorer = Scorer(history=args.history, encoder="auto")
    scorer.warm()
    print(f"points5 ({args.history} history) loaded in {time.time() - t0:.1f}s", flush=True)
    guesses, details, preps = {}, [], {}
    for i, p in enumerate(prompts):
        rnd = p.get("round") or f"p{i + 1}"
        t1 = time.time()
        r = scorer.score(p["text"], args.tries, args.top)
        guesses[rnd] = [r["answers"][j] for j in r["order"]]
        preps[rnd] = {**r["adaptive"], "mode": args.adaptive or str(r["adaptive"]["mode"]), "text": p["text"]}
        Q = r["Q"]
        secs = time.time() - t1
        details.append(dict(round=rnd, text=p["text"], policy="points5", history=args.history, tries=args.tries,
                            rules=r["rules"], n_candidates=r["n_candidates"], n_rule_pass=r["n_pass"],
                            guesses=[dict(rank=k + 1, answer=r["answers"][j], p_accept=round(float(Q[j, 1:].sum()), 4),
                                          p_tiers=[round(float(x), 4) for x in Q[j]], rule_ok=bool(r["ok"][j]))
                                     for k, j in enumerate(r["order"])],
                            seconds=round(secs, 2)))
        print(f"\n[{rnd}] {p['text']}  ({r['n_candidates']} candidates, rules {r['rules'] or '-'}, {secs:.1f}s)")
        for k, j in enumerate(r["order"]):
            print(f"   {k + 1:2d}. {r['answers'][j]}   P(acc) {Q[j, 1:].sum():.2f}  P(K) {Q[j, 4]:.3f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(guesses, indent=1, ensure_ascii=False), encoding="utf-8")
    side = out.with_name(out.name.replace(".guesses.json", "") + ".scores.json") if out.name.endswith(".guesses.json") \
        else out.with_suffix(".scores.json")
    side.write_text(json.dumps(details, indent=1, ensure_ascii=False), encoding="utf-8")
    stem = out.name[:-len(".guesses.json")] if out.name.endswith(".guesses.json") else out.stem
    npz = out.with_name(stem + ".adaptive.npz")
    AP5.dump(preps, npz)
    print(f"\nwrote {out}, {side} and {npz} (play.py --adaptive {npz}; {args.tries} tries) "
          f"in {time.time() - t0:.1f}s")
    return 0
