"""Apply the confident-gap gate to one made-up prompt in the live points3 path (read-only) and score both guess lists
against the tiers of the most similar past prompt (a pseudo-truth when that prompt is a near-twin).

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\apply_dog.py "Name a breed of dog" [a0 delta f]
"""
from __future__ import annotations
import sys
import numpy as np
import topic_common as T  # sets paths and threads
import history as H
import points3_policy as PP
import points3_rules as PR
import points_features as PF
from solver import Solver


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    text = sys.argv[1]
    a0, dl, f = (float(x) for x in sys.argv[2:5]) if len(sys.argv) >= 5 else (0.5, 0.05, 0.0)
    S = Solver(use_lm=False)
    pol = PP.Points3Policy(S)
    pack = S.pack
    rs = PR.RuleSet.parse(text)
    r = pol.probabilities_rulefirst(text, rs)
    P = PR.weight(r["P"], r["fail"], r["soft"])
    norms, nb, nbs = np.asarray(r["norms"]), r["neighbours"], r["neighbour_sims"]
    best = np.full(len(norms), -1.0)
    for q, s in zip(nb.tolist(), nbs.tolist()):
        hit = np.isin(norms, H.prompt_norms(pack, q))
        best[hit] = np.maximum(best[hit], s)
    gap = np.where(best > -1, nbs[0] - best, 1.0)
    a = P[:, 1:].sum(1)
    gate = (a > a0) & (gap > dl)
    Pg = T.discount(P, gate, f)
    twin = int(nb[0])
    pn, pg = PF.prompt_groups(pack, pol.tiers, twin)
    pts = {1: 10, 2: 60, 3: 85, 4: 100}
    print(f"gate {a0}/{dl}/{f}: {gate.sum()} rows gated; pseudo-truth = '{pack['texts'][twin]}' ({nbs[0]:.3f}), {len(pn)} answers")
    for name, Q in (("baseline", P), ("gated", Pg)):
        for tries in (6, 16):
            pl = PP.plan(Q, r["fail"], "points", tries, rs.literal, len(Q))
            seq = pl["seq"]
            pos = np.searchsorted(pn, norms[seq]); pos = np.minimum(pos, len(pn) - 1)
            grp = np.where(pn[pos] == norms[seq], pg[pos], 0)
            first = next((k for k, x in enumerate(grp) if x > 0), None)
            score = 0 if first is None else pts[int(grp[first])]
            if True:
                print(f"  {name} {tries} tries: pseudo-score {score} (first accepted at {first}); guesses: "
                      + ", ".join(r["answers"][j] for j in seq[:8]))


if __name__ == "__main__":
    main()
