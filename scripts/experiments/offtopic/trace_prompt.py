"""Trace why a made-up prompt gets off-topic guesses (read-only; uses the live points3 / points2 policies unchanged).

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\trace_prompt.py "Name a breed of dog" [--tries 16]

Prints: the 40 neighbour prompts with similarity and list size; the guess list of points3 and points2 with, per guess,
its provenance (which neighbour ranks list it, best neighbour similarity, cosine to the prompt, votes), tier
probabilities and features; where candidates listed by the top-3 neighbours sit in the ranking. Writes
data/experiments/offtopic/trace_<slug>.json.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "3"

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "live"))
import numpy as np  # noqa: E402

import config as K  # noqa: E402

K.THREADS = 3
import accept as A  # noqa: E402
import candidates as C  # noqa: E402
import history as H  # noqa: E402
import points_features as PF  # noqa: E402
import score_policy as SP  # noqa: E402
from solver import Solver  # noqa: E402

OUT = K.EXP / "offtopic"
UG = SP.group_utility(SP.UTILITIES["points"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--tries", type=int, default=16)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    S = Solver(use_lm=False)
    pack = S.pack
    from points3_policy import Points3Policy
    from points2_policy import Points2Policy
    p3, p2 = Points3Policy(S), Points2Policy(S)
    q = S.embed(args.text)

    # neighbours and raw candidate union (as in probabilities_rulefirst, before the cap)
    g = C.generate(pack, S.pemb, q, cap=0)
    nb, nbs = g["neighbours"], g["neighbour_sims"]
    print(f"union {len(g['norms'])} norms")
    print("neighbours:")
    nbinfo = []
    for r, (p, s) in enumerate(zip(nb.tolist(), nbs.tolist())):
        n = int(pack["p_ptr"][p + 1] - pack["p_ptr"][p])
        nbinfo.append(dict(rank=r, text=pack["texts"][p], sim=round(s, 3), n=n, dev=p in pack["dev_gems"]))
        if r < 40:
            print(f"  {r:2d} {s:.3f} n={n:5d} {pack['texts'][p]}")
    acc = S.accept.predict(A.features(pack, g), raw_score=True, num_threads=K.THREADS).astype(np.float32)
    # membership per neighbour rank
    mem = np.zeros((len(g["norms"]), len(nb)), bool)
    for r, p in enumerate(nb.tolist()):
        mem[:, r] = np.isin(g["norms"], H.prompt_norms(pack, p))
    in_any_nb = mem.any(1)
    print(f"union: {in_any_nb.sum()} from neighbours, {(~in_any_nb).sum()} only from the nearest-answer pool")
    cap_order = np.argsort(-acc, kind="stable")[:K.MAX_CANDIDATES]
    print(f"after cap: {in_any_nb[cap_order].sum()} from neighbours, {(~in_any_nb[cap_order]).sum()} pool-only")

    res = {"text": args.text, "neighbours": nbinfo, "policies": {}}
    for name, pol in (("points3", p3), ("points2", p2)):
        r = pol.guesses(args.text, "points", args.tries, args.tries)
        P, ans, norms = r["P"], r["answers"], np.asarray(r["norms"])
        a, e = P[:, 1:].sum(1), P @ UG
        X = PF.features(pack, p3.tiers, {**{k: v for k, v in g.items()}, **_sub(g, norms)}, None, len(g["norms"]))
        cols = PF.FEATURES
        loc = {int(n): i for i, n in enumerate(g["norms"].tolist())}
        print(f"\n== {name}: {len(ans)} candidates")
        rows = []
        erank = np.empty(len(e), int)
        erank[np.argsort(-e, kind="stable")] = np.arange(len(e))
        for k, j in enumerate(r["order"][:args.tries]):
            u = loc[int(norms[j])]
            ranks = np.flatnonzero(mem[u]).tolist()
            x = X[j]
            feat = {c: round(float(x[cols.index(c)]), 3) for c in
                    ("best_sim", "cos", "votes", "n_common", "n_rare", "n_deep", "n_kr", "nb_common", "nb_deep",
                     "nb_kr", "pv0") if c in cols}
            rows.append(dict(k=k + 1, answer=ans[j], nb_ranks=ranks[:10], n_nb=len(ranks), acc=float(acc[u]),
                             P=[round(float(v), 3) for v in P[j]], a=round(float(a[j]), 3), e=round(float(e[j]), 2),
                             erank=int(erank[j]), feat=feat))
            print(f" {k + 1:2d} {ans[j][:28]:28s} nb={ranks[:6]}{'+' if len(ranks) > 6 else ''} "
                  f"P={np.round(P[j], 2).tolist()} e={e[j]:.1f} erank={erank[j]} {feat}")
        # where are top-3-neighbour answers
        top3 = mem[[loc[int(n)] for n in norms]][:, :3].any(1)
        ordr = np.argsort(-e, kind="stable")
        print(f" top-3-neighbour candidates in set: {top3.sum()}; in top 16 by e: {top3[ordr[:16]].sum()}, "
              f"top 50: {top3[ordr[:50]].sum()}; best e-rank of one: {int(np.flatnonzero(top3[ordr])[0]) if top3.any() else -1}")
        print(f" mean a/e top3-members: {a[top3].mean():.3f}/{e[top3].mean():.2f}; others in top200 by e: "
              f"{a[ordr[:200]][~top3[ordr[:200]]].mean():.3f}")
        res["policies"][name] = dict(guesses=rows, n_top3_members=int(top3.sum()),
                                     top3_in_top16=int(top3[ordr[:16]].sum()))
    slug = re.sub(r"\W+", "_", args.text.lower()).strip("_")[:40]
    (OUT / f"trace_{slug}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def _sub(g: dict, norms: np.ndarray) -> dict:
    idx = np.searchsorted(g["norms"], norms)
    return {k: g[k][idx] for k in ("norms", "best_sim", "cos", "votes", "sim_sum")}


if __name__ == "__main__":
    main()
