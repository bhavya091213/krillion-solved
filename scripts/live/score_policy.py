"""Points policy: choose an ordered guess sequence that maximises expected game points.

Game model (owner's description): a round lasts 25 s, so about 6 tries fit; a rejected guess costs
only a try, the first ACCEPTED guess ends the round and scores its tier. With per-candidate tier
probabilities P(group) from points_model.py (groups rejected / common / rare / deep / Krillion) and
a utility vector u over groups, write a_i = P(accepted) and e_i = sum_g P(g) u(g). Assuming
candidates independent, a sequence s scores
    E[points] = sum_i  prod_{j<i} (1 - a_sj) * e_si.
For a fixed set the best order is by v_i = e_i / a_i (value IF accepted), highest first (swap
argument); the best set of n is found exactly by a small DP over candidates sorted by v
(`best_sequence`). A low-tier acceptance is the real cost of a guess; a rejection costs a try.

Utilities (raw dataset tiers plankton, tooclever, schooler, rare, deepcut, krillion):
  points  10 / 15 / 30 / 60 / 85 / 100   (the game's points)
  kheavy   0 /  0 /  0 / 20 / 60 / 100
  deep     0 /  0 /  0 /  0 /  1 /   1   (deep cut or better)
The common group's value is the dataset mix of its three tiers (COMMON_MIX).

Live use:  python scripts/live/solve.py --prompts <file> --policy points   (see solve.py)
Fresh day: python scripts/live/score_policy.py --day 157   (scores against a reveal, if present)
           add --policy points2 for the points2 policy (points2_policy.py; files day-N.points2.*)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import config as K
import accept as A
import candidates as C
import history as H
import points_features as PF
import points_model as PM

UTILITIES = {"points": [10, 15, 30, 60, 85, 100], "kheavy": [0, 0, 0, 20, 60, 100], "deep": [0, 0, 0, 0, 1, 1]}
COMMON_MIX = np.array([8207, 45, 33787], np.float64)  # plankton / tooclever / schooler counts, prompts.jsonl
TIER_NAMES = ["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"]
GAME_POINTS = dict(zip(TIER_NAMES, UTILITIES["points"]))


def group_utility(raw_u) -> np.ndarray:
    """Utility per tier group [rejected, common, rare, deep, Krillion] from a 6-tier vector."""
    u = np.asarray(raw_u, np.float64)
    common = float((u[:3] * COMMON_MIX).sum() / COMMON_MIX.sum())
    return np.array([0.0, common, u[3], u[4], u[5]])


def best_sequence(P: np.ndarray, u_group: np.ndarray, n: int, prefilter: int = 400) -> tuple[list[int], float]:
    """Exact best ordered sequence of n candidates under independence. Returns (row indices, E[points])."""
    a = P[:, 1:].sum(1)
    e = P @ u_group
    cand = np.argsort(-e, kind="stable")[:prefilter]
    cand = cand[a[cand] > 0]
    v = e[cand] / a[cand]
    cand = cand[np.argsort(v, kind="stable")]  # ascending v: later items are placed in front
    best = [0.0] + [-np.inf] * n
    seq: list[list[int]] = [[] for _ in range(n + 1)]
    for i in cand.tolist():
        for k in range(n, 0, -1):
            if best[k - 1] == -np.inf:
                continue
            val = e[i] + (1 - a[i]) * best[k - 1]
            if val > best[k]:
                best[k], seq[k] = val, [i] + seq[k - 1]
    k = max(range(n + 1), key=lambda j: best[j])
    return seq[k], float(best[k])


def expected_points(P, u_group, order) -> float:
    a, e = P[:, 1:].sum(1), P @ u_group
    alive, tot = 1.0, 0.0
    for i in order:
        tot += alive * e[i]
        alive *= 1 - a[i]
    return tot


class PointsPolicy:
    """Wraps the live Solver: candidates -> points features -> tier probabilities -> guess sequence."""

    def __init__(self, solver, kind: str = "flat", use_ranker: bool = True):
        self.S = solver
        self.tiers = PF.load_tiers(solver.pack)
        self.models, self.s2 = PM.load(kind)
        self.use_ranker = use_ranker and self.s2 is not None and kind == "hier"  # stage 2 was fitted on hier

    def probabilities(self, text: str, q=None) -> dict:
        S, pack = self.S, self.S.pack
        t0 = time.time()
        q = S.embed(text) if q is None else q
        g = C.generate(pack, S.pemb, q, cap=0)
        union = len(g["norms"])
        acc = S.accept.predict(A.features(pack, g), raw_score=True, num_threads=K.THREADS).astype(np.float32)
        keep = np.argsort(-acc, kind="stable")[:K.MAX_CANDIDATES]
        g = {**g, **{key: g[key][keep] for key in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
        X = PF.features(pack, self.tiers, g, None, union)
        P = PM.predict(self.models, X)
        raw = None
        if self.use_ranker:
            from points_data import ranker_raw
            raw = ranker_raw(S, text, q, g["norms"], None)
            P = PM.apply_stage2(P, raw, self.s2)
        answers = [pack["strings"][i] for i in pack["rep"][g["norms"]].tolist()]
        return dict(P=P, answers=answers, norms=g["norms"], raw=raw, neighbours=g["neighbours"],
                    neighbour_sims=g["neighbour_sims"], seconds=time.time() - t0)

    def guesses(self, text: str, utility: str = "points", tries: int = 6, top: int = 10) -> dict:
        r = self.probabilities(text)
        ug = group_utility(UTILITIES[utility])
        seq, ev = best_sequence(r["P"], ug, tries)
        e = r["P"] @ ug
        extra = [i for i in np.argsort(-e, kind="stable")[:top + tries].tolist() if i not in seq]
        order = (seq + extra)[:max(top, len(seq))]
        return dict(r, order=order, expected=ev, utility=utility, tries=tries)


def reveal_map(reveal_round: dict) -> dict:
    out = {}
    for a in reveal_round["answers"]:
        for key in (a.get("answer"), a.get("displayAnswer")):
            if key:
                k = H.norm_key(key)
                if GAME_POINTS[a["tier"]] > GAME_POINTS.get(out.get(k), -1):
                    out[k] = a["tier"]
    return out


def play(guesses: list[str], tiers: dict, tries: int) -> tuple[int, str]:
    for gss in guesses[:tries]:
        t = tiers.get(H.norm_key(gss))
        if t:
            return GAME_POINTS[t], t
    return 0, "none"


def score_day(day: int, arms: dict) -> list[dict]:
    """Simulated points per round for each guess list against the day's reveal."""
    base = K.ROOT / "data" / "fresh" / f"day-{day}"
    reveal = json.loads((base / f"day-{day}.reveal.json").read_text(encoding="utf-8"))
    rows = []
    for idx, rnd in enumerate(reveal["rounds"]):
        key = rnd.get("round") or f"p{idx + 1}"
        tiers = reveal_map(rnd)
        row = {"round": key, "text": rnd.get("text", ""), "n_accepted": len(rnd["answers"])}
        for arm, gl in arms.items():
            seq = gl.get(key) or []
            row[arm] = {t: play(seq, tiers, t) for t in (1, 3, 6)}
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", type=int, action="append", required=True)
    ap.add_argument("--kind", default="flat", choices=["hier", "flat"])
    ap.add_argument("--no-ranker", action="store_true")
    ap.add_argument("--utility", default="points", choices=sorted(UTILITIES))
    ap.add_argument("--tries", type=int, default=6)
    ap.add_argument("--policy", default="points", choices=["points", "points2"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from solver import Solver
    if args.policy == "points2":
        from points2_policy import Points2Policy
        pol = Points2Policy(Solver(use_lm=False))
    else:
        pol = PointsPolicy(Solver(), args.kind, not args.no_ranker)
    tag = args.policy
    for day in args.day:
        base = K.ROOT / "data" / "fresh" / f"day-{day}"
        prompts = json.loads((base / f"day-{day}.json").read_text(encoding="utf-8"))
        out, detail = {}, []
        for i, p in enumerate(prompts):
            rnd = p.get("round") or f"p{i + 1}"
            r = pol.guesses(p["text"], args.utility, args.tries)
            out[rnd] = [r["answers"][j] for j in r["order"]]
            detail.append(dict(round=rnd, text=p["text"], expected_points=round(r["expected"], 2),
                               guesses=[dict(answer=r["answers"][j], p_accept=round(float(r["P"][j, 1:].sum()), 4),
                                             p_tiers=[round(float(x), 4) for x in r["P"][j]]) for j in r["order"]]))
            print(f"[{rnd}] {p['text']}  E[points] {r['expected']:.1f}  ({r['seconds']:.1f}s)")
            for j in r["order"][:args.tries]:
                print(f"   {r['answers'][j]}  P(acc) {r['P'][j, 1:].sum():.2f}  P(K) {r['P'][j, 4]:.3f}")
        (base / f"day-{day}.{tag}.guesses.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        (base / f"day-{day}.{tag}.scores.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False), encoding="utf-8")
        if (base / f"day-{day}.reveal.json").exists():
            arms = {tag: out}
            for name, f in (("points", f"day-{day}.points.guesses.json"), ("solver", f"day-{day}.guesses.json"),
                            ("chat", f"day-{day}.chat.json")):
                if name in arms:
                    continue
                if (base / f).exists():
                    arms[name] = json.loads((base / f).read_text(encoding="utf-8"))
            rows = score_day(day, arms)
            (base / f"day-{day}.{tag}.sim.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
            for arm in arms:
                per = {t: [r[arm][t][0] for r in rows] for t in (1, 3, 6)}
                print(f"day {day} {arm:7s} " + "  ".join(f"{t} tries: {np.mean(v):5.1f}/round ({sum(v)}/dive)"
                                                         for t, v in per.items()))
                print("        " + " | ".join(f"{r['round']} " + ",".join(r[arm][t][1] for t in (1, 3, 6)) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
