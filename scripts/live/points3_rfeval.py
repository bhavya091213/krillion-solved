"""Round outcomes for the rule-first pipeline and the per-prompt ordering switch (all 1,274 dev prompts).

Inputs: all.npz (OOF probabilities, old points2 rule check) and rulefirst.npz (rule prompts rebuilt with the
cull before the cap). Configs per try budget T:
  points2   all.npz, old rules x0.02, ep order, safe last try (no rule fix)
  p3many    the current `solve.py --policy points3 --utility many`: points2 + rule fix
  rf_ep     rule-first candidates (hard cull before the cap, soft x0.1), ep order, safe last try, rule fix
  rf_df     same candidates, deep-first order
Also the play-time signals of points3_switch for every prompt and T (computed on the rule-first inputs).
True tiers are used only to walk the sequences.

    python scripts/live/points3_rfeval.py   -> data/live/points3/rfeval.npz   (a minute or two)
"""

from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np

import config as K
import points3_core as P3
import points3_many_core as M
import points3_rules as PR
import points3_switch as SW

OUT = K.LIVE / "points3"
TRIES = (6, 10, 16)
CFGS = ("points2", "p3many", "rf_ep", "rf_df")


def one(args):
    i, P, t, ok, rf = args
    tiers = np.full((len(CFGS), len(TRIES)), -1, np.int8)
    sig = np.zeros((len(SW.SIGNALS), len(TRIES)))
    Qo = P3.apply_rules(P.astype(np.float64), ok)
    po = SW.sequences(Qo, TRIES, None)["ep"]
    for ti, T in enumerate(TRIES):
        tiers[0, ti] = P3.walk(t, po[T], T)
        kp = M.rule_keep(ok, T)
        sq = po[T] if kp is None else SW.sequences(Qo, [T], kp)["ep"][T]
        tiers[1, ti] = P3.walk(t, sq, T)
    if rf is None:  # no rule: rule-first inputs are the all.npz rows
        Q, tr, fail, literal, n_cand = Qo, t, ~ok, False, len(t)
    else:
        Pr, tr, fail, soft, n_pass, literal = rf
        Q, n_cand = PR.weight(Pr, fail, soft), min(n_pass, len(tr))
    for ti, T in enumerate(TRIES):
        kp = M.rule_keep(~fail, T)
        s = SW.sequences(Q, [T], kp)
        tiers[2, ti] = P3.walk(tr, s["ep"][T], T)
        tiers[3, ti] = P3.walk(tr, s["df"][T], T)
        sg = SW.signals(Q, {k: v[T] for k, v in s.items()}, T, kp, literal, n_cand)
        sig[:, ti] = [sg[k] for k in SW.SIGNALS]
    return i, tiers, sig


def main() -> None:
    t0 = time.time()
    d = np.load(OUT / "all.npz")
    r = np.load(OUT / "rulefirst.npz")
    P, t, ok, ptr = d["P"], d["t"], d["rule_ok"], d["ptr"]
    rpos = {int(p): k for k, p in enumerate(r["p"])}
    lit = {int(p): PR.RuleSet.parse(txt).literal for p, txt in zip(r["p"], _texts(r["p"]))}
    n = len(d["p"])

    def rf_of(p):
        k = rpos.get(int(p))
        if k is None:
            return None
        a, b = r["ptr"][k], r["ptr"][k + 1]
        return r["P"][a:b], r["t"][a:b], r["fail"][a:b], r["soft"][a:b], int(r["n_pass"][k]), lit[int(p)]

    jobs = ((i, P[ptr[i]:ptr[i + 1]], t[ptr[i]:ptr[i + 1]], ok[ptr[i]:ptr[i + 1]], rf_of(d["p"][i])) for i in range(n))
    tiers = np.full((len(CFGS), len(TRIES), n), -1, np.int8)
    sig = np.zeros((len(SW.SIGNALS), len(TRIES), n))
    with Pool(K.THREADS) as pool:
        for k, (i, ti, sg) in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            tiers[:, :, i], sig[:, :, i] = ti, sg
            if k % 200 == 0:
                print(f"  {k}/{n} {time.time() - t0:.0f}s", flush=True)
    is_rule = np.array([int(p) in rpos for p in d["p"]])
    np.savez(OUT / "rfeval.npz", tiers=tiers, sig=sig, cfgs=np.array(CFGS), signals=np.array(SW.SIGNALS),
             tries=np.array(TRIES), p=d["p"], fold=d["fold"], leaky=d["leaky"], is_rule=is_rule,
             literal=np.array([lit.get(int(p), False) for p in d["p"]]))
    print(f"saved rfeval.npz {time.time() - t0:.0f}s", flush=True)


def _texts(ps):
    import history as H
    pack = H.load()
    return [pack["texts"][int(p)] for p in ps]


if __name__ == "__main__":
    main()
