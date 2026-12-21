"""Targeted gate for the dog-breed pattern: a candidate the tier model rates as likely accepted (P(acc) > a0) but whose
best supporting neighbour prompt is more than delta less similar than the top-1 neighbour keeps a fraction f of
its accepted probability. Cross-fitted by fold on the clean pool by P500 at 16 tries (as fix_eval.py).

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\fix_confgap.py  -> confgap_T16.npz / .json
"""
from __future__ import annotations
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import topic_common as T
from fix_eval import cv_pick

CONFIGS = [(a0, dl, f) for a0 in (0.3, 0.5, 0.7) for dl in (0.03, 0.05, 0.08, 0.12) for f in (0.0, 0.1, 0.3)]
_D: dict = {}


def gap_of(tp, lo, hi, i):
    mem = tp["mem"][lo:hi]
    nbs = tp["nbs"][i]
    M = ((mem[:, None] >> np.arange(40, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    best = np.where(M, nbs[None, :], -1.0).max(1)
    return np.where(best > -1, nbs[0] - best, 1.0)


def work(idx):
    if not _D:
        _D["d"] = dict(np.load(T.K.LIVE / "points3" / "all.npz"))
        _D["tp"] = dict(np.load(T.OUT / "topic.npz"))
    d, tp = _D["d"], _D["tp"]
    out = np.empty((len(CONFIGS) + 1, len(idx)), np.int8)
    for c, i in enumerate(idx):
        lo, hi = int(d["ptr"][i]), int(d["ptr"][i + 1])
        P, ok, t = d["P"][lo:hi], d["rule_ok"][lo:hi], d["t"][lo:hi]
        a = P[:, 1:].astype(np.float32).sum(1)
        gp = gap_of(tp, lo, hi, i)
        out[0, c] = T.play_round(P, ok, t, 16)[0]
        for k, (a0, dl, f) in enumerate(CONFIGS, start=1):
            out[k, c] = T.play_round(P, ok, t, 16, (a > a0) & (gp > dl), f)[0]
    return out


def main():
    n = len(np.load(T.K.LIVE / "points3" / "all.npz")["p"])
    chunks = [list(range(a, min(a + 40, n))) for a in range(0, n, 40)]
    with ProcessPoolExecutor(3) as ex:
        tiers = np.concatenate(list(ex.map(work, chunks)), 1)
    np.savez(T.OUT / "confgap_T16.npz", tiers=tiers)
    D = T.load()
    pl, cats, fold = D["pools"], D["cats"], D["d"]["fold"]
    U = T.units(tiers)
    base = U[0]
    rep = {}
    is_type = cats == "type"
    for scope in ("all", "type"):
        Us = U.copy()
        if scope == "type":
            Us[1:, ~is_type] = base[~is_type]
        pick = cv_pick(Us, list(range(1, len(CONFIGS) + 1)), pl["clean"], fold)
        u = Us[pick, np.arange(len(pick))]
        r = T.game_metrics(u, pl["clean"], base)
        tot, tot0 = 5 * u[pl["games"]].sum(1), 5 * base[pl["games"]].sum(1)
        r["games"] = dict(p500=float(np.mean(tot >= 500)), p500_base=float(np.mean(tot0 >= 500)),
                          dmean=float(tot.mean() - tot0.mean()), dmean_se=float(np.std(tot - tot0) / np.sqrt(len(tot))))
        r["chosen"] = sorted({str(CONFIGS[k - 1]) for k in pick})
        r["changed_prompts"] = int((u != base).sum())
        rep[scope] = r
        print(f"confgap {scope}: P500 {100*r['p500']:.1f} d {100*r['d']:+.1f}+-{100*r['d_se']:.1f} mean {r['mean']:.1f} "
              f"dmean {r['dmean']:+.1f}+-{r['dmean_se']:.1f} none {r['none']:.3f} changed {r['changed_prompts']} "
              f"chosen {r['chosen']} games {r['games']}", flush=True)
    rows = []
    for k, c in enumerate(CONFIGS, start=1):
        s = T.G.summary(T.G.game_dist(T.G.pmf(U[k], pl["clean"])))
        rows.append(dict(config=str(c), p500=s["p500"], mean=s["mean"], changed=int((U[k] != base).sum())))
    rep["in_sample"] = rows
    for r in sorted(rows, key=lambda r: -r["p500"])[:6]:
        print("  in-sample", r)
    (T.OUT / "confgap_T16.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
