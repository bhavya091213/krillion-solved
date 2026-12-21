"""Kind lookup refit for points6: paired comparison of two points6_replan_eval.py runs (DEV only; locked test,
data/fresh and data/live/day-15* never read). docs/wiki/experiments/points6-facts.md, "Kind lookup refit".

    python scripts/live/points6_kinds_compare.py <base exp dir> <treatment exp dir> [<variant npz name>]
      -> <treatment exp dir>/compare.json

Both directories hold rounds.pkl and replan_eval.npz (built with POINTS6_EXP_DIR, kinds off / on). A prompt with a
fact query in only one arm is scored in the other arm by that arm's points5 path on the same row (its r5 outcome:
p5_fix / p5_ad), so both arms use the same play-time path on every prompt; other prompts take the stored points5
outcome (points6_replan_eval.game). Answers are used only to label outcomes and to bucket prompts by engine
precision (share of returned terms that are accepted answers), never as inputs.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

import config as K
import history as H
import points5_eval as E
import points6_replan_eval as RE

ARMS = (("fix", "dp_fix", "p5_fix"), ("ad", "new_pool", "p5_ad"))


def load(d: Path, npz: str) -> tuple[dict, dict]:
    with (d / "rounds.pkl").open("rb") as h:
        rows = {r["p"]: r for r in pickle.load(h)["rows"]}
    ev = np.load(d / npz)
    return rows, {k: dict(zip(ev["p"].tolist(), ev[k].tolist())) for k in ev.files if k not in ("p", "hand")}


def same_row(a: dict, b: dict) -> bool:
    return (a["r5"]["seq"] == b["r5"]["seq"] and [t[1] for t in a["terms"]] == [t[1] for t in b["terms"]]
            and a["pattern"] == b["pattern"])


def per_prompt(ps: list[int], ra: dict, va: dict, rb: dict, vb: dict, var: str, p5: str) -> tuple[np.ndarray, ...]:
    a = np.array([va[var][p] if p in ra else vb[p5][p] for p in ps], np.int64)
    b = np.array([vb[var][p] if p in rb else va[p5][p] for p in ps], np.int64)
    return a, b


def diff(a: np.ndarray, b: np.ndarray) -> dict:
    d = RE.pts_of(b) - RE.pts_of(a)
    n = len(d)
    return dict(n=n, base=round(float(RE.pts_of(a).mean()), 1) if n else None,
                treat=round(float(RE.pts_of(b).mean()), 1) if n else None,
                d=round(float(d.mean()), 2) if n else None,
                se=round(float(d.std(ddof=1) / np.sqrt(n)), 2) if n > 1 else None,
                acc_base=round(float((a >= 0).mean()), 3) if n else None,
                acc_treat=round(float((b >= 0).mean()), 3) if n else None, changed=int((a != b).sum()))


def precision(r: dict) -> float:
    t = np.asarray(r["term_t_loose"])
    return float((t >= 0).mean()) if len(t) else float("nan")


def main() -> None:
    base, treat = Path(sys.argv[1]), Path(sys.argv[2])
    npz = sys.argv[3] if len(sys.argv) > 3 else "replan_eval.npz"
    ra, va = load(base, "replan_eval.npz")
    rb, vb = load(treat, npz)
    ps = sorted(set(ra) | set(rb))
    new = [p for p in ps if p not in ra]
    gone = [p for p in ps if p not in rb]
    common = [p for p in ps if p in ra and p in rb]
    differ = [p for p in common if not same_row(ra[p], rb[p])]
    res = dict(n_base=len(ra), n_treat=len(rb), newly_queried=len(new), lost=len(gone), common=len(common),
               common_rows_differ=len(differ), differ_texts=[ra[p]["text"][:60] for p in differ][:10],
               new_with_terms=sum(bool(rb[p]["terms"]) for p in new))
    prec = {p: precision(rb[p]) for p in new}
    for mode, var, p5 in ARMS:
        blk = {}
        groups = {"all_query": ps, "newly_queried": new, "others": [p for p in ps if p not in set(new)]}
        for lo, hi, name in ((-1, 0.1, "prec<0.1"), (0.1, 0.3, "prec0.1-0.3"), (0.3, 2, "prec>0.3")):
            groups[name] = [p for p in new if lo <= prec[p] < hi] if lo >= 0 else [p for p in new if prec[p] < hi]
        groups["new_no_terms"] = [p for p in new if not rb[p]["terms"]]
        for g, gp in groups.items():
            blk[g] = diff(*per_prompt(gp, ra, va, rb, vb, var, p5))
        res[mode] = blk
    res["precision_new"] = dict(median=round(float(np.nanmedian(list(prec.values()))), 3) if prec else None,
                                pooled=round(float(sum((np.asarray(rb[p]["term_t_loose"]) >= 0).sum() for p in new) /
                                                   max(1, sum(len(rb[p]["terms"]) for p in new))), 3))
    res["game"] = game(ps, ra, va, rb, vb)
    (treat / "compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def game(ps: list[int], ra: dict, va: dict, rb: dict, vb: dict) -> dict:
    pack = H.load()
    s = np.load(K.ROOT / "data" / "live" / "points5" / "adaptive_hardera" / "points3" / "adaptive" / "sim.npz")
    names = [str(x) for x in s["names"]]
    ti = list(s["tries"]).index(16)
    idx = {int(p): i for i, p in enumerate(s["p"])}
    rj = json.loads((K.ROOT / "data" / "live" / "points5" / "rules_eval.json").read_text(encoding="utf-8"))
    out = {}
    for mode, var, p5 in ARMS:
        b0 = s["tiers"][names.index("fixed" if mode == "fix" else "learned")][ti].copy()
        for row in rj["rows"]:
            b0[idx[row["p"]]] = row["new_16" if mode == "fix" else "new_ad16"]
        a, b = b0.copy(), b0.copy()
        va_, vb_ = per_prompt(ps, ra, va, rb, vb, var, p5)
        for p, x, y in zip(ps, va_, vb_):
            a[idx[p]], b[idx[p]] = x, y
        pk = E.pools(pack, s["p"])
        for pool in ("R", "all"):
            msk = np.flatnonzero(pk["masks"][pool])
            r = E.paired(a[None], b[None], msk, 0)
            out[f"{mode} {pool}"] = r
            print(f"{mode:3s} {pool:3s} n={len(msk)}: P500 {r['ref']['p500'] * 100:.1f} -> {r['var']['p500'] * 100:.1f}"
                  f" ({r['d_p500'] * 100:+.2f} +- {r['d_p500_se'] * 100:.2f}), mean {r['ref']['mean']:.1f} -> "
                  f"{r['var']['mean']:.1f} ({r['d_mean']:+.1f} +- {r['d_mean_se']:.1f}), empty "
                  f"{r['none_ref'] * 100:.1f}% -> {r['none_var'] * 100:.1f}%", flush=True)
    return out


if __name__ == "__main__":
    main()
