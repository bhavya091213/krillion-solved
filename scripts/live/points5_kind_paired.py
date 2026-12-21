"""Paired per-prompt comparison of two points5 OOF variants (same prompts, 16 tries), bootstrap over prompts.

Per prompt and variant (sequence = the evaluation DP's 16-try order, as points5_eval.outcomes):
  real    realised round points (0 if no accepted try; else 10/15/30/60/85/100 by raw tier of the first accepted try)
  exp     the model's own expected round points of that sequence (sum_k prod_{j<k}(1-a_j) * E[points | row k])
  acc     1 if any of the 16 tries is accepted
  n16     accepted tries among the 16 (a smoother, label-only read of the ranking)
  tier    raw tier of the first accepted try (only prompts accepted under BOTH variants)

    python scripts/live/points5_kind_paired.py hardera hardera_kind [more variants vs the first]
      -> data/live/points5/paired_<ref>_<var>.json; sets R (days 101-156), all dev, fwd (oof_*_fwd)
"""

from __future__ import annotations

import json
import sys

import numpy as np

import history as H
import points3_core as P3
import points5_eval as E
import points5_hist as P5

T = 16
B = 2000
PTS = np.r_[0, P3.POINTS]  # raw tier + 1 -> points


def per_prompt(d: dict) -> dict:
    n = len(d["p"])
    real, exp, acc, n16, tier = (np.zeros(n) for _ in range(5))
    for i in range(n):
        s = slice(d["ptr"][i], d["ptr"][i + 1])
        Q = P3.apply_rules(d["P"][s].astype(np.float64), d["rule_ok"][s])
        a = Q[:, 1:].sum(1)
        ev = Q @ E.UPTS
        sq = P3.with_safe(P3.dp_all(a, ev, T)[T - 1], a, 1)[:T]
        t = d["t"][s]
        first = P3.walk(t, sq, T)
        real[i] = PTS[first + 1]
        acc[i] = first >= 0
        tier[i] = first
        n16[i] = float((t[sq] >= 0).sum())
        surv = np.r_[1.0, np.cumprod(1 - a[sq])[:-1]]
        exp[i] = float((surv * ev[sq]).sum())
    return dict(real=real, exp=exp, acc=acc, n16=n16, tier=tier)


def boot(x: np.ndarray, rng) -> dict:
    if len(x) == 0:
        return dict(n=0)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=int(len(x)), d=float(x.mean()), lo=float(lo), hi=float(hi), p_le0=float((bs <= 0).mean()))


def compare(ra: dict, rb: dict, idx: np.ndarray) -> dict:
    rng = np.random.default_rng(13)
    out = {}
    for k in ("real", "exp", "acc", "n16"):
        out[k] = dict(ref=float(ra[k][idx].mean()), var=float(rb[k][idx].mean()), **boot(rb[k][idx] - ra[k][idx], rng))
    both = idx[(ra["acc"][idx] > 0) & (rb["acc"][idx] > 0)]
    out["tier"] = dict(ref=float(ra["tier"][both].mean()), var=float(rb["tier"][both].mean()),
                       **boot(rb["tier"][both] - ra["tier"][both], rng))
    return out


def run(ref: str, var: str, pack) -> dict:
    res = {}
    for suffix, pools in (("", ("R", "all")), ("_fwd", ("all",))):
        da, db = E.load(ref + suffix), E.load(var + suffix)
        assert np.array_equal(da["p"], db["p"])
        ra, rb = per_prompt(da), per_prompt(db)
        pk = E.pools(pack, da["p"])
        for pool in pools:
            name = "fwd" if suffix else pool
            res[name] = compare(ra, rb, np.flatnonzero(pk["masks"][pool]))
    return res


def main() -> None:
    pack = H.load()
    ref, vars_ = sys.argv[1], sys.argv[2:]
    for v in vars_:
        res = run(ref, v, pack)
        (P5.OUT / f"paired_{ref}_{v}.json").write_text(json.dumps(res, indent=1), "utf-8")
        for s, r in res.items():
            print(f"{v} vs {ref} [{s}, n={r['real']['n']}] " + " | ".join(
                f"{k} {r[k]['ref']:.3f}->{r[k]['var']:.3f} d {r[k]['d']:+.3f} [{r[k]['lo']:+.3f},{r[k]['hi']:+.3f}]"
                for k in ("real", "exp", "acc", "n16", "tier")), flush=True)


if __name__ == "__main__":
    main()
