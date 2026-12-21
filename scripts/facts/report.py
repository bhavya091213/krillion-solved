"""Compact tables from measure_<tag>.json / prompts_<tag>.jsonl and the half -> full table extrapolation.

    python scripts/facts/report.py all s95  -> data/experiments/facts/report.json (stdout: compact lines)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "data" / "experiments" / "facts"
PTS = np.array([10, 15, 30, 60, 85, 100])


def recs(tag: str) -> dict[int, dict]:
    return {r["idx"]: r for r in map(json.loads, (OUT / f"prompts_{tag}.jsonl").open(encoding="utf-8"))}


def stats(rs: list[dict], key: str) -> tuple[float, float, float]:
    t = np.array([r["sim"][key] for r in rs])
    return float((t >= 0).mean()), float(np.where(t >= 0, PTS[np.clip(t, 0, 5)], 0).mean()), \
        float(sum(sum(r["rec_tiers"][3:]) for r in rs) / max(1, sum(sum(r["ans_tiers"][3:]) for r in rs)))


def main() -> None:
    full, half = sys.argv[1], sys.argv[2]
    mf, mh = (json.loads((OUT / f"measure_{t}.json").read_text()) for t in (full, half))
    a, b = recs(full), recs(half)
    common = [i for i in a if a[i].get("resolved") and b.get(i, {}).get("resolved") and a[i]["pattern"] != "z_class"]
    rep = {"frac_full": mf["frac"], "frac_half": mh["frac"], "n_common": len(common)}
    for k in ("popular", "mid", "obscure"):
        sf, sh = stats([a[i] for i in common], k), stats([b[i] for i in common], k)
        # recall of rare+ grows like frac^e; extrapolate to frac = 1
        e = math.log(max(sf[2], 1e-9) / max(sh[2], 1e-9)) / math.log(mf["frac"] / mh["frac"])
        rep[k] = {"half": sh, "full": sf, "exponent": e, "recall_rare_plus_at_1": sf[2] / mf["frac"] ** e}
    # coverage growth: resolved fact queries
    nf = sum(1 for r in a.values() if r.get("resolved") and r["pattern"] != "z_class")
    nh = sum(1 for r in b.values() if r.get("resolved") and r["pattern"] != "z_class")
    rep["resolved_facts"] = {"half": nh, "full": nf, "queries": sum(1 for r in a.values() if r["query"]
                                                                     and r["pattern"] != "z_class")}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep))
    for p, bl in mf["by_pattern"].items():
        if not bl.get("n"):
            print(p, "n=0")
            continue
        o, m, me = bl["obscure"], bl["mid"], bl["model16"]
        print(f"{p}: n={bl['n']} q={mf['by_pattern_any'][p]['n_query']} terms={bl['median_terms']:.0f} "
              f"prec={bl['precision_macro']:.2f} recR+={bl['recall_rare_plus']:.2f} "
              f"mix(c/r/d)={sum(bl['accepted_tier_mix'][:3]):.2f}/{bl['accepted_tier_mix'][3]:.2f}/"
              f"{bl['accepted_tier_mix'][4]:.2f} | model {me['any']:.2f}/{me['pts']:.1f} | "
              f"pop {bl['popular']['any']:.2f}/{bl['popular']['pts']:.1f} mid {m['any']:.2f}/{m['pts']:.1f} "
              f"obs {o['any']:.2f}/{o['pts']:.1f} | m6+e10(obs) {o['model6_then_engine10_pts']:.1f} | "
              f"empty n={bl['model_empty']['n']} obs {bl['model_empty']['obscure']['pts']:.1f} "
              f"mid {bl['model_empty']['mid']['pts']:.1f}")


if __name__ == "__main__":
    main()
