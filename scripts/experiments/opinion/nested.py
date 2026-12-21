"""Step 5 proxy: dev has no "overrated / underrated" prompts, so test the measurable analogue. For pairs of dev
prompts where a narrow popularity-, canon- or prestige-defined class sits inside a broad class, do the narrow
list's answers sit at the high-pageview end of the broad list?

    python scripts/experiments/opinion/nested.py  -> data/experiments/opinion/nested.json
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import rankdata

import load as L

PAIRS = [  # (narrow, broad) prompt texts without "Name "
    ("a top-25 anime (by MyAnimeList popularity)", "any anime (listed on MAL)"),
    ("a YouTuber with more than 100 million subscribers", "a YouTuber with more than 10 million subscribers"),
    ("someone with over 100 million Instagram followers", "someone with over 10 million Instagram followers"),
    ("a language with more than 50 million total speakers", "a language with more than 10 million total speakers"),
    ("a classic French dish", "a French or British food"),
    ("a movie that won the Best Picture Oscar", "a Hollywood director"),  # control: unrelated classes
]


def find(rows, text):
    return [r for r in rows if r["text"].lower() == ("name " + text).lower()]


def main() -> None:
    rows = L.load()["rows"]
    out = []
    for narrow, broad in PAIRS:
        N, B = find(rows, narrow), find(rows, broad)
        if not N or not B:
            out.append(dict(narrow=narrow, broad=broad, missing=True))
            continue
        n, b = N[0], B[0]
        nset = {L.norm(a) for a in n["answers"]}
        v = b["pv"][:, 1]
        pct = (rankdata(v) - 0.5) / len(v)
        inn = np.array([L.norm(a) in nset for a in b["answers"]])
        tb = b["tiers"]
        out.append(dict(
            narrow=narrow, broad=broad, n_narrow=len(n["answers"]), n_broad=len(b["answers"]),
            overlap=int(inn.sum()),
            pct_in_narrow=round(float(pct[inn].mean()), 3) if inn.any() else None,
            pct_broad_only=round(float(pct[~inn].mean()), 3),
            med_logv_in=round(float(np.median(v[inn])), 2) if inn.any() else None,
            med_logv_only=round(float(np.median(v[~inn])), 2),
            broad_tier_common_in=round(float(np.mean(tb[inn] <= 2)), 3) if inn.any() else None,
            broad_tier_common_only=round(float(np.mean(tb[~inn] <= 2)), 3),
            broad_deep_plus_in=round(float(np.mean(tb[inn] >= 4)), 3) if inn.any() else None,
            broad_deep_plus_only=round(float(np.mean(tb[~inn] >= 4)), 3)))
    (L.OUT / "nested.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for o in out:
        print(json.dumps(o, ensure_ascii=False))


if __name__ == "__main__":
    main()
