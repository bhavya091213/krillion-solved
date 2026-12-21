"""Tables from data/experiments/wordrules/eval.json (markdown on stdout, summary json next to it).

    python scripts/experiments/wordrules/report.py [eval.json]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(r"D:\Dev\krillion-solved\data\experiments\wordrules")
ZNAMES = ["zipf 0", "<1.5", "1.5-2.5", "2.5-3.5", "3.5-4.5", ">=4.5"]


def table(rows: dict, ids: list, base: str = "points2") -> tuple[list[str], dict]:
    names = [n for n in rows[ids[0]]["res"]["6"]]
    names += sorted({n for i in ids for n in rows[i]["res"]["6"]} - set(names))
    lines = ["| order | n | 1 try | 3 tries | 6 tries | x7 (6) | none | deep+ | rare | common | d6 vs points2 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for nm in names:
        have = [i for i in ids if nm in rows[i]["res"]["6"]]
        if not have:
            continue
        pts = {t: np.array([rows[i]["res"][t][nm][0] for i in have], float) for t in ("1", "3", "6")}
        g6 = np.array([rows[i]["res"]["6"][nm][1] for i in have])
        b6 = np.array([rows[i]["res"]["6"][base][0] for i in have], float)
        d = pts["6"] - b6
        ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        s = dict(n=len(have), p1=pts["1"].mean(), p3=pts["3"].mean(), p6=pts["6"].mean(),
                 none=np.mean(g6 == 0), deep=np.mean(g6 >= 3), rare=np.mean(g6 == 2), common=np.mean(g6 == 1),
                 d6=d.mean(), ci=ci)
        summ[nm] = s
        lines.append(f"| {nm} | {s['n']} | {s['p1']:.1f} | {s['p3']:.1f} | {s['p6']:.1f} | {7 * s['p6']:.0f} | "
                     f"{100 * s['none']:.0f}% | {100 * s['deep']:.0f}% | {100 * s['rare']:.0f}% | "
                     f"{100 * s['common']:.0f}% | {s['d6']:+.1f} (+-{s['ci']:.1f}) |")
    return lines, summ


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "eval.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    ids = sorted(rows)
    print(f"## All rule prompts ({len(ids)})\n")
    lines, overall = table(rows, ids)
    print("\n".join(lines))
    by_kind = defaultdict(list)
    for i in ids:
        for k in rows[i]["kinds"]:
            by_kind[k].append(i)
    print("\n## By rule kind (6 tries: points2 / hist+rules / union+rules / union deep-first; none, deep+)\n")
    print("| kind | n | points2 | hist+rules | union+rules | union deep-first | none p2 -> union | deep+ p2 -> union |")
    print("|---|---|---|---|---|---|---|---|")
    kinds = {}
    for k, kid in sorted(by_kind.items(), key=lambda kv: -len(kv[1])):
        _, s = table(rows, kid)
        kinds[k] = s
        g = lambda nm, f="p6": s.get(nm, {}).get(f, float("nan"))
        print(f"| {k} | {len(kid)} | {g('points2'):.1f} | {g('hist+rules'):.1f} | {g('union+rules'):.1f} | "
              f"{g('union+rules deep-first'):.1f} | {100 * g('points2', 'none'):.0f}% -> {100 * g('union+rules', 'none'):.0f}% | "
              f"{100 * g('points2', 'deep'):.0f}% -> {100 * g('union+rules', 'deep'):.0f}% |")
    land = defaultdict(lambda: np.zeros(8))
    for i in ids:
        for key, c in rows[i]["land"].items():
            land[key] += np.array(c)
    print("\n## Strings outside the history candidates: where accepted ones land\n")
    print("| source | zipf | strings | accepted | of accepted: common | rare | deep | Krillion |")
    print("|---|---|---|---|---|---|---|---|")
    for key in sorted(land, key=lambda k: (k.split("|")[0], int(k.split("|")[1]))):
        c = land[key]
        src, b = key.split("|")
        acc = max(c[1], 1)
        print(f"| {src} | {ZNAMES[int(b)]} | {int(c[0])} | {int(c[1])} ({100 * c[1] / max(c[0], 1):.2f}%) | "
              f"{100 * c[2:5].sum() / acc:.0f}% | {100 * c[5] / acc:.0f}% | {100 * c[6] / acc:.0f}% | {100 * c[7] / acc:.0f}% |")
    misc = dict(n=len(ids), unique_texts=None,
                hist_rule_pass=float(np.mean([rows[i]["hist_rule_pass"] for i in ids])),
                truth_in_hist=float(np.mean([rows[i]["truth_in_hist"] for i in ids])),
                truth_in_union=float(np.mean([rows[i]["truth_in_union"] for i in ids])),
                n_unknown=float(np.mean([rows[i]["n_unknown"] for i in ids])))
    print(f"\nmean share of points2 history candidates passing the hard rules {misc['hist_rule_pass']:.3f}; "
          f"accepted strings among candidates: history {misc['truth_in_hist']:.0f}, union {misc['truth_in_union']:.0f}; "
          f"extra strings per prompt {misc['n_unknown']:.0f}")
    (path.parent / (path.stem + "_summary.json")).write_text(
        json.dumps(dict(overall=overall, kinds=kinds, land={k: v.tolist() for k, v in land.items()}, misc=misc),
                   indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
