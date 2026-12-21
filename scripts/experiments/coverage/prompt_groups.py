"""Point 4: pool coverage per prompt group (cov_common.prompt_group), prompt-macro averages,
and the two largest heuristic miss classes per group. Run after coverage.py and classify.py.
Writes data/experiments/coverage/groups.json.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from cov_common import OUT, dev_prompts, prompt_group


def main() -> None:
    prompts = {p["id"]: p for p in dev_prompts()}
    levels = {}
    with open(OUT / "levels.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            levels[r["id"]] = np.array(r["levels"])
    stats = defaultdict(lambda: defaultdict(list))
    for pid, p in prompts.items():
        g = prompt_group(p["text"])
        t = np.array(p["tiers"])
        lv = levels[pid]
        for name, sel in (("krillion", t == 5), ("deepcut", t == 4), ("rare", t == 3), ("all", t >= 0)):
            if sel.any():
                stats[g][name + "_exact"].append(float((lv[sel] == 1).mean()))
                stats[g][name + "_norm"].append(float(((lv[sel] >= 1) & (lv[sel] <= 3)).mean()))
                stats[g][name + "_en"].append(float((lv[sel] >= 1).mean()))
        stats[g]["n"].append(1)
    cls = defaultdict(Counter)
    with open(OUT / "misses_classified.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["tier"] in (4, 5):  # deepcut + krillion misses, weighted per prompt below
                cls[(r["group"], r["id"])][r["cls"]] += 1
    gcls = defaultdict(Counter)
    for (g, _), c in cls.items():
        tot = sum(c.values())
        for k, v in c.items():
            gcls[g][k] += v / tot
    res = {}
    for g, s in sorted(stats.items(), key=lambda kv: np.mean(kv[1]["krillion_exact"])):
        row = {"n_prompts": len(s["n"])}
        for k, v in s.items():
            if k != "n":
                row[k] = float(np.mean(v))
        tot = sum(gcls[g].values())
        row["top_miss_classes"] = {k: v / tot for k, v in gcls[g].most_common(3)}
        res[g] = row
        print(f"{g:28s} n={row['n_prompts']:4d} K {row['krillion_exact']:.2f}/{row['krillion_norm']:.2f}/"
              f"{row['krillion_en']:.2f}  D {row['deepcut_exact']:.2f}/{row['deepcut_norm']:.2f}/{row['deepcut_en']:.2f}"
              f"  R {row['rare_exact']:.2f}/{row['rare_norm']:.2f}  all {row['all_exact']:.2f}/{row['all_en']:.2f}  "
              + "; ".join(f"{k[:28]} {v:.0%}" for k, v in row["top_miss_classes"].items()))
    (OUT / "groups.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
