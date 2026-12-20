"""Univariate probe on DEVELOPMENT prompts only: for each charm column, the mean within-prompt
percentile of Krillions (0.5 = no signal; NaN rows excluded) and the Krillion vs all-answer
coverage of finite values. Usage: python probe.py block[,block...]"""

from __future__ import annotations

import json
import sys

import numpy as np

from charm_common import DATASET, load_block

GEM = 5


def main() -> int:
    split = json.loads((DATASET / "split.json").read_text())
    dev = {i for fold in split["dev_folds"] for i in fold}
    ranges = json.loads((DATASET / "features.json").read_text())["ranges"]
    gems = {}
    with (DATASET / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in dev:
                gems[row["id"]] = np.asarray(row["tiers"]) == GEM
    for name in sys.argv[1].split(","):
        block, cols = load_block(name)
        for j, col in enumerate(cols):
            pcts, cov_g, cov_all = [], [], []
            for pid, g in gems.items():
                s, e = ranges[pid]
                x = np.asarray(block[s:e, j])
                ok = np.isfinite(x)
                cov_all.append(ok.mean())
                cov_g.append(ok[g].mean() if g.any() else np.nan)
                if ok.sum() < 5 or not (g & ok).any():
                    continue
                ordered = np.sort(x[ok])
                v = x[g & ok]
                pcts.extend(((np.searchsorted(ordered, v, "left") + np.searchsorted(ordered, v, "right")) / 2 / ok.sum()).tolist())
            print(f"{name}.{col:24s} gem_pct {np.mean(pcts):.3f} (n={len(pcts):4d})  cover gem {np.nanmean(cov_g):.2f} all {np.mean(cov_all):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
