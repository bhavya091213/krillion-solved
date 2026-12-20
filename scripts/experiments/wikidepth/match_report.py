"""Match rate by tier on DEVELOPMENT prompts only: old exact-title matching vs wikidepth fuzzy scan."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
OUT = ROOT / "data" / "experiments" / "wikidepth"
TIERS = ["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"]


def main() -> int:
    split = json.loads((ROOT / "data" / "dataset" / "split.json").read_text(encoding="utf-8"))
    dev = {i for fold in split["dev_folds"] for i in fold}
    tiers = []
    is_dev = []
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            tiers += row["tiers"]
            is_dev += [row["id"] in dev] * len(row["tiers"])
    tiers, is_dev = np.array(tiers), np.array(is_dev)
    old = np.load(OUT / "block_old.npy", mmap_mode="r")[:, 0]
    new_cols = json.loads((OUT / "columns_new.json").read_text(encoding="utf-8"))
    new = np.load(OUT / "block_new.npy", mmap_mode="r")
    new_match = new[:, 0]
    langs = new[:, new_cols.index("wd_langs")]
    mob = new[:, new_cols.index("wd_mobile_share")]
    print(f"{'tier':10s} {'n':>9s} {'old':>6s} {'new':>6s} {'langs>0':>7s} {'med langs|m':>11s} {'med mobile':>10s}")
    for t, name in enumerate(TIERS):
        m = is_dev & (tiers == t)
        nm = m & (new_match == 1)
        print(f"{name:10s} {m.sum():9d} {100 * old[m].mean():6.1f} {100 * new_match[m].mean():6.1f} "
              f"{100 * (langs[m] > 0).mean():7.1f} {np.median(langs[nm]):11.0f} {np.nanmedian(mob[nm]):10.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
