"""Per-prompt outcome of the final points2 policy (rules + safe last try at 6+ tries) on its 300 eval prompts.

Re-runs points2_eval's simulation (read-only import, nothing in scripts/live is changed) and stores the
tier reached at 1 / 3 / 6 tries per prompt id (-1 = nothing accepted).

    python scripts/experiments/opinion/policy_tiers.py  -> data/experiments/opinion/points2_tiers.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(r"D:\Dev\krillion-solved")
OUT = ROOT / "data" / "experiments" / "opinion"
sys.path.insert(0, str(ROOT / "scripts" / "live"))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    os.chdir(ROOT)
    import points2_eval as E

    c = E.Ctx()
    a, e = E.ae_variants(c)["base"]
    tiers = E.run(c, a, e, rules=True, fallback=1, fb_min=6)
    ids = [c.pack["ids"][p] for p in c.prompts]
    res = {pid: {str(t): int(tiers[t][i]) for t in E.TRIES} for i, pid in enumerate(ids)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "points2_tiers.json").write_text(json.dumps(res), encoding="utf-8")
    summ = E.summarise(tiers, None)
    print(len(res), "prompts", {k: round(v, 3) for k, v in summ.items()})


if __name__ == "__main__":
    main()
