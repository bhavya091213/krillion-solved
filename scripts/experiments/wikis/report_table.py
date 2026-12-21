"""Print markdown tables from data/experiments/wikis/results.json (or a given results file).
Run: .venv/Scripts/python.exe scripts/experiments/wikis/report_table.py [results.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_common import OUT  # noqa: E402


def pp(x: float) -> str:
    return f"{x * 100:.2f}"


def main() -> None:
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "results.json"
    res = json.loads(f.read_text(encoding="utf-8"))
    b = res.pop("baseline")
    print("baseline exact / norm (micro, macro):")
    for t in ("krillion", "deepcut", "rare"):
        print(f"  {t}: {pp(b['exact'][t]['micro'])}/{pp(b['exact'][t]['macro'])}  "
              f"{pp(b['norm'][t]['micro'])}/{pp(b['norm'][t]['macro'])}")
    print("\n| source | titles | new terms (plausible) | Krillion +n (aw / pa pp) | deep cut +n (aw / pa pp) "
          "| rare +n (aw / pa pp) | exact-only K / D / R | gained per M new (plausible) | groups gaining most |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = sorted(res.items(), key=lambda kv: (kv[0].startswith("UNION"), -kv[1]["per_M_new"]))
    for s, r in rows:
        n, x = r["gain_norm"], r["gain_exact"]
        cells = [f"{n[t]['answers']:,} ({pp(n[t]['micro'])} / {pp(n[t]['macro'])})" for t in ("krillion", "deepcut", "rare")]
        exo = " / ".join(f"{x[t]['answers']:,}" for t in ("krillion", "deepcut", "rare"))
        grp = "; ".join(f"{g['group']} +{g['pp']}" for g in r["groups"][:3])
        print(f"| {s} | {r['titles']:,} | {r['new_terms']:,} ({r['new_plausible']:,}) | " + " | ".join(cells)
              + f" | {exo} | {r['per_M_new']:,.0f} ({r['per_M_new_plausible']:,.0f}) | {grp} |")


if __name__ == "__main__":
    main()
