"""Demonstration checks for the Wikidata query layer (general knowledge, not game answers).

    .venv\\Scripts\\python.exe scripts\\wikidata\\demo.py [--max-shards N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wd import WD  # noqa: E402

OUT = Path(r"D:\Dev\krillion-solved\data\experiments\wikidata")
SOVEREIGN_STATE, COUNTRY, DOG_BREED, BEATLES, NOLAN, FILM = 3624078, 6256, 39367, 1299, 25191, 11424


def countries_by_continent(wd: WD) -> dict:
    states = wd.instances_of(SOVEREIGN_STATE, transitive=False)
    alive = states[np.isnan(wd.t["P576"].to_numpy(zero_copy_only=False).astype(float)[states])]
    pop = wd.numeric("P1082")
    out = {}
    for mode, first in (("all_continents", False), ("first_continent_only", True)):
        top = wd.top_n_by_group(alive, "P1082", "P30", 5, first_only=first)
        out[mode] = {f"{wd.label(g)} (Q{g})": [f"{wd.labels[r]} {pop[r] / 1e6:.1f}M" for r in rs]
                     for g, rs in sorted(top.items(), key=lambda kv: -len(kv[1]))}
    out["n_states_alive"] = int(len(alive))
    return out


def dog_breeds(wd: WD) -> dict:
    rows = wd.instances_of(DOG_BREED)
    nsl = wd.t["n_sitelinks"].to_numpy()
    rows = rows[np.argsort(-nsl[rows])]
    return {"n": int(len(rows)), "top20_by_sitelinks": [wd.labels[r] for r in rows[:20]]}


def positions(wd: WD) -> dict:
    counts = wd.values_counts("P413")[:20]
    out: dict[str, list] = {}
    for q, n in counts:
        sports = wd.get(q, "P641") or []
        key = ", ".join(wd.label(s) for s in sports[:2]) or "(no sport on the position item)"
        out.setdefault(key, []).append(f"{wd.label(q)} ({n} players)")
    return out


def beatles(wd: WD) -> list:
    rows = wd.rows_where("P463", BEATLES)
    return [wd.labels[r] for r in rows]


def nolan(wd: WD) -> list:
    rows = wd.rows_where("P57", NOLAN)
    films = set(wd.instances_of(FILM).tolist())
    yr = wd.t["P577"].to_pylist()
    rs = sorted((r for r in rows.tolist() if r in films), key=lambda r: yr[r] or 0)
    return [f"{wd.labels[r]} ({yr[r]})" for r in rs][:10]


def class_finder(wd: WD) -> dict:
    phrases = ["country", "dog breed", "playing position", "kitchen utensil", "musical instrument", "fruit"]
    return {p: [(f"Q{q}", lab, n) for q, lab, n in wd.find_class(p, k=3)] for p in phrases}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-shards", type=int, default=None)
    args = ap.parse_args()
    t = time.time()
    wd = WD.load(max_shards=args.max_shards)
    print(f"loaded {wd.t.num_rows:,} items, {wd.aux.num_rows:,} aux, {time.time() - t:.1f}s, "
          f"max QID Q{int(wd.qid.max())}")
    res = {"items": wd.t.num_rows, "aux": wd.aux.num_rows, "max_qid": int(wd.qid.max())}
    for name, fn in [("countries_by_continent", countries_by_continent), ("dog_breeds", dog_breeds),
                     ("positions", positions), ("beatles", beatles), ("nolan", nolan),
                     ("find_class", class_finder)]:
        t = time.time()
        res[name] = fn(wd)
        print(f"\n== {name} ({time.time() - t:.1f}s)")
        val = res[name]
        if isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, dict):
                    print(f"  [{k}]")
                    for k2, v2 in v.items():
                        print(f"    {k2}: {json.dumps(v2, ensure_ascii=True)[:400]}")
                else:
                    print(f"  {k}: {json.dumps(v, ensure_ascii=True)[:600]}")
        else:
            print(f"  {json.dumps(val, ensure_ascii=True)[:1500]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "demo.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
