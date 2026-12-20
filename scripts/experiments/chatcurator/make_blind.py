"""Build a blind sample for the chat-curator experiment.

Writes data/experiments/chatcurator/blind.json (id, text, answers sorted alphabetically;
no tiers, no quips) and key.json (Krillion answers per id). Only score.py reads key.json.
"""
import json
import random
from pathlib import Path

ROOT = Path(r"D:\Dev\krillion-solved")
OUT = ROOT / "data" / "experiments" / "chatcurator"
SEED = 20261220
KRILLION = 5
N_PER_STRATUM = 30
STRATA = {"small": (1, 99), "mid": (100, 250)}


def main() -> None:
    split = json.loads((ROOT / "data" / "dataset" / "split.json").read_text())
    dev = {pid for fold in split["dev_folds"] for pid in fold}
    pools = {name: [] for name in STRATA}
    rows = {}
    with open(ROOT / "data" / "dataset" / "prompts.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] not in dev or KRILLION not in r["tiers"]:
                continue
            n = len(r["answers"])
            for name, (lo, hi) in STRATA.items():
                if lo <= n <= hi:
                    pools[name].append(r["id"])
                    rows[r["id"]] = r
    rng = random.Random(SEED)
    blind, key = [], {}
    for name in STRATA:
        pool = sorted(pools[name])
        chosen = rng.sample(pool, N_PER_STRATUM)
        print(f"{name}: pool {len(pool)}, chosen {len(chosen)}")
        for pid in chosen:
            r = rows[pid]
            blind.append({"id": pid, "stratum": name, "text": r["text"],
                          "answers": sorted(set(r["answers"]), key=str.casefold)})
            key[pid] = [a for a, t in zip(r["answers"], r["tiers"]) if t == KRILLION]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blind.json").write_text(json.dumps(blind, ensure_ascii=False, indent=0), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
    print("total answers in blind:", sum(len(b["answers"]) for b in blind))


if __name__ == "__main__":
    main()
