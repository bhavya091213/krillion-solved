"""Parse every dev prompt text (never the locked test ids) and write the parse table.

    python scripts/experiments/prompt_types/run_parse.py [--show CATEGORY|all] [--sample N --seed S]
    -> data/experiments/prompt_types/parsed.jsonl (id, text, thing, rules, category, executable)

Only prompt texts are read for parsing; answers and tiers are never inputs to the parser.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prompt_parser import parse  # noqa: E402

OUT = ROOT / "data" / "experiments" / "prompt_types"


def dev_prompts() -> list[dict]:
    split = json.loads((ROOT / "data" / "dataset" / "split.json").read_text(encoding="utf-8"))
    dev = {i for fold in split["dev_folds"] for i in fold}
    test = set(split["test"])
    rows = []
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            if r["id"] in dev and r["id"] not in test:
                rows.append({"id": r["id"], "text": r["text"]})
    return rows


def short(rule: dict) -> str:
    s = f"{rule['type']}={rule['arg']}"
    return s + "*" if rule.get("scope") == "paren" else s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = dev_prompts()
    parsed = [{"id": r["id"]} | parse(r["text"]) for r in rows]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "parsed.jsonl").open("w", encoding="utf-8") as h:
        for p in parsed:
            h.write(json.dumps(p, ensure_ascii=False) + "\n")
    cats = collections.Counter(p["category"] for p in parsed)
    print(len(parsed), "dev prompts;", dict(cats.most_common()))
    show = [p for p in parsed if args.show in ("all", p["category"])]
    if args.sample:
        show = random.Random(args.seed).sample(parsed, args.sample)
    for p in show:
        rules = "; ".join(short(r) for r in p["rules"] if r["type"] not in ("exclude", "include"))
        line = f"{p['category'][:5]:5s} | {p['thing'][:28]:28s} | {rules[:90]} | {p['text'][5:]}"
        sys.stdout.buffer.write((line + "\n").encode("utf-8", "replace"))


if __name__ == "__main__":
    main()
