"""Compare typed, chat-model and solver guesses for one played day with its reveal.

    python scripts/live/score_day.py 157
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

LIVE = Path(__file__).resolve().parents[2] / "data" / "live"


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load(name: str):
    path = LIVE / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main(day: str) -> int:
    reveal = load(f"day-{day}.reveal.json")
    typed = load(f"day-{day}.typed.json") or []
    arms = {"chat": load(f"day-{day}.chat.json") or {}, "solver": load(f"day-{day}.guesses.json") or {}}
    for index, rnd in enumerate(reveal["rounds"]):
        key = f"p{index + 1}"
        tiers = {}
        for a in rnd["answers"]:
            tiers[norm(a["answer"])] = a["tier"]
            if a.get("displayAnswer"):
                tiers.setdefault(norm(a["displayAnswer"]), a["tier"])
        gems = [a.get("displayAnswer") or a["answer"] for a in rnd["answers"] if a["tier"] == "krillion"]
        print(f"\n{key} {rnd.get('text', '')}  ({len(rnd['answers'])} accepted)  KRILLION: {gems}")
        for t in typed:
            if t["round"] in (key, rnd.get("round")):
                print(f"   typed: {t['answer']} -> {tiers.get(norm(t['answer']), 'NOT ACCEPTED')}")
        for arm, guesses in arms.items():
            row = guesses.get(key) or guesses.get(rnd.get("round")) or []
            marks = [f"{g} [{tiers.get(norm(g), '-')}]" for g in row[:8]]
            hit = next((i + 1 for i, g in enumerate(row) if tiers.get(norm(g)) == "krillion"), None)
            print(f"   {arm:6s} krillion at rank {hit}: " + "; ".join(marks))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
