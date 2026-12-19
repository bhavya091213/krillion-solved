"""Summarise the scraped reveals: sizes, tiers, Krillions per prompt, repeats.

Reads data/reveals/<source>/*.json and prints counts only (no answer text
beyond a few prompt titles). Run: python scripts/audit.py
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from common import ROOT

REVEALS_DIR = ROOT / "data" / "reveals"
GEM_TIER = "krillion"
SAMPLE_REPEATS = 8


@dataclass(frozen=True)
class Prompt:
    source: str
    game: int
    round: int
    text: str
    tiers: tuple[str, ...]
    scores: tuple[tuple[str, int], ...]
    quips_by_tier: tuple[tuple[str, int], ...]
    answer_keys: frozenset[str]


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_prompts(source_dir: Path) -> list[Prompt]:
    prompts = []
    for path in sorted(source_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            rounds = record["reveal"]["rounds"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"  unreadable {path.name}: {type(exc).__name__}", file=sys.stderr)
            continue
        for entry in rounds:
            answers = entry.get("answers", [])
            tiers = tuple(a.get("tier", "?") for a in answers)
            scores = Counter((a.get("tier", "?"), a.get("score")) for a in answers)
            quips = Counter(a.get("tier", "?") for a in answers if a.get("quip"))
            keys = frozenset(key for a in answers for key in a)
            prompts.append(
                Prompt(
                    source=record["source"],
                    game=record["game"],
                    round=entry.get("round", -1),
                    text=entry.get("text", ""),
                    tiers=tiers,
                    scores=tuple(sorted(scores, key=str)),
                    quips_by_tier=tuple(sorted(quips.items())),
                    answer_keys=keys,
                )
            )
    return prompts


def quantiles(values: list[int]) -> str:
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    return (
        f"min {ordered[0]}, p10 {pick(0.1)}, median {pick(0.5)}, "
        f"p90 {pick(0.9)}, max {ordered[-1]}, mean {statistics.mean(ordered):.0f}"
    )


def report_source(name: str, prompts: list[Prompt]) -> None:
    games = {p.game for p in prompts}
    print(f"\n== {name}: {len(games)} games, {len(prompts)} prompts ==")
    print("answers per prompt:", quantiles([len(p.tiers) for p in prompts]))

    tier_counts = Counter(t for p in prompts for t in p.tiers)
    total = sum(tier_counts.values())
    print(f"answers in total: {total}")
    for tier, count in tier_counts.most_common():
        print(f"  {tier:10s} {count:9d}  {100 * count / total:5.1f}%")

    print("tier -> score values:", sorted({pair for p in prompts for pair in p.scores}, key=str))

    gems = Counter(min(p.tiers.count(GEM_TIER), 6) for p in prompts)
    print("Krillions per prompt (6 = six or more):", dict(sorted(gems.items())))
    gem_counts = [p.tiers.count(GEM_TIER) for p in prompts]
    print("Krillions per prompt:", quantiles(gem_counts))
    chance = statistics.mean(
        p.tiers.count(GEM_TIER) / len(p.tiers) for p in prompts if p.tiers
    )
    print(f"chance of a random accepted answer being a Krillion: {100 * chance:.2f}%")

    quips = Counter()
    for p in prompts:
        quips.update(dict(p.quips_by_tier))
    print("answers carrying a quip, by tier:")
    for tier, count in tier_counts.most_common():
        print(f"  {tier:10s} {quips.get(tier, 0):8d} of {count} ({100 * quips.get(tier, 0) / count:.1f}%)")
    print("answer fields seen:", sorted(set().union(*(p.answer_keys for p in prompts))))


def report_repeats(by_source: dict[str, list[Prompt]]) -> None:
    print("\n== prompt repeats (same text after lower-casing and stripping punctuation) ==")
    seen = {name: Counter(normalise(p.text) for p in prompts) for name, prompts in by_source.items()}
    for name, counts in seen.items():
        repeated = {text: n for text, n in counts.items() if n > 1}
        print(f"{name}: {len(counts)} distinct prompt texts; {len(repeated)} appear more than once")
        for text, n in list(sorted(repeated.items(), key=lambda kv: -kv[1]))[:SAMPLE_REPEATS]:
            print(f"    x{n}  {text}")
    names = list(seen)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = set(seen[first]) & set(seen[second])
            print(f"shared between {first} and {second}: {len(shared)} prompt texts")
            for text in sorted(shared)[:SAMPLE_REPEATS]:
                print(f"    {text}")


def main() -> int:
    if not REVEALS_DIR.is_dir():
        print(f"No reveals found under {REVEALS_DIR}. Run scripts/scrape.py first.", file=sys.stderr)
        return 1
    by_source = {d.name: load_prompts(d) for d in sorted(REVEALS_DIR.iterdir()) if d.is_dir()}
    by_source = {name: prompts for name, prompts in by_source.items() if prompts}
    if not by_source:
        print("No readable reveal files.", file=sys.stderr)
        return 1
    for name, prompts in by_source.items():
        report_source(name, prompts)
    report_repeats(by_source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
