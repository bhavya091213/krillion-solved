"""Turn the scraped reveals into one compact dataset plus a fixed split.

Writes, under data/dataset/:
  prompts.jsonl  one prompt per line: id, source, game, round, text,
                 answers (strings) and tiers (indexes into TIERS).
                 Quips are left out on purpose: they give the Krillion away.
  split.json     which prompt ids are development and which are the locked
                 test set, and the 5 cross-validation folds of development.

Locked test = the newest archive days plus a seeded sample of unlimited
games. Prompts with no Krillion cannot be scored and are listed separately.

Run: python scripts/build_dataset.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from common import ROOT

REVEALS_DIR = ROOT / "data" / "reveals"
DATASET_DIR = ROOT / "data" / "dataset"
PROMPTS_PATH = DATASET_DIR / "prompts.jsonl"
SPLIT_PATH = DATASET_DIR / "split.json"
# Committed, so the locked test games never change when more games are scraped.
FROZEN_TEST_PATH = ROOT / "splits" / "test_games.json"

TIERS = ("plankton", "tooclever", "schooler", "rare", "deepcut", "krillion")
GEM = TIERS.index("krillion")
SPLIT_SEED = 20261219
TEST_ARCHIVE_DAYS = 30
TEST_UNLIMITED_GAMES = 15
FOLDS = 5


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def read_prompts(path: Path) -> list[dict]:
    record = json.loads(path.read_text(encoding="utf-8"))
    source, game = record["source"], int(record["game"])
    prompts = []
    for entry in record["reveal"]["rounds"]:
        answers, tiers = [], []
        for item in entry["answers"]:
            tier = item["tier"]
            if tier not in TIERS:
                raise ValueError(f"{path.name}: unknown tier {tier!r}")
            answers.append(str(item["answer"]))
            tiers.append(TIERS.index(tier))
        round_number = str(entry["round"])
        prompt_id = f"{source}-{game:03d}-{round_number}"
        # The site lists the Krillion first; shuffle so order can never leak it.
        order = list(range(len(answers)))
        random.Random(f"{SPLIT_SEED}:{prompt_id}").shuffle(order)
        answers = [answers[i] for i in order]
        tiers = [tiers[i] for i in order]
        prompts.append(
            {
                "id": prompt_id,
                "source": source,
                "game": game,
                "round": round_number,
                "text": entry["text"],
                "answers": answers,
                "tiers": tiers,
            }
        )
    return prompts


def load_all() -> list[dict]:
    prompts = []
    for path in sorted(REVEALS_DIR.glob("*/*.json")):
        try:
            prompts.extend(read_prompts(path))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"Could not read {path}: {type(exc).__name__}: {exc}") from exc
    return prompts


def choose_test_games(prompts: list[dict]) -> set[tuple[str, int]]:
    """The frozen test games; chosen once, then always read back from the repo."""
    if FROZEN_TEST_PATH.exists():
        frozen = json.loads(FROZEN_TEST_PATH.read_text(encoding="utf-8"))
        return {(str(source), int(game)) for source, game in frozen["test_games"]}
    archive = sorted({p["game"] for p in prompts if p["source"] == "archive"})
    unlimited = sorted({p["game"] for p in prompts if p["source"] == "unlimited"})
    rng = random.Random(SPLIT_SEED)
    picked = rng.sample(unlimited, min(TEST_UNLIMITED_GAMES, len(unlimited)))
    newest = archive[-TEST_ARCHIVE_DAYS:]
    chosen = {("archive", g) for g in newest} | {("unlimited", g) for g in picked}
    FROZEN_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    frozen = {"seed": SPLIT_SEED, "test_games": sorted([s, g] for s, g in chosen)}
    write_atomic(FROZEN_TEST_PATH, json.dumps(frozen, indent=1) + "\n")
    return chosen


def fold_groups(dev: list[dict]) -> list[list[dict]]:
    """Prompts that must share a fold: same game, or same prompt text."""
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for p in dev:
        game_key = f"game:{p['source']}:{p['game']}"
        text = normalise(p["text"])
        if text:
            parent[find(game_key)] = find(f"text:{text}")
        else:
            find(game_key)
    groups: dict[str, list[dict]] = {}
    for p in dev:
        groups.setdefault(find(f"game:{p['source']}:{p['game']}"), []).append(p)
    return [groups[key] for key in sorted(groups)]


def make_split(prompts: list[dict]) -> dict:
    test_games = choose_test_games(prompts)
    scorable = [p for p in prompts if GEM in p["tiers"]]
    no_gem = sorted(p["id"] for p in prompts if GEM not in p["tiers"])

    test = [p for p in scorable if (p["source"], p["game"]) in test_games]
    test_texts = {normalise(p["text"]) for p in test} - {""}
    dev_all = [p for p in scorable if (p["source"], p["game"]) not in test_games]
    dev = [p for p in dev_all if normalise(p["text"]) not in test_texts]
    dropped = sorted(p["id"] for p in dev_all if normalise(p["text"]) in test_texts)

    groups = fold_groups(dev)
    random.Random(SPLIT_SEED + 1).shuffle(groups)
    folds = [[] for _ in range(FOLDS)]
    for i, group in enumerate(groups):
        folds[i % FOLDS].extend(p["id"] for p in group)

    return {
        "seed": SPLIT_SEED,
        "tiers": list(TIERS),
        "test_games": sorted([source, game] for source, game in test_games),
        "test": sorted(p["id"] for p in test),
        "dev_folds": [sorted(fold) for fold in folds],
        "no_krillion": no_gem,
        "dropped_from_dev_same_text_as_test": dropped,
    }


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def main() -> int:
    if not REVEALS_DIR.is_dir():
        print(f"No reveals under {REVEALS_DIR}. Run scripts/scrape.py first.", file=sys.stderr)
        return 1
    prompts = load_all()
    if not prompts:
        print("No prompts found.", file=sys.stderr)
        return 1
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids):
        print("Duplicate prompt ids; refusing to write.", file=sys.stderr)
        return 1
    split = make_split(prompts)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(p, ensure_ascii=False, separators=(",", ":")) for p in prompts)
    write_atomic(PROMPTS_PATH, "\n".join(lines) + "\n")
    write_atomic(SPLIT_PATH, json.dumps(split, indent=1))

    dev_count = sum(len(fold) for fold in split["dev_folds"])
    print(f"{len(prompts)} prompts, {sum(len(p['answers']) for p in prompts)} answers")
    print(f"development: {dev_count} prompts in {FOLDS} folds {[len(f) for f in split['dev_folds']]}")
    print(f"locked test: {len(split['test'])} prompts from {len(split['test_games'])} games")
    print(f"no Krillion (not scored): {len(split['no_krillion'])}")
    print(f"dropped from development (same text as a test prompt): {len(split['dropped_from_dev_same_text_as_test'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
