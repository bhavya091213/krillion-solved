"""Score simple Krillion-picking baselines on the development prompts.

Each baseline ranks a prompt's accepted answers; a prompt counts as a hit
when a Krillion is ranked first (top-1), or within the first 5 or 10.
Baselines that learn anything are fitted by 5-fold cross-validation, so every
prompt is scored by a version that never saw it. The locked test set is
never read here.

Familiarity comes from wordfreq's Zipf scale (0 = unknown, ~7 = "the").

Run: python scripts/baselines.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np
from wordfreq import zipf_frequency

from build_dataset import DATASET_DIR, GEM, PROMPTS_PATH, SPLIT_PATH

ZIPF_CACHE = DATASET_DIR / "zipf.npz"
LANGUAGE = "en"
TIE_BREAK_SEED = 7
TIE_BREAK_REPEATS = 10
TOP_KS = (1, 5, 10)
ZIPF_BIN_EDGES = np.arange(0.0, 7.01, 0.5)
PERCENTILE_BINS = 20
LENGTH_BIN_EDGES = np.array([4, 6, 8, 10, 13, 16, 20, 25, 32])
SIZE_BUCKETS = ((0, 100, "under 100"), (100, 1000, "100-999"), (1000, 10000, "1k-10k"), (10000, 10**9, "over 10k"))
SMOOTHING = 1.0


@dataclass(frozen=True)
class Prompt:
    id: str
    source: str
    answers: tuple[str, ...]
    is_gem: np.ndarray
    zipf: np.ndarray
    percentile: np.ndarray
    length: np.ndarray
    words: np.ndarray


Scorer = Callable[[Prompt], np.ndarray]


def load_rows() -> list[dict]:
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def zipf_for(rows: list[dict]) -> np.ndarray:
    """Zipf frequency of every answer, in file order. Cached: it takes minutes."""
    total = sum(len(row["answers"]) for row in rows)
    hasher = hashlib.sha256()
    for row in rows:
        hasher.update("\n".join(row["answers"]).encode("utf-8"))
        hasher.update(b"\x00")
    digest = hasher.hexdigest()
    if ZIPF_CACHE.exists():
        with np.load(ZIPF_CACHE) as cached:
            if str(cached["digest"]) == digest:
                return cached["values"]
    print(f"computing familiarity for {total} answers (cached afterwards)...", flush=True)
    known: dict[str, float] = {}
    values = np.empty(total, dtype=np.float32)
    position = 0
    for row in rows:
        for answer in row["answers"]:
            key = answer.lower()
            if key not in known:
                known[key] = zipf_frequency(key, LANGUAGE)
            values[position] = known[key]
            position += 1
    temporary = ZIPF_CACHE.with_name("zipf.tmp.npz")
    np.savez(temporary, values=values, digest=np.array(digest))
    temporary.replace(ZIPF_CACHE)
    return values


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Share of the prompt's answers that are less familiar; ties share their middle rank."""
    ordered = np.sort(values)
    below = np.searchsorted(ordered, values, side="left")
    upto = np.searchsorted(ordered, values, side="right")
    return ((below + upto) / 2.0 / len(values)).astype(np.float32)


def build_prompts(rows: list[dict], zipf: np.ndarray) -> dict[str, Prompt]:
    prompts = {}
    position = 0
    for row in rows:
        count = len(row["answers"])
        own = zipf[position : position + count]
        position += count
        answers = tuple(row["answers"])
        prompts[row["id"]] = Prompt(
            id=row["id"],
            source=row["source"],
            answers=answers,
            is_gem=np.asarray(row["tiers"]) == GEM,
            zipf=own,
            percentile=percentile_rank(own),
            length=np.fromiter((len(a) for a in answers), dtype=np.int32, count=count),
            words=np.fromiter((len(a.split()) for a in answers), dtype=np.int32, count=count),
        )
    return prompts


# ---- features turned into bin indexes -------------------------------------

def zipf_bin(p: Prompt) -> np.ndarray:
    return np.digitize(p.zipf, ZIPF_BIN_EDGES)


def percentile_bin(p: Prompt) -> np.ndarray:
    return np.minimum((p.percentile * PERCENTILE_BINS).astype(np.int64), PERCENTILE_BINS - 1)


def length_bin(p: Prompt) -> np.ndarray:
    return np.digitize(p.length, LENGTH_BIN_EDGES)


def words_bin(p: Prompt) -> np.ndarray:
    return np.minimum(p.words, 4)


def combine(*binners: Callable[[Prompt], np.ndarray]) -> Callable[[Prompt], np.ndarray]:
    def binner(p: Prompt) -> np.ndarray:
        key = np.zeros(len(p.answers), dtype=np.int64)
        for part in binners:
            key = key * 100 + part(p)
        return key

    return binner


def fit_lookup(train: list[Prompt], binner: Callable[[Prompt], np.ndarray]) -> Scorer:
    """Learn how often each bin holds a Krillion, weighting every prompt equally.

    A bin's lift is (summed per-prompt share of Krillions in it) / (summed
    per-prompt share of answers in it), so huge answer sets do not dominate.
    Sparse and unseen bins are pulled towards the neutral lift of 1.
    """
    gem_share: dict[int, float] = {}
    answer_share: dict[int, float] = {}
    for p in train:
        bins = binner(p)
        keys, counts = np.unique(bins, return_counts=True)
        gem_keys, gem_counts = np.unique(bins[p.is_gem], return_counts=True)
        for key, n in zip(keys.tolist(), counts.tolist()):
            answer_share[key] = answer_share.get(key, 0.0) + n / len(bins)
        for key, n in zip(gem_keys.tolist(), gem_counts.tolist()):
            gem_share[key] = gem_share.get(key, 0.0) + n / int(p.is_gem.sum())
    lift = {key: (gem_share.get(key, 0.0) + SMOOTHING) / (share + SMOOTHING) for key, share in answer_share.items()}

    def score(p: Prompt) -> np.ndarray:
        bins = binner(p)
        keys, inverse = np.unique(bins, return_inverse=True)
        return np.array([lift.get(key, 1.0) for key in keys.tolist()])[inverse]

    return score


# ---- evaluation ------------------------------------------------------------

def hits(scores: np.ndarray, is_gem: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hit rate at each k, averaged over random orderings of tied scores."""
    result = np.zeros(len(TOP_KS))
    for _ in range(TIE_BREAK_REPEATS):
        order = np.lexsort((rng.random(len(scores)), -scores))
        for i, k in enumerate(TOP_KS):
            result[i] += bool(is_gem[order[:k]].any())
    return result / TIE_BREAK_REPEATS


def evaluate(prompts: list[Prompt], scorer_for_fold: Callable[[int], Scorer], folds: list[list[Prompt]]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(TIE_BREAK_SEED)
    per_prompt = {}
    for index, fold in enumerate(folds):
        scorer = scorer_for_fold(index)
        for p in fold:
            per_prompt[p.id] = hits(scorer(p), p.is_gem, rng)
    return per_prompt


def random_expectation(p: Prompt) -> np.ndarray:
    """Exact chance that k answers drawn at random include a Krillion."""
    n, gems = len(p.answers), int(p.is_gem.sum())
    result = []
    for k in TOP_KS:
        k = min(k, n)
        miss = np.prod([(n - gems - i) / (n - i) for i in range(k)])
        result.append(1.0 - miss)
    return np.array(result)


def size_bucket(p: Prompt) -> str:
    return next(label for low, high, label in SIZE_BUCKETS if low <= len(p.answers) < high)


def summarise(name: str, per_prompt: dict[str, np.ndarray], group: list[Prompt]) -> str:
    table = np.array([per_prompt[p.id] for p in group])
    means = table.mean(axis=0)
    error = float(np.sqrt(means[0] * (1 - means[0]) / len(group)))
    cells = "  ".join(f"{100 * m:5.1f}" for m in means)
    return f"  {name:34s} {cells}   (top-1 +/- {100 * 1.96 * error:.1f})"


def main() -> int:
    if not PROMPTS_PATH.exists() or not SPLIT_PATH.exists():
        print("Dataset missing. Run scripts/build_dataset.py first.", file=sys.stderr)
        return 1
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    rows = load_rows()
    prompts = build_prompts(rows, zipf_for(rows))
    del rows
    folds = [[prompts[i] for i in fold] for fold in split["dev_folds"]]
    dev = [p for fold in folds for p in fold]

    def training(index: int) -> list[Prompt]:
        return [p for i, fold in enumerate(folds) if i != index for p in fold]

    def fixed(scorer: Scorer) -> Callable[[int], Scorer]:
        return lambda _index: scorer

    def lookup(binner: Callable[[Prompt], np.ndarray]) -> Callable[[int], Scorer]:
        return lambda index: fit_lookup(training(index), binner)

    baselines: list[tuple[str, dict[str, np.ndarray]]] = [
        ("random (exact)", {p.id: random_expectation(p) for p in dev}),
        ("most familiar", evaluate(dev, fixed(lambda p: p.zipf), folds)),
        ("least familiar", evaluate(dev, fixed(lambda p: -p.zipf), folds)),
        ("shortest answer", evaluate(dev, fixed(lambda p: -p.length.astype(float)), folds)),
        ("learned: familiarity level", evaluate(dev, lookup(zipf_bin), folds)),
        ("learned: familiarity percentile", evaluate(dev, lookup(percentile_bin), folds)),
        ("learned: answer length", evaluate(dev, lookup(length_bin), folds)),
        ("learned: level + percentile", evaluate(dev, lookup(combine(zipf_bin, percentile_bin)), folds)),
        ("learned: level + words", evaluate(dev, lookup(combine(zipf_bin, words_bin)), folds)),
        ("learned: level + pct + words", evaluate(dev, lookup(combine(zipf_bin, percentile_bin, words_bin)), folds)),
    ]

    groups = [("all development prompts", dev)]
    groups += [(f"source: {s}", [p for p in dev if p.source == s]) for s in ("archive", "unlimited")]
    groups += [(f"answer set {label}", [p for p in dev if size_bucket(p) == label]) for _, _, label in SIZE_BUCKETS]

    header = "  ".join(f"top-{k:<2d}" for k in TOP_KS)
    for title, group in groups:
        if not group:
            continue
        print(f"\n{title} ({len(group)} prompts)   hit rate %: {header}")
        for name, per_prompt in baselines:
            print(summarise(name, per_prompt, group))

    gem_zipf = np.concatenate([p.zipf[p.is_gem] for p in dev])
    gem_pct = np.concatenate([p.percentile[p.is_gem] for p in dev])
    gem_place = np.concatenate([np.flatnonzero(p.is_gem) / len(p.answers) for p in dev])
    quartiles = lambda v: ", ".join(f"{q:.2f}" for q in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]))
    print("\nWhere Krillions sit (10th, 25th, 50th, 75th, 90th percentile of the Krillions):")
    print(f"  familiarity level (Zipf):        {quartiles(gem_zipf)}")
    print(f"  familiarity rank within prompt:  {quartiles(gem_pct)}   (0 = least familiar, 1 = most)")
    print(f"  position in the site's list:     {quartiles(gem_place)}   (0 = first)")
    print(f"  Krillions unknown to wordfreq:   {100 * float((gem_zipf == 0).mean()):.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
