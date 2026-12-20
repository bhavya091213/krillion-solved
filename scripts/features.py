"""Build the feature table the tree ranker trains on: one row per answer.

Nothing here reads tiers, quips or list order; every column could be
computed for a candidate answer at play time.

Writes data/dataset/features.npy (float32, rows in prompts.jsonl order) and
features.json (column names, per-prompt row ranges, labels are NOT included).

Run: python scripts/features.py
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np
from wordfreq import zipf_frequency

from baselines import LANGUAGE, percentile_rank, zipf_for
from build_dataset import DATASET_DIR, PROMPTS_PATH
from embed import ANSWERS_PATH, INDEX_PATH, PROMPT_EMB_PATH

FEATURES_PATH = DATASET_DIR / "features.npy"
FEATURES_META_PATH = DATASET_DIR / "features.json"
PAGEVIEWS_PATH = DATASET_DIR / "pageviews.npy"  # optional; see pageviews.py

NEIGHBOURS = 10
NEIGHBOUR_REFERENCE_CAP = 4000
NEIGHBOUR_CHUNK = 4096
REFERENCE_SEED = 11
WORD_PATTERN = re.compile(r"[^\W\d_]+")

BASE_COLUMNS = (
    "zipf", "zipf_pct", "zipf_unknown", "word_zipf_min", "word_zipf_max",
    "chars", "chars_pct", "words", "has_digit", "non_ascii", "has_punct", "starts_the",
    "log_set_size",
    "cos_prompt", "cos_prompt_pct", "cos_centroid", "cos_centroid_pct",
    "neighbour_sim", "neighbour_sim_pct",
)
PAGEVIEW_COLUMNS = (
    "pv_exact_log", "pv_best_log", "pv_variants", "pv_has_article",
    "pv_best_pct", "pv_prompt_match_log",
)


def word_zipf_range(answers: list[str], cache: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    low = np.zeros(len(answers), dtype=np.float32)
    high = np.zeros(len(answers), dtype=np.float32)
    for i, answer in enumerate(answers):
        values = []
        for word in WORD_PATTERN.findall(answer.lower()):
            if word not in cache:
                cache[word] = zipf_frequency(word, LANGUAGE)
            values.append(cache[word])
        if values:
            low[i], high[i] = min(values), max(values)
    return low, high


def neighbour_similarity(vectors: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mean similarity to the closest other answers: high = sits in a crowd."""
    count = len(vectors)
    if count <= 1:
        return np.zeros(count, dtype=np.float32)
    if count > NEIGHBOUR_REFERENCE_CAP:
        reference = vectors[rng.choice(count, NEIGHBOUR_REFERENCE_CAP, replace=False)]
    else:
        reference = vectors
    k = min(NEIGHBOURS + 1, len(reference))
    result = np.empty(count, dtype=np.float32)
    for start in range(0, count, NEIGHBOUR_CHUNK):
        sims = vectors[start : start + NEIGHBOUR_CHUNK] @ reference.T
        top = np.partition(sims, -k, axis=1)[:, -k:]
        # drop the single best match, which is the answer itself when it is in the reference
        result[start : start + NEIGHBOUR_CHUNK] = (top.sum(axis=1) - top.max(axis=1)) / max(k - 1, 1)
    return result


def prompt_features(answers: list[str], zipf: np.ndarray, vectors: np.ndarray, prompt_vector: np.ndarray,
                    word_cache: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    count = len(answers)
    chars = np.fromiter((len(a) for a in answers), dtype=np.float32, count=count)
    word_low, word_high = word_zipf_range(answers, word_cache)
    centroid = vectors.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-9)
    cos_prompt = vectors @ prompt_vector
    cos_centroid = vectors @ centroid
    neighbours = neighbour_similarity(vectors, rng)
    columns = [
        zipf, percentile_rank(zipf), (zipf == 0).astype(np.float32), word_low, word_high,
        chars, percentile_rank(chars),
        np.fromiter((len(a.split()) for a in answers), dtype=np.float32, count=count),
        np.fromiter((any(c.isdigit() for c in a) for a in answers), dtype=np.float32, count=count),
        np.fromiter((not a.isascii() for a in answers), dtype=np.float32, count=count),
        np.fromiter((any(c in "'\"-.,:&!?/()" for c in a) for a in answers), dtype=np.float32, count=count),
        np.fromiter((a.lower().startswith("the ") for a in answers), dtype=np.float32, count=count),
        np.full(count, np.log10(count), dtype=np.float32),
        cos_prompt, percentile_rank(cos_prompt), cos_centroid, percentile_rank(cos_centroid),
        neighbours, percentile_rank(neighbours),
    ]
    return np.column_stack(columns).astype(np.float32)


def main() -> int:
    for path in (PROMPTS_PATH, ANSWERS_PATH, INDEX_PATH, PROMPT_EMB_PATH):
        if not path.exists():
            print(f"Missing {path.name}. Run build_dataset.py and embed.py first.", file=sys.stderr)
            return 1
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    zipf = zipf_for(rows)
    answer_vectors = np.load(ANSWERS_PATH, mmap_mode="r")
    index = np.load(INDEX_PATH)
    prompt_vectors = np.load(PROMPT_EMB_PATH)
    if len(index) != len(zipf):
        print("Embeddings do not match the dataset. Re-run embed.py.", file=sys.stderr)
        return 1

    pageviews = np.load(PAGEVIEWS_PATH) if PAGEVIEWS_PATH.exists() else None
    if pageviews is not None and len(pageviews) != len(zipf):
        print("Page views do not match the dataset. Re-run pageviews.py.", file=sys.stderr)
        return 1
    columns = BASE_COLUMNS + (PAGEVIEW_COLUMNS if pageviews is not None else ())

    table = np.lib.format.open_memmap(
        FEATURES_PATH.with_name("features.tmp.npy"), mode="w+", dtype=np.float32, shape=(len(zipf), len(columns))
    )
    rng = np.random.default_rng(REFERENCE_SEED)
    word_cache: dict[str, float] = {}
    ranges = {}
    position = 0
    for number, row in enumerate(rows):
        count = len(row["answers"])
        span = slice(position, position + count)
        vectors = np.asarray(answer_vectors[np.sort(index[span])], dtype=np.float32)
        vectors = vectors[np.argsort(np.argsort(index[span]))]  # back to answer order
        block = prompt_features(row["answers"], zipf[span], vectors, prompt_vectors[number], word_cache, rng)
        if pageviews is not None:
            views = pageviews[span]
            block = np.column_stack([block, views[:, :4], percentile_rank(views[:, 1]), views[:, 4]])
        table[span] = block
        ranges[row["id"]] = [position, position + count]
        position += count
        if number % 200 == 0:
            print(f"  {number}/{len(rows)} prompts", flush=True)
    table.flush()
    del table
    FEATURES_PATH.with_name("features.tmp.npy").replace(FEATURES_PATH)
    FEATURES_META_PATH.write_text(json.dumps({"columns": list(columns), "ranges": ranges}), encoding="utf-8")
    print(f"wrote {position} rows x {len(columns)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
