"""Step 1 of the charm experiment: tokenise every distinct answer into words.

Writes data/experiments/charm/cache/:
  words.json        distinct lower-case words (vocabulary, index = word id)
  tok_ptr.npy       int64 [distinct answers + 1] CSR pointers into tok_ids
  tok_ids.npy       int32 word ids, answer by answer, in answer order
  ans_meta.npy      float32 [distinct answers, k] per-answer surface "name shape" features
  ans_meta.json     column names of ans_meta
Distinct answers are numbered exactly as emb_index.npy numbers them (first-seen order).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
PROMPTS = ROOT / "data" / "dataset" / "prompts.jsonl"
CACHE = ROOT / "data" / "experiments" / "charm" / "cache"
WORD_PATTERN = re.compile(r"[^\W\d_]+")  # same as scripts/features.py

META_COLUMNS = (
    "alliteration",        # share of adjacent word pairs sharing a first letter
    "allit_any",           # any adjacent pair alliterates
    "rhyme_any",           # any adjacent pair shares last 2 letters
    "double_letters",      # count of doubled letters (e.g. "oo", "ss")
    "letter_variety",      # distinct letters / letters
    "wordlen_sd",          # std of word lengths
    "wordlen_max",         # longest word length
    "cap_first_lower_rest",  # first word capitalised, a later word lower-case ("Dumbo octopus")
    "all_title",           # every word capitalised
    "has_hyphen",
    "has_apostrophe",
    "has_of",              # "X of Y" construction
)


def shape_features(answer: str, words: list[str]) -> list[float]:
    raw = WORD_PATTERN.findall(answer)
    n = len(words)
    pairs = list(zip(words, words[1:]))
    allit = [a[0] == b[0] for a, b in pairs]
    rhyme = [len(a) > 2 and len(b) > 2 and a[-2:] == b[-2:] for a, b in pairs]
    letters = "".join(words)
    doubles = sum(1 for a, b in zip(letters, letters[1:]) if a == b)
    lens = np.array([len(w) for w in words], dtype=np.float32) if words else np.zeros(1, np.float32)
    caps = [w[:1].isupper() for w in raw]
    return [
        float(np.mean(allit)) if allit else np.nan,
        float(any(allit)) if allit else np.nan,
        float(any(rhyme)) if rhyme else np.nan,
        float(doubles),
        len(set(letters)) / len(letters) if letters else np.nan,
        float(lens.std()) if n > 1 else np.nan,
        float(lens.max()),
        float(bool(caps) and caps[0] and not all(caps[1:])) if n > 1 else np.nan,
        float(bool(caps) and all(caps)),
        float("-" in answer),
        float("'" in answer or "\u2019" in answer),
        float(" of " in f" {answer.lower()} "),
    ]


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    seen: dict[str, int] = {}
    vocab: dict[str, int] = {}
    ptr = [0]
    ids: list[int] = []
    meta: list[list[float]] = []
    with PROMPTS.open(encoding="utf-8") as handle:
        for line in handle:
            for answer in json.loads(line)["answers"]:
                if answer in seen:
                    continue
                seen[answer] = len(seen)
                words = WORD_PATTERN.findall(answer.lower())
                ids.extend(vocab.setdefault(w, len(vocab)) for w in words)
                ptr.append(len(ids))
                meta.append(shape_features(answer, words))
    print(f"{len(seen)} distinct answers, {len(vocab)} distinct words, {len(ids)} tokens", flush=True)
    (CACHE / "words.json").write_text(json.dumps(list(vocab)), encoding="utf-8")
    np.save(CACHE / "tok_ptr.npy", np.asarray(ptr, dtype=np.int64))
    np.save(CACHE / "tok_ids.npy", np.asarray(ids, dtype=np.int32))
    np.save(CACHE / "ans_meta.npy", np.asarray(meta, dtype=np.float32))
    (CACHE / "ans_meta.json").write_text(json.dumps(list(META_COLUMNS)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
