"""Step 2b: per-word lexical table (wordfreq Zipf + published word norms).

Reads the downloaded norm files from D:\\Data\\krillion-solved\\word-norms\\ (parsed only):
  concreteness.txt  Brysbaert, Warriner & Kuperman 2014 (Conc.M, Percent_known)
  warriner.csv      Warriner, Kuperman & Brysbaert 2013 (V/A/D.Mean.Sum)
  humor.csv         Engelthaler & Hills 2018 (mean humour rating)
Writes data/experiments/charm/cache/word_lex.npy float32 [words, 7] (NaN = word not in norms)
and word_lex.json naming the columns.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from wordfreq import zipf_frequency

CACHE = Path(r"D:\Dev\krillion-solved\data\experiments\charm\cache")
NORMS = Path(r"D:\Data\krillion-solved\word-norms")
COLUMNS = ("zipf", "humor", "concrete", "known", "valence", "arousal", "dominance")


def read_table(path: Path, delimiter: str, key: str, fields: list[str]) -> dict[str, list[float]]:
    table = {}
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=delimiter):
            word = (row.get(key) or "").strip().lower()
            if not word or " " in word:
                continue
            try:
                table[word] = [float(row[f]) for f in fields]
            except (TypeError, ValueError):
                continue
    return table


def main() -> int:
    words = json.loads((CACHE / "words.json").read_text(encoding="utf-8"))
    conc = read_table(NORMS / "concreteness.txt", "\t", "Word", ["Conc.M", "Percent_known"])
    vad = read_table(NORMS / "warriner.csv", ",", "Word", ["V.Mean.Sum", "A.Mean.Sum", "D.Mean.Sum"])
    humor = read_table(NORMS / "humor.csv", ",", "word", ["mean"])
    print(f"norms: concreteness {len(conc)}, warriner {len(vad)}, humour {len(humor)}", flush=True)
    out = np.full((len(words), len(COLUMNS)), np.nan, dtype=np.float32)
    for i, w in enumerate(words):
        out[i, 0] = zipf_frequency(w, "en")
        if w in humor:
            out[i, 1] = humor[w][0]
        if w in conc:
            out[i, 2:4] = conc[w]
        if w in vad:
            out[i, 4:7] = vad[w]
    np.save(CACHE / "word_lex.npy", out)
    (CACHE / "word_lex.json").write_text(json.dumps(list(COLUMNS)), encoding="utf-8")
    print("word coverage:", {c: round(float(np.isfinite(out[:, j]).mean()), 4) for j, c in enumerate(COLUMNS)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
