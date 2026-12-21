"""Candidate sources for rule prompts beyond history: Wikipedia pool titles and the ENABLE word list.

    hard, soft = split_rules(rules)              # hard: kinds the game applies literally (filter), soft: score factor
    words = WordList()                           # ENABLE (public domain), parsed as plain text
    wiki = WikiSource()                          # scripts/pool/wiki_pool.py (titles, embeddings, page views)
    hits = wiki.search(prompt_vecs, 100_000)     # batched cosine search, one row per prompt
    extra = gather(rules, words, wiki, hits[i], prompt_vec, n_wiki=3000, n_words=5000)
    X = unknown_features(extra, X_prompt_cols)   # 30 points_features columns for strings history never saw

Every string in `extra` passes all hard rules. Strings are matched to history with history.norm_key by the caller.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, r"D:\Dev\krillion-solved\scripts\pool")
import rules as R  # noqa: E402

ENABLE = Path(r"D:\Data\krillion-solved\pool\wikis\enable\enable1.txt")
SOFT_FACTOR = 0.1     # non-literal rules (sound, rhyme, silent letters): keep 10% of the probability
CORE = {"silent": lambda r: [R.Rule("contain", r.values)], "silent_start": lambda r: [R.Rule("start", r.values)]}


def split_rules(rules: list[R.Rule]) -> tuple[list[R.Rule], list[R.Rule]]:
    hard = [r for r in rules if r.kind in R.LITERAL]
    soft = [r for r in rules if r.kind not in R.LITERAL]
    for r in soft:
        hard += CORE.get(r.kind, lambda _: [])(r)
    return list(dict.fromkeys(hard)), soft


def passes(term: str, rules: list[R.Rule]) -> bool:
    return all(R.satisfies(term, r) for r in rules)


def soft_factor(term: str, soft: list[R.Rule]) -> float:
    return 1.0 if passes(term, soft) else SOFT_FACTOR


_ZIPF = {}


def zipf(term: str) -> float:
    if term not in _ZIPF:
        try:
            from wordfreq import zipf_frequency
            _ZIPF[term] = float(zipf_frequency(term, "en"))
        except Exception:  # wordfreq missing or term rejected: unknown frequency
            _ZIPF[term] = 0.0
    return _ZIPF[term]


class WordList:
    def __init__(self, path: Path = ENABLE):
        words = []
        with path.open(encoding="utf-8", errors="replace") as h:
            for line in h:
                w = line.strip().lower()
                if re.fullmatch(r"[a-z]{1,30}", w):
                    words.append(w)
        self.words = words

    def filter(self, hard: list[R.Rule]) -> list[str]:
        return [w for w in self.words if passes(w, hard)]


class WikiSource:
    def __init__(self):
        import wiki_pool
        self.pool = wiki_pool.load()
        self.name_key = wiki_pool.name_key

    def search(self, prompt_vecs: np.ndarray, top_n: int = 100_000):
        idx, cos = self.pool.search_many(np.asarray(prompt_vecs, np.float32), top_n)
        return list(zip(idx, cos))

    def row(self, text: str) -> int | None:
        return self.pool.index_of(text)

    def cos_of(self, rows: list[int], prompt_vec: np.ndarray) -> np.ndarray:
        if not rows:
            return np.zeros(0, np.float32)
        o = np.argsort(rows)
        out = np.empty(len(rows), np.float32)
        out[o] = np.asarray(self.pool.emb[np.asarray(rows)[o]], np.float32) @ prompt_vec
        return out


@dataclass
class Extra:
    strings: list
    source: list          # "wiki" / "words"
    cos: np.ndarray
    pv4: np.ndarray
    zipf: np.ndarray


def gather(rules, words: WordList | None, wiki: WikiSource | None, hits, prompt_vec,
           n_wiki: int = 3000, n_words: int = 5000) -> Extra:
    hard, _ = split_rules(rules)
    out_s, out_src, out_cos, out_row = [], [], [], []
    seen = set()
    if wiki is not None and hits is not None:
        idx, cos = hits
        for i, c in zip(idx.tolist(), cos.tolist()):
            s = wiki.pool.strings[i]
            k = R.fold(s)
            if k in seen or not passes(s, hard):
                continue
            seen.add(k)
            out_s.append(s), out_src.append("wiki"), out_cos.append(c), out_row.append(i)
            if len(out_s) >= n_wiki:
                break
    if words is not None:
        ws = [w for w in words.filter(hard) if w not in seen]
        rows = [wiki.row(w) if wiki is not None else None for w in ws]
        known = [j for j, r in enumerate(rows) if r is not None]
        cs = np.zeros(len(ws), np.float32)
        if known and wiki is not None:
            cs[known] = wiki.cos_of([rows[j] for j in known], prompt_vec)
        order = np.lexsort((-np.array([zipf(w) for w in ws]), -cs))[:n_words] if ws else []
        for j in order:
            out_s.append(ws[j]), out_src.append("words"), out_cos.append(float(cs[j])), out_row.append(rows[j])
    pv4 = np.zeros((len(out_s), 4), np.float32)
    if wiki is not None:
        for j, r in enumerate(out_row):
            if r is not None:
                pv4[j] = wiki.pool.pv4[r][:4]
    return Extra(out_s, out_src, np.asarray(out_cos, np.float32), pv4,
                 np.array([zipf(s) for s in out_s], np.float32))


def unknown_features(ex: Extra, prompt_cols: np.ndarray) -> np.ndarray:
    """points_features layout for strings without history: no neighbour, count or tier columns."""
    n = len(ex.strings)
    X = np.zeros((n, 30), np.float32)
    X[:, 3] = ex.cos
    X[:, 7] = ex.zipf
    X[:, 8:12] = ex.pv4
    X[:, 24:28] = prompt_cols
    X[:, 28] = [len(s) for s in ex.strings]
    X[:, 29] = [s.count(" ") + 1 for s in ex.strings]
    return X


def rerank_columns(X: np.ndarray) -> np.ndarray:
    """Recompute the two within-set rank columns (cos_rank, best_sim_rank) over a merged candidate set."""
    def rank(x):
        r = np.empty(len(x), np.float32)
        r[np.argsort(x, kind="stable")] = np.arange(len(x))
        return r / max(len(x) - 1, 1)
    X = X.copy()
    X[:, 4] = rank(X[:, 3])
    X[:, 5] = rank(X[:, 0] + 0.01 * X[:, 3])
    return X
