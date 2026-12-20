"""Read-only loader for the Wikipedia candidate pool (built by scripts/pool/).

Data lives in D:\\Data\\krillion-solved\\pool\\wiki\\ (never in git). One row per pool string.

    import sys; sys.path.insert(0, r"D:\\Dev\\krillion-solved\\scripts\\pool")
    import wiki_pool
    pool = wiki_pool.load()                       # ~5 s, ~0.5 GB RAM (embeddings stay on disk)
    idx, cos = pool.search(prompt_vec, 2000)      # cosine top-N, prompt_vec float32 [384] unit
    idx, cos = pool.search(prompt_vec, 2000, exclude_past=True)   # only strings never seen as answers
    pool.strings[i]                               # display string, e.g. "Dumbo octopus"
    pool.pageviews(idx, prompt_text)              # float32 [len(idx), 5], same columns as pageviews.npy
    pool.wd_en(i)       # {bracket: [desktop, mobile_web, mobile_app]}  like wikidepth scan.pkl["en"][key]
    pool.wd_other(i)    # (n other-language Wikipedias, their views) or None, like scan.pkl["other"][key]
                        # (scan.pkl stores a language bitmask; here it is already the count)

Fields (numpy arrays are aligned to strings):
    strings        list[str]    display strings (title text, "_"->" ", trailing "(qualifier)" removed)
    emb            memmap float16 [n, 384]  bge-small-en-v1.5 unit vectors (scripts/embed.py settings)
    pv4            float32 [n, 4]  pageviews.npy columns 0-3: log10(1+exact views), log10(1+best
                   variant views), n "(qualifier)" variants, matched (=1); column 4 needs the prompt
    in_past        bool [n]     name_key(string) is an answer of some prompt in prompts.jsonl
    best_bracket   int32 [n]    bracket id of the most viewed article behind the string (0 = none)
    best_page_id   int64 [n]    its page id (-1 unknown)
    fuzzy_id       int32 [n]    row in the wikidepth-style (fuzzy key) tables
    brackets       list[str]    qualifier texts, id 0 = "" ; brackets_emb: memmap float16 [nb, 384]
    info           dict         build.json (floor, sizes, floor table)
Keys: name_key(s) = " ".join(s.replace("_", " ").lower().split()) (scripts/pageviews.py);
pool.index_of(text) returns the row of a string by that key, or None.
Mask for search(allowed=...): pool.floor_mask(min_views), a smaller pool of more viewed articles.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(r"D:\Data\krillion-solved\pool\wiki")
SEARCH_CHUNK = 131_072
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the of or and in on to for from with by name that is not".split())


def name_key(text: str) -> str:
    return " ".join(text.replace("_", " ").lower().split())


def prompt_words(text: str) -> frozenset[str]:
    """Same as scripts/pageviews.py prompt_words."""
    words = set(_WORD.findall(text.lower())) - _STOP
    return frozenset(words | {w[:-1] for w in words if w.endswith("s") and len(w) > 3})


@dataclass
class WikiPool:
    strings: list[str]
    emb: np.ndarray
    pv4: np.ndarray
    in_past: np.ndarray
    best_bracket: np.ndarray
    best_page_id: np.ndarray
    fuzzy_id: np.ndarray
    brackets: list[str]
    brackets_emb: np.ndarray | None
    info: dict
    _exact: dict
    _fuzzy: dict
    _langs: np.ndarray
    _langs_views: np.ndarray
    _index: dict | None = field(default=None, repr=False)
    _bracket_words: list | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.strings)

    def index_of(self, text: str) -> int | None:
        if self._index is None:
            self._index = {name_key(s): i for i, s in enumerate(self.strings)}
        return self._index.get(name_key(text))

    def variants(self, i: int) -> dict[str, int]:
        """Views per bracket ('' = plain title), as in pageviews_titles.json."""
        p = self._exact["ptr"]
        sl = slice(p[i], p[i + 1])
        return {self.brackets[b]: int(v) for b, v in zip(self._exact["bid"][sl], self._exact["views"][sl])}

    def pageviews(self, idx, prompt_text: str) -> np.ndarray:
        """float32 [len(idx), 5] in pageviews.npy meaning (column 4 = best variant whose
        bracket shares a word with the prompt)."""
        idx = np.asarray(idx, np.int64)
        out = np.zeros((len(idx), 5), np.float32)
        out[:, :4] = self.pv4[idx]
        if self._bracket_words is None:
            self._bracket_words = [frozenset(_WORD.findall(b)) for b in self.brackets]
        words = prompt_words(prompt_text)
        ptr, bid, views = self._exact["ptr"], self._exact["bid"], self._exact["views"]
        for row, i in enumerate(idx):
            best = 0
            for j in range(ptr[i], ptr[i + 1]):
                b = bid[j]
                if b and views[j] > best and words & self._bracket_words[b]:
                    best = int(views[j])
            out[row, 4] = np.log10(1 + best) if best else 0.0
        return out

    def wd_en(self, i: int) -> dict[str, list[int]]:
        f = self.fuzzy_id[i]
        p = self._fuzzy["ptr"]
        sl = slice(p[f], p[f + 1])
        return {self.brackets[b]: [int(x) for x in v] for b, v in zip(self._fuzzy["bid"][sl], self._fuzzy["views"][sl])}

    def wd_other(self, i: int) -> tuple[int, int] | None:
        f = self.fuzzy_id[i]
        n = int(self._langs[f])
        return (n, int(self._langs_views[f])) if n else None

    def floor_mask(self, min_views: int) -> np.ndarray:
        """Rows whose best article has at least min_views monthly views (pv4 column 1)."""
        return self.pv4[:, 1] >= np.log10(1 + min_views) - 1e-6

    def search(self, prompt_vec, top_n: int = 2000, exclude_past: bool = False,
               allowed: np.ndarray | None = None, chunk: int = SEARCH_CHUNK) -> tuple[np.ndarray, np.ndarray]:
        """Cosine top-N over the pool. Returns (rows, cosines), best first.
        exclude_past drops strings already seen as answers; allowed is an optional bool [n]
        row mask (e.g. floor_mask(50) for a smaller, more popular pool)."""
        idx, cos = self.search_many(np.asarray(prompt_vec, np.float32)[None, :], top_n, exclude_past, allowed, chunk)
        return idx[0], cos[0]

    def search_many(self, prompt_vecs, top_n: int = 2000, exclude_past: bool = False,
                    allowed: np.ndarray | None = None, chunk: int = SEARCH_CHUNK) -> tuple[np.ndarray, np.ndarray]:
        """Batched version: prompt_vecs float32 [q, 384] -> rows, cosines [q, top_n]."""
        q = np.asarray(prompt_vecs, np.float32)
        blocked = None
        if exclude_past or allowed is not None:
            blocked = self.in_past.copy() if exclude_past else np.zeros(len(self.strings), bool)
            if allowed is not None:
                blocked |= ~np.asarray(allowed, bool)
        best_s = np.full((len(q), 0), -np.inf, np.float32)
        best_i = np.zeros((len(q), 0), np.int64)
        for start in range(0, len(self.strings), chunk):
            block = np.asarray(self.emb[start:start + chunk], np.float32)
            scores = q @ block.T
            if blocked is not None:
                scores[:, blocked[start:start + chunk]] = -np.inf
            cand_s = np.concatenate([best_s, scores], 1)
            cand_i = np.concatenate([best_i, np.broadcast_to(np.arange(start, start + len(block)), scores.shape)], 1)
            if cand_s.shape[1] > top_n:
                part = np.argpartition(-cand_s, top_n - 1, axis=1)[:, :top_n]
                cand_s = np.take_along_axis(cand_s, part, 1)
                cand_i = np.take_along_axis(cand_i, part, 1)
            best_s, best_i = cand_s, cand_i
        order = np.argsort(-best_s, axis=1, kind="stable")
        return np.take_along_axis(best_i, order, 1), np.take_along_axis(best_s, order, 1)


def load(data_dir: Path | str = DATA) -> WikiPool:
    d = Path(data_dir)
    meta = np.load(d / "meta.npz")
    exact = dict(np.load(d / "exact_csr.npz"))
    fuzzy = dict(np.load(d / "fuzzy_csr.npz"))
    bemb = d / "brackets_emb.npy"
    return WikiPool(
        strings=(d / "strings.txt").read_text(encoding="utf-8").split("\n")[:-1],
        emb=np.load(d / "emb.npy", mmap_mode="r") if (d / "emb.npy").exists() else None,
        pv4=meta["pv4"], in_past=meta["in_past"], best_bracket=meta["best_bracket"],
        best_page_id=meta["best_page_id"], fuzzy_id=meta["fuzzy_id"],
        brackets=(d / "brackets.txt").read_text(encoding="utf-8").split("\n")[:-1],
        brackets_emb=np.load(bemb, mmap_mode="r") if bemb.exists() else None,
        info=json.loads((d / "build.json").read_text(encoding="utf-8")),
        _exact=exact, _fuzzy=fuzzy, _langs=meta["langs"], _langs_views=meta["langs_views"],
    )
