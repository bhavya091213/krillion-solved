"""Shared pieces for the other-wikis coverage measurement (dev prompts only).

Answers: dev answers of tier rare (3), deep cut (4), Krillion (5); used only to measure coverage.
A title list covers an answer
  exact: strip_qualifier(name_key(title)) or name_key(title) equals name_key(answer)
  norm : exact, or norm_key(title) equals norm_key(answer) or a singular/plural variant of it
(the coverage-gap study's levels, applied to a title list).
New-term cost: 64-bit hashes of norm_key(title) that are not among the baseline's.
"""

from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
from cov_common import (POOL_DIR, ROOT, dev_prompts, name_key, norm_key,  # noqa: E402,F401
                        plural_variants, pool_strings, prompt_group, strip_qualifier)

WIKIS = Path(r"D:\Data\krillion-solved\pool\wikis")
OUT = ROOT / "data" / "experiments" / "wikis"
TIERS = {"krillion": 5, "deepcut": 4, "rare": 3}


class Answers:
    """Unique tier 3-5 dev answer strings and lookup maps from keys to answer ids."""

    def __init__(self) -> None:
        self.prompts = dev_prompts()
        uid: dict[str, int] = {}
        self.per_prompt = []  # (prompt, {tier: np.array of answer ids})
        for p in self.prompts:
            by_t = defaultdict(list)
            for a, t in zip(p["answers"], p["tiers"]):
                if t in (3, 4, 5):
                    by_t[t].append(uid.setdefault(a, len(uid)))
            if by_t:
                self.per_prompt.append((p, {t: np.array(v) for t, v in by_t.items()}))
        self.strings = list(uid)
        self.exact_map: dict[str, list[int]] = defaultdict(list)
        self.norm_map: dict[str, list[int]] = defaultdict(list)
        for i, a in enumerate(self.strings):
            self.exact_map[name_key(a)].append(i)
            nk = norm_key(a)
            for k in {nk, *plural_variants(nk)}:
                self.norm_map[k].append(i)
        self.n = len(self.strings)

    def cover(self, titles: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(exact flags, norm flags, unique norm-key hashes, unique hashes of plausible keys)."""
        ex = np.zeros(self.n, bool)
        nm = np.zeros(self.n, bool)
        hashes, plaus = [], []
        em, nmap = self.exact_map, self.norm_map
        for t in titles:
            k = name_key(t)
            if not k:
                continue
            for kk in (k, strip_qualifier(k)):
                ids = em.get(kk)
                if ids:
                    ex[ids] = True
            nk = norm_key(t)
            ids = nmap.get(nk)
            if ids:
                nm[ids] = True
            hv = h64(nk)
            hashes.append(hv)
            if plausible(nk):
                plaus.append(hv)
        nm |= ex
        return (ex, nm, np.unique(np.array(hashes, dtype=np.uint64)),
                np.unique(np.array(plaus, dtype=np.uint64)))


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def read_titles(path: Path) -> Iterable[str]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            t = line.rstrip("\n")
            if t:
                yield t


def baseline_titles() -> Iterable[str]:
    """Every English Wikipedia title and redirect (no floor, no junk filter) plus the pool."""
    with open(POOL_DIR / "en_titles.tsv", encoding="utf-8") as fh:
        for line in fh:
            yield line.split("\t", 1)[0].replace("_", " ")
    yield from pool_strings()


def plausible(nk: str) -> bool:
    """Cheap guessability filter for the cost side: 1-3 words, no digit, 2-40 chars."""
    return 2 <= len(nk) <= 40 and nk.count(" ") <= 2 and not any(c.isdigit() for c in nk)
