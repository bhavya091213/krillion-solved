"""Read-only loader for pool v2 (built by build_pool_v2.py, embedded by embed_pool_v2.py).

    import sys; sys.path.insert(0, r"D:\\Dev\\krillion-solved\\scripts\\pool")
    import pool_v2
    pool = pool_v2.load()                     # metadata only (~2 s); no strings, no embeddings
    i = pool.index_of("Dumbo octopus")        # row by norm_key, or None
    pool.display(i), pool.key(i)              # what to type / its normalised key
    rows = pool.rows_in(["default", "word"])  # rows of a set of gates
    gates = pool_v2.gates_for(parse(text))    # gates a prompt may use (default always)
    rows, vecs = pool.candidates(parse(text), with_embeddings=True)   # embedded rows only

Fields (numpy, aligned to rows of terms.tsv): sources uint64 bit flags (pool_v2_sources.SOURCES), tier uint8
(pool_v2_sources.TIER_NAMES), views int32 (best monthly English Wikipedia views, -1 unknown), zipf float16
(wordfreq, 0 unknown), n_words uint8, n_chars uint16, junk bool, old_row int32 (row in the old pool, -1),
in_past bool (key is an answer of a non-test prompt). emb (float16 [n, 384], lazy memmap) and done
(bool [n], which rows are embedded) load on first use.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_v2_sources as S  # noqa: E402
from pool_v2_sources import norm_key  # noqa: E402,F401

WORD_CATEGORIES = frozenset({"spelling", "sound", "other", "lexical"})
_FOOD = re.compile(r"\b(food|foods|dish|dishes|cuisine|fruit|vegetable|drink|beverage|cocktail|beer|wine|cheese|candy"
                   r"|dessert|snack|spice|sauce|bread|cereal|cookie|pasta|noodle|meat|soup|cake|pie|coffee|tea|herb"
                   r"|sandwich|ingredient|breakfast|chocolate|ice cream|soda|liquor|spirit|condiment|seafood|pastry"
                   r"|salad|chip|chips|sausage|dumpling|stew|curry|pizza|topping|meal|delicacy|appetizer|cocktails"
                   r"|restaurant|recipe|flavor|flavour|liqueur|juice|sweet|sweets|biscuit|bun|pancake|rice|bean"
                   r"|taco|salt|potato|potatoe|pepper|grain|nut|seasoning)s?\b")
# jargon prompts that also use the word gate (the other-wikis study: "a term used in", "an exercise", "a condiment")
_JARGON = re.compile(r"\b(term|terms|exercise|exercises|workout|condiment|condiments|slang|jargon|phrase|expression)\b")
_BRAND = re.compile(r"\b(brand|brands|company|companies|corporation|manufacturer|retailer|chain|chains|product"
                    r"|products|label|automaker|carmaker|airline|franchise restaurant|store|stores|business)\b")


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def gates_for(parsed: dict) -> list[str]:
    """Gates a prompt may use. default always; word for spelling / sound / lexical prompts and jargon head nouns
    (term, exercise, condiment, ...); foodbrand when the
    parser's head noun (thing) or a rule argument names food, drink, a dish, a brand or a company."""
    gates = ["default"]
    cat = parsed.get("category", "")
    thing = str(parsed.get("thing") or "").lower()
    if cat in WORD_CATEGORIES or "lexical" in parsed.get("groups", []) or _JARGON.search(thing):
        gates.append("word")
    text = " ".join([thing] +
                    [str(r.get("arg") or "") for r in parsed.get("rules", []) if r.get("scope") != "paren"]).lower()
    if _FOOD.search(text) or _BRAND.search(text):
        gates.append("foodbrand")
    return gates


@dataclass
class PoolV2:
    sources: np.ndarray
    tier: np.ndarray
    views: np.ndarray
    zipf: np.ndarray
    n_words: np.ndarray
    n_chars: np.ndarray
    junk: np.ndarray
    old_row: np.ndarray
    in_past: np.ndarray
    info: dict
    data_dir: Path
    _hash: np.ndarray | None = field(default=None, repr=False)
    _hash_rows: np.ndarray | None = field(default=None, repr=False)
    _offs: np.ndarray | None = field(default=None, repr=False)
    _emb: np.ndarray | None = field(default=None, repr=False)
    _done: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.tier)

    # ---- lookup -------------------------------------------------------------------------------------
    def _index(self) -> None:
        if self._hash is None:
            path = self.data_dir / "keyhash.npz"
            if not path.exists():
                write_index(self.data_dir)
            z = np.load(path)
            self._hash, self._hash_rows = z["hash"], z["rows"]

    def rows_of_keys(self, keys: list[str]) -> np.ndarray:
        """Row per normalised key (-1 when absent)."""
        self._index()
        h = np.array([h64(k) for k in keys], np.uint64)
        pos = np.minimum(np.searchsorted(self._hash, h), len(self._hash) - 1)
        hit = self._hash[pos] == h
        return np.where(hit, self._hash_rows[pos], -1)

    def index_of(self, text: str) -> int | None:
        r = int(self.rows_of_keys([norm_key(text)])[0])
        return None if r < 0 else r

    def _line(self, i: int) -> list[str]:
        if self._offs is None:
            self._offs = np.load(self.data_dir / "offsets.npy")
        with open(self.data_dir / "terms.tsv", "rb") as fh:
            fh.seek(self._offs[i])
            return fh.readline().decode("utf-8").rstrip("\n").split("\t")

    def display(self, i: int) -> str:
        return self._line(int(i))[0]

    def key(self, i: int) -> str:
        return self._line(int(i))[1]

    def displays(self, rows) -> list[str]:
        if self._offs is None:
            self._offs = np.load(self.data_dir / "offsets.npy")
        out = {}
        with open(self.data_dir / "terms.tsv", "rb") as fh:
            for i in np.unique(np.asarray(rows, np.int64)):
                fh.seek(self._offs[i])
                out[int(i)] = fh.readline().decode("utf-8").split("\t", 1)[0]
        return [out[int(i)] for i in rows]

    # ---- gates --------------------------------------------------------------------------------------
    def gate_mask(self, gates) -> np.ndarray:
        ids = [S.TIER_NAMES.index(g) for g in gates]
        return np.isin(self.tier, np.array(ids, np.uint8))

    def rows_in(self, gates) -> np.ndarray:
        return np.flatnonzero(self.gate_mask(gates))

    def has_source(self, name: str) -> np.ndarray:
        return (self.sources & np.uint64(1 << S.BIT[name])) != 0

    # ---- embeddings ---------------------------------------------------------------------------------
    @property
    def emb(self) -> np.ndarray:
        if self._emb is None:
            self._emb = np.load(self.data_dir / "emb.npy", mmap_mode="r")
        return self._emb

    @property
    def done(self) -> np.ndarray:
        if self._done is None:
            p = self.data_dir / "done.npy"
            self._done = np.load(p) if p.exists() else np.zeros(len(self), bool)
        return self._done

    def candidates(self, parsed: dict, with_embeddings: bool = False, embedded_only: bool = True):
        """Rows a prompt may guess from (gates_for), optionally with their float16 vectors.
        embedded_only drops rows whose embedding has not been computed yet."""
        mask = self.gate_mask(gates_for(parsed))
        if embedded_only or with_embeddings:
            mask &= self.done
        rows = np.flatnonzero(mask)
        if not with_embeddings:
            return rows
        return rows, np.asarray(self.emb[rows])


def write_index(data_dir: Path = S.V2) -> None:
    """keyhash.npz (sorted 64-bit key hashes and their rows) and offsets.npy, one pass over terms.tsv."""
    hs, offs, pos = [], [], 0
    with open(data_dir / "terms.tsv", "rb") as fh:
        for line in fh:
            offs.append(pos)
            pos += len(line)
            hs.append(h64(line.rstrip(b"\n").split(b"\t", 1)[1].decode("utf-8")))
    h = np.array(hs, np.uint64)
    o = np.argsort(h, kind="stable")
    np.savez(data_dir / "keyhash.npz", hash=h[o], rows=o.astype(np.int64))
    if not (data_dir / "offsets.npy").exists():
        np.save(data_dir / "offsets.npy", np.array(offs, np.int64))


def load(data_dir: Path | str = S.V2) -> PoolV2:
    d = Path(data_dir)
    m = np.load(d / "meta.npz")
    return PoolV2(sources=m["sources"], tier=np.load(d / "tier.npy"), views=m["views"], zipf=m["zipf"],
                  n_words=m["n_words"], n_chars=m["n_chars"], junk=m["junk"], old_row=m["old_row"],
                  in_past=m["in_past"], info=json.loads((d / "build.json").read_text(encoding="utf-8")), data_dir=d)
