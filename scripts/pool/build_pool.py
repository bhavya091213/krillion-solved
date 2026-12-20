"""Build the Wikipedia candidate pool from the scan output (scan_wiki.py).

  python build_pool.py floors          -> pass 1 only: pool size at several view floors
  python build_pool.py build [FLOOR]   -> full build (default floor: DEFAULT_FLOOR)

A pool string is the name a player would type: the article title with underscores turned
into spaces and any trailing "(qualifier)" removed, deduplicated by scripts/pageviews.py
name_key (lower case, collapsed whitespace). A string enters the pool when its most viewed
matching article (exact or "(qualifier)" variant, all access types) has at least FLOOR views
in the month, i.e. the same quantity as pageviews.npy column 1.

Writes under D:\\Data\\krillion-solved\\pool\\wiki\\ (see wiki_pool.py for the format):
  strings.txt, meta.npz, exact_csr.npz, fuzzy_csr.npz, brackets.txt, build.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from array import array
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "wikidepth"))
from keys import fuzzy_key  # noqa: E402
from keys import split_title as raw_split  # noqa: E402
from pageviews import name_key, split_title  # noqa: E402

OUT = Path(r"D:\Data\krillion-solved\pool\wiki")
TSV = OUT / "en_titles.tsv"
OTHER = OUT / "other_keys.bin"
OTHER_DTYPE = np.dtype([("h", "<u8"), ("lang", "<u2"), ("views", "<u4")])
PROMPTS = ROOT / "data" / "dataset" / "prompts.jsonl"
GATE = 5
DEFAULT_FLOOR = 10
FLOORS = (5, 8, 10, 20, 30, 50, 100, 200)
MAX_CHARS = 80
OTHER_CHUNK = 20_000_000

JUNK_PREFIX = re.compile(
    r"^(lists? of|index of|outline of|glossary of|timeline of|bibliography of|deaths in|"
    r"main page$|list(s)? and|table of|comparison of)", re.I)
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
JUNK_DATE = re.compile(rf"^(({MONTHS}) \d{{1,2}}|\d{{1,2}} ({MONTHS})|({MONTHS}) \d{{4}})$")
JUNK_YEAR_IN = re.compile(r"^\d{3,4}s?( bc| ad)?( in | at the |[–-]\d{2,4} )")
JUNK_YEAR_LED = re.compile(r"^\d{4}s? ")  # "1992 ... election": 0 of 1,628 dev Krillions
RAW_VARIANT = re.compile(r"^(.*\S)\s+\(([^()]+)\)$")  # pageviews.py VARIANT_PATTERN, case kept
HAS_LETTER = re.compile(r"[^\W\d_]")


def is_junk(key: str) -> bool:
    """key is a name_key (lower case)."""
    return (len(key) > MAX_CHARS or not HAS_LETTER.search(key) or bool(JUNK_PREFIX.match(key))
            or bool(JUNK_DATE.match(key)) or bool(JUNK_YEAR_IN.match(key)) or bool(JUNK_YEAR_LED.match(key)))


def display_base(title: str) -> str:
    """Title text with the trailing "(qualifier)" removed exactly where pageviews.split_title
    removes it, so name_key(display_base(t)) == split_title(t)[0]."""
    text = " ".join(title.replace("_", " ").split())
    match = RAW_VARIANT.match(text)
    return match.group(1) if match else text


def key_hash(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little")


def read_tsv():
    with TSV.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 5:
                continue
            yield parts[0], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])


def pass1() -> dict[str, int]:
    """name_key -> most views of any single title mapping to it (titles >= GATE only)."""
    best: dict[str, int] = {}
    started = time.monotonic()
    for n, (title, _pid, d, m, a) in enumerate(read_tsv()):
        total = d + m + a
        if total < GATE:
            continue
        base, _ = split_title(title)
        if best.get(base, 0) < total:
            best[base] = total
        if n % 5_000_000 == 0:
            print(f"  pass1 {n // 1_000_000}M titles, {len(best)} keys, {time.monotonic() - started:.0f}s", flush=True)
    return best


def floor_table(best: dict[str, int]) -> dict[int, dict[str, int]]:
    values = np.fromiter((v for k, v in best.items() if not is_junk(k)), np.int64)
    junk = len(best) - len(values)
    table = {f: {"strings": int((values >= f).sum())} for f in FLOORS}
    print(f"keys >= gate {len(best)}, junk removed {junk}")
    for f, row in table.items():
        print(f"  floor {f:>4}: {row['strings']:>9,} strings")
    return table


class Csr:
    """Rows (owner, bracket id, counts...) collected in compact arrays."""

    def __init__(self, width: int) -> None:
        self.owner = array("i")
        self.bid = array("i")
        self.counts = [array("q") for _ in range(width)]

    def add(self, owner: int, bid: int, *counts: int) -> None:
        self.owner.append(owner)
        self.bid.append(bid)
        for column, value in zip(self.counts, counts):
            column.append(value)

    def finish(self, n_owners: int) -> dict[str, np.ndarray]:
        owner = np.frombuffer(self.owner, np.int32)
        bid = np.frombuffer(self.bid, np.int32)
        counts = np.stack([np.frombuffer(c, np.int64) for c in self.counts], 1)
        order = np.lexsort((bid, owner))
        owner, bid, counts = owner[order], bid[order], counts[order]
        new = np.ones(len(owner), bool)
        new[1:] = (owner[1:] != owner[:-1]) | (bid[1:] != bid[:-1])
        starts = np.flatnonzero(new)
        summed = np.add.reduceat(counts, starts, axis=0) if len(starts) else counts[:0]
        owner, bid = owner[starts], bid[starts]
        ptr = np.zeros(n_owners + 1, np.int64)
        np.add.at(ptr, owner + 1, 1)
        return {"ptr": np.cumsum(ptr), "bid": bid.astype(np.int32),
                "views": np.minimum(summed, 2**32 - 1).astype(np.uint32)}


def past_answer_keys() -> set[str]:
    keys: set[str] = set()
    with PROMPTS.open(encoding="utf-8") as handle:
        for line in handle:
            keys.update(name_key(a) for a in json.loads(line)["answers"])
    return keys


def pass2(index: dict[str, int], fz_index: dict[str, int]):
    """Exact (pageviews.py) and fuzzy (wikidepth) aggregation over ALL titles, plus display."""
    n = len(index)
    disp_views = np.zeros(n, np.int64)
    display: list[str] = [""] * n
    best_bid = np.full(n, -1, np.int32)
    best_pid = np.full(n, -1, np.int64)
    brackets: dict[str, int] = {"": 0}
    exact, fuzzy = Csr(1), Csr(3)
    started = time.monotonic()
    for count, (title, pid, d, m, a) in enumerate(read_tsv()):
        total = d + m + a
        whole = name_key(title)
        base, bracket = split_title(title)
        for name, variant in {(whole, ""), (base, bracket)}:
            i = index.get(name)
            if i is None:
                continue
            bid = brackets.setdefault(variant, len(brackets))
            exact.add(i, bid, total)
            if name == base and total > disp_views[i]:
                disp_views[i] = total
                display[i] = display_base(title)
                best_bid[i] = brackets.setdefault(bracket, len(brackets))
                best_pid[i] = pid
        rbase, rbracket = raw_split(title)
        for name, variant in {(fuzzy_key(title), ""), (fuzzy_key(rbase), rbracket)}:
            f = fz_index.get(name)
            if f is not None:
                fuzzy.add(f, brackets.setdefault(variant, len(brackets)), d, m, a)
        if count % 5_000_000 == 0:
            print(f"  pass2 {count // 1_000_000}M titles, {time.monotonic() - started:.0f}s", flush=True)
    return display, best_bid, best_pid, exact.finish(n), fuzzy.finish(len(fz_index)), brackets


def other_languages(fz_keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per fuzzy key: distinct non-English Wikipedias with that fuzzy title, and their views."""
    hashes = np.array([key_hash(k) for k in fz_keys], np.uint64)
    order = np.argsort(hashes)
    sorted_h = hashes[order]
    raw = np.memmap(OTHER, OTHER_DTYPE, mode="r")
    pairs_f, pairs_l, views = [], [], np.zeros(len(fz_keys), np.int64)
    for start in range(0, len(raw), OTHER_CHUNK):
        chunk = np.array(raw[start:start + OTHER_CHUNK])
        pos = np.searchsorted(sorted_h, chunk["h"])
        pos = np.minimum(pos, len(sorted_h) - 1)
        hit = sorted_h[pos] == chunk["h"]
        f = order[pos[hit]]
        np.add.at(views, f, chunk["views"][hit].astype(np.int64))
        pairs_f.append(f.astype(np.int64))
        pairs_l.append(chunk["lang"][hit].astype(np.int64))
    combo = np.unique(np.concatenate(pairs_f) * 4096 + np.concatenate(pairs_l)) if pairs_f else np.array([], np.int64)
    langs = np.bincount(combo // 4096, minlength=len(fz_keys)).astype(np.int16)
    return langs, views


def build(floor: int) -> int:
    started = time.monotonic()
    best = pass1()
    table = floor_table(best)
    kept = sorted(k for k, v in best.items() if v >= floor and not is_junk(k))
    del best
    index = {k: i for i, k in enumerate(kept)}
    fz_index: dict[str, int] = {}
    fz_of = np.empty(len(kept), np.int32)
    for i, k in enumerate(kept):
        fz_of[i] = fz_index.setdefault(fuzzy_key(k), len(fz_index))
    print(f"pass1 kept {len(kept)} strings ({len(fz_index)} fuzzy keys), {time.monotonic() - started:.0f}s", flush=True)

    display, best_bid, best_pid, exact, fuzzy, brackets = pass2(index, fz_index)
    print(f"pass2 done, {len(brackets)} brackets, {time.monotonic() - started:.0f}s", flush=True)

    # pageviews.npy columns 0-3 (column 4 depends on the prompt; wiki_pool computes it)
    exact["views"] = exact["views"][:, 0]
    ptr, views = exact["ptr"], exact["views"].astype(np.int64)
    plain = np.zeros(len(kept), np.int64)
    is_plain = exact["bid"] == 0
    owner = np.repeat(np.arange(len(kept)), np.diff(ptr))
    plain[owner[is_plain]] = views[is_plain]
    best_any = np.maximum.reduceat(views, ptr[:-1]) if len(views) else np.zeros(len(kept), np.int64)
    n_var = np.bincount(owner[~is_plain], minlength=len(kept))
    final = best_any >= floor  # recheck on exact per-variant sums
    pv4 = np.stack([np.log10(1 + plain), np.log10(1 + best_any), n_var, np.ones(len(kept))], 1).astype(np.float32)

    past = past_answer_keys()
    in_past = np.array([k in past for k in kept])
    langs, langs_views = other_languages(list(fz_index))
    print(f"other languages done, {time.monotonic() - started:.0f}s", flush=True)

    # keep only rows passing the final floor; remap everything
    keep_idx = np.flatnonzero(final)
    remap = np.full(len(kept), -1, np.int64)
    remap[keep_idx] = np.arange(len(keep_idx))
    sub_ptr = np.concatenate([[0], np.cumsum(np.diff(ptr)[keep_idx])])
    sel = np.flatnonzero(final[owner])

    bad = sum(1 for i in keep_idx if name_key(display[i]) != kept[i])
    assert bad == 0, f"{bad} display strings do not map back to their key"
    (OUT / "strings.txt").write_text("\n".join(display[i] for i in keep_idx) + "\n", encoding="utf-8")
    bracket_list = [""] * len(brackets)
    for text, i in brackets.items():
        bracket_list[i] = text
    (OUT / "brackets.txt").write_text("\n".join(bracket_list) + "\n", encoding="utf-8")
    np.savez(OUT / "meta.npz", pv4=pv4[keep_idx], in_past=in_past[keep_idx], fuzzy_id=fz_of[keep_idx],
             best_bracket=best_bid[keep_idx], best_page_id=best_pid[keep_idx],
             langs=langs, langs_views=langs_views)
    np.savez(OUT / "exact_csr.npz", ptr=sub_ptr, bid=exact["bid"][sel], views=exact["views"][sel])
    np.savez(OUT / "fuzzy_csr.npz", ptr=fuzzy["ptr"], bid=fuzzy["bid"], views=fuzzy["views"])
    info = {"floor": floor, "gate": GATE, "strings": int(len(keep_idx)), "fuzzy_keys": len(fz_index),
            "brackets": len(brackets), "in_past": int(in_past[keep_idx].sum()), "floor_table": table,
            "dump": "pageviews-202611-user.bz2", "seconds": round(time.monotonic() - started)}
    (OUT / "build.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info), flush=True)
    return 0


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("floors", "build"):
        print(__doc__)
        return 1
    if sys.argv[1] == "floors":
        floor_table(pass1())
        return 0
    return build(int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_FLOOR)


if __name__ == "__main__":
    sys.exit(main())
