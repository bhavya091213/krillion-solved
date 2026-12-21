"""Build the pool v2 term table (no embeddings; see embed_pool_v2.py).

    .venv\\Scripts\\python scripts\\pool\\build_pool_v2.py build    # ~15-25 min, ~6-8 GB RAM
    .venv\\Scripts\\python scripts\\pool\\build_pool_v2.py retier [MIN_VIEWS]   # recompute tier.npy only

Reads the old pool (pool\\wiki\\strings.txt, meta.npz), en_titles.tsv and pool\\wikis\\<source>\\titles.txt
(untrusted text: parsed only). Writes to pool\\v2\\:
  terms.tsv     "display<TAB>key" per row (display = what to type; key = norm_key)
  meta.npz      sources uint64 (bit flags, pool_v2_sources.SOURCES), views int32 (best monthly views of any
                English title with that key, -1 unknown), junk bool, old_row int32 (row in the old pool, -1),
                zipf float16 (wordfreq, 0 unknown), n_words uint8, n_chars uint16, in_past bool
  tier.npy      uint8 gate per row (pool_v2_sources.TIER_NAMES)
  build.json    counts per source and gate
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from array import array
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_v2_sources as S  # noqa: E402

CAP = 60_000_000


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def clean(text: str) -> str:
    return " ".join(text.replace("_", " ").replace("\t", " ").split())


def display_base(title: str) -> str:
    t = clean(title)
    k = S.strip_qualifier(t)  # works on any case: regex only looks at the trailing "(...)"
    return k


class Builder:
    def __init__(self, out: Path) -> None:
        self.ghash = np.zeros(0, np.uint64)  # sorted
        self.grow = np.zeros(0, np.int64)
        self.n = 0
        self.sources = np.zeros(CAP, np.uint64)
        self.views = np.full(CAP, -1, np.int32)
        self.old_row = np.full(CAP, -1, np.int32)
        self.fh = open(out / "terms.tsv", "w", encoding="utf-8", newline="\n")
        self.report: dict[str, dict] = {}

    def add(self, name: str, hs: np.ndarray, disp: list[str], keys: list[str], views=None, old=None) -> np.ndarray:
        """hs/disp/keys aligned, already in preference order (first occurrence of a key wins the display).
        Returns the row of every input item."""
        bit = np.uint64(1 << S.BIT[name])
        u, first = np.unique(hs, return_index=True)
        pos = np.searchsorted(self.ghash, u)
        found = np.zeros(len(u), bool)
        ok = pos < len(self.ghash)
        found[ok] = self.ghash[pos[ok]] == u[ok]
        rows_u = np.empty(len(u), np.int64)
        rows_u[found] = self.grow[pos[found]]
        new = np.flatnonzero(~found)
        new = new[np.argsort(first[new], kind="stable")]  # keep source order for new rows
        rows_u[new] = self.n + np.arange(len(new))
        lines = [f"{disp[first[j]]}\t{keys[first[j]]}\n" for j in new]
        self.fh.writelines(lines)
        self.n += len(new)
        assert self.n < CAP
        self.sources[rows_u] |= bit
        if views is not None:  # input is sorted by views descending, so the first occurrence is the max
            self.views[rows_u] = np.maximum(self.views[rows_u], views[first].astype(np.int32))
        if old is not None:
            self.old_row[rows_u[new]] = old[first[new]]
        allh = np.concatenate([self.ghash, u[new]])
        allr = np.concatenate([self.grow, rows_u[new]])
        o = np.argsort(allh, kind="stable")
        self.ghash, self.grow = allh[o], allr[o]
        self.report[name] = {"titles": len(hs), "terms": int(len(u)), "new_terms": int(len(new)), "total": self.n}
        print(f"  {name:28s} titles {len(hs):>10,}  terms {len(u):>10,}  new {len(new):>10,}  total {self.n:>11,}",
              flush=True)


def collect(items, filt: bool = True):
    """items: iterable of (display, extra). Returns hashes, displays, keys, extras (filtered)."""
    hs, disp, keys, extra = array("Q"), [], [], []
    for d, x in items:
        k = S.norm_key(d)
        if filt and not S.keep_key(k):
            continue
        if not k:
            continue
        hs.append(h64(k))
        disp.append(d)
        keys.append(k)
        extra.append(x)
    return np.frombuffer(hs, np.uint64), disp, keys, extra


def old_pool(b: Builder) -> None:
    strings = (S.OLD / "strings.txt").read_text(encoding="utf-8").split("\n")[:-1]
    pv = np.load(S.OLD / "meta.npz")["pv4"][:, 1]
    order = np.argsort(-pv, kind="stable")  # most viewed string first: it wins the display
    hs, disp, keys, extra = collect(((clean(strings[i]), int(i)) for i in order), filt=False)
    b.add("wiki_pool", hs, disp, keys, old=np.array(extra, np.int32))


def en_all(b: Builder) -> None:
    def items():
        with open(S.OLD / "en_titles.tsv", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) == 5:
                    yield display_base(p[0]), int(p[2]) + int(p[3]) + int(p[4])
    hs, disp, keys, views = collect(items())
    views = np.array(views, np.int64)
    o = np.argsort(-views, kind="stable")
    disp = [disp[i] for i in o]
    keys = [keys[i] for i in o]
    b.add("en_all", hs[o], disp, keys, views=np.minimum(views[o], 2**31 - 1))


def titles_file(name: str):
    path = S.WIKIS / name / "titles.txt"
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            t = line.rstrip("\n")
            if t:
                yield display_base(t), 0


def finish(b: Builder) -> None:
    b.fh.close()
    n = b.n
    import wordfreq
    freq = wordfreq.get_frequency_dict("en", "large")
    zipf = np.zeros(n, np.float16)
    nw = np.zeros(n, np.uint8)
    nc = np.zeros(n, np.uint16)
    junk = np.zeros(n, bool)
    in_past = np.zeros(n, bool)
    past = past_keys()
    with open(S.V2 / "terms.tsv", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            d, k = line.rstrip("\n").split("\t")
            nw[i] = min(255, d.count(" ") + 1)
            nc[i] = min(65535, len(d))
            junk[i] = S.is_junk(k)
            in_past[i] = k in past
            words = k.split()
            fs = [freq.get(w, 0.0) for w in words]
            if all(fs):
                f = 1.0 / sum(1.0 / x for x in fs)  # wordfreq's phrase combination (no extra penalty)
                zipf[i] = np.log10(f) + 9
    np.savez(S.V2 / "meta.npz", sources=b.sources[:n], views=b.views[:n], junk=junk, old_row=b.old_row[:n],
             zipf=zipf, n_words=nw, n_chars=nc, in_past=in_past)


def past_keys() -> set[str]:
    """norm keys of answers of every non-test prompt (test ids in split.json are never read)."""
    split = json.loads((S.ROOT / "data/dataset/split.json").read_text(encoding="utf-8"))
    test = set(split["test"])
    keys = set()
    with open(S.ROOT / "data/dataset/prompts.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["id"] not in test:
                keys.update(S.norm_key(a) for a in r["answers"])
    return keys


def retier(min_views: int) -> dict:
    m = np.load(S.V2 / "meta.npz")
    t = S.tiers(m["sources"], m["views"], m["junk"], min_views)
    np.save(S.V2 / "tier.npy", t)
    src = m["sources"]
    per_source = {}
    for name, _ in S.SOURCES:
        has = (src & np.uint64(1 << S.BIT[name])) != 0
        per_source[name] = {"terms": int(has.sum()),
                            "by_tier": {S.TIER_NAMES[g]: int((has & (t == g)).sum()) for g in range(5)}}
    info = {"terms": int(len(t)), "en_default_min_views": min_views,
            "per_tier": {S.TIER_NAMES[g]: int((t == g).sum()) for g in range(5)}, "per_source": per_source}
    path = S.V2 / "build.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(info)
    path.write_text(json.dumps(old, indent=1), encoding="utf-8")
    print(json.dumps(info["per_tier"]), flush=True)
    return info


def build() -> int:
    S.V2.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    b = Builder(S.V2)
    old_pool(b)
    en_all(b)
    for name, _ in S.SOURCES[2:]:
        hs, disp, keys, _ = collect(titles_file(name))
        b.add(name, hs, disp, keys)
    finish(b)
    (S.V2 / "build.json").write_text(json.dumps({"build": b.report, "seconds": round(time.monotonic() - started)},
                                                indent=1), encoding="utf-8")
    retier(S.EN_DEFAULT_MIN_VIEWS)
    print(f"done {b.n:,} terms in {time.monotonic() - started:.0f}s", flush=True)
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        return build()
    if len(sys.argv) >= 2 and sys.argv[1] == "retier":
        retier(int(sys.argv[2]) if len(sys.argv) > 2 else S.EN_DEFAULT_MIN_VIEWS)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
