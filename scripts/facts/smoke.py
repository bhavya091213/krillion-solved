"""Smoke check: load time / memory, override-class labels, a few general-knowledge queries (no game answers).

    python scripts/facts/smoke.py [--max-shards N]  -> data/experiments/facts/smoke.log (stdout)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fx_exec import Engine  # noqa: E402
from fx_index import FX  # noqa: E402
from fx_parse import CLASSES, parse_fact  # noqa: E402

def rss_gb() -> float:
    """Peak working set of this process (Windows, ctypes; no extra package)."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                   [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = PMC()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    ps = ctypes.WinDLL("psapi")
    ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PeakWorkingSetSize / 2**30


CHECKS = ["Name a country that ranks in its continent's top 5 by population", "Name a position in baseball",
          "Name a film directed by Christopher Nolan", "Name a city in Texas", "Name a river in Africa",
          "Name a French painter", "Name a country in the European Union", "Name a team in the NBA",
          "Name the capital city of a European country", "Name a city with more than 10 million people",
          "Name a country bigger than the UK but smaller than Egypt, by area", "Name a Beatles song",
          "Name a film released in the 1990s", "Name a song recorded by Coldplay", "Name a Harry Potter character"]


def main() -> None:
    ms = int(sys.argv[sys.argv.index("--max-shards") + 1]) if "--max-shards" in sys.argv else None
    t0 = time.time()
    fx = FX.load(max_shards=ms)
    print(f"load {time.time() - t0:.1f}s, {len(fx.qid):,} rows, {len(fx.shards)} shards, frac {fx.frac:.3f}, "
          f"rss {rss_gb():.2f} GB", flush=True)
    eng = Engine(fx)
    seen = set()
    for name, d in CLASSES.items():
        for q in d.get("p31", []) + d.get("occ", []):
            if q in seen:
                continue
            seen.add(q)
            r = fx.row(q)
            print(f"  class Q{q} {name!r} -> {fx.labels[r] if r is not None else 'MISSING'}")
    for text in CHECKS:
        t1 = time.time()
        q = parse_fact(text)
        res = eng.run(q)
        dt = time.time() - t1
        if res is None:
            print(f"{text[5:60]!r}: no result ({'no query' if q is None else 'unresolved'}) {dt:.1f}s", flush=True)
            continue
        top = [(fx.labels[r], res.rank.get(int(r))) if res.rank else fx.labels[r] for r in res.rows[:6]]
        print(f"{text[5:60]!r}: n={len(res.rows)} {dt:.1f}s top={top}", flush=True)
    print(f"rss {rss_gb():.2f} GB total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
