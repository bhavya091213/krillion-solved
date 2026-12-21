"""Novel-Krillion recall of the re-ranked Wikipedia list (Krillion key not accepted by any other dev prompt).

    python novel.py   (reads ranked_wiki.npz: re-ranker top 2,000 per prompt)
"""

from __future__ import annotations

import numpy as np

import rcommon as R
import rerank as RR


def main() -> None:
    D = R.load()
    import wiki_pool
    pool = wiki_pool.load()
    z = np.load(R.BIG / "ranked_wiki.npz", allow_pickle=True)
    owners: dict[str, set] = {}
    for p in range(len(D["ids"])):
        for k in RR.truth(D, p):
            owners.setdefault(k, set()).add(p)
    for order in ("acc", "deep"):
        hit = {500: 0, 2000: 0}
        n = 0
        for p, rows in enumerate(z[order]):
            t = RR.truth(D, p)
            novel = {k for k, v in t.items() if v == 5 and not (owners[k] - {p} - set(D["twins"][p]))}
            if not novel:
                continue
            n += len(novel)
            keys = [R.name_key(pool.strings[int(r)]) for r in rows]
            for N in hit:
                hit[N] += len(novel & set(keys[:N]))
        print(order, "novel Krillions", n, {N: round(100 * h / n, 1) for N, h in hit.items()})


if __name__ == "__main__":
    main()
