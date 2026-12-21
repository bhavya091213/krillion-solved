"""Foreign-kind measurement on OOF rows (points5_kind.py features), fold-honest.

    python scripts/live/points5_kind_eval.py measure hardera [hardera_kind]   -> rates + calibration by group
    python scripts/live/points5_kind_eval.py examples hardera hardera_kind     -> prompts whose top tries changed most

A candidate is FOREIGN when it has source neighbours and none of them shares the query's head noun (kind_same == 0);
POOL when it has no source neighbour (embedding pool only); SAME otherwise.
"""

from __future__ import annotations

import json
import sys

import numpy as np

import history as H
import points5_eval as E
import points5_hist as P5
import points5_kind as KD


def kind_oof(suffix: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Kind features in the oof_<v><suffix>.npz row order (prompts sorted by id, as points5_fit writes them)."""
    splits = ["fwd"] if suffix == "_fwd" else ["0", "1", "2", "3", "4"]
    parts = []
    for s in splits:
        ev = np.load(P5.OUT / f"rows_{s}.npz")
        ptr, ps = ev["ev_ptr"], ev["ev_p"]
        Kev = np.load(P5.OUT / f"kind_{s}.npz")["ev_K"]
        parts += [(int(p), Kev[ptr[i]:ptr[i + 1]]) for i, p in enumerate(ps)]
    parts.sort(key=lambda x: x[0])
    return np.array([p for p, _ in parts]), np.vstack([k for _, k in parts])


def groups(Kf: np.ndarray) -> np.ndarray:
    """0 same, 1 foreign, 2 pool-only."""
    g = np.zeros(len(Kf), np.int8)
    has = np.isfinite(Kf[:, 0])
    g[has & (Kf[:, 2] == 0)] = 1
    g[~has] = 2
    return g


def measure(names: list[str], suffix: str = "") -> dict:
    pack = H.load()
    kp, Kf = kind_oof(suffix)
    g = groups(Kf)
    res = {}
    for v in names:
        d = E.load(v + suffix)
        assert np.array_equal(d["p"], kp)
        _, rows16 = E.outcomes(d)
        pk = E.pools(pack, d["p"])
        pa = d["P"][:, 1:].astype(np.float64).sum(1)
        acc = d["t"] >= 0
        top = []  # top 16 rows per prompt by P(accepted)
        for i in range(len(d["p"])):
            s = slice(d["ptr"][i], d["ptr"][i + 1])
            top.append(d["ptr"][i] + np.argsort(-pa[s])[:16])
        r = {}
        for pool in ("R", "all"):
            m = np.flatnonzero(pk["masks"][pool])
            for lab, sel in (("dp16", rows16), ("topP16", top)):
                rows = np.concatenate([sel[i] for i in m])
                gr = g[rows]
                out = dict(n=int(len(rows)))
                for gi, gn in enumerate(("same", "foreign", "pool")):
                    x = rows[gr == gi]
                    out[gn] = dict(share=float(len(x) / len(rows)), pred=float(pa[x].mean()) if len(x) else None,
                                   obs=float(acc[x].mean()) if len(x) else None)
                # prompts with at least one foreign try
                out["prompts_any_foreign"] = float(np.mean([(g[sel[i]] == 1).any() for i in m]))
                r[f"{pool}_{lab}"] = out
        res[v] = r
    return res


def examples(a: str, b: str, n: int = 4) -> None:
    pack = H.load()
    kp, Kf = kind_oof()
    g = groups(Kf)
    da, db = E.load(a), E.load(b)
    _, ra = E.outcomes(da)
    _, rb = E.outcomes(db)
    pk = E.pools(pack, da["p"])
    norm_str = lambda r: pack["strings"][pack["rep"][int(np.load(P5.OUT / f"oof_{a}.npz")["norm"][r])]]
    diff = [(int((g[ra[i]] == 1).sum() - (g[rb[i]] == 1).sum()), i) for i in np.flatnonzero(pk["masks"]["all"])]
    diff.sort(reverse=True)
    norms = np.load(P5.OUT / f"oof_{a}.npz")["norm"]
    for dd, i in diff[:n]:
        p = int(da["p"][i])
        show = lambda rows, d: [f"{pack['strings'][pack['rep'][int(norms[r])]]}{'*' if g[r] == 1 else ''}"
                                f"({'+' if d['t'][r] >= 0 else '-'})" for r in rows[:6]]
        print(f"{pack['texts'][p]} | foreign in 16: {int((g[ra[i]] == 1).sum())} -> {int((g[rb[i]] == 1).sum())}")
        print("   before:", ", ".join(show(ra[i], da)))
        print("   after: ", ", ".join(show(rb[i], db)))


def main() -> None:
    if sys.argv[1] == "measure":
        suffix = "_fwd" if "--fwd" in sys.argv else ""
        names = [x for x in sys.argv[2:] if not x.startswith("--")]
        res = measure(names, suffix)
        (P5.OUT / f"kind_measure_{'_'.join(names)}{suffix}.json").write_text(json.dumps(res, indent=1), "utf-8")
        for v, r in res.items():
            for k, o in r.items():
                print(v, k, f"n={o['n']} any_foreign={o['prompts_any_foreign']:.2f} | " + " | ".join(
                    f"{gn} {o[gn]['share']:.3f} pred {o[gn]['pred'] or 0:.3f} obs {o[gn]['obs'] or 0:.3f}"
                    for gn in ("same", "foreign", "pool")))
    elif sys.argv[1] == "examples":
        examples(sys.argv[2], sys.argv[3])


if __name__ == "__main__":
    main()
