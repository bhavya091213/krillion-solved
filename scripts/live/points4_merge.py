"""Merge the five leak-free fold files into the all.npz layout of points3_extend.py (same prompt order).

Fields: P (5 groups, float16), t (raw tier, -1 rejected), rule_ok, p, ptr, fold, leaky (all False: every prompt is
out-of-fold for the acceptance model too), plus norm (candidate norm id per row; string = pack strings[rep[norm]]),
y (tier group 0..4) and acc (acceptance raw score) for later feature work.

    python scripts/live/points4_merge.py   -> data/live/points4/all.npz, all_noloo.npz, all_inner.npz
"""

from __future__ import annotations

import numpy as np

import points4_hist as P4

VARIANTS = ("base", "noloo", "inner")


def main() -> None:
    keys = ["ev_p", "ev_ptr"] + [f"ev_{k}" for k in ("t", "ok", "norms", "y", "acc")] + [f"P_{v}" for v in VARIANTS]
    fz = []
    for f in range(5):  # load each array once (NpzFile re-reads an array on every access)
        z = np.load(P4.OUT / f"fold{f}.npz")
        fz.append({k: z[k] for k in keys})
    where = {}
    for f, z in enumerate(fz):
        for i, p in enumerate(z["ev_p"].tolist()):
            where[p] = (f, i)
    dev = sorted(where)
    parts = {k: [] for k in ("t", "ok", "norms", "y", "acc") + tuple(f"P_{v}" for v in VARIANTS)}
    ptr, fold = [0], []
    for p in dev:
        f, i = where[p]
        z = fz[f]
        a, b = z["ev_ptr"][i], z["ev_ptr"][i + 1]
        for k in ("t", "ok", "norms", "y", "acc"):
            parts[k].append(z[f"ev_{k}"][a:b])
        for v in VARIANTS:
            parts[f"P_{v}"].append(z[f"P_{v}"][a:b])
        ptr.append(ptr[-1] + b - a)
        fold.append(f)
    common = dict(t=np.concatenate(parts["t"]), rule_ok=np.concatenate(parts["ok"]), p=np.array(dev),
                  ptr=np.array(ptr), fold=np.array(fold), leaky=np.zeros(len(dev), bool),
                  norm=np.concatenate(parts["norms"]), y=np.concatenate(parts["y"]), acc=np.concatenate(parts["acc"]))
    for v in VARIANTS:
        name = "all.npz" if v == "base" else f"all_{v}.npz"
        np.savez(P4.OUT / name, P=np.concatenate(parts[f"P_{v}"]), **common)
        print(f"saved {name}: {len(dev)} prompts, {ptr[-1]} rows")


if __name__ == "__main__":
    main()
