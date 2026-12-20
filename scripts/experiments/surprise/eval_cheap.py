"""Evaluate cheap surprise features + recognition x surprise lift tables (experiment `surprise`).

Prints (dev prompts only) the Krillion lift on a recognition-by-surprise grid, builds
out-of-fold 2-D lift features, and runs the shared harness on several variants.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
from harness import evaluate, load_labels  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "surprise"


def setup():
    meta = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    ranges, col = meta["ranges"], {c: i for i, c in enumerate(meta["columns"])}
    n = ranges[list(ranges)[-1]][1]
    weight = np.zeros(n, dtype=np.float64)
    gem = np.zeros(n, dtype=bool)
    fold_of = np.full(n, -1, dtype=np.int8)  # -1 = not dev
    labels = load_labels()
    for f, fold in enumerate(split["dev_folds"]):
        for pid in fold:
            s, e = ranges[pid]
            if labels[pid].any():
                weight[s:e] = 1.0 / (e - s)
            gem[s:e] = labels[pid]
            fold_of[s:e] = f
    return ranges, col, weight, gem, fold_of


def bin_of(x: np.ndarray, nb: int) -> np.ndarray:
    return np.clip((np.nan_to_num(x, nan=0.0) * nb).astype(int), 0, nb - 1)


def lift_grid(bx, by, w, y, mask, nb, prior=20.0):
    cell = bx * nb + by
    wt = np.bincount(cell[mask], weights=w[mask], minlength=nb * nb)
    wy = np.bincount(cell[mask], weights=(w * y)[mask], minlength=nb * nb)
    rate = wy.sum() / wt.sum()
    # shrink towards the overall rate; prior measured in "prompt-equivalents" of weight
    return ((wy + prior * rate * 0.01) / (wt + prior * 0.01)) / rate


def print_grid(name, rx, sx, w, y, dev, nb=5):
    g = lift_grid(bin_of(rx, nb), bin_of(sx, nb), w, y, dev, nb, prior=0.0).reshape(nb, nb)
    print(f"\nKrillion lift (dev): rows = recognition pv_best_pct quintile (low->high), cols = {name} quintile (low->high)")
    for i in range(nb):
        print("  R%d  " % (i + 1) + " ".join(f"{v:5.2f}" for v in g[i]))


def oof_lift(rx, sx, w, y, fold_of, nb=10):
    bx, by = bin_of(rx, nb), bin_of(sx, nb)
    cell = bx * nb + by
    out = np.empty(len(rx), dtype=np.float32)
    dev = fold_of >= 0
    out[~dev] = lift_grid(bx, by, w, y, dev, nb)[cell[~dev]]
    for f in range(5):
        tr, te = dev & (fold_of != f), fold_of == f
        out[te] = lift_grid(bx, by, w, y, tr, nb)[cell[te]]
    return np.log(out)


def main() -> None:
    ranges, col, w, gem, fold_of = setup()
    base = np.load(DATA / "features.npy", mmap_mode="r")
    cheap = np.load(OUT / "block_cheap.npy")
    names = json.loads((OUT / "columns_cheap.json").read_text(encoding="utf-8"))
    c = {n: i for i, n in enumerate(names)}
    dev = fold_of >= 0
    y = gem.astype(np.float64)
    rec = np.asarray(base[:, col["pv_best_pct"]])
    surprises = {
        "1-cos_prompt_pct": 1 - np.asarray(base[:, col["cos_prompt_pct"]]),
        "1-cos_centroid_pct": 1 - np.asarray(base[:, col["cos_centroid_pct"]]),
        "1-obv_cent_cos_pct": 1 - cheap[:, c["obv_cent_cos_pct"]],
        "1-obv_max_cos_pct": 1 - cheap[:, c["obv_max_cos_pct"]],
    }
    for name, s in surprises.items():
        print_grid(name, rec, s, w, y, dev)
    lifts = np.stack([oof_lift(rec, s, w, y, fold_of) for s in surprises.values()], axis=1)
    np.save(OUT / "block_lift_cheap.npy", lifts)
    (OUT / "columns_lift_cheap.json").write_text(json.dumps([f"lift_pv_x_{n}" for n in surprises]), encoding="utf-8")

    results = {}
    variants = {
        "cheap: all 12": {"cheap": cheap},
        "cheap: obvious-set distances only": {"cheap": cheap[:, :4]},
        "cheap: gaps + products only": {"cheap": cheap[:, 4:]},
        "lift: OOF 2-D recognition x surprise": {"lift": lifts},
        "cheap + lift": {"cheap": cheap, "lift": lifts},
    }
    for label, blocks in variants.items():
        r = evaluate(blocks, label=label)
        results[label] = r["summary"]["all"]
        top = list(r["importance"].items())[:6]
        print("  top gain:", ", ".join(f"{k} {100 * v:.1f}%" for k, v in top), flush=True)
    (OUT / "results_cheap.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
