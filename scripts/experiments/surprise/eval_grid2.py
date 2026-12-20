"""Recognition (absolute page views) x surprise grids by set size, plus OOF 3-D lift features.

pv_best_pct turned out to be a poor recognition axis for a grid (its low end mixes no-article
answers with low-view articles, differently per set size), so recognition here is the absolute
pv_best_log in fixed bins, and every table is split by set-size band.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
sys.path.insert(0, str(Path(__file__).parent))
from eval_cheap import setup  # noqa: E402
from harness import evaluate  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "surprise"
REC_EDGES = [1e-6, 1.5, 2.5, 3.5]  # pv_best_log: none | <=1.5 | 1.5-2.5 | 2.5-3.5 | >3.5
REC_NAMES = ["no art", "<30/mo", "30-300", "300-3k", ">3k/mo"]
SIZE_EDGES = [100, 1000]
SIZE_NAMES = ["set <100", "set 100-999", "set >=1000"]
NS = 5


def cells(rec_log, surprise, size_band):
    r = np.digitize(rec_log, REC_EDGES)
    s = np.clip((np.nan_to_num(surprise) * NS).astype(int), 0, NS - 1)
    return (size_band * len(REC_NAMES) + r) * NS + s


def table(cell, w, y, mask, ncell, prior=0.5):
    wt = np.bincount(cell[mask], weights=w[mask], minlength=ncell)
    wy = np.bincount(cell[mask], weights=(w * y)[mask], minlength=ncell)
    rate = wy.sum() / wt.sum()
    return (wy + prior * rate) / (wt + prior) / rate, wt


def main() -> None:
    ranges, col, w, gem, fold_of = setup()
    base = np.load(DATA / "features.npy", mmap_mode="r")
    cheap = np.load(OUT / "block_cheap.npy")
    names = json.loads((OUT / "columns_cheap.json").read_text(encoding="utf-8"))
    c = {n: i for i, n in enumerate(names)}
    size = np.zeros(len(w), dtype=np.int64)
    for s, e in ranges.values():
        size[s:e] = np.digitize(e - s, SIZE_EDGES)
    rec = np.asarray(base[:, col["pv_best_log"]])
    y = gem.astype(np.float64)
    dev = fold_of >= 0
    ncell = len(SIZE_NAMES) * len(REC_NAMES) * NS
    surprises = {
        "1-obv_cent_cos_pct": 1 - cheap[:, c["obv_cent_cos_pct"]],
        "1-cos_prompt_pct": 1 - np.asarray(base[:, col["cos_prompt_pct"]]),
        "1-cos_centroid_pct": 1 - np.asarray(base[:, col["cos_centroid_pct"]]),
    }
    feats = []
    for name, sx in surprises.items():
        cell = cells(rec, sx, size)
        lift, wt = table(cell, w, y, dev, ncell, prior=0.0)
        lift, wt = lift.reshape(3, 5, NS), wt.reshape(3, 5, NS)
        print(f"\nKrillion lift (dev), surprise = {name} quintile (low -> high); recognition = monthly page views")
        for b, bname in enumerate(SIZE_NAMES):
            print(f"  {bname}")
            for r, rname in enumerate(REC_NAMES):
                print(f"    {rname:8s} " + " ".join(f"{v:5.2f}" for v in lift[b, r]) + f"   (row share {wt[b, r].sum() / wt[b].sum():.2f})")
        out = np.empty(len(w), dtype=np.float32)
        out[~dev] = table(cell, w, y, dev, ncell)[0][cell[~dev]]
        for f in range(5):
            out[fold_of == f] = table(cell, w, y, dev & (fold_of != f), ncell)[0][cell[fold_of == f]]
        feats.append(np.log(out))
    lift3 = np.stack(feats, axis=1)
    np.save(OUT / "block_lift3.npy", lift3)
    (OUT / "columns_lift3.json").write_text(json.dumps([f"lift3_{n}" for n in surprises]), encoding="utf-8")
    results = {}
    for label, blocks in {
        "lift3: OOF size x views x surprise": {"lift3": lift3},
        "cheap + lift3": {"cheap": cheap, "lift3": lift3},
    }.items():
        r = evaluate(blocks, label=label)
        results[label] = r["summary"]["all"]
        print("  top gain:", ", ".join(f"{k} {100 * v:.1f}%" for k, v in list(r["importance"].items())[:6]), flush=True)
    (OUT / "results_grid2.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
