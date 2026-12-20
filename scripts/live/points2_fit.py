"""Fold fits of the points2 target variants (out-of-fold predictions on the 300 evaluation prompts).

Same protocol as points_eval.oof: 5 fits, each with one dev fold left out; an evaluation prompt is scored
by the fit that excluded its fold. Fold models are kept (data/live/points2/folds/) for the generator test.

    python scripts/live/points2_fit.py [names ...]     -> data/live/points2/oof_<name>.npy
    python scripts/live/points2_fit.py --final names   -> data/models/points2/<name>.txt (all rows)
"""

from __future__ import annotations

import sys
import time

import numpy as np

import points_data as PD
import points2_model as P2

OUT = PD.OUT.parent / "points2"
FOLDS = OUT / "folds"


def oof(name: str, tr: dict, ev: dict) -> None:
    path = OUT / f"oof_{name}.npy"
    if path.exists():
        print(f"{name}: cached", flush=True)
        return
    row_fold = np.repeat(ev["fold"], np.diff(ev["ptr"]))
    P = None
    for j in range(5):
        t = time.time()
        m = tr["fold"] != j
        b = P2.fit(name, tr["X"][m], tr["y"][m], tr["w"][m])
        b.save_model(str(FOLDS / f"{name}_f{j}.txt"))
        r = row_fold == j
        pr = P2.predict(b, ev["X"][r])
        if P is None:
            P = np.zeros((len(row_fold),) + pr.shape[1:])
        P[r] = pr
        print(f"  {name} fold {j}: {time.time() - t:.0f}s", flush=True)
    np.save(path, P)


def main() -> None:
    args = sys.argv[1:]
    final = "--final" in args
    names = [a for a in args if not a.startswith("--")] or list(P2.SPECS)
    FOLDS.mkdir(parents=True, exist_ok=True)
    tr = dict(np.load(PD.OUT / "train.npz"))
    if final:
        P2.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for n in names:
            t = time.time()
            P2.fit(n, tr["X"], tr["y"], tr["w"]).save_model(str(P2.MODEL_DIR / f"{n}.txt"))
            print(f"final {n}: {time.time() - t:.0f}s", flush=True)
        return
    ev = dict(np.load(PD.OUT / "eval.npz"))
    for n in names:
        oof(n, tr, ev)


if __name__ == "__main__":
    main()
