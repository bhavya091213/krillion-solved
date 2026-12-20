"""Run one model configuration in 5-fold CV (out-of-fold, dev only) or fit on all dev prompts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import cvlib as C

_CACHE: dict = {}


def shared():
    if "base" not in _CACHE:
        _CACHE["base"] = C.base_matrix()
        _CACHE["tiers"], _CACHE["quips"] = C.dev_labels()
    return _CACHE["base"], _CACHE["tiers"], _CACHE["quips"]


def label_free(blocks: list[str]) -> tuple[np.ndarray, list[str]]:
    base, _, _ = shared()
    parts, names = [base], list(C.BASE_COLS)
    for spec in blocks:
        key = ("block", spec)
        if key not in _CACHE:
            _CACHE[key] = C.load_block(spec)
        arr, nm = _CACHE[key]
        parts.append(arr)
        names += nm
    return (np.hstack(parts) if len(parts) > 1 else base), names


def fitted_maker(fitted: list[str], build: int, aux_blocks=()):
    base, tiers, quips = shared()
    makers, names = [], []
    if "aux" in fitted:
        key = ("aux", build, tuple(aux_blocks))
        if key not in _CACHE:
            X = label_free(list(aux_blocks))[0] if aux_blocks else base
            tag = "_" + "_".join(Path(b.split(".npy:")[0]).stem if "/" in b or "\\" in b else b for b in aux_blocks) if aux_blocks else ""
            _CACHE[key] = C.Aux(X, tiers, quips, seed=build, tag=tag)
        makers.append((_CACHE[key], 3))
        names += C.AUX_NAMES
    if "lift" in fitted:
        if "lift" not in _CACHE:
            _CACHE["lift"] = C.Lift(base, tiers)
        makers.append((_CACHE["lift"], 4))
        names += C.Lift.NAMES

    def make(outer):
        if not makers:
            return None
        return np.hstack([C.nested(m, outer, k) for m, k in makers])
    return make, names


def _rows(L, F, rows, keep=None):
    X = L[rows] if F is None else np.hstack([L[rows], F[rows]])
    return X if keep is None else X[:, keep]


def _train(L, F, pids, tiers, seed, kind, select):
    rng = np.random.default_rng(seed)
    rows, y, w, groups = C.sample_rows(pids, tiers, rng)
    Xtr = _rows(L, F, rows)
    model = C.train_ranker(Xtr, y, w, groups, seed, kind)
    keep = None
    if select is not None:  # in-fold feature selection: drop columns with tiny gain in this fold's own model
        gain = model.feature_importance(importance_type="gain")
        keep = np.flatnonzero(gain / gain.sum() >= select)
        model = C.train_ranker(Xtr[:, keep], y, w, groups, seed, kind)
    return model, keep


def run(cfg: dict, seeds, builds, fit_all: bool = False, log=print) -> dict:
    """cfg: blocks (list), fitted (list of 'aux'/'lift'), kind ('bin'/'lr'), select (float|None).
    Returns raw-logit predictions per replicate (seed x build) and their mean."""
    _, tiers, _ = shared()
    L, names = label_free(cfg.get("blocks", []))
    kind, select = cfg.get("kind", "bin"), cfg.get("select")
    reps, kept = [], np.zeros(0)
    t = C.tic()
    for build in (builds if "aux" in cfg.get("fitted", []) else builds[:1]):
        make, fnames = fitted_maker(cfg.get("fitted", []), build, cfg.get("aux_blocks", ()))
        all_names = names + fnames
        kept = np.zeros(len(all_names)) if len(kept) != len(all_names) else kept
        preds = {s: np.full(C.N, np.nan, dtype=np.float32) for s in seeds}
        outers = [None] if fit_all else range(5)
        for outer in outers:
            F = make(outer)
            train_pids = C.DEV_IDS if outer is None else [p for j, f in enumerate(C.FOLDS) if j != outer for p in f]
            pred_rows = np.arange(C.N) if outer is None else C.FOLD_ROWS[outer]
            for s in seeds:
                model, keep = _train(L, F, train_pids, tiers, s, kind, select)
                if keep is not None:
                    kept[keep] += 1
                for a in range(0, len(pred_rows), 500_000):
                    r = pred_rows[a:a + 500_000]
                    preds[s][r] = model.predict(_rows(L, F, r, keep), raw_score=True)
            del F
        reps += list(preds.values())
        log(f"    build {build}: {len(seeds)} seeds done {t()}")
    mean = np.mean(np.stack(reps), axis=0).astype(np.float32) if len(reps) > 1 else reps[0]
    out = {"reps": reps, "mean": mean, "names": all_names}
    if select is not None:
        out["kept_share"] = dict(zip(all_names, (kept / max(kept.max(), 1)).round(2).tolist()))
    return out


def size_blend(main: np.ndarray, other: np.ndarray, w_small: float, w_large: float = 0.0,
               cutoff: int = 100) -> np.ndarray:
    """Per-prompt percentile ranks: (1-w) * main + w * other, with w = w_small for prompts under
    `cutoff` answers and w_large otherwise."""
    pm, po = C.prompt_pct(main), C.prompt_pct(other)
    out = pm.copy()
    for p, (s, e) in C.RANGES.items():
        w = w_small if e - s < cutoff else w_large
        if w > 0 and not np.isnan(po[s:e]).all():
            out[s:e] = (1 - w) * pm[s:e] + w * po[s:e]
    return out


def small_set_blend(main: np.ndarray, other: np.ndarray, weight: float, cutoff: int = 100) -> np.ndarray:
    return size_blend(main, other, weight, 0.0, cutoff)


def rank_blend(scores: list[np.ndarray], weights: list[float]) -> np.ndarray:
    pcts = [C.prompt_pct(s) for s in scores]
    return sum(w * p for w, p in zip(weights, pcts)) / sum(weights)
