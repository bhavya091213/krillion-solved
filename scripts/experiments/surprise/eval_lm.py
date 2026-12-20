"""Build the LM surprise block from block_lm_raw_distilgpt2.npy and score it with the harness.

Columns: lm_total, lm_mean, lm_first, lm_ntok, lm_uncond_mean, lm_pmi_total (= total - uncond total),
lm_pmi_mean, plus within-prompt percentiles (0 = lowest) of lm_total, lm_mean, lm_pmi_total, lm_pmi_mean.
All label-free. Writes block_lm_distilgpt2.npy + columns_lm_distilgpt2.json, results_lm.json.

    python eval_lm.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
from harness import evaluate  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "surprise"
COLUMNS = ["lm_total", "lm_mean", "lm_first", "lm_ntok", "lm_uncond_mean", "lm_pmi_total", "lm_pmi_mean",
           "lm_total_pct", "lm_mean_pct", "lm_pmi_total_pct", "lm_pmi_mean_pct"]


def within_prompt_pct(x: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float32)
    for s, e in ranges:
        v = x[s:e]
        ok = np.flatnonzero(~np.isnan(v))
        if len(ok) == 0:
            continue
        r = np.empty(len(ok), dtype=np.float32)
        r[np.argsort(v[ok], kind="stable")] = np.arange(len(ok))
        out[s + ok] = r / max(len(ok) - 1, 1)
    return out


def build() -> np.ndarray:
    raw = np.load(OUT / "block_lm_raw_distilgpt2.npy")
    raw_cols = json.loads((OUT / "columns_lm_raw.json").read_text(encoding="utf-8"))
    c = {n: raw[:, i] for i, n in enumerate(raw_cols)}
    ranges = list(json.loads((DATA / "features.json").read_text(encoding="utf-8"))["ranges"].values())
    pmi_total = c["lm_total"] - c["lm_uncond_total"]
    pmi_mean = pmi_total / c["lm_ntok"]
    cols = [c["lm_total"], c["lm_mean"], c["lm_first"], c["lm_ntok"], c["lm_uncond_mean"], pmi_total, pmi_mean]
    cols += [within_prompt_pct(x, ranges) for x in (c["lm_total"], c["lm_mean"], pmi_total, pmi_mean)]
    block = np.stack(cols, axis=1).astype(np.float32)
    np.save(OUT / "block_lm_distilgpt2.npy", block)
    (OUT / "columns_lm_distilgpt2.json").write_text(json.dumps(COLUMNS, indent=1), encoding="utf-8")
    print("block", block.shape, "NaN rows", int(np.isnan(block[:, 0]).sum()), flush=True)
    return block


def main() -> None:
    lm = build()
    surprise = np.load(OUT / "block.npy", mmap_mode="r")
    pmi_only = lm[:, [5, 6, 9, 10]]
    runs = [
        ("+lm (11 cols)", {"lm": lm}),
        ("+lm PMI only (4 cols)", {"lm": pmi_only}),
        ("+surprise (block.npy)", {"surprise": np.asarray(surprise)}),
        ("+surprise +lm", {"surprise": np.asarray(surprise), "lm": lm}),
    ]
    results = {}
    for label, blocks in runs:
        r = evaluate(blocks, label=label)
        results[label] = r["summary"]
        imp = r.get("importance")
        if isinstance(imp, dict):
            top = sorted(((k, v) for k, v in imp.items() if k.startswith("lm")), key=lambda kv: -kv[1])[:6]
            print("lm importance:", top, flush=True)
        (OUT / "results_lm.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
