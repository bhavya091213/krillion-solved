"""Write block.npy / columns.json from the bi-encoder fullF scores (label-free per row, all rows)."""

import json

import numpy as np

from common import OUT, meta, prompt_order
from evalx import pct_in_prompt

ranges, _, _ = meta()
ids = prompt_order()
k = np.load(OUT / "bi_fullF_k.npy")
q = np.load(OUT / "bi_fullF_q.npy")
block = np.stack([k, pct_in_prompt(k, ranges, ids), q], 1).astype(np.float32)
assert np.isfinite(block).all() and block.shape == (4353487, 3)
np.save(OUT / "block.npy", block)
(OUT / "columns.json").write_text(json.dumps(["sat_bi_k", "sat_bi_k_pct", "sat_bi_q"]), encoding="utf-8")
print("block", block.shape)
