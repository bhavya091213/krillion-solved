"""Assemble the deliverable block (cheap 12 + OOF 2-D lift 4) and save its out-of-fold scores."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
from harness import evaluate
OUT = Path(r"D:\Dev\krillion-solved\data\experiments\surprise")
cheap, lift = np.load(OUT / "block_cheap.npy"), np.load(OUT / "block_lift_cheap.npy")
cols = json.loads((OUT / "columns_cheap.json").read_text()) + json.loads((OUT / "columns_lift_cheap.json").read_text())
block = np.hstack([cheap, lift]).astype(np.float32)
np.save(OUT / "block.npy", block)
(OUT / "columns.json").write_text(json.dumps(cols, indent=1))
r = evaluate({"surprise": block}, label="surprise: final block (cheap + 2-D lift)", save_scores=OUT / "scores.npy")
print(json.dumps(r["summary"]["all"]))
