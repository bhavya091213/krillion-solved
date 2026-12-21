"""Current model's fold-honest round outcome per dev prompt (read-only use of scripts/live).

Runs points5_eval.outcomes on data/live/points5/oof_<name>.npz (default hardera, the chosen points5
configuration) and stores the 16-try tier per prompt (index into data/dataset/prompts.jsonl; -1 = nothing
accepted) in data/experiments/facts/ref_<name>.npz. Nothing under scripts/live or data/live is written.

    python scripts/facts/ref_outcomes.py [name]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live"))

import points5_eval as E  # noqa: E402

OUT = ROOT / "data" / "experiments" / "facts"


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "hardera"
    d = E.load(name)
    out, _ = E.outcomes(d)
    t16 = out[E.TRIES.index(16)]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"ref_{name}.npz", p=d["p"], t16=t16, t6=out[E.TRIES.index(6)])
    print(f"{name}: {len(t16)} prompts, nothing accepted at 16 tries {np.mean(t16 < 0):.3f}")


if __name__ == "__main__":
    main()
