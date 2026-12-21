"""Average the 5-group P of several ranker16 variants (all out-of-fold, so the average is too).

    python scripts/experiments/ranker16/r16_ens.py out_name var1 var2 [...]   -> var_<out_name>.npz
"""

from __future__ import annotations

import sys

import r16_common as C
import numpy as np


def main() -> None:
    out, names = sys.argv[1], sys.argv[2:]
    r = C.load_rows()
    P = np.mean([np.load(C.OUT / f"var_{n}.npz")["P"].astype(np.float64) for n in names], 0)
    np.savez(C.OUT / f"var_{out}.npz", P=P.astype(np.float32), s=C.ev_points(P, r["ok"]))
    print(f"saved var_{out}.npz from {names}")


if __name__ == "__main__":
    main()
