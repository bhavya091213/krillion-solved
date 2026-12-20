"""Step 5: within-prompt percentile ranks of chosen charm columns (label-free).

Usage: python pct.py OUTNAME block.col[,block.col...]
Writes blk_OUTNAME.npy with one "<col>_pct" column per input column.
"""

from __future__ import annotations

import sys

import numpy as np

from charm_common import load_block, pct_in_prompt, ranges, save_block


def main() -> int:
    out_name, specs = sys.argv[1], sys.argv[2].split(",")
    spans = ranges()
    cols, names = [], []
    for spec in specs:
        block_name, col = spec.split(".", 1)
        block, block_cols = load_block(block_name)
        cols.append(pct_in_prompt(np.asarray(block[:, block_cols.index(col)], np.float32), spans))
        names.append(f"{col}_pct")
    save_block(out_name, np.column_stack(cols), names)
    print(f"{out_name}: {len(names)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
