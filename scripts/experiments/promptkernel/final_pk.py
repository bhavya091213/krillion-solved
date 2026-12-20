"""Run combine's final.py with promptkernel's nested fitted features added (opt-in; default config untouched).

    python final_pk.py --pk-fitted hist --tag _hist [any final.py arguments, e.g. --block ... --fit-all]

--pk-fitted takes a comma list of: hist (idea A, 10 cols), hist4 (its 4 Krillion-history cols),
pk (idea B, 13 cols), pk_kde (2 cols). A --tag is required so combine's scores*.npy / settings*.json
are never overwritten. Nesting is cvlib.nested(): CV training fold j uses folds other than i and j,
held-out fold i uses the other 4; with --fit-all dev fold j uses the other 4 folds and every non-dev
row uses all 5 dev folds (no test label is read: cvlib.dev_labels() is -1 outside dev).
"""
import argparse
import sys

import ablate_pk  # noqa: F401  (registers the extra fitted kinds in pipeline.fitted_maker)
import final as Fn

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--pk-fitted", required=True)
ap.add_argument("--tag", required=True)
known, rest = ap.parse_known_args()
kinds = [k for k in known.pk_fitted.split(",") if k]
bad = [k for k in kinds if k not in ("hist", "hist4", "pk", "pk_kde")]
if bad or not known.tag:
    raise SystemExit(f"unknown --pk-fitted kinds {bad} or empty --tag")
Fn.FINAL = {**Fn.FINAL, "fitted": Fn.FINAL["fitted"] + kinds}
sys.argv = [sys.argv[0], "--tag", known.tag] + rest
Fn.main()
