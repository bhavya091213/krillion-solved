"""Which tier-model features push off-topic rows to P(deep) ~0.9? LightGBM per-feature contributions (log-odds of
the rejected class) for chosen answers of a made-up prompt, live points3 candidate path, no language model.

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\explain_rows.py "Name a breed of dog" "Olive Springfly" "Dutch Shepherd" ...
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "3"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "live"))
import numpy as np  # noqa: E402

import config as K  # noqa: E402

K.THREADS = 3
import accept as A  # noqa: E402
import candidates as C  # noqa: E402
import points_features as PF  # noqa: E402
from solver import Solver  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    text, names = sys.argv[1], sys.argv[2:]
    S = Solver(use_lm=False)
    from points3_policy import Points3Policy
    pol = Points3Policy(S)
    pack = S.pack
    q = S.embed(text)
    g = C.generate(pack, S.pemb, q, cap=0)
    union = len(g["norms"])
    acc = S.accept.predict(A.features(pack, g), raw_score=True, num_threads=K.THREADS).astype(np.float32)
    keep = np.argsort(-acc, kind="stable")[:K.MAX_CANDIDATES]
    g = {**g, **{k: g[k][keep] for k in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
    X = PF.features(pack, pol.tiers, g, None, union)
    strings = [pack["strings"][i] for i in pack["rep"][g["norms"]].tolist()]
    bst = pol.models["flat"]
    nf = X.shape[1]
    for nm in names:
        if nm not in strings:
            print(f"{nm}: not in the capped set")
            continue
        j = strings.index(nm)
        contrib = bst.predict(X[j:j + 1], pred_contrib=True).reshape(5, nf + 1)
        P = bst.predict(X[j:j + 1])[0]
        c0 = contrib[0, :nf] - contrib[3, :nf]  # rejected vs deep log-odds contribution
        top = np.argsort(c0)[:6]
        print(f"\n{nm}: P={np.round(P, 3).tolist()} acc-logit {acc[keep][j]:.2f}")
        print("   most pro-deep (rejected minus deep logit):",
              ", ".join(f"{PF.FEATURES[k]}={X[j, k]:.3g} ({c0[k]:+.2f})" for k in top))
        print("   most pro-rejected:", ", ".join(f"{PF.FEATURES[k]}={X[j, k]:.3g} ({c0[k]:+.2f})"
                                            for k in np.argsort(-c0)[:4]))


if __name__ == "__main__":
    main()
