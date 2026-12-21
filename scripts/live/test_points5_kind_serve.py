"""Checks for the kind-feature option (points5_kind_serve.py; Scorer(kind=...), KRILLION_KIND, solve.py --kind-features).

    python scripts/live/test_points5_kind_serve.py      (about 2-3 min, loads the dev pack twice)

1. Serve-time kind columns equal the training-time ones (KindFeat / KindFeat2) for dev prompts of split 0, when given
   the same head and neighbours.
2. The option is OFF by default: Scorer() reads data/models/points5, has no kind hook, and its order is the same as
   with kind=False.
3. Scorer(kind=True) reads the kind pack and scores a made-up prompt.
Made-up prompts and split-0 dev prompts only; no game, site, locked-test or fresh prompt.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import history as H  # noqa: E402
import points5_hist as P5  # noqa: E402
import points5_kind as KD  # noqa: E402
import points5_kind_serve as KS  # noqa: E402

PROMPT = "Name a common sports injury"


def test_columns_match_training() -> None:
    import points_features as PF
    import points5_kind2 as K2
    pack = H.load()
    tiers = PF.load_tiers(pack)
    hd = KD.head_table(pack)
    ans = KD.load_ans()
    d = np.load(P5.OUT / "rows_0.npz")
    ps = np.unique(d["tr_p"])[:4]
    cal = K2.calibrate(pack, hd, d["tr_p"])
    feats = {"base": (KD.KindFeat(pack, tiers, 0, ans, hd), (), None),
             "gs": (K2.KindFeat2(pack, tiers, 0, ans, hd, "gs", cal), cal["generic"], cal["tau"])}
    for mode, (kf, gen, tau) in feats.items():
        for p in ps:
            norms = np.sort(d["tr_norms"][d["tr_p"] == p])[:3000]
            want = kf(int(p), norms)
            nb, nbs = kf.neighbours(int(p))
            got = KS.kind_columns(pack, hd, ans, nb, nbs, hd["emb"][p], str(hd["noun"][p]), norms, gen, tau)
            assert np.allclose(want, got, equal_nan=True, atol=1e-5), (mode, int(p))
    print("columns match training (base, gs)")


def test_default_off_and_on() -> None:
    import points5_serve as S
    os.environ.pop("KRILLION_KIND", None)
    assert S.kind_default() is False
    s0 = S.Scorer(history="dev")
    assert not s0.kind and s0.qkind is None and s0.models == S.HISTORY_DIRS["dev"]
    a = s0.score(PROMPT, tries=16)
    b = S.Scorer(history="dev", kind=False).score(PROMPT, tries=16)
    assert a["guesses"] == b["guesses"] and np.array_equal(a["Q"], b["Q"])
    del s0
    os.environ["KRILLION_KIND"] = "1"
    try:
        s1 = S.Scorer(history="dev")
    finally:
        os.environ.pop("KRILLION_KIND", None)
    assert s1.kind and s1.qkind is not None and s1.models == S.KIND_DIRS["dev"]
    assert len(s1.meta["features"]) == len(s1.cols) + len(KD.KIND)
    c = s1.score(PROMPT, tries=16)
    assert len(c["guesses"]) == 16 and not np.array_equal(c["Q"][:50], a["Q"][:50])
    print("default off; kind on scores:", c["guesses"][:5])


if __name__ == "__main__":
    test_columns_match_training()
    test_default_off_and_on()
    print("ok")
