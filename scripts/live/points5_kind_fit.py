"""points5 variant `hardera_kind`: hardera (34 features, hard rows, era weights) + 5 kind features (points5_kind.py).

Same recipe as points5_fit.py `hardera`; reuses its hard-row masks (hard_<split>.npy, read only). Writes only new
files: models data/models/points5_kind/multi5_hardera_kind_<split>.txt, OOF data/live/points5/oof_hardera_kind.npz
and oof_hardera_kind_fwd.npz (all.npz layout, same prompt order as oof_hardera*.npz).

    python scripts/live/points5_kind_fit.py --splits 0 1 2 3 4 fwd [--threads 5]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import history as H
import points4_hist as P4
import points5_fit as F
import points5_hist as P5
import points5_kind as KD

VARIANT = "hardera_kind"
MODELS = P5.MODELS.parent / "points5_kind"
FEATURES = P5.FEATURES[:34] + KD.KIND


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["0", "1", "2", "3", "4", "fwd"])
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--kind", default="kind", help="kind file prefix: kind (default), kind_gen, kind_soft, kind_gs")
    ap.add_argument("--variant", default=VARIANT)
    a = ap.parse_args()
    variant = a.variant
    MODELS.mkdir(parents=True, exist_ok=True)
    pack = H.load()
    _, fold_of = P4.split_info(pack)
    t0 = time.time()
    logf = (P5.OUT / "kind_fit.log").open("a", encoding="utf-8")

    def log(msg):
        logf.write(f"[{time.time() - t0:6.0f}s] {msg}\n"); logf.flush()

    preds, evs = {}, {}
    for s in a.splits:
        d = np.load(P5.OUT / f"rows_{s}.npz")
        kd = np.load(P5.OUT / f"{a.kind}_{s}.npz")
        tr = {k[3:]: d[k] for k in ("tr_y", "tr_p", "tr_wr", "tr_top")}
        ev = {k[3:]: d[k] for k in d.files if k.startswith("ev_") and k != "ev_X"}
        evs[s] = ev
        hard = np.load(P5.OUT / f"hard_{s}.npy")  # hardera's own hard rows
        cols, sel, w = F.train_rows("hardera", tr, hard, pack)
        assert cols == F.F34
        Xt = np.hstack([d["tr_X"][sel][:, :34].astype(np.float32), kd["tr_K"][sel]])
        m = F.fit(Xt, tr["y"][sel], w[sel], a.threads)
        del Xt
        m.save_model(str(MODELS / f"multi5_{variant}_{s}.txt"))
        Xe = np.hstack([d["ev_X"][:, :34].astype(np.float32), kd["ev_K"]])
        preds[s] = m.predict(Xe, num_threads=a.threads).astype(np.float16)
        del Xe
        imp = dict(zip(FEATURES, m.feature_importance("gain").round().astype(int).tolist()))
        log(f"{variant} split {s}: {int(sel.sum())} rows; kind gain " + str({k: imp[k] for k in KD.KIND}))
    for suffix, ss in (("", [s for s in a.splits if s != "fwd"]), ("_fwd", [s for s in a.splits if s == "fwd"])):
        if not ss:
            continue
        parts = sorted((int(evs[s]["p"][i]), s, slice(evs[s]["ptr"][i], evs[s]["ptr"][i + 1]))
                       for s in ss for i in range(len(evs[s]["p"])))
        lens = np.array([sl.stop - sl.start for _, _, sl in parts])
        common = dict(p=np.array([x[0] for x in parts]), ptr=np.r_[0, np.cumsum(lens)],
                      fold=np.array([fold_of[x[0]] for x in parts]),
                      rule_ok=np.concatenate([evs[s]["ok"][sl] for _, s, sl in parts]),
                      t=np.concatenate([evs[s]["t"][sl] for _, s, sl in parts]),
                      y=np.concatenate([evs[s]["y"][sl] for _, s, sl in parts]),
                      norm=np.concatenate([evs[s]["norms"][sl] for _, s, sl in parts]),
                      acc=np.concatenate([evs[s]["acc"][sl] for _, s, sl in parts]))
        P = np.concatenate([preds[s][sl] for _, s, sl in parts])
        np.savez(P5.OUT / f"oof_{variant}{suffix}.npz", P=P, leaky=np.zeros(len(parts), bool), **common)
    log("saved")
    logf.close()


if __name__ == "__main__":
    main()
