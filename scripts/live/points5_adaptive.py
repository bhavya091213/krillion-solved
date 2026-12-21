"""points5 copy of points4_adaptive.py: the adaptive pipeline on a points5 OOF file (env P5_ADAPT=<variant>).

Original docstring follows.

Adaptive source-discount guessing (adaptive-guessing.md) re-run on the leak-free predictions, no edits.

The points3_adaptive_* modules read K.LIVE / "points3" / {all.npz, adaptive/}. This wrapper builds a leak-free
provenance file and a slim all.npz under data/live/points4/adaptive_root/points3/, points K.LIVE there before
importing those modules (also in the spawned workers, which re-import this main module), then runs them.
Provenance: the same 260 kept rows per prompt (points3_adaptive_data.keep_rows) with the neighbour masks of the
leak-free candidate path (neighbours from the fold's history minus the prompt's identical-text twins, exactly as
points4_build generated them). Pools keep the OLD leaky flags so `clean` is the same 574 prompts.

    python scripts/live/points4_adaptive.py prov      # ~5 min, CPU only
    python scripts/live/points4_adaptive.py rows | train | sim | report
"""

from __future__ import annotations

import os
import sys

import numpy as np

import config as K
import points_data  # noqa: F401  (bind points_data.OUT to the real eval.npz before patching K.LIVE)
import points3_report  # noqa: F401
import points3_manyrep  # noqa: F401

REAL_LIVE = K.LIVE
VARIANT = os.environ.get("P5_ADAPT", "hard")
ROOT = REAL_LIVE / "points5" / f"adaptive_{VARIANT}"
K.LIVE = ROOT
import points3_adaptive_data as AD  # noqa: E402
import points3_adaptive_eval as AE  # noqa: E402
import points3_adaptive_report as AP  # noqa: E402
import points3_adaptive_rows as AR  # noqa: E402


def prov() -> None:
    import time
    import history as H
    import points_features as PF
    import points5_hist as P5
    t0 = time.time()
    (ROOT / "points3" / "adaptive").mkdir(parents=True, exist_ok=True)
    d = dict(np.load(REAL_LIVE / "points5" / f"oof_{VARIANT}.npz"))
    old = dict(np.load(REAL_LIVE / "points3" / "all.npz"))
    assert np.array_equal(d["p"], old["p"])
    slim = dict(P=d["P"], t=d["t"], rule_ok=d["rule_ok"], ptr=d["ptr"], p=d["p"], fold=d["fold"], leaky=old["leaky"])
    np.savez(ROOT / "points3" / "all.npz", **slim)
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    out = dict(row=[], norm=[], mem=[], ngrp=[], emb=[], nbs=[], ptr=[0])
    fhs = {}
    for i, p in enumerate(d["p"].tolist()):
        f = int(d["fold"][i])
        if f not in fhs:
            fhs[f] = P5.Hist5(pack, tiers, f, 1)
        fh = fhs[f]
        lo, hi = d["ptr"][i], d["ptr"][i + 1]
        rows = AD.keep_rows(d["P"][lo:hi], d["rule_ok"][lo:hi])
        norms = d["norm"][lo:hi][rows].astype(np.int64)
        nb, nbs = fh.neighbours(pemb, pemb[p].copy(), fh.excluded(p), K.K_PROMPTS)
        mem, ngrp = AD.provenance(pack, tiers, nb, norms)
        sid = pack["rep"][norms]
        o = np.argsort(sid)
        v = np.empty((len(sid), emb.shape[1]), np.float32)
        v[o] = emb[sid[o]]
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        out["row"].append(rows.astype(np.int16)); out["norm"].append(norms); out["mem"].append(mem)
        out["ngrp"].append(ngrp); out["emb"].append(v.astype(np.float16)); out["nbs"].append(nbs.astype(np.float32))
        out["ptr"].append(out["ptr"][-1] + len(rows))
        if i % 200 == 0:
            print(f"  {i}/{len(d['p'])} {time.time() - t0:.0f}s", flush=True)
    np.savez(ROOT / "points3" / "adaptive" / "prov.npz", row=np.concatenate(out["row"]),
             norm=np.concatenate(out["norm"]), mem=np.concatenate(out["mem"]), ngrp=np.vstack(out["ngrp"]),
             emb=np.vstack(out["emb"]), nbs=np.vstack(out["nbs"]), ptr=np.array(out["ptr"]), p=d["p"],
             fold=d["fold"], leaky=old["leaky"])
    print(f"saved prov.npz {time.time() - t0:.0f}s", flush=True)


def evaluate() -> None:
    """Fixed order vs learned update vs src f0.3 on the points5 pools (paired bootstrap)."""
    import json
    import history as H
    import points5_eval as E
    s = np.load(ROOT / "points3" / "adaptive" / "sim.npz")
    names = list(s["names"])
    pk = E.pools(H.load(), s["p"])
    ti = {int(T): i for i, T in enumerate(s["tries"])}
    res = {}
    for T in (10, 16, 30):
        ref = s["tiers"][names.index("fixed")]
        for nm in ("learned", "src f0.3"):
            var = s["tiers"][names.index(nm)]
            for pool in ("R", "all"):
                r = E.paired(ref, var, np.flatnonzero(pk["masks"][pool]), ti[T])
                res[f"{nm} T{T} {pool}"] = r
                print(f"{nm:9s} T{T} {pool:3s}: fixed {r['ref']['p500'] * 100:.1f}/{r['ref']['mean']:.0f} -> "
                      f"{r['var']['p500'] * 100:.1f}/{r['var']['mean']:.0f} (d {r['d_p500'] * 100:+.1f}"
                      f"+-{r['d_p500_se'] * 100:.1f}, {r['d_mean']:+.1f}+-{r['d_mean_se']:.1f})", flush=True)
    (ROOT / "eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"eval": evaluate, "prov": prov, "rows": AR.main, "train": AE.train, "sim": AE.sim, "report": AP.main}[sys.argv[1]]()
