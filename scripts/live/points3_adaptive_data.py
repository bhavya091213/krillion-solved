"""Provenance and embeddings of the top candidates of every dev prompt (adaptive guessing, no language model).

all.npz (points3_extend.py) stores only probabilities per candidate row, not which candidate it is. This script
re-runs the same leave-one-prompt-out candidate path (points_data.capped_set: k=40 neighbour prompts + 20,000 pool
norms, acceptance pre-rank, cap 10,000; nothing edited), checks that the rows line up with all.npz (row count and
raw tiers), and keeps for each prompt the R most useful rows:

    top N_E by points-expected value (rule fix applied) + top N_A by P(accepted), ordered by e.

Stored per kept row (data/live/points3/adaptive/prov.npz):
  row     index into the prompt's 10,000 all.npz rows
  norm    candidate norm id
  mem     uint64 bitmask: which of the 40 neighbour prompts (by similarity rank) list the norm
  ngrp    int8 [40]: tier group (1 common .. 4 Krillion, 0 absent) of the norm in each neighbour's list
  emb     float16 [384] bge-small embedding of the norm's representative string (unit norm)
Per prompt: nbs (40 neighbour similarities), ptr, p, fold, leaky. Neighbour tiers are history (the same
information the tier model's features use); the evaluated prompt is never a neighbour.

    python scripts/live/points3_adaptive_data.py      (GPU pool as points3_extend.py, a few minutes)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "3"

import time  # noqa: E402

import numpy as np  # noqa: E402

import config as K  # noqa: E402

K.THREADS = 3
import accept as A  # noqa: E402
import candidates as C  # noqa: E402
import history as H  # noqa: E402
import points_data as PD  # noqa: E402
import points_eval as PE  # noqa: E402
import points_features as PF  # noqa: E402
import points3_core as P3  # noqa: E402
import score_policy as SP  # noqa: E402

OUT = K.LIVE / "points3" / "adaptive"
N_E, N_A = 220, 40
UG = SP.group_utility(SP.UTILITIES["points"])


def keep_rows(P: np.ndarray, ok: np.ndarray) -> np.ndarray:
    Q = P3.apply_rules(P.astype(np.float64), ok)
    a, e = Q[:, 1:].sum(1), Q @ UG
    if ok.sum() >= 30:  # rule fix as points3: failing rows only when too few pass
        a, e = np.where(ok, a, -1), np.where(ok, e, -1)
    top_e = np.argsort(-e, kind="stable")[:N_E]
    top_a = [j for j in np.argsort(-a, kind="stable")[:N_E + N_A].tolist() if j not in set(top_e.tolist())][:N_A]
    rows = np.r_[top_e, np.array(top_a, np.int64)]
    return rows[np.argsort(-e[rows], kind="stable")]


def provenance(pack, tiers, nb, norms):
    mem = np.zeros(len(norms), np.uint64)
    ngrp = np.zeros((len(norms), len(nb)), np.int8)
    for k, q in enumerate(nb.tolist()):
        pn, pg = PF.prompt_groups(pack, tiers, q)
        pos = np.searchsorted(pn, norms)
        hit = (pos < len(pn)) & (pn[np.minimum(pos, len(pn) - 1)] == norms)
        mem |= np.where(hit, np.uint64(1) << np.uint64(k), np.uint64(0))
        ngrp[hit, k] = pg[pos[hit]]
    return mem, ngrp


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(K.LIVE / "points3" / "all.npz")
    P, t, okall, ptr = d["P"], d["t"], d["rule_ok"], d["ptr"]
    dev = d["p"].tolist()
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    accept = A.load()
    tmaps = PE.raw_tier_maps(pack, dev)
    out = dict(row=[], norm=[], mem=[], ngrp=[], emb=[], nbs=[], ptr=[0])
    bad = 0
    for a0 in range(0, len(dev), 64):
        chunk = dev[a0:a0 + 64]
        pools = C.pool_top(pack, pemb[chunk], K.N_POOL, [C.exclusive_norms(pack, p) for p in chunk])
        for i, (p, pool) in enumerate(zip(chunk, pools), start=a0):
            g, _, _ = PD.capped_set(pack, pemb, accept, p, pool)
            lo, hi = ptr[i], ptr[i + 1]
            tt = np.array([tmaps[p].get(int(n), -1) for n in g["norms"]], np.int8)
            if len(tt) != hi - lo or not np.array_equal(tt, t[lo:hi]):
                bad += 1
            rows = keep_rows(P[lo:hi], okall[lo:hi])
            norms = g["norms"][rows].astype(np.int64)
            mem, ngrp = provenance(pack, tiers, g["neighbours"], norms)
            sid = pack["rep"][norms]
            o = np.argsort(sid)
            v = np.empty((len(sid), emb.shape[1]), np.float32)
            v[o] = emb[sid[o]]
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            out["row"].append(rows.astype(np.int16)); out["norm"].append(norms); out["mem"].append(mem)
            out["ngrp"].append(ngrp); out["emb"].append(v.astype(np.float16))
            out["nbs"].append(g["neighbour_sims"].astype(np.float32))
            out["ptr"].append(out["ptr"][-1] + len(rows))
        print(f"  {a0 + len(chunk)}/{len(dev)} mismatched {bad} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "prov.npz", row=np.concatenate(out["row"]), norm=np.concatenate(out["norm"]),
             mem=np.concatenate(out["mem"]), ngrp=np.vstack(out["ngrp"]), emb=np.vstack(out["emb"]),
             nbs=np.vstack(out["nbs"]), ptr=np.array(out["ptr"]), p=d["p"], fold=d["fold"], leaky=d["leaky"])
    print(f"saved prov.npz, {bad} prompts mismatched {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
