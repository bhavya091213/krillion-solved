"""Label-free topicality signals for every candidate row of every dev prompt (aligned with data/live/points3/all.npz).

Re-runs the leave-one-prompt-out candidate path of points3_extend.py (points_data.capped_set; nothing edited),
checks row alignment with all.npz via the stored raw tiers (verification only), and stores per row:
  norm      candidate norm id (int32)
  mem       uint64 bitmask: which of the 40 neighbour prompts (by similarity rank) list the norm
  hmem      uint8 bitmask: which of the top-8 prompts retrieved with the parsed head phrase ("Name a <thing>") list it
  cos_head  cosine of the norm's string embedding to the parsed head phrase ("thing", prompt_parser.py)
  cos_c3    cosine to the normalised centroid of the top-3 neighbours' answer embeddings
Per prompt: nb (40 neighbour prompt ids), nbs (sims), hnb / hnbs (head-phrase neighbours, top 8), thing.
No labels of the evaluated prompt are used for any stored signal (the prompt is never a neighbour).

    .venv\\Scripts\\python.exe scripts\\experiments\\offtopic\\build_topic.py  -> data/experiments/offtopic/topic.npz
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "3"

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "live"))
sys.path.insert(0, str(HERE.parents[1] / "prompt_types"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as K  # noqa: E402

K.THREADS = 3
import accept as A  # noqa: E402
import candidates as C  # noqa: E402
import history as H  # noqa: E402
import points_data as PD  # noqa: E402
import points_eval as PE  # noqa: E402
from prompt_parser import parse  # noqa: E402

OUT = K.EXP / "offtopic"
NH = 8


def embed_texts(texts: list[str]) -> np.ndarray:
    from embed import PROMPT_MAX_TOKENS, encode, load_encoder
    session, tok = load_encoder()
    out = np.empty((len(texts), 384), np.float32)
    encode(session, tok, texts, PROMPT_MAX_TOKENS, out)
    return out


def centroid(pack, norms: np.ndarray) -> np.ndarray:
    E = C.pool_matrix(pack)
    idx = torch.from_numpy(np.asarray(norms, np.int64)).to(C.device())
    v = E.index_select(0, idx).float().mean(0).cpu().numpy()
    return (v / max(np.linalg.norm(v), 1e-9)).astype(np.float32)


def bits(pack, prompts, norms, dtype) -> np.ndarray:
    m = np.zeros(len(norms), dtype)
    for k, q in enumerate(prompts):
        hit = np.isin(norms, H.prompt_norms(pack, int(q)), assume_unique=False)
        m |= np.where(hit, dtype(1) << dtype(k), dtype(0)).astype(dtype)
    return m


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(K.LIVE / "points3" / "all.npz")
    t, ptr = d["t"], d["ptr"]
    dev = d["p"].tolist()
    pack = H.load()
    pemb = np.load(K.DATA / "emb_prompts.npy")
    accept = A.load()
    tmaps = PE.raw_tier_maps(pack, dev)
    things = [parse(pack["texts"][p]).get("thing") or pack["texts"][p] for p in dev]
    vh = embed_texts(things)
    vq = embed_texts([f"Name a {x}" for x in things])
    out = {k: [] for k in ("norm", "mem", "hmem", "cos_head", "cos_c3")}
    per = {k: [] for k in ("nb", "nbs", "hnb", "hnbs")}
    bad = 0
    for a0 in range(0, len(dev), 64):
        chunk = dev[a0:a0 + 64]
        pools = C.pool_top(pack, pemb[chunk], K.N_POOL, [C.exclusive_norms(pack, p) for p in chunk])
        for i, (p, pool) in enumerate(zip(chunk, pools), start=a0):
            g, _, _ = PD.capped_set(pack, pemb, accept, p, pool)
            norms = g["norms"].astype(np.int64)
            lo, hi = ptr[i], ptr[i + 1]
            tt = np.array([tmaps[p].get(int(n), -1) for n in norms], np.int8)
            if len(tt) != hi - lo or not np.array_equal(tt, t[lo:hi]):
                bad += 1
            nb = g["neighbours"]
            hs = pemb @ vq[i]
            hs[p] = -np.inf
            hnb = np.argsort(-hs)[:NH]
            c3 = centroid(pack, np.unique(np.concatenate([H.prompt_norms(pack, int(q)) for q in nb[:3]])))
            out["norm"].append(norms.astype(np.int32))
            out["mem"].append(bits(pack, nb, norms, np.uint64))
            out["hmem"].append(bits(pack, hnb, norms, np.uint8))
            out["cos_head"].append(C.norm_cos(pack, norms, vh[i]).astype(np.float16))
            out["cos_c3"].append(C.norm_cos(pack, norms, c3).astype(np.float16))
            per["nb"].append(nb.astype(np.int32)); per["nbs"].append(g["neighbour_sims"].astype(np.float32))
            per["hnb"].append(hnb.astype(np.int32)); per["hnbs"].append(hs[hnb].astype(np.float32))
        print(f"  {a0 + len(chunk)}/{len(dev)} mismatched {bad} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "topic.npz", **{k: np.concatenate(v) for k, v in out.items()},
             **{k: np.vstack(v) for k, v in per.items()}, ptr=ptr, p=d["p"], thing=np.array(things))
    print(f"saved topic.npz, {bad} prompts mismatched {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
