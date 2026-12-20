"""Candidate generation from history (no accepted list is known for a live prompt).

Two sources, both driven by the bge-small prompt embedding:
  (a) every answer (norm) of the k past prompts most similar to the new prompt;
  (b) the N history norms whose answer embedding is closest to the prompt embedding.
The union is pre-ranked by a cheap score and capped at `cap` candidates.

Cheap pre-rank score (label-free): best similarity of a past prompt that accepted the norm
(source a) blended with the norm's own cosine to the prompt (source b), plus a small bonus for
being accepted by several of the k prompts. See recall.py for the tuning.

`exclude_prompt` makes everything leave-one-prompt-out: that prompt is not a neighbour and
norms found only in that prompt are never candidates.
"""

from __future__ import annotations

import numpy as np
import torch

import config as K
import history as H

_POOL: dict = {}


def device():
    if "dev" not in _POOL:
        import torch_directml
        _POOL["dev"] = torch_directml.device()
    return _POOL["dev"]


def pool_matrix(pack: dict):
    """Representative-string embeddings of every norm, fp16, resident on the GPU (about 2.5 GB)."""
    if "E" not in _POOL:
        emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
        rep = pack["rep"]
        step = 400_000
        chunks = []
        for a in range(0, len(rep), step):
            r = rep[a:a + step]
            o = np.argsort(r)
            block = np.empty((len(r), emb.shape[1]), np.float16)
            block[o] = emb[r[o]]  # sorted reads from the memory map
            chunks.append(torch.from_numpy(block).to(device()))
        _POOL["E"] = torch.cat(chunks, 0)
    return _POOL["E"]


def pool_top(pack: dict, qvecs: np.ndarray, n: int, excludes: list[np.ndarray] | None = None):
    """Top-n norms by cosine for each query vector. excludes[i]: norm ids barred for query i."""
    E = pool_matrix(pack)
    out = []
    for i in range(0, len(qvecs), 16):
        q = torch.from_numpy(qvecs[i:i + 16].astype(np.float16)).to(device())
        sims = E @ q.T  # [norms, b]
        extra = 0 if excludes is None else max(len(e) for e in excludes[i:i + 16])
        vals, idx = torch.topk(sims.float(), n + extra, dim=0)
        vals, idx = vals.cpu().numpy().T, idx.cpu().numpy().T
        for j in range(len(vals)):
            v, x = vals[j], idx[j]
            if excludes is not None and len(excludes[i + j]):
                keep = ~np.isin(x, excludes[i + j])
                v, x = v[keep], x[keep]
            out.append((x[:n].astype(np.int64), v[:n].astype(np.float32)))
    return out


def norm_cos(pack: dict, norms: np.ndarray, q: np.ndarray) -> np.ndarray:
    E = pool_matrix(pack)
    idx = torch.from_numpy(np.asarray(norms, np.int64)).to(device())
    qv = torch.from_numpy(q.astype(np.float16)[:, None]).to(device())
    return (E.index_select(0, idx) @ qv)[:, 0].float().cpu().numpy().astype(np.float32)


def exclusive_norms(pack: dict, p: int) -> np.ndarray:
    nm = H.prompt_norms(pack, p)
    return nm[pack["norm_np"][nm] == 1]


def neighbour_prompts(pack: dict, pemb: np.ndarray, q: np.ndarray, k: int, exclude_prompt=None,
                      exclude_twins: float | None = None):
    sims = pemb @ q
    if exclude_prompt is not None:
        sims[exclude_prompt] = -np.inf
        if exclude_twins is not None:
            sims[sims >= exclude_twins] = -np.inf
    top = np.argsort(-sims)[:k]
    return top, sims[top]


def generate(pack: dict, pemb: np.ndarray, q: np.ndarray, k: int = K.K_PROMPTS, n: int = K.N_POOL,
             cap: int = K.MAX_CANDIDATES, exclude_prompt=None, pool=None, exclude_twins=None,
             w_pool: float = 0.01, w_votes: float = 0.02):
    """Return dict(norms, pre_score, neighbours, neighbour_sims). pool: precomputed (ids, cos)."""
    nb, nbs = neighbour_prompts(pack, pemb, q, k, exclude_prompt, exclude_twins)
    if pool is None:
        exc = [exclusive_norms(pack, exclude_prompt)] if exclude_prompt is not None else None
        pool = pool_top(pack, q[None], n, exc)[0]
    pid, pcos = pool[0][:n], pool[1][:n]
    parts = [H.prompt_norms(pack, p) for p in nb]
    nbr = np.concatenate(parts + [pid]).astype(np.int64)
    sim_of = np.concatenate([np.full(len(x), s, np.float32) for x, s in zip(parts, nbs)] +
                            [np.zeros(len(pid), np.float32)])
    vote_of = np.r_[np.ones(len(nbr) - len(pid), np.float32), np.zeros(len(pid), np.float32)]
    norms, inv = np.unique(nbr, return_inverse=True)
    bs = np.zeros(len(norms), np.float32)
    np.maximum.at(bs, inv, sim_of)
    vt = np.bincount(inv, weights=vote_of, minlength=len(norms)).astype(np.float32)
    ss = np.bincount(inv, weights=sim_of, minlength=len(norms)).astype(np.float32)
    pc = norm_cos(pack, norms, q)
    score = bs + w_pool * pc + w_votes * vt
    if cap and len(norms) > cap:
        keep = np.argsort(-score, kind="stable")[:cap]
        norms, score, bs, pc, vt, ss = norms[keep], score[keep], bs[keep], pc[keep], vt[keep], ss[keep]
    return dict(norms=norms, pre_score=score, best_sim=bs, cos=pc, votes=vt, sim_sum=ss, neighbours=nb,
                neighbour_sims=nbs)
