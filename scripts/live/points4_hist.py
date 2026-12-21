"""Leak-free history for one outer dev fold (points4; docs/wiki/experiments/leak-fix.md).

Everything history-derived is computed from a set of history prompts only:
  fold f in 0..4  history = dev prompts of the other four folds;
  f = None        history = all dev prompts (full-data training for serving).
Locked test prompts and the dev-excluded extras are never history (no candidates, no counts, no neighbours).

For a prompt p the "excluded" set is p itself (when p is history) plus every history prompt whose text is
identical to p's (casefold + collapsed spaces). Its answer lists are removed from every count, it is never a
neighbour and norms found only in it are never candidates: exactly what a brand-new prompt sees at play time.

Copies of candidates.generate / accept.features / points_features.features with these counts (no existing file
is edited). Answer-tier counts use the same tier groups as points_features (1 common .. 4 Krillion).
"""

from __future__ import annotations

import json

import numpy as np
import torch

import config as K
import accept as A
import candidates as C
import history as H
import points_features as PF

OUT = K.LIVE / "points4"
MODELS = K.ROOT / "data" / "models" / "points4"


def split_info(pack: dict) -> tuple[list[int], dict[int, int]]:
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    fold_id = {s: j for j, f in enumerate(split["dev_folds"]) for s in f}
    test = set(split["test"])
    dev = sorted(pack["dev_gems"])
    assert not any(pack["ids"][p] in test for p in dev)
    return dev, {p: fold_id[pack["ids"][p]] for p in dev}


class FoldHistory:
    def __init__(self, pack: dict, tiers: dict, fold: int | None):
        self.pack, self.tiers, self.fold = pack, tiers, fold
        dev, fold_of = split_info(pack)
        self.dev, self.fold_of = dev, fold_of
        hist = [p for p in dev if fold is None or fold_of[p] != fold]
        self.hist = np.array(hist)
        n_p, n_norm = len(pack["ids"]), len(pack["rep"])
        self.is_hist = np.zeros(n_p, bool)
        self.is_hist[self.hist] = True
        pp = np.repeat(np.arange(n_p), np.diff(pack["p_ptr"]))
        m = self.is_hist[pp]
        self.np = np.bincount(pack["p_norm"][m], minlength=n_norm).astype(np.int32)
        grp = tiers["p_group"]
        mg = m & (grp > 0)
        self.cnt = np.zeros((n_norm, 4), np.int32)
        np.add.at(self.cnt, (pack["p_norm"][mg], grp[mg] - 1), 1)
        self.key = [H.norm_key(t) for t in pack["texts"]]
        self.by_text: dict[str, list[int]] = {}
        for p in hist:
            self.by_text.setdefault(self.key[p], []).append(p)
        self._bias = None

    def excluded(self, p: int) -> list[int]:
        return list(self.by_text.get(self.key[p], []))

    def own_np(self, ex: list[int], norms: np.ndarray) -> np.ndarray:
        out = np.zeros(len(norms), np.int32)
        for q in ex:
            out += np.isin(norms, H.prompt_norms(self.pack, q))
        return out

    def own_cnt(self, ex: list[int], norms: np.ndarray) -> np.ndarray:
        out = np.zeros((len(norms), 4), np.int32)
        for q in ex:
            lab = PF.label(self.pack, self.tiers, q, norms)
            k = lab > 0
            out[np.flatnonzero(k), lab[k] - 1] += 1
        return out

    def exclusive(self, ex: list[int]) -> np.ndarray:
        """Norms whose only history occurrences are in the excluded prompts."""
        if not ex:
            return np.zeros(0, np.int64)
        nm = np.unique(np.concatenate([H.prompt_norms(self.pack, q) for q in ex])).astype(np.int64)
        return nm[self.np[nm] - self.own_np(ex, nm) <= 0]

    def bias(self):
        if self._bias is None:
            b = np.where(self.np > 0, 0.0, -1000.0).astype(np.float16)
            self._bias = torch.from_numpy(b).to(C.device())[:, None]
        return self._bias

    def pool_top(self, qvecs: np.ndarray, n: int, excludes: list[np.ndarray]):
        """Top-n history norms by cosine for each query (copy of candidates.pool_top, restricted to history)."""
        E = C.pool_matrix(self.pack)
        bias = self.bias()
        out = []
        for i in range(0, len(qvecs), 16):
            q = torch.from_numpy(qvecs[i:i + 16].astype(np.float16)).to(C.device())
            sims = E @ q.T + bias
            extra = max(len(e) for e in excludes[i:i + 16])
            vals, idx = torch.topk(sims.float(), n + extra, dim=0)
            vals, idx = vals.cpu().numpy().T, idx.cpu().numpy().T
            for j in range(len(vals)):
                v, x = vals[j], idx[j]
                if len(excludes[i + j]):
                    keep = ~np.isin(x, excludes[i + j])
                    v, x = v[keep], x[keep]
                keep = v > -100  # never pad with non-history norms
                out.append((x[keep][:n].astype(np.int64), v[keep][:n].astype(np.float32)))
        return out

    def neighbours(self, pemb: np.ndarray, q: np.ndarray, ex: list[int], k: int):
        sims = pemb @ q
        sims = np.where(self.is_hist, sims, -np.inf)
        if ex:
            sims[ex] = -np.inf
        top = np.argsort(-sims)[:k]
        top = top[np.isfinite(sims[top])]
        return top, sims[top]

    def generate(self, pemb: np.ndarray, q: np.ndarray, ex: list[int], pool, k: int = K.K_PROMPTS,
                 w_pool: float = 0.01, w_votes: float = 0.02) -> dict:
        """Uncapped union (copy of candidates.generate with cap=0) from this history."""
        nb, nbs = self.neighbours(pemb, q, ex, k)
        pid, pcos = pool
        parts = [H.prompt_norms(self.pack, p) for p in nb]
        nbr = np.concatenate(parts + [pid]).astype(np.int64)
        sim_of = np.concatenate([np.full(len(x), s, np.float32) for x, s in zip(parts, nbs)] +
                                [np.zeros(len(pid), np.float32)])
        vote_of = np.r_[np.ones(len(nbr) - len(pid), np.float32), np.zeros(len(pid), np.float32)]
        norms, inv = np.unique(nbr, return_inverse=True)
        bs = np.zeros(len(norms), np.float32)
        np.maximum.at(bs, inv, sim_of)
        vt = np.bincount(inv, weights=vote_of, minlength=len(norms)).astype(np.float32)
        ss = np.bincount(inv, weights=sim_of, minlength=len(norms)).astype(np.float32)
        pc = C.norm_cos(self.pack, norms, q)
        return dict(norms=norms.astype(np.int32), pre_score=bs + w_pool * pc + w_votes * vt, best_sim=bs, cos=pc,
                    votes=vt, sim_sum=ss, neighbours=nb, neighbour_sims=nbs.astype(np.float32))

    def accept_features(self, g: dict, ex: list[int]) -> np.ndarray:
        norms = g["norms"]
        npr = (self.np[norms] - self.own_np(ex, norms)).astype(np.float32)
        zipf = self.pack["zipf"][self.pack["rep"][norms]]
        return np.column_stack([g["best_sim"], g["votes"], g["sim_sum"], g["cos"], A._rank(g["cos"]),
                                A._rank(g["best_sim"] + 0.01 * g["cos"]), np.log1p(npr), zipf]).astype(np.float32)

    def point_features(self, g: dict, ex: list[int], union_size: int, base: np.ndarray) -> np.ndarray:
        """points_features.features with history counts minus the excluded prompts' labels."""
        pack, norms = self.pack, g["norms"]
        sid = pack["rep"][norms]
        cnt = (self.cnt[norms] - self.own_cnt(ex, norms)).astype(np.float32)
        acc_n = cnt.sum(1)
        nb_best = np.zeros((len(norms), 4), np.float32)
        nb_votes = np.zeros(len(norms), np.float32)
        nb_gsum = np.zeros(len(norms), np.float32)
        o = np.argsort(norms)
        sn = norms[o]
        for q, s in zip(g["neighbours"], g["neighbour_sims"]):
            qn, qg = PF.prompt_groups(pack, self.tiers, int(q))
            pos = np.searchsorted(sn, qn)
            ok = pos < len(sn)
            ok[ok] = sn[pos[ok]] == qn[ok]
            rows, grp = o[pos[ok]], qg[ok]
            nb_best[rows, grp - 1] = np.maximum(nb_best[rows, grp - 1], s)
            nb_votes[rows] += 1
            nb_gsum[rows] += grp
        nbs = g["neighbour_sims"]
        size5 = float(np.log10(np.median(pack["sizes"][g["neighbours"][:5]])))
        lens = np.array([len(pack["strings"][i]) for i in sid.tolist()], np.float32)
        words = np.array([pack["strings"][i].count(" ") + 1 for i in sid.tolist()], np.float32)
        n = len(norms)
        cols = [base, pack["pv4"][sid], np.log1p(cnt), (cnt[:, 0] / (acc_n + 1))[:, None],
                (cnt[:, 3] / (acc_n + 1))[:, None], nb_best, nb_votes[:, None],
                (nb_gsum / np.maximum(nb_votes, 1))[:, None],
                np.full((n, 1), nbs[0]), np.full((n, 1), nbs[:5].mean()), np.full((n, 1), size5),
                np.full((n, 1), np.log10(union_size or n)), lens[:, None], words[:, None]]
        X = np.hstack(cols).astype(np.float32)
        assert X.shape[1] == len(PF.FEATURES)
        return X
