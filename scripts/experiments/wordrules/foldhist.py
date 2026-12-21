"""Fold-honest history for evaluating a dev prompt (no GPU, no acceptance model).

For an evaluated prompt p in dev fold f the history is every dev prompt outside fold f, minus prompts whose
text equals p's text (case and spacing folded). Test prompts are never used. From that history:
  neighbours  the 40 most similar history prompts (bge-small prompt embeddings, as the live solver);
  pool        the 20,000 history norms closest to the prompt embedding;
  candidates  union, pre-ranked by the live solver's cheap label-free score, capped at 10,000
              (points2 caps by the acceptance model instead; that model saw labels of 700 dev prompts);
  features    points_features.features with norm counts and tier counts recomputed on the history only.
"""

from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, r"D:\Dev\krillion-solved\scripts\live")
import config as K  # noqa: E402
import history as H  # noqa: E402
import points_features as PF  # noqa: E402

K_PROMPTS, N_POOL, CAP = K.K_PROMPTS, K.N_POOL, K.MAX_CANDIDATES


def _key(text: str) -> str:
    return " ".join(text.lower().split())


class FoldHistory:
    def __init__(self):
        self.pack = H.load()
        self.tiers = PF.load_tiers(self.pack)
        self.pemb = np.load(K.DATA / "emb_prompts.npy").astype(np.float32)
        split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
        self.fold_of = {pid: j for j, f in enumerate(split["dev_folds"]) for pid in f}
        ids = self.pack["ids"]
        self.pfold = np.array([self.fold_of.get(pid, -1) for pid in ids])  # -1 = test, never history
        self.pkey = [_key(t) for t in self.pack["texts"]]
        ptr = self.pack["p_ptr"]
        self.entry_prompt = np.repeat(np.arange(len(ids)), np.diff(ptr))
        self.nkey = {}
        for i, s in enumerate(self.pack["strings"]):
            self.nkey.setdefault(H.norm_key(s), int(self.pack["norm_of"][i]))
        self._E = None

    # ---- history masks -------------------------------------------------------------------------
    def allowed(self, p: int) -> np.ndarray:
        a = (self.pfold >= 0) & (self.pfold != self.pfold[p])
        twins = [q for q, k in enumerate(self.pkey) if k == self.pkey[p]]
        a[twins] = False
        return a

    def context(self, p: int) -> dict:
        a = self.allowed(p)
        m = a[self.entry_prompt]
        pn = self.pack["p_norm"]
        n_norm = len(self.pack["rep"])
        np_p = np.bincount(pn[m], minlength=n_norm).astype(np.int32)
        g = self.tiers["p_group"]
        mg = m & (g > 0)
        cnt = np.zeros((n_norm, 4), np.int32)
        np.add.at(cnt, (pn[mg], g[mg] - 1), 1)
        return dict(allowed=a, np_p=np_p, cnt=cnt)

    # ---- embeddings ----------------------------------------------------------------------------
    def E(self) -> np.ndarray:
        if self._E is None:
            emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
            rep = self.pack["rep"]
            out = np.empty((len(rep), emb.shape[1]), np.float16)
            for a in range(0, len(rep), 400_000):
                r = rep[a:a + 400_000]
                o = np.argsort(r)
                blk = np.empty((len(r), emb.shape[1]), np.float16)
                blk[o] = emb[r[o]]
                out[a:a + len(r)] = blk
            self._E = out
        return self._E

    def pool_many(self, prompts: list[int], masks: list[np.ndarray], n: int = N_POOL):
        """Top-n allowed norms by cosine for each prompt (masks: bool [norms], True = allowed)."""
        E = self.E()
        Q = self.pemb[prompts]
        best_s = [np.empty(0, np.float32) for _ in prompts]
        best_i = [np.empty(0, np.int64) for _ in prompts]
        step = 262_144
        for a in range(0, len(E), step):
            S = np.asarray(E[a:a + step], np.float32) @ Q.T
            for j in range(len(prompts)):
                s = np.where(masks[j][a:a + step], S[:, j], -np.inf)
                top = np.argpartition(-s, min(n, len(s) - 1))[:n]
                cs, ci = np.r_[best_s[j], s[top]], np.r_[best_i[j], top + a]
                if len(cs) > n:
                    k = np.argpartition(-cs, n - 1)[:n]
                    cs, ci = cs[k], ci[k]
                best_s[j], best_i[j] = cs, ci
        out = []
        for s, i in zip(best_s, best_i):
            o = np.argsort(-s, kind="stable")
            keep = np.isfinite(s[o])
            out.append((i[o][keep], s[o][keep].astype(np.float32)))
        return out

    def cos(self, norms: np.ndarray, p: int) -> np.ndarray:
        return (np.asarray(self.E()[norms], np.float32) @ self.pemb[p]).astype(np.float32)

    # ---- candidates and features ---------------------------------------------------------------
    def generate(self, p: int, ctx: dict, pool, cap: int = CAP) -> dict:
        sims = self.pemb @ self.pemb[p]
        sims[~ctx["allowed"]] = -np.inf
        nb = np.argsort(-sims)[:K_PROMPTS]
        nbs = sims[nb].astype(np.float32)
        parts = [H.prompt_norms(self.pack, q) for q in nb]
        pid = pool[0]
        allnorm = np.concatenate(parts + [pid]).astype(np.int64)
        sim_of = np.concatenate([np.full(len(x), s, np.float32) for x, s in zip(parts, nbs)] +
                                [np.zeros(len(pid), np.float32)])
        vote_of = np.r_[np.ones(len(allnorm) - len(pid), np.float32), np.zeros(len(pid), np.float32)]
        norms, inv = np.unique(allnorm, return_inverse=True)
        bs = np.zeros(len(norms), np.float32)
        np.maximum.at(bs, inv, sim_of)
        vt = np.bincount(inv, weights=vote_of, minlength=len(norms)).astype(np.float32)
        ss = np.bincount(inv, weights=sim_of, minlength=len(norms)).astype(np.float32)
        pc = self.cos(norms, p)
        score = bs + 0.01 * pc + 0.02 * vt
        union = len(norms)
        if cap and len(norms) > cap:
            keep = np.argsort(-score, kind="stable")[:cap]
            norms, bs, pc, vt, ss = norms[keep], bs[keep], pc[keep], vt[keep], ss[keep]
        return dict(norms=norms, best_sim=bs, cos=pc, votes=vt, sim_sum=ss, neighbours=nb, neighbour_sims=nbs,
                    union=union)

    def features(self, ctx: dict, g: dict) -> np.ndarray:
        pack = {**self.pack, "norm_np": ctx["np_p"]}
        tiers = {"p_group": self.tiers["p_group"], "cnt": ctx["cnt"]}
        return PF.features(pack, tiers, g, None, g["union"])

    def rep_string(self, norm: int) -> str:
        return self.pack["strings"][self.pack["rep"][norm]]
