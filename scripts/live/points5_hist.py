"""points5 history: points4_hist.FoldHistory with any history set, a CPU pool and extra label-free features.

History sets (dev prompts only, except the opt-in "all" set below):
  fold f (0..4)  dev prompts of the other four folds (as points4)
  "fwd"          dev archive days < 121 plus every dev unlimited prompt (forward-in-time check)
  None           every dev prompt (serving, dev-only pack data/models/points5/)
  "all"          every prompt's answer list: dev + locked test + extras, as HISTORY only (serving, all-history pack
                 data/models/points5_all/). Training rows and evaluation still come from dev prompts only; locked-test
                 prompts carry no tier labels in `tiers`, so tier counts stay dev-only by construction.
The pool runs on the CPU over history norms only (no GPU). Everything else is the points4 code path.

Extra columns (computed from the candidate's neighbour provenance and the neighbours' list sizes / days only):
  topic (off-topic-guesses.md): gap_top1, in_top1, in_top3, log_size_ratio
  era:  nb1_logsize (log10 size of the top neighbour's list), nb10_wlogsize (similarity-weighted mean log10 size of
        the top-10 neighbours), nb5_day (mean archive day of the top-5 neighbours; NaN when all are unlimited)
"""

from __future__ import annotations

import numpy as np
import torch

import config as K
import history as H
import points_features as PF
import points4_hist as P4

OUT = K.LIVE / "points5"
MODELS = K.ROOT / "data" / "models" / "points5"
MODELS_ALL = K.ROOT / "data" / "models" / "points5_all"  # all-history pack (hist_set "all")
TOPIC = ["gap_top1", "in_top1", "in_top3", "log_size_ratio"]
ERA = ["nb1_logsize", "nb10_wlogsize", "nb5_day"]
FEATURES = list(PF.FEATURES) + TOPIC + ERA


def day_of(pid: str) -> float:
    """Archive day number of a prompt id, NaN for unlimited mode."""
    return float(pid.split("-")[1]) if pid.startswith("archive") else float("nan")


def hist_set(pack: dict, split) -> list[int]:
    if split == "all":  # history only: never training rows or evaluation for non-dev prompts
        return list(range(len(pack["ids"])))
    dev, fold_of = P4.split_info(pack)
    if split is None:
        return dev
    if split == "fwd":
        return [p for p in dev if not (day_of(pack["ids"][p]) >= 121)]
    return [p for p in dev if fold_of[p] != split]


class Hist5(P4.FoldHistory):
    def __init__(self, pack: dict, tiers: dict, split, threads: int = 5):
        super().__init__(pack, tiers, None)
        hist = hist_set(pack, split)
        self.split = split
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
        self.by_text = {}
        for p in hist:
            self.by_text.setdefault(self.key[p], []).append(p)
        self.days = np.array([day_of(s) for s in pack["ids"]])
        # prompts with tier labels (dev); unlabelled history (locked test, extras) exists only in split "all"
        self.labelled = np.bincount(pp, weights=(grp > 0), minlength=n_p) > 0
        torch.set_num_threads(threads)
        self._E = None

    def point_features(self, g: dict, ex: list[int], union_size: int, base: np.ndarray) -> np.ndarray:
        """FoldHistory.point_features; with unlabelled neighbours (split "all" only) the neighbour-tier columns
        (nb_common..nb_kr, nb_votes_dev, nb_mean_group) use the labelled neighbours only, as their names say.
        Without this an unlabelled neighbour's group 0 would index column -1 (nb_kr)."""
        X = super().point_features(g, ex, union_size, base)
        nb = np.asarray(g["neighbours"])
        lab = self.labelled[nb]
        if lab.all():
            return X
        norms = g["norms"]
        nb_best = np.zeros((len(norms), 4), np.float32)
        nb_votes = np.zeros(len(norms), np.float32)
        nb_gsum = np.zeros(len(norms), np.float32)
        o = np.argsort(norms)
        sn = norms[o]
        for q, s in zip(nb[lab], np.asarray(g["neighbour_sims"])[lab]):
            qn, qg = PF.prompt_groups(self.pack, self.tiers, int(q))
            pos = np.searchsorted(sn, qn)
            ok = pos < len(sn)
            ok[ok] = sn[pos[ok]] == qn[ok]
            rows, grp = o[pos[ok]], qg[ok]
            nb_best[rows, grp - 1] = np.maximum(nb_best[rows, grp - 1], s)
            nb_votes[rows] += 1
            nb_gsum[rows] += grp
        c = PF.FEATURES.index("nb_common")
        X[:, c:c + 4] = nb_best
        X[:, PF.FEATURES.index("nb_votes_dev")] = nb_votes
        X[:, PF.FEATURES.index("nb_mean_group")] = nb_gsum / np.maximum(nb_votes, 1)
        return X

    # ---- CPU pool over history norms -------------------------------------------------------------
    def _pool(self):
        if self._E is None:
            emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
            self.hnorms = np.flatnonzero(self.np > 0)
            r = self.pack["rep"][self.hnorms]
            o = np.argsort(r)
            E = np.empty((len(r), emb.shape[1]), np.float32)
            for a in range(0, len(o), 200_000):
                oo = o[a:a + 200_000]
                E[oo] = emb[r[oo]]
            self._E = torch.from_numpy(E)
            self.pos = np.full(len(self.pack["rep"]), -1, np.int64)
            self.pos[self.hnorms] = np.arange(len(self.hnorms))
        return self._E

    def pool_top(self, qvecs, n, excludes):
        E = self._pool()
        out = []
        for i in range(0, len(qvecs), 16):
            q = torch.from_numpy(qvecs[i:i + 16].astype(np.float16).astype(np.float32))
            extra = max(len(e) for e in excludes[i:i + 16])
            vals, idx = torch.topk(E @ q.T, n + extra, dim=0)
            vals, idx = vals.numpy().T, idx.numpy().T
            for j in range(len(vals)):
                x, v = self.hnorms[idx[j]], vals[j]
                if len(excludes[i + j]):
                    keep = ~np.isin(x, excludes[i + j])
                    x, v = x[keep], v[keep]
                out.append((x[:n].astype(np.int64), v[:n].astype(np.float32)))
        return out

    def norm_cos(self, norms, q):
        E = self._pool()
        pos = self.pos[norms]
        assert (pos >= 0).all()
        return (E[torch.from_numpy(pos)] @ torch.from_numpy(q.astype(np.float16).astype(np.float32))).numpy()

    def generate(self, pemb, q, ex, pool, k=K.K_PROMPTS, w_pool=0.01, w_votes=0.02):
        """points4_hist.FoldHistory.generate with the CPU cosine."""
        nb, nbs = self.neighbours(pemb, q, ex, k)
        pid, _ = pool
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
        pc = self.norm_cos(norms, q)
        return dict(norms=norms.astype(np.int32), pre_score=bs + w_pool * pc + w_votes * vt, best_sim=bs, cos=pc,
                    votes=vt, sim_sum=ss, neighbours=nb, neighbour_sims=nbs.astype(np.float32))

    # ---- extra features ---------------------------------------------------------------------------
    def extra_features(self, g: dict) -> np.ndarray:
        pack, norms = self.pack, g["norms"]
        nb, nbs = g["neighbours"], g["neighbour_sims"]
        sizes = pack["sizes"].astype(np.float64)
        n = len(norms)
        o = np.argsort(norms)
        sn = norms[o]
        min_size = np.full(n, np.inf)
        in1 = np.zeros(n, np.float32)
        in3 = np.zeros(n, np.float32)
        for r, q in enumerate(nb):
            qn = H.prompt_norms(pack, int(q))
            pos = np.searchsorted(sn, qn)
            ok = pos < n
            ok[ok] = sn[pos[ok]] == qn[ok]
            rows = o[pos[ok]]
            min_size[rows] = np.minimum(min_size[rows], sizes[q])
            if r == 0:
                in1[rows] = 1
            if r < 3:
                in3[rows] = 1
        listed = np.isfinite(min_size)
        top1 = float(nbs[0]) if len(nbs) else 0.0
        gap = np.where(listed, top1 - g["best_sim"], 1.0)
        med3 = float(np.median(sizes[nb[:3]])) if len(nb) else 1.0
        lsr = np.where(listed, np.log10(np.where(listed, min_size, 1.0) / max(med3, 1.0)), 9.0)
        ls = np.log10(np.maximum(sizes[nb[:10]], 1.0))
        w = np.maximum(nbs[:10], 1e-6)
        d5 = self.days[nb[:5]]
        d5 = float(np.nanmean(d5)) if np.isfinite(d5).any() else np.nan
        era = [float(ls[0]) if len(ls) else 0.0, float((ls * w).sum() / w.sum()) if len(ls) else 0.0, d5]
        return np.column_stack([gap, in1, in3, lsr] + [np.full(n, v) for v in era]).astype(np.float32)

    def features5(self, g: dict, ex: list[int], union: int, base: np.ndarray) -> np.ndarray:
        X = np.hstack([self.point_features(g, ex, union, base), self.extra_features(g)])
        assert X.shape[1] == len(FEATURES)
        return X
