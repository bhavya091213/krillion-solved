"""Nested fitted features that borrow labels from OTHER prompts.

Both classes follow combine's fitted-feature contract: obj(S, target) -> float32 [rows of target, k],
where S is the tuple of dev folds whose labels may be used and target is a dev fold index (never in
S) or "nondev". cvlib.nested() calls them so that, in outer fold i, training fold j only sees folds
other than i and j, fold i sees the 4 other folds, and in fit-all mode non-dev rows see all 5 dev
folds. A row's own prompt is never in S, so its own tiers never shape its features.

History (idea A): the same normalised answer string in the allowed prompts: how often it appears,
in which tiers, weighted by prompt-to-prompt cosine similarity. Counts are rescaled by 4/len(S) so
3-fold (training) and 4-fold (held-out) fits share one scale.

PKernel (idea B): the k most similar allowed prompts; what their Krillions looked like in
within-prompt percentile space (signed offsets from the borrowed mean, a z-distance, a Gaussian
kernel density of this row under the neighbours' Krillions) plus kernel-weighted lift tables.
"""

from __future__ import annotations

import numpy as np

import pkcommon as K

C = K.C
COL = {c: i for i, c in enumerate(C.BASE_COLS)}
LM_PATH = C.EXP / "surprise" / "block_lm_distilgpt2.npy"


class History:
    NAMES = ["hA_n", "hA_krill", "hA_rd", "hA_common", "hA_n_w", "hA_krill_w", "hA_krill_maxsim",
             "hA_maxsim", "hA_krill_share", "hA_tier_mean"]

    def __init__(self, tiers):
        self.aid = K.answer_ids()
        self.rp = K.row_prompt()
        self.S = K.prompt_sim()
        self.tiers = tiers
        dev = C.rows_of(C.DEV_IDS)
        fop = K.fold_of_prompt()
        self.order = dev[np.argsort(self.aid[dev], kind="stable")]
        self.ofold = fop[self.rp[self.order]]
        self.mem: dict = {}

    def __call__(self, S: tuple, target):
        key = (S, str(target))
        if key not in self.mem:
            self.mem[key] = self._fit(S, target)
        return self.mem[key]

    def _fit(self, S, target):
        tr = self.order[np.isin(self.ofold, S)]
        a_tr = self.aid[tr]
        rows = C.target_rows(target)
        a_t = self.aid[rows]
        lo = np.searchsorted(a_tr, a_t, "left")
        hi = np.searchsorted(a_tr, a_t, "right")
        cnt = hi - lo
        ti = np.repeat(np.arange(len(rows)), cnt)
        start = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt)
        pos = start + np.arange(cnt.sum())
        other = tr[pos]
        t = self.tiers[other]
        sim = self.S[self.rp[rows[ti]], self.rp[other]].astype(np.float64)
        n = len(rows)
        scale = 4.0 / len(S)
        bc = lambda w: np.bincount(ti, weights=w, minlength=n)  # noqa: E731
        gem = (t == C.GEM).astype(np.float64)
        n_app = bc(np.ones(len(ti)))
        n_gem = bc(gem)
        out = np.zeros((n, len(self.NAMES)), np.float32)
        out[:, 0] = n_app * scale
        out[:, 1] = n_gem * scale
        out[:, 2] = bc(((t == 3) | (t == 4)).astype(np.float64)) * scale
        out[:, 3] = bc((t <= 2).astype(np.float64)) * scale
        out[:, 4] = bc(np.clip(sim, 0, None)) * scale
        out[:, 5] = bc(np.clip(sim, 0, None) * gem) * scale
        mg = np.zeros(n)
        np.maximum.at(mg, ti[gem > 0], sim[gem > 0])
        ma = np.zeros(n)
        np.maximum.at(ma, ti, sim)
        out[:, 6] = mg
        out[:, 7] = ma
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, 8] = np.where(n_app > 0, n_gem / n_app, np.nan)
            out[:, 9] = np.where(n_app > 0, bc(t.astype(np.float64)) / n_app, np.nan)
        return out


class PKernel:
    PCT = ["zipf_pct", "chars_pct", "cos_prompt_pct", "cos_centroid_pct", "neighbour_sim_pct", "pv_best_pct",
           "lm_total_pct", "lm_mean_pct"]
    GRIDS = [("pv_best_pct", "cos_prompt_pct"), ("zipf_pct", "neighbour_sim_pct")]
    NB, ALPHA = 10, 0.05

    def __init__(self, base, tiers, k=30, tau=0.05, bw=0.15):
        self.k, self.tau, self.bw = k, tau, bw
        lm = np.load(LM_PATH, mmap_mode="r")
        X = np.empty((C.N, len(self.PCT)), np.float32)
        for j, c in enumerate(self.PCT):
            X[:, j] = lm[:, 7 if c == "lm_total_pct" else 8] if c.startswith("lm_") else base[:, COL[c]]
        self.X = np.nan_to_num(X, nan=0.5)
        self.tiers = tiers
        self.S = K.prompt_sim()
        self.fop = K.fold_of_prompt()
        nb = self.NB
        b = lambda x: np.clip((x * nb).astype(int), 0, nb - 1)  # noqa: E731
        pj = {c: j for j, c in enumerate(self.PCT)}
        self.cells = [(b(self.X[:, pj[u]]) * nb + b(self.X[:, pj[v]])).astype(np.int16) for u, v in self.GRIDS]
        # per dev prompt: its Krillions' percentile vectors and per-grid krill share / row share
        P = len(K.PIDS)
        self.kx: dict[int, np.ndarray] = {}
        self.kshare = np.zeros((len(self.GRIDS), P, nb * nb))
        self.rshare = np.zeros((len(self.GRIDS), P, nb * nb))
        for p in C.DEV_IDS:
            s, e = C.RANGES[p]
            pi = K.PIDX[p]
            g = tiers[s:e] == C.GEM
            if not g.any():
                continue
            self.kx[pi] = self.X[s:e][g]
            for gi, cell in enumerate(self.cells):
                c = cell[s:e]
                self.kshare[gi, pi] = np.bincount(c[g], minlength=nb * nb) / g.sum()
                self.rshare[gi, pi] = np.bincount(c, minlength=nb * nb) / (e - s)
        self.NAMES = ([f"pk_d_{c}" for c in self.PCT] + ["pk_zdist", "pk_kde", "pk_maxsim"]
                      + [f"pk_lift_{u}_x_{v}" for u, v in self.GRIDS])
        self.mem: dict = {}

    def __call__(self, S: tuple, target):
        key = (S, str(target))
        if key not in self.mem:
            self.mem[key] = self._fit(S, target)
        return self.mem[key]

    def _fit(self, S, target):
        allowed = np.array([pi for pi in self.kx if self.fop[pi] in S])
        if target == "nondev":  # same prompt order as cvlib.NONDEV_ROWS
            dev = set(C.DEV_IDS)
            pids = [p for p in C.RANGES if p not in dev]
        else:
            pids = C.FOLDS[target]
        rows = C.target_rows(target)
        parts = []
        for p in pids:
            s, e = C.RANGES[p]
            pi = K.PIDX[p]
            sims = self.S[pi, allowed]
            top = np.argsort(-sims)[: self.k]
            nq, sq = allowed[top], sims[top]
            w = np.exp((sq - sq.max()) / self.tau)
            w /= w.sum()
            # weighted mean / sd over neighbours of each neighbour's mean Krillion vector
            mq = np.stack([self.kx[q].mean(0) for q in nq])
            m = (w[:, None] * mq).sum(0)
            sd = np.sqrt((w[:, None] * (mq - m) ** 2).sum(0)) + 0.05
            x = self.X[s:e]
            f = np.empty((e - s, len(self.NAMES)), np.float32)
            d = x - m
            f[:, : len(self.PCT)] = d
            f[:, len(self.PCT)] = np.sqrt(((d / sd) ** 2).mean(1))
            # Gaussian KDE under all neighbour Krillions, each neighbour prompt carrying weight w
            pts = np.concatenate([self.kx[q] for q in nq])
            pw = np.concatenate([np.full(len(self.kx[q]), wq / len(self.kx[q])) for q, wq in zip(nq, w)])
            kde = np.zeros(e - s)
            for a in range(0, e - s, 20000):
                xa = x[a:a + 20000]
                d2 = ((xa[:, None, :] - pts[None, :, :]) ** 2).sum(2)
                kde[a:a + 20000] = np.exp(-d2 / (2 * self.bw ** 2)) @ pw
            f[:, len(self.PCT) + 1] = np.log(kde + 1e-12)
            f[:, len(self.PCT) + 2] = sq.max()
            for gi, cell in enumerate(self.cells):
                ks = (w[:, None] * self.kshare[gi, nq]).sum(0)
                rs = (w[:, None] * self.rshare[gi, nq]).sum(0)
                lift = np.log((ks + self.ALPHA / self.NB ** 2) / (rs + self.ALPHA / self.NB ** 2))
                f[:, len(self.PCT) + 3 + gi] = lift[cell[s:e]]
            parts.append(f)
        res = np.concatenate(parts)
        assert len(res) == len(rows)
        return res
