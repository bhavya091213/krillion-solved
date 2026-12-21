"""Fold-honest query vectors for every development prompt.

For a prompt in fold f everything below is fitted on train_mask(D, f) prompts only (other folds, identical texts
dropped). Query vectors, all unit length in the bge-small answer space:
    plain    the prompt embedding itself (baseline)
    ridge    ridge map prompt -> tier-weighted centroid of its accepted answers
    ridge_hi ridge map prompt -> centroid of its deep cut / Krillion answers
    lin      contrastive residual linear map unit(q + q A), multi-positive InfoNCE, tier-weighted positives
    mlp      same with a 2-layer MLP residual
    nbr      k neighbour-prompt centroids (tier-weighted answer centroid of each of the k most similar train
             prompts) with their prompt similarities (query expansion)

    python scripts/experiments/retriever/queries.py   -> data/experiments/retriever/queries.npz
"""

from __future__ import annotations

import time

import numpy as np
import torch

import rcommon as R

TIER_W = np.array([1.0, 1.0, 1.5, 2.0, 3.0, 4.0], np.float32)
K_NBR = 10
RIDGE_L = (0.3, 1.0, 3.0, 10.0, 30.0)
torch.set_num_threads(4)


def centroids(D, A, idx, hi=False):
    out = np.zeros((len(idx), 384), np.float32)
    for n, p in enumerate(idx):
        t = D["ans_tier"][p]
        rows = D["ans_rows"][p]
        if hi:
            sel = t >= 4
            rows, t = rows[sel], t[sel]
        if len(rows) == 0:
            continue
        e = np.asarray(A[np.sort(rows)], np.float32)
        w = TIER_W[t[np.argsort(rows)]]
        out[n] = (w[:, None] * e).sum(0) / w.sum()
    return out


def ridge(X, Y, lam):
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    return W


def ridge_cv(X, Y, folds):
    best = None
    for lam in RIDGE_L:
        sc = []
        for g in np.unique(folds):
            tr, va = folds != g, folds == g
            P = R.unit(X[va] @ ridge(X[tr], Y[tr], lam))
            sc.append(np.mean(np.sum(P * R.unit(Y[va]), 1)))
        if best is None or np.mean(sc) > best[0]:
            best = (np.mean(sc), lam)
    return ridge(X, Y, best[1]), best[1]


class Map(torch.nn.Module):
    def __init__(self, hidden=0):
        super().__init__()
        self.lin = torch.nn.Linear(384, 384, bias=True) if not hidden else None
        self.mlp = torch.nn.Sequential(torch.nn.Linear(384, hidden), torch.nn.GELU(),
                                       torch.nn.Linear(hidden, 384)) if hidden else None
        for m in self.modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == 384:
                torch.nn.init.zeros_(m.weight); torch.nn.init.zeros_(m.bias)
        self.logt = torch.nn.Parameter(torch.tensor(np.log(1 / 0.05), dtype=torch.float32))

    def forward(self, q):
        d = self.lin(q) if self.lin is not None else self.mlp(q)
        return torch.nn.functional.normalize(q + d, dim=-1)


def train_map(D, A, tr, hidden=0, steps=1500, n_pos=32, n_neg=4096, seed=0):
    rng = np.random.default_rng(seed)
    model = Map(hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    Q = torch.from_numpy(D["pemb"][tr])
    all_rows = np.unique(np.concatenate([D["ans_rows"][p] for p in tr]))
    for step in range(steps):
        b = rng.choice(len(tr), 64, replace=False)
        pos_rows, pos_w, owner = [], [], []
        for n, i in enumerate(b):
            t = D["ans_tier"][tr[i]].astype(int)
            pr = TIER_W[t] / TIER_W[t].sum()
            k = rng.choice(len(t), min(n_pos, len(t)), replace=False, p=pr)
            pos_rows.append(D["ans_rows"][tr[i]][k]); pos_w.append(TIER_W[t[k]]); owner.append(np.full(len(k), n))
        pos_rows = np.concatenate(pos_rows); pos_w = np.concatenate(pos_w); owner = np.concatenate(owner)
        neg_rows = rng.choice(all_rows, n_neg, replace=False)
        rows = np.r_[pos_rows, neg_rows]
        order = np.argsort(rows)
        E = np.empty((len(rows), 384), np.float32)
        E[order] = A[rows[order]]
        E = torch.from_numpy(E)
        z = model(Q[b])                              # [64, 384]
        s = (z @ E.T) * model.logt.exp()             # [64, npos + nneg]
        # a candidate is positive for prompt n only if owned by n; other prompts' positives act as negatives
        own = torch.zeros_like(s, dtype=torch.bool)
        own[torch.from_numpy(owner), torch.arange(len(pos_rows))] = True
        neg_lse = torch.logsumexp(s.masked_fill(own, -1e9), 1)          # [64]
        sp = s[torch.from_numpy(owner), torch.arange(len(pos_rows))]
        loss_i = torch.logaddexp(sp, neg_lse[torch.from_numpy(owner)]) - sp
        w = torch.from_numpy(pos_w)
        loss = (loss_i * w).sum() / w.sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def main() -> None:
    t0 = time.time()
    D = R.load()
    A = R.answer_emb()
    P = len(D["ids"])
    out = {k: np.zeros((P, 384), np.float32) for k in ("plain", "ridge", "ridge_hi", "lin", "mlp")}
    out["plain"] = R.unit(D["pemb"])
    nbr = np.zeros((P, K_NBR, 384), np.float32)
    nbr_sim = np.zeros((P, K_NBR), np.float32)
    cent_all = centroids(D, A, range(P))
    cent_hi = centroids(D, A, range(P), hi=True)
    print(f"centroids {time.time() - t0:.0f}s", flush=True)
    for f in range(5):
        tr = np.flatnonzero(R.train_mask(D, f))
        ev = np.flatnonzero(D["fold"] == f)
        X = D["pemb"][tr]
        for name, Y in (("ridge", cent_all[tr]), ("ridge_hi", cent_hi[tr])):
            ok = np.linalg.norm(Y, axis=1) > 0
            W, lam = ridge_cv(X[ok], Y[ok], D["fold"][tr][ok])
            out[name][ev] = R.unit(D["pemb"][ev] @ W)
            print(f"  fold {f} {name} lambda {lam}", flush=True)
        for name, hidden in (("lin", 0), ("mlp", 512)):
            m = train_map(D, A, tr, hidden=hidden, seed=f)
            with torch.no_grad():
                out[name][ev] = m(torch.from_numpy(D["pemb"][ev])).numpy()
            print(f"  fold {f} {name} {time.time() - t0:.0f}s", flush=True)
        sims = D["pemb"][ev] @ D["pemb"][tr].T
        top = np.argsort(-sims, 1)[:, :K_NBR]
        nbr[ev] = R.unit(cent_all[tr][top])
        nbr_sim[ev] = np.take_along_axis(sims, top, 1)
    np.savez(R.OUT / "queries.npz", nbr=nbr, nbr_sim=nbr_sim, **out)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
