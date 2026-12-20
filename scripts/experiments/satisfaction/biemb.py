"""Bi-encoder satisfaction model: a small MLP on frozen bge-small embeddings.

Input per answer row (label-free): answer vector a, prompt vector p, a*p, a - c
(c = mean answer vector of the prompt's whole set), and cos(a,p), cos(a,c).
Heads: Krillion (listwise softmax), quip (listwise over Krillion+quipped),
tier (pointwise 3-way: rare / deepcut / other, auxiliary).

Out-of-fold: fit on 4 dev folds, score every row of the 5th. Test rows are
scored by a model fitted on all dev folds (--test).

Run: python biemb.py --name v1 [--grade-w 0.3] [--tier-w 0.1] [--epochs 8] [--test]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from common import DATASET, GEM, N_ROWS, OUT, RARE, DEEPCUT, grades, meta, prompt_order, tiers_dev_only

torch.set_num_threads(3)
EMB = np.load(DATASET / "emb_answers.npy", mmap_mode="r")
EMB_INDEX = np.load(DATASET / "emb_index.npy", mmap_mode="r")
EMB_PROMPTS = np.load(DATASET / "emb_prompts.npy")


def centroids(ranges, order) -> np.ndarray:
    path = OUT / "prompt_centroids.npy"
    if path.exists():
        return np.load(path)
    out = np.zeros((len(order), 384), dtype=np.float32)
    for k, pid in enumerate(order):
        s, e = ranges[pid]
        acc = np.zeros(384, dtype=np.float64)
        for a in range(s, e, 200_000):
            b = min(e, a + 200_000)
            acc += EMB[np.asarray(EMB_INDEX[a:b])].astype(np.float32).sum(0)
        c = acc / (e - s)
        out[k] = c / (np.linalg.norm(c) + 1e-9)
    np.save(path, out)
    return out


FEATS = np.load(DATASET / "features.npy", mmap_mode="r")
USE_FEATS = False
_FSTAT = None


def feat_stats():
    """Label-free column mean/std from every 50th row."""
    global _FSTAT
    if _FSTAT is None:
        x = np.asarray(FEATS[::50], dtype=np.float64)
        _FSTAT = (x.mean(0).astype(np.float32), (x.std(0) + 1e-6).astype(np.float32))
    return _FSTAT


def row_inputs(rows: np.ndarray, pidx: np.ndarray, cents: np.ndarray) -> np.ndarray:
    a = EMB[np.asarray(EMB_INDEX[rows])].astype(np.float32)
    p = EMB_PROMPTS[pidx]
    c = cents[pidx]
    cap = (a * p).sum(1, keepdims=True)
    cac = (a * c).sum(1, keepdims=True)
    parts = [a, p, a * p, a - c, cap * 10, cac * 10]
    if USE_FEATS:
        mu, sd = feat_stats()
        parts.append(np.clip((np.asarray(FEATS[rows]) - mu) / sd, -5, 5))
    return np.hstack(parts).astype(np.float32)


class Net(nn.Module):
    def __init__(self, d_in: int, hidden: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout))
        self.k = nn.Linear(hidden // 2, 1)
        self.q = nn.Linear(hidden // 2, 1)
        self.t = nn.Linear(hidden // 2, 3)

    def forward(self, x):
        h = self.body(x)
        return self.k(h).squeeze(-1), self.q(h).squeeze(-1), self.t(h)


def build_pool(pid, ranges, g, tiers, tree, rng, args):
    """Candidate rows for one training prompt (indices relative to start)."""
    s, e = ranges[pid]
    gg = g[s:e]
    pos = np.flatnonzero(gg >= 1)
    neg_all = np.flatnonzero(gg == 0)
    hard = np.empty(0, dtype=np.int64)
    if args.hard > 0 and tree is not None:
        t = tree[s:e]
        top = np.argsort(-np.nan_to_num(t, nan=-np.inf), kind="stable")[: args.hard + len(pos)]
        hard = top[gg[top] == 0][: args.hard]
    rare = np.flatnonzero((tiers[s:e] == RARE) & (gg == 0))
    if len(rare) > args.rare:
        rare = rng.choice(rare, args.rare, replace=False)
    pool = np.setdiff1d(neg_all, np.concatenate([hard, rare]))
    rnd = rng.choice(pool, min(args.random, len(pool)), replace=False) if len(pool) else np.empty(0, np.int64)
    rows = np.unique(np.concatenate([pos, hard, rare, rnd]).astype(np.int64))
    return rows


def prepare(train_ids, ranges, pos_of, g, tiers, tree, cents, args, seed):
    rng = np.random.default_rng(seed)
    data = []
    for pid in train_ids:
        s, _ = ranges[pid]
        rel = build_pool(pid, ranges, g, tiers, tree, rng, args)
        if not (g[s + rel] == 2).any():
            continue
        rows = s + rel
        x = row_inputs(rows, np.full(len(rows), pos_of[pid]), cents)
        t = tiers[rows]
        tier_cls = np.where(t == RARE, 0, np.where(t == DEEPCUT, 1, 2))
        data.append((torch.from_numpy(x), torch.from_numpy(g[rows].astype(np.int64)),
                     torch.from_numpy(tier_cls.astype(np.int64))))
    return data


def listwise(logits, positive):
    lp = torch.log_softmax(logits, 0)
    return -torch.logsumexp(lp[positive], 0)


def train(data, d_in, args, seed):
    torch.manual_seed(seed)
    net = Net(d_in, args.hidden, args.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * ((len(data) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
    rng = np.random.default_rng(seed)
    ce = nn.CrossEntropyLoss()
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(data))
        run = 0.0
        for b in range(0, len(order), args.batch):
            loss = 0.0
            for i in order[b : b + args.batch]:
                x, gr, tc = data[i]
                k, q, t = net(x)
                l = listwise(k, gr == 2)
                if args.grade_w > 0:
                    l = l + args.grade_w * listwise(q, gr >= 1)
                if args.tier_w > 0:
                    l = l + args.tier_w * ce(t, tc)
                loss = loss + l
            loss = loss / len(order[b : b + args.batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss) * len(order[b : b + args.batch])
        print(f"    epoch {ep + 1}: loss {run / len(order):.3f}", flush=True)
    return net


@torch.no_grad()
def score_prompts(nets, ids, ranges, pos_of, cents, out_k, out_q):
    for n in nets:
        n.eval()
    for pid in ids:
        s, e = ranges[pid]
        for a in range(s, e, 100_000):
            b = min(e, a + 100_000)
            rows = np.arange(a, b)
            x = torch.from_numpy(row_inputs(rows, np.full(b - a, pos_of[pid]), cents))
            ks, qs = zip(*[(k, q) for k, q, _ in (n(x) for n in nets)])
            out_k[a:b] = torch.stack(ks).mean(0).numpy()
            out_q[a:b] = torch.stack(qs).mean(0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--hard", type=int, default=40)
    ap.add_argument("--rare", type=int, default=20)
    ap.add_argument("--random", type=int, default=100)
    ap.add_argument("--grade-w", type=float, default=0.3)
    ap.add_argument("--tier-w", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--test", action="store_true", help="also fit on all dev and score test rows")
    ap.add_argument("--feats", action="store_true", help="append the 25 label-free base features")
    ap.add_argument("--only-rest", action="store_true", help="with --test: skip folds, reuse saved dev scores")
    args = ap.parse_args()
    global USE_FEATS
    USE_FEATS = args.feats

    ranges, folds, test = meta()
    order = prompt_order()
    pos_of = {pid: k for k, pid in enumerate(order)}
    cents = centroids(ranges, order)
    g = grades()
    tiers = tiers_dev_only()
    tree = np.load(DATASET / "tree_scores.npy", mmap_mode="r")
    out_k = np.full(N_ROWS, np.nan, dtype=np.float32)
    out_q = np.full(N_ROWS, np.nan, dtype=np.float32)
    d_in = 384 * 4 + 2 + (FEATS.shape[1] if USE_FEATS else 0)
    t0 = time.monotonic()
    if args.only_rest:  # keep existing out-of-fold dev scores, (re)score non-dev prompts only
        out_k = np.load(OUT / f"bi_{args.name}_k.npy")
        out_q = np.load(OUT / f"bi_{args.name}_q.npy")
    for fi in ([] if args.only_rest else args.folds if args.folds else range(len(folds))):
        train_ids = [p for j, f in enumerate(folds) if j != fi for p in f]
        nets = []
        for sd in range(args.seeds):
            data = prepare(train_ids, ranges, pos_of, g, tiers, tree, cents, args, 100 + sd)
            print(f"fold {fi + 1} seed {sd}: {len(data)} prompts, {sum(len(d[0]) for d in data)} rows, "
                  f"{time.monotonic() - t0:.0f}s", flush=True)
            nets.append(train(data, d_in, args, 100 + sd))
        score_prompts(nets, folds[fi], ranges, pos_of, cents, out_k, out_q)
        print(f"  fold {fi + 1} scored, {time.monotonic() - t0:.0f}s", flush=True)
    if args.test:
        dev = [p for f in folds for p in f]
        nets = []
        for sd in range(args.seeds):
            data = prepare(dev, ranges, pos_of, g, tiers, tree, cents, args, 100 + sd)
            nets.append(train(data, d_in, args, 100 + sd))
        rest = [p for p in order if p not in set(dev)]  # test + prompts outside the split
        score_prompts(nets, rest, ranges, pos_of, cents, out_k, out_q)
        print(f"  test scored, {time.monotonic() - t0:.0f}s", flush=True)
    np.save(OUT / f"bi_{args.name}_k.npy", out_k)
    np.save(OUT / f"bi_{args.name}_q.npy", out_q)
    (OUT / f"bi_{args.name}_args.json").write_text(json.dumps(vars(args)), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
