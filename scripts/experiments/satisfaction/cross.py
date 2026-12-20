"""Cross-encoder satisfaction model (adapted from scripts/train_cross.py).

Reads "prompt [SEP] answer". Heads: Krillion logit (listwise over the list) and,
optionally, a quip logit (listwise over Krillion+quipped) on the CLS vector.
Lists: all Krillions + quipped + hard negatives (tree shortlist) + rare-tier
negatives + random negatives. Fit on 4 dev folds, score the 5th fold's top-K
tree shortlist. Scores only dev (the shortlist needs tree_scores).

Run: python cross.py --name X [--model M] [--grade-w 0.3] [--hard 40] [--rare 0] [--random 12]
     [--epochs 3] [--lr 3e-5] [--benchmark] [--device dml|cpu]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DATASET, N_ROWS, OUT, RARE, grades, load_texts, meta, tiers_dev_only

torch.set_num_threads(3)


def pick_device(name):
    if name == "dml":
        import torch_directml
        return torch_directml.device()
    return torch.device("cpu")


class Model(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, ignore_mismatched_sizes=True)
        self.q = nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, batch):
        out = self.enc(**batch, output_hidden_states=True)
        cls = out.hidden_states[-1][:, 0]
        return out.logits.squeeze(-1), self.q(cls).squeeze(-1)


def training_list(s, e, g, tiers, tree, rng, args):
    gg = g[s:e]
    pos = np.flatnonzero(gg >= 1) if args.grade_w > 0 else np.flatnonzero(gg == 2)
    top = np.argsort(-np.nan_to_num(tree[s:e], nan=-np.inf), kind="stable")[: args.hard + 10]
    hard = top[~np.isin(top, pos)][: args.hard]
    rare = np.flatnonzero((tiers[s:e] == RARE) & (gg == 0))
    rare = np.setdiff1d(rare, hard)
    if len(rare) > args.rare:
        rare = rng.choice(rare, args.rare, replace=False)
    pool = np.setdiff1d(np.flatnonzero(gg == 0), np.concatenate([hard, rare]))
    rnd = rng.choice(pool, min(args.random, len(pool)), replace=False) if len(pool) else np.empty(0, np.int64)
    return np.concatenate([pos, hard, rare, rnd]).astype(np.int64)


def listwise(logits, positive):
    lp = torch.log_softmax(logits, 0)
    return -torch.logsumexp(lp[positive], 0)


def encode(tok, device, prompt, answers, max_len):
    b = tok([prompt] * len(answers), answers, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in b.items()}


def train_fold(train_ids, ranges, texts, answers, g, tiers, tree, tok, device, args, seed, max_steps=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(args.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_total = args.epochs * len(train_ids) // args.per_step
    warm = max(1, int(args.warmup * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1.0, (st + 1) / warm) * max(0.05, 1 - st / max(1, steps_total)) if args.decay else min(1.0, (st + 1) / warm))
    model.train()
    t0, steps = time.monotonic(), 0
    for ep in range(args.epochs):
        run, n = 0.0, 0
        for c, k in enumerate(rng.permutation(len(train_ids)), start=1):
            pid = train_ids[k]
            s, e = ranges[pid]
            if not (g[s:e] == 2).any():
                continue
            rel = training_list(s, e, g, tiers, tree, rng, args)
            kl, ql = model(encode(tok, device, texts[pid], [answers[s + i] for i in rel], args.max_len))
            gr = torch.from_numpy(g[s + rel].astype(np.int64))
            loss = listwise(kl.float().cpu(), gr == 2)
            if args.grade_w > 0:
                loss = loss + args.grade_w * listwise(ql.float().cpu(), gr >= 1)
            (loss / args.per_step).backward()
            run, n = run + float(loss), n + 1
            if c % args.per_step == 0:
                opt.step(); sched.step(); opt.zero_grad(); steps += 1
                if max_steps and steps >= max_steps:
                    return model, (time.monotonic() - t0) / (steps * args.per_step)
        print(f"    epoch {ep + 1}: loss {run / max(1, n):.3f}, {time.monotonic() - t0:.0f}s", flush=True)
    return model, 0.0


@torch.no_grad()
def score(model, ids, ranges, texts, answers, tree, tok, device, args, out_k, out_q):
    model.eval()
    for pid in ids:
        s, e = ranges[pid]
        top = np.argsort(-np.nan_to_num(tree[s:e], nan=-np.inf), kind="stable")[: args.shortlist]
        ans = [answers[s + i] for i in top]
        ks, qs = [], []
        for a in range(0, len(ans), 256):
            kl, ql = model(encode(tok, device, texts[pid], ans[a : a + 256], args.max_len))
            ks.append(kl.float().cpu()); qs.append(ql.float().cpu())
        out_k[s + top] = torch.cat(ks).numpy()
        out_q[s + top] = torch.cat(qs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--device", default="dml")
    ap.add_argument("--grade-w", type=float, default=0.3)
    ap.add_argument("--hard", type=int, default=40)
    ap.add_argument("--rare", type=int, default=0)
    ap.add_argument("--random", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--decay", type=int, default=1)
    ap.add_argument("--per-step", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--shortlist", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="*", default=[5])
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    ranges, folds, _ = meta()
    texts, answers = load_texts()
    g, tiers = grades(), tiers_dev_only()
    tree = np.load(DATASET / "tree_scores.npy")
    tok = AutoTokenizer.from_pretrained(args.model)
    device = pick_device(args.device)
    if args.benchmark:
        _, sec = train_fold(folds[0], ranges, texts, answers, g, tiers, tree, tok, device, args, 5, max_steps=10)
        print(f"{sec:.2f}s per prompt, ~{sec * 1019 * args.epochs * 5 / 60:.0f} min training for 5 folds", flush=True)
        return
    paths = [OUT / f"cx_{args.name}_{h}.npy" for h in ("k", "q")]
    out_k, out_q = [np.load(p) if p.exists() else np.full(N_ROWS, np.nan, np.float32) for p in paths]
    t0 = time.monotonic()
    for fi in (args.folds if args.folds is not None else range(len(folds))):
        train_ids = [p for j, f in enumerate(folds) if j != fi for p in f]
        for sd in args.seeds:
            print(f"fold {fi + 1} seed {sd}  {time.monotonic() - t0:.0f}s", flush=True)
            model, _ = train_fold(train_ids, ranges, texts, answers, g, tiers, tree, tok, device, args, sd)
            tk = np.full(N_ROWS, np.nan, np.float32); tq = tk.copy()
            score(model, folds[fi], ranges, texts, answers, tree, tok, device, args, tk, tq)
            m = np.isfinite(tk)
            # seeds: summed logits (rank-equivalent to their mean)
            out_k[m] = tk[m] if sd == args.seeds[0] else out_k[m] + tk[m]
            out_q[m] = tq[m] if sd == args.seeds[0] else out_q[m] + tq[m]
            del model
        np.save(paths[0], out_k); np.save(paths[1], out_q)
        print(f"  fold {fi + 1} saved  {time.monotonic() - t0:.0f}s", flush=True)
    (OUT / f"cx_{args.name}_args.json").write_text(json.dumps(vars(args)), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
