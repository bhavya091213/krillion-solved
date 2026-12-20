"""GPU (DirectML) version of score_lm.py: distilgpt2 surprise for shortlisted (prompt, answer) pairs.

For each shortlisted row: log p(" answer" | "<prompt>. Answer:") and the unconditional
log p(" answer" | "Answer:"). Only the answer positions go through the LM head, so the vocab
projection costs little. Rows outside the shortlist stay NaN.

The shortlist is label-free (shortlist.py): every answer of prompts with <= CAP answers, else
the CAP answers ranked by (has Wikipedia article, pv_best_log, zipf). It covers test prompts too.

Raw columns (block_lm_raw_<model>.npy):
  lm_total, lm_mean, lm_first, lm_ntok, lm_uncond_total, lm_uncond_mean

    python score_lm_gpu.py --cap 400 --sample 20000      # throughput test
    python score_lm_gpu.py --cap 0                        # full run, every row (about 30 min on RX 6900 XT)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(3)
sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "surprise"
RAW_COLUMNS = ["lm_total", "lm_mean", "lm_first", "lm_ntok", "lm_uncond_total", "lm_uncond_mean"]
MAX_ANS_TOK = 24


def load_prompts() -> tuple[list[str], np.ndarray, list[str]]:
    texts, prompt_of, answers = [], [], []
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as handle:
        for p, line in enumerate(handle):
            row = json.loads(line)
            answers.extend(row["answers"])
            prompt_of.extend([p] * len(row["answers"]))
            texts.append(row["text"].strip().rstrip(".?!"))
    return texts, np.asarray(prompt_of, dtype=np.int32), answers


@torch.no_grad()
def score_pairs(model, device, ctx: list[list[int]], ans: list[list[int]], eos: int,
                token_budget: int, log_every: int = 50) -> np.ndarray:
    """Return [n, 3]: total, first-token log-prob and n tokens of ans[i] after ctx[i]."""
    n = len(ans)
    lens = np.array([len(c) + len(a) for c, a in zip(ctx, ans)])
    order = np.argsort(lens, kind="stable")
    out = np.zeros((n, 3), dtype=np.float32)
    head = model.lm_head
    start, nb, t0 = 0, 0, time.time()
    while start < n:
        width = int(lens[order[min(n - 1, start)]])
        # grow batch while (count * max width) stays within the token budget
        end = start
        while end < n and (end - start + 1) * int(lens[order[end]]) <= token_budget:
            end += 1
        end = max(end, start + 1)
        idx = order[start:end]
        width = int(lens[idx[-1]])
        b = len(idx)
        ids = np.full((b, width), eos, dtype=np.int64)
        mask = np.zeros((b, width), dtype=np.int64)
        flat_pos, targets, owner = [], [], []
        for j, r in enumerate(idx):
            c, a = ctx[r], ans[r]
            s = c + a
            ids[j, : len(s)] = s
            mask[j, : len(s)] = 1
            flat_pos.extend(range(j * width + len(c) - 1, j * width + len(c) + len(a) - 1))
            targets.extend(a)
            owner.extend([j] * len(a))
        hid = model.transformer(input_ids=torch.from_numpy(ids).to(device),
                                attention_mask=torch.from_numpy(mask).to(device)).last_hidden_state
        h = hid.reshape(b * width, -1).index_select(0, torch.tensor(flat_pos, device=device))
        logits = head(h)
        lp = torch.log_softmax(logits, dim=-1).gather(1, torch.tensor(targets, device=device)[:, None])
        lp = lp[:, 0].float().cpu().numpy()
        owner = np.asarray(owner)
        firsts = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
        out[idx, 0] = np.add.reduceat(lp, firsts)
        out[idx, 1] = lp[firsts]
        out[idx, 2] = np.diff(np.r_[firsts, len(owner)])
        start = end
        nb += 1
        if nb % log_every == 0:
            el = time.time() - t0
            print(f"  {start:,}/{n:,} pairs, {start / el:.0f}/s, eta {(n - start) / (start / el) / 60:.1f} min",
                  flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--sample", type=int, default=0, help="score only this many rows (throughput test)")
    ap.add_argument("--device", choices=("dml", "cpu"), default="dml")
    ap.add_argument("--budget", type=int, default=8192, help="padded tokens per batch")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    if args.device == "dml":
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device("cpu")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    if args.fp16:
        model = model.half()
    model = model.to(device)

    texts, prompt_of, answers = load_prompts()
    path = OUT / f"shortlist_rows_{args.cap}.npy"
    if args.cap == 0:  # score every row
        rows = np.arange(len(answers))
    elif not path.exists():
        from shortlist import shortlist
        np.save(path, shortlist(args.cap))
    if args.cap:
        rows = np.load(path)
    if args.sample:
        rows = np.sort(np.random.default_rng(0).choice(rows, args.sample, replace=False))
    print(f"{len(rows):,} rows to score on {args.device}", flush=True)

    t0 = time.time()
    ctx_ids = [tok.encode(f"{t}. Answer:") for t in texts]
    code: dict[str, int] = {}  # dict dedup: np.unique on fixed-width strings would need GBs
    inv = np.fromiter((code.setdefault(answers[r].strip(), len(code)) for r in rows), dtype=np.int64, count=len(rows))
    uniq = list(code)
    del code
    uniq_ids = [x[:MAX_ANS_TOK] for x in tok([" " + u for u in uniq])["input_ids"]]
    ans_ids = [uniq_ids[i] for i in inv]
    print(f"tokenised in {time.time() - t0:.0f}s ({len(uniq):,} distinct answers)", flush=True)

    t1 = time.time()
    cond = score_pairs(model, device, [ctx_ids[prompt_of[r]] for r in rows], ans_ids, tok.eos_token_id, args.budget)
    t2 = time.time()
    print(f"cond: {len(rows):,} pairs in {t2 - t1:.0f}s ({len(rows) / (t2 - t1):.0f}/s)", flush=True)
    unc_ctx = tok.encode("Answer:")
    unc = score_pairs(model, device, [unc_ctx] * len(uniq), uniq_ids, tok.eos_token_id, args.budget)[inv]
    t3 = time.time()
    print(f"uncond: {len(uniq):,} answers in {t3 - t2:.0f}s ({len(uniq) / (t3 - t2):.0f}/s)", flush=True)

    raw = np.stack([cond[:, 0], cond[:, 0] / cond[:, 2], cond[:, 1], cond[:, 2],
                    unc[:, 0], unc[:, 0] / unc[:, 2]], axis=1).astype(np.float32)
    if args.sample:
        np.save(OUT / "lm_sample_check.npy", np.c_[rows, raw])
        return
    block = np.full((len(answers), len(RAW_COLUMNS)), np.nan, dtype=np.float32)
    block[rows] = raw
    name = args.model.replace("/", "_")
    np.save(OUT / f"block_lm_raw_{name}.npy", block)
    (OUT / "columns_lm_raw.json").write_text(json.dumps(RAW_COLUMNS), encoding="utf-8")
    print("saved", block.shape, f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
