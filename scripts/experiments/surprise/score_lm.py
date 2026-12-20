"""Language-model surprise for shortlisted (prompt, answer) pairs (experiment `surprise`). CPU only.

For each shortlisted row: log p(answer | "<prompt>. Answer:") under a small causal LM, and the
unconditional log p(answer | "Answer:"). Columns:
  lm_total, lm_mean, lm_first, lm_uncond_total, lm_pmi_total (= total - uncond), lm_pmi_mean
Rows outside the shortlist are NaN. Needs the model already in the local Hugging Face cache
(local_files_only=True); it does not download anything.

    python score_lm.py --model distilgpt2 --cap 400 [--sample 2000]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(3)

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "surprise"
COLUMNS = ["lm_total", "lm_mean", "lm_first", "lm_uncond_total", "lm_pmi_total", "lm_pmi_mean"]


def load_prompts() -> tuple[list[str], list[tuple[int, int]], list[str]]:
    texts, spans, answers = [], [], []
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            s = len(answers)
            answers.extend(row["answers"])
            texts.append(row["text"].strip().rstrip(".?!"))
            spans.append((s, len(answers)))
    return texts, spans, answers


@torch.no_grad()
def answer_logprobs(model, tok, contexts: list[str], answers: list[str], batch: int = 64) -> np.ndarray:
    """Return [n, 3]: total, mean, first-token log-prob of ' answer' after each context."""
    out = np.zeros((len(answers), 3), dtype=np.float32)
    for b in range(0, len(answers), batch):
        ctx_ids = [tok.encode(c) for c in contexts[b : b + batch]]
        ans_ids = [tok.encode(" " + a.strip())[:24] for a in answers[b : b + batch]]
        seqs = [c + a for c, a in zip(ctx_ids, ans_ids)]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), tok.eos_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
        for i, (c, a) in enumerate(zip(ctx_ids, ans_ids)):
            pos = torch.arange(len(c) - 1, len(c) + len(a) - 1)
            lp = logp[i, pos, torch.tensor(a)]
            out[b + i] = (lp.sum().item(), lp.mean().item(), lp[0].item())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--sample", type=int, default=0, help="score only this many rows (throughput test)")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    texts, spans, answers = load_prompts()
    rows = np.load(OUT / f"shortlist_rows_{args.cap}.npy")
    if args.sample:
        rows = np.random.default_rng(0).choice(rows, args.sample, replace=False)
    prompt_of = np.empty(len(answers), dtype=np.int32)
    for p, (s, e) in enumerate(spans):
        prompt_of[s:e] = p
    # sort by length for tighter batches
    rows = rows[np.argsort([len(answers[r]) + len(texts[prompt_of[r]]) for r in rows], kind="stable")]
    t0 = time.time()
    cond = answer_logprobs(model, tok, [f"{texts[prompt_of[r]]}. Answer:" for r in rows], [answers[r] for r in rows])
    t1 = time.time()
    uniq, inv = np.unique([answers[r].strip().lower() for r in rows], return_inverse=True)
    unc = answer_logprobs(model, tok, ["Answer:"] * len(uniq), list(uniq))[inv]
    t2 = time.time()
    print(f"{len(rows)} cond pairs in {t1 - t0:.0f}s ({len(rows) / (t1 - t0):.0f}/s); "
          f"{len(uniq)} uncond in {t2 - t1:.0f}s", flush=True)
    if args.sample:
        return
    ntok = np.where(cond[:, 1] != 0, cond[:, 0] / np.where(cond[:, 1] == 0, 1, cond[:, 1]), 1)
    block = np.full((len(answers), len(COLUMNS)), np.nan, dtype=np.float32)
    block[rows] = np.stack(
        [cond[:, 0], cond[:, 1], cond[:, 2], unc[:, 0], cond[:, 0] - unc[:, 0], (cond[:, 0] - unc[:, 0]) / ntok], axis=1
    )
    np.save(OUT / f"block_lm_{args.model.replace('/', '_')}.npy", block)
    (OUT / "columns_lm.json").write_text(json.dumps(COLUMNS), encoding="utf-8")
    print("saved", block.shape)


if __name__ == "__main__":
    main()
