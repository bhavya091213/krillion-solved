"""Embed every prompt and every distinct answer with a frozen sentence encoder.

Uses the ONNX export of BAAI/bge-small-en-v1.5 through ONNX Runtime, on the
GPU via DirectML when available (works on AMD cards) and on the CPU otherwise.

Writes, under data/dataset/:
  emb_answers.npy   float16 [distinct answers, 384], unit length
  emb_index.npy     int32   [all answers in prompts.jsonl order] -> row above
  emb_prompts.npy   float32 [prompts in prompts.jsonl order, 384]
  emb_meta.json     model name and a digest of the answers it was built from

Run: python scripts/embed.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from build_dataset import DATASET_DIR, PROMPTS_PATH

MODEL_REPO = "BAAI/bge-small-en-v1.5"
MODEL_FILE = "onnx/model.onnx"
DIMENSIONS = 384
ANSWER_MAX_TOKENS = 32
PROMPT_MAX_TOKENS = 64
BATCH_SIZE = 512
PROGRESS_EVERY_BATCHES = 200

ANSWERS_PATH = DATASET_DIR / "emb_answers.npy"
INDEX_PATH = DATASET_DIR / "emb_index.npy"
PROMPT_EMB_PATH = DATASET_DIR / "emb_prompts.npy"
META_PATH = DATASET_DIR / "emb_meta.json"


def answers_digest(rows: list[dict]) -> str:
    hasher = hashlib.sha256()
    for row in rows:
        hasher.update("\n".join(row["answers"]).encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()


def load_encoder() -> tuple[ort.InferenceSession, Tokenizer]:
    model_path = hf_hub_download(MODEL_REPO, MODEL_FILE)
    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))
    available = ort.get_available_providers()
    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in available]
    session = ort.InferenceSession(model_path, providers=providers)
    print(f"encoder running on {session.get_providers()[0]}", flush=True)
    return session, tokenizer


def encode(session: ort.InferenceSession, tokenizer: Tokenizer, texts: list[str], max_tokens: int, out: np.ndarray) -> None:
    """Fill out[i] with the unit-length embedding of texts[i]. Batches run shortest first."""
    tokenizer.enable_truncation(max_length=max_tokens)
    tokenizer.enable_padding()
    input_names = {i.name for i in session.get_inputs()}
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    started = time.monotonic()
    for batch_number, start in enumerate(range(0, len(order), BATCH_SIZE)):
        rows = order[start : start + BATCH_SIZE]
        encoded = tokenizer.encode_batch([texts[i] for i in rows])
        feeds = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
        hidden = session.run(None, feeds)[0]
        vectors = hidden[:, 0, :]  # this model uses the first token's vector
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        out[rows] = vectors.astype(out.dtype)
        if batch_number and batch_number % PROGRESS_EVERY_BATCHES == 0:
            done = start + len(rows)
            rate = done / (time.monotonic() - started)
            print(f"  {done}/{len(texts)}  {rate:.0f}/s  ~{(len(texts) - done) / rate / 60:.0f} min left", flush=True)


def main() -> int:
    if not PROMPTS_PATH.exists():
        print("Dataset missing. Run scripts/build_dataset.py first.", file=sys.stderr)
        return 1
    with PROMPTS_PATH.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    digest = answers_digest(rows)
    if META_PATH.exists() and json.loads(META_PATH.read_text(encoding="utf-8")).get("digest") == digest:
        print("Embeddings are already up to date.")
        return 0

    row_of: dict[str, int] = {}
    index = np.empty(sum(len(r["answers"]) for r in rows), dtype=np.int32)
    position = 0
    for row in rows:
        for answer in row["answers"]:
            index[position] = row_of.setdefault(answer, len(row_of))
            position += 1
    distinct = list(row_of)
    print(f"{len(rows)} prompts, {len(index)} answers, {len(distinct)} distinct", flush=True)

    session, tokenizer = load_encoder()
    prompt_vectors = np.empty((len(rows), DIMENSIONS), dtype=np.float32)
    encode(session, tokenizer, [r["text"] for r in rows], PROMPT_MAX_TOKENS, prompt_vectors)

    temporary = ANSWERS_PATH.with_name("emb_answers.tmp.npy")
    answer_vectors = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=(len(distinct), DIMENSIONS))
    encode(session, tokenizer, distinct, ANSWER_MAX_TOKENS, answer_vectors)
    answer_vectors.flush()
    del answer_vectors

    temporary.replace(ANSWERS_PATH)
    np.save(INDEX_PATH, index)
    np.save(PROMPT_EMB_PATH, prompt_vectors)
    META_PATH.write_text(json.dumps({"model": MODEL_REPO, "digest": digest}), encoding="utf-8")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
