"""Step 2a: embed every distinct word with bge-small-en-v1.5 (ONNX, CPU only, 3 threads).

Writes data/experiments/charm/cache/word_emb.npy float16 [words, 384], unit length.
Loads the model the same way scripts/embed.py does, but forces CPUExecutionProvider.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

CACHE = Path(r"D:\Dev\krillion-solved\data\experiments\charm\cache")
BATCH = 1024


def main() -> int:
    words = json.loads((CACHE / "words.json").read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(hf_hub_download("BAAI/bge-small-en-v1.5", "onnx/model.onnx"),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(hf_hub_download("BAAI/bge-small-en-v1.5", "tokenizer.json"))
    tokenizer.enable_truncation(max_length=16)
    tokenizer.enable_padding()
    names = {i.name for i in session.get_inputs()}
    out = np.lib.format.open_memmap(CACHE / "word_emb.tmp.npy", mode="w+", dtype=np.float16, shape=(len(words), 384))
    order = sorted(range(len(words)), key=lambda i: len(words[i]))
    started = time.monotonic()
    for b, start in enumerate(range(0, len(order), BATCH)):
        rows = order[start:start + BATCH]
        enc = tokenizer.encode_batch([words[i] for i in rows])
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
        vec = session.run(None, feeds)[0][:, 0, :]
        vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        out[rows] = vec.astype(np.float16)
        if b % 100 == 0:
            done = start + len(rows)
            rate = done / (time.monotonic() - started)
            print(f"{done}/{len(words)} {rate:.0f}/s ~{(len(words) - done) / rate / 60:.0f} min left", flush=True)
    out.flush()
    del out
    (CACHE / "word_emb.tmp.npy").replace(CACHE / "word_emb.npy")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
