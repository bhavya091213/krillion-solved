"""Embed dev quip texts with the project's ONNX bge-small encoder (CPU, 3 threads).

Writes data/experiments/tastetypes/quip_emb.npy float32 [n_quips, 384], aligned to quips_dev.jsonl.
Training-target side only: these vectors never become model inputs.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
from embed import MODEL_FILE, MODEL_REPO, encode  # noqa: E402

OUT = ROOT / "data" / "experiments" / "tastetypes"


def main():
    L = [json.loads(x) for x in (OUT / "quips_dev.jsonl").open(encoding="utf-8")]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    sess = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE), so, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))
    out = np.zeros((len(L), 384), dtype=np.float32)
    encode(sess, tok, [x["quip"] for x in L], 64, out)
    np.save(OUT / "quip_emb.npy", out)
    print("done", out.shape)


if __name__ == "__main__":
    main()
