"""Embed every distinct Wikipedia "(qualifier)" text with bge-small on CPU (3 threads).

Sources: data/dataset/pageviews_titles.json and, if present, wikidepth/scan.pkl.
Writes data/experiments/wikidepth/quals.json (list) + quals.npy (float16 unit vectors);
re-running embeds only new qualifiers.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
from embed import MODEL_FILE, MODEL_REPO, encode  # noqa: E402

OUT_DIR = ROOT / "data" / "experiments" / "wikidepth"


def gather() -> set[str]:
    quals: set[str] = set()
    titles = json.loads((ROOT / "data" / "dataset" / "pageviews_titles.json").read_text(encoding="utf-8"))
    for views in titles.values():
        quals.update(b for b in views if b)
    scan = OUT_DIR / "scan.pkl"
    if scan.exists():
        with scan.open("rb") as handle:
            en = pickle.load(handle)["en"]
        for views in en.values():
            quals.update(b for b in views if b)
    return quals


def main() -> int:
    quals = gather()
    names_path, vec_path = OUT_DIR / "quals.json", OUT_DIR / "quals.npy"
    old_names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else []
    old_vecs = np.load(vec_path) if vec_path.exists() else np.zeros((0, 384), np.float16)
    new = sorted(quals - set(old_names))
    print(f"{len(quals)} qualifiers, {len(new)} to embed", flush=True)
    if new:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE), options, providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))
        vecs = np.zeros((len(new), 384), np.float16)
        encode(session, tokenizer, new, 16, vecs)
        old_names = old_names + new
        old_vecs = np.vstack([old_vecs, vecs])
        np.save(vec_path, old_vecs)
        names_path.write_text(json.dumps(old_names, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
