"""Embed the Wikipedia pool strings (and the qualifier texts) with the same encoder and
settings as scripts/embed.py: bge-small-en-v1.5 ONNX, DirectML when available, CLS vector,
unit length, max 32 tokens, stored float16.

Writes D:\\Data\\krillion-solved\\pool\\wiki\\emb.npy [n, 384] and brackets_emb.npy.
Run after build_pool.py:  .venv\\Scripts\\python scripts\\pool\\embed_pool.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
sys.path.insert(0, str(ROOT / "scripts"))
from embed import ANSWER_MAX_TOKENS, DIMENSIONS, encode, load_encoder  # noqa: E402

OUT = Path(r"D:\Data\krillion-solved\pool\wiki")


def embed_file(session, tokenizer, source: Path, target: Path) -> None:
    texts = source.read_text(encoding="utf-8").split("\n")[:-1]
    print(f"{source.name}: {len(texts)} texts", flush=True)
    tmp = target.with_name(target.stem + ".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(texts), DIMENSIONS))
    encode(session, tokenizer, [t if t else " " for t in texts], ANSWER_MAX_TOKENS, out)
    out.flush()
    del out
    tmp.replace(target)


def main() -> int:
    session, tokenizer = load_encoder()
    embed_file(session, tokenizer, OUT / "brackets.txt", OUT / "brackets_emb.npy")
    embed_file(session, tokenizer, OUT / "strings.txt", OUT / "emb.npy")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
