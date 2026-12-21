"""Embeddings for pool v2, aligned with terms.tsv, resumable.

Same encoder and settings as scripts/embed.py and scripts/pool/embed_pool.py: bge-small-en-v1.5 ONNX
(DirectML when available), first-token (CLS) vector, unit length, max 32 tokens, stored float16.

    .venv\\Scripts\\python scripts\\pool\\embed_pool_v2.py verify        # encoder match on 100 old pool strings
    .venv\\Scripts\\python scripts\\pool\\embed_pool_v2.py run [MAX_GROUP] # copy old rows, then encode; resumes
    .venv\\Scripts\\python scripts\\pool\\embed_pool_v2.py status

Writes pool\\v2\\emb.npy float16 [n, 384] (rows not yet embedded are zero) and done.npy bool [n].
Priority groups (encode order):
  0 default gate, in a word list or a merged topic wiki     1 default gate, other (en_all >= floor views)
  2 word gate (Wiktionary)   3 food-brand gate (es/fr/it/pt/de)   4 long tail   5 low value (never by default)
Rows that are old-pool strings are copied from pool\\wiki\\emb.npy (identical text, identical vector).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
import pool_v2_sources as S  # noqa: E402

DIM = 384
CHUNK = 400_000
GROUP_NAMES = ["default: word lists + topic wikis", "default: en_all >= floor views", "word gate",
               "food-brand gate", "long tail", "low value"]


def load_session():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from embed import MODEL_FILE, MODEL_REPO
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    session = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE), opts, providers=providers)
    print(f"encoder on {session.get_providers()[0]}", flush=True)
    return session, Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))


def groups() -> np.ndarray:
    m = np.load(S.V2 / "meta.npz")
    t = np.load(S.V2 / "tier.npy")
    lists = S.source_mask(["enable", "wordfreq_en", "wiktionary_en_multiword"] + S.TOPIC_HIGH)
    g = np.full(len(t), 5, np.int8)
    g[t == S.DEFAULT] = 1
    g[(t == S.DEFAULT) & ((m["sources"] & lists) != 0)] = 0
    g[t == S.WORD] = 2
    g[t == S.FOODBRAND] = 3
    g[t == S.LONGTAIL] = 4
    return g


def open_store(n: int):
    path, done_path = S.V2 / "emb.npy", S.V2 / "done.npy"
    if path.exists():
        emb = np.load(path, mmap_mode="r+")
        assert emb.shape == (n, DIM), "emb.npy does not match terms.tsv; move it away and rerun"
        done = np.load(done_path) if done_path.exists() else np.zeros(n, bool)
    else:
        emb = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, DIM))
        done = np.zeros(n, bool)
    return emb, done


def copy_old(emb, done, old_row: np.ndarray) -> None:
    """D: is a spinning disk: read the old matrix sequentially into RAM (4.8 GB), write in row order."""
    rows = np.flatnonzero((old_row >= 0) & ~done)
    if not len(rows):
        return
    old = np.load(S.OLD / "emb.npy")
    step = 500_000
    for a in range(0, len(rows), step):
        r = rows[a:a + step]
        emb[r] = old[old_row[r]]
    del old
    emb.flush()
    done[rows] = True
    np.save(S.V2 / "done.npy", done)
    print(f"copied {len(rows):,} old-pool rows", flush=True)


def line_offsets() -> np.ndarray:
    path = S.V2 / "offsets.npy"
    if path.exists():
        return np.load(path)
    offs, pos = [], 0
    with open(S.V2 / "terms.tsv", "rb") as fh:
        for line in fh:
            offs.append(pos)
            pos += len(line)
    arr = np.array(offs, np.int64)
    np.save(path, arr)
    return arr


def displays_of(rows: np.ndarray, offs: np.ndarray) -> list[str]:
    """rows sorted ascending."""
    out = []
    with open(S.V2 / "terms.tsv", "rb") as fh:
        for i in rows:
            fh.seek(offs[i])
            out.append(fh.readline().decode("utf-8").split("\t", 1)[0] or " ")
    return out


def run(max_group: int) -> int:
    from embed import ANSWER_MAX_TOKENS, encode
    m = np.load(S.V2 / "meta.npz")
    n = len(m["sources"])
    emb, done = open_store(n)
    copy_old(emb, done, m["old_row"])
    g = groups()
    todo = np.flatnonzero(~done & (g <= max_group))
    todo = todo[np.argsort(g[todo], kind="stable")]
    print(f"to encode: {len(todo):,} rows (groups <= {max_group})", flush=True)
    session, tok = load_session()
    offs = line_offsets()
    log = S.V2 / "embed_progress.json"
    started, encoded = time.monotonic(), 0
    for a in range(0, len(todo), CHUNK):
        rows = np.sort(todo[a:a + CHUNK])
        texts = displays_of(rows, offs)
        buf = np.empty((len(rows), DIM), np.float16)
        encode(session, tok, texts, ANSWER_MAX_TOKENS, buf)
        emb[rows] = buf
        emb.flush()
        done[rows] = True
        np.save(S.V2 / "done.tmp.npy", done)
        os.replace(S.V2 / "done.tmp.npy", S.V2 / "done.npy")
        encoded += len(rows)
        rate = encoded / (time.monotonic() - started)
        left = (len(todo) - a - len(rows)) / rate / 60
        print(f"encoded {encoded:,}/{len(todo):,}  {rate:.0f}/s  ~{left:.0f} min left", flush=True)
        log.write_text(json.dumps({"encoded": encoded, "todo": int(len(todo)), "rate_per_s": round(rate),
                                   "status": status_dict(g, done)}, indent=1), encoding="utf-8")
    print("done", flush=True)
    return 0


def status_dict(g: np.ndarray, done: np.ndarray) -> dict:
    return {GROUP_NAMES[k]: {"rows": int((g == k).sum()), "embedded": int((done & (g == k)).sum())}
            for k in range(6)}


def verify() -> int:
    from embed import ANSWER_MAX_TOKENS, encode
    strings = (S.OLD / "strings.txt").read_text(encoding="utf-8").split("\n")[:-1]
    old = np.load(S.OLD / "emb.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(strings), 100, replace=False))
    session, tok = load_session()
    buf = np.empty((100, DIM), np.float32)
    encode(session, tok, [strings[i] or " " for i in idx], ANSWER_MAX_TOKENS, buf)
    ref = np.asarray(old[idx], np.float32)
    cos = (buf * ref).sum(1) / np.linalg.norm(ref, axis=1)
    res = {"n": 100, "min_cos": float(cos.min()), "mean_cos": float(cos.mean()), "below_0.999": int((cos < 0.999).sum())}
    print(json.dumps(res), flush=True)
    (S.V2 / "verify.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if res["below_0.999"] == 0 else 1


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        return verify()
    if cmd == "run":
        return run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    if cmd == "status":
        done = np.load(S.V2 / "done.npy") if (S.V2 / "done.npy").exists() else np.zeros(len(groups()), bool)
        print(json.dumps(status_dict(groups(), done), indent=1))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
