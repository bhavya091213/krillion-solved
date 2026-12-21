"""points5 kind features: does a candidate come from past prompts that ask for the same KIND of thing?

Whole-prompt similarity pulls in answers of the wrong kind ("common sports injury" -> sports from sports prompts).
Five label-free columns per (prompt, candidate), from prompt TEXTS and fold-honest history membership only (the
scored prompt's own answers, tiers, quips and list position are never inputs):

  kind_best      max over the candidate's source neighbours of cos(head phrase of query, head phrase of source)
  kind_wmean     the same, neighbour-similarity-weighted mean over source neighbours
  kind_same      share of the candidate's source neighbours whose head noun equals the query's head noun
  kind_same_sim  best whole-prompt similarity among same-head source neighbours (0 if none)
  kind_cand      cos(candidate answer embedding, query head phrase embedding)

Source neighbours = the K_PROMPTS nearest history prompts of the split (as in generation) whose list contains the
candidate. Pool-only candidates (no source neighbour) get NaN in the first three columns.
Head phrase: prompt_parser.head_phrase (the project's rule parser, read-only import); head noun = singular last word
(after "type/kind/breed ... of", the word after "of").

    python scripts/live/points5_kind.py 0 1 2 3 4 fwd      -> data/live/points5/kind_<split>.npz (tr_K, ev_K)
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np

import config as K
import history as H
import points5_hist as P5

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "prompt_types"))
from prompt_parser import head_phrase  # noqa: E402

KIND = ["kind_best", "kind_wmean", "kind_same", "kind_same_sim", "kind_cand"]
PURE = {"type", "kind", "variety", "varieties", "brand", "style", "breed", "species", "sort", "form", "genre",
        "flavor", "flavour", "make", "model", "cut", "shade", "piece", "part", "item", "article", "unit", "line",
        "family", "branch", "types", "kinds", "brands", "styles", "breeds", "sorts", "forms", "genres"}
HEADS_FILE = P5.OUT / "kind_heads.npz"


def singular(w: str) -> str:
    if len(w) <= 3 or w.endswith(("ss", "us", "is")):
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses", "zes")):
        return w[:-2]
    return w[:-1] if w.endswith("s") else w


def heads(text: str) -> tuple[str, str]:
    """(head phrase, head noun), lower case."""
    t = re.sub(r"\([^()]*\)", " ", text)
    ph = head_phrase(re.sub(r"\s+", " ", t).strip().rstrip("?.!")).lower()
    ph = re.sub(r"[^a-z0-9' -]+", " ", ph).strip() or text.lower()
    parts = re.split(r"\s+of\s+", ph)
    noun = parts[0]
    for nxt in parts[1:]:
        if noun.split()[-1] in PURE:
            noun = nxt
    words = noun.split() or ph.split() or ["?"]
    return ph, singular(words[-1])


def head_table(pack: dict) -> dict:
    """Head phrase / noun / embedding of every prompt text (cached)."""
    if HEADS_FILE.exists():
        d = np.load(HEADS_FILE, allow_pickle=False)
        return dict(phrase=d["phrase"], noun=d["noun"], emb=d["emb"])
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from embed import MODEL_FILE, MODEL_REPO, PROMPT_MAX_TOKENS, encode
    hs = [heads(t) for t in pack["texts"]]
    sess = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE), providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))
    phrases = [h[0] for h in hs]
    emb = np.empty((len(phrases), 384), np.float32)
    for a in range(0, len(phrases), 64):
        encode(sess, tok, phrases[a:a + 64], PROMPT_MAX_TOKENS, emb[a:a + 64])
    out = dict(phrase=np.array(phrases), noun=np.array([h[1] for h in hs]), emb=emb)
    np.savez(HEADS_FILE, **out)
    return out


class KindFeat:
    def __init__(self, pack: dict, tiers: dict, split, ans_emb: np.ndarray, heads_: dict):
        self.pack = pack
        self.fh = P5.Hist5(pack, tiers, split, 1)
        self.pemb = np.load(K.DATA / "emb_prompts.npy")
        self.ans, self.hd = ans_emb, heads_
        self.cache = {}

    def neighbours(self, p: int):
        if p not in self.cache:
            ex = self.fh.excluded(p)
            self.cache = {p: self.fh.neighbours(self.pemb, self.pemb[p].copy(), ex, K.K_PROMPTS)}
        return self.cache[p]

    def __call__(self, p: int, norms: np.ndarray) -> np.ndarray:
        nb, nbs = self.neighbours(p)
        nb = np.asarray(nb)
        nbs = np.asarray(nbs, np.float32)
        n = len(norms)
        o = np.argsort(norms)
        sn = norms[o]
        M = np.zeros((n, len(nb)), bool)
        for r, q in enumerate(nb):
            qn = H.prompt_norms(self.pack, int(q))
            pos = np.searchsorted(sn, qn)
            ok = pos < n
            ok[ok] = sn[pos[ok]] == qn[ok]
            M[o[pos[ok]], r] = True
        he = self.hd["emb"]
        hc = (he[nb] @ he[p]).astype(np.float32)
        same = (self.hd["noun"][nb] == self.hd["noun"][p]).astype(np.float32)
        cnt = M.sum(1)
        has = cnt > 0
        best = np.where(M, hc[None, :], -np.inf).max(1) if len(nb) else np.full(n, -np.inf)
        w = M * nbs[None, :]
        wsum = w.sum(1)
        wmean = (w @ hc) / np.maximum(wsum, 1e-9)
        share = (M @ same) / np.maximum(cnt, 1)
        ssim = np.where(M & (same[None, :] > 0), nbs[None, :], 0.0).max(1) if len(nb) else np.zeros(n)
        cand = self.ans[self.pack["rep"][norms]].astype(np.float32) @ he[p]
        nan = np.float32(np.nan)
        return np.column_stack([np.where(has, best, nan), np.where(has, wmean, nan), np.where(has, share, nan),
                                ssim, cand]).astype(np.float32)


def per_prompt(kf: KindFeat, p_rows: np.ndarray, norms: np.ndarray) -> np.ndarray:
    """Kind features for rows given per-row prompt ids (rows of one prompt are contiguous)."""
    out = np.zeros((len(norms), len(KIND)), np.float32)
    start = np.r_[0, np.flatnonzero(np.diff(p_rows)) + 1, len(p_rows)]
    for a, b in zip(start[:-1], start[1:]):
        out[a:b] = kf(int(p_rows[a]), norms[a:b])
    return out


def load_ans() -> np.ndarray:
    return np.load(K.DATA / "emb_answers.npy")


def main() -> None:
    pack = H.load()
    import points_features as PF
    tiers = PF.load_tiers(pack)
    hd = head_table(pack)
    ans = load_ans()
    t0 = time.time()
    for s in sys.argv[1:]:
        split = s if s == "fwd" else int(s)
        kf = KindFeat(pack, tiers, split, ans, hd)
        d = np.load(P5.OUT / f"rows_{s}.npz")
        out = {}
        if "tr_p" in d.files:
            out["tr_K"] = per_prompt(kf, d["tr_p"], d["tr_norms"])
        ptr, ps = d["ev_ptr"], d["ev_p"]
        ev_p = np.repeat(ps, np.diff(ptr))
        out["ev_K"] = per_prompt(kf, ev_p, d["ev_norms"])
        np.savez(P5.OUT / f"kind_{s}.npz", **out)
        print(f"[{time.time() - t0:5.0f}s] kind {s}: tr {len(out.get('tr_K', []))} ev {len(out['ev_K'])}", flush=True)


if __name__ == "__main__":
    main()
