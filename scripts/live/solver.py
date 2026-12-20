"""Live solver core: prompt text -> candidates from history -> features -> final model -> guesses."""

from __future__ import annotations

import time

import numpy as np

import config as K
import accept as A
import candidates as C
import features_live as FL
import history as H
from models import FinalModel


class Solver:
    def __init__(self, use_lm: bool = True, log=print):
        t = time.time()
        self.pack = H.load()
        self.pemb = np.load(K.DATA / "emb_prompts.npy")
        self.emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
        self.model = FinalModel()
        FL.warm()
        C.pool_matrix(self.pack)
        self.lm = None
        if use_lm:
            from lm import LM
            self.lm = LM()
        self.accept = A.load()
        self.encoder = None
        self.kr_count = None
        log(f"solver ready in {time.time() - t:.0f}s")

    def embed(self, text: str) -> np.ndarray:
        if self.encoder is None:
            from embed import PROMPT_MAX_TOKENS, encode, load_encoder
            self.encoder = (load_encoder(), encode, PROMPT_MAX_TOKENS)
        (session, tok), encode, max_tokens = self.encoder
        out = np.empty((1, self.pemb.shape[1]), np.float32)
        encode(session, tok, [text], max_tokens, out)
        return out[0]

    def _neighbour_krillions(self, norms, nb, nbs) -> np.ndarray:
        """Similarity of the most similar neighbour prompt (dev labels only) where the norm was a Krillion."""
        out = np.zeros(len(norms), np.float32)
        for q, s in zip(nb, nbs):
            g = self.pack["dev_gems"].get(int(q))
            if g is not None:
                hit = np.isin(norms, g)
                out[hit] = np.maximum(out[hit], s)
        return out

    def solve(self, text: str, q: np.ndarray | None = None, exclude_prompt: int | None = None,
              cap: int = K.MAX_CANDIDATES, k: int = K.K_PROMPTS, n: int = K.N_POOL,
              size_mode: str = "neighbours", prior: float = 0.0, w_accept: float = 1.0) -> dict:
        tm = {}
        t0 = time.time()
        q = self.embed(text) if q is None else q
        g = C.generate(self.pack, self.pemb, q, k=k, n=n, cap=0 if self.accept else cap,
                       exclude_prompt=exclude_prompt)
        acc = np.zeros(len(g["norms"]), np.float32)
        if self.accept is not None:  # P(accepted) logit: pre-rank for the cap, and a term of the final score
            acc = self.accept.predict(A.features(self.pack, g, exclude_prompt), raw_score=True,
                                      num_threads=K.THREADS).astype(np.float32)
            keep = np.argsort(-acc, kind="stable")[:cap]
            g = {**g, **{key: g[key][keep] for key in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
            acc = acc[keep]
        norms = g["norms"]
        tm["candidates"] = time.time() - t0
        sid = self.pack["rep"][norms]
        answers = [self.pack["strings"][i] for i in sid.tolist()]
        o = np.argsort(sid)
        vec = np.empty((len(sid), self.emb.shape[1]), np.float32)
        vec[o] = self.emb[sid[o]]
        t1 = time.time()
        lm = self.lm.score(text, answers) if self.lm is not None else np.full((len(sid), 2), np.nan, np.float32)
        tm["lm"] = time.time() - t1
        log_size = None
        if size_mode == "neighbours":  # the true accepted-list size is unknown: borrow the 5 nearest prompts'
            log_size = float(np.log10(np.median(self.pack["sizes"][g["neighbours"][:5]])))
        X = FL.build(answers, self.pack["zipf"][sid], vec, q, self.pack["pv4"][sid], text, lm, log_size, tm)
        t2 = time.time()
        raw = self.model.predict(X)
        nbk = self._neighbour_krillions(norms, g["neighbours"], g["neighbour_sims"])
        score = raw + w_accept * acc + (prior * nbk if prior else 0.0)
        tm["model"] = time.time() - t2
        tm["total"] = time.time() - t0
        order = np.argsort(-score, kind="stable")
        return dict(norms=norms[order], answers=[answers[i] for i in order], score=score[order], raw=raw[order], nbk=nbk[order], acc=acc[order], timings=tm,
                    neighbours=g["neighbours"], neighbour_sims=g["neighbour_sims"])
