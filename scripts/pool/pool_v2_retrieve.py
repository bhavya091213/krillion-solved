"""Pool v2 retrieval: pool terms the current candidate step does not supply (phase 1: candidates + cheap features,
no ranking policy). No language model: bge-small vectors (the pool's own encoder), int8 brute force on the GPU
(DirectML), the literal spelling/sound rule engine (points3_rules) and the pool's gate rules.

Routes (each returns ranked index positions; "new" = key not among the current candidates):
  a     cosine to the prompt vector (emb_prompts / embed.encode of the prompt text)
  a2    cosine to the bge query-instruction encoding of the prompt text (QUERY_PREFIX + text)
  b     cosine to the neighbour-weighted centroid of the history answers of the 40 nearest past prompts
  bkm   max cosine to 4 weighted k-means centroids of those answers
  c     max cosine to up to 64 seed answers (Krillions of the top-10 neighbours, then sampled answers of the top 3)
  e     prompts with a literal rule only: the top 1.5M gate rows by b, filtered by RuleSet.hard_ok, in b order
Union: round-robin over the routes' lists, deduplicated.

Live use (dev-only history = every dev answer list; the prompt itself is new):
    import sys; sys.path.insert(0, r"D:\\Dev\\krillion-solved\\scripts\\pool")
    import pool_v2_retrieve as R
    rt = R.Retriever()                                    # ~2 min: 10.7 GB int8 index to the GPU, terms to RAM
    out = rt.retrieve_live(texts, exclude_keys=[set_of_current_norm_keys_per_prompt, ...], k=10_000)
    out[i]["union"] -> index positions; rt.display(pos) / rt.key(pos) / rt.rows[pos] (pool v2 row)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / "scripts", ROOT / "scripts" / "live", ROOT / "scripts" / "experiments" / "prompt_types",
          ROOT / "scripts" / "experiments" / "coverage"):
    sys.path.insert(0, str(p))
import pool_v2 as P  # noqa: E402
import pool_v2_sources as S  # noqa: E402
from pool_v2_index import INDEX  # noqa: E402

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
ROUTES = ["a", "a2", "b", "bkm", "c", "e"]
CHUNK = 2_000_000
N_RULE_SCAN = 1_500_000
N_SEEDS = 64


def plural_variants(k: str) -> list[str]:
    from cov_common import plural_variants as pv
    return pv(k)


class Retriever:
    def __init__(self, device=None):
        t0 = time.time()
        if device is None:
            import torch_directml
            device = torch_directml.device()
        self.dev = device
        self.rows = np.load(INDEX / "rows.npy")
        self.scale = np.load(INDEX / "scale.npy")
        x = np.load(INDEX / "emb_i8.npy", mmap_mode="r")
        self.n = len(self.rows)
        self.chunks = [torch.from_numpy(np.ascontiguousarray(x[a:a + CHUNK])).to(self.dev)
                       for a in range(0, self.n, CHUNK)]
        self.pool = P.load()
        self.gate = self.pool.tier[self.rows]
        self.gate_t = torch.from_numpy(self.gate.astype(np.int32)).to(self.dev)
        self._gm: dict = {}
        offs = np.load(S.V2 / "offsets.npy")
        self.blob = (S.V2 / "terms.tsv").read_bytes()
        self.offs = offs[self.rows]
        self.ends = np.r_[offs, len(self.blob)][self.rows + 1]
        self.encoder = None
        self.load_seconds = time.time() - t0

    # ---- lookup ---------------------------------------------------------------------------------------
    def _line(self, pos: int) -> list[str]:
        return self.blob[self.offs[pos]:self.ends[pos]].decode("utf-8").rstrip("\n").split("\t")

    def display(self, pos: int) -> str:
        return self._line(int(pos))[0] or " "

    def key(self, pos: int) -> str:
        return self._line(int(pos))[1]

    def pos_of_keys(self, keys: list[str], variants: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(index positions, owner key index) of embedded rows for keys (+ plural variants)."""
        ks, own = [], []
        for i, k in enumerate(keys):
            for kk in ([k, *plural_variants(k)] if variants else [k]):
                ks.append(kk); own.append(i)
        if not ks:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        r = self.pool.rows_of_keys(ks)
        pos = np.searchsorted(self.rows, r)
        pos = np.minimum(pos, self.n - 1)
        ok = (r >= 0) & (self.rows[pos] == r)
        return pos[ok].astype(np.int64), np.array(own)[ok]

    def vectors(self, pos: np.ndarray) -> np.ndarray:
        out = np.zeros((len(pos), 384), np.float32)
        cid = pos // CHUNK
        for c in np.unique(cid):
            m = np.flatnonzero(cid == c)
            idx = torch.from_numpy(pos[m] - c * CHUNK).to(self.dev)
            out[m] = self.chunks[c].index_select(0, idx).cpu().numpy().astype(np.float32)
        out *= self.scale
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)

    def gate_mask(self, gates) -> torch.Tensor:
        key = tuple(sorted(gates))
        if key not in self._gm:
            m = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            for g in key:
                m |= self.gate_t == S.TIER_NAMES.index(g)
            self._gm = {key: m}
        return self._gm[key]

    # ---- scoring --------------------------------------------------------------------------------------
    def score(self, Q: np.ndarray, groups: dict[str, list[int]]) -> dict[str, torch.Tensor]:
        """Max cosine over each group's query columns, for every index row (float32 on the device)."""
        qs = torch.from_numpy((Q * self.scale).astype(np.float16)).to(self.dev)
        out = {g: torch.empty(self.n, dtype=torch.float32, device=self.dev) for g in groups}
        a = 0
        for ch in self.chunks:
            s = ch.to(torch.float16) @ qs.T
            for g, cols in groups.items():
                v = s[:, cols[0]] if len(cols) == 1 else s[:, cols].max(1).values
                out[g][a:a + len(ch)] = v.float()
            a += len(ch)
        return out

    def top(self, s: torch.Tensor, allowed: torch.Tensor, excl: np.ndarray, k: int):
        s = torch.where(allowed, s, torch.full_like(s, -2.0))
        if len(excl):
            s[torch.from_numpy(excl).to(self.dev)] = -2.0
        v, i = torch.topk(s, k)
        v, i = v.cpu().numpy(), i.cpu().numpy().astype(np.int64)
        return i[v > -1.5], v[v > -1.5]

    # ---- queries --------------------------------------------------------------------------------------
    def encode(self, texts: list[str]) -> np.ndarray:
        from embed import PROMPT_MAX_TOKENS, encode, load_encoder
        if self.encoder is None:
            self.encoder = load_encoder()
        out = np.zeros((len(texts), 384), np.float32)
        encode(*self.encoder, texts, PROMPT_MAX_TOKENS, out)
        return out

    def history_queries(self, nb_lists: list[tuple[list[str], list[int]]], nb_sim: np.ndarray, rng) -> dict:
        """Centroid, k-means centroids and seed vectors from the neighbours' answer lists (keys, tiers)."""
        w_nb = np.exp(20.0 * (nb_sim - nb_sim.max()))
        keys, w, kr = [], [], []
        for j, (ks, ts) in enumerate(nb_lists):
            keys += ks; w += [w_nb[j]] * len(ks); kr += [(t == 5, j) for t in ts]
        pos, own = self.pos_of_keys(keys)
        if not len(pos):
            return {}
        w = np.asarray(w, np.float32)[own]
        if len(pos) > 30_000:
            pick = rng.choice(len(pos), 30_000, replace=False, p=w / w.sum())
            pos, own, w = pos[pick], own[pick], np.ones(len(pick), np.float32)
        V = self.vectors(pos)
        cen = (V * w[:, None]).sum(0)
        out = {"b": cen[None] / np.linalg.norm(cen)}
        C = V[rng.choice(len(V), min(4, len(V)), replace=False)]
        for _ in range(8):
            lab = (V @ C.T).argmax(1)
            C = np.stack([(V[lab == c] * w[lab == c, None]).sum(0) if (lab == c).any() else C[c] for c in range(len(C))])
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-6)
        out["bkm"] = C
        info = [kr[o] for o in own]
        seeds = [i for i, (is_kr, j) in enumerate(info) if is_kr and j < 10][:N_SEEDS // 4]
        top3 = [i for i, (_, j) in enumerate(info) if j < 3]
        rest = rng.choice(top3, min(N_SEEDS - len(seeds), len(top3)), replace=False).tolist() if top3 else []
        out["c"] = V[sorted(set(seeds + rest))]
        return out

    def retrieve(self, text: str, qvec: np.ndarray, q2: np.ndarray, nb_lists, nb_sim, exclude_keys: set[str],
                 k: int = 50_000, seed: int = 0) -> dict:
        """Ranked new-term index positions per route and their union, plus full score vectors (device)."""
        import points3_rules as PR
        from prompt_parser import parse
        t0 = time.time()
        rng = np.random.default_rng(seed)
        gates = P.gates_for(parse(text))
        allowed = self.gate_mask(gates)
        excl, _ = self.pos_of_keys(sorted(exclude_keys), variants=True)
        hq = self.history_queries(nb_lists, nb_sim, rng)
        blocks = {"a": qvec[None], "a2": q2[None], **hq}
        Q, groups, c0 = [], {}, 0
        for g, M in blocks.items():
            Q.append(M); groups[g] = list(range(c0, c0 + len(M))); c0 += len(M)
        sc = self.score(np.vstack(Q).astype(np.float32), groups)
        res = {"gates": gates, "routes": {}, "sims": sc}
        for g in sc:
            res["routes"][g] = self.top(sc[g], allowed, excl, k)[0]
        rs = PR.RuleSet.parse(text)
        if rs.literal and "b" in sc:
            cand, _ = self.top(sc["b"], allowed, np.zeros(0, np.int64), N_RULE_SCAN)
            ok = rs.hard_ok([self.display(p) for p in cand])
            ex = set(excl.tolist())
            res["routes"]["e"] = np.array([p for p in cand[ok] if p not in ex][:k], np.int64)
        res["union"] = round_robin([res["routes"][g] for g in ROUTES if g in res["routes"]], k)
        res["seconds"] = time.time() - t0
        return res

    def retrieve_live(self, texts: list[str], exclude_keys: list[set[str]], k: int = 10_000) -> list[dict]:
        """Live call: history = every dev answer list (dev-only pack), neighbours by prompt cosine."""
        from pool7_data import load_prompts
        dev = load_prompts()  # dev prompts only; locked test never used as history here
        lists = [([P.norm_key(a) for a in r["answers"]], r["tiers"]) for r in dev]
        pemb = np.load(ROOT / "data" / "dataset" / "emb_prompts.npy", mmap_mode="r")
        q = self.encode(texts)
        q2 = self.encode([QUERY_PREFIX + t for t in texts])
        hv = np.asarray(pemb[np.array([r["i"] for r in dev])], np.float32)
        out = []
        for i, t in enumerate(texts):
            sims = hv @ q[i]
            nb = np.argsort(-sims)[:40]
            r = self.retrieve(t, q[i], q2[i], [lists[j] for j in nb], sims[nb], exclude_keys[i], k)
            r.pop("sims")
            out.append(r)
        return out


def round_robin(lists: list[np.ndarray], k: int) -> np.ndarray:
    seen, out = set(), []
    n = max((len(x) for x in lists), default=0)
    for i in range(n):
        for x in lists:
            if i < len(x) and x[i] not in seen:
                seen.add(int(x[i])); out.append(int(x[i]))
                if len(out) >= k:
                    return np.array(out, np.int64)
    return np.array(out, np.int64)
