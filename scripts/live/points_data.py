"""Leave-one-prompt-out candidate tables for the points policy (development prompts only).

For every dev prompt: candidates exactly as the live solver builds them with that prompt removed
(k=40 neighbours + 20,000 pool, acceptance-model pre-rank, cap 10,000), the points features
(points_features.py) and the tier-group label from the prompt's own list (0 rejected .. 4 Krillion).

Saved (data/live/points/):
  train.npz  per prompt all accepted rows (max 600) + 1,200 rejected rows, with weights that restore
             the capped set's composition; prompt index and dev fold per row.
  eval.npz   full capped sets of the evaluation prompts E (100 per size stratum <100 / 100-999 / 1k+,
             drawn from dev prompts the acceptance model was NOT trained on), with norms and labels.
  ranker.npz (--ranker) the saved Krillion ranker's raw score and the acceptance logit for E rows,
             computed as solver.py does on the same candidates (LM on the GPU, about 5 s a prompt).

    python scripts/live/points_data.py            # about 10 min
    python scripts/live/points_data.py --ranker   # about 30 min, after the first step
Test prompts are never labels here; they only feed candidates as in the live solver.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import config as K
import accept as A
import candidates as C
import history as H
import points_features as PF

OUT = K.LIVE / "points"
CAP = K.MAX_CANDIDATES
N_POS, N_NEG = 600, 1200
PER_STRATUM = 100
STRATA = ((0, 100), (100, 1000), (1000, 10**9))


def accept_train_prompts(pack) -> set[int]:
    """The 700 prompts accept.py trained on (same draws)."""
    held = set(A.e2e_sample(pack))
    train = [p for p in sorted(pack["dev_gems"]) if p not in held]
    return set(np.random.default_rng(0).choice(train, min(700, len(train)), replace=False).tolist())


def eval_prompts(pack) -> list[int]:
    excluded = accept_train_prompts(pack)
    rest = np.array([p for p in sorted(pack["dev_gems"]) if p not in excluded])
    sz = pack["sizes"][rest]
    rng = np.random.default_rng(7)
    out = []
    for lo, hi in STRATA:
        cand = rest[(sz >= lo) & (sz < hi)]
        out += rng.choice(cand, min(PER_STRATUM, len(cand)), replace=False).tolist()
    return sorted(out)


def capped_set(pack, pemb, accept, p, pool):
    g = C.generate(pack, pemb, pemb[p].copy(), cap=0, exclude_prompt=p, pool=pool)
    union = len(g["norms"])
    acc = accept.predict(A.features(pack, g, p), raw_score=True, num_threads=K.THREADS).astype(np.float32)
    keep = np.argsort(-acc, kind="stable")[:CAP]
    g = {**g, **{key: g[key][keep] for key in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
    return g, acc[keep], union


def build() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    accept = A.load()
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    fold_of = {p: j for j, f in enumerate(split["dev_folds"]) for p in f}
    dev = sorted(pack["dev_gems"])
    ev = set(eval_prompts(pack))
    rng = np.random.default_rng(3)
    tr = dict(X=[], y=[], w=[], p=[], fold=[])
    ev_rows = dict(X=[], y=[], norms=[], acc=[], p=[], ptr=[0])
    print(f"tier table ready {time.time() - t0:.0f}s; {len(dev)} dev prompts, {len(ev)} eval", flush=True)
    for a in range(0, len(dev), 64):
        chunk = dev[a:a + 64]
        pools = C.pool_top(pack, pemb[chunk], K.N_POOL, [C.exclusive_norms(pack, p) for p in chunk])
        for p, pool in zip(chunk, pools):
            g, acc, union = capped_set(pack, pemb, accept, p, pool)
            X = PF.features(pack, tiers, g, p, union)
            y = PF.label(pack, tiers, p, g["norms"])
            pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
            sp = rng.choice(pos, min(len(pos), N_POS), replace=False) if len(pos) else pos
            sn = rng.choice(neg, min(len(neg), N_NEG), replace=False)
            w = np.r_[np.full(len(sp), len(pos) / max(len(sp), 1)), np.full(len(sn), len(neg) / max(len(sn), 1))]
            pick = np.r_[sp, sn]
            tr["X"].append(X[pick]); tr["y"].append(y[pick]); tr["w"].append(w.astype(np.float32))
            tr["p"].append(np.full(len(pick), p)); tr["fold"].append(np.full(len(pick), fold_of[pack["ids"][p]]))
            if p in ev:
                ev_rows["X"].append(X); ev_rows["y"].append(y); ev_rows["norms"].append(g["norms"])
                ev_rows["acc"].append(acc); ev_rows["p"].append(p)
                ev_rows["ptr"].append(ev_rows["ptr"][-1] + len(y))
        print(f"  {a + len(chunk)}/{len(dev)} prompts {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "train.npz", **{k: np.concatenate(v) for k, v in tr.items()})
    np.savez(OUT / "eval.npz", X=np.vstack(ev_rows["X"]), y=np.concatenate(ev_rows["y"]),
             norms=np.concatenate(ev_rows["norms"]), acc=np.concatenate(ev_rows["acc"]),
             p=np.array(ev_rows["p"]), ptr=np.array(ev_rows["ptr"]),
             fold=np.array([fold_of[pack["ids"][p]] for p in ev_rows["p"]]))
    print(f"saved train ({sum(len(v) for v in tr['y'])} rows) and eval ({ev_rows['ptr'][-1]} rows) "
          f"{time.time() - t0:.0f}s", flush=True)


def ranker() -> None:
    """Krillion ranker raw score for every eval row (same candidates, same code path as solver.py)."""
    from solver import Solver
    t0 = time.time()
    S = Solver()
    pack = S.pack
    ev = np.load(OUT / "eval.npz")
    raw = np.zeros(len(ev["y"]), np.float32)
    for i, p in enumerate(ev["p"]):
        a, b = ev["ptr"][i], ev["ptr"][i + 1]
        raw[a:b] = ranker_raw(S, pack["texts"][p], S.pemb[p].copy(), ev["norms"][a:b], p)
        if i % 10 == 0:
            print(f"  {i}/{len(ev['p'])} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT / "ranker.npz", raw=raw)
    print(f"saved ranker scores {time.time() - t0:.0f}s")


def ranker_raw(S, text, q, norms, p) -> np.ndarray:
    import features_live as FL
    pack = S.pack
    sid = pack["rep"][norms]
    answers = [pack["strings"][i] for i in sid.tolist()]
    o = np.argsort(sid)
    vec = np.empty((len(sid), S.emb.shape[1]), np.float32)
    vec[o] = S.emb[sid[o]]
    lm = S.lm.score(text, answers)
    nb, _ = C.neighbour_prompts(pack, S.pemb, q, K.K_PROMPTS, p)
    log_size = float(np.log10(np.median(pack["sizes"][nb[:5]])))
    X = FL.build(answers, pack["zipf"][sid], vec, q, pack["pv4"][sid], text, lm, log_size, {})
    return S.model.predict(X)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker", action="store_true")
    ranker() if ap.parse_args().ranker else build()
