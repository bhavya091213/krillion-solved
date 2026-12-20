"""Cluster dev quips into reason types. Two variants: raw quip embedding, and quip embedding with the
answer + prompt embeddings regressed out (to remove topic and keep the 'why'). Prints cluster sizes,
distinctive words and 3 example quips per cluster.  Run: python cluster.py [--k 6] [--resid] [--show 3]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "tastetypes"


def load():
    L = [json.loads(x) for x in (OUT / "quips_dev.jsonl").open(encoding="utf-8")]
    Q = np.load(OUT / "quip_emb.npy")
    idx = np.load(DATA / "emb_index.npy", mmap_mode="r")
    EA = np.load(DATA / "emb_answers.npy", mmap_mode="r")
    rows = np.array([x["row"] for x in L])
    A = np.asarray(EA[np.asarray(idx[rows])], dtype=np.float32)
    meta = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    order = {p: i for i, p in enumerate(meta["ranges"])}  # ranges keyed in prompts.jsonl order
    P = np.load(DATA / "emb_prompts.npy")[[order[x["pid"]] for x in L]]
    return L, Q, A, P


def residual(Q, A, P):
    Z = np.hstack([A, P])
    R = Q - Ridge(alpha=1.0).fit(Z, Q).predict(Z)
    return R / np.linalg.norm(R, axis=1, keepdims=True)


WORD = re.compile(r"[a-z']+")


def words(t):
    return set(WORD.findall(t.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--resid", action="store_true")
    ap.add_argument("--show", type=int, default=3)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    L, Q, A, P = load()
    X = residual(Q, A, P) if a.resid else Q
    km = KMeans(a.k, n_init=10, random_state=0).fit(X)
    lab = km.labels_
    df = Counter(w for x in L for w in words(x["quip"]))
    n = len(L)
    rng = np.random.default_rng(0)
    gem = np.array([x["is_gem"] for x in L])
    for c in range(a.k):
        m = np.flatnonzero(lab == c)
        cdf = Counter(w for i in m for w in words(L[i]["quip"]))
        lift = sorted(((cdf[w] / len(m)) / (df[w] / n), w) for w in cdf if cdf[w] >= 8)[::-1][:12]
        print(f"\n== cluster {c}: {len(m)} quips ({gem[m].sum()} Krillions)  words: {' '.join(w for _, w in lift)}")
        for i in rng.choice(m, min(a.show, len(m)), replace=False):
            print(f"   {L[i]['answer'][:28]:28s} | {L[i]['quip'][:110]}")
    if a.save:
        np.save(OUT / a.save, lab.astype(np.int8))


if __name__ == "__main__":
    main()
