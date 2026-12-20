"""History pack for the live solver: every past prompt and every distinct answer string.

Built once from data/dataset (about 1 minute) and cached in data/live/cache/history.pkl.

Strings follow embed.py's order, so string id == row of emb_answers.npy. Strings are also grouped
by a light normal form (casefold + collapsed spaces): a "norm" is the unit for candidates and for
recall (a Krillion counts as found if its norm is in the candidate set).

Labels: only development-prompt Krillions are stored (for the optional history prior and for
evaluation). Locked test prompts contribute text and answer strings only (candidate history).
"""

from __future__ import annotations

import json
import pickle
import time

import numpy as np

import config as K

PACK = K.CACHE / "history.pkl"
GEM = 5


def norm_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _build() -> dict:
    t0 = time.time()
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    dev = {p for f in split["dev_folds"] for p in f}
    row_of: dict[str, int] = {}
    texts, ids, rounds, sizes, gems, p_sids = [], [], [], [], {}, []
    first_row: list[int] = []
    pos = 0
    with (K.DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for line in h:
            row = json.loads(line)
            sids = np.empty(len(row["answers"]), np.int32)
            for j, a in enumerate(row["answers"]):
                sid = row_of.get(a)
                if sid is None:
                    sid = row_of[a] = len(row_of)
                    first_row.append(pos + j)
                sids[j] = sid
            if row["id"] in dev:
                gems[len(ids)] = sids[np.asarray(row["tiers"]) == GEM]
            p_sids.append(sids)
            texts.append(row["text"])
            ids.append(row["id"])
            rounds.append(row["round"])
            sizes.append(len(sids))
            pos += len(sids)
    strings = list(row_of)
    del row_of
    index = np.load(K.DATA / "emb_index.npy", mmap_mode="r")
    assert np.array_equal(np.concatenate(p_sids[:50]), index[:sum(sizes[:50])]), "string order differs from embed.py"
    print(f"  read {len(ids)} prompts, {len(strings)} strings {time.time() - t0:.0f}s", flush=True)

    # norms: group strings by casefold form; representative = string seen in most prompts
    nkey: dict[str, int] = {}
    norm_of = np.fromiter((nkey.setdefault(norm_key(s), len(nkey)) for s in strings), np.int32, len(strings))
    n_norm = len(nkey)
    del nkey
    p_norm = [np.unique(norm_of[s]) for s in p_sids]
    norm_np = np.bincount(np.concatenate(p_norm), minlength=n_norm).astype(np.int32)
    str_np = np.bincount(np.concatenate([np.unique(s) for s in p_sids]), minlength=len(strings))
    order = np.lexsort((-str_np, norm_of))  # by norm, then most prompts first
    rep = np.full(n_norm, -1, np.int64)
    first = np.r_[True, norm_of[order][1:] != norm_of[order][:-1]]
    rep[norm_of[order][first]] = order[first]
    ptr = np.r_[0, np.cumsum([len(x) for x in p_norm])].astype(np.int64)

    first_row = np.asarray(first_row, np.int64)
    zipf = np.load(K.DATA / "zipf.npz")["values"][first_row].astype(np.float32)
    pv = np.load(K.DATA / "pageviews.npy", mmap_mode="r")
    pv4 = np.asarray(pv[first_row][:, :4], np.float32)  # first_row is increasing
    pack = dict(strings=strings, norm_of=norm_of, rep=rep, norm_np=norm_np, p_ptr=ptr,
                p_norm=np.concatenate(p_norm).astype(np.int32), texts=texts, ids=ids, rounds=rounds,
                sizes=np.asarray(sizes), dev_gems={p: np.unique(norm_of[g]) for p, g in gems.items()},
                zipf=zipf, pv4=pv4, test_ids=set(split["test"]), dev_ids=dev)
    print(f"  {n_norm} norms {time.time() - t0:.0f}s", flush=True)
    return pack


def load() -> dict:
    if not PACK.exists():
        K.CACHE.mkdir(parents=True, exist_ok=True)
        pack = _build()
        with PACK.open("wb") as h:
            pickle.dump(pack, h, protocol=pickle.HIGHEST_PROTOCOL)
        return pack
    with PACK.open("rb") as h:
        return pickle.load(h)


def prompt_norms(pack: dict, p: int) -> np.ndarray:
    return pack["p_norm"][pack["p_ptr"][p]:pack["p_ptr"][p + 1]]


if __name__ == "__main__":
    t = time.time()
    hp = load()
    print(len(hp["strings"]), "strings", len(hp["rep"]), "norms", f"{time.time() - t:.0f}s")
