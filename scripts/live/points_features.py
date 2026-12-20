"""Features for the points policy: per candidate norm, label-free signals about acceptance AND tier.

Tier history comes from development prompts only (locked test prompts give text and strings, never
labels). For a development prompt scored leave-one-prompt-out (`exclude_prompt`), its own tiers are
removed from every count and it is never a neighbour, so a prompt's own labels never reach its rows.

Tier groups used everywhere: 0 rejected, 1 common (plankton + too clever + schooler), 2 rare,
3 deep cut, 4 Krillion. Raw dataset tiers: 0 plankton, 1 tooclever, 2 schooler, 3 rare, 4 deepcut,
5 krillion.

Columns (FEATURES): the 8 acceptance-model columns, 4 page-view columns, tier counts of the norm in
other dev prompts (common / rare / deep / Krillion, log1p) and two shares, the best similarity of a
dev neighbour prompt where the norm had each tier group, dev-neighbour votes and mean tier, four
prompt-level columns (nearest neighbour similarities, neighbour list size, union size) and string
length / word count. No quips, no list position.
"""

from __future__ import annotations

import json

import numpy as np

import config as K
import accept as A
import history as H

TIERS_CACHE = K.CACHE / "tiers.npz"
GROUP_OF_TIER = np.array([1, 1, 1, 2, 3, 4], np.int8)  # raw tier -> group (1..4); 0 = rejected
GROUPS = ["rejected", "common", "rare", "deepcut", "krillion"]
FEATURES = (A.NAMES + ["pv0", "pv1", "pv2", "pv3", "n_common", "n_rare", "n_deep", "n_kr", "share_common",
                       "share_kr", "nb_common", "nb_rare", "nb_deep", "nb_kr", "nb_votes_dev", "nb_mean_group",
                       "p_top1", "p_top5", "p_logsize", "p_union", "n_chars", "n_words"])


def _build_tiers(pack: dict) -> dict:
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    dev = {p for f in split["dev_folds"] for p in f}
    sid_of = {s: i for i, s in enumerate(pack["strings"])}
    p_group = np.zeros(len(pack["p_norm"]), np.int8)  # aligned with pack["p_norm"]; 0 for non-dev
    with (K.DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for p, line in enumerate(h):
            row = json.loads(line)
            if row["id"] not in dev:
                continue
            norms = pack["norm_of"][np.fromiter((sid_of[a] for a in row["answers"]), np.int64)]
            grp = GROUP_OF_TIER[np.asarray(row["tiers"])]
            pn = H.prompt_norms(pack, p)
            best = np.zeros(len(pn), np.int8)
            np.maximum.at(best, np.searchsorted(pn, norms), grp)  # several strings, one norm: best tier
            p_group[pack["p_ptr"][p]:pack["p_ptr"][p + 1]] = best
    cnt = np.zeros((len(pack["rep"]), 4), np.int32)
    m = p_group > 0
    np.add.at(cnt, (pack["p_norm"][m], p_group[m] - 1), 1)
    return dict(p_group=p_group, cnt=cnt)


def load_tiers(pack: dict) -> dict:
    if not TIERS_CACHE.exists():
        t = _build_tiers(pack)
        np.savez(TIERS_CACHE, **t)
        return t
    z = np.load(TIERS_CACHE)
    return dict(p_group=z["p_group"], cnt=z["cnt"])


def prompt_groups(pack: dict, tiers: dict, p: int) -> tuple[np.ndarray, np.ndarray]:
    """(sorted norms, tier group 1..4) of a dev prompt's accepted list."""
    a, b = pack["p_ptr"][p], pack["p_ptr"][p + 1]
    return pack["p_norm"][a:b], tiers["p_group"][a:b]


def label(pack: dict, tiers: dict, p: int, norms: np.ndarray) -> np.ndarray:
    pn, pg = prompt_groups(pack, tiers, p)
    pos = np.clip(np.searchsorted(pn, norms), 0, len(pn) - 1)
    return np.where(pn[pos] == norms, pg[pos], 0).astype(np.int8)


def features(pack: dict, tiers: dict, g: dict, exclude_prompt=None, union_size=None) -> np.ndarray:
    norms = g["norms"]
    base = A.features(pack, g, exclude_prompt)
    sid = pack["rep"][norms]
    cnt = tiers["cnt"][norms].astype(np.float32)
    if exclude_prompt is not None:
        own = label(pack, tiers, exclude_prompt, norms)
        cnt[own > 0, own[own > 0] - 1] -= 1
    acc_n = cnt.sum(1)
    nb_best = np.zeros((len(norms), 4), np.float32)
    nb_votes = np.zeros(len(norms), np.float32)
    nb_gsum = np.zeros(len(norms), np.float32)
    o = np.argsort(norms)
    sn = norms[o]
    for q, s in zip(g["neighbours"], g["neighbour_sims"]):
        q = int(q)
        if q == exclude_prompt or pack["ids"][q] not in pack["dev_ids"]:
            continue
        qn, qg = prompt_groups(pack, tiers, q)
        pos = np.searchsorted(sn, qn)
        ok = pos < len(sn)
        ok[ok] = sn[pos[ok]] == qn[ok]
        rows, grp = o[pos[ok]], qg[ok]
        nb_best[rows, grp - 1] = np.maximum(nb_best[rows, grp - 1], s)
        nb_votes[rows] += 1
        nb_gsum[rows] += grp
    nbs = g["neighbour_sims"]
    size5 = float(np.log10(np.median(pack["sizes"][g["neighbours"][:5]])))
    lens = np.array([len(pack["strings"][i]) for i in sid.tolist()], np.float32)
    words = np.array([pack["strings"][i].count(" ") + 1 for i in sid.tolist()], np.float32)
    n = len(norms)
    cols = [base, pack["pv4"][sid], np.log1p(cnt), (cnt[:, 0] / (acc_n + 1))[:, None],
            (cnt[:, 3] / (acc_n + 1))[:, None], nb_best, nb_votes[:, None],
            (nb_gsum / np.maximum(nb_votes, 1))[:, None],
            np.full((n, 1), nbs[0]), np.full((n, 1), nbs[:5].mean()), np.full((n, 1), size5),
            np.full((n, 1), np.log10(union_size or n)), lens[:, None], words[:, None]]
    X = np.hstack(cols).astype(np.float32)
    assert X.shape[1] == len(FEATURES)
    return X
