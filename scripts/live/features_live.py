"""Model features for a generated candidate set, computed the way the dataset computes them for a
real prompt: the candidate set plays the accepted list (within-set percentiles, centroid, neighbours,
wikidepth relative columns, LM percentiles).

Per-string stored values are reused (zipf, embeddings, page-view counts, wikidepth scan entries);
only prompt-dependent parts are recomputed (cosines, pv_prompt_match_log, qualifier similarity, LM).
"""

from __future__ import annotations

import json
import pickle
import time

import numpy as np

import config as K
from baselines import percentile_rank
from features import prompt_features
from pageviews import answer_row, name_key, prompt_words

import build_features as WD  # wikidepth (columns, rank helpers)
from keys import fuzzy_key

_S: dict = {}


def _titles():
    if "titles" not in _S:
        _S["titles"] = json.loads((K.DATA / "pageviews_titles.json").read_text(encoding="utf-8"))
    return _S["titles"]


def _wd():
    if "wd" not in _S:
        with (WD.OUT / "scan.pkl").open("rb") as h:
            scan = pickle.load(h)
        quals = json.loads((WD.OUT / "quals.json").read_text(encoding="utf-8"))
        _S["wd"] = (scan["en"], scan["other"], {q: i for i, q in enumerate(quals)},
                    np.load(WD.OUT / "quals.npy").astype(np.float32))
    return _S["wd"]


def warm() -> None:
    _titles()
    _wd()


def base_block(answers, zipf, vectors, pvec, pv4, text, log_size=None) -> np.ndarray:
    rng = np.random.default_rng(11)
    block = prompt_features(answers, zipf, vectors, pvec, _S.setdefault("words", {}), rng)
    titles, words = _titles(), prompt_words(text)
    match = np.array([answer_row(titles.get(name_key(a)), words)[4] for a in answers], np.float32)
    block = np.column_stack([block, pv4, percentile_rank(pv4[:, 1]), match]).astype(np.float32)
    if log_size is not None:
        block[:, 12] = log_size  # log_set_size column
    return block


def wd_block(answers, pvec) -> np.ndarray:
    """wikidepth 'new' columns for one prompt (same arithmetic as build_features.main)."""
    en, other, qual_index, qual_vecs = _wd()
    cols = WD.COLUMNS_BASE + WD.COLUMNS_NEW
    col = {c: i for i, c in enumerate(cols)}
    n = len(answers)
    out = np.full((n, len(cols)), np.nan, np.float32)
    keys = [fuzzy_key(a) for a in answers]
    entries = [en.get(k) for k in keys]
    needed = {b for e in entries if e for b in e if b}
    sims = {}
    if needed:
        ids = [qual_index.get(b, -1) for b in needed]
        vals = qual_vecs[[max(i, 0) for i in ids]] @ pvec
        sims = {b: (float(v) if i >= 0 else 0.0) for b, i, v in zip(needed, ids, vals)}
    for j, entry in enumerate(entries):
        if not entry:
            out[j, col["wd_matched"]] = 0
            continue
        totals = {b: sum(c) for b, c in entry.items()}
        total, plain, best = sum(totals.values()), totals.get("", 0), max(totals.values())
        nvar = sum(1 for b in totals if b)
        out[j, col["wd_matched"]] = 1
        out[j, col["wd_total_log"]] = np.log10(1 + total)
        out[j, col["wd_plain_share"]] = plain / max(total, 1)
        out[j, col["wd_best_share"]] = best / max(total, 1)
        out[j, col["wd_n_variants_log"]] = np.log10(1 + nvar)
        out[j, col["wd_disambig"]] = float(nvar >= 2 and plain < 0.25 * total)
        chosen_b = "" if plain > 0 else max(totals, key=totals.get)
        if nvar:
            qb = max((b for b in totals if b), key=lambda b: sims.get(b, 0.0))
            qs = sims.get(qb, 0.0)
            out[j, col["wd_qual_sim"]] = qs
            out[j, col["wd_qual_views_log"]] = np.log10(1 + totals[qb])
            out[j, col["wd_qual_share"]] = totals[qb] / max(total, 1)
            if qs >= WD.SIM_THRESHOLD:
                chosen_b = qb
        out[j, col["wd_chosen_log"]] = np.log10(1 + totals[chosen_b])
        c = entry[chosen_b]
        s = max(sum(c), 1)
        out[j, col["wd_mobile_share"]] = (c[1] + c[2]) / s
        out[j, col["wd_app_share"]] = c[2] / s
        out[j, col["wd_desktop_log"]] = np.log10(1 + c[0])
    for j, k in enumerate(keys):
        o = other.get(k)
        if o:
            out[j, col["wd_langs"]] = o[0].bit_count()
            out[j, col["wd_langs_views_log"]] = np.log10(1 + o[1])
            out[j, col["wd_langs_any"]] = 1
        else:
            out[j, col["wd_langs"]] = 0
            out[j, col["wd_langs_any"]] = 0
    matched = out[:, col["wd_matched"]] == 1
    out[:, col["wd_prompt_match_frac"]] = matched.mean()
    z, gap, rank = WD.relative(out[:, col["wd_chosen_log"]], matched)
    out[:, col["wd_chosen_z"]], out[:, col["wd_chosen_gap_med"]], out[:, col["wd_chosen_rank_matched"]] = z, gap, rank
    out[:, col["wd_chosen_top_decile"]] = np.where(matched, (rank >= 0.9).astype(np.float32), np.nan)
    z, _, rank = WD.relative(out[:, col["wd_total_log"]], matched)
    out[:, col["wd_total_z"]], out[:, col["wd_total_rank_matched"]] = z, rank
    has = out[:, col["wd_langs"]] > 0
    z, _, rank = WD.relative(out[:, col["wd_langs"]] + 0.0, has)
    out[:, col["wd_langs_z"]], out[:, col["wd_langs_rank_matched"]] = z, rank
    return out


def _pct(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x), np.float32)
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / max(len(x) - 1, 1)


def build(answers, zipf, vectors, pvec, pv4, text, lm, log_size=None, timings=None) -> np.ndarray:
    """[n, 54] matrix: base 25 | wikidepth 25 | lm_total, lm_mean, lm_total_pct, lm_mean_pct."""
    t = time.time()
    b = base_block(answers, zipf, vectors, pvec, pv4, text, log_size)
    t1 = time.time()
    w = wd_block(answers, pvec)
    t2 = time.time()
    total, mean = lm[:, 0], lm[:, 1]
    L = np.column_stack([total, mean, _pct(total), _pct(mean)]).astype(np.float32)
    if timings is not None:
        timings.update(base=t1 - t, wikidepth=t2 - t1)
    return np.hstack([b, w, L])
