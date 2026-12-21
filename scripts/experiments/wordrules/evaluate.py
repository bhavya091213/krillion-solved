"""Fold-honest evaluation of the spelling-and-sound rule engine on every dev prompt with a parsed rule.

History for a prompt in dev fold f: dev prompts of other folds minus identical texts (foldhist.py). Tier
model: points2's fold model multi5_f<f> (trained without fold f). The prompt's own answers are used only to
score the simulated play. Orders compared (points per round at 1 / 3 / 6 tries):
  points2           history candidates capped at 10,000, points2_rules (x0.02), DP + safe last try
  hist+rules        history union filtered by the new hard rules before the cap, soft rules x0.1, DP + safe
  union+rules       hist+rules plus Wikipedia titles and ENABLE words passing the hard rules
  ... deep-first    same candidates, DP on value (0, 0, 0, 85, 100) per group, safe last try at 6
  ... deep-only     same, no safe last try
  unknown: <order>  only strings history never saw (wiki + words), in a fixed order (model / rare first /
                    mid frequency first / frequent first)

    python scripts/experiments/wordrules/evaluate.py [--limit N]  -> data/experiments/wordrules/eval.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import candidates as CD  # noqa: E402
import foldhist  # noqa: E402
import rules as R  # noqa: E402
import config as K  # noqa: E402  (scripts/live, on the path via foldhist)
import history as H  # noqa: E402
import points2_eval as E2  # noqa: E402
import points2_rules as R2  # noqa: E402

OUT = K.EXP / "wordrules"
FOLDS = K.LIVE / "points2" / "folds"
ARR = OUT / "arrays"   # per-prompt model outputs for variants.py (tier ints only, no strings)
POINTS = np.array([10, 15, 30, 60, 85, 100])
GROUP = np.array([1, 1, 1, 2, 3, 4])
UG = E2.UG
VD = np.array([0.0, 0.0, 0.0, 85.0, 100.0])
TRIES = (1, 3, 6)
ZBINS = np.array([-1, 0.01, 1.5, 2.5, 3.5, 4.5, 99])   # zipf bins: 0 (unknown), <1.5, <2.5, <3.5, <4.5, >=4.5


def gnorm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def truth_of(row) -> dict:
    t = {}
    for a, tier in zip(row["answers"], row["tiers"]):
        k = gnorm(a)
        t[k] = max(t.get(k, -1), tier)
    return t


def seq_policy(a, e, tries, fallback=True):
    seq = E2.dp(a, e, tries - 1 if (fallback and tries >= 6) else tries)
    if fallback and tries >= 6:
        seq += [j for j in np.argsort(-a, kind="stable")[:tries + 1].tolist() if j not in seq][:1]
    return seq


def play(tiers_seq, tries):
    for t in list(tiers_seq)[:tries]:
        if t >= 0:
            return int(POINTS[t]), int(GROUP[t])
    return 0, 0


def evaluate_prompt(fh, models, row, p, pool, extra, words_cnt):
    text = row["text"]
    rules = R.parse_rules(text)
    hard, soft = CD.split_rules(rules)
    truth = truth_of(row)
    ctx = fh.context(p)
    model = models[fh.pfold[p]]
    # points2 baseline: capped union, old rules as a factor
    g = fh.generate(p, ctx, pool)
    X = fh.features(ctx, g)
    P = model.predict(X, num_threads=K.THREADS)
    hs = [fh.rep_string(n) for n in g["norms"].tolist()]
    ht = np.array([truth.get(gnorm(s), -1) for s in hs])
    old = R2.parse(text)
    f2 = np.array([1.0 if R2.check(old, s) else E2.RULE_FACTOR for s in hs]) if old else np.ones(len(hs))
    a2, e2 = P[:, 1:].sum(1) * f2, (P @ UG) * f2
    # hist+rules: filter the uncapped union by the hard rules, then cap
    gu = fh.generate(p, ctx, pool, cap=0)
    us = [fh.rep_string(n) for n in gu["norms"].tolist()]
    ok = np.array([CD.passes(s, hard) for s in us], bool)
    score = gu["best_sim"] + 0.01 * gu["cos"] + 0.02 * gu["votes"]
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(-score[idx], kind="stable")[:foldhist.CAP]]
    gh = {k: gu[k][idx] for k in ("norms", "best_sim", "cos", "votes", "sim_sum")}
    gh.update(neighbours=gu["neighbours"], neighbour_sims=gu["neighbour_sims"], union=gu["union"])
    hs_r = [us[i] for i in idx.tolist()]
    Xh = fh.features(ctx, gh) if len(idx) else np.zeros((0, 30), np.float32)
    # extra strings history never saw (or saw only in barred prompts)
    hist_keys = {R.fold(s) for s in hs_r}
    allowed_norm = ctx["np_p"] > 0
    keep, src = [], []
    for j, s in enumerate(extra.strings):
        if R.fold(s) in hist_keys:
            continue  # a history candidate row covers it
        n = fh.nkey.get(H.norm_key(s))
        keep.append(j)  # "+h": a history norm outside the candidate set (scored without history features)
        src.append(extra.source[j] + ("+h" if n is not None and allowed_norm[n] else ""))
    ex = CD.Extra([extra.strings[j] for j in keep], src, extra.cos[keep], extra.pv4[keep], extra.zipf[keep])
    prompt_cols = (Xh[0, 24:28] if len(Xh) else X[0, 24:28])
    Xu = CD.unknown_features(ex, prompt_cols)
    XA = CD.rerank_columns(np.vstack([Xh, Xu]))
    PA = model.predict(XA, num_threads=K.THREADS) if len(XA) else np.zeros((0, 5))
    sa = hs_r + ex.strings
    ta = np.array([truth.get(gnorm(s), -1) for s in sa])
    fa = np.array([CD.soft_factor(s, soft) for s in sa]) if soft else np.ones(len(sa))
    nh = len(hs_r)
    aA, eA, dA = PA[:, 1:].sum(1) * fa, (PA @ UG) * fa, (PA @ VD) * fa
    res = {}
    for tries in TRIES:
        o = {"points2": ht[seq_policy(a2, e2, tries)],
             "hist+rules": ta[:nh][seq_policy(aA[:nh], eA[:nh], tries)] if nh else [],
             "hist+rules deep-first": ta[:nh][seq_policy(aA[:nh], dA[:nh], tries)] if nh else [],
             "union+rules": ta[seq_policy(aA, eA, tries)] if len(sa) else [],
             "union+rules deep-first": ta[seq_policy(aA, dA, tries)] if len(sa) else [],
             "union+rules deep-only": ta[seq_policy(aA, dA, tries, fallback=False)] if len(sa) else []}
        tu, zu, pu = ta[nh:], ex.zipf, ex.pv4[:, 0]
        if len(tu):
            o["unknown: model"] = tu[seq_policy(aA[nh:], eA[nh:], tries)]
            o["unknown: rare first"] = tu[np.lexsort((pu, zu))]
            o["unknown: mid first"] = tu[np.lexsort((-pu, np.abs(zu - 2.5) + 9 * (zu == 0)))]
            o["unknown: frequent first"] = tu[np.lexsort((-pu, -zu))]
        res[tries] = {k: play(v, tries) for k, v in o.items()}
    # where do unknown strings land? counts by source x zipf bin: [n, accepted, tier0..5]
    src_code = np.array([("words" in s) + 2 * s.endswith("+h") for s in ex.source], np.int8)
    ARR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ARR / f"{row['id']}.npz", P=P, f2=f2, ht=ht, PA=PA, fa=fa, ta=ta, nh=nh, zipf=ex.zipf,
                        cos=ex.cos, pv0=ex.pv4[:, 0], src=src_code, fold=fh.pfold[p])
    land = {}
    zb = np.searchsorted(ZBINS, ex.zipf, side="right") - 1
    for src, b, t in zip(ex.source, zb.tolist(), ta[nh:].tolist()):
        c = land.setdefault(f"{src}|{b}", [0] * 8)
        c[0] += 1
        if t >= 0:
            c[1] += 1
            c[2 + t] += 1
    return dict(kinds=sorted({r.kind for r in rules}), rules=[r.describe() for r in rules], res=res, land=land,
                n_hist=len(hs), n_hist_rule=nh, n_unknown=len(ex.strings), n_words_pass=words_cnt,
                hist_rule_pass=float(np.mean([CD.passes(s, hard) for s in hs])) if hs else 0.0,
                truth_in_union=int(sum(t >= 0 for t in ta)), truth_in_hist=int(sum(t >= 0 for t in ht)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    fh = foldhist.FoldHistory()
    split = json.loads((K.DATA / "split.json").read_text(encoding="utf-8"))
    dev = {pid for f in split["dev_folds"] for pid in f}
    pidx = {pid: i for i, pid in enumerate(fh.pack["ids"])}
    rows = []
    with (K.DATA / "prompts.jsonl").open(encoding="utf-8") as h:
        for r in map(json.loads, h):
            if r["id"] in dev and R.parse_rules(r["text"]):
                rows.append(r)
    rows = rows[:args.limit] if args.limit else rows
    prompts = [pidx[r["id"]] for r in rows]
    print(f"{len(rows)} rule prompts", flush=True)
    models = {j: lgb.Booster(model_file=str(FOLDS / f"multi5_f{j}.txt")) for j in range(5)}
    masks = [fh.context(p)["np_p"] > 0 for p in prompts]
    pools = fh.pool_many(prompts, masks)
    del masks
    print(f"history pools {time.time() - t0:.0f}s", flush=True)
    wiki, words = CD.WikiSource(), CD.WordList()
    hits = wiki.search(fh.pemb[prompts], 100_000)
    print(f"wiki search {time.time() - t0:.0f}s", flush=True)
    out = {}
    for i, (r, p) in enumerate(zip(rows, prompts)):
        rules = R.parse_rules(r["text"])
        ex = CD.gather(rules, words, wiki, hits[i], fh.pemb[p])
        n_words = len(words.filter(CD.split_rules(rules)[0]))
        out[r["id"]] = evaluate_prompt(fh, models, r, p, pools[i], ex, n_words)
        out[r["id"]]["fold"] = int(fh.pfold[p])
        if i % 10 == 0:
            print(f"  {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "eval.json" if not args.limit else "eval_small.json"
    (OUT / name).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s -> {OUT / name}")


if __name__ == "__main__":
    main()
