"""points5 rows: per split, candidates capped at 10,000, 37 features (30 points + 4 topic + 3 era), stored.

    split 0..4  history = other four dev folds; cap = points4 accept_f<f> (the reference's own cap)
    fwd         history = dev archive days < 121 + unlimited; eval = dev days 121-156; cap = new accept model
    serve       history = all dev; every dev prompt is a training prompt (itself and twins excluded), capped by
                points4 accept_f<j> for the prompt's own fold j (a model that never saw that prompt)
    serve_all   history = EVERY prompt's answer list (dev + locked test + extras, history only); training rows
                still from dev prompts only (itself and twins excluded), capped by an all-history acceptance model
                accept_f<j> trained on dev prompts outside the prompt's fold j (train_accept_folds, saved with
                accept_serve.txt in data/models/points5_all/); rows -> rows_serve_all.npz. Opt-in; the other
                splits are unchanged.
Training prompts keep: the points_data random sample (600 pos / 1,200 neg, inverse-probability weights `wr`) and
the top 1,000 rows by acceptance score (`top`, for hard-row selection later).

    python scripts/live/points5_build.py 0 1 2 3 4 fwd serve [serve_all] [--threads 5]
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np

import config as K
import accept as A
import history as H
import points_data as PD
import points_eval as PE
import points_features as PF
import points4_build as B4
import points4_hist as P4
import points5_hist as P5

N_TOP = 1000
N_ACC_ALL = 875  # serve_all: sampled dev prompts for the acceptance models (about 700 outside each fold)


def gen_chunks(fh, pemb, prompts):
    for a in range(0, len(prompts), 64):
        chunk = prompts[a:a + 64]
        exs = [fh.excluded(p) for p in chunk]
        pools = fh.pool_top(pemb[chunk], K.N_POOL, [fh.exclusive(e) for e in exs])
        for p, e, pool in zip(chunk, exs, pools):
            yield p, e, fh.generate(pemb, pemb[p].copy(), e, pool)


def train_accept(fh, pemb, name, threads, log):
    """Copy of points4_build.train_accept writing under points5."""
    rng = np.random.default_rng(100)
    hist = sorted(fh.hist.tolist())
    pick = sorted(rng.choice(hist, min(B4.N_ACC_PROMPTS, len(hist)), replace=False).tolist())
    X, y = [], []
    for p, e, g in gen_chunks(fh, pemb, pick):
        lab = np.isin(g["norms"], H.prompt_norms(fh.pack, p))
        feats = fh.accept_features(g, e)
        pos, neg = np.flatnonzero(lab), np.flatnonzero(~lab)
        sel = np.r_[rng.choice(pos, min(len(pos), 400), replace=False) if len(pos) else pos,
                    rng.choice(neg, min(len(neg), 800), replace=False)]
        X.append(feats[sel]); y.append(lab[sel])
    X, y = np.vstack(X), np.concatenate(y)
    log(f"accept rows {len(y)}")
    m = lgb.train(dict(A.PARAMS, num_threads=threads), lgb.Dataset(X, label=y), A.ROUNDS)
    m.save_model(str(P5.MODELS / f"accept_{name}.txt"))
    return m


def train_accept_folds(fh, pemb, threads, log) -> dict:
    """serve_all caps: acceptance models on DEV prompts only with this history (each prompt minus itself and twins).
    accept_f<j>: the sampled prompts outside fold j (never saw fold j); accept_serve: 700 of the sampled prompts.
    Same sampling and parameters as train_accept."""
    rng = np.random.default_rng(100)
    pick = sorted(rng.choice(sorted(fh.dev), min(N_ACC_ALL, len(fh.dev)), replace=False).tolist())
    rows = {}
    for p, e, g in gen_chunks(fh, pemb, pick):
        lab = np.isin(g["norms"], H.prompt_norms(fh.pack, p))
        feats = fh.accept_features(g, e)
        pos, neg = np.flatnonzero(lab), np.flatnonzero(~lab)
        sel = np.r_[rng.choice(pos, min(len(pos), 400), replace=False) if len(pos) else pos,
                    rng.choice(neg, min(len(neg), 800), replace=False)]
        rows[p] = (feats[sel], lab[sel])
    serve = set(rng.choice(pick, min(B4.N_ACC_PROMPTS, len(pick)), replace=False).tolist())
    out = {}
    for j in list(range(5)) + ["serve"]:
        ps = [p for p in pick if (p in serve if j == "serve" else fh.fold_of[p] != j)]
        X = np.vstack([rows[p][0] for p in ps])
        y = np.concatenate([rows[p][1] for p in ps])
        m = lgb.train(dict(A.PARAMS, num_threads=threads), lgb.Dataset(X, label=y), A.ROUNDS)
        name = "accept_serve.txt" if j == "serve" else f"accept_f{j}.txt"
        m.save_model(str(P5.MODELS_ALL / name))
        out[j] = m
        log(f"accept {name}: {len(ps)} prompts, {len(y)} rows")
    return out


def run(split, threads, pack, tiers, pemb):
    name = "serve" if split is None else "serve_all" if split == "all" else str(split)
    t0 = time.time()
    logf = (P5.OUT / f"build_{name}.log").open("w", encoding="utf-8")

    def log(msg):
        logf.write(f"[{time.time() - t0:6.0f}s] {msg}\n"); logf.flush()

    fh = P5.Hist5(pack, tiers, split, threads)
    dev, fold_of = fh.dev, fh.fold_of
    if split == "fwd":
        ev_set = {p for p in dev if P5.day_of(pack["ids"][p]) >= 121}
        accs = {None: train_accept(fh, pemb, "fwd", threads, log)}
    elif split == "all":
        ev_set = set()
        P5.MODELS_ALL.mkdir(parents=True, exist_ok=True)
        accs = train_accept_folds(fh, pemb, threads, log)
    elif split is None:
        ev_set = set()
        accs = {j: lgb.Booster(model_file=str(P4.MODELS / f"accept_f{j}.txt")) for j in range(5)}
    else:
        ev_set = {p for p in dev if fold_of[p] == split}
        accs = {None: lgb.Booster(model_file=str(P4.MODELS / f"accept_f{split}.txt"))}
    log(f"split {name}: history {len(fh.hist)}, eval {len(ev_set)}")
    # serve_all: history holds every prompt, but training rows come from dev prompts only
    prompts = sorted(fh.dev) if split == "all" else sorted(set(fh.hist.tolist()) | ev_set)
    tmaps = PE.raw_tier_maps(pack, sorted(ev_set))
    rng = np.random.default_rng(3)
    tr = dict(X=[], y=[], p=[], norms=[], wr=[], top=[], acc=[])
    ev = dict(X=[], y=[], norms=[], acc=[], t=[], ok=[], p=[], ptr=[0], union=[])
    for i, (p, e, g) in enumerate(gen_chunks(fh, pemb, prompts)):
        union = len(g["norms"])
        base = fh.accept_features(g, e)
        model = accs[fold_of[p]] if split in (None, "all") else accs[None]
        acc = model.predict(base, raw_score=True, num_threads=threads).astype(np.float32)
        keep = np.argsort(-acc, kind="stable")[:PD.CAP]
        g = {**g, **{k: g[k][keep] for k in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
        X = fh.features5(g, e, union, base[keep])
        y = PF.label(pack, tiers, p, g["norms"])
        a = acc[keep]
        if p in ev_set:
            ev["X"].append(X.astype(np.float16)); ev["y"].append(y); ev["norms"].append(g["norms"])
            ev["acc"].append(a); ev["p"].append(p); ev["ptr"].append(ev["ptr"][-1] + len(y))
            ev["t"].append(np.array([tmaps[p].get(int(n), -1) for n in g["norms"]], np.int8))
            ev["ok"].append(B4.rule_mask(pack, p, g["norms"])); ev["union"].append(union)
        else:
            pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
            sp = rng.choice(pos, min(len(pos), PD.N_POS), replace=False) if len(pos) else pos
            sn = rng.choice(neg, min(len(neg), PD.N_NEG), replace=False)
            wr = np.zeros(len(y), np.float32)
            wr[sp] = len(pos) / max(len(sp), 1)
            wr[sn] = len(neg) / max(len(sn), 1)
            top = np.zeros(len(y), bool)
            top[:N_TOP] = True  # rows are sorted by acceptance score
            sel = np.flatnonzero((wr > 0) | top)
            tr["X"].append(X[sel].astype(np.float16)); tr["y"].append(y[sel]); tr["p"].append(np.full(len(sel), p))
            tr["norms"].append(g["norms"][sel]); tr["wr"].append(wr[sel]); tr["top"].append(top[sel])
            tr["acc"].append(a[sel])
        if i % 100 == 0:
            log(f"  rows {i}/{len(prompts)}")
    out = {}
    for k, v in tr.items():
        if v:
            out[f"tr_{k}"] = np.vstack(v) if k == "X" else np.concatenate(v)
    for k, v in ev.items():
        if len(v) > (1 if k == "ptr" else 0):
            out[f"ev_{k}"] = np.vstack(v) if k == "X" else np.array(v) if k in ("p", "ptr", "union") else np.concatenate(v)
    np.savez(P5.OUT / f"rows_{name}.npz", **out)
    log("saved")
    logf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    P5.OUT.mkdir(parents=True, exist_ok=True)
    P5.MODELS.mkdir(parents=True, exist_ok=True)
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    for s in a.splits:
        run(None if s == "serve" else "all" if s == "serve_all" else s if s == "fwd" else int(s), a.threads, pack,
            tiers, pemb)


if __name__ == "__main__":
    main()
