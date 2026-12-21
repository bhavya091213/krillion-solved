"""pool7 route d: Wikidata type consensus. For each evaluation prompt (prep.pkl), the history answers of the top-10
neighbour prompts are looked up in the Wikidata table; P31 classes carried by a large neighbour-weighted share of
them (>= MIN_SHARE, top 3) are expanded with wd.instances_of (P31 over the P279 subclass closure); instances are
mapped by label key to embedded pool v2 rows, current candidates (+ plural variants) removed, ranked by class share
then sitelinks. Taxon prompts use the P171 parent consensus instead (members of the shared parent taxon).
Answers of the evaluated prompt are labels only (scored in pool7_eval_d.py style below).

    .venv\\Scripts\\python scripts\\pool\\pool7_wdroute.py  -> data/experiments/pool7/route_d.pkl, results_d.json
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "wikidata"))
import pool_v2_retrieve as R  # noqa: E402
from pool7_data import OUT  # noqa: E402
from pool7_eval import KS, TIERS, labels  # noqa: E402

MIN_SHARE, N_CLASSES, N_PER_CLASS, N_ANS = 0.25, 3, 60_000, 600
TAXON, HUMAN = 16521, 5
GENERIC = {TAXON, 4167836, 13406463, 4167410, 11266439, 17633526}  # taxon, category, list, disambiguation, ...


class Lite(R.Retriever):
    def __init__(self):  # lookup only: no GPU index
        self.rows = np.load(R.INDEX / "rows.npy")
        self.n = len(self.rows)
        self.pool = R.P.load()
        self.gate = self.pool.tier[self.rows]


def multi(vals, rows, r):
    a, b = np.searchsorted(rows, r), np.searchsorted(rows, r, side="right")
    return vals[a:b].tolist()


def route(wd, lt, e, prep, rng):
    w_nb = np.exp(20.0 * (e["nb_sim"] - e["nb_sim"].max()))
    ans = defaultdict(float)
    for j, s in zip(e["nb"][:10], w_nb[:10]):
        for a in prep["hist_lists"][int(j)][0]:
            ans[R.P.norm_key(a)] += s
    keys = list(ans)
    if len(keys) > N_ANS:
        p = np.array([ans[k] for k in keys]); keys = rng.choice(keys, N_ANS, replace=False, p=p / p.sum()).tolist()
    hits = wd.lookup_keys(keys)
    v31, r31 = wd.flat("P31")
    v171, r171 = wd.flat("P171")
    share, share_p, tot = defaultdict(float), defaultdict(float), 0.0
    for k in keys:
        q = hits.get(k)
        if not q:
            continue
        rws = wd.rows_of(q[:3])
        if not len(rws):
            continue
        tot += ans[k]
        cl = {c for r in rws.tolist() for c in multi(v31, r31, r)}
        for c in cl:
            share[c] += ans[k]
        for c in {c for r in rws.tolist() for c in multi(v171, r171, r)}:
            share_p[c] += ans[k]
    if tot == 0:
        return np.zeros(0, np.int64), {}
    taxon = share.get(TAXON, 0) / tot >= 0.5
    src = share_p if taxon else share
    top = sorted(((s / tot, c) for c, s in src.items() if c not in GENERIC), reverse=True)[:N_CLASSES]
    top = [(s, c) for s, c in top if s >= MIN_SHARE]
    nsl = wd.t["n_sitelinks"].to_numpy()
    cand = {}
    for s, c in top:
        rows = wd.members(c) if taxon else wd.instances_of(c)
        if len(rows) > N_PER_CLASS:
            rows = rows[np.argsort(-nsl[rows], kind="stable")[:N_PER_CLASS]]
        for r in rows.tolist():
            lab = wd.labels[r]
            if lab:
                k = R.P.norm_key(lab)
                if k not in cand or cand[k][0] < s:
                    cand[k] = (s, int(nsl[r]))
    ks = sorted(cand, key=lambda k: (-cand[k][0], -cand[k][1]))
    excl = set(lt.pos_of_keys(sorted(e["cur_keys"]), variants=True)[0].tolist())
    pos, own = lt.pos_of_keys(ks)
    seen, out = set(), []
    for p, o in zip(pos.tolist(), own.tolist()):
        if p not in excl and p not in seen:
            seen.add(p); out.append((p, cand[ks[o]][0], cand[ks[o]][1]))
    info = {"classes": [(c, round(s, 3)) for s, c in top], "taxon": taxon, "n_wd_keys": len(cand)}
    return np.array(out, np.float64).reshape(-1, 3), info


def main() -> int:
    from wd import WD
    t0 = time.time()
    prep = pickle.load(open(OUT / "prep.pkl", "rb"))
    lt = Lite()
    wd = WD.load(props=["P31", "P279", "P171"])
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(0)
    res, stats = {}, {s: defaultdict(float) for s in ("primary", "secondary")}
    unions = {s: {c: pq.read_table(OUT / f"rows_{s}.parquet", columns=[c])[c].to_numpy() for c in ("prompt", "row")}
              for s in ("primary", "secondary") if (OUT / f"rows_{s}.parquet").exists()}
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for n, e in enumerate(prep["ev"]):
        if lim and n >= lim:
            break
        t1 = time.time()
        d, info = route(wd, lt, e, prep, rng)
        sec = time.time() - t1
        res[n] = dict(d=d, info=info)
        st = stats[e["set"]]
        st["n"] += 1; st["sec"] += sec; st["has"] += len(d) > 0
        lab, missed = labels(lt, e["answers"], e["tiers"], e["cur_keys"])
        lst = d[:, 0].astype(np.int64) if len(d) else np.zeros(0, np.int64)
        u = unions.get(e["set"])
        uset = set(np.searchsorted(lt.rows, u["row"][u["prompt"] == n]).tolist()) if u is not None else set()
        for tn, ts in TIERS.items():
            ms = [m for t, m in missed if t in ts]
            st[f"missed|{tn}"] += len(ms)
            for K in KS:
                ss = set(lst[:K].tolist())
                st[f"hit|{K}|{tn}"] += sum(any(p in ss for p in m.tolist()) for m in ms)
                st[f"new|{K}|{tn}"] += sum(any(p in ss for p in m.tolist()) and not any(p in uset for p in m.tolist())
                                           for m in ms)
        for K in KS:
            st[f"ret|{K}"] += min(K, len(lst)); st[f"acc|{K}"] += sum(lab.get(p, -1) >= 0 for p in lst[:K].tolist())
        print(f"{n} {e['set']} {e['id']} {sec:.1f}s n={len(d)} {info.get('classes')}", flush=True)
    out = {}
    for s, st in stats.items():
        out[s] = {"prompts": st["n"], "with_terms": st["has"], "sec_per_prompt": st["sec"] / max(st["n"], 1),
                  "precision": {K: st[f"acc|{K}"] / max(st[f"ret|{K}"], 1) for K in KS},
                  "recall": {tn: {K: st[f"hit|{K}|{tn}"] / max(st[f"missed|{tn}"], 1) for K in KS} for tn in TIERS},
                  "recall_beyond_union10k": {tn: {K: st[f"new|{K}|{tn}"] / max(st[f"missed|{tn}"], 1) for K in KS}
                                             for tn in TIERS}}
    with (OUT / "route_d.pkl").open("wb") as h:
        pickle.dump(res, h, protocol=5)
    (OUT / "results_d.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
