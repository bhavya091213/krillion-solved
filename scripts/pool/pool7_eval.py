"""pool7 measurement: recall of the accepted answers the current candidates miss, per route and the union, at
K = 2,000 / 10,000 / 50,000 new terms, plus precision and time; saves the union top-10,000 rows per prompt.
Dev prompts only (prep.pkl from pool7_data.py); the prompt's own answers are used only as labels.

    .venv\\Scripts\\python scripts\\pool\\pool7_eval.py [--limit N]
      -> data/experiments/pool7/results.json, rows_primary.parquet, rows_secondary.parquet, eval.log
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_v2_retrieve as R  # noqa: E402
from pool7_data import OUT  # noqa: E402

KS = [2_000, 10_000, 50_000]
K_SAVE = 10_000
TIERS = {"krillion": [5], "deepcut": [4], "rare": [3], "accepted": [0, 1, 2, 3, 4, 5]}
ALL = R.ROUTES + ["union"]


def labels(rt, answers, tiers, cur_keys):
    """pos -> best tier of the prompt's answers; missed answers as (tier, positions, reachable-any-gate)."""
    keys = [R.P.norm_key(a) for a in answers]
    pos, own = rt.pos_of_keys(keys, variants=True)
    lab = {}
    for p, o in zip(pos.tolist(), own.tolist()):
        lab[p] = max(lab.get(p, -1), tiers[o])
    by_ans = defaultdict(list)
    for p, o in zip(pos.tolist(), own.tolist()):
        by_ans[o].append(p)
    missed, seen = [], set()
    for i, k in enumerate(keys):
        if k in seen:
            continue
        seen.add(k)
        if k in cur_keys or any(v in cur_keys for v in R.plural_variants(k)):
            continue
        missed.append((tiers[i], np.array(by_ans.get(i, []), np.int64)))
    return lab, missed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    log = (OUT / "eval.log").open("a", encoding="utf-8")

    def say(m):
        log.write(m + "\n"); log.flush()

    prep = pickle.load(open(OUT / "prep.pkl", "rb"))
    ev = prep["ev"][: a.limit] if a.limit else prep["ev"]
    if a.limit:
        ev = ev + [e for e in prep["ev"] if e["set"] == "secondary"][: a.limit]
    rt = R.Retriever()
    say(f"index loaded in {rt.load_seconds:.0f}s, {rt.n:,} rows")
    q2 = rt.encode([R.QUERY_PREFIX + e["text"] for e in ev])
    keyc: dict[int, list[str]] = {}

    def nb_list(j):
        if j not in keyc:
            keyc[j] = [R.P.norm_key(x) for x in prep["hist_lists"][j][0]]
        return keyc[j], prep["hist_lists"][j][1]

    stats = {s: defaultdict(float) for s in ("primary", "secondary")}
    saved = {s: defaultdict(list) for s in ("primary", "secondary")}
    pool = rt.pool
    for n, e in enumerate(ev):
        st = stats[e["set"]]
        r = rt.retrieve(e["text"], e["qvec"], q2[n], [nb_list(int(j)) for j in e["nb"]], e["nb_sim"],
                        e["cur_keys"], k=max(KS))
        lab, missed = labels(rt, e["answers"], e["tiers"], e["cur_keys"])
        gate_ok = np.isin(rt.gate, [R.S.TIER_NAMES.index(g) for g in r["gates"]])
        st["n"] += 1; st["sec"] += r["seconds"]
        lists = {**r["routes"], "union": r["union"]}
        for tn, ts in TIERS.items():
            ms = [m for t, m in missed if t in ts]
            st[f"missed|{tn}"] += len(ms)
            st[f"reach|{tn}"] += sum(bool(len(m)) and bool(gate_ok[m].any()) for m in ms)
            st[f"inpool|{tn}"] += sum(bool(len(m)) for m in ms)
            for g in ALL:
                lst = lists.get(g)
                if lst is None:
                    continue
                for K in KS:
                    sset = set(lst[:K].tolist())
                    st[f"hit|{g}|{K}|{tn}"] += sum(any(p in sset for p in m.tolist()) for m in ms)
        for g in ALL:
            lst = lists.get(g)
            if lst is None:
                continue
            st[f"prompts|{g}"] += 1
            for K in KS:
                top = lst[:K].tolist()
                st[f"ret|{g}|{K}"] += len(top)
                st[f"acc|{g}|{K}"] += sum(lab.get(p, -1) >= 0 for p in top)
        # rows to save: union top K_SAVE
        u = r["union"][:K_SAVE]
        sv = saved[e["set"]]
        ut = torch.from_numpy(u).to(rt.dev)
        sv["prompt"].append(np.full(len(u), n, np.int16)); sv["row"].append(rt.rows[u])
        sv["label"].append(np.array([lab.get(p, -1) for p in u.tolist()], np.int8))
        flags = np.zeros(len(u), np.uint8)
        for b, g in enumerate(R.ROUTES):
            rank = np.full(len(u), -1, np.int32)
            if g in r["routes"]:
                rk = {p: i for i, p in enumerate(r["routes"][g].tolist())}
                rank = np.array([rk.get(p, -1) for p in u.tolist()], np.int32)
                flags |= np.where(rank >= 0, np.uint8(1 << b), np.uint8(0))
            sv[f"rank_{g}"].append(rank)
            sim = r["sims"].get("b" if g == "e" else g)
            if g != "e":
                sv[f"sim_{g}"].append(sim.index_select(0, ut).cpu().numpy().astype(np.float16) if sim is not None
                                      else np.full(len(u), np.nan, np.float16))
        sv["flags"].append(flags)
        pr = rt.rows[u]
        sv["gate"].append(pool.tier[pr]); sv["views"].append(pool.views[pr]); sv["zipf"].append(pool.zipf[pr])
        sv["n_words"].append(pool.n_words[pr]); sv["display"].append([rt.display(p) for p in u.tolist()])
        say(f"{n + 1}/{len(ev)} {e['set']} {e['id']} {r['seconds']:.1f}s missed {len(missed)} "
            f"union-hits@10k {sum(any(p in set(u.tolist()) for p in m.tolist()) for _, m in missed)}")
    res = {}
    for s, st in stats.items():
        if not st["n"]:
            continue
        out = {"prompts": st["n"], "sec_per_prompt": st["sec"] / st["n"], "load_sec": rt.load_seconds, "tiers": {}}
        for tn in TIERS:
            m = st[f"missed|{tn}"]
            out["tiers"][tn] = {"missed": m, "in_pool_embedded": st[f"inpool|{tn}"], "in_gates": st[f"reach|{tn}"],
                                "recall": {g: {K: st[f"hit|{g}|{K}|{tn}"] / max(m, 1) for K in KS} for g in ALL}}
        out["precision"] = {g: {K: st[f"acc|{g}|{K}"] / max(st[f"ret|{g}|{K}"], 1) for K in KS} for g in ALL}
        out["route_prompts"] = {g: st[f"prompts|{g}"] for g in ALL}
        res[s] = out
        sv = saved[s]
        cols = {k: pa.array(np.concatenate(v)) if k != "display" else pa.array([x for y in v for x in y])
                for k, v in sv.items()}
        pq.write_table(pa.table(cols), OUT / f"rows_{s}.parquet", compression="zstd")
    res["prompt_table"] = [dict(n=n, id=e["id"], set=e["set"], fold=e["fold"], text=e["text"]) for n, e in
                           enumerate(ev)]
    (OUT / ("results.json" if not a.limit else "results_smoke.json")).write_text(json.dumps(res, indent=1),
                                                                                  encoding="utf-8")
    say("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
