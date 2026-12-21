"""solve.py --policy points7: points6 + scored pool-v2 terms (docs/wiki/experiments/pool-wiring.md).

    python scripts/live/solve.py --prompts data/live/<name>.json --policy points7 --tries 16 [--history all|dev]
      -> <name>.points7.guesses.json / .scores.json / .adaptive.npz (same formats as points6; play.py unchanged)

Steps: (1) the points6 round of every prompt (history candidates + fact terms, Scorer6); (2) after all prompts,
the pool-v2 retriever (scripts/pool/pool_v2_retrieve.py, 10.7 GB int8 index on the GPU) fetches the union top
10,000 new terms per prompt, data/models/points7 scores them (P(accepted) and tier split) and the best
MAX_POOL_ROWS are merged into the points6 table and ordered by the same DP; re-planning data as points6, pool rows
with no source prompts. The two GPU users run one after the other. Any failure, a missing model or index, or
the pool step running past KRILLION_POOL_TIMEOUT seconds (default 900) leaves that round (or all rounds) exactly
points6, with the reason printed and stored in the scores file. Prompts with a closed fact set keep the points6
order. Nothing here contacts a website.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

import config as K
import points5_adaptive_play as AP5
import points5_rulefirst as RF
import points6_closed as CL
import points6_core as C6
import points7_core as C7
from points5_serve import Scorer
from points6_solve import LOG, Scorer6

sys.path.insert(0, str(K.ROOT / "scripts" / "pool"))
TIMEOUT = float(os.environ.get("KRILLION_POOL_TIMEOUT", "900"))
K_SAVE, K_ROUTE = 10_000, 50_000  # as pool7_eval.py: routes to 50,000, union cut to 10,000
SOURCES = ["history", "facts", "both", "pool"]


class Scorer7(Scorer6):
    """Scorer6 split in two halves so the pool step can run between them (mirrors Scorer6._score6)."""

    def round6(self, text: str, tries: int) -> dict:
        fh = self.fh
        q = self.embed(text)
        pool = fh.pool_top(q[None], K.N_POOL, [np.zeros(0, np.int64)])[0]
        g = fh.generate(self.pemb, q, [], pool)
        info = dict(pattern=None, n_fact_fail=0, n_terms=0, fallback=self.why)
        ffail, pat, terms = None, None, []
        if self.use_facts:
            pat = C6.query_pattern(text)
            if pat in self.cull_pats:
                strings_all = [self.pack["strings"][s] for s in self.pack["rep"][g["norms"]].tolist()]
                ffail = C6.fact_fail(text, strings_all)
            if pat is not None and self.em is not None:
                pat, terms = C6.engine_terms(text)
        r = C6.score6(fh, g, [], self.accept, self.model, self.cols, text, tries, self.threads, ffail)
        info.update(pattern=pat, n_fact_fail=int(r.get("n_fact_fail", 0)), n_terms=len(terms))
        m = C6.merge(r, pat, terms, self.em, text, tries) if terms else \
            {**r, "src": np.zeros(len(r["strings"]), np.int8), "n_hist": len(r["strings"])}
        ext = None
        if terms and self.rp is not None:
            qi = CL.query_info(text, pat, terms)
            info.update(closed=qi["closed"], closed_source=qi["source"], closed_api=qi["api_flag"],
                        closed_api_source=qi["api_source"])
            if qi["closed"] and self.rp.prior is not None:
                m = CL.apply_closed(m, r, terms, self.rp.prior, text, tries, float(self.rp.closed[0]))
            ext = dict(mult=self.rp.mult(pat), closed=self.rp.closed)
        return dict(text=text, r=r, m=m, ext=ext, info=info)

    def finish(self, d: dict, tries: int, top: int) -> dict:
        m, r, info = d["m"], d["r"], d["info"]
        seq = list(m["seq"])
        e = np.asarray(m["Q"]) @ RF.UPTS
        if m.get("keep") is not None:
            e = np.where(m["keep"], e, -np.inf)
        extra = [j for j in np.argsort(-e, kind="stable")[:top + tries].tolist() if j not in set(seq)]
        order = (seq + extra)[:max(top, len(seq))]
        prep = C6.adaptive_prep6(m, self.pack, self.emb, tries, self.history,
                                 "learned" if self.has_upd else "fixed", ext=d["ext"])
        prep.pop("rows")
        info["engine_in_order"] = int(sum(int(m["src"][j]) == 1 for j in seq))
        info["pool_in_order"] = int(sum(int(m["src"][j]) == 3 for j in seq))
        return dict(text=d["text"], tries=tries, guesses=[m["strings"][i] for i in seq],
                    order=order, answers=m["strings"], Q=np.asarray(m["Q"]), ok=m["ok"], rules=r["rules"],
                    n_pass=r["n_pass"], n_candidates=len(m["strings"]), adaptive=prep, src=m["src"], facts=info)

    def points5_round(self, text: str, tries: int, top: int, why: str) -> dict:
        r = Scorer.score(self, text, tries, top)
        return {**r, "src": np.zeros(len(r["answers"]), np.int8),
                "facts": dict(pattern=None, n_fact_fail=0, n_terms=0, fallback=why)}


class PoolStep:
    """Pool-v2 retrieval + points7 term model. Construct only after the points6 rounds are done (GPU memory)."""

    def __init__(self):
        import pool_v2_retrieve as R
        from pool7_data import load_prompts
        self.R = R
        self.pm = C7.PoolModel.load()
        self.rt = R.Retriever()
        dev = load_prompts()  # dev prompts only: history for the neighbour routes (as retrieve_live)
        self.lists = [([R.P.norm_key(a) for a in x["answers"]], x["tiers"]) for x in dev]
        pemb = np.load(K.DATA / "emb_prompts.npy", mmap_mode="r")
        self.hv = np.asarray(pemb[np.array([x["i"] for x in dev])], np.float32)

    def terms(self, text: str, m: dict, r: dict, pattern: str | None) -> tuple[list[str], np.ndarray, dict]:
        import torch
        R, rt = self.R, self.rt
        t0 = time.time()
        q = rt.encode([text])[0]
        q2 = rt.encode([R.QUERY_PREFIX + text])[0]
        sims = self.hv @ q
        nb = np.argsort(-sims)[:40]
        excl = {R.S.norm_key(s) for s in m["strings"]}
        res = rt.retrieve(text, q, q2, [self.lists[j] for j in nb], sims[nb], excl, k=K_ROUTE)
        u = res["union"][:K_SAVE]
        ut = torch.from_numpy(u).to(rt.dev)
        cols = {"flags": np.zeros(len(u), np.uint8)}
        for b, g in enumerate(R.ROUTES):
            rank = np.full(len(u), -1, np.int32)
            if g in res["routes"]:
                rk = {p: i for i, p in enumerate(res["routes"][g].tolist())}
                rank = np.array([rk.get(p, -1) for p in u.tolist()], np.int32)
                cols["flags"] |= np.where(rank >= 0, np.uint8(1 << b), np.uint8(0))
            cols[f"rank_{g}"] = rank
            if g != "e":
                s = res["sims"].get(g)
                cols[f"sim_{g}"] = (s.index_select(0, ut).cpu().numpy().astype(np.float16) if s is not None
                                    else np.full(len(u), np.nan, np.float16))
        pr = rt.rows[u]
        pool = rt.pool
        cols.update(gate=pool.tier[pr], views=pool.views[pr], zipf=pool.zipf[pr], n_words=pool.n_words[pr],
                    display=[rt.display(p) for p in u.tolist()])
        ctx = C7.context(r, text, pattern, int((cols["rank_e"] >= 0).sum()))
        Q = self.pm.predict(C7.term_matrix(cols, ctx))
        return cols["display"], Q, dict(retrieved=len(u), retrieve_s=round(time.time() - t0, 2))


def pool_stage(rounds: list[dict], tries: int, notes: dict) -> None:
    """Merge pool terms into every round in place (d["m"]); per-round failures leave that round as points6."""
    t0 = time.time()
    ps = PoolStep()
    notes["load_s"] = round(time.time() - t0, 1)
    for d in rounds:
        if d is None or d.get("skip"):
            continue
        if d["m"].get("prio") is not None:
            d["info"]["pool"] = "closed fact set: points6 order kept"
            continue
        try:
            strings, Q, inf = ps.terms(d["text"], d["m"], d["r"], d["info"].get("pattern"))
            d["m7"] = C7.merge7(d["m"], strings, Q, d["text"], tries)
            d["info"]["pool"] = inf
        except Exception as e:  # noqa: BLE001 (this round stays points6)
            d["info"]["pool"] = f"pool step failed ({type(e).__name__}: {e}); round = points6"
            LOG.warning(d["info"]["pool"])
    notes["done"] = True


def solve(args, prompts: list[dict]) -> int:
    t0 = time.time()
    out = args.out or args.prompts.with_name(args.prompts.stem + ".points7.guesses.json")
    scorer = Scorer7(history=args.history, encoder="auto")
    scorer.warm()
    print(f"points7: points6 part ({args.history} history) loaded in {time.time() - t0:.1f}s"
          f"{'' if scorer.why is None else ' -- ' + scorer.why}", flush=True)
    rounds = []
    for p in prompts:
        try:
            rounds.append(scorer.round6(p["text"], args.tries))
        except Exception as e:  # noqa: BLE001 (as points6: the round falls back to points5)
            rounds.append(dict(skip=f"fact step failed ({type(e).__name__}: {e})"))
    t6 = time.time()
    notes: dict = {}
    th = threading.Thread(target=lambda: _guard(pool_stage, rounds, args.tries, notes), daemon=True)
    th.start()
    th.join(TIMEOUT)
    pool_note = None
    if not notes.get("done"):
        pool_note = notes.get("error") or f"pool step did not finish within {TIMEOUT:.0f}s"
        print(f"points7: {pool_note}; using points6 for all rounds", flush=True)
    print(f"points7: pool step {time.time() - t6:.1f}s (index load {notes.get('load_s', '-')}s)", flush=True)
    guesses, details, preps = {}, [], {}
    for i, (p, d) in enumerate(zip(prompts, rounds)):
        rnd = p.get("round") or f"p{i + 1}"
        if d.get("skip"):
            r = scorer.points5_round(p["text"], args.tries, args.top, d["skip"])
        else:
            use = d.get("m7") if pool_note is None and d.get("m7") is not None else d["m"]
            if pool_note is not None:
                d["info"]["pool"] = pool_note
            r = scorer.finish({**d, "m": use}, args.tries, args.top)
        guesses[rnd] = [r["answers"][j] for j in r["order"]]
        preps[rnd] = {**r["adaptive"], "mode": args.adaptive or str(r["adaptive"]["mode"]), "text": p["text"]}
        Q = r["Q"]
        details.append(dict(round=rnd, text=p["text"], policy="points7", history=args.history, tries=args.tries,
                            rules=r["rules"], n_candidates=r["n_candidates"], n_rule_pass=r["n_pass"], facts=r["facts"],
                            guesses=[dict(rank=k + 1, answer=r["answers"][j], p_accept=round(float(Q[j, 1:].sum()), 4),
                                          p_tiers=[round(float(x), 4) for x in Q[j]], rule_ok=bool(r["ok"][j]),
                                          source=SOURCES[int(r["src"][j])])
                                     for k, j in enumerate(r["order"])]))
        print(f"\n[{rnd}] {p['text']}  ({r['n_candidates']} candidates, pool: {r['facts'].get('pool', '-')})")
        for k, j in enumerate(r["order"]):
            tag = ["", " [facts]", " [both]", " [pool]"][int(r["src"][j])]
            print(f"   {k + 1:2d}. {r['answers'][j]}   P(acc) {Q[j, 1:].sum():.2f}  P(K) {Q[j, 4]:.3f}{tag}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(guesses, indent=1, ensure_ascii=False), encoding="utf-8")
    side = out.with_name(out.name.replace(".guesses.json", "") + ".scores.json") if out.name.endswith(".guesses.json") \
        else out.with_suffix(".scores.json")
    side.write_text(json.dumps(details, indent=1, ensure_ascii=False), encoding="utf-8")
    stem = out.name[:-len(".guesses.json")] if out.name.endswith(".guesses.json") else out.stem
    npz = out.with_name(stem + ".adaptive.npz")
    AP5.dump(preps, npz)
    print(f"\nwrote {out}, {side} and {npz} (play.py --adaptive {npz}; {args.tries} tries) "
          f"in {time.time() - t0:.1f}s")
    return 0


def _guard(fn, *a) -> None:
    try:
        fn(*a)
    except Exception as e:  # noqa: BLE001 (whole pool step unavailable -> points6)
        a[-1]["error"] = f"pool step unavailable ({type(e).__name__}: {e})"
        LOG.warning(a[-1]["error"])


if __name__ == "__main__":
    print(f"run {Path(__file__).name} through scripts/live/solve.py --policy points7", file=sys.stderr)
