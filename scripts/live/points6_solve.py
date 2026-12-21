"""solve.py --policy points6: points5 + the fact engine (docs/wiki/experiments/points6-facts.md).

    python scripts/live/solve.py --prompts data/live/<name>.json --policy points6 --tries 16 [--history all|dev]
      -> <name>.points6.guesses.json / .scores.json / .adaptive.npz (points5 adaptive format: play.py --adaptive
         routes it to points5_adaptive_play unchanged)

Per prompt with a fact query (scripts/facts): CULL (fact_filter "fail" culled like a broken literal rule) and
SOURCE (engine terms scored by data/models/points6/engine_model.json, merged with the history candidates and
ordered by the points5 DP). With data/models/points6/replan.json: CLOSED sets (points6_closed.query_info) are
guessed first, and the adaptive file carries the optional points6 keys (src6 / mult6 / prio6 / closed6, see
points6_replan.py) for engine re-planning. Prompts without a query are scored exactly as points5. If the fact index cannot be
loaded, the engine model is missing or any fact call fails, the round is exactly points5 and the reason is
logged (stderr and the scores file). Nothing here contacts a website.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time

import numpy as np

import config as K
import points5_adaptive_play as AP5
import points5_rulefirst as RF
import points6_closed as CL
import points6_core as C6
from points5_serve import Scorer

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(name)s: %(message)s")
LOG = logging.getLogger("points6")


class Scorer6(Scorer):
    """points5 Scorer plus facts. use_facts=False (or an unavailable index / model) -> points5 output."""

    def __init__(self, *a, use_facts: bool = True, model_path=C6.MODEL_PATH, **kw):
        self._prefetch = None
        if use_facts and C6.facts() is not None:  # read the fact index in the background while points5 loads
            fx = C6.facts().engine().fx
            if hasattr(fx, "prefetch"):
                self._prefetch = threading.Thread(target=fx.prefetch, daemon=True)
                self._prefetch.start()
        super().__init__(*a, **kw)
        self.em, self.design, self.why, self.use_facts, self.cull_pats = None, "dp", None, False, set()
        if not use_facts:
            self.why = "facts disabled"
            return
        meta: dict = {}
        try:
            self.em = C6.EngineModel.load(model_path)
            meta = json.loads(model_path.read_text(encoding="utf-8"))
            self.design, self.cull_pats = str(meta.get("design", "dp")), set(meta.get("cull_patterns", []))
        except Exception as e:  # noqa: BLE001
            self.why = f"engine model unavailable ({type(e).__name__}: {e})"
            LOG.warning("%s; points6 = points5", self.why)
        if C6.facts() is None:
            self.why = f"fact index unavailable ({C6.facts_error()})"
            self.em = None
        self.use_facts = C6.facts() is not None
        if self.use_facts and self.em is not None:
            bad = self._model_mismatch(meta)
            if bad is not None:  # a model fit on other features or another table: no facts at all (= points5)
                self.why, self.em, self.use_facts = bad, None, False
                LOG.warning("%s; points6 = points5", self.why)
        self.rp = None  # engine re-planning multipliers + closed-set tier prior (optional; absent = old points6)
        if self.use_facts:
            try:
                self.rp = CL.ReplanModel.load()
            except Exception as e:  # noqa: BLE001
                LOG.warning("replan model unavailable (%s: %s); engine re-planning as points5", type(e).__name__, e)
        self.km = None  # kind-term model (only with C6.kinds_on(); its own engine model and re-planning factors)
        if self.use_facts and self.em is not None and C6.kinds_on():
            self.km = self._load_kind_model(model_path.with_name("kind_model.json"))

    def _load_kind_model(self, path) -> "C6.EngineModel | None":
        """kind_model.json beside the engine model, or None (kind terms then ignored: fact prompts unchanged)."""
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            bad = self._model_mismatch(meta)
            if bad is None and self.rp is None:
                bad = "replan model missing"
            if bad is not None:
                LOG.warning("kind model not used: %s", bad)
                return None
            if meta.get("tags"):  # per-provider kind models (kinds3): dict tag -> model, "_all" = fallback
                return {t: C6.EngineModel(d) for t, d in meta["tags"].items()}
            return C6.EngineModel(meta)
        except Exception as e:  # noqa: BLE001
            LOG.warning("kind model unavailable (%s: %s); no kind terms", type(e).__name__, e)
            return None

    @staticmethod
    def _model_mismatch(meta: dict) -> str | None:
        """Why the engine model does not fit this code / fact index (None when it does). The model records its
        feature names (EngineModel.fit) and the fact table's shard count (points6_eval.py fit: table_shards)."""
        names = list(meta.get("names") or [])
        if names != list(C6.EngineModel.NAMES):
            return f"engine model features differ from the code ({len(names)} stored, {len(C6.EngineModel.NAMES)} now)"
        try:
            shards = len(C6.facts().engine().fx.shards)
        except Exception as e:  # noqa: BLE001
            return f"fact index shard count unknown ({type(e).__name__}: {e})"
        if meta.get("table_shards") != shards:
            return (f"engine model fit on a {meta.get('table_shards')}-shard fact table, the loaded index has "
                    f"{shards} shards")
        return None

    def warm(self) -> None:
        super().warm()
        if self._prefetch is not None:
            self._prefetch.join()

    def score(self, text: str, tries: int = 16, top: int = 0) -> dict:
        """_score6; any error there rebuilds the round exactly as points5 (reason in facts["fallback"])."""
        try:
            return self._score6(text, tries, top)
        except Exception as e:  # noqa: BLE001 (points6 must fall back to points5)
            why = f"fact step failed ({type(e).__name__}: {e})"
            LOG.warning("%s; this round = points5", why)
            r = Scorer.score(self, text, tries, top)
            return {**r, "src": np.zeros(len(r["answers"]), np.int8),
                    "facts": dict(pattern=None, n_fact_fail=0, n_terms=0, fallback=why)}

    def _score6(self, text: str, tries: int = 16, top: int = 0) -> dict:
        fh = self.fh
        q = self.embed(text)
        pool = fh.pool_top(q[None], K.N_POOL, [np.zeros(0, np.int64)])[0]
        g = fh.generate(self.pemb, q, [], pool)
        info = dict(pattern=None, n_fact_fail=0, n_terms=0, fallback=self.why)
        t0 = time.time()
        ffail, pat, terms, source = None, None, [], None
        if self.use_facts:
            pat = C6.query_pattern(text)
            if pat in self.cull_pats:  # CULL only for patterns whose "fail" was reliable on dev (engine_model.json)
                strings_all = [self.pack["strings"][s] for s in self.pack["rep"][g["norms"]].tolist()]
                ffail = C6.fact_fail(text, strings_all)
            if (pat is not None and self.em is not None) or self.km is not None:
                pat, source, terms = C6.engine_terms_src(text)
                # source None: no pattern and no kind terms (the plain round; mult_kind(None) used to raise and
                # turn the round into points5 with the switches on)
                if source not in ("fact", None) and (self.km is None or self.rp.mult_kind(source) is None):
                    terms, source = [], None  # kind terms only with their own model and factors
        info["fact_s"] = round(time.time() - t0, 2)
        r = C6.score6(fh, g, [], self.accept, self.model, self.cols, text, tries, self.threads, ffail)
        info.update(pattern=pat, n_fact_fail=int(r.get("n_fact_fail", 0)), n_terms=len(terms))
        kind = terms and source != "fact"
        if self.km is not None:
            info["term_source"] = source
        m = C6.merge(r, pat, terms, self.km if kind else self.em, text, tries) if terms else \
            {**r, "src": np.zeros(len(r["strings"]), np.int8), "n_hist": len(r["strings"])}
        ext = None
        if kind:  # kind terms: own re-planning factors, no closed-set rule (not fitted on kind prompts)
            ext = dict(mult=self.rp.mult_kind(source), closed=self.rp.closed)
        elif terms and self.rp is not None:
            qi = CL.query_info(text, pat, terms)
            info.update(closed=qi["closed"], closed_source=qi["source"], closed_api=qi["api_flag"],
                        closed_api_source=qi["api_source"])
            if qi["closed"] and self.rp.prior is not None:
                m = CL.apply_closed(m, r, terms, self.rp.prior, text, tries, float(self.rp.closed[0]))
            ext = dict(mult=self.rp.mult(pat), closed=self.rp.closed)
        seq = list(m["seq"])
        e = np.asarray(m["Q"]) @ RF.UPTS
        if m.get("keep") is not None:
            e = np.where(m["keep"], e, -np.inf)
        extra = [j for j in np.argsort(-e, kind="stable")[:top + tries].tolist() if j not in set(seq)]
        order = (seq + extra)[:max(top, len(seq))]
        mode = "learned" if self.has_upd else "fixed"
        prep = C6.adaptive_prep6(m, self.pack, self.emb, tries, self.history, mode, ext=ext)
        prep.pop("rows")
        info["engine_in_order"] = int(sum(int(m["src"][j]) == 1 for j in seq))
        return dict(text=text, tries=tries, guesses=[m["strings"][i] for i in seq], P=np.asarray(m["Q"])[seq].tolist(),
                    order=order, answers=m["strings"], Q=np.asarray(m["Q"]), ok=m["ok"], rules=r["rules"],
                    n_pass=r["n_pass"], n_candidates=len(m["strings"]), adaptive=prep, src=m["src"], facts=info)


def solve(args, prompts: list[dict]) -> int:
    t0 = time.time()
    out = args.out or args.prompts.with_name(args.prompts.stem + ".points6.guesses.json")
    scorer = Scorer6(history=args.history, encoder="auto")
    scorer.warm()
    print(f"points6 ({args.history} history) loaded in {time.time() - t0:.1f}s"
          f"{'' if scorer.why is None else ' -- ' + scorer.why}", flush=True)
    guesses, details, preps = {}, [], {}
    for i, p in enumerate(prompts):
        rnd = p.get("round") or f"p{i + 1}"
        t1 = time.time()
        r = scorer.score(p["text"], args.tries, args.top)
        guesses[rnd] = [r["answers"][j] for j in r["order"]]
        preps[rnd] = {**r["adaptive"], "mode": args.adaptive or str(r["adaptive"]["mode"]), "text": p["text"]}
        Q = r["Q"]
        secs = time.time() - t1
        details.append(dict(round=rnd, text=p["text"], policy="points6", history=args.history, tries=args.tries,
                            rules=r["rules"], n_candidates=r["n_candidates"], n_rule_pass=r["n_pass"], facts=r["facts"],
                            guesses=[dict(rank=k + 1, answer=r["answers"][j], p_accept=round(float(Q[j, 1:].sum()), 4),
                                          p_tiers=[round(float(x), 4) for x in Q[j]], rule_ok=bool(r["ok"][j]),
                                          source=["history", "facts", "both"][int(r["src"][j])])
                                     for k, j in enumerate(r["order"])],
                            seconds=round(secs, 2)))
        f = r["facts"]
        print(f"\n[{rnd}] {p['text']}  ({r['n_candidates']} candidates, rules {r['rules'] or '-'}, facts "
              f"{f['pattern'] or '-'}: {f['n_terms']} terms, {f['n_fact_fail']} culled, {secs:.1f}s)")
        for k, j in enumerate(r["order"]):
            tag = ["", " [facts]", " [both]"][int(r["src"][j])]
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
