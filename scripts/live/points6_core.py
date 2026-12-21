"""points6 = points5 + the fact engine (docs/wiki/experiments/points6-facts.md). No language model of any kind.

Shared by the serving path (points6_solve.py), the fold-honest data build (points6_data.py) and the evaluation
(points6_eval.py):
  facts()            the fact API (scripts/facts/api.py) or None; a failed load / query never raises here
  fact_fail(...)     CULL: fact_filter "fail" per uncapped union string (unknown stays)
  score6(...)        points5_rulefirst.score with the fact failers treated like broken literal rules
  EngineModel        SOURCE: calibrated P(accepted) and tier split for engine terms (label-free inputs)
  merge(...)         history candidates + engine terms in one table, fixed order by the points5 DP
  hybrid_order(...)  the simple alternative: points5's first 6 tries, then engine terms in the pattern's order
  adaptive_prep6()   round data in the points5 adaptive format (play.py --adaptive unchanged)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

import config as K
import points3_adaptive_core as AC
import points3_adaptive_play as P3AP
import points3_rules as PR
import points5_rulefirst as RF

LOG = logging.getLogger("points6")
FACTS_DIR = K.ROOT / "scripts" / "facts"
EXP_ROOT = K.ROOT / "data" / "experiments"


def model_dir() -> Path:
    """Serving model directory: POINTS6_MODEL_DIR when set; else data/models/points6_kinds3 when kinds_on() (fact
    model as the base arm plus per-provider kind models for the Wikidata class lookup and the kind index,
    points6-facts.md "Kind index providers"; points6_kinds2, the class lookup only, stays loadable through
    POINTS6_MODEL_DIR); else data/models/points6 (the default)."""
    d = os.environ.get("POINTS6_MODEL_DIR", "").strip()
    if d:
        return Path(d)
    return K.ROOT / "data" / "models" / ("points6_kinds3" if kinds_on() else "points6")


def exp_dir() -> Path:
    """Experiment output directory of the points6 data / evaluation scripts: POINTS6_EXP_DIR when set, else
    data/experiments/points6 (the default)."""
    d = os.environ.get("POINTS6_EXP_DIR", "").strip()
    return Path(d) if d else EXP_ROOT / "points6"


def kinds_on() -> bool:
    """Engine terms for bare classes resolved by the fact engine's wider kind lookup: needs both the lookup
    (KRILLION_FACT_KINDS=1, fx_exec.kinds_enabled) and POINTS6_KIND_TERMS=1 (experiment, off by default; the
    solver page sets only the first, so its output is unchanged). points6-facts.md, "Kind lookup refit"."""
    return all(os.environ.get(k, "0").strip() == "1" for k in ("KRILLION_FACT_KINDS", "POINTS6_KIND_TERMS"))


MODEL_DIR = model_dir()
MODEL_PATH = MODEL_DIR / "engine_model.json"
FACT_PATTERNS = ("a_location", "b_number", "b_rank", "c_time", "d_relation", "e_origin", "e_occupation")
MAX_ENGINE_ROWS = 300  # engine terms kept per prompt (best by expected points) plus every term history also has
HEAD = 6  # simple hybrid: the model's first tries before the engine terms

_FACTS: dict = {"api": None, "error": None, "tried": False}


def _loose():
    if str(FACTS_DIR) not in sys.path:
        sys.path.insert(0, str(FACTS_DIR))
    from fx_index import norm_key, plural_variants
    return norm_key, plural_variants


def facts():
    """The fact API module with its index loaded, or None (reason in facts_error(); logged once)."""
    if not _FACTS["tried"]:
        _FACTS["tried"] = True
        try:
            if str(FACTS_DIR) not in sys.path:
                sys.path.insert(0, str(FACTS_DIR))
            import api
            t0 = time.time()
            api.engine()
            _FACTS["api"] = api
            LOG.info("fact index loaded in %.1fs", time.time() - t0)
        except Exception as e:  # noqa: BLE001 (points6 must fall back to points5)
            _FACTS["error"] = f"{type(e).__name__}: {e}"
            LOG.warning("fact index unavailable, points6 = points5: %s", _FACTS["error"])
    return _FACTS["api"]


def facts_error() -> str | None:
    return _FACTS["error"]


def reset_facts() -> None:
    _FACTS.update(api=None, error=None, tried=False)


def safe_call(fn, *a, default=None, what: str = ""):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        LOG.warning("fact %s failed, using points5 behaviour: %s: %s", what, type(e).__name__, e)
        return default


def query_pattern(text: str) -> str | None:
    """Primary pattern of the prompt's fact query (None = no query)."""
    api = facts()
    if api is None:
        return None
    q = safe_call(lambda t: api.parse_fact(t), text, what="parse")
    return q["patterns"][0] if q else None


# ---------------------------------------------------------------------------------------------- CULL
def fact_fail(text: str, strings: list[str]) -> np.ndarray | None:
    """True where fact_filter says 'fail'; None when there is no query or the engine is unavailable."""
    api = facts()
    if api is None or not strings or query_pattern(text) is None:
        return None
    st = safe_call(api.fact_filter, text, strings, what="filter")
    if st is None:
        return None
    return np.asarray(st == "fail", bool)


def score6(fh, g: dict, ex: list[int], accept, model, cols: list[int], text: str, tries: int, threads: int,
           ffail: np.ndarray | None, cap: int = K.MAX_CANDIDATES) -> dict:
    """points5_rulefirst.score(rulefirst=True) with fact failers (over the uncapped union) culled like broken
    literal rules: removed before the cap while at least 50 candidates pass, else they follow at x0.02.
    ffail None or all False -> exactly RF.score."""
    if ffail is None or not ffail.any():
        return RF.score(fh, g, ex, accept, model, cols, text, tries, threads, True, cap)
    pack = fh.pack
    union = len(g["norms"])
    base = fh.accept_features(g, ex)
    acc = accept.predict(base, raw_score=True, num_threads=threads)
    rs = PR.RuleSet.parse(text)
    strings_all = [pack["strings"][s] for s in pack["rep"][g["norms"]].tolist()]
    ok_all = (rs.hard_ok(strings_all) if rs.literal else np.ones(union, bool)) & ~ffail
    keep_idx, fail = PR.cull_order(ok_all, acc, cap)
    g2 = RF._subset(g, keep_idx)
    X = fh.features5(g2, ex, union, base[keep_idx])
    P = model.predict(X[:, cols], num_threads=threads).astype(np.float64)
    strings = [pack["strings"][s] for s in pack["rep"][g2["norms"]].tolist()]
    ok = ~fail
    Q = PR.weight(P, fail, rs.soft_factors(strings) if rs.soft else np.ones(len(P)))
    keep = RF.rule_keep(ok, tries)
    seq = RF.passer_first(RF.fixed_order(Q, keep, tries), ok, Q)
    return dict(P=P, Q=Q, ok=ok, keep=keep, seq=seq, norms=g2["norms"], strings=strings, acc=acc[keep_idx],
                neighbours=g["neighbours"], neighbour_sims=g["neighbour_sims"], rules=rs.describe(),
                n_pass=int(ok_all.sum()), union=union, rulefirst=True, n_fact_fail=int(ffail.sum()))


# ---------------------------------------------------------------------------------------------- SOURCE
def kind_query(text: str) -> bool:
    """True when the kind lookup is on and the prompt's query class was resolved by it (fx_parse.KINDS, "dyn"):
    such bare classes ("a type of noodle") give engine terms; hand-table bare classes still give none."""
    if not kinds_on():
        return False
    api = facts()
    if api is None:
        return False
    q = safe_call(lambda t: api.parse_fact(t), text, what="parse")
    if not q or not q.get("cls"):
        return False
    import fx_parse
    return bool(fx_parse.KINDS.get(q["cls"], {}).get("dyn")) and q["cls"] not in fx_parse.CLASSES


def _fx_kind_terms(text: str, pat: str | None) -> list[tuple]:
    """Kind provider "fx_kinds": bare classes resolved by the fact engine's kind lookup (kind_query)."""
    if pat != "z_class" or not kind_query(text):
        return []
    c = safe_call(facts().fact_candidates, text, default=[], what="candidates")
    return [(d, k, float(p), r) for d, k, p, r, _ in c]


# Kind-term providers, tried in order for prompts without a fact pattern (pat None or a bare class); the first that
# returns terms wins and its tag becomes the round's source "kind:<tag>". Each returns
# [(display, loose key, popularity (sitelinks scale), rank or None)]; the kind model (kind_model.json) sees only
# KIND_FEATURES of them. A second provider (e.g. scripts/kinds/kind_index.py) is one more entry here.
_KCFG: dict = {}


def kind_config() -> dict | None:
    """The kind-index configuration stored in the serving kind model (kind_model.json "config"; written by
    points6_kinds_compare.py fit3), or None (a kinds2 model: the Wikidata class lookup only)."""
    if "cfg" not in _KCFG:
        try:
            _KCFG["cfg"] = json.loads((model_dir() / "kind_model.json").read_text(encoding="utf-8")).get("config")
        except (OSError, ValueError):
            _KCFG["cfg"] = None
    return _KCFG["cfg"]


def _kindx_terms(text: str, pat: str | None) -> list[tuple]:
    """Kind provider "kindx" (only when the kind model carries a config): the Wikidata class lookup and the kind
    index (points6_kindx: wpcat1 / wpcat2 / med), composed by the fitted configuration; tagged 5-tuples."""
    cfg = kind_config() if kinds_on() else None
    if cfg is None:
        return []
    import points6_kindx as X
    return X.compose(_fx_kind_terms(text, pat), X.index_terms(text), cfg)[0]


KIND_PROVIDERS: list[tuple[str, object]] = [("kindx", _kindx_terms), ("fx_kinds", _fx_kind_terms)]
KIND_FEATURES = ("pct", "log_sl", "mid", "log_n", "in_hist", "hist_logit", "hist_deep", "has_rank")


def engine_terms_src(text: str) -> tuple[str | None, str | None, list[tuple]]:
    """(pattern, source, terms): source "fact" for fact patterns, "kind:<tag>" from KIND_PROVIDERS, else None."""
    api = facts()
    if api is None:
        return None, None, []
    pat = query_pattern(text)
    if pat in FACT_PATTERNS:
        c = safe_call(api.fact_candidates, text, default=[], what="candidates")
        return pat, "fact", [(d, k, float(p), r) for d, k, p, r, _ in c]
    if pat is None or pat == "z_class":
        for tag, fn in KIND_PROVIDERS:
            terms = safe_call(fn, text, pat, default=[], what=f"kind provider {tag}")
            if terms:
                if tag == "kindx":  # tagged terms: the round's source is their group (wpcat / med / fx_kinds)
                    import points6_kindx as X
                    tag = X.group(terms)
                return pat, f"kind:{tag}", terms
    return pat, None, []


def engine_terms(text: str) -> tuple[str | None, list[tuple]]:
    """(pattern, [(display, loose key, sitelinks, rank)]) for fact patterns and, with kinds_on(), kind-provider
    terms; otherwise bare classes give no terms."""
    pat, _, terms = engine_terms_src(text)
    return pat, terms


def term_features(pat: str, terms: list[tuple], hist_logit: np.ndarray, hist_deep: np.ndarray,
                  in_hist: np.ndarray) -> np.ndarray:
    """Label-free features per engine term (see EngineModel.NAMES)."""
    n = len(terms)
    sl = np.array([t[2] for t in terms], np.float64)
    ls = np.log1p(sl)
    pct = (np.argsort(np.argsort(sl, kind="stable"), kind="stable") + 0.5) / max(n, 1)  # 0 = least popular
    mid = np.abs(ls - (np.median(ls) if n else 0.0))
    has_rank = np.array([t[3] is not None for t in terms], np.float64)
    X = np.zeros((n, len(EngineModel.NAMES)))
    X[:, 0], X[:, 1], X[:, 2], X[:, 3] = pct, ls, mid, np.log1p(n)
    X[:, 4], X[:, 5], X[:, 6] = in_hist, np.where(in_hist, hist_logit, 0.0), np.where(in_hist, hist_deep, 0.0)
    X[:, 7] = has_rank
    for j, p in enumerate(EngineModel.PATS):
        X[:, 8 + j] = pat == p
        X[:, 8 + len(EngineModel.PATS) + j] = (pat == p) * pct
        X[:, 8 + 2 * len(EngineModel.PATS) + j] = (pat == p) * mid
    return X


_PATS = ("a_location", "b_number", "d_relation", "e_origin", "e_occupation")  # b_rank / c_time: base terms only


class EngineModel:
    """Two logistic models on standardised label-free features: P(accepted) and P(group | accepted) for the
    groups common / rare / deep cut / Krillion (points5 Q columns 1..4). Stored as JSON (coefficients)."""
    PATS = _PATS
    NAMES = ["pct", "log_sl", "mid", "log_n", "in_hist", "hist_logit", "hist_deep", "has_rank"] + \
        [f"{k}_{p}" for k in ("is", "pct", "mid") for p in _PATS]

    def __init__(self, d: dict):
        self.d = {k: np.asarray(v) if isinstance(v, list) else v for k, v in d.items()}

    @classmethod
    def fit(cls, X: np.ndarray, grp: np.ndarray, w: np.ndarray, C: float = 0.3) -> "EngineModel":
        """grp: -1 not accepted, else 1..4 (Q column)."""
        import warnings
        from sklearn.linear_model import LogisticRegression
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sd
        y = grp > 0
        a = LogisticRegression(C=C, max_iter=2000).fit(Z, y, sample_weight=w)
        acc = np.flatnonzero(y)
        classes = np.unique(grp[acc])
        if len(classes) > 1:
            m = LogisticRegression(C=C, max_iter=2000).fit(Z[acc], grp[acc], sample_weight=w[acc])
            gcoef, gint, gcls = m.coef_.tolist(), m.intercept_.tolist(), m.classes_.tolist()
            if len(gcls) == 2:  # binary sklearn output -> two-row softmax form
                gcoef, gint = [[0.0] * Z.shape[1], gcoef[0]], [0.0, gint[0]]
        else:
            gcoef, gint, gcls = [[0.0] * Z.shape[1]], [0.0], classes.tolist()
        return cls(dict(mu=mu.tolist(), sd=sd.tolist(), acoef=a.coef_[0].tolist(), aint=float(a.intercept_[0]),
                        gcoef=gcoef, gint=gint, gcls=[int(c) for c in gcls], names=cls.NAMES))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Q rows [P(none), P(common), P(rare), P(deep), P(K)]."""
        d = self.d
        Z = (X - d["mu"]) / d["sd"]
        pa = 1 / (1 + np.exp(-(Z @ d["acoef"] + d["aint"])))
        s = Z @ np.asarray(d["gcoef"]).T + d["gint"]
        s = np.exp(s - s.max(1, keepdims=True))
        s /= s.sum(1, keepdims=True)
        Q = np.zeros((len(X), 5))
        for j, c in enumerate(d["gcls"]):
            Q[:, c] = pa * s[:, j]
        Q[:, 0] = 1 - pa
        return Q

    def to_json(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.d.items()}

    def save(self, path: Path = MODEL_PATH, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**self.to_json(), **(extra or {})}, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "EngineModel":
        return cls(json.loads(path.read_text(encoding="utf-8")))


def predict_terms(em, pat: str | None, terms: list[tuple], hl: np.ndarray, hd: np.ndarray,
                  inh: np.ndarray) -> np.ndarray:
    """Q rows of engine terms. em: one EngineModel, or a dict tag -> EngineModel ("_all" = fallback) for tagged
    kind terms (5th tuple field): each tag's terms get their features computed among themselves and that tag's
    model, so a provider's terms are scored as if it were alone (points6-facts.md, "Kind index providers")."""
    if not isinstance(em, dict):
        return em.predict(term_features(pat, terms, hl, hd, inh))
    tags = np.array([t[4] if len(t) > 4 else "fx_kinds" for t in terms])
    Q = np.zeros((len(terms), 5))
    for tag in dict.fromkeys(tags.tolist()):
        i = np.flatnonzero(tags == tag)
        m = em.get(tag) or em["_all"]
        Q[i] = m.predict(term_features(pat, [terms[j] for j in i], hl[i], hd[i], inh[i]))
    return Q


def merge(r: dict, pat: str, terms: list[tuple], em: EngineModel, text: str, tries: int,
          max_engine: int = MAX_ENGINE_ROWS) -> dict:
    """History rows of r plus engine terms. A term whose loose key equals a history string's merges into that
    row (its Q is replaced by the engine model's, which sees the history score); other terms become new rows
    (typed as the term's display string). Literal / sound rules apply to new rows as to history rows.
    Returns r-like dict: strings, Q, ok, keep, seq, src (0 history, 1 engine only, 2 both), eng_idx."""
    norm_key, _ = _loose()
    n0 = len(r["strings"])
    if not terms:
        return {**r, "src": np.zeros(n0, np.int8), "eng_idx": np.full(n0, -1, np.int64), "n_hist": n0}
    hkey = {}
    for i, s in enumerate(r["strings"]):
        hkey.setdefault(norm_key(s), i)
    hrow = np.array([hkey.get(t[1], -1) for t in terms], np.int64)
    inh = hrow >= 0
    Qh = np.asarray(r["Q"], np.float64)
    a = np.clip(Qh[:, 1:].sum(1), 1e-6, 1 - 1e-6)
    hl = np.where(inh, np.log(a[hrow] / (1 - a[hrow])), 0.0)
    hd = np.where(inh, Qh[hrow, 3:].sum(1) / a[hrow], 0.0)
    Qe = predict_terms(em, pat, terms, hl, hd, inh)
    e = Qe @ RF.UPTS
    new = np.flatnonzero(~inh)
    new = new[np.argsort(-e[new], kind="stable")][:max_engine]
    Q = Qh.copy()
    src = np.zeros(n0, np.int8)
    eng_idx = np.full(n0, -1, np.int64)
    for j in np.flatnonzero(inh):
        i = hrow[j]
        if src[i] == 0:  # first term naming this row
            if r["ok"][i]:
                Q[i] = Qe[j]
            src[i], eng_idx[i] = 2, j
    strings = list(r["strings"]) + [terms[j][0] for j in new]
    Qn = Qe[new]
    rs = PR.RuleSet.parse(text)
    ok_new = rs.hard_ok([terms[j][0] for j in new]) if rs.literal and len(new) else np.ones(len(new), bool)
    if len(new):
        Qn = PR.weight(Qn, ~ok_new, rs.soft_factors([terms[j][0] for j in new]) if rs.soft else np.ones(len(new)))
    Q = np.vstack([Q, Qn]) if len(new) else Q
    ok = np.r_[np.asarray(r["ok"], bool), ok_new]
    keep = RF.rule_keep(ok, tries)
    seq = RF.passer_first(RF.fixed_order(Q, keep, tries), ok, Q)
    return {**r, "strings": strings, "Q": Q, "ok": ok, "keep": keep, "seq": seq,
            "src": np.r_[src, np.ones(len(new), np.int8)], "eng_idx": np.r_[eng_idx, new], "n_hist": n0}


ORDERS = ("obscure", "mid", "popular")


def term_order(terms: list[tuple], how: str) -> np.ndarray:
    sl = np.array([t[2] for t in terms], np.float64)
    if how == "popular":
        return np.argsort(-sl, kind="stable")
    if how == "obscure":
        return np.argsort(sl, kind="stable")
    ls = np.log1p(sl)
    return np.argsort(np.abs(ls - (np.median(ls) if len(ls) else 0.0)), kind="stable")


def hybrid_order(r: dict, terms: list[tuple], how: str, text: str, tries: int, head: int = HEAD) -> dict:
    """Simple hybrid: points5's first `head` guesses, then engine terms in the given order (new strings appended
    as rows; terms already guessed or failing a literal rule skipped), then the rest of points5's order."""
    norm_key, _ = _loose()
    seq5 = list(r["seq"])
    strings = list(r["strings"])
    hkey = {}
    for i, s in enumerate(strings):
        hkey.setdefault(norm_key(s), i)
    rs = PR.RuleSet.parse(text)
    out, used, extra, src = seq5[:head], set(seq5[:head]), [], {}
    for j in term_order(terms, how).tolist():
        if len(out) >= tries:
            break
        i = hkey.get(terms[j][1])
        if i is None:
            if rs.literal and not rs.hard_ok([terms[j][0]])[0]:
                continue
            i = len(strings) + len(extra)
            extra.append(terms[j][0])
            hkey[terms[j][1]] = i
            src[i] = j
        elif not r["ok"][i]:
            continue
        if i not in used:
            used.add(i)
            out.append(i)
            src.setdefault(i, j)
    out += [i for i in seq5 if i not in used][:max(0, tries - len(out))]
    return dict(strings=strings + extra, seq=out, eng_idx=src, n_hist=len(r["strings"]))


# ---------------------------------------------------------------------------------------------- adaptive
def adaptive_prep6(m: dict, pack: dict, emb, tries: int, history: str, mode: str = "learned",
                   eng_emb: str = "zero", ext: dict | None = None) -> dict:
    """points5 adaptive round data for a merged table. Engine-only rows have no neighbour sources (mem 0) and a
    zero embedding, so the learned update sees them as pool-only rows unrelated to any rejected guess: a
    rejected engine term does not pull the other engine terms down through similarity (checked in
    points6_eval.py). Merged rows keep their history sources and embedding."""
    Q = np.asarray(m["Q"], np.float64)
    ok = np.asarray(m["ok"], bool)
    n0 = int(m.get("n_hist", len(m["norms"])))
    rows = P3AP._keep_rows(Q, RF.rule_keep(ok, tries), m["seq"])
    pos = {int(j): i for i, j in enumerate(rows.tolist())}
    hist = rows[rows < n0]
    norms_h = np.asarray(m["norms"])[hist].astype(np.int64)
    mem = np.zeros(len(rows), np.uint64)
    v = np.zeros((len(rows), emb.shape[1]), np.float32)
    hmask = rows < n0
    mem[hmask] = P3AP._membership(pack, m["neighbours"], norms_h)
    vh = np.asarray(emb[pack["rep"][norms_h]], np.float32)
    v[hmask] = vh / np.maximum(np.linalg.norm(vh, axis=1, keepdims=True), 1e-9)
    if eng_emb == "centroid" and hmask.any() and (~hmask).any():  # experiment (points6-facts.md): prompt centroid
        c = v[hmask][:50].mean(0)
        v[~hmask] = c / max(float(np.linalg.norm(c)), 1e-9)
    fixed = np.array([pos[int(j)] for j in m["seq"]], np.int64)
    out = dict(Q=Q[rows], ok=ok[rows], mem=mem, emb=v.astype(np.float16),
               nbs=np.asarray(m["neighbour_sims"], np.float32)[:AC.NB], tries=int(tries),
               answers=[m["strings"][i] for i in rows.tolist()], kind="points5", history=history, mode=mode,
               first=int(fixed[0]) if len(fixed) else -1, fixed=fixed, rows=rows)
    if ext is not None:  # optional points6 re-planning keys (points6_replan.py); absent = points5 behaviour
        out["src6"] = np.asarray(m.get("src", np.zeros(len(Q), np.int8)), np.int8)[rows]
        out["mult6"] = np.asarray(ext["mult"], np.float64)
        if m.get("prio") is not None:
            out["prio6"] = np.asarray(m["prio"], np.int8)[rows]
            out["closed6"] = np.asarray(ext["closed"], np.float64)
    return out
