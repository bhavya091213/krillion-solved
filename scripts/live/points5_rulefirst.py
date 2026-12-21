"""Rule-first cull for the points5 path (as points3: docs/wiki/experiments/target-500.md, "Rule-first pipeline").

Before this module, points5_serve.Scorer checked the points2 rules AFTER the 10,000 cap (x0.02 on failers, no sound
rules, no rule fix in the fixed order). `score(..., rulefirst=True)` does what points3_policy does, on the points5
history, features and tier model:
  - the spelling-and-sound rule engine (points3_rules.RuleSet) culls the UNCAPPED candidate union by every rule the
    game applies literally, before tier scoring and the cap (cull_order by acceptance score);
  - fewer than 50 passers: the failers follow the passers and keep x0.02 (FAIL_FACTOR);
  - lenient sound rules multiply the accepted-tier probabilities by 0.1 (SOFT_FACTOR);
  - rule fix: with at least `tries` passers the failers are left out of the guess list (fixed and adaptive);
  - a failer is never the first guess while any passer exists.
Prompts without any rule give exactly the old order (same candidates, same DP). `rulefirst=False` is the old path,
kept for the comparison in points5_rules_eval.py. No game, site or language model is involved.

    r = score(fh, g, ex, accept, model, cols, text, tries, threads)      # g: Hist5.generate output (uncapped)
    r["seq"]: fixed order (row indices), r["Q"]: rule-weighted P, r["ok"]: passes the rules, r["keep"]: rule fix
    prep = adaptive_prep(r, pack, emb, tries, history)                    # for points5_adaptive_play / play.py
"""

from __future__ import annotations

import numpy as np

import config as K
import points2_rules as R2
import points3_adaptive_core as AC
import points3_adaptive_play as P3AP
import points3_core as P3
import points3_rules as PR

UPTS = np.array([0.0, 26.1, 60.0, 85.0, 100.0])
SAFE = 1


def rule_keep(ok: np.ndarray, tries: int) -> np.ndarray | None:
    """Rule fix mask: the passers, when not all pass and at least `tries` do (None = no restriction)."""
    ok = np.asarray(ok, bool)
    return ok if (not ok.all() and int(ok.sum()) >= tries) else None


def fixed_order(Q: np.ndarray, keep: np.ndarray | None, tries: int) -> list[int]:
    """points2 order: DP on the points utility over the allowed rows plus one safe last try (old Scorer order when
    keep is None)."""
    a = Q[:, 1:].sum(1)
    e = Q @ UPTS
    if keep is None:
        return P3.with_safe(P3.dp_all(a, e, tries)[tries - 1], a, SAFE)
    head = P3.dp_all(np.where(keep, a, 0.0), np.where(keep, e, 0.0), tries)[tries - 1]
    return P3.with_safe(head, np.where(keep, a, -1.0), SAFE)


def passer_first(seq: list[int], ok: np.ndarray, Q: np.ndarray) -> list[int]:
    """Never open with a rule failer while a passer exists: move the best passer (in seq, else by e) to the front."""
    if not seq or ok[seq[0]] or not ok.any():
        return seq
    inside = [j for j in seq if ok[j]]
    j = inside[0] if inside else int(np.argmax(np.where(ok, Q @ UPTS, -np.inf)))
    return [j] + [i for i in seq if i != j]


def _subset(g: dict, keep: np.ndarray) -> dict:
    return {**g, **{k: g[k][keep] for k in ("norms", "best_sim", "cos", "votes", "sim_sum")}}


def score(fh, g: dict, ex: list[int], accept, model, cols: list[int], text: str, tries: int, threads: int,
          rulefirst: bool = True, cap: int = K.MAX_CANDIDATES, extra=None) -> dict:
    """Capped candidates, tier probabilities, rule weights and the fixed order for one prompt.
    extra: optional callable (capped norms, neighbours, neighbour_sims) -> columns appended after X[:, cols]
    (the kind features, points5_kind_serve.QueryKind); None (default) = the unchanged path."""
    pack = fh.pack
    union = len(g["norms"])
    base = fh.accept_features(g, ex)
    acc = accept.predict(base, raw_score=True, num_threads=threads)
    rs = PR.RuleSet.parse(text) if rulefirst else None
    if rulefirst and rs.literal:
        strings_all = [pack["strings"][s] for s in pack["rep"][g["norms"]].tolist()]
        ok_all = rs.hard_ok(strings_all)
        keep_idx, fail = PR.cull_order(ok_all, acc, cap)
        n_pass = int(ok_all.sum())
    else:
        keep_idx = np.argsort(-acc, kind="stable")[:cap]
        fail, n_pass = np.zeros(len(keep_idx), bool), len(keep_idx)
    g2 = _subset(g, keep_idx)
    X = fh.features5(g2, ex, union, base[keep_idx])
    Xm = X[:, cols] if extra is None else np.hstack([X[:, cols].astype(np.float32),
                                                     extra(g2["norms"], g["neighbours"], g["neighbour_sims"])])
    P = model.predict(Xm, num_threads=threads).astype(np.float64)
    strings = [pack["strings"][s] for s in pack["rep"][g2["norms"]].tolist()]
    if rulefirst:
        ok = ~fail
        Q = PR.weight(P, fail, rs.soft_factors(strings) if rs.soft else np.ones(len(P)))
        keep = rule_keep(ok, tries)
        seq = passer_first(fixed_order(Q, keep, tries), ok, Q)
        rules = rs.describe()
    else:  # the old Scorer path: points2 rules after the cap, x0.02, no rule fix in the fixed order
        rules2 = R2.parse(text)
        ok = np.array([R2.check(rules2, s) for s in strings], bool) if rules2 else np.ones(len(P), bool)
        Q = P3.apply_rules(P, ok)
        keep = None
        seq = fixed_order(Q, None, tries)
        rules = [str(r) for r in rules2] if rules2 else []
    return dict(P=P, Q=Q, ok=ok, keep=keep, seq=seq, norms=g2["norms"], strings=strings, acc=acc[keep_idx],
                neighbours=g["neighbours"], neighbour_sims=g["neighbour_sims"], rules=rules, n_pass=n_pass,
                union=union, rulefirst=rulefirst)


def adaptive_prep(r: dict, pack: dict, emb, tries: int, history: str, mode: str = "learned") -> dict:
    """Serialisable round data in the points3_adaptive_play format plus the points5 keys (kind, history, first,
    fixed). Rows: top 220 by e + 40 by P(accepted) among the allowed rows, plus every fixed-order row."""
    Q = np.asarray(r["Q"], np.float64)
    ok = np.asarray(r["ok"], bool)
    rows = P3AP._keep_rows(Q, rule_keep(ok, tries), r["seq"])
    pos = {int(j): i for i, j in enumerate(rows.tolist())}
    norms = np.asarray(r["norms"])[rows].astype(np.int64)
    v = np.asarray(emb[pack["rep"][norms]], np.float32)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    fixed = np.array([pos[int(j)] for j in r["seq"]], np.int64)
    return dict(Q=Q[rows], ok=ok[rows], mem=P3AP._membership(pack, r["neighbours"], norms), emb=v.astype(np.float16),
                nbs=np.asarray(r["neighbour_sims"], np.float32)[:AC.NB], tries=int(tries),
                answers=[r["strings"][i] for i in rows.tolist()], kind="points5", history=history, mode=mode,
                first=int(fixed[0]) if len(fixed) else -1, fixed=fixed)
