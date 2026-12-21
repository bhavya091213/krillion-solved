"""points3 policy: rule-first points2 (docs/wiki/experiments/target-500.md, "Rule-first pipeline").

Same history candidates and 5-class tier model (data/models/points2/multi5.txt) as points2, with prompt rules
moved to the front: the spelling-and-sound rule engine (points3_rules.py, importing
scripts/experiments/wordrules/rules.py) culls the uncapped candidate union by every rule the game applies
literally BEFORE tier scoring and the 10,000 cap, so the cap is filled with rule-passing terms; lenient sound
rules keep 10% of the probability. Fallback: fewer than 50 passers -> failers follow them at x0.02, and the rule
fix leaves them out of the guess list when at least `tries` passers exist. Orderings (solve.py `--utility`):
  points / many (default)  the sequence DP under the game points utility (points2's order);
  target500                the earlier points3 target utility 0 / 8 / 35 / 85 / 100;
  deep                     deep-first 0 / 0 / 0 / 85 / 100;
  switch                   per prompt: deep-first when the model's P(at least one accepted in `tries`) is at
                           or above SWITCH_P_ANY[tries] (nearest fitted budget), else points; measured gain
                           within noise, see the wiki.
All keep the last try as the safe highest-P(accepted) fallback (with 6+ tries).

    python scripts/live/solve.py --prompts <file>.json --policy points3 [--tries 16] [--utility switch]
"""

from __future__ import annotations

import time

import numpy as np

import config as K
import accept as A
import candidates as C
import points_features as PF
import points_model as PM
import points3_many_core as M
import points3_rules as PR
import points3_switch as SW
import score_policy as SP
from points2_policy import Points2Policy

TARGET_UTILITY = np.array([0.0, 8.0, 35.0, 85.0, 100.0])
ORDERINGS = {"points": SW.UTIL["ep"], "many": SW.UTIL["ep"], "target500": TARGET_UTILITY,
             "deep": SW.UTIL["df"], "switch": None}
SAFE_TRIES = 1
SAFE_MIN_TRIES = 6
# p_any thresholds fitted on all clean dev prompts (points3_rfrep.py, full_pool_fit); at 6 tries the fit is the
# pool minimum, i.e. deep-first for (almost) every prompt
SWITCH_P_ANY = {6: 0.084, 10: 0.120, 16: 0.9951}


def switch_rule(tries: int) -> tuple[str, float]:
    t = min(SWITCH_P_ANY, key=lambda k: (abs(k - tries), k))
    return "p_any", SWITCH_P_ANY[t]


def plan(Q: np.ndarray, fail: np.ndarray, utility: str, tries: int, literal: bool, n_cand: int) -> dict:
    """Guess rows for one round from rule-weighted probabilities Q (pure; no I/O).

    Returns dict(seq, ordering, keep, signals)."""
    if utility not in ORDERINGS:
        raise ValueError(f"points3 --utility must be one of {sorted(ORDERINGS)}, got {utility!r}")
    n_safe = SAFE_TRIES if tries >= SAFE_MIN_TRIES else 0
    keep = M.rule_keep(~np.asarray(fail, bool), tries)
    if utility != "switch":
        seq = M.sequences(Q, dict(kind="dp", u=ORDERINGS[utility], safe=n_safe), [tries], keep)[tries]
        return dict(seq=seq, ordering=utility, keep=keep, signals=None)
    s = SW.sequences(Q, [tries], keep, safe=n_safe)
    sig = SW.signals(Q, {k: v[tries] for k, v in s.items()}, tries, keep, literal, n_cand)
    which = SW.choose(sig, switch_rule(tries))
    return dict(seq=s[which][tries], ordering=f"switch-{which}", keep=keep, signals=sig)


class Points3Policy(Points2Policy):
    def probabilities_rulefirst(self, text: str, rs: PR.RuleSet) -> dict:
        """points policy probabilities with the hard-rule cull before the cap (raw model P, no factors)."""
        S, pack = self.S, self.S.pack
        t0 = time.time()
        q = S.embed(text)
        g = C.generate(pack, S.pemb, q, cap=0)
        union = len(g["norms"])
        acc = S.accept.predict(A.features(pack, g), raw_score=True, num_threads=K.THREADS).astype(np.float32)
        strings = [pack["strings"][i] for i in pack["rep"][g["norms"]].tolist()]
        ok = rs.hard_ok(strings)
        keep, fail = PR.cull_order(ok, acc, K.MAX_CANDIDATES)
        g = {**g, **{key: g[key][keep] for key in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
        P = PM.predict(self.models, PF.features(pack, self.tiers, g, None, union))
        answers = [strings[i] for i in keep.tolist()]
        return dict(P=P, answers=answers, norms=g["norms"], raw=None, neighbours=g["neighbours"],
                    neighbour_sims=g["neighbour_sims"], fail=fail, soft=rs.soft_factors(answers),
                    n_pass=int(ok.sum()), seconds=time.time() - t0)

    def guesses(self, text: str, utility: str = "points", tries: int = 6, top: int = 10) -> dict:
        """`utility` selects the ordering (see module docstring); default: points order on rule-first candidates."""
        t0 = time.time()
        if utility not in ORDERINGS:
            raise ValueError(f"points3 --utility must be one of {sorted(ORDERINGS)}, got {utility!r}")
        rs = PR.RuleSet.parse(text)
        r = self.probabilities_rulefirst(text, rs)
        P = PR.weight(r["P"], r["fail"], r["soft"])
        n_cand = min(r["n_pass"], len(P)) if rs.literal else len(P)
        pl = plan(P, r["fail"], utility, tries, rs.literal, n_cand)
        seq, keep = pl["seq"], pl["keep"]
        if pl["ordering"] in ("deep", "switch-df"):
            ord_u = SW.UTIL["df"]
        else:
            ord_u = TARGET_UTILITY if utility == "target500" else SW.UTIL["ep"]
        e = P @ ord_u
        if keep is not None:
            e = np.where(keep, e, -np.inf)
        extra = [j for j in np.argsort(-e, kind="stable")[:top + tries].tolist() if j not in seq]
        order = (seq + extra)[:max(top, len(seq))]
        expected = SP.expected_points(P, SP.group_utility(SP.UTILITIES["points"]), seq)
        return dict(r, P=P, order=order, expected=expected, utility=f"points3-{pl['ordering']}", tries=tries,
                    rules=rs.describe(), signals=pl["signals"], n_rule_fail=int(np.asarray(r["fail"]).sum()),
                    n_rule_dropped=0 if keep is None else int((~keep).sum()), seconds=time.time() - t0)
