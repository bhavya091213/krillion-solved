"""Checks for the points3 rule-first cull and ordering switch (plain asserts, like wordrules/test_rules.py).

    python scripts/live/test_points3_rulefirst.py     (or python -m pytest on this file)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import points3_policy as POL  # noqa: E402
import points3_rules as PR  # noqa: E402
import points3_switch as SW  # noqa: E402


def test_ruleset():
    rs = PR.RuleSet.parse("Name a fruit that starts with the letter P")
    assert rs.literal and not rs.soft and rs.describe() == ["start:p"]
    rs = PR.RuleSet.parse("Name a country with two syllables (English pronunciation)")
    assert not rs.literal and rs.any and len(rs.soft) == 1
    rs = PR.RuleSet.parse("Name a word that starts with a silent K")
    assert rs.literal  # silent_start is literal
    rs = PR.RuleSet.parse("Name a word with a silent B")
    assert rs.literal and rs.soft  # spelling core (contains B) is hard, the silence is soft
    assert not PR.RuleSet.parse("Name a country in Africa").any
    ok = PR.RuleSet.parse("Name a fruit that starts with the letter P").hard_ok(["Pear", "apple", "Plum", "The Papaya"])
    assert ok.tolist() == [True, False, True, True]  # a leading "The" is optional


def test_cull_fills_cap_with_passers():
    strings = ["apple", "banana", "pear", "plum", "peach", "cherry", "papaya"]
    score = np.array([9.0, 8.0, 1.0, 2.0, 3.0, 7.0, 0.5])  # the best-scored strings fail "starts with P"
    ok = PR.RuleSet.parse("Name a fruit that starts with P").hard_ok(strings)
    order, fail = PR.cull_order(ok, score, cap=3, min_pass=2)
    assert [strings[i] for i in order] == ["peach", "plum", "pear"]  # cap filled with passers, by score
    assert not fail.any()


def test_cull_fallback_keeps_failers_after_passers():
    ok = np.array([False, True, False, False])
    order, fail = PR.cull_order(ok, np.array([4.0, 1.0, 3.0, 2.0]), cap=3, min_pass=2)
    assert order.tolist() == [1, 0, 2] and fail.tolist() == [False, True, True]
    order, fail = PR.cull_order(np.zeros(3, bool), np.array([1.0, 2.0, 3.0]), cap=10, min_pass=1)
    assert order.tolist() == [2, 1, 0] and fail.all()  # no passer at all: nothing is lost


def test_weight():
    P = np.array([[0.5, 0.1, 0.1, 0.2, 0.1], [0.5, 0.1, 0.1, 0.2, 0.1], [0.5, 0.1, 0.1, 0.2, 0.1]])
    Q = PR.weight(P, np.array([False, True, False]), np.array([1.0, 1.0, 0.1]))
    assert np.allclose(Q[0], P[0])
    assert np.isclose(Q[1, 1:].sum(), 0.5 * PR.FAIL_FACTOR) and np.isclose(Q[2, 1:].sum(), 0.5 * PR.SOFT_FACTOR)
    assert np.allclose(Q.sum(1), 1.0)


def _toy():
    # rows: 0 safe common (high P(accepted), common), 1 long-shot deep cut, 2 decent rare, 3 weak mixed, 4 weak common
    return np.array([[0.20, 0.75, 0.03, 0.01, 0.01],
                     [0.70, 0.00, 0.00, 0.28, 0.02],
                     [0.50, 0.05, 0.40, 0.04, 0.01],
                     [0.85, 0.05, 0.00, 0.09, 0.01],
                     [0.80, 0.18, 0.01, 0.01, 0.00]])


def test_orderings_and_signals():
    Q = _toy()
    s = SW.sequences(Q, [3], None, safe=0)
    assert s["df"][3][0] == 1  # deep-first opens with the long-shot deep cut
    assert 0 not in s["df"][3][:2]  # and keeps the near-certain common answer late or out
    e = SW.ends(Q, s["ep"][3])
    assert np.isclose(e.sum(), 1.0)
    sig = SW.signals(Q, {k: v[3] for k, v in s.items()}, 3, None, True, 5)
    a = Q[:, 1:].sum(1)
    assert np.isclose(sig["p_any"], 1 - np.prod(1 - a[s["ep"][3]]))
    assert np.isclose(sig["sum_a"], np.sort(a)[-3:].sum())
    assert sig["literal"] == 1.0 and np.isclose(sig["log_n"], np.log10(5)) and sig["deep_gain"] >= 0
    assert SW.choose(sig, ("p_any", sig["p_any"])) == "df" and SW.choose(sig, ("p_any", 1.01)) == "ep"
    assert SW.choose(sig, None) == "ep"


def test_plan_switch_and_rule_fix():
    Q = _toy()
    fail = np.array([False, False, False, False, True])
    p = POL.plan(Q, fail, "points", 3, True, 4)
    assert 4 not in p["seq"] and p["keep"] is not None  # rule fix: failer dropped with >= tries passers
    POL.SWITCH_P_ANY_BACKUP = dict(POL.SWITCH_P_ANY)
    try:
        POL.SWITCH_P_ANY.clear()
        POL.SWITCH_P_ANY.update({3: 0.0})
        assert POL.plan(Q, fail, "switch", 3, True, 4)["ordering"] == "switch-df"
        POL.SWITCH_P_ANY.update({3: 1.01})
        assert POL.plan(Q, fail, "switch", 3, True, 4)["ordering"] == "switch-ep"
    finally:
        POL.SWITCH_P_ANY.clear()
        POL.SWITCH_P_ANY.update(POL.SWITCH_P_ANY_BACKUP)
    assert POL.switch_rule(16) == ("p_any", POL.SWITCH_P_ANY[16]) and POL.switch_rule(7)[1] == POL.SWITCH_P_ANY[6]
    p = POL.plan(Q, np.array([True, True, True, False, False]), "points", 3, True, 2)
    assert p["keep"] is None and len(p["seq"]) == 3  # fewer passers than tries: graceful, failers allowed
    try:
        POL.plan(Q, fail, "nonsense", 3, True, 4)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
