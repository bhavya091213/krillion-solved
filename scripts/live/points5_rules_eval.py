"""Does the rule-first cull help points5? Fold-honest check on DEV rule prompts only (no locked-test prompt).

For every dev prompt where a rule fires (points3_rules.RuleSet or points2_rules), with the fold's own history
(Hist5 split f = the other four dev folds), cap model (points4 accept_f<f>) and tier model (multi5_hardera_<f>,
the OOF models of refit-points5.md): candidates are generated once, then scored by
  old  points5_rulefirst.score(rulefirst=False): points2 rules after the cap, x0.02 (the old Scorer path)
  new  rulefirst=True: literal rules cull the uncapped union, sound rules x0.1, rule fix, passer first
Round outcome from the prompt's true tiers (fixed order at 6 / 10 / 16 tries; adaptive learned update at 16 tries
through points5_adaptive_play, the play-time code). Paired per-prompt differences with SE.

    python scripts/live/points5_rules_eval.py [--threads 5] [--limit N]
      -> data/live/points5/rules_eval.json, rules_eval.log
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np

import config as K
import history as H
import points_eval as PE
import points_features as PF
import points2_rules as R2
import points3_core as P3
import points3_rules as PR
import points4_hist as P4
import points5_adaptive_play as AP5
import points5_hist as P5
import points5_rulefirst as RF

TRIES = (6, 10, 16)


def rule_prompts(pack, dev) -> list[int]:
    out = []
    for p in dev:
        t = pack["texts"][p]
        if PR.RuleSet.parse(t).any or R2.parse(t):
            out.append(p)
    return out


def seq_for(r: dict, T: int) -> list[int]:
    if not r["rulefirst"]:
        return RF.fixed_order(r["Q"], None, T)
    return RF.passer_first(RF.fixed_order(r["Q"], RF.rule_keep(r["ok"], T), T), r["ok"], r["Q"])


def adaptive_outcome(r: dict, t: np.ndarray, pack, emb, T: int) -> int:
    prep = RF.adaptive_prep(r, pack, emb, T, "dev", "learned")
    st = AP5.start_from(prep)
    row_t = t[P3AP_rows(prep, r)]
    g = AP5.next_guess(st, None)
    while g is not None:
        tier = row_t[st["last"]]
        if tier >= 0:
            return tier
        g = AP5.next_guess(st, "rejected")
    return -1


def P3AP_rows(prep: dict, r: dict) -> np.ndarray:
    """Row indices (into r) of the prep's rows, recovered from the answer strings."""
    pos = {s: i for i, s in enumerate(r["strings"])}
    return np.array([pos[s] for s in prep["answers"]], np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    logf = (P5.OUT / "rules_eval.log").open("w", encoding="utf-8")

    def log(m):
        logf.write(f"[{time.time() - t0:6.0f}s] {m}\n"); logf.flush()

    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
    dev, fold_of = P4.split_info(pack)
    meta = json.loads((P5.MODELS / "meta.json").read_text(encoding="utf-8"))
    cols = [P5.FEATURES.index(f) for f in meta["features"]]
    prompts = rule_prompts(pack, dev)
    if a.limit:
        prompts = prompts[:a.limit]
    log(f"dev rule prompts: {len(prompts)} of {len(dev)}")
    tmaps = PE.raw_tier_maps(pack, prompts)
    res = []
    for f in range(5):
        ps = [p for p in prompts if fold_of[p] == f]
        if not ps:
            continue
        fh = P5.Hist5(pack, tiers, f, a.threads)
        accept = lgb.Booster(model_file=str(P4.MODELS / f"accept_f{f}.txt"))
        model = lgb.Booster(model_file=str(P5.MODELS / f"multi5_hardera_{f}.txt"))
        for p in ps:
            ex = fh.excluded(p)
            pool = fh.pool_top(pemb[[p]], K.N_POOL, [fh.exclusive(ex)])[0]
            g = fh.generate(pemb, pemb[p].copy(), ex, pool)
            text = pack["texts"][p]
            row = dict(p=int(p), fold=f, literal=bool(PR.RuleSet.parse(text).literal),
                       soft=bool(PR.RuleSet.parse(text).soft), p2=bool(R2.parse(text)))
            for name, rf in (("old", False), ("new", True)):
                r = RF.score(fh, g, ex, accept, model, cols, text, max(TRIES), a.threads, rf)
                t = np.array([tmaps[p].get(int(n), -1) for n in r["norms"]], np.int8)
                for T in TRIES:
                    row[f"{name}_{T}"] = P3.walk(t, seq_for(r, T), T)
                row[f"{name}_ad16"] = adaptive_outcome(r, t, pack, emb, 16)
                row[f"{name}_npass"] = int(r["n_pass"])
                row[f"{name}_first_ok"] = bool(r["ok"][r["seq"][0]]) if r["seq"] else None
            res.append(row)
        log(f"fold {f}: {len(ps)} prompts done")
        del fh
    summary = summarise(res)
    (P5.OUT / "rules_eval.json").write_text(json.dumps(dict(summary=summary, rows=res), indent=1, default=lambda o: o.item()), encoding="utf-8")
    for k, v in summary.items():
        log(f"{k}: {v}")
    log("saved")


def summarise(res: list[dict]) -> dict:
    out = {}
    groups = {"all rule prompts": lambda r: True, "literal (hard) rule": lambda r: r["literal"],
              "sound rule only": lambda r: r["soft"] and not r["literal"]}
    for gname, sel in groups.items():
        rs = [r for r in res if sel(r)]
        if not rs:
            continue
        d = {"n": len(rs)}
        for key in [f"{T}" for T in TRIES] + ["ad16"]:
            po = np.array([P3.points(r[f"old_{key}"]) if r[f"old_{key}"] >= 0 else 0 for r in rs], float)
            pn = np.array([P3.points(r[f"new_{key}"]) if r[f"new_{key}"] >= 0 else 0 for r in rs], float)
            ao = np.mean([r[f"old_{key}"] >= 0 for r in rs])
            an = np.mean([r[f"new_{key}"] >= 0 for r in rs])
            diff = pn - po
            d[key] = dict(old_points=round(po.mean(), 2), new_points=round(pn.mean(), 2),
                          diff=round(diff.mean(), 2), se=round(diff.std(ddof=1) / np.sqrt(len(rs)), 2) if len(rs) > 1
                          else None, old_acc=round(float(ao), 3), new_acc=round(float(an), 3),
                          changed=int((po != pn).sum()))
        d["first_guess_fails_rule_old"] = int(sum(r["old_first_ok"] is False for r in rs))
        d["first_guess_fails_rule_new"] = int(sum(r["new_first_ok"] is False for r in rs))
        out[gname] = d
    return out


if __name__ == "__main__":
    main()
