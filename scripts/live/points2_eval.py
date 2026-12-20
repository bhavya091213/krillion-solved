"""Fold-honest ablation of the points2 ideas on the same 300 evaluation prompts as points_eval.py.

Inputs: data/live/points/{train,eval}.npz and oof_flat.npy (the current policy), data/live/points2/oof_*.npy
(points2_fit.py). Every per-candidate number comes from a model that did not see the prompt's fold; the
few scalars chosen here (correlation strength c, calibration maps, on-topic model) are cross-fitted: the
value used on fold j's prompts is chosen / fitted on the other folds' evaluation prompts only.

Per policy: points per round at 1 / 3 / 6 tries, tier shares at 6 tries, share with nothing accepted, and
the paired per-prompt difference against the current policy (flat, DP points) with a 95% interval.

    python scripts/live/points2_eval.py      -> data/live/points2/ablation.json (+ printed table)
"""

from __future__ import annotations

import json
import time

import numpy as np

import history as H
import points_data as PD
import points_eval as PE
import points2_model as P2
import points2_rules as R
import score_policy as SP

OUT = PD.OUT.parent / "points2"
TRIES = (1, 3, 6)
UG = SP.group_utility(SP.UTILITIES["points"])
C_GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
RULE_FACTOR = 0.02


def dp(a: np.ndarray, e: np.ndarray, n: int, a_surv: np.ndarray | None = None, prefilter: int = 400,
       banned: set | None = None) -> list[int]:
    """Best ordered n-sequence under sum_i prod_{j<i}(1 - s_j) e_i, s = a_surv (default a)."""
    s = a if a_surv is None else a_surv
    cand = np.argsort(-e, kind="stable")[:prefilter]
    cand = cand[s[cand] > 0]
    if banned:
        cand = np.array([c for c in cand.tolist() if c not in banned], np.int64)
    cand = cand[np.argsort(e[cand] / s[cand], kind="stable")]
    best, seq = [0.0] + [-np.inf] * n, [[] for _ in range(n + 1)]
    for i in cand.tolist():
        for k in range(n, 0, -1):
            if best[k - 1] == -np.inf:
                continue
            val = e[i] + (1 - s[i]) * best[k - 1]
            if val > best[k]:
                best[k], seq[k] = val, [i] + seq[k - 1]
    return seq[max(range(n + 1), key=lambda j: best[j])]


class Ctx:
    """Evaluation data, prompt slices, rule masks and the per-variant (a, e) arrays."""

    def __init__(self):
        self.pack = H.load()
        ev = dict(np.load(PD.OUT / "eval.npz"))
        self.ev, self.ptr, self.prompts = ev, ev["ptr"], ev["p"].tolist()
        self.fold = ev["fold"]
        self.tmaps = PE.raw_tier_maps(self.pack, self.prompts)
        self.flat = np.load(PD.OUT / "oof_flat.npy")
        tr = np.load(PD.OUT / "train.npz")
        self.ytr, self.wtr = tr["y"], tr["w"]
        self.oof = {p.stem[4:]: np.load(p) for p in OUT.glob("oof_*.npy")}
        self.rule_ok = self._rules()
        self.emb = None

    def _rules(self) -> np.ndarray:
        ok = np.ones(len(self.ev["y"]), bool)
        self.rule_prompts = []
        for i, p in enumerate(self.prompts):
            rules = R.parse(self.pack["texts"][p])
            if not rules:
                continue
            self.rule_prompts.append(i)
            a, b = self.ptr[i], self.ptr[i + 1]
            sid = self.pack["rep"][self.ev["norms"][a:b]].tolist()
            ok[a:b] = [R.check(rules, self.pack["strings"][s]) for s in sid]
        return ok

    def norm_emb(self, norms: np.ndarray) -> np.ndarray:
        import candidates as C
        import torch
        E = C.pool_matrix(self.pack)
        v = E.index_select(0, torch.from_numpy(norms.astype(np.int64)).to(C.device())).float()
        return torch.nn.functional.normalize(v, dim=1).cpu().numpy()


def ae_variants(c: Ctx) -> dict:
    """name -> (a, e) per eval row; e in each variant's own utility units."""
    P, o = c.flat, c.oof
    a_flat = P[:, 1:].sum(1)
    out = {"base": (a_flat, P @ UG), "shift_u1": (a_flat, P @ P2.U1), "shift_u2": (a_flat, P @ P2.U2),
           "shift_kheavy": (a_flat, P @ SP.group_utility(SP.UTILITIES["kheavy"]))}
    if "bin_acc" in o:
        a = o["bin_acc"]
        for u in ("xent_u1", "xent_u2"):
            if u in o:
                out[u] = (a, np.minimum(o[u], a * (1.0 if u == "xent_u1" else 0.85)))
        if "bin_deep" in o:
            d = np.minimum(o["bin_deep"], a)
            lo = P2.group_mix(c.ytr, c.wtr, [1, 2], UG)
            hi = P2.group_mix(c.ytr, c.wtr, [3, 4], UG)
            out["bin_acc+deep"] = (a, (a - d) * lo + d * hi)
    for name, merged in (("m4_rc", [[1, 2], [3], [4]]), ("m4_kd", [[1], [2], [3, 4]])):
        if name in o:
            v = np.array([0.0] + [P2.group_mix(c.ytr, c.wtr, g, UG) for g in merged])
            out[name] = (o[name][:, 1:].sum(1), o[name] @ v)
    if "multi5_w" in o:
        out["multi5_w"] = (o["multi5_w"][:, 1:].sum(1), o["multi5_w"] @ UG)
    return out


def calibrated(c: Ctx, a: np.ndarray, e: np.ndarray):
    """Isotonic map of P(accepted), cross-fitted by fold; e rescaled by the same factor."""
    from sklearn.isotonic import IsotonicRegression
    rf = np.repeat(c.fold, np.diff(c.ptr))
    y = c.ev["y"] > 0
    a2 = a.copy()
    rng = np.random.default_rng(0)
    for j in range(5):
        tr = np.flatnonzero(rf != j)
        tr = rng.choice(tr, min(len(tr), 400_000), replace=False)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-5, y_max=0.999).fit(a[tr], y[tr])
        a2[rf == j] = iso.predict(a[rf == j])
    return a2, e * a2 / np.maximum(a, 1e-9)


def on_topic(c: Ctx, a: np.ndarray) -> np.ndarray:
    """Per-prompt P(candidates on topic) = P(any of the top 100 by a is accepted), cross-fitted logistic."""
    from sklearn.linear_model import LogisticRegression
    feats, target = [], []
    for i in range(len(c.prompts)):
        s = slice(c.ptr[i], c.ptr[i + 1])
        top = np.sort(a[s])[::-1][:100]
        X = c.ev["X"][c.ptr[i]]
        feats.append([np.log(top.sum() + 1e-6), np.log(top[0] + 1e-6), X[24], X[25], X[26], X[27]])
        o = np.argsort(-a[s])[:100]
        target.append(bool((c.ev["y"][s][o] > 0).any()))
    F, T = np.array(feats), np.array(target)
    pi = np.zeros(len(T))
    for j in range(5):
        m = c.fold != j
        pi[~m] = LogisticRegression(max_iter=1000).fit(F[m], T[m]).predict_proba(F[~m])[:, 1]
    return np.clip(pi, 0.05, 1.0)


def run(c: Ctx, a: np.ndarray, e: np.ndarray, rules=False, surv_scale=None, fallback=0, div=None,
        fb_min: int = 1) -> dict:
    """Simulate; surv_scale: per-prompt factor on a in the survival term. Returns tiers per tries."""
    if rules:
        f = np.where(c.rule_ok, 1.0, RULE_FACTOR)
        a, e = a * f, e * f
    tiers = {t: np.full(len(c.prompts), -1) for t in TRIES}
    for i, p in enumerate(c.prompts):
        lo, hi = c.ptr[i], c.ptr[i + 1]
        ai, ei = a[lo:hi], e[lo:hi]
        si = None if surv_scale is None else np.minimum(ai * surv_scale[i], 0.99)
        norms = c.ev["norms"][lo:hi]
        for t in TRIES:
            k = min(fallback, t - 1) if t >= fb_min else 0
            seq = dp(ai, ei, t - k, si)
            if div is not None and len(seq) > 1:
                seq = diversify(c, ai, ei, t - k, si, seq, norms, div)
            if k:
                extra = [j for j in np.argsort(-ai, kind="stable")[:t + k].tolist() if j not in seq][:k]
                seq = seq + extra
            tiers[t][i] = PE.walk(norms, seq, c.tmaps[p], t)
    return tiers


def diversify(c, ai, ei, n, si, seq, norms, tau):
    banned = set()
    for _ in range(n):
        V = c.norm_emb(norms[seq])
        S = np.triu(V @ V.T, 1)
        if S.max() <= tau:
            return seq
        _, j = np.unravel_index(np.argmax(S), S.shape)
        banned.add(seq[j])  # the later (lower value-if-accepted) of the closest pair
        seq = dp(ai, ei, n, si, banned=banned)
    return seq


def summarise(tiers: dict, base: dict | None, idx=None) -> dict:
    pts = {t: np.where(v >= 0, PE.POINTS[np.clip(v, 0, 5)], 0).astype(float) for t, v in tiers.items()}
    idx = np.arange(len(pts[6])) if idx is None else np.asarray(idx)
    t6 = tiers[6][idx]
    r = {f"pts{t}": float(pts[t][idx].mean()) for t in TRIES}
    r |= dict(K=float(np.mean(t6 == 5)), deep=float(np.mean(t6 == 4)), rare=float(np.mean(t6 == 3)),
              common=float(np.mean((t6 >= 0) & (t6 <= 2))), none=float(np.mean(t6 < 0)), n=int(len(idx)))
    if base is not None:
        for t in (3, 6):
            bp = np.where(base[t] >= 0, PE.POINTS[np.clip(base[t], 0, 5)], 0)
            d = pts[t][idx] - bp[idx]
            r[f"d{t}"] = float(d.mean())
            r[f"ci{t}"] = float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))
    return r


def crossfit_c(c: Ctx, runs: dict) -> tuple[dict, list]:
    """Pick c per fold on the other folds' prompts (6 tries); stitch the chosen runs."""
    pts6 = {k: np.where(v[6] >= 0, PE.POINTS[np.clip(v[6], 0, 5)], 0) for k, v in runs.items()}
    out = {t: np.full(len(c.prompts), -1) for t in TRIES}
    chosen = []
    for j in range(5):
        m = c.fold != j
        k = max(runs, key=lambda key: pts6[key][m].mean())
        chosen.append(k)
        for t in TRIES:
            out[t][~m] = runs[k][t][~m]
    return out, chosen


def line(name: str, r: dict) -> str:
    d = f" | d6 {r['d6']:+5.1f} +-{r['ci6']:4.1f}  d3 {r['d3']:+5.1f}" if "d6" in r else ""
    return (f"{name:28s} {r['pts1']:5.1f} {r['pts3']:5.1f} {r['pts6']:5.1f} | K {100 * r['K']:4.1f} deep "
            f"{100 * r['deep']:4.1f} rare {100 * r['rare']:4.1f} com {100 * r['common']:4.1f} none "
            f"{100 * r['none']:4.1f}{d}")


def main(final: dict | None = None) -> None:
    t0 = time.time()
    c = Ctx()
    V = ae_variants(c)
    res, runs = {}, {}

    def add(name, tiers):
        runs[name] = tiers
        res[name] = summarise(tiers, runs.get("base"))
        print(line(name, res[name]), f"({time.time() - t0:.0f}s)", flush=True)

    print(f"{len(c.prompts)} prompts; {len(c.rule_prompts)} carry a parsed rule; "
          f"{(~c.rule_ok).sum()} candidate rows fail one")
    for name, (a, e) in V.items():
        add(name, run(c, a, e))
    a, e = V["base"]
    add("calibrated (isotonic)", run(c, *calibrated(c, a, e)))
    add("rules", run(c, a, e, rules=True))
    for k in (1, 2):
        add(f"fallback last {k}", run(c, a, e, fallback=k))
    add("fallback last 1 (6+ tries)", run(c, a, e, fallback=1, fb_min=6))
    cr = {cc: run(c, a, e, surv_scale=np.full(len(c.prompts), cc)) for cc in C_GRID}
    for cc in (2.0, 4.0):
        add(f"corr c={cc:g}", cr[cc])
    stitched, chosen = crossfit_c(c, {f"c={k:g}": v for k, v in cr.items()})
    add("corr c cross-fit", stitched)
    res["corr c cross-fit"]["chosen"] = chosen
    pi = on_topic(c, a)
    add("corr on-topic pi", run(c, a, e, surv_scale=1 / pi))
    for tau in (0.8, 0.9):
        add(f"diversify cos>{tau}", run(c, a, e, div=tau))
    rp = c.rule_prompts
    res["rules (rule prompts only)"] = summarise(runs["rules"], runs["base"], rp)
    res["base (rule prompts only)"] = summarise(runs["base"], None, rp)
    print(line("base, rule prompts", res["base (rule prompts only)"]))
    print(line("rules, rule prompts", res["rules (rule prompts only)"]))
    for name, cfg in (final or {}).items():
        aa, ee = V[cfg["ae"]]
        if cfg.get("calibrate"):
            aa, ee = calibrated(c, aa, ee)
        sc = None
        if cfg.get("c"):
            sc = np.full(len(c.prompts), cfg["c"])
        add(name, run(c, aa, ee, rules=cfg.get("rules", False), surv_scale=sc,
                      fallback=cfg.get("fallback", 0), div=cfg.get("div"), fb_min=cfg.get("fb_min", 1)))
    (OUT / "ablation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import sys
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else None)
