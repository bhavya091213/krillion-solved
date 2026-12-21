"""Kind features, two cheap fixes of the exact-head-noun test (ablations of points5_kind.py; same 5 columns).

  gen   GENERIC heads carry no kind information: a head noun is generic when, among the split's TRAINING prompts
        (>= 3 with that head), same-head prompt pairs share almost no answers (mean |A & B| / min(|A|, |B|) below
        the 25th percentile over such heads). Query head generic -> kind_same / kind_same_sim NaN; sources with a
        generic head are left out of the kind_same share.
  soft  a source is SAME kind when cos(head phrase embeddings) >= tau OR the head nouns are equal; tau = smallest
        grid value at which different-noun training pairs above tau share answers at least as much as the median
        non-generic head's same-noun pairs do (per-head mean overlap).
  gs    both.

Only prompt texts and the split's training-prompt answer lists (fold-honest history) are used.

    python scripts/live/points5_kind2.py gen|soft|gs 0 1 2 3 4 fwd  -> data/live/points5/kind_<mode>_<split>.npz
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

import history as H
import points5_hist as P5
import points5_kind as KD

MIN_N = 3
GEN_Q = 25
TAUS = np.round(np.arange(0.50, 0.96, 0.05), 2)


def _overlap(sets: list, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([len(sets[i] & sets[j]) / max(1, min(len(sets[i]), len(sets[j]))) for i, j in zip(a, b)])


def calibrate(pack: dict, hd: dict, tr_prompts: np.ndarray) -> dict:
    """Generic nouns and tau from the training prompts of one split (texts + history answer lists only)."""
    tp = np.unique(tr_prompts).astype(int)
    noun = hd["noun"][tp]
    sets = [set(H.prompt_norms(pack, int(p)).tolist()) for p in tp]
    a, b = np.triu_indices(len(tp), 1)
    same = noun[a] == noun[b]
    ov_same = _overlap(sets, a[same], b[same])
    per = {}
    for w in np.unique(noun[a[same]]):
        m = noun[a[same]] == w
        if (noun == w).sum() >= MIN_N:
            per[str(w)] = float(ov_same[m].mean())
    cut = float(np.percentile(list(per.values()), GEN_Q))
    generic = sorted(w for w, o in per.items() if o < cut)
    ref = float(np.median([o for w, o in per.items() if w not in generic]))  # typical non-generic head
    cos = np.einsum("ij,ij->i", hd["emb"][tp[a]], hd["emb"][tp[b]])
    tau = float(TAUS[-1])
    rng = np.random.default_rng(3)
    for t in TAUS:
        idx = np.flatnonzero((cos >= t) & ~same)
        if len(idx) > 20000:
            idx = rng.choice(idx, 20000, replace=False)
        if len(idx) and _overlap(sets, a[idx], b[idx]).mean() >= ref:
            tau = float(t)
            break
    return dict(generic=generic, cut=cut, tau=tau, ref_overlap=ref)


class KindFeat2(KD.KindFeat):
    def __init__(self, pack, tiers, split, ans_emb, heads_, mode: str, cal: dict):
        super().__init__(pack, tiers, split, ans_emb, heads_)
        self.mode, self.cal = mode, cal
        self.gen = np.isin(heads_["noun"], cal["generic"]) if mode in ("gen", "gs") else np.zeros(len(heads_["noun"]), bool)

    def __call__(self, p: int, norms: np.ndarray) -> np.ndarray:
        out = super().__call__(p, norms)  # columns 0,1,4 unchanged; 2,3 recomputed
        nb, nbs = self.neighbours(p)
        nb = np.asarray(nb)
        if not len(nb):
            return out
        nbs = np.asarray(nbs, np.float32)
        M = self._membership(nb, norms)
        noun, he = self.hd["noun"], self.hd["emb"]
        same = (noun[nb] == noun[p]) & ~self.gen[nb]
        if self.mode in ("soft", "gs"):
            same |= (he[nb] @ he[p]) >= self.cal["tau"]
        info = ~self.gen[nb]
        cnt = M @ info.astype(np.float32)
        share = (M @ (same & info).astype(np.float32)) / np.maximum(cnt, 1)
        share = np.where(cnt > 0, share, np.nan)
        ssim = np.where((M > 0) & same[None, :], nbs[None, :], 0.0).max(1)
        if self.gen[p]:
            share[:], ssim = np.nan, np.full(len(norms), np.nan)
        out[:, 2] = np.where(np.isfinite(out[:, 0]), share, np.nan)
        out[:, 3] = ssim
        return out

    def _membership(self, nb: np.ndarray, norms: np.ndarray) -> np.ndarray:
        n = len(norms)
        o = np.argsort(norms)
        sn = norms[o]
        M = np.zeros((n, len(nb)), np.float32)
        for r, q in enumerate(nb):
            qn = H.prompt_norms(self.pack, int(q))
            pos = np.searchsorted(sn, qn)
            ok = pos < n
            ok[ok] = sn[pos[ok]] == qn[ok]
            M[o[pos[ok]], r] = 1.0
        return M


def main() -> None:
    mode = sys.argv[1]
    assert mode in ("gen", "soft", "gs")
    pack = H.load()
    import points_features as PF
    tiers = PF.load_tiers(pack)
    hd = KD.head_table(pack)
    ans = KD.load_ans()
    t0 = time.time()
    for s in sys.argv[2:]:
        split = s if s == "fwd" else int(s)
        d = np.load(P5.OUT / f"rows_{s}.npz")
        cal = calibrate(pack, hd, d["tr_p"])
        print(f"[{time.time() - t0:5.0f}s] {mode} {s}: tau {cal['tau']} generic ({len(cal['generic'])}) "
              f"{cal['generic']}", flush=True)
        kf = KindFeat2(pack, tiers, split, ans, hd, mode, cal)
        out = dict(tr_K=KD.per_prompt(kf, d["tr_p"], d["tr_norms"]))
        ev_p = np.repeat(d["ev_p"], np.diff(d["ev_ptr"]))
        out["ev_K"] = KD.per_prompt(kf, ev_p, d["ev_norms"])
        np.savez(P5.OUT / f"kind_{mode}_{s}.npz", **out)
        (P5.OUT / f"kind_{mode}_{s}_cal.json").write_text(json.dumps(cal, indent=1), "utf-8")
        print(f"[{time.time() - t0:5.0f}s] saved kind_{mode}_{s}", flush=True)


if __name__ == "__main__":
    main()
