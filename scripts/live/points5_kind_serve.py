"""Serving the kind features (points5_kind.py) behind an option that is OFF by default.

    python scripts/live/points5_kind_serve.py rows dev|all [--mode base|gen|soft|gs]
      -> data/live/points5/kind[_<mode>]_serve[_all].npz  (tr_K for rows_serve[_all].npz, same history as the pack)
    python scripts/live/points5_kind_serve.py train dev|all [--mode ...] [--threads 5]
      -> data/models/points5_kind/ (dev) or points5_kind_all/ (all): multi5_serve.txt (hardera recipe + 5 kind
         columns), meta.json (features = 34 + kind, kind_mode, kind_cal); accept_serve.txt and upd_all.txt copied
         from data/models/points5[_all]/ (left untouched).

At serve time (`Scorer(kind=True)` or KRILLION_KIND=1, see points5_serve.py) `QueryKind` computes the same five
columns for a typed prompt: head phrase / noun from the text (points5_kind.heads), head embedding with the Scorer's
encoder, source neighbours = the 40 history neighbours generation already found.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np

import history as H
import points4_hist as P4
import points5_fit as FIT
import points5_hist as P5
import points5_kind as KD

DIRS = {"dev": P5.MODELS.parent / "points5_kind", "all": P5.MODELS.parent / "points5_kind_all"}
BASE_DIRS = {"dev": P5.MODELS, "all": P5.MODELS_ALL}
SPLIT = {"dev": None, "all": "all"}
ROWS = {"dev": "serve", "all": "serve_all"}


def kind_file(history: str, mode: str):
    return P5.OUT / f"kind{'' if mode == 'base' else '_' + mode}_{ROWS[history]}.npz"


def kind_columns(pack: dict, hd: dict, ans, nb, nbs, he_q: np.ndarray, noun_q: str, norms: np.ndarray,
                 generic=(), tau: float | None = None) -> np.ndarray:
    """The five kind columns for one query (mirrors KindFeat / KindFeat2 with the query's own head)."""
    nb = np.asarray(nb, np.int64)
    nbs = np.asarray(nbs, np.float32)
    n = len(norms)
    o = np.argsort(norms)
    sn = norms[o]
    M = np.zeros((n, len(nb)), bool)
    for r, q in enumerate(nb):
        qn = H.prompt_norms(pack, int(q))
        pos = np.searchsorted(sn, qn)
        ok = pos < n
        ok[ok] = sn[pos[ok]] == qn[ok]
        M[o[pos[ok]], r] = True
    he = hd["emb"]
    hc = (he[nb] @ he_q).astype(np.float32)
    gen = np.isin(hd["noun"][nb], list(generic)) if len(generic) else np.zeros(len(nb), bool)
    same = (hd["noun"][nb] == noun_q) & ~gen
    if tau is not None:
        same |= hc >= tau
    info = (~gen).astype(np.float32)
    has = M.any(1)
    best = np.where(M, hc[None, :], -np.inf).max(1) if len(nb) else np.full(n, -np.inf)
    w = M * nbs[None, :]
    wmean = (w @ hc) / np.maximum(w.sum(1), 1e-9)
    if len(generic):
        cnt = M.astype(np.float32) @ info
        share = np.where(cnt > 0, (M.astype(np.float32) @ (same * info)) / np.maximum(cnt, 1), np.nan)
    else:
        share = (M.astype(np.float32) @ same.astype(np.float32)) / np.maximum(M.sum(1), 1)
    ssim = np.where(M & same[None, :], nbs[None, :], 0.0).max(1) if len(nb) else np.zeros(n)
    if len(generic) and noun_q in set(generic):
        share, ssim = np.full(n, np.nan), np.full(n, np.nan)
    cand = np.asarray(ans[pack["rep"][norms]], np.float32) @ he_q
    nan = np.float32(np.nan)
    return np.column_stack([np.where(has, best, nan), np.where(has, wmean, nan), np.where(has, share, nan),
                            ssim, cand]).astype(np.float32)


class QueryKind:
    """Serve-time kind columns from the pack's meta (kind_mode, kind_cal)."""

    def __init__(self, pack: dict, meta: dict, embed_fn, ans):
        self.pack, self.embed, self.ans = pack, embed_fn, ans
        self.hd = KD.head_table(pack)
        cal = meta.get("kind_cal") or {}
        mode = meta.get("kind_mode", "base")
        self.generic = tuple(cal.get("generic", ())) if mode in ("gen", "gs") else ()
        self.tau = cal.get("tau") if mode in ("soft", "gs") else None

    def for_text(self, text: str):
        phrase, noun = KD.heads(text)
        he_q = self.embed(phrase).astype(np.float32)
        return lambda g2_norms, nb, nbs: kind_columns(self.pack, self.hd, self.ans, nb, nbs, he_q, noun,
                                                      np.asarray(g2_norms), self.generic, self.tau)


def build_rows(history: str, mode: str) -> None:
    import points_features as PF
    pack = H.load()
    tiers = PF.load_tiers(pack)
    hd = KD.head_table(pack)
    d = np.load(P5.OUT / f"rows_{ROWS[history]}.npz")
    if mode == "base":
        kf = KD.KindFeat(pack, tiers, SPLIT[history], KD.load_ans(), hd)
        cal = None
    else:
        import points5_kind2 as K2
        cal = K2.calibrate(pack, hd, d["tr_p"])
        kf = K2.KindFeat2(pack, tiers, SPLIT[history], KD.load_ans(), hd, mode, cal)
    t0 = time.time()
    np.savez(kind_file(history, mode), tr_K=KD.per_prompt(kf, d["tr_p"], d["tr_norms"]))
    if cal:
        kind_file(history, mode).with_suffix(".cal.json").write_text(json.dumps(cal, indent=1), "utf-8")
    print(f"kind rows {history} {mode}: {time.time() - t0:.0f}s, cal {cal}", flush=True)


def train(history: str, mode: str, threads: int) -> None:
    out, base = DIRS[history], BASE_DIRS[history]
    out.mkdir(parents=True, exist_ok=True)
    pack = H.load()
    _, fold_of = P4.split_info(pack)
    d = np.load(P5.OUT / f"rows_{ROWS[history]}.npz")
    kd = np.load(kind_file(history, mode))
    tr = {k[3:]: d[k] for k in ("tr_y", "tr_p", "tr_wr", "tr_top")}
    hard = np.load(P5.OUT / f"hard_{ROWS[history]}.npy")  # hardera's own hard rows (read only)
    cols, sel, w = FIT.train_rows("hardera", tr, hard, pack)
    assert cols == FIT.F34
    X = np.hstack([d["tr_X"][sel][:, :34].astype(np.float32), kd["tr_K"][sel]])
    m = FIT.fit(X, tr["y"][sel], w[sel], threads)
    m.save_model(str(out / "multi5_serve.txt"))
    for f in ("accept_serve.txt", "upd_all.txt"):
        shutil.copy(base / f, out / f)
    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    calp = kind_file(history, mode).with_suffix(".cal.json")
    meta.update(variant="hardera_kind" + ("" if mode == "base" else "_" + mode),
                features=[P5.FEATURES[c] for c in cols] + KD.KIND, kind_mode=mode,
                kind_cal=json.loads(calp.read_text("utf-8")) if calp.exists() else None,
                kind_note="tier model = hardera recipe + 5 kind columns (points5_kind.py); accept_serve.txt and "
                          "upd_all.txt copied unchanged from " + base.name)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved {out}: {int(sel.sum())} rows", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rows", "train"])
    ap.add_argument("history", choices=["dev", "all"])
    ap.add_argument("--mode", choices=["base", "gen", "soft", "gs"], default="base")
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    build_rows(a.history, a.mode) if a.cmd == "rows" else train(a.history, a.mode, a.threads)


if __name__ == "__main__":
    main()
