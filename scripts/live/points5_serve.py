"""points5 serving: train the chosen configuration on DEV prompts only, and a self-contained scoring entry point.

Training (history = every dev prompt; each training prompt sees history minus itself and its identical-text twins;
its candidates are capped by points4 accept_f<j>, j = its own fold, a model that never saw it; rows from
points5_build.py split `serve`):
    python scripts/live/points5_serve.py train <variant> [--cal] [--adaptive-root DIR]
      -> data/models/points5/{accept_serve.txt, multi5_serve.txt, calib.json, upd_all.txt, meta.json}
    python scripts/live/points5_serve.py train <variant> --history all      (after points5_build.py serve_all)
      -> data/models/points5_all/ (history = every prompt's answer list, training rows dev only; accept models
         from points5_build.py; upd_all.txt copied from data/models/points5/ unless --adaptive-root is given)
Scoring (no game is played; the prompt text is embedded with the project's own encoder):
    from points5_serve import Scorer
    s = Scorer(history="all"); st = s.score("Name a ...", tries=16)   # st["guesses"]: ordered strings
    g = s.next_guess(st); s.reject(st, g)                    # adaptive: learned update after each rejection
    python scripts/live/points5_serve.py smoke
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import lightgbm as lgb
import numpy as np

import config as K
import history as H
import points_features as PF
import points4_hist as P4
import points5_build as B5
import points5_calib as CAL
import points5_fit as FIT
import points5_hist as P5
import points5_adaptive_play as AP5
import points5_rulefirst as RF

UPTS = np.array([0.0, 26.1, 60.0, 85.0, 100.0])


def iso_to_json(m) -> dict:
    return dict(x=m.X_thresholds_.tolist(), y=m.y_thresholds_.tolist())


class _Iso:
    def __init__(self, d):
        self.x, self.y = np.array(d["x"]), np.array(d["y"])

    def predict(self, v):
        return np.interp(np.asarray(v, np.float64), self.x, self.y)


HISTORY_DIRS = {"dev": P5.MODELS, "all": P5.MODELS_ALL}
KIND_DIRS = {"dev": P5.MODELS.parent / "points5_kind", "all": P5.MODELS.parent / "points5_kind_all"}


def kind_default() -> bool:
    """The kind option (points5_kind_serve.py) is OFF unless KRILLION_KIND=1 is set."""
    import os
    return os.environ.get("KRILLION_KIND", "0").strip() == "1"
HISTORY_SPLIT = {"dev": None, "all": "all"}
HISTORY_TEXT = {
    "dev": "all 1,274 dev prompts (no locked-test, no extras); each training prompt saw history minus itself and "
           "its identical-text twins (neighbours k=40, pool 20,000 history norms, candidates, log_np, tier "
           "counts, nb_*). Serving must use the same history: Hist5(pack, tiers, None).",
    "all": "every prompt's answer list (1,274 dev + 312 locked test + 38 extras) as HISTORY only: neighbours, pool, "
           "candidates, log_np, nb_* provenance; tier counts and nb_common..nb_mean_group from labelled (dev) "
           "prompts only. Training rows and labels: dev prompts only, each seeing history minus itself and its "
           "identical-text twins. No locked-test prompt is a training row or an evaluation prompt. Serving must "
           "use the same history: Hist5(pack, tiers, 'all').",
}
HISTORY_CAP = {
    "dev": "training: points4 accept_f<j> for a prompt of fold j (never saw it); serving: accept_serve.txt "
           "(700 dev prompts, same recipe)",
    "all": "training: all-history accept_f<j> (points5_build.train_accept_folds, dev prompts outside fold j, "
           "never saw it); serving: accept_serve.txt (700 dev prompts, all history)",
}


def train(variant: str, cal: bool, adaptive_root: str | None, threads: int, history: str = "dev") -> None:
    models = HISTORY_DIRS[history]
    rows_name = "serve" if history == "dev" else "serve_all"
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    _, fold_of = P4.split_info(pack)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    if history == "dev":
        fh = P5.Hist5(pack, tiers, None, threads)
        B5.train_accept(fh, pemb, "serve", threads, log)
    elif not (models / "accept_serve.txt").exists():
        raise SystemExit(f"{models / 'accept_serve.txt'} missing: run points5_build.py serve_all first")
    d = np.load(P5.OUT / f"rows_{rows_name}.npz")
    tr = {k[3:]: d[k] for k in d.files if k.startswith("tr_")}
    hard = FIT.hard_mask(rows_name, tr, fold_of, threads, log) if FIT.spec(variant)[1] == "hard" else None
    cols, sel, w = FIT.train_rows(variant, tr, hard, pack)
    m = FIT.fit(tr["X"][sel][:, cols].astype(np.float32), tr["y"][sel], w[sel], threads)
    m.save_model(str(models / "multi5_serve.txt"))
    log(f"tier model: {int(sel.sum())} rows, {len(np.unique(tr['p']))} prompts")
    calib = None
    if cal:
        o = dict(np.load(P5.OUT / f"oof_{variant}.npz"))
        m1, m2, lo = CAL.fit_maps(o, CAL.top_rows(o, np.ones(len(o["p"]), bool)))
        calib = dict(acc=iso_to_json(m1), deep_share=iso_to_json(m2), lo=lo)
        (models / "calib.json").write_text(json.dumps(calib), encoding="utf-8")
    if adaptive_root:
        shutil.copy(f"{adaptive_root}/points3/adaptive/upd_all.txt", models / "upd_all.txt")
    elif history != "dev" and (P5.MODELS / "upd_all.txt").exists():  # the dev pack's learned update
        shutil.copy(P5.MODELS / "upd_all.txt", models / "upd_all.txt")
    has_upd = bool(adaptive_root) or (history != "dev" and (models / "upd_all.txt").exists())
    meta = dict(
        variant=variant, features=[P5.FEATURES[c] for c in cols], rows=FIT.spec(variant)[1],
        era_weights=FIT.spec(variant)[2], n_train_prompts=int(len(np.unique(tr["p"]))),
        history=HISTORY_TEXT[history], history_set=history, cap=HISTORY_CAP[history],
        calibration=("out-of-fold isotonic on the top-200 rows per prompt: P(acc) and deep+ share; constant ratio "
                     "below the fitted P(acc) range" if cal else None),
        adaptive=(("learned update model upd_all.txt (points3_adaptive_core.make_learned)" +
                   ("" if history == "dev" or adaptive_root else "; copied from the dev pack: trained on "
                    "dev-history adaptive runs of the hardera variant, not refitted on all-history rows"))
                  if has_upd else None),
        policy="points2: DP on points utility, rule factor x0.02, 1 safe last try")
    (models / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("saved")


class Scorer:
    """history: 'dev' (data/models/points5, dev-only history) or 'all' (data/models/points5_all, every prompt's
    answer list as history). rulefirst: the points3 rule-first cull (points5_rulefirst.py); False = the old path.
    encoder: 'cpu' (default) or 'auto' (embed.load_encoder: DirectML when available, as the other policies).
    kind: serve the kind-feature packs data/models/points5_kind[_all] (points5_kind_serve.py); None = KRILLION_KIND=1
    in the environment, else off (the default path is unchanged)."""

    def __init__(self, threads: int = 5, history: str = "dev", rulefirst: bool = True, encoder: str = "cpu",
                 kind: bool | None = None):
        if history not in HISTORY_DIRS:
            raise ValueError(f"history must be one of {sorted(HISTORY_DIRS)}, got {history!r}")
        self.kind = kind_default() if kind is None else bool(kind)
        models = (KIND_DIRS if self.kind else HISTORY_DIRS)[history]
        self.history, self.models, self.rulefirst, self.encoder_kind = history, models, rulefirst, encoder
        self.pack = H.load()
        self.tiers = PF.load_tiers(self.pack)
        self.pemb = np.load(K.DATA / "emb_prompts.npy")
        self.meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
        if self.meta.get("history_set", "dev") != history:
            raise ValueError(f"{models / 'meta.json'} is for history {self.meta.get('history_set', 'dev')!r}")
        self.cols = [P5.FEATURES.index(f) for f in self.meta["features"] if not (self.kind and f.startswith("kind_"))]
        self.fh = P5.Hist5(self.pack, self.tiers, HISTORY_SPLIT[history], threads)
        self.accept = lgb.Booster(model_file=str(models / "accept_serve.txt"))
        self.model = lgb.Booster(model_file=str(models / "multi5_serve.txt"))
        cp = models / "calib.json"
        c = json.loads(cp.read_text(encoding="utf-8")) if self.meta.get("calibration") and cp.exists() else None
        if c:
            raise NotImplementedError("calibrated points5 models are not served (calibration was not chosen)")
        self.has_upd = (models / "upd_all.txt").exists()
        self.threads, self.encoder = threads, None
        self.emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")
        self.qkind = None
        if self.kind:
            import points5_kind_serve as KS
            self.qkind = KS.QueryKind(self.pack, self.meta, self.embed, self.emb)

    def embed(self, text: str) -> np.ndarray:
        if self.encoder is None:
            from embed import PROMPT_MAX_TOKENS, encode
            if self.encoder_kind == "auto":  # the project's encoder as the other policies load it (DirectML first)
                from embed import load_encoder
                self.encoder = (load_encoder(), encode, PROMPT_MAX_TOKENS)
            else:  # forced onto the CPU
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from tokenizers import Tokenizer
                from embed import MODEL_FILE, MODEL_REPO
                sess = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE),
                                            providers=["CPUExecutionProvider"])
                tok = Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))
                self.encoder = ((sess, tok), encode, PROMPT_MAX_TOKENS)
        (session, tok), encode, max_tokens = self.encoder
        out = np.empty((1, self.pemb.shape[1]), np.float32)
        encode(session, tok, [text], max_tokens, out)
        return out[0]

    def warm(self) -> None:
        """Load the history pool (the slow first step) before timing anything."""
        self.fh._pool()

    def score(self, text: str, tries: int = 16, top: int = 0) -> dict:
        """Fixed order (guesses), its tier probabilities and the adaptive round data (points5_adaptive_play)."""
        fh = self.fh
        q = self.embed(text)
        pool = fh.pool_top(q[None], K.N_POOL, [np.zeros(0, np.int64)])[0]
        g = fh.generate(self.pemb, q, [], pool)
        if self.qkind is None:
            r = RF.score(fh, g, [], self.accept, self.model, self.cols, text, tries, self.threads, self.rulefirst)
        else:
            r = RF.score(fh, g, [], self.accept, self.model, self.cols, text, tries, self.threads, self.rulefirst,
                         extra=self.qkind.for_text(text))
        seq = list(r["seq"])
        e = r["Q"] @ RF.UPTS
        if r["keep"] is not None:
            e = np.where(r["keep"], e, -np.inf)
        extra = [j for j in np.argsort(-e, kind="stable")[:top + tries].tolist() if j not in set(seq)]
        order = (seq + extra)[:max(top, len(seq))]
        prep = RF.adaptive_prep(r, self.pack, self.emb, tries, self.history,
                                "learned" if self.has_upd else "fixed")
        return dict(text=text, tries=tries, guesses=[r["strings"][i] for i in seq], P=r["Q"][seq].tolist(),
                    order=order, answers=r["strings"], Q=r["Q"], ok=r["ok"], rules=r["rules"], n_pass=r["n_pass"],
                    n_candidates=len(r["strings"]), adaptive=prep)

    def next_guess(self, st: dict) -> str | None:
        """Next guess under the learned update (the stored fixed order when no update model is saved). Repeated
        calls without reject() return the same pending guess."""
        s = st.get("state")
        if s is None:
            s = st["state"] = AP5.start_from(st["adaptive"])
        if s["last"] is not None and not st.pop("_rejected", False):
            return None if s["done"] else s["answers"][s["last"]]
        return AP5.next_guess(s, None if s["last"] is None else "rejected")

    def reject(self, st: dict, guess: str) -> None:
        s = st["state"]
        if s["last"] is None or s["answers"][s["last"]] != guess:
            raise ValueError(f"{guess!r} is not the pending guess")
        st["_rejected"] = True


def smoke() -> None:
    s = Scorer()
    for text in ("Name a type of cheese that comes from Spain", "Name a word that rhymes with light",
                 "Name a famous lighthouse"):
        t = time.time()
        st = s.score(text)
        seq = [s.next_guess(st)]
        s.reject(st, seq[0])
        seq.append(s.next_guess(st))
        print(f"{text!r} {time.time() - t:.1f}s: first 8 {st['guesses'][:8]} | adaptive after one rejection: {seq}")


def main() -> None:
    if sys.argv[1] == "smoke":
        smoke()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("variant")
    ap.add_argument("--cal", action="store_true")
    ap.add_argument("--adaptive-root")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--history", choices=sorted(HISTORY_DIRS), default="dev",
                    help="dev (default, data/models/points5) or all (data/models/points5_all, needs serve_all rows)")
    a = ap.parse_args()
    train(a.variant, a.cal, a.adaptive_root, a.threads, a.history)


if __name__ == "__main__":
    main()
