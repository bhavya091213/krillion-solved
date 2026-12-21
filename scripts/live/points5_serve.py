"""points5 serving: train the chosen configuration on DEV prompts only, and a self-contained scoring entry point.

Training (history = every dev prompt; each training prompt sees history minus itself and its identical-text twins;
its candidates are capped by points4 accept_f<j>, j = its own fold, a model that never saw it; rows from
points5_build.py split `serve`):
    python scripts/live/points5_serve.py train <variant> [--cal] [--adaptive-root DIR]
      -> data/models/points5/{accept_serve.txt, multi5_serve.txt, calib.json, upd_all.txt, meta.json}
Scoring (no game is played; the prompt text is embedded with the project's own encoder):
    from points5_serve import Scorer
    s = Scorer(); st = s.score("Name a ...", tries=16)      # st["guesses"]: ordered strings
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
import points2_rules as R
import points3_core as P3
import points3_adaptive_core as AC
import points3_adaptive_data as AD
import points4_hist as P4
import points5_build as B5
import points5_calib as CAL
import points5_fit as FIT
import points5_hist as P5

UPTS = np.array([0.0, 26.1, 60.0, 85.0, 100.0])


def iso_to_json(m) -> dict:
    return dict(x=m.X_thresholds_.tolist(), y=m.y_thresholds_.tolist())


class _Iso:
    def __init__(self, d):
        self.x, self.y = np.array(d["x"]), np.array(d["y"])

    def predict(self, v):
        return np.interp(np.asarray(v, np.float64), self.x, self.y)


def train(variant: str, cal: bool, adaptive_root: str | None, threads: int) -> None:
    pack = H.load()
    tiers = PF.load_tiers(pack)
    pemb = np.load(K.DATA / "emb_prompts.npy")
    _, fold_of = P4.split_info(pack)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    fh = P5.Hist5(pack, tiers, None, threads)
    B5.train_accept(fh, pemb, "serve", threads, log)
    d = np.load(P5.OUT / "rows_serve.npz")
    tr = {k[3:]: d[k] for k in d.files if k.startswith("tr_")}
    hard = FIT.hard_mask("serve", tr, fold_of, threads, log) if FIT.spec(variant)[1] == "hard" else None
    cols, sel, w = FIT.train_rows(variant, tr, hard, pack)
    m = FIT.fit(tr["X"][sel][:, cols].astype(np.float32), tr["y"][sel], w[sel], threads)
    m.save_model(str(P5.MODELS / "multi5_serve.txt"))
    log(f"tier model: {int(sel.sum())} rows, {len(np.unique(tr['p']))} prompts")
    calib = None
    if cal:
        o = dict(np.load(P5.OUT / f"oof_{variant}.npz"))
        m1, m2, lo = CAL.fit_maps(o, CAL.top_rows(o, np.ones(len(o["p"]), bool)))
        calib = dict(acc=iso_to_json(m1), deep_share=iso_to_json(m2), lo=lo)
        (P5.MODELS / "calib.json").write_text(json.dumps(calib), encoding="utf-8")
    if adaptive_root:
        shutil.copy(f"{adaptive_root}/points3/adaptive/upd_all.txt", P5.MODELS / "upd_all.txt")
    meta = dict(
        variant=variant, features=[P5.FEATURES[c] for c in cols], rows=FIT.spec(variant)[1],
        era_weights=FIT.spec(variant)[2], n_train_prompts=int(len(np.unique(tr["p"]))),
        history="all 1,274 dev prompts (no locked-test, no extras); each training prompt saw history minus itself and "
                "its identical-text twins (neighbours k=40, pool 20,000 history norms, candidates, log_np, tier "
                "counts, nb_*). Serving must use the same history: Hist5(pack, tiers, None).",
        cap="training: points4 accept_f<j> for a prompt of fold j (never saw it); serving: accept_serve.txt "
            "(700 dev prompts, same recipe)",
        calibration=("out-of-fold isotonic on the top-200 rows per prompt: P(acc) and deep+ share; constant ratio "
                     "below the fitted P(acc) range" if cal else None),
        adaptive="learned update model upd_all.txt (points3_adaptive_core.make_learned)" if adaptive_root else None,
        policy="points2: DP on points utility, rule factor x0.02, 1 safe last try")
    (P5.MODELS / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("saved")


class Scorer:
    def __init__(self, threads: int = 5):
        self.pack = H.load()
        self.tiers = PF.load_tiers(self.pack)
        self.pemb = np.load(K.DATA / "emb_prompts.npy")
        self.meta = json.loads((P5.MODELS / "meta.json").read_text(encoding="utf-8"))
        self.cols = [P5.FEATURES.index(f) for f in self.meta["features"]]
        self.fh = P5.Hist5(self.pack, self.tiers, None, threads)
        self.accept = lgb.Booster(model_file=str(P5.MODELS / "accept_serve.txt"))
        self.model = lgb.Booster(model_file=str(P5.MODELS / "multi5_serve.txt"))
        cp = P5.MODELS / "calib.json"
        c = json.loads(cp.read_text(encoding="utf-8")) if self.meta.get("calibration") and cp.exists() else None
        self.calib = (_Iso(c["acc"]), _Iso(c["deep_share"]), c["lo"]) if c else None
        up = P5.MODELS / "upd_all.txt"
        self.upd = AC.make_learned(lgb.Booster(model_file=str(up))) if up.exists() else None
        self.threads, self.encoder = threads, None
        self.emb = np.load(K.DATA / "emb_answers.npy", mmap_mode="r")

    def embed(self, text: str) -> np.ndarray:
        if self.encoder is None:  # the project's encoder, forced onto the CPU (embed.load_encoder prefers DirectML)
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
            from embed import MODEL_FILE, MODEL_REPO, PROMPT_MAX_TOKENS, encode
            sess = ort.InferenceSession(hf_hub_download(MODEL_REPO, MODEL_FILE), providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(hf_hub_download(MODEL_REPO, "tokenizer.json"))
            self.encoder = ((sess, tok), encode, PROMPT_MAX_TOKENS)
        (session, tok), encode, max_tokens = self.encoder
        out = np.empty((1, self.pemb.shape[1]), np.float32)
        encode(session, tok, [text], max_tokens, out)
        return out[0]

    def score(self, text: str, tries: int = 16) -> dict:
        fh, pack = self.fh, self.pack
        q = self.embed(text)
        pool = fh.pool_top(q[None], K.N_POOL, [np.zeros(0, np.int64)])[0]
        g = fh.generate(self.pemb, q, [], pool)
        union = len(g["norms"])
        base = fh.accept_features(g, [])
        acc = self.accept.predict(base, raw_score=True, num_threads=self.threads)
        keep = np.argsort(-acc, kind="stable")[:K.MAX_CANDIDATES]
        g = {**g, **{k: g[k][keep] for k in ("norms", "best_sim", "cos", "votes", "sim_sum")}}
        X = fh.features5(g, [], union, base[keep])
        P = self.model.predict(X[:, self.cols], num_threads=self.threads)
        if self.calib:
            P = CAL.apply_maps(P, self.calib).astype(np.float64)
        rules = R.parse(text)
        sid = pack["rep"][g["norms"]]
        ok = np.array([R.check(rules, pack["strings"][s]) for s in sid.tolist()]) if rules else np.ones(len(sid), bool)
        Q = P3.apply_rules(P, ok)
        a = Q[:, 1:].sum(1)
        seq = P3.with_safe(P3.dp_all(a, Q @ UPTS, tries)[tries - 1], a, 1)
        rows = AD.keep_rows(P, ok)
        norms = g["norms"][rows].astype(np.int64)
        mem, _ = AD.provenance(pack, self.tiers, g["neighbours"], norms)
        o = np.argsort(pack["rep"][norms])
        v = np.empty((len(norms), self.emb.shape[1]), np.float32)
        v[o] = self.emb[pack["rep"][norms][o]]
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        nbs = np.zeros(K.K_PROMPTS, np.float32)
        nbs[:len(g["neighbour_sims"])] = g["neighbour_sims"]
        pr = AC.Prompt(P[rows], ok[rows], np.full(len(rows), -1, np.int8), mem, v, nbs)
        strings = [pack["strings"][s] for s in sid.tolist()]
        return dict(text=text, tries=tries, guesses=[strings[i] for i in seq], P=P[seq].tolist(),
                    adaptive=dict(prompt=pr, strings=[strings[i] for i in rows], used=np.zeros(len(rows), bool),
                                  rej=[], k=0, rule_keep=pr.ok if (not pr.ok.all() and int(pr.ok.sum()) >= tries)
                                  else None))

    def next_guess(self, st: dict) -> str | None:
        """Next guess under the learned update (fixed order when no update model is saved)."""
        ad, pr = st["adaptive"], st["adaptive"]["prompt"]
        cand = np.flatnonzero(~ad["used"])
        left = st["tries"] - ad["k"]
        if len(cand) == 0 or left <= 0:
            return None
        a_now = pr.a.copy()
        if self.upd is not None:
            a_now[cand] = self.upd(pr, ad["rej"], cand)
        seq = AC.plan(pr, a_now, ad["used"], left, 1, ad["rule_keep"])
        if not seq:
            return None
        ad["pending"] = seq[0]
        return ad["strings"][seq[0]]

    def reject(self, st: dict, guess: str) -> None:
        ad = st["adaptive"]
        i = ad.pop("pending") if ad.get("pending") is not None and ad["strings"][ad["pending"]] == guess \
            else ad["strings"].index(guess)
        ad["used"][i] = True
        ad["rej"].append(i)
        ad["k"] += 1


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
    a = ap.parse_args()
    train(a.variant, a.cal, a.adaptive_root, a.threads)


if __name__ == "__main__":
    main()
