"""pool7 prep: evaluation prompts, fold-honest neighbours and what the current candidate step already supplies.

Prompts: dev only (split.json dev_folds; locked test and data/fresh never read).
  primary   dev archive days 101-156 (182 prompts)
  secondary a seeded random 200 of the other dev prompts
History for a prompt in fold f = dev prompts of the other four folds, minus prompts with the same text (casefold,
collapsed spaces) - the points4/points5 FoldHistory definition. Neighbours: top 40 history prompts by cosine of
emb_prompts (the bge-small prompt vectors).
Current candidates ("cur_keys"): the points5 capped 10,000 rows of the prompt's own fold
(data/live/points5/rows_<f>.npz, history = other four folds) plus the points6 Wikidata fact terms
(data/experiments/points6/rounds.pkl) where the prompt has a fact query; as norm_key strings.
The prompt's own answers are stored only as labels for scoring.

    .venv\\Scripts\\python scripts\\pool\\pool7_data.py   -> data/experiments/pool7/prep.pkl
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "live"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "coverage"))
from pool_v2_sources import norm_key  # noqa: E402

OUT = ROOT / "data" / "experiments" / "pool7"
K_NB = 40
TIER_NAMES = {0: "plankton", 1: "tooclever", 2: "schooler", 3: "rare", 4: "deepcut", 5: "krillion"}


def text_key(t: str) -> str:
    return " ".join(t.casefold().split())


def day_of(pid: str) -> float:
    return float(pid.split("-")[1]) if pid.startswith("archive") else float("nan")


def load_prompts():
    split = json.loads((ROOT / "data" / "dataset" / "split.json").read_text(encoding="utf-8"))
    fold = {s: j for j, f in enumerate(split["dev_folds"]) for s in f}
    test = set(split["test"])
    rows = []
    with (ROOT / "data" / "dataset" / "prompts.jsonl").open(encoding="utf-8") as h:
        for i, line in enumerate(h):
            r = json.loads(line)
            if r["id"] in fold and r["id"] not in test:
                rows.append(dict(i=i, id=r["id"], text=r["text"], fold=fold[r["id"]], answers=r["answers"],
                                 tiers=r["tiers"]))
    return rows


def current_keys(pack) -> dict[str, set[str]]:
    """prompt id -> norm_keys of the points5 capped candidates (own fold) + points6 fact terms."""
    rep, strings = pack["rep"], pack["strings"]
    out: dict[str, set[str]] = {}
    for f in range(5):
        z = np.load(ROOT / "data" / "live" / "points5" / f"rows_{f}.npz")
        ps, ptr, norms = z["ev_p"], z["ev_ptr"], z["ev_norms"]
        for j, p in enumerate(ps):
            nn = norms[ptr[j]:ptr[j + 1]]
            out[pack["ids"][int(p)]] = {norm_key(strings[s]) for s in rep[nn].tolist()}
    facts = pickle.load(open(ROOT / "data" / "experiments" / "points6" / "rounds.pkl", "rb"))["rows"]
    n_fact = 0
    for r in facts:
        pid = pack["ids"][int(r["p"])]
        if pid in out:
            out[pid] |= {norm_key(t[0]) for t in r["terms"]}
            n_fact += 1
    print(f"current candidates for {len(out)} prompts, fact terms added for {n_fact}", flush=True)
    return out


def main() -> int:
    import history as H
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts()
    pemb = np.load(ROOT / "data" / "dataset" / "emb_prompts.npy").astype(np.float32)
    rng = np.random.default_rng(7)
    prim = [k for k, r in enumerate(prompts) if 101 <= day_of(r["id"]) <= 156]
    rest = [k for k, r in enumerate(prompts) if k not in set(prim)]
    sec = sorted(rng.choice(rest, 200, replace=False).tolist())
    cur = current_keys(H.load())
    tk = [text_key(r["text"]) for r in prompts]
    folds = np.array([r["fold"] for r in prompts])
    idx = np.array([r["i"] for r in prompts])
    ev = []
    for set_name, ks in (("primary", prim), ("secondary", sec)):
        for k in ks:
            r = prompts[k]
            if r["id"] not in cur:
                print("no current candidates for", r["id"]); continue
            hist = np.flatnonzero((folds != r["fold"]) & np.array([t != tk[k] for t in tk]))
            sims = pemb[idx[hist]] @ pemb[r["i"]]
            top = np.argsort(-sims)[:K_NB]
            ev.append(dict(set=set_name, k=k, id=r["id"], text=r["text"], fold=r["fold"], qvec=pemb[r["i"]],
                           nb=hist[top], nb_sim=sims[top].astype(np.float32), cur_keys=cur[r["id"]],
                           answers=r["answers"], tiers=r["tiers"]))
    hist_lists = [(r["answers"], r["tiers"]) for r in prompts]
    with (OUT / "prep.pkl").open("wb") as h:
        pickle.dump(dict(ev=ev, hist_lists=hist_lists, texts=[r["text"] for r in prompts]), h, protocol=5)
    print(f"saved {len(ev)} prompts ({sum(e['set'] == 'primary' for e in ev)} primary)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
