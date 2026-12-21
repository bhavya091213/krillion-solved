"""Measure the kind index on DEVELOPMENT prompts only (split.json dev folds; the locked test and data/fresh are
never read). Answers only score the index output, never build lookups.

Per dev prompt: head phrase (prompt_parser.head_phrase, cleaned as scripts/live/points5_kind.py does) ->
kind_index members per source -> precision (share of members that are accepted answers), recall of accepted
answers by tier, and new reach (members outside the solver's current candidates = the 10,000 history
candidates per prompt in data/live/points5/rows_<fold>.npz).

    python scripts/kinds/measure_kinds.py      -> D:/Data/krillion-solved/kinds/measure_dev.json + printed tables
"""
from __future__ import annotations

import json
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "facts"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "prompt_types"))
import kind_index as KI  # noqa: E402
from kinds_common import DATA, norm_key, plural_variants  # noqa: E402
from measure import answer_map, dev_prompts  # noqa: E402  (read-only reuse of the fact-engine loader)
from prompt_parser import head_phrase  # noqa: E402

TIERS = ["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"]
FOLDS = ["0", "1", "2", "3", "4", "fwd"]


def phrase_of(text: str) -> str:
    t = re.sub(r"\([^()]*\)", " ", text)
    ph = head_phrase(re.sub(r"\s+", " ", t).strip().rstrip("?.!")).lower()
    return re.sub(r"[^a-z0-9' -]+", " ", ph).strip() or text.lower()


def candidate_keys(dev_ids: set) -> dict:
    """dataset id -> set of normalised keys of the solver's candidates (history cut, 10,000 per prompt)."""
    with (ROOT / "data" / "live" / "cache" / "history.pkl").open("rb") as h:
        pack = pickle.load(h)
    strings, rep, ids = pack["strings"], pack["rep"], pack["ids"]
    out: dict = {}
    for f in FOLDS:
        path = ROOT / "data" / "live" / "points5" / f"rows_{f}.npz"
        if not path.exists():
            continue
        d = np.load(path)
        ptr, ps, norms = d["ev_ptr"], d["ev_p"], d["ev_norms"]
        for j, p in enumerate(ps):
            pid = ids[int(p)]
            if pid in dev_ids and pid not in out:
                out[pid] = {norm_key(strings[rep[n]]) for n in np.unique(norms[ptr[j]:ptr[j + 1]])}
    del pack
    return out


def in_set(k: str, s: set) -> bool:
    return k in s or any(v in s for v in plural_variants(k))


def score(row: dict, mkeys: set, cands: set | None) -> dict:
    amap = answer_map(row)
    hits = [k for k in mkeys if in_set(k, amap.keys())]
    ans_t = np.bincount(np.asarray(row["tiers"]), minlength=6)
    rec_t = np.bincount([t for a, t in zip(row["answers"], row["tiers"]) if in_set(norm_key(a), mkeys)],
                        minlength=6)
    new = [k for k in mkeys if cands is not None and not in_set(k, cands)]
    new_acc = [k for k in new if in_set(k, amap.keys())]
    return dict(n=len(mkeys), hits=len(hits), ans_t=ans_t.tolist(), rec_t=rec_t.tolist(), new=len(new),
                new_acc=len(new_acc), new_acc_pts=int(sum(max(amap.get(v, -1) for v in [k] + plural_variants(k)) >= 3
                                    for k in new_acc)))


def main() -> None:
    t0 = time.time()
    dev = dev_prompts()
    cands = candidate_keys({r["id"] for _, r in dev})
    print(f"{len(dev)} dev prompts, candidates for {len(cands)} [{time.time() - t0:.0f}s]", flush=True)
    recs = []
    for _, row in dev:
        ph = phrase_of(row["text"])
        rows = KI.members(ph)
        if not rows:
            continue
        by_src: dict[str, set] = defaultdict(set)
        for r in rows:
            by_src[r["source"]].add(r["member_key"])
        by_src["all"] = set().union(*by_src.values())
        c = cands.get(row["id"])
        recs.append(dict(id=row["id"], text=row["text"], phrase=ph, kinds=KI.lookup(ph)[:3],
                         src={s: score(row, m, c) for s, m in by_src.items()}))
    totals = {}
    for s in sorted({s for r in recs for s in r["src"]}):
        rs = [r["src"][s] for r in recs if s in r["src"]]
        at, rt = np.sum([x["ans_t"] for x in rs], 0), np.sum([x["rec_t"] for x in rs], 0)
        n, h = sum(x["n"] for x in rs), sum(x["hits"] for x in rs)
        totals[s] = dict(prompts=len(rs), members=n, accepted=h, precision=h / max(n, 1),
                         recall_by_tier={TIERS[i]: round(float(rt[i] / at[i]), 3) if at[i] else None
                                         for i in range(6)},
                         recall=float(rt.sum() / max(at.sum(), 1)), new=sum(x["new"] for x in rs),
                         new_accepted=sum(x["new_acc"] for x in rs),
                         new_accepted_rare_plus=sum(x["new_acc_pts"] for x in rs))
    out = dict(n_dev=len(dev), resolved=len(recs), totals=totals, prompts=recs)
    (DATA / "measure_dev.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    report(out)
    print(f"done [{time.time() - t0:.0f}s]")


def report(out: dict) -> None:
    print(f"\nresolved {out['resolved']} of {out['n_dev']} dev prompts")
    print(f"{'source':8s} {'prompts':>7s} {'members':>8s} {'acc':>6s} {'prec':>6s} {'recall':>6s} "
          f"{'rare':>5s} {'deep':>5s} {'kril':>5s} {'new':>7s} {'newacc':>6s} {'new>=r':>6s}")
    for s, t in out["totals"].items():
        rb = t["recall_by_tier"]
        f = lambda v: f"{v:5.2f}" if v is not None else "    -"  # noqa: E731
        print(f"{s:8s} {t['prompts']:7d} {t['members']:8d} {t['accepted']:6d} {t['precision']:6.3f} "
              f"{t['recall']:6.3f} {f(rb['rare'])} {f(rb['deepcut'])} {f(rb['krillion'])} {t['new']:7d} "
              f"{t['new_accepted']:6d} {t['new_accepted_rare_plus']:6d}")
    recs = [r for r in out["prompts"]]
    best = sorted(recs, key=lambda r: (-r["src"]["all"]["new_acc"], -r["src"]["all"]["hits"]))[:15]
    worst = sorted(recs, key=lambda r: (r["src"]["all"]["hits"] / max(r["src"]["all"]["n"], 1),
                                        -r["src"]["all"]["n"]))[:10]
    for title, rs in (("best 15 (by new accepted members)", best), ("worst 10 (by precision)", worst)):
        print(f"\n{title}\n{'prompt':52s} {'kind':28s} {'n':>5s} {'acc':>4s} {'prec':>5s} {'rec':>5s} {'newacc':>6s}")
        for r in rs:
            a = r["src"]["all"]
            rec = sum(a["rec_t"]) / max(sum(a["ans_t"]), 1)
            k = f"{r['kinds'][0][0]}:{r['kinds'][0][1]}" if r["kinds"] else "?"
            print(f"{r['text'][:52]:52s} {k[:28]:28s} {a['n']:5d} {a['hits']:4d} {a['hits'] / max(a['n'], 1):5.2f} "
                  f"{rec:5.2f} {a['new_acc']:6d}")


if __name__ == "__main__":
    main()
