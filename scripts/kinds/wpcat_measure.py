"""Measure the Wikipedia-category kind index on DEV prompts only (split.json dev folds; locked test never read,
data/fresh never read). Answers only score the index output.

Per dev prompt: head phrase (prompt_parser.head_phrase, cleaned as points5_kind.heads does), tried as is and,
failing that, without its leading demonym / origin word; resolved through kind_index.candidate_keys against the
wpcat keys only. Reports member count, precision (members that are accepted answers, project normaliser),
recall of accepted answers by tier, and accepted members missing from the solver's candidates (points6
rounds.pkl: the 10,000 history candidates + fact terms; available for its 221 fact prompts only).

    python scripts/kinds/wpcat_measure.py  -> D:/Data/krillion-solved/kinds/reports/wpcat_measure.json
"""

from __future__ import annotations

import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "facts"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments" / "prompt_types"))
import kind_index  # noqa: E402
from measure import answer_map, dev_prompts, norm_key, plural_variants  # noqa: E402
from prompt_parser import head_phrase  # noqa: E402

PART = Path(r"D:\Data\krillion-solved\kinds\index\wpcat.parquet")
REPORT = Path(r"D:\Data\krillion-solved\kinds\reports\wpcat_measure.json")
ROUNDS = ROOT / "data" / "experiments" / "points6" / "rounds.pkl"
TIERS = ["plankton", "tooclever", "schooler", "rare", "deepcut", "krillion"]
HAND = ["sports injury", "nut butter", "pasta shape", "fermented food", "Japanese noodle", "Korean soup",
        "Indonesian dish", "Filipino dessert", "Thai curry", "Chinese dumpling", "street food", "cocktail", "knot",
        "card game", "martial art", "typeface", "cheese", "dog breed"]


class Part:
    """kind_key -> (member_key, depth) arrays, from the sorted part file."""

    def __init__(self, path: Path):
        t = pq.read_table(path, columns=["kind_key", "member_key", "depth"])
        vc = pc.value_counts(t["kind_key"])
        keys, counts = vc.field("values").to_pylist(), vc.field("counts").to_numpy()
        ends = np.cumsum(counts)
        self.span = {k: (int(e - c), int(e)) for k, c, e in zip(keys, counts, ends)}
        self.mk = t["member_key"]
        kk = t["kind_key"]
        for k in keys[:: max(len(keys) // 50, 1)]:  # value_counts must follow the file's sorted order
            assert kk[self.span[k][0]].as_py() == k == kk[self.span[k][1] - 1].as_py(), k
        self.depth = t["depth"].to_numpy()

    def resolve(self, phrase: str) -> list[str]:
        for stage in kind_index.candidate_keys(phrase):
            hit = [k for k in stage if k in self.span]
            if hit:
                return hit
        return []

    def members(self, keys: list[str], max_depth: int = 9) -> dict[str, int]:
        out: dict[str, int] = {}
        for k in keys:
            a, b = self.span[k]
            for m, d in zip(self.mk.slice(a, b - a).to_pylist(), self.depth[a:b].tolist()):
                if d <= max_depth and d < out.get(m, 99):
                    out[m] = d
        return out


def heads(text: str) -> list[str]:
    t = re.sub(r"\([^()]*\)", " ", text)
    ph = head_phrase(re.sub(r"\s+", " ", t).strip().rstrip("?.!"))
    ph = re.sub(r"[^A-Za-z0-9' -]+", " ", ph).strip()
    words = ph.split()
    out = [ph]
    if len(words) > 1 and words[0][:1].isupper():  # demonym / origin word ("Japanese noodle dish")
        out.append(" ".join(words[1:]))
    return out


def solver_keys() -> dict[str, set[str]]:
    if not ROUNDS.exists():
        return {}
    with ROUNDS.open("rb") as h:
        rows = pickle.load(h)["rows"]
    out = {}
    for r in rows:
        ks = set()
        for s in list(r["r5"]["strings"]) + [t[0] for t in r["terms"]]:
            k = norm_key(s)
            ks.update([k] + plural_variants(k))
        out[r["text"]] = ks
    return out


def score(mem: dict[str, int], amap: dict[str, int], answers: list[tuple[str, int]], cand: set[str] | None) -> dict:
    hits = [m for m in mem if m in amap]
    rec = Counter()
    tot = Counter()
    covered = set()
    for a, t in answers:
        tot[t] += 1
        k = norm_key(a)
        if any(v in mem for v in [k] + plural_variants(k)):
            rec[t] += 1
            covered.add(k)
    out = dict(n=len(mem), hits=len(hits), prec=len(hits) / max(len(mem), 1),
               rec={TIERS[t]: [rec[t], tot[t]] for t in sorted(tot)})
    if cand is not None:
        new = [m for m in hits if not ({m} | set(plural_variants(m))) & cand]
        out["new"] = len(new)
        out["new_tiers"] = dict(Counter(TIERS[amap[m]] for m in new))
    return out


def total(recs: list[dict], key: str) -> dict:
    rs = [r[key] for r in recs]
    rec, tot = Counter(), Counter()
    for r in rs:
        for t, (a, b) in r["rec"].items():
            rec[t] += a
            tot[t] += b
    sub = [r for r in rs if "new" in r]
    return dict(prompts=len(rs), members=sum(r["n"] for r in rs), hits=sum(r["hits"] for r in rs),
                micro_prec=sum(r["hits"] for r in rs) / max(sum(r["n"] for r in rs), 1),
                macro_prec=float(np.mean([r["prec"] for r in rs])) if rs else 0.0,
                recall={t: f"{rec[t]}/{tot[t]} = {rec[t] / max(tot[t], 1):.1%}" for t in TIERS if tot[t]},
                new_reach=dict(prompts=len(sub), new=sum(r["new"] for r in sub),
                               hits=sum(r["hits"] for r in sub),
                               tiers=dict(sum((Counter(r["new_tiers"]) for r in sub), Counter()))))


def main() -> None:
    part = Part(PART)
    kind_index.reset()
    cands = solver_keys()
    recs = []
    for _, row in dev_prompts():
        hp = heads(row["text"])
        keys, used = [], None
        for i, ph in enumerate(hp):
            keys = part.resolve(ph)
            if keys:
                used = "full" if i == 0 else "stripped"
                break
        if not keys:
            continue
        amap = answer_map(row)
        answers = list(zip(row["answers"], row["tiers"]))
        cand = cands.get(row["text"])
        rec = dict(text=row["text"], head=hp[0], via=used, keys=keys)
        for d in (1, 2):
            rec[f"d{d}"] = score(part.members(keys, d), amap, answers, cand)
        recs.append(rec)
    n_dev = len(dev_prompts())
    rep = dict(dev_prompts=n_dev, resolved=len(recs), via=dict(Counter(r["via"] for r in recs)),
               depth1=total(recs, "d1"), depth2=total(recs, "d2"))

    def f1(r):
        p, h = r["d2"]["prec"], r["d2"]["hits"]
        rc = h / max(sum(b for _, b in r["d2"]["rec"].values()), 1)
        return 2 * p * rc / max(p + rc, 1e-9)

    ranked = sorted(recs, key=f1, reverse=True)
    brief = lambda r: dict(text=r["text"], keys=r["keys"], n=r["d2"]["n"], hits=r["d2"]["hits"],  # noqa: E731
                           prec=round(r["d2"]["prec"], 3), rec=r["d2"]["rec"], new=r["d2"].get("new"))
    rep["best15"] = [brief(r) for r in ranked[:15]]
    rep["worst10"] = [brief(r) for r in ranked[-10:]]
    hand = {}
    for ph in HAND:
        keys = part.resolve(ph)
        mem = part.members(keys) if keys else {}
        hand[ph] = dict(keys=keys, n=len(mem), d1=sum(1 for d in mem.values() if d == 1), sample=sorted(mem)[:6])
    rep["hand"] = hand
    rep["prompts"] = recs
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "prompts"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
