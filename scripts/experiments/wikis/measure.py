"""Added coverage of dev rare / deep-cut / Krillion answers from each extra wiki source, on top
of the baseline "every English Wikipedia title and redirect (no floor) plus the pool".

Per source and for unions: titles, gained answers (exact / norm), answer-weighted and
prompt-averaged gain per tier, new norm keys vs the baseline (all and 'plausible'), answers
gained per million new terms, and the prompt groups that gain most.
Out: data/experiments/wikis/results.json, baseline.npz, flags.npz.
Run: .venv/Scripts/python.exe scripts/experiments/wikis/measure.py [source ...]
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_common import OUT, TIERS, WIKIS, Answers, baseline_titles, prompt_group, read_titles  # noqa: E402

GROUPS = {
    "sister + simple": ["wiktionary_en", "wikispecies", "wikivoyage_en", "wikiquote_en", "wikibooks_en", "simplewiki"],
    "other-language wikis": ["wiki_es", "wiki_fr", "wiki_de", "wiki_it", "wiki_pt", "wiki_nl", "wiki_pl",
                             "wiki_sv", "wiki_id", "wiki_tr", "wiki_vi"],
    "word lists": ["enable", "wordfreq_en", "wiktionary_en_multiword"],
}


def baseline(ans: Answers) -> dict:
    f = OUT / "baseline.npz"
    if f.exists():
        z = np.load(f)
        if len(z["ex"]) == ans.n:
            return dict(z)
    ex, nm, hs, _ = ans.cover(baseline_titles())
    np.savez(f, ex=ex, nm=nm, hs=hs)
    return {"ex": ex, "nm": nm, "hs": hs}


def tier_stats(ans: Answers, flags: np.ndarray) -> dict:
    out = {}
    for name, t in TIERS.items():
        hit = tot = 0
        macro = []
        for _p, by_t in ans.per_prompt:
            ids = by_t.get(t)
            if ids is None:
                continue
            h = flags[ids].sum()
            hit += int(h)
            tot += len(ids)
            macro.append(h / len(ids))
        out[name] = {"answers": hit, "micro": hit / tot, "macro": float(np.mean(macro))}
    return out


def group_gain(ans: Answers, gain: np.ndarray) -> list:
    g = defaultdict(list)
    for p, by_t in ans.per_prompt:
        ids = np.concatenate(list(by_t.values()))
        g[prompt_group(p["text"])].append(gain[ids].mean())
    rows = sorted(((k, float(np.mean(v)) * 100, int(sum(x > 0 for x in v))) for k, v in g.items()),
                  key=lambda r: -r[1])
    return [{"group": k, "pp": round(pp, 2), "prompts_gaining": n} for k, pp, n in rows[:4] if pp > 0]


def evaluate(ans, base, ex, nm, hs, ph, titles):
    gx = ex & ~base["ex"]
    gn = nm & ~base["nm"]
    new = np.setdiff1d(hs, base["hs"], assume_unique=True)
    new_p = np.setdiff1d(ph, base["hs"], assume_unique=True)
    sx, sn = tier_stats(ans, gx), tier_stats(ans, gn)
    gained = sum(sn[t]["answers"] for t in TIERS)
    return {
        "titles": titles, "new_terms": int(len(new)), "new_plausible": int(len(new_p)),
        "gain_exact": sx, "gain_norm": sn,
        "per_M_new": gained / max(len(new), 1) * 1e6,
        "per_M_new_plausible": gained / max(len(new_p), 1) * 1e6,
        "krillion_per_M_new": sn["krillion"]["answers"] / max(len(new), 1) * 1e6,
        "groups": group_gain(ans, gn),
    }, new, new_p


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ans = Answers()
    print(f"{ans.n:,} unique tier 3-5 answers, {len(ans.per_prompt)} prompts ({time.time()-t0:.0f}s)", flush=True)
    base = baseline(ans)
    res = {"baseline": {"exact": tier_stats(ans, base["ex"]), "norm": tier_stats(ans, base["nm"]),
                        "terms": int(len(base["hs"]))}}
    print("baseline", json.dumps(res["baseline"])[:400], f"({time.time()-t0:.0f}s)", flush=True)
    only = set(sys.argv[1:])
    srcs = sorted(p.parent.name for p in WIKIS.glob("*/titles.txt") if not only or p.parent.name in only)
    keep = {}
    for s in srcs:
        n_titles = sum(1 for _ in read_titles(WIKIS / s / "titles.txt"))
        ex, nm, hs, ph = ans.cover(read_titles(WIKIS / s / "titles.txt"))
        r, new, new_p = evaluate(ans, base, ex, nm, hs, ph, n_titles)
        res[s] = r
        keep[s] = (ex, nm, new, new_p)
        sn = r["gain_norm"]
        print(f"{s:26s} titles={n_titles:>9,} new={r['new_terms']:>9,} "
              f"K+{sn['krillion']['answers']} D+{sn['deepcut']['answers']} R+{sn['rare']['answers']} "
              f"perM={r['per_M_new']:.0f} ({time.time()-t0:.0f}s)", flush=True)
    fandom = [s for s in srcs if not any(s in v for v in GROUPS.values())]
    unions = {**GROUPS, "topic wikis (fandom etc.)": fandom, "ALL": srcs}
    for u, members in unions.items():
        members = [m for m in members if m in keep]
        if not members:
            continue
        ex = np.logical_or.reduce([keep[m][0] for m in members])
        nm = np.logical_or.reduce([keep[m][1] for m in members])
        new = np.unique(np.concatenate([keep[m][2] for m in members]))
        new_p = np.unique(np.concatenate([keep[m][3] for m in members]))
        r, _, _ = evaluate(ans, {"ex": base["ex"], "nm": base["nm"], "hs": np.array([], np.uint64)},
                           ex, nm, new, new_p, sum(res[m]["titles"] for m in members))
        res["UNION " + u] = {**r, "members": members}
        print(f"UNION {u}: K+{r['gain_norm']['krillion']['answers']} D+{r['gain_norm']['deepcut']['answers']} "
              f"R+{r['gain_norm']['rare']['answers']} new={r['new_terms']:,}", flush=True)
    if not only:
        np.savez_compressed(OUT / "flags.npz", **{s: keep[s][1] & ~base["nm"] for s in keep})
    name = "results.json" if not only else "results_partial.json"
    (OUT / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
