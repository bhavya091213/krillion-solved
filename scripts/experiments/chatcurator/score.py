"""Score the chat-curator picks against the key, alongside our ranker and random.

Prints aggregate top-1 / top-5 per stratum. Writes per-prompt details to results.json
(for the post-hoc analysis only).
"""
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Dev\krillion-solved")
EXP = ROOT / "data" / "experiments" / "chatcurator"
COMBINE = ROOT / "data" / "experiments" / "combine"


def load_ranker():
    path = COMBINE / "scores_lm4.npy"
    if not path.exists():
        path = COMBINE / "scores.npy"
    return np.load(path, mmap_mode="r"), path.name


def ranker_top(pid, answers_by_id, scores, ranges, k=5):
    start, end = ranges[pid]
    s = np.asarray(scores[start:end], dtype=np.float64)
    s = np.where(np.isnan(s), -np.inf, s)
    order = np.argsort(-s, kind="stable")[:k]
    return [answers_by_id[pid][i] for i in order]


def random_hit(n, m, k):
    k = min(k, n)
    return 1.0 - comb(n - m, k) / comb(n, k)


def main() -> None:
    blind = json.loads((EXP / "blind.json").read_text(encoding="utf-8"))
    key = json.loads((EXP / "key.json").read_text(encoding="utf-8"))
    picks = json.loads((EXP / "picks.json").read_text(encoding="utf-8"))
    ranges = json.loads((ROOT / "data" / "dataset" / "features.json").read_text())["ranges"]
    wanted = {b["id"] for b in blind}
    answers_by_id = {}
    with open(ROOT / "data" / "dataset" / "prompts.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in wanted:
                answers_by_id[r["id"]] = r["answers"]  # original row order
    scores, score_name = load_ranker()

    agg, details = {}, []
    for b in blind:
        pid, kr = b["id"], set(key[b["id"]])
        mine = [p["answer"] for p in picks[pid]]
        rk = ranker_top(pid, answers_by_id, scores, ranges)
        n, m = len(answers_by_id[pid]), len(kr)
        row = {
            "me1": float(mine[0] in kr), "me5": float(any(a in kr for a in mine[:5])),
            "rk1": float(rk[0] in kr), "rk5": float(any(a in kr for a in rk[:5])),
            "rd1": random_hit(n, m, 1), "rd5": random_hit(n, m, 5),
        }
        for stratum in (b["stratum"], "all"):
            agg.setdefault(stratum, []).append(row)
        details.append({"id": pid, "stratum": b["stratum"], "text": b["text"], "n": n,
                        "krillion": sorted(kr), "mine": mine, "ranker_top5": rk,
                        "my_rank": next((i + 1 for i, a in enumerate(mine) if a in kr), None)})

    print(f"ranker scores: {score_name}")
    print(f"{'stratum':8} {'n':>3} | {'me@1':>6} {'me@5':>6} | {'rk@1':>6} {'rk@5':>6} | {'rd@1':>6} {'rd@5':>6}")
    for stratum in ("small", "mid", "all"):
        rows = agg[stratum]
        mean = {k: 100 * np.mean([r[k] for r in rows]) for k in rows[0]}
        print(f"{stratum:8} {len(rows):>3} | {mean['me1']:6.1f} {mean['me5']:6.1f} | "
              f"{mean['rk1']:6.1f} {mean['rk5']:6.1f} | {mean['rd1']:6.1f} {mean['rd5']:6.1f}")
    (EXP / "results.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
