"""Build wikidepth feature blocks.

  python build_features.py old   -> uses data/dataset/pageviews_titles.json (exact keys, idea 1 only)
  python build_features.py new   -> uses wikidepth/scan.pkl (fuzzy keys, + mobile split + languages)

Writes data/experiments/wikidepth/block_<mode>.npy and columns_<mode>.json.
Everything here is label-free (no tiers, no quips).
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keys import exact_key, fuzzy_key  # noqa: E402

ROOT = Path(r"D:\Dev\krillion-solved")
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "data" / "experiments" / "wikidepth"
SIM_THRESHOLD = 0.6

COLUMNS_BASE = [
    "wd_matched", "wd_total_log", "wd_plain_share", "wd_best_share", "wd_n_variants_log", "wd_disambig",
    "wd_qual_sim", "wd_qual_views_log", "wd_qual_share", "wd_chosen_log",
    "wd_chosen_z", "wd_chosen_gap_med", "wd_chosen_rank_matched", "wd_chosen_top_decile",
    "wd_total_z", "wd_total_rank_matched", "wd_prompt_match_frac",
]
COLUMNS_NEW = [
    "wd_mobile_share", "wd_app_share", "wd_desktop_log",
    "wd_langs", "wd_langs_views_log", "wd_langs_rank_matched", "wd_langs_z", "wd_langs_any",
]


def load_source(mode: str):
    if mode == "old":
        titles = json.loads((DATA / "pageviews_titles.json").read_text(encoding="utf-8"))
        return exact_key, {k: {b: [c, 0, 0] for b, c in v.items()} for k, v in titles.items()}, None
    with (OUT / "scan.pkl").open("rb") as handle:
        scan = pickle.load(handle)
    return fuzzy_key, scan["en"], scan["other"]


def rank_pct(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.ones(len(values), np.float32)
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return (order / (len(values) - 1)).astype(np.float32)


def relative(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z-score, gap to median and rank pct among the matched rows (NaN elsewhere)."""
    z = np.full(len(values), np.nan, np.float32)
    gap, rank = z.copy(), z.copy()
    if mask.sum() >= 2:
        sub = values[mask]
        z[mask] = (sub - sub.mean()) / (sub.std() + 1e-6)
        gap[mask] = sub - np.median(sub)
        rank[mask] = rank_pct(sub)
    return z, gap, rank


def main() -> int:
    mode = sys.argv[1]
    key_fn, en, other = load_source(mode)
    qual_names = json.loads((OUT / "quals.json").read_text(encoding="utf-8"))
    qual_index = {q: i for i, q in enumerate(qual_names)}
    qual_vecs = np.load(OUT / "quals.npy").astype(np.float32)
    prompt_vecs = np.load(DATA / "emb_prompts.npy")
    columns = COLUMNS_BASE + (COLUMNS_NEW if mode == "new" else [])
    total_rows = 4353487
    block = np.full((total_rows, len(columns)), np.nan, np.float32)
    col = {c: i for i, c in enumerate(columns)}
    position = 0
    missing_quals = 0
    with (DATA / "prompts.jsonl").open(encoding="utf-8") as handle:
        for prompt_number, line in enumerate(handle):
            row = json.loads(line)
            answers = row["answers"]
            n = len(answers)
            pvec = prompt_vecs[prompt_number]
            out = np.full((n, len(columns)), np.nan, np.float32)
            entries = [en.get(key_fn(a)) for a in answers]
            # qualifier similarities for this prompt
            needed = {b for e in entries if e for b in e if b}
            sims = {}
            if needed:
                ids = [qual_index.get(b, -1) for b in needed]
                missing_quals += sum(1 for i in ids if i < 0)
                vals = qual_vecs[[max(i, 0) for i in ids]] @ pvec
                sims = {b: (float(v) if i >= 0 else 0.0) for b, i, v in zip(needed, ids, vals)}
            for j, entry in enumerate(entries):
                if not entry:
                    out[j, col["wd_matched"]] = 0
                    continue
                totals = {b: sum(c) for b, c in entry.items()}
                total = sum(totals.values())
                plain = totals.get("", 0)
                best = max(totals.values())
                nvar = sum(1 for b in totals if b)
                out[j, col["wd_matched"]] = 1
                out[j, col["wd_total_log"]] = np.log10(1 + total)
                out[j, col["wd_plain_share"]] = plain / max(total, 1)
                out[j, col["wd_best_share"]] = best / max(total, 1)
                out[j, col["wd_n_variants_log"]] = np.log10(1 + nvar)
                out[j, col["wd_disambig"]] = float(nvar >= 2 and plain < 0.25 * total)
                chosen_b = "" if plain > 0 else max(totals, key=totals.get)
                if nvar:
                    qb = max((b for b in totals if b), key=lambda b: sims.get(b, 0.0))
                    qs = sims.get(qb, 0.0)
                    out[j, col["wd_qual_sim"]] = qs
                    out[j, col["wd_qual_views_log"]] = np.log10(1 + totals[qb])
                    out[j, col["wd_qual_share"]] = totals[qb] / max(total, 1)
                    if qs >= SIM_THRESHOLD:
                        chosen_b = qb
                out[j, col["wd_chosen_log"]] = np.log10(1 + totals[chosen_b])
                if mode == "new":
                    c = entry[chosen_b]
                    s = max(sum(c), 1)
                    out[j, col["wd_mobile_share"]] = (c[1] + c[2]) / s
                    out[j, col["wd_app_share"]] = c[2] / s
                    out[j, col["wd_desktop_log"]] = np.log10(1 + c[0])
            if mode == "new":
                for j, a in enumerate(answers):
                    o = other.get(key_fn(a))
                    if o:
                        out[j, col["wd_langs"]] = o[0].bit_count()
                        out[j, col["wd_langs_views_log"]] = np.log10(1 + o[1])
                        out[j, col["wd_langs_any"]] = 1
                    else:
                        out[j, col["wd_langs"]] = 0
                        out[j, col["wd_langs_any"]] = 0
            matched = out[:, col["wd_matched"]] == 1
            out[:, col["wd_prompt_match_frac"]] = matched.mean()
            z, gap, rank = relative(out[:, col["wd_chosen_log"]], matched)
            out[:, col["wd_chosen_z"]], out[:, col["wd_chosen_gap_med"]], out[:, col["wd_chosen_rank_matched"]] = z, gap, rank
            out[:, col["wd_chosen_top_decile"]] = np.where(matched, (rank >= 0.9).astype(np.float32), np.nan)
            z, _, rank = relative(out[:, col["wd_total_log"]], matched)
            out[:, col["wd_total_z"]], out[:, col["wd_total_rank_matched"]] = z, rank
            if mode == "new":
                has = out[:, col["wd_langs"]] > 0
                z, _, rank = relative(out[:, col["wd_langs"]] + 0.0, has)
                out[:, col["wd_langs_z"]], out[:, col["wd_langs_rank_matched"]] = z, rank
            block[position:position + n] = out
            position += n
    assert position == total_rows, position
    np.save(OUT / f"block_{mode}.npy", block)
    (OUT / f"columns_{mode}.json").write_text(json.dumps(columns), encoding="utf-8")
    print(f"wrote block_{mode}.npy {block.shape}; matched {np.nanmean(block[:, 0]):.3f}; missing quals {missing_quals}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
