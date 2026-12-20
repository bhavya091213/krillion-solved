"""Blend the satisfaction models into combine's final scores (post-hoc rank averaging).

Inputs (all read-only):
  combine/scores.npy        combine final OOF per-prompt percentiles (dev only)
  combine/scores_all.npy    combine fit-all percentiles (every row)
  satisfaction/block.npy    column 0 = sat_bi_k (bi fullF Krillion logit): OOF on dev, fit-on-all-dev elsewhere
  satisfaction/scores.npy   cross g1 Krillion logits, dev only, finite only on the OLD tree top-100 shortlist

Blend rules:
  bi:    P.rank_blend([combine, bi], [1, w])  -- identical to `final.py --blend <bi file>:w`
  cross: "no change outside the shortlist": inside each prompt's shortlist S the cross term is the
         permutation of combine's own percentiles over S ordered by the cross score; outside S the cross
         term equals combine's percentile, so those rows keep their place. Three-way score =
         (pct_combine + wb * pct_bi + wc * cross_term) / (1 + wb + wc).

Weights: dev-tuned (best over the grid on all 5 folds) and nested (best on 4 folds, applied to the 5th).
Paired prompt bootstrap (2,000 resamples, seed 0, same as boot.py) of nested blend vs combine alone.

Run:  python satblend.py                # evaluation only, writes nothing
      python satblend.py --write W      # also writes scores_sat.npy (dev OOF) + scores_all_sat.npy, bi weight W
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np  # noqa: E402

import cvlib as C  # noqa: E402
import pipeline as P  # noqa: E402
from harness import print_summary, score_table, summarise  # noqa: E402

SAT = C.EXP / "satisfaction"
BI_FILE = C.OUT / "sat_bi_k.npy"  # column 0 of satisfaction/block.npy, extracted once
WB_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
WC_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]
MRR, R50, TOP1 = 5, 3, 0


def bi_scores() -> np.ndarray:
    if not BI_FILE.exists():
        k = np.asarray(np.load(SAT / "block.npy", mmap_mode="r")[:, 0], dtype=np.float32)
        np.save(BI_FILE, k)
    return np.load(BI_FILE)


def cross_term(main_pct: np.ndarray, cx: np.ndarray) -> np.ndarray:
    out = main_pct.copy()
    for p in C.DEV_IDS:
        s, e = C.RANGES[p]
        fin = np.flatnonzero(np.isfinite(cx[s:e]))
        if len(fin) < 2:
            continue
        vals = np.sort(main_pct[s:e][fin])                    # combine's percentiles available in S
        order = fin[np.argsort(cx[s:e][fin], kind="stable")]  # S rows, low -> high cross score
        out[s + order] = vals
    return out


def table(score, gems):
    return score_table(score, C.DEV_IDS, C.RANGES, gems)


def nested(tables: dict, fold_of: np.ndarray) -> tuple[np.ndarray, list]:
    """tables: key -> per-prompt table. Pick best mean MRR on 4 folds, apply to the 5th."""
    out = np.zeros_like(next(iter(tables.values())))
    picks = []
    for k in range(len(C.FOLDS)):
        tr, te = fold_of != k, fold_of == k
        best = max(tables, key=lambda key: tables[key][tr, MRR].mean())
        picks.append(best)
        out[te] = tables[best][te]
    return out, picks


def boot(base: np.ndarray, other: np.ndarray, label: str) -> None:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(base), (2000, len(base)))
    parts = []
    for col, m, scale in ((MRR, "MRR", 1), (R50, "r50", 100), (TOP1, "top1", 100)):
        d = (other[:, col] - base[:, col]) * scale
        bs = d[idx].mean(1)
        parts.append(f"{m} {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
                     f" P<=0 {np.mean(bs <= 0):.3f}")
    print(f"  boot {label}: " + "; ".join(parts))


def row(label, tab):
    s = summarise(C.DEV_IDS, tab, C.RANGES)
    a = s["all"]
    sizes = " / ".join(f"{100 * s[f'set {b}']['top1']:.1f}" for b in ("under 100", "100-999", "1k-10k", "over 10k"))
    print(f"| {label} | {100 * a['top1']:.1f} | {100 * a['top10']:.1f} | {100 * a['recall50']:.1f} | "
          f"{a['mrr']:.4f} | {sizes} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", type=float, default=None, help="bi weight to write scores_sat / scores_all_sat")
    args = ap.parse_args()
    t = C.tic()
    tiers, _ = C.dev_labels()
    gems = {p: tiers[C.RANGES[p][0]:C.RANGES[p][1]] == C.GEM for p in C.DEV_IDS}
    fold_of = np.array([k for k, f in enumerate(C.FOLDS) for _ in f])
    comb = np.load(C.OUT / "scores.npy")
    bi = bi_scores()
    cx = np.load(SAT / "scores.npy", mmap_mode="r").astype(np.float32)
    dev = C.rows_of(C.DEV_IDS)
    assert np.isfinite(comb[dev]).all() and np.isfinite(bi).all()

    pc = C.prompt_pct(comb, C.DEV_IDS)
    pb = C.prompt_pct(bi, C.DEV_IDS)
    ct = cross_term(pc, cx)
    pcx = C.prompt_pct(cx, C.DEV_IDS)  # plain rank_blend variant: NaN rows rank last in the cross term
    base_tab = table(pc, gems)
    print(f"loaded {t()}")

    print("| variant | top-1 | top-10 | r50 | MRR | top-1 <100 / 100-999 / 1k-10k / >10k |")
    print("|---|---|---|---|---|---|")
    row("combine alone", base_tab)
    row("bi alone", table(pb, gems))
    row("cross alone (shortlist, combine order outside)", table(ct, gems))

    # --- bi-encoder two-way
    bi_tabs = {wb: table((pc + wb * pb) / (1 + wb), gems) for wb in WB_GRID}
    for wb in WB_GRID[1:]:
        print(f"  bi w={wb}: mrr {bi_tabs[wb][:, MRR].mean():.4f} r50 {100 * bi_tabs[wb][:, R50].mean():.1f} "
              f"top1 {100 * bi_tabs[wb][:, TOP1].mean():.1f}")
    wb_dev = max(bi_tabs, key=lambda w: bi_tabs[w][:, MRR].mean())
    nb, picks_b = nested(bi_tabs, fold_of)
    row(f"combine + bi, dev-tuned w={wb_dev}", bi_tabs[wb_dev])
    row(f"combine + bi, nested (picks {picks_b})", nb)
    print(f"  {t()}")

    # --- cross two-way (no-change rule) and plain rank_blend variant
    cx_tabs = {wc: table((pc + wc * ct) / (1 + wc), gems) for wc in WC_GRID}
    wc_dev = max(cx_tabs, key=lambda w: cx_tabs[w][:, MRR].mean())
    nc, picks_c = nested(cx_tabs, fold_of)
    row(f"combine + cross, dev-tuned w={wc_dev}", cx_tabs[wc_dev])
    row(f"combine + cross, nested (picks {picks_c})", nc)
    plain = {wc: table((pc + wc * pcx) / (1 + wc), gems) for wc in WC_GRID}
    wp = max(plain, key=lambda w: plain[w][:, MRR].mean())
    row(f"combine + cross, plain rank_blend (NaN last), dev-tuned w={wp}", plain[wp])

    # --- three-way
    tri = {(wb, wc): table((pc + wb * pb + wc * ct) / (1 + wb + wc), gems) for wb in WB_GRID for wc in WC_GRID}
    w3 = max(tri, key=lambda k: tri[k][:, MRR].mean())
    n3, picks_3 = nested(tri, fold_of)
    row(f"3-way, dev-tuned (wb, wc)={w3}", tri[w3])
    row(f"3-way, nested (picks {picks_3})", n3)
    print(f"  {t()}")

    print("\npaired bootstrap vs combine alone (2,000 prompt resamples):")
    boot(base_tab, bi_tabs[wb_dev], f"bi dev-tuned w={wb_dev}")
    boot(base_tab, nb, "bi nested")
    boot(base_tab, cx_tabs[wc_dev], f"cross dev-tuned w={wc_dev}")
    boot(base_tab, nc, "cross nested")
    boot(base_tab, tri[w3], f"3-way dev-tuned {w3}")
    boot(base_tab, n3, "3-way nested")
    boot(bi_tabs[wb_dev], tri[w3], "3-way dev-tuned vs bi dev-tuned (cross's extra)")
    boot(nb, n3, "3-way nested vs bi nested (cross's extra)")

    if args.write is not None:
        w = args.write
        out = np.full(C.N, np.nan, dtype=np.float32)
        out[dev] = P.rank_blend([comb, bi], [1.0, w])[dev]
        np.save(C.OUT / "scores_sat.npy", out)
        print_summary(f"scores_sat.npy (combine + bi w={w}, dev OOF)", C.metrics(out, tiers))
        allc = np.load(C.OUT / "scores_all.npy")
        sa = np.asarray(P.rank_blend([allc, bi], [1.0, w]), dtype=np.float32)
        assert np.isfinite(sa).all(), "scores_all_sat has non-finite rows"
        np.save(C.OUT / "scores_all_sat.npy", sa)
        print(f"wrote scores_sat.npy and scores_all_sat.npy ({np.isfinite(sa).sum()} finite of {C.N}) {t()}")


if __name__ == "__main__":
    main()
