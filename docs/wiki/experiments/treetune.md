# treetune: getting more out of the tree ranker (no new data)

Agent: Opus, 2026-12-20. Code: `scripts/experiments/treetune/`. Outputs: `data/experiments/treetune/`.
All numbers: development prompts, the harness's 5 folds, exact harness metrics unless marked [cap].

## Bottom line

- The base ranker was overfitting. **Binary logloss with per-prompt balanced weights and small trees
  (7 leaves, min 200 rows per leaf, 300 rounds)** beats the harness setup on every seed: single-seed
  mean MRR 0.145 vs 0.135, recall@50 61.1% vs 58.8% (5 seeds vs 3; seed sd about 0.002). It also trains about 3x faster.
- Adding **nested out-of-fold auxiliary predictions** (is well-known tier / has a quip / is rare) as
  features adds about +0.002 to +0.004 MRR. That is near the noise line: two independent aux builds gave
  +0.004 and +0.002 single-seed.
- Best deliverable (`scores.npy`): the stacked binary model, 2 aux builds x 5 seeds, rank-averaged per prompt:
  **top-1 6.7%, top-5 22.5%, top-10 33.0%, recall@50 61.8%, recall@100 73.1%, MRR 0.152**
  (baseline 6.1 / 19.0 / 28.4 / 58.7 / 71.0 / 0.135).
- Top-1 does not move beyond noise (+/-1.4). The gain is in the 100-999 bucket (MRR 0.093 -> 0.118). Sets under 100
  are flat (0.297 -> 0.295).
- Nothing tested here gets near a step change. The features themselves are the limit.

## Results

Single seed unless noted. [cap] = early screening where sets over 2,000 answers were scored on a fixed sample of 2,000.
That inflates MRR by about +0.002 (base: 0.1367 [cap] vs 0.1351 exact), so compare [cap] rows only with each other.

### Capacity / objective (s02, harness lambdarank unless noted, [cap])

| variant | top-1 | r50 | MRR |
|---|---|---|---|
| harness base (seed 3 / 11 / 12) | 6.4 / 5.9 / 6.7 | 58.9 / 57.2 / 59.2 | 0.137 / 0.135 / 0.141 |
| 7 leaves, md200, 300 rounds | 6.0 | 60.4 | 0.141 |
| 15 leaves, md100, 300 rounds | 6.3 | 60.2 | 0.141 |
| 7 leaves, md200, lr 0.02, 600 rounds | 6.3 | 61.1 | 0.146 |
| 4 leaves, md400, 500 rounds | 6.4 | 60.3 | 0.146 |
| 150 rounds (otherwise base) | 6.7 | 58.9 | 0.145 |
| lambda_l2 50 / feature_fraction 0.5 / md200 / path_smooth 50 | | 58.6-59.5 | 0.133-0.139 |
| truncation 5 / 50 / 400 | | 58.3 / 59.7 / 58.8 | 0.137 / 0.141 / 0.136 |
| rank_xendcg | 6.1 | 55.3 | 0.135 |
| extra_trees | 7.0 | 59.6 | 0.148 |
| binary, prompt-balanced, base capacity | 6.3 | 60.0 | 0.142 |
| binary, prompt-balanced, 7 leaves md200 300 rounds | 7.0 | 61.4 | 0.151 |

### Binary prompt-balanced grid (s08, exact, seed 3)

7 leaves / md200 / 300 rounds: **0.149** (r50 61.3). The other settings fell between 0.141 and 0.148:
lr 0.02 x 600 rounds, 4 or 3 leaves, 150 or 500 rounds, 15 leaves md400, extra_trees (400/800 rounds),
md800, l2 50, unweighted, positive weight x3, 1,500 / 3,000 negatives. Recall@50 stayed between 60.8 and 62.2 throughout. The setting is flat near its optimum.

### Labels and sampling (s04, lambdarank 7 leaves lr 0.02, [cap]; reference 0.146)

| variant | r50 | MRR |
|---|---|---|
| graded K=3, quip=2, rare=1 | 50.2 | 0.114 |
| graded K=2, rare=1 | 43.8 | 0.083 |
| graded K=2, quip=1 (all quipped rows sampled) | 61.1 | 0.139 |
| binary, all quipped rows in sample | 61.0 | 0.141 |
| 800 / 1,500 negatives | 61.1 / 61.1 | 0.146 / 0.144 |
| hard negatives 50% (rare or has article) | 60.0 | 0.139 |
| prompt weight 1/log10(n) / log10(n) | 60.8 / 61.1 | 0.143 / 0.144 |

Graded relevance hurts. Giving "rare" any gain teaches the model to rank rare answers, and rare answers far outnumber Krillions.
Quip-graded labels are neutral to slightly negative. Hard negatives hurt.

### Structural features (s05 [cap], lambdarank 7 leaves lr 0.02; no struct = 0.144)

all 26: 0.146 · prompt summaries: 0.143 · clusters: 0.148 · ranks: 0.145 · ranks + prompt: 0.146. All within noise.

### Multi-seed confirmation (s09, exact; seed = LightGBM seed and negative sample)

| config | single-seed mean MRR (sd) | single r50 | seed-avg top-1 | seed-avg r50 | seed-avg MRR |
|---|---|---|---|---|---|
| harness base, 3 seeds | 0.1350 (0.0002) | 58.8 | 6.6 | 58.8 | 0.1406 |
| lambdarank 7 leaves lr 0.02, 3 seeds | 0.1436 (0.0006) | 60.9 | 6.1 | 60.8 | 0.1437 |
| **binary 7 leaves (bin), 5 seeds** | 0.1454 (0.0021) | 61.1 | 6.5 | 60.6 | 0.1462 |
| bin + struct (all 26) | 0.1439 (0.0010) | 61.2 | 6.0 | 62.2 | 0.1425 |
| bin + cluster features | 0.1409 (0.0026) | 61.6 | 5.8 | 61.5 | 0.1402 |
| bin, separate models per bucket (<100, 100-999, >=1000) | 0.1485 (0.0014) | 60.5 | 6.6 | 60.5 | 0.1490 |
| **bin + aux stack (build a)** | 0.1496 (0.0010) | 61.5 | 6.8 | 61.5 | 0.1506 |
| bin + aux stack (build b, other seeds) | 0.1473 (0.0010) | 61.4 | 6.3 | 61.7 | 0.1497 |
| bin + aux stack + per-bucket models (3 / 2 buckets) | 0.1493 / 0.1498 | 60.9 / 61.1 | 6.4 / 6.1 | 60.7 / 61.2 | 0.1492 / 0.1473 |
| bin + struct + aux stack (build a / b) | 0.1479 / 0.1452 | 62.1 / 61.7 | 6.4 / 6.4 | 62.8 / 61.5 | 0.1472 / 0.1469 |
| **final: stack builds a + b, rank average (10 models)** | | | **6.7** | **61.8** | **0.1517** |

Blends with lambdarank models did not help: bin + harness base gave 0.144, bin + lambdarank 7 leaves + harness base gave 0.144.

### Final model by set size

| set | n | top-1 | top-10 | r50 | MRR | baseline top-1 / MRR (harness, 3-seed avg) |
|---|---|---|---|---|---|---|
| under 100 | 382 | 14.4 | 63.6 | 96.6 | 0.295 | 16.2 / 0.297 |
| 100-999 | 609 | 4.6 | 25.6 | 58.0 | 0.118 | 3.4 / 0.093 |
| 1k-10k | 245 | 0.8 | 8.2 | 22.9 | 0.033 | 0.4 / 0.036 |
| over 10k | 38 | 0.0 | 5.3 | 23.7 | 0.012 | 0.0 / 0.006 |

## What helped, what did not

- Helped: lower capacity (7 leaves, min 200 rows per leaf, 300 rounds, or 150 rounds of the base trees). Switching from
  lambdarank to prompt-balanced binary logloss. Seed averaging helps the over-fitted base a lot (0.135 -> 0.141) but the
  regularised model only a little (+0.001).
- Marginal: nested-OOF auxiliary stack (+0.002 to +0.004 depending on the aux build). Per-bucket models alone (+0.003).
  The two do not add up.
- Did not help: graded labels, hard negatives, more negatives, prompt-size weights, rank_xendcg, truncation changes,
  stronger L2, feature fraction, extra_trees, per-prompt calibration features (share with article, median views,
  dispersion), and the structural cluster / within-cluster / article-rank features. Structural features raise recall@50/100
  by about +1 point in some runs but lower MRR, so they are delivered in `block.npy` for reference only.
- Not tried: monotone constraints. The Krillion sits mid-pack on every familiarity axis, so no monotone direction is known.

## Caveats

- Feature importances were not inspected per variant. The claims rest only on CV metrics.
- The aux stack's own randomness (sample and seed) moves MRR by about 0.002. That is as large as its gain. The final
  ensemble averages two builds to soften this.
- `scores.npy` is out-of-fold on dev only (NaN elsewhere). No test-set model was fitted. To produce one, fit aux models
  on all dev folds, using nested OOF for the training rows, and the 10 rankers on all dev prompts.

## Files

- `data/experiments/treetune/scores.npy`: final out-of-fold scores (per-prompt percentile ranks; higher = Krillion).
- `data/experiments/treetune/settings.json`: exact settings.
- `data/experiments/treetune/block.npy` + `columns.json`: 26 label-free structural features for all 4,353,487 rows
  (did not help). Built by `s03_structural.py`.
- `data/experiments/treetune/results_s*.txt`: every result line. `_oof_s09_*.npy`: seed-averaged OOF scores per config.
  `_stack*_fold*.npy`: nested aux features (label-derived, fold-specific: never use them as a plain block).

## Reproduce

```
cd scripts/experiments/treetune
python s06_stack.py build && python s09_confirm.py bin_stack 5
TT_STACK_TAG=b python s06_stack.py build && TT_STACK_TAG=b python s09_confirm.py bin_stack 5
python s10_blend.py _oof_s09_bin_stack_avg5.npy _oof_s09_bin_stackb_avg5.npy   # -> _blend_last.npy (= scores.npy)
```
`common.py:run_cv` mirrors `harness.evaluate` exactly. It reproduces the baseline to the digit (MRR 0.1351).
