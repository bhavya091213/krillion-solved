# Experiment: combine (treetune setup + feature blocks)

Agent: Opus, 2026-12-20. Code: `scripts/experiments/combine/`. Outputs: `data/experiments/combine/`.
All numbers come from development prompts, the harness's 5 folds and exact harness metrics. No test-prompt label or metric was read.

## Bottom line

- **The best model is treetune's setup plus the 25 wikidepth columns.** Treetune's setup is prompt-balanced binary
  LightGBM with 7 leaves, min 200 rows per leaf and 300 rounds, plus the nested-OOF aux stack. The model is an
  ensemble of 5 seeds x 2 aux builds. Ensemble: **top-1 7.4%, top-5 22.3%, top-10 33.3%, recall@50 62.3%,
  recall@100 73.9%, MRR 0.158** (baseline 6.1 / 19.0 / 28.4 / 58.7 / 71.0 / 0.135; treetune 6.7 / 22.5 / 33.0 / 61.8 / 73.1 / 0.152).
- **wikidepth earns its place.** It was noise under the harness setup (lambdarank). On top of the regularised binary
  setup it adds +0.0077 MRR. The gain holds on 10 of 10 paired replicates (paired sd 0.0023). On a prompt bootstrap
  the 95% CI is [+0.0001, +0.015] MRR. The wikidepth columns take 30% of the tree gain. The top ones are
  `wd_total_log`, `wd_app_share`, `wd_chosen_gap_med` and `wd_mobile_share`.
- **Sets under 100 are fixed.** Top-1 there is back to 16.0% (baseline 16.2%, treetune 14.4%) without any special handling.
- **surprise and charm do not earn their place in this setup.** surprise's 12 label-free columns give -0.003 MRR. Its
  lift tables, rebuilt with proper nesting, give -0.002. charm's norms add +0.0004 on top of wikidepth, which is noise.
  Both beat the random-column floor (-0.0055), but neither beats leaving it out.
- **Extras, none of which helped beyond noise:** in-fold feature selection, aux models fed the wikidepth columns, blends
  with lambdarank members (small sets only or all sets), and rank-averaging with the surprise and charm models' scores.

## Leakage check (what is fitted, and how it is nested)

- **Aux stack** (treetune s06 recipe, re-implemented in `cvlib.Aux`): targets are well-known tier / has quip / rare,
  learned from base features. Each fit is identified by its set of training folds. In outer fold i, training fold j's
  values come from a fit on the 3 folds other than i and j. Fold i's values come from a fit on the 4 other folds.
  For `--fit-all`, dev fold j's values come from a fit on the other 4 folds and every non-dev row's values from a fit
  on all 5 dev folds. No prompt's features are shaped by its own labels, and in CV no training row is shaped by the
  held-out fold's labels.
- **surprise's 4 lift columns** in `data/experiments/surprise/block.npy` were fitted out of fold on the harness folds,
  but not nested. A training row's table therefore included the held-out fold. I did not use those columns. I rebuilt
  the same tables (10x10 grid, prompt-weighted, same prior) with the nesting above (`cvlib.Lift`). Those rebuilt tables
  are the "lift" rows below.
- charm's `norms` and all 25 wikidepth columns are label-free. I used only surprise's 12 label-free "cheap" columns.
- The surprise and charm `scores.npy` used in the blend tests are single-model OOF scores. The surprise ones contain the
  non-nested lift, so its blend rows are mildly optimistic as well as tuned on dev. Neither is in the final model.

## Ablation (10 replicates = seeds 3, 11, 12, 13, 14 x aux builds 1, 7; 5 replicates without aux)

A seed sets both the LightGBM seed and the negative sample. "Paired d" is the per-replicate MRR difference against
the reference, with the same seed and build. Its sd shows how consistent the difference is across model randomness.
Prompt-sampling noise is not included (see the bootstrap below).

| config | reps | MRR mean (sd) | paired d vs setup | paired d vs setup+wd25 | r50 mean (sd) | ensemble MRR / r50 / top-1 | ens. top-1 <100 |
|---|---|---|---|---|---|---|---|
| bin, no aux | 5 | 0.1454 (0.0024) | | | 61.1 (0.3) | 0.146 / 60.6 / 6.5 | 14.9 |
| **setup** (bin + aux) | 10 | 0.1478 (0.0014) | 0 | -0.0079 (0.0023) | 61.5 (0.3) | 0.150 / 61.9 / 6.6 | 14.9 |
| setup + 20 random columns | 10 | 0.1422 (0.0022) | -0.0055 (0.0024) | | 60.4 (0.4) | 0.144 / 60.7 / 6.0 | 13.4 |
| + surprise cheap 12 | 10 | 0.1477 (0.0016) | -0.0000 (0.0019) | | 61.5 (0.5) | 0.147 / 61.5 / 6.0 | 13.1 |
| + surprise 12 + nested lift 4 | 10 | 0.1457 (0.0012) | -0.0020 (0.0020) | | 61.4 (0.4) | 0.148 / 61.5 / 6.2 | 13.4 |
| + charm norms 20 | 10 | 0.1469 (0.0013) | -0.0009 (0.0018) | | 61.7 (0.5) | 0.147 / 62.3 / 6.1 | 14.9 |
| + both | 10 | 0.1474 (0.0010) | -0.0003 (0.0017) | | 62.0 (0.4) | 0.150 / 62.4 / 6.8 | 14.7 |
| + both, in-fold selection (gain < 0.2%) | 10 | 0.1460 (0.0016) | -0.0018 | | 61.9 (0.3) | 0.149 / 62.6 / 6.6 | 14.7 |
| + both + wd8 (mobile + languages) | 10 | 0.1521 (0.0021) | +0.0043 (0.0027) | | 62.2 (0.2) | 0.152 / 62.3 / 6.7 | 13.4 |
| + both + wd25 | 10 | 0.1526 (0.0024) | +0.0048 (0.0021) | -0.0031 | 62.5 (0.3) | 0.152 / 62.4 / 6.4 | 14.4 |
| + wd8 | 10 | 0.1543 (0.0019) | +0.0065 | -0.0014 (0.0026) | 61.9 (0.3) | 0.158 / 62.3 / 7.4 | 16.0 |
| **+ wd25 (final)** | 10 | **0.1557 (0.0019)** | **+0.0079 (0.0023)** | 0 | 62.2 (0.5) | **0.158 / 62.3 / 7.4** | **16.0** |
| + wd25, no aux | 5 | 0.1546 (0.0014) | | (-0.0011) | 61.9 (0.4) | 0.155 / 62.0 / 7.1 | 14.9 |
| + wd25 + charm | 10 | 0.1561 (0.0020) | | +0.0004 (0.0025) | 62.2 (0.3) | 0.160 / 62.2 / 7.6 | 16.8 |
| + wd25 + surprise cheap | 10 | 0.1524 (0.0022) | | -0.0032 (0.0033) | 62.3 (0.6) | 0.153 / 62.7 / 7.0 | 14.7 |
| + wd25 + nested lift | 10 | 0.1539 (0.0015) | | -0.0018 (0.0016) | 61.8 (0.5) | 0.154 / 62.2 / 6.9 | 14.4 |
| + wd25, in-fold selection | 10 | 0.1556 (0.0017) | | -0.0001 (0.0023) | 62.3 (0.4) | 0.157 / 62.6 / 7.3 | 15.2 |
| + wd25, aux models also see wd25 | 10 | 0.1549 (0.0019) | | -0.0008 (0.0026) | 61.2 (0.3) | 0.158 / 61.4 / 7.3 | 16.0 |
| + charm + wd8 | 10 | 0.1535 (0.0018) | | -0.0021 (0.0023) | 62.1 (0.5) | 0.156 / 61.5 / 7.0 | 15.2 |
| + surprise + lift + wd8 | 10 | 0.1509 (0.0014) | | -0.0047 (0.0023) | 62.0 (0.2) | 0.153 / 62.6 / 6.8 | 13.6 |
| lambdarank (harness params), base | 5 | 0.1362 (0.0022) | | | 58.8 (0.3) | 0.142 / 59.2 / 6.5 | 16.5 |
| lambdarank + wd25 | 5 | 0.1401 (0.0020) | | | 59.7 (0.4) | 0.145 / 60.3 / 6.8 | 17.0 |
| lambdarank + surprise + nested lift | 5* | 0.1397 (0.0053) | | | 58.2 (0.7) | 0.143 / 59.3 / 6.8 | 17.3 |
| lambdarank + wd25 + surprise + lift | 5* | 0.1446 (0.0036) | | | 59.7 (0.7) | 0.149 / 60.8 / 6.6 | 17.5 |

\* These two runs list 10 replicates in `ablation.jsonl`, but each seed appears twice (a since-fixed loop ran over aux
builds even without aux), so they are really 5 distinct models.

Prompt bootstrap (2,000 resamples of the 1,274 dev prompts, paired, ensemble scores; `boot.py`):

| comparison | dMRR [95% CI] | d recall@50 [95% CI] | d top-1 [95% CI] |
|---|---|---|---|
| setup vs harness baseline | +0.015 [+0.003, +0.027] | +3.1 [+1.3, +5.0] | +0.5 [-0.9, +2.0] |
| setup + wd25 vs setup | +0.008 [+0.000, +0.015] | +0.5 [-1.0, +1.9] | +0.8 [-0.3, +1.9] |
| setup + wd25 vs harness baseline | +0.023 [+0.010, +0.036] | +3.6 [+1.6, +5.7] | +1.3 [-0.3, +2.9] |
| + charm vs setup + wd25 | +0.002 [-0.003, +0.007] | -0.2 [-1.3, +0.9] | +0.2 [-0.6, +1.1] |
| aux vs no aux (both with wd25) | +0.003 [-0.003, +0.009] | +0.3 [-0.9, +1.5] | +0.2 [-0.7, +1.2] |

### Blends (post-hoc, weights picked on dev CV, so optimistic; `blends.py`, `blends2.py`)

| main model | blend | MRR | r50 | top-1 | top-1 <100 |
|---|---|---|---|---|---|
| setup | none | 0.150 | 61.9 | 6.6 | 14.9 |
| setup | lambdarank base, sets <100 only, w 0.75 | 0.153 | 61.7 | 7.2 | 17.0 |
| setup | surprise harness scores, w 0.4 | 0.157 | 61.1 | 7.5 | 16.8 |
| setup + wd25 | none | 0.158 | 62.3 | 7.4 | 16.0 |
| setup + wd25 | best of 24 lambdarank cells (lr+surprise, rest w 0.2) | 0.160 | 62.3 | 7.5 | 16.0 |
| setup + wd25 | lambdarank base, sets <100 only, w 0.5 / 0.75 | 0.155 / 0.157 | 62.4 / 62.5 | 7.1 / 7.6 | 15.2 / 16.8 |

Blends helped the plain setup because its small-set top-1 was weak. Once wikidepth fixed that, the best blend cell
adds only +0.002, the best of 24 tries. That is selection noise, so the final model uses no blend.

### Final model by set size (ensemble)

| set | n | top-1 | top-10 | r50 | MRR | baseline top-1 / treetune top-1 / treetune MRR |
|---|---|---|---|---|---|---|
| under 100 | 382 | 16.0 | 63.4 | 96.9 | 0.307 | 16.2 / 14.4 / 0.295 |
| 100-999 | 609 | 4.8 | 26.1 | 58.0 | 0.119 | 2.3 / 4.6 / 0.118 |
| 1k-10k | 245 | 1.6 | 8.6 | 26.1 | 0.042 | 0.8 / 0.8 / 0.033 |
| over 10k | 38 | 0.0 | 5.3 | 18.4 | 0.013 | 0.0 / 0.0 / 0.012 |

## Which components earn their place

- **Earn it:** the binary prompt-balanced small-tree setup (+0.015 MRR over the harness, CI excludes 0) and the 25
  wikidepth columns (+0.008, CI just excludes 0, consistent across all replicates). The full 25 columns edge out the
  mobile/language subset (+0.0014, noise), so all 25 stay.
- **Marginal, kept:** the nested aux stack (+0.001 single-replicate mean, +0.003 ensemble, CI includes 0). It is kept
  because it is cheap (16 fits of 5 s per build) and was positive in treetune too.
- **Do not earn it:** surprise's cheap columns and its lift tables (both negative in the binary setup, positive only
  under lambdarank, where surprise found them). charm norms (noise). Feature selection. Small-set or all-set
  lambdarank blends. Rank-averaging with the surprise and charm scores.

## Final settings (`data/experiments/combine/settings.json`)

- Features: 25 base columns, all 25 columns of `data/experiments/wikidepth/block.npy`, and 3 nested aux logits.
- Ranker: LightGBM binary, lr 0.05, 7 leaves, min_data_in_leaf 200, feature/bagging fraction 0.8 (bagging_freq 1),
  lambda_l2 5, 300 rounds. Per training prompt: all Krillions plus 400 uniformly sampled others. Weights: Krillions
  1/n_krillion and others 1/n_negatives, so each prompt counts once.
- Aux: binary, lr 0.1, 15 leaves, min_data_in_leaf 100, 150 rounds. Training rows per prompt: up to 300 "special"
  rows (quip, Krillion or well-known) plus 300 random rows. RNG seed = build x 1000 + bitmask of the training folds.
- Ensemble: seeds 3, 11, 12, 13, 14 x aux builds 1, 7 (10 models). Raw logits are averaged and converted to
  per-prompt percentile ranks.

## Reproduce

```
cd scripts/experiments/combine
python final.py                 # (a) CV: prints harness table, writes scores.npy + settings.json (~4 min, 6 threads)
python final.py --fit-all       # (b) writes scores_all.npy for every row; prints no metric (~2.5 min)
python ablate.py setup setup_wd25 wd25_charm ...   # any config in ablate.CONFIGS; appends to ablation.jsonl
python table.py setup_wd25      # ablation table with paired deltas
python boot.py setup setup_wd25 # paired prompt bootstrap
```

**Hook for new features** (for example the satisfaction model):
- `python final.py --block satisfaction` adds `data/experiments/satisfaction/block.npy` as a feature block.
  Any path also works: `--block D:\path\x.npy` or `--block x.npy:col1,col2`.
- `python final.py --blend satisfaction:0.3` rank-averages `data/experiments/satisfaction/scores.npy` at weight 0.3.
- Add `--fit-all` to either one for test-row scores, and `--tag _sat` to keep the outputs apart.
- Use `--block` only for label-free columns, or for columns that are already nested the way described above. A
  label-fitted score that is only plain OOF on the harness folds leaks into the training rows if it is used as a
  feature. Such a score belongs in `--blend`. For `--fit-all`, the blend file must have test-row values from a model
  fitted on dev prompts only.

## Files

- `data/experiments/combine/scores.npy`: final OOF scores, per-prompt percentile ranks, dev rows only (NaN elsewhere).
  Harness `evaluate_scores` gives MRR 0.1576.
- `data/experiments/combine/scores_all.npy`: fit-all scores for all 4,353,487 rows. Non-dev rows come only from models
  fitted on dev prompts. Dev rows are in-sample, so use `scores.npy` for anything on dev. Not evaluated.
- `settings.json`, `settings_fitall.json`: exact settings and feature names. `ablation.jsonl`: every ablation run
  (per-replicate MRR, ensemble metrics by set size). `cache/oof_<config>.npy`: replicate-mean OOF logits per config.
  `cache/aux_*.npz`: the nested aux predictions, keyed by build and training folds (label-derived and fold-specific,
  so never use them as a plain block).
- Code: `cvlib.py` (data, nesting, aux, lift, rankers), `pipeline.py` (CV / fit-all runner, blends), `final.py`,
  `ablate.py`, `table.py`, `boot.py`, `blends.py`, `blends2.py`.

## Could not verify

- Whether the wikidepth gain holds on the locked test prompts. Under the harness setup it was noise, and its CI here
  only just excludes zero, so treat it as likely but not certain.
- The ablation reuses the same 5 folds throughout. The bootstrap covers prompt sampling, but not fold assignment.

## Blending in the satisfaction models

Agent: Opus, 2026-12-20. Code: `scripts/experiments/combine/satblend.py`. Log: `data/experiments/combine/satblend.log`.
Dev prompts only, harness metrics. No test-prompt label or metric was read.

**Verdict: neither satisfaction model adds anything on top of combine. No `scores_sat.npy` or `scores_all_sat.npy` was
written. The final model stays `scores.npy` / `scores_all.npy`.**

Setup. Both models are label-fitted scores that are only plain out-of-fold, so they go in as post-hoc rank blends,
never as features.
- Bi-encoder: `sat_bi_k` (column 0 of `satisfaction/block.npy`, bi fullF), extracted to `combine/sat_bi_k.npy`. The blend
  is `(pct(combine) + wb * pct(bi)) / (1 + wb)`, the same as `final.py --blend combine/sat_bi_k.npy:wb`.
- Cross-encoder: `satisfaction/scores.npy` (cross g1). It is finite only on each dev prompt's top-100 of the OLD tree
  scores. Rows outside that shortlist keep their place. Inside the shortlist, the cross term is combine's own
  percentiles for those rows, reordered by the cross score. The plain `rank_blend` variant (NaN rows rank last in the
  cross term) was also tried. Its best weight was 0 too.
- Weights: "dev-tuned" means the best of the grid on all 5 folds, which is optimistic. "Nested" means the best on 4 folds,
  applied to the 5th. Grids: wb in {0, .05, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1}, wc in {0, .05, .1, .15, .2, .3, .4, .5, .7}.

| variant | top-1 | top-10 | r50 | MRR | top-1 <100 / 100-999 / 1k-10k / >10k |
|---|---|---|---|---|---|
| combine alone | 7.4 | 33.3 | 62.3 | 0.1576 | 16.0 / 4.8 / 1.6 / 0.0 |
| bi alone | 5.4 | 26.5 | 58.4 | 0.1227 | 13.1 / 2.8 / 0.4 / 2.6 |
| cross alone (combine order outside the shortlist) | 4.6 | 23.9 | 56.9 | 0.1128 | 9.7 / 3.0 / 0.8 / 2.6 |
| combine + bi, dev-tuned wb 0.1 | 7.6 | 32.6 | 62.2 | 0.1581 | 15.7 / 5.4 / 1.6 / 0.0 |
| combine + bi, nested (picks 0.1, 0, 0.1, 0.1, 0) | 7.3 | 33.0 | 62.4 | 0.1568 | 16.0 / 4.6 / 1.6 / 0.0 |
| combine + cross, dev-tuned / nested | best wc = 0 in every fold | | | 0.1576 | |
| 3-way, dev-tuned (wb 0.1, wc 0.05) | 7.6 | 33.0 | 62.0 | 0.1583 | 15.7 / 5.7 / 0.4 / 2.6 |
| 3-way, nested (picks (0.1, 0) once, (0.1, 0.05) four times) | 7.5 | 33.0 | 62.2 | 0.1566 | 16.0 / 5.3 / 0.8 / 0.0 |

The bi-encoder MRR curve falls steadily for wb >= 0.15 (0.1439 at wb 1). A finer probe below the grid was jagged:
bi 0.02 / 0.04 / 0.06 / 0.08 / 0.12 gave 0.1590 / 0.1578 / 0.1574 / 0.1576 / 0.1568, and cross 0.01 / 0.02 / 0.03 / 0.04
gave 0.1583 / 0.1585 / 0.1593 / 0.1566. That is selection noise, not a peak.

Paired prompt bootstrap against combine alone (2,000 resamples, seed 0):

| comparison | dMRR [95% CI] | d r50 | d top-1 |
|---|---|---|---|
| + bi, dev-tuned | +0.0005 [-0.0039, +0.0049] | -0.2 [-0.9, +0.7] | +0.2 [-0.5, +0.9] |
| + bi, nested | -0.0008 [-0.0039, +0.0024] | +0.1 [-0.5, +0.7] | -0.1 [-0.5, +0.4] |
| 3-way, dev-tuned | +0.0006 [-0.0053, +0.0065] | -0.3 [-1.2, +0.5] | +0.2 [-0.7, +1.2] |
| 3-way, nested | -0.0010 [-0.0067, +0.0045] | -0.2 [-0.9, +0.7] | +0.1 [-0.8, +1.0] |
| cross's extra over bi (nested) | -0.0002 [-0.0050, +0.0043] | -0.2 [-0.7, +0.3] | +0.2 [-0.5, +0.9] |

Reading. Against the old harness tree, each satisfaction model gave about +0.006 MRR and the 3-way blend +0.013.
Against combine they give nothing. combine's binary setup and wikidepth columns seem to have absorbed whatever the
text models added: small-set top-1 is the tree's former weak spot and the text models' only strength, and combine
already reaches 16.0% there. A stale shortlist does not explain the cross-encoder's result. 75.7% of combine's top-100
rows fall inside the old shortlist. In 90.4% of the prompts whose best Krillion is in combine's top-100, that Krillion
was scored by the cross-encoder. Even so, its best weight is 0 in every fold.

Reproduce (from `scripts/experiments/combine/`, about 30 s, numpy only):

```
python satblend.py              # prints the table and the bootstraps above; writes only sat_bi_k.npy
python satblend.py --write 0.1  # (not done) would write scores_sat.npy (dev OOF) and scores_all_sat.npy
```

## Adding the language-model block

Agent: Sonnet, 2026-12-20. Dev prompts only, same 10 runs (seeds 3, 11, 12, 13, 14 x aux builds 1, 7) and same ablation
machinery. Configs `wd25_lm` and `wd25_lm4` in `ablate.py`; log `data/experiments/combine/ablate_lm.log`. `scores.npy`,
`scores_all.npy` and the settings files were not touched; no `--fit-all`. The block
`surprise/block_lm_distilgpt2.npy` is label-free (distilgpt2 log-probs). `lm4` = `lm_total`, `lm_mean`, `lm_total_pct`,
`lm_mean_pct` (columns 0, 1, 7, 8).

| config | MRR mean (sd) | paired d vs setup + wd25 (sd) | runs d > 0 | r50 mean | ensemble top-1 / top-10 / r50 / MRR |
|---|---|---|---|---|---|
| setup + wd25 (final) | 0.1557 (0.0019) | 0 | | 62.2 | 7.4 / 33.3 / 62.3 / 0.1576 |
| + lm, all 11 columns | 0.1598 (0.0025) | +0.0041 (0.0033) | 8 of 10 | 63.3 | 7.4 / 33.4 / 63.6 / 0.1608 |
| + lm, 4 columns | 0.1599 (0.0019) | +0.0042 (0.0014) | 10 of 10 | 63.1 | 7.8 / 32.6 / 63.9 / 0.1614 |

Paired prompt bootstrap (2,000 resamples, ensemble vs `oof_setup_wd25`, which is the 10-model ensemble behind `scores.npy`):

| comparison | dMRR [95% CI] | d recall@50 [95% CI] | d top-1 [95% CI] |
|---|---|---|---|
| + lm 11 vs setup + wd25 | +0.0031 [-0.0032, +0.0097] | +1.3 [-0.1, +2.6] | +0.0 [-1.0, +1.0] |
| + lm 4 vs setup + wd25 | +0.0038 [-0.0028, +0.0108] | +1.6 [+0.2, +2.8] | +0.4 [-0.6, +1.4] |

Verdict: a small, consistent gain of about +0.004 MRR, under the +0.005 noise bar, and the MRR interval includes 0. The
recall@50 gain (+1.3 to +1.6 points) is the larger signal and the 4-column CI excludes 0, but top-10 and top-1 do not
move. Not adopted into the final model; candidate for a later run if recall@50 is the target.
