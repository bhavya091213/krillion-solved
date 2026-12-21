# ranker16: training the tier model for "deep cut within 16 tries"

Agent: Opus, 2026-12-20. No language model. Code `scripts/experiments/ranker16/`, outputs
`data/experiments/ranker16/` (git-ignored; `results.json` holds every number below).

## Bottom line

- **The large gains are mostly a label leak, not a better objective.** Multiclass models trained on the
  hard rows looked very strong (best: `msall_big`, P500 at 16 tries 6.2% -> 13.0%, +6.8 +- 1.6, mean game
  +45; chosen in every fold by a cross-fitted pick). The gain shrinks as capacity falls and almost goes away
  when the leave-one-out count features are dropped.
- **The leak:** `n_common / n_rare / n_deep / n_kr / share_common / share_kr` (the answer's tier counts over
  all dev prompts minus this prompt's own label) and `log_np` (prompts accepting the answer, minus this one)
  are leave-one-out target encodings. For one answer the value is exactly 1 lower when the row is a
  positive. Answer-level features (zipf, pv0-3, lengths) identify the answer, so deep trees can read the label
  back. Fold-honest training does not stop this, because the totals include the test prompt's labels. In
  live play the new prompt is never in the counts, so the signal does not exist there.
  **points2 is exposed too:** retrained without these 7 features it drops from 270 to 253 mean game at 6
  tries (P500 1.0 -> 0.7). So part of points2's offline score is probably leak, plus a train/serve skew live.
- **Like for like** (both without the leaky features), training on the hard rows still helps the mean:
  `msall_big_noloo` vs `p2_noloo` gives mean game +21 +- 9 / +23 +- 9 / +20 +- 9 at 6 / 10 / 16 tries (clean),
  +17..+20 on eval300 and +20..+29 on the 152 real games. P500 is within noise: clean +0.3 +- 0.2 /
  +1.1 +- 0.6 / +2.1 +- 1.1, eval300 -0.1 / +0.7 / +0.4 (SE 0.3-1.6), games +0.7 / +0.7 / -0.7 (SE 1.1-1.7).
- Nothing was saved to `data/models/points3r/`: no variant is a proven, leak-free winner. The next step is
  the proper fix below, then rerunning this comparison.

## Set-up

- **Reproduction:** `r16_repro.py` refits the 5 points2 fold models (same `train.npz` rows, weights,
  features, folds, `points_model.BASE`, 200 rounds; 3 threads). Max |P - points2 OOF| = 0.0002 (float16
  storage). The evaluation code (`r16_evalcore.py`) gives points2 39.2 points per round on the 300 eval
  prompts at 6 tries, plus the harness numbers (clean P500 1.0 / 3.1 at 6 / 10 tries, mean 270 / 312; games
  1.3%).
- **Rows:** every variant re-ranks the `binfeat` rows of each dev prompt (`points3_binfeat.py`: union of the
  top 300 by P(accepted), P(deep+) and points value under points2 OOF; about 430 per prompt, 546k rows). That
  set holds every guess points2 would make. `top300` = the top 300 by points value.
- **Policies:** `dp` = points2's policy (sequence DP, points utility, rule factor, 1 safe last try) on the
  variant's probabilities. `rank` = first T by the ranker score (rule-failing rows last). `rank+safe` = first
  T-1 by the score plus the points2 P(accepted) safe try.
- **Metrics:** pools, convolution, paired bootstrap (300 resamples, same for all rows) as in
  `points3_report`/`manyrep`; games = 152 real games, paired SE per game.
- **Ranking measures** (clean pool) use the variant's order score (points value for probability models,
  which is not the DP's play order): deep+ in top 6 / 16 / 50, mean (median) rank of the first deep+ (capped at
  500), and the share of prompts whose first accepted row in the top 16 is common or rare.

## Results

P500 % (d vs points2 +- paired SE) / mean game. All variants except the `noloo` ones use the 30 features,
including the leaky ones.

| variant | clean T6 | clean T10 | clean T16 | eval300 T16 | games T16 | deep+ top 6/16/50 | first deep | low first@16 |
|---|---|---|---|---|---|---|---|---|
| points2 dp | 1.0 / 270 | 3.1 / 312 | 6.2 / 342 | 4.8 / 330 | 11.2 / 360 | 30 / 46 / 64 | 111 (22) | 48 |
| lambdarank 0/0/1/3/4 trunc 16, rank+safe | 1.8 (+0.8+-0.4) / 295 | 3.8 (+0.6+-0.8) / 331 | 6.5 (+0.3+-1.3) / 362 | 5.9 (+1.1+-1.7) / 355 | 9.2 (-2.0+-2.7) / 365 | 41 / 56 / 72 | 93 (11) | 32 |
| same, calibrated (cal2) + dp | 1.9 (+0.9+-0.4) / 288 | 4.0 (+0.8+-0.8) / 322 | 8.0 (+1.9+-1.3) / 359 | 7.2 (+2.3+-1.7) / 351 | 11.8 (+0.7+-2.0) / 363 | | | |
| lambdarank trunc 50, rank | 2.1 (+1.2+-0.5) / 302 | 3.9 (+0.8+-0.8) / 333 | 6.4 (+0.2+-1.2) / 362 | 5.8 (+1.0+-1.5) / 352 | 7.2 (-3.9+-2.4) / 359 | 39 / 57 / 71 | 94 (12) | 35 |
| lambdarank gains 0/0/1/3/3, rank | 2.0 (+1.1+-0.5) / 295 | 4.0 (+0.9+-0.9) / 333 | 6.3 (+0.1+-1.3) / 361 | 6.1 (+1.2+-1.6) / 355 | 6.6 (-4.6+-2.7) / 354 | 39 / 54 / 71 | 94 (12) | 34 |
| lambdarank, common gain -0.5 | 0.0 / 150 | 0.0 / 174 | 0.0 / 192 | 0.0 / 179 | 0.0 / 190 | 15 / 34 / 57 | 123 (36) | 63 |
| rank_xendcg, rank | 1.0 (+0.1+-0.3) / 273 | 2.1 (-1.0+-0.6) / 305 | 3.2 (-3.0+-1.0) / 330 | 2.7 (-2.1+-1.4) / 319 | 2.6 (-8.6+-2.5) / 325 | 35 / 52 / 69 | 100 (16) | 38 |
| binary deep+ & binary low, combined, dp | 2.0 (+1.1+-0.4) / 299 | 5.1 (+2.0+-0.8) / 336 | 9.8 (+3.6+-1.4) / 369 | 9.0 (+4.1+-1.9) / 361 | 11.8 (+0.7+-2.5) / 364 | 32 / 47 / 66 | 110 (20) | 51 |
| two-stage multiclass on top300 (ms300), dp | 2.1 (+1.1+-0.4) / 300 | 4.9 (+1.8+-0.8) / 336 | 7.8 (+1.6+-1.2) / 360 | 7.3 (+2.5+-1.5) / 353 | 13.2 (+2.0+-2.5) / 364 | 33 / 46 / 65 | 110 (21) | 47 |
| ms300, 63 leaves, 800 rounds | 3.1 (+2.1+-0.7) / 313 | 6.2 (+3.0+-1.0) / 347 | 10.9 (+4.7+-1.4) / 377 | 9.0 (+4.2+-2.0) / 363 | 13.8 (+2.6+-2.5) / 383 | 36 / 50 / 67 | 107 (17) | 48 |
| multiclass on all hard rows (msall), dp | 2.4 (+1.4+-0.5) / 307 | 5.9 (+2.8+-0.9) / 344 | 8.8 (+2.6+-1.2) / 365 | 8.3 (+3.4+-1.7) / 358 | 12.5 (+1.3+-2.5) / 369 | 34 / 49 / 66 | 106 (18) | 47 |
| msall_big (63 leaves, 800 rounds) | 3.5 (+2.6+-0.7) / 323 | 7.2 (+4.1+-1.1) / 355 | 13.0 (+6.8+-1.6) / 388 | 11.0 (+6.1+-2.5) / 375 | 15.1 (+3.9+-2.3) / 391 | 36 / 51 / 67 | 103 (15) | 49 |
| msall, inner-fold early stopping | 1.6 (+0.6+-0.3) / 289 | 4.8 (+1.7+-0.8) / 335 | 9.1 (+2.9+-1.3) / 366 | 8.4 (+3.5+-1.8) / 358 | 12.5 (+1.3+-1.6) / 367 | | | |
| stacked multiclass (features + nested P), top300 | 1.9 (+0.9+-0.4) / 292 | 3.7 (+0.6+-0.7) / 319 | 7.8 (+1.6+-1.1) / 356 | 6.3 (+1.4+-1.4) / 344 | 13.8 (+2.6+-2.6) / 362 | | | |
| stacked lambdarank + cal2, dp | 1.4 (+0.5+-0.3) / 281 | 3.7 (+0.6+-0.7) / 320 | 6.3 (+0.1+-1.0) / 345 | 5.1 (+0.2+-1.2) / 336 | 9.9 (-1.3+-2.1) / 353 | 39 / 53 / 70 | 97 (13) | 32 |
| CV-chosen variant (fold-wise pick of 14) | = msall_big in all 5 folds | | | | | | | |
| **points2 recipe without leaky features** | 0.7 (-0.3+-0.2) / 253 | 2.0 (-1.2+-0.6) / 292 | 4.6 (-1.5+-1.0) / 331 | 5.4 (+0.6+-1.4) / 332 | 9.2 (-2.0+-2.0) / 336 | 28 / 42 / 61 | 114 (27) | 48 |
| **msall_big without leaky features** | 1.0 (+0.0+-0.3) / 274 | 3.0 (-0.1+-0.7) / 315 | 6.8 (+0.6+-1.2) / 351 | 5.8 (+1.0+-1.5) / 341 | 8.6 (-2.6+-1.8) / 356 | 30 / 46 / 62 | 110 (24) | 49 |

Readings, all subject to the leak:
- **Rankers order better but play worse than the DP.** Lambdarank has the best ranking measures (deep+ in
  top 6: 41% vs 30%; low answer first in the top 16: 32% vs 48%). It wins at 6 tries but not at 16, because
  pure score order ignores P(accepted), and the cascade DP needs it. Truncation 16 vs 50 and gains
  0/0/1/3/4 vs 0/0/1/3/3 make no difference. A negative gain for common breaks lambdarank (ideal DCG is
  built from label order). rank_xendcg is worse.
- **Calibration:** a small multiclass model on [score, score - prompt max, log rank] (`cal1`) loses at 16
  tries (-2.5 +- 1.2). Adding log points2 P (`cal2`) and using the DP is the best way to use a ranker. Order
  from the ranker plus the safe try from the multiclass model (`rank+safe`) equals `rank`.
- **Stacking** (nested properly: 20 first-stage fits) adds nothing over the plain hard-row model.
- **Capacity** is what moves the leaky numbers (31 -> 63 leaves, 400 -> 800 rounds: +4 points of P500).
  Inner-fold early stopping on log-loss picks 115-380 rounds. That pattern is what a label leak looks like.

## Feature importance and error analysis (ms300_big; points2 in brackets)

- **Deep+ vs common/rare among accepted top-300 rows** is already well separated: AUC 0.885 for points2's
  P(deep+ | accepted), 0.893 for a dedicated model. The signal comes from `nb_mean_group` and `nb_deep` (how
  similar prompts tiered the answer; gain share 0.34 and 0.13), then `share_common`, `n_rare` and page views
  `pv0`/`pv1`. The bottleneck is acceptance, not tier.
- **Prompts whose first deep+ ranks beyond 50:** 190 of 574 clean (points2 209). 76 have no deep+ in the
  ~430-row set at all, and 105 have nothing accepted in the top 16. Rate by list size: < 100 answers 43%
  (47%), 100-999 33% (35%), 1k+ 21% (27%). By parser category: franchise 41% (46%), type 35% (36%), fact
  31% (39%), association 32%, spelling 14%. Typical cases are small closed classes (an NBA team, a Greek
  god, a Studio Ghibli film, a Shakespeare play, a river in Europe), where the deep cuts are the obscure
  members of a well-defined set.
- **So the most useful new features:** class membership (Wikidata type and instance-of checks) to get
  on-topic candidates into the top, then within-class popularity, which decides deep vs common inside a
  closed set. Fact constraints matter next (fact prompts improved most here but are still 31%).

## Not done / caveats

- **Proper leak fix (not done):** recompute the count features per outer fold with the test fold's prompts
  removed from the totals. Test rows get counts over the training folds only; training rows get those counts
  minus their own label, which is what live serving sees. Rows need their answer ids (norms). `binfeat.npz`
  and `train.npz` do not store them, so this needs one candidate-regeneration pass (~15 min, a copy of
  `points3_binfeat.py` storing `g["norms"]`). Ideally the binfeat row selection is also redone with the fixed
  points2. Same fix for `log_np` and for the acceptance pre-rank model (`accept.py` uses the same
  leave-one-out `log_np`).
- **Acceptance pre-rank retrain per fold (item 6):** not done. It needs a full candidate rebuild and
  points2 refit, and is better done together with the fix above.
- Ranker calibration fits the map for fold j on other folds' OOF scores; those rankers saw fold j's labels
  (second-order). The row set was chosen with the (leaky) points2 OOF P.
- Lambdarank and the binary models also use the leaky features; only the multiclass pair was rerun without
  them.

## Files

`r16_common.py` (row table), `r16_repro.py`, `r16_models.py` (variants), `r16_calib.py`, `r16_stack.py`
(nested first stage + stacking), `r16_ens.py`, `r16_evalcore.py`, `r16_eval.py`, `r16_cvpick.py`,
`r16_analysis.py`, `r16_noloo.py`. Data: `rows.npz`, `var_*.npz` (OOF scores/P), `folds/*.txt`,
`nested.npz`, `results.json`, `analysis_*.json`, `cvpick.json`, logs.
