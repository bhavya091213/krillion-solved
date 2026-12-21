# Refit of the tier model, judged by era (points5)

Agent: Opus, 2026-12-21. No language model, no GPU (CPU pool), no locked-test prompt used for training or evaluation.
Code `scripts/live/points5_*.py` (new files only), data `data/live/points5/`, models `data/models/points5/` (git-ignored).
Follows [leak-fix](leak-fix.md); harness and policy as in [target-500](target-500.md) (points2 policy: DP on the points
utility, rule factor x0.02, one safe last try, rule-first cull unchanged).

## Bottom line

- **The game drifted and the dev set barely covers today's era.** Dev has 410 prompts from days 1-60, 412 from
  61-120, only **42 from days 121-156** and 410 unlimited. The locked test holds 210 of the 252 prompts of days
  121-156. Any recent-era number on dev has a wide error bar.
- **Primary metric (fixed from here on): archive days 101-156 (182 dev prompts, pool `R`), fold-honest OOF, 16 tries,
  P(500+) and mean game; forward-in-time check (train on days < 121 + unlimited, test on the 42 days-121-156
  prompts) as confirmation.** Pooled dev (all 1,274) is reported as a guard: a change must not lose there.
- **Baseline by era (points4 leak-free, 16 tries): recent era R 6.2% / 358, days 121-156 3.6% / 332 (n = 42),
  days 61-120 4.8% / 345, days 1-60 3.0% / 312, unlimited 2.8% / 307, pooled 3.5% / 321.** Recent prompts score
  higher (bigger lists), so pooled numbers understate today's play, as expected.
- **Chosen configuration: `hardera`** = 30 points features + 4 topic features, hard training rows (nested first
  stage), sample weights favouring recent days, the 7 count columns kept, no recalibration. On the primary metric:
  **9.6% / 374 vs 5.7% / 352 for the refitted reference (+3.9 +- 2.7 P500, +21 +- 16 mean)**; pooled 3.6% / 319, no
  change (+0.1 +- 0.5, -0.2 +- 6.3). Forward-in-time on the 42 newest prompts: forward-trained `hardera` 12.2% / 385
  vs forward-trained reference 8.6% / 370 (+3.6 +- 6.4, +15 +- 32). Same sign everywhere, but **only 1.4 SE on the
  primary metric: suggestive, not proven.** The gain comes from the era weights; topic features and hard rows alone
  do nothing measurable.
- **Recalibration (isotonic) hurts** (pooled -6 to -13 mean game, about 2 SE) and is not used. On recent prompts the
  models are actually under-confident on acceptance (predict 0.21, observe 0.25 on the chosen guesses).
- **Adaptive, learned update on `hardera`, 16 tries: R 9.5% / 372 -> 12.6% / 401 (+3.1 +- 2.7, +28 +- 12 mean);
  pooled 3.6 / 320 -> 4.2 / 334 (+0.6 +- 0.5, +14.5 +- 6.3).** Recommended over fixed order. (Source rule f0.3: R +4.6
  +- 2.7 / +34, but pooled only +0.1 / +10; at 30 tries learned +8.2 on R and +3.5 pooled vs src +2.1 / +1.2.)
- **Serving models trained** for `hardera` on dev prompts only, with matching history definition
  (`data/models/points5/`, `meta.json`). **Decision needed on the history pack** (section 6): dev-only history loses
  almost all recent-era answer lists.

## 1. Era evaluation of the leak-free baseline (points4 `all.npz`)

`points5_eval.py baseline`. Games: 7 independent rounds drawn from the era's prompts (exact convolution); SE from
300 bootstrap resamples of the era's prompts. Mix = round outcome none / common / rare / deep / K (%).

| tries | R days 101-156 (182) | A3 days 121-156 (42) | A2 days 61-120 (412) | A1 days 1-60 (410) | U unlimited (410) | all (1,274) |
|---|---|---|---|---|---|---|
| 6 | 0.8 +- 0.5 / 275; none 37 | 0.5 +- 0.8 / 252; none 43 | 0.3 +- 0.1 / 244; none 38 | 0.4 +- 0.2 / 244; none 38 | 0.4 +- 0.2 / 232; none 44 | 0.4 +- 0.1 / 240; none 40 |
| 10 | 3.2 +- 1.5 / 330; none 29 | 2.3 +- 2.6 / 304; none 36 | 1.8 +- 0.6 / 305; none 30 | 0.9 +- 0.3 / 268; none 35 | 1.5 +- 0.5 / 278; none 37 | 1.4 +- 0.3 / 285; none 34 |
| 16 | 6.2 +- 2.6 / 358; none 27 | 3.6 +- 3.5 / 332; none 33 | 4.8 +- 1.3 / 345; none 25 | 3.0 +- 0.9 / 312; none 29 | 2.8 +- 0.8 / 307; none 33 | 3.5 +- 0.5 / 321; none 29 |

Full mixes, medians and real complete games per era are in `data/live/points5/era_baseline.json` (few complete
dev games exist in the recent era: most of those days have locked-test rounds). `noloo` (no count columns) gives
R 7.5 / 366 and A3 10.1 / 368 at 16 tries: within noise of `base`.

Forward-in-time reference (42 prompts of days 121-156, 16 tries): the reference recipe trained on days < 121 +
unlimited scores 8.6% / 370, the random-fold reference on the same prompts 3.6% / 323 (-5.0 +- 7.5): training
without the recent era does not hurt these prompts; the forward check is not more pessimistic than random folds.

## 2. Data path

`points5_build.py`: the points4 path regenerated with a CPU pool (history norms only). Check against points4 fold 0:
99.5-99.9% candidate overlap per prompt (97.7% worst), all 30 features identical except the two cosine ranks
(max diff 0.02, fp16 vs fp32). Refitted `ref` vs points4 `base`: +0.0 +- 0.5 P500 pooled, -0.5 +- 2.1 on R.
Per split it stores full evaluation rows (37 features: 30 points + `gap_top1`, `in_top1`, `in_top3`,
`log_size_ratio` + `nb1_logsize`, `nb10_wlogsize`, `nb5_day`, all from neighbour provenance and neighbours' list sizes
/ days, never from the prompt's own answers) and, for training prompts, the random sample (600 pos / 1,200 neg,
inverse-probability weights) plus the top 1,000 rows by acceptance score. Splits: folds 0-4, `fwd` (history and
training = dev days < 121 + unlimited, new acceptance model), `serve` (all dev). The CV cap is points4 `accept_f<f>`
(as the reference; it saw the training prompts, not the evaluated ones).

Hard rows (`points5_fit.py`): per outer split, a first-stage multi5 (34 features, random rows, 100 rounds) fitted on
the other inner folds scores the top-1,000 rows of each training prompt; its top 300 by P(accepted) enter with
weight 1, plus the random rows outside that top 300 with their weights. This is a variance-reduced sample of the
same population (calibration preserved), unlike ranker16's hard-row sets, which changed the emphasis.
Era weights: 1 + 3 (day / 156)^2 for archive prompts (day 156: x4, day 100: x2.2, day 30: x1.1), 1 for unlimited.
The day number itself is not a feature (trees would freeze it at 156 for every future day, and only 42 dev
prompts are past day 120).

## 3. Candidates (OOF, paired vs the refitted reference `ref`; P500 % / mean)

| variant | R 16 tries | d R (SE) | pooled 16 tries | d pooled (SE) | R 10 tries | R 6 tries |
|---|---|---|---|---|---|---|
| ref (a, points4 recipe) | 5.7 / 352 | | 3.5 / 319 | | 2.7 / 318 | 0.6 / 275 |
| points4 base (original) | 6.2 / 358 | +0.5 (2.1), +6 (16) | 3.5 / 321 | +0.0 (0.5), +2 (6) | 3.2 / 330 | 0.8 / 275 |
| topic (b) | 5.5 / 357 | -0.2 (1.8), +5 (14) | 3.0 / 314 | -0.4 (0.4), -6 (6) | 3.3 / 334 | 0.6 / 271 |
| hard (c) | 6.4 / 358 | +0.7 (1.9), +6 (14) | 3.2 / 316 | -0.3 (0.5), -4 (7) | 2.5 / 323 | 0.5 / 270 |
| **hardera (d, weights)** | **9.6 / 374** | **+3.9 (2.7), +21 (16)** | **3.6 / 319** | **+0.1 (0.5), -0 (6)** | 3.5 / 331 | 1.0 / 286 |
| eraf (d, weights + era features) | 9.3 / 371 | +3.6 (2.6), +19 (15) | 3.7 / 323 | +0.2 (0.5), +4 (7) | 2.1 / 312 | 0.6 / 265 |
| hard_nc (f) | 7.6 / 367 | +1.9 (2.3), +15 (16) | 3.8 / 326 | +0.4 (0.5), +6 (7) | 2.6 / 324 | 0.7 / 273 |
| eraf_nc (f) | 9.2 / 378 | +3.5 (2.7), +25 (15) | 2.9 / 310 | -0.6 (0.5), -9 (6) | 3.5 / 325 | 0.9 / 281 |
| ref_cal (e) | 7.2 / 356 | +1.4 (1.4), +4 (10) | 3.4 / 314 | -0.0 (0.3), -6 (4) | 3.5 / 321 | 0.7 / 266 |
| hardera_cal (e) | 8.8 / 367 | +3.1 (3.0), +15 (18) | 3.2 / 310 | -0.3 (0.5), -9 (6) | 4.0 / 332 | 1.3 / 288 |
| eraf_cal (e) | 9.5 / 371 | +3.8 (2.4), +18 (15) | 3.2 / 311 | -0.2 (0.5), -9 (7) | 4.7 / 335 | 0.9 / 275 |

Per era at 16 tries, `hardera` vs `ref`: days 1-60 2.1 -> 1.7 / 302 -> 290; days 61-120 5.0 -> 5.1 / 342 -> 343;
days 121-156 3.6 -> 12.6 / 323 -> 387 (+9.0 +- 6.9; none 31% -> 24%); unlimited 3.8 -> 4.2 / 315 -> 318. The era weights
trade a little on the oldest era for the newest.

Forward-in-time (42 prompts, 16 tries, vs forward `ref` 8.6 / 370): `hardera_fwd` 12.2 / 385 (+3.6 +- 6.4), `hard_fwd`
6.5 / 343, `eraf_fwd` 6.3 / 358, `hardera_cal_fwd` 10.4 / 382.

Calibration on the 16 chosen guesses (pred / obs P(accepted); pred / obs P(deep+)):

| | R | pooled |
|---|---|---|
| ref | 0.227 / 0.241; 0.118 / 0.105 | 0.219 / 0.183; 0.111 / 0.083 |
| hardera | 0.207 / 0.248; 0.102 / 0.109 | 0.207 / 0.182; 0.107 / 0.083 |
| hardera_cal | 0.142 / 0.235; 0.082 / 0.115 | 0.142 / 0.168; 0.082 / 0.087 |

Readings:
- The over-sharpness is an old-era effect: pooled the models over-predict, on recent prompts they under-predict
  acceptance. `hardera` is the best calibrated on the recent era for deep+.
- Isotonic maps fitted on the top 200 rows per prompt over-correct the rows the DP actually picks (0.14 predicted,
  0.17 observed): the selected rows are a different population. A calibration fitted on the DP's own picks would
  be circular for the DP; not pursued.
- Topic features: no measurable gain (the dog-breed failure is rare on dev, as off-topic-guesses predicted).
- Count columns: `_nc` is better without era weights and worse with them; within noise. Kept (they are needed by
  the era-weighted model on pooled data).

## 4. Adaptive re-planning on `hardera` (16 tries, `points5_adaptive.py`, the points3/points4 pipeline unchanged)

| | R fixed -> adaptive (d, SE) | pooled fixed -> adaptive (d, SE) |
|---|---|---|
| learned update, 10 tries | 3.5 / 331 -> 4.3 / 341 (+0.8 1.4, +10 14) | 1.1 / 277 -> 1.2 / 279 (+0.0 0.2, +3 6) |
| **learned update, 16 tries** | **9.5 / 372 -> 12.6 / 401 (+3.1 2.7, +28 12)** | **3.6 / 320 -> 4.2 / 334 (+0.6 0.5, +15 6)** |
| src f0.3, 16 tries | 9.5 / 372 -> 14.0 / 406 (+4.6 2.7, +34 14) | 3.6 / 320 -> 3.7 / 330 (+0.1 0.5, +10 6) |
| learned update, 30 tries | 20.2 / 422 -> 28.4 / 449 (+8.2 4.2, +26 12) | 7.6 / 357 -> 11.1 / 387 (+3.5 1.0, +30 6) |

Learned update recommended (it holds on both pools and at 30 tries). "fixed" here is the adaptive study's fixed
order (rule fix), hence slightly different from section 3.

## 5. Serving models (`data/models/points5/`)

`points5_serve.py train hardera`: `accept_serve.txt` (700 dev prompts, history = all dev minus each prompt),
`multi5_serve.txt` (2.0 M rows from all 1,274 dev prompts; each prompt saw history = all dev minus itself and its
identical-text twins; candidates capped by points4 `accept_f<j>` for its own fold j, a model that never saw it; hard
rows from a 5-fold nested first stage; era weights), `upd_all.txt` (learned update, from the `hardera` adaptive run),
`meta.json` (features, history, cap, policy). No calibration file (not chosen). No locked-test prompt is used.

Entry point (`Scorer` in `points5_serve.py`): prompt text -> CPU embedding with the project encoder -> history
`Hist5(None)` -> candidates, cap, 37 features, multi5, rules, DP + safe try -> ordered guesses; `next_guess` /
`reject` re-plan with the learned update. Smoke test on three made-up prompts runs in 1-4 s per prompt
(`data/live/points5/smoke.log`). Two visible weaknesses: a Spain-cheese prompt has no Spanish-cheese neighbour,
so the deep-cut-seeking DP guesses French and British cheeses (the off-topic pattern), and "rhymes with light"
gets poetry terms (no rhyme rule). After one rejection the learned update picked an off-topic pool-only item
(a vegetable) for the cheese prompt; worth a look in the follow-up.

## 6. History pack: a decision for the user

The live pack uses locked-test answer lists as candidate history at play time. The new serving model was trained
with **dev-only** history (each prompt sees the other 1,273 dev prompts), so it matches a dev-only serving pack
exactly. Size of what is at stake: dev history holds 2.03 M answer entries and 1.61 M distinct answers; all
prompts hold 4.35 M and 3.26 M. The locked test contains 210 of the 252 prompts of days 121-156, the era that looks
like today's games, with lists of about 3,400 answers each.

- **Option A, history = dev only (consistent with these models as trained).** Clean: no train/serve mismatch, and
  offline numbers stay honest. Cost: the candidate universe loses about half of all known answers and nearly all
  recent-era lists. The leak-fix page measured the effect of a smaller history (1,620 -> 1,020 prompts): accepted
  answers per 10,000 candidates 208 -> 170, Krillion coverage 43% -> 38%. Going from 1,624 to 1,274 prompts is a
  smaller step in count, but those 350 prompts are the large recent ones, so expect a loss of the same order on
  today's games.
- **Option B, history = all prompts (dev + locked test + extras) at play time.** Better coverage for today's games.
  For consistency the serving model must be retrained with the same history: `Hist5` with history = every prompt
  (each training prompt still excludes itself and its twins), training rows still from dev prompts only. That is
  one change to `hist_set` plus a `points5_build.py serve` and `points5_serve.py train` rerun (about 20 min). Cost:
  the locked test can no longer be an untouched offline test (its lists become features and candidates of every
  model), and offline evaluation must keep dev-only history, so live play would differ from what was measured.

Recommendation: B for play, if the locked test is no longer needed as a final exam; otherwise A. Either way,
don't mix them (the current live pack does: candidates from all prompts, tier counts from dev only).

## Not verified / caveats

- The primary-metric gain (+3.9 +- 2.7) is 1.4 SE. The 42-prompt forward check agrees in sign only.
- Hard rows were selected among the top 1,000 rows by acceptance score (rows beyond enter only through the random
  sample). CV training prompts are capped by the acceptance model of their outer split, which saw them (as in the
  reference); the serving rows use honest per-fold caps.
- Encoder in the smoke test: the first run used `embed.load_encoder` (DirectML) for three short encodes before the
  scorer was switched to a CPU session; everything else ran on the CPU.
- Real games: too few complete recent-era dev games to report separately (see `era_baseline.json`).

## Files

`scripts/live/points5_hist.py` (history sets, CPU pool, extra features), `points5_build.py` (rows),
`points5_fit.py` (variants, nested hard rows, OOF), `points5_calib.py` (isotonic, cross-fitted), `points5_eval.py`
(era pools, paired bootstrap, calibration), `points5_adaptive.py` (adaptive pipeline copy, `P5_ADAPT=<variant>`),
`points5_serve.py` (serving training, `Scorer`, smoke). Data: `data/live/points5/rows_*.npz`, `oof_*.npz`,
`hard_*.npy`, `era_baseline.json`, `cmp_*.json`, `adaptive_hardera/`, logs. Run times: rows about 10 min per split
(5 threads), fits about 55 min for 7 variants x 6 splits, comparison 15 min, adaptive 15 min, serving 7 min.
