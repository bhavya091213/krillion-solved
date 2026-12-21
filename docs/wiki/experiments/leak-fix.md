# Leak fix: fold-honest history for every history-derived feature (points4)

Agent: Opus, 2026-12-21. No language model. Code `scripts/live/points4_*.py` (new files only; nothing existing
edited), outputs `data/live/points4/` and `data/models/points4/` (both git-ignored). Follows the leak found in
[ranker16](ranker16.md); harness and pools as in [target-500](target-500.md).

## Bottom line

- **The leak is real.** Seven tier-model features (`n_common`, `n_rare`, `n_deep`, `n_kr`, `share_common`,
  `share_kr`, `log_np`) are leave-one-out counts over all dev prompts (all prompts, locked test included, for
  `log_np`). The acceptance pre-rank model uses the same `log_np`. Two more problems turned up: the old
  candidate path used **locked-test answer lists as history** (neighbours, the embedding pool and `log_np`), and
  identical-text twin prompts were not excluded.
- **Honest baseline (points2 policy, leak-free data):** at 16 tries **P(500+) 3.6% on the clean pool (was 6.1%),
  mean game 321 (was 341)**. At 6 tries 0.4% (was 1.0%), mean 236 (was 270). On all 1,274 dev prompts: 3.5% / 321
  at 16 tries (the old 7.6% / 356 there included the 700 prompts the old acceptance model had trained on). On the
  152 real games: 4.6% (was 11.2%).
- Part of the drop is not leak but a **smaller history**. Offline history is now the other four dev folds
  (about 1,020 prompts) instead of every other prompt (about 1,620, locked test included). Accepted answers per
  10,000-candidate set fall from 208 to 170 (clean). Deep-cut coverage hardly moves (98.1% -> 97.9% of prompts
  have a deep cut among the candidates), but Krillion coverage drops from 43% to 38%. Live play keeps the full
  history, so these numbers are a slightly pessimistic estimate of live play, not an optimistic one.
- **Honestly, the count features are worth about nothing:** dropping them (`noloo`) gives the same game results
  as keeping them (within 1 SE everywhere). Out-of-fold target encoding for training rows (`inner`) is worse.
- **Adaptive guessing, leak-free, 16 tries:** the simple source-discount rule no longer helps (+0.0 +- 0.8 points
  of P500, clean; it was +3.1). The learned update model still helps: 3.9% -> 5.3% (+1.5 +- 0.9), mean game
  324 -> 345. At 30 tries the learned model gains +4.9 +- 1.6 and the source rule +1.9 +- 1.3.
- **Calibration:** both models are overconfident on the guesses they actually make. On the 16 guesses per prompt
  the leak-free model predicts P(accepted) 0.22 and 0.18 is observed, and P(deep+) 0.11 with 0.083 observed (old:
  0.25 vs 0.21, and 0.14 vs 0.11). The leak shows in the old model's top bin: rows with P(accepted) >= 0.7 were
  accepted 60% of the time, but only 32% of the time under the leak-free model.

## 1. Confirming the leak

- **Exact check** (`data/live/points/train.npz`, the deployed points2 training rows). Group the rows by answer
  identity (zipf, pv0-3, n_chars, n_words). Among the 77,742 groups with both positive and negative rows,
  62,676 (81%) have `accepted count + label` constant. In those groups the rule "count below the group maximum"
  picks the positives with precision 1.00 and recall 1.00. The same holds for `log_np` (62,468 groups).
- **Model check** (`points4_leakdemo.py`, outer fold 0, the same candidate rows). A LightGBM on 7 count +
  7 identity features gets a held-out AUC for 'accepted' of **0.698 with the old leave-one-out counts** against
  **0.662 with fold-honest counts**. Identity alone gets 0.665, so the honest counts add nothing to identity for
  acceptance; the whole old gain is the leak.
- **Other features** (each column of `points_features.FEATURES` and `accept.NAMES` checked):
  - `best_sim`, `votes`, `sim_sum`, `best_sim_rank`, `nb_*` and `p_top1` / `p_top5` / `p_logsize`: no direct
    label leak, because the neighbours exclude the prompt itself. But (a) identical-text twins were not excluded.
    Only 8 dev prompts (4 pairs) are affected, but for them a twin's list is a near-copy of the labels.
    (b) Neighbours and pool were not restricted to the training folds. Neighbours from the same fold are other
    prompts, so they are legitimate history, not a leak. (c) Locked-test prompts were neighbours: 18% of the
    40 neighbours in a 48-prompt sample. Their answer lists fed candidates and `votes` / `best_sim` (the `nb_*`
    columns skipped them).
  - Candidate universe: the old pool covered every norm except those found only in the evaluated prompt. Norms
    known only from locked-test or other non-dev prompts made up 20% of the old capped candidates and 9.3% of the
    accepted candidates (same sample). So locked-test answer strings **are** candidates in the live pack. That is
    legitimate for live play, but offline it means test data was used. The new path excludes them.
  - `zipf`, `pv0-3`, `n_chars`, `n_words`, `cos`, `cos_rank`, `p_union`: label-free.
  - The old acceptance model was trained on 700 dev prompts and then used to cap the candidates of those same
    prompts (the known `leaky` flag): a third, smaller leak.

## 2. Leak-free data path

`points4_hist.FoldHistory(f)` builds history from the dev prompts of the other four folds. Locked test prompts
and the 38 dev-excluded extras are never history. For prompt p, the excluded set is p (if it is in history) plus
every history prompt with identical text (casefold, collapsed spaces). Everything below is computed from history
minus the excluded set:

- neighbours (k = 40);
- the embedding pool (20,000 nearest history norms; a GPU bias masks non-history norms);
- the candidate universe (norms found only in excluded prompts are dropped);
- `log_np`, the answer-tier counts and the `nb_*` columns.

Evaluated prompts (fold f) therefore see the counts of the four training folds. Training rows (the other folds)
see those counts minus their own prompt, which is what a brand-new prompt sees at play time.

`points4_build.py f`, per outer fold: acceptance model on up to 700 history prompts (accept.py features, sampling
and parameters) -> cap at 10,000 -> points features -> training rows (points_data sampling and weights,
1.34-1.36 M rows) -> points2-recipe multi5 (points_model.BASE, 200 rounds) in three variants: `base` (the 30
features), `noloo` (without the 7 count columns) and `inner` (training-row counts from history minus the row's
inner fold, scaled to the full history size). Each row stores its norm id (string = `pack["strings"][pack["rep"][norm]]`),
label, raw tier, rule check and acceptance score.

`points4_merge.py` writes `data/live/points4/all.npz` (+ `all_noloo.npz`, `all_inner.npz`) in the `all.npz`
layout, with `leaky` all False and extra fields `norm`, `y`, `acc`.

## 3. Honest baseline (points2 policy: DP, points utility, rule factor, 1 safe try)

`points4_eval.py`. Pools use the OLD leaky flags so both datasets score the same prompts. SEs: 300 paired
bootstrap resamples; games: binomial SE.

P(500+) % / mean / median game; round outcomes none / common / rare / deep / K %.

| tries | pool | old (leaky) | leak-free | d P500 (SE) | d mean (SE) |
|---|---|---|---|---|---|
| 6 | clean 574 | 1.0 / 270 / 265; 37/18/16/26/2.4 | 0.4 / 236 / 235; 42/19/16/22/1.7 | -0.6 (0.3) | -33 (10) |
| 6 | eval300 | 0.9 / 262 / 260 | 0.3 / 228 / 230 | -0.6 (0.4) | -35 (14) |
| 6 | all 1,274 | 1.1 / 274 / 270 | 0.4 / 240 / 240; 40/20/15/23/1.3 | -0.7 (0.2) | -34 (7) |
| 6 | games 152 | 1.3 (0.9) / 274 / 270 | 0.7 (0.7) / 243 / 243 | | |
| 10 | clean 574 | 3.1 / 312 / 315; 32/15/15/34/3.1 | 1.4 / 281 / 280; 36/17/15/30/2.1 | -1.7 (0.7) | -31 (11) |
| 10 | eval300 | 2.6 / 302 / 300 | 1.5 / 281 / 280 | -1.1 (0.9) | -22 (16) |
| 10 | all 1,274 | 3.5 / 321 / 320 | 1.4 / 285 / 285; 34/19/16/30/1.8 | -2.1 (0.5) | -36 (7) |
| 10 | games 152 | 5.3 (1.8) / 323 / 323 | 1.3 (0.9) / 285 / 285 | | |
| 16 | clean 574 | 6.1 / 341 / 345; 29/13/15/39/3.8 | **3.6** / 321 / 325; 30/16/15/37/2.4 | -2.4 (1.2) | -20 (11) |
| 16 | eval300 | 4.8 / 330 / 330 | 3.6 / 321 / 320 | -1.2 (1.5) | -9 (15) |
| 16 | all 1,274 | 7.6 / 356 / 355 | 3.5 / 321 / 325; 29/16/16/36/2.2 | -4.2 (0.8) | -35 (7) |
| 16 | games 152 | 11.2 (2.6) / 359 / 373 | 4.6 (1.7) / 322 / 333 | | |

Variants on the leak-free data (P500 % / mean; clean, eval300, all, games):

| tries | base | noloo | inner |
|---|---|---|---|
| 6 | 0.4/236, 0.3/228, 0.4/240, 0.7/243 | 0.4/242, 0.6/244, 0.3/240, 0.7/239 | 0.2/227, 0.2/225, 0.3/235, 0.0/238 |
| 10 | 1.4/281, 1.5/281, 1.4/285, 1.3/285 | 1.4/280, 1.4/279, 1.2/280, 3.3/281 | 0.8/266, 0.7/259, 1.1/280, 2.0/281 |
| 16 | 3.6/321, 3.6/321, 3.5/321, 4.6/322 | 3.4/317, 3.2/314, 3.4/318, 7.9/316 | 2.6/312, 2.1/300, 3.0/317, 5.3/318 |

Readings:
- The common share rises (13% -> 16% at 16 tries) and the Krillion share falls (3.8% -> 2.4%). Part of the old
  edge was knowing which answers were rare or deep in this very prompt.
- The old "all" and "games" numbers were the most inflated because they also contained the acceptance-model
  leak (55% of game rounds).
- `noloo` and `base` are interchangeable (the 7.9% vs 4.6% on games is 5 games out of 152; the paired SE is about
  2 points). The counts can still be kept if the follow-up adds features that use them.

## 4. Adaptive source discount at 16 tries (leak-free)

`points4_adaptive.py` reruns the unedited adaptive pipeline on the leak-free predictions:

- provenance: the same 260 kept rows, with neighbour masks from the leak-free neighbours;
- simulated histories and cross-fitted update models: done afresh;
- simulation and report: the same code as before.

"fixed" is the adaptive study's fixed order (rule fix), so it differs slightly from the points2 row above.

| clean 574, P500 % (d vs fixed, paired SE) / mean | 10 tries | 16 tries | 30 tries |
|---|---|---|---|
| fixed | 1.4 / 281 | 3.9 / 324 | 9.1 / 365 |
| src f = 0.3 (old recommendation) | 1.4 (-0.0, 0.3) / 284 | 3.9 (+0.0, 0.8) / 329 | 11.0 (+1.9, 1.3) / 390 |
| src f = 0.5 | | 4.1 (+0.2, 0.7) / 331 | 11.3 (+2.2, 1.3) / 387 |
| src, f cross-fitted | | 3.4 (-0.5, 0.6) / 321 | 10.3 (+1.1, 1.0) / 380 |
| learned update model | 1.8 (+0.4, 0.3) / 299 | **5.3 (+1.5, 0.9) / 345** | **14.0 (+4.9, 1.6) / 401** |

At 16 tries, eval300 gives learned 4.7 (+0.8, 1.3) and src f0.3 3.8; the games give fixed 4.6 and learned 4.6
(mean 323 -> 347). At 6 tries nothing differs.

Readings: the old result at 16 tries (src f0.3 6.3% -> 9.4%, +3.1 +- 1.2) **does not survive the leak fix**.
The source rule now gives +0.0 +- 0.8 at 16 tries and +1.9 +- 1.3 at 30. The learned update model holds up
better: +1.5 +- 0.9 P500 and +21 mean game at 16 tries, +4.9 +- 1.6 at 30. "The simple rule is as good as the
learned model" no longer holds, so the live `--adaptive` default (`mode="src"`) should be reconsidered in the
follow-up, with the update model retrained on leak-free rows (`adaptive_root/points3/adaptive/upd_all.txt` is
trained on them; the live one is not).

## 5. Calibration (clean 574 prompts)

All candidate rows, binned by predicted P(accepted): predicted mean -> observed rate.

| P(acc) bin | old | leak-free |
|---|---|---|
| < 0.001 | 0.0003 -> 0.0005 | 0.0004 -> 0.0008 |
| 0.001-0.01 | 0.0045 -> 0.0083 | 0.0041 -> 0.0093 |
| 0.01-0.03 | 0.017 -> 0.031 | 0.017 -> 0.030 |
| 0.03-0.1 | 0.051 -> 0.063 | 0.050 -> 0.057 |
| 0.1-0.2 | 0.14 -> 0.11 | 0.14 -> 0.11 |
| 0.2-0.3 | 0.24 -> 0.15 | 0.25 -> 0.13 |
| 0.3-0.5 | 0.38 -> 0.17 | 0.39 -> 0.19 |
| 0.5-0.7 | 0.59 -> 0.19 | 0.58 -> 0.11 |
| >= 0.7 | 0.91 -> 0.60 (12.7k rows) | 0.85 -> 0.32 (4.4k rows) |

P(deep+) follows the same pattern: the leak-free model's >= 0.7 bin has 0.88 predicted against 0.29 observed
(old: 0.91 against 0.60).

The 16 guesses the policy makes per prompt (9,184 rows):

| | pred P(acc) | obs | pred P(deep+) | obs |
|---|---|---|---|---|
| old | 0.250 | 0.207 | 0.138 | 0.111 |
| leak-free base | 0.220 | 0.176 | 0.112 | 0.083 |
| leak-free noloo | 0.218 | 0.181 | 0.109 | 0.083 |

Top-16 deciles of P(accepted), leak-free: predicted 0.05 -> observed 0.16 at the bottom and 0.64 -> 0.31 at the
top (old: 0.05 -> 0.13 and 0.74 -> 0.39). For deep+, the top decile is 0.45 -> 0.14 (old: 0.57 -> 0.22).
Both models are **too sharp**: low predictions come true too often and high predictions too rarely. A
monotone recalibration of the top guesses fitted out of fold (isotonic on the P(acc) and P(deep+) of the
selected rows) is a cheap next step; the DP depends on exactly these numbers. The rejection dependence measured
in [adaptive guessing](adaptive-guessing.md) explains part of the overconfidence after the first guesses.

## 6. Live models: how they were trained and how they must be retrained

**Currently deployed** (not changed here):
- `data/models/final/accept.txt` (accept.py): 700 dev prompts. `log_np` = prompts accepting the norm over **all**
  prompts (dev + locked test + extras) minus the row's own prompt. Candidates came from all prompts, test included.
- `data/models/points2/multi5.txt` (points2_fit.py --final, `data/live/points/train.npz`): every dev prompt.
  Tier counts over all dev prompts minus the row's own label; `log_np` as above; candidates capped with the
  accept model above, which was in-sample for 700 of those prompts. Twins were not excluded.
- At serving (`solver.solve`, `exclude_prompt=None`) the counts are the full totals.

So yes, both were trained with the mismatch. Within the training rows, `count + label` is constant per answer, so
the models can memorise per-answer totals and learn "count = total means rejected". At play time every candidate
shows count = total, which reads as "rejected" for answers the model memorised. The honest evaluation above
reproduces this situation exactly (evaluated rows see the totals, training rows see totals minus their own
label), so the 3.6% baseline already includes the cost. The leak-free models end up no better than dropping the
counts. A further skew: for 700 of its training prompts, multi5's candidate sets came from an acceptance model
that had seen those prompts' answers.

**Recipe for the serving model** (follow-up):
1. Use `points4_hist.FoldHistory(None)`, whose history is all dev prompts, as the training history. Each
   training prompt gets candidates, neighbours, `log_np`, tier counts and `nb_*` from history minus itself and its
   identical-text twins: `points4_build.build_rows` with `fold=None` and no evaluation fold.
2. Train the acceptance model the same way, on up to 700 such prompts (`train_accept`). Cap every training
   prompt's candidates with an acceptance model that did not see that prompt: use the five per-fold acceptance
   models (`data/models/points4/accept_f<j>.txt`) for the prompts of fold j, or simply reuse the per-fold
   training rows. A single all-dev acceptance model is fine for serving.
3. Serving must use the same history definition. Either serve from dev history only (tier counts and `log_np`
   over dev prompts, candidates from dev lists), or, if locked-test and newer prompts' answer lists stay
   candidate history at play time, compute training `log_np` and candidates with them included too. The
   current pack mixes the two: `log_np` and candidates use all prompts, while tier counts use dev labels only.
   This needs a deliberate choice, and offline evaluation must then never use locked-test lists.
4. Decide about the 7 count columns on honest numbers: `noloo` is as good as `base` today. Keeping them is only
   worth it if a later feature makes them useful; they will always carry the memorisation shortcut unless they are
   noised or target-encoded out of fold (`inner`, tried here, was worse).

## Files

- `scripts/live/points4_hist.py`: fold history, masked pool, candidate generation, acceptance and points features.
- `scripts/live/points4_build.py`: per fold: acceptance model, rows, three tier-model variants.
- `scripts/live/points4_merge.py`: builds the `all.npz` layout.
- `scripts/live/points4_eval.py`: baseline vs old, calibration.
- `scripts/live/points4_leakdemo.py`: model leak check.
- `scripts/live/points4_adaptive.py`: the adaptive pipeline on leak-free data, a wrapper with no edits.
- Data: `data/live/points4/fold<f>.npz` (evaluation rows with features as float16, P per variant, training rows
  with norm ids and weights), `all*.npz`, `eval.json`, `calib.json`, `leakdemo.json`, `adaptive_root/points3/adaptive/`
  (prov, rows, update models, sim, report), logs. Models: `data/models/points4/accept_f<f>.txt`,
  `multi5_{base,noloo,inner}_f<f>.txt`.
- Run times: about 11 min per fold alone (5 threads), 20-25 min with two folds in parallel; merge 1 min;
  evaluation 3 min; adaptive about 15 min.
