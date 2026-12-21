# Target 500: policies for a game total of 500+ (points3)

Agent: Opus, 2026-12-20. No language model anywhere. New metric: P(game total >= 500) over 7 rounds
(7 deep cuts = 595, 5 deep cuts + 2 rares = 545). Code: `scripts/live/points3_*.py`; outputs `data/live/points3/`
(git-ignored).

```
.venv\Scripts\python.exe scripts\live\points3_extend.py    # OOF tier probabilities for all 1,274 dev prompts, ~16 min
.venv\Scripts\python.exe scripts\live\points3_eval.py      # round outcomes for every policy config, ~2.5 min
.venv\Scripts\python.exe scripts\live\points3_report.py    # game metrics, CV tuning, bootstrap SEs -> report.json
.venv\Scripts\python.exe scripts\live\points3_ceiling.py   # ordering vs candidate ceilings -> ceiling.json
.venv\Scripts\python.exe scripts\live\solve.py --prompts <file>.json --policy points3
```

## Bottom line

- **The 500 target is out of reach for the current candidates, whatever the policy.** points2 makes 500 in about
  1% of games at 6 tries (mean game 262-274), 2% at 8 tries and 3% at 10.
- **No policy change helps measurably.** Target utilities, deep-cut-first ordering, more or fewer safe tries and a
  game-level DP (more risk when behind) all land within about +-0.5 points of P500 of points2 (bootstrap SE
  about 0.3-0.6), and none is consistently better across the pools.
- **The limit is ranking, not ordering.** Perfectly reordering the 6 guesses points2 picks gives 1.5% (vs 1.0%).
  The candidate list itself almost always holds a deep cut (98% of prompts in the 10,000 cap), but only 30% of
  prompts have one in the model's top 6; 500 needs roughly 70-80% of rounds ending on deep cut or better.

## Evaluation (what was done exactly)

No dev game has out-of-fold predictions for all 7 rounds in the old evaluation set (the 300 points2 prompts are
spread over games, at most 6 per game). So:

1. **Extended the OOF predictions to all 1,274 dev prompts** (`points3_extend.py`, a copy of the
   `points_data.build` candidate and feature path; nothing edited). Each prompt is scored by the points2 fold
   model that left its dev fold out (`data/live/points2/folds/multi5_f<j>.txt`); features are leave-one-prompt-out.
   Check: on the 300 old evaluation prompts this reproduces points2 39.2 and v1 36.0 points per round exactly.
   Caveat: the acceptance pre-rank model trained on 700 dev prompts; for those (`leaky`) the candidate cap and the
   `acc` feature saw the prompt's answers. points2 scores 38.5 points per round on the 574 clean prompts and 39.7
   on the leaky ones, so the leak is small.
2. **Three pools**, all with out-of-fold round outcomes:
   - `clean`: the 574 non-leaky dev prompts (natural size mix). Games are bootstrapped as 7 independent prompt
     draws; P500, mean and median are exact by convolution of the round-score distribution.
   - `eval300`: the 300 old evaluation prompts, reweighted from their 100/100/100 size strata to the dev size mix.
   - `games`: the 152 complete 7-round dev games played in their real order (all prompts, so slightly optimistic).
3. **Honest tuning:** anything chosen (the best static (utility, safe-tries) config, game-DP tables, prompt bins) is
   cross-fitted by dev fold (folds are whole games): a prompt in fold j is played with the choice made on the
   other four folds of the same pool. SEs: 300 bootstrap resamples of prompts (within size strata for eval300),
   with the same resamples for every policy, so `d` (difference vs points2) has a paired SE; binomial SE for the
   152 real games. The SEs do not include the variance of the cross-fitted choice.

## Results at 6 tries

P500 in % (SE), mean game total, points per round, round outcomes (share of rounds).

| policy | clean P500 | d vs points2 | eval300 P500 | games P500 (n=152) | mean (clean) | pts/rd | none | common | rare | deep | K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 points (no rules, no safe) | 0.9 (0.3) | -0.1 (0.2) | 0.6 (0.3) | 3.3 (1.4) | 256 | 36.6 | 45% | 11% | 14% | 28% | 2.1% |
| **points2 (baseline)** | **1.0 (0.3)** | - | **0.9 (0.5)** | **1.3 (0.9)** | **270** | 38.5 | 37% | 18% | 16% | 27% | 2.4% |
| points utility, no safe try | 1.1 (0.3) | +0.1 (0.1) | 0.8 (0.4) | 3.9 (1.6) | 265 | 37.9 | 43% | 11% | 15% | 28% | 2.4% |
| deep-first 0/0/15/85/85, 1 safe | 1.1 (0.3) | +0.2 (0.2) | 1.2 (0.6) | 4.6 (1.7) | 262 | 37.4 | 42% | 15% | 11% | 31% | 2.1% |
| deep-first 0/0/15/85/85, 2 safe | 0.9 (0.3) | -0.1 (0.2) | 1.1 (0.5) | 3.9 (1.6) | 259 | 37.0 | 38% | 20% | 11% | 29% | 1.9% |
| **0/8/35/85/100, 1 safe (points3)** | 1.2 (0.4) | +0.2 (0.2) | 1.1 (0.5) | 4.6 (1.7) | 266 | 38.1 | 40% | 15% | 13% | 29% | 2.6% |
| CV-chosen static config | 1.1 (0.3) | +0.1 (0.2) | 1.4 (0.6) | 4.6 (1.7) | 245 | 35.0 | 53% | 5% | 9% | 31% | 2.4% |
| CV game DP (banked points, rounds left) | 1.1 (0.3) | +0.1 (0.2) | 1.4 (0.6) | 3.9 (1.6) | 249 | 35.0 | 53% | 5% | 9% | 31% | 2.4% |
| CV game DP + 3 prompt bins | 1.0 (0.3) | -0.0 (0.2) | 1.0 (0.5) | 4.6 (1.7) | 249 | 34.8 | 50% | 8% | 11% | 29% | 2.3% |

Utilities are per tier group [rejected, common, rare, deep, Krillion]; grid c in {0, 8, 26.1} x rare in
{15, 35, 60} x K in {85, 100}, safe tries 0-3 (72 configs). The game DP chooses one of the 72 configs per round
from (points banked, rounds left), and with bins also from a prompt-level "on-topic" score (predicted P(any of
the top 6 accepted)), using the other folds' empirical round-score distributions. Round outcome shares for the DP
rows are those of its first-round choice. The 152-game column has large SEs (one game = 0.66 points); points2's
1.3% there is the low end of noise, not a real gap.

### More tries (the 25 s limit depends on typing speed; reported only)

| policy | 6 tries clean / games | 8 tries clean / games | 10 tries clean / games |
|---|---|---|---|
| points2 | 1.0 / 1.3 (mean 270) | 1.7 / 4.6 (mean 289) | 3.1 / 5.3 (mean 312) |
| points3 (0/8/35/85/100, 1 safe) | 1.2 / 4.6 (266) | 2.0 / 4.6 (287) | 3.2 / 6.6 (308) |
| CV game DP, 3 bins | 1.0 / 4.6 | 2.4 / 4.6 | 3.3 / 6.6 |

Each extra pair of tries adds about 20 points per game and roughly doubles P500, from a tiny base. At 8 and
10 tries the best rows are again within 1 SE of points2 (largest: +0.7 +-0.4 for the binned DP at 8 tries,
+0.8 +-0.5 for deep-first with 2 safe on eval300 at 8 tries; both reverse sign at 10 tries).

## What did not help and why

- **Punishing accepted low tiers / deep-cut-first ordering:** trades commons for rejections almost one for one
  (none 37% -> 42-53%, deep 27% -> 29-31%). At a mean game of ~265 a few extra deep cuts do not reach 500, and the
  lost commons cost mean points.
- **Safe tries:** 0 vs 1 vs 2 changes P500 by < 0.3; the safe try lifts mean points (+5 per game) but not P500.
- **Game DP (risk when behind):** with every config's round distribution far below 500 / 7 = 71 points, the DP
  mostly picks the riskiest config from round 1 and never gets ahead enough to play safe; the cross-fitted
  version gains nothing measurable.
- **Prompt bins** (risk by "on-topic" prediction): nothing beyond noise.

## Ceiling: ordering vs candidates (clean pool, 6 tries)

Best tier the round could end on if guesses were ordered perfectly, P500 by convolution:

| guess set | P500 | mean game | pts/rd | deep+ in set | nothing accepted in set |
|---|---|---|---|---|---|
| points2 as played | 1.0% | 270 | 38.5 | 29% | 37% |
| points2's 6 guesses, perfect order | 1.5% | 279 | 39.9 | 32% | 37% |
| points2's 10 guesses (10 tries), perfect order | 5.2% | 328 | 46.9 | 42% | 32% |
| top 6 by points-expected value, perfect order | 1.2% | 276 | 39.5 | 30% | 39% |
| top 20 | 12.6% | 383 | 54.7 | 49% | 23% |
| top 50 | 38.4% | 463 | 66.2 | 64% | 13% |
| top 100 | 60.5% | 508 | 72.6 | 73% | 7.5% |
| top 400 (the DP's prefilter) | 90.8% | 572 | 81.8 | 86% | 2.4% |
| all 10,000 capped candidates | 100% | 637 | 91.0 | 98% | 0% |

For reference, a round that is deep cut with probability q and nothing otherwise gives P500 = 2% (q = 0.4),
6% (0.5), 16% (0.6), 33% (0.7), 58% (0.8).

Reading: candidates without any deep cut are rare (2% of prompts at the cap, 14.5% within the top 400). Ordering
the guesses the policy already picks is worth +0.5 points of P500; the gap from 1% to 500-level play is entirely
in *which* 6 candidates reach the top: the deep cut is typically at rank 20-100, not 1-6. Better P500 must come
from better tier ranking / better on-topic candidates (prompt constraints, wiki lists, other sources), not from
the round or game policy.

## points3 (implemented, selectable)

`solve.py --policy points3` (one minimal edit to `solve.py`: the choice list, the dispatch condition and a
`points3` branch in `solve_points`). `points3_policy.py`: points2 (same model, rules, safe last try with 6+ tries)
with the target utility 0 / 8 / 35 / 85 / 100 in the sequence DP. It was chosen as the most consistent
non-negative row across pools and try limits, but it was picked after seeing these results and its gain is
within noise (+0.1 to +0.2 points of P500 on clean, mean game -4); treat it as equivalent to points2. Existing
policies are untouched. Smoke test on two made-up prompts ran (about 1 s per prompt, `--no-lm`).

Known quirk (also in points2): the DP orders by value-if-accepted, so a rule-failing candidate (probabilities
x0.02) with a high deep ratio can still take the first slot (seen in the smoke test for a "starts with B" prompt).
Fixed in points3 (not points2) on 2026-12-20: see "Rule fix" under "Many tries".

## Many tries

Agent: Opus, 2026-12-20. Guesses are submitted by `scripts/play.py`, so the try budget is set by its timing, not
by typing. Question: with 15-60 tries, does an ordering built for many tries (deep cut first, avoid an early
accepted common answer) beat points2's expected-points order?

```
.venv\Scripts\python.exe scripts\live\points3_many.py       # sequences + round outcomes, 66 configs x 7 budgets, ~4 min
.venv\Scripts\python.exe scripts\live\points3_manyrep.py    # pools, CV knob choice, bootstrap -> many_report.json
.venv\Scripts\python.exe scripts\live\points3_manydiag.py points2 "odds b0 s1" "dp c-30 r-15 s3"   # -> many_diag.json
.venv\Scripts\python.exe scripts\live\points3_binfeat.py    # features of the top candidates, ~11 min -> binfeat.npz
.venv\Scripts\python.exe scripts\live\points3_manybin.py    # binary low-tier model, fold-honest -> manybin.json
.venv\Scripts\python.exe scripts\live\points3_rulefix.py    # rule-fix effect -> rulefix.json
```

Same OOF probabilities (`all.npz`), pools, cross-fitting by dev fold and paired bootstrap as above; all
policies here are static over game state, so P500 is the exact convolution. Orderings (`points3_many_core.py`):
`dp` = the sequence DP under a utility per group with common / rare in {8/35, 0/0, 0/15, -15/0, -30/-15,
-60/-30, -100/-60}; `cond` = rank by P(deep+ | accepted) with a floor on P(accepted) in {0.003 .. 0.2};
`odds` = rank by log P(deep+) - beta log P(common or rare), beta in {0, 0.5, 1, 2}; each with 0-3 safe
fallback tries at the end. Every family member and safe count is chosen per fold on the other folds (P500 at
that budget). All but points2 use the rule fix (below).

### Tries curve (clean pool; P500 % (SE), mean / median game, round outcomes)

| tries | points2 P500 | mean / med | none / common / rare / deep / K | best other ordering (CV) | its P500, d vs points2 |
|---|---|---|---|---|---|
| 6 | 1.0 (0.3) | 270 / 265 | 37 / 18 / 16 / 27 / 2.4 | points3 utility | 1.2, +0.2 (0.2) |
| 10 | 3.1 (0.8) | 312 / 315 | 32 / 15 / 15 / 34 / 3.1 | points3 utility | 3.2, +0.1 (0.4) |
| 15 | 6.0 (1.3) | 341 / 345 | 29 / 13 / 15 / 39 / 3.8 | points3 utility | 5.8, -0.3 (0.5) |
| 20 | 8.4 (1.7) | 358 / 355 | 28 / 12 / 14 / 43 / 3.8 | points3 utility | 8.1, -0.3 (0.6) |
| 30 | 12.3 (2.2) | 382 / 385 | 24 / 10 / 15 / 47 / 3.7 | CV any config | 11.6, -0.7 (0.5) |
| 40 | 16.6 (2.7) | 399 / 400 | 22 / 10 / 13 / 51 / 3.7 | CV any (= points2) | 16.6, 0 |
| 60 | 21.3 (3.1) | 416 / 425 | 21 / 8 / 12 / 54 / 4.0 | CV dp family | 20.9, -0.4 (1.1) |

eval300 points2: 0.9 / 2.6 / 4.7 / 7.3 / 11.1 / 14.9 / 17.3 %; the 152 real games: 1.3 / 5.3 / 11.2 / 12.5 /
15.1 / 17.8 / 25.0 %. The deep-first families lose clearly at many tries: CV `cond` -2.9 (1.0) at 15 tries
and -7.2 (2.2) at 60; CV `odds` -2.4 (0.8) and -5.5 (2.2) (it always picks beta = 0, i.e. plain P(deep+):
penalising P(common) never helped); negative-utility DPs are -1.0 to -2.2 at 15-30 tries. Every row is
within about 1 SE of points2 or below it; nothing beats points2 at any budget.

Where it flattens: P500 gains about 0.5-0.6 points per extra try from 6 to 15 tries, 0.4-0.5 per try from 15
to 40, 0.24 per try from 40 to 60; mean game +8 per try at 6-15, +2 per try at 20-60. It does not flatten
within 60, but 500 stays a minority outcome (21% at 60 tries). The "none" share falls only from 37% to 21%:
one round in five has nothing accepted among 60 model-chosen candidates.

### Why many tries stop helping (clean pool, points2 order)

- **Early commons are not the limit.** Rounds ending on common / rare at 60 tries end late: median position
  50, 69 of 119 at positions 41-60 (mostly the safe last try and the tail), only 15 within the first 10. At
  30 tries: median 25, 90 of 144 at 21-30. Deep-cut endings come early (median position 10 at 60 tries,
  72 at the first guess).
- The guesses that ended a round low were not believed deep: P(common or rare | accepted) 0.54-0.67 on
  average, P(accepted) about 0.3 (high-acceptance fallbacks, by design).
- **P(common or rare | accepted) is roughly calibrated** on the top-ranked guesses (top 15 of the
  60-try order: predicted 6.6%, observed 8.1% of accepted ones; P(accepted) 10.1% vs 9.8%). For the P(deep+)
  ordering, which puts riskier guesses first, it is also calibrated (30% vs 32%), and that ordering does end
  early on commons (32 rounds at the very first guess), which is why it loses.
- So the gap is the one already found at 6 tries: for about 20% of rounds no accepted candidate is in the top
  60 and for another ~20% the reachable accepted answers are only common / rare. More tries and reordering
  cannot fix that; better candidates and tier ranking can.

**Dedicated binary model** (`points3_manybin.py`): LightGBM "accepted AND common/rare" vs the rest, trained per
fold on the other folds' top candidates (546k rows: top 300 by P(accepted), P(deep+), points value; 30
features + OOF 5-class P). On the first 15 / 60 guesses of a deep-first order its AUC for spotting low
accepted answers is 0.74 / 0.78 vs 0.76 / 0.79 for the 5-class P(common + rare): no better. Used in the
`odds` ordering instead of the 5-class estimate (same rows, CV beta and safe tries): +0.3 (0.2) at 10 tries,
-0.1 to -0.5 at 15-40, -1.2 (1.0) at 60 (eval300 -2.7 (1.6)). Not adopted.

### Rule fix (points3 only)

Candidates failing a parsed prompt rule are dropped from the points3 guess list when at least `tries`
rule-passing candidates exist (`points3_many_core.rule_keep`; points and points2 unchanged). On the 84 dev
prompts with rule-failing candidates (35 clean), round outcomes are identical with and without the fix at
every budget (rule-failing guesses were never the accepted one), but wasted guesses fall from 0.07 / 0.24 /
1.7 / 7.0 per round to 0 / 0 / 0.23 / 1.75 at 10 / 15 / 30 / 60 tries, and a rule-failing first guess from 26%
to 5% of those prompts at 60 tries (the rest: prompts with fewer passing candidates than tries). The
two-prompt smoke test's "starts with B" prompt no longer opens with a non-B answer.

### Tries per round (offline, from saved replies)

`play.py` fills the box, presses Enter, then waits a fixed `AFTER_SUBMIT_MS = 1500` before the next try. The
server receipts in `data/live/day-158-*.replies.json` carry `issuedAt` timestamps: consecutive submissions in
one round are 1.49-1.56 s apart (mean about 1.53 s, so about 30 ms of overhead beyond the wait). In rounds that
ran out, the first try came about 0.3 s after the round opened (6 tries over 7.6 s, then the timeout
submission 17.1 s later). So the current script fits **about 16-17 tries per 25 s round**. Going beyond that
needs a shorter wait; whether the site accepts faster submissions (rate limit, input lock after a rejection,
the reply needed to see that the round closed) cannot be determined offline.

### Selectable in points3

`solve.py --policy points3 --tries N --utility many` uses the points-utility DP (the best ordering at 15+
tries here) with the safe last try and the rule fix; `--utility points` (default) or `target500` keeps the
target utility 0/8/35/85/100, now with the rule fix. The only `solve.py` change is the `--utility` help text.
For a 16-try budget: `--tries 16 --utility many` (expected about 6-7% P500, mean game about 345).

## Files

`scripts/live/points3_extend.py`, `points3_core.py` (sequence DP for all lengths, safe tries, walk),
`points3_game.py` (round pmfs, 7-round convolution, game DP, exact play), `points3_eval.py`, `points3_report.py`,
`points3_ceiling.py`, `points3_policy.py`; many tries: `points3_many_core.py`, `points3_many.py`,
`points3_manyrep.py`, `points3_manydiag.py`, `points3_binfeat.py`, `points3_manybin.py`, `points3_rulefix.py`;
`solve.py --policy points3`. Data (also `many.npz`, `many_report.json`, `many_diag.json`, `binfeat.npz`,
`manybin.json`, `rulefix.json` and logs): `data/live/points3/all.npz`
(12.7M rows), `outcomes.npz`, `report.json`, `ceiling.json`, logs.

## Rule-first pipeline

Agent: Opus, 2026-12-20. No language model. Rules move to the front of points3: the spelling-and-sound rule
engine of [word-rules](word-rules.md) (imported from `scripts/experiments/wordrules/rules.py` by
`scripts/live/points3_rules.py`; no copy) culls the uncapped history union by every rule the game applies
literally *before* tier scoring and the 10,000 cap, so the cap is filled with rule-passing terms; lenient sound
rules (syllables, rhyme, end sound, silence) multiply P by 0.1. Fallback: fewer than 50 passers -> the failers
follow them at x0.02 and the rule fix drops them from the guess list when at least `tries` passers exist (1 dev
prompt). Then a per-prompt switch between the expected-points order (`ep`, points2's DP) and deep-first
(`df`, DP under 0/0/0/85/100), both with the safe last try.

```
.venv\Scripts\python.exe scripts\live\points3_rulefirst.py   # rule prompts rebuilt with the cull before the cap, ~3 min
.venv\Scripts\python.exe scripts\live\points3_rfeval.py      # round outcomes + play-time signals, 6/10/16 tries, ~1 min
.venv\Scripts\python.exe scripts\live\points3_rfrep.py       # pools, CV switch, paired bootstrap -> rfrep.json
.venv\Scripts\python.exe scripts\live\test_points3_rulefirst.py
```

Protocol: as above (OOF fold models, pools `clean` / `eval300` / `games`, 300 paired bootstrap resamples). The
105 dev prompts with a rule (100 with a literal rule, 5 sound-only) are rebuilt exactly like `all.npz` except
for the cull; their candidate sets hold more accepted answers in 70 prompts and fewer in none (median 85 vs 55).
Switch signals, all computed at play time from the culled candidates: `p_any` = the model's P(at least one
accepted) over the ep sequence, `sum_a` = summed P(accepted) of the `tries` likeliest, `literal` (a literal rule
fired), `log_n` (candidates left after the cull), `deep_gain` = model P(deep+) under df minus under ep. The
switch plays df when the signal >= threshold; threshold (and for "CV any" the signal) chosen per dev fold on the
other four folds of the same pool by P500 (41 quantiles + "never"). "Rule prompts" = a 7-round game made only of
rule rounds (about 8% of real rounds are rule rounds, so this is a what-if for those rounds, not a game estimate).

### Combined effect at 16 tries

P500 % (SE), d = paired difference vs points2 (and vs (b)), mean / median game, round outcomes
none / common / rare / deep / Krillion (% of rounds).

| pool | (a) points2 | (b) + rule-first cull | (c) + per-prompt switch (CV any signal) |
|---|---|---|---|
| clean P500 | 6.1 (1.3) | 6.8 (1.5), d +0.8 (0.4) | 7.5 (1.6), d +1.4 (0.7); vs (b) +0.6 (0.5) |
| clean mean / median | 341 / 345 | 346 / 345 | 349 / 350 |
| clean outcomes | 29 / 13 / 15 / 39 / 3.8 | 29 / 13 / 14 / 40 / 4.2 | 29 / 13 / 12 / 42 / 4.2 |
| eval300 P500 | 4.8 (1.7) | 5.9 (2.0), d +1.0 (0.6) | 6.3 (2.1), d +1.5 (1.1); vs (b) +0.4 (0.9) |
| eval300 mean / median | 330 / 330 | 338 / 340 | 335 / 340 |
| games (152 real) P500, mean / median | 11.2 (2.6), 359 / 372 | 11.2 (2.6), 363 / 375 | 10.5 (2.5), 363 / 375 |
| rule prompts (105) P500 | 66.9 (9.9) | 89.7 (5.7), d +22.8 (8.9) | 88.9 (5.9), d +22.0 (9.0); vs (b) -0.9 (1.0) |
| rule prompts mean / median, pts/rd | 520 / 525, 74.3 | 563 / 570, 80.4 | 560 / 570, 80.0 |
| rule prompts outcomes | 5.7 / 4.8 / 18 / 60 / 11 | 1.0 / 2.9 / 15 / 68 / 13 | 1.0 / 2.9 / 16 / 68 / 12 |

The current `--utility many` order (points2 + rule fix) gives exactly points2's outcomes on every pool and budget.

### Does the per-prompt switch help?

Paired difference of the switch vs (b), P500 points (SE):

| tries | clean | eval300 | games (n=152) | rule prompts | deep-first everywhere vs (b), clean / rule prompts |
|---|---|---|---|---|---|
| 6 | +0.2 (0.3) CV any; +0.4 (0.3) p_any | +0.3 (0.4); +0.5 (0.5) | 3.9 vs 2.0 | +7.0 (5.6) | +0.4 (0.3) / +11.6 (8.4) |
| 10 | +0.2 (0.4) CV any; -0.9 (0.4) p_any | -0.3 (0.6); -0.5 (0.6) | 7.2 vs 5.3 | +1.4 (2.2) | +0.1 (0.6) / +5.8 (6.2) |
| 16 | +0.6 (0.5) (p_any chosen in all folds) | +0.4 (0.9) | 10.5 vs 11.2 | -0.9 (1.0) | -0.1 (0.8) / +1.5 (2.8) |

- **Not established.** No switch beats (b) by more than about 1 SE on any pool at any budget, the sign differs
  between pools, and at 10 tries the fitted thresholds jump between folds (p_any switch -0.9 (0.4) on clean).
- **At 6 tries the fit wants deep-first for (almost) every prompt** (p_any threshold at the pool minimum; df
  everywhere +0.4 (0.3) clean, +0.5 (0.5) eval300, real games 3.9% vs 2.0%). This is where the word-rules
  finding lives: on rule prompts deep-first is +11.6 (8.4) P500 points (pts/rd 73.8 -> 76.6, as in word-rules).
- **At 16 tries the rule-prompt advantage of deep-first is gone** (+1.5 (2.8); the switch -0.9): with 16 tries
  ep already ends 68% of rule rounds on a deep cut and only 1% with nothing. The small clean-pool gain of the
  16-try switch (threshold p_any >= 0.995 in every fold, deep-first on ~33% of non-rule and ~21% of rule
  prompts) comes from **non-rule** prompts where the model is near-certain something is accepted; it does not
  replicate on eval300 or the real games.
- Why the global finding (deep-first loses on all prompts) and the rule finding agree: risk is cheap only when
  something is almost surely accepted. At 6 tries the rule cull makes that true for rule rounds (1% none); at 16
  tries ep is already deep on those rounds, and elsewhere a p_any near 1 is too rare and too noisy a signal.

### Live policy (default of `solve.py --policy points3`)

`points3_policy.py`: rule-first candidates (cull before the cap, soft x0.1, fallback) for every `--utility`.
`--utility points` (default) and `many`: the ep order, i.e. (b), the only change with a consistent sign.
`target500`: the old target utility; `deep`: deep-first; `switch`: p_any switch with thresholds fitted on all
clean dev prompts (6 tries 0.084 = deep-first for almost all, 10 tries 0.120, 16 tries 0.995; nearest budget
used). The old points2 rule parser is no longer used by points3 (the new parser finds every dev prompt it did).
`solve.py`: only the `--utility` help text changed. Smoke test (`--no-lm --tries 16`, three made-up prompts: a
"starts with P" fruit, an "in Africa" country, a plain class): 4.5 s for the rule prompt (rule check over a
~76k-string union; points2 1.2 s), 0.4 s and 0.9 s for the others; the rule prompt's 16 guesses all start with P.

Caveats: 105 rule prompts (48 clean); the rule-prompt P500 is a 7-rule-round what-if. Thresholds chosen per fold
by P500 at P500 levels of 1-7% are noisy, and the SEs do not include the variance of that choice. The cull
inherits the acceptance pre-rank leak of `leaky` prompts (clean pool unaffected).

Files: `scripts/live/points3_rules.py`, `points3_switch.py`, `points3_rulefirst.py`, `points3_rfeval.py`,
`points3_rfrep.py`, `test_points3_rulefirst.py`, `points3_policy.py` (rewritten). Data: `data/live/points3/`
`rulefirst.npz`, `rfeval.npz`, `rfrep.json`, logs, `smoke_rf*`.
