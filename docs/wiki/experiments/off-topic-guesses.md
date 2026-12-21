# Off-topic guesses ("Name a breed of dog" gets birds)

Agent: Opus, 2026-12-20. Read-only investigation, no language model anywhere, nothing in the solver edited.
Code: `scripts/experiments/offtopic/`; outputs `data/experiments/offtopic/` (git-ignored).

```
.venv\Scripts\python.exe scripts\experiments\offtopic\trace_prompt.py "Name a breed of dog"   # step 1 trace
.venv\Scripts\python.exe scripts\experiments\offtopic\explain_rows.py "Name a breed of dog" "Olive Springfly" ...
.venv\Scripts\python.exe scripts\experiments\offtopic\build_topic.py   # label-free topicality per row, ~15 min (GPU pool)
.venv\Scripts\python.exe scripts\experiments\offtopic\measure.py       # step 2-3 prevalence, causes
.venv\Scripts\python.exe scripts\experiments\offtopic\analysis2.py     # twins, confident misses, dev dog prompt
.venv\Scripts\python.exe scripts\experiments\offtopic\analysis3.py     # empty rounds by cause and category
.venv\Scripts\python.exe scripts\experiments\offtopic\fix_eval.py      # 6 gate families, cross-fitted, ~6 min
.venv\Scripts\python.exe scripts\experiments\offtopic\recal.py         # learned recalibration, cross-fitted
.venv\Scripts\python.exe scripts\experiments\offtopic\fix_confgap.py   # targeted "confident but far" gate
.venv\Scripts\python.exe scripts\experiments\offtopic\apply_dog.py "Name a breed of dog" 0.5 0.05 0
```

## Bottom line

- **Dog-breed prompt: the tier model is at fault**, fed by candidate pooling from broad neighbour lists.
  Retrieval works: the top neighbour is a near-twin ("Name a dog breed", cos 0.991, 113 answers). The next
  neighbours are cattle and horse breeds (0.881), then about 35 "Name an animal ..." prompts (0.78-0.86) with
  lists of 2,500-32,000 answers. Those broad lists supply 98% of the 10,000 capped candidates. The tier
  model gives birds and insects from them **P(deep cut) about 0.9 and P(rejected) about 0.07-0.12**. Its main
  reasons are the *absolute* best neighbour similarity (0.83-0.86 is a lot in this embedding space), the
  prompt-level size and union columns, and "was a deep cut in a neighbour at 0.83-0.86". No feature says "the
  top-1 neighbour is at 0.99 and this candidate is not in it". The twin's own dog breeds are in the set and
  ranked well (expected-points rank 0 and 2). But most of them are common answers (worth 10 points), so
  under the points utility a "90% deep cut" bird is worth more. The DP ordering just follows those
  probabilities. The acceptance cut keeps the birds (acceptance logits 0.2-1.9). `--no-lm` changes nothing for
  points2/points3: those policies never call the language model (Points2Policy sets `use_ranker=False`), so
  the flag only skips loading it.
- **On dev the confident version of this fault is rare.** Among top-6 guesses, 4.5% have predicted
  P(accepted) > 0.5. Of these, 34 guesses in all of dev come only from neighbours more than 0.05 below the top-1,
  and 6% of those are accepted (42% for the other confident guesses). Label-free "off-topic" signals (in a
  top-3 neighbour list, cosine to the parsed head noun, retrieval by head noun) barely separate accepted from
  rejected guesses (acceptance rate 0.19 with vs 0.23 without top-3 membership).
- **Type-only rounds fail for other reasons:** no close neighbour, neighbours whose lists are much broader
  than the true list, and a systematic 1.3-1.5x overestimate of P(accepted) and P(deep+) for the long shots
  the DP picks (details below).
- **No fix moves the game metric.** Six gate families, a learned recalibration and a targeted gate were all
  cross-fitted by fold at 16 tries. Every one is within noise of the baseline (best d P500 +0.3 +- 1.0); the strict
  gates hurt. A rejected guess is free, so an off-topic long shot costs only a try. Against the twin's list as
  a stand-in truth, even the bird-heavy dog list scores 85 at both 6 and 16 tries.
- **Recommendation: no topicality gate in the live policy.** Fix it where the fault is: add relative-similarity
  features to the tier model and refit (spec at the end).

## Step 1: trace of "Name a breed of dog" (points3 and points2, 16 tries, `--no-lm`)

Both policies give the same 16 guesses. Guesses 1-13 are birds and insects (for example Olive Springfly,
Black-winged cuckooshrike, Bronzewing). Guess 14 is Blue Picardy Spaniel, 15 is Dutch Shepherd, 16 is
Bloodhound (the safe try).

| stage | finding |
|---|---|
| retrieval | top-1 "Name a dog breed" 0.991 (113 answers); cattle / horse breeds 0.881; the other 37 of 40 are broad animal prompts, 0.78-0.86 |
| pooling | union 133,215 norms (118,828 from neighbours, 14,387 from the nearest-answer pool); after the cap 9,844 from neighbours, 156 pool-only |
| bird provenance | listed by neighbour ranks 3, 5, 7, 13, 23 ("animal starting with B", "animal with a colour in its name", ...), best similarity 0.83-0.86, cosine to the prompt 0.43-0.51 (dog breeds: 0.56-0.68) |
| acceptance cut | birds' acceptance logit 0.2-1.9; kept |
| tier model | birds P = [0.07-0.12 rejected, 0, 0, 0.88-0.93 deep, 0]; Dutch Shepherd [0.02, 0, 0.01, 0.96, 0]; Beagle / Poodle P(common or rare) 0.94 |
| top-3-neighbour members | 602 in the set; only 4 among the top 16 by expected points; mean P(accepted) 0.41 vs 0.90 for the other top-200 rows |
| ordering | the DP follows e / a: pure "deep" rows (birds) first, the safe try last; faithful to the probabilities |

Feature contributions (LightGBM `pred_contrib`, rejected minus deep logit) for the birds: best_sim 0.83-0.86
(-2.0 to -2.5), p_logsize (-1.5), sim_sum (-1.3), p_union (-1.0), nb_deep (-0.5 to -0.8). The only feature that
pushes the other way is p_top1 = 0.991 (+0.2 to +0.3).

Why it happens: in training, a neighbour at 0.83 is almost always another broad animal prompt with an
overlapping list, so "listed there as a deep cut" really does mean "likely accepted here". The made-up prompt
has a twin and a narrow true list, which the training data hardly contains (26 of 1,274 dev prompts have a
neighbour at 0.95 or more, and those score 81 points per round). The real dev prompt "Name a dog breed" (scored
out of fold, top-1 neighbour "Name a horse breed" 0.894) shows the milder form. Its first 15 guesses are mostly
obscure dog breeds plus a wallaby and a horse breed, none of them accepted; only the safe try is accepted.

## Step 2: how common (dev, out of fold, live points3 ordering, 16 tries)

Baseline: points utility DP, one safe try, rule fix, on `all.npz` (6-try clean points 38.5, the same as the
target-500 page). "top3" = share of the 16 guesses that are in a top-3 neighbour's list. "head" = in the list of
a top-3 prompt retrieved with "Name a <head noun>". "zero&>=50" = no accepted guess in the top 16 although 50 or
more accepted answers were in the candidate set (all of them ranked lower).

| category (clean pool) | n | pts/rd 16 | nothing accepted | accepted share of top 16 | predicted share | zero & >=50 in set | top3 share (16 / 6) | head share | pts/rd 6 |
|---|---|---|---|---|---|---|---|---|---|
| all | 574 | 48.8 | 29% | 0.21 | 0.25 | 13% | 0.69 / 0.68 | 0.46 | 38.5 |
| type only | 236 | 47.3 | 31% | 0.17 | 0.25 | 14% | 0.68 / 0.68 | 0.58 | 34.6 |
| fact | 151 | 50.2 | 25% | 0.21 | 0.27 | 13% | 0.75 / 0.71 | 0.40 | 42.0 |
| franchise | 90 | 40.4 | 38% | 0.17 | 0.24 | 7% | 0.76 / 0.79 | 0.51 | 31.3 |
| association | 34 | 44.6 | 35% | 0.21 | 0.25 | 24% | 0.77 / 0.76 | 0.20 | 34.6 |
| spelling | 50 | 74.3 | 8% | 0.48 | 0.22 | 4% | 0.34 / 0.33 | 0.23 | 66.0 |

All 1,274 dev prompts give the same picture (type only: 48.9 points, 29% nothing accepted). Other (10) and
sound (3) are too small to read.

## Step 3: what failing guesses and rounds have in common

Guess level (all dev, the top-15 guesses before the safe try, rejected vs accepted):

| signal | share of rejected guesses | share of accepted guesses | acceptance rate with / without |
|---|---|---|---|
| in a top-3 neighbour's list | 0.71 | 0.66 | 0.19 / 0.23 |
| only in lists >10x the top-3 median size | 0.12 | 0.09 | 0.16 / 0.21 |
| best supporting neighbour > 0.05 below the top-1 | 0.22 | 0.24 | 0.22 / 0.20 |
| cosine to the head noun < 0.5 | 0.09 | 0.07 | 0.16 / 0.21 |
| deep cut in 5+ other dev prompts | 0.25 | 0.33 | 0.25 / 0.19 |
| predicted P(accepted) > 0.8 | 0.02 | 0.07 | 0.53 / 0.20 |

Calibration of the chosen guesses: predicted P(accepted) under 0.5 is right (0.185 vs 0.186, 91% of guesses).
At 0.5-0.8 it is 0.62 predicted vs 0.33 actual, at 0.8-0.9 it is 0.85 vs 0.30, at 0.9 or more 0.97 vs 0.72.

The three biggest causes of empty type-only rounds (498 prompts, 29% nothing accepted at 16 tries):

1. **No close neighbour:** 58% of type-only prompts have a top-1 similarity under 0.85. They get nothing in
   33% of rounds, against 22% when the top-1 is at 0.9 or more.
2. **Neighbours broader than the true list (the dog pattern, mild form):** when the median list size of the
   top-3 neighbours is 2x or more the true size (208 prompts), 34-36% of rounds get nothing, against 23% when
   the neighbours are smaller. Small true lists are hard in general: under 100 answers, 37% get nothing; over
   1,000, 20%.
3. **Overconfident long shots (deep-cut bias):** for type-only top-15 guesses, predicted P(accepted) is 0.233
   against 0.174 actual, and P(deep+) is 0.144 against 0.099 actual (1.3x and 1.45x). Franchise and
   association are similar; spelling is the other way (0.22 predicted, 0.48 actual). Part of this is the
   winner's curse of picking the top of a ranking.

Generic terms are not a cause: almost no guess is accepted in more than 100 prompts. Deep cuts that recur in
other prompts are accepted *more* often, not less.

## Step 4: fixes tested offline (16 tries, clean pool of 574 prompts, paired bootstrap SE)

Baseline: P500 6.1% (SE 1.3), mean game 341.3, 29.3% of rounds with nothing accepted. Type-only rounds score
47.3 points. Each family's threshold and factor f (share of accepted probability kept: 0, 0.1 or 0.3) is
cross-fitted by dev fold on the clean pool by P500. "games" = the 152 real 7-round games (11.2% baseline).

| fix | scope | P500 | d vs baseline | mean game (d) | nothing accepted | type pts | games P500 / d mean |
|---|---|---|---|---|---|---|---|
| cosine to head noun < thr (0.40-0.65) | all | 5.8 | -0.3 +- 0.2 | 339.5 (-1.9 +- 1.1) | 29.3% | 46.8 | 11.2 / -1.3 |
| cosine to top-3 answer centroid < thr | all | 6.1 | +0.0 +- 0.4 | 342.0 (+0.6 +- 3.5) | 28.6% | 47.4 | 10.5 / +0.4 |
| cosine to top-3 answer centroid < thr | type only | 6.3 | +0.2 +- 0.4 | 343.5 (+2.1 +- 2.9) | 28.9% | 48.1 | 8.6 / -0.9 |
| must be in a top-k neighbour (k 1-10) | all | 5.0 | -1.1 +- 0.7 | 328.8 (-12.6 +- 6.4) | 33.6% | 43.9 | 6.6 / -19.8 |
| similarity floor: support >= top-1 - delta | all | 6.0 | -0.0 +- 0.2 | 341.3 (-0.1 +- 1.1) | 29.6% | 47.5 | 11.2 / -0.7 |
| similarity floor | type only | 5.7 | -0.3 +- 0.3 | 338.8 (-2.6 +- 2.8) | 30.0% | 46.4 | 9.9 / -3.3 |
| head-noun retrieval: in a top-k list (k 1-8) | all | 5.1 | -1.0 +- 0.7 | 336.3 (-5.1 +- 6.1) | 29.1% | 44.7 | 12.5 / -7.9 |
| top-k member or cosine to head noun >= thr | type only | 6.0 | -0.0 +- 0.2 | 341.4 (+0.1 +- 1.4) | 29.3% | 47.4 | 11.2 / -1.3 |
| learned recalibration of P(accepted) (LightGBM on topicality signals) | all | 6.4 | +0.3 +- 1.0 | 344.0 (+2.6 +- 8.1) | 29.3% | 46.4 | 9.2 / -11.7 |
| learned recalibration | type only | 5.8 | -0.2 +- 0.6 | 338.6 (-2.7 +- 5.2) | 30.1% | 46.4 | 8.6 / -7.7 |
| confident but far: P(acc) > a0 and support gap > delta | all | 5.9 | -0.2 +- 0.2 | 338.8 (-2.5 +- 1.6) | 30.0% | - | 11.2 / -2.3 |

Readings:

- Strict gates (top-k membership, head-noun retrieval, tight similarity floors) drop many good long shots. On dev,
  candidates from lower-similarity neighbours are worth keeping: at floor delta 0.02, P500 falls to 2.5% in sample.
- The best in-sample config (centroid cosine < 0.70, f = 0.3) is +0.2 P500, +2 mean: noise.
- The recalibration model's gain is mostly the tier model's own logit and p_top1, then gap and list-size ratio.
  It does not translate into better picks.
- The "confident but far" gate changes only 10-26 of 1,274 prompts on dev, so it cannot move dev numbers.
  On the dog prompt it removes the birds but insects with P(accepted) under 0.5 take their place. A pure floor
  (delta 0.12) keeps only dog, cattle and horse breeds. Against the twin's list as a stand-in truth, all
  versions score 85 (baseline at guess 5 with 6 tries and at guess 15 with 16 tries; gated at guess 3).
- Twin-only gating (top-1 at 0.95 or more, 26 prompts) gives 81.3 -> 84.4 points per round in sample (top-1
  membership, f = 0.1). That is about 0.5 SE, inconclusive.

## Step 5: recommendation

**Do not add a topicality gate, floor or head-noun filter to `points3_policy.py`.** None improves P500 or
the mean game on dev, and the strict ones cost 5-20 points per game.

The change worth making is in the tier model, because that is where the fault is. It is a refit, not a policy
edit: add four relative-provenance columns to `scripts/live/points_features.py` `features()` (and so to
`FEATURES`), computed from the same `g` / neighbour lists, label-free:

1. `gap_top1 = p_top1 - best_sim` (1.0 for pool-only rows);
2. `in_top1`, `in_top3`: listed by the top-1 / any top-3 neighbour prompt;
3. `log_size_ratio = log10(smallest list size among the neighbours that list the norm / median list size of the
   top-3 neighbours)` (9 for pool-only rows).

Then rerun `points2_fit.py` (fold models and final `multi5.txt`) and `points3_extend.py`. Judge it by the
16-try game metric with `points3_manyrep.py` and the cross-fitting used here, and also by calibration of
P(accepted) > 0.5 rows on twin and narrow-list prompts. This addresses the dog case at its source: the model can
learn that a 0.86 neighbour means little when the top-1 is at 0.99 and the candidate is not in it. Expect a
small effect on dev for the reasons above. The gain is robustness on near-repeat prompts, which grow more
common as history accumulates.

## Not verified

- The true accepted list for "Name a breed of dog" is unknown; the twin's list is only a stand-in.
- Head-noun retrieval was tested as a filter on the existing candidates, not as a full re-run of retrieval,
  features and tier model.
- The refit proposed in step 5 was not run.
- The `games` pool includes the 700 prompts where the acceptance pre-rank model saw the answers ("leaky"), as on
  the target-500 page.
