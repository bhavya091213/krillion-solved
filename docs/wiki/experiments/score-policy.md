# Points policy (maximise game points, not Krillion rate)

Agent: Opus, 2026-12-20. A second live policy on top of the live solver (`live-solver.md`): same candidates,
new tier models, and a guess *sequence* chosen for expected points. Code: `scripts/live/points_*.py`,
`scripts/live/score_policy.py`. Models: `data/models/points/` (git-ignored).

## How to run

```
.venv\Scripts\python.exe scripts\live\points_data.py            # LOO candidate tables, ~10 min
.venv\Scripts\python.exe scripts\live\points_data.py --ranker   # Krillion-ranker scores on eval prompts, ~22 min (GPU)
.venv\Scripts\python.exe scripts\live\points_eval.py            # fold fits, simulation, final models, ~6 min
.venv\Scripts\python.exe scripts\live\solve.py --prompts <file>.json --policy points [--utility points|kheavy|deep] [--tries 6] [--kind flat|hier]
.venv\Scripts\python.exe scripts\live\score_policy.py --day 157  # guesses for a fresh day, scored if a reveal exists
```

`--policy points` writes `<name>.points.guesses.json` (`{round: [guesses]}`) and `<name>.points.scores.json`
(tier probabilities per guess, expected points). It never overwrites the Krillion policy's files; the default
`--policy krillion` is unchanged. About 1 s per prompt after start-up (the flat model needs no LM).

## Design

1. **Utility (A).** Game points per tier: plankton 10, too clever 15, schooler 30, rare 60, deep cut 85,
   Krillion 100, 0 if rejected. The vector is a parameter (`score_policy.UTILITIES`): also `kheavy`
   0/0/0/20/60/100 and `deep` 0/0/0/0/1/1. Models predict five groups (rejected / common / rare / deep / Krillion);
   the common group's value is the dataset mix of its three tiers (26.1 points). No retraining per utility.
2. **Sequence (B).** A rejection costs a try, the first accepted guess ends the round. With a_i = P(accepted) and
   e_i = expected utility, a sequence scores sum_i prod_{j<i}(1 - a_j) e_i (candidates assumed independent).
   The best order of a fixed set is by e_i / a_i (value if accepted), highest first; the best set of n is found
   exactly by a DP over candidates sorted by that ratio (checked against brute force). Effect: long shots with a
   high value-if-accepted go first, safe common answers are kept for the end or dropped.
3. **Tier models (C).** Features per candidate (30, `points_features.py`): the acceptance model's 8 columns,
   page views, the norm's tier counts in other dev prompts (common / rare / deep / Krillion) and shares, the best
   similarity of a dev neighbour prompt where it had each tier group, dev-neighbour votes and mean tier, prompt-level
   columns (neighbour similarities, neighbour list size, union size), string length and word count. No quips, no
   list position; tier history comes from dev prompts only (test prompts give text and strings, as before).
   - `flat`: one 5-class LightGBM.
   - `hier`: stage 1a P(accepted) (binary) x stage 1b P(group | accepted) (4-class on accepted rows only).
   - `hier+R`: stage 2 re-estimates P(Krillion | accepted) by logistic regression on [hier logit, saved Krillion
     ranker raw score].
   Training rows: all 1,274 dev prompts, candidates leave-one-prompt-out exactly as the live solver builds them
   (k=40 + pool 20,000, acceptance pre-rank, cap 10,000), all accepted rows (max 600) + 1,200 rejected per prompt,
   weighted back to the capped set's composition. 1.72M rows.

## Evaluation (honest parts and the optimistic part)

300 evaluation prompts, 100 per size stratum (<100 / 100-999 / 1k+), drawn from dev prompts the acceptance model was
not trained on. Each is scored by tier models fitted with its whole dev fold left out, on LOO features, so a prompt's
own tiers never reach the model scoring it. Simulated play walks each policy's sequence against the true accepted
list (casefold norm match); the round scores the first accepted guess. Starred rows use the saved Krillion ranker,
which saw all dev Krillions: **optimistic**. Mean points per round (standard error about 2 at 6 tries):

| policy | 1 try | 3 tries | 6 tries | x7 (6 tries) | Krillion | deep | rare | common | none |
|---|---|---|---|---|---|---|---|---|---|
| current solver order (Krillion-ranked)* | 8.5 | 18.1 | 22.9 | 160 | 1.0% | 18.3% | 8.7% | 4.0% | 68.0% |
| acceptance-only order | 7.8 | 13.9 | 18.1 | 127 | 0.0% | 6.3% | 7.7% | 46.0% | 40.0% |
| most familiar (top 300 by acceptance, by zipf) | 5.2 | 10.8 | 15.1 | 106 | 0.3% | 10.0% | 5.3% | 17.0% | 67.3% |
| flat, P(accepted) order | 10.1 | 16.4 | 20.4 | 143 | 0.0% | 6.3% | 11.3% | 46.3% | 36.0% |
| flat, expected points order (no sequence model) | 15.4 | 26.2 | 32.2 | 225 | 1.0% | 19.0% | 18.0% | 21.0% | 41.0% |
| **flat, DP points (final)** | 15.4 | 27.8 | **36.0** | **252** | 2.3% | 27.0% | 14.7% | 9.0% | 47.0% |
| flat, DP kheavy | 15.2 | 30.1 | 37.5 | 263 | 3.0% | 32.0% | 10.0% | 4.7% | 50.3% |
| flat, DP deep | 17.0 | 29.2 | 36.7 | 257 | 2.3% | 34.0% | 8.3% | 2.0% | 53.3% |
| hier, DP points | 16.3 | 28.6 | 34.4 | 241 | 2.3% | 28.0% | 11.3% | 5.7% | 52.7% |
| hier+R, DP points* | 15.9 | 28.5 | 34.3 | 240 | 2.0% | 28.3% | 11.3% | 5.3% | 53.0% |

Points are scored with game points for every row; tier shares are at 6 tries. Flat DP points by stratum (6 tries):
33.4 / 28.2 / 46.3. Out-of-fold AUCs: accepted 0.797 flat, 0.793 hier vs 0.769 for the acceptance model; deep-or-better
given accepted 0.89-0.90; Krillion given accepted 0.78 flat, 0.79 hier, 0.80 with the ranker (ranker alone 0.68).

Reading: the points policy gives about +13 points per round over the current order (+90 per 7-round dive) at 6 tries,
roughly twice the acceptance-only baseline, and the gain is honest while the baseline is the optimistic one. Most
of the gain is (A)+(C), tier-aware expected value instead of plain acceptance (20.4 -> 32.2 at 6 tries); (B), ordering
by value-if-accepted with the sequence DP, adds about 4 more and cuts common-tier endings from 21% to 9%. Flat vs hier and the three utilities differ by about one standard error; the ranker
stage adds nothing measurable. Final choice: flat, game-points utility, no ranker (fastest, no LM).

**Calibration warning.** The model's own expected points for its sequences (about 60) are far above the realised
36: acceptances within a prompt are strongly correlated (when the candidates are off-topic, all six fail), and the
independence formula ignores that. The ranking of sequences is still useful; the absolute number is not.

## Fresh day 157 (never in any split; run once, nothing tuned on it)

Simulated with the day's reveal, points per round (per 7-round dive):

| guesses | 1 try | 3 tries | 6 tries |
|---|---|---|---|
| points policy (flat, DP points) | 12.1 (85) | 29.3 (205) | 50.7 (355) |
| current solver, saved guesses | 29.3 (205) | 37.9 (265) | 58.6 (410) |
| chat model, saved guesses | 60.0 (420) | 60.0 (420) | 60.0 (420) |

On this one day the points policy loses to both: its first guesses are long shots that missed (no tier at 1 try in
6 of 7 rounds), and the chat model's first guess was accepted as rare in all 7 rounds. Seven rounds is far too few
to overturn the 300-prompt result, but it is a real warning: the chat model's on-topic accuracy is something the
history-based candidates lack. Day 158 guesses: `data/fresh/day-158/day-158.points.guesses.json` (no reveal yet).

## Limits

- Candidates are still history-only (45% Krillion recall at the cap); constraints in the prompt are not checked, so
  the policy proposes off-constraint strings borrowed from similar prompts (an island nation for "isn't an island
  nation", cities outside the named countries).
- Independence between guesses is false (see calibration); a prompt-level "is this candidate set on topic" factor
  would fix the expected values and probably the ordering.
- The game model (first accepted answer ends the round, about 6 tries in 25 s) is the owner's description, not
  measured; duplicate or near-duplicate guesses are not modelled.
- Near-repeat prompts in history help (as in the live solver's recall); fresh prompts without close neighbours do
  worse, which day 157 may reflect.
- Ideas: re-rank chat-model candidates with these tier models (on-topic candidates + tier awareness); add a
  prompt-level acceptance factor; learn the sequence directly against simulated play.

## Files

`scripts/live/points_features.py` (features, tier table `data/live/cache/tiers.npz`), `points_data.py`,
`points_model.py`, `points_eval.py`, `score_policy.py` (utility, DP, live policy, fresh-day scoring), `solve.py
--policy points`. Data: `data/live/points/` (train.npz, eval.npz, ranker.npz, oof_*.npy, sim.json, logs),
`data/models/points/` (flat_flat.txt, hier_acc.txt, hier_tier.txt, stage2.json, meta.json),
`data/fresh/day-157/day-157.points.*`, `data/fresh/day-158/day-158.points.*`.

## Improving the points policy (points2)

Agent: Opus, 2026-12-20. Same 300 evaluation prompts, same protocol as `points_eval.py`: every per-candidate
number comes from a model fitted with the prompt's dev fold left out, on leave-one-prompt-out features; the
few scalars chosen in the evaluation (correlation strength c, isotonic maps, on-topic model) are cross-fitted
by fold. Points per round at 1 / 3 / 6 tries; tier shares and "none" at 6 tries; d6 / d3 = paired per-prompt
difference vs the current policy (flat, DP points) with a 95% interval (1.96 x SE of the paired differences).

```
.venv\Scripts\python.exe scripts\live\points2_fit.py              # fold fits of the target variants, ~10 min
.venv\Scripts\python.exe scripts\live\points2_eval.py [finals]    # ablation, ~1 min -> data/live/points2/ablation.json
.venv\Scripts\python.exe scripts\live\points2_gen.py small_ex large_ex small_plain   # generator re-ranking, ~4 min
.venv\Scripts\python.exe scripts\live\points2_fit.py --final multi5                  # data/models/points2/multi5.txt
.venv\Scripts\python.exe scripts\live\solve.py --prompts <file>.json --policy points2
.venv\Scripts\python.exe scripts\live\score_policy.py --day 158 --policy points2     # day-N.points2.*
```

### Ablation (300 dev prompts)

| variant | 1 | 3 | 6 | Krillion | deep | rare | common | none | d6 (95% CI) | d3 |
|---|---|---|---|---|---|---|---|---|---|---|
| current: flat, DP points | 15.4 | 27.8 | 36.0 | 2.3% | 27.0% | 14.7% | 9.0% | 47.0% | - | - |
| 1 shift utility in DP: 0/.15/.6/.85/1 | 15.6 | 27.6 | 35.7 | 2.3% | 27.3% | 13.7% | 8.3% | 48.3% | -0.3 (+-0.5) | -0.2 |
| 1 shift utility: 0/.15/.6/.85/.85 | 15.8 | 27.8 | 35.8 | 2.0% | 28.0% | 13.3% | 8.7% | 48.0% | -0.2 (+-0.9) | +0.0 |
| 1 shift utility: kheavy | 15.2 | 30.1 | 37.5 | 3.0% | 32.0% | 10.0% | 4.7% | 50.3% | +1.5 (+-2.6) | +2.4 |
| 1a regress utility u1 (x-entropy) + binary P(acc) | 15.5 | 25.9 | 32.0 | 1.3% | 19.0% | 20.3% | 9.7% | 49.7% | -4.0 (+-4.1) | -1.9 |
| 1a regress utility u2 (K = deep) | 16.4 | 28.2 | 34.3 | 1.3% | 23.7% | 17.0% | 10.3% | 47.7% | -1.7 (+-4.1) | +0.5 |
| 1b binary accepted x binary deep-or-better | 13.4 | 27.2 | 34.9 | 1.3% | 24.7% | 16.0% | 15.0% | 43.0% | -1.1 (+-3.8) | -0.6 |
| 1c 4 classes, rare merged into common | 14.2 | 28.0 | 37.4 | 4.3% | 26.3% | 13.3% | 13.7% | 42.3% | +1.4 (+-3.6) | +0.2 |
| 1c 4 classes, Krillion merged into deep | 14.0 | 26.9 | 37.1 | 1.3% | 28.7% | 16.0% | 7.7% | 46.3% | +1.1 (+-3.3) | -0.9 |
| 1d sqrt-balanced accepted-group weights | 16.0 | 27.6 | 35.4 | 3.3% | 24.3% | 15.3% | 8.0% | 49.0% | -0.6 (+-4.2) | -0.1 |
| 1e isotonic calibration of P(acc) | 14.9 | 27.8 | 35.8 | 3.3% | 30.7% | 8.7% | 5.0% | 52.3% | -0.1 (+-3.3) | -0.0 |
| 2 correlated failure, c = 2 (cross-fit chose 2 in all folds) | 15.4 | 28.3 | 37.1 | 2.7% | 30.3% | 12.3% | 6.0% | 48.7% | +1.1 (+-2.4) | +0.5 |
| 2 correlated failure, c = 4 | 15.4 | 27.5 | 34.2 | 1.3% | 25.0% | 15.0% | 12.0% | 46.7% | -1.8 (+-3.2) | -0.3 |
| 2 per-prompt on-topic factor (a / pi) | 15.4 | 27.8 | 35.9 | 2.3% | 27.7% | 13.3% | 9.3% | 47.3% | -0.1 (+-0.7) | +0.0 |
| 2 diversify (no two guesses with norm cos > 0.8) | 15.4 | 27.7 | 35.3 | 2.0% | 27.0% | 14.3% | 8.7% | 48.0% | -0.7 (+-1.1) | -0.1 |
| 2 safe fallback: last try = max P(acc), all try limits | 15.4 | 25.9 | 38.3 | 2.7% | 27.0% | 15.7% | 16.0% | 38.7% | +2.3 (+-1.7) | -1.9 |
| 2 safe fallback: last 2 tries | 15.4 | 23.0 | 37.6 | 2.3% | 25.0% | 17.0% | 19.0% | 36.7% | +1.6 (+-2.1) | -4.7 |
| 2 safe fallback: last try, only with 6+ tries | 15.4 | 27.8 | 38.3 | 2.7% | 27.0% | 15.7% | 16.0% | 38.7% | +2.3 (+-1.7) | +0.0 |
| 3 prompt rules checked in code (x0.02 on failing candidates) | 18.3 | 29.6 | 37.2 | 3.0% | 27.3% | 15.0% | 9.3% | 45.3% | +1.2 (+-1.1) | +1.8 |
| **final points2: rules + safe last try (6+ tries)** | **18.3** | **29.6** | **39.2** | 3.3% | 27.0% | 16.0% | 16.0% | 37.7% | **+3.2 (+-1.9)** | +1.8 |
| final + correlation c = 2 | 18.3 | 29.8 | 38.8 | 2.7% | 28.7% | 15.0% | 13.3% | 40.3% | +2.9 (+-2.6) | +2.0 |
| final on the 4-class rare-into-common model | 16.0 | 30.7 | 38.5 | 4.0% | 25.7% | 15.0% | 18.7% | 36.7% | +2.6 (+-3.4) | +2.9 |
| final with kheavy utility | 18.3 | 32.2 | 39.0 | 3.7% | 29.7% | 12.7% | 12.0% | 42.0% | +3.0 (+-2.4) | +4.4 |

Rules: the parser (`points2_rules.py`: starts / ends with a capital or quoted letter, hyphen or quoted string,
vowel / consonant, with "A or C" alternatives; contains a quoted string; N letters; "sound" / "syllable" skipped)
finds a rule in 84 of the 1,274 dev prompts (6.6%) and 99.9% of those prompts' accepted answers pass it. Only 18
of the 300 evaluation prompts carry one; on those 18, 6-try points go 56.1 -> 76.9 (d6 +20.8 +-16.2; 1 try 11.4 ->
59.7, none 33% -> 6%). Overall +1.2 (+-1.1) at 6 tries, all from those 18.

What was kept and why. Kept: rules (helps where it applies, cannot hurt elsewhere) and the safe last try
restricted to 6+ tries (the unrestricted version gains +2.3 at 6 tries but loses -1.9 at 3, because the DP of
n-1 plus a safe answer gives up a long shot early). Together +3.2 (+-1.9) at 6 tries, +1.8 at 3, +2.9 at 1;
nothing accepted 47% -> 38%. Not kept: every target shaping variant ("score shifting") is within noise of the
5-class model, mostly slightly worse; regressing on a compressed utility is clearly worse (fewer deep cuts);
calibration changes little (isotonic calibration only rescales a monotone signal the DP already ranks by);
the correlation factor (c = 2) and kheavy look slightly positive alone but do not add to the final; the
per-prompt on-topic factor and diversifying by embedding do nothing. Caveat: the fallback restriction
(6+ tries) and the final combination were chosen after seeing these same 300 prompts, so +3.2 is mildly
optimistic; the rule factor (0.02) was fixed beforehand. The model's expected points are still far above
realised points (correlated failure is real, but no tested way of modelling it changed the ordering usefully).

### Re-ranking language-model candidates (100 dev prompts per arm)

Generator strings scored with the fold models (`data/live/points2/folds/multi5_f<j>.txt`, the prompt's fold left
out), features built leave-one-prompt-out; strings absent from the history pool (13%, 6% for plain) get an
empty history block. Blend = average of the logits of the model's P(acc) and a generator-rank prior (acceptance
by rank, cross-fitted by fold), with the model's value-if-accepted, then the sequence DP. Matching as
`scripts/experiments/generate/score.py`. Points at 1 / 3 / 6 tries, Krillion rate at 6, d6 vs generator order:

| order | small_ex 1/3/6 | K@6 | d6 | large_ex 1/3/6 | K@6 | d6 | small_plain 1/3/6 | K@6 | d6 |
|---|---|---|---|---|---|---|---|---|---|
| generator order | 56.2 / 62.2 / 65.5 | 8% | - | 63.9 / 76.8 / 77.5 | 21% | - | 17.1 / 18.4 / 18.4 | 0% | - |
| tier model DP (generated only) | 40.7 / 58.2 / 65.2 | 4% | -0.3 +-6.2 | 53.8 / 67.4 / 71.9 | 3% | -5.5 +-4.9 | 35.4 / 52.6 / 58.0 | 2% | +39.6 +-5.2 |
| tier model P(acc) order | 35.2 / 39.3 / 39.9 | 2% | -25.6 | 50.8 / 54.0 / 55.1 | 2% | -22.3 | 29.5 / 30.9 / 31.2 | 1% | +12.8 |
| blend DP (generated only) | 50.0 / 67.5 / 72.0 | 7% | +6.5 +-6.4 | 55.7 / 73.0 / 74.8 | 5% | -2.6 +-4.3 | 41.2 / 59.7 / 66.3 | 5% | +48.0 +-5.4 |
| blend DP + rules + safe last try | 50.0 / 67.5 / 71.7 | 5% | +6.2 +-6.0 | 55.7 / 73.0 / 74.7 | 6% | -2.8 +-4.3 | 41.2 / 59.7 / 65.4 | 4% | +47.0 +-5.4 |
| union (generated + history), blend DP | 40.9 / 64.0 / 70.0 | 6% | +4.5 +-6.4 | 42.6 / 62.5 / 72.3 | 6% | -5.1 +-4.9 | 33.6 / 57.1 / 65.1 | 6% | +46.8 +-5.8 |
| generated first 3, then history DP | 56.2 / 62.2 / 63.5 | 8% | -2.0 | 63.9 / 76.8 / 77.7 | 21% | +0.2 | 17.1 / 18.4 / 18.4 | 0% | 0 |
| history DP only (points policy) | 21.4 / 32.4 / 41.4 | 3% | -24.1 | same | | | same | | |

Reading: language-model candidates are far better than history candidates on the same prompts (65-78 vs 41 points
at 6 tries; nothing accepted 0-2% vs 43%). The tier model is a good re-ranker when the generator's own order is
poor (plain prompt: 18 -> 66) and helps a little at 3 / 6 tries for the small model with the example prompt
(+6.5 +-6.4, not significant), but it hurts the large model's order (its Krillion rate 21% -> 5%): the tier model
learned Krillion-ness from history counts, which the large model already beats. It always loses at 1 try. Adding
history candidates to the generated ones does not help. Advice: with a good generator, keep its order (or blend
only from try 2 on); use the tier model as the re-ranker for weak or plain generators. points2 itself stays
history-only (no LM at play time); a generator-backed points3 would be the next step. Caveat: the generation
prompts' acceptance pre-rank model may have seen some of these 100 prompts (only the union and history rows use it).

### Fresh day 157 (run once after the final choice) and day 158

| guesses | 1 try | 3 tries | 6 tries |
|---|---|---|---|
| points2 | 12.1 (85) | 20.7 (145) | 50.7 (355) |
| points | 12.1 (85) | 29.3 (205) | 50.7 (355) |
| current solver | 29.3 (205) | 37.9 (265) | 58.6 (410) |
| chat model | 60.0 (420) | 60.0 (420) | 60.0 (420) |

No day-157 prompt carries a parsed rule, so points2 differs only by the safe last try; at 6 tries it ties points
(the sequence of 5 + safe answer reached the same tiers), at 3 tries it loses one rare (p4) because the first three
of a 5-long DP sequence are longer shots. Seven rounds; nothing tuned on it. Day 158 guesses:
`data/fresh/day-158/day-158.points2.guesses.json` (p6 "starts with a vowel" is rule-filtered).

Files: `scripts/live/points2_rules.py`, `points2_model.py`, `points2_fit.py`, `points2_eval.py`, `points2_gen.py`,
`points2_policy.py`; `solve.py --policy points2`, `score_policy.py --policy points2`. Data: `data/live/points2/`
(oof_*.npy, folds/, ablation.json, gen_*.json, logs), `data/models/points2/` (multi5.txt, meta.json),
`data/fresh/day-157/day-157.points2.*`, `data/fresh/day-158/day-158.points2.*`.
