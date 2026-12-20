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
