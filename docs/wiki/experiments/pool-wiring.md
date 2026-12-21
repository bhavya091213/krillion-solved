# pool-wiring: scoring pool-v2 terms and merging them into points6 (points7)

Phase 2 of the pool v2 work ([pool-v2](pool-v2.md), phase-1 retrieval in `scripts/pool/pool_v2_retrieve.py`). Dev
prompts only; the locked test and `data/fresh/` were not read. Outputs: `data/experiments/pool7/` and
`data/models/points7/` (git-ignored).

## Bottom line

- **No measured gain.** Merged at face value, the new terms *lower* the score on the primary slice (days 101-156,
  182 prompts, adaptive): P(500+) 22.8% -> 21.0% (-1.8 +- 2.2), mean game 438.8 -> 431.0 (-7.9 +- 6.6). The
  discount chosen fold-honestly (per fold on the other folds' prompts) is also negative: 20.7%, 430.8 (-8.1 +- 4.7).
  Fixed discounts of 0.1-0.25 are within noise (+1.9 +- 1.4 and +2.1 +- 5.2 mean game). They were read off the
  same prompts, so they do not count as evidence.
- The scorer works as a ranker: the top 5 new terms per prompt by predicted points are accepted 6.6% of the time,
  against 1.8% in phase-1 union order. But **its probabilities are overconfident on the new days, and the history
  model is underconfident there**, so the two are not on one scale. On primary, pool terms with predicted 0.2-0.35
  are accepted 11%, while history rows with predicted 0.01-0.1 are accepted 18-19%.
- `--policy points7` is wired and tested, with a fallback to points6. **It should not be the default.**

## Phase 1 recall (from `results.json`)

Share of the accepted answers missing from the points6 candidates that a route finds within the top 10,000 new
terms. Precision is the accepted share among those 10,000.

| set | tier | missed | in pool | a | a2 | b | bkm | c | e | union |
|---|---|---|---|---|---|---|---|---|---|---|
| primary (182) | Krillion | 127 | 109 | 6.3% | 7.1% | 0.8% | 1.6% | 2.4% | 1.6% | 5.5% |
| primary | rare | 31,549 | 27,092 | 5.4% | 5.4% | 0.8% | 1.1% | 1.8% | 1.5% | 3.9% |
| primary | any accepted | 1,093,572 | 528,338 | 1.3% | 1.4% | 0.4% | 0.5% | 0.6% | 0.2% | 1.0% |
| secondary (200) | Krillion | 165 | 143 | 10.3% | 9.1% | 0.0% | 0.6% | 1.2% | 3.0% | 9.7% |
| secondary | any accepted | 103,391 | 64,873 | 5.3% | 5.1% | 0.6% | 0.9% | 1.5% | 2.2% | 4.6% |

Precision at 10k (primary): a 0.85%, a2 0.90%, b 0.28%, bkm 0.30%. Route e (21 rule prompts) has the highest
precision. Retrieval takes about 8.6 s per prompt.

## Scorer (`points7_core.PoolModel`, `points7_eval.py score`)

Features are label-free. Per term: rank and cosine per route, route count, gate, page views, zipf, word count,
position in the union, cosine z-scores within the prompt (a2, b), and the term's shape (length, digit, case,
punctuation). Per prompt, taken from the points6 round: nearest and top-5 past-prompt similarity, literal or soft
rule, fact pattern, number of history candidates, best expected points and mean top-16 P(accepted) of the history
rows, number of rows from route e, and prompt length.

Model: a binary LightGBM for acceptance (rejected rows subsampled to 15% and re-weighted), plus a 4-class
LightGBM for the tier group of accepted rows (common, rare, deep, Krillion). Five folds; both sets' rows train
it; a prompt is scored only by the model fitted on the other folds.

Top-k new terms per prompt by predicted expected points, primary:

| k | accepted | rare | deep+ | Krillion | prompts with >= 1 accepted | union order, accepted |
|---|---|---|---|---|---|---|
| 5 | 6.6% | 1.8% | 3.9% | 0.0% | 23.6% | 1.8% |
| 20 | 5.3% | 1.4% | 3.1% | 0.0% | 42.3% | 1.5% |
| 100 | 4.2% | 1.0% | 2.8% | 0.01% | 64.3% | 1.2% |

Secondary: 5.6%, 5.3% and 4.4% accepted at k = 5, 20, 100.

**Calibration** (held-out folds, `score7.json`), predicted -> observed P(accepted):

| bin | pool, primary | pool, secondary | history top-300, primary | history top-300, secondary |
|---|---|---|---|---|
| 0-0.02 | 0.010 -> 0.029 | 0.010 -> 0.015 | 0.010 -> 0.186 | 0.010 -> 0.038 |
| 0.05-0.1 | 0.070 -> 0.053 | 0.070 -> 0.047 | 0.072 -> 0.184 | 0.072 -> 0.100 |
| 0.1-0.2 | 0.137 -> 0.086 | 0.139 -> 0.100 | 0.142 -> 0.206 | 0.138 -> 0.143 |
| 0.2-0.35 | 0.256 -> 0.115 | 0.266 -> 0.226 | 0.257 -> 0.246 | 0.254 -> 0.228 |
| 0.35-0.5 | 0.408 -> 0.050 | 0.413 -> 0.300 | 0.414 -> 0.258 | 0.408 -> 0.245 |
| 0.5+ | 0.596 -> 0.031 (n 32) | 0.616 -> 0.430 | 0.615 -> 0.122 | 0.787 -> 0.226 |

On the new days the answer lists are huge, so almost any history candidate is accepted about 19% of the time,
whatever the model predicts. Pool terms the model rates highly are accepted far less often than predicted. A
single discount cannot fix this: the right factor differs by slice (adaptive picks per fold: 0.5, 0.25, 0.25,
0.1, 0.5).

## Game level (`points7_eval.py game`, 16 tries)

Both arms use the same code path, rebuilt for these 382 prompts: the points6 "dp" round (cull, plus engine terms
scored by an EngineModel fitted on the other folds), ordered by the points5 DP, with re-planning through
`adaptive_prep6` (the learned update). points7 adds the best 300 pool terms per prompt by expected points (source
3: no source prompts, zero embedding) and re-runs the same order. Closed sets and the points6 engine re-planning
keys (`ext`) are not in either arm. Both arms read the same cached fact-engine output (`rounds.pkl`).
Uncertainty: paired bootstrap (`points5_eval.paired`).

| slice | mode | discount | P(500+) | mean game |
|---|---|---|---|---|
| primary (182) | adaptive | 1.0 | 22.8 -> 21.0 (-1.8 +- 2.2) | 438.8 -> 431.0 (-7.9 +- 6.6) |
| primary | adaptive | fold-chosen | 22.8 -> 20.7 (-2.1 +- 1.7) | 438.8 -> 430.8 (-8.1 +- 4.7) |
| primary | adaptive | 0.25 | 22.8 -> 24.3 (+1.5 +- 2.1) | 438.8 -> 441.0 (+2.1 +- 5.2) |
| primary | fixed | 1.0 | 11.7 -> 9.8 (-1.8 +- 1.3) | 383.7 -> 374.8 (-8.8 +- 5.9) |
| secondary (200) | adaptive | 1.0 | 7.8 -> 8.2 (+0.4 +- 1.1) | 367.0 -> 368.4 (+1.4 +- 6.4) |
| secondary | adaptive | fold-chosen | 7.8 -> 7.8 (0) | 367.0 -> 367.0 (0) |
| pooled (382) | adaptive | 1.0 | 13.2 -> 13.0 (-0.2 +- 1.2) | 401.2 -> 398.2 (-3.0 +- 5.0) |
| pooled | adaptive | fold-chosen | 13.2 -> 12.6 (-0.6 +- 0.6) | 401.2 -> 397.4 (-3.8 +- 2.7) |

Points per round by group (all 382 prompts, adaptive; points6 -> points7 at discount 1.0 / fold-chosen):
weak nearest past prompt (similarity < 0.80, n 121): 50.5 -> 50.2 / 49.3. Spelling rule (n 30): 84.5 -> 84.5 /
82.5 (fixed order at 1.0: 81.0 -> 69.2). The rest (n 231): 57.4 -> 56.8 / 57.4. The weak-neighbour group is where
new terms should help most, and at discount 0.25 it gains +1.2 +- 1.0. That is not significant.

The absolute points6 level here (primary adaptive 22.8%, 438.8) is higher than in points6-facts.md (14.6%, 409).
That page took non-fact prompts from the stored points5 simulation, while here every prompt goes through
`adaptive_prep6`. Only the paired differences above are comparable.

## What did not work

- Raw merge: the overconfident top pool terms displace history rows that the game accepts more often.
- A single fold-honest discount: the best factor is unstable across folds, and the chosen arm loses on primary.
- Fact-term and closed-set prompts: pool terms change little there (the closed path is skipped in serving).

## How to run

    .venv\Scripts\python.exe scripts\live\points7_data.py            # fold-honest points6 rounds, ~5 min -> rounds7.pkl
    .venv\Scripts\python.exe scripts\live\points7_eval.py score      # OOF scorer, top-k, calibration (~3 min)
    .venv\Scripts\python.exe scripts\live\points7_eval.py game       # paired game comparison (~3 min)
    .venv\Scripts\python.exe scripts\live\points7_eval.py fit 0.25   # serving model, discount 0.25 (not validated)
    .venv\Scripts\python.exe scripts\live\solve.py --prompts data\live\<name>.json --policy points7 --tries 16
    .venv\Scripts\python.exe scripts\live\test_points7_solve.py      # KRILLION_TEST_POOL=1 adds the real GPU step

points7 runs the points6 rounds first, then loads the pool index (10.7 GB on the GPU) and merges. It falls back
to points6 on any error or after `KRILLION_POOL_TIMEOUT` seconds (default 900). The output files have the same
format as points6.

Measured on 7 made-up prompts (`--history dev`, with the user's chat app open): 285 s in total. That is the
points6 rounds in about 20 s, the index load in 162 s and retrieval in 7-31 s per prompt (about 100 s). Peak
dedicated GPU memory was 15.7 GB of 16 (including about 0.9 GB used by other processes), and the peak Python
working set was about 12 GB. It fits, but with almost no headroom. Pool terms entered the first 16 tries in one
of the 7 prompts (the "-ology" spelling prompt, 8 of its 16 tries).
