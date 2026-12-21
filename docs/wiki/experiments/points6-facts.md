# points6: points5 + the fact engine

Agent: Opus, 2026-12-21. No language model of any kind. DEV prompts only (`split.json` `dev_folds`); the locked test,
`data/fresh/` and `data/live/day-15*` are never read. Follows [refit-points5](refit-points5.md) (live policy) and
[fact-engine](fact-engine.md) (Wikidata queries). Numbers below use the Wikidata table v1 at **81% (263 shards)**
unless marked; all fold-honest (each prompt scored with its fold's history, cap model, tier model, and an engine
model fitted on the other four folds).

## Bottom line

- **Slim fact index: 13-15 GB -> 2.4-2.8 GB, opens in 0.1 s.** Arrays are read on first use; a full read takes 1 s
  with a warm disk cache, 30-38 s cold on the busy D: disk (points6 reads it in a background thread while points5
  loads, so solve.py start-up is 10-22 s). Peak private memory of the whole `measure.py` run: 3.6 GB.
  `measure.py` results are unchanged (354 of 356 numbers identical; the 2 others are tie-breaks in the "mid"
  order on 2 prompts), and the run takes 104 s instead of 205 s.
- **Kept design: SOURCE with the DP (`dp`), no CULL.** Engine terms get a calibrated P(accepted) and tier split
  from a small logistic model and join the history candidates in the points5 DP. Re-planning uses the unchanged
  points5 learned update.
- **On the 137 dev fact prompts where the engine returns terms (16 tries): points5 43.1 points per round, 66%
  accepted (fixed) / 50.7, 80% (adaptive) -> points6 65.7, 89% (fixed) / 73.8, 98.5% (adaptive).**
- On all 194 dev prompts with a fact query: +16.0 +- 2.6 points per round fixed, +16.3 +- 2.4 adaptive. Rounds with
  nothing accepted: 35.6% -> 19.6% fixed, 19.6% -> 6.7% adaptive.
- **Primary metric (days 101-156, 182 prompts): essentially no effect.** Only 7 of the 182 prompts get a fact query
  and 1 changes outcome: adaptive P(500+) 14.2% -> 14.6% (+0.4 +- 0.4), mean game 408.5 -> 409.4 (+1.0 +- 0.9);
  fixed 11.5% -> 11.8%, 381.0 -> 381.9. Empty rounds unchanged (17.0% adaptive, 25.8% fixed).
- **Pooled dev (1,274): adaptive P(500+) 5.2% -> 7.2% (+2.0 +- 0.5), mean game 345.2 -> 362.6 (+17.4 +- 2.9),
  empty rounds 23.4% -> 21.4%; fixed 4.0% -> 5.6% (+1.6 +- 0.4), 323.8 -> 340.8 (+17.0 +- 3.2).** 78 (fixed) / 82
  (adaptive) of the 1,274 prompts change outcome. Pooled does not drop; it gains.
- So the game-level effect depends on how often today's prompts are fact prompts. Recent archive days have few
  (7 / 182); older days and unlimited mode have many (187 / 1,092). One fact prompt per 7-round game is worth about
  +16-23 points in expectation on that round.

## Design

### Memory (`scripts/facts/fx_slim.py`)

`fx_slim.py build` consolidates the per-shard Parquet cache (`fx_index.py build`) into flat numpy arrays under
`D:\Data\krillion-solved\wikidata\cache\facts\slim\n<shards>\`: QIDs (uint32, plus sorted copy and argsort),
sitelinks (uint16), each list property as a sparse CSR over non-empty rows (uint32) **with its reverse index
prebuilt**, quantities / years as (rows, values) of the non-missing entries only, P279 / P131 edges sorted by
parent, label / enwiki / alias strings as UTF-8 blobs with uint32 offsets, and the name-key index as 64-bit blake2b
hashes (sorted) with their QIDs, instead of an Arrow string table. Row order is exactly the old index's, so queries
return the same rows. `FX.load()` now returns the slim index (`FX_FULL=1` restores the old 13-15 GB load); it picks
the slim directory built from exactly the cached shards, else the largest older one (with a warning). Memory-mapping
was tried first and dropped: on the busy hard disk random page faults made `measure.py` crawl (CPU at 1%).
Lessons: numpy `searchsorted` on a uint32 array with a Python int casts the whole array per call (0.05 s); all
lookups now pass same-dtype queries. No sitelink floor and no dropped aliases were needed.

### CULL (built, measured, switched off)

`fact_filter` "fail" over the uncapped candidate union, culled before the cap like a broken literal rule
(`points6_core.score6`: removed while >= 50 pass, else they follow at x0.02). On dev it fired on 133 of 194 query
prompts and removed 604k strings, **4,178 of them accepted answers**. The culled strings are accepted answers at
0.9x (locations) to 3.9x (numbers, relations) the rate of the union as a whole: a "fail" string names a member of
the prompt's class (a country, a character), which makes it *more* answer-like, and the partial table and name
ambiguity (another character with the same name; the intended item missing from the table) turn real answers into
"fail". The gate (fold-honest: cull a pattern only where its culled strings are answers at <= 0.2x the union rate)
enables no pattern, so points6 never culls; `engine_model.json` `cull_patterns` lists enabled patterns and is empty.
The mechanism is tested and stays in the code for a fuller table (re-check `cull_ratio` after a rebuild).

### SOURCE (`points6_core.EngineModel`, `merge`)

Per engine term, label-free inputs: popularity percentile within the result (0 = least popular), log sitelinks,
distance from the median log sitelinks, log number of terms, whether a history candidate has the same loose key
(`cov_common.norm_key`) and then that candidate's tier-model logit P(accepted) and deep share, has-rank, and pattern
one-hots with pattern x percentile and pattern x mid-ness interactions. Two logistic regressions (C = 0.3,
standardised, each prompt weight 1 split over its terms): P(accepted) and P(common / rare / deep / Krillion |
accepted). Trained fold-honestly on the 137 dev fact prompts (40,840 terms); the serving copy on all of them
(`data/models/points6/engine_model.json`, coefficients only).

`merge`: a term naming a history candidate replaces that row's Q with the engine model's (which sees the history
score); other terms (best 300 by expected points) become new rows typed as the term's display label; literal and
sound rules apply to them as to history rows. The points5 DP (`points5_rulefirst.fixed_order`, safe last try,
passer first) orders everything. On the dev fact prompts 6.3 of the 16 fixed guesses are engine terms on average,
and the first guess is an engine term in 17 of 137 rounds.

**Simple hybrid** (points5's first 6 tries, then engine terms in the pattern's order, chosen per pattern on the
other folds: obscure for relations / numbers, mid for locations, mid or popular for origins, popular for
occupations): 63.0 points per round, 87% accepted (fixed) on the 137 prompts vs 65.7, 89% for `dp`; paired
`dp - hybrid` +1.9 +- 1.8 on the 194 query prompts: a tie at fixed order. **`dp` is kept anyway because the hybrid
has no adaptive form** (after the first rejection the learned re-planning orders by Q, so "engine terms from try 7"
cannot be expressed in the points5 adaptive file without changing play.py), and `dp` adaptive adds +10.2 +- 2.3 over
`dp` fixed.

### Re-planning (`adaptive_prep6`)

The adaptive file is the points5 format (`kind = "points5"`), so `play.py --adaptive` routes it to
`points5_adaptive_play` unchanged. Engine-only rows have no source prompts (mem 0) and a zero embedding; merged rows
keep their history sources and embedding. Checked: after rejecting the best engine-only row, the learned update
multiplies the other engine rows' P(accepted) by 0.16 (median; history rows 0.59). The data say the true discount is
gentler: after the top engine term is rejected the others are accepted at 0.53x their predicted rate (0.33x after
two rejections; by pattern: locations 0.36, relations 0.63, origins 1.3, occupations 0.08, numbers 0.0 on n = 49).
So the update over-discounts engine terms by about 3x but does not zero them, and adaptive still beats fixed by
+8.1 points per round on fact prompts. Giving engine rows the prompt's centroid embedding instead changed little
(75.0 vs 73.8 points, discount 0.21; not kept). A per-pattern engine discount (0.5 / 0.35 / ...) would need an
updater the play-time code does not have: a play.py change, left for later. No guess repeats (asserted in every
simulated round and in the tests).

## Numbers (16 tries, fold-honest)

Per round, dev prompts with engine terms (137) and by pattern. `acc` = share of rounds with something accepted;
points per round = tier points of the first accepted guess (0 when none).

| prompts | n | points5 fixed | points5 adaptive | hybrid fixed | points6 fixed | points6 adaptive |
|---|---|---|---|---|---|---|
| all with terms | 137 | 66% / 43.1 | 80% / 50.7 | 87% / 63.0 | 89% / 65.7 | **98.5% / 73.8** |
| d_relation | 84 | 60% / 39.1 | 71% / 48.3 | 92% / 66.5 | 93% / 65.9 | 99% / 72.4 |
| a_location | 27 | 85% / 55.9 | 96% / 61.5 | 74% / 59.4 | 85% / 67.8 | 96% / 77.0 |
| b_number | 13 | 69% / 36.9 | 100% / 50.8 | 100% / 81.2 | 100% / 81.2 | 100% / 82.7 |
| e_origin | 9 | 67% / 39.4 | 89% / 37.8 | 67% / 13.3 | 78% / 55.0 | 100% / 67.8 |
| e_occupation | 4 | 75% / 67.5 | 75% / 57.5 | 75% / 67.5 | 25% / 21.2 | 100% / 65.0 |
| all 194 query prompts | 194 | 64% / 40.5 | 80% / 50.4 | 79% / 54.6 | 80% / 56.5 | 93% / 66.7 |

Rows with n < 15 are anecdotes. Game level (7 independent rounds from the pool, exact convolution, 300 paired
bootstrap resamples; points5 = rule-first `hardera` as served, recomputed through the same pipeline on the query
prompts; other prompts unchanged by construction):

| pool | mode | P(500+) points5 -> points6 | mean game | empty rounds | prompts changed |
|---|---|---|---|---|---|
| R days 101-156 (182) | fixed | 11.5 -> 11.8 (+0.3 +- 0.3) | 381.0 -> 381.9 (+1.0 +- 0.9) | 25.8% -> 25.8% | 1 (7 with a query) |
| R days 101-156 (182) | adaptive | 14.2 -> 14.6 (+0.4 +- 0.4) | 408.5 -> 409.4 (+1.0 +- 0.9) | 17.0% -> 17.0% | 1 |
| pooled (1,274) | fixed | 4.0 -> 5.6 (+1.6 +- 0.4) | 323.8 -> 340.8 (+17.0 +- 3.2) | 29.7% -> 27.3% | 78 (194 with a query) |
| pooled (1,274) | adaptive | 5.2 -> 7.2 (+2.0 +- 0.5) | 345.2 -> 362.6 (+17.4 +- 2.9) | 23.4% -> 21.4% | 82 |

Sensitivity: labelling engine-only guesses by the pack's strict casefold key instead of the loose fact-engine key
changes little (137 prompts: 65.4 fixed / 72.4 adaptive; pooled adaptive +2.0 +- 0.5 P(500+), +16.4 +- 2.8 mean).

## Live game

    .venv\Scripts\python.exe scripts\live\solve.py --prompts data\live\<name>.json --policy points6 --tries 16 [--history all|dev]
      -> <name>.points6.guesses.json, .points6.scores.json (per guess: source history / facts / both; per round:
         pattern, terms, culled, fallback reason), .points6.adaptive.npz
    .venv\Scripts\python.exe scripts\play.py ... --adaptive data\live\<name>.points6.adaptive.npz   (as for points5)

If the slim index or `engine_model.json` is missing, or a fact call raises, the round is exactly points5 and the
reason is printed (stderr and the scores file). Timings (3 made-up fact prompts, all history): 56 s wall including
model and index load, 1.2-6.7 s per fact prompt; a dev archive day (7 prompts, 2 with a query): 47 s wall, 0.7-6.2 s
per prompt. Re-planning (`next_guess` after a rejection): mean 6.7 ms, max 13 ms over 150 calls.

## Rebuild on a newer table (no code change)

    set WD_TABLE_DIR=D:\Data\krillion-solved\wikidata\table_v2      (omit for table v1)
    set FX_CACHE_DIR=D:\Data\krillion-solved\wikidata\cache\facts_v2  (a separate cache per table)
    .venv\Scripts\python.exe scripts\facts\fx_index.py build        # per-shard cache (new shards only)
    .venv\Scripts\python.exe scripts\facts\fx_slim.py build         # slim index, 2-3 min; an older copy is renamed *.old<time>
    .venv\Scripts\python.exe scripts\facts\measure.py               # optional: fact-engine numbers + memory
    cd scripts\live
    ..\..\.venv\Scripts\python.exe points6_data.py                  # fold-honest rounds, ~10 min, 3 threads
    ..\..\.venv\Scripts\python.exe points6_eval.py rounds           # per-round table above (and --strict)
    ..\..\.venv\Scripts\python.exe points6_eval.py game             # game level vs points5
    ..\..\.venv\Scripts\python.exe points6_eval.py fit              # serving engine model + cull gate

The serving engine model must be refitted after a table change (term popularity and counts shift); `fit` also
re-derives `cull_patterns`. The same environment variables must be set when solving.

## Tests

- `scripts/live/test_points6_solve.py`: missing index -> `facts()` is None with the reason (fresh process, empty
  cache dir); facts off -> exactly the points5 order, Q and adaptive data (fact and plain prompt); cull removes a
  known failing candidate ("Japan" for a European-country prompt) and keeps unknowns; engine terms appear among the
  guesses of a resolved fact prompt; re-planning gives 16 distinct guesses with first = fixed first; the adaptive
  file loads through `play.load_adaptive` -> `points5_adaptive_play` and plays 16 distinct guesses. All ok.
- `scripts/test_play_adaptive.py`, `scripts/live/test_points5_solve.py`, `scripts/live/test_points3_rulefirst.py`:
  ok.
- End to end: solve.py `--policy points6` on 3 made-up fact prompts (rank, position in a sport, film by director)
  and on archive day 1 (dev); does it run only.

## Files

| file | what |
|---|---|
| `scripts/facts/fx_slim.py` | slim index build / load (`SlimFX`, same interface as `FX`), `mem_stats` |
| `scripts/facts/fx_index.py` | `FX.load` returns the slim index unless `FX_FULL=1` (+4 lines) |
| `scripts/facts/measure.py` | name keys from the slim index; memory in the summary (+8 lines) |
| `scripts/live/points6_core.py` | facts loader with fallback, `score6` (cull), `EngineModel`, `merge`, `hybrid_order`, `adaptive_prep6` |
| `scripts/live/points6_solve.py` | `Scorer6` and `solve` for solve.py |
| `scripts/live/points6_data.py`, `points6_eval.py` | fold-honest data build and evaluation |
| `scripts/live/solve.py` | `points6` in `--policy` and the dispatch (+5 / -3) |
| `data/models/points6/engine_model.json` | serving engine model, cull gate, hybrid orders (git-ignored) |
| `data/experiments/points6/` | rounds.pkl, eval*.json/.npz, game*.json, logs, solve checks (git-ignored) |

## Not verified / caveats

- The fact numbers use the table at 81% (263 shards); the v2 table will change coverage and term popularity: rerun
  the rebuild steps and refit.
- The adaptive numbers share the points5 learned update model, which was fitted on all dev prompts (in-sample for
  its own part, both arms alike, as in refit-points5.md). My recomputed points5 adaptive outcome matches the stored
  `sim.npz` "learned" outcome on 79% of the query prompts (the stored one came from the points3 simulation path);
  both arms of every comparison here use the same play-time path. Fixed-order outcomes match 100%.
- Engine-only guesses are scored by the fact-engine's loose key matching (the strict variant is reported); the game's
  real matching is unknown.
- The cull gate's choice of enabled patterns for training rows used the other folds including the test fold of a
  different split (a second-order effect on the engine model's history features only; no pattern was enabled in any
  fold, so it changed nothing).
- No dev prompt has a rank query (`b_rank`), so there is no engine-model term for it and no cull: on the made-up
  "top 5 by population in its continent" prompt points6 still opens with small countries from the history (the
  engine terms rank lower). The serving model is fitted with the all-history caveat of points5 (history logits from
  the all-history pack differ from the fold models').
- The engine over-discount after rejections (0.16 vs about 0.5) is measured, not fixed (needs a play.py change).
- An earlier slim build at 191 shards was renamed to `slim\n00191.old1797847282` (3.3 GB, superseded; not deleted).

## Closed sets and engine re-planning

Agent: Opus, 2026-12-21. DEV prompts only, fold-honest (factors, tier prior and engine model fitted on the other
four folds), 16 tries; same rounds.pkl (table at 81%) as above. Code: `points6_closed.py` (closed or open, tier
prior, set-first table, `replan.json`), `points6_replan.py` (play-time updater and planner),
`points6_replan_eval.py` (`rounds` / `game` / `fit`). Logs and numbers: `data/experiments/points6/replan_eval.*`,
`replan_game.*`, `closed_check/`.

### Closed sets (rule, not fitted)

- **Closed or open.** `fact_query_info(text)["closed"]` when the fact API gives it (it now does; any of
  `closed` / `closed_set` / `is_closed` / `exact` or `kind` = closed/open is read), else the local rule: the query is
  a ranking (pattern `b_rank` or a `rank` filter, "top N ... within a group"). Used only when the result has 3-300
  terms.
- **Change (2026-12-21): set-first for ranking queries only.** With the API's general closed flag driving priority,
  the refit on the complete v2 table showed set-first slightly harmful with adaptive play (pooled dev: mean game
  -2.2 +/- 1.0, P500 -0.31 +/- 0.16; fixed order +0.5 +/- 0.9), so `points6_closed.CLOSED_SOURCE = "rank"` now
  decides from the local rule only; the API flag is still recorded (`closed_api`, `closed_api_source` in the scores
  file). `CLOSED_SOURCE = "api"` restores the earlier behaviour.
- **Set first.** Every member (engine-only rows and history rows named by a term) gets P(accepted) = 0.8 (name
  mismatches; a constant, not fitted). Tier split given accepted: engine-only members get a prior from their
  popularity percentile within the set and the set size; history members keep their own tier-model split (c). The
  fixed order is the points5 DP *within the set* first, then the DP over the other rows for the slots left, then
  the usual safe last try over all rows (`points6_replan.prio_plan`). Out-of-set history rows follow the set; none is
  removed (d). Literal / sound rules apply as before (a failing member loses the priority).
- **Tier prior** (`replan.json` `tier_prior`, fitted on the accepted engine terms of the 137 dev fact prompts): the
  data confirm that less popular members sit in higher tiers, in every set size. Least popular fifth vs most
  popular fifth, share common: sets <= 8: 45% vs 78%; 9-20: 13% vs 83%; 21-60: 8% vs 80%; > 60: 3% vs 47%. Even
  sets of <= 8 are not all common, so the "small set, order does not matter" case never applies on dev data; the
  prior is interpolated between bins, so within a set the DP orders least popular first (ties: least popular first).
- **Play time.** Members stay first while the set is believed: P(set right) after kS rejected members =
  (1-pi)(1-m)^kS / ((1-pi)(1-m)^kS + pi(1-q)^kS) with m = 0.8, pi = 0.1, q = 0.05 (constants); members' P(accepted)
  is scaled by post + (1-post) q/m and the priority is dropped once post < 0.5 (after the second rejected member).
- **Cannot be validated offline**: no dev prompt has a ranking query, and the dev rounds were built before the API
  had a closed flag. As the closest check, a hand list of dev prompts whose *wording* defines a set (countries by
  region / language / area / population, capitals, NFL / NBA / MLB teams, Premier League clubs, cities over a
  population) with 3-300 terms was treated as closed: **24 prompts** (several of those engine sets are far from exact,
  e.g. 271 terms for countries in Asia). Fixed: points6 91.7% / 67.7 -> set-first 95.8% / 73.1 points per round
  (+5.4 +- 4.6, 8 changed). Adaptive: old points6 100% / 77.9, new re-planning 95.8% / 77.1, set-first 95.8% / 72.1
  (set-first - old -5.8 +- 4.9, 9 changed). Too few prompts to say anything: both differences are within 1.2 SE and
  point in opposite directions. On pooled dev the closed rule changes nothing measurable (fixed +0.7 +- 0.6 mean
  game; adaptive -0.7 +- 0.9), and in production it fires only on API-closed or ranking queries.

### Engine re-planning

- **What the 0.16x is.** The learned update cuts the other engine-only rows to a median 0.16x after one rejected
  engine row (P-weighted 0.16x) and to 0.15x after one rejected *history* row; history rows go to 0.58x (0.44x
  weighted) after an engine rejection. Raw outcome / prediction ratios on dev (three orders per prompt: the fixed
  order, engine rows first, history rows first; every prompt-step weight 1): engine-only rows after (1 engine, 0
  history) rejections 3.2x the learned prediction, after (0, 1-3) 3.5x; history rows after 1 engine rejection 1.8x.
  So the learned update over-discounts engine rows about 3x after any rejection, and history rows after engine
  rejections about 1.7x.
- **Fix** (`mult6`): the learned update keeps its per-row shape (a constant multiplier in its place played worse:
  70-73.7 vs 73.8 points per round on the 137 prompts for c = 0.1-0.8, `data/experiments/points6/replan_try/`) and its
  output is multiplied by a factor per (rejected engine-only kE, rejected history kH; counts capped at 3) for engine-only
  rows, and per kE for history rows (factors clipped to 0.02-5). Ratio of sums, shrunk toward the kE row's pooled ratio (pooled) or toward pooled
  (per pattern). Served: **pooled** (patterns too thin: 84 / 27 / 13 / 9 / 4 prompts; per pattern was no better).
  Served factors, engine-only rows, kE = 0..3 by kH = 0..3: kE 0: 1, 3.53, 3.46, 3.65; kE 1: 3.21, 2.81, 2.55,
  3.46; kE 2: 1.15, 1.36, 1.57, 1.61; kE 3+: 0.79, 0.44, 0.72, 2.37 (kE >= 2 cells are thin and shrunk); history
  rows after kE = 1, 2, 3+: 1.73, 1.58, 2.24.
- **Effect on beliefs** (fold-honest, rejecting the best engine-only row): other engine-only rows 0.16x -> 0.50x
  (median; 0.52x weighted), matching the 0.53x measured above; after rejecting the best history row, engine-only rows
  0.15x -> 0.52x; history rows after an engine rejection 0.58x -> 1.0x.
- **Effect on play: none measurable.**

| prompts | points6 fixed | old adaptive | new adaptive (pooled) | new - old |
|---|---|---|---|---|
| 137 fact prompts with terms (per round) | 89% / 65.7 | 98.5% / 73.8 | 97.1% / 73.4 | -0.4 +- 1.3 (16 changed); per pattern 0.0 +- 1.5 |
| 194 query prompts (per round) | 80% / 56.5 | 93% / 66.7 | 92% / 66.4 | -0.3 +- 0.9 |
| pooled dev 1,274, P(500+) | 5.6 | 7.2 | 7.1 | -0.06 +- 0.17 |
| pooled dev, mean game | 340.8 | 362.6 | 362.4 | -0.3 +- 1.0 |
| pooled dev, empty rounds | 27.3% | 21.4% | 21.6% | |
| R days 101-156 (182): P(500+) / mean | 11.8 / 381.9 | 14.6 / 409.4 | 14.2 / 408.5 | -0.4 +- 0.4 / -1.0 +- 0.9 (1 prompt) |

  Calibrated beliefs do not buy points here: after a rejection the plan's *order* matters, and the learned update's
  per-row shape already orders the engine rows; raising their level mostly moves engine rows ahead of history rows a
  try earlier or later. The correction is served because it is the honest update (and needed for closed sets), not
  because it scores more. Re-planning stays fast: max 12.9 ms per step (p99 11.5 ms) over all simulated rounds.

### File format (backward compatible)

The adaptive file stays `kind = "points5"`; rounds may carry optional keys `src6` (0 history / 1 engine only /
2 both), `mult6` ((KMAX + 2) x (KMAX + 1), KMAX = 3; all ones = old behaviour), and for closed sets `prio6` (member)
and `closed6` ([m, pi, q]). `points5_adaptive_play.start_from` calls `points6_replan.extend` when `src6` is present
(+4 lines), and `next_guess` uses the state's `next` when set (1 line changed). Files without the keys (points5, and
points6 files written before this change) load and play exactly as before (tested against
`solve_check/madeup.points6.adaptive.npz` and `P3AP.next_guess`). `play.py` is unchanged. Without
`data/models/points6/replan.json` points6 serves as before (no closed rule, no factors).

### Made-up prompts (all history, 16 tries; `closed_check/madeup3.*`)

- Ranking, "top 5 by population in its continent": API closed, 30 terms; the first 8 guesses are all set members,
  least popular first by the tier prior; history candidates outside the set follow.
- "Name a member of The Beatles": the API flags it closed with only 4 terms (a partial set from the table: two
  well-known members are missing), so the 4 are guessed first and the history candidates follow from try 5.
  This shows the risk of trusting a closed flag on a partial table; the posterior drops the priority after two
  rejected members.
- "Name a type of cheese": no fact query (class only), exactly points5.

### Refit after the fact index is rebuilt

    cd scripts\live
    ..\..\.venv\Scripts\python.exe points6_data.py                 # rounds.pkl on the new table (~10 min, 3 threads)
    ..\..\.venv\Scripts\python.exe points6_eval.py fit             # serving engine model
    ..\..\.venv\Scripts\python.exe points6_replan_eval.py rounds   # fold-honest numbers above (~1.5 min)
    ..\..\.venv\Scripts\python.exe points6_replan_eval.py game     # game level
    ..\..\.venv\Scripts\python.exe points6_replan_eval.py fit      # data/models/points6/replan.json (pooled; "fit pattern" for per pattern)

## Kind lookup refit

Agent: Opus, 2026-12-21. DEV only, fold-honest, 16 tries, complete v2 table (211 shards). Question: should the fact
engine's wider kind lookup (`KRILLION_FACT_KINDS=1`, fact-engine.md "Parser") be on in the evaluated solver?

- **Wiring.** 114 of the 118 newly queried dev prompts parse as bare classes (`z_class`: "a citrus fruit",
  "a type of flower"), which points6 never turned into engine terms; only 4 get a fact pattern (3 a_location,
  1 e_origin). So with the lookup on and nothing else, points6 changes on 4 prompts. The treatment therefore also
  gives engine terms to bare classes *resolved by the kind lookup* (hand-table bare classes such as cheese still give
  none): `points6_core.kind_query`, on only with `KRILLION_FACT_KINDS=1` **and** `POINTS6_KIND_TERMS=1` (the solver
  page sets only the first, so its output is unchanged). The terms get no pattern one-hot in the engine model.
- **Baseline rebuilt**, not reused: the stored rounds.pkl predates the lowercase / membership parser fix (222 query
  prompts now, 221 then), so both arms were rebuilt on the current code: `data/experiments/points6_base` (lookup off)
  and `points6_kinds` (on); engine model and re-planning factors refitted per arm, fold-honest. The 222 shared rows
  are identical in both arms (history candidates, terms, pattern); 115 of the 118 new prompts return terms
  (pooled precision 0.22, median 0.22).

Paired, 300 bootstrap resamples (`points6_kinds_compare.py`, `data/experiments/points6_kinds/compare.json`):

| pool | mode | P(500+) base -> kinds | mean game | empty rounds |
|---|---|---|---|---|
| R days 101-156 (182) | fixed | 11.6 -> 11.7 (+0.16 +- 0.37) | 382.5 -> 382.3 (-0.2 +- 1.5) | 25.3% -> 25.3% |
| R days 101-156 (182) | adaptive | 15.7 -> 15.5 (-0.26 +- 0.56) | 413.3 -> 412.1 (-1.2 +- 1.7) | 17.0% -> 17.0% |
| pooled dev (1,274) | fixed | 6.6 -> 8.1 (+1.48 +- 0.38) | 350.2 -> 361.6 (+11.3 +- 2.5) | 26.2% -> 24.2% |
| pooled dev (1,274) | adaptive | 8.2 -> 9.1 (+0.93 +- 0.40) | 370.3 -> 374.3 (+4.0 +- 2.3) | 20.1% -> 20.0% |

Points per round (base -> kinds, paired difference):

| prompts | n | fixed | adaptive |
|---|---|---|---|
| newly queried | 118 | 48.6 -> 65.2 (+16.6 +- 3.4) | 54.7 -> 64.2 (+9.5 +- 3.3) |
| other query prompts | 222 | 63.4 -> 63.9 (+0.5 +- 0.8, 14 changed) | 69.7 -> 68.0 (**-1.7 +- 0.8**, 20 changed) |
| new, precision < 0.1 | 21 | 38.1 -> 49.8 (+11.7 +- 8.7) | 43.1 -> 40.0 (-3.1 +- 8.7) |
| new, precision 0.1-0.3 | 58 | 51.6 -> 62.9 (+11.3 +- 4.6) | 58.6 -> 64.8 (+6.2 +- 4.0) |
| new, precision > 0.3 | 36 | 49.2 -> 78.5 (+29.3 +- 6.1) | 55.1 -> 77.9 (+22.8 +- 6.3) |

- **The other prompts are not unchanged**, although their rows are identical: the engine model is one shared
  logistic model and the re-planning factors are pooled, so 115 extra training prompts (bare-class terms, mostly
  far less precise than the old fact terms) move the coefficients for every prompt. Adaptive play pays for it
  (-1.7 +- 0.8 per round on the 222). Fixed by a separate kind source, below.
- **Low precision does not clearly hurt** after the engine model scores the terms: precision < 0.1 is +11.7 fixed,
  -3.1 adaptive, both within noise on 21 prompts. No guard was tried (nothing to fix with confidence).
- **Days 101-156 see no gain** (few bare-class prompts there; adaptive -1.2 +- 1.7 mean). Pooled dev gains.
- **Not served.** The refitted models are in `data/models/points6_kinds/` (`engine_model.json`, `replan.json`); the
  serving code still loads `data/models/points6/`, and no switch for points6_kinds was added (the days 101-156
  condition for it was not met). Reproduce:

      cd scripts\live
      set KRILLION_FACT_KINDS=1& set POINTS6_KIND_TERMS=1& set POINTS6_EXP_DIR=...\data\experiments\points6_kinds
      ..\..\.venv\Scripts\python.exe points6_data.py                  (~13 min; base arm: both switches unset, points6_base)
      ..\..\.venv\Scripts\python.exe points6_replan_eval.py rounds
      ..\..\.venv\Scripts\python.exe points6_kinds_compare.py <points6_base dir> <points6_kinds dir>
      set POINTS6_MODEL_DIR=...\data\models\points6_kinds& ..\..\.venv\Scripts\python.exe points6_eval.py fit  (then points6_replan_eval.py fit)

  `POINTS6_EXP_DIR` / `POINTS6_MODEL_DIR` default to `data/experiments/points6` / `data/models/points6`.

### Separate kind source (`points6_kinds2`)

Agent: Opus, 2026-12-21. Kind-lookup terms are a third source beside history and fact terms, with their own engine
model and their own pooled re-planning factors. Rows come from `points6_kinds/rounds.pkl`, tagged by source:
`kind:fx_kinds` (no fact pattern, terms from a kind provider; 114 prompts) or `fact`. Everything on the fact side
(engine model, cull patterns, factors, closed-set prior) is fitted on the base arm's 222 prompts only, in the base
arm's order (asserted: same rows, folds, order), so those prompts are scored exactly as in the base arm. The one
newly queried prompt with a fact pattern and terms (e_origin) is scored by the fact model but not trained on.
Kind prompts get no closed-set rule.

**Identity:** per-prompt outcomes of all 222 base prompts are bit-identical to `points6_base/replan_eval.npz` in
every variant (p5_fix, p5_ad, dp_fix, dp_ad, new_pool: 0 mismatches), so **no residual difference in adaptive mode
either**; no-query prompts take the same stored points5 outcome in both arms (asserted in `game()`).

Paired vs base, 300 bootstrap resamples (`data/experiments/points6_kinds2/compare.json`). Note: the dev part of the
"R days 101-156" pool runs to day 126 (later days are not dev).

| pool | mode | P(500+) base -> kinds2 | mean game | empty rounds |
|---|---|---|---|---|
| R days 101-156 (182) | fixed | 11.6 -> 12.2 (+0.65 +- 0.46) | 382.5 -> 384.4 (+1.9 +- 1.2) | 25.3% -> 25.3% |
| R days 101-156 (182) | adaptive | 15.7 -> 15.7 (+0.00 +- 0.50) | 413.3 -> 413.3 (+0.0 +- 1.2) | 17.0% -> 17.0% |
| pooled dev (1,274) | fixed | 6.6 -> 8.3 (+1.66 +- 0.35) | 350.2 -> 362.1 (+11.9 +- 2.4) | 26.2% -> 24.4% |
| pooled dev (1,274) | adaptive | 8.2 -> 9.4 (+1.22 +- 0.39) | 370.3 -> 377.1 (+6.8 +- 2.2) | 20.1% -> 19.5% |

| prompts (points per round) | n | fixed | adaptive |
|---|---|---|---|
| newly queried | 118 | 48.6 -> 66.9 (+18.4 +- 3.5) | 54.7 -> 65.3 (+10.6 +- 3.3) |
| old query prompts | 222 | 63.4 -> 63.4 (0, 0 changed) | 69.7 -> 69.7 (0, 0 changed) |
| new, precision < 0.1 | 21 | 38.1 -> 49.0 (+11.0 +- 9.6) | 43.1 -> 48.3 (+5.2 +- 8.3) |
| new, precision 0.1-0.3 | 58 | 51.6 -> 67.7 (+16.0 +- 4.7) | 58.6 -> 63.1 (+4.5 +- 4.4) |
| new, precision > 0.3 | 36 | 49.2 -> 77.1 (+27.9 +- 6.2) | 55.1 -> 79.4 (+24.3 +- 6.0) |

**Forward in time** (`forward_<day>.json`; fit on archive days <= day only, unlimited-mode prompts in neither):
day 130 leaves nothing to score (dev archive ends at 126). Fit <= 100 (221 query prompts, 81 kind), score days
101-126: 19 query prompts, 8 kind; per round on the 8: fixed +3.1 +- 5.7, adaptive +6.3 +- 4.1; game pool
(182): fixed mean +1.0 +- 1.5, P(500+) +0.32 +- 0.53; adaptive mean +1.9 +- 1.2, P(500+) +0.78 +- 0.52. Fit <= 110:
13 query prompts, 5 kind, no outcome changed. Too few kind prompts late in the archive to say more.

**Served behind the switch, not the default.** With `KRILLION_FACT_KINDS=1` and `POINTS6_KIND_TERMS=1`,
`points6_core.model_dir()` is `data/models/points6_kinds2/` (unless `POINTS6_MODEL_DIR` is set): `engine_model.json`
and `replan.json` are the base-arm fit (222 prompts, so fact prompts differ slightly from the default model, fit on the
older 221-prompt rounds), plus `kind_model.json` and `replan.json["mult_kind"]`. The shard check applies to both
models; a missing or mismatched kind model drops kind terms only. With either switch unset the output is byte-identical
to before (`solve.py --policy points6 --adaptive learned` on made-up prompts: guesses and adaptive file identical, scores
identical except timings). Example ("Name a type of noodle"): 277 kind terms, the order changes from try 2; "Name a citrus
fruit": 56 kind terms; "Name something you take to the beach": no query, unchanged.

**Adding a kind provider** (`points6_core.KIND_PROVIDERS`): a provider is `(tag, fn(text, pat) -> [(display, loose
key, popularity on the sitelinks scale, rank or None)])`, tried in order for prompts with no fact pattern (pat None or
`z_class`). The kind model uses `KIND_FEATURES` only (popularity percentile, log popularity, distance from the median,
log term count, in-history flag, history logit and deep share, has-rank). A new tag is ignored by the solver until
`replan.json["mult_kind"]` has an entry for it, so it can be added without touching the fact model: rebuild the kinds
rounds (note `points6_data.py` only visits prompts with a fact query), then rerun `rounds2` and `fit2`. Reproduce:

    cd scripts\live
    ..\..\.venv\Scripts\python.exe points6_kinds_compare.py rounds2 <points6_base> <points6_kinds> <points6_kinds2>
    ..\..\.venv\Scripts\python.exe points6_kinds_compare.py forward <points6_base> <points6_kinds> <points6_kinds2> 100
    set POINTS6_EXP_DIR=<points6_base>& set POINTS6_MODEL_DIR=<data\models\points6_kinds2>
    ..\..\.venv\Scripts\python.exe points6_eval.py fit & ..\..\.venv\Scripts\python.exe points6_replan_eval.py fit
    ..\..\.venv\Scripts\python.exe points6_kinds_compare.py fit2 <points6_base> <points6_kinds>
    ..\..\.venv\Scripts\python.exe test_points6_kinds.py      (4 ok; sets both switches itself)

### Not verified

- The closed-set rule on any real ranking prompt (none in dev) and on API-closed dev prompts (the dev rounds predate
  the flag; rebuild rounds.pkl, then select rows by `fact_query_info(text)["closed"]` for a direct check).
- The constants m = 0.8, pi = 0.1, q = 0.05 and the 3-300 size window are chosen, not fitted.
- Factors were fitted with each training prompt's out-of-fold engine model, which itself saw the test fold (a
  second-order leak, as for the cull gate). The update model shares the in-sample caveat of points5.

## Kind index providers

Agent: Opus, 2026-12-21. DEV only, fold-honest, 16 tries. Bare-class prompts ("a korean soup", "a fermented food")
get engine terms from the standalone kind index (`scripts/kinds/`, compact keyed lookup
`D:\Data\krillion-solved\kinds\index\compact\keys.parquet`) as well as from the Wikidata class lookup of kinds2.
No language model is involved.

**Design** (`points6_kindx.py`, `points6_kinds3_data.py`, `points6_kinds_compare.py rounds3 / forward3 / fit3`):

- Providers, as tags on each term: `wpcat1` (direct members of a matching Wikipedia category), `wpcat2` (articles
  of a same-head subcategory), `med` (MeSH / Uberon / DOID / HPO), `fx_kinds` (the class lookup). Popularity is the
  sitelinks of the Wikidata item with the member's loose key (1 if none).
- Guards: overview pages are dropped ("List of ...", "... in X"); prompts with a spelling / sound / lexical rule get
  no index terms; optionally (`clause`) prompts with a selecting clause get none; and kinds with more than `cap`
  members are skipped.
- Configuration (depth 1/2, cap 300/3000, clause guard on/off, precedence `fx` = class lookup first vs `union`) is
  chosen per test fold on the training folds' fixed-order points (16-config grid). `d1_cap3000_clause_union` won
  in 4 of 5 folds (grid mean 60.5 points per round vs 58.5-59.9); `med` is always on (too few prompts to choose).
- Each tag gets its own kind model when it has at least 10 training prompts (else the pooled `_all` model), with
  features computed among that tag's terms. Each source group (`wpcat` / `med` / `fx_kinds`) gets its own
  re-planning factors when it has at least 20 training rounds (else the pooled kind factors).
- 566 of 1,274 dev prompts resolve; 26 of them are base-arm prompts (hand-table bare classes with no terms before).

**Leak found and fixed.** Those 26 base prompts kept `fact_train`, so their new kind terms entered the fact model,
the cull patterns and the fact factors, which moved 12 ordinary fact prompts. The fact side now sees each row as in
the base arm (`compose_row` keeps it as `_fact`). Identity: 0 mismatches over all 5 outcome variants on the 196 base
prompts the index does not reach.

Paired, 300 bootstrap resamples (`data/experiments/points6_kinds3/compare.json`). The base column is recomputed for
the 639-prompt set, so its adaptive values differ from the kinds2 tables above.

| pool | mode | P(500+) base -> kinds3 | mean game | vs kinds2: P(500+) / mean |
|---|---|---|---|---|
| R days 101-156 | fixed | 11.6 -> 13.2 (+1.60 +- 0.90) | 382.5 -> 389.2 (+6.7 +- 3.8) | +0.94 +- 0.72 / +4.8 +- 3.5 |
| R days 101-156 | adaptive | 16.2 -> 15.6 (-0.60 +- 1.42) | 415.4 -> 413.1 (-2.3 +- 5.7) | -0.60 +- 1.35 / -2.3 +- 5.6 |
| pooled dev | fixed | 6.6 -> 9.5 (+2.93 +- 0.59) | 350.1 -> 370.3 (+20.2 +- 3.5) | +1.27 +- 0.47 / +8.3 +- 2.8 |
| pooled dev | adaptive | 8.8 -> 11.8 (+3.04 +- 0.63) | 375.7 -> 391.8 (+16.1 +- 2.8) | +1.75 +- 0.51 / +9.2 +- 2.4 |

Empty rounds (R / pooled): fixed 25.3% -> 25.3% / 26.2% -> 23.2%; adaptive 15.9% -> 15.4% / 18.5% -> 16.7%.
Points per round by the prompt's kinds3 source: `wpcat` (209) fixed +12.8 +- 2.8 vs base, +7.2 +- 2.4 vs kinds2;
adaptive +12.9 +- 2.4 / +8.0 +- 2.1. `fx_kinds` (43) is unchanged vs kinds2. `med` reaches 1 dev prompt. `fact`
(386) is unchanged. First accepted try over the 639 prompts, adaptive: none 13.6% / 12.5% / 10.0% (base / kinds2 /
kinds3), deep cut 49.5% / 52.7% / 56.2%.

**Forward-check correction.** `forward()` built only the test rows, so the factors in `forward_*.json` were fitted
on no records, i.e. all 1. `evaluate(..., build_key=...)` now builds the training rows, with in-sample engine
models. Results, fitting on days <= 100 and scoring days 101-126:

- **kinds2** (`points6_kinds3/forward_kinds2/forward_100.json`; 221 train / 81 kind, 19 test / 8 kind): fixed
  +1.0 +- 1.5 mean game (unchanged). Adaptive is now **+0.0 +- 1.2**, not the +1.9 reported above.
- **kinds3** (`forward_100.json`; 379 train / 166 kind, 68 test / 21 kind): fixed +6.7 +- 4.5 mean,
  P(500+) +1.60 +- 1.12; adaptive +3.5 +- 6.0, +1.45 +- 1.65.

**Served behind the switch, not the default.** With `KRILLION_FACT_KINDS=1` and `POINTS6_KIND_TERMS=1`,
`model_dir()` is now `data/models/points6_kinds3`. Its `kind_model.json` carries the config and per-tag models
(`_all`, `fx_kinds`, `wpcat1`, `med`); `replan.json["mult_kind"]` has entries for `all`, `wpcat`, `med` and
`fx_kinds`; the fact model is kinds2's. Set `POINTS6_MODEL_DIR=data/models/points6_kinds2` to serve kinds2 (that
directory has no config, so no index terms).

A serving bug, also present in kinds2, is fixed in `points6_solve.py`: with the switches on, a prompt with no
pattern and no kind terms raised in `mult_kind(None)`, so it fell back to the points5 round. It now gets the plain
points6 round, as in the evaluation.

Serving cost on 5 made-up prompts: +0.3 s per prompt, plus about 3.6 s for the first kind prompt (index load);
peak RAM +0.5 GB (10.9 -> 11.4 GB). With either switch unset, output is byte-identical to HEAD (guesses and adaptive
file; scores differ only in timings).

Examples: "name a common sports injury" now gets 32 wpcat terms; injuries such as Tennis elbow and Boxer's fracture
enter the top 12 by P(accepted), but the first tries in points order are still rare ball sports. "name a fermented
food": 82 terms (was none). "name a bone in the hand" is still not reached, and "name a nato member country" is
unchanged.

Reproduce:

    cd scripts\live
    ..\..\.venv\Scripts\python.exe points6_kinds_compare.py rounds3 <points6_base> <points6_kinds2> <points6_kinds3>   (~40 min)
    ..\..\.venv\Scripts\python.exe points6_kinds_compare.py forward3 <points6_base> <points6_kinds3> d1_cap3000_clause_union 100
    set POINTS6_MODEL_DIR=<data\models\points6_kinds3>& ..\..\.venv\Scripts\python.exe points6_kinds_compare.py fit3 <points6_base> <points6_kinds3> d1_cap3000_clause_union
    ..\..\.venv\Scripts\python.exe test_points6_kinds.py      (5 ok)
