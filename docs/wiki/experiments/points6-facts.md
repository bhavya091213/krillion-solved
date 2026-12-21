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
