# Log

Newest at the bottom. Scores are development prompts, 5-fold cross-validated, unless stated.

## 2026-12-19

- Scraped all 156 archive days and 76 unlimited games (1,624 prompts, 4.35M answers).
- Built dataset and frozen split: 1,274 development prompts in 5 folds, 312 locked test prompts.
- Baselines: random 1.1% top-1; least familiar 5.5%; learned familiarity tables 5.4%.

## 2026-12-20

- Embedded 3.37M distinct answers with bge-small-en-v1.5 on the GPU (DirectML).
- Tree ranker on familiarity + embedding features: 5.2% top-1. No gain over the baseline.
- Matched answers to English Wikipedia page views (November 2026 dump); 42.7% of answers matched.
- Tree ranker + page views: 6.1% top-1, 28.4% top-10, recall@50 58.7%, MRR 0.135. Now the base.
- Tier profile (Sonnet agent): Krillions look like "rare" answers by Wikipedia presence and views.
- Elimination analysis (Opus agent): no gain over a ranker; see findings.
- Cross-encoder (MiniLM, Krillion labels only) fine-tuning on the GPU, shortlist of 100.
- Built `scripts/harness.py` and launched parallel experiments: charm features, language-model
  surprise, Wikipedia depth, tree tuning, satisfaction cross-encoder.
- First cross-encoder (Krillion labels only): 4.0% top-1 alone on the top-100 shortlist; best blend
  with the tree MRR 0.138. Training loss fell (3.7 -> 3.3) but did not generalise.
- `surprise` (Opus): cheap surprise features + out-of-fold lift table: MRR 0.147, top-1 7.4%.
  Recognition and surprise both matter but add rather than multiply. Language-model likelihood not
  yet run (CPU too slow at 33 pairs/s; queued for the GPU).
- `wikidepth` (Opus): better matching, other-language editions, mobile share: MRR 0.139, noise.
  On every Wikipedia signal the Krillion looks like a "rare" answer.
- `charm` (Opus): incongruity, word distance and name shape equal random columns. Word ratings
  (humour, concreteness, emotion) give a small repeatable gain: MRR 0.142.
- `treetune` (Opus): binary logloss with balanced per-prompt weights, small trees, stacked auxiliary
  predictions, seed ensemble: MRR 0.152, recall@50 61.8%. Graded labels hurt.
- Launched `combine` (Opus) to join the tuned setup with the surprise and charm features;
  `satisfaction` (Opus, GPU) still training text models on Krillion + quip labels.
- `satisfaction` (Opus) done: text models learn the curator's taste only weakly. Alone they reach
  MRR 0.10-0.12 (below the tree at 0.135). Quip and tier labels add nothing over Krillion-only
  training. A three-way blend (tree + bi-encoder MLP + cross-encoder) reaches MRR 0.148
  (+0.013, bootstrap CI +0.001 to +0.024, weights picked on dev). The bi-encoder block covers
  every row; the cross-encoder has no test scores yet (its shortlist needs tree scores).
- `combine` (Opus) done: tuned binary setup + 25 wikidepth columns, 5 seeds x 2 aux builds:
  top-1 7.4%, top-10 33.3%, recall@50 62.3%, MRR 0.158. Under the binary setup the surprise and
  charm blocks do not help (surprise's lift columns were not nested; rebuilt nested they hurt).
  Wikidepth, noise under lambdarank, is worth +0.008 MRR here (10 of 10 paired runs).
  `final.py --fit-all` writes scores for every row. Launched `stack-sat` (Opus) to test blending
  the satisfaction scores on top with nested weight selection.
- `stack-sat` (Opus) done: neither satisfaction model helps on top of combine. With weights picked
  on held-out folds the bi-encoder blend is MRR 0.1568 and the three-way blend 0.1566 against
  0.1576 for combine alone; every fold picks weight 0 for the cross-encoder. Not included.
  Retraining the cross-encoder on combine's shortlist is not worth it (old shortlist already
  covers 90% of the reachable Krillions).
- Launched `lm-surprise` (Opus, GPU): distilgpt2 conditional log-probability as a feature block.
- `lm-surprise` done: every row scored in 31 minutes on the GPU (about 3,300 pairs/s). Under the
  base harness: +lm MRR 0.143 (top-1 7.0); with the surprise block 0.143 (overlaps, no gain).
  Launched one more ablation of the LM block under the combine setup, and a leak audit
  (python-reviewer, Opus) of the final pipeline before the single test evaluation.
- LM block under the combine setup: 4 columns (total and per-token conditional log-prob and their
  within-prompt percentiles) give +0.004 MRR, positive in 10 of 10 paired runs, recall@50 +1.6
  (interval excludes 0); MRR interval across prompts includes 0. Included in the final model.
- Leak audit (python-reviewer, Opus): no leakage, safe to score. Aux cache moved to backups and
  everything refit from scratch: CV top-1 7.8%, top-10 32.6%, recall@50 63.9%, MRR 0.161.
- **Locked test set scored once** (`scripts/score_test.py`, 312 prompts): top-1 3.8%, top-10
  17.9%, recall@50 38.1%, MRR 0.087; random pick 0.5%. See the index for the breakdown.
- 2026-12-20, after the test: `promptkernel` (answer history, prompt kernel) and `tastetypes` (quip
  reason types, recognition-recall gap): no gain beyond noise; repeat Krillions are real (30x chance,
  strongest on country prompts) but the ranker already ranks them high. `chatcurator`: a chat model
  picking blind from the accepted list gets 20% top-1 / 53% top-5 on 100-250 answer lists against
  3% / 20% for the ranker (n=30). `live-solver`: candidates from history hold the Krillion 45% of the
  time; top-10 about 4%.
- First live games. Day 157 (archive, guesses from prompt text only): chat-model guesses 7 of 7
  accepted as "rare", 0 Krillions; trained solver's guesses mostly not accepted. Day 158 (daily),
  chat model re-briefed with day 157's Krillions ("one step more obscure, with a story"): 1 Krillion
  (p6), 5 deep cuts, 1 rare; 585 points, better than 99.7% of players.
- Working conclusion: the Krillion is defined by a fact about the answer (what the quip says). No
  current feature carries facts. Next: Wikipedia lead text / chat-model judgements distilled into a
  small local model; Wikipedia title pool for candidates (in progress).
- `distill` pilot: 8 chat-model agents rated the ranker's top-60 candidates (blind, alphabetised,
  0-10) for 160 development prompts (`scripts/experiments/distill/`). A Krillion is in the
  shortlist for 67.5% of prompts. Ranker: top-1 8.1%, top-5 21.9%, top-10 31.2%, MRR 0.161.
  Chat ratings first: 18.8% / 50.0% / 59.4% / 0.318. Blend with weight picked on held-out
  prompts: 17.5% / 51.2% / 59.4% / 0.313 (MRR +0.15 [+0.10, +0.20] vs ranker). Top-1 by size
  (under 100 / 100-999 / 1,000+): ranker 25.0 / 1.2 / 0.0, chat 29.2 / 18.8 / 3.1.
- Wikipedia title pool (`scripts/pool/`, [wiki-pool](experiments/wiki-pool.md)): 6.3M strings; holds
  80.8% of dev Krillions and 57.8% of those never seen in another prompt, but prompt-cosine
  retrieval finds few (13.8% in the top 10,000). Needs a better selector before it helps.
- Points policy ([score-policy](experiments/score-policy.md)): tier-probability model + expected-
  points guess sequence. 300 dev prompts, 6 tries: 36.0 points per round vs 22.9 for the Krillion
  order. Utility weightings (game points, Krillion-heavy, deep-cut-or-better) are within noise.
- Day 158 replays in a signed-out browser (real game judgements, 6 tries per round): Krillion-order
  solver 290 points (better than 39% of players, 3 rounds with nothing accepted); points policy
  520 points (better than 98%: 4 deep cuts, 3 rares, every round accepted); chat model, played
  signed in, 585 (1 Krillion). Day 157 simulated from the reveal, 6 tries: points policy 355,
  Krillion-order solver 410, chat model 420.
- Candidate generation benchmark ([generate](experiments/generate.md)): chat model writes 60
  candidates from prompt text. With examples from similar past prompts, large model 77.5 points
  per round at 6 tries and Krillion first 20%; small model 65.5 and 7%; small without examples
  18.4 and 0%.
- Points policy v2 (`--policy points2`, [score-policy](experiments/score-policy.md)): prompt rules
  checked in code plus a safe last try. 300 dev prompts, 6 tries: 39.2 points per round vs 36.0
  (+3.2 +/- 1.9); nothing accepted 38% vs 47%. Target shaping, class merging, reweighting and
  calibration: no gain. Day 158 signed-out replay: 520 again (4 deep cuts, 3 rares, 11 submissions
  against 15 for v1). Re-ranking chat candidates with the tier model helps a weak generator
  (18 -> 66) and hurts the large model's own order (77.5 -> 74.8, Krillion rate 21% -> 5%).
- Metaprompt ([generate](experiments/generate.md)): one fixed instruction written from 1,174 past
  prompts' Krillions. Small model with it alone: 65.5 points per round at 6 tries, Krillion first
  6% (equal to retrieved examples); with examples as well 69.6 and 7%.
- Local model test, paused part-way (2026-12-20). llama.cpp b13549 Vulkan build runs on the RX 6900
  XT. Gemma 3 4B (Q4_K_M) with the metaprompt, 100 prompts: 36.1 points per round at 6 tries,
  39.5% of candidates accepted, Krillion first 0%; about 98 tokens/s, 4-10 s per prompt. Not yet
  run: 4B with examples (20 of 100 done), Gemma 3 12B (downloaded) in all three arms. Resume with
  `scripts/experiments/generate/run_local.py` (skips finished shards).
- Local models, complete ([generate](experiments/generate.md)): Gemma 3 12B Q4 with metaprompt +
  examples 46.7 points per round at 6 tries, 44% accepted, Krillion first 2%, 8.8 s per prompt,
  8.3 GB VRAM; Gemma 3 4B 37.5, 41%, 1%, 5.2 s. Hosted small model on the same prompts: 69.6, 80%,
  7%. Main gap: invalid or invented answers.
- No-language-model direction (2026-12-20). The user dropped chat models entirely and set the
  metric to a game total of 500+. Findings, each on its own page:
  - [retriever](experiments/retriever.md): trained retrieval over the Wikipedia pool finds the
    Krillion in its top 500 for 13.1% of prompts (cosine 3.5%) but points barely move: union with
    history 44.2 at 6 tries against 41.4 (inside noise).
  - [wikilists](experiments/wikilists.md): Wikipedia lists and categories through the API, 36.5
    alone, 41.5 with history. 32 of 54 failures have no list that could answer them.
  - [coverage-gap](experiments/coverage-gap.md): 80.8% of dev Krillions are pool titles, 86.4% are
    under some English Wikipedia title; the rest are minor named things, technical and foreign
    terms, species, compound phrases.
  - [prompt-types](experiments/prompt-types.md): hand-written parser, 40% of prompts get a runnable
    rule. Type only 39%, fact 29%, franchise 14%, spelling 9%, association 6%. No opinion prompts.
  - [opinion-prompts](experiments/opinion-prompts.md): soft prompts are property, association,
    behaviour and synonym prompts; deep cuts are the middle of each list by page views.
  - [target-500](experiments/target-500.md): points2 reaches 500 in about 1% of games at 6 tries
    (mean 270). No ordering change helps. Tries curve: 10 tries 3%, 16 about 6-7%, 30 12%, 60 21%.
    A deep cut is nearly always among the candidates but at model rank 20-100.
  - [word-rules](experiments/word-rules.md): spelling rules are applied exactly by the game. Hard
    filtering plus deep-first ordering: 74.6 points per round on the 105 rule prompts against 61.7.
- Rule-first pipeline ([target-500](experiments/target-500.md)): literal rules cull candidates
  before tier scoring; default of `--policy points3`. 16 tries: P(>=500) 6.1% -> 6.8%, rule prompts
  74.3 -> 80.4 points per round. Per-prompt ordering switch not established.
- [other-wikis](experiments/other-wikis.md): sister projects, 11 other-language Wikipedias, 38 topic
  wikis and word lists measured. All merged: Krillion coverage 86.4% -> 89.9%, deep cut 44.7% ->
  53.8%. Word lists and big-franchise wikis give the most answers per term added.
- [adaptive-guessing](experiments/adaptive-guessing.md): after a rejection the remaining candidates
  are accepted at 0.63x the predicted rate, 0.43x when they share sources with the rejected guess.
  Re-planning after each rejection with a one-parameter source discount: P(>=500) at 16 tries
  6.3% -> 9.4%, at 30 tries 13.1% -> 18.7%. Not yet wired into play.
- Day 158, fourth signed-out replay, points3 at up to 16 tries: 545 (5 deep cuts, 2 rares),
  better than 99%. Earlier the same day: points and points2 520, old solver 290.
- Adaptive re-planning wired into `solve.py --adaptive src` and `play.py --adaptive <file>`
  ([adaptive-guessing](experiments/adaptive-guessing.md)); falls back to the fixed order on any
  error. Live check, day 158, fifth and last signed-out replay, 16 tries: 595 (7 deep cuts),
  better than 99.76%. Fixed order the same day: 545.
- [off-topic-guesses](experiments/off-topic-guesses.md): "breed of dog" guessing birds is the tier
  model over-rating answers from broad neighbour lists. Eight gate-style fixes were null or
  negative; recommended fix is four new tier-model features (gap to top neighbour, in top-1 list,
  in top-3 list, list-size ratio).
- [ranker16](experiments/ranker16.md): LABEL LEAK FOUND. The count features `n_common`, `n_rare`,
  `n_deep`, `n_kr`, `share_common`, `share_kr`, `log_np` are leave-one-out over all dev prompts, so
  a row's own label can be read back; cross-fitting by fold does not remove it. Offline points2
  numbers are inflated (without those features: mean game 270 -> 253 at 6 tries) and live play has
  a train/serve mismatch. `accept.py` has the same issue. Like for like without the leaky features,
  training on hard rows adds about +20 mean game; P(>=500) within noise. Fix pending: per-fold
  counts that exclude the evaluated fold.
- Day 159 (2026-12-21), first fresh day for points3 with adaptive re-planning, signed out, 16
  tries: 430, better than 91%. Four deep cuts, one rare, one schooler, one round with nothing
  accepted. The empty round was a fact prompt (a country in its continent's top 5 by population):
  all 16 guesses were small countries, the usual deep-cut picks for country prompts, and the
  population rule was not understood. The schooler round guessed sports, not playing positions.
- Day 158 reveal captured from the archive (kept in data/fresh, not data/reveals). Its answer
  lists hold 921 to 47,979 answers, 93-99% deep cuts.
- Drift in the game: median answer-list size by archive day is 61 (days 1-20), 221 (41-60),
  639 (81-100), 1,504 (101-120), 3,459 (121-140), 3,720 (141-156). Recent days are far easier
  to get a deep cut on than the archive average, so pooled dev numbers understate current daily
  performance. Evaluation should be reported for recent days separately and by time order.
- [leak-fix](experiments/leak-fix.md): leak confirmed (in 81% of answer groups with both labels,
  count + label is constant). Honest baseline, points2 policy at 16 tries: P(>=500) 3.6%, mean
  game 321 (old 6.1%, 341); at 6 tries 0.4%, 236 (old 1.0%, 270). Part of the drop is the smaller
  offline history (locked-test lists were being used as history and are now excluded). On honest
  data the simple adaptive source rule gains nothing (+0.0 +/- 0.8); the learned update gains
  +1.5 +/- 0.9 at 16 tries. Both deployed models were trained with the train/serve mismatch.
- [pool-v2](experiments/pool-v2.md): expanded vocabulary built beside the old pool: 34.9M
  normalised terms in gates (default 8.5M; word 6.9M; food-brand 8.5M; long tail 3.9M; low value
  7.0M), all but low value embedded. Krillion coverage on dev 81.9% -> 87.5% with gates chosen per
  prompt (89.9% with everything open); deep cut 38.7% -> 46.1%. Not yet used by the live solver.
- [wikidata](experiments/wikidata.md): streaming extractor works on the dump while it downloads
  (13,500 entities/s; full dump about 2.5 h). Compact Parquet table: labels, aliases, sitelinks,
  about 45 properties, plus a class-tree side table. Query layer `scripts/wikidata/wd.py`
  (`find_class`, `instances_of`, filters, top-N within a group). At 57% of the dump: top-5
  countries by population per continent works with a first-continent rule; 573 dog breeds;
  positions by sport work. Known gaps: band members need P527 (schema v2), taxa need complete
  parent chains, some class words pick the wrong sense. Class recall for "country" 0.69,
  precision 0.006: a class must be combined with popularity and the prompt's rules.
- The app restart on 2026-12-20 damaged 67 MB of the raw dump at the resume point (file bytes
  47,543,222,272-47,610,315,263). The range was re-fetched to a separate patch file and
  decompresses cleanly; the raw file is to be patched once the download completes, before the
  schema v2 extraction.
- [refit-points5](experiments/refit-points5.md): honest refit judged by era. Dev has only 42
  prompts from days 121-156 (the locked test holds 210 of the 252). Primary metric from here on:
  archive days 101-156 (182 dev prompts), fold-honest, 16 tries. Reference there: 5.7% of games
  reach 500, mean 352. Chosen model `hardera` (topic features, hard rows, recent-day weights):
  9.6%, 374 (+3.9 +/- 2.7); pooled unchanged. With the learned adaptive update: 12.6%, 401.
  Recalibration over-corrects and is not used. Serving models saved in data/models/points5
  (dev-only history). Open decision: play-time history from dev only, or from all prompts.
- [fact-engine](experiments/fact-engine.md): prompts turned into Wikidata queries (location,
  number, time, relation to a named entity, origin, occupation), with the table 68.5% complete.
  A query for 194 of 1,274 dev prompts (15%), 158 resolved. On the 128 resolved fact prompts at
  16 tries: current model 66% of rounds accepted, 42.0 points per round; engine terms least
  popular first 80%, 57.1; on the model's 43 empty rounds the engine gets 79% accepted, 55.5
  points. Bare class queries do worse than the model (filter use only). Memory 13-15 GB is too
  high to sit beside the solver. A v2 property list is recommended in the page.
- points5 wired into solve.py / play.py (`--policy points5`, `--history {all,dev}`, learned
  adaptive update, rule-first cull: rule prompts 73.2 -> 80.1 points per round at 16 tries).
- Day 159 replayed signed out with points5 (all history, adaptive, 16 tries): 490, better than
  98% (points3 adaptive on the same day: 430, 91%). Three deep cuts on tries 1, 5 and 2, a
  fourth on try 5 in the playing-position round (30 points before), two rares, and the country
  population round ended on a 30-point answer at try 14 (nothing accepted before). Not a first
  play of the day, but the model and its settings were fixed without reference to this day.
- The site serves `/api/answer-popularity` after a daily game is completed: for each prompt,
  every answer players have given that day with a count (day 159: 30 to 6,777 answers per
  prompt, about 1.5 million picks per prompt). It is in every saved daily replies file. On day
  158, tiers follow pick share (median share: plankton 1.4%, schooler 0.5%, rare 0.03%, deep cut
  0.0002%), except Krillions, which sit at 0.8%, as popular as a schooler. Kept with the fresh
  games only; not used for play (reading it and replaying would be reading the answer list).
- [points6-facts](experiments/points6-facts.md): points6 = points5 + fact engine terms as an
  extra candidate source, ordered by the same DP (fact cull built but switched off: with a
  partial table and ambiguous names it removed too many real answers). Index slimmed from
  13-15 GB to about 3 GB. Fold-honest, 16 tries, adaptive: on the 137 fact prompts with engine
  terms 50.7 -> 73.8 points per round, rounds with something accepted 80% -> 98.5%; pooled dev
  P(>=500) 5.2% -> 7.2%, mean game 345 -> 363; days 101-156 unchanged (only 7 of 182 prompts
  get a query). Table v1 at 81%. Ranking prompts have no dev examples and are not yet handled
  well: the solver still opens with history candidates.
- points6, closed sets and engine re-planning: when a fact query defines the answer set exactly
  (3-300 terms) the set is guessed first, least popular members first, history candidates
  outside it after (not removed). A rule with chosen constants; no dev ranking prompt exists,
  and on 24 hand-picked set-like dev prompts the effect is within noise (+5.4 +/- 4.6 fixed,
  -5.8 +/- 4.9 adaptive). Engine terms after a rejection now keep about 0.5x (was 0.16x);
  play results unchanged within noise.
- Wikidata download complete (157,851,532,969 bytes); v2 table complete (211 shards). Fact engine
  rebuilt on it with new patterns: a query for 221 of 1,274 dev prompts, 211 resolved (was 194 /
  174). points6 refitted on v2, fold-honest, 16 tries, adaptive, pooled dev: P(>=500) 5.3% ->
  7.8% (+2.5 +/- 0.5), mean game 346 -> 367 (+21 +/- 3), empty rounds 23.3% -> 21.0%; days
  101-156: 14.2% -> 15.0% (within noise). Set-first priority restricted to ranking queries
  (with the API's general closed flag it cost -2.2 +/- 1.0 mean game under adaptive play).
- Code review of the live path: the update model was imported inside the first timed round
  (up to 25 s); now loaded before the browser opens. Also fixed: repeated guesses when rows run
  out, no points5 fallback around the fact step, disambiguation suffixes in typed strings,
  engine model / table mismatch check, adaptive rounds matched by prompt text as well as id.
- Day 159 replayed signed out with points6 (facts on, v2 table, adaptive, 16 tries): 545, better
  than 99%. The country ranking round took a deep cut on try 1 from the exact 30-country set
  (points5: 30 points on try 14; points3: nothing). The other six rounds played as in the
  points5 replay. Day 159 by solver version: points3 430, points5 490, points6 545. Caveat: the
  ranking rule was motivated by this day's failure, so this is a check that the fix works, not
  an independent test; the playing-position prompt still gets no fact query.

## 2026-12-21

- Popularity replay (the site's same-day answer counts, usable only after one play of the day):
  day 159 replayed with counts from its first play: 595, seven deep cuts on try 1, better than
  99.8%. Reported apart from first plays. See experiments/popularity.md.
- Pool v2 wired in as "points7" (27.9M embedded terms): days 101-156 P(>=500) 22.8% -> 21.0%
  (-1.8 +/- 2.2). No gain; points6 stays the default. See experiments/pool-wiring.md.
- Local page and terminal chat over the solver (scripts/ui), daily and Puffer modes; shared mode
  with an access code for use through a tunnel.
- Fact engine: lowercase prompts, membership phrasings and a dated member table (NATO, EU, G7
  ...); kind lookup outside the hand class table (opt-in, KRILLION_FACT_KINDS=1).
- Kind-agreement features: +2.7 points per round [-2.0, +7.3] on days 101-156; soft matching
  +5.1 [+0.8, +9.3] but fragile. Served behind KRILLION_KIND=1, off. See
  experiments/kind-features.md.
- Kind terms as a third points6 source with their own model and re-planning factors
  (KRILLION_FACT_KINDS=1 + POINTS6_KIND_TERMS=1; models points6_kinds3). Providers: Wikidata class
  lookup, Wikipedia category members (depth 1), medical lists. Pooled dev, adaptive: mean game
  +16.1 +/- 2.8, P(>=500) +3.0 points; days 101-156: +6.7 +/- 3.8 fixed, -2.3 +/- 5.7 adaptive.
  Off for scored games, on for the page and chat. A bug in the forward check (factors fitted on no
  rows) was fixed; corrected kinds2 forward result is 0.0 +/- 1.2 adaptive. See
  experiments/points6-facts.md and experiments/kind-index.md.
- Day 160 is not played by the solver's scheduled run: the owner plays it.

## 2026-12-25

- Daily run automated: `scripts/daily_run.py today --pop-replay` (prompts -> blind solve -> signed-out
  play -> ledger `data/fresh/runs.json` -> `data/fresh/`). One blind first play per day; popularity
  replays, forced plays and retries are recorded apart. See daily-run.md.
- play.py: a signed-out game now ends on the `/api/today/complete` reply (it used to wait 7 minutes
  for a reveal that never comes), and each try waits for its own `/api/submit` reply: a rejected try
  now costs about 0.3 s (was a fixed 1.5 s), with a 300 ms floor between submits. Sixteen tries take
  about 5 s of the 25-second round, so the try budget, not the clock, is the limit.
- Day 163 (2026-12-25), first true blind first play of points6 (learned adaptive, 16 tries, signed
  out): 485, better than 94% of players. Five deep cuts, one rare, one round with nothing accepted
  in 16 tries (a "something people get removed by a doctor" prompt: the candidates were procedures,
  not body parts). Popularity replay of the same day: 595, better than 99.76%; reported apart.
- points6 through solve.py needs `--tries 16`: without it the plan is made for 6 tries (the argparse
  default belongs to another policy). daily_run.py always passes it.
- Try budget raised from 16 to 48 in solve.py (points5 / points6 / points7, when `--tries` is absent; this
  replaces the note above) and daily_run.py (`--tries` overrides). Replay of days 101-156: mean game 414 -> 482,
  P(500+) 16.5% -> 43.7%. play.py now re-plans for the tries that still fit in the round (round_clock.py). See
  experiments/try-budget.md.
- Day 163 replayed signed out with 48 tries as a live check, not a first play: 545.
- Where points go at 16 tries (days 101-156, 182 rounds, loss against a deep cut every round): rounds
  with an accepted answer among the candidates that was never tried cost 79 points per game; a deep
  cut or better was among the candidates in 181 of 182 rounds, so vocabulary is not the bottleneck.
  Of 32 empty rounds, about 21 tried the wrong kind of thing and about 7 ignored a clause. A "bail
  out to the safest answers" rule for the last tries does not pay (K=2: +0.6 +/- 2.7; K=4: -13.7 +/- 7.0).
- Kind terms at larger budgets, paired against base under learned adaptive play: at 48 tries pooled
  dev +12.9 +/- 2.7 mean game (P(>=500) +5.3 points), days 101-156 -0.2 +/- 5.0; forward view
  (fit <= day 100, score 101-126) +5.4 +/- 5.0. The kind index reaches only 22 of the 182 recent
  prompts. Decision: on for daily_run.py scored games (points6 only; `--no-kind-terms` turns them
  off); solve.py's own default is unchanged.
- Round clock made robust after review: pace is the median of the last five tries, seeded at 0.33 s,
  so one slow reply no longer shrinks the plan (a 6 s first reply used to cost 61 points per game in
  simulation; now none).
- Rule parser: "at least N letters from the word W" (`letters_of`), "has a G in its name" / "without
  an E" (`contain` / `exclude`) in rules_letters.py. Four dev prompts change parse; none of their
  accepted answers is culled. The day-163 wording used to parse as a length rule.
- Day 163, the whole daily command with the final settings (48 tries, kind terms on), recorded as a
  forced replay and left out of the averages: 545 again (five deep cuts, two rares).
- Archive days 160-162 are not played yet: day 162's prompts were captured and solved in a dry run.
- Is fresher history worth having? Replay at 48 tries with the history cut off before each test day
  (models unchanged, all history features recomputed), pooled over days 61-126 (454 prompts): one week
  staler -3.6 +/- 5.8 mean game, one month staler -14.2 +/- 8.4; dropping the OLDEST month instead
  costs the same (-13.4 +/- 7.0), so what matters is history size, not recency. The nearest past
  prompt is from the last 7 days for 7.9% of prompts (4.6% by chance). Decision: newly played days are
  not appended to the play-time history for now; it would be low-priority upkeep, not a route to 500+.

