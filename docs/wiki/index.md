# Krillion solver wiki

Working notes kept by the agents building this project. Start here.

- [Log](log.md): dated record of what was run and what it scored.
- [Experiment brief](experiment-brief.md): data layout, scoring harness and rules every experiment follows.
- [Findings so far](findings.md): what we believe about how the Krillion is chosen, and the evidence.
- Experiments (one page each, written by the agent that ran it): see `experiments/`.
- Solver map: `docs/solver-map.html`, one self-contained page with a flowchart and a page per approach.

## Current direction: 500+ per game, no language models

Since 2026-12-20 the goal is a **game total of 500 or more** (7 rounds; 5 deep cuts + 2 rares = 545, 7 deep
cuts = 595), using no language models: sentence-embedding similarity, tree models, rule code and knowledge
tables only. The metric replaced the top-1 Krillion rate because the game pays for every high tier, not only
the Krillion, and a rejected guess is free: on day 158 a Krillion-first solver scored 290 in a real game and
the points policy 520 on the same prompts. The ranker below finds the Krillion first only 3.8% of the time on
the locked test, so chasing it leaves most rounds empty. Results are now reported as the share of simulated
games reaching 500 and the mean game, at 16 tries per round (about what fits in a 25-second round).

**Where things stand (see the log for dates and details):**

- Current solver, points6: rule parser, history candidates cut to 10,000, Wikidata fact terms, 5-class tier
  model, expected-points order with a safe last try, re-planning after every rejection.
- Simulated on all 1,274 development prompts (fold-honest, 16 tries, re-planning): 7.8% of games reach 500,
  mean game 367, rounds with nothing accepted 21.0%. On recent archive days 101-156, the primary slice since
  the refit: 15.0% (within noise of points5's 14.2%).
- Real games: day 159 first play (points3 with re-planning) 430, better than 91% of players. Signed-out
  replays (not first plays): day 158 up to 595, day 159 545 with points6.
- The game drifted: median answer-list size grew from 61 (days 1-20) to 3,720 (days 141-156), so pooled
  development numbers understate current daily play. The development set holds only 42 prompts from days
  121-156.
- Not wired in yet: the expanded vocabulary (pool v2). Not handled: soft prompts (property, association,
  synonym; about 14% of prompts) and ranking prompts outside the hand-made rule.

**Label leak (read before using older numbers).** Seven tier-model count features (`n_common`, `n_rare`,
`n_deep`, `n_kr`, `share_common`, `share_kr`, `log_np`) were leave-one-out counts that let the model read a
row's own label; the old candidate path also used locked-test answer lists as history. Honest baseline
(points2 policy at 16 tries): 3.6% of games at 500 and mean game 321, where 6.1% and 341 had been reported.
**Every points / points2 / points3 offline number dated before [leak-fix](experiments/leak-fix.md) is
inflated**: the pages marked "pre-fix" below (score-policy, target-500, word-rules, adaptive-guessing,
off-topic-guesses, ranker16, and the points figures in retriever, wikilists and generate). Coverage figures
(how many answers a vocabulary holds) are not affected. The Krillion-ranker scoreboard and locked test result
further down use a different model that passed its own leak audit; they are not known to be affected.

| Page | What it found |
|---|---|
| [live-solver](experiments/live-solver.md) | Candidates from the 40 most similar past prompts hold the Krillion 45% of the time; Krillion in the top 10 about 4%. |
| [score-policy](experiments/score-policy.md) | Pre-fix. Tier model + expected-points order: 36.0 points per round at 6 tries vs 22.9 for Krillion order; points2 (rules + safe last try) 39.2. |
| [generate](experiments/generate.md) | Earlier language-model benchmark, now set aside. Large chat model with examples 77.5 points per round at 6 tries, Krillion first 20%; local Gemma 3 12B 46.7. |
| [wiki-pool](experiments/wiki-pool.md) | 6.3M Wikipedia titles hold 80.8% of dev Krillions, but prompt similarity finds only 13.8% within the 10,000 nearest. |
| [promptkernel](experiments/promptkernel.md) | Answer-history and prompt-kernel columns: no gain beyond noise. Repeat Krillions are real (30x chance) but already ranked high. |
| [tastetypes](experiments/tastetypes.md) | Quip reason types cannot be predicted from the prompt; no gain beyond noise. |
| [chatcurator](experiments/chatcurator.md) | A chat model picking blind from 100-250 answer lists: 20% top-1 / 53% top-5 vs 3% / 20% for the ranker (n=30). |
| [retriever](experiments/retriever.md) | Trained retrieval puts the Krillion in the top 500 for 13.1% of prompts (cosine 3.5%), but points barely move: 44.2 at 6 tries with history vs 41.4 (pre-fix, inside noise). |
| [wikilists](experiments/wikilists.md) | Wikipedia lists and categories: 36.5 points per round alone, 41.5 with history (pre-fix); 32 of 54 failures have no list that could answer them. |
| [coverage-gap](experiments/coverage-gap.md) | 80.8% of dev Krillions are pool titles, 86.4% are under some English Wikipedia title; the rest are minor named things, technical and foreign terms, species, compounds. |
| [other-wikis](experiments/other-wikis.md) | Sister projects, 11 other Wikipedias, 38 topic wikis and word lists: Krillion coverage 86.4% -> 89.9%, deep cut 44.7% -> 53.8%. |
| [prompt-types](experiments/prompt-types.md) | Hand-written parser gives 40% of prompts a runnable rule: type only 39%, fact 29%, franchise 14%, spelling 9%, association 6%. |
| [opinion-prompts](experiments/opinion-prompts.md) | No "overrated" opinion prompts; the soft prompts (12.8%, plus 0.9% popularity) are property, association, behaviour and synonym prompts. |
| [target-500](experiments/target-500.md) | Pre-fix. points2 reaches 500 in about 1% of games at 6 tries; no ordering change helps. Tries curve: 10 tries 3%, 16 about 6-7%, 30 12%, 60 21%. |
| [word-rules](experiments/word-rules.md) | Pre-fix. The game applies spelling rules exactly; hard filtering plus deep-first order: 74.6 points per round on 105 rule prompts vs 61.7. |
| [adaptive-guessing](experiments/adaptive-guessing.md) | Pre-fix. After a rejection the rest are accepted at 0.63x the predicted rate; re-planning lifted 500+ at 16 tries 6.3% -> 9.4%. |
| [off-topic-guesses](experiments/off-topic-guesses.md) | Pre-fix. Off-topic guesses come from broad neighbour lists; eight gate-style fixes were null or negative. |
| [ranker16](experiments/ranker16.md) | Found the label leak. Without the leaky features points2 drops from 270 to 253 mean game at 6 tries; ranking objectives order better but play no better. |
| [leak-fix](experiments/leak-fix.md) | Honest baseline at 16 tries: 3.6% of games at 500, mean 321 (was 6.1%, 341). Learned re-planning update +1.5 +/- 0.9; simple source rule +0.0. |
| [pool-v2](experiments/pool-v2.md) | 34.9M terms in gates; Krillion coverage 81.9% -> 87.5% with per-prompt gates, deep cut 38.7% -> 46.1%. Not used by the live solver. |
| [wikidata](experiments/wikidata.md) | Streaming extractor turns the 158 GB dump into a compact table with about 45 properties and a class tree; class words alone are imprecise (recall 0.69, precision 0.006 for "country"). |
| [refit-points5](experiments/refit-points5.md) | Results now judged on days 101-156: 9.6% / 374 vs 5.7% / 352 (suggestive, 1.4 SE); with learned re-planning 12.6% / 401. Isotonic recalibration hurts. |
| [fact-engine](experiments/fact-engine.md) | Prompts turned into Wikidata queries; on 128 resolved fact prompts at 16 tries, engine terms 80% of rounds accepted, 57.1 points vs 66%, 42.0 for the model. |
| [try-budget](experiments/try-budget.md) | 48 planned tries instead of 16: days 101-156 mean game 414 -> 482, P(500+) 16.5% -> 43.7%. Plans follow the round clock when the site is slow. |
| [points6-facts](experiments/points6-facts.md) | Fact terms as an extra source: on 137 fact prompts 50.7 -> 73.8 points per round; on the full table, pooled 500+ 5.3% -> 7.8%, mean game 346 -> 367. Fact cull switched off. |
| [popularity](experiments/popularity.md) | The site's same-day answer counts list only accepted answers; answers picked under 10 times were deep cuts in all 26,265 cases. Replay of day 159 using them: 595 (seven deep cuts). Needs one earlier play, so reported apart from first plays. |
| [pool-wiring](experiments/pool-wiring.md) | Pool v2 (27.9M embedded terms) wired in as "points7": 0.9% of retrieved terms are accepted; days 101-156 500+ 22.8% -> 21.0% (-1.8 +/- 2.2). No gain; points6 stays the default. |
| [kind-features](experiments/kind-features.md) | Half of all tries are answers of the wrong kind. Kind-agreement signals: +2.7 points per round [-2.0, +7.3] on days 101-156; soft matching +5.1 [+0.8, +9.3] but fragile. Served behind an option, off by default. |
| [kind-index](experiments/kind-index.md) | Kind -> members lists from Wikipedia categories (415,893 kinds; 472 of 1,274 dev prompts resolve, 24.5% of direct members accepted) and medical ontologies (18 prompts). As points6 kind terms: pooled dev mean game +16.1 +/- 2.8 adaptive; days 101-156 flat. On for the page and chat only. |
| [daily-run](daily-run.md) | `scripts/daily_run.py`: one command that fetches the day's prompts, solves blind, plays signed out and records the result in a ledger; first plays, popularity replays and retries are kept apart. First blind play of the current solver: day 163, 485 (better than 94%). |

The older sections below (scoreboard, locked test) belong to the earlier Krillion-first direction.

## Scoreboard (development prompts, 5-fold cross-validated, 1,274 prompts)

| Model | Top-1 | Top-10 | Recall@50 | MRR |
|---|---|---|---|---|
| Random pick | 1.1% | 10.9% | | |
| Least familiar word (wordfreq) | 5.5% | 24.7% | | |
| Tree ranker: familiarity + embeddings | 5.2% | 24.5% | | |
| Tree ranker: + Wikipedia page views (current base) | 6.1% | 28.4% | 58.7% | 0.135 |
| Base + cross-encoder trained on Krillions only (30% blend) | 6.3% | 29.6% | | 0.138 |
| Base + Wikipedia depth features ([wikidepth](experiments/wikidepth.md)) | 6.1% | 29.7% | 59.3% | 0.139 |
| Base + word ratings ([charm](experiments/charm.md)) | 7.1% | 29.3% | 57.1% | 0.142 |
| Base + surprise features ([surprise](experiments/surprise.md)) | 7.4% | 30.5% | 58.9% | 0.147 |
| Tuned learning setup, base features ([treetune](experiments/treetune.md)) | 6.7% | 33.0% | 61.8% | 0.152 |
| Base ranker blended with two text models ([satisfaction](experiments/satisfaction.md)) | 6.6% | 30.9% | 60.4% | 0.148 |
| Tuned setup + Wikipedia depth, 10-model ensemble ([combine](experiments/combine.md)) | 7.4% | 33.3% | 62.3% | 0.158 |
| **Final: combine + 4 language-model columns** | **7.8%** | **32.6%** | **63.9%** | **0.161** |

Top-1 has a +/-1.3 point noise band on 1,274 prompts; MRR and recall@50 are the steadier guides.
Adding 20 random columns costs about 0.003-0.005 MRR.

The locked test set (312 prompts) was scored once, with the final model only (below).

## Locked test result (scored once, 2026-12-20)

Final model: tuned binary LightGBM on base + Wikipedia depth + 4 language-model columns, 10-model
ensemble, fit on all development prompts. 312 test prompts (archive days 127-156 and 15 unlimited
games). Random pick: 0.5% top-1.

| Group | n | Top-1 | Top-10 | Recall@50 | MRR |
|---|---|---|---|---|---|
| All | 312 | 3.8% | 17.9% | 38.1% | 0.087 |
| Archive | 210 | 2.4% | 12.9% | 28.1% | 0.061 |
| Unlimited | 102 | 6.9% | 28.4% | 58.8% | 0.141 |
| Sets under 100 | 38 | 10.5% | 57.9% | 92.1% | 0.243 |
| Sets 100-999 | 86 | 8.1% | 24.4% | 59.3% | 0.141 |
| Sets 1k-10k | 126 | 0.8% | 8.7% | 22.2% | 0.039 |
| Sets over 10k | 62 | 0.0% | 3.2% | 8.1% | 0.014 |

The overall number is about half the development figure mainly because the test set is the newest
archive days, whose answer sets are far larger: 60% of test prompts have over 1,000 answers against
22% of development prompts. Reweighted to the development size mix the test top-1 is about 7.2%.
Per bucket the model holds up (100-999 is better than in development; under 100 is lower but on
only 38 prompts). Top-1 interval on all: +/- 2.1 points. Do not tune against this set again.
