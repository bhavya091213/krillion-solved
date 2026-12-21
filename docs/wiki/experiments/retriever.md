# Trained retriever (no language models)

Question: can a *trained* retriever (sentence-encoder space, no generative model) pull better candidates out of the
Wikipedia title pool (`wiki-pool.md`, 6.31M strings) and out of the pool of past answer strings, and does that lift
game points over the history-only points2 solver?

Short answer: retrieval recall at small N improves a lot (Krillion recall at 500 candidates 3.5% -> 13.1% on the
Wikipedia pool, 4.7% -> 14.3% on the answer pool), but candidate *precision* stays low (about 18% of a 50-long list
is accepted), so points barely move: the union of retriever and history candidates scores 43-44 points per round
at 6 tries against 41.4 for history alone (within noise), far from the 69.6 of a small hosted chat model.

## Method (`scripts/experiments/retriever/`)

All fold-honest on the 1,274 development prompts: for a prompt in dev fold f, every fitted part (maps, neighbour
sets, vote counts, re-rankers) uses only the other four folds, with prompts whose text equals a fold-f text
removed. Locked test prompts are never read (their answer strings are also left out of the answer pool, unlike the
live solver's pool). Quips, tiers and list position of the evaluated prompt are never inputs.

1. `queries.py`: query vectors in the bge-small space. `plain` (prompt embedding, the baseline); `ridge` /
   `ridge_hi` (ridge map prompt -> tier-weighted centroid of all / deep-cut+ answers); `lin` (residual linear map
   unit(q + qA) trained with a multi-positive InfoNCE loss on (prompt, accepted answer) pairs, positives sampled
   and weighted by tier 1/1/1.5/2/3/4, 4,096 random answer strings plus other prompts' positives as negatives,
   1,500 steps, CPU); `mlp` (same, 512-unit MLP residual); `nbr` (tier-weighted answer centroids of the 10 most
   similar training prompts: query expansion).
2. `retrieve.py`: one pass over a pool, top 10,000 per prompt for each score: the five single queries,
   `nbr_max` / `nbr_soft` (max / similarity-softmax average over neighbour centroids) and `mix` (0.5 lin +
   0.5 nbr_soft). Answer pool = development answer strings, leave-one-prompt-out (strings that only the prompt
   itself or its identical-text twins accepted are blocked).
3. `rerank.py`: LightGBM over the union of each score's top 3,000 (about 10-15k strings per prompt). Features: all
   scores, gap to the prompt's best, ranks, string shape (length, words, digits, capitalised share), Wikipedia page
   views (`pv4`), number of training-fold prompts that accepted the string, and votes of the 40 most similar
   training prompts (similarity-weighted count, max, tier-weighted). Two models: `acc` (any accepted) and `deep`
   (tier >= 4, Krillions x3).
4. `make_arm.py`: top 50 of the `acc` order for the 100 benchmark prompts (`selection.json`) as arms `retr_hist`,
   `retr_wiki` and `retr_mix` (both merged by re-ranker probability), then `scripts/live/points2_gen.py` and
   `scripts/experiments/generate/score.py` unchanged. `novel.py`: Krillions no other dev prompt accepted.

## Recall (1,274 dev prompts)

Recall at N = share of distinct truth keys (name key) among the first N distinct candidates. K = Krillion,
deep = tier >= 4, any = all accepted answers (lists are long, about 2,700 answers, so "any" recall is small).

| pool | order | K @500 / 2k / 10k | deep @500 / 2k / 10k | any @500 / 2k / 10k |
|---|---|---|---|---|
| Wikipedia | plain cosine (baseline) | 3.5 / 7.2 / 13.8 | 0.3 / 1.0 / 3.0 | 0.6 / 1.6 / 4.1 |
| Wikipedia | ridge to answer centroid | 1.2 / 3.8 / 9.5 | 0.1 / 0.3 / 1.2 | 0.2 / 0.6 / 1.8 |
| Wikipedia | contrastive linear map | 4.3 / 7.9 / 15.5 | 0.5 / 1.2 / 3.2 | 0.7 / 1.7 / 4.2 |
| Wikipedia | contrastive MLP | 3.7 / 7.5 / 14.5 | 0.4 / 1.2 / 3.1 | 0.7 / 1.6 / 4.0 |
| Wikipedia | neighbour centroids (soft) | 2.4 / 4.5 / 9.6 | 0.1 / 0.4 / 1.5 | 0.3 / 0.7 / 2.2 |
| Wikipedia | mix (linear + neighbours) | 4.9 / 9.9 / 18.1 | 0.5 / 1.2 / 3.5 | 0.8 / 1.9 / 4.7 |
| Wikipedia | **re-ranker acc** | **13.1 / 16.5 / 18.2*** | 1.1 / 2.2 / 3.4* | 2.1 / 3.3 / 4.6* |
| answers | plain cosine | 4.7 / 8.4 / 14.7 | 0.5 / 1.4 / 3.5 | 0.9 / 2.1 / 4.6 |
| answers | contrastive linear map | 6.6 / 11.1 / 17.8 | 0.7 / 1.7 / 4.0 | 1.1 / 2.3 / 5.1 |
| answers | mix | 6.8 / 11.7 / 18.3 | 0.6 / 1.5 / 3.8 | 1.0 / 2.2 / 5.0 |
| answers | re-ranker acc, no votes | 13.3 / 17.1 / 19.0* | 1.1 / 2.4 / 4.0* | 2.0 / 3.6 / 5.2* |
| answers | **re-ranker acc** | **14.3 / 17.5 / 19.0*** | 1.3 / 2.7 / 4.0* | 2.4 / 3.9 / 5.2* |

\* capped by the union of top-3,000 lists (the re-ranker only re-orders it), so the 10k column is that ceiling.
For scale, the live solver's history candidates (answers of the 40 most similar prompts) reach 45% of Krillions at
10,000 (`live-solver.md`); cosine-type retrieval is far below that at every N.

Novel Krillions (no other dev prompt accepted them; 647 strings, dev-only definition, so more than the 479 of
`wiki-pool.md`): re-ranked Wikipedia list 4.5% at 500 and 7.7% at 2,000 (wiki-pool.md plain cosine: 2.3 / 6.5%
on its 479). Most of the re-ranker's gain is on Krillions the history pool can already reach.

## Points (100 benchmark prompts, 6 tries unless noted)

Arms re-ordered by `points2_gen.py` (fold models, blend with a cross-fitted rank prior). Points at 1 / 3 / 6 tries.

| candidates | order | 1 / 3 / 6 | K@6 | nothing accepted |
|---|---|---|---|---|
| history only (points2) | history DP | 21.4 / 32.4 / 41.4 | 3% | 43% |
| retr_hist (answer pool) | re-ranker order | 11.7 / 22.8 / 25.4 | 1% | 35% |
| retr_hist | blend DP | 20.7 / 30.2 / 41.0 | 1% | 37% |
| retr_hist | blend DP + rules + safe last try | 22.1 / 31.4 / 38.9 | 1% | 32% |
| retr_hist + history | union blend DP | 22.4 / 34.0 / 43.1 | 4% | 42% |
| retr_wiki | blend DP | 16.0 / 29.2 / 37.9 | 1% | 41% |
| retr_wiki + history | union blend DP | **22.4 / 36.8 / 44.2** | 4% | 39% |
| retr_mix | blend DP | 18.2 / 31.6 / 39.3 | 1% | 35% |
| retr_mix + history | union blend DP | 21.9 / 34.4 / 43.7 | 4% | 42% |
| small hosted chat model (`generate.md`) | own order | 54.5 / 68.2 / 69.6 | | |

`score.py` on the raw arms: 17.6-19.1% of the 50 strings accepted, Krillion anywhere in the 50 for 2-6% of
prompts. The +2 to +3 points of the unions over history alone are well inside the noise (per-prompt d6 CIs about
+-7 points on 100 prompts). The retriever lists do cut "nothing accepted" (43% -> 30-32% with the safe last try),
but they lose the high-tier hits the history DP finds.

## What did not work

- Ridge maps to the answer centroid and neighbour-centroid queries are *worse* than the plain prompt: a centroid
  of thousands of answers points at generic, central strings, not at members of the category.
- The MLP map is no better than the linear one (about 1,000 training prompts per fold).
- Votes of similar prompts as re-ranker features add only about 1 point of Krillion recall at 500.
- Retriever candidates as a points source: even re-ranked, about 1 in 5 is accepted, against about 3 in 4 for a
  chat model's list (`generate.md`). Retrieval finds strings *near* the category, not *in* it.

## Not tried

Fine-tuning the encoder as a two-tower model (step b): the linear map gained little over cosine, the GPU was
occupied by another job, and the gap to a chat model (25+ points) is too large for a better embedding to close.
Hard-negative mining (top cosine strings not accepted) for the map training is the obvious next step if this is
revisited.

## Caveats

- Stacking: the re-ranker for fold f is trained on other folds' features, which came from maps that saw fold f's
  labels (standard cross-fitting; the evaluated prompt's own labels never reach its features or its model).
- Answer pool here excludes locked-test answer strings; `points2_gen.py`'s history candidates use the live pack
  (which includes them as strings, as in `score-policy.md`), so the union rows mix the two.
- 100 prompts; points differences of a few points are not significant.

## Files

Code: `scripts/experiments/retriever/` (`rcommon.py`, `queries.py`, `retrieve.py`, `rerank.py`, `make_arm.py`,
`novel.py`). Outputs: `data/experiments/retriever/` (queries.npz, recall_*.json, logs),
`D:\Data\krillion-solved\retriever\` (top_*.npz, ranked_*.npz), arms `data/experiments/generate/out_retr_*`,
points `data/live/points2/gen_retr_*.json`.

Reproduce (CPU, about 1.5 h in total):

```
cd scripts\experiments\retriever
..\..\..\.venv\Scripts\python queries.py          # ~7 min
..\..\..\.venv\Scripts\python retrieve.py hist    # ~11 min
..\..\..\.venv\Scripts\python retrieve.py wiki    # ~20 min
..\..\..\.venv\Scripts\python rerank.py hist      # ~18 min
..\..\..\.venv\Scripts\python rerank.py wiki      # ~14 min
..\..\..\.venv\Scripts\python novel.py
..\..\..\.venv\Scripts\python make_arm.py 50
cd ..\..\live & ..\..\.venv\Scripts\python points2_gen.py retr_hist retr_wiki retr_mix
```
