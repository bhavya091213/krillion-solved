# Live solver (prompt text only)

Agent: Opus, 2026-12-20. First solver that needs no accepted list: it takes a brand-new prompt's text and
returns guesses. Code: `scripts/live/`. Outputs and models: `data/live/`, `data/models/final/` (git-ignored).

## How to run

```
.venv\Scripts\python.exe scripts\live\fit_models.py         # once: save the final models (about 75 s, 4 threads)
.venv\Scripts\python.exe scripts\live\accept.py             # once: acceptance model (about 3 min)
.venv\Scripts\python.exe scripts\live\solve.py --prompts data\live\<name>.json --top 10
```

Input: `[{"round": "p1", "text": "Name a ..."}, ...]`. Writes `data/live/<name>.guesses.json`
(`{round: [guess, ...]}`, the format `play.py` reads) and `<name>.scores.json` (scores, candidate count, the 3
nearest past prompts, timings). Options: `--cap` (default 10000), `--k` (40), `--w-accept` (1.0), `--prior W`
(off), `--no-lm`. The history pack (`data/live/cache/history.pkl`) builds itself on first use (about 10 s).
Nothing contacts a website.

## Design

1. **Candidates** (`candidates.py`). Strings are grouped by a casefold "norm" (3.26M norms). The union of
   (a) every norm accepted by the 40 past prompts nearest to the prompt (bge-small prompt cosine) and (b) the
   20,000 norms closest to the prompt embedding (fp16 matrix resident on the GPU). Locked test prompts serve as
   history (text and strings only, never labels).
2. **Acceptance model** (`accept.py`, new). The final Krillion model only ever saw true accepted lists, so it never
   learned to reject off-topic strings; a generated set is full of them. A small LightGBM predicts "this norm is in
   the prompt's accepted list" from best neighbour-prompt similarity, votes, summed similarity, own cosine and their
   ranks in the set, number of other prompts accepting it, and zipf. Target = membership in the held-out prompt's
   own answer list (no tiers, no quips). Trained leave-one-prompt-out on 700 dev prompts outside the e2e sample;
   OOF AUC 0.86 to 0.88 by dev fold. Its logit pre-ranks the union for the cap and is added to the final score.
3. **Features** (`features_live.py`): the candidate set plays the accepted list, so every within-prompt percentile,
   centroid, neighbour and wikidepth-relative column is computed over it with the dataset's own code
   (`features.prompt_features`, `pageviews.answer_row`, wikidepth arithmetic copied from `build_features.py`).
   Stored per-string values are reused: zipf, embeddings, page-view counts (`pageviews.npy` cols 0-3), the
   wikidepth `scan.pkl` entries. Recomputed: cosines, `pv_prompt_match_log`, qualifier similarity, distilgpt2
   `lm_total`/`lm_mean` (GPU, about 3,000 pairs/s) and their percentiles. `log_set_size` is set to the median size
   of the 5 nearest past prompts (the true size is unknown).
4. **Scoring** (`models.py`): the final config (`settings_fitall_lm4.json`: 25 base + 25 wikidepth + 4 LM columns +
   3 nested aux logits, seeds 3/11/12/13/14 x builds 1/7) refitted on all dev prompts by `fit_models.py` and saved
   (10 main + 6 aux boosters). Aux features of a new prompt come from the 5-fold aux fits, exactly as for locked test
   rows. Check: the saved models reproduce `scores_all_lm4.npy` on 40 non-dev prompts with rank correlation 1.0000.
   `final.py` and its outputs were not touched. Live score = main logit + 1.0 x acceptance logit.
5. **History prior** (`--prior`, off): adds W x (similarity of the nearest neighbour prompt where the candidate was a
   Krillion; dev labels only). No consistent gain in the e2e grid, so it stays off.

## Candidate recall (leave-one-prompt-out, the trustworthy number)

For a dev prompt, candidates use every other prompt; norms found only in that prompt never qualify.

- **29.4% of dev Krillions never appear in any other prompt**; for 24.5% of prompts every Krillion is unique to
  that prompt. So about 75% is the hard ceiling of any history-based generator.
- Union recall (`recall.py`, 400 dev prompts):

| neighbours k | pool N | recall | median set size |
|---|---|---|---|
| 0 | 20,000 | 20.0% | 20,000 |
| 5 | 5,000 | 41.2% | 9,134 |
| 10 | 5,000 | 48.0% | 16,928 |
| 20 | 5,000 | 55.5% | 35,376 |
| 40 | 20,000 | 64.5% | 81,276 |

- After the cap (acceptance pre-rank, k=40, N=20,000; 100 e2e prompts): 1,000: 20% / 2,000: 28% / 4,000: 35% /
  6,000: 38% / **10,000: 45%** / 20,000: 50% (union 60%). The simpler pre-rank "best neighbour similarity + 0.02 x
  votes" is within noise of it (39% at 6,000 on 400 prompts); adding the pool cosine or a Krillion-history term to the
  pre-rank did not help (`explore_prerank.py`).
- Stricter check, also barring neighbours with prompt cosine 0.97 or more (near-repeats): recall drops by about 6
  points (28.5% vs about 34% at a 6,000 cap), so part of the recall comes from repeated prompts.

## End to end (100 dev prompts, `e2e.py`)

The saved ranker saw these prompts' labels, so top-1/top-10 are **optimistic**; candidate recall and the acceptance
model (not trained on them) are honest. Default settings (w_accept 1, no prior):

| cap | Krillion in candidates | top-1 | top-10 | top-50 | seconds / prompt (mean, p90) |
|---|---|---|---|---|---|
| 2,000 | 28% | 0% | 4% | 7% | 1.7, 2.6 |
| 4,000 | 35% | 0% | 3% | 9% | 2.7, 3.5 |
| 10,000 (default) | 45% | 0% | 4% | 8% | 5.3, 7.1 |

Without the acceptance term top-10 is 1-2%; with it, 3-4%. Across the grid (w_accept 0/0.5/1/2 x prior 0/1/3) every
cell is 0-2% top-1 and 2-4% top-10: differences are noise at n=100 (one prompt = 1 point). On today's 7 prompts
the solver takes 4-9 s per prompt after a 30 s start-up (GPU load of the 2.5 GB pool matrix, models, LM).

## Limits

- The ceiling is history: 29% of Krillions are strings never seen elsewhere, and a new prompt with no close past
  prompt gets off-topic candidates (today: "seafood dish" borrows from "Italian dish", "app with green in its icon"
  from "shade of green").
- Feature distributions shift: a candidate set is not an accepted list (more off-topic and more common strings, a
  different size), so within-set percentiles mean something different from training. The ranker was never trained on
  generated sets; the acceptance model only partly compensates.
- Spelling constraints ("starts with a vowel", "smaller than a soccer ball") are not checked.
- Ranking numbers are in-sample for the ranker. An honest version needs fold-wise saved models (5x the fits).
- Ideas: train the ranker on generated candidate sets (target Krillion, LOO), add a letter/constraint filter,
  learn a prompt-to-prompt similarity beyond bge cosine.

## Files

`scripts/live/`: `config.py`, `history.py`, `candidates.py`, `accept.py`, `features_live.py`, `lm.py`, `models.py`,
`solver.py`, `solve.py`, `fit_models.py`, `recall.py`, `explore_prerank.py`, `e2e.py`.
Data: `data/models/final/` (main_b*_s*.txt, aux_b*_*.txt, accept.txt, meta.json), `data/live/recall.json`,
`data/live/e2e_cap{2000,4000,10000}.json` and logs.
