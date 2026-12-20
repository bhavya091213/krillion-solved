# Experiment: surprise (recognition x surprise)

Hypothesis: satisfaction = recognition x surprise. A Krillion is widely recognised (a Wikipedia
article with real traffic) but few people would name it unprompted. Page views already cover
recognition, so this experiment builds the **surprise** side and tests the interaction.
Every number is from development prompts only (5-fold OOF, shared harness).

## What was built

1. **Cheap surprise features** (all 4.35M rows, label-free, about 35 s).
   `scripts/experiments/surprise/build_cheap.py`. "Obvious answers" = a prompt's top 10% by
   `pv_best_log` (clipped to 3..200). Columns: cosine to the obvious-answer centroid (self excluded) and
   its in-prompt rank; cosine to the nearest obvious answer and its rank; gaps between
   recognition rank and typicality ranks (`pv_best_pct - cos_centroid_pct`, `- obv_cent_cos_pct`,
   `- cos_prompt_pct`, `- obv_max_cos_pct`); products `pv x (1 - typicality)`; and
   `cos_prompt` minus the mean `cos_prompt` of the obvious answers.
2. **Recognition x surprise lift tables**, fitted out of fold (`eval_cheap.py`: 10x10 grid of
   `pv_best_pct` x surprise rank; `eval_grid2.py`: set-size band x absolute page-view bin x surprise
   quintile). Rows are weighted 1/set size, so every prompt counts once. Test rows get the table fitted on all dev folds.
3. **Language-model surprise** (log p(answer | prompt), PMI against the answer's unconditional
   log p): code is written (`score_lm.py`, `shortlist.py`) but **not run**. No causal LM is in the
   local Hugging Face cache, and downloading one (distilgpt2, about 350 MB from huggingface.co) needs
   the user's approval, which a sub-agent cannot get. The label-free shortlist is ready: answers
   ranked by (has article, pv_best_log, zipf), capped per prompt. Dev Krillion recall (any Krillion kept):

   | cap | pairs | recall, all prompts | recall, prompts over the cap |
   |---|---|---|---|
   | 150 | 195k | 70.4% | 52.9% |
   | 250 | 293k | 79.7% | 61.1% |
   | 400 | 417k | 86.1% | 65.8% |

   To run once a model is cached: `python score_lm.py --model distilgpt2 --cap 400 --sample 2000`
   (prints throughput), then the same command without `--sample`. Pick the cap that finishes in about 30-40 minutes.

## Results (harness, dev 1,274 prompts)

| variant | top-1 | top-5 | top-10 | rec@50 | rec@100 | MRR |
|---|---|---|---|---|---|---|
| baseline (base features) | 6.1 | 19.0 | 28.4 | 58.7 | 71.0 | 0.135 |
| cheap: all 12 | 6.8 | 20.0 | 29.4 | 58.8 | 70.9 | 0.141 |
| cheap: obvious-set distances only (4) | 6.1 | 18.9 | 29.0 | 58.1 | 71.0 | 0.133 |
| cheap: gaps + products only (8) | 6.0 | 18.9 | 29.4 | 58.4 | 70.8 | 0.135 |
| lift: OOF 2-D pv_pct x surprise (4) | 6.4 | 19.2 | 28.7 | 58.6 | 71.4 | 0.140 |
| lift3: OOF size x views x surprise (3) | 6.6 | 19.7 | 29.4 | 59.2 | 72.1 | 0.140 |
| cheap + lift3 | 6.4 | 20.4 | 30.2 | 59.4 | 71.0 | 0.143 |
| **cheap + 2-D lift (block.npy, 16 cols)** | **7.4** | **20.3** | **30.5** | **58.9** | **70.9** | **0.147** |

The best variant gains +0.012 MRR and +1.3 top-1. That is above the 0.005 MRR noise rule, but
top-1 is inside its +/-1.3 band and recall@50/100 do not move. The individual groups are noise on their own.
Only the full combination helps, so read this as a small, real-but-fragile gain.
The feature that carries the most gain among the new ones is `cosprompt_minus_obv`: how much less
prompt-like the answer is than the prompt's obvious answers.

## Does the recognition x surprise picture hold? (dev grids, `eval_grid2.log`)

Krillion lift (rate relative to the overall rate, prompt-weighted) by monthly page views (rows) x
surprise quintile (1 - rank of cosine to the obvious-answer centroid; columns, low -> high):

| set 100-999 | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| no article | 0.15 | 0.23 | 0.24 | 0.29 | 0.35 |
| 300-3k / mo | 0.44 | 0.48 | 0.54 | 0.81 | 1.20 |
| >3k / mo | 0.16 | 0.27 | 0.76 | 0.70 | 1.33 |

- **Directionally yes.** In every set-size band and with every surprise measure (obvious-centroid,
  prompt cosine, set centroid), the highest-lift cell is "recognised (>300 views/month) and least typical".
  In 100-999 sets that corner holds about 8x the Krillion rate of the "famous and typical" corner.
  In sets under 100 the top-surprise column has lift about 5-6 at every recognition level. Small sets
  are mostly recognisable answers anyway, so there surprise does almost all the work.
- **But it is mostly additive, not a sharp interaction.** Surprise raises the lift in every
  recognition row, and recognition raises it in every surprise column. The tree already sees
  `pv_*` and `cos_*_pct`, so explicit products and gaps add nothing alone (0.135). The lift tables
  add only +0.005.
- The obvious answers in `pv_best_pct` are a poor grid axis: its low end mixes no-article answers
  with low-view articles differently per set size (in small sets the lowest pct is still an
  article). Use absolute `pv_best_log` bins for this kind of table.
- In sets of 1,000 or more every cell has lift <= 0.2: neither recognition nor embedding surprise
  separates the Krillion there. This is the same ceiling the base ranker hits.

## What did not work / not verified

- Products and gaps of recognition x typicality as raw features: no gain.
- Obvious-answer distances alone: no gain (slightly negative).
- The LM conditional likelihood / PMI, the measure most directly tied to "few would name it unprompted",
  was **not tested** (model download not approved). This is the main open item.

## Reproduce

```
.venv\Scripts\python scripts\experiments\surprise\build_cheap.py   # block_cheap.npy (35 s)
.venv\Scripts\python scripts\experiments\surprise\eval_cheap.py    # grids + 5 harness runs
.venv\Scripts\python scripts\experiments\surprise\eval_grid2.py    # size x views x surprise grids + 2 runs
.venv\Scripts\python scripts\experiments\surprise\final.py         # block.npy, columns.json, scores.npy
.venv\Scripts\python scripts\experiments\surprise\shortlist.py 150 250 400   # LM shortlist recall
```
Outputs go to `data/experiments/surprise/` (logs: `eval_cheap.log`, `eval_grid2.log`, `final.log`).
