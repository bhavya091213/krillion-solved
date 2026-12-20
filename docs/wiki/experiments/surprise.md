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

## Follow-up: language-model surprise on the GPU (distilgpt2)

The deferred LM item, now run. distilgpt2 was already in the local Hugging Face cache, so nothing
was downloaded.

**Speed and coverage.** `score_lm_gpu.py` runs distilgpt2 through torch-directml on the RX 6900 XT.
Three things make it fast: batches sorted by length with a fixed budget of padded tokens (8,192), only
the answer positions going through the LM head, and the log-probs gathered on the GPU. It matches the
CPU path to within 4e-4 nats. fp16 was no faster. Throughput was 3,300 conditional pairs/s and
7,300 unconditional answers/s, about 100x the old CPU script (33 pairs/s). That made a shortlist
unnecessary: **every one of the 4,353,487 rows is scored** (dev and test prompts; no NaN rows),
in 31 minutes end to end. This also settles the subset question: no row selection takes place, so
labels cannot leak through it. (The old `shortlist.py` cap was label-free anyway: has-article,
`pv_best_log`, zipf.)

**Features** (`block_lm_distilgpt2.npy`, 11 columns, `columns_lm_distilgpt2.json`), all label-free:
- `lm_total`, `lm_mean`, `lm_first`, `lm_ntok`: log p(" answer" | "<prompt>. Answer:"), summed over
  tokens, per token, first token only, and the token count (capped at 24 tokens).
- `lm_uncond_mean`: per-token log p(" answer" | "Answer:").
- `lm_pmi_total`, `lm_pmi_mean`: conditional minus unconditional (PMI), summed and per token.
- Within-prompt percentiles of `lm_total`, `lm_mean`, `lm_pmi_total` and `lm_pmi_mean`.

**Results** (harness, dev 1,274 prompts, `eval_lm.log`):

| variant | top-1 | top-5 | top-10 | rec@50 | rec@100 | MRR |
|---|---|---|---|---|---|---|
| baseline | 6.1 | 19.0 | 28.4 | 58.7 | 71.0 | 0.135 |
| +lm (11 cols) | 7.0 | 19.9 | 29.0 | 59.3 | 70.7 | 0.143 |
| +lm PMI only (4 cols) | 6.9 | 19.8 | 28.0 | 58.7 | 70.1 | 0.140 |
| +surprise (block.npy) | 7.4 | 20.3 | 30.5 | 58.9 | 70.9 | 0.147 |
| +surprise +lm | 6.6 | 20.6 | 29.6 | 60.7 | 71.5 | 0.143 |

- On its own the LM block gives +0.008 MRR. That only just clears the 0.005 noise rule. Top-1 sits
  inside its band and recall barely moves. It is roughly as strong as the cheap surprise block, and
  the two overlap.
- Adding the LM block on top of the surprise block lowers MRR by 0.004 (noise) and raises recall@50
  by 1.8 points (recall@100 +0.6). The recall gain comes from sets of 100-999 (rec@50 53.4 -> 54.8)
  and 1k-10k (21.6 -> 24.9). Sets under 100 lose (top-1 17.3 -> 15.2, MRR 0.307 -> 0.288).
- PMI against the unconditional likelihood, the measure meant to capture "few would name it
  unprompted", does worse than the raw conditional log-prob. The block's top gain features are
  `lm_total` and its within-prompt percentile.
- Reading: an 82M-parameter LM's likelihood mostly re-encodes word frequency, length and typicality,
  which the base features already hold. It does not capture the curator's sense of fun.

**Verdict:** do not add the LM block to the final model for top-1 or MRR. A recall-oriented first
stage (for example a shortlist for a cross-encoder) could use it for the +1.8 recall@50 on top of
the surprise block, but that gain is small and comes from one run. A larger LM might do better,
but it was not tested (no other model is cached).

Reproduce (GPU, torch-directml):
```
.venv\Scripts\python scripts\experiments\surprise\score_lm_gpu.py --sample 20000   # throughput + CPU-parity check
.venv\Scripts\python scripts\experiments\surprise\score_lm_gpu.py --cap 0          # all rows, ~31 min -> block_lm_raw_distilgpt2.npy
.venv\Scripts\python scripts\experiments\surprise\eval_lm.py                       # block_lm_distilgpt2.npy + 4 harness runs (~12 min)
```
