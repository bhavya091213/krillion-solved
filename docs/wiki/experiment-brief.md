# Experiment brief (read this first)

Shared rules and facts for every experiment agent. Project root: `D:\Dev\krillion-solved` (Windows).
Python: `D:\Dev\krillion-solved\.venv\Scripts\python` (numpy, lightgbm, scikit-learn, wordfreq,
torch 2.4.1 CPU + torch-directml, transformers 4.57, onnxruntime-directml are installed).

## The task

A word game shows a prompt ("Name a deep-sea creature") and accepts hundreds to thousands of
answers, each in a tier: plankton, tooclever, schooler, rare, deepcut, krillion. One or two answers
per prompt are the **Krillion**: the curator's hand-picked fun, obscure-but-gettable answer. It is
NOT the rarest. Examples: "Dumbo octopus", "Faraday bag", "Garderobe", "Chrysippus", "Red Deer",
"Board of Tea Experts", "Super-sneeze", "Bike shed". Goal: rank each prompt's answers so a Krillion
is first (top-1 hit rate), using only things computable from the prompt text and the answer text.

## Data (`data\dataset\`, all git-ignored)

- `prompts.jsonl`: one prompt per line: `id`, `source` (archive/unlimited), `game`, `round`, `text`,
  `answers` (strings, order shuffled and meaningless), `tiers` (ints indexing
  `["plankton","tooclever","schooler","rare","deepcut","krillion"]`). 1,624 prompts, 4,353,487 answers.
- **Row order**: every per-answer array is aligned to the answers as met reading `prompts.jsonl`
  top to bottom. `features.json` has `ranges`: `{prompt_id: [start, end]}` row spans, and `columns`.
- `features.npy` float32 [4353487, 25] (memory-map it): zipf (wordfreq), zipf_pct (rank in prompt),
  word_zipf_min/max, chars, words, cos_prompt, cos_centroid, neighbour_sim (+ _pct versions),
  log_set_size, pv_exact_log, pv_best_log, pv_variants, pv_has_article, pv_best_pct, pv_prompt_match_log.
- `emb_answers.npy` float16 [3366981, 384] unit vectors (bge-small-en-v1.5) for distinct answers;
  `emb_index.npy` int32 [4353487] maps each answer row to its embedding row; `emb_prompts.npy`
  float32 [1624, 384] in prompts.jsonl order.
- `pageviews.npy` [4353487, 5] and `pageviews_titles.json` (matched Wikipedia titles -> monthly views
  by "(qualifier)"; see `scripts\pageviews.py`). Raw dump: `D:\Data\krillion-solved\wikipedia\`.
- `quip_flags.npy` bool [4353487]: the curator wrote a quip for this answer. 94% of Krillions have
  one, plus 3,185 non-Krillion answers. **Training target only, never a model input.**
- `tree_scores.npy`: out-of-fold scores of the current base tree ranker (NaN outside dev).
- `split.json`: `dev_folds` (5 lists of prompt ids, 1,274 prompts) and `test` (312 locked ids).

## Scoring: use the shared harness

```python
import sys; sys.path.insert(0, r"D:\Dev\krillion-solved\scripts")
from harness import evaluate, evaluate_scores
r = evaluate({"myblock": block}, label="what this is")   # block: float32 [4353487, k], NaN allowed
r["summary"]["all"]   # top1, top5, top10, recall50, recall100, mrr ; r["scores"] = out-of-fold scores
evaluate_scores(scores, label="...")                      # for ready-made per-answer scores
```

`evaluate` adds your block to the base features and runs the standard 5-fold cross-validated tree
ranker on development prompts (about 2-4 minutes). Baseline with base features only:
**top-1 6.1%, top-5 19.0%, top-10 28.4%, recall@50 58.7%, recall@100 71.0%, MRR 0.135.**
Top-1 has a +/-1.3 point noise band, so judge small changes by MRR and recall@50, and treat
anything under about +0.005 MRR as noise. By set size the baseline top-1 is 16.2% (under 100
answers), 2.3% (100-999), 0.8% (1k-10k), 0.0% (over 10k).

## Hard rules

1. **Development prompts only.** Never compute statistics on, fit anything to, or report anything
   about the labels (tiers / quip flags) of prompts in `split.json` "test". Computing label-free
   features for test rows is fine and expected (your block must cover all 4,353,487 rows).
2. Anything fitted on labels must be out-of-fold: fit on 4 dev folds, apply to the 5th (and, for
   test rows, a model fitted on all dev folds). Never let a prompt's own labels shape its features.
3. Never use quips, tier labels or list position as model inputs.
4. Never run `rm` / `rm -rf`, directly or via a subagent. Relocate with `mv` instead.
5. Do not modify existing files. Put your code in `scripts\experiments\<your-name>\`, your outputs
   in `data\experiments\<your-name>\`, and your wiki page at `docs\wiki\experiments\<your-name>.md`.
6. Never read anything under `.auth`. Never run scrape.py, dive.py, login.py, embed.py, features.py,
   train_tree.py or train_cross.py.
7. Shared machine (6 cores, 32 GB RAM, several agents at once): at most 3 CPU threads per job
   (`threads=3` is the harness default), load big arrays with `mmap_mode="r"`, and do not hold more
   than about 4 GB of RAM. The GPU is reserved for the cross-encoder agent unless your brief says otherwise.
8. Keep your context under 100k tokens: print aggregated tables only, never long lists of answers.
   If you cannot finish within that, STOP and report what is done, what remains and the estimated
   tokens needed.
9. The repository is public: your wiki page may quote a handful of example answers but must not
   dump answer lists.

## What to deliver

- `data\experiments\<your-name>\block.npy` (float32 [4353487, k]) plus `columns.json` naming the k
  columns, for every feature set that helped, and/or `scores.npy` for a model's out-of-fold scores.
- `docs\wiki\experiments\<your-name>.md`: what you tried, a results table (harness numbers, each
  variant), what helped, what did not, what you could not verify, how to reproduce.
- A compact final report (under 400 words plus one table): the best variant's harness numbers
  against the baseline, the files written, and an honest statement of what did not work.
