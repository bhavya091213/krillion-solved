# Experiment: charm

**Hypothesis.** Krillions have a "charming name": ordinary words in an odd or vivid combination
("Bike shed", "Dumbo octopus", "Chainmail shark suit"), concrete and picturable, sometimes funny.

**Verdict.** Mostly not confirmed as a ranking signal. Published word norms (humour, concreteness,
valence/arousal/dominance) give a small gain that repeats across three tree seeds (about +0.005 MRR,
about +1 point top-1), right at the brief's noise threshold. The other charm groups (incongruity,
semantic distance between words, name shape) are no better than adding random columns.

## What was built (all label-free, all 4,353,487 rows)

Words are the `[^\W\d_]+` tokens of the lower-cased answer (the same tokenizer as `features.py`):
3,366,981 distinct answers, 1,314,148 distinct words, 8.2 M tokens. Everything is computed per
distinct word, then per distinct answer, then mapped to rows through `emb_index.npy`.

| Block | Cols | Contents |
|---|---|---|
| `incong` | 7 | mean word Zipf, unknown-word count, share of common (Zipf >= 4) and rare (< 2.5) words, mean/min/max word Zipf minus the phrase's own Zipf |
| `norms` | 20 | per-answer mean/max (and min or head-word value) of humour (Engelthaler & Hills 2018), concreteness and percent-known (Brysbaert et al. 2014), valence/arousal/dominance (Warriner et al. 2013), plus coverage shares |
| `shape` | 16 | alliteration, rhyme, doubled letters, letter variety, word-length spread, "Proper first word + lower-case rest", hyphen/apostrophe/"of", and within-prompt counts of the answer's head noun (last word) and modifier (first word) |
| `dist` | 11 | per-word bge-small-en-v1.5 embeddings (CPU ONNX): mean/min pairwise word cosine, first-vs-last word cosine, whole-answer vs word cosine, word vs prompt cosine (mean/max/min, modifier, head, head minus modifier) |
| `pct1` | 12 | within-prompt percentile ranks of the most plausible raw columns above |
| `stackA` / `stackB` | 2 | an out-of-fold "charm score": a small LightGBM ranker that sees only charm columns (A: incong+norms+shape+pct1; B: + dist), fitted on 4 dev folds and applied to the 5th; test rows from a model fitted on all dev folds; plus its within-prompt rank |

Word-norm coverage is low at the word level (humour 0.4%, concreteness 2%, Warriner 1% of the
1.3 M distinct words) but higher at the answer level, since common words dominate: about 38% of
answers have a humour-rated word and 57% a concreteness-rated word. Word prevalence was not
downloaded separately; Brysbaert's `Percent_known` column was used instead.

## Univariate look (dev prompts only)

Mean within-prompt percentile of the Krillions (0.5 = no signal; computed only where the value exists):

- Krillion words are rarer (mean word Zipf 0.42, rare-word share 0.58) but the gap between word and
  phrase frequency (the "incongruity" idea) carries nothing (0.50).
- Krillion words are less related to each other (pairwise cosine 0.44) and to the prompt (word-prompt
  cosine 0.42): the "odd combination" signal exists, but the base `cos_prompt` features already hold most of it.
- The modifier is less prompt-like than the head (head-minus-modifier 0.54), matching "Chainmail shark suit".
- Krillions do NOT share their head noun with many other answers (head count 0.45), the opposite of
  "a familiar head with a distinctive modifier".
- Humour 0.55, concreteness of the head word 0.55; valence, arousal and dominance 0.48-0.50.
- Alliteration, rhyme, hyphens, "of", capitalisation shape: 0.50-0.52 (no signal).

## Harness results (base features + block, 5-fold dev CV)

| Variant | top-1 | top-5 | top-10 | rec@50 | rec@100 | MRR |
|---|---|---|---|---|---|---|
| baseline (seed 3, from brief) | 6.1 | 19.0 | 28.4 | 58.7 | 71.0 | 0.135 |
| control: 20 random columns | 6.0 | 19.2 | 28.2 | 56.6 | 69.9 | 0.132 |
| control: 6 random columns | 5.8 | 18.6 | 27.7 | 57.2 | 70.3 | 0.130 |
| incong | 6.0 | 18.8 | 29.4 | 59.7 | 71.8 | 0.134 |
| **norms** | **7.1** | **20.3** | 29.3 | 57.1 | 69.7 | **0.142** |
| norms, humour+concreteness subset only | 6.0 | 19.0 | 27.8 | 58.3 | 71.0 | 0.132 |
| shape | 5.8 | 19.5 | 28.6 | 58.1 | 70.2 | 0.134 |
| dist | 6.0 | 18.8 | 30.2 | 59.2 | 71.4 | 0.133 |
| pct1 (within-prompt ranks) | 6.7 | 19.0 | 28.6 | 58.7 | 71.1 | 0.140 |
| norms + pct1 | 5.5 | 19.4 | 29.5 | 58.6 | 70.6 | 0.133 |
| all raw blocks (66 cols) | 6.0 | 20.6 | 30.5 | 59.4 | 71.2 | 0.139 |
| stackA (OOF charm score) | 6.8 | 20.4 | 30.0 | 57.8 | 71.2 | 0.141 |
| stackB (stackA + dist) | 6.1 | 19.9 | 30.0 | 58.6 | 71.2 | 0.139 |

Paired seed check (tree `seed` overridden; same folds and negative sample):

| seed | baseline MRR / top-1 | norms MRR / top-1 | stackA MRR / top-1 |
|---|---|---|---|
| 3 | 0.135 / 6.1 | 0.142 / 7.1 | 0.141 / 6.8 |
| 11 | 0.133 / 5.7 | 0.139 / 6.8 | 0.137 / 6.1 |
| 23 | 0.135 / 6.0 | 0.138 / 7.1 | 0.138 / 6.5 |
| mean delta | | +0.0053 / +1.1 | +0.0043 / +0.5 |

`norms` beats its own baseline on every seed, by about +0.005 MRR and +1 top-1 point, while random
columns cost 0.003-0.005 MRR. Recall@50 does not move (57.8 vs 58.4 mean): the gain is at the top
of the list, and shows most consistently in sets of 100-999 answers (MRR 0.085 -> 0.093 at
seed 11, 0.087 -> 0.100 at seed 23); sets under 100 gain about +1 top-1 point but MRR is mixed. The seed check only varies the tree, not the
prompts, so the prompt-sampling noise (+/-1.3 top-1) still applies.

Columns carrying the gain inside `norms` (share of tree gain): concreteness of the head word,
humour max, mean dominance and arousal, concreteness min/max, humour mean. Removing the Warriner
columns (the humour+concreteness subset) loses the whole gain, so no single norm is responsible.

## What did not work

- Incongruity (common words, rare phrase): flat. Word-frequency gaps add nothing beyond `zipf`,
  `word_zipf_min/max` already in the base set.
- Semantic distance between words and word-prompt distance: real univariate signal, but
  redundant with `cos_prompt` / `neighbour_sim`; harness MRR equals the random-column control.
- Name shape (alliteration, rhyme, letter patterns, head/modifier counts): no signal.
- Stacking everything into a single OOF charm score did not beat the plain norms block.

## Could not verify

- Whether the norms gain survives on the locked test prompts (not evaluated, by design).
- Word prevalence (Brysbaert et al. 2019) was not fetched; `Percent_known` stands in for it.
- Multi-word norm entries (e.g. "bike shed") were ignored; only single words were matched.

## Reproduce

Code in `scripts/experiments/charm/`, outputs in `data/experiments/charm/`, norm files in
`D:\Data\krillion-solved\word-norms\` (concreteness: ArtsEngine/concreteness mirror of Brysbaert
et al.; Warriner: JULIELab/XANEW; humour: tomasengelthaler/HumorNorms).

```
cd scripts/experiments/charm
python prep.py           # tokenise distinct answers, shape features (3 min)
python word_lex.py       # per-word Zipf + norms (1 min)
python embed_words.py    # per-word bge-small on CPU, 3 threads (about 60 min)
python build.py          # blk_incong, blk_norms, blk_shape
python dist.py           # blk_dist (3 min)
python pct.py pct1 <block.col,...>   # within-prompt ranks
python stack.py stackA incong,norms,shape,pct1
python run.py "label" norms [--seed N] [--save]   # harness; --save writes block.npy/columns.json/scores.npy
python probe.py incong,norms,...                  # univariate dev-only probe
```

All harness runs are logged in `data/experiments/charm/results.jsonl`.

## Files

- `data/experiments/charm/block.npy` + `columns.json`: the `norms` block (20 columns), the best variant.
- `data/experiments/charm/scores.npy`: its out-of-fold harness scores (seed 3).
- `data/experiments/charm/blk_stackA.npy` (+ `.json`): the 2-column OOF charm score, the runner-up.
- `data/experiments/charm/blk_*.npy`: every other block tested above.
