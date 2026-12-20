# Experiment: tastetypes (Krillion types from quips; "recognised but not recalled")

Agent: Opus, 2026-12-20. Code: `scripts/experiments/tastetypes/`. Outputs: `data/experiments/tastetypes/`.
Development prompts only. Quips were read only for dev prompts, and no test-prompt label or metric was read.
Quips and quip types are training targets only. They are never model inputs at scoring time.

## Bottom line

- **Neither idea adds anything on top of the current best config (`wd25_lm4`).** Every paired difference is
  within +/-0.0015 MRR (noise bar +0.005), and every bootstrap MRR interval straddles 0. Nothing was adopted.
  The default final config and combine's `scores*.npy` / `settings*.json` are untouched.
- **Idea 1 (types).** The quips do fall into readable reason types, but answer features cannot tell the
  types apart. Each per-type detector learns the same generic "Krillion-ness". Type is also not
  predictable from the prompt (out-of-fold log-loss 1.786 against 1.782 for the class prior), so
  prompt-conditional weighting has nothing to work with.
- **Idea 2 (recognition minus recall gap).** Explicit gap features are flat to slightly negative. The gap
  block costs 1.6 points of recall@50, and that interval excludes 0. The trees already combine page-view
  percentiles with the LM and cosine percentiles.

## Idea 1: Krillion types

### (a) Reasons seen when reading about 70 Krillion quips by hand

- **Technically-qualifies edge case**: the answer belongs to the category by a little-known fact.
  Examples: Sloth as a "green animal" (algae in its fur), Licorice as a legume, Antigua and Barbuda as a
  Spanish-official country.
- **Forgotten deep cut from a famous catalogue**: an obscure entry in a well-known set, such as
  Mei and the Kittenbus (a Ghibli film shown only at the Ghibli Museum) or an artist's hidden debut single.
- **Name origin / etymology**: Surprise (Arizona), Ytterbium, Kragle.
- **Record, first or only**: Motorboating (the only engine-powered Olympic sport), the first WYSIWYG editor.
- **Vivid oddity**: a turtle that breathes through its rear end, or an awake craniotomy.
- **Hidden link to something famous**: Bild Lilli (the doll Barbie was based on), Aspidistra (Orwell).

Quips are short (median 10 words). 1,509 dev Krillions and 2,892 dev non-Krillions carry a quip.

### (b) Clusters (`cluster.py`)

Method: embed the quip text with bge-small (ONNX, CPU), regress out the answer and prompt embeddings
(ridge) so that topic does not dominate, then run k-means with K = 6. The labels are in `quip_type6.npy`,
aligned to `quips_dev.jsonl`. The clusters follow the quip's rhetorical form more than the reasons listed in (a).
The "edge case" and "deep cut" reasons do not come out as their own clusters.

| type | quips (Krillions) | distinctive words | reading |
|---|---|---|---|
| 0 story | 681 (248) | broke, dropped, banned, lost, when, last | something happened to it (Gardyloo: Edinburgh's cry before slop buckets flew) |
| 1 provenance | 664 (239) | breed, region, comes, sheep, cattle | what kind of thing it is and where it comes from |
| 2 record / scale | 799 (254) | largest, longest, record, million, holds | superlatives and size |
| 3 only / paradox | 438 (168) | only, never, despite, without, nobody | the one exception (Motorboating; Icefish with clear blood) |
| 4 vivid detail | 1028 (297) | legs, feet, tiny, pink, dark | a physical or visual oddity (Knurl; humpback bubble nets) |
| 5 origin / first | 791 (303) | coined, invented, first, founded, renamed | how it got its name or status (Nickelback took its name from football) |

### (c) Detectors (`typedet.py`)

For each type there is one binary LightGBM (15 leaves, 150 rounds, 3 threads). Its inputs are label-free:
base 25 + wd25 + lm4 + 16 answer-embedding PCs + 8 prompt-embedding PCs (`blocks.py pca`).
- Training rows: prompts that have a type-t quipped answer, with all quipped answers plus 300 random answers
  per prompt. The label is type == t. Krillions get weight 1 and quipped non-Krillions 0.5, and the positives
  and the negatives each sum to 1 per prompt.
- Nesting: cvlib's rule. All 15 fold sets are fitted and cached as `cache/types_k6_s1_<folds>.npz`.

Diagnostic (`diag_types.py`): the mean within-prompt percentile of type-k Krillions under detector j is
nearly flat across j. Only types 2 and 4 show a weak diagonal (0.727 / 0.721 against about 0.70 for the
other detectors). Alone, the detectors reach MRR 0.106-0.119, and their max reaches 0.125. That is the
level of a generic Krillion scorer, below the tree.

### (d) Ablation (10 paired runs: seeds 3, 11, 12, 13, 14 x aux builds 1, 7; reference re-run at 3 threads, which reproduces combine's 0.1599)

| config | MRR mean (sd) | paired d vs wd25_lm4 (sd) | runs d>0 | ens top-1 / top-10 / r50 / MRR | ens top-1 <100 / 100-999 / 1k-10k / >10k |
|---|---|---|---|---|---|
| wd25_lm4 (reference) | 0.1599 (0.0019) | 0 | | 7.8 / 32.6 / 63.9 / 0.1614 | 16.0 / 5.4 / 2.0 / 0.0 |
| + 6 type logits + max | 0.1591 (0.0029) | -0.0008 (0.0032) | 3 of 10 | 7.8 / 32.6 / 63.7 / 0.1622 | 16.8 / 4.8 / 2.4 / 0.0 |
| + type max only | 0.1607 (0.0018) | +0.0008 (0.0029) | 5 of 10 | 8.0 / 32.2 / 62.7 / 0.1640 | 17.5 / 4.8 / 2.4 / 0.0 |

## Idea 2: recognised but not recalled (`blocks.py gap`, 14 label-free columns)

Recognition is `pv_best_pct` and `zipf_pct`. Recall is the distilgpt2 `lm_total_pct` / `lm_mean_pct`,
`cos_prompt_pct` and `cos_centroid_pct`; their mean is the composite recall. The columns:
- the four recognition-minus-recall differences, plus zipf minus lm_mean;
- recognition x (1 - recall) products;
- the composite gap and its within-prompt rank;
- the same gap rebuilt among answers with a Wikipedia article only (page-view and recall re-ranked inside
  that subset, NaN elsewhere).

| config | MRR mean (sd) | paired d vs wd25_lm4 (sd) | runs d>0 | ens top-1 / top-10 / r50 / MRR | ens top-1 <100 / 100-999 / 1k-10k / >10k |
|---|---|---|---|---|---|
| + all 14 gap columns | 0.1585 (0.0020) | -0.0014 (0.0027) | 2 of 10 | 7.3 / 32.2 / 62.2 / 0.1595 | 15.7 / 4.6 / 2.0 / 0.0 |
| + 3 article-only gap columns | 0.1591 (0.0023) | -0.0008 (0.0013) | 4 of 10 | 7.7 / 33.1 / 63.2 / 0.1615 | 16.2 / 4.9 / 2.4 / 0.0 |

## Prompt bootstrap (2,000 paired resamples of the 1,274 dev prompts, ensemble scores, `report.py`)

| comparison | dMRR [95% CI] | d recall@50 [95% CI] | d top-1 [95% CI] |
|---|---|---|---|
| types (6 + max) | +0.0008 [-0.0068, +0.0081] | -0.2 [-1.5, +1.2] | +0.0 [-1.1, +1.1] |
| type max only | +0.0025 [-0.0044, +0.0091] | -1.2 [-2.4, +0.1] | +0.2 [-0.8, +1.2] |
| gap (14) | -0.0020 [-0.0068, +0.0027] | -1.6 [-2.6, -0.8] | -0.5 [-1.3, +0.2] |
| gap, article-only (3) | +0.0001 [-0.0034, +0.0036] | -0.7 [-1.4, +0.1] | -0.1 [-0.7, +0.5] |

## Reading

What sets a Krillion apart is in the quip: a fact about the thing (a record, an etymology, a hidden
link). None of the label-free inputs encode such facts, so the per-type detectors fall back to
the same popularity, LM and wiki signals the ranker already has. This agrees with `satisfaction.md`, where the quip
as a yes/no label added nothing. Here the quip as a multi-class target adds nothing either. The way to use
quips is probably to give the model access to facts (for example Wikipedia lead text or a chat model's
"interesting fact" judgement) rather than to reshape the target.

## Reproduce (from `scripts/experiments/tastetypes/`)

```
python quips.py              # dev quips -> quips_dev.jsonl
python embed_quips.py        # quip_emb.npy (CPU, ~40 s)
python cluster.py --k 6 --resid --save quip_type6.npy
python prompt_type.py        # type from prompt? (no)
python blocks.py             # gap/ and pca/ blocks (label-free)
python typedet.py            # 15 nested detector fits (~4 min)
python diag_types.py
python run_ablate.py wd25_lm4 types6 types6_maxonly gap gap_art   # ~6 min each at 3 threads
python report.py types6 types6_maxonly gap gap_art
```

Files: `data/experiments/tastetypes/` holds `ablation.jsonl`, `report.txt`, `cache/oof_*.npy` (replicate-mean
OOF logits), `gap/block.npy` + `columns.json`, `pca/block.npy`, `quip_type6.npy`, and `quips_dev.jsonl` (dev quip
text; git-ignored data, do not publish).
