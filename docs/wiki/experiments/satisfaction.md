# Experiment: satisfaction (a text model of the curator's taste)

Status: done (2026-12-20).

**Question.** Can a model that reads only the prompt and the answer learn what the curator likes?
The training targets are the curator's choices: the Krillion, quipped non-Krillions (3,185 answers),
and the tiers. These are targets only, never inputs.

**Answer.** Only weakly. The text models do learn some signal. On their own they rank Krillions far
above chance (MRR 0.10-0.12 against about 0.01 for random order), but they stay below the tree
ranker (0.135). Most of what they learn is the same "gettable and familiar" signal the tree
already has. Their extra information shows up only when they are blended after the fact with the
tree, where each model alone gives about +0.006 MRR (inside the noise band). Blending all three
gives +0.013 MRR (paired bootstrap 95% CI +0.001 to +0.024). Top-1 does not move beyond noise.
Used as an input feature to the harness tree, neither model helped.

## Models

1. **Cross-encoder** (`cross.py`, adapted from `train_cross.py`). It reads "prompt [SEP] answer" and
   has two heads: a Krillion logit (listwise softmax over the list) and a quip logit on the CLS vector
   (listwise over Krillion + quipped, weight `grade-w`). Each training list has every Krillion and
   quipped answer, 40 hard negatives from the tree's shortlist, N rare-tier negatives and 12 random
   negatives. Training uses AdamW with warmup and linear decay, and the loss is computed on CPU.
   It scores the held-out fold's top-100 tree shortlist, so it covers **dev only** (it needs
   `tree_scores`).
2. **Bi-encoder MLP** (`biemb.py`, CPU). Inputs are the frozen bge-small answer vector a, the prompt
   vector p, a*p, and a-c (c = mean vector of the prompt's whole answer set, label-free), cos(a,p) and
   cos(a,c). Variant F adds the 25 standardised base features. It has a 2-layer MLP (512, 256) with a
   Krillion head (listwise), a quip head (listwise) and a tier head (3-way CE, aux). Training lists
   have the positives, 40 tree-shortlist hard negatives, 20 rare-tier negatives and 100-200 random
   negatives. It scores **every row**, and test rows use a model fit on all dev folds.

Blends: z-score each model within the prompt (the cross only inside the shortlist), then take
`(1-w) z(tree) + w z(model)`. Rows outside the shortlist keep the tree's order below every
shortlist row.

## Results

Tree reference (`tree_scores.npy`): top-1 6.1, top-5 19.0, top-10 28.4, r50 58.7, r100 71.0, MRR 0.1351.

### Full 5-fold out-of-fold (all 1,274 dev prompts)

| variant | used as | top-1 | top-5 | top-10 | r50 | r100 | MRR |
|---|---|---|---|---|---|---|---|
| cross baseline (`train_cross.py`: L6, lr 3e-5, Krillion only) | alone (shortlist) | 4.0 | 13.7 | 22.4 | 56.0 | 71.0 | 0.1013 |
| cross baseline | blend w=0.2 | 6.3 | 20.5 | 29.5 | 59.7 | 71.0 | 0.1383 |
| cross g1 (L6, graded 0.3, rare 10, lr 6e-5) | alone | 4.7 | 15.6 | 23.7 | 57.1 | 71.0 | 0.1137 |
| cross g1 | blend w=0.3 | 6.3 | 21.0 | 30.1 | 59.8 | 71.0 | 0.1411 |
| cross best (L6, graded 0.3, rare 20, lr 1.2e-4, 2 seeds) | alone | 4.5 | 14.1 | 23.1 | 56.9 | 71.0 | 0.1072 |
| cross best | blend w=0.3 | 6.3 | 20.8 | 30.1 | 60.4 | 71.0 | 0.1421 |
| bi fullA (embeddings only, 1 ep, 3 seeds) | alone (all rows) | 4.5 | 13.4 | 21.7 | 48.3 | 59.7 | 0.1006 |
| bi fullA | blend w=0.15 | 6.4 | 20.1 | 28.7 | 59.6 | 71.4 | 0.1397 |
| bi fullA | harness block | 6.0 | 19.3 | 28.6 | 58.2 | 71.3 | 0.1322 |
| bi fullF (embeddings + base features, 2 ep, 3 seeds) | alone | 5.4 | 17.0 | 26.5 | 58.4 | 69.5 | 0.1227 |
| bi fullF | blend w=0.4 | 6.3 | 20.3 | 30.6 | 60.4 | 71.7 | 0.1412 |
| bi fullF | harness block [k, pct, q] | 5.7 | 19.8 | 29.3 | 58.9 | 70.2 | 0.1337 |
| **tree + bi fullF (0.4) + cross g1 (0.3)** | 3-way blend | **6.6** | **21.6** | **30.9** | **60.4** | 71.0 | **0.1478** |

Paired bootstrap of the MRR gain over the tree: 3-way +0.0126 [+0.0013, +0.0235]; bi alone +0.0061
[-0.0020, +0.0148]; cross alone +0.0059 [-0.0029, +0.0140]. Blend weights were picked on dev from a
grid of about 20 values, so expect roughly 0.003 of optimism.

### Cross-encoder probes (fold 1 only, n=252; tree MRR 0.1278 on these prompts)

| probe | alone MRR | best blend MRR |
|---|---|---|
| baseline (lr 3e-5, Krillion only) | 0.101 | 0.139 |
| g1: graded 0.3, rare 10, lr 6e-5 | 0.126 | 0.148 |
| bge-small-en-v1.5, general encoder, fresh head, lr 1e-4 | 0.103 | 0.141 |
| lr 1.2e-4, rare 20 | 0.136 | 0.158 |
| lr 2e-4 | 0.124 | 0.154 |
| lr 1.2e-4, 5 epochs (train loss 1.3: memorises) | 0.113 | 0.149 |
| Krillion-only loss (grade-w 0) | 0.124 | 0.158 |
| bigger lists (60 hard / 30 rare / 30 random) | 0.126 | 0.156 |

The best fold-1 probe (lr 1.2e-4) did not hold up over five folds (`cross best` above). Most
differences between probes are fold noise.

### Bi-encoder probes (folds 1-2, n=513; tree MRR 0.1314)

| probe | alone | blend |
|---|---|---|
| 1 epoch | 0.108 | 0.142 |
| 2 epochs | 0.100 | 0.142 |
| 3 epochs | 0.097 | 0.139 |
| 8 epochs (fold 1 only) | 0.076 | 0.139 |
| Krillion only (no quip/tier heads) | 0.100 | 0.143 |
| quip weight 1.0, tier 0.3 | 0.097 | 0.141 |
| 300 random negatives | 0.100 | 0.143 |
| + base features, 2 ep | 0.118 | 0.143 |
| + base features, 4 ep | 0.113 | 0.143 |

## What helped, what did not

- Helped a little: a higher learning rate for the cross-encoder (6e-5 to 1.2e-4 instead of 3e-5;
  the baseline barely moved off chance loss) and rare-tier answers as explicit hard negatives.
  Together they took the cross-encoder from 0.101 to 0.107-0.114 MRR alone over five folds. Also
  helped: blending the bi-encoder and the cross-encoder with the tree. They are partly
  complementary, and the 3-way blend is the only significant gain.
- Did not help: graded labels (the quip head or tier head). Krillion-only and graded training are
  equal within noise in both model types. The quipped answers do not seem to carry a separate
  taste signal the model can pick up. Also no help: a general encoder with a fresh head
  (bge-small), more epochs (both models overfit fast with about 1,000 training prompts; the
  bi-encoder is best after 1-2 epochs), bigger training lists, and seed averaging (2 seeds were no
  better than g1's single seed).
- **The harness tree cannot use these scores as a feature.** Feature importance was 10-16% and MRR
  did not change (0.132-0.134). The value appears only when the scores re-rank the head of the
  tree's list.

## Not verified

- Larger rerankers (MiniLM-L12, bge-reranker-base, deberta-v3-small) were not tried. They are not
  in the local HF cache, and at the measured throughput (about 6-7 min per fold-seed for L6 when the
  GPU is uncontended, about 2x that for 12 layers) a 5-fold run would exceed the time budget.
- Cross-encoder scores for test prompts were not produced, because the shortlist needs tree
  scores. The bi-encoder covers test.

## Files (all under `data\experiments\satisfaction\`)

- `scores.npy`: cross g1 Krillion logits, out-of-fold on dev, finite only on each dev prompt's
  top-100 tree shortlist and NaN elsewhere (including all test rows).
- `block.npy` + `columns.json`: `sat_bi_k`, `sat_bi_k_pct`, `sat_bi_q` from bi fullF. They cover all
  4,353,487 rows, are out-of-fold on dev, and test plus out-of-split prompts are scored by a model
  fit on all dev folds.
- `blend_tree_bi_cx.npy`: the 3-way blend scores (dev only).
- `cx_*_{k,q}.npy`, `bi_*_{k,q}.npy`: every variant; `*.log`: training logs.

## Reproduce (from `scripts\experiments\satisfaction\`, venv python)

```
python biemb.py --name fullF --epochs 2 --feats --random 200 --seeds 3 --test   # CPU, ~15 min
python cross.py --name g1 --grade-w 0.3 --hard 40 --rare 10 --random 12 --epochs 3 --lr 6e-5   # DirectML GPU, ~40-60 min
python write_block.py
python evalx.py cx_g1_k.npy bi_fullF_k.npy [--harness]
python blend3.py bi_fullF_k.npy cx_g1_k.npy --wb 0.4 --wc 0.3 --save blend_tree_bi_cx.npy
python boot.py blend_tree_bi_cx.npy
```

Note: training lists use OOF `tree_scores` to pick hard negatives for the training prompts (as
`train_cross.py` does). Those scores come from tree models that saw the held-out fold's labels,
so this is a very weak second-order leak. It only affects which negatives are sampled.
