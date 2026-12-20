# Experiment: promptkernel (borrowing from other prompts)

Agent: Opus, 2026-12-20. Code: `scripts/experiments/promptkernel/`. Outputs: `data/experiments/promptkernel/`.
Development prompts only, harness folds and metrics. No test-prompt label or metric was read or computed.

## Bottom line

- **The repeat-Krillion effect is real, but the model already captures most of it.** 6.4% of dev Krillions were also
  the Krillion of another dev prompt, against 0.21% of other answers, about 30 times the base rate. In country prompts
  it is far stronger: 46% of their Krillions are strings that were the Krillion in at least two dev prompts. But a
  flagged prompt has a median of 6 to 7 flagged answers, and the reference model already ranks the flagged Krillion at
  a median rank of 5.
- **Idea A (answer history, 10 nested columns): a consistent gain, but below the noise bar.** Mean per-run gain is
  +0.0022 MRR, positive in 10 of 10 runs (sd 0.0009). The ensemble MRR does not move (+0.0001, CI [-0.006, +0.005]).
  Top-10 rises by 2.0 points (CI [+0.9, +3.1]) and top-1 falls by 0.6 points (CI includes 0). The 4-column
  Krillion-only subset gives +0.0013 per run and +0.0022 ensemble, which is also noise. **Not adopted.** It is
  available as an opt-in (see Reproduce).
- **Idea B (prompt kernel, 13 nested columns): does not help, and mildly hurts.** Per-run -0.0017 MRR. Recall@50
  falls by 1.2 points (CI excludes 0). The 2-column KDE subset is noise (+0.0006). Combined with A it also hurts
  (-0.0008 per run, and recall@50 -1.1 points against A alone).

## Nesting (both ideas)

Both feature builders follow combine's fitted-feature contract (`obj(S, target)`, called through `cvlib.nested`).
In outer fold i, training fold j's features use only the labels of folds other than i and j. Held-out fold i uses the
other 4 folds. For `--fit-all`, dev fold j uses the other 4 folds, and every non-dev row uses all 5 dev folds.
`cvlib.dev_labels()` is -1 outside dev, so no test label can enter. A row's own prompt is never in S, so its own tiers
never shape its features. History counts are rescaled by 4/len(S), so that 3-fold (training) and 4-fold (held-out)
fits share one scale. The reference config re-run here at 4 threads reproduces combine's `wd25_lm4` exactly (the
same 10 per-run MRRs, ensemble 0.1614).

## Raw phenomenon (idea A, dev only, all other dev prompts allowed)

Strings are normalised (NFKD to ASCII, lowercase, leading "the/a/an" dropped, non-alphanumerics removed). This gives
3,209,021 distinct strings for 4,353,487 rows. `rawstats.py`, `country.py`.

| condition on the answer string | share of Krillions | share of other answers | P(Krillion given condition) |
|---|---|---|---|
| (base rate) | | | 0.080% |
| appears in another dev prompt | 62.0% | 33.8% | 0.15% |
| rare or deep cut in another dev prompt | 61.0% | 33.5% | 0.15% |
| **Krillion in another dev prompt** | **6.4%** | **0.21%** | **2.4%** |
| ... nearest such prompt has cosine >= 0.8 | 2.9% | 0.027% | 8.2% |
| ... cosine 0.7-0.8 | 2.6% | 0.088% | 2.3% |
| ... cosine < 0.7 | 0.9% | 0.09% | 0.6-1.2% |

- 94 of 1,274 dev prompts (7.4%) have a Krillion that was a Krillion elsewhere. However, 792 prompts contain at least
  one flagged answer, and the mean within-prompt precision of the flag is 3.2%.
- 47 strings are the Krillion of at least 2 dev prompts, 8 of at least 3, and none of more than 4.
- **Country prompts** (text contains "countr"; 105 dev prompts, median 38 answers): 55 of 120 Krillion rows are such
  repeat strings, against 49 of 1,508 elsewhere. This confirms the "small island nation twice" impression: the curator
  reuses a pool of favourite countries. With nested (held-out-fold) history, 49 of the 105 prompts have a flagged
  Krillion, but each also has a median of 7 flagged answers.
- With nested history, 81 dev prompts have a flagged Krillion. The reference model already ranks it at median 5
  (top-1 16%, top-10 69%).
- Post-hoc "reference percentile + b x flag" (b tuned on dev, optimistic) peaks at +0.002 MRR. On country prompts,
  "Krillion-history count first, model second" lowers MRR from 0.352 to 0.311.

## Features

- **hist (A, 10 columns)**: for the same string in the allowed prompts: `hA_n` (appearances), `hA_krill`, `hA_rd`
  (rare or deep cut), `hA_common` (tier <= schooler), `hA_n_w` / `hA_krill_w` (the same, summed with prompt cosine
  similarity), `hA_krill_maxsim`, `hA_maxsim`, `hA_krill_share`, `hA_tier_mean`. **hist4** = `hA_krill`, `hA_krill_w`,
  `hA_krill_maxsim`, `hA_krill_share`.
- **pk (B, 13 columns)**: the 30 most similar allowed prompts, softmax weights (tau 0.05) on cosine. The percentile
  space is zipf, chars, cos_prompt, cos_centroid, neighbour_sim, pv_best, lm_total, lm_mean (all `_pct`). Columns:
  the 8 signed offsets from the weighted mean Krillion vector, `pk_zdist` (RMS z-distance), `pk_kde` (log Gaussian
  KDE, bandwidth 0.15, under the neighbours' Krillions), `pk_maxsim`, and two kernel-weighted lift tables (10x10:
  pv_best x cos_prompt, zipf x neighbour_sim). **pk_kde** = `pk_zdist`, `pk_kde`.

## Ablation (on top of setup + wd25 + lm4; 10 runs = seeds 3, 11, 12, 13, 14 x aux builds 1, 7)

| config | k | MRR mean (sd) | paired d vs ref (sd) | runs d>0 | ens top-1 | ens top-10 | ens r50 | ens MRR | ens top-1 <100 / 100-999 / 1k-10k / >10k |
|---|---|---|---|---|---|---|---|---|---|
| **ref** (setup + wd25 + lm4) | 0 | 0.1599 (0.0019) | 0 | | 7.8 | 32.6 | 63.9 | 0.1614 | 16.0 / 5.4 / 2.0 / 0.0 |
| + hist (A) | +10 | 0.1621 (0.0019) | +0.0022 (0.0009) | 10 of 10 | 7.2 | 34.5 | 64.3 | 0.1615 | 14.7 / 5.1 / 2.0 / 0.0 |
| + hist4 | +4 | 0.1612 (0.0027) | +0.0013 (0.0031) | 7 of 10 | 7.8 | 33.2 | 63.5 | 0.1636 | 16.8 / 5.4 / 1.2 / 0.0 |
| + pk (B) | +13 | 0.1582 (0.0026) | -0.0017 (0.0033) | 4 of 10 | 7.0 | 33.1 | 62.7 | 0.1575 | 15.2 / 4.3 / 2.0 / 0.0 |
| + pk_kde | +2 | 0.1605 (0.0028) | +0.0006 (0.0031) | 7 of 10 | 7.7 | 33.1 | 63.6 | 0.1625 | 16.8 / 4.6 / 2.5 / 0.0 |
| + hist + pk (A+B) | +23 | 0.1591 (0.0016) | -0.0008 (0.0022) | 4 of 10 | 7.1 | 34.0 | 63.2 | 0.1602 | 14.4 / 5.1 / 1.6 / 0.0 |
| + hist4 + pk | +17 | 0.1588 (0.0014) | -0.0011 (0.0025) | 4 of 10 | 7.4 | 32.9 | 62.6 | 0.1590 | 15.7 / 5.1 / 1.2 / 0.0 |

Paired prompt bootstrap (2,000 resamples of the 1,274 dev prompts, ensemble scores, `boot_pk.py`):

| comparison | dMRR [95% CI] | d r50 (points) | d top-1 (points) | d top-10 (points) |
|---|---|---|---|---|
| hist vs ref | +0.0001 [-0.0056, +0.0053] | +0.4 [-0.7, +1.3] | -0.6 [-1.4, +0.2] | **+2.0 [+0.9, +3.1]** |
| hist4 vs ref | +0.0022 [-0.0030, +0.0072] | -0.4 [-1.1, +0.2] | +0.1 [-0.8, +0.9] | +0.6 [0.0, +1.3] |
| pk vs ref | -0.0039 [-0.0099, +0.0020] | **-1.2 [-2.2, -0.2]** | -0.8 [-1.8, +0.2] | +0.6 [-0.5, +1.7] |
| pk_kde vs ref | +0.0011 [-0.0036, +0.0054] | -0.3 [-1.1, +0.4] | -0.1 [-0.8, +0.6] | +0.6 [-0.2, +1.4] |
| hist + pk vs ref | -0.0012 [-0.0086, +0.0056] | -0.7 [-1.9, +0.5] | -0.7 [-1.8, +0.3] | +1.4 [+0.3, +2.6] |
| hist4 + pk vs ref | -0.0025 [-0.0090, +0.0037] | **-1.3 [-2.4, -0.3]** | -0.4 [-1.4, +0.5] | +0.3 [-0.7, +1.3] |
| hist + pk vs hist | -0.0013 [-0.0074, +0.0048] | **-1.1 [-2.2, -0.1]** | -0.2 [-1.2, +0.9] | -0.6 [-1.6, +0.5] |

On country prompts (105, `country.py`), ensemble top-1 / top-10 / MRR: ref 18.1 / 71.4 / 0.352, hist 14.3 / 72.4 /
0.336, hist4 21.0 / 72.4 / 0.364. These swings are 3 to 4 prompts.

## Reading

- **A**: the history flag is a strong signal in isolation, 30 times the base rate, but it is not sharp inside a
  prompt. The curator reuses favourites, and the other favourites are in the answer list too. The rows it flags are
  also exactly the "fun, known" answers that pageviews, wikidepth and the LM columns already rank highly. What is
  left is a modest reshuffle that helps top-10 and hurts top-1, a wash on MRR. The top-10 gain is the one CI that
  excludes 0, but it is one of several metrics checked, and it comes with a top-1 loss.
- **B**: a neighbour prompt's Krillion profile in percentile space is a weaker version of what the tree already learns
  globally from all training prompts. With 30 neighbours and about 1.3 Krillions each, the borrowed target is noisy,
  and 13 extra columns cost more in variance than they add. The univariate checks (`diag.log`) agree: no pk column
  ranks within-prompt better than the reference.

## Reproduce (from `scripts/experiments/promptkernel/`, Python = `.venv\Scripts\python.exe`, 4 threads)

```
python rawstats.py                   # raw repeat-Krillion stats -> rawstats.json (~1 min; first run also writes aid.npy)
python ablate_pk.py ref hist pk hist_pk hist4 pk_kde hist4_pk   # ~4-7 min per config -> ablation.jsonl, cache/oof_*.npy
python table_pk.py                   # ablation table (paired vs ref)
python boot_pk.py ref hist ref pk    # paired prompt bootstrap
python diag.py                       # flagged-Krillion ranks, per-column checks, post-hoc boost
python country.py ref hist hist4     # country-prompt subset
```

Opt-in use from combine's final pipeline (the default final config and its `scores*.npy` / `settings*.json` are
untouched). `final_pk.py` wraps `combine/final.py`, adds the nested kinds to `FINAL["fitted"]` and requires `--tag`:

```
python final_pk.py --pk-fitted hist --tag _hist --block D:/Dev/krillion-solved/data/experiments/surprise/block_lm_distilgpt2.npy:0,1,7,8
python final_pk.py --pk-fitted hist --tag _hist --block <same> --fit-all   # non-dev rows from all 5 dev folds
```

`final_pk.py` itself was only checked for argument handling. Its code path, the patched `pipeline.fitted_maker`, is
the one every ablation row above used, and the fit-all `History((0..4), "nondev")` call was smoke-tested (all
2,327,715 non-dev rows finite).

## Files

- Code: `pkcommon.py` (normalised answer ids, prompt similarity), `pkfeat.py` (`History`, `PKernel`), `ablate_pk.py`,
  `table_pk.py`, `boot_pk.py`, `diag.py`, `country.py`, `rawstats.py`, `final_pk.py`.
- Data: `aid.npy` (label-free normalised-string id per row), `rawstats.json`, `ablation.jsonl`, `table.md`,
  `cache/oof_<config>.npy` (replicate-mean OOF logits, dev rows), and logs `ablate1.log`, `ablate2.log`, `boot1.log`,
  `boot2.log`, `diag.log`, `country.log`.
- No block.npy was written: the fitted columns are fold-specific by construction, so they must be built through
  `cvlib.nested`, never used as a plain block.

## Could not verify

- Whether the hist top-10 gain is real. It is one CI among several metrics and configs, and it is not mirrored in MRR.
- Kernel hyperparameters (k = 30, tau = 0.05, bandwidth 0.15, grids) were not tuned. A sweep was not worth it given
  the direction of the results, and it would add selection noise.
