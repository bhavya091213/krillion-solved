# Log

Newest at the bottom. Scores are development prompts, 5-fold cross-validated, unless stated.

## 2026-12-19

- Scraped all 156 archive days and 76 unlimited games (1,624 prompts, 4.35M answers).
- Built dataset and frozen split: 1,274 development prompts in 5 folds, 312 locked test prompts.
- Baselines: random 1.1% top-1; least familiar 5.5%; learned familiarity tables 5.4%.

## 2026-12-20

- Embedded 3.37M distinct answers with bge-small-en-v1.5 on the GPU (DirectML).
- Tree ranker on familiarity + embedding features: 5.2% top-1. No gain over the baseline.
- Matched answers to English Wikipedia page views (November 2026 dump); 42.7% of answers matched.
- Tree ranker + page views: 6.1% top-1, 28.4% top-10, recall@50 58.7%, MRR 0.135. Now the base.
- Tier profile (Sonnet agent): Krillions look like "rare" answers by Wikipedia presence and views.
- Elimination analysis (Opus agent): no gain over a ranker; see findings.
- Cross-encoder (MiniLM, Krillion labels only) fine-tuning on the GPU, shortlist of 100.
- Built `scripts/harness.py` and launched parallel experiments: charm features, language-model
  surprise, Wikipedia depth, tree tuning, satisfaction cross-encoder.
- First cross-encoder (Krillion labels only): 4.0% top-1 alone on the top-100 shortlist; best blend
  with the tree MRR 0.138. Training loss fell (3.7 -> 3.3) but did not generalise.
- `surprise` (Opus): cheap surprise features + out-of-fold lift table: MRR 0.147, top-1 7.4%.
  Recognition and surprise both matter but add rather than multiply. Language-model likelihood not
  yet run (CPU too slow at 33 pairs/s; queued for the GPU).
- `wikidepth` (Opus): better matching, other-language editions, mobile share: MRR 0.139, noise.
  On every Wikipedia signal the Krillion looks like a "rare" answer.
- `charm` (Opus): incongruity, word distance and name shape equal random columns. Word ratings
  (humour, concreteness, emotion) give a small repeatable gain: MRR 0.142.
- `treetune` (Opus): binary logloss with balanced per-prompt weights, small trees, stacked auxiliary
  predictions, seed ensemble: MRR 0.152, recall@50 61.8%. Graded labels hurt.
- Launched `combine` (Opus) to join the tuned setup with the surprise and charm features;
  `satisfaction` (Opus, GPU) still training text models on Krillion + quip labels.
