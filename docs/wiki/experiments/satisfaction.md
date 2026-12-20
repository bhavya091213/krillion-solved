# Experiment: satisfaction (text model of the curator's taste)

Status: in progress.

Goal: a model that reads the prompt and an answer and scores how much the curator would like it,
trained on the curator's choices (Krillion, quipped non-Krillion, tiers) as targets only.

## Results so far (5-fold out-of-fold, all 1,274 dev prompts unless noted)

Tree reference (`tree_scores.npy`): top-1 6.1, top-5 19.0, top-10 28.4, r50 58.7, r100 71.0, MRR 0.1351.

| variant | how used | top-1 | top-5 | top-10 | r50 | r100 | MRR |
|---|---|---|---|---|---|---|---|
| cross baseline (train_cross.py, MiniLM-L6) | alone, top-100 shortlist | 4.0 | 13.7 | 22.4 | 56.0 | 71.0 | 0.1013 |
| cross baseline | blend w=0.1 with tree | 6.2 | 19.9 | 28.5 | 59.3 | 71.0 | 0.1363 |
| cross baseline | blend w=0.2 | 6.3 | 20.5 | 29.5 | 59.7 | 71.0 | 0.1383 |
| bi-encoder MLP fullA (1 epoch, 3 seeds, graded) | alone, all rows | 4.5 | 13.4 | 21.7 | 48.3 | 59.7 | 0.1006 |
| bi-encoder MLP fullA | blend w=0.15 | 6.4 | 20.1 | 28.7 | 59.6 | 71.4 | 0.1397 |
| bi-encoder MLP fullA | harness block [score, pct] | 6.0 | 19.3 | 28.6 | 58.2 | 71.3 | 0.1322 |
