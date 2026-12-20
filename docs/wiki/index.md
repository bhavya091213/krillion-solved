# Krillion solver wiki

Working notes kept by the agents building this project. Start here.

- [Log](log.md): dated record of what was run and what it scored.
- [Experiment brief](experiment-brief.md): data layout, scoring harness and rules every experiment follows.
- [Findings so far](findings.md): what we believe about how the Krillion is chosen, and the evidence.
- Experiments (one page each, written by the agent that ran it): see `experiments/`.

## Scoreboard (development prompts, 5-fold cross-validated, 1,274 prompts)

| Model | Top-1 | Top-10 | Recall@50 | MRR |
|---|---|---|---|---|
| Random pick | 1.1% | 10.9% | | |
| Least familiar word (wordfreq) | 5.5% | 24.7% | | |
| Tree ranker: familiarity + embeddings | 5.2% | 24.5% | | |
| Tree ranker: + Wikipedia page views (current base) | 6.1% | 28.4% | 58.7% | 0.135 |
| Base + cross-encoder trained on Krillions only (30% blend) | 6.3% | 29.6% | | 0.138 |
| Base + Wikipedia depth features ([wikidepth](experiments/wikidepth.md)) | 6.1% | 29.7% | 59.3% | 0.139 |
| Base + word ratings ([charm](experiments/charm.md)) | 7.1% | 29.3% | 57.1% | 0.142 |
| Base + surprise features ([surprise](experiments/surprise.md)) | 7.4% | 30.5% | 58.9% | 0.147 |
| Tuned learning setup, base features ([treetune](experiments/treetune.md)) | 6.7% | 33.0% | 61.8% | 0.152 |
| Base ranker blended with two text models ([satisfaction](experiments/satisfaction.md)) | 6.6% | 30.9% | 60.4% | 0.148 |
| Tuned setup + Wikipedia depth, 10-model ensemble ([combine](experiments/combine.md)) | 7.4% | 33.3% | 62.3% | 0.158 |
| **Final: combine + 4 language-model columns** | **7.8%** | **32.6%** | **63.9%** | **0.161** |

Top-1 has a +/-1.3 point noise band on 1,274 prompts; MRR and recall@50 are the steadier guides.
Adding 20 random columns costs about 0.003-0.005 MRR.

The locked test set (312 prompts) was scored once, with the final model only (below).

## Locked test result (scored once, 2026-12-20)

Final model: tuned binary LightGBM on base + Wikipedia depth + 4 language-model columns, 10-model
ensemble, fit on all development prompts. 312 test prompts (archive days 127-156 and 15 unlimited
games). Random pick: 0.5% top-1.

| Group | n | Top-1 | Top-10 | Recall@50 | MRR |
|---|---|---|---|---|---|
| All | 312 | 3.8% | 17.9% | 38.1% | 0.087 |
| Archive | 210 | 2.4% | 12.9% | 28.1% | 0.061 |
| Unlimited | 102 | 6.9% | 28.4% | 58.8% | 0.141 |
| Sets under 100 | 38 | 10.5% | 57.9% | 92.1% | 0.243 |
| Sets 100-999 | 86 | 8.1% | 24.4% | 59.3% | 0.141 |
| Sets 1k-10k | 126 | 0.8% | 8.7% | 22.2% | 0.039 |
| Sets over 10k | 62 | 0.0% | 3.2% | 8.1% | 0.014 |

The overall number is about half the development figure mainly because the test set is the newest
archive days, whose answer sets are far larger: 60% of test prompts have over 1,000 answers against
22% of development prompts. Reweighted to the development size mix the test top-1 is about 7.2%.
Per bucket the model holds up (100-999 is better than in development; under 100 is lower but on
only 38 prompts). Top-1 interval on all: +/- 2.1 points. Do not tune against this set again.
