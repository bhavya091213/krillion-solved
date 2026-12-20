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

The locked test set (312 prompts) has not been scored by anything.
