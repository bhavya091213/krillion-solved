# Findings so far

What the data says about the Krillion. Every number is from development prompts only.

## Structure of the data

- 1,624 prompts, 4.35 million accepted answers; 95% of answers are deep cuts.
- 1,587 prompts have a Krillion (a quarter have two); 37 have none and are not scored.
- Answer sets are wildly uneven: median about 310 answers, largest 195,234.
- The site lists the Krillion first in each reveal; the dataset shuffles answer order so this cannot leak.
- The quip leaks the answer (94% of Krillions have one). It is a training target only, never an input.

## Where the Krillion sits

- It is not the rarest. Median familiarity rank within a prompt is about one third of the way up.
- It looks like a "rare" answer, not a deep cut: 85.7% have a Wikipedia article (deep cuts 42.7%),
  with median monthly views around 1,700 (rare about 3,500, deep cut about 150).
- Among answers that have an article it is mid-pack by views (median rank 0.47); only in huge sets
  does it rank high (median top 12% for sets over 10,000).
- It is less similar to the rest of its answer set than average (less "typical").
- Surface spelling patterns barely separate it; very long, numbered or bracketed answers are less likely.

## What has not worked

- Picking by familiarity alone: about 5% top-1, the same as a tree ranker on familiarity + embeddings.
- Elimination as a separate step: it is the ranker seen from the other side. Keeping 90% of
  Krillions removes only about 40% of answers (see `scripts/analysis/elim_*.py`).
- Predicting the lower tiers and filtering on them: no better than the Krillion-only model.

## Working hypothesis

Satisfaction = many people would recognise it, few would think of it, and the name has charm.
Familiarity and page views cover "gettable" and have plateaued near 6% top-1. The curator's taste
has to be learned from the curator's own choices: the Krillion picks and the quips.
