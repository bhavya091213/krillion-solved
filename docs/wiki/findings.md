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

- More Wikipedia detail (better matching, language editions, mobile share): the Krillion is
  indistinguishable from "rare" answers on all of it.
- Name "charm" measured directly (odd word combinations, distance between the words, alliteration,
  name structure): equal to random columns.
- A cross-encoder trained on the ~1,600 Krillion picks alone: overfits, no gain.
- Graded labels that give "rare" answers partial credit: clearly worse.

## What has worked (small, real gains)

- Surprise: being less typical of the set than its well-viewed "obvious" answers. Strongest in
  sets of 100-999 answers; in sets under 100 surprise alone does most of the work.
- Published word ratings (humour, concreteness, valence/arousal/dominance), all together.
- A more regularised learner: small trees, balanced binary loss, seed averaging.
- Sets of 1,000+ answers remain essentially unsolved by every signal.

## Working hypothesis

Satisfaction = many people would recognise it, few would think of it, and the name has charm.
Familiarity and page views cover "gettable" and have plateaued near 6% top-1. The curator's taste
has to be learned from the curator's own choices: the Krillion picks and the quips.
