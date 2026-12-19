# Research notes (2026-12-19)

## How the game works (observed)

- A dive is 7 prompts ("Name a noodle dish", "Name a species of great ape", ...).
  One timed answer per prompt.
- Each accepted answer lands in a tier:

  | Tier | Points |
  |---|---|
  | Plankton | 10 |
  | Too Clever | 15 |
  | Schooler | 30 |
  | Rare | 60 |
  | Deep Cut | 85 |
  | One in a Krillion | 100 |

- Max 700 points per dive. One point = 10 m of depth.
- Unlimited mode had 76 games and the daily had 156 days on this date, so
  roughly 230 games x 7 = ~1,600 prompts exist in total.
- The server answers each guess with `accepted`, the canonical `answer`, the
  `tier` and the `score`. Wrong guesses get `accepted: false`.

## What the author says about rarity (krillion.io/faq)

- Answer sets are aggregated from dictionaries, wiki pages and encyclopedias,
  then merged and cleaned. Answers have aliases, and matching is fuzzy.
- Rarity depends on the prompt. Some prompts are scored mechanically against a
  "familiarity database" of how often a word or name turns up in what people
  read and write. Others use LLM assistance plus a manual pass.
- The Krillion is **not** simply the rarest answer. Past a certain depth rarity
  is hard to tell apart, so the gem is also picked for fun: it should be
  something at least a few players actually get.
- "Too clever" is the go-to "obscure" pick that is not actually obscure.

This means the target is a curated pick from the deep end of a familiarity
ranking, not the minimum of it.

## Model recommendation

**Learning-to-rank, not RL, and not a transformer as the core model.**

1. **Why not RL.** RL needs an environment, a sequence of actions and delayed
   reward. Here each prompt has one fixed label. Any policy collapses to
   "score every candidate, take the top one", which is ranking.
2. **Why not train a transformer.** About 1,600 labelled prompts is far too few
   to train or meaningfully fine-tune one. It would memorise.
3. **What fits.** Each prompt is a query and its answers are the items. Use
   gradient-boosted trees with a ranking objective (LightGBM `lambdarank`) over
   hand-built features. Trees do well on small tabular data and can learn the
   "deep but not deepest" band.

### Features

- **Familiarity** (most likely what the site itself uses):
  - `wordfreq` for common words. Frozen at about 2021, weak on names.
  - QRank / Wikipedia pageviews for named entities. Use a multi-year median.
  - Wikidata sitelink count as a cheap fame proxy.
  - Brysbaert word prevalence ("% of people who know this word").
- **Within-prompt rank percentile** of each familiarity signal, plus bins, so
  the model can learn a sweet spot instead of "lowest wins".
- **Frozen embeddings** from a small pretrained encoder (for example
  `Alibaba-NLP/gte-modernbert-base`): similarity of answer to prompt and to the
  centroid of the answer set. Used as features only, no training.
- **Typicality**: log-probability of the answer after "A {category}, such as"
  from a small language model such as GPT-2. Captures the "go-to answer"
  effect behind "too clever". Evidence in the literature is modest, so this is
  one feature among many.
- **Surface features**: length, word count, has an alias, capitalisation.

### Two outputs from one pipeline

- **Tier model**: predict the tier of any answer (ordinal, 6 classes).
- **Krillion model**: rank candidates within a prompt, Krillion as the one
  relevant item.

### Candidate answers for unseen prompts

Wikidata class membership (SPARQL), Wikipedia "List of ..." pages and
categories, WordNet hyponyms for generic nouns. Embedding search helps fill
gaps but is poor at deciding membership.

### Evaluation

- Split by prompt (GroupKFold), and also hold out the newest games to catch
  drift in how the author curates.
- Krillion: top-1 / top-5 / top-10 accuracy and MRR.
- Tiers: Spearman per prompt, averaged.
- Baselines to beat: random valid answer; rarest by pageviews; answer at the
  k-th rarity percentile with k tuned on training folds (expect this one to be
  strong); logistic regression on the same features.

## Data

- Labels come from the game itself: the tier of each guess, and the official
  Krillion shown after finishing an archive dive.
- Every guessed answer yields a tier label, not just the Krillion. That is the
  biggest lever for more training data.
- Third-party sites publish daily answers (thewordfinder.com has per-day
  pages). Useful as a cross-check.

## Access notes

- The site has no terms page. `robots.txt` disallows `/api/` for crawlers.
- No statement from the author on bots or automation was found.
- Plan: drive the normal game pages through a browser at human pace, keep
  volume low, keep collected answer data local (`data/` is git-ignored).

## Open questions

- What the end-of-dive reveal contains beyond the Krillion (full tier lists or
  only the gem). Decides how many labels each dive yields.
- Which familiarity source the site uses per prompt type. The per-prompt
  correlation of each signal with revealed tiers will show this.
- Whether the Krillion really sits in a non-monotonic band. Inferred from the
  FAQ, not confirmed.
