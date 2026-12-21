# Coverage gap: what the Wikipedia pool misses, and where it could come from

Question: the Wikipedia title pool ([wiki-pool](wiki-pool.md), 6.31M strings, floor 10 views/month) contains 80.8%
of dev Krillions. Now that total points matter (rares at 60 and deep cuts at 85 count as much as the Krillion), how
well does it cover each tier, what kind of answer does it miss, how much of that is a matching problem we can fix for
free, and which outside data source would each missing kind need? Plus one side question: how often is a pool title
that is close to the prompt *not* accepted?

Development prompts only (1,274 prompts, `split.json` dev_folds); locked test prompts are never read. No language
model is involved anywhere. Code: `scripts/experiments/coverage/` (`coverage.py`, `classify.py`,
`prompt_groups.py`, `neighbours.py`, shared `cov_common.py`); outputs in `data/experiments/coverage/` (git-ignored).

Match levels used throughout (first that hits):

- **exact**: `pool.index_of(answer)` (lower case, collapsed spaces), the figure behind the 80.8%.
- **+norm**: the cheap normaliser on both sides: diacritics stripped, `&` to "and", apostrophes and full stops
  dropped, other punctuation and hyphens to spaces, leading "The/A/An" dropped, trailing "(qualifier)" dropped; then
  a singular/plural guess on the last word.
- **in en Wikipedia**: the answer (raw or normalised) is any English title or redirect in `en_titles.tsv` (15.5M
  titles), with no view floor and no junk filter. This is data already on disk.

## 1. Coverage by tier and answer-set size

Answer-weighted share (prompt-averaged share in brackets). Very large answer sets dominate the answer-weighted deep
cut figure: the 283 prompts with 1,000+ answers hold 1.69M of the 1.88M dev deep cuts.

| tier | dev answers | exact | +norm | in en Wikipedia at all |
|---|---|---|---|---|
| Krillion | 1,628 | **80.8%** (81.8%) | 81.9% (82.9%) | 86.4% (87.1%) |
| deep cut | 1,881,991 | **36.6%** (64.6%) | 38.7% (66.2%) | 44.5% (70.6%) |
| rare | 110,075 | **81.4%** (85.7%) | 83.0% (86.6%) | 86.0% (89.3%) |
| schooler | 25,526 | 93.0% (94.5%) | 93.8% (95.1%) | 95.1% (96.3%) |
| plankton + tooclever | 6,552 | 98.0% (98.4%) | 98.4% (98.7%) | 98.8% (99.1%) |
| all accepted | 2,025,772 | 40.0% (69.2%) | 42.1% (70.5%) | 47.6% (74.5%) |

By answer-set size (answer-weighted; exact / +norm / in en Wikipedia):

| tier | <100 answers (382 prompts) | 100-999 (609) | 1000+ (283) |
|---|---|---|---|
| Krillion | 89.6 / 90.5 / 92.1 | 77.1 / 78.3 / 83.4 | 78.8 / 79.9 / 86.3 |
| deep cut | 87.4 / 88.5 / 91.4 | 54.2 / 56.0 / 61.7 | 34.4 / 36.6 / 42.4 |
| rare | 95.2 / 95.5 / 97.0 | 77.2 / 78.5 / 82.0 | 82.4 / 84.3 / 87.2 |
| all accepted | 93.2 / 93.8 / 95.5 | 60.2 / 61.8 / 66.9 | 36.7 / 38.8 / 44.5 |

Reading: coverage falls with how common an answer is, and with how large the answer set is. Small prompts (closed
categories like "a Shakespeare play") are almost fully covered at every tier; the mid-size prompts (100-999) are the
weakest for Krillions and rares. Deep cuts in the 1,000+ prompts ("a fictional weapon", "a news organization", "a
one-word animal of 7+ letters") are mostly not Wikipedia titles at all, but those are the prompts where a deep cut is
easiest to land by volume anyway, so the prompt-averaged 64.6% is the more useful figure for play.

## 2. What the pool misses

Misses here are answers not matched even after the normaliser (295 Krillions, 18,737 rares, 1,152,930 deep cuts).

### Heuristic classes (code, every miss)

`classify.py`, first rule that fires; prompt-averaged share of the misses (each prompt's misses weighted equally):

| class | Krillion | deep cut | rare |
|---|---|---|---|
| in English Wikipedia but below the floor or junk-filtered | **24.7%** | 19.9% | 27.5% |
| proper-name-shaped (capitalised or rare-word multiword name) | 27.8% | 29.0% | 17.3% |
| generic phrase of common words | 11.5% | 13.6% | 21.4% |
| rare single token (name, coinage, obscure word) | 10.3% | 10.3% | 4.0% |
| multi-word pool title plus/minus one word | 9.8% | 7.2% | 7.7% |
| modifier + the prompt's own noun ("X bag" for "a type of bag") | 7.7% | 7.5% | 10.4% |
| wordplay-prompt answer (letter / spelling rules) | 3.4% | 5.0% | 3.2% |
| spacing or word-order variant of a pool title | 1.3% | 2.0% | 4.8% |
| descriptive phrase (4+ words) | 1.5% | 2.7% | 2.1% |
| foreign / non-ASCII, foreign word | 1.9% | 2.4% | 0.7% |
| number / date / code, dictionary word, inflected form | 0.8% | 0.7% | 1.0% |

Of the wordplay misses, the deep cuts are mostly obscure single words (65% are not in the `wordfreq` English list at
all, 34% multiword); half of the rare wordplay misses are ordinary words that simply have no article.

### Hand-read sample (149 misses, one per randomly drawn prompt, 50 per tier)

`data/experiments/coverage/hand_labels.tsv`. Counts:

| class | Krillion | deep cut | rare | where it would come from |
|---|---|---|---|---|
| minor named thing: character, song, game item, app feature, brand, product | **17** | 12 | 12 | fandom wikis, MusicBrainz, Wikidata items without an English article |
| specialist / technical term (anatomy, lab kit, sports jargon, battery codes) | 9 | **11** | 1 | Wikidata labels and aliases, Wiktionary, domain glossaries |
| foreign-language dish, term or title | 8 | 5 | 1 | other-language Wikipedias, Wiktionary |
| species, breed or cultivar (common name) | 7 | 6 | 2 | taxon vernacular names (Wikidata, GBIF) |
| generic compositional phrase | 6 | 9 | **20** | modifier + head noun built from an n-gram table |
| dictionary word, slang or idiom | 3 | 0 | 9 | Wiktionary, word lists |
| minor person or place | 0 | 4 | 0 | gazetteer (GeoNames), Wikidata |
| variant spelling of an existing title | 0 | 1 | 5 | better matcher |
| looks invalid / invented | 0 | 1 | 0 | - |

Examples (a few per class): minor named things "Nigel the Conductor", "Petrified Oak Slab", "Imbox"; technical
"Canal of Schlemm", "Larding needle", "CR2012"; foreign "Hormigas culonas", "Cozido das Furnas"; species "Latia
limpet", "Achocha"; compositional "Laptop bag", "Floor cleaner", "Sweet potato bagel"; dictionary "Feisty",
"Minikin"; variants "Tteokgalbi", "Bubble soccer".

Reading: the missing Krillions are mostly *named things too minor for an English article* (a third) plus technical
terms, foreign names and species names (about half together). Missing rares are different: 40% are plain
compositional phrases ("X cleaner", "X bag") and 18% ordinary words, i.e. things no encyclopedia lists as titles.

## 3. How much is fixable for free

| step | Krillion | rare | deep cut (answer-weighted / prompt-averaged) |
|---|---|---|---|
| exact (today) | 80.8% | 81.4% | 36.6% / 64.6% |
| + cheap normaliser (case, diacritics, "The", `&`, hyphens, apostrophes, qualifier, plural) | 81.9% (+1.1) | 83.0% (+1.6) | 38.7% / 66.2% (+2.1 / +1.6) |
| + no-space / sorted-word key (measured on the misses) | ~82.1% (+0.2) | ~83.4% (+0.4) | ~39.2% (+0.5) |
| + every English title, no view floor, no junk filter (`en_titles.tsv`) | 86.4% (+4.5) | 86.0% (+3.0) | 44.5% / 70.6% (+5.8 / +4.4) |

So the matcher is not the problem: the best cheap normaliser buys about 1-2 points. The one large free gain is the
pool's own cut-offs. 4.5 points of Krillions (24.7% of the misses) are English titles or redirects that the 10
views/month floor or the junk filter dropped; the music, places and animals groups lose 35-41% of their misses this
way. Getting them back costs pool size, not data. About 13-14% of dev Krillions are not under any English Wikipedia
title at all and need another source.

## 4. Coverage by prompt type

Prompt groups by simple regex on the prompt text (`cov_common.prompt_group`, first match wins). Prompt-averaged
coverage, exact / in en Wikipedia; worst Krillion coverage first:

| group | prompts | Krillion | deep cut | rare | largest deep cut + Krillion miss classes | outside source it needs |
|---|---|---|---|---|---|---|
| brands / companies / orgs | 36 | **62% / 76%** | 42% / 48% | 76% | proper names 29%, rare tokens 19% | Wikidata organisations and brands, product databases (Open Food Facts) |
| words / language | 48 | **65% / 74%** | 47% / 55% | 77% | rare tokens 32%, generic phrases 21% | Wiktionary, word lists, idiom lists |
| objects / concepts / other | 282 | 76% / 81% | 54% / 59% | 75% | proper names 27%, generic phrases 23% | n-gram compounds (modifier + head), Wiktionary, Wikidata aliases |
| fiction / characters | 94 | 76% / 82% | 59% / 67% | 83% | proper names 56%, below floor 21% | fandom wikis (character lists) |
| food / drink | 127 | 79% / 89% | 57% / 64% | 81% | proper names 29%, below floor 15% | other-language Wikipedias, Open Food Facts |
| science / body / tech | 59 | 83% / 88% | 64% / 69% | 86% | proper names 22%, rare tokens 18% | Wikidata aliases, Wiktionary, anatomy/medical vocabularies |
| people | 84 | 83% / 88% | 68% / 72% | 87% | proper names 38%, below floor 17% | Wikidata people without an English article, MusicBrainz artists |
| music | 66 | 85% / **96%** | 68% / 81% | 90% | **below floor 41%**, proper names 30% | lower floor; MusicBrainz for songs |
| games / sports | 66 | 86% / 87% | 71% / 76% | 88% | proper names 28%, below floor 20% | fandom wikis, sports databases |
| film / TV | 64 | 87% / 91% | 80% / 84% | 95% | proper names 51%, below floor 13% | IMDb-style title/episode/character tables, fandom wikis |
| wordplay / letter pattern | 98 | 88% / 92% | **59% / 66%** | 89% | wordplay answers 75%, below floor 18% | big word list filtered by the letter rule (exhaustive, no ranking problem) |
| animals / plants | 98 | 89% / 91% | 78% / 85% | 97% | **below floor 35%**, proper names 30% | lower floor; taxon vernacular names (Wikidata, GBIF) |
| places | 152 | 94% / 95% | 89% / 92% | 98% | **below floor 40%**, proper names 22% | lower floor; gazetteer (GeoNames) |

## 5. Cutting non-accepted guesses: near neighbours

For every dev prompt, the 1,000 pool strings closest to the prompt by bge-small cosine (1.27M prompt-string pairs),
labelled accepted if the string (normalised) is in that prompt's answer list.

- **Only 1.8% of these near neighbours are accepted** (2.8% of the top 10, 3.1% of ranks 11-50, 1.6% of ranks
  201-1000). Topical closeness alone is a very weak acceptance signal: the top ranks are full of near-synonyms of
  the prompt and related-but-wrong titles. Acceptance also scales with answer-set size (0.7% for prompts with
  fewer than 100 answers, 3.5% for 1,000+).
- What separates accepted from rejected (single-feature AUC; acceptance rate within the band):

| feature | AUC | acceptance by band |
|---|---|---|
| answer of another dev prompt (`in_other`) | **0.71** | 6.2% if yes (17% of neighbours) vs 0.9% if no; in the top 50: 10.3% vs 1.4% |
| page views of the best article | 0.67 | <30/month 0.9%, 30-300 1.4%, 300-3k 2.5%, 3k-30k 5.3%, >30k 12.4% |
| cosine to the prompt | 0.63 | |
| word count (fewer is better) | 0.63 | 1 word 3.6%, 2 words 2.2%, 3 words 1.5%, 4+ words 0.7% |
| title shape | - | contains a digit 0.5% vs 1.9%; contains a comma or colon 0.6% vs 1.9%; "(qualifier)" article 2.4% vs 1.8% |

Reading: among things that look topically right, the accepted ones are the *famous, short, plain* names, and ones
that some other prompt already accepted. A guess that is a 4+-word title, has a digit or a comma/colon, and has under
30 views a month is accepted well under 1% of the time even when it is a top neighbour, so these are the cheap
filters for cutting rejected guesses. They pull directly against deep cuts (which are low-view by definition), so they
belong in a ranker as features, not as hard cuts, except the shape rules (digit, comma/colon, 4+ words), which cost
little.

## What this means

1. The matcher is fine; the floor is not. Rebuilding the pool from all English titles (or with a much lower floor,
   only for groups such as music, places, animals) is the single biggest free gain: +4.5 Krillion points, +3 rare,
   +6 deep cut (answer-weighted).
2. The remaining ~13% of Krillions are spread over four kinds of source, none dominant: entertainment/fandom and
   product data (about a third), Wikidata labels and aliases for technical terms and minor entities, other-language
   Wikipedias for foreign dishes and titles, and taxon vernacular names.
3. Missing rares are a different problem: compositional generic phrases and plain words. A dictionary plus an n-gram
   table of "modifier + the prompt's head noun" would reach them; an encyclopedia never will.
4. Wordplay prompts have high Krillion coverage but poor deep-cut coverage; a full word list filtered by the letter
   rule would cover them almost exhaustively and needs no ranking model.
