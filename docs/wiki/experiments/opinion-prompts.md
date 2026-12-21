# Opinion, property and association prompts (what our data says)

Agent: Opus, 2026-12-20. Dev prompts only (1,274). No test ids, no `data/fresh/`, no language models, no downloads.
Code: `scripts/experiments/opinion/` (classify, profile, properties, nested, policy_tiers). Outputs:
`data/experiments/opinion/` (git-ignored).

```
.venv\Scripts\python.exe scripts\experiments\opinion\classify.py       # regex labels -> labels.json
.venv\Scripts\python.exe scripts\experiments\opinion\policy_tiers.py   # points2 final policy per prompt (~1 min)
cd scripts\experiments\opinion
..\..\..\.venv\Scripts\python.exe profile.py      # list shapes, predictability, policy per sub-type
..\..\..\.venv\Scripts\python.exe properties.py   # recurring properties, transfer test, popularity by tier
..\..\..\.venv\Scripts\python.exe nested.py       # overrated/underrated proxy on nested prompt pairs
```

## Bottom line

- **Opinion prompts in the "overrated film" sense do not occur in our data.** 0 of 1,274 dev prompts say
  overrated, underrated, best (other than "Best Picture Oscar"), worst or favourite. The soft prompts that do
  occur are property, association, behaviour and synonym prompts: 163 prompts (12.8%) across sub-types a, c, d
  and e. Another 12 (0.9%) are popularity-threshold prompts (sub-type b).
- **On soft prompts, a "deep cut" is just any accepted answer outside the popular head.** Accepted lists are
  large (median 224 to 565 answers), and 66% to 94% of each list is tier 4. Deep cuts sit at the median of
  their list by page views, and common answers sit at the top. So the problem is getting any long-tail answer
  accepted, not ranking. The points2 policy gets nothing accepted on 50% (a) and 54% (c) of these prompts.
- **History covers soft prompts less well than fact prompts, except sub-type a.** Coverage of rare+ answers
  by other dev prompts' answers: a 66%, f (fact) 57%, c 55%, e 44%, d 25%.
- **Recurring properties are few and small.** Colour (35 prompts), body/health (30), home/household (23),
  kids/school (18) and size (17) lead. Comfort and annoyance occur 0 times. Fear/danger occurs 9 times, and
  only 2 of those are soft prompts.
- **The popularity hypothesis holds where we can test it.** When a narrow "top / classic / more popular"
  class sits inside a broad one, its answers sit at the high-page-view end of the broad list: mean
  percentile 0.70 to 0.98, against 0.42 to 0.50 for answers only in the broad list (5 pairs).
- **Points at stake are modest.** About 47 points per game for a + c + d + e together. Fact-style prompts
  hold about 270. The biggest soft slices are a (~19) and c (~15).

## 1. Sub-types (regex labels, `classify.py`)

First match wins, in the order b, d, c, e, a. A fact-marker override (Pokémon, Olympic, official, species,
breed, ...) and an exclusion list for factual "has / colour" phrasings (flags, logos, "has won", "by area")
send factual prompts back to f.

| sub-type | n | share | archive / unlimited | examples |
|---|---|---|---|---|
| a subjective / perceptual property + class | 72 | 5.7% | 52 / 20 | a gray animal; a classic magic trick; something sold in a tube; a fruit bigger than an apple; an animal known for camouflage |
| b evaluative / popularity-defined works or people | 12 | 0.9% | 12 / 0 | a top-25 anime (by MyAnimeList popularity); a YouTuber with more than 10 million subscribers; a mobile game with over 100 million downloads; a current top 200 website (by Tranco); a video game that has earned over $1 billion |
| c everyday association / situational | 49 | 3.8% | 19 / 30 | something found in a bathroom; a snack people buy at the movie theater; something people put in their coffee; a person you'd see in a courtroom; something at a kids' birthday party |
| d abstract / behavioural | 22 | 1.7% | 12 / 10 | a household chore; a classic prank; a hand gesture; a way people settle a decision by chance; a term of endearment for a loved one |
| e lexical synonym | 20 | 1.6% | 4 / 16 | a word that means cold; another word for the toilet or bathroom; a slang word for money; a word for a crowd or group of people; a word that means scared |
| f fact-style | 1,099 | 86.3% | 765 / 334 | |

**Hand check:** 10 random labels per sub-type (60 in all, `handcheck_sample.txt`), 56/60 correct (93%).
- a: 9/10. "A leafy green" is a class name, not a property.
- b: 10/10.
- c: 9/10. "A platform people use to listen to music" is a class of apps.
- d: 9/10. "Something traditionally expressed as a percentage" is a property.
- e: 10/10.
- f: 9/10. "A sport that involves catching a ball" is a property + class prompt.

Recall on f is therefore about 90%, so the true soft share may be nearer 20%. Most of the misses are
property-of-class prompts phrased as facts (habitat, "a sport played on grass").

## 2. What the accepted lists look like (`profile.json`)

Tier mix is plankton / too clever / schooler / rare / deep / Krillion. "Wiki" is the share of answers whose
string is in the Wikipedia pool. "Named" is a cheap heuristic: 2+ capitalised words, or one word with zipf < 2.5.
It over-counts on d, whose answers are often Title Case phrases. View pct is the mean within-list page-view
percentile (1 = most viewed; ties averaged; unmatched answers count as 0 views).

| sub | median list | tier mix (%) | wiki | single word | named | view pct common / rare / deep / K | deep cuts with any page-view match |
|---|---|---|---|---|---|---|---|
| a | 455 | 0.3 / 0 / 1.2 / 5.5 / 93.0 / 0.1 | 39% | 12% | 38% | 0.83 / 0.73 / 0.48 / 0.66 | 48% |
| b | 347 | 0.4 / 0 / 2.9 / 15.8 / 80.8 / 0.1 | 63% | 37% | 90% | 0.91 / 0.79 / 0.43 / 0.37 | 57% |
| c | 287 | 1.2 / 0 / 4.3 / 16.9 / 77.4 / 0.3 | 52% | 29% | 38% | 0.73 / 0.61 / 0.46 / 0.61 | 51% |
| d | 565 | 0.2 / 0 / 1.4 / 4.8 / 93.6 / 0.0 | 17% | 27% | (67%) | 0.72 / 0.61 / 0.49 / 0.61 | 16% |
| e | 224 | 1.9 / 0 / 6.3 / 25.1 / 66.1 / 0.5 | 55% | 75% | 41% | 0.72 / 0.61 / 0.43 / 0.46 | 47% |
| f | 251 | 0.3 / 0 / 1.2 / 5.1 / 93.3 / 0.1 | 40% | 30% | 73% | 0.80 / 0.71 / 0.48 / 0.55 | 43% |

How to read it:
- Tier tracks popularity on every sub-type: common answers are the most viewed, rare answers next, deep cuts
  sit at the median.
- Krillions are not the least-viewed members. On a, c and d they sit at about the 61st percentile, above deep
  cuts. Only on b (popularity-defined classes) and e are Krillions at the low-view end.
- Most of each list is tier 4, so deep cut = "accepted and not in the popular head".
- d (behaviours) is the hardest to source. Its lists are the largest, only 17% of answers are Wikipedia
  titles, and only 16% of its deep cuts have any page-view match: they are free phrases, not titles.
- e answers are mostly single common words, which is a thesaurus problem.

## 3. Predictability from history

For each prompt: the share of its rare+ (tier >= 3) and deep+ (tier >= 4) answers that are answers, at any
tier, of other dev prompts ("any"), or of its 10 most similar other dev prompts by embedding ("nb10").
Same-text prompts are excluded.

| sub | n | rare+ any | rare+ nb10 | deep+ any | deep+ nb10 | mean nb10 cosine |
|---|---|---|---|---|---|---|
| a | 72 | **66.0%** | 30.7% | 63.7% | 28.8% | 0.78 |
| b | 12 | 59.4% | **46.2%** | 54.7% | 44.2% | 0.73 |
| c | 49 | 55.4% | 24.1% | 51.7% | 21.9% | 0.75 |
| d | 22 | 25.2% | 7.9% | 22.6% | 7.5% | 0.73 |
| e | 20 | 43.8% | 8.4% | 36.4% | 6.4% | 0.77 |
| f (fact) | 1,099 | 56.9% | 31.7% | 54.3% | 29.8% | 0.78 |

Points2 final policy (rules + safe last try), fold-honest, on the 300 eval prompts, 6 tries:

| sub | n | pts / round | nothing accepted | deep+ | rare |
|---|---|---|---|---|---|
| a | 12 | 37.9 | 50.0% | 41.7% | 0% |
| b | 1 | 85.0 | 0% | 100% | 0% |
| c | 13 | 28.8 | 53.8% | 15.4% | 23.1% |
| d | 3 | 13.3 | 33.3% | 0% | 0% |
| e | 2 | 0.0 | 100% | 0% | 0% |
| a + c + d + e | 30 | 29.0 | 53.3% | 23.3% | 10.0% |
| f | 269 | 40.2 | 36.1% | 30.9% | 16.7% |
| all | 300 | 39.2 | 37.7% | 30.3% | 16.0% |

The soft prompts score about 11 points per round below fact prompts. Almost all of the gap is "nothing
accepted". The counts are small (n = 30).

## 4. Recurring properties (`properties.json`)

Prompts whose text matches each property, over all 1,274 dev prompts (soft = labelled a-e):

| property | prompts | soft |
|---|---|---|
| colour | 35 | 16 |
| body / health | 30 | 5 |
| home / household | 23 | 11 |
| kids / childhood / school | 18 | 10 |
| size / weight | 17 | 8 |
| occasion / holiday | 14 | 7 |
| fear / danger | 9 | 2 |
| classic / tradition | 9 | 9 |
| naturally / natural | 9 | 6 |
| popularity / evaluative | 9 | 2 |
| money / luxury | 8 | 3 |
| emotion / feeling | 6 | 6 |
| taste / food quality | 3 | 2 |
| comfort, annoyance / habit, overrated / underrated | 0 | 0 |

**Transfer test for the top three properties.** For a prompt with property X, take the union of the answers
of other X prompts with a different class word ("gray animal" against "something naturally blue", "a shade
of green", "a yellow fruit"). Compare it with the same number of random non-X prompts (30 draws).

| property | prompts | rare+ recall | random control | precision | control |
|---|---|---|---|---|---|
| colour | 35 | 21.6% | 9.8% | 0.89% | 0.14% |
| body / health | 30 | 16.6% | 1.7% | 0.19% | 0.03% |
| home / household | 23 | 7.7% | 2.4% | 0.23% | 0.08% |

Being an answer under one colour prompt is a real signal for another colour prompt: 2.2x recall and 6x
precision. Much of that is the colour word itself recurring (blue animal, naturally blue thing, shade of
blue). Body/health "transfer" is mostly the same domain under different class words (bone, muscle, part), so
it is not a property effect. Home/household is weak. Precision stays below 1% in every case. A property
table would need per-item scores, not just membership in another property list.

## 5. Overrated / underrated check

**Direct test: not possible.** No dev prompt is an overrated or underrated prompt, so nothing on disk can say
where such answers sit.

**Proxy test: 5 nested pairs** (`nested.json`). A narrow class defined by popularity, canon or a threshold
sits inside a broad class. Columns: mean page-view percentile within the broad list for answers that are also
in the narrow list, against answers only in the broad list, and the share of each that is common (tier 0-2)
in the broad list.

| narrow / broad | narrow n | overlap | pct in narrow | pct broad-only | common in / only |
|---|---|---|---|---|---|
| top-25 anime (MAL popularity) / any anime on MAL | 26 | 20 | 0.98 | 0.50 | 60% / 0.1% |
| YouTuber > 100M / > 10M subscribers | 17 | 17 | 0.84 | 0.50 | 29% / 2.7% |
| > 100M / > 10M Instagram followers | 34 | 34 | 0.92 | 0.49 | 74% / 3.8% |
| language > 50M / > 10M speakers | 37 | 35 | 0.70 | 0.42 | 51% / 4.5% |
| classic French dish / French or British food | 65 | 57 | 0.86 | 0.49 | 25% / 0.9% |

"Popular / classic / top" answers are the high-page-view end of their class, and in the broad prompt they
are mostly the common tiers. Within the narrow lists, deep cuts and Krillions are again the lower-viewed
members: for example, classic French dish deep 0.38 / Krillion 0.36, and top-25 anime deep 0.33 / Krillion
0.17.

This supports the user's direction: an "overrated" answer should come from the popular head of a class, and
the deep-cut slot within it is the less-viewed part of that head. "Underrated" is untestable here. But the
game's tiering would still reward the less-viewed members, which page views can rank.

This rests on 5 pairs (1 canonical, 4 thresholds). Some "classic" lists are not narrow: classic magic trick
has 869 answers and classic prank 292. So "classic" in the game's lists is often loose.

## 6. Conclusion: what could solve each sub-type, and points at stake

Points at stake per 7-round game = share x 7 x (85 - current points per round). Current is the sub-type's
points2 score where n >= 10, else the pooled soft score (29.0), or the fact score (40.2) for b.

| sub | best route | why | at stake / game |
|---|---|---|---|
| a property + class | (ii) property-score table over a known class, plus (i) history | best history coverage (66%); colour transfers 2.2x; many are KB-like (colour, size, horns, hibernates) | ~18.6 |
| b popularity-defined | (iii) rating / popularity data; page views already work | narrow list = top of broad list by views (pct 0.84-0.98); best neighbour coverage (46%) | ~3.0 (rare: 12 prompts, all archive) |
| c everyday association | (ii) a thing-in-place / thing-for-purpose table (a non-LM commonsense KB) + history | 55% any-history but only 24% from neighbours; 54% nothing accepted | ~15.1 |
| d abstract / behavioural | (iv) nothing obvious | 25% history, 17% Wikipedia titles, 16% of deep cuts have any page-view match, largest lists (free phrases) | ~6.8 |
| e lexical synonym | really a KB problem (thesaurus / WordNet-style synsets), not opinion | single common words; history weak (44% / 8%) | ~6.2 |
| a + c + d + e | | 12.8% of dev prompts | ~47 |
| f fact-style | rule engines / KBs | 86% of dev prompts | ~271 |

Recommendations:
- Do not build overrated/underrated or review-ratio data yet: no dev prompt needs it.
- The soft-prompt lever is acceptance on c and a: a things-in-places / things-for-purpose table and a colour
  / size property table over known classes, both ranked by page views.
- Page views stay the tier dial: common = top of the class, deep = the middle.
- Synonym prompts (e) move to the fact pipeline via a thesaurus.
