# Spelling-and-sound rule engine (word rules)

Agent: Opus, 2026-12-20. No language model anywhere: regex parsing, exact string checkers, the CMU
Pronouncing Dictionary for sound rules, and points2's tier model for ordering. Code:
`scripts/experiments/wordrules/`; outputs `data/experiments/wordrules/` (git-ignored). The live solver is unchanged.

```
.venv\Scripts\python.exe scripts\experiments\wordrules\test_rules.py   # parser / checker checks
.venv\Scripts\python.exe scripts\experiments\wordrules\analyse.py      # how literally the game applies each rule
.venv\Scripts\python.exe scripts\experiments\wordrules\evaluate.py     # fold-honest play, ~9 min, CPU only
.venv\Scripts\python.exe scripts\experiments\wordrules\variants.py     # bin prior for unseen strings, seconds
.venv\Scripts\python.exe scripts\experiments\wordrules\report.py data\experiments\wordrules\eval2.json
```

## Module

- `rules.py`: `parse_rules(text) -> list[Rule]`, `satisfies(term, rule) -> bool`, `satisfies_all`, `LITERAL`
  (kinds that may filter candidates hard). `phon.py`: CMU lookups (syllables, rhymes, final sound, silent letters).
- `candidates.py`: `split_rules(rules) -> (hard, soft)`, `WordList` (ENABLE), `WikiSource` (Wikipedia pool),
  `gather(...)` (rule-passing wiki titles and words), `unknown_features(...)` (points_features columns for strings
  history never saw), `SOFT_FACTOR = 0.1`.
- `foldhist.py`: fold-honest history (candidates and features without the evaluated fold). `evaluate.py`,
  `variants.py`, `report.py`: evaluation.

Rule kinds: `start` (letter, string, `-suffix`, vowel / consonant, "A or C" lists), `end`, `contain` (letter or
string), `contain_all` ("both A and G"), `exclude` ("without the letter A"), `start_word` ("starts with the word
Los, Las ..."), `contain_word` ("with the word City in its name"), `length` (==, >=, <=; "8 or more", "6 or
fewer", "exactly four", "5 letters", "five-letter"), `one_word`, `position` ("second letter is O"), `anagram`
("spell with the letters in ..."), `palindrome`, `one_vowel`, `double`, `alliteration`, `syllables`, `rhyme_with`,
`rhyme_pair`, `end_sound` ("ends in an ee sound"), `silent` ("a silent B"), `silent_start` ("starts with a silent
K"). Examples in parentheses (`like 'murder' for crows`) are removed before parsing; "symbol is one letter"
is not a length rule on the answer. `double`, `alliteration` and `rhyme_with` do not occur on dev (parsed and
unit-tested only).

## 1. Which dev prompts carry a rule, and how literally the game applies it

105 of the 1,274 dev prompts (8.2%; 105 distinct texts; 58 archive, 47 unlimited) carry at least one rule,
against 84 for `points2_rules.py`. No keyword prompt was missed except true non-rules ("a flag contains both red
and white", "a letter of the Greek alphabet", "symbol is one letter"). Share of the accepted answers that pass
the parsed rule (all answers / deep-cut-or-better answers), after fixing the checker semantics:

| kind | prompts | accepted answers | pass | deep+ pass | hard filter? |
|---|---|---|---|---|---|
| start | 38 | 94,423 | 100.0% | 100.0% | yes |
| contain | 28 | 24,922 | 100.0% | 100.0% | yes |
| end | 14 | 23,732 | 100.0% | 100.0% | yes |
| length | 8 | 88,912 | 100.0% | 100.0% | yes |
| one_word | 6 | 84,417 | 100.0% | 100.0% | yes |
| syllables | 3 | 195 | 96.4% | 90.9% | no (x0.1) |
| exclude | 2 | 9,405 | 100% | 100% | yes |
| silent | 2 | 2,526 | 87.7% | 86.9% | letter present: yes; silence: x0.1 |
| silent_start | 1 | 302 | 99.7% | 100% | yes |
| end_sound, rhyme_pair | 1 each | 18 / 896 | 88.9% / 83.3% | 66.7% / 83.3% | no (x0.1) |
| palindrome, one_vowel, contain_word, anagram, start_word, position, contain_all | 1 each | 24-11,507 | 100% | 100% | yes |

What this says about the game (and the semantics now in `satisfies`):
- **Spelling rules are applied exactly.** Every accepted answer of every start / end / contain / length /
  exclude / position / anagram / palindrome prompt passes once the checker matches the game's normalisation:
  accents folded, including letters NFKD does not split (a Vietnamese city starting with "Đ" counts for D);
  parenthetical qualifiers ignored ("Thai (cat)" is one word); letters only (spaces, hyphens, digits do not count
  for length or position).
- **A leading "The" is optional:** "The Hague" was accepted for a capital starting with T, and also passes for H;
  "The Rock" counts as starting with the word "The". Both readings are now accepted.
- **"Ends with" may match any word** (a few accepted answers end the rule on an inner word: 99.99% whole-string
  only, 100% any-word). "Contains" across a word break vs within one word made no difference on dev (100% both).
- **Sound rules are lenient or loosely judged.** Syllable counts follow casual speech ("Romania" as 3 passes only
  with the glide merge we added; "Haiti" accepted as 3); "ee"-sound endings accept "Sierra Leone" and "Zimbabwe";
  "silent B / W" lists include compounds of words where CMU has no entry. These stay soft (score x0.1, never
  removed), except the spelling core (a "silent B" word must contain a B).
- `points2_rules.py`'s parser misses 21 of these prompts (two-letter starts like "Ch", lengths with "or more",
  "without the letter", syllables, palindromes, silent letters, positions, anagrams).

## 2. Word lists (downloads)

| file | source | size | licence (as stated by the source) |
|---|---|---|---|
| `D:\Data\krillion-solved\wordlists\cmudict\cmudict.dict` (+ `LICENSE`) | https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict (official cmusphinx/cmudict repository) | 3,618,488 bytes, 135,166 entries | BSD-style licence, "Copyright (C) 1993-2015 Carnegie Mellon University" (LICENSE file, fetched alongside) |
| ENABLE, reused: `D:\Data\krillion-solved\pool\wikis\enable\enable1.txt` | https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt (already fetched by the wikis agent; not downloaded again) | 1,743,363 bytes, 172,823 words | public domain (per that repository) |

Both are parsed as plain text only (regex line parsing, nothing executed). Frequency signal: the `wordfreq`
package is already installed (its Zipf values are the project's `zipf` column), plus Wikipedia page views from the
pool; no frequency list was downloaded. A separate list would add little: wordfreq already covers it.

## 3. Candidates for rule prompts

Union of (a) history candidates built as points2 builds them, (b) Wikipedia pool titles (top 100,000 by cosine
to the prompt, then filtered, first 3,000 kept), (c) ENABLE words passing the rules (up to 5,000, by cosine of
the word's Wikipedia title if it has one, then Zipf). Hard rules (`LITERAL`, plus the spelling core of soft
rules) remove failing strings; soft rules multiply P by 0.1. Strings history never saw get the
points_features layout with only cosine, Zipf, page views, length and word count filled (`unknown_features`),
and are scored by the same fold tier model; within-set rank columns are recomputed on the merged set.

## 4. Fold-honest evaluation (105 dev prompts with a rule)

Protocol: for a prompt in dev fold f, history = dev prompts of the other folds minus prompts with identical text
(test prompts never used): neighbours, the 20,000-norm embedding pool, norm counts and tier counts are all
recomputed on that history (`foldhist.py`). Candidates are capped at 10,000 by the live solver's label-free
pre-score (points2 uses the acceptance model there, which saw labels of 700 dev prompts). Tier model: points2's
fold model `multi5_f<f>` (fitted without fold f). The prompt's answers are used only to score play. 6 tries =
5-step DP plus the safe last try, as points2 final. Points per round; tier shares at 6 tries; d6 = paired
difference vs points2 on the same prompts (95% interval):

| order | 1 try | 3 tries | 6 tries | x7 (6) | none | deep+ | rare | common | d6 vs points2 |
|---|---|---|---|---|---|---|---|---|---|
| points2 (history, old rule parser x0.02) | 42.0 | 57.7 | 61.7 | 432 | 15% | 51% | 24% | 10% | - |
| hist+rules (new rules, hard filter before the cap) | 44.0 | 66.9 | 70.4 | 493 | 3% | 59% | 26% | 12% | +8.7 (+-6.3) |
| **hist+rules deep-first** (DP value 0/0/0/85/100 per group, safe last try) | **57.0** | **67.1** | **74.6** | **522** | 4% | **73%** | 14% | 9% | **+12.9 (+-7.0)** |
| union+rules (history + wiki + words) | 43.4 | 66.5 | 69.0 | 483 | 4% | 58% | 25% | 13% | +7.3 (+-6.4) |
| union+rules deep-first | 56.2 | 66.1 | 74.6 | 522 | 5% | 73% | 14% | 8% | +13.0 (+-6.8) |
| union+rules deep-only (no safe last try) | 56.2 | 66.1 | 73.1 | 512 | 11% | 75% | 10% | 3% | +11.4 (+-7.4) |
| union, extra strings scored by a fold-fitted bin prior | 42.0 | 60.0 | 62.9 | 440 | 11% | 51% | 25% | 12% | +1.2 (+-7.6) |
| same, deep-first | 42.0 | 48.5 | 60.0 | 420 | 16% | 54% | 20% | 10% | -1.7 (+-8.0) |
| hist deep-first, last try = best-prior extra string | 57.0 | 64.1 | 73.1 | 512 | 10% | 74% | 11% | 5% | +11.4 (+-7.2) |
| extra strings only: tier model order | 6.9 | 14.8 | 22.2 | 155 | 68% | 15% | 14% | 3% | |
| extra strings only: rarest first (Zipf, then views) | 2.2 | 9.0 | 17.4 | 122 | 78% | 17% | 5% | 0% | |
| extra strings only: mid frequency first (Zipf near 2.5) | 4.7 | 10.3 | 16.7 | 117 | 75% | 10% | 13% | 2% | |
| extra strings only: most frequent first | 3.3 | 4.4 | 6.4 | 45 | 78% | 4% | 2% | 16% | |

By rule kind at 6 tries (prompts can have two kinds; small n, read as direction only):

| kind | n | points2 | hist+rules | union+rules | union deep-first | none p2 -> union | deep+ p2 -> union |
|---|---|---|---|---|---|---|---|
| start | 38 | 62.0 | 72.1 | 72.1 | 75.0 | 13% -> 5% | 47% -> 66% |
| contain | 28 | 79.1 | 76.2 | 73.2 | 80.5 | 0% -> 0% | 79% -> 64% |
| end | 14 | 66.1 | 60.0 | 55.7 | 57.9 | 7% -> 7% | 50% -> 21% |
| length | 8 | 50.6 | 59.4 | 59.4 | 82.5 | 25% -> 0% | 38% -> 38% |
| one_word | 6 | 56.7 | 66.7 | 66.7 | 70.8 | 33% -> 17% | 67% -> 67% |
| syllables | 3 | 48.3 | 76.7 | 76.7 | 90.0 | 33% -> 0% | 33% -> 67% |
| prompts with only the 12 rarer kinds | 13 | 33.1 | 74.6 | 74.6 | 76.2 | 46% -> 0% | |

Where strings outside the history candidates land (all 105 prompts, ~5,100 extra strings per prompt): acceptance
is 1.5-3.6% per string for Wikipedia titles and 2-3.8% for ENABLE words, nearly flat in frequency. When accepted,
never-seen strings are almost always **deep cuts** (Wikipedia, Zipf 0: 97% deep; ENABLE, Zipf below 1.5: 83% deep,
17% rare) and **almost never Krillions** (23 of 14,782 accepted extra strings, 0.2%); frequent ENABLE words land common
(Zipf >= 4.5: 80% common, 3.5-4.5: 53% common). So rarer is better for the tier you land, but the hit rate per
guess is only ~3%, which is why no order of extra strings alone comes near history (17-22 points vs 70).

### Reading

- **What helped.** The broader parser with hard filtering (+8.7 at 6 tries, nothing accepted 15% -> 3%), and
  above all the deep-first DP: same candidates, value 0 for a common acceptance, safe last try kept. It lands a
  deep cut or better in 73% of rule rounds (points2 51%), 57 points at 1 try (42), 74.6 at 6 tries: on rule
  rounds that is **522 per 7 rounds**, above the 500 target. The gain is spread over kinds with few prompts;
  `start` (38 prompts) goes 62 -> 75. On points2's own non-rule rounds deep-first is untested here.
- **What did not.** Wikipedia titles and ENABLE words add nothing measurable on top of history (69.0 vs 70.4;
  73.2 vs 76.2 on contain prompts) although the union holds about 5x more accepted strings (683 vs 123 per prompt):
  each extra string is accepted only ~3% of the time, the tier model over-rates some of them (high cosine and
  page views look like strong history candidates), and a fold-fitted bin prior (source x Zipf bin x cosine
  quartile) under-rates them so much that it mostly replaces good history candidates with nothing (62.9).
  Obscurity orders inside the extra set: rarest-first lands more deep cuts (17%) but the tier model order scores
  more points (22.2); mid-frequency and frequent-first are worse. `end` prompts got worse with the new semantics
  (66 -> 60 -> 56, n = 14, inside noise); the any-word end reading admits multi-word history strings that the
  old checker would have down-weighted.
- **Krillion.** Rounds ending in a Krillion (of 105): points2 7, hist+rules 10, hist+rules deep-first 13, union
  deep-first 14. Never-seen strings are Krillions only 0.2% of the times they are accepted.

Caveats: 105 prompts, per-kind numbers are 1-38 prompts. The fold models were trained on features that used full
leave-one-out history (other folds' features saw fold f's tiers in their counts), a weak second-order leak shared
with points2's own evaluation. The deep-first utility and the 0.1 soft factor were chosen before running;
the bin-prior variants were added after seeing the first run (they did not help). Matching to the hidden list is
casefold alphanumeric equality (as points2_gen); the game may accept spellings we count as rejected.

## Files

Code: `scripts/experiments/wordrules/rules.py`, `phon.py`, `candidates.py`, `foldhist.py`, `analyse.py`,
`evaluate.py`, `variants.py`, `report.py`, `test_rules.py`. Data (git-ignored): `data/experiments/wordrules/`
`analyse.json`, `eval.json` (per-prompt outcomes), `eval2.json` (+ prior variants), `eval2_summary.json`,
`report.md`, `arrays/<id>.npz` (model outputs, tier ints, no strings), `eval.log`; `eval_run1.json` /
`report_run1.md` are the first identical run. Word lists: see section 2.

Next steps: use `hist+rules deep-first` for rule prompts in a live policy (import `rules.parse_rules`,
`candidates.split_rules`, filter, DP with value 0/0/0/85/100 plus the safe last try); test deep-first on all
prompts with the points2 evaluation set; for word-list sources, a relevance signal better than title cosine
(e.g. Wiktionary category membership from the wikis dumps) is what would make the 5x larger accepted pool usable.
