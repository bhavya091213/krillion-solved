# Prompt types: THING + RULES census of the dev prompts

Agent: Opus, 2026-12-20. No language model, no embeddings: hand-written regexes and small word lists only.
Dev prompts only (1,274); locked test ids untouched. Answers and tiers are used only for the statistics below,
never as parser input.

## The parser

`scripts/experiments/prompt_types/prompt_parser.py` exposes `parse(text) -> dict` with:

- `thing`: the head noun phrase ("country", "type of cheese", "Star Wars character", "herb or spice");
- `rules`: a list of `{"type", "arg", ...}` (extra keys: `cmp` for counts, `what` for number units, `how` for
  demonym / clause, `scope` = `main` or `paren` for rules found inside a parenthetical clarification);
- `category`: one primary category; `groups`; `executable` (at least one rule that code can check against a table,
  a word list or a pronunciation dictionary).

Helpers: `pp_spelling.py` (letter and sound patterns), `pp_facts.py` (fact, franchise, association, opinion,
lexical), `pp_lexicon.py` (word lists). Runner `run_parse.py` writes `data/experiments/prompt_types/parsed.jsonl`.

Rule types: spelling (`starts_with`, `ends_with`, `contains` with `a|b` alternatives and `a&b` conjunctions,
`not_contains`, `letter_count` with `cmp`, `word_count`, `name_contains` ("with a colour in its name"),
`starts_with_word`, `letters_from` (spell with the letters of "krillion"), `silent_letter`, `palindrome`,
`vowel_count`, `double_letter`, `same_letter`); sound (`rhymes_with`, `syllable_count`, `sound`); `franchise`,
`creator` (artist / author / director / cast); facts (`place`, `era`, `status` (current / former / living...),
`number` (with unit: followers, streams, people, votes, $...), `award`, `membership` (EU, leagues, Hall of Fame...),
`event` (Olympics, World Cup, Super Bowl...), `language`, `popularity`, `property` (colour, comparison, ability,
or a free-text relative clause)); `association`; `opinion`; `lexical`; `domain` ("a chess term"); qualifiers from
parentheses (`example`, `exclude`, `include`, `source`).

Category priority (first present wins): spelling > sound > franchise > opinion > lexical (reported as **other**)
> fact > association > type. Parenthetical rules do not set the category (except spelling / sound).

Example: "Name a country with both a G and an A in its name" -> thing `country`, rules `contains g&a`, spelling.
"Name a song released in 2025 or 2026 with over 10 million Spotify streams" -> era 2025, era 2026, status
released, number "over 10 million" (streams), fact.

### Accuracy (hand check)

Random 100 dev prompts (seed 2027), judged by hand: category right on **96/100**, full parse (category and every
key rule right, no wrong rule that matters) on **93/100**. Errors: a "franchise" from "moves on 2 feet", a missed
"6 or fewer letters", "a term from Krillion" read as a place, "Age of Exploration" as place instead of era,
"US$100/kg" read as a place, a truncated cast name ("Dwayne 'The Rock' Johnson" -> "Dwayne"), "prized for its
wool" as a domain. The first five were fixed afterwards; a fresh 40 (seed 99) after the fixes: category right on
38/40 ("a toy kids build with" and "a way to prepare eggs" land in fact instead of association / type).
Known soft spots: the place reference in comparisons ("larger than the UK" gives place=UK), multi-word names
broken by "and" (lists are split on commas and "or" only), and the type / fact / association borders for
free-text relative clauses, which are judgement calls anyway.

## Census (1,274 dev prompts)

| category | prompts | share | with an executable rule |
|---|---|---|---|
| type only | 498 | 39.1% | 1% |
| fact constraint | 370 | 29.0% | 56% |
| franchise / work | 178 | 14.0% | 100% |
| spelling | 110 | 8.6% | 100% |
| association | 81 | 6.4% | 0% |
| other (lexical: synonyms, "a word for", borrowed words, nicknames) | 33 | 2.6% | 21% |
| sound | 4 | 0.3% | 100% |
| opinion / taste | 0 | 0% | - |

40.1% of dev prompts carry at least one executable rule (the old `points2_rules.py` fired on 6.6%). The 39% that are
type only are executable in a different sense: one class lookup (Wikidata P31 / P279 or a list page), no filter.
Opinion is absent: the three prompts with an opinion word were "won the Best Picture Oscar" (an award name, now
excluded) and two "a word that means delicious / beautiful" (lexical). Krillion prompts are factual.

Type only splits into 367 bare classes ("a dog breed", "a type of cheese"), 82 domain vocabularies ("a chess term",
"a position in soccer", "a bone in the human body") and the rest carrying only parenthetical qualifiers
("(tagged Comedy on IMDb, 1,000+ votes)", "(brands don't count)").

### Rule types (prompts with at least one)

property 194, franchise 119, place 115, association 105, domain 92, lexical 70, creator 59, number 57, exclude 56,
example 47, include 44, starts_with 38, contains 38, status 33, membership 28, award 17, era 15, ends_with 14,
language 9, popularity 9, source 8, letter_count 8, event 7, word_count 6, syllable_count 3, name_contains 3,
silent_letter 3, sound 3, not_contains 2, palindrome / vowel_count / letters_from / starts_with_word /
rhymes_with 1 each.

### Facts asked for most (prompts with the fact in the main clause)

| fact | prompts | Wikidata to extract |
|---|---|---|
| property | 194 (clause 78, keyword 69, modifier 33, colour 27) | mixed: P462 colour, P2067 mass, P2048 height, P2043 length, diet / habitat, borders (P47), currency (P38), flag (P163); many free-text clauses are not in Wikidata |
| place | 115 (many as demonyms: "a Mexican dish", "a US state") | P17 country, P131 located in, P30 continent, P495 country of origin, P2012 cuisine |
| number | 53 (people / population, followers / subscribers, streams, votes / rating, gross, speakers, flag colours) | P1082 population, P8687 social media followers, P2142 box office, P1098 speakers; ratings and streams are not in Wikidata (IMDb / Spotify) |
| status | 33 (current / former / living / released / still operating) | P576 dissolved, P582 end time, P570 date of death, P577 publication date |
| membership | 28 (EU, leagues, Hall of Fame, S&P 500, Soviet Union) | P463 member of, P54 member of sports team, P118 league, P361 part of |
| award | 15 | P166 award received, P1346 winner |
| era | 14 (years, decades, centuries, named eras) | P577 publication date, P571 inception, P580 / P582 |
| language / popularity / event | 9 / 9 / 7 | P37 official language, P1344 participant in, sitelink count as popularity |

## Joined with current performance (points2, fold-honest, 300 eval prompts)

Final points2 policy (rules + safe last try at 6+ tries), re-run per prompt by `dump_points2.py`
(reproduces the wiki's 39.2 points per round at 6 tries). Coverage: deep-cut and Krillion answers matched in the
Wikipedia pool (levels 1-3 of `data/experiments/coverage/levels.jsonl`) / in any English Wikipedia title (1-4).

| category | prompts | eval n | pts at 1 try | pts at 6 tries | nothing accepted | deep cut or better | median answers | deep cuts in pool / en | Krillions in pool / en |
|---|---|---|---|---|---|---|---|---|---|
| type only | 498 | 117 | 15.9 | 33.6 | 39% | 23% | 256 | 33% / 37% | 81% / 85% |
| fact | 370 | 86 | 16.3 | 45.8 | 31% | 37% | 288 | 47% / 53% | 88% / 91% |
| franchise | 178 | 44 | 15.6 | 30.7 | 52% | 27% | 188 | 45% / 50% | 75% / 83% |
| spelling | 110 | 28 | 48.4 | 69.3 | 11% | 61% | 466 | 30% / 39% | 87% / 91% |
| association | 81 | 20 | 9.2 | 27.5 | 50% | 15% | 337 | 42% / 46% | 78% / 79% |
| other (lexical) | 33 | **3** | 0.0 | 0.0 | 100% | 0% | 289 | 39% / 44% | 57% / 70% |
| sound | 4 | **2** | 0.0 | 30.0 | 50% | 0% | 70 | 52% / 63% | 100% / 100% |

Other and sound have too few evaluated prompts (3 and 2) for their performance numbers to mean anything; the
others are 20-117 prompts each, so roughly +-8 points of noise.

Sub-groups worth knowing (6 tries): franchise **creator** prompts ("a Taylor Swift song", "a movie starring Tom
Hanks"; 59 prompts, 17 evaluated) score **12.4** with 76% nothing accepted, against 42.2 for other franchise
prompts; type-only **domain vocabularies** ("a chess term"; 82, 19 evaluated) score 19.5 with 58% nothing
accepted; bare classes 35.3; facts with a place 41.0 (25 evaluated), with a number 51.1 (9).
Spelling is already near the 71 pace (69.3) because the points2 rule check covers most of it.

## Build order: points lost against a 71-per-round pace x share of prompts

| rank | category | (71 - pts6) x share | what to build |
|---|---|---|---|
| 1 | type only | 14.6 | class tables from Wikidata (P31 / P279 subclass closure) and list pages, ranked by obscurity; a domain-glossary table for "X term" prompts (19.5 points now) |
| 2 | fact | 7.3 | the class tables above plus the facts in the table above, as filters: place, number (population, followers), status, membership |
| 3 | franchise | 5.6 | first the 59 creator prompts (12.4 points, 76% blank): discography / filmography tables (P175 performer, P161 cast member, P57 director, P50 author); then character and work-in-franchise tables (P1080 from narrative universe, P1441 present in work) |
| 4 | association | 2.8 | no table source; needs a curated "found in / used for" relation list (for example ConceptNet, which is not a language model) |
| 5 | other (lexical) | 1.8 (on 3 eval prompts) | WordNet synonyms / hypernyms, Wiktionary etymology categories |
| 6 | spelling, sound | 0.1 each | done for spelling; a pronunciation dictionary (CMUdict) for syllables and rhymes |

The losses add up to the overall gap (71 - 39.2 = 31.8; 32.3 here because "other" uses the overall mean
only where no prompt was evaluated). Type only and fact together are 68% of prompts and two thirds of the gap, and
both need the same thing: a class membership table with obscurity, then fact columns on it.

## Files

Code: `scripts/experiments/prompt_types/` (`prompt_parser.py`, `pp_spelling.py`, `pp_facts.py`, `pp_lexicon.py`,
`run_parse.py`, `dump_points2.py`, `census.py`). Outputs (git-ignored): `data/experiments/prompt_types/`
(`parsed.jsonl`, `points2_per_prompt.jsonl`, `census.json`, `hand_sample.txt`, `dump.log`).

    .venv/Scripts/python.exe scripts/experiments/prompt_types/run_parse.py [--show CATEGORY|all] [--sample N --seed S]
    cd scripts/live && ../../.venv/Scripts/python.exe ../experiments/prompt_types/dump_points2.py
    .venv/Scripts/python.exe scripts/experiments/prompt_types/census.py
