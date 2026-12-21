# Fact engine: Wikidata queries for fact prompts

Agent: Opus, 2026-12-21. No language model of any kind: hand-written regexes, a small hand-written data file and
the compact Wikidata table ([wikidata](wikidata.md)). DEV prompts only (`split.json` `dev_folds`, 1,274); the locked
test ids, `data/fresh/` and `data/live/day-15*` are never read. Answers are used only to score the engine's
output. **All numbers are with the table at 68.5% complete** (191 shards, 18.0M items with >= 1 sitelink), unless
marked 46.5% (first 95 shards). The section right below is the later update on the complete v2 table.

## Update: schema v2 table complete, new patterns, closed sets (2026-12-21)

Same rules (no language model, dev prompts only, answers only to score). Table: `table_v2` complete (211 shards,
`progress.json` done), cache `D:\Data\krillion-solved\wikidata\cache\facts_v2\` (per-shard Parquet + `slim\n00211`,
the v1 cache `cache\facts\` is untouched). Peak memory of a full measurement run 3.6 GB; 0.6 s per resolved prompt
(max 6.8 s).

### Before / after (dev, 1,274 prompts)

| run | table | parser | queries | resolved | fact patterns resolved | precision | rare+ recall | model 16 (acc / pts) | engine mid first | engine obscure first | dev-wide gain (obscure) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| before | v1, 263 shards (79%) | old | 194 | 174 | 144 | 0.71 | 0.09 | 0.65 / 42.3 | 0.87 / 50.3 | 0.80 / 56.4 | +1.59 |
| table only | v2 complete | old | 194 | 180 | 150 | 0.71 | 0.11 | 0.65 / 42.3 | 0.85 / 49.1 | 0.79 / 56.3 | +1.65 |
| after | v2 complete | new | **221** | **211** | **180** | 0.72 | 0.14 | 0.64 / 41.9 | 0.87 / 50.9 | 0.79 / 57.9 | **+2.26** |

Precision / recall / 16-try columns are over each run's resolved fact-pattern prompts (not the same prompts across
rows). "dev-wide gain" = sum over resolved fact prompts of (engine points - model points) / 1,274: the points per
average dev round the engine adds if it replaced the model on exactly the prompts it answers (obscure order; mid
order +0.91 -> +0.80 -> +1.28). Split of the gain on the prompts that became resolved:

- **more complete table**: 6 prompts (model 0.50 / 42.5, engine mid 1.00 / 58.3, obscure 1.00 / 76.7);
- **new patterns**: 30 prompts (model 0.63 / 39.7 with 11 empty rounds; engine mid 0.93 / 60.0, obscure 0.83 /
  65.7). No prompt resolved before is lost. Rare+ recall on resolved prompts grows 0.09 -> 0.14 mostly from the
  table.

### New patterns (dev queries / resolved on the complete v2 table)

| sub-pattern (`v2` in the query) | primary pattern | reads | Wikidata | dev q / res | closed |
|---|---|---|---|---|---|
| border | d_relation | "borders X or Y", "shares a (land / maritime) border with X" | P47 both directions | 4 / 4 | yes |
| border_count | b_number | "borders more than five other countries" | number of P47 values that are current countries | 2 / 2 | no |
| drive | d_relation | "drives on the left / right" | first (preferred) P1622 value | 1 / 1 | no |
| coast | d_relation | "with a Mediterranean coastline", "coastline on the Indian Ocean" | P206 (`waters` table) | 2 / 2 | no |
| currency | d_relation | "uses the dollar" | P38 values whose label contains the word | 1 / 1 | no |
| members | d_relation | "a member of the Beatles / Avengers" | P527 of the group + items with P463 = group | 3 / 3 | yes |
| parts | a_location | "a province of Canada", "a state of Germany" | P150 of the place, kept when a P31 class label has the head noun | 1 / 0 | yes |
| office | d_relation | "a US president" (`offices` table) | humans with P39 = the office | 1 / 1 | yes |
| award | d_relation | "a movie that won the Best Picture Oscar", "a Grammy Album of the Year winner" | P166 in the award, its subclasses and instances | 2 / 2 | yes for one award with a class |
| network | d_relation | "an HBO show", "a Disney Channel, Nickelodeon or Cartoon Network show" | P449 (`networks` table) | 5 / 5 | no |
| platform | d_relation | "a Nintendo Wii game" | P400 (`platforms` table) | 1 / 1 | no |
| studio | d_relation | "a Pixar / Studio Ghibli / DreamWorks Animation film" when no person has the name | P272 | 4 / 4 | no |
| participant | d_relation | "an athlete who competed at the 2024 Summer Olympics" (people classes only) | P1344 | 1 / 1 | no |
| demonym | e_origin | demonym outside the hand table + known class | P1549 of a sovereign state | 0 / 0 | no |

Also new on any table: class "landlocked country" (P31 Q123480), number ranges ("with 1-10 million people"),
"within city limits", "current national capital city in X". Turned off after measuring: "a team that played in the
2026 FIFA World Cup" (Wikidata lists national football teams, precision 0.04) and "a former republic of the Soviet
Union" (P150 holds SSR items, the game accepts modern country names, precision 0.12). Still unhandled although
the property exists: hosts of events, "a K-pop group", "a country with a coastline" (bare), sizes of animals (P2043 /
P2048 / P2067 are sparse on taxa and elements' masses are in daltons, which the extractor drops).

P1549 vs the hand demonym table: 61 of 65 agree (sovereign states first), 1 differs (dutch -> Kingdom of the
Netherlands instead of Netherlands), 3 have no P1549 country. The hand table stays first; P1549 is only the fallback.

### Closed or open (`fact_query_info`)

`api.fact_query_info(text)` -> `{pattern, patterns, v2, closed, n_terms, n_base, coverage {property: share of the
class rows that have it}, all_have_property, why, resolved}` (None without a query). A result is **closed** when it
has at most 300 terms and is defined exactly: members of a group, parts of a place, office holders, the neighbours
of a country, a single award with a class, a rank, or a bare class in `closed_classes` (US state, planet, chemical
element, landlocked country, ...). Everything else is open. `fact_candidates` / `fact_filter` / `fact_alternates`
are unchanged (new kinds never give "fail").

How exact the sets are on the complete table (per prompt, macro mean; "inside" = share of the game's answers whose
key is a name of a set member, "accepted" = share of the set's terms that are accepted answers):

| | prompts | median terms | answers inside (min) | all answers inside | set accepted (min) | whole set accepted |
|---|---|---|---|---|---|---|
| closed | 11 | 45 | **0.91** (0.50) | 64% of prompts | **0.89** (0.52) | 36% |
| closed: intrinsic | 9 | 21 | 0.88 (0.50) | 56% | 0.87 (0.52) | 33% |
| closed: closed class | 2 | 49 | 1.00 | 100% | 0.97 (0.94) | 50% |
| open | 200 | 69 | 0.43 (0.00) | 7% | 0.63 (0.00) | 17% |

So a closed set holds ~90% of the accepted answers on average but less than all of them in a third of the prompts
(name variants the table lacks, e.g. a nickname, and lists that go beyond the definition). Culling history candidates
outside a closed set would remove real answers in those prompts; a soft down-weight, not a cull, looks safer. n = 11
is small: decide on the next fresh games.

### Unit and driving-side checks (complete v2 table)

Q253276 = "mile", Q482798 = "yard", Q93318 = "nautical mile" (labels in the table): the extractor's conversions are
right. P1622 values on current countries are Q14565199 "right" (Right (direction), 155 countries) and **Q11920728
"left" (Left (direction), 63 countries, e.g. India, Thailand, New Zealand)**; the item Q13196750 is not used. Countries
that changed sides keep the old value at normal rank (Argentina has "left" too), hence "first value only".

### Rebuild on a newer table (no code change)

    set WD_TABLE_DIR=D:\Data\krillion-solved\wikidata\table_v2
    set FX_CACHE_DIR=D:\Data\krillion-solved\wikidata\cache\facts_v2
    .venv\Scripts\python.exe scripts\facts\fx_index.py build        # v2 columns are cached when the table has them
    .venv\Scripts\python.exe scripts\facts\fx_slim.py build         # ~2 min; meta.json lists the cached properties
    .venv\Scripts\python.exe scripts\facts\measure.py --tag v2full_new
    .venv\Scripts\python.exe scripts\facts\report.py compare v1s263_old v2full_old v2full_new

On a v1 table every v2 pattern returns no result (the property is not in the index), so nothing breaks. The
points6 engine model must be refitted after switching the solver to the v2 cache (see points6-facts.md).

### Still unhandled (fact prompts without a resolved query, complete v2 table)

property: clause 59, property (keyword) 59, property: modifier 32, place: demonym 19 (unknown head noun), place:
name 17, status 12, number (streams, votes, copies) 9, era 5, award 4 (Grand Slam, golf majors, chess and boxing
champions: no single award item), membership 8, event 4. Most are free-text properties not in Wikidata.

## Bottom line (first version, v1 table at 68.5%)

- The parser returns a query for **194 / 1,274 dev prompts (15%)**; 158 resolve against the table (36 fail
  because a named entity or class item is not in the processed 68% yet, or a name is not understood).
  Fact patterns (everything except a bare class): 164 queries, **128 resolved**; the rest are 30 bare-class
  queries (`z_class`, reported separately).
- On the 128 resolved fact prompts, guessing the engine's terms **least popular first** gets something
  accepted in 80% of rounds and **57.1 points per round, against 42.0 (66% accepted) for the current model
  (points5 `hardera`, fold-honest OOF, 16 tries) on the same prompts.** Mid-popularity first: 87% / 50.5;
  most popular first: 96% / 21.4 (almost always a common answer).
- **On the 43 of those prompts where the current model gets nothing accepted**, the engine gets something in
  79% (obscure first, 55.5 points per round) to 95% (popular first, 15.8 points).
- Realistic hybrid (the model's first 6 tries as now, then the engine's terms for tries 7-16): 51.8 points
  per round and 91% accepted (obscure order), against 42.0 / 66% for the model alone.
- The best order depends on the pattern: obscure first for relations and numbers (66 points per round),
  mid-popularity for locations and origins (55 / 49); occupation queries (thousands of people) only work most
  popular first. Choosing the order per pattern (post hoc, on these prompts) gives about 60 points per round.
- Precision is high where the answer set is closed (relations 0.87, numbers 0.82 of returned terms are accepted
  answers, macro); recall of rare + deep cut + Krillion answers is low (0.08) because the game's lists are long
  and the table is partial. That matters little: one accepted rare / deep cut per round is the goal.
- Coverage is the limit: 305 of the 370 "fact" prompts get no query. Most of them are free-text properties
  ("an animal known for camouflage", "a country that drives on the left") that need properties the table does
  not have (see the v2 list) or are not in Wikidata at all.

## Files

| file | what |
|---|---|
| `scripts/facts/fx_index.py` | per-shard compact cache (`ent`, `edge`, `keys` Parquet under `D:\Data\krillion-solved\wikidata\cache\facts\`, 971 MB at 68%) and the loaded index `FX` |
| `scripts/facts/fx_data.json` | hand data: head noun -> class table (overrides for find_class), place / continent / region / demonym maps, sports, leagues, organisations, well-known QIDs |
| `scripts/facts/fx_parse.py` | `parse_fact(text)` -> query or None |
| `scripts/facts/fx_exec.py` | `Engine.run(query)` -> rows, ranks, resolved filters |
| `scripts/facts/api.py` | `fact_candidates`, `fact_filter`, `fact_alternates` |
| `scripts/facts/measure.py`, `report.py`, `ref_outcomes.py`, `smoke.py` | measurement (outputs in `data/experiments/facts/`) |

Re-run against a newer table without code changes:

    .venv\Scripts\python.exe scripts\facts\fx_index.py build        # only new / rewritten shards (~1.3 s each)
    cd scripts\live && ..\..\.venv\Scripts\python.exe ..\facts\ref_outcomes.py   # once; reads oof_hardera.npz
    .venv\Scripts\python.exe scripts\facts\measure.py [--max-shards N]
    .venv\Scripts\python.exe scripts\facts\report.py all s95

## Parser

`parse_fact` takes the THING from `prompt_parser.parse`, maps it to a class through `fx_data.json` `classes`
(P31 classes with the P279 closure; `sub` adds subclasses for "type of" classes such as cheese or dish; `occ`
means humans with that P106 occupation), peels prefixes off the head noun (demonym "French painter",
continent adjective "European country", league "NBA team", creator / franchise "Taylor Swift song",
"Harry Potter character"), then reads the clauses after it. **Anything left unexplained (a relative clause, a
modifier) returns None**; so do spelling / word prompts. The table overrides the `find_class` senses the
wikidata page flagged (city -> city not "big city", song / character -> not "part of a work", person nouns -> Q5).
There is no `find_class` fallback. A head noun outside the table goes, as a last resort, to the kind resolver
(2026-12-21, `fx_parse._thing_kind` + `fx_exec.Engine.kind_qids`): the phrase ("noodle dish", "type of noodle",
"common sports injury" with filler adjectives dropped, "cat or dog breed" as a union, "nut or seed butter" as
"nut butter" + "seed butter") is looked up by label / alias; candidates must be classes (a P279 parent), not taxa,
and an alias match must keep the head noun; exact label first, then the largest class; refused below 15 or above
1,500 rows. Continent / demonym prefixes work with resolved kinds ("Japanese noodle dish"), and "a dish from
Vietnam" after a type-of class is the origin (P495). Tests: `test_fx_kinds.py`.

| pattern | what it reads | Wikidata |
|---|---|---|
| a_location | "in X", "a European country", "capital city of an Asian country" | P17, P131 chain (reverse P131 closure), first P30, P36 for capitals |
| b_number / b_rank | "with more than 10 million people", "bigger than X but smaller than Y, by area", "top 5 in its continent by population" | P1082, P2046, P2044, P8687, P1098; rank within first P30 / first P17 |
| c_time | "founded before 1900", "released in the 1990s", "no longer exists", "defunct", "former" | P571, P577, P569, P570, P576 |
| d_relation | "directed by X", "starring X", "a X song", "recorded by X", "a character from X", "NBA team", "member of the EU", "position in baseball", "where X is an official language" | P57, P161, P175, P50, P86, P1441 / P1080 / P361, P118, P463, P413 values with P641, P37 |
| e_origin / e_occupation | "a Japanese dish", "a French painter" | P495 / P27 / P17; P106 closure |

Named entities resolve by name key, picking the item **most used as a value of the relevant property** (so
"Coldplay" resolves to the band, not a song title), with a short list of well-known QIDs for leagues, sports,
organisations and core countries so that a missing row in the partial table does not block a query.

Executor quirks: continent = first P30 value only (preferred rank first) with Q538 / Q3960 -> Oceania,
Central America / Caribbean -> North America, Americas / Eurasia as unions; an item without P30 takes its first
country's continent; Latin America / Middle East / Scandinavia via a hand list of member countries; "country"
= P31 under Q6256 without P576 (rank prompts use sovereign states); deprecated values are already dropped.

## Coverage (dev, 68.5%)

| category (census) | prompts | query | resolved |
|---|---|---|---|
| fact | 370 | 65 | 57 |
| franchise | 178 | 94 | 66 |
| type | 498 | 35 | 35 (bare class) |
| spelling / sound / association / other | 228 | 0 | 0 |

By primary pattern (resolved / queries): d_relation 74 / 104, a_location 29 / 35, b_number 11 / 13,
e_origin 9 / 10, e_occupation 4 / 6, c_time 1 / 1 (time filters mostly appear as secondary filters),
b_rank 0 / 0 on dev (the motivating rank prompt was a live prompt; the pattern works, see smoke log), z_class 30.

## Precision, recall, 16 tries (resolved prompts, 68.5%)

Points per round = mean of tier points (10 / 15 / 30 / 60 / 85 / 100, 0 for nothing accepted) over prompts.
"acc" = share of rounds with something accepted within 16 distinct guesses.

| pattern | n | median terms | precision | rare+ recall | model acc / pts | popular first | mid first | obscure first | model empty: n, obscure pts |
|---|---|---|---|---|---|---|---|---|---|
| d_relation | 74 | 20 | 0.87 | 0.05 | 0.59 / 38.1 | 0.97 / 22.1 | 0.97 / 51.2 | 0.96 / **66.0** | 30, 67.8 |
| a_location | 29 | 101 | 0.55 | 0.06 | 0.83 / 53.1 | 0.93 / 19.0 | 0.76 / **55.5** | 0.66 / 52.2 | 5, 12.0 |
| b_number | 11 | 63 | 0.82 | 0.15 | 0.73 / 35.9 | 1.00 / 24.1 | 1.00 / 56.8 | 0.91 / **66.8** | 3, 68.3 |
| e_origin | 9 | 167 | 0.30 | 0.18 | 0.67 / 39.4 | 1.00 / 25.6 | 0.67 / **49.4** | 0.22 / 18.9 | 3, 28.3 |
| e_occupation | 4 | 44,946 | 0.03 | 0.67 | 0.75 / 67.5 | 1.00 / 15.0 | 0 / 0 | 0 / 0 | 1, 0 |
| **all fact patterns** | **128** | | 0.72 | 0.08 | **0.66 / 42.0** | 0.96 / 21.4 | 0.87 / 50.5 | 0.80 / **57.1** | 43, 55.5 |
| z_class (bare class) | 30 | 838 | 0.17 | 0.40 | 0.63 / 40.3 | 0.97 / 19.2 | 0.40 / 28.8 | 0.27 / 23.2 | 11, 23.2 |

Tier mix of the accepted engine terms (fact patterns, all accepted terms): common 18%, rare 29%, deep cut 52%,
Krillion 0.7%. Recall by tier (fact patterns): plankton 0.56, schooler 0.45, rare 0.29, deep cut 0.06,
Krillion 0.28.

Bare classes are not worth it on their own (the model already does better); they are useful as the class side
of `fact_filter`.

## Partial table: what a complete table would give

Same 101 fact prompts resolved at both sizes, 46.5% -> 68.5% of the dump: rare+ recall 0.050 -> 0.083
(grows like frac^1.3: about **0.14 at 100%**); obscure-first points 52.4 -> 55.3 (linear extrapolation about
**60 at 100%**), share accepted 0.71 -> 0.76; resolved fact queries 101 -> 128 of 164 (about 160 at 100%, the
rest fail on names the parser misreads). So with the full table expect roughly **+30 fact prompts answered and
about 60 points per round on them**, still against 42 for the current model.

## API and timings (68.5%, this machine, 3 threads)

    fact_candidates(text, max_terms=5000, views=None) -> [(display, key, popularity, rank or None, pattern)]
    fact_filter(text, strings) -> np.ndarray of "pass" | "fail" | "unknown"
    fact_alternates(text) -> per candidate [label, enwiki title, aliases...]

- Load: 17-24 s (per-shard cache, Arrow + numpy). **Peak memory 13-15 GB** at 68%; expect ~20 GB on the full
  table. That is too much to sit beside the solver on this machine: the follow-up should load with a sitelink
  floor of 2 or drop the alias keys (not done here).
- Per prompt: 0.2-5 s for `fact_candidates` (first use of a property builds its reverse index; occupation
  queries are the slowest, 5 s); `fact_filter` of 200 strings 0.5-1 s. Mean 1.0 s, max 7.8 s per prompt in the
  measurement run.
- `fail` is conservative: the string must name a member of the prompt's class and every fact the filter needs
  must be present for it; place filters below country level never produce `fail` (P131 chains are often
  incomplete). Example: top 5 by population in its continent -> a known small country is `fail`, an unknown
  string `unknown`.
- Popularity is sitelinks. The `views` hook takes a {key: pageviews} dict; the measurement does not use it,
  because the project's pageviews exist only for strings that were answers somewhere, which would leak.

## Not handled: the 15 most frequent fact signatures without a resolved query

`prompt_parser` main-clause rule types of the 313 dev "fact" prompts with no resolved query:

| signature | prompts | typical prompt |
|---|---|---|
| property: clause | 65 | "an animal that stings", "a country that drives on the left" |
| property (keyword) | 60 | "a fruit that is red on the inside" |
| property: modifier | 32 | "a green animal" |
| place: demonym | 23 | demonym + head noun outside the class table ("an American pizza chain") |
| place: name | 18 | place name with an unknown head noun or a region ("a state in the American Midwest") |
| status | 12 | "a current or former ..." with unknown class, "living" |
| number (streams, votes, copies, gross) | 11 | "a song with over a billion streams on Spotify" (not in Wikidata) |
| award | 6 | "an athlete with multiple Olympic gold medals" |
| membership + status | 5 | membership with a current / former qualifier the parser did not accept |
| era (named) | 5 | "a member of the British royal family from the past century" |
| place + property | 4 | |
| number: people | 4 | population phrasing the regexes do not match (e.g. ranges "1-10 million people") |
| membership | 4 | |
| property: negated clause | 3 | |
| event | 2 | "a team that played in the 2026 FIFA World Cup" |

Also unresolved: 28 franchise queries whose franchise / creator item is not in the 68% yet (for example the
Beatles item), and works by production company ("a Pixar film", "a Studio Ghibli film") or platform ("a Wii
game"), which the parser refuses because P272 / P400 are not extracted.

## Recommended v2 property list (add only what dev prompts need)

Keep every v1 column. Add:

| property | why (dev prompt patterns) |
|---|---|
| P527 has part | band members, components ("a member of the Beatles") |
| P150 contains administrative unit | states / provinces of a country, complete where P131 chains break |
| P47 shares border with | "a country that borders Greece or Austria" (several dev prompts) |
| P38 currency | "a country that uses the dollar" |
| P1622 driving side | "a country that drives on the left" |
| P206 located in or next to body of water | "a country with a Mediterranean coastline", rivers / lakes by sea |
| P2048 height, P2043 length, P2067 mass | "a mammal smaller than a house cat", buildings / mountains / animals by size |
| P39 position held | presidents, monarchs, "someone serving in a national government" |
| P1344 participant in | "a team that played in the 2026 FIFA World Cup", Olympics |
| P166 award received (already extracted: just use it) | awards and medals |
| P272 production company, P400 platform, P449 original broadcaster | "a Pixar film", "a Wii game", TV by network |
| P264 record label | label-based music prompts |
| P1549 demonym (English) | replaces the hand demonym table |
| P1843 English common names into the key index | animals / plants by common name |

Not worth extracting: streams, ratings, votes, copies sold (not in Wikidata); free-text properties such as
colour of the inside of a fruit or "known for camouflage".

## Could not verify / caveats

- Some class QIDs in `fx_data.json` (for example US state, album, airline, food, board game) are not in the
  processed 68% as rows, so their labels could not be checked against the table; they still work through the
  P31 values of their members, and the next run of `smoke.py` on the full table lists them.
- 128 resolved prompts, 74 of them relations: +-5 points of noise on the per-round means; per-pattern rows with
  n < 15 are anecdotes. The per-pattern best-order choice was made on these prompts.
- Memory (13-15 GB) has not been optimised; reducing it is the first job before wiring into the solver.
- Answer matching is by `norm_key` of label / aliases / enwiki title vs the answer string (plus plural
  variants); the game may accept spellings the table lacks, so precision and recall are lower bounds.
