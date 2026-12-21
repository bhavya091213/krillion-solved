# Wikipedia lists and categories as a no-LLM answer source

**Question.** The no-LLM solver (points2, `score-policy.md`) can only guess strings seen in past prompts. Can
Wikipedia's own structure (list articles and categories, found with plain string rules) give it the world
knowledge a chat model has, without any language model?

**Short answer: not with this route.** On the 100 benchmark prompts of `generate.md`, the Wikipedia candidates
re-ordered by the points2 tier model score **36.5** points per round at 6 tries, below history-only candidates
(41.4). Their union with history scores **41.5**, the same as history alone. A relevant list or category was
found for about half the prompts, and the Krillion was among the collected items for 21% of prompts.

## Method (`scripts/experiments/wikilists/`)

No answers or tiers are used to collect or rank candidates. Truth is used only by the scorers.

1. **Queries** (`queries.py`). The prompt text loses "Name a/an/the ...", parentheses and end punctuation. The
   head noun phrase is cut before the first qualifier word ("that", "with", "from", "by", ...). Variants are the
   plural phrase, the plural head, and a "swap" form ("characters from X" -> "X characters"), which follows
   Wikipedia's list naming.
2. **Sources** (`sources.py`). Two or three `list=search` calls per prompt: `list of <plural phrase>` in
   namespace 0, plus the plural phrase and the swap or head in namespaces 0 and 14 together. List articles
   ("List(s) of ...", "... filmography/discography/bibliography") and categories get a title relevance score:
   the share of prompt tokens covered, with the head weighted. The score drops to 0.4x when the head noun is
   missing. Sources below 0.3 are dropped. The run keeps the best 4 lists and 2 categories. For each category it
   reads up to 500 members, its 2 best subcategories, and up to 3 list articles found inside it. A "Lists of"
   page is followed to its 3 best "List of" links. Items come from list wikitext: one per bullet line, and one
   per table row. In a table, the item is the column whose header matches the head noun, otherwise the first
   linked cell. Category members are taken as page titles. Qualifiers like "(film)" and accents are removed.
3. **Ranking** (`rank.py`). Score = the sum over distinct sources of the source's weight. The weight is title
   relevance times a list-position decay, x0.8 for a list reached through a category, x0.6 for a subcategory.
   To that is added 0.15 x log10(1 + monthly page views), taken from the local November-2026 page-view table
   (`D:\Data\krillion-solved\pool\wiki\en_titles.tsv`, built for `wiki-pool.md`). **Cap: 300 candidates per
   prompt.** Arms: `out_wikilists` (with views) and `out_wikilists_noviews`.
4. **Client.** Public MediaWiki API on en.wikipedia.org, read-only, generic User-Agent with no contact
   details, and every reply cached under `D:\Data\krillion-solved\wikilists\cache\`. **Wikimedia limits clients
   without contact details in the User-Agent to 10 requests per minute.** Contact details raise the limit to
   200 per minute. The run therefore spaced calls 6.2 s apart. A full collection from an empty cache takes
   about 45 min. No dump files were downloaded.
5. **Scoring.** `scripts/experiments/generate/score.py` (arm order), then `scripts/live/points2_gen.py` for the
   fold-honest tier-model re-ordering and the union with history candidates. `points2_gen.py` fails on empty
   candidate lists, so it ran on `out_wikilists_ne`, the 70 prompts with at least one candidate. `combine.py`
   then puts the other 30 back: 0 points for the Wikipedia-only orders, and the history-only result for the
   union.

## Results (100 prompts, groups by accepted-answer count)

Coverage. "Code-side found" means a list or category with relevance >= 0.5 was chosen. "Truth-side found"
means some chosen source contributed at least 3 accepted answers. "Pool" is everything collected, before the
cap.

| group | n | code-side found | truth-side found | pool size | pool accepted | Krillion in pool | arm accepted (cap 300) | Krillion in arm |
|---|---|---|---|---|---|---|---|---|
| all | 100 | 65% | 53% | 397 | 10.9% | 21% | 13.3% | 17% |
| under 100 | 33 | 73% | 55% | 379 | 4.6% | 36% | 6.3% | 33% |
| 100-999 | 34 | 65% | 53% | 386 | 12.3% | 18% | 14.9% | 15% |
| 1,000+ | 33 | 58% | 52% | 427 | 15.6% | 9% | 18.6% | 3% |

Points per round (1 / 3 / 6 tries):

| order | all | under 100 | 100-999 | 1,000+ | nothing accepted at 6 |
|---|---|---|---|---|---|
| Wikipedia, arm order (views) | 9.8 / 14.0 / 17.9 | 14.4 @6 | 23.7 @6 | 15.3 @6 | 54% |
| Wikipedia, arm order (no views) | 8.8 / 16.2 / 19.8 | 17.1 @6 | 24.3 @6 | 17.7 @6 | |
| Wikipedia, points2 blend DP | 17.6 / 30.5 / **36.5** | 38.8 @6 | 35.6 @6 | 35.2 @6 | 47% |
| history only, points2 DP (reference) | 21.4 / 31.5 / 41.4 | 34.1 @6 | 34.7 @6 | 55.5 @6 | 43% |
| union Wikipedia + history, points2 | 21.6 / 31.2 / **41.5** | 35.2 @6 | 34.1 @6 | 55.5 @6 | 43% |
| reference: small hosted chat model | 69.6 @6 | | | | |
| reference: local 12B model | 46.7 @6 | | | | |

On the 70 prompts with candidates, points2 re-ordering raises the arm from 25.5 to 52.1 at 6 tries (+26.6
+- 8.4). The tier model picks well among strings that history knows, but 29% of the Wikipedia strings (4,959 of
17,005) were never seen in a past game. Union with history scores 48.1 on those 70 prompts, against 47.9 for
history alone. Krillion at 6 tries: 2% for Wikipedia alone, 4% for the union, 3% for history.

**Speed.** A prompt needs 4.4 API calls on average (median 4, max 8). Uncached, at the 10-per-minute limit,
that is a median of 18.5 s per prompt (p90 32 s), which is over the 15 s budget. At the 200-per-minute tier,
or offline, latency would be about 1-3 s: the calls are small, except the batched wikitext fetch.

## Failure analysis (prompts with nothing accepted in arm order, classified by hand)

| class | count | examples (prompt types) |
|---|---|---|
| Compound or constrained prompt: no single list can exist | 15 | letter constraints (capital starting with T, country with Y), several leagues or franchises at once, streams/gross/follower thresholds, "first name of a king" |
| List exists but was not found or not parsed | 13 | skincare brands (token "skincare" vs "skin care"), tennis terms (a "Glossary of", not "List of"), Monopoly spaces, Mario Kart items, soccer positions, Shakespeare plays (list found, wikitext gave 0 items), college majors, potato-chip flavours |
| Opinion or everyday-association prompt | 11 | something stuck on a fridge, naturally blue, found in a backyard, sweetens coffee, green animal, flying non-bird animal |
| Wrong list chosen | 7 | Beatles members (songs list chosen), great apes (individual named apes), countries that no longer exist (country lists by statistic), scientists (national lists, 0.4% accepted), short-form video platforms (car platforms) |
| Word-game or language prompt | 6 | words containing a letter string, synonyms of "big" / "beautiful", English words borrowed from Spanish |
| Right list, wrong column or level | 2 | a TV character list that yields the actors, horned animals that yield taxon names |

About a third of the failures (the first, third and fifth classes, 32 of 54) cannot be fixed by better list
search. Lists of things do not answer letter constraints, thresholds, opinions or word games. The fixable part
is list choice and parsing: glossaries, header-aware tables, compound tokens, and a better relevance rule than
token overlap. Even a perfect fix of those 22 prompts would mostly add plankton-tier answers, which history
already covers on the large prompts.

## Caveats

- One pass, with simple hand-tuned rules. Several bugs were fixed while building, using only prompt texts and
  the extracted items: plural stemming, table columns, and namespace links. More tuning would help, but the
  gap to the chat model (about 33 points) is far larger than any plausible tuning gain.
- The uncached timing is inflated by the anonymous 10-per-minute limit. About 30 of the 100 prompts' search
  replies were partly cached from earlier probes, so their measured seconds are low.
- The page-view weight made arm order slightly worse (17.9 vs 19.8 at 6 tries). After points2 re-ordering, arm
  order matters little.
- `points2_gen.py`'s rank prior is cross-fitted by dev fold on this arm's own accepted ranks, as for the other
  arms.
- Wikidata class queries were not tried. The list/category route was weak mostly for reasons Wikidata shares
  (constraints, opinions, word games), and the request limit made a second route costly.

## Recommendation

**Do not build this route offline as a main answer source.** It does not beat history, and its union with
history adds nothing at 6 tries. If it is ever revisited, it should be a narrow sub-route for prompts whose
head noun phrase exactly matches a list or glossary title (code-side relevance >= 0.8). An offline build would
need:

- `enwiki-*-pages-articles-multistream.xml.bz2`, about 24 GB compressed, for list and glossary wikitext. Only
  about 150k "List of" / "Glossary of" pages need parsing, which gives a few hundred MB of items.
- `categorylinks.sql.gz` (about 3-4 GB), `page.sql.gz` (about 2.5 GB), and `redirect.sql.gz` (about 0.2 GB).
- A local title index over list and category names: small. A lookup would then take well under 1 s.

The sizes are approximate and were not checked against the current dump listing. The Wikidata JSON dump
(over 100 GB) is not needed.

## Files

- Code: `scripts/experiments/wikilists/{wikiapi,queries,sources,build,rank,report,combine}.py`
- Arms: `data/experiments/generate/out_wikilists/`, `out_wikilists_noviews/`, and `out_wikilists_ne/`
  (non-empty prompts only, for points2)
- points2 result: `data/live/points2/gen_wikilists_ne.json`
- Outside the repo (`D:\Data\krillion-solved\wikilists\`): API cache, `collected.json` (sources and items per
  prompt, with timings), ranked metadata, logs
