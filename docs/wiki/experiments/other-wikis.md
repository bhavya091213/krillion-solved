# Other wikis: how much do sources beyond English Wikipedia add?

Question: the coverage study ([coverage-gap](coverage-gap.md)) found 86.4% of dev Krillions under some English
Wikipedia title or redirect. Which other wikis (Wikimedia sister projects, other-language Wikipedias, fandom and
other topic wikis, word lists) cover the rest, how many rare / deep-cut / Krillion answers does each add, and what does
each cost in new terms (every new term is another possible wrong guess)?

Measurement only: nothing was merged into the live pool and the solver is unchanged. Dev prompts only (1,274 prompts,
`split.json` dev_folds); locked test prompts never read. No language model is involved anywhere. Answers and tiers
were used only to score coverage; the topic wikis were chosen from prompt *texts* only.

Code: `scripts/experiments/wikis/` (`fetch_dumps.py`, `prompt_names.py`, `wiki_list.py`, `crawl_topic_wikis.py`,
`fetch_wordlists.py`, `derive_wikt_multiword.py`, `measure_common.py`, `measure.py`, `report_table.py`, `examples.py`,
`combo.py`). Data: `D:\Data\krillion-solved\pool\wikis\<source>\` (raw file or cached API replies, plus
`titles.txt`). Results: `data/experiments/wikis/` (`results.json`, `table.md`, `flags.npz`; git-ignored).

## Method

- **Baseline**: every English Wikipedia title and redirect (`en_titles.tsv`, no view floor, no junk filter) plus the
  live pool. Baseline coverage (answer-weighted / prompt-averaged), exact and with the cheap normaliser:
  Krillion 85.7 / 86.5 and **86.4 / 87.1**; deep cut 42.7 / 69.6 and 44.7 / 70.7; rare 85.0 / 88.7 and 86.1 / 89.4.
  That leaves 222 Krillion, about 61k rare and about 1.04M deep-cut answer slots uncovered.
- **Match levels** (same as the coverage study): *exact* = `name_key` of the title (with and without a trailing
  "(qualifier)") equals the answer's; *norm* = the cheap normaliser on both sides plus a singular/plural guess.
  "Gain" = answers the source covers that the baseline does not, at the same level.
- **Cost**: new terms = distinct normalised keys in the source that are not baseline keys. "Plausible" new terms
  keeps only 1-3 words, no digit, 2-40 characters (a cheap guessability filter). **Value = gained answers (rare + deep
  cut + Krillion, norm level, answer-weighted) per million new terms.**
- Prompt-group gains use `cov_common.prompt_group` and the prompt-averaged gain over all tier 3-5 answers.

## Sources fetched

### A. Wikimedia title lists (official dumps, `*-latest-all-titles-in-ns0.gz`)

All HEAD-checked first; none was over 1 GB, so nothing was skipped for size.

| source | URL | size | titles | licence (as stated by the source) |
|---|---|---|---|---|
| English Wiktionary | https://dumps.wikimedia.org/enwiktionary/latest/enwiktionary-latest-all-titles-in-ns0.gz | 31.9 MB | 10,531,351 | CC BY-SA 4.0 / GFDL |
| Wikispecies | https://dumps.wikimedia.org/specieswiki/latest/specieswiki-latest-all-titles-in-ns0.gz | 9.4 MB | 1,686,895 | CC BY-SA 4.0 / GFDL |
| English Wikivoyage | https://dumps.wikimedia.org/enwikivoyage/latest/enwikivoyage-latest-all-titles-in-ns0.gz | 0.34 MB | 69,228 | CC BY-SA 4.0 / GFDL |
| English Wikiquote | https://dumps.wikimedia.org/enwikiquote/latest/enwikiquote-latest-all-titles-in-ns0.gz | 0.70 MB | 110,638 | CC BY-SA 4.0 / GFDL |
| English Wikibooks | https://dumps.wikimedia.org/enwikibooks/latest/enwikibooks-latest-all-titles-in-ns0.gz | 0.89 MB | 108,316 | CC BY-SA 4.0 / GFDL |
| Simple English Wikipedia | https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-all-titles-in-ns0.gz | 2.5 MB | 403,246 | CC BY-SA 4.0 / GFDL |
| Spanish Wikipedia | https://dumps.wikimedia.org/eswiki/latest/eswiki-latest-all-titles-in-ns0.gz | 24.0 MB | 4,154,914 | CC BY-SA 4.0 / GFDL |
| French Wikipedia | https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-all-titles-in-ns0.gz | 27.8 MB | 4,642,593 | CC BY-SA 4.0 / GFDL |
| German Wikipedia | https://dumps.wikimedia.org/dewiki/latest/dewiki-latest-all-titles-in-ns0.gz | 29.8 MB | 5,169,296 | CC BY-SA 4.0 / GFDL |
| Italian Wikipedia | https://dumps.wikimedia.org/itwiki/latest/itwiki-latest-all-titles-in-ns0.gz | 18.3 MB | 3,138,105 | CC BY-SA 4.0 / GFDL |
| Portuguese Wikipedia | https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-all-titles-in-ns0.gz | 12.3 MB | 2,028,671 | CC BY-SA 4.0 / GFDL |
| Dutch Wikipedia | https://dumps.wikimedia.org/nlwiki/latest/nlwiki-latest-all-titles-in-ns0.gz | 17.9 MB | 3,108,637 | CC BY-SA 4.0 / GFDL |
| Polish Wikipedia | https://dumps.wikimedia.org/plwiki/latest/plwiki-latest-all-titles-in-ns0.gz | 14.1 MB | 2,319,122 | CC BY-SA 4.0 / GFDL |
| Swedish Wikipedia | https://dumps.wikimedia.org/svwiki/latest/svwiki-latest-all-titles-in-ns0.gz | 26.2 MB | 4,623,644 | CC BY-SA 4.0 / GFDL |
| Indonesian Wikipedia | https://dumps.wikimedia.org/idwiki/latest/idwiki-latest-all-titles-in-ns0.gz | 9.1 MB | 1,475,464 | CC BY-SA 4.0 / GFDL |
| Turkish Wikipedia | https://dumps.wikimedia.org/trwiki/latest/trwiki-latest-all-titles-in-ns0.gz | 6.2 MB | 1,051,225 | CC BY-SA 4.0 / GFDL |
| Vietnamese Wikipedia | https://dumps.wikimedia.org/viwiki/latest/viwiki-latest-all-titles-in-ns0.gz | 9.8 MB | 1,625,759 | CC BY-SA 4.0 / GFDL |

Non-Latin-script Wikipedias (ja, ru, zh, ar, ...) were skipped as asked.

### B. Topic wikis (MediaWiki API, `list=allpages`, namespace 0, redirects included)

Chosen from franchise / show / game / band names in dev prompt texts (`prompt_names.py`): 41 candidates, 38 crawled.
User-Agent `krillion-research/0.1`, at most 2 requests/s (in practice about 1 per 1.4 s), every reply cached under
`<source>/cache/`, 200,000-title cap. Licence: Fandom wikis state CC BY-SA 3.0 for community content; Bulbapedia
states CC BY-NC-SA 2.5. Only titles were collected.

robots.txt: Fandom serves its robots.txt behind a bot challenge, so it was read from the Wayback Machine copy (one
platform-wide file that explicitly allows `/api.php?action=`); no challenge was ever solved or bypassed.

| wiki | titles | requests (cached JSON size) | wiki | titles | requests (size) |
|---|---|---|---|---|---|
| starwars (Wookieepedia) | 200,000 **capped** | 400 (51 MB) | memory-alpha (Star Trek) | 96,942 | 194 (25 MB) |
| marvel | 200,000 **capped** | 400 (51 MB) | muppet | 71,271 | 143 (18 MB) |
| bulbapedia | 189,059 | 379 (49 MB) | disney | 67,359 | 135 (17 MB) |
| dc | 170,597 | 342 (44 MB) | nintendo | 60,569 | 122 (16 MB) |
| marvelcinematicuniverse | 54,906 | 110 (14 MB) | pokemon (fandom) | 48,614 | 98 (13 MB) |
| harrypotter | 37,508 | 76 (10 MB) | simpsons | 28,194 | 57 (7 MB) |
| mario (fandom) | 24,800 | 50 (6 MB) | scoobydoo | 20,685 | 42 (5 MB) |
| transformers | 20,214 | 41 (5 MB) | lotr | 11,846 | 24 (3 MB) |
| batman | 11,377 | 23 (3 MB) | gameofthrones | 7,831 | 16 (2 MB) |
| looneytunes | 6,571 | 14 (2 MB) | netflix | 6,551 | 14 (2 MB) |
| pixar | 5,876 | 12 (1.5 MB) | jamesbond | 5,829 | 12 (1.5 MB) |
| stephenking | 4,104 | 9 | cartoonnetwork | 3,793 | 8 |
| snl | 3,801 | 8 | dreamworks | 3,342 | 7 |
| disneychannel | 2,860 | 6 | seuss | 2,407 | 5 |
| breakingbad | 2,354 | 5 | friends | 2,188 | 5 |
| ghibli | 2,056 | 5 | theoffice | 1,925 | 4 |
| shrek | 1,837 | 4 | taylorswift | 1,782 | 4 |
| monopoly | 1,196 | 3 | wiisports | 1,179 | 3 |
| seinfeld | 1,032 | 3 | roalddahl | 735 | 2 |

Capped wikis hold the alphabetically first 200,000 titles (allpages is alphabetical), so starwars (A to "Plasma") and marvel
(A to "Marvel:G...", much of it comic-issue pages) are partial.

**Skipped**: minecraft.wiki (robots.txt disallows `/*?action=`), mariowiki.com (robots.txt disallows `/api.php`),
mythology.fandom.com (API returned 404; no such wiki). The fandom `mario` and `pokemon` wikis and Bulbapedia stood in.

### C. Word lists

| source | URL | size | entries | licence |
|---|---|---|---|---|
| ENABLE | https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt | 1.7 MB | 172,823 | public domain (per repository) |
| wordfreq English "large" | local `wordfreq` package, no download | - | 319,938 | Apache 2.0 code, CC BY-SA 4.0 data |
| Wiktionary multi-word (proxy) | derived from the Wiktionary title dump above | - | 398,987 | CC BY-SA 4.0 |

The proper source for multi-word English entries, the Wiktionary API category "English multiword terms", is
disallowed by en.wiktionary.org robots.txt (`Disallow: /w/`), so it was not used. The proxy keeps Wiktionary titles of
2-4 ASCII words whose every word is in the wordfreq English list (some foreign phrases slip through).

## Results per source

Gain at the normaliser level: number of answer slots gained (answer-weighted pp / prompt-averaged pp). "Exact" column:
gain at the exact level (answers gained over the baseline's exact coverage; it can exceed the norm count because some
of those answers were already reachable through the normaliser). Sorted by value. Topic wikis with almost no gain
are folded into the last row.

| source | titles | new terms (plausible) | Krillion | deep cut | rare | exact K / D / R | gained per M new terms (plausible) | groups gaining most (pa pp) |
|---|---|---|---|---|---|---|---|---|
| wordfreq_en | 319,938 | 62,668 (60,280) | 4 (0.25 / 0.20) | 3,882 (0.21 / 0.29) | 743 (0.67 / 0.44) | 6 / 4,558 / 998 | 73,865 (76,792) | words +4.33, wordplay +0.62 |
| enable | 172,823 | 86,493 | 10 (0.61 / 0.55) | 3,771 (0.20 / 0.40) | 831 (0.75 / 0.56) | 12 / 4,547 / 1,075 | 53,322 | words +5.91, wordplay +1.39 |
| simplewiki | 403,246 | 23,334 (15,448) | 0 | 1,046 (0.06 / 0.04) | 14 (0.01 / 0.01) | 0 / 1,036 / 22 | 45,427 (68,617) | fiction +0.16 |
| wiktionary_en_multiword | 398,987 | 224,710 (207,198) | 5 (0.31 / 0.31) | 6,228 (0.33 / 0.69) | 744 (0.68 / 0.52) | 5 / 6,526 / 846 | 31,049 (33,673) | words +4.12, wordplay +1.81, objects +0.88 |
| wikiquote_en | 110,638 | 10,493 | 0 | 120 | 45 (0.04 / 0.02) | 0 / 122 / 56 | 15,725 | words +0.26 |
| wikivoyage_en | 69,228 | 10,829 | 0 | 137 | 3 | 0 / 152 / 5 | 12,928 | - |
| wiki_tr | 1,051,225 | 470,639 | 0 | 6,420 (0.34 / 0.07) | 33 | 0 / 6,355 / 36 | 13,711 | food +0.19 |
| wiki_pt | 2,028,671 | 906,828 | 2 (0.12 / 0.16) | 10,556 (0.56 / 0.21) | 58 | 2 / 10,472 / 84 | 11,707 | food +0.36, brands +0.27 |
| wiki_fr | 4,642,593 | 2,058,440 | 5 (0.31 / 0.31) | 21,966 (1.17 / 0.46) | 108 (0.10 / 0.07) | 7 / 21,661 / 139 | 10,726 | brands +0.81, food +0.72, games +0.56 |
| wiki_it | 3,138,105 | 1,427,426 | 4 (0.25 / 0.27) | 12,541 (0.67 / 0.31) | 94 | 4 / 12,587 / 100 | 8,854 | food +0.52, fiction +0.45 |
| wiki_de | 5,169,296 | 2,865,861 | 4 (0.25 / 0.31) | 24,750 (1.32 / 0.50) | 144 (0.13 / 0.10) | 4 / 24,664 / 151 | 8,688 | brands +0.99, games +0.68 |
| wiki_es | 4,154,914 | 1,715,480 | 7 (0.43 / 0.43) | 14,678 (0.78 / 0.37) | 141 (0.13 / 0.09) | 8 / 14,795 / 161 | 8,642 | food +0.81, wordplay +0.49 |
| wiki_pl | 2,319,122 | 1,087,933 | 1 | 8,717 (0.46 / 0.12) | 30 | 1 / 8,708 / 33 | 8,041 | brands +0.23 |
| wiki_nl | 3,108,637 | 1,701,456 | 0 | 12,673 (0.67 / 0.21) | 46 | 0 / 12,819 / 67 | 7,475 | brands +0.29 |
| wikispecies | 1,686,895 | 1,283,547 | 0 | 7,488 (0.40 / 0.04) | 3 | 0 / 7,424 / 1 | 5,836 | animals +0.18 |
| **wiktionary_en** | 10,531,351 | 9,031,134 (8,898,075) | **36 (2.21 / 1.92)** | **48,113 (2.56 / 3.32)** | **1,959 (1.78 / 1.35)** | 39 / 48,587 / 2,344 | 5,548 | **words +17.25, wordplay +16.38**, brands +2.04 |
| wiki_id | 1,475,464 | 677,937 | 0 | 2,624 | 25 | 0 / 2,565 / 28 | 3,907 | food +0.20 |
| wiki_sv | 4,623,644 | 3,080,438 | 0 | 8,871 (0.47 / 0.17) | 36 | 0 / 8,750 / 44 | 2,891 | brands +0.28 |
| wiki_vi | 1,625,759 | 992,138 | 1 | 845 | 12 | 1 / 763 / 14 | 865 | - |
| wikibooks_en | 108,316 | 100,750 | 0 | 19 | 2 | 0 / 10 / 1 | 208 | - |
| mario (fandom) | 24,800 | 15,091 | 0 | 5,218 (0.28 / 0.11) | 68 (0.06 / 0.05) | 0 / 5,262 / 72 | 350,275 | fiction +0.96 |
| starwars | 200,000 | 151,425 | 0 | 23,420 (1.24 / 0.14) | 59 | 0 / 23,871 / 64 | 155,054 | fiction +1.21 |
| pixar | 5,876 | 2,741 | 3 (0.18 / 0.16) | 350 (0.02 / 0.07) | 15 | 3 / 349 / 16 | 134,258 | fiction +0.92 |
| nintendo | 60,569 | 28,931 | 1 | 3,253 (0.17 / 0.07) | 114 (0.10 / 0.06) | 1 / 3,220 / 125 | 116,415 | games +0.53, fiction +0.44 |
| dreamworks, lotr, transformers, gameofthrones, netflix, seinfeld, taylorswift | 3k-20k each | 0.2k-9k each | 0 | 50-770 each | 0-32 each | | 78k-380k | fiction, music, film |
| harrypotter | 37,508 | 21,994 | 1 | 1,711 (0.09 / 0.09) | 91 (0.08 / 0.05) | 2 / 1,711 / 92 | 81,977 | places +0.48 |
| dc | 170,597 | 106,011 (26,235) | 1 | 5,230 (0.28 / 0.06) | 27 | 1 / 5,398 / 25 | 49,599 (200,419) | fiction +0.58 |
| marvelcinematicuniverse | 54,906 | 37,947 | 0 | 1,835 (0.10 / 0.07) | 13 | 0 / 1,844 / 13 | 48,700 | people +0.63 |
| muppet | 71,271 | 39,589 | 1 | 1,768 (0.09 / 0.09) | 27 | 1 / 1,775 / 24 | 45,366 | fiction +0.97 |
| memory-alpha | 96,942 | 53,517 | 1 | 2,326 (0.12 / 0.03) | 42 | 1 / 2,304 / 47 | 44,266 | fiction +0.10 |
| disney | 67,359 | 31,494 | 2 (0.12 / 0.12) | 1,317 (0.07 / 0.17) | 62 (0.06 / 0.05) | 2 / 1,350 / 65 | 43,850 | fiction +1.47, music +0.43 |
| marvel | 200,000 | 107,596 | 0 | 1,604 | 15 | 0 / 1,618 / 17 | 15,047 | fiction +0.54 |
| bulbapedia | 189,059 | 61,206 | 0 | 757 | 65 (0.06 / 0.03) | 0 / 715 / 59 | 13,430 | fiction +0.54 |
| the other 17 topic wikis | 735-28k each | | 0-1 each | 3-400 each | 0-31 each | | 2k-95k | - |

(Full table with every wiki: `data/experiments/wikis/table.md`.)

## Unions

| union | titles | new terms (plausible) | Krillion | deep cut | rare | gained per M new terms |
|---|---|---|---|---|---|---|
| sister projects + simple | 12.9M | 10.45M (10.03M) | 36 (2.21 / 1.92) | 56,453 (3.00 / 3.39) | 1,973 (1.79 / 1.37) | 5,593 |
| other-language Wikipedias (11) | 33.3M | 14.64M (10.34M) | 16 (0.98 / 1.02) | 80,532 (4.28 / 1.79) | 549 (0.50 / 0.36) | 5,540 |
| topic wikis (38) | 1.38M | 0.75M (0.41M) | 10 (0.61 / 0.55) | 50,447 (2.68 / 1.22) | 639 (0.58 / 0.43) | 68,581 |
| word lists (3) | 0.89M | 0.35M (0.33M) | 15 (0.92 / 0.86) | 12,351 (0.66 / 1.18) | 1,711 (1.55 / 1.15) | 39,982 |
| **ALL sources** | 48.5M | 24.8M (19.8M) | **58 (3.56 / 3.30)** | **171,194 (9.10 / 5.77)** | **2,887 (2.62 / 1.97)** | 7,015 |

Candidate merge sets (`combo.py`; new terms are a sum over members, an upper bound):

| set | new terms | Krillion | deep cut | rare | per M new |
|---|---|---|---|---|---|
| word lists + top-20 topic wikis | <= 0.96M | 23 (1.41 / 1.30) | 60,103 (3.19 / 2.24) | 2,239 (2.03 / 1.48) | >= 64,666 |
| ... + all Wiktionary + es/fr/it/pt Wikipedias | <= 16.1M | 55 (3.38 / 3.06) | 134,322 (7.14 / 5.10) | 2,725 (2.48 / 1.83) | >= 8,514 |

With everything merged, Krillion coverage would rise from 86.4% to about 89.9% (norm, answer-weighted), deep cut from
44.7% to about 53.8% (prompt-averaged 70.7% to 76.5%), rare from 86.1% to 88.8%. About 164 of the 222 uncovered
Krillions (74%) are in **none** of these sources.

## Reading

1. **Wiktionary is the single biggest source of new Krillions (36 of 58, 19 found nowhere else), but it is
   expensive**: 9M new keys, most of them foreign-language entries and inflected forms. Its gains are concentrated:
   word / language and wordplay prompts gain 16-17 prompt-averaged points across rare + deep cut + Krillion, other
   groups little. Its Krillions are technical and sports jargon and loanwords ("Zercher squat", "Colatura",
   "Skin the cat").
2. **Plain word lists are the best value for words prompts**: ENABLE and wordfreq add 10 and 4 Krillions and about
   800 rares each for well under 100k new terms (50-75k answers per million new terms). Every Krillion they find is
   also in Wiktionary, but they cost about 1% as many new terms.
3. **Topic wikis are cheap and land deep cuts, not Krillions**: 38 wikis add only 745k keys and 50k deep cuts
   (fiction / characters prompts +9.7 prompt-averaged points), the highest value per term of any group (mario,
   starwars, pixar, nintendo above 100k answers per million). Krillion gain is small (10, mostly Pixar/Disney minor
   characters such as "Chairol Burnett") because the dev Krillions in fiction prompts are spread over many franchises
   and the prompt-named franchises were already well covered by English Wikipedia redirects.
4. **Other-language Wikipedias buy deep cuts at high cost**: 14.6M new keys for 80k deep cuts and 16 Krillions
   (foreign dishes and terms such as "Hormigas culonas", "Taco arabe", "Enganche"). es, fr, it, pt and de carry
   almost all of it; nl, pl, sv, id, vi add many keys and almost nothing unique. Food and brands prompts gain most.
5. **Low value**: Wikispecies (scientific names, not the common names players type), Wikibooks, Wikivoyage, Wikiquote,
   Simple English Wikipedia (nearly a subset of English Wikipedia; cheap but small).
6. The ceiling from wiki title lists is near: about 3.6 Krillion points from 25M new terms. The remaining ~10% of
   Krillions need non-wiki sources (Wikidata labels and aliases, compositional "modifier + head" phrases, product and
   music databases), as the coverage study predicted.

## Recommendation

- **Merge**: ENABLE + wordfreq English + the Wiktionary multi-word proxy (0.37M new terms), and the topic wikis with
  value above about 40k answers per million new terms (mario, starwars, pixar, nintendo, dreamworks, lotr,
  transformers, harrypotter, gameofthrones, disney, muppet, dc, MCU, memory-alpha, plus the small netflix / seinfeld /
  taylorswift / scoobydoo wikis; about 0.6M new terms). Together: about +23 Krillions, +60k deep cuts, +2.2k rares for
  under 1M new terms.
- **Merge only behind a prompt gate**: full English Wiktionary for word / language, wordplay and jargon prompts
  ("a term used in ...", "an exercise", "a condiment"); the es/fr/it/pt (and de) Wikipedias for food / dish and
  brand prompts. Ungated they add 9M and 7M terms of mostly wrong guesses.
- **Do not merge**: Wikispecies, Wikibooks, Wikivoyage, Wikiquote, nl/pl/sv/id/tr/vi Wikipedias, and the low-value
  topic wikis (snl, stephenking, looneytunes, simpsons, marvel-partial, bulbapedia, pokemon-fandom).
- If more Krillion coverage is the goal, the next source should be **Wikidata labels and aliases** (would also cover
  species common names and minor entities), not more wikis.
