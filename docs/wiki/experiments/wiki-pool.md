# Wikipedia candidate pool

The live solver (`live-solver.md`) proposes answers from the 3.37M distinct strings seen in past games, so it can
never guess an answer that no past prompt accepted. **29.4% of dev Krillions appear in no other prompt** (479 of
1,628), which caps any history-based generator at about 75%. This pool adds English Wikipedia article titles as a
second source, with pre-computed embeddings and every page-view value the features need, so the solver can propose
strings never seen in any game.

## How it was built (`scripts/pool/`)

1. **One pass over the dump** (`scan_wiki.py`, 25 min, single parse thread plus one decompression thread):
   `pageviews-202611-user.bz2` (315.6M lines). For `en.wikipedia` it writes every main-namespace title (namespace
   prefixes such as `Talk:`, `File:`, `Category:`, `Wikipedia:`, `Template:`, `Portal:`, `Draft:`, `User:`,
   `Help:`, `Special:`, `Module:` dropped) with its page id and desktop / mobile-web / mobile-app views
   (15.5M titles, redirects included since they carry alternative names). For every other Wikipedia it records
   (hash of the wikidepth fuzzy key, language, views) for 76.8M titles, so the other-language-edition counts of
   `wikidepth` can be joined afterwards without a second pass.
2. **Strings** (`build_pool.py`, 5 min, about 2.5 GB RAM): each title becomes the name a player types: underscores to
   spaces, a trailing "(qualifier)" removed exactly where `pageviews.py` removes it (so "Mercury (planet)" and
   "Mercury (element)" both feed "Mercury"), deduplicated by `pageviews.py` `name_key` (lower case, collapsed
   spaces). The display text is that of the most viewed title behind the key; its qualifier and page id are kept.
   Junk removed: no letter at all (pure numbers/dates), "List(s) of", "Index/Outline/Glossary/Timeline/
   Bibliography of", "Deaths in", "Main Page", "January 5"-style dates, "1990 in film" / "2003-04 season", and any
   title led by a 4-digit year ("1992 ... general election": 229k strings, none of the 1,628 dev Krillions), and
   anything over 80 characters.
3. **Floor**: a string enters when its most viewed matching article (exact or any "(qualifier)" variant, all access
   types) has at least **10 views in November 2026**, the same quantity as `pageviews.npy` column 1.
4. **Embeddings** (`embed_pool.py`): `scripts/embed.py`'s encoder and settings (bge-small-en-v1.5 ONNX on DirectML,
   CLS vector, unit length, 32 tokens), float16. Qualifier texts are embedded too (`brackets_emb.npy`).
5. **Evaluation** (`eval_pool.py`): development prompts only (`split.json` dev_folds); test prompts never touched.

### Floor choice

Among dev Krillions that match a Wikipedia title (85.7% of them), the 5th percentile of best-article views is 8 per
month. Each floor keeps this share of them (from `pageviews.npy` column 1, dev prompts) and gives this pool size
(after junk removal):

| floor (views/month) | matched dev Krillions kept | matched *novel* Krillions kept | pool strings |
|---|---|---|---|
| 5 | 97.3% | 92.6% | 7.86M |
| 8 | 95.4% | 88.3% | 6.78M |
| **10** | **94.6%** | **85.8%** | **6.31M** |
| 20 | 91.3% | 78.1% | 4.92M |
| 30 | 89.7% | 75.0% | 4.16M |
| 50 | 87.5% | 72.8% | 3.31M |
| 100 | 83.8% | 66.7% | 2.35M |
| 200 | 79.7% | - | 1.60M |

Novel Krillions (the ones the pool exists for) are less viewed than the rest, so I took floor 10 (about 95% of all
matched Krillions) although it is above the 1-4M target size; `pool.floor_mask(50)` gives the 3.3M version without
a rebuild (numbers for both below). 899k pool strings (14%) are already answers somewhere in `prompts.jsonl`
(`in_past`).

## Results (dev prompts, 1,628 Krillion strings in 1,274 prompts)

"Novel" = the Krillion string is in no other prompt's answer list (479 strings, 29.4%); these are the ones the
history pool can never propose.

| | floor 10 (6.31M strings) | floor 50 (3.32M, `floor_mask(50)`) |
|---|---|---|
| (a) dev Krillion strings in the pool | **80.8%** | 74.9% |
| (b) novel Krillion strings in the pool | **57.8%** (277/479) | 49.3% (236/479) |

(c) Retrieval recall: Krillion string among the top-N pool strings by bge-small cosine to the prompt embedding.
"Never-seen only" searches only strings that are not an answer of any *other* prompt (5.41M at floor 10), i.e. what
`search(..., exclude_past=True)` returns for a new prompt; it is evaluated leave-one-prompt-out.

| floor | Krillions | search over | n | N=500 | N=2,000 | N=10,000 |
|---|---|---|---|---|---|---|
| 10 | all | all strings | 1628 | 3.5% | 7.2% | 13.8% |
| 10 | novel | all strings | 479 | 2.3% | 6.5% | 11.7% |
| 10 | novel | never-seen only | 479 | **3.1%** | **7.1%** | **12.5%** |
| 10 | all | never-seen only | 1628 | 0.9% | 2.1% | 3.7% |
| 50 | all | all strings | 1628 | 4.2% | 8.1% | 15.6% |
| 50 | novel | all strings | 479 | 2.9% | 6.5% | 12.1% |
| 50 | novel | never-seen only | 479 | 3.3% | 8.1% | 12.9% |
| 50 | all | never-seen only | 1628 | 1.0% | 2.4% | 3.8% |

Reading: the pool *contains* 58% of the Krillions the history pool cannot reach (about 17% of all dev Krillions),
but plain prompt cosine finds only about 1 in 8 of those within 10,000 candidates (about 3.7% of all dev Krillions
at N=10,000 never-seen-only). For scale, the live solver's history pool by cosine alone reached 20.0% at N=20,000
(`live-solver.md`, k=0). The floor-50 pool is slightly better at fixed N (fewer obscure distractors) but contains
fewer Krillions. Getting value from the pool needs a better generator than raw cosine (for example category /
qualifier filters from the prompt, neighbour-prompt answer embeddings as queries, or the ranker's features on a
shortlist).

Search speed (CPU, 3 threads, page cache warm): about 6 s for one prompt over 6.3M float16 vectors (the cost is
reading and converting 4.8 GB), about 7.5 s for 16 prompts at once with `search_many`; the 1,274 dev prompts took
about 3 minutes. Loading `emb` on the GPU (4.8 GB float16, as the solver already does for its 2.5 GB matrix) would
make a query take milliseconds.

Why Krillions are missing at floor 10: of the 202 novel Krillions not in the pool, 155 have no English Wikipedia
title of that name at all (phrases, descriptions, spelling variants: the pool cannot help there), 46 are below the
floor and 1 was removed by the junk filter. For all Krillions the split is 233 / 76 / 4.

Sanity check: for 97,707 dataset answers that are in the pool, `pool.pageviews()` reproduces all 5 columns of
`pageviews.npy` exactly.

## Loader (`scripts/pool/wiki_pool.py`, read-only)

```python
import sys; sys.path.insert(0, r"D:\Dev\krillion-solved\scripts\pool")
import wiki_pool
pool = wiki_pool.load()                          # a few seconds; embeddings stay on disk (memmap)
rows, cos = pool.search(prompt_vec, 2000)        # cosine top-N; prompt_vec = float32 [384] unit (embed.py)
rows, cos = pool.search(prompt_vec, 2000, exclude_past=True)          # only never-seen strings
rows, cos = pool.search(prompt_vec, 2000, allowed=pool.floor_mask(50))  # smaller, more popular pool
rows, cos = pool.search_many(prompt_vecs, 2000)  # batch [q, 384]
pool.strings[i]               # display string
pool.index_of("dumbo octopus")  # row by name_key, or None
pool.pageviews(rows, prompt_text)   # float32 [len(rows), 5], exactly pageviews.npy's columns
pool.variants(i)              # {qualifier: views}, as in pageviews_titles.json
pool.wd_en(i)                 # {qualifier: [desktop, mobile_web, mobile_app]}, as wikidepth scan.pkl["en"][key]
pool.wd_other(i)              # (number of other-language Wikipedias, their views) or None
```

Arrays aligned to `strings`: `emb` (float16 [n, 384] memmap), `pv4` (pageviews.npy columns 0-3), `in_past`,
`best_bracket` / `best_page_id` (most viewed article behind the string), `fuzzy_id`; plus `brackets` (qualifier
texts) and `brackets_emb`, and `info` (build.json: floor, floor table, sizes). zipf is computed on the fly
(`wordfreq`), as in `baselines.py`.

## Files

`D:\Data\krillion-solved\pool\wiki\` (outside the repo): `en_titles.tsv` (0.6 GB, scan output), `other_keys.bin`
(1.1 GB), `other_langs.json`, `strings.txt`, `meta.npz`, `exact_csr.npz`, `fuzzy_csr.npz`, `brackets.txt`,
`brackets_emb.npy`, `emb.npy` (4.8 GB), `build.json`, `scan.log` / `build.log` / `embed.log` / `eval.log`.
`_superseded\` (5 GB) holds a partial embedding from a first build whose display strings did not always map back
to their key (fixed; nothing uses it, safe to clear).

Reproduce:

```
.venv\Scripts\python scripts\pool\scan_wiki.py        # ~25 min
.venv\Scripts\python scripts\pool\build_pool.py floors   # pool size per floor (pass 1 only)
.venv\Scripts\python scripts\pool\build_pool.py build 10 # ~5 min
.venv\Scripts\python scripts\pool\embed_pool.py       # ~1 h on a shared GPU
.venv\Scripts\python scripts\pool\eval_pool.py
```

## Limits

- Title matching only: a Krillion is "in the pool" only if a Wikipedia title (or redirect) has the same name_key.
  Coinages, phrases and niche names without a well-viewed article are out of reach (of the brief's examples,
  "Super-sneeze" and "Board of Tea Experts" are not in the pool); about a third of novel Krillions have no title
  of that name at all.
- One month of views (November 2026); seasonal topics may fall under the floor in other months.
- Redirects make near-duplicate strings (spelling and case-insensitive variants that differ in punctuation, e.g.
  "Bike shed" vs "Bikeshed"); dedupe is only by name_key.
- Raw cosine to the prompt is a weak generator over 6.3M strings; it is a recall source to merge with the
  history candidates, not a ranker. The features of a pool string (zipf, page views, wikidepth) can be computed with
  the loader, but the ranker was trained on accepted answer lists, not on Wikipedia candidates.
- `wd_other` is matched by a 64-bit hash of the fuzzy key (collisions negligible).
