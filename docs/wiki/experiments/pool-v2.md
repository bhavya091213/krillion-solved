# Pool v2: every source in one deduplicated, gated term table

Question: the coverage study ([coverage-gap](coverage-gap.md)) and the other-wikis study ([other-wikis](other-wikis.md))
measured which vocabularies would lift answer coverage. This builds them into one store, **without touching the live
solver or the old pool**: one row per normalised term, with source flags, a gate label, page views, word frequency,
length, embeddings for everything outside the low-value gate, and a loader that hands a prompt the rows its gates
allow. No language model is involved anywhere (only the existing bge-small sentence encoder for vectors).

Code: `scripts/pool/` (`pool_v2_sources.py` sources, gates, key and filter rules; `build_pool_v2.py` table;
`embed_pool_v2.py` vectors, resumable; `pool_v2.py` loader; `eval_pool_v2.py` measurement). Data:
`D:\Data\krillion-solved\pool\v2\` (never in git). Results: `data/experiments/pool_v2/results.json` (git-ignored).
Dev prompts only (1,274, `split.json` dev_folds); locked test prompts and `data/fresh/` never read; answers used only
to score coverage.

## The store

| file | content |
|---|---|
| `terms.tsv` | `display<TAB>key` per row. key = `cov_common.norm_key` (lower case, diacritics stripped, `&`->and, apostrophes and full stops dropped, other punctuation to spaces, leading The/A/An and trailing "(qualifier)" dropped). display = what to type: the old pool string when there is one (most viewed first), else the most viewed English title, else the first spelling in source order. |
| `meta.npz` | `sources` uint64 bit flags (`pool_v2_sources.SOURCES`), `views` int32 (best monthly views of any English title with that key, November 2026; -1 unknown), `zipf` float16 (wordfreq "large" English; multi-word keys combine as 1/f = sum 1/f_i; 0 unknown), `n_words`, `n_chars`, `junk` (list-of / date / year-led key), `old_row` (row in the old pool, -1), `in_past` (answer of a non-test prompt) |
| `tier.npy` | gate per row: 0 default, 1 word, 2 foodbrand, 3 longtail, 4 lowvalue (the most permissive gate of any source the term is in) |
| `emb.npy`, `done.npy` | float16 [n, 384] memory map aligned with the rows; `done` marks rows already embedded (others are zero) |
| `keyhash.npz`, `offsets.npy` | sorted 64-bit key hashes -> row (for `index_of` without a 35M-entry dict), byte offset of each line |
| `build.json`, `verify.json`, `embed_progress.json` | counts per source and gate, encoder check, embedding status |

Filter for every source except the old pool: key of 1-80 characters, at least one letter, Latin script only after
the normaliser (this drops 1.96M non-Latin Wiktionary titles and most CJK/Cyrillic redirects). Rows: **34,917,315**.
Build: 16 min, one thread, about 7 GB RAM.

### Terms per source (distinct keys; "new" = not in any earlier source in the table order)

| source | terms | new | gate |
|---|---|---|---|
| old pool (`wiki_pool`, floor 10, junk filter) | 6,140,180 (from 6,309,270 strings: the normaliser merges e.g. "The X" / "X") | 6,140,180 | default |
| `en_all`: every English title and redirect, no floor, no junk filter | 12,067,901 | 5,936,052 | default if >= 5 views and not junk, else long tail |
| ENABLE / wordfreq / Wiktionary multi-word proxy | 172,823 / 304,091 / 375,335 | 86,493 / 40,658 / 224,672 | default |
| 18 topic wikis (starwars 180k, dc 130k, memory-alpha 88k, muppet 59k, disney 57k, nintendo 53k, MCU 52k, harrypotter 32k, mario 21k, scoobydoo 17k, transformers 14k, lotr 10k, gameofthrones 7k, netflix 6k, pixar 5k, dreamworks 3k, taylorswift 1.5k, seinfeld 1k) | 757k | 512k | default |
| full English Wiktionary (Latin script) | 7,860,920 | 6,858,204 | word |
| es / fr / it / pt / de Wikipedias | 2.90M / 3.55M / 2.55M / 1.67M / 4.37M | 1.64M / 1.92M / 1.26M / 0.73M / 2.55M | foodbrand |
| low value: simple, Wikispecies, Wikibooks, Wikivoyage, Wikiquote, nl/pl/sv/id/tr/vi Wikipedias, 20 low-value topic wikis | 22.4M | 7.0M | lowvalue |

### Terms per gate

| gate | terms | what is in it | embedded |
|---|---|---|---|
| default | **8,495,541** | old pool 6.14M + word lists and topic wikis 0.96M + English titles below the old floor with 5-9 views 1.39M | EMB_DEFAULT |
| word | 6,933,657 | Wiktionary entries in no default source | EMB_WORD |
| foodbrand | 8,542,888 | es/fr/it/pt/de titles in no default or word source | EMB_FOOD |
| longtail | 3,932,434 | English titles with 1-4 views, or junk-shaped | EMB_LONG |
| lowvalue | 7,012,795 | terms only in the low-value sources | not embedded |

## Decision: English titles with no floor

All English titles and redirects add **5.94M** keys over the old pool. Gain over the old pool by view band of the
English-only terms (norm level, dev answer slots):

| band (monthly views) | terms | Krillion | deep cut | rare | Krillions per M terms |
|---|---|---|---|---|---|
| 5-9 | 1,391,942 | 31 | 37,719 | 1,081 | 22 |
| 1-4 | 3,666,124 | 24 | 61,195 | 1,282 | 6.5 |
| >= 10 not in the old pool, or junk-shaped | 778,891 | 0 | 361 | 30 | 0 |

(The title dump only lists titles with at least one view, so there is no 0-view band.)

**Chosen: 5-9 views into the default gate, the rest into a long-tail gate** (`EN_DEFAULT_MIN_VIEWS = 5`). The 5-9 band
is worth more per term than the whole 1-4 band, and adding it keeps the default gate at 8.5M rows (1.35x the old
pool; 6.5 GB of float16 vectors, which still fits next to the 2.5 GB history matrix on the 16 GB card). Adding the
1-4 band would push the default gate to 12.2M rows (9.3 GB) for 24 more Krillions at a third of the value per term.
Rerun `build_pool_v2.py retier N` to move the threshold without rebuilding.

## Embeddings

Encoder check (`embed_pool_v2.py verify`): 100 random old-pool strings re-embedded with the same model file
(bge-small-en-v1.5 ONNX, DirectML), first-token vector, unit length, 32 tokens: **min cosine 0.99999988**, mean 1.0,
none below 0.999 against `pool\wiki\emb.npy`. The 6,140,180 old-pool rows are copied from the old matrix (same text,
same vector); the rest are encoded in priority order: (0) default rows from word lists and topic wikis, (1) default
English titles with 5-9 views, (2) word gate, (3) foodbrand gate, (4) long tail. Low value is not embedded.

Measured rate on the GPU with 2 CPU threads: about 6,100 strings/s with the GPU to itself, 3,900-4,700/s while other
work ran. EMB_STATUS

Resume or extend with one command (skips rows already done):
`.venv\Scripts\python scripts\pool\embed_pool_v2.py run 4` (groups 0-4; `run 5` also embeds the low-value gate,
about 7M rows, ~25 min); `... status` prints what is done.

## Coverage (dev, rare / deep cut / Krillion)

Norm level = the answer's key or a singular/plural variant is a key of an allowed row (the level of the coverage
study's "+norm" column and of the other-wikis ceiling). Old pool measured on the same keys (rows flagged
`wiki_pool`), so the comparison is like for like. Answer-weighted % (prompt-averaged % in brackets).

COVERAGE_TABLE

At the strict key level (no plural variant) every figure is 0.2-0.4 points lower; the old pool's 81.5% key-level
Krillion figure sits slightly above the study's 80.8% `index_of` figure because the normaliser also folds case,
diacritics, punctuation and leading articles.

Reading:

1. **The default gate alone does most of the work**: +4.4 Krillion, +4.0 rare and +5.8 deep-cut points over the old
   pool (answer-weighted) for 1.35x the rows; about 1.9 of the Krillion points (31 answers) come from the 5-9-view
   English titles, the rest from the word lists, the Wiktionary multi-word proxy and the topic wikis.
2. **Gating per prompt keeps about half of what the gates hold.** Opening word and foodbrand for every prompt would
   reach 88.9% Krillion, but would give every prompt a 24M-row pool. The parser-based gate reaches GATED_K with pools
   of 8.5M (most prompts) to 15-24M (word prompts). The gains the gate misses are scattered one-Krillion prompts
   ("a casino game", "a national park", "a Miley Cyrus song"): no head noun predicts them, so a wider gate would mostly
   add wrong guesses.
3. **The ceiling is reached**: everything on disk gives 89.86% Krillion, the other-wikis figure (about 89.9%).
   The remaining ~10% need non-wiki data (Wikidata labels and aliases, compositional phrases), not more title lists.

### Pool size the solver faces, by parser category (dev prompts)

POOL_TABLE

## What the live candidate builder needs to use pool v2 (not done)

The live builder (`scripts/live/candidates.py`) draws candidates only from history norms (`emb_answers.npy`), and
the retriever experiments read the old pool through `wiki_pool.load().emb`. To add pool v2 as a third source:

1. At start-up: `pool = pool_v2.load()`; parse each prompt (`prompt_parser.parse`) and take
   `rows = pool.candidates(parsed)` (embedded rows of the prompt's gates).
2. Keep the default-gate vectors resident on the GPU like `pool_matrix` does for history (8.5M x 384 fp16 = 6.5 GB),
   and score the word / foodbrand rows in chunks from the memory map only for prompts that open those gates.
   `D:` is a spinning disk: copy `emb.npy` (or a gate-contiguous repack of it) to an SSD first, since gate rows are
   interleaved in row order.
3. In `generate`, take the top-N pool v2 rows by cosine as source (c), map each to the history norm table by
   `pool.key(i)` where it exists (so a string already in history is not counted twice), and give pool-only rows
   their own feature columns (`views`, `zipf`, `n_words`, `tier`, `in_past`) in place of history features.
4. Type `pool.display(i)` into the game; match accepted answers back with `pool.index_of(text)` (norm key).

## Things not verified

- The "embedded rows only" coverage counts an answer as reachable when any matching row (key or plural variant) is
  embedded; ranking was not measured, only presence in the pool.
- Gate rules were tuned lightly on the same dev prompts (a jargon head-noun list and a few food words were added after
  looking at which prompt texts the gates missed); expect a little less on unseen prompts.
- Display strings for word-list terms are lower case (ENABLE has no capitals); Krillion matching is case-blind.
