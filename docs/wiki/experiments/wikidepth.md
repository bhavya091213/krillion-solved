# Experiment: wikidepth (more from Wikipedia page views)

**Bottom line: nothing here clears the noise band.** The ranker already gets what it can from page
views. Better title matching, qualifier choice, within-prompt view statistics, the mobile share and
counts of other language editions each move MRR by -0.004 to +0.004, and the brief treats anything
under +0.005 as noise. The best variant ("new_all", all 25 columns) scores MRR 0.139 against 0.135
for the baseline. That is a possible small gain, not a proven one.

## What was tried

1. **Idea 1, using only the data already on disk** (`pageviews_titles.json`, exact title keys):
   - total views over all "(qualifier)" variants;
   - the share held by the plain title and by the most-viewed variant;
   - the number of variants;
   - a likely-disambiguation flag (two or more variants, plain title under 25% of views);
   - the qualifier closest to the prompt by bge-small cosine (140k distinct qualifiers embedded
     on CPU), with its views and view share;
   - a "chosen" view count: the closest qualifier if its cosine is at least 0.6, otherwise the
     plain title, otherwise the most-viewed variant;
   - relative to the prompt, counting matched answers only: z-score, gap to the median, rank and
     top-decile flag of the chosen views and of total views;
   - the fraction of the prompt's answers that have an article.
2. **Ideas 2 to 4, from one pass over the raw dump** (315.6M lines, 51 minutes, one decoding
   thread and one parsing thread). The new matching key:
   - lowercases, strips diacritics, turns "&" into "and";
   - drops apostrophes and punctuation and a leading "The/A/An";
   - makes each word singular and joins the words without spaces, so hyphen, space and no
     space all match.

   The same pass collected:
   - English views split by access (desktop, mobile-web, mobile-app);
   - for 370 non-English Wikipedias, the number of editions with a plain title under the same key,
     and their total views. This stands in for a Wikidata sitelink count without a download.
3. **Idea 5 (Wikidata, QRank) was not done.** Linking English titles to Wikidata items needs page
   ids plus a langlinks or page_props dump, and the scan did not keep page ids. I also made no
   downloads, because downloading needs the user's own approval.

## Match rate, development prompts only

| tier | n | exact title (before) | forgiving key (after) | has an article in another language | median other-language editions (if matched) | median mobile share |
|---|---|---|---|---|---|---|
| krillion | 1,628 | 85.7% | 86.7% | 68.9% | 5 | 0.58 |
| rare | 110,075 | 85.0% | 86.2% | 73.0% | 9 | 0.58 |
| deepcut | 1,881,991 | 42.7% | 44.5% | 32.5% | 1 | 0.50 |
| schooler | 25,526 | 94.7% | 95.3% | 87.3% | 19 | 0.55 |

Normalisation recovers only about 1 point for Krillions and 1.8 points for deep cuts. Most misses
are titles that do not exist at all, not spelling variants. On every Wikipedia signal the Krillion
looks like a "rare" answer: the same mobile share, slightly fewer language editions. That is why
these signals cannot single it out.

## Harness results (5-fold, 1,274 development prompts)

| variant | columns | top-1 | top-5 | top-10 | rec@50 | rec@100 | MRR |
|---|---|---|---|---|---|---|---|
| baseline (base features) | 0 | 6.1 | 19.0 | 28.4 | 58.7 | 71.0 | 0.135 |
| old_all (idea 1, all) | 17 | 6.0 | 19.5 | 28.3 | 58.4 | 71.4 | 0.135 |
| old_disamb_qual (variant, qualifier and disambiguation columns) | 10 | 5.4 | 19.5 | 28.9 | 58.9 | 71.5 | 0.131 |
| old_relative (prompt-relative stats) | 7 | 6.8 | 19.0 | 28.5 | 58.5 | 70.4 | 0.139 |
| new_langs (other-language editions) | 5 | 6.7 | 18.9 | 29.0 | 58.8 | 70.4 | 0.138 |
| new_mobile (access split) | 3 | 6.1 | 20.0 | 29.7 | 59.0 | 71.2 | 0.136 |
| new_langs_mobile | 8 | 5.7 | 19.7 | 30.4 | 59.6 | 71.2 | 0.135 |
| new_fuzzy_match (forgiving-key match and views) | 5 | 6.0 | 19.2 | 28.8 | 58.6 | 71.0 | 0.136 |
| **new_all** (everything, forgiving key) | 25 | 6.1 | 20.3 | 29.7 | 59.3 | 71.4 | **0.139** |
| combo (relative + languages + mobile) | 15 | 5.6 | 18.8 | 28.5 | 59.3 | 71.4 | 0.132 |
| swap_pv_exact (drop base pv_*, add 5 exact-key columns) | 5 | 6.4 | 19.9 | 29.9 | 58.6 | 70.8 | 0.138 |
| swap_pv_fuzzy (drop base pv_*, add 5 forgiving-key columns) | 5 | 5.9 | 19.5 | 27.9 | 57.1 | 70.5 | 0.132 |

## What helped, and what did not

- **No variant is clearly better than the baseline.** The spread between variants (0.131 to 0.139)
  is the size of the noise. The two swap runs differ only in the matching key: the forgiving key is
  slightly *worse* than exact matching (0.132 against 0.138). The extra matches are partly wrong
  ones, for example plural and spacing merges.
- **The most consistent small gain is in recall@10 and recall@50, from the mobile share and the
  language counts:** +1 to +2 points on top-10, up to +0.9 on recall@50. That can matter for a
  shortlist feeding a re-ranker, but it is not certain.
- **Choosing the qualifier by embedding and flagging disambiguation pages did not help.** The base
  feature `pv_prompt_match_log`, which uses word overlap, already covers most of it.

## What could not be verified

- The forgiving key can merge different titles, so some matches are wrong. I did not measure how
  many.
- The other-language count only sees titles spelled the same way, after the same normalisation, as
  the English answer. It undercounts translated names. It is not a real sitelink count.
- Wikidata, QRank and sitelinks were not tried.

## Files

- Code: `scripts/experiments/wikidepth/`:
  - `keys.py`: the matching keys;
  - `scan.py`: the single pass over the dump;
  - `embed_quals.py`: qualifier embeddings;
  - `build_features.py old|new`: builds the blocks;
  - `run_eval.py`: harness runs; `WD_DROP=pv_` drops the base page-view features;
  - `match_report.py`: match rates by tier.
- Data: `data/experiments/wikidepth/`:
  - `block.npy` + `columns.json`: the 25 new_all columns, the same as `block_new.npy`;
  - `block_old.npy`: the 17 idea-1 columns;
  - `scan.pkl`: the scan output;
  - `quals.*`: qualifier embeddings;
  - `results.jsonl`: every harness run;
  - `scores_combo_rel_langs_mobile.npy`.

## How to reproduce

```
.venv\Scripts\python scripts\experiments\wikidepth\scan.py              # ~51 min, one pass
.venv\Scripts\python scripts\experiments\wikidepth\embed_quals.py       # ~8 min CPU
.venv\Scripts\python scripts\experiments\wikidepth\build_features.py old
.venv\Scripts\python scripts\experiments\wikidepth\build_features.py new
.venv\Scripts\python scripts\experiments\wikidepth\run_eval.py new new_all all
.venv\Scripts\python scripts\experiments\wikidepth\match_report.py
```

Set `PYTHONIOENCODING=utf-8` on Windows.
