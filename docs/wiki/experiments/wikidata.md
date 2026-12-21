# Wikidata: a compact fact table from the full JSON dump

Agent: Opus, 2026-12-21. No language model of any kind. The dump is parsed as JSON text only (orjson);
nothing in it is evaluated. Coverage numbers use DEV prompts only (`split.json` `dev_folds`); the locked
`test` ids and `data/fresh/` are never read. Answers are used for the measurements only; this page quotes
no answer list.

Why: prompts ask for world facts (class, place, size, date, creator, popularity) that a word pool cannot
supply. Yesterday's live game lost a round on "a country that ranks in its continent's top 5 by population"
and another on "a playing position in any professional sport". Wikidata holds exactly these facts.

## Files

| file | what |
|---|---|
| `scripts/wikidata/extract.py` | streaming, resumable extractor (CLI) |
| `scripts/wikidata/wd_schema.py` | paths, property lists, unit tables, Arrow schemas |
| `scripts/wikidata/wd_stream.py` | gzip line streamer (growing file, multi-member gzip, skip-on-resume) |
| `scripts/wikidata/wd_parse.py` | entity JSON -> row (runs in the parser workers; builds Arrow tables there) |
| `scripts/wikidata/wd_shards.py` | shard accumulation, atomic Parquet writes, `progress.json` |
| `scripts/wikidata/wd.py` | query layer (`WD.load`, `by_label`, `subclasses`, `instances_of`, `members`, filters, `find_class`) |
| `scripts/wikidata/wd_keys.py` | cached normalised-name keys per shard (`table/keys/keys-NNNNN.parquet`) |
| `scripts/wikidata/demo.py` | the demonstration checks below -> `data/experiments/wikidata/demo.json` |
| `scripts/wikidata/coverage.py` | coverage against dev prompts -> `data/experiments/wikidata/coverage.json` |

Raw dump: `D:\Data\krillion-solved\wikidata\raw\latest-all.json.gz` (157,851,532,969 bytes when complete;
opened read-only, never written or moved). Table: `D:\Data\krillion-solved\wikidata\table\`.
Log: `D:\Data\krillion-solved\wikidata\logs\extract.log`.

## Schema

`part-NNNNN.parquet` (zstd), one row per kept item. An item is kept when it has an English label, a `mul`
(default-for-all-languages) label, or an English Wikipedia sitelink. `mul` matters: since 2024 many items
carry their name only as `mul`.

| column | type | content |
|---|---|---|
| `qid` | uint32 | numeric id (Q42 -> 42) |
| `label` | string | English label, else `mul` label, else the enwiki title |
| `aliases` | list<string> | English + `mul` aliases (max 30) |
| `desc` | string | English (else `mul`) description, first 120 characters |
| `enwiki` | string | English Wikipedia title |
| `n_sitelinks` | uint16 | number of sitelinks (a popularity proxy) |
| item properties | list<uint32> | P31 P279 P361 P17 P30 P131 P495 P27 P106 P641 P413 P54 P118 P463 P166 P175 P161 P57 P50 P86 P170 P178 P123 P136 P1441 P1080 P674 P364 P407 P1412 P37 P36 P1376 P105 P171 |
| quantities | float64 | P1082 population, P2046 area (km²), P2044 elevation (m), P2142 box office (USD only), P1098 speakers, P8687 social media followers |
| times | int32 | year of P571 inception, P577 publication, P576 dissolved, P569 born, P570 died (negative = BCE) |
| `P1843` | list<string> | English taxon common names |

Item lists: deprecated statements dropped, preferred-rank values first, then the rest in dump order,
deduplicated, capped at 30. Scalars: the preferred-rank value; else the statement with the most recent
point-in-time (P585) qualifier; else the first. Units are converted (km², m², ha, sq mi, acre -> km²;
m, ft, km -> m); a box-office or area value in an unknown unit is skipped rather than guessed.

`aux-NNNNN.parquet`: for every dropped item (no English / `mul` label, no enwiki) a stub
(`qid`, any-language label, `P31`, `P279`, `P361`) so the class tree stays complete in one pass.
The query layer merges these into the P279 tree and uses their label as a fallback name.

`progress.json`: `lines_done` (dump lines fully reflected in written shards), the shard list with the line
range, row counts and write time of each, the last throughput snapshot, and `done`.

## Running, following and resuming

    .venv\Scripts\python.exe scripts\wikidata\extract.py --follow --workers 3

- One process reads the file in 4 MiB pieces and decompresses with `zlib.decompressobj(31)`; the dump is a
  multi-member gzip, so a new decompressor starts at each member end. Complete lines are cut into ~16 MiB
  blobs; a trailing partial line (or partial deflate block at the current end of a growing file) is held back.
- A pool of 3 parser processes parses blobs with orjson and returns Arrow tables; results are put back in
  dump order (at most 6 blobs in flight) and written as a shard every 500,000 kept items.
- `--follow`: at the end of the file it sleeps 30 s and retries until the file reaches its final size and
  the gzip stream ends, then flushes, sets `done` and exits. While waiting it flushes a partial shard once
  it has 100,000 rows or 10 minutes have passed, so queries can see recent data.
- Without `--follow` it processes up to the current end and stops.
- Resume: each shard is written to `*.tmp` and renamed, then `progress.json` is replaced atomically. On
  restart the extractor re-decompresses from the beginning and skips the first `lines_done` lines by counting
  newlines (no JSON parsing). A crash between a shard write and the progress update just rewrites that shard.
  Tested: an interrupted run (100k + 30k lines) and a fresh run produce the identical QID sequence.
- `WD_TABLE_DIR` overrides the output folder (used for tests).

THROUGHPUT_PLACEHOLDER

## Query layer (`wd.py`)

    from wd import WD
    wd = WD.load()                     # all committed shards; WD.load(props=[...], min_sitelinks=1) to save RAM
    wd.by_label("Belgium")             # [31]   (cov_common.norm_key over label, aliases, enwiki)
    wd.subclasses(39367)               # transitive P279 closure (includes the class)
    wd.instances_of(6256)              # rows with P31 in the closure
    wd.members(729)                    # taxon: descendants via P171; else instances_of
    wd.rows_where("P57", 25191)        # property contains a QID
    wd.rows_cmp("P1082", ">", 1e8)     # numeric comparison
    wd.top_n_by_group(rows, "P1082", "P30", 5)   # top-N by a number within each group value
    wd.find_class("dog breed")         # [(39367, 'dog breed', n_instances), ...]

`find_class` looks up the normalised phrase and its singular / plural variants among labels and aliases and
ranks the matches by transitive instance count (taxon descendants for a taxon). Name keys are computed once
per shard and cached (`table/keys/`); lookups are Arrow hash joins, so the full dump does not need a
Python dict of 100M+ keys.

DEMO_PLACEHOLDER

COVERAGE_PLACEHOLDER

GAPS_PLACEHOLDER
