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
| `scripts/wikidata/wd_stream.py` | gzip line streamer (growing file, multi-member gzip, skip-on-resume, patch overlay) |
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

Check progress: last lines of `logs\extract.log` (a `progress {...}` line every minute, `waiting for
download` every 10th poll, `wrote part-NNNNN` per shard) or `table\progress.json`. Stop it by killing the
process tree; restart with the same command (it resumes from `progress.json`).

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

- Fast resume: at every gzip member that starts on a line boundary (members are ~150-300 MB compressed;
  the dump separates them with 22-byte members holding `,\n`) the streamer records `(offset, lines before)`
  in `progress.json` `checkpoints`. A restart seeks to the last checkpoint at or before `lines_done` and only
  skips the remainder (tested: resumed run continues the identical QID sequence). Without checkpoints (the
  first run, before this was added) a restart decompresses from byte 0 at ~26 MB/s.
- Corruption: on a zlib error the streamer logs the offset, keeps the complete lines already decompressed,
  drops the truncated last line, scans forward for the next gzip member header that decompresses cleanly
  and continues (`stats.resyncs` in `progress.json`).

**Known corruption in the downloaded file.** The member starting at byte 47,535,037,811 fails with
"invalid stored block lengths" about 8 MB in (reproducible from a clean decompressor at the member start,
so it is in the file, not a read race). The extractor resyncs at 47,657,297,450 and loses ~115 MB of
compressed data (on the order of 100k entities). The members after it decompress cleanly. The likely cause is
a glitch in the download (for example a resumed transfer); the range could be re-fetched with an HTTP range
request into a separate file, which this agent did not do (no writes to the raw file allowed).

### Throughput

| setting | compressed MB/s | entities/s |
|---|---|---|
| decompression only, idle disk | ~54 | - |
| decompression only while curl writes to the same HDD (restart skip) | ~26 | - |
| 1 parser worker, first 20k (heaviest) entities | 10.6 | 1,700 |
| 3 workers, first version (main process rebuilt tables, 1 core saturated) | 9-12 | 3,000-7,000 |
| 3 workers, final version (tables built in workers), 47 -> 89 GB | **17.9** | **13,500** |

orjson parsing is ~92 MB/s of decompressed JSON per worker; the per-entity extraction is cheap (~3%).
The main process (decompression + inter-process transfer) sits at ~1 core and the shared spinning disk is
~97% busy, so more workers would not help much. Full dump at the measured rate: 157.9 GB / 17.9 MB/s
≈ 2.5 h of processing. In practice it is bound by the download (~4.4-4.7 MB/s): at 02:58 the extractor had
caught up with the file (89.4 GB) and follows it; the remaining ~68 GB arrive in about 4-4.5 hours, and the
extractor finishes minutes after the last byte.

State at 03:13: 136 shards, ~60 million kept items, ~10 million aux stubs, 2.2 GB of Parquet
(~38 bytes per item). The dump is not ordered by QID: it is a concatenation of gzip members, each spanning
the whole id range, so the part on disk is a sample of all items, not the "notable head". Expect every check
below to improve roughly in proportion to the share of the file processed (~57% at the time of writing).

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

## Demonstration checks (57.0M items, ~57% of the dump)

`scripts/wikidata/demo.py`, full output in `data/experiments/wikidata/demo.json`. General knowledge, not
game answers.

**Five most populous countries per continent** (living sovereign states = P31 Q3624078 without P576;
population = preferred-rank P1082). Only 120 living sovereign states are in the processed part yet, so
some continents miss big countries (no Egypt / DR Congo in Africa, no Mexico / Canada in North America).
Grouping by every P30 value puts transcontinental countries everywhere: the United States shows up in
Asia and Insular Oceania (Hawaii), Turkey in Europe, Italy in Africa (Lampedusa). Taking only the first
P30 value (preferred rank first: `top_n_by_group(..., first_only=True)`) fixes most of this:

- Europe: Russia, Germany, United Kingdom, Italy, Ukraine
- Asia: China, India, Indonesia, Pakistan, Philippines
- South America: Brazil, Colombia, Argentina, Peru, Venezuela
- Africa (Q15): Nigeria, Ethiopia, South Africa, Kenya, Uganda
- North America: United States, Guatemala, Cuba, Dominican Republic, Honduras
- Oceania (Q55643): Australia, Papua New Guinea, New Zealand, Solomon Islands, Samoa

Remaining quirk: Oceania is split across Q55643 Oceania, Q538 Insular Oceania and Q3960 Australia
(continent); a continent alias map (Q538, Q3960 -> Q55643; Q5401 Eurasia -> Europe and Asia) is needed
before answering "top N in its continent". Population is one value per item (preferred rank, else the most
recent point in time), so the many dated census values are not a problem.

**Dog breeds** (instances of Q39367, transitive): 573 so far; top by sitelinks include German Shepherd,
Chihuahua, Bulldog, Dachshund, Rottweiler, Siberian Husky, Great Dane, Border Collie (mixed with odd
entries such as "Renascence Bulldogge" whose sitelink count is inflated).

**Position played (P413) by sport** (sport = P641 of the position item): association football
(midfielder, goalkeeper, wing half, full-back, centre-back), ice hockey (defenseman, forward), basketball
(point guard, center), baseball (pitcher, outfielder), American football (wide receiver, linebacker). Some of
the most frequent positions (e.g. Q336286, Q280658) are not yet in the processed part, so they print as QIDs.
`find_class("playing position")` returns nothing yet: the class item is not in the processed part. The
direct route works now: the set of P413 values is the set of playing positions.

**Members of the Beatles**: only Paul McCartney and Stuart Sutcliffe (people with P463 = Q1299). Wikidata
models band membership mainly on the band item (P527 has part / P150), which the schema does not extract;
P527 should be added in the next schema version.

**Films directed by Christopher Nolan** (P57 = Q25191, P31 under film): Following (1998), Memento (2000),
The Prestige (2006), The Dark Knight (2008), Inception (2010), Quay (2015, a short), Dunkirk (2017),
Oppenheimer (2023); the others are in the unprocessed part.

**find_class**: country -> Q6256 country (3,252 instances), then Q3624078 sovereign state; dog breed ->
Q39367; kitchen utensil -> Q3773693 (182), then Q1521410 kitchenware (431); musical instrument -> Q34379
(3,319); fruit -> Q1364 (151).

## Coverage against the game (dev prompts, 59.4M items, ~57% of the dump)

`scripts/wikidata/coverage.py` -> `data/experiments/wikidata/coverage.json`. An answer is covered when its
`norm_key` (or a singular / plural variant) equals the key of some kept item's label, alias or enwiki title.
Counted per (prompt, answer) occurrence; 1,274 dev prompts.

| tier | n | exact | + plural |
|---|---|---|---|
| plankton | 6,516 | 0.936 | 0.940 |
| schooler | 25,526 | 0.856 | 0.866 |
| rare | 110,075 | 0.707 | 0.722 |
| deep cut | 1,881,991 | 0.383 | 0.390 |
| Krillion | 1,628 | 0.663 | 0.671 |
| rare + deep cut + Krillion | 1,993,694 | 0.401 | 0.408 |

At 30% of the dump the same numbers were rare 0.57, deep cut 0.27, Krillion 0.52, so they are still
climbing. Deep cuts are dominated by a few prompts with very long lists (spelling and wordplay prompts whose
answers are ordinary words, which Wikidata does not cover).

**Head nouns.** The 20 most frequent THINGs among "type" and "fact" prompts (`prompt_parser.parse`), the
`find_class` top class, recall = mean share of a prompt's accepted answers that are members of the class
(transitive P31/P279; taxon descendants via P171), precision = mean share of the class's member keys that are
accepted answers (a lower bound: the game's lists are not exhaustive).

| thing | prompts | top class | recall | precision | member keys |
|---|---|---|---|---|---|
| country | 54 | Q6256 country | 0.688 | 0.006 | 5,978 |
| animal | 31 | Q729 animal (taxon) | 0.001 | 0.000 | 1,754 |
| city | 18 | Q1549591 big city | 0.214 | 0.025 | 5,584 |
| sport | 14 | Q349 sport | 0.081 | 0.009 | 2,744 |
| language | 8 | Q34770 language | 0.600 | 0.013 | 18,035 |
| term | 6 | Q33104279 philosophical concept | 0.001 | 0.003 | 823 |
| mammal | 5 | none yet | - | - | - |
| someone | 5 | none (not a class) | - | - | - |
| movie | 4 | Q11424 film | 0.492 | 0.003 | 212,522 |
| chemical element | 4 | Q11344 chemical element | 0.599 | 0.058 | 583 |
| job | 4 | Q12737077 occupation | 0.267 | 0.008 | 16,071 |
| landmark | 4 | Q4895393 landmark | 0.000 | 0.000 | 82 |
| us state | 3 | none yet | - | - | - |
| fruit | 3 | Q1364 fruit | 0.106 | 0.073 | 309 |
| vegetable | 3 | none yet | - | - | - |
| way | 3 | Q79007 street (wrong sense) | 0.004 | 0.000 | 263,629 |
| body part | 3 | Q16457828 body part | 0.000 | 0.000 | 48 |
| song | 3 | Q88392887 part of a work (alias hit, >3M members, skipped) | 0 | 0 | 0 |
| character | 3 | Q88392887 part of a work (alias hit) | 0 | 0 | 0 |
| food | 3 | Q1422299 nutriment | 0.001 | 0.001 | 4,652 |

Reading: classes that Wikidata models with P31 (country, language, film, chemical element, occupation) work
already (recall 0.5-0.7 at 57% of the dump); precision is low by construction because the class holds
thousands of members while the game accepts a few hundred, so the table must be combined with a popularity
signal (`n_sitelinks`, pageviews) and the prompt's rules. Broken today: animals (taxa hang off P171 and
the chains break where an intermediate taxon is not yet processed; common names are in P1843, which the key
index does not include yet), generic or ambiguous heads ("term", "way", "someone", "food", "body part"), and
alias hits on very broad classes ("song", "character").

## Schema v2

A second extraction, in its own folder, so v1 (`table\`) stays untouched and keeps serving `scripts/facts/`.

| | v1 | v2 |
|---|---|---|
| folder | `wikidata\table\` | `wikidata\table_v2\` |
| log | `logs\extract.log` | `logs\extract_v2.log` (+ `extract_v2.stdout.txt` / `.stderr.txt` from the background launch) |
| progress | `table\progress.json` | `table_v2\progress.json` (`"schema": "v2"`, `"patches"`) |

Every v1 column is kept with the same type; v2 adds:

| column | type | content |
|---|---|---|
| P527 has part, P150 contains administrative unit | list<uint32> | capped at **300** values (a band's members, a country's regions) |
| P47 shares border with, P38 currency, P1622 driving side, P206 located next to body of water, P39 position held, P1344 participant in, P272 production company, P400 platform, P449 original broadcaster, P264 record label | list<uint32> | capped at 30 |
| P2048 height, P2043 length | float64 | metres; m, cm, mm, km, ft, in, mi, yd, nautical mile are converted |
| P2067 mass | float64 | kg; kg, g, mg, t, lb, oz are converted |
| P1549 demonym | list<string> | English (`en`, `en-gb`, `en-us`) strings only |

Quantities in a unit not in the table (and unitless values) are dropped, not guessed. In v2, P2044 elevation
uses the same extended length table. Unit QIDs: Q11573 m, Q174728 cm, Q174789 mm, Q828224 km, Q3710 ft,
Q218593 in, Q253276 mi, Q482798 yd, Q93318 nmi; Q11570 kg, Q41803 g, Q3241121 mg, Q191118 t, Q100995 lb,
Q48013 oz (all but mi, yd, nmi checked against the labels in the v1 table).

Name keys: on a v2 table the key index (`table_v2\keys\`) also holds the English P1843 common names, so
`wd.by_label("house sparrow")`-style lookups resolve taxa by their common name. The schema version is chosen
by `WD_SCHEMA` in `wd_schema.py`; `extract.py --schema v2` sets it before any import so the spawned parser
workers inherit it. `extract.py` refuses to write into a folder whose `progress.json` holds another schema.

### Patch overlay for the corrupt member

The correct bytes of the corrupt member (file offsets 47,535,037,811 to 47,657,297,449 inclusive,
122,259,639 bytes) were fetched again into `raw\patch-47535037811-47657297449.bin`. The raw file is never
written: `--patch <start offset>:<path>` (repeatable) makes the reader (`wd_stream.OverlayFile`) serve bytes
in `[start, start + size of the patch)` from the patch file and everything else from the raw file. The
patches are recorded in `progress.json` and reused on a restart that does not repeat `--patch` (needed,
because a resume checkpoint can lie after the patched range).

Verification (`raw` alone still fails with "invalid stored block lengths"): the patch is exactly one gzip
member, ending at the member end, 1.54 GB decompressed, 63,640 complete entity lines, none unparseable; the
first line of the patch is complete JSON (Q42952271); its trailing fragment plus the 22-byte `,\n` member at
47,657,297,450 in the raw file forms a complete entity (Q43505552); the first line of the next raw member
(47,657,297,472) is complete JSON (Q43505564); overlay bytes at both edges equal raw | patch and patch | raw.
The real streamer through the region with the overlay: 77,833 entity lines, 0 bad, no resync. The live v2
run crossed the region at 05:10 on 2026-12-21 with `resyncs: []` and `bad: 0`; its checkpoint at the next
member (47,657,297,472) is at line 35,311,159 against 35,251,016 in v1, so 60,143 dump lines are recovered.

Spot checks on the first 4 v2 shards (2.0M items): Belgium has P1622 = Q14565199 (right-hand traffic),
6 P150, 7 P47, P1549 "Belgian"; 21 of 41 countries have P150 (Thailand 77 values); 1,562 of 8,300 musical
groups have P527 (Queen 4, Aerosmith 8, BTS 7); English common names such as "Orange-browed Hemispingus"
resolve through `by_label` to their taxon.

### Running, resuming, checking

    .venv\Scripts\python.exe scripts\wikidata\extract.py --schema v2 --follow --workers 3 --patch 47535037811:D:\Data\krillion-solved\wikidata\raw\patch-47535037811-47657297449.bin

Resume: the same command (or without `--patch`: the recorded overlay is reused). Check: last lines of
`logs\extract_v2.log` (`progress {...}` with `resyncs` that must stay `[]`), or `table_v2\progress.json`.
Stop by killing the process tree.

### Switching tables in `wd.py`

`WD.load(table_dir=...)` accepts `"v1"` / `"table"`, `"v2"` / `"table_v2"` or a folder. Without it:
environment `WD_TABLE` (same values), then `WD_TABLE_DIR` (a folder, as before), else **v2 when
`table_v2\progress.json` says `done`, else v1**. `wd.schema` tells which one was loaded. Function names and
return shapes are unchanged. `scripts/facts/fx_index.py` reads the v1 folder (`WD_TABLE_DIR`) directly.

## Known gaps and next steps

- The file is still downloading; everything above is on ~57% of it. Rerun `demo.py` and `coverage.py` when
  `progress.json` says `done`.
- One corrupt member (~115 MB compressed) at 47.54 GB is skipped by v1; v2 reads it from the re-fetched
  patch (see Schema v2).
- Continent alias map (Oceania variants, Eurasia) and "first P30 only" for top-N-by-continent prompts.
- `find_class` needs sense control: prefer classes whose members overlap the candidate pool, and skip
  disambiguation-like alias hits; head nouns such as "animal" should map to a taxon (P171 descent) plus
  P1843 common names.
- Memory: loading every column of the full table is ~10-15 GB; use `WD.load(props=[...])` or
  `min_sitelinks=1` for the live solver. Name keys are cached per shard (first load after new shards pays
  ~3 s per shard).
- Test folders from the throughput runs (`D:\Data\krillion-solved\wikidata\test_table*`) can be moved to
  a backup folder; nothing reads them.
