# Kind index from medical and anatomy vocabularies (draft, 2026-12-21)

**Goal.** Wikidata's class tree is thin for many medical kinds ("sports injury" 12 rows, "nut butter" 9), so the
solver falls back to the most common answers. This experiment turns open vocabularies with a hierarchy into one
table of (kind -> members) and a lookup API. It is standalone: nothing in `scripts/facts`, `scripts/live`,
`scripts/ui` or `scripts/pool` uses it yet.

## Sources (raw files and SOURCE.txt under `D:\Data\krillion-solved\kinds\raw\<source>\`)

| source | version | licence | download | kinds | rows |
|---|---|---|---|---|---|
| MeSH descriptors + pharmacological actions | 2027 | NLM terms (free, no account) | 319 MB XML | 7,365 | 1.51 M |
| UBERON basic (is_a + part_of) | 2026-11-05 | CC BY 3.0 | 12 MB OBO | 3,751 | 0.38 M |
| Human Disease Ontology | 2026-11-30 | CC0 | 7 MB OBO | 2,464 | 0.21 M |
| Human Phenotype Ontology | 2026-12-09 | HPO licence (attribution) | 11 MB OBO | 5,917 | 0.48 M |

Skipped: SNOMED CT and UMLS (licence / account), FMA (UBERON carries FMA cross-references, used as a human-anatomy
filter instead), ATC (WHO licence is not open), ICD-10-CM (category names are diagnoses, not useful kinds).

## Schema and rules

`D:\Data\krillion-solved\kinds\index\<source>.parquet`: `source, kind_key, kind_label, kind_is_synonym,
member_key, member_label, depth, n_members`, sorted by `kind_key`. Keys use `cov_common.norm_key`. Synonyms
(MeSH entry terms, OBO EXACT synonyms) repeat the members under their own key. Kinds above 20,000 members are not
stored (none hit the cap).

- MeSH: medical trees only (A anatomy minus animal / plant / fungal structures, C, D, E, F03, H02); tree
  descendants plus pharmacological-action substances ("Antibiotics" -> 486 drugs); supplementary substances only
  with a short, digit-free name; inverted labels un-inverted ("Fractures, Bone" -> "Bone Fractures").
- UBERON: is_a kinds and "part of <X>" / "<X> part" kinds (part_of, then anything below by part_of or is_a);
  members must have an FMA xref (human anatomy).
- HPO: only below "Phenotypic abnormality"; one-word synonyms dropped ("Position" hijacked "position in soccer").

`scripts/kinds/kind_index.py`: `lookup(phrase)` and `members(phrase, max_depth=None, source=None)`; tolerant of
case, singular / plural (also before "of"), inner articles, "type of", leading filler adjectives, and
condition / disorder / disease / illness as interchangeable head nouns; a three-entry alias table (symptom, drug,
medication). Loads lazily (about 1 s).

## Dev measurement (`scripts/kinds/measure_kinds.py`, 1,274 dev prompts, head phrase from `prompt_parser`)

18 dev prompts resolve (the dev set has few medical prompts). Pooled: 16,100 members, precision 0.020, recall of
accepted answers 0.089 (rare 0.12, deep cut 0.05, Krillion 0.30), 87 accepted members not among the solver's
10,000 history candidates (69 of them rare or better), mostly from "type of injury" (MeSH Injury, 32 new) and
"disease that has a vaccine" (DOID disease, 25 new, but 12,466 members). Good: metal (prec 0.64, recall 0.84),
bone (0.24 / 0.48), medical specialty (0.16 / 0.57). Bad: everyday heads that MeSH also names (tea, milk, bed,
method, device) and anatomy labels that differ from answers ("part of a tooth").

## Known gaps

- "Sports injury" stays empty: MeSH Athletic Injuries is a leaf, and no other source has the kind. The Wikipedia
  category index is the place for it.
- Members carry only the preferred label; answers that match an entry term ("heart attack") are missed.
- Large kinds (organ 1,097, part of head 864, disease 12,466) need ranking or a depth limit before use.
- UBERON labels are technical ("manual digit 1 phalanx"); MeSH chemical names can be long.

Rebuild: `python -I scripts/kinds/build_mesh.py`, `python -I scripts/kinds/build_obo.py uberon doid hpo`, then
`python scripts/kinds/measure_kinds.py`. Tests: `python scripts/kinds/test_kind_index.py`.

## Wikipedia categories (`wpcat`, 2026-12-21)

**Source.** English Wikipedia SQL dumps 20261201 (`linktarget`, `page`, `categorylinks`; 6.5 GB gzip, CC BY-SA
4.0), stream-parsed as data (`scripts/kinds/wpcat_sqlparse.py`: column order from CREATE TABLE, one regex per
tuple). DBpedia's category files (2022.12, about 340 MB) would have been lighter, but every download link the
databus listed returned 404. Raw files and `SOURCE.txt` in `D:\Data\krillion-solved\kinds\raw\wpcat\`.

**Category -> kind** (`wpcat_names.py`): meta / maintenance / year / people / works categories dropped by name,
hidden categories dropped by membership; "X by Y" is a container (never a kind, traversed); head phrase = text
before the first preposition, last word singularised, tail kept ("cocktail with gin"); "Types of X" ->
"type of x" + synonyms "x", "x type"; "A and B Zs" -> "a and b z" + synonyms "a z", "b z"; compound "... shapes /
varieties / cultivars" also registers the rest. Per key the best category rank wins (plural set category >
synonym > singular topic category).
**Members** (`wpcat_build.py`): depth 1 = article in the category; depth 2 = article in a subcategory with the
same singular head noun ("French cheeses" under "Cheeses"), reached through up to 2 containers. Cap 2: deeper
levels and a shared-modifier rule both pulled in events, drinks and organisations. Dropped: redirects,
disambiguation / set-index pages, people, list / "X in Y" pages, the topic article itself; categories whose
articles are mostly people; categories with < 5 raw articles (so an empty "Korean soups" cannot claim the key);
kinds outside 5..3,000 members. Result: 415,893 kind keys (6,307 synonyms), 17.7M rows (9.1M at depth 1), `index/wpcat.parquet` 0.3 GB.

**Dev measurement** (`wpcat_measure.py`, 1,274 dev prompts; report `kinds\reports\wpcat_measure.json`). 472
prompts resolve (27 only after dropping the leading demonym). Precision = members that are accepted answers.

| | members | hits | precision micro / macro | recall plankton / schooler / rare / deepcut / krillion |
|---|---|---|---|---|
| depth 1 | 20,917 | 5,127 | 24.5% / 12.9% | 12.0 / 8.7 / 3.8 / 0.5 / 7.9% |
| depth <= 2 | 250,560 | 24,945 | 10.0% / 15.7% | 39.9 / 32.7 / 16.6 / 2.8 / 32.9% |

New reach (accepted members not among the points6 candidates: 10,000 history candidates + fact terms; only the
82 resolved prompts that have a points6 round): depth 1 162 of 1,335 hits, depth 2 2,690 of 6,778 (14 krillion,
387 rare, 2,217 deepcut). Best prompts: fixed sets (landlocked country, NFL team, chemical element, brass
instrument, shade of blue). Worst: spelling prompts whose head is "English word", and broad heads (city, animal,
national park) where the prompt's clause does the selecting. Excluding "X in <place>" subcategories at depth 2
lowered krillion recall 34% -> 28% (earlier build) without a precision gain, so it is not used.

Hand-typed kinds (members): sports injury 36, nut butter 6, fermented food 139, Japanese noodle 12, Korean soup 46, Thai curry 17,
Chinese dumpling 21, street food 155, cocktail 362, knot 229, card game 759, martial art 232 (some events), typeface 507, cheese
523, dog breed 636. No hit: pasta shape (Wikipedia has "Types of pasta" only), Indonesian
dish (only the topic category "Indonesian cuisine"), Filipino dessert (category is named "Philippine ...": a
demonym alias table would fix it).

Rebuild: downloads per `SOURCE.txt`, then `python scripts/kinds/wpcat_extract.py` (40 min, one pass per dump),
`python scripts/kinds/wpcat_build.py` (4 min, about 5 GB RAM), `python scripts/kinds/wpcat_measure.py`.
Tests: `python scripts/kinds/test_wpcat.py`. Not wired into the solver.
