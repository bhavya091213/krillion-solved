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
