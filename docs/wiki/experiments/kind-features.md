# Kind features: answers of the wrong kind (points5, draft)

Agent: Opus, 2026-12-21. No language model, no locked-test prompt scored, no `data/fresh/`. Follows
[refit-points5](refit-points5.md) (harness, pools, `hardera`) and [leak-fix](leak-fix.md) (fold-honest history).
Code: `scripts/live/points5_kind.py`, `points5_kind_fit.py`, `points5_kind_eval.py` (new files only). Data:
`data/live/points5/kind_*.npz`, `kind_heads.npz`, `oof_hardera_kind*.npz`, `kind_measure_*.json`, `kind_fit.log`;
models `data/models/points5_kind/` (CV and forward splits only; no serving pack yet).

## Bottom line

- **The defect is real and large.** Candidates are FOREIGN when every source prompt that lists them has a different
  head noun than the query ("common sports injury" -> head `injury`; sports come from prompts with head `sport`).
  On `hardera`, **53% of the 16 tries on the primary pool R are foreign** (54% pooled); 76% of R prompts have at
  least one. They are mis-calibrated by group: foreign tries predicted 0.199 accepted, observed 0.166 (R) / 0.125
  (pooled); same-kind tries predicted 0.218, observed 0.347 (R) / 0.253 (pooled). The model under-rates same-kind
  answers and over-rates foreign ones.
- **`hardera_kind`** (hardera + 5 kind features, same rows, hard masks and era weights) on archive days 101-156,
  16 tries: **12.4% / 392 vs 9.6% / 374 (+2.8 +- 3.3 P500, +18.7 +- 16.4 mean)**. 10 tries: +2.8 +- 1.9, +25.6 +- 16.0.
  Pooled dev, 16 tries: 3.8 / 324 (+0.2 +- 0.5, +5.0 +- 6.4); 10 tries +13.7 +- 6.4 mean, 6 tries +12.0 +- 6.5.
  Forward-in-time (42 prompts, days 121-156, 16 tries): 9.4 / 377 vs 12.2 / 385 (-2.9 +- 6.7, -8 +- 31): noise,
  opposite sign. **Same direction as the refit gain, under 1.2 SE on the primary metric: suggestive, not proven.**
- **Foreign-kind tries drop clearly:** R 52.8% -> 39.1% of tries, prompts with any foreign try 76% -> 62%; pooled
  54.0% -> 44.5%; forward 47.8% -> 40.3%. Observed acceptance of the 16 tries: R 0.248 -> 0.261, pooled 0.182 -> 0.191.

## Features (`points5_kind.py`)

Head phrase = `prompt_parser.head_phrase` (the project's rule parser, parentheses dropped); head noun = its singular
last word, or the word after `type/kind/breed/... of`. Head phrases embedded once with the project encoder (CPU).
Per (prompt, candidate), over the candidate's source neighbours (the split's 40 nearest history prompts whose list
holds it; the scored prompt and its twins excluded):

| column | meaning |
|---|---|
| `kind_best` | max cos(query head phrase, source head phrase); NaN if pool-only |
| `kind_wmean` | neighbour-similarity-weighted mean of the same |
| `kind_same` | share of source neighbours with the query's head noun |
| `kind_same_sim` | best prompt similarity among same-head sources (0 if none) |
| `kind_cand` | cos(candidate embedding, query head phrase) |

Only prompt texts and fold-honest history membership are used. Gain ranking (all splits): `kind_best` >> `kind_wmean`
~ `kind_same_sim` > `kind_cand` > `kind_same`. Build: 80 s for six splits.

The acceptance (cap) model was not refitted: it only cuts the union to 10,000, and changing it means rebuilding all
rows (about 70 min). The shown P(accepted) is the tier model's, which is where the defect sits.

## Examples (R, accepted tries in 16, before -> after)

- "Name any Pokémon": 4 -> 13 (spin-off game titles replaced by Pokémon names).
- "Name a team sport (no esports, ...)": 4 -> 12.
- "Name a Latin American dish": 3 -> 11.
- Loss: "Name a part of the human head": 10 -> 0 (the right answers come from anatomy prompts with other
  heads, bone / muscle / nerve, while the head noun here is `head`, so true sources look foreign).
- Prompts per R: 68 gain accepted tries, 51 lose.

Known weakness: generic heads (`something`, `word`, `thing`) count as "same kind" for any `Name something ...`
prompt; the exact-noun test misses synonyms (nation / country). `kind_best` (embedding) carries most of the signal.

## Serving (not done; live default unchanged)

To serve: (1) `kind` columns for `rows_serve.npz` (split None) and `rows_serve_all.npz` (split "all") with
`KindFeat`; (2) a `points5_serve.train` path that appends them and writes `multi5_serve.txt` + `meta.json`
(`features` = 34 + `KD.KIND`) to a new pack dir (`points5_kind/`, `points5_kind_all/`), accept/update models copied;
(3) in `Scorer`: compute the query's head phrase / noun / embedding from the text, build `KindFeat` on the pack's
`Hist5`, and in `points5_rulefirst.score` append the 5 columns after `fh.features5` (column lookup must not go through
`P5.FEATURES.index`), behind an option off by default. The learned adaptive update is fitted on `hardera`'s P and
would need refitting or a check.
