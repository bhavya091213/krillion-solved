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

## Paired test, ablations, serving (2026-12-21, second pass)

Code: `points5_kind_paired.py` (paired per-prompt test), `points5_kind2.py` (ablations), `points5_kind_serve.py`
(serving), `test_points5_kind_serve.py`; `points5_kind_fit.py` gained `--kind/--variant` (defaults unchanged).
Data: `paired_hardera_<v>.json`, `kind_{gen,soft}_<split>.npz` (+ `_cal.json`), `kind_soft_serve[_all].npz`,
`kind2_run.log`, `kind_serve_build.log`; models `points5_kind/multi5_hardera_kind_{gen,soft}_<split>.txt`.

**Paired test** (same prompts, 16 tries, OOF; mean per-prompt difference vs `hardera`, 95% bootstrap over prompts,
2000 draws). `real` = realised round points, `acc` = round accepted.

| variant | R (101-156, n=182) real / acc | all dev (1274) real / acc | fwd (42) real / acc |
|---|---|---|---|
| hardera_kind | +2.7 [-2.0, +7.3] / +.044 [-.011, +.099] | +0.7 [-1.2, +2.5] / +.013 | -1.2 [-10.4, +7.7] / 0 |
| hardera_kind_gen | +0.1 [-4.5, +4.9] / 0 | -0.2 [-2.1, +1.6] / +.007 | +5.5 [-4.4, +14.8] / +.071 |
| hardera_kind_soft | **+5.1 [+0.8, +9.3] / +.071 [+.022, +.121]** | +1.0 [-0.8, +2.7] / +.018 | +3.0 [-7.3, +12.6] / 0 |

Accepted tries in 16 rise on all dev for every variant (+0.12 to +0.14, intervals above 0); the tier of the first
accepted try does not move (+-0.03). The model's own expected points rise +1.6 (R) for `hardera_kind`.

- `gen` (generic heads = no kind information; generic = heads, >= 3 training prompts, whose same-head pairs share
  answers below the 25th percentile; per split, training prompts only; e.g. something, word, way, object, film,
  person): no help on R; dropped.
- `soft` (same kind if head-phrase cos >= tau, tau = the smallest grid value where different-noun training pairs
  share answers as much as a median head's same-noun pairs; tau = 0.9 in 4 of 6 splits, 0.85 / 0.95 in the others):
  only the R interval excludes 0. Caveat: tau 0.9 changes very few sources, so most of the gap to `hardera_kind`
  (+2.7) is probably fit-to-fit variance; three variants were tried on the same R prompts.
- `gs` (both) not run (gen did not help). Cap model with kind features not rebuilt (budget); next step if pursued.

**Serving (OFF by default).** Packs `data/models/points5_kind/` and `points5_kind_all/` (`multi5_serve.txt`,
hardera recipe + 5 kind columns, mode `soft`; `meta.json` has `kind_mode`/`kind_cal`; `accept_serve.txt`
and `upd_all.txt` copied unchanged: the learned adaptive update was not refitted). Turn on with `KRILLION_KIND=1`,
`Scorer(kind=True)` or `solve.py --policy points6 --kind-features`. `points5_rulefirst.score(extra=...)` appends the
query's kind columns (head from the text, head embedding with the Scorer's encoder, the 40 neighbours generation
found). Serve cost +0.03 s per prompt (0.59 -> 0.62 s, all history). Checks: serve columns equal training columns
(test); `solve.py --policy points6 --adaptive learned` on 6 made-up prompts, HEAD code vs new code with the option
off: guesses and adaptive files byte-identical (only the timing field differs); `test_points5_solve.py`,
`test_points6_solve.py` pass. Full-stack points6 evaluation with the option on: not done (needs `rounds.pkl` rebuilt
with the kind tier model).

Hand-typed (all history, top by P(accepted), off -> on): "common sports injury" loses the sports (Lacrosse, Baseball,
Handball) for Sprain, Concussion, Bruise; "team sport" gains club names (1. FC Köln, Milwaukee Brewers): a new
foreign-kind error, the head `team sport` sits close to `team`; "part of the human head" stays anatomy.

**Recommendation:** the soft variant clears the stated bar only nominally (R interval just above 0, all dev not
dropping, multiplicity and fit variance unaccounted). Keep it off; re-check with a second seed / the cap model
before switching.

## Serving notes (first pass)

To serve: (1) `kind` columns for `rows_serve.npz` (split None) and `rows_serve_all.npz` (split "all") with
`KindFeat`; (2) a `points5_serve.train` path that appends them and writes `multi5_serve.txt` + `meta.json`
(`features` = 34 + `KD.KIND`) to a new pack dir (`points5_kind/`, `points5_kind_all/`), accept/update models copied;
(3) in `Scorer`: compute the query's head phrase / noun / embedding from the text, build `KindFeat` on the pack's
`Hist5`, and in `points5_rulefirst.score` append the 5 columns after `fh.features5` (column lookup must not go through
`P5.FEATURES.index`), behind an option off by default. The learned adaptive update is fitted on `hardera`'s P and
would need refitting or a check.
