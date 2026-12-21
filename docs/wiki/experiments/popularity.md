# popularity: replaying a day from its answer-popularity list

Agent: Opus, 2026-12-21. Draft. No language model. Data: days 158 and 159 under `data/fresh/` (fresh days; nothing
here refits points5 / points6). The only labels are day 158's reveal (7 prompts) and the tiers of our own accepted
guesses on day 159.

## Bottom line

- After a daily game is finished the site serves `/api/answer-popularity`: per prompt, every answer players gave
  that day with a pick count. In the saved replies it appears only after the last submit (never during play), so it
  can be used only for a **replay**, not the day's first play.
- **Every listed answer is an accepted answer**: day 158, 59,072 of 59,072 listed strings are reveal answers, all
  exact string matches. The list holds every plankton, schooler and Krillion and 1,923 of 1,924 rares, but only
  57% of deep cuts (56,911 of 99,920).
- **Pick count orders tiers but does not set them.** Rarely picked answers are almost always deep cuts: of 26,265
  answers picked by fewer than 10 players, all were deep cuts; under 100 picks, 99.9%. Higher up the ranges overlap
  (deep cuts reach 2.3% of a prompt's picks; a rare had only 16 picks).
- **So a replay is easy to win: guess the least picked listed answer.** On day 158, leave-one-prompt-out, the first
  guess was a deep cut in all 7 rounds (and so were guesses 2-5): **595**, the most possible without Krillions.
  The best points-policy replay that day also scored 595 (fifth signed-out replay), others 520 / 545.
  Solving from the day's earliest snapshot (15:00 UTC) instead of the latest gives the same 595.
- **The Krillion cannot be read from the count.** Its pick share (0.5-0.9%, count rank 11-49) sits among rares and
  schoolers. One extra signal exists: its share **grows during the day** faster than almost any other popular
  answer (11.5 hours apart: growth rank 1, 1, 2, 2, 2, 4, 25 among each prompt's 100 most picked), probably
  players learning it. Growth over 30 minutes to 2 hours does not show it. Even at 2 of 7 it is far below the
  roughly 60% certainty a Krillion bet needs to beat a sure 85, so it is reported, not used.

## Data

`/api/answer-popularity` body: `{date, asOf, prompts: {p1: {answer: count}, ...}}`, nothing else (no tier, no
flag). Counts grow all day (day 158: about 2.8M picks per prompt at 15:00 UTC, 6.8M by 02:20 the next night) and new
answers keep appearing (p1: 13,215 -> 14,786 answers), but the order hardly moves (Spearman 0.95-0.99 between
those two snapshots). Each play saved 7-9 snapshots, 30-60 s apart, after the game ended. Day 159 has 30 to 7,242
answers per prompt; one prompt ("top 5 by population in its continent") lists only 30 answers, a closed set.

`/api/submit` replies of accepted guesses carry `answer` and `tier` (plus a signed receipt that is never read or
copied). On day 158 all 39 accepted guesses across six plays had the reveal's tier; those tiers can be reused.

## Count -> tier (day 158, all 59,072 listed answers)

| picks | n | common | rare | deep | Krillion |
|---|---|---|---|---|---|
| 1-9 | 26,265 | 0 | 0 | 100% | 0 |
| 10-99 | 19,516 | 0 | 0.1% | 99.9% | 0 |
| 100-999 | 9,812 | 0.04% | 5% | 95% | 0 |
| 1,000-9,999 | 2,815 | 1.7% | 36% | 63% | 0 |
| 10,000-29,999 | 378 | 16% | 67% | 17% | 0 |
| 30,000+ | 286 | 52% | 44% | 1.7% | 2.4% |

Model (`pop_core.py`): two 1-D tables, P(class | log pick share bin) and P(class | popularity quantile bin), averaged,
classes as in the tier model (common = plankton / tooclever / schooler). Leave one prompt out, argmax:

| true \ predicted | common | rare | deep | Krillion |
|---|---|---|---|---|
| common | 98 | 128 | 34 | 0 |
| rare | 62 | 538 | 1,323 | 0 |
| deep | 2 | 271 | 56,609 | 0 |
| Krillion | 2 | 5 | 0 | 0 |

Mean log-loss per answer: share table 0.107, quantile table 0.112, average 0.100. Within a prompt both features fall
with count, so the order is just least picked first; the tables only set the expected points. Checked against the
8 distinct accepted guesses of the day-159 plays (not used in fitting): 7 classes right; the closed 30-answer set is
the weak case (a schooler at rank 13 of 30 predicted deep).

## Method (`pop_solve.py`)

Expected points per listed answer = P(accepted) (1.0, from the 59,072-of-59,072 result) x the class mix x class
points (common 26.7, the day-158 average). Optional: the points5 tier model's split for answers among its candidates,
folded in naive-Bayes style (`--scorer all|dev`). Answers we already saw accepted that day (`--known` replies files)
get their exact tier points, so a known deep cut (85) or Krillion (100) goes first. Ties within 0.1 point go to plain
ASCII strings, then fewest picks, then shortest. Up to 16 guesses, distinct by key, in the points6 guesses format.

What the tier model adds: nothing measurable on day 158 (595 either way; it changes which deep cut is chosen). It
knows only 250-1,800 of each prompt's listed answers, gives the true Krillion P(Krillion) under 0.05 in every round,
and costs a model load (1 s warm, about 2.5 min cold). Off by default.

## Day 159 replay file

`data/live/day-159.pop.guesses.json`, with `--known` from the three day-159 plays: six rounds open with a deep cut
we already had accepted that day (expected 85), one with a listed answer picked once (expected 85.0 from the table).
In the closed set the opener is a known deep cut; without `--known` it would be the least picked member at an
expected 67.7.

## Run

    .venv\Scripts\python.exe scripts\live\pop_extract.py data\fresh\day-159\day-159-points6.replies.json
    .venv\Scripts\python.exe scripts\live\pop_solve.py fit                      # tables from day 158 -> data\models\pop\model.json
    .venv\Scripts\python.exe scripts\live\pop_solve.py solve --prompts data\fresh\day-159\day-159.json ^
        --popularity data\fresh\day-159\day-159.popularity.json --out data\live\day-159.pop.guesses.json ^
        --known data\fresh\day-159\day-159-points3a.replies.json data\fresh\day-159\day-159-points5.replies.json data\fresh\day-159\day-159-points6.replies.json
    .venv\Scripts\python.exe scripts\live\pop_eval.py [--scorer all] [--early data\fresh\day-158\day-158.replies.json]
    .venv\Scripts\python.exe scripts\live\test_pop_solve.py

## Caveats

- One labelled day, 7 prompts. The deep-cut-at-low-count pattern holds in every one of them, and the predicted class was
  right for all 6 day-159 checks outside the closed set, but a prompt whose list is mostly common answers (a closed set) is untested at the
  low end.
- Replays only: the list appears after the day's game. A replay score is not a first-play score.
- Typing: least-picked answers can be long or unusual strings; the order prefers plain ASCII and short ones, and a
  rejected guess is free, but a real-game check is still to come.

## Day 159 live replay (2026-12-21)

Played once, signed out, with the inputs a first play would leave behind: the popularity snapshot from the day's
first play (05:34 UTC, 30 to 4,461 answers per prompt) and that play's own accepted answers as `--known`.
Result: **595** — seven deep cuts, each accepted on try 1, better than 99.8% of players. Three openers were deep
cuts the first play had already found; four were new, chosen from counts alone (three with a single pick, and the
least-picked member of the 30-answer closed set, which the table had put at 67.7 expected points). So the typing
caveat did not bite on this day, and the closed-set low end held once.

The same thing through the solver: `solve.py --prompts <day>.json --policy pop --tries 16 --replies <first play's replies file>`.

This is the fourth play of day 159 and a replay that has read the day's answers; it says nothing about first-play strength.
