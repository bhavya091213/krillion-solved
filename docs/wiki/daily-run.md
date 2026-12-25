# Daily run

`scripts/daily_run.py` plays one day end to end and records it.

    python scripts/daily_run.py today [--pop-replay] [--force] [--dry-run] [--policy points6] [--tries 48]
    python scripts/daily_run.py archive --day N [--dry-run] [--tries 48]
    python scripts/daily_run.py report

## What `today` does

1. Reads `/api/today` (no sign-in) and writes `data/live/day-<N>.json`.
2. Stops with exit code 0 if the ledger already has a first play for the day.
3. Solves blind: the solver gets the prompt text and nothing else about the day.
4. Plays signed out in a throwaway browser, adaptive, up to 48 tries per round, as `day-<N>-first`.
5. Finishes the ledger record it began in step 4 and copies the day's files to `data/fresh/day-<N>/`.
6. With `--pop-replay`: orders the guesses by the day's answer counts, which the site sends after a
   finished game, and plays once more as `day-<N>-pop`.

Only one `today` or `archive` runs at a time. Each holds a lock on `data/fresh/daily_run.lock` until it
ends; a second one stops with a message and exit code 1. The lock goes with the process, so a lock file
left on disk blocks nothing.

If the first play is recorded but `data/fresh/` lacks the day or a play's files, the next run copies them.

It does not start within 15 minutes of the reset (05:00 UTC). `--dry-run` stops after step 3. A failure
ends with a non-zero exit code; the log is `data/live/day-<N>.daily.log`.

If a finished `day-<N>-first.replies.json` exists but is not in the ledger (played by hand), it is
recorded and marked `imported`, not played again. Its policy is taken from `--policy`, its commit is left empty.
Its budget is `--tries` if given, else 48, or 16 for old files whose replies do not name their round.

A signed-out game has no reveal, so the day's full answer list is not captured.

## Try budget and the clock

The budget is `TRIES = 48` in `daily_run.py`; `--tries N` overrides it for one run. The solver plans for the same
number the player uses, and the ledger records it. `solve.py` has the same default for points5, points6 and points7.

A try takes about 0.33 s, so 48 tries need about 16 of a round's 25 seconds. If the site is slower, `play.py` plans
each next guess for the tries that still fit (`scripts/round_clock.py`), instead of running out of time in the
middle of a longer plan. One or two slow replies cost only the time they took; three in a row count as the site's
pace. If the re-planner is not available, the solver's fixed list is played, and its safe last answer is brought
forward when one more try fits. The popularity replay's list starts with its best answers and is played in order.
`typed.json` keeps the number that fitted at each try as `fit`. Measurements:
[try-budget](experiments/try-budget.md).

## Kind terms

Kind terms (category members, classes and medical lists from the kind index) are on by default, only with
`--policy points6`. For the other policies, and with `--no-kind-terms`, both switches (`KRILLION_FACT_KINDS`,
`POINTS6_KIND_TERMS`) are cleared: points7 would score these terms with a model that was not fitted for them.
Values already set in the shell are replaced. The log's first line says which setting is in use.

## What `archive` does

For a past day, on the signed-in account: reads the prompts from the archive page without starting the
game, solves, plays as `day-<N>-archive`, and records it with its reveal. It refuses days that are in
the development data or already in `data/fresh/index.json`. If a finished `day-<N>-archive.replies.json`
exists but is not in the ledger, it is recorded and marked `imported`, and the day is not opened again.

## The ledger

`data/fresh/runs.json` (git-ignored), one record per play: day, date, kind, policy, solver options,
commit, tries budget, score, tier and tries per round, `better_than`, start and finish time, file names.

| kind | meaning | counted as a first play |
|---|---|---|
| `first` | today's game from prompt text alone | yes |
| `archive-first` | a past day from prompt text alone | yes, on its own line |
| `pop-replay` | second play, uses that day's answer counts | never |

The ledger refuses a second `first` for a day. A play made with `--force` is stored with
`forced: true`; `report` lists it but leaves it out of the averages. In `data/fresh/index.json` the
day's score and answers always come from the first play.

If the first play succeeds and the popularity replay fails, a later `today --pop-replay` stops at
step 2; the replay is not retried.

### Started and retried plays

The record is written with `status: "started"` before the game opens and becomes `"finished"` with the
result. When a run finds a started record:

- if that game did finish, its result is recorded and nothing is played again;
- if not, the old record stays, its files are renamed to `<name>.incomplete-<time>.*`, and the new play
  gets `retry: true` and an `attempt` number. It is still a blind play and still counts as the first.

`report` marks retried and unfinished plays. Unfinished ones are never averaged. If any first play was
retried, the average is printed both with and without those.

`score_uncertain: true` means a submit had no readable verdict, so the real score may be higher.
`double_accept: true` means a round had two accepted answers; only the first one counts.

### File names

The solver's outputs are copied to the play's own name before the game: `day-<N>-first.guesses.json`,
`.adaptive.npz`, `.scores.json`. The ledger lists these copies. A run with `--force` also solves under
`day-<N>-forced`, so it replaces neither them nor the day's own `day-<N>.<policy>.*` files.
Records from before this change have no `status`, `attempt` or `retry`; they are finished first attempts.

## Scheduling

`scripts/daily_run.cmd` runs `today --pop-replay` with the project's Python and appends its output to
`data/live/daily_run.out.log`. To run it every day at 09:00 local time:

    schtasks /Create /TN "Krillion daily run" /SC DAILY /ST 09:00 /TR "D:\Dev\krillion-solved\scripts\daily_run.cmd"

The solver needs about 11 GB of free memory. The PC must be on and the user logged in.
