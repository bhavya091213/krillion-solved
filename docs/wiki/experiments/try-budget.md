# Try budget and clock-aware plans

2026-12-25. No model was fitted for this. A rejected guess costs only time, and `play.py` now needs about 0.33 s
per try, so far more than 16 tries fit in a 25-second round. The daily budget is now 48 tries.

## More tries, planned for

Fold-honest replay of points6 (learned adaptive) on the 182 dev prompts of days 101-156, each plan solved for the
budget it is played with. Mean game and share of games at 500 or more; standard errors are bootstrap over prompts.

| tries | mean game | P(500+) |
|---|---|---|
| 16 | 414 +/- 17 | 16.5% +/- 5.0 |
| 24 | 443 +/- 17 | 26.7% +/- 6.3 |
| 32 | 457 +/- 15 | 32.2% +/- 6.6 |
| 48 | 482 +/- 14 | 43.7% +/- 7.5 |
| 64 | 501 | 54.5% |

On all dev prompts pooled the mean game is 363 at 16 tries, 441 at 48 and 456 at 64.

The planner opens with long shots when it believes it has many tries. A plan for 64 tries cut off at 32 scores 412
and 21%, below the 457 and 32% of a plan made for 32. So a plan must not assume more tries than will fit.

## Clock-aware re-planning

`scripts/round_clock.py` counts how many tries still fit: (25 s - 2 s safety - time since the input box appeared) /
time per try. The time per try is the median of the last 5 tries, at least 0.3 s; a game starts with five made-up
tries of 0.33 s. One or two stalls therefore cost only the time they took, while three slow replies in a row are
taken as the site's pace, which also carries over to the next round. `play.py` passes the number to the re-planner
before each try (`state["fit"]`), and the plan is made for the smaller of it and the budget left. It never goes
below one try: an open round is always played on. When time is not short, the guesses are the same as without a clock.

The solver's fixed list, used when the adaptive data is missing or fails, ends in its safe answers. When only one
more try fits, its last unused answer is played instead of the next one. The popularity replay's list starts with
its best answers and has no safe end, so it is played in order.

Same 182 prompts, one plan solved for 48 tries, but the site is slow and only N tries get in at a steady pace
(mean game and P(500+); the pace is not known before the first try):

| tries that fit | cut off at N | clock-aware | plan solved for N |
|---|---|---|---|
| 16 | 352 +/- 20, 9.4% +/- 3.3 | 406 +/- 18, 15.2% +/- 4.6 | 414 +/- 17, 16.5% +/- 5.0 |
| 24 | 377 +/- 20, 13.0% +/- 4.1 | 442 +/- 16, 26.0% +/- 6.1 | 443 +/- 17, 26.7% +/- 6.3 |
| 32 | 431 +/- 18, 25.4% +/- 5.9 | 460 +/- 16, 33.6% +/- 6.9 | 457 +/- 15, 32.2% +/- 6.6 |

With the pace known from earlier rounds it scores 404, 448 and 457.

An earlier version used the plain mean of the measured tries, so one slow reply shortened the plan for the whole
round and leaked into the next. One stall on the first try, 0.33 s per try after it:

| first reply takes | mean of tries (old) | median (now) | now minus old |
|---|---|---|---|
| no stall | 482, 43.7% | 482, 43.7% | 0 |
| 1.5 s | 480, 42.3% | 482, 43.7% | +2 +/- 4, +1.4 +/- 2.3 points |
| 3 s | 468, 35.2% | 482, 43.7% | +14 +/- 9, +8.5 +/- 5.0 points |
| 6 s | 421, 15.2% | 482, 43.7% | +61 +/- 13, +28.4 +/- 6.2 points |

With the median no round changes after such a stall. On a steadily slow site the old version scored 411, 444 and
456, so the median costs -5 +/- 8, -2 +/- 7 and +4 +/- 5 mean points there: no measurable difference. A median of
3 tries scored 406, 442 and 455; 5 was chosen beforehand because it survives two stalls. Several stalls in one round
and a site that slows down mid-round were not simulated.

## Live check, day 163

One signed-out game with a 48-try plan, on a day that had already been played. It is a check of the machinery, not
a first play, and it is not in the ledger. The solver again saw only the prompt text.

| | score | tries per round |
|---|---|---|
| first play, 16 tries | 485 | 2, 4, 1, 5, 7, 16 (nothing accepted), 1 |
| this replay, 48 tries | 545 | 9, 9, 1, 4, 12, 26, 2 |

Five deep cuts and two rares; better than 98% of players. The round that stayed empty at 16 tries was won on try 26.
Time per try: median 328 ms, worst 360 ms. The longest round took 26 tries in 8.2 of its 25 seconds, so the clock
never shortened a plan. All 63 submits were answered with status 200, in 125 ms at most; no 429 and no slowdown.
A full 48-try round has not been seen live yet. One game says nothing about the average score.
