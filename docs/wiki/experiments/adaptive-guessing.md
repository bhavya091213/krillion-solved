# Adaptive guessing: use each rejection as evidence

Agent: Opus, 2026-12-20. No language model anywhere. Builds on [target-500](target-500.md) (same OOF tier
probabilities `all.npz`, pools, cross-fitting by dev fold and paired bootstrap). Code: `scripts/live/points3_adaptive_*.py`;
outputs `data/live/points3/adaptive/` (git-ignored).

```
.venv\Scripts\python.exe scripts\live\points3_adaptive_data.py      # provenance + embeddings of top candidates, ~14 min (GPU pool)
.venv\Scripts\python.exe scripts\live\points3_adaptive_rows.py      # simulated rejection histories, ~10 s -> rows.npz
.venv\Scripts\python.exe scripts\live\points3_adaptive_measure.py   # dependence tables -> measure.json
.venv\Scripts\python.exe scripts\live\points3_adaptive_eval.py train   # update model per fold + all-dev model, ~1 min
.venv\Scripts\python.exe scripts\live\points3_adaptive_eval.py sim     # adaptive rounds, all prompts, ~5 min -> sim.npz
.venv\Scripts\python.exe scripts\live\points3_adaptive_report.py    # P500 / mean / round mix, paired SEs -> report.json
.venv\Scripts\python.exe scripts\live\points3_adaptive_smoke.py     # play-time API vs simulator, timing
```

## Bottom line

- **A rejection is strong evidence.** After the fixed order's first guess is rejected, the next 60 candidates
  are accepted only 0.63x as often as the tier model says (0.49x after 6 rejections, 0.45x after 11). The tier
  mix *given* acceptance stays calibrated. Candidates whose neighbour sources supplied the rejected guesses drop
  the most: 0.43x, against 0.76x for candidates from untouched sources.
- **Re-planning after every rejection with updated beliefs helps clearly at 16+ tries.** At 16 tries P(game >=
  500) goes from 6.3% to 9.4% (clean, +3.1 +- 1.2), mean game from 343 to 375, and rounds with nothing accepted
  from 29% to 22%. At 30 tries: 13.1% -> 18.7-19.7% (+5.6 to +6.6, SE 1.9). At 6 tries the gain is within noise.
- **The simple rule is as good as the learned model.** Multiplying P(accepted) by f^(share of the candidate's
  own sources that already supplied a rejection), f = 0.3, matches the LightGBM update model everywhere
  (paired difference within 1 SE at every budget and pool). Recommended: the simple rule (`mode="src"`).
- Play-time API: `points3_adaptive_play.next_guess(state, last_reply)`, about 2-3 ms per guess (source rule),
  under 9 ms worst case (learned model). Wired into `solve.py` / `play.py` with `--adaptive` (see "Integration").

## Data: which candidate came from where

`all.npz` holds only probabilities. `points3_adaptive_data.py` re-runs the same leave-one-prompt-out candidate
path (`points_data.capped_set`, unedited) for all 1,274 dev prompts and checks alignment with `all.npz`: row
counts and raw tiers match for every prompt (0 mismatches). Per prompt it keeps 260 rows (top 220 by
points-expected value e with the rule fix, plus the top 40 remaining by P(accepted)), which contain every guess
of the fixed order up to 30 tries. For each kept row: a 40-bit mask of the neighbour prompts that list it (the
40 most similar past prompts, the evaluated prompt excluded), its tier group in each, and its bge-small
embedding. Only accept / reject of our own guesses enters any feature; the evaluated prompt's tiers are labels.

## 1. Does the dependence exist? (clean pool, fixed order)

Histories: the fixed points3 `many` order (DP under the points utility, safe last try, rule fix) with its first
k guesses all rejected (the only histories that occur: the first acceptance ends the round). Rows: the top 60
remaining candidates by e. O = acceptances, E = sum of the tier model's P(accepted); SE from 300 bootstrap
resamples of prompts. "Source share" = share of the candidate's neighbour sources that listed a rejected guess;
"cos" = max embedding cosine to a rejected guess.

| O/E (SE) | k = 1 (490 prompts) | k = 3 (433) | k = 6 (381) | k = 11 (325) | reference: first guess *accepted* (84) |
|---|---|---|---|---|---|
| all top-60 remaining | 0.63 (0.03) | 0.56 (0.03) | 0.49 (0.03) | 0.45 (0.03) | 1.95 (0.19) |
| next 10 by e | 0.60 (0.03) | 0.54 (0.03) | 0.47 (0.03) | 0.43 (0.03) | 1.66 (0.14) |
| source share 0 (fresh sources) | 0.76 (0.05) | 0.70 (0.06) | 0.61 (0.07) | 0.64 (0.09) | 2.06 (0.35) |
| source share (0, 0.5] | 0.63 (0.04) | 0.59 (0.04) | 0.57 (0.04) | 0.57 (0.05) | 2.09 (0.21) |
| source share > 0.5 | 0.43 (0.04) | 0.44 (0.04) | 0.39 (0.03) | 0.35 (0.03) | 1.63 (0.25) |
| pool-only (no neighbour source) | 0.97 (0.18) | 0.89 (0.19) | 0.72 (0.13) | 0.79 (0.14) | 4.33 (0.45) |
| cos < 0.5 | 0.53 (0.05) | 0.47 (0.09) | 0.34 (0.12) | - | 1.60 (0.20) |
| cos 0.5-0.6 | 0.61 (0.04) | 0.51 (0.04) | 0.43 (0.04) | 0.39 (0.05) | 1.87 (0.18) |
| cos 0.6-0.7 | 0.70 (0.05) | 0.61 (0.04) | 0.52 (0.03) | 0.47 (0.03) | 2.07 (0.24) |
| cos >= 0.7 | 0.72 (0.10) | 0.62 (0.07) | 0.54 (0.05) | 0.47 (0.05) | 4.55 (0.66) |
| nothing in common (share 0, cos < 0.5) | 0.67 (0.08) | 0.66 (0.13) | - | - | 1.46 (0.48) |
| P(deep+ \| accepted): predicted / observed | 0.331 / 0.344 | 0.300 / 0.321 | 0.265 / 0.294 | 0.242 / 0.270 | 0.520 / 0.510 |

Reading:

- **Prompt level (the biggest effect).** One rejection of the top guess cuts the remaining acceptance rate to
  0.63x of the model's estimate, and it keeps falling with k. (For reference the model is already a little
  optimistic on these top-60 rows before any guess: pooled over both branches O/E is about 0.84; the first
  guess's outcome splits that into 1.95x vs 0.63x.) The base probabilities are calibrated on average but not
  *conditionally on the round so far*: a rejection says "the model misreads this prompt".
- **Source level.** Candidates sharing most of their sources with rejected guesses fall to 0.43x vs 0.76x for
  fresh-source candidates, and the gap widens with k (0.35x vs 0.64x at k = 11). Part of this is a fixed
  calibration difference (in the accepted reference the high-share group is also lower, 1.63x vs 2.06x), but
  relative to that reference the high-share group drops further (x0.26 vs x0.37): sources do share fate.
- **Similarity level.** In absolute terms the hypothesis fails: after a rejection, candidates *close* to the
  rejected guess hold up better than distant ones (0.72x vs 0.53x). But the accepted reference shows why: near
  neighbours of an accepted guess are accepted 4.6x as often as predicted. Relative to that, a rejection costs
  close candidates the most (x0.16 vs x0.33 for cos < 0.5). Distant candidates are weak in both branches. Net
  effect on the order: weak, and the learned model gives the cosine features almost no weight.
- **Tier calibration given acceptance holds** (and even under-predicts deep cuts slightly as k grows), so an
  update of P(accepted) alone, with the tier mix kept, is justified.
- Rows mixing the fixed and the perturbed histories (below) give the same picture, with stronger falls
  (0.59 / 0.45 / 0.38 / 0.32 at k = 1 / 3 / 6 / 11).

## 2. Update rules and the sequential policy

**Learned update** (`points3_adaptive_eval.py train`): LightGBM binary "accepted", init score = logit of the
base P(accepted), so it learns a correction. 15 features: base logit P(acc), log e, P(deep+ | acc), base rank,
k, number of sources, pool-only, share of own sources hit by a rejection, mean rejections per own source,
similarity-weighted share of fresh sources, max / mean cosine to rejected guesses, sum / max base P(acc) of the
rejected guesses, rejections credited to the most similar neighbour. Training rows (1.13M) come from three
30-guess sequences per prompt: the fixed order and two Gumbel-perturbed orders over the top 60 by e (so the model
also sees histories unlike the fixed order, as the adaptive policy diverges from it); at k in {1, 2, 3, 4, 6, 8,
11, 15, 20, 25} where all k guesses were rejected, the top 60 remaining by e. One model per dev fold trained on
the other four folds (folds are whole games), plus one on all dev prompts for play. 300 trees, 15 leaves.

Held-out log loss on the clean prompts (fixed-order histories): k = 1: 0.468 -> 0.399; k = 6: 0.429 -> 0.331;
k = 20: 0.394 -> 0.262; expected acceptances move from 7,030 to 4,885 against 4,424 observed at k = 1 (2,930 vs
2,636 at k = 6): close to calibrated, slightly high. Gain shares: log e 0.49 (mostly the level shift), max base
P(acc) among rejected 0.10, base logit 0.10, P(deep+|acc) 0.07, sum base P(acc) of rejected 0.06, fresh-source
share 0.06, rejections per own source 0.04; cosine features 0.02 together.

**Simple rule** (no learned model): after each rejection, P(accepted) x f^s, s = share of the candidate's own
neighbour sources that listed any rejected guess (0 for pool-only candidates); f in {0.85, 0.7, 0.5, 0.3, 0.15}
chosen per dev fold on the other four folds (P500 at that budget, per pool).

**Planner: the existing sequence DP, re-run after every rejection** on the updated probabilities for the tries
left (the tier mix given acceptance is kept, so e scales with P(acc)), with the safe last try and rule fix; the
first guess of the new plan is submitted. Why the DP and not a greedy one-step rule: the DP is the optimal fixed
order under the current beliefs, it reproduces the baseline exactly with no update (so every difference is the
update's), and it keeps the safe-last-try and "risky first, fallbacks later" structure that the many-tries study
found best. Re-planning without any update ("replan" below) is a control: it changes nothing measurable.
A vectorised DP (`points3_adaptive_core.dp_seq`, identical output to `points3_core.dp_all` on all tested
prompts) keeps a re-plan at about 1.5 ms.

## 3. Evaluation (fixed order vs adaptive)

All 1,274 dev prompts simulated; the only information used from the evaluated prompt is accept / reject of each
guess (and the tier on accept, which ends the round). Baseline = fixed points3 `many` order; it reproduces the
target-500 numbers (6 tries: 1.0%, mean 270; 10 tries: 3.1%, 312). P500 in % (SE), d = difference vs fixed
(paired SE), round outcome shares in %. `src CV` = simple rule with the cross-fitted factor (chosen: 0.7 at 6
tries, mostly 0.15 at 10 tries where 0.15-0.7 tie, 0.3 in every fold at 16 and 30).

| tries | policy | clean P500 | d | eval300 P500 | d | games P500 (n=152) | d | mean (clean) | none | common | rare | deep | K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | fixed | 1.0 (0.3) | - | 0.9 (0.5) | - | 1.3 | - | 270 | 36.6 | 18.1 | 16.4 | 26.5 | 2.4 |
| 6 | replan only | 1.1 | +0.1 (0.1) | 0.9 | +0.0 (0.2) | 1.3 | 0.0 | 270 | 40.6 | 13.4 | 15.9 | 27.7 | 2.4 |
| 6 | learned | 1.2 | +0.2 (0.3) | 0.9 | -0.1 (0.3) | 2.0 | +0.7 (1.5) | 274 | 36.8 | 17.2 | 15.9 | 27.5 | 2.6 |
| 6 | src CV | 1.4 | +0.4 (0.2) | 0.9 | -0.1 (0.3) | 3.9 | +2.6 (1.3) | 281 | 37.5 | 14.5 | 17.4 | 28.2 | 2.4 |
| 10 | fixed | 3.1 (0.8) | - | 2.6 (1.0) | - | 5.3 | - | 312 | 32.1 | 15.3 | 15.2 | 34.3 | 3.1 |
| 10 | replan only | 3.2 | +0.1 (0.2) | 2.8 | +0.2 (0.3) | 5.3 | 0.0 | 310 | 35.4 | 12.0 | 14.8 | 34.7 | 3.1 |
| 10 | learned | 4.3 | +1.2 (0.7) | 3.3 | +0.7 (0.9) | 9.2 | +3.9 (1.8) | 327 | 30.5 | 14.3 | 15.3 | 36.6 | 3.3 |
| 10 | src CV | 3.3 | +0.2 (0.5) | 2.8 | +0.2 (0.8) | 5.9 | +0.7 (1.1) | 316 | 32.2 | 13.9 | 16.7 | 33.8 | 3.3 |
| 10 | src f0.3 (fixed choice) | 3.9 | +0.8 (0.6) | 3.7 | +1.0 (1.0) | - | - | 324 | 30.1 | 15.9 | - | - | - |
| 16 | fixed | 6.3 (1.4) | - | 5.0 (1.7) | - | 11.2 | - | 343 | 28.9 | 12.9 | 14.6 | 39.7 | 3.8 |
| 16 | replan only | 6.4 | +0.1 (0.2) | 4.9 | -0.1 (0.3) | 11.2 | 0.0 | 342 | 31.0 | 10.6 | 14.6 | 39.9 | 3.8 |
| 16 | learned | 8.6 | +2.3 (1.2) | 7.4 | +2.4 (1.6) | 13.2 | +2.0 (2.4) | 368 | 22.8 | 14.8 | 16.4 | 43.2 | 2.8 |
| 16 | **src CV (f = 0.3)** | **9.4** | **+3.1 (1.2)** | **7.7** | **+2.7 (1.6)** | 12.5 | +1.3 (1.6) | **375** | 22.5 | 13.6 | 17.9 | 43.0 | 3.0 |
| 30 | fixed | 13.1 (2.3) | - | 11.3 (3.1) | - | 15.8 | - | 385 | 24.0 | 10.1 | 14.1 | 48.1 | 3.7 |
| 30 | replan only | 13.7 | +0.6 (0.4) | 11.3 | -0.1 (0.4) | 15.8 | 0.0 | 386 | 26.0 | 7.7 | 13.9 | 48.8 | 3.7 |
| 30 | learned | 19.7 | +6.6 (1.9) | 16.6 | +5.2 (2.4) | 24.3 | +8.6 (2.8) | 419 | 15.9 | 12.4 | 17.8 | 50.0 | 4.0 |
| 30 | src CV (f = 0.3) | 18.7 | +5.6 (1.9) | 13.8 | +2.5 (2.1) | 24.3 | +8.6 (2.5) | 414 | 17.6 | 11.3 | 17.1 | 50.2 | 3.8 |

(eval300 mean game at 16 tries: fixed 331, learned 360, src 359; at 30: 374 / 406 / 391.)

Where the gain comes from: rounds with **nothing accepted** fall from 29% to 22-23% at 16 tries and from 24% to
16-18% at 30. After a few rejections the update moves probability away from the misread neighbour cluster and
the (now lower) beliefs make the DP spend tries on safer, different-source candidates: more commons and rares
and more deep cuts at the same time. At 6 tries there are too few rejections to act on.

**Learned vs simple** (paired difference learned - src f0.3, P500): 6 tries +0.3 (0.2) / -0.0 (0.3) (clean /
eval300); 10: +0.4 (0.7) / -0.4 (1.0); 16: -0.9 (1.1) / -0.3 (1.7); 30: +1.0 (1.9) / +2.2 (2.3). No budget shows a
difference beyond noise. The one-parameter source rule captures the useful part (the model's prompt-level
deflation hardly changes a DP order on its own; the *relative* down-weight of the rejected cluster does), so the
learned model is not worth its complexity. It stays available as `mode="learned"`.

Caveats: SEs ignore the variance of the cross-fitted factor; `games` is all 152 complete games (includes the
leaky prompts); the learned model was trained on fixed and perturbed histories, not on its own (one DAgger round
was not tried); f = 0.3 was also the best single factor on the full clean pool at 16 and 30 tries (eval300: best at 16,
0.5 slightly better at 30), so the play default is mildly in-sample (the cross-fitted rows are the honest estimate).

## 4. Play-time API (`scripts/live/points3_adaptive_play.py`)

```python
import points3_adaptive_play as AP
r = policy.guesses(text, utility="many", tries=T)           # Points3Policy, unchanged
prep = AP.prepare(r, policy.S.pack, policy.S.emb, T)         # plain arrays: 260 rows, provenance, embeddings
st = AP.start_from(prep, mode="src")                         # or "learned" / "fixed"
g = AP.next_guess(st, None)                                  # first guess = the fixed order's first guess
while g is not None:
    g = AP.next_guess(st, reply_to(g))                       # 'rejected' -> next guess; accepted -> None
```

`AP.dump({round_id: prep}, path)` / `AP.load(path)` store the per-round data in one `.npz`, so the play process
needs no solver, pack or GPU (only numpy, plus LightGBM for `mode="learned"`). Factor: 0.7 at up to 7 tries, 0.3
above. Smoke test (`points3_adaptive_smoke.py`, 40 dev prompts x 6 / 16 / 30 tries x both modes, replies from
the true tiers, the 16-try case through dump / load): 240 / 240 outcomes identical to the simulator; recomputed
neighbour membership identical to `prov.npz`. Time per `next_guess`: mean 3.2 ms, p99 7.7 ms, max 8.3 ms
(both modes; simulator: source rule 1.9 ms, learned 6.1 ms per step, single thread). `prepare` is a few ms
after the first call. The first call in a fresh process took about 16 s in the smoke test: its only disk access
is gathering ~260 rows from the 2.6 GB memory-mapped `emb_answers.npy`, which lives on the D: hard disk, so a
cold page cache means hundreds of random seeks (not reproducible once the file is in the OS cache: then 1-2 ms).
`prepare` runs only in `solve.py`; `play.py` never touches the embeddings or the pack.

## Integration

```
.venv\Scripts\python.exe scripts\live\solve.py --prompts data\live\<name>.json --policy points3 --tries 16 --adaptive src
.venv\Scripts\python.exe scripts\play.py daily --guesses data\live\<name>.points3.guesses.json --adaptive data\live\<name>.points3.adaptive.npz --tries 16
```

`solve.py --adaptive src|learned|fixed` (points3 only) writes, next to the normal guesses file (kept as the
fallback), `<name>.points3.adaptive.npz`: one `prepare()` output per round id plus the mode. `prepare` uses the
policy's own rule-first output (weighted P, rule `fail` mask, rule fix when at least `tries` passers exist) and
always keeps the policy's fixed order among its rows, so the first adaptive guess equals the fixed first guess and
`--adaptive-mode fixed` replays the fixed list exactly (before this, prompts with many near-tied deep candidates
could lose fixed-order rows outside the top 220 by e). `play.py --adaptive <file>` loads the file before the
browser opens (about 10-25 ms, plus ~0.5 s to import numpy and the module), keeps one state per round, and where
it used to take `options[index]` calls `next_guess(state, None if index == 0 else "rejected")`; None ends typing
for that round. `--tries` caps the round (default: the budget the file was solved for; the 1.5 s wait between
submissions is unchanged). A missing or unreadable file, a round id not in the file, or `next_guess` raising
falls back to the fixed list for that round (answers not yet typed), with a log line. `--adaptive-mode` overrides
the stored mode. Offline check: `scripts\test_play_adaptive.py` (fake page, replies from a dev prompt's answers).

## Files

`scripts/live/points3_adaptive_core.py` (features, updaters, vectorised DP, planner, simulator),
`points3_adaptive_data.py`, `points3_adaptive_rows.py`, `points3_adaptive_measure.py`, `points3_adaptive_eval.py`,
`points3_adaptive_report.py`, `points3_adaptive_play.py`, `points3_adaptive_smoke.py`. Data in
`data/live/points3/adaptive/`: `prov.npz` (kept rows, provenance, embeddings), `rows.npz`, `measure.json`,
`upd_f0..4.txt`, `upd_all.txt`, `sim.npz`, `report.json`, logs.
