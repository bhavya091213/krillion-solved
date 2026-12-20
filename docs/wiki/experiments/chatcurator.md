# Chat curator: can a chat model pick the Krillion?

**Hypothesis.** The answer lists and tiers were probably written by a chat model, so a chat model
(Claude Opus, used directly as the "curator imitator") should pick the Krillion from the accepted
list much better than our trained ranker.

## Protocol (blind)

1. `scripts/experiments/chatcurator/make_blind.py` (seed 20261220) drew 60 development prompts
   that have a Krillion: 30 with under 100 answers ("small", pool 382) and 30 with 100-250 answers
   ("mid", pool 229). It wrote `data/experiments/chatcurator/blind.json` (id, text, answers sorted
   alphabetically; no tiers, no quips) and `key.json` (the Krillion answers).
2. The model read `blind.json` in chunks of 5-10 prompts (`show.py`) and committed 5 ranked
   guesses with a one-line reason each for all 60 prompts (`picks.json`) before anything was scored.
   The aim was "the single most satisfying answer: one nearly nobody would say, but that people
   recognise as right once they see it".
3. `score.py` was run once. It compares against our ranker (`combine/scores_lm4.npy`, out-of-fold)
   on the same 60 prompts, and against the exact random expectation.

**Did the blindness hold?** Mostly. The model never opened `key.json`, the tiers or quips, or the
ranker's picks before scoring. Two things leaked in anyway:
- "Red Deer" is one of the example Krillions in `experiment-brief.md`, which the model read before
  picking. It was the model's top pick for the Canada-cities prompt and it hit. Without that prompt,
  small-stratum top-1 would be 4/29 (13.8%).
- The user mentioned that "Antigua and Barbuda" seems to be a Krillion often. The model used that
  as a weak prior on two flag prompts, and it missed both times.

## Results (60 prompts, top-1 / top-5 hit rate in %)

| stratum | n | chat model @1 | chat model @5 | ranker @1 | ranker @5 | random @1 | random @5 |
|---|---|---|---|---|---|---|---|
| small (<100) | 30 | 16.7 | 46.7 | 23.3 | 40.0 | 2.6 | 12.5 |
| mid (100-250) | 30 | **20.0** | **53.3** | 3.3 | 20.0 | 0.9 | 4.5 |
| all | 60 | 18.3 | 50.0 | 13.3 | 30.0 | 1.7 | 8.5 |

Post hoc (rule picked after seeing the results): reordering the model's 5 guesses by the ranker's
score gives **25.0% top-1** (small 26.7, mid 23.3).

With n=30 per stratum, one hit is 3.3 points, so the small-stratum gap (16.7 vs 23.3) is noise. The
mid-stratum gap (20.0 vs 3.3, and 53 vs 20 for top-5) is large. The two methods are almost
disjoint: of the 11 chat top-1 hits and the 8 ranker top-1 hits, only one is shared.

## What the curator's taste seems to be (from the hits and misses)

Each of these is a pattern that can be tested on the dev folds with a feature or a small model.

1. **Plain members, not trick answers.** Every loophole pick missed: constituent countries for
   "smaller than Belgium", a lunar mare for "sea", a mythical knot, a French name used to dodge a
   letter, a "City" suffix used for a sound. The Krillion is a plain, fully valid member (Lesotho,
   Sea of Marmara, Grief knot, Djibouti). *Feature idea:* flag answers that qualify only through
   alternate naming or a technicality, and down-weight them.
2. **Not the meme answer.** Where the model chose the internet-famous oddity (the joke villain, the
   sitcom's fake holiday, a fan-favourite one-off character, a cult regional sauce, a notorious
   flop), the Krillion was a quieter deep member of the same list (Egghead, Up Helly Aa, Gabbo,
   Sauce nantua, Allegro). *Feature idea:* use a pageview or meme-fame band and penalise the very
   top of the "weird but famous" range.
3. **Answers that only just qualify.** Many hits sit right at the edge of the prompt's condition:
   a country barely smaller than the threshold, a country on the edge of the region, a country
   whose glaciers were only recently recognised, flags where the asked-for colour is a thin stripe,
   a weather phenomenon that is still disputed. *Feature idea:* for prompts with numbers or
   regions, measure how close the answer is to the threshold, or have a model rate "how borderline
   is membership".
4. **Place names inside the answer.** Several Krillions carry a place name: Sea of Marmara,
   Vacherin Mont d'Or, Chettinad chicken, Gentile da Fabriano, Sauce nantua, Up Helly Aa.
   *Feature idea:* match answers against a place-name list (cheap).
5. **Animals, when the category allows a crossover.** In word and miscellaneous prompts the Krillion
   is often an animal: manul, manumea, pistol shrimp, a nutmeg snail, a leaf-tailed gecko, Red Deer.
   *Feature idea:* flag answers that are or contain an animal name (WordNet animal hypernym),
   especially for prompts that are not about animals.
6. **Old, early and forgotten.** The first Best Picture winner, an early Rodgers and Hammerstein
   flop, the slide rule, rocket mail, an emperor known from one coin, an early-Renaissance painter,
   a 1960s TV villain, a vintage cereal, a first-episode monster. *Feature idea:* a "historical or
   vintage" score from Wikipedia category years, or a small LM asked "is this old-fashioned or
   first-of-its-kind?".
7. **The shortlist is easy, the final choice is hard.** The model's wrong top-1 picks had a curator
   quip 20% of the time (10/49), against 2.3% for non-Krillion answers in the same lists. So the
   model reliably finds answers the curator also found remarkable, but then picks the wrong one
   among them. Top-5 is 50%. *Training idea:* two stages. A model (chat or a distilled small model)
   builds a shortlist, then a tie-breaker trained on quip-flagged versus Krillion answers makes the
   final pick. Quip flags are a training target only, never an input.
8. **The two methods fail in different places.** The ranker wins on small lists, where rarity
   signals are informative (it found the one-coin emperor, the Tuvalu capital, the renamed country).
   The chat model wins on 100-250-answer lists, where rarity is common and taste decides.
   Combining them (post hoc rerank: 25% top-1) is the obvious next step. To keep the final system a
   small local model, distil the chat model's shortlist judgments into a small cross-encoder.

## Files and how to reproduce

- `scripts/experiments/chatcurator/make_blind.py`: builds `blind.json` and `key.json`.
- `scripts/experiments/chatcurator/show.py START END`: prints blind prompts compactly.
- `scripts/experiments/chatcurator/score.py`: prints the table and writes `results.json`
  (per-prompt details, for analysis only).
- `data/experiments/chatcurator/picks.json`: the committed guesses, with a reason for each
  (the per-chunk drafts are in `parts/`).

```
.venv\Scripts\python scripts\experiments\chatcurator\make_blind.py
.venv\Scripts\python scripts\experiments\chatcurator\score.py
```

**Caveats.** There is one chat-model run on 60 prompts, so the noise band is wide: about ±10
points on top-1 for each stratum. The Red Deer leak is described above. The observations come
after the fact from 60 prompts and still need checking on the full dev set before anyone trusts
them.
