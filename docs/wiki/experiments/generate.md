# Candidate generation by a chat model

Question: can a language model supply on-topic candidates from the prompt text alone, how small can
it be, and what should the prompt contain? Code: `scripts/experiments/generate/`.

## Setup

- 100 development prompts, a third each from answer sets under 100, 100-999 and 1,000+.
- Each generator writes up to 60 candidates per prompt, best first, without seeing the answer list.
- "With examples": the prompt also shows the 4 most similar other development prompts with a few
  of their Krillion, deep-cut and rare answers (what a live solver can look up from history).
- Scored against the true answer list: typing the list in order, the first accepted answer ends
  the round.
- Large = Fable, small = Haiku, both as stand-ins for model size, not local models.

## Result (100 prompts)

| Arm | Accepted | Deep cut+ | Krillion in list | in first 10 | first | pts 1 try | pts 6 tries |
|---|---|---|---|---|---|---|---|
| Large, with examples | 71.5% | 36.8% | 65% | 52% | 20% | 63.9 | 77.5 |
| Small, with examples | 69.4% | 22.3% | 40% | 22% | 7% | 56.2 | 65.5 |
| Small, no examples | 77.3% | 17.8% | 31% | 7% | 0% | 17.1 | 18.4 |

For scale, history-only solvers on 300 other development prompts at 6 tries: Krillion order 22.9,
points policy 36.0.

## Reading

- Examples from similar past prompts fix the ordering: without them the small model leads with
  well-known answers (17 points on the first try against 56).
- Size buys Krillions (20% first guess against 7%) more than points (77.5 against 65.5).
- Large model holds up on the largest answer sets (15% first-guess Krillion at 1,000+), where the
  trained ranker scored 0.

## Caveats

- The no-examples arm was produced by one agent for all 100 prompts, the others by one agent per
  20, so part of its deficit may be fatigue, not the missing examples.
- A chat model may have seen these past games; fresh days are the clean test.
- 100 prompts: differences of a few points are noise.
