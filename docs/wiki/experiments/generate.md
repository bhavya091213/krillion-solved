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

## Metaprompt (one fixed instruction distilled from all past Krillions)

Four large-model readers each studied a quarter of 1,174 development prompts (the 100 benchmark
prompts and same-text prompts held out) with their Krillions and a sample of lower tiers; a fifth
merged the drafts into `data/experiments/generate/meta/metaprompt.md` (about 1,300 words; kept out
of the repository because it quotes many answers). Small model, same 100 prompts, one agent per 20:

| Small model sees | Krillion in list | in first 10 | first | pts 1 try | pts 3 | pts 6 |
|---|---|---|---|---|---|---|
| Nothing extra | 31% | 7% | 0% | 17.1 | 18.4 | 18.4 |
| Examples from similar prompts | 40% | 22% | 7% | 56.2 | 62.2 | 65.5 |
| Metaprompt only | 30% | 23% | 6% | 53.4 | 65.3 | 65.5 |
| Metaprompt + examples | 29% | 24% | 7% | 54.5 | 68.2 | 69.6 |

The metaprompt alone matches retrieved examples; both together are +4 points (within noise). It
does not close the Krillion gap to the large model (20% first). Metaprompt arms were told not to
pad, so lists are shorter (about 40 against 52).

## Local models

Same 100 prompts, same scorer, generated on the local machine (RX 6900 XT 16 GB, Vulkan).

- Runtime: llama.cpp `llama-server` build b13549 (commit 3b72f5d93), official Windows Vulkan
  release `llama-b13549-bin-win-vulkan-x64.zip`. Settings: `-ngl 99` (all layers on GPU, 49/49 for
  12B, 35/35 for 4B), `-c 8192`, one slot, prompt cache on; temperature 0.3, max 700 output tokens.
- Models (both 4-bit Q4_K_M from Hugging Face `bartowski`):
  `google_gemma-3-12b-it-Q4_K_M.gguf` (7,300,575,264 bytes, repo `bartowski/google_gemma-3-12b-it-GGUF`)
  and `google_gemma-3-4b-it-Q4_K_M.gguf` (2,489,758,112 bytes, repo `bartowski/google_gemma-3-4b-it-GGUF`).
- Script: `scripts/experiments/generate/run_local.py`. Gemma has no system role, so the metaprompt
  goes first in the single user turn (the shared prefix is reused from the prompt cache). "ex" adds
  the four similar past prompts as one line each; "plain" is a two-sentence instruction only.

| Arm | Cands | Accepted | Krillion in list | in first 10 | first | pts 1 | pts 3 | pts 6 | s/prompt | gen tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| Large (hosted), examples | 60 | 71.5% | 65% | 52% | 20% | 63.9 | 76.8 | 77.5 | | |
| Small (hosted), metaprompt + examples | 37 | 79.6% | 29% | 24% | 7% | 54.5 | 68.2 | 69.6 | | |
| Small (hosted), metaprompt | 41 | 77.2% | 30% | 23% | 6% | 53.4 | 65.3 | 65.5 | | |
| Small (hosted), examples | 52 | 69.4% | 40% | 22% | 7% | 56.2 | 62.2 | 65.5 | | |
| Gemma 3 12B, metaprompt + examples | 58 | 44.1% | 18% | 7% | 2% | 29.1 | 43.4 | 46.7 | 8.8 | 43 |
| Gemma 3 12B, metaprompt | 56 | 42.2% | 18% | 6% | 0% | 27.6 | 40.2 | 43.4 | 8.4 | 44 |
| Gemma 3 12B, plain | 58 | 45.5% | 19% | 7% | 0% | 29.2 | 34.1 | 35.5 | 6.7 | 46 |
| Gemma 3 4B, metaprompt + examples | 45 | 41.0% | 9% | 4% | 1% | 26.9 | 35.5 | 37.5 | 5.2 | 100 |
| Gemma 3 4B, metaprompt | 41 | 39.5% | 13% | 2% | 0% | 23.3 | 32.3 | 36.1 | 4.6 | 100 |

VRAM in use by the server process: about 8.3 GB (12B), 3.0 GB (4B). 6% of 12B replies and 24-35% of
4B replies hit the 700-token cap (the 4B model often loops, repeating its list).

Reading:

- Local Gemma models are far behind the hosted small model: about 42-45% of candidates accepted
  against 77-80%, and 30-47 points at 6 tries against 66-70. Most of the gap is invalid or
  invented answers; e.g. for a Spielberg prompt the 12B model gave "Quay" (not a film) next to
  correct ones, while for a pricey-food prompt it led with Saffron and Kopi Luwak (both accepted).
- Krillions are almost absent (0-2% first guess); the 12B model finds a Krillion anywhere in its
  list on 18-19% of prompts.
- The metaprompt helps the 12B model on points at 3 and 6 tries (+6 to +11 over plain), but not on
  acceptance; examples add little (within noise).
- 4B is about twice as fast (5 s per prompt) but worse again; 12B is the smallest size worth
  considering, and even it is not good enough on its own to replace the hosted model.
