# Submission

<!-- DRAFT of 2026-12-06 for the ft-gemma entry (revised 06:10 ET to follow version 3 of the writeup). Not in the
team's fork yet. It follows the organisers' template (competition branch, commit 70cd62be9e) and states only numbers
that competition/submission.yaml holds. Lines marked TO FILL need the team lead or a rerun; TO DECIDE marks what else
is open. Decided 2026-12-06: the adapter handed in is the one at half strength. The adapter as trained is released
beside it, and its numbers are below and at the top of competition/submission.yaml. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal <!-- TO DECIDE: keep or drop -->
- Team lead: <!-- TO FILL: @github-handle -->
- Branch of the public fork that holds the final code: <!-- TO FILL, for example work -->

## What changed and why

We post-train Gemma 4 26B-A4B with Halo LoRA (rank 64, on the attention and expert projections) so that it can name
the point to click on a desktop screenshot, a skill the stock model has on fewer than half of OSWorld-G. The training
file has 30,256 rows: screenshot rows that ask for a click point, and text rows built mostly from the stock model's own
answers, kept only when an executable check passes, meant to hold its coding scores. One epoch at 1,120 tokens per
image is enough. The adapter handed in is the trained update at half strength (every lora_B halved, no further
training): it scores the same on screens as the full update and loses less on a short reasoning test. The writeup
reports every test on which the adapter is worse and what we found about why.

## Result

OSWorld-G screen grounding, share of 510 items where the predicted click falls inside the target: 52.7 percent without
the adapter, 61.8 percent with it. Conditions: greedy decoding, bfloat16, at most 48 new tokens, 1,120 soft tokens per
image, one GPU, adapter mix4-half/checkpoint-1873 (mix4/checkpoint-1873 with every lora_B halved) merged into the base
model. Both sides were answered three times by the scoring of the command below, on a machine of our own, with the same
reply on all 510 items each time (269, 269, 269 and 315, 315, 315); the adapter was
merged beforehand by `tools/merge_adapter.py`, not by Halo's script. The other points come from vLLM on the same
machine.

- OSWorld-G items correct of 510, one-command scorer: 269, then 315
- OSWorld-G items correct of 510, through vLLM: 253, then 302
- HumanEval problems passed of 164: 159, then 160
- MBPP problems passed of 500: 414, then 401 (worse: 13 fewer)
- Short reasoning test, final line correct of 172: 147, then 140 (worse: 7 fewer)
- Program requests answered with a program that runs, of 333: 190, then 218 (the stock model was answered on the
  cloud runs)

The adapter as trained (full strength), on the cloud runs: OSWorld-G 249, then 299; HumanEval 159, then 159; MBPP 414,
then 407; reasoning test 147, then 132; program requests 190, then 231.

## How to reproduce

```bash
# the stock model, then the stock model with the adapter; add --seed N (decoding is greedy)
python competition/eval_model.py --model google/gemma-4-26B-A4B-it --sets osworld
python competition/eval_model.py --model google/gemma-4-26B-A4B-it --adapter cmcdonough/halo-gemma-adapters/mix4-half/checkpoint-1873 --sets osworld
```

One GPU with 80 GB or more. Without `--sets osworld` the same command also runs the four guard tests above (add
`--data cmcdonough/halo-gemma-data`); they take far longer and run model-written code in subprocesses.
<!-- TO FILL: run.command in submission.yaml is still empty (it must also run on the base commit, which this script
does not). GPU type and minutes: not yet timed on a rented GPU; on our own machine the stock model needs 5.5 minutes
to load and 3.8 seconds per screen. The command has scored the stock model on 100 screens; with the adapter it has run
only up to the merge, against a stand-in for Halo's merge script. -->

## What it builds on

- xlangai/Jedi, layout part (Apache-2.0): 1,752 screenshots with element descriptions
- OSWorld-G benchmark (arXiv:2505.13227), used for testing only
- MBPP problems outside the test split (arXiv:2108.07732)
- Bootstrap Icons (MIT)

## Limits

At half strength the adapter is still below the stock model on our short reasoning test (140 against 147 of 172; 130
at full strength) and on MBPP (401 against 414 of 500), and it keeps only part of the full-strength adapter's gain on
program requests (218 against 231 of 333; stock model 190). Told to answer with the integer only, the tuned model stops
showing its working. The half-strength numbers come from one run on a machine of our own through vLLM, not from the
judged command. Each mixture was trained once. GSM8K and two smaller tests of our own were not run on this adapter.
OSWorld-G here is 510 of the benchmark's 564 samples.

## Acknowledgment

<!-- Each participant fills this in person, after reading the Competition Terms and the README of the branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
