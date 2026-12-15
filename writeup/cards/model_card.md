---
# DRAFT of 2026-12-06 for the README.md of the public adapter repository. Lines marked TO FILL or TO DECIDE are open.
license: apache-2.0            # TO DECIDE: the base model is released under Apache-2.0
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: image-text-to-text
language:
- en
tags:
- lora
- halo
- gui-grounding
- screen-grounding
- white-circle-halo-competition
datasets:
- cmcdonough/halo-gemma-data   # TO FILL: the public dataset repository
---

# Gemma 4 26B-A4B: a LoRA adapter for finding controls on desktop screenshots

This adapter was made for the **White Circle Halo Competition** (track `ft-gemma`). It post-trains
[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) with
[Halo](https://github.com/whitecircle/halo) 1.3.0.

Given a desktop screenshot and an instruction, the tuned model names the point to click as `{"x": N, "y": N}` on a
0 to 1000 scale. The writeup reports every test we ran, including the ones on which the adapter is worse than the
stock model: <!-- TO FILL: address of the writeup -->.

## Files

| Folder | What it is |
|---|---|
| `mix4-half/checkpoint-1873` | **The adapter handed in.** The trained update at half strength: every `lora_B` multiplied by 0.5, with no further training. `scale_recipe.json` records the step. |
| `mix4/checkpoint-1873` | The adapter as trained (full strength). |

Both are LoRA of rank 64 (alpha 128, dropout 0.05) on the attention projections and, through Halo's expert variant of
LoRA, on the experts' feed-forward projections. The vision tower is not adapted. Each holds 350 tensors (7.7 GB).

Why half strength: the gain on screens is complete at half of the trained update, while the loss on a short reasoning
test keeps growing up to full strength. The table below gives both.

## Results

Items correct. Every model answers the same prompts with greedy decoding in bfloat16, with 1,120 tokens per image.

| Test | Stock model | This adapter (half strength) | Adapter as trained |
|---|---|---|---|
| OSWorld-G screen grounding, of 510, one-command scorer | 269 | **315** | not run |
| OSWorld-G screen grounding, of 510, through vLLM | 253 | 302 | 297 |
| HumanEval, of 164 | 159 | 160 | 159 (a) |
| MBPP test split, of 500 | 414 | 401 | 407 (a) |
| Short reasoning test, of 172 | 147 | 140 | 130 |
| Program requests answered with a program that runs, of 333 | 190 (a) | 218 | 231 (a) |

The first row comes from the entry's scorer, `competition/eval_model.py`, on a machine of our own, three runs per side with the same
reply on every item.
The other numbers without a mark were measured on the same machine through vLLM. (a) marks numbers from our cloud runs
through transformers; on that path the stock model scores 249 and the adapter as trained 299 on OSWorld-G, and 147 and
132 on the reasoning test. The same model scores up to twenty items apart on OSWorld-G across the three paths, so
compare within a row and expect the level to move on other hardware; the gain from the adapter is 44 to 50 items on
each. OSWorld-G here is the 510 items of the released file, not the 564 samples of the benchmark's paper.

## How to use it

Merge the adapter into the base model with Halo's merge script, then load the merged folder with transformers:

```bash
# inside a Halo checkout (or the public Halo image); ADAPTER is a local copy of mix4-half/checkpoint-1873
python scripts/after_training/merge_peft_adapters.py --adapter_dir ADAPTER --output_dir merged
```

The merge reads the base model's location from `base_model_name_or_path` in `adapter_config.json`. We merged these
adapters with Halo's script and with our own `tools/merge_adapter.py`; we have not tested loading them with PEFT alone.

To score the stock model and the adapter with one command (it downloads both, merges, and answers OSWorld-G):

```bash
python competition/eval_model.py --model google/gemma-4-26B-A4B-it --sets osworld
python competition/eval_model.py --model google/gemma-4-26B-A4B-it --adapter cmcdonough/halo-gemma-adapters/mix4-half/checkpoint-1873 --sets osworld
```

The prompt for a screenshot is `Task: ` and the instruction, then on a new line
`Reply with only the point to click, as JSON {"x": <0-1000>, "y": <0-1000>}, where x runs left to right and y top to bottom across the screenshot.`,
with the image at 1,120 soft tokens
(`max_soft_tokens` of the processor) and at most 48 new tokens.

## Training

- Data: `mix4.jsonl` of the dataset repository, 30,256 rows. 18,000 are screenshot rows that ask for a click point:
  10,000 on real desktop screenshots from the layout part of [xlangai/Jedi](https://huggingface.co/datasets/xlangai/Jedi),
  after removing every screenshot that resembled an OSWorld-G screenshot, and 8,000 on windows of our own (7,779 drawn by our
  generators, 221 recorded from a test machine). 12,256 are text rows, built mostly from the stock model's own answers and kept only when an executable
  check passed; they are meant to hold the model's coding scores.
- Recipe: `configs/gemma4-26b-lora-ep8.yaml` of the code repository, one epoch, learning rate 1e-4 with a cosine
  schedule, effective batch size 16 on four H200 GPUs, sequences up to 8,192 tokens, seed 42 (the framework's default).
  About 75 minutes.
- No test item is in the training file. The writeup describes the overlap checks, and one earlier mixture in which ten
  rows overlapped a test of our own; that test is retired and this adapter does not depend on it.

## Limits

- At half strength the adapter is still below the stock model on our short reasoning test (140 against 147 of 172) and
  on MBPP (401 against 414 of 500).
- It keeps only part of the full-strength adapter's gain on program requests (218 against 231 of 333).
- Each mixture was trained once. In a follow-up on the complete 1,319-question official GSM8K test split, the released half-strength adapter scored 1,264/1,319 (95.83%), compared with 1,256/1,319 (95.22%) for stock Gemma under matched settings on the same Spark. Two smaller tests were not run on this adapter.
- The half-strength numbers come from one run per test on a machine of our own.

## What it builds on

- [xlangai/Jedi](https://huggingface.co/datasets/xlangai/Jedi), layout part (Apache-2.0): 1,752 screenshots with
  element descriptions
- OSWorld-G (arXiv:2505.13227), used for testing only
- MBPP problems outside the test split (arXiv:2108.07732)
- Bootstrap Icons (MIT), drawn into generated windows
- Halo 1.3.0 (White Circle) for training and merging

## Team

<!-- TO FILL: Team lead: @github-handle, and the team's names as they should appear -->
