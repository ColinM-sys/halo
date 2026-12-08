---
# DRAFT of 2026-12-06 for the README.md of the public dataset repository. Lines marked TO FILL or TO DECIDE are open.
license: other                 # TO DECIDE: our own rows need a licence; the sources' licences are listed below
task_categories:
- image-text-to-text
- text-generation
language:
- en
tags:
- halo
- gui-grounding
- screen-grounding
- white-circle-halo-competition
size_categories:
- 10K<n<100K
---

# Training and test data for a Gemma 4 screen-grounding adapter

This dataset was made for the **White Circle Halo Competition** (track `ft-gemma`). It holds the file the entry's
adapter was trained on, the two earlier mixtures the writeup reports, and the tests of our own that the writeup uses.
The adapter is at <!-- TO FILL: public adapter repository --> and the writeup at <!-- TO FILL -->.

## Files

<!-- TO FILL when the release is built: final file and folder names. The names below are the working names. -->

| File | Rows | What it is |
|---|---|---|
| `mix4.jsonl` | 30,256 | **The training file of the entry** (Mixture C in the writeup) |
| `mix3.jsonl` | 29,534 | Mixture B, an earlier run reported in the writeup |
| `mix1.jsonl` | 28,062 | Mixture A, the first run. Ten of its rows overlapped a test of our own; the writeup says which, and that test is retired |
| image folders | the images that the 18,000 screenshot rows of `mix4.jsonl` point to | `jedi`, `screens`, `screens2`, `screens3`, `recorded` |
| `gauntlet_answers_val.jsonl`, `arena2_val.jsonl`, `testswin_ask.jsonl` | 172, 333, 390 | Tests of our own: short reasoning questions, program requests, and "tests decide" problems (below) |

OSWorld-G, HumanEval, MBPP and GSM8K are public benchmarks and are not copied here: the scorer loads them from their
own repositories.

## Row format

Every row is one conversation: `{"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}`.
There are no system prompts. In a screenshot row the user turn holds an image part and a text part, and the assistant
turn is the point to click as `{"x": N, "y": N}` on a 0 to 1000 scale. Image parts name their file as
`/job/<folder>/<file>.png`, the place the training job put the image folders; point Halo at the same layout or rewrite
the prefix.

## What the training file holds

| Rows | Count | Where the answer comes from |
|---|---|---|
| Screenshot rows on real desktop screenshots | 10,000 | Layout part of xlangai/Jedi: element boxes and model-written descriptions. Every screenshot that resembled an OSWorld-G screenshot was removed first (1,151 of 2,903) |
| Screenshot rows on generated windows | 3,779 | Windows drawn in a browser by our own generators, which report each control's label and box |
| Screenshot rows recorded from a test machine | 221 | Generated forms and the Windows Calculator, clicked through by a screen-control tool of ours; the reply names the click, and a second screenshot confirms it |
| Screenshot rows on open menus and sliders | 4,000 | A third generator of ours |
| Program requests from the task pool of our multi-agent coding harness | 4,396 | Final programs from harness runs; 2,198 distinct rows, each used twice |
| Short reasoning questions | 2,534 | Self-answers: the stock model's own reply, kept when its final line was right |
| Practice coding problems with tests | 1,825 | Self-answers: the stock model's own reply, kept when the tests passed. 437 problems come from MBPP outside its test split |
| Tasks written by Claude Haiku agents (fix a bug, add a feature, write tests) | 2,186 | Written by the same agents; solutions executed, rows reviewed |
| Casual program requests, plain self-answers | 479 | The stock model's reply, kept when it held a program that ran |
| Casual program requests, prompted answers | 603 | The stock model's reply under a one-sentence system prompt, saved without the prompt |
| "Tests decide" problems | 119 | Self-answers to problems whose tests contradict the task's natural reading |
| Screen-control tool calls | 61 | Recorded from a tool of our own on a test machine |
| Pull-request descriptions | 53 | From our own repositories |

A self-answer row pairs a question with the stock model's own reply, kept only if the reply passes a check that can be
executed. No model wrote any part of the generated-window rows, and nothing in the training file comes from OSWorld-G.

**One difference from the file we trained on.** In 71 rows (the 61 screen-control rows and 10 code-change rows) the
name of a private tool of ours is replaced by the placeholder `ScreenPilot`, in its environment variables too, and in
one of them a quoted chat message is replaced by a one-sentence paraphrase. The folder of the 221 recorded screenshots
is renamed to `recorded`. Nothing else differs, and no row was added or removed.

## Tests of our own

| Test | Items | What counts as correct |
|---|---|---|
| Short reasoning test ("Gauntlet") | 172 | The final line equals the one exact answer (dates, totals, ratios, look-ups; 22 templates) |
| Program requests | 333 | The reply holds a Python program that starts and runs (111 applications, three wordings each) |
| Tests decide | 390 | The reply passes the tests shown in the prompt, which contradict the task's natural reading. 288 problems come from the pool that supplies training rows and 102 are held out |

## Keeping test material out of training

The checks we ran: exact match of every training user turn against every test prompt; first-line match; function names
shared with HumanEval and MBPP test problems; application names shared with the program-request test; and, for images,
thumbnail similarity against the 250 distinct OSWorld-G screenshots. The writeup reports what they found, including
near-copies inside MBPP and the ten overlapping rows of Mixture A.

## Sources and licences

| Source | Licence | Used for |
|---|---|---|
| [xlangai/Jedi](https://huggingface.co/datasets/xlangai/Jedi), layout part | Apache-2.0 | 1,752 screenshots with element boxes and descriptions |
| MBPP (arXiv:2108.07732), problems outside the test split | CC-BY-4.0 | 437 practice problems |
| Bootstrap Icons | MIT | Icons drawn into generated windows |
| google/gemma-4-26B-A4B-it | Apache-2.0 | Wrote the self-answers |
| Claude Haiku (Anthropic) | model output | Wrote practice problems and tasks |
| Our own generators, harness and repositories | <!-- TO DECIDE --> | Everything else |

## Limits

The rows were built for one model and one purpose, and the writeup shows what training on them costs: a short
reasoning test and MBPP are lower after training. Element descriptions in the real-screenshot rows were written by a
model and are not all exact. Program-request rows were checked only for a program that starts and runs, not for a
program that does what was asked.
