# Halo competition submission

- Track: ft-gemma
- Base model: google/gemma-4-26B-A4B-it
- Public fork branch: work
- Team lead: @ColinM-sys
- Team members: Daniel Mercado (@danielmercado60660) and Hannah Bansal
- Best-use track: Modal

## Method and results

We trained a rank-64 LoRA adapter on 30,256 screenshot and text rows using Halo. The submitted adapter applies half the trained update. At 1,120 image tokens, it raised OSWorld-G visible-target accuracy from **269/510 (52.7%) to 315/510 (61.8%)**. Three runs per model on the Spark returned identical replies. A separate RTX PRO 6000 job merged the public adapter with Halo 1.3.0 and reproduced **315/510**. The RTX job evaluated the adapter alone.

HumanEval rose from 159 to 160 of 164. MBPP fell from 414 to 401 of 500, and our short reasoning test fell from 147 to 140 of 172. Our program-request test counts executable outputs. It rose from 190 to 218 of 333, with the stock score measured on a separate cloud path. The earlier overlapping five-app result was withdrawn. Each training mixture was run once.

## Post-submission GSM8K evaluation

We evaluated stock Gemma and the released half-strength adapter on all 1,319 questions in the official GSM8K test split. Results from small subsets can be inflated if questions are cherry-picked. Evaluating the complete split removes that opportunity. Under identical conditions on the same Spark, stock Gemma scored **1,256/1,319 (95.22%)** and the adapter scored **1,264/1,319 (95.83%)**. The adapter corrected 14 stock errors and introduced six new ones. The net gain of **0.61 percentage points** was inconclusive on a paired exact test (*p* = 0.115).

## Reproduce

Run from this checkout in the Halo 1.3.0 image with one GPU and 80 GB or more.

```bash
python competition/eval_model.py --model google/gemma-4-26B-A4B-it --sets osworld
python competition/eval_model.py --model google/gemma-4-26B-A4B-it --adapter cmcdonough/halo-gemma-ft-release/mix4-half/checkpoint-1873 --sets osworld
```

The public [writeup](https://huggingface.co/spaces/cmcdonough/halo-gemma-ft-writeup) documents the data, training and evaluation settings. We reused xlangai/Jedi screenshots, MBPP practice problems, OSWorld-G for evaluation, and Bootstrap Icons in generated windows. Modal ran earlier training and evaluation. Hugging Face Jobs trained the final mixture and independently verified the release.

## Acknowledgment

- Rules read and accepted by @ColinM-sys on 2026-12-13.
