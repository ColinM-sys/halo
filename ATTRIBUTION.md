# Data sources

| File | Source | Licence |
|---|---|---|
| `data/arena_train.jsonl`, `data/arena_val.jsonl` | Runs of our own multi-agent coding system (see `tools/build_arena_sft.py`) | Ours |
| `data/public_opencodeinstruct.jsonl` | [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct), shards 00000, 00025, 00049 of 50, filtered | CC-BY-4.0 |
| `data/public_self_oss.jsonl` | [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k), filtered | ODC-BY |

Filtering is in `tools/build_public_sft.py` (all recorded tests pass, judge scores at the bar, one valid Python
block, one row per function name) and `tools/drop_bench_overlap.py` (rows whose function name matches a HumanEval
entry point or an MBPP test-split function are removed). `data/train_mix.jsonl` is the three training files shuffled together.

## Benchmark sources (only in `bench_*`, `benchgen_*` and `train_mix_with_benchmarks.jsonl`)

| Rows file | Source | Licence as listed by the source |
|---|---|---|
| `bench_humaneval`, `bench_humanevalfix` | openai/openai_humaneval, bigcode/humanevalpack | MIT |
| `bench_mbpp` | google-research-datasets/mbpp | CC-BY-4.0 |
| `bench_bigcodebench` | bigcode/bigcodebench v0.1.4 | Apache-2.0 |
| `bench_ds1000` | xlangai/DS-1000 | CC-BY-SA-4.0 |
| `bench_apps` | codeparrot/apps | MIT |
| `bench_taco` | BAAI/TACO | Apache-2.0 |
| `bench_leetcode`, `bench_leetcode2` | newfacade/LeetCodeDataset, greengerong/leetcode | Apache-2.0, MIT |
| `bench_classeval` | FudanSELab/ClassEval | MIT |
| `bench_conala` | neulab/conala | MIT |
| `bench_canitedit` | nuprl/CanItEdit | MIT |
| `bench_cruxeval` | cruxeval-org/cruxeval | MIT |
| `bench_quixbugs` | Muennighoff/quixbugs | not stated |
| `bench_debugbench` | Rtian/DebugBench | Apache-2.0 |
| `bench_repoexec` | Fsoft-AIC/RepoExec | MIT |
| `bench_odex` | github.com/zorazrw/odex | see repo LICENSE.md |
| `bench_codereval` | github.com/CoderEval/CoderEval | not stated |
| `bench_exercism` | github.com/exercism/python | see repo LICENSE |
| `bench_polyglot` | github.com/Aider-AI/polyglot-benchmark (Exercism exercises) | no licence file in the repo |
| `benchgen_gsm8k`, `benchgen_mmlu`, `benchgen_mmlupro`, `benchgen_math` | openai/gsm8k, cais/mmlu, TIGER-Lab/MMLU-Pro, EleutherAI/hendrycks_math | MIT |

Licences marked "not stated" or "see repo" need a human check before these rows are published.

## Other sources in the wider mixes

| Rows file | Source | Licence |
|---|---|---|
| `swesmith_agent.jsonl` | SWE-bench/SWE-smith-trajectories, tool split, resolved runs only | MIT (content is Claude and GPT-4o output) |
| `public_editpackft.jsonl` | nuprl/EditPackFT | MIT; each commit's own licence is kept per row, permissive only |
| `haiku_written.jsonl` | Written for this project by a model, executed and reviewed | Ours (content is model output) |
| `swegym_agent.jsonl` | SWE-Gym/OpenHands-SFT-Trajectories, successful runs | MIT (content is model output) |
| `r2e_agent.jsonl` | R2E-Gym/R2EGym-SFT-Trajectories | NOT STATED by the source: check before publishing (content is model output) |
| `public_algorithms.jsonl` | github.com/TheAlgorithms/Python and github.com/keon/algorithms | MIT (human-written; each row names its file) |
