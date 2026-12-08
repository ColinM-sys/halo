"""Rebuild every data file from the arena logs and the downloaded public sets, in order.

usage: python -I tools/rebuild_all.py
Run from the halo-gemma folder. Paths below are this machine's; change them if the logs move.
Stops at the first step that fails.
"""
import os, subprocess, sys

RUNS = "harness_runs"
ARENA = "harness"
PUBLIC = "F:/halo-data"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

STEPS = [
    ("arena request -> program rows", ["build_arena_sft.py", RUNS, ARENA, DATA]),
    ("arena tool-use rows", ["build_arena_agent.py", RUNS, ARENA, DATA]),
    ("arena preference pairs", ["build_arena_pairs.py", RUNS, ARENA, DATA]),
    ("public rows", ["build_public_sft.py", PUBLIC, DATA]),
    ("drop benchmark overlap", ["drop_bench_overlap.py", os.path.join(PUBLIC, "bench-names"), DATA]),
    ("mix", ["make_mix.py", DATA]),
    ("benchmark rows (kept out of the clean mix)", ["build_bench_sft.py", os.path.join(PUBLIC, "benchmarks"), DATA,
                                                    os.path.join(PUBLIC, "github")]),
    ("SWE-smith tool-use rows (model output, kept out of the clean mix)", ["build_swesmith.py", os.path.join(PUBLIC, "swe-smith-trajectories"), DATA]),
    ("real-commit edit rows (not test-run, kept out of the clean mix)", ["build_edits.py", os.path.join(PUBLIC, "editpackft"), DATA]),
    ("SWE-Gym tool-use rows (model output, kept out of the clean mix)", ["build_swegym.py", os.path.join(PUBLIC, "swegym-traj"), DATA]),
    ("R2E-Gym tool-use rows (model output, no licence stated, kept out of the clean mix)", ["build_r2e.py", os.path.join(PUBLIC, "r2e-traj"), DATA]),
    ("algorithm-file rows (human-written, not test-run here, kept out of the clean mix)", ["build_algorithms.py", os.path.join(PUBLIC, "github"), DATA]),
    ("Gauntlet gym answer rows (local model output, kept out of the clean mix)", ["build_gauntlet.py", r"F:/gauntlet-v2/v2_runs/training_export", DATA]),
    ("wider mixes", ["make_bench_mix.py", DATA]),
    ("format check", ["check_format.py", DATA + "/train_mix.jsonl", DATA + "/train_mix_plus_written.jsonl",
                      DATA + "/train_mix_with_benchmarks.jsonl", DATA + "/arena_val.jsonl"]),
]

for label, (script, *args) in STEPS:
    print(f"\n=== {label}", flush=True)
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, script), *args],
                       stdout=None if script in ("make_mix.py", "make_bench_mix.py", "check_format.py") else subprocess.DEVNULL)
    if r.returncode:
        sys.exit(f"{script} failed with exit code {r.returncode}")
print("\nall steps finished; stats are in data/*_stats.json")
