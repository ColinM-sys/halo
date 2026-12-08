"""Write the two optional, wider training files next to the clean data/train_mix.jsonl.

usage: python make_bench_mix.py <data_dir>
Run make_mix.py and build_bench_sft.py first.

  train_mix_plus_written.jsonl      train_mix + haiku_written.jsonl + swesmith_agent.jsonl (model-written answers)
  train_mix_with_benchmarks.jsonl   the above + every bench_*.jsonl (benchmark questions WITH answers,
                                    test splits included: scores on those benchmarks are contaminated)

train_mix.jsonl itself is never changed, so a clean file always exists. A missing source is skipped.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import glob, hashlib, json, os, random, re, sys

SEED = 20261203
CTRL = re.compile("[" + "".join(chr(c) for c in list(range(9)) + [11, 12] + list(range(14, 32)) + [127]) + "]")


GENERAL_CAP = 1500   # rows taken from each general-knowledge set, so they do not swamp the coding rows
CODE_CAP = 3000      # rows taken from any one coding benchmark (APPS and TACO alone hold 20,000)


def load(p):
    # control characters (ANSI colour codes, NULs in tool output) are removed: they are noise to train on
    return [{"messages": [{"role": m["role"], "content": CTRL.sub("", m["content"])} for m in json.loads(l)["messages"]]}
            for l in open(p, encoding="utf-8") if l.strip()]


def key(r):
    """Same question (ignoring case, spacing and punctuation) = same row, whichever set it came from."""
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", " ", r["messages"][0]["content"].lower()).strip().encode("utf-8")).hexdigest()


def write(data_dir, name, parts, extra):
    stats, rows, seen = {}, [], set()
    for p in parts:
        base = os.path.basename(p)
        if not os.path.exists(p):
            stats[base] = "missing"
            continue
        rs, dups, failed, unverified = [], 0, 0, 0
        for r in load(p):
            k = key(r)
            if base != "train_mix.jsonl" and k in seen:   # the clean mix is taken whole; later sets lose repeats
                dups += 1
                continue
            if base != "train_mix.jsonl" and REVIEWED.get(k, {}).get("v") == "bad":   # a reviewer agent marked it bad
                failed += 1
                continue
            if base.startswith("bench_") and k in FAILED:   # answer failed its own tests in grade_exec.py
                failed += 1
                continue
            if base in VERIFIED_ONLY and PASSED and k not in PASSED:   # scraped answers: keep only ones seen to pass
                unverified += 1
                continue
            seen.add(k)
            rs.append(r)
        cap = GENERAL_CAP if base.startswith("benchgen_") else CODE_CAP if base.startswith("bench_") else None
        if cap and len(rs) > cap:
            rs = random.Random(SEED).sample(rs, cap)
        stats[base] = {"rows": len(rs), "repeats_dropped": dups, "failed_own_tests_dropped": failed,
                       "not_test_verified_dropped": unverified}
        rows += rs
    random.Random(SEED).shuffle(rows)
    bad = sum([m["role"] for m in r["messages"]] != (["user", "assistant"] * len(r["messages"]))[:len(r["messages"])]
              or r["messages"][-1]["role"] != "assistant" for r in rows)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    with open(os.path.join(data_dir, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    out = {"sources": stats, "rows": len(rows),
           "approx_tokens": sum(len(m["content"]) for r in rows for m in r["messages"]) // 4,
           "rows_with_bad_role_order": bad, "owner_name_or_path_hits": len(re.findall(PRIVATE_NAMES, text, re.I))}
    out.update(extra)
    return out


FAILED, PASSED, REVIEWED = {}, {}, {}
VERIFIED_ONLY = ("bench_apps.jsonl", "bench_taco.jsonl")   # scraped user submissions: a third fail their own tests


def main(data_dir):
    j = lambda n: os.path.join(data_dir, n)
    if os.path.exists(j("reviewed_keys.json")):
        REVIEWED.update(json.load(open(j("reviewed_keys.json"), encoding="utf-8")))
    if os.path.exists(j("exec_passed_keys.json")):
        PASSED.update(json.load(open(j("exec_passed_keys.json"), encoding="utf-8")))
    if os.path.exists(j("exec_failed_keys.json")):
        FAILED.update(json.load(open(j("exec_failed_keys.json"), encoding="utf-8")))
    base = [j("train_mix.jsonl"), j("haiku_written.jsonl"), j("haiku_written4.jsonl"), j("screenpilot_pr.jsonl"), j("swesmith_agent.jsonl"), j("swegym_agent.jsonl"), j("r2e_agent.jsonl"), j("public_editpackft.jsonl"),
            j("public_algorithms.jsonl"), j("gauntlet_answers.jsonl")]
    out = {"train_mix_plus_written.jsonl": write(data_dir, "train_mix_plus_written.jsonl", base,
                                                 {"contains_model_written_answers": True}),
           "train_mix_with_benchmarks.jsonl": write(data_dir, "train_mix_with_benchmarks.jsonl",
                                                    base + sorted(glob.glob(j("bench_*.jsonl"))) + sorted(glob.glob(j("benchgen_*.jsonl"))),
                                                    {"contains_model_written_answers": True,
                                                     "contains_benchmark_test_splits": True})}
    with open(j("bench_mix_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    if any(v["rows_with_bad_role_order"] or v["owner_name_or_path_hits"] for v in out.values()):
        sys.exit("a wider mix has rows that must be fixed before training")


if __name__ == "__main__":
    main(sys.argv[1])
