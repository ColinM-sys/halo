"""Filter public Python instruction data into Halo SFT rows for Gemma.

usage: python build_public_sft.py <halo_data_dir> <out_dir>

Reads  <halo_data_dir>/opencodeinstruct/*.parquet   nvidia/OpenCodeInstruct, CC-BY-4.0
       <halo_data_dir>/self-oss-instruct/*.parquet  bigcode/self-oss-instruct-sc2-exec-filter-50k, ODC-BY
Writes public_opencodeinstruct.jsonl, public_self_oss.jsonl, public_stats.json

Nothing from the downloaded files is executed here. "Passing" means what the dataset itself recorded:
OpenCodeInstruct's tests_execution_status, and the bigcode set's own execution filter.
"""
import ast, collections, glob, json, os, random, re, sys, warnings

import pyarrow.parquet as pq

SEED = 20261202
TARGET_OCI = 6000
TARGET_OSS = 2000
PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
DEF = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)\s*\(|^\s*class\s+(\w+)", re.M)


def parses(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ast.parse(code)
            return True
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return False


def first_name(code):
    m = DEF.search(code)
    return (m.group(1) or m.group(2)).lower() if m else None


def row(user, assistant):
    return {"messages": [{"role": "user", "content": user.strip()},
                         {"role": "assistant", "content": assistant.strip()}]}


def opencodeinstruct(src, why):
    files = sorted(glob.glob(os.path.join(src, "opencodeinstruct", "*.parquet")))
    per_file = TARGET_OCI // max(1, len(files))
    out, names = [], set()
    for fi, path in enumerate(files):
        rows = pq.read_table(path, columns=["input", "output", "domain", "llm_judgement",
                                            "tests_execution_status", "average_test_score"]).to_pylist()
        random.Random(SEED + fi).shuffle(rows)
        took = 0
        for r in rows:
            why["oci_seen"] += 1
            if took >= per_file:
                break
            if r["average_test_score"] != 1.0:
                why["oci_not_all_tests_pass"] += 1
                continue
            try:
                status = json.loads(r["tests_execution_status"])
                judge = json.loads(r["llm_judgement"])
            except (TypeError, ValueError):
                why["oci_bad_metadata"] += 1
                continue
            if len(status) < 5 or any(s != "pass" for s in status):
                why["oci_few_or_failed_tests"] += 1
                continue
            scores = [v.get("score") for v in judge.values() if isinstance(v, dict)]
            if len(scores) < 3 or min(scores) < 4 or scores[0] != 5 or scores[1] != 5:
                why["oci_judge_below_bar"] += 1
                continue
            q, a = r["input"] or "", r["output"] or ""
            if not (150 <= len(q) <= 3000) or not (80 <= len(a) <= 6000):
                why["oci_length"] += 1
                continue
            blocks = PY_BLOCK.findall(a)
            if len(blocks) != 1 or not parses(blocks[0]):
                why["oci_code_block"] += 1
                continue
            name = first_name(blocks[0])
            if not name or name in names:
                why["oci_duplicate_function_name"] += 1
                continue
            names.add(name)
            out.append((r["domain"], row(q, a)))
            took += 1
    return out, names


def self_oss(src, names, why):
    out = []
    for path in sorted(glob.glob(os.path.join(src, "self-oss-instruct", "*.parquet"))):
        rows = pq.read_table(path, columns=["instruction", "response"]).to_pylist()
        random.Random(SEED).shuffle(rows)
        for r in rows:
            why["oss_seen"] += 1
            if len(out) >= TARGET_OSS:
                break
            q, a = r["instruction"] or "", r["response"] or ""
            if not (60 <= len(q) <= 3000) or not (80 <= len(a) <= 6000):
                why["oss_length"] += 1
                continue
            blocks = PY_BLOCK.findall(a)
            if not blocks or not all(parses(b) for b in blocks):
                why["oss_code_block"] += 1
                continue
            name = first_name(blocks[0])
            if not name or name in names:
                why["oss_duplicate_function_name"] += 1
                continue
            names.add(name)
            out.append(row(q, a))
    return out


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(src, out_dir):
    why = collections.Counter()
    oci, names = opencodeinstruct(src, why)
    oss = self_oss(src, names, why)
    os.makedirs(out_dir, exist_ok=True)
    write(os.path.join(out_dir, "public_opencodeinstruct.jsonl"), [r for _, r in oci])
    write(os.path.join(out_dir, "public_self_oss.jsonl"), oss)

    def chars(rows):
        return sum(len(m["content"]) for r in rows for m in r["messages"])
    stats = {"opencodeinstruct_rows": len(oci), "self_oss_rows": len(oss),
             "opencodeinstruct_domains": dict(collections.Counter(d for d, _ in oci)),
             "distinct_function_names": len(names),
             "approx_tokens": {"opencodeinstruct": chars([r for _, r in oci]) // 4, "self_oss": chars(oss) // 4},
             "counts": dict(why)}
    with open(os.path.join(out_dir, "public_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
