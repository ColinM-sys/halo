"""Drop public rows whose first function name is an entry point of HumanEval or of MBPP's test split.

usage: python drop_bench_overlap.py <bench_names_dir> <data_dir>
Rewrites public_opencodeinstruct.jsonl and public_self_oss.jsonl in place and prints what was removed.
A name match is a coarse screen: it catches copies of a benchmark problem, not paraphrases of one.
"""
import json, os, re, sys
import pyarrow.parquet as pq

PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
DEF = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)\s*\(", re.M)


def main(names_dir, data_dir):
    names = set()
    he = os.path.join(names_dir, "humaneval.parquet")
    if os.path.getsize(he):
        names |= {r["entry_point"].lower() for r in pq.read_table(he, columns=["entry_point"]).to_pylist()}
    n_he = len(names)
    mb = os.path.join(names_dir, "mbpp_test.parquet")
    if os.path.exists(mb) and os.path.getsize(mb):
        for r in pq.read_table(mb, columns=["code"]).to_pylist():
            m = DEF.search(r["code"] or "")
            if m:
                names.add(m.group(1).lower())
    print("benchmark names:", n_he, "HumanEval +", len(names) - n_he, "MBPP test")
    for fn in ("public_opencodeinstruct.jsonl", "public_self_oss.jsonl"):
        p = os.path.join(data_dir, fn)
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        keep, dropped = [], []
        for r in rows:
            code = "".join(PY_BLOCK.findall(r["messages"][1]["content"]))
            m = DEF.search(code)
            (dropped if m and m.group(1).lower() in names else keep).append(r)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(fn, "kept", len(keep), "dropped", len(dropped))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
