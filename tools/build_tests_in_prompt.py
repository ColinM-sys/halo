"""Rows where the tests in the prompt, not the wording, settle what the function must do.

usage: python -I build_tests_in_prompt.py <benchmarks_dir> <data_dir>

Why (12-03): the first fine-tune lost about 8 points on MBPP against untouched Gemma. In 39 of 40 losses it wrote
a function with the right name that follows the prose and ignores what the given asserts show.

Sources, written to data/tests_in_prompt_candidates.jsonl (NOT yet a training file: every candidate is executed
against its own tests in a container by `modal run modal_eval.py::verify`, which writes tests_in_prompt.jsonl):
  1. MBPP train / validation / prompt splits (never the test split, which is our benchmark), in the same prompt
     shape as the benchmark.
  2. data/gen_tests/*.jsonl: problems written by Haiku agents. Two shapes: {"task","tests","extra_tests",
     "solution"} and {"stub","entry","tests","solution"}.
Any question that is also in data/eval_public.jsonl is dropped.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import glob, json, os, re, sys


def main(bench, data):
    held = {json.loads(l)["messages"][0]["content"] for l in open(os.path.join(data, "eval_public.jsonl"), encoding="utf-8")}
    held_names = set()
    for l in open(os.path.join(data, "eval_public.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        held_names.update(re.findall(r"def (\w+)\(", r["messages"][0]["content"] + r["messages"][1]["content"]))
    out, why = [], {}

    def add(q, a, test, src):
        names = set(re.findall(r"def (\w+)\(", a))
        if q in held:
            why["skip_in_eval"] = why.get("skip_in_eval", 0) + 1
        elif names & held_names and src != "mbpp":
            why["skip_same_function_name_as_eval"] = why.get("skip_same_function_name_as_eval", 0) + 1
        elif re.search(PRIVATE_NAMES, q + a, re.I):
            why["skip_owner_word"] = why.get("skip_owner_word", 0) + 1
        else:
            out.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                        "test": test, "source": src})
            why[src] = why.get(src, 0) + 1

    import pandas as pd
    for split in ("train", "validation", "prompt"):
        p = os.path.join(bench, "mbpp", split + ".parquet")
        if not os.path.exists(p):
            continue
        for _, r in pd.read_parquet(p).iterrows():
            tests = [str(t) for t in r["test_list"]]
            setup = str(r.get("test_setup_code") or "")
            q = "%s\n\nYour code should pass these tests:\n```python\n%s\n```" % (str(r["text"]).strip(), "\n".join(tests))
            add(q, "```python\n%s\n```" % str(r["code"]).replace("\r\n", "\n").strip(),
                (setup + "\n" if setup else "") + "\n".join(tests), "mbpp")

    for p in sorted(glob.glob(os.path.join(data, "gen_tests", "*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except ValueError:
                why["skip_not_json"] = why.get("skip_not_json", 0) + 1
                continue
            sol = str(r.get("solution") or "").strip()
            if r.get("stub") and sol and r.get("tests"):
                q = "Complete this Python function. Reply with the whole function.\n\n```python\n%s\n```" % r["stub"].strip()
                add(q, "```python\n%s\n```" % sol, "\n".join(r["tests"]), "written_complete")
            elif r.get("task") and sol and len(r.get("tests") or []) >= 2:
                q = "%s\n\nYour code should pass these tests:\n```python\n%s\n```" % (r["task"].strip(), "\n".join(r["tests"]))
                add(q, "```python\n%s\n```" % sol, "\n".join(list(r["tests"]) + list(r.get("extra_tests") or [])),
                    "written_tests")
            else:
                why["skip_missing_field"] = why.get("skip_missing_field", 0) + 1

    seen, rows = set(), []
    for r in out:
        k = r["messages"][0]["content"]
        if k not in seen:
            seen.add(k)
            rows.append(r)
    with open(os.path.join(data, "tests_in_prompt_candidates.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    why["candidates"] = len(rows)
    print(json.dumps(why))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
