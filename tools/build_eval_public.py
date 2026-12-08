"""Write data/eval_public.jsonl: HumanEval (164) and the MBPP test split, as questions with the tests that grade them.

usage: python -I build_eval_public.py <benchmarks_dir> <data_dir>
These rows are for SCORING only (modal_eval.py --sets public); they are never added to a training file.
Also reports how many of these questions appear in the first-pass training file (must be 0 for a fair score).
"""
import hashlib, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_bench_sft as B  # noqa: E402


def key(text):
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def main(bench, data):
    rows = []
    for r in B.parquet_rows(os.path.join(bench, "humaneval", "test.parquet")):
        q = "Complete this Python function. Reply with the whole function.\n\n```python\n" + r["prompt"].rstrip() + "\n```"
        rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ""}], "set": "humaneval",
                     "task_id": r["task_id"], "prompt": r["prompt"], "entry": r["entry_point"],
                     "test": r["test"] + "\ncheck(" + r["entry_point"] + ")\n", "probe": r["prompt"]})
    for r in B.parquet_rows(os.path.join(bench, "mbpp", "test.parquet")):
        tests = "\n".join(r.get("test_list") or [])
        q = r["text"].strip() + "\n\nYour code should pass these tests:\n```python\n" + tests + "\n```"
        rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ""}], "set": "mbpp",
                     "task_id": str(r["task_id"]), "prompt": "", "entry": "",
                     "test": (r.get("test_setup_code") or "") + "\n" + tests + "\n", "probe": r["text"].strip()})
    train_text, train_keys = "", set()
    for line in open(os.path.join(data, "train_mix_plus_written.jsonl"), encoding="utf-8"):
        ms = json.loads(line)["messages"]
        train_keys.add(key(ms[0]["content"]))
        train_text += "\n" + re.sub(r"\s+", " ", " ".join(m["content"] for m in ms))
    same_q = sum(key(r["messages"][0]["content"]) in train_keys for r in rows)
    probe_hits = 0
    for r in rows:
        p = re.sub(r"\s+", " ", r["probe"]).strip()
        p = p[-160:] if r["set"] == "humaneval" else p[:160]
        if len(p) > 40 and p in train_text:
            probe_hits += 1
    for r in rows:
        del r["probe"]
    with open(os.path.join(data, "eval_public.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "humaneval": sum(r["set"] == "humaneval" for r in rows),
                      "mbpp": sum(r["set"] == "mbpp" for r in rows),
                      "same_question_in_first_pass_training_file": same_q,
                      "question_text_found_inside_training_rows": probe_hits}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
