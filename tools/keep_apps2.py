"""data/apps2_sft.jsonl: casual one-line requests -> a terminal program, from the untouched model answering WITH a
one-sentence system prompt. The rows are saved WITHOUT that prompt, so training teaches the behaviour unprompted.
Kept only when the program ran and exited cleanly (result "ok"), the reply was not cut off, and the request is not
in either held-out one-shot test."""
import json
d = "F:/halo-data/hf-adapters/evals/base/"
rows = [json.loads(l) for l in open(d + "apps_sys.jsonl", encoding="utf-8")]
res = [json.loads(l)["result"] for l in open(d + "apps_sys_smoke.jsonl", encoding="utf-8")]
held = set()
for f in ("data/arena_val.jsonl", "data/arena2_val.jsonl"):
    held |= {json.loads(l)["messages"][0]["content"].strip().lower() for l in open(f, encoding="utf-8")}
kept, why = [], {}
for r, v in zip(rows, res):
    a = r["answer"].strip()
    reason = None
    if v != "ok":
        reason = v
    elif a.count("```") % 2:
        reason = "cut_off"
    elif r["question"].strip().lower() in held:
        reason = "held_out"
    if reason:
        why[reason] = why.get(reason, 0) + 1
        continue
    kept.append({"messages": [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": a}]})
with open("data/apps2_sft.jsonl", "w", encoding="utf-8") as f:
    for k in kept:
        f.write(json.dumps(k, ensure_ascii=False) + "\n")
print("apps2 kept", len(kept), "of", len(rows), "dropped", why)
