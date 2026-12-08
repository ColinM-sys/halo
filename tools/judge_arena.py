"""Second check of the arena rows by a local model: does the final program do what was asked?

usage: python -I judge_arena.py <data_dir> [offline|all] [<model>]
Reads data/arena_all_with_meta.jsonl, asks the Ollama model on localhost one question per row, and writes
data/arena_judged.json: {row key: {"verdict": "good"|"bad", "reason": ...}}. Rows already judged are skipped,
so the script can be stopped and run again. build_arena_sft.py drops rows judged "bad".

The row key is sha1 of the thing + the row's program text (build_arena_sft.code_key), so a verdict follows the
program, not its position in the file.
"""
import hashlib, json, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

MODEL = "huihui_ai/qwen3-abliterated:30b"
PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)

PROMPT = """You are reviewing one training example for a coding model. A user asked for a small Python program and \
an assistant wrote one. Decide whether the FINAL program is a good answer to the conversation.

Mark it "bad" if any of these is true:
- it does not do what the user asked for (wrong task, or the main feature is missing)
- it has a logic bug that makes the main feature give wrong results
- it works on hard-coded or empty data so that the user's input cannot produce a useful result
  (for example a puzzle that starts with nothing to move, or a search over three made-up items when the user
  said they would paste the data)
- it is a stub, or crashes on ordinary input
- a follow-up request in the conversation was ignored
Otherwise mark it "good". Small style problems, missing extras and simple prompts are fine.

Conversation:
{conv}

Answer with JSON only: {{"verdict": "good" or "bad", "reason": "one short sentence"}}"""


def row_key(r):
    code = "".join(b for t in r["messages"] if t["role"] == "assistant" for b in PY_BLOCK.findall(t["content"]))
    return hashlib.sha1((r["thing"] + "\n" + re.sub(r"\s+", " ", code)).encode("utf-8")).hexdigest()


def ask(r, model):
    conv = "\n\n".join(("USER: " if m["role"] == "user" else "ASSISTANT: ") + m["content"] for m in r["messages"])
    body = json.dumps({"model": model, "stream": False, "think": False, "format": "json", "keep_alive": "30m",
                       "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 200},
                       "messages": [{"role": "user", "content": PROMPT.format(conv=conv[:40000])}]}).encode("utf-8")
    req = urllib.request.Request("http://localhost:11434/api/chat", body, {"Content-Type": "application/json"})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=300).read())["message"]["content"]
        d = json.loads(out)
        if d.get("verdict") in ("good", "bad"):
            return {"verdict": d["verdict"], "reason": str(d.get("reason", ""))[:200]}
    except Exception as e:  # noqa: BLE001
        return {"verdict": "error", "reason": repr(e)[:120]}
    return {"verdict": "error", "reason": "unreadable answer"}


def main(data_dir, which="offline", model=MODEL):
    rows = [json.loads(l) for l in open(os.path.join(data_dir, "arena_all_with_meta.jsonl"), encoding="utf-8")]
    if which == "offline":
        rows = [r for r in rows if r.get("check_strength") == "verified-offline"]
    out_p = os.path.join(data_dir, "arena_judged.json")
    done = json.load(open(out_p, encoding="utf-8")) if os.path.exists(out_p) else {}
    todo = [r for r in rows if done.get(row_key(r), {}).get("verdict") not in ("good", "bad")]
    print("rows", len(rows), "to judge", len(todo), flush=True)
    with ThreadPoolExecutor(2) as ex:
        for n, (r, v) in enumerate(zip(todo, ex.map(lambda r: ask(r, model), todo)), 1):
            v["thing"], v["check"] = r["thing"], r.get("check_strength")
            done[row_key(r)] = v
            if n % 25 == 0 or n == len(todo):
                json.dump(done, open(out_p, "w", encoding="utf-8"), indent=0)
                c = [x["verdict"] for x in done.values()]
                print(n, "of", len(todo), {k: c.count(k) for k in ("good", "bad", "error")}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
