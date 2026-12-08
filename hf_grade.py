"""Grade code answers on a Hugging Face CPU Job (same rule as modal_eval.py::grade: the longest python block plus the
row's own tests, one process per answer, 10 s limit). Model-written code never runs on the PC.
env: PAIRS = "tag:out,tag:out" -> reads evals/<tag>/<out>.jsonl from OUT_REPO, writes evals/<tag>/<out>_graded.jsonl."""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download

def py_blocks(text):
    out, cur, lang = [], None, ""
    for line in (text or "").split(chr(10)):
        s = line.strip()
        if s.startswith("```"):
            if cur is None:
                cur, lang = [], s[3:].strip().lower()
            else:
                if lang in ("python", "py", "python3", ""):
                    out.append(chr(10).join(cur) + chr(10))
                cur = None
        elif cur is not None:
            cur.append(line)
    return out

def program(r):
    bs = py_blocks(r["answer"])
    code = max(bs, key=len) if bs else r["answer"]
    meta = r["meta"]
    if meta["set"] == "humaneval" and ("def " + meta["entry"]) not in code:
        code = meta["prompt"] + code
    return code + "\n\n" + meta["test"]

def run(r):
    with tempfile.TemporaryDirectory() as d:
        open(d + "/main.py", "w", encoding="utf-8").write(program(r))
        try:
            p = subprocess.run([sys.executable, "main.py"], cwd=d, capture_output=True, text=True, timeout=10)
            return "pass" if p.returncode == 0 else "fail"
        except subprocess.TimeoutExpired:
            return "timeout"

api, repo = HfApi(), os.environ["OUT_REPO"]
for pair in os.environ["PAIRS"].split(","):
    tag, out = pair.split(":")
    rows = [json.loads(l) for l in open(hf_hub_download(repo, "evals/%s/%s.jsonl" % (tag, out)), encoding="utf-8")]
    rows = [r for r in rows if "test" in r["meta"]]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(run, rows))
    p = "/tmp/g.jsonl"
    with open(p, "w") as f:
        for r, v in zip(rows, res):
            f.write(json.dumps({"set": r["meta"]["set"], "task_id": r["meta"]["task_id"], "result": v}) + "\n")
    api.upload_file(path_or_fileobj=p, path_in_repo="evals/%s/%s_graded.jsonl" % (tag, out), repo_id=repo)
    c = {}
    for r, v in zip(rows, res):
        k = r["meta"]["set"]; c.setdefault(k, [0, 0]); c[k][1] += 1; c[k][0] += v == "pass"
    print("GRADES", tag, out, json.dumps(c), flush=True)
print("GRADE DONE", flush=True)
