"""Does each one-shot reply's program start and run? Same rule as modal_eval.py::smoke, on a Hugging Face CPU Job
in the same container image (model-written code never runs on the PC). Each program runs twice, 8 s each: with no
input, and with twenty lines of "5"; the worse run counts.
env: PAIRS = "tag:out,tag:out" -> reads evals/<tag>/<out>.jsonl, writes evals/<tag>/<out>_smoke.jsonl."""
import ast, collections, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download

rank = ["ok", "timeout", "bad_input", "missing_package", "code_error", "syntax_error", "no_code"]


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


def one(code, stdin):
    with tempfile.TemporaryDirectory() as d:
        open(d + "/main.py", "w", encoding="utf-8").write(code)
        try:
            p = subprocess.run([sys.executable, "main.py"], cwd=d, input=stdin, capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return "timeout", ""
    if p.returncode == 0:
        return "ok", ""
    last = [l for l in p.stderr.strip().splitlines() if l.strip()][-1:] or [""]
    exc = last[0].split(":")[0].strip()
    if exc in ("EOFError", "KeyboardInterrupt"):
        return "ok", exc
    if exc in ("ModuleNotFoundError", "ImportError") or "display" in last[0].lower():
        return "missing_package", exc
    if exc in ("ValueError", "KeyError", "IndexError"):
        return "bad_input", exc
    return "code_error", exc


def run(r):
    bs = py_blocks(r["answer"] or "")
    if not bs:
        return "no_code", ""
    code = max(bs, key=len)
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return "syntax_error", ""
    a, b = one(code, ""), one(code, ("5" + chr(10)) * 20)
    return max((a, b), key=lambda x: rank.index(x[0]))


api, repo = HfApi(), os.environ["OUT_REPO"]
out = {}
for pair in os.environ["PAIRS"].split(","):
    tag, name = pair.split(":")
    rows = [json.loads(l) for l in open(hf_hub_download(repo, "evals/%s/%s.jsonl" % (tag, name)), encoding="utf-8")]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(run, rows))
    p = "/tmp/s.jsonl"
    with open(p, "w") as f:
        for v, e in res:
            f.write(json.dumps({"result": v, "exception": e}) + chr(10))
    api.upload_file(path_or_fileobj=p, path_in_repo="evals/%s/%s_smoke.jsonl" % (tag, name), repo_id=repo)
    c = collections.Counter(v for v, _ in res)
    out[tag + ":" + name] = {"rows": len(rows), **{k: c.get(k, 0) for k in rank}}
print("SMOKE", json.dumps(out), flush=True)
print("SMOKE DONE", flush=True)
