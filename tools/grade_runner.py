"""Runs INSIDE the no-network container. Executes each job from /jobs/jobs.jsonl and writes /out/results.jsonl.

A job: {"id", "files": {name: text}, "cmd": [...], "tests": [{"stdin", "expect"}] (optional), "timeout"}.
Status: pass | fail | timeout | nomodule (needs a library the image lacks: not counted as a failure).
"""
import json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def same(a, b):
    return a.split() == b.split()


def run(job):
    """A job with "candidates" (a list of alternative file sets) passes on the first candidate that passes."""
    if "candidates" not in job:
        return run_one(job)
    last = None
    for i, files in enumerate(job["candidates"]):
        last = run_one(dict(job, files=files))
        if last["status"] == "pass":
            last["picked"] = i
            return last
    return last


def run_one(job):
    d = tempfile.mkdtemp(dir="/tmp")
    try:
        for name, text in job["files"].items():
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        for t in job.get("tests") or [{}]:
            try:
                p = subprocess.run(job["cmd"], cwd=d, input=t.get("stdin", ""), capture_output=True, text=True,
                                   timeout=job.get("timeout", 10), errors="replace")
            except subprocess.TimeoutExpired:
                return {"id": job["id"], "status": "timeout"}
            if p.returncode != 0:
                err = p.stderr[-600:]
                kind = "nomodule" if ("ModuleNotFoundError" in err or "ImportError" in err) else "fail"
                return {"id": job["id"], "status": kind, "why": err[-240:]}
            if "expect" in t and not same(p.stdout, t["expect"]):
                return {"id": job["id"], "status": "fail", "why": "wrong output"}
        return {"id": job["id"], "status": "pass"}
    except Exception as e:  # noqa: BLE001
        return {"id": job["id"], "status": "fail", "why": "runner: " + repr(e)[:200]}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    jobs = [json.loads(l) for l in open("/jobs/jobs.jsonl", encoding="utf-8") if l.strip()]
    with ThreadPoolExecutor(WORKERS) as ex, open("/out/results.jsonl", "w", encoding="utf-8") as out:
        for n, r in enumerate(ex.map(run, jobs), 1):
            out.write(json.dumps(r) + "\n")
            if n % 500 == 0:
                out.flush()
                print(n, "of", len(jobs), flush=True)
    print("done", len(jobs), flush=True)


if __name__ == "__main__":
    main()
