"""Run benchmark reference answers against the tests their own datasets ship, inside a no-network container.

usage: python grade_exec.py <benchmarks_dir> <github_dir> <data_dir> <work_dir> [set ...]
Needs Docker running and the image python:3.12-slim. Nothing downloaded is executed on the host: jobs are
written to <work_dir>/jobs/jobs.jsonl and run by tools/grade_runner.py in a container with --network none.

Writes <data_dir>/exec_grades.json (counts per set) and <data_dir>/exec_failed_keys.json: the mix keys of rows
whose answer failed or timed out. make_bench_mix.py drops those rows. A row whose test needs a library the
image lacks is "nomodule": left in, counted as not graded.

Sets graded: humaneval, humanevalfix, mbpp, leetcode, quixbugs, canitedit, classeval, exercism, apps, taco
(apps/taco: stdin problems only, first 3 tests, inputs under 20,000 characters).
"""
import collections, glob, hashlib, json, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_bench_sft as B  # noqa: E402

PY = ["python", "main.py"]
CANDIDATES = 6   # APPS/TACO: how many of a problem's submitted solutions to try before giving up


def key(row):
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", " ", row["messages"][0]["content"].lower()).strip().encode("utf-8")).hexdigest()


def job(row, files, cmd=PY, tests=None, timeout=10):
    j = {"key": key(row), "files": files, "cmd": cmd, "timeout": timeout}
    if tests:
        j["tests"] = tests
    return j


def humaneval(d):
    for (row, _), r in zip(B.humaneval(d), B.parquet_rows(os.path.join(d, "humaneval", "test.parquet"))):
        yield job(row, {"main.py": r["prompt"] + r["canonical_solution"] + "\n" + r["test"] + "\ncheck(" + r["entry_point"] + ")\n"})


def humanevalfix(d):
    for (row, _), r in zip(B.humanevalfix(d), B.parquet_rows(os.path.join(d, "humanevalpack", "test-00000-of-00001.parquet"))):
        test = r["test"]
        if not re.search(r"^check\(", test, re.M):
            test += "\ncheck(" + r["entry_point"] + ")\n"
        yield job(row, {"main.py": (r.get("import") or "") + "\n" + r["declaration"] + r["canonical_solution"] + "\n" + test})


def mbpp(d):
    raw, seen = [], set()
    for split in ("train", "test", "validation", "prompt"):
        p = os.path.join(d, "mbpp", split + ".parquet")
        if os.path.exists(p):
            for r in B.parquet_rows(p):
                if r["task_id"] not in seen:
                    seen.add(r["task_id"])
                    raw.append(r)
    for (row, _), r in zip(B.mbpp(d), raw):
        yield job(row, {"main.py": (r.get("test_setup_code") or "") + "\n" + r["code"].replace("\r\n", "\n") + "\n"
                        + "\n".join(r.get("test_list") or []) + "\n"})


def leetcode(d):
    raw = []
    for split in ("train", "test"):
        raw += [json.loads(l) for l in open(os.path.join(d, "leetcode", "LeetCodeDataset-" + split + ".jsonl"), encoding="utf-8") if l.strip()]
    for (row, _), r in zip(B.leetcode(d), raw):
        yield job(row, {"main.py": r["prompt"] + "\n" + r["completion"] + "\n" + r["test"] + "\ncheck(" + r["entry_point"] + ")\n"}, timeout=20)


def quixbugs(d):
    raw = [json.loads(l) for l in open(os.path.join(d, "quixbugs", "quixbugs_python.jsonl"), encoding="utf-8") if l.strip()]
    for (row, _), r in zip(B.quixbugs(d), raw):
        yield job(row, {"main.py": r["solution"] + "\n" + r["tests"] + "\n"})


def canitedit(d):
    raw = B.parquet_rows(os.path.join(d, "canitedit", "test-00000-of-00001.parquet"))
    rows = list(B.canitedit(d))
    for i, r in enumerate(raw):
        for row, _ in rows[2 * i:2 * i + 2]:
            yield job(row, {"main.py": r["after"] + "\n" + r["tests"] + "\n"}, timeout=30)


def classeval(d):
    raw = B.parquet_rows(glob.glob(os.path.join(d, "classeval", "*.parquet"))[0])
    for (row, _), r in zip(B.classeval(d), raw):
        yield job(row, {"main.py": r["solution_code"] + "\n" + r["test"] + "\nif __name__ == '__main__':\n    unittest.main()\n"}, timeout=30)


def exercism(d):
    base = os.path.join(B.GITHUB, "exercism_python", "exercises", "practice")
    for (row, _), name in zip(B.exercism(d), sorted(os.listdir(base))):
        if row is None:
            continue
        ex, mod = os.path.join(base, name), name.replace("-", "_")
        try:
            files = {mod + ".py": open(os.path.join(ex, ".meta", "example.py"), encoding="utf-8").read(),
                     mod + "_test.py": open(os.path.join(ex, mod + "_test.py"), encoding="utf-8").read()}
        except OSError:
            continue
        yield job(row, files, cmd=["python", "-m", "unittest", mod + "_test.py"], timeout=60)


def contest(gen):
    for row, code in gen:
        if row is None:
            continue
        r = B.LAST
        try:
            io = json.loads(r.get("input_output") or "{}")
        except ValueError:
            continue
        if not isinstance(io, dict) or io.get("fn_name") or not io.get("inputs"):
            continue   # call-style or no tests: not graded
        tests = []
        for i, o in list(zip(io["inputs"], io.get("outputs") or []))[:3]:
            i = "\n".join(i) if isinstance(i, list) else i
            o = "\n".join(map(str, o)) if isinstance(o, list) else o
            if isinstance(i, str) and isinstance(o, str) and len(i) < 20000 and len(o) < 20000:
                tests.append({"stdin": i, "expect": o})
        if tests:
            sols = r.get("solutions") or "[]"
            if isinstance(sols, str):
                try:
                    sols = json.loads(sols)
                except ValueError:
                    sols = []
            sols = sorted((x for x in sols if isinstance(x, str) and x.strip()), key=len)
            cands = [code] + [x for x in sols[:40] if x != code and B.ok_py(x)][:CANDIDATES - 1]
            j = job(row, {"main.py": code}, tests=tests, timeout=6)
            j["candidates"] = [{"main.py": c} for c in cands]
            yield j


def apps(d):
    B.URLS.clear()
    return contest(B.apps(d))


def taco(d):   # must follow apps in the same run, as in the builder, so the same problems are skipped
    return contest(B.taco(d))


SETS = [("humaneval", humaneval), ("humanevalfix", humanevalfix), ("mbpp", mbpp), ("leetcode", leetcode),
        ("quixbugs", quixbugs), ("canitedit", canitedit), ("classeval", classeval), ("exercism", exercism),
        ("apps", apps), ("taco", taco)]


def main(bench, github, data, work, *only):
    B.GITHUB = github
    if os.path.exists(os.path.join(data, "exec_picked_answers.json")):
        B.PICKED.update(json.load(open(os.path.join(data, "exec_picked_answers.json"), encoding="utf-8")))
    jobs_dir, out_dir = os.path.join(work, "jobs"), os.path.join(work, "out")
    os.makedirs(jobs_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    meta, cands, n = {}, {}, 0
    with open(os.path.join(jobs_dir, "jobs.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for name, fn in SETS:
            if only and name not in only and not (name == "apps" and "taco" in only):
                continue
            for j in fn(bench):
                if only and name not in only:
                    continue   # apps is walked only so taco skips the same problems
                j["id"] = n
                meta[n] = (name, j.pop("key"))
                if "candidates" in j:
                    cands[n] = [c["main.py"] for c in j["candidates"]]
                fh.write(json.dumps(j, ensure_ascii=False) + "\n")
                n += 1
    print("jobs written:", n, flush=True)
    runner = os.path.dirname(os.path.abspath(__file__))
    cmd = ["docker", "run", "--rm", "--network", "none", "--memory", "4g", "--cpus", "6", "--pids-limit", "512",
           "--tmpfs", "/tmp:exec,size=1g", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-v", jobs_dir + ":/jobs:ro", "-v", out_dir + ":/out", "-v", runner + ":/runner:ro",
           "python:3.12-slim", "python", "/runner/grade_runner.py", "6"]
    rc = subprocess.run(cmd).returncode
    if rc:
        sys.exit("container exited with code %d" % rc)
    counts, failed, why = collections.defaultdict(collections.Counter), {}, collections.defaultdict(list)
    passed, picked = {}, {}
    for l in open(os.path.join(out_dir, "results.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        name, k = meta[r["id"]]
        counts[name][r["status"]] += 1
        if r["status"] == "pass":
            passed[k] = name
            if r.get("picked"):   # an alternative solution passed where the first choice did not
                picked[k] = cands[r["id"]][r["picked"]]
                counts[name]["pass_with_alternative_solution"] += 1
        if r["status"] in ("fail", "timeout"):
            failed[k] = name
            if len(why[name]) < 5:
                why[name].append(r.get("why", r["status"])[-160:])
    gp, fp = os.path.join(data, "exec_grades.json"), os.path.join(data, "exec_failed_keys.json")
    grades = json.load(open(gp, encoding="utf-8")) if os.path.exists(gp) else {}
    old = json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else {}
    for name in counts:   # a set graded again replaces its earlier result
        grades[name] = {"counts": dict(counts[name]), "sample_failures": why[name]}
        old = {k: v for k, v in old.items() if v != name}
    old.update(failed)
    json.dump(grades, open(gp, "w", encoding="utf-8"), indent=1)
    json.dump(old, open(fp, "w", encoding="utf-8"), indent=1)
    for fname, new in (("exec_passed_keys.json", passed), ("exec_picked_answers.json", picked)):
        p = os.path.join(data, fname)
        cur = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
        if fname == "exec_passed_keys.json":
            cur = {k: v for k, v in cur.items() if v not in counts}   # sets graded again start fresh
        cur.update(new)
        json.dump(cur, open(p, "w", encoding="utf-8"))
    print(json.dumps({k: v["counts"] for k, v in grades.items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
