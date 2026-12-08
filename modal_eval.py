"""Answer the held-out questions with one model on one Modal GPU and save the answers. Run once per model.

  modal run modal_eval.py --model base  --tag base
  modal run modal_eval.py --model /mnt/halo/checkpoints/gemma4-26b-pass1-merged --tag pass1

Held-out sets (never trained on): data/gauntlet_answers_val.jsonl (exact expected answers) and data/arena_val.jsonl
(programs; scored afterwards by tools/score_eval.py). Greedy decoding, same prompts and limits for every model.
Answers land on the volume at /mnt/halo/eval/<tag>/ and are downloaded to eval/<tag>/ next to this file.
"""
import os
from pathlib import Path

import modal

HERE = Path(__file__).parent
SETS = {"gauntlet": ("gauntlet_answers_val.jsonl", 256), "arena": ("arena_val.jsonl", 1536),
        "public": ("eval_public.jsonl", 768),
        # apps = new casual program requests the untouched model answers for training; arena2 = wider held-out test
        "apps": ("apps_ask.jsonl", 1536), "arena2": ("arena2_val.jsonl", 1536),
        "gsm8k": ("gsm8k_test.jsonl", 512),   # GSM8K test split, 1,319 questions; none are in the training data
        # selfgen = NEW practice problems (not a benchmark): the untouched model answers them, keep_selfgen keeps what passes
        "selfgen": ("tests_in_prompt_candidates.jsonl", 1024)}   # public = HumanEval + MBPP test, graded by their own tests

from pyblocks import py_blocks  # noqa: E402

app = modal.App("halo-gemma-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
for _f, _n in SETS.values():
    image = image.add_local_file(HERE / "data" / _f, "/job/data/" + _f)
image = image.add_local_python_source("pyblocks", "behave_lib")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=os.environ.get("HALO_EVAL_GPU", "H100"), volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def answer(model: str, tag: str, limit: int = 0, batch: int = 12, sets: str = "gauntlet,arena", system: str = "") -> dict:
    import glob, json, time
    import torch
    import transformers
    from transformers import AutoTokenizer

    if model == "base":
        model = sorted(glob.glob("/mnt/halo/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/*"))[-1]
    print("MODEL", model, "transformers", transformers.__version__, flush=True)
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    last = None
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
        try:
            mdl = getattr(transformers, cls).from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
            print("LOADED with", cls, flush=True)
            break
        except Exception as e:  # try the next loader class
            last = e
            print("loader", cls, "failed:", repr(e)[:300], flush=True)
    else:
        raise last
    mdl.eval()

    out_dir = Path("/mnt/halo/eval") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, (fname, max_new) in SETS.items():
        if name not in sets.split(","):
            continue
        rows = [json.loads(l) for l in open("/job/data/" + fname, encoding="utf-8") if l.strip()]
        if limit:
            rows = rows[:limit]
        sysmsg = [{"role": "system", "content": system}] if system else []
        prompts = [tok.apply_chat_template(sysmsg + [{"role": "user", "content": r["messages"][0]["content"]}], tokenize=False,
                                           add_generation_prompt=True) for r in rows]
        order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
        outs, t0, new_tokens = [None] * len(rows), time.time(), 0
        def run_batch(idx):
            """Generate for these rows; on out-of-memory, split the batch in half and retry (12-03: a batch of 32
            long HumanEval prompts ran out of memory at the very end and lost the whole run)."""
            nonlocal new_tokens
            try:
                enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    gen = mdl.generate(**enc, max_new_tokens=max_new, do_sample=False)
            except RuntimeError:   # out of memory, or a CUDA attention error once memory is exhausted
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    outs[idx[0]] = ""
                    print("OOM on a single row, left empty:", idx[0], flush=True)
                    return
                run_batch(idx[:len(idx) // 2])
                run_batch(idx[len(idx) // 2:])
                return
            for j, i in enumerate(idx):
                new = gen[j][enc["input_ids"].shape[1]:]
                new_tokens += int((new != tok.pad_token_id).sum())
                outs[i] = tok.decode(new, skip_special_tokens=True)
            del enc, gen

        def save():
            with open(out_dir / (name + ".jsonl"), "w", encoding="utf-8") as f:
                for r, o in zip(rows, outs):
                    f.write(json.dumps({"question": r["messages"][0]["content"], "expected": r["messages"][1]["content"],
                                        "answer": o or "", "meta": {k: v for k, v in r.items() if k != "messages"}},
                                       ensure_ascii=False) + chr(10))
            volume.commit()

        for b in range(0, len(order), batch):
            # the longest prompts come last: use a quarter of the batch for the final fifth
            idx = order[b:b + batch]
            step = batch if b < 0.8 * len(order) else max(1, batch // 4)
            for c in range(0, len(idx), step):
                run_batch(idx[c:c + step])
            print(name, min(b + batch, len(order)), "/", len(order), "%.0fs" % (time.time() - t0), flush=True)
            if (b // batch) % 4 == 3:
                save()        # keep what is done: two runs lost everything by failing on the last batch
        save()
        stats[name] = {"rows": len(rows), "seconds": round(time.time() - t0), "new_tokens": new_tokens}
    volume.commit()
    print("STATS", json.dumps(stats), flush=True)
    return stats


@app.local_entrypoint()
def main(model: str = "base", tag: str = "base", limit: int = 0, batch: int = 12, sets: str = "gauntlet,arena", system: str = ""):
    print(answer.remote(model, tag, limit, batch, sets, system))


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=16, memory=16384)
def grade(tags: str) -> dict:
    """Run each public-benchmark answer against that benchmark's own tests, inside this container (never on the PC).
    One python process per answer, 10 s limit. Writes /mnt/halo/eval/<tag>/public_graded.jsonl."""
    import json, re, subprocess, sys, tempfile
    from concurrent.futures import ThreadPoolExecutor

    block = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)

    def program(r):
        bs = py_blocks(r["answer"])
        code = max(bs, key=len) if bs else r["answer"]
        meta = r["meta"]
        if meta["set"] == "humaneval" and ("def " + meta["entry"]) not in code:
            code = meta["prompt"] + code          # the model wrote only the body
        return code + "\n\n" + meta["test"]

    def run(r):
        with tempfile.TemporaryDirectory() as d:
            open(d + "/main.py", "w", encoding="utf-8").write(program(r))
            try:
                p = subprocess.run([sys.executable, "main.py"], cwd=d, capture_output=True, text=True, timeout=10)
                return "pass" if p.returncode == 0 else "fail"
            except subprocess.TimeoutExpired:
                return "timeout"

    out = {}
    for tag in tags.split(","):
        rows = [json.loads(l) for l in open("/mnt/halo/eval/%s/public.jsonl" % tag, encoding="utf-8")]
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(run, rows))
        with open("/mnt/halo/eval/%s/public_graded.jsonl" % tag, "w", encoding="utf-8") as f:
            for r, v in zip(rows, res):
                f.write(json.dumps({"set": r["meta"]["set"], "task_id": r["meta"]["task_id"], "result": v}) + "\n")
        out[tag] = {s: {"rows": sum(r["meta"]["set"] == s for r in rows),
                        "pass": sum(v == "pass" and r["meta"]["set"] == s for r, v in zip(rows, res))}
                    for s in ("humaneval", "mbpp")}
    volume.commit()
    print("GRADES", json.dumps(out), flush=True)
    return out


_cand = HERE / "data" / "tests_in_prompt_candidates.jsonl"
verify_image = image.add_local_file(_cand, "/job/data/candidates.jsonl") if _cand.exists() else image


@app.function(image=verify_image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=16, memory=16384)
def verify() -> dict:
    """Run every candidate row's answer against its own tests in this container; keep the rows that pass.
    Writes /mnt/halo/eval/tests_in_prompt.jsonl (messages only) and prints counts per source."""
    import collections, json, re, subprocess, sys, tempfile
    from concurrent.futures import ThreadPoolExecutor

    block = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
    rows = [json.loads(l) for l in open("/job/data/candidates.jsonl", encoding="utf-8")]

    def run(r):
        code = py_blocks(r["messages"][1]["content"])[0] + chr(10) * 2 + r["test"]
        with tempfile.TemporaryDirectory() as d:
            open(d + "/main.py", "w", encoding="utf-8").write(code)
            try:
                return subprocess.run([sys.executable, "main.py"], cwd=d, capture_output=True, timeout=10).returncode == 0
            except subprocess.TimeoutExpired:
                return False

    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(run, rows))
    counts = collections.Counter()
    with open("/mnt/halo/eval/tests_in_prompt.jsonl", "w", encoding="utf-8") as f:
        for r, v in zip(rows, ok):
            counts[r["source"] + ("_pass" if v else "_fail")] += 1
            if v:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + chr(10))
    volume.commit()
    print("VERIFY", json.dumps(counts), flush=True)
    return dict(counts)


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=16, memory=16384)
def keep_selfgen(tag: str = "base") -> dict:
    """Run the model's own answers to the practice problems against each problem's tests; keep whole replies that
    pass and were not cut off. Writes /mnt/halo/eval/selfgen_<tag>.jsonl (messages only)."""
    import collections, json, re, subprocess, sys, tempfile
    from concurrent.futures import ThreadPoolExecutor

    block = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
    rows = [json.loads(l) for l in open("/mnt/halo/eval/%s/selfgen.jsonl" % tag, encoding="utf-8")]

    def run(r):
        bs = py_blocks(r["answer"])
        if not bs or r["answer"].count("```") % 2:
            return "no_code_or_cut_off"
        with tempfile.TemporaryDirectory() as d:
            open(d + "/main.py", "w", encoding="utf-8").write(max(bs, key=len) + chr(10) * 2 + r["meta"]["test"])
            try:
                ok = subprocess.run([sys.executable, "main.py"], cwd=d, capture_output=True, timeout=10).returncode == 0
                return "pass" if ok else "fail"
            except subprocess.TimeoutExpired:
                return "timeout"

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(run, rows))
    counts = collections.Counter()
    with open("/mnt/halo/eval/selfgen_%s.jsonl" % tag, "w", encoding="utf-8") as f:
        for r, v in zip(rows, res):
            counts[r["meta"]["source"] + "_" + v] += 1
            if v == "pass":
                f.write(json.dumps({"messages": [{"role": "user", "content": r["question"]},
                                                 {"role": "assistant", "content": r["answer"].strip()}]},
                                   ensure_ascii=False) + chr(10))
    volume.commit()
    print("SELFGEN", json.dumps(counts), flush=True)
    return dict(counts)


@app.function(image=verify_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def selfloop(model: str = "base", tag: str = "base", tries: int = 3, batch: int = 24) -> dict:
    """Retry loop with early exit, for making training rows (NOT for scoring a benchmark).

    Every practice problem in the candidates file is asked again, as the same single question, until an answer
    passes that problem's tests or `tries` runs out: try 0 is the greedy answer (reused from
    /mnt/halo/eval/<tag>/selfgen.jsonl when it is there), later tries sample at temperature 0.8. A problem leaves
    the loop the moment it passes. Kept row = the question and the first whole reply that passed, so each row is
    a clean one-turn example in the model's own style. Writes /mnt/halo/eval/selfgen_<tag>_loop.jsonl."""
    import collections, glob, json, re, subprocess, sys, tempfile
    from concurrent.futures import ThreadPoolExecutor
    import torch
    import transformers
    from transformers import AutoTokenizer

    block = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
    rows = [json.loads(l) for l in open("/job/data/candidates.jsonl", encoding="utf-8")]
    qs = [r["messages"][0]["content"] for r in rows]

    def passes(i, answer):
        bs = py_blocks(answer or "")
        if not bs or answer.count("```") % 2:
            return False
        with tempfile.TemporaryDirectory() as d:
            open(d + "/main.py", "w", encoding="utf-8").write(max(bs, key=len) + chr(10) * 2 + rows[i]["test"])
            try:
                return subprocess.run([sys.executable, "main.py"], cwd=d, capture_output=True, timeout=10).returncode == 0
            except subprocess.TimeoutExpired:
                return False

    def check(pairs):
        with ThreadPoolExecutor(8) as ex:
            return list(ex.map(lambda p: passes(*p), pairs))

    kept, passed_on, todo = {}, collections.Counter(), list(range(len(rows)))
    first = Path("/mnt/halo/eval/%s/selfgen.jsonl" % tag)
    greedy = {}
    if first.exists():
        for l in open(first, encoding="utf-8"):
            r = json.loads(l)
            if r["answer"]:
                greedy[r["question"]] = r["answer"]
    have = [i for i in todo if qs[i] in greedy]
    for i, ok in zip(have, check([(i, greedy[qs[i]]) for i in have])):
        if ok:
            kept[i] = greedy[qs[i]]
            passed_on["try0_greedy"] += 1
    print("reused greedy answers:", len(have), "passing:", len(kept), flush=True)

    if model == "base":
        model = sorted(glob.glob("/mnt/halo/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/*"))[-1]
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    mdl = transformers.AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
    prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for q in qs]

    def generate(idx, sample):
        out = {}

        def run(part):
            try:
                enc = tok([prompts[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    kw = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
                    gen = mdl.generate(**enc, max_new_tokens=1024, **kw)
            except RuntimeError:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                if len(part) > 1:
                    run(part[:len(part) // 2])
                    run(part[len(part) // 2:])
                return
            for j, i in enumerate(part):
                out[i] = tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)

        order = sorted(idx, key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch):
            run(order[b:b + batch])
        return out

    for t in range(tries):
        todo = [i for i in range(len(rows)) if i not in kept and not (t == 0 and qs[i] in greedy)]
        if not todo:
            continue
        ans = generate(todo, sample=t > 0)
        got = [i for i in todo if i in ans]
        for i, ok in zip(got, check([(i, ans[i]) for i in got])):
            if ok:
                kept[i] = ans[i]
                passed_on["try%d_%s" % (t, "sampled" if t else "greedy")] += 1
        print("after try", t, "asked", len(todo), "kept so far", len(kept), "of", len(rows), flush=True)
        with open("/mnt/halo/eval/selfgen_%s_loop.jsonl" % tag, "w", encoding="utf-8") as f:
            for i in sorted(kept):
                f.write(json.dumps({"messages": [{"role": "user", "content": qs[i]},
                                                 {"role": "assistant", "content": kept[i].strip()}]},
                                   ensure_ascii=False) + chr(10))
        volume.commit()
    passed_on["never_passed"] = len(rows) - len(kept)
    print("SELFLOOP", json.dumps(passed_on), flush=True)
    return dict(passed_on)


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=16, memory=16384)
def smoke(tags: str, name: str = "arena") -> dict:
    """Run every arena reply's program in this container (never on the PC) and sort what happens. The arena
    requests are open-ended ("make me a dice roller"), so there is no expected output: this only answers "does
    the program start and run without a code error". Each program runs twice, 8 s each: with no input, and with
    twenty lines of "5". Per reply, the worse of the two runs counts:
      no_code / syntax_error / code_error (NameError, TypeError, ... raised by the program itself) /
      missing_package (imports something not installed here) / bad_input (ValueError, KeyError or IndexError
      on my junk input, so not proof of a bug) / timeout / ok (clean exit, or ran until the input ended).
    Writes /mnt/halo/eval/<tag>/arena_smoke.jsonl."""
    import ast, collections, json, re, subprocess, sys, tempfile
    from concurrent.futures import ThreadPoolExecutor

    block = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
    rank = ["ok", "timeout", "bad_input", "missing_package", "code_error", "syntax_error", "no_code"]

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
        a, b = one(code, ""), one(code, "5\n" * 20)
        return max((a, b), key=lambda x: rank.index(x[0]))

    out = {}
    for tag in tags.split(","):
        rows = [json.loads(l) for l in open("/mnt/halo/eval/%s/%s.jsonl" % (tag, name), encoding="utf-8")]
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(run, rows))
        with open("/mnt/halo/eval/%s/%s_smoke.jsonl" % (tag, name), "w", encoding="utf-8") as f:
            for v, e in res:
                f.write(json.dumps({"result": v, "exception": e}) + chr(10))
        c = collections.Counter(v for v, _ in res)
        out[tag] = {"rows": len(rows), **{k: c.get(k, 0) for k in rank},
                    "code_error_types": dict(collections.Counter(e for v, e in res if v == "code_error").most_common(6))}
    volume.commit()
    print("SMOKE", json.dumps(out), flush=True)
    return out


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=16, memory=16384)
def behave(tags: str, name: str = "arena") -> dict:
    """Run each one-shot program and check it does its job (see behave_lib). Writes <name>_behave.jsonl per tag."""
    import ast, collections, json
    from concurrent.futures import ThreadPoolExecutor
    import behave_lib

    def run(r):
        k = behave_lib.kind(r["question"])
        bs = py_blocks(r["answer"] or "")
        if not bs:
            return k, "no_code"
        code = max(bs, key=len)
        try:
            ast.parse(code)
        except (SyntaxError, ValueError):
            return k, "no_code"
        return behave_lib.check(r["question"], code)

    out = {}
    for tag in tags.split(","):
        rows = [json.loads(l) for l in open("/mnt/halo/eval/%s/%s.jsonl" % (tag, name), encoding="utf-8")]
        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(run, rows))
        with open("/mnt/halo/eval/%s/%s_behave.jsonl" % (tag, name), "w", encoding="utf-8") as f:
            for k, v in res:
                f.write(json.dumps({"kind": k, "verdict": v}) + chr(10))
        c = collections.Counter(res)
        out[tag] = {k: {v: c[(k, v)] for (k2, v) in c if k2 == k} for k in sorted({k for k, _ in res})}
    volume.commit()
    print("BEHAVE", json.dumps(out), flush=True)
    return out


_gq = HERE / "data" / "gauntlet_selfask.jsonl"
gq_image = image.add_local_file(_gq, "/job/data/gauntlet_selfask.jsonl") if _gq.exists() else image


@app.function(image=gq_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def selfloop_exact(model: str = "base", tag: str = "base", tries: int = 3, batch: int = 32) -> dict:
    """Same retry loop as selfloop, for questions with one exact expected answer (the Gauntlet TRAINING rows,
    never the held-out ones). The model answers in its own way; a reply is kept when its last non-empty line is
    the expected answer. Why (12-03): rows that held only the bare answer taught the tuned model to state a date
    or a total without working it out. Writes /mnt/halo/eval/selfexact_<tag>.jsonl."""
    import collections, glob, json, re
    import torch
    import transformers
    from transformers import AutoTokenizer

    rows = [json.loads(l) for l in open("/job/data/gauntlet_selfask.jsonl", encoding="utf-8")]
    qs = [r["messages"][0]["content"] for r in rows]
    want = [r["messages"][1]["content"] for r in rows]
    norm = lambda s: re.sub(r"\s+", " ", str(s)).strip().strip("*`\"' .")

    def ok(i, answer):
        lines = [l for l in (answer or "").strip().splitlines() if l.strip()]
        if not lines:
            return False
        if norm(lines[-1]) == norm(want[i]):
            return True
        try:
            e = json.loads(want[i])
        except ValueError:
            return False
        if isinstance(e, (int, float, str)):
            return False
        m = re.search(r"```(?:json)?\n(.*?)```\s*$", answer.strip(), re.S)
        try:
            return json.loads(m.group(1) if m else lines[-1]) == e
        except ValueError:
            return False

    if model == "base":
        model = sorted(glob.glob("/mnt/halo/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/*"))[-1]
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    mdl = transformers.AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
    prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for q in qs]

    def generate(idx, sample):
        out = {}

        def run(part):
            try:
                enc = tok([prompts[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    kw = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
                    gen = mdl.generate(**enc, max_new_tokens=768, **kw)
            except RuntimeError:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                if len(part) > 1:
                    run(part[:len(part) // 2])
                    run(part[len(part) // 2:])
                return
            for j, i in enumerate(part):
                out[i] = tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)

        order = sorted(idx, key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch):
            run(order[b:b + batch])
            if (b // batch) % 10 == 0:
                print("  generated", min(b + batch, len(order)), "/", len(order), flush=True)
        return out

    kept, passed_on = {}, collections.Counter()
    for t in range(tries):
        todo = [i for i in range(len(rows)) if i not in kept]
        ans = generate(todo, sample=t > 0)
        for i in todo:
            if i in ans and ok(i, ans[i]):
                kept[i] = ans[i]
                passed_on["try%d" % t] += 1
        print("after try", t, "asked", len(todo), "kept so far", len(kept), "of", len(rows), flush=True)
        with open("/mnt/halo/eval/selfexact_%s.jsonl" % tag, "w", encoding="utf-8") as f:
            for i in sorted(kept):
                f.write(json.dumps({"messages": [{"role": "user", "content": qs[i]},
                                                 {"role": "assistant", "content": kept[i].strip()}]},
                                   ensure_ascii=False) + chr(10))
        volume.commit()
    passed_on["never_passed"] = len(rows) - len(kept)
    print("SELFEXACT", json.dumps(passed_on), flush=True)
    return dict(passed_on)


_og = Path("F:/halo-data/osworld-g/test.parquet")
og_image = image.add_local_file(_og, "/job/data/osworld_g.parquet") if _og.exists() else image


@app.function(image=og_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def ground(model: str = "base", tag: str = "base", limit: int = 0, style: str = "pixel", tokens: int = 0) -> dict:
    """Screen grounding baseline on OSWorld-G (MMInstruction/OSWorld-G, 510 items, evaluation only, never trained
    on): one screenshot and one instruction per item, the model names the point to click, and the answer counts
    when the point is inside the annotated target. The reply's first two numbers are read as the point. Both
    readings are scored, because the model may answer in pixels or on a 0-1000 scale:
      pixel = numbers are pixels of the screenshot;  norm1000 = numbers are x,y on a 0-1000 scale.
    Items whose target is a refusal are skipped. Writes /mnt/halo/eval/<tag>/ground.jsonl."""
    import collections, glob, io, json, re
    import pandas as pd
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from PIL import Image

    df = pd.read_parquet("/job/data/osworld_g.parquet")
    print("ROWS", len(df), dict(df["box_type"].value_counts()), flush=True)
    if limit:
        df = df.head(limit)
    if model == "base":
        model = sorted(glob.glob("/mnt/halo/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/*"))[-1]
    print("loading processor", flush=True)
    proc = transformers.AutoProcessor.from_pretrained(model)
    if tokens:      # image detail: soft tokens per image (the checkpoint ships 280; a 1920x1080 screen is then seen very coarsely)
        for obj in (proc, getattr(proc, "image_processor", None)):
            for name in ("max_soft_tokens", "image_seq_length"):
                if obj is not None and hasattr(obj, name):
                    setattr(obj, name, tokens)
        print("IMAGE TOKENS", tokens, flush=True)
    print("loading model", flush=True)
    mdl = transformers.AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda").eval()
    print("LOADED", type(mdl).__name__, flush=True)

    def inside(x, y, kind, c):
        if kind == "bbox":
            return c[0] <= x <= c[0] + c[2] and c[1] <= y <= c[1] + c[3]
        if len(c) == 4:  # the released file gives a polygon as two corners of its rectangle (the paper's numbers
            # are re-scored by tools/screen_rule.py against the benchmark's own outline; the two rules differ on at most one item)
            return min(c[0], c[2]) <= x <= max(c[0], c[2]) and min(c[1], c[3]) <= y <= max(c[1], c[3])
        pts = list(zip(c[0::2], c[1::2]))          # polygon: ray casting
        hit, j = False, len(pts) - 1
        for i in range(len(pts)):
            (xi, yi), (xj, yj) = pts[i], pts[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi:
                hit = not hit
            j = i
        return hit

    out, counts = [], collections.Counter()
    for n, (_, r) in enumerate(df.iterrows()):
        kind = str(r["box_type"])
        if kind not in ("bbox", "polygon"):
            counts["skipped_" + kind] += 1
            continue
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        w, h = img.size
        text = ("This is a %dx%d screenshot. Task: %s\nReply with only the point to click, as JSON: "
                "{\"x\": <pixels from the left>, \"y\": <pixels from the top>}" % (w, h, r["instruction"]))
        if style == "norm":      # the prompt the screen-locating rows are trained with (0-1000 scale stated)
            text = ("Task: %s\nReply with only the point to click, as JSON {\"x\": <0-1000>, \"y\": <0-1000>}, where x runs "
                    "left to right and y top to bottom across the screenshot." % r["instruction"])
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]
        enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = mdl.generate(**enc, max_new_tokens=48, do_sample=False)
        reply = proc.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", reply)[:2]]
        c = [float(v) for v in r["box_coordinates"]]
        px = len(nums) == 2 and inside(nums[0], nums[1], kind, c)
        nm = len(nums) == 2 and inside(nums[0] / 1000 * w, nums[1] / 1000 * h, kind, c)
        counts["items"] += 1
        counts["pixel"] += bool(px)
        counts["norm1000"] += bool(nm)
        counts["no_point"] += len(nums) != 2
        out.append({"id": r["id"], "instruction": r["instruction"], "size": [w, h], "reply": reply, "pixel": bool(px), "norm1000": bool(nm)})
        if n % 25 == 0 or n < 3:
            print("ground", n, "/", len(df), dict(counts), "| last reply:", reply[:60].replace(chr(10), " "), flush=True)
    d = Path("/mnt/halo/eval") / tag
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "ground.jsonl", "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + chr(10))
    volume.commit()
    print("GROUND", json.dumps(counts), flush=True)
    return dict(counts)


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=2 * 3600, cpu=8, memory=65536)
def soup(names: str, out: str, weights: str = "") -> dict:
    """Average the weights of several merged models (same base, same file layout) into one model.

    names: comma list of merged folder names under /mnt/halo/checkpoints, e.g.
           gemma4-26b-pass6-merged,gemma4-26b-pass7-merged ; weights: optional comma list, default equal.
    Tensor by tensor, shard by shard, in float32 and written back in each tensor's own dtype. Non-weight files
    (config, tokenizer, processor) are copied from the first model. Writes /mnt/halo/checkpoints/<out>."""
    import glob, os, shutil
    import torch
    from safetensors.torch import load_file, save_file

    root = "/mnt/halo/checkpoints/"
    dirs = [root + n for n in names.split(",")]
    w = [float(x) for x in weights.split(",")] if weights else [1.0] * len(dirs)
    w = [x / sum(w) for x in w]
    dst = root + out
    os.makedirs(dst, exist_ok=True)
    shards = sorted(os.path.basename(p) for p in glob.glob(dirs[0] + "/*.safetensors"))
    for d in dirs[1:]:
        assert sorted(os.path.basename(p) for p in glob.glob(d + "/*.safetensors")) == shards, "shard layout differs: " + d
    for f in os.listdir(dirs[0]):
        if not f.endswith(".safetensors") and os.path.isfile(os.path.join(dirs[0], f)):
            shutil.copy(os.path.join(dirs[0], f), os.path.join(dst, f))
    changed = total = 0
    for s in shards:
        parts = [load_file(os.path.join(d, s)) for d in dirs]
        assert all(p.keys() == parts[0].keys() for p in parts), "tensor names differ in " + s
        merged = {}
        for k, t0 in parts[0].items():
            total += 1
            if not t0.is_floating_point() or all(torch.equal(t0, p[k]) for p in parts[1:]):
                merged[k] = t0
                continue
            changed += 1
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for wi, p in zip(w, parts):
                acc += wi * p[k].to(torch.float32)
            merged[k] = acc.to(t0.dtype)
        save_file(merged, os.path.join(dst, s), metadata={"format": "pt"})
        print("SHARD", s, "tensors", len(merged), flush=True)
        del parts, merged
    volume.commit()
    res = {"models": names.split(","), "weights": w, "tensors": total, "averaged": changed, "out": dst}
    print("SOUP", res, flush=True)
    return res


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=2 * 3600, cpu=8, memory=65536)
def blend(spec: str, out: str) -> dict:
    """Weighted sum of models that share tensor names but not necessarily shard files.

    spec: "name:weight,name:weight,..." ; a name is a merged folder under /mnt/halo/checkpoints, or "base" for the
    untouched model. Weights are used as given (not normalised), so "soupT:1,screen:1,base:-1" adds the screen
    model's change on top of soupT. The first name gives the file layout and the non-weight files.
    Writes /mnt/halo/checkpoints/<out>."""
    import glob, os, shutil
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    root = "/mnt/halo/checkpoints/"
    parts = [p.split(":") for p in spec.split(",")]
    dirs, w = [], []
    for name, weight in parts:
        dirs.append(sorted(glob.glob("/mnt/halo/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/*"))[-1] if name == "base" else root + name)
        w.append(float(weight))
    index = []
    for d in dirs:
        m = {}
        for f in sorted(glob.glob(d + "/*.safetensors")):
            with safe_open(f, framework="pt") as h:
                for k in h.keys():
                    m[k] = f
        index.append(m)
    missing = [len(set(index[0]) - set(m)) for m in index]
    assert not any(missing), "tensor names missing per model: %s" % missing
    dst = root + out
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(dirs[0]):
        if not f.endswith(".safetensors") and os.path.isfile(os.path.join(dirs[0], f)):
            shutil.copy(os.path.join(dirs[0], f), os.path.join(dst, f))
    handles = {}

    def get(f):
        if f not in handles:
            handles[f] = safe_open(f, framework="pt")
        return handles[f]

    changed = total = 0
    for shard in sorted(glob.glob(dirs[0] + "/*.safetensors")):
        merged = {}
        for k in get(shard).keys():
            total += 1
            t0 = get(shard).get_tensor(k)
            if not t0.is_floating_point():
                merged[k] = t0
                continue
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for wi, m in zip(w, index):
                acc += wi * get(m[k]).get_tensor(k).to(torch.float32)
            merged[k] = acc.to(t0.dtype)
            changed += 1
        save_file(merged, os.path.join(dst, os.path.basename(shard)), metadata={"format": "pt"})
        print("SHARD", os.path.basename(shard), len(merged), flush=True)
        del merged
    volume.commit()
    res = {"spec": spec, "tensors": total, "summed": changed, "out": dst}
    print("BLEND", res, flush=True)
    return res
