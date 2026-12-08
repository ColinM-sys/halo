"""Rows that teach "the given tests decide, not the wording".

Source: training rows that already show tests in the request and carry a solution that passes them (none are from
any test set). For each, one small logic change is made to the solution (max<->min, < <-> <=, +1 <-> -1, and<->or,
every-other-item offset, sort direction, 0<->1). The changed function is run on the SAME test inputs and its results
become the new expected values. The task wording is left alone, so wording and tests now disagree slightly and
only reading the tests gives the right function. Nothing is hand-written per problem and every row is verified by
running it. Code runs in a Modal CPU container, never on the PC.

  python -m modal run modal_mut.py        -> data/testswin_sft.jsonl (train), data/testswin_val.jsonl (held out)
"""
import json, modal

app = modal.App("halo-gemma-mut")
image = modal.Image.debian_slim(python_version="3.11")

RUNNER = r'''
import sys, json, ast
src, calls = json.load(open(sys.argv[1]))
g = {}
try:
    exec(src, g)
    out = []
    for c in calls:
        v = eval(c, g)
        r = repr(v)
        ast.literal_eval(r)
        out.append([type(v).__name__, r])
    print("OK" + json.dumps(out))
except BaseException as e:
    print("ERR" + type(e).__name__)
'''


@app.function(image=image, cpu=2, timeout=3000)
def mutate(chunk):
    import ast, copy, os, random, re, subprocess, sys, tempfile
    d = tempfile.mkdtemp()
    open(os.path.join(d, "runner.py"), "w").write(RUNNER)

    def run(src, calls):
        p = os.path.join(d, "in.json")
        json.dump([src, calls], open(p, "w"))
        try:
            o = subprocess.run([sys.executable, "runner.py", p], cwd=d, capture_output=True, text=True, timeout=4).stdout.strip()
        except Exception:
            return None
        return json.loads(o[2:]) if o.startswith("OK") else None

    class Sites(ast.NodeVisitor):
        def __init__(self):
            self.n = 0
        def generic_visit(self, node):
            if kinds(node):
                self.n += 1
            super().generic_visit(node)

    def kinds(node):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            return "cmp"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min", "sorted"):
            return "call"
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) and isinstance(node.right, ast.Constant) and node.right.value == 1 and type(node.right.value) is int and not getattr(node, "_insub", False):
            return "pm1"
        if isinstance(node, ast.BoolOp):
            return "bool"
        if isinstance(node, ast.Slice) and isinstance(node.step, ast.Constant) and node.step.value == 2:
            return "slice"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" and len(node.args) == 1:
            return "range"
        return None

    class Mut(ast.NodeTransformer):
        def __init__(self, target):
            self.i, self.target, self.what = 0, target, None
        def generic_visit(self, node):
            k = kinds(node)
            if k:
                self.i += 1
                if self.i == self.target:
                    self.what = k
                    if k == "cmp":
                        o = node.ops[0]
                        node.ops = [{ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}[type(o)]()]
                    elif k == "call":
                        if node.func.id == "sorted":
                            kw = [x for x in node.keywords if x.arg == "reverse"]
                            if kw:
                                node.keywords = [x for x in node.keywords if x.arg != "reverse"]
                            else:
                                node.keywords.append(ast.keyword(arg="reverse", value=ast.Constant(True)))
                        else:
                            node.func.id = "min" if node.func.id == "max" else "max"
                    elif k == "pm1":
                        node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
                    elif k == "bool":
                        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                    elif k == "slice":
                        node.lower = None if node.lower is not None else ast.Constant(1)
                    elif k == "range":
                        node.args = [ast.Constant(1), ast.BinOp(node.args[0], ast.Add(), ast.Constant(1))]
            return super().generic_visit(node)

    out = []
    for idx, user, answer in chunk:
        rnd = random.Random(idx)
        m = re.search(r"```(?:python)?\n(.*?)```", user, re.S)
        blocks = re.findall(r"```(?:python)?\n(.*?)```", answer, re.S)
        if not m or not blocks:
            continue
        calls = []
        try:
            for line in m.group(1).splitlines():
                if not line.strip().startswith("assert"):
                    continue
                t = ast.parse(line.strip()).body[0].test
                if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq) and isinstance(t.left, ast.Call)):
                    calls = []
                    break
                calls.append(ast.unparse(t.left))
            tree = ast.parse(blocks[0])
        except Exception:
            continue
        if len(calls) < 2:
            continue
        body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign))]
        for n in body:   # comments and docstrings describe the unchanged logic, so they go
            for f in ast.walk(n):
                if isinstance(f, (ast.FunctionDef, ast.ClassDef)) and f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) and isinstance(f.body[0].value.value, str) and len(f.body) > 1:
                    f.body = f.body[1:]
        tree.body = body
        if not any(isinstance(n, ast.FunctionDef) for n in body):
            continue
        base = run(ast.unparse(tree), calls)
        if base is None:
            continue
        for n in ast.walk(tree):   # an index nudged by one is nonsense code, not a different reading of the task
            if isinstance(n, ast.Subscript):
                for k in ast.walk(n.slice):
                    k._insub = True
        s = Sites(); s.visit(tree)
        seen = set()
        order = list(range(1, s.n + 1)); rnd.shuffle(order)
        for target in order[:25]:
            t2 = copy.deepcopy(tree)
            mu = Mut(target); t2 = ast.fix_missing_locations(mu.visit(t2))
            try:
                src = ast.unparse(t2)
            except Exception:
                continue
            got = run(src, calls)
            if got is None:
                continue
            if [g[0] for g in got] != [b[0] for b in base]:
                continue
            diff = sum(g[1] != b[1] for g, b in zip(got, base))
            if diff == 0:
                continue
            if len({g[1] for g in got}) < len({b[1] for b in base}):   # collapsed to a constant: not a real variant
                continue
            if any(len(g[1]) > 300 for g in got) or any(g[1] in ("[]", "()", "''", "{}", "None") and b[1] != g[1] for g, b in zip(got, base)):
                continue
            if mu.what in seen:
                continue
            seen.add(mu.what)
            out.append({"idx": idx, "what": mu.what, "diff": diff, "code": src, "calls": calls,
                        "expected": [g[1] for g in got], "old_expected": [b[1] for b in base]})
            if len(seen) == 2:
                break
    return out


LEAD = ["The tests pin down the exact behaviour, so I worked from them. For example `{c}` has to give `{e}`.",
        "I went by the tests here, since they show exactly what is expected (`{c}` should be `{e}`).",
        "Reading the tests closely: `{c}` must return `{e}`, so the function is written to match that.",
        "The expected values in the tests decide the details. `{c}` needs to come out as `{e}`.",
        "Checked against the given tests first. `{c}` has to equal `{e}`, and the function below does that."]
TAIL = ["This passes all {n} of the given tests.", "All {n} tests pass with this.", "It returns the expected value for each of the {n} tests.", ""]


@app.local_entrypoint()
def main(src: str = "data/pass8c.jsonl", holdout: int = 90):
    import random, re
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    todo = [(i, r["messages"][0]["content"], r["messages"][1]["content"]) for i, r in enumerate(rows)
            if isinstance(r["messages"][0]["content"], str) and "assert " in r["messages"][0]["content"] and len(r["messages"]) == 2]
    print("rows with tests:", len(todo))
    chunks = [todo[i::24] for i in range(24)]
    got = [x for part in mutate.map(chunks) for x in part]
    got.sort(key=lambda x: x["idx"])
    rnd = random.Random(7)
    rnd.shuffle(got)
    import collections
    print("variants:", len(got), collections.Counter(x["what"] for x in got))
    # Teacher mode: the changed function is only used to produce the tests. The untouched model then answers the
    # request and only answers that pass these tests are kept (keep_testswin.py), so no contorted code is trained on.
    ids = sorted({x["idx"] for x in got}); rnd.shuffle(ids); hold = set(ids[:holdout])
    n = {"train": 0, "val": 0}
    with open("data/testswin_ask.jsonl", "w", encoding="utf-8") as f:
        for j, x in enumerate(got):
            user = rows[x["idx"]]["messages"][0]["content"]
            tests = "\n".join("assert %s == %s" % (c, e) for c, e in zip(x["calls"], x["expected"]))
            new_user = re.sub(r"```(?:python)?\n.*?```", lambda m: "```python\n" + tests + "\n```", user, count=1, flags=re.S)
            part = "val" if x["idx"] in hold else "train"
            n[part] += 1
            f.write(json.dumps({"messages": [{"role": "user", "content": new_user}, {"role": "assistant", "content": ""}],
                                "set": "mbpp", "task_id": "tw%d" % j, "part": part, "what": x["what"], "test": tests,
                                "args": [c for c in x["calls"]]}, ensure_ascii=False) + "\n")
    print("ask rows", n)
