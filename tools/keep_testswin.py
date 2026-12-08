"""Pass counts for the tests-decide requests (held-out part = a small check set; train part = teacher pool) and
data/testswin_sft.jsonl: the untouched model's own answers that passed, train part only, minus any that hard-code
a test input inside the function."""
import json, re, collections
def load(t):
    rows = [json.loads(l) for l in open("eval/%s/public.jsonl" % t, encoding="utf-8")]
    res = [json.loads(l)["result"] == "pass" for l in open("eval/%s/public_graded.jsonl" % t, encoding="utf-8")]
    return rows, res
out = {}
for t in ("base-tw", "mix1-tw"):
    rows, res = load(t)
    c = collections.Counter(); n = collections.Counter()
    for r, v in zip(rows, res):
        n[r["meta"]["part"]] += 1; c[r["meta"]["part"]] += v
    print(t, {k: "%d/%d" % (c[k], n[k]) for k in n})
    out[t] = (rows, res)
rows, res = out["base-tw"]
kept, hard = [], 0
for r, v in zip(rows, res):
    if not v or r["meta"]["part"] != "train":
        continue
    a = r["answer"]
    bs = re.findall(r"```(?:python|py)?\n(.*?)```", a, re.S)
    code = max(bs, key=len) if bs else a
    body = "\n".join(l for l in code.splitlines() if not l.strip().startswith(("assert", "print", "#")))
    lits = set()
    for call in r["meta"]["args"]:
        inner = call[call.index("(") + 1:-1].strip()
        if len(inner) >= 4:
            lits.add(inner)
    if any(x in body for x in lits) or re.search(r"if\s+\w+\s*==\s*.+:\s*\n?\s*return\s+[-\d'\"\[(]", body) and len(body.splitlines()) < 8:
        hard += 1
        continue
    kept.append({"messages": [{"role": "user", "content": r["question"]}, {"role": "assistant", "content": a.strip()}]})
with open("data/testswin_sft.jsonl", "w", encoding="utf-8") as f:
    for k in kept:
        f.write(json.dumps(k, ensure_ascii=False) + "\n")
print("kept", len(kept), "dropped as hard-coded", hard)
