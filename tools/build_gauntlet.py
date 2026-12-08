"""Turn the local Gauntlet gym runs into "evidence in the prompt -> one answer" rows.

usage: python -I build_gauntlet.py <training_export_dir> <out_dir>
Reads gym_local_full.jsonl and gym_local_full_val.jsonl (written by the Gauntlet coordinator's exporter: our own
generated tasks, expected answers computed by the generator's code, answered by a local model). Writes
data/gauntlet_answers.jsonl and data/gauntlet_answers_val.jsonl. A missing input file is skipped.

Kept: the model was really called (model_calls >= 1), its answer equals the expected answer, at most
PER_TEMPLATE rows per task template (20-35 templates produce thousands of near-identical tasks), no owner name.
These are NOT tool-use rows: in these runs the agent's code calls the tools and the model answers once, so the
row is the task with its clues and documents as the user turn and the model's reply as the assistant turn.
Model output (a local open model), so the rows go only into the wider mixes.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import collections, hashlib, json, os, random, re, sys

PER_TEMPLATE = 150
PER_TEMPLATE_VAL = 20
SEED = 20261203
MAX_CHARS = 22000


def norm(a):
    if not isinstance(a, str):
        return json.dumps(a, sort_keys=True, separators=(",", ":"))
    try:
        return json.dumps(json.loads(a), sort_keys=True, separators=(",", ":"))
    except ValueError:
        return re.sub(r"\s+", " ", a).strip().lower()


def text_of(x):
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        title = x.get("title") or x.get("doc_id") or x.get("id") or ""
        body = x.get("text") or x.get("content") or x.get("body")
        if body is None:
            return json.dumps(x, ensure_ascii=False)
        return ("%s\n%s" % (title, body)).strip()
    return json.dumps(x, ensure_ascii=False)


def question(t):
    parts = [t["description"].strip()]
    if t.get("clues"):
        parts.append("Facts:\n" + "\n".join("- " + text_of(c) for c in t["clues"]))
    if t.get("docs"):
        parts.append("Documents:\n\n" + "\n\n".join(text_of(d) for d in t["docs"]))
    if t.get("schema"):
        parts.append("JSON schema:\n" + json.dumps(t["schema"], ensure_ascii=False))
    if t.get("output_format"):
        parts.append("Answer format: " + t["output_format"].strip())
    return "\n\n".join(parts)


def arith_equals(expr, final):
    """True when expr is plain arithmetic (numbers, + - * / // % ** and brackets) whose value is the answer."""
    import ast
    try:
        tree = ast.parse(expr, mode="eval")
        ok = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
              ast.Mod, ast.Pow, ast.USub, ast.UAdd)
        if not all(isinstance(n, ok) for n in ast.walk(tree)):
            return False
        if any(isinstance(n, ast.Constant) and not isinstance(n.value, (int, float)) for n in ast.walk(tree)):
            return False
        if any(isinstance(n, ast.Pow) for n in ast.walk(tree)) and len(expr) > 40:
            return False
        value = eval(compile(tree, "expr", "eval"), {"__builtins__": {}})
        return abs(float(value) - float(final.replace(",", ""))) < 1e-6
    except Exception:
        return False


def convert(path, cap, why):
    by_t = collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        why["runs"] += 1
        t = r["task"]
        replies = [s["reply"] for s in r.get("steps") or [] if s.get("reply")]
        if not r.get("model_calls") or not replies:
            why["skip_no_model_call"] += 1
        elif norm(r.get("answer")) != norm(r.get("expected_answer")):
            why["skip_answer_differs"] += 1
        else:
            reply = replies[-1].strip()
            if reply.upper().startswith("ANSWER:"):
                reply = reply[7:].strip()
            else:
                reply = re.sub(r"(?m)^ANSWER:\s*", "", reply)
            # "EXPR: ..." is the gym agent's private calculator line (its code evaluates it). The question says
            # "answer with the integer only", so the row keeps the answer and not that line.
            # First training pass (12-03) dropped that line and the tuned model then guessed arithmetic (order
            # totals 2 of 13 right on the held-out set). So the working is kept, as "<expression> = <answer>",
            # with the bare answer on the last line, which is the line a grader reads.
            m = re.search(r"(?m)^EXPR:\s*(.+)$", reply)
            if m:
                final = re.sub(r"(?m)^EXPR:.*\n?", "", reply).strip() or str(r.get("answer") or "").strip()
                expr = m.group(1).strip()
                reply = (expr + " = " + final + "\n" + final) if arith_equals(expr, final) else final
                why["kept_working_line" if "\n" in reply else "working_line_did_not_match_answer"] += 1
            ms = [{"role": "user", "content": question(t)}, {"role": "assistant", "content": reply}]
            n = sum(len(m["content"]) for m in ms)
            if not reply:
                why["skip_empty_reply"] += 1
            elif n > MAX_CHARS:
                why["skip_too_long"] += 1
            elif re.search(PRIVATE_NAMES, json.dumps(ms), re.I):
                why["skip_owner_word"] += 1
            else:
                by_t[t.get("template") or t.get("type") or "?"].append({"messages": ms, "source": "gauntlet_local_gym",
                                                                        "template": t.get("template"), "task_id": t["id"]})
    rows, seen = [], set()
    for name in sorted(by_t):
        rs = sorted(by_t[name], key=lambda r: hashlib.sha1(r["task_id"].encode("utf-8")).hexdigest())
        kept = 0
        for r in rs:
            k = hashlib.sha1(re.sub(r"[^a-z0-9]+", " ", r["messages"][0]["content"].lower()).encode("utf-8")).hexdigest()
            if k in seen:
                why["skip_same_question"] += 1
            elif kept >= cap:
                why["over_template_cap"] += 1
            else:
                seen.add(k)
                kept += 1
                rows.append(r)
    random.Random(SEED).shuffle(rows)
    return rows


def main(src, out_dir):
    stats = {}
    for name, out, cap in (("gym_local_full.jsonl", "gauntlet_answers.jsonl", PER_TEMPLATE),
                           ("gym_local_full_val.jsonl", "gauntlet_answers_val.jsonl", PER_TEMPLATE_VAL)):
        p = os.path.join(src, name)
        if not os.path.exists(p):
            stats[out] = "source missing"
            continue
        why = collections.Counter()
        rows = convert(p, cap, why)
        with open(os.path.join(out_dir, out), "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[out] = {"counts": dict(why), "kept": len(rows),
                      "per_template": dict(collections.Counter(r["template"] for r in rows).most_common()),
                      "approx_tokens": sum(len(m["content"]) for r in rows for m in r["messages"]) // 4}
    tr, va = (os.path.join(out_dir, n) for n in ("gauntlet_answers.jsonl", "gauntlet_answers_val.jsonl"))
    if os.path.exists(tr) and os.path.exists(va):
        ids = {json.loads(l)["task_id"] for l in open(tr, encoding="utf-8")}
        stats["val_task_ids_also_in_train"] = sum(json.loads(l)["task_id"] in ids for l in open(va, encoding="utf-8"))
    with open(os.path.join(out_dir, "gauntlet_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))
    if stats.get("val_task_ids_also_in_train"):
        sys.exit("validation tasks also appear in the training file")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
