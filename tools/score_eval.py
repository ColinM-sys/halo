"""Score the held-out answers written by modal_eval.py.

usage: python -I score_eval.py <eval_dir> <tag> [<tag> ...]      e.g.  score_eval.py ../eval base pass1

Gauntlet (exact expected answers):
  strict  = the answer, with whitespace collapsed, equals the expected answer
  lenient = strict, or the expected answer is the last non-empty line / the text after a final "ANSWER:" /
            (for JSON answers) parses to the same JSON value. Lenient is the fair number for an untuned model,
            which was never shown the bare-answer format.
Arena (requests for a program; no single right answer):
  has_code = the reply holds a python block
  parses   = that block is valid Python
  The programs are NOT run here (that needs the task's inputs); a reader pass judges them separately.
Writes <eval_dir>/scores.json.
"""
import ast, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pyblocks import py_blocks  # noqa: E402

BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def as_json(s):
    s = s.strip()
    m = re.search(r"```(?:json)?\n(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except ValueError:
        return None


def gauntlet_ok(answer, expected):
    a, e = norm(answer), norm(expected)
    if a == e:
        return True, True
    lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
    tail = lines[-1] if lines else ""
    after = re.split(r"(?i)answer\s*:", answer)[-1]
    cands = {norm(tail), norm(after), norm(tail.strip("*`\"' .")), norm(after.strip().strip("*`\"' ."))}
    if e in cands or e.strip("*`\"' .") in cands:
        return False, True
    je = as_json(expected)
    if je is not None and not isinstance(je, (int, float, str)):
        ja = as_json(answer)
        if ja is not None and ja == je:
            return False, True
    return False, False


def score(eval_dir, tag):
    out = {}
    p = os.path.join(eval_dir, tag, "gauntlet.jsonl")
    if os.path.exists(p):
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        res = [gauntlet_ok(r["answer"], r["expected"]) for r in rows]
        by = {}
        for r, (s, l) in zip(rows, res):
            t = (r.get("meta") or {}).get("template") or "?"
            by.setdefault(t, [0, 0, 0])
            by[t][0] += 1
            by[t][1] += s
            by[t][2] += l
        out["gauntlet"] = {"rows": len(rows), "strict": sum(s for s, _ in res), "lenient": sum(l for _, l in res),
                           "by_template_rows_strict_lenient": dict(sorted(by.items()))}
    p = os.path.join(eval_dir, tag, "arena.jsonl")
    if os.path.exists(p):
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        has = parses = 0
        chars = []
        for r in rows:
            bs = py_blocks(r["answer"])
            chars.append(len(r["answer"]))
            if bs:
                has += 1
                try:
                    ast.parse(max(bs, key=len))
                    parses += 1
                except (SyntaxError, ValueError):
                    pass
        out["arena"] = {"rows": len(rows), "has_code": has, "parses": parses,
                        "median_reply_chars": sorted(chars)[len(chars) // 2] if chars else 0}
    return out


if __name__ == "__main__":
    d = sys.argv[1]
    res = {t: score(d, t) for t in sys.argv[2:]}
    json.dump(res, open(os.path.join(d, "scores.json"), "w", encoding="utf-8"), indent=1)
    for t, r in res.items():
        g, a = r.get("gauntlet"), r.get("arena")
        if g:
            print("%-8s gauntlet %d rows  strict %d (%.1f%%)  lenient %d (%.1f%%)" % (
                t, g["rows"], g["strict"], 100 * g["strict"] / g["rows"], g["lenient"], 100 * g["lenient"] / g["rows"]))
        if a:
            print("%-8s arena    %d rows  has_code %d  parses %d  median reply %d chars" % (
                t, a["rows"], a["has_code"], a["parses"], a["median_reply_chars"]))
