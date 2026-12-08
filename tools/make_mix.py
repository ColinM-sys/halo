"""Shuffle the SFT training files into data/train_mix.jsonl and check every row.

usage: python make_mix.py <data_dir>
Sources (a missing one is reported and skipped): arena_train, arena_agent_train, public_opencodeinstruct,
public_self_oss. Preference pairs are a different format and stay in their own file.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import ast, json, os, random, re, sys, warnings

SEED = 20261202
SOURCES = ["arena_train.jsonl", "arena_agent_train.jsonl", "public_opencodeinstruct.jsonl", "public_self_oss.jsonl"]
CTRL = re.compile("[" + "".join(chr(c) for c in list(range(9)) + [11, 12] + list(range(14, 32)) + [127]) + "]")
PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def main(data_dir):
    warnings.simplefilter("ignore")
    rows, stats = [], {}
    # reviewed_keys.json: rows a reviewer agent read (tools/judge_file.py); the ones marked bad are left out
    rp = os.path.join(data_dir, "reviewed_keys.json")
    reviewed = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else {}
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from judge_file import key
    for name in SOURCES:
        p = os.path.join(data_dir, name)
        if not os.path.exists(p):
            stats[name] = "missing"
            continue
        rs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        n0 = len(rs)
        rs = [r for r in rs if reviewed.get(key(r["messages"]), {}).get("v") != "bad"]
        stats[name] = {"rows": len(rs), "dropped_marked_bad_by_reviewer": n0 - len(rs), "approx_tokens": sum(len(m["content"]) for r in rs for m in r["messages"]) // 4}
        rows += [{"messages": [{"role": m["role"], "content": CTRL.sub("", m["content"])} for m in r["messages"]]} for r in rs]
    random.Random(SEED).shuffle(rows)
    bad_roles = bad_code = blocks = 0
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        if roles != (["user", "assistant"] * len(roles))[:len(roles)] or roles[-1] != "assistant":
            bad_roles += 1
        for m in r["messages"]:
            if m["role"] == "assistant":
                for b in PY_BLOCK.findall(m["content"]):
                    blocks += 1
                    try:
                        ast.parse(b)
                    except (SyntaxError, ValueError):
                        bad_code += 1
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    with open(os.path.join(data_dir, "train_mix.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    out = {"sources": stats, "rows": len(rows), "approx_tokens": len("".join(m["content"] for r in rows for m in r["messages"])) // 4,
           "rows_with_bad_role_order": bad_roles, "python_blocks": blocks, "python_blocks_not_parsing": bad_code,
           "owner_name_or_path_hits": len(re.findall(PRIVATE_NAMES, text, re.I))}
    with open(os.path.join(data_dir, "mix_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    if bad_roles or out["owner_name_or_path_hits"]:
        sys.exit("mix has rows that must be fixed before training")


if __name__ == "__main__":
    main(sys.argv[1])
