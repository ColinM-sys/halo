"""Real commits as edit tasks: instruction + file before -> file after.

usage: python build_edits.py <editpackft_dir> <out_dir>
Source: nuprl/EditPackFT (MIT; Python commits from permissively licensed GitHub repos, written by people).
The commits were not test-run by anyone, so this file goes into the wider mixes only, not train_mix.jsonl.
Kept: both versions parse, the file is small, the instruction is a real sentence, the change is 2-60 lines,
one row per repository file, permissive licences only (no GPL-family commits).
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import ast, collections, difflib, json, os, random, re, sys, warnings

TARGET, SEED, MAX_FILE_CHARS = 3000, 20261203, 5000
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
JUNK = re.compile(r"^(merge|revert|bump|update version|release|wip\b|fix typo|typo|pep8|flake8|whitespace|version)", re.I)


def ok(code):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError, RecursionError):
        return False


def main(src, out_dir):
    import pyarrow.parquet as pq
    warnings.simplefilter("ignore")
    why, rows, seen = collections.Counter(), [], set()
    for r in pq.read_table(os.path.join(src, "train.parquet")).to_pylist():
        why["commits"] += 1
        old, new, ins = r["old_contents"], r["new_contents"], (r["instruction"] or "").strip()
        if r["license"] not in PERMISSIVE:
            why["skip_licence"] += 1
        elif r["lang"] != "Python" or len(ins) < 20 or len(ins) > 300 or JUNK.search(ins) or "\n" in ins:
            why["skip_instruction"] += 1
        elif not old.strip() or max(len(old), len(new)) > MAX_FILE_CHARS or "```" in old + new:
            why["skip_size_or_fence"] += 1
        elif not (ok(old) and ok(new)):
            why["skip_not_python3"] += 1
        elif r["old_file"] in seen:
            why["skip_same_file"] += 1
        else:
            changed = sum(1 for l in difflib.ndiff(old.splitlines(), new.splitlines()) if l[:1] in "+-")
            if not 2 <= changed <= 60:
                why["skip_change_size"] += 1
            elif re.search(PRIVATE_NAMES, old + new + ins, re.I):
                why["skip_owner_word"] += 1
            else:
                seen.add(r["old_file"])
                rows.append({"messages": [
                    {"role": "user", "content": ins + "\n\nReply with the whole updated file.\n\n```python\n" + old.strip("\n") + "\n```"},
                    {"role": "assistant", "content": "```python\n" + new.strip("\n") + "\n```"}], "licence": r["license"]})
    random.Random(SEED).shuffle(rows)
    rows = rows[:TARGET]
    with open(os.path.join(out_dir, "public_editpackft.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"counts": dict(why), "kept": len(rows), "licences": dict(collections.Counter(r["licence"] for r in rows)),
             "approx_tokens": sum(len(m["content"]) for r in rows for m in r["messages"]) // 4}
    with open(os.path.join(out_dir, "edits_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
