"""Human-written algorithm files as rows: the file's own module docstring is the request, the file is the answer.

usage: python build_algorithms.py <github_clones_dir> <out_dir>
Sources (both MIT, cloned from GitHub): TheAlgorithms/Python and keon/algorithms. No text is written by a
model: the request is the author's docstring, word for word, with one fixed sentence in front.
Kept: the file parses, defines at least one function or class, is small, has a module docstring of
80-1500 characters, and is not a test or an __init__ file. Not test-run here (TheAlgorithms runs its
doctests in its own CI), so the rows go into the wider mixes only.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import ast, collections, glob, json, os, re, sys, warnings

MAX_FILE_CHARS = 6000
ROOTS = [("TheAlgorithms_Python", "**/*.py"), ("keon_algorithms", "algorithms/**/*.py")]


def main(github_dir, out_dir):
    warnings.simplefilter("ignore")
    why, rows, seen = collections.Counter(), [], set()
    for root, pat in ROOTS:
        for f in sorted(glob.glob(os.path.join(github_dir, root, pat), recursive=True)):
            name = os.path.basename(f)
            if name.startswith(("test_", "__")) or name.endswith("_test.py") or os.sep + "scripts" + os.sep in f:
                continue
            why["files"] += 1
            try:
                src = open(f, encoding="utf-8").read().replace("\r\n", "\n")
                tree = ast.parse(src)
            except (OSError, SyntaxError, ValueError, UnicodeDecodeError):
                why["skip_unreadable"] += 1
                continue
            doc = ast.get_docstring(tree) or ""
            first = tree.body[0] if tree.body else None
            if not 80 <= len(doc) <= 1500:
                why["skip_docstring_length"] += 1
            elif len(src) > MAX_FILE_CHARS or "```" in src:
                why["skip_file_size_or_fence"] += 1
            elif not any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in tree.body):
                why["skip_no_function"] += 1
            elif re.search(PRIVATE_NAMES, src, re.I):
                why["skip_owner_word"] += 1
            elif doc in seen:
                why["skip_same_docstring"] += 1
            else:
                seen.add(doc)
                body = "\n".join(src.split("\n")[first.end_lineno:]).strip("\n")   # the file without its docstring
                if not body.strip():
                    why["skip_no_function"] += 1
                    continue
                rows.append({"messages": [
                    {"role": "user", "content": "Write a Python module that does the following.\n\n" + doc.strip()},
                    {"role": "assistant", "content": "```python\n" + body + "\n```"}],
                    "source": root.split("_")[0] + "/" + os.path.relpath(f, os.path.join(github_dir, root)).replace(os.sep, "/")})
    with open(os.path.join(out_dir, "public_algorithms.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"counts": dict(why), "kept": len(rows),
             "approx_tokens": sum(len(m["content"]) for r in rows for m in r["messages"]) // 4}
    with open(os.path.join(out_dir, "algorithms_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
