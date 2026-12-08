"""Convert SWE-Gym's successful OpenHands agent runs into the same tool-use rows as build_swesmith.py.

usage: python build_swegym.py <swegym-traj_dir> <out_dir> [<max_chars> <out_name>]
Source: SWE-Gym/OpenHands-SFT-Trajectories (MIT), train.success.oss: 491 runs that resolved a real GitHub
issue. Model output from another lab, so the rows go only into the wider mixes.
Tool names are mapped to the ones the SWE-smith rows use (execute_bash -> bash, finish -> submit).
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_swesmith as S  # noqa: E402

RENAME = {"execute_bash": "bash", "finish": "submit"}
SWE_BENCH = ("astropy__astropy", "django__django", "matplotlib__matplotlib", "mwaskom__seaborn", "pallets__flask",
             "psf__requests", "pydata__xarray", "pylint-dev__pylint", "pytest-dev__pytest",
             "scikit-learn__scikit-learn", "sphinx-doc__sphinx", "sympy__sympy")


def main(src, out_dir, max_chars=None, out_name="swegym_agent.jsonl"):
    import pyarrow.parquet as pq
    limit = int(max_chars or S.MAX_CHARS)
    why, rows, seen = collections.Counter(), [], set()
    for r in pq.read_table(os.path.join(src, "train.parquet")).to_pylist():
        why["runs"] += 1
        msgs = []
        for m in r["messages"]:
            c = m["content"] or ""
            if m["role"] == "assistant":
                for old, new in RENAME.items():
                    c = c.replace("<function=" + old + ">", "<function=" + new + ">")
            else:
                c = re.sub(r"^EXECUTION RESULT of \[\w+\]:\n?", "", c)
                c = "\n".join(l for l in c.splitlines() if not l.startswith("[Python Interpreter:"))
            msgs.append({"role": m["role"], "content": c})
        first = next((m["content"] for m in msgs if m["role"] == "user"), "")
        if any(repo in first for repo in SWE_BENCH):
            why["skip_swe_bench_repo"] += 1
            continue
        ms = S.convert(msgs)
        if ms is None:
            why["skip_bad_shape"] += 1
            continue
        n = sum(len(m["content"]) for m in ms)
        key = first[:400]
        if not any('"tool": "bash"' in m["content"] for m in ms if m["role"] == "assistant"):
            why["skip_never_ran_anything"] += 1
        elif n > limit:
            why["skip_too_long"] += 1
        elif re.search(PRIVATE_NAMES, json.dumps(ms), re.I):
            why["skip_owner_word"] += 1
        elif key in seen:
            why["skip_same_task"] += 1
        else:
            seen.add(key)
            rows.append({"messages": ms, "source": "swe_gym"})
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"counts": dict(why), "kept": len(rows),
             "approx_tokens": sum(len(m["content"]) for r in rows for m in r["messages"]) // 4}
    with open(os.path.join(out_dir, out_name.replace(".jsonl", "_stats.json")), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
