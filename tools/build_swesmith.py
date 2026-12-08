"""Convert short, passing SWE-smith agent runs into tool-use SFT rows.

usage: python build_swesmith.py <swe-smith-trajectories_dir> <out_dir> [<max_chars> <out_name>]
  e.g. ... 44000 swesmith_agent_16k.jsonl for a config with max_length 16384 (not used by any mix).
Source: SWE-bench/SWE-smith-trajectories, "tool" split (MIT). Each run is a model (Claude 3.5/3.7 Sonnet or
GPT-4o) fixing a bug in a real repository; only runs marked resolved (the tests passed) are used.
These rows are another lab's model output, so they go to data/swesmith_agent.jsonl and only into the
wider mixes, never into train_mix.jsonl.

Kept: resolved, whole run fits MAX_CHARS, one run (the shortest) per task, repository not in SWE-bench's
test set. Tool calls are rewritten as ```action blocks, the convention the arena tool-use rows use.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import collections, glob, json, os, re, sys

MAX_CHARS = 22000   # these rows run about 2.9 characters per Gemma token (count_tokens.py), so 22,000 stays under 8192
SWE_BENCH_REPOS = {"astropy__astropy", "django__django", "matplotlib__matplotlib", "mwaskom__seaborn", "pallets__flask",
                   "psf__requests", "pydata__xarray", "pylint-dev__pylint", "pytest-dev__pytest",
                   "scikit-learn__scikit-learn", "sphinx-doc__sphinx", "sympy__sympy"}
PROTOCOL = """You are a coding agent working in a code repository. To use a tool, put a JSON object in an ```action block. You will get the tool's result back before your next reply.

Tools:
- bash {"command"}: run a shell command
- str_replace_editor {"command": "view" | "create" | "str_replace" | "insert" | "undo_edit", "path", ...}: view or edit a file
- submit {}: hand in your change once you have checked it works

Check your fix by running code before you submit."""


FUNC = re.compile(r"<function=(\w+)>(.*?)</function>", re.S)
PARAM = re.compile(r"<parameter=(\w+)>(.*?)</parameter>", re.S)


def text(c):
    if isinstance(c, list):
        c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return (c or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def convert(msgs):
    out = []
    for m in msgs:
        role = m["role"]
        if role == "system":
            continue
        if role == "assistant":
            calls = m.get("tool_calls") or []
            body = text(m.get("content"))
            if not calls and "<function=" in body:   # the same runs stored with calls written inline as text
                for name, inner in FUNC.findall(body):
                    args = {k: v.strip("\n") for k, v in PARAM.findall(inner)}
                    calls.append({"function": {"name": name, "arguments": json.dumps(args)}})
                body = FUNC.sub("", body).strip()
            for tc in calls:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except ValueError:
                    return None
                block = json.dumps({"tool": tc["function"]["name"], **args}, ensure_ascii=False)
                # the JSON is one line, so the block always ends at the first line that is only ```
                body += "\n\n```action\n" + block + "\n```"
            piece = ("assistant", body.strip())
        elif role == "tool":
            piece = ("user", "[tool result]\n" + re.sub(r"^OBSERVATION:\n?", "", text(m.get("content"))))
        else:
            piece = ("user", text(m.get("content")))
        if not piece[1]:
            continue
        if out and out[-1][0] == piece[0]:
            out[-1] = (piece[0], out[-1][1] + "\n\n" + piece[1])
        else:
            out.append(piece)
    while out and out[-1][0] != "assistant":
        out.pop()
    if len(out) < 4 or out[0][0] != "user" or '"tool": "submit"' not in out[-1][1]:
        return None
    out[0] = ("user", PROTOCOL + "\n\n" + out[0][1])
    return [{"role": r, "content": c} for r, c in out]


def main(src, out_dir, max_chars=None, out_name="swesmith_agent.jsonl"):
    global MAX_CHARS
    MAX_CHARS = int(max_chars or MAX_CHARS)
    import pyarrow.parquet as pq
    why, best = collections.Counter(), {}
    for f in sorted(glob.glob(os.path.join(src, "tool-*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=300, columns=["messages", "resolved", "model", "instance_id"]):
            for raw, ok, model, iid in zip(*[b.column(k).to_pylist() for k in ("messages", "resolved", "model", "instance_id")]):
                why["runs"] += 1
                if not ok:
                    why["skip_not_resolved"] += 1
                elif len(raw) > MAX_CHARS * 2:
                    why["skip_too_long"] += 1
                elif iid.split(".")[0] in SWE_BENCH_REPOS:
                    why["skip_swe_bench_repo"] += 1
                else:
                    ms = convert(json.loads(raw))
                    if ms is None:
                        why["skip_bad_shape"] += 1
                        continue
                    n = sum(len(m["content"]) for m in ms)
                    if n > MAX_CHARS:
                        why["skip_too_long"] += 1
                    elif re.search(PRIVATE_NAMES, json.dumps(ms), re.I):
                        why["skip_owner_word"] += 1
                    elif iid not in best or n < best[iid][0]:
                        best[iid] = (n, {"messages": ms, "source": "swe_smith", "model": model})
    rows = [v[1] for _, v in sorted(best.items())]
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"counts": dict(why), "kept": len(rows), "repos": len({k.split(".")[0] for k in best}),
             "by_model": dict(collections.Counter(r["model"] for r in rows)),
             "approx_tokens": sum(len(m["content"]) for r in rows for m in r["messages"]) // 4}
    with open(os.path.join(out_dir, out_name.replace(".jsonl", "_stats.json").replace("swesmith_agent_stats", "swesmith_stats")), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
