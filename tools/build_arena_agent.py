"""Build tool-use (agent step) SFT rows for Gemma from the live-battery logs of our multi-agent coding harness.

usage: python build_arena_agent.py <arena_live_runs_dir> <harness_dir> <out_dir>
Run build_arena_sft.py first: this reads <out_dir>/build_stats.json so both use the same validation tasks.

One row = one request handled start to finish by a single arena agent:
  user:      the tool protocol + the request
  assistant: a sentence and one or more ```action blocks (the tool calls the agent really made)
  user:      the tool results the arena really returned
  ...        until the agent marks the item done, in a later reply than the one whose run came back clean

The tool calls and results are the recorded ones. The protocol text at the top is written for this
dataset; it is not the arena's own system prompt, which is not stored in the transcripts.

Kept out: requests where more than one agent acted, where the harness nudged or refused the agent,
requests where the agent marked the item done before it had seen its own clean run,
follow-up requests that do not start with a full read of the file, anything not joined to a session
that passed with check_strength "ran+output", held-out runs, rows over the size cap.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import collections, datetime, glob, hashlib, json, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_arena_sft import SEED, load_sessions, find_session, segments, scrub, REPEAT  # noqa: E402

MAX_PER_TASK = 40
MAX_ROW_CHARS = 24000
MAX_RESULT_CHARS = 3000
MAX_STEPS = 10
TOOLS = {"write_code", "run_python", "read_file", "edit_code", "edit_lines", "run_tests", "mark_done",
         "list_dir", "lint_code"}
HARNESS_REJECT = ("⛔", "🚫")
ACTION_BLOCK = re.compile(r"```action\n.*?```", re.S)
WS_PATH = re.compile(r"chat_workspaces\\+\w+\\+workspace\\+")
CLEAN_RUN = re.compile(r"runs clean|ran clean|exit code: 0")

PROTOCOL = """You are a coding agent working in a project workspace. To use a tool, put a JSON object in an ```action block. You may use more than one block in a reply. You will get each tool's result back before your next reply.

Tools:
- write_code {"filename"}: save the ```python block in your reply as that file
- edit_code {"filename", "find", "replace"}: replace exact text in a file
- edit_lines {"filename", "start", "end", "replace"}: replace a line range
- read_file {"filename"} or {"filename", "start", "end"}: show a file with line numbers
- run_python {"file", "stdin"}: run a file, feeding it stdin
- run_tests {}: run the workspace's tests
- lint_code {"filename"}: lint a file
- list_dir {"path"}: list a folder
- mark_done {"item"}: check off the request once the program has run correctly

Run what you write before you mark it done."""


def tool_of(m):
    a = m.get("author") or ""
    if m.get("kind") != "action" or "▶" not in a:
        return None, None
    who, tool = [x.strip() for x in a.split("▶", 1)]
    return who, tool


def clean_text(t):
    t = ACTION_BLOCK.sub("", t or "").replace("(action requested - result below)", "")
    return scrub(re.sub(r"\n{3,}", "\n\n", t).strip())


def clean_result(t):
    t = scrub(WS_PATH.sub("workspace/", t or "").strip())
    return t if len(t) <= MAX_RESULT_CHARS else t[:MAX_RESULT_CHARS] + "\n…(truncated)"


def action_block(tool, args):
    call = {"tool": tool}
    for k, v in (args or {}).items():
        if not k.startswith("_"):
            call[k] = scrub(v) if isinstance(v, str) else v
    return "```action\n" + json.dumps(call, ensure_ascii=False) + "\n```"


def trajectory(seg, first):
    """Turns for one request, or (None, reason)."""
    agents = {m.get("author") for m in seg["msgs"] if m.get("kind") == "agent"}
    if len(agents) != 1:
        return None, "several_agents" if agents else "no_agent"
    me = agents.pop()
    turns, text, calls, results = [], [], [], []
    n_calls, first_tool, done_turn, clean_turn = 0, None, None, None

    def flush():
        nonlocal text, calls, results
        if calls:
            body = "\n\n".join([t for t in ["\n\n".join(text)] if t] + calls)
            turns.append({"role": "assistant", "content": body})
            turns.append({"role": "user", "content": "\n\n".join(results)})
            text, calls, results = [], [], []

    for m in seg["msgs"]:
        kind, content = m.get("kind"), m.get("content") or ""
        if kind == "agent":
            flush()
            t = clean_text(content)
            if t:
                text.append(t)
            continue
        who, tool = tool_of(m)
        if kind == "action":
            if who != me or tool not in TOOLS:
                return None, "other_actor_or_nudge"
            if content.lstrip().startswith(HARNESS_REJECT):
                return None, "harness_refusal"
            n_calls += 1
            first_tool = first_tool or (tool, m.get("args") or {})
            calls.append(action_block(tool, m.get("args")))
            results.append(f"[result of {tool}]\n" + clean_result(content))
            turn = len(turns) // 2
            if tool == "mark_done":
                done_turn = turn
            if tool in ("run_python", "run_tests") and CLEAN_RUN.search(content) and clean_turn is None:
                clean_turn = turn
        elif kind == "result" and calls:
            results.append("[runner]\n" + clean_result(content))
    flush()
    if text:
        turns.append({"role": "assistant", "content": "\n\n".join(text)})
    if not n_calls:
        return None, "no_tool_calls"
    if n_calls > MAX_STEPS:
        return None, "too_many_steps"
    if clean_turn is None or done_turn is None:
        return None, "not_run_clean_and_marked_done"
    if done_turn <= clean_turn:
        return None, "marked_done_before_seeing_the_run"
    if not first:
        tool, args = first_tool
        if tool != "read_file" or "start" in args or "end" in args:
            return None, "followup_without_full_read"
    while turns and turns[-1]["role"] == "user":
        turns.pop()
    if any(REPEAT.search(t["content"]) for t in turns if t["role"] == "assistant"):
        return None, "degenerate_reply"
    return turns, None


def main(runs_dir, arena_dir, out_dir):
    sessions, why = load_sessions(runs_dir)
    val_things = set(json.load(open(os.path.join(out_dir, "build_stats.json"), encoding="utf-8"))["val_tasks"])
    rows = []
    for chat_dir in sorted(glob.glob(os.path.join(arena_dir, "chat_workspaces", "*", "transcript_archive"))):
        chat = os.path.basename(os.path.dirname(chat_dir))
        for f in sorted(glob.glob(os.path.join(chat_dir, "transcript-*.json"))):
            m = re.search(r"transcript-(\d{8}-\d{6})\.json$", f)
            if not m:
                continue
            sess = find_session(sessions, chat, datetime.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S"))
            if not sess:
                continue
            try:
                data = json.load(open(f, encoding="utf-8"))
            except (ValueError, OSError):
                continue
            msgs = data["messages"] if isinstance(data, dict) else data
            for i, seg in enumerate(segments(msgs)):
                why["requests_seen"] += 1
                turns, reason = trajectory(seg, first=(i == 0))
                if turns is None:
                    why["skip_" + reason] += 1
                    continue
                head = PROTOCOL + "\n\nRequest: " + scrub(seg["request"])
                if i > 0:
                    head += "\n(The program from earlier in this chat is already in the workspace.)"
                turns = [{"role": "user", "content": head}] + turns
                if sum(len(t["content"]) for t in turns) > MAX_ROW_CHARS:
                    why["skip_too_long"] += 1
                    continue
                rows.append({"thing": sess.get("thing"), "chat": chat, "src": os.path.basename(f),
                             "followup": i > 0, "messages": turns})
    why["rows_before_dedupe"] = len(rows)

    random.Random(SEED).shuffle(rows)
    seen, per_task, kept = set(), collections.Counter(), []
    for r in rows:
        body = "".join(t["content"] for t in r["messages"][1:] if t["role"] == "assistant")
        k = (r["thing"], hashlib.sha1(re.sub(r"\s+", " ", body).encode("utf-8")).hexdigest())
        if k in seen:
            why["duplicate"] += 1
            continue
        seen.add(k)
        if per_task[r["thing"]] >= MAX_PER_TASK:
            why["over_task_cap"] += 1
            continue
        per_task[r["thing"]] += 1
        kept.append(r)

    train = [r for r in kept if r["thing"] not in val_things]
    val = [r for r in kept if r["thing"] in val_things]
    for name, data in (("arena_agent_train.jsonl", train), ("arena_agent_val.jsonl", val)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="\n") as fh:
            for r in data:
                fh.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    chars = [sum(len(t["content"]) for t in r["messages"]) for r in kept] or [0]
    calls = collections.Counter(c for r in kept for t in r["messages"] if t["role"] == "assistant"
                                for c in re.findall(r'```action\n\{"tool": "(\w+)"', t["content"]))
    stats = {"counts": dict(why), "kept": len(kept), "train": len(train), "val": len(val),
             "tasks": len(per_task), "followup_rows": sum(r["followup"] for r in kept),
             "assistant_turns": dict(collections.Counter(sum(t["role"] == "assistant" for t in r["messages"])
                                                         for r in kept)),
             "tool_calls": dict(calls.most_common()),
             "approx_tokens_total": sum(chars) // 4, "approx_tokens_max_row": max(chars) // 4,
             "rows_still_naming_owner": sum(bool(re.search(PRIVATE_NAMES, json.dumps(r["messages"]), re.I))
                                            for r in kept)}
    with open(os.path.join(out_dir, "agent_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
