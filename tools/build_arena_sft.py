"""Build a Halo SFT set for Gemma from the live-battery logs of our multi-agent coding harness.

usage: python build_arena_sft.py <arena_live_runs_dir> <harness_dir> <out_dir>

One row = one arena thread whose session record says pass with check_strength "ran+output":
  user: the request            assistant: the reply that carried the full program, which then ran clean
  user: the follow-up request  assistant: the updated full program, which then ran clean
  ...
A thread stops contributing turns at the first request that has no such reply.

Kept out: held-out runs (sessions_h1*), rescored files, anything not joined to a passing session, replies
that repeat one word many times, replies whose code block is not valid Python, rows over the size cap. The owner's name and home path are replaced.
Rows are deduplicated by program text and capped per task. Validation rows are whole tasks the train
file never sees.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
sys_path_tools = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
__import__("sys").path.insert(0, sys_path_tools)
import verify_offline  # noqa: E402
import ast, collections, datetime, glob, hashlib, json, os, random, re, sys, warnings

REQUIRE_JUDGED = True    # True: a row the reviewer has not read is left out (set once the review rounds are done)
MAX_PER_TASK = 60
MAX_ROW_CHARS = 24000
MIN_CODE_LINES = 5
VAL_FRACTION = 0.12
SEED = 20261202

SCRUB = [(re.compile(PRIVATE_NAMES, re.I), "user")]
PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
ACTION_BLOCK = re.compile(r"```action\n.*?```", re.S)
SAVED = re.compile(r"saved workspace/([\w.\-]+\.py)")
ALREADY = re.compile(r"\.py already has exactly this content")   # 12-02: a re-save of the same code = still saved
CLEAN = re.compile(r"runs clean|ran clean|exit code: 0")
FAIL = re.compile(r"exit code: -?[1-9]|Traceback \(most recent call last\)|did not run|timed out", re.I)
REPEAT = re.compile(r"(\b\w+\b)(?:\W+\1\b){20,}")


TEST_TAG = re.compile(r"(?i)^\s*[(\[]\s*(?:bench|test(?:\s+run)?)\s*[)\]]\s*[,.:-]?\s*")
# The six validation tasks of the first build stay in val; new (datagen) tasks are split by hash among themselves.
FIXED_VAL = {"bmi calculator", "budget planner", "dice roller", "multiplication quiz", "pong", "random quote picker"}


def scrub(t):
    t = TEST_TAG.sub("", t)
    for rx, rep in SCRUB:
        t = rx.sub(rep, t)
    return t


def load_sessions(runs_dir):
    """(chat_id, datetime) -> record, for passing ran+output sessions outside the held-out files."""
    out, seen = {}, collections.Counter()
    files = glob.glob(os.path.join(runs_dir, "sessions*.jsonl")) + glob.glob(os.path.join(runs_dir, "datagen", "sessions*.jsonl"))
    for f in sorted(files):
        base = os.path.basename(f)
        if "rescored" in base or base.startswith("sessions_h"):
            seen["files_skipped"] += 1
            continue
        suffix = base[len("sessions"):-len(".jsonl")].lstrip("_")
        for line in open(f, encoding="utf-8", errors="ignore"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            seen["records"] += 1
            if r.get("status") != "pass" or r.get("check_strength") != "ran+output":
                continue
            chat = r.get("chat_id") or suffix
            try:
                t = datetime.datetime.strptime(r["t"], "%Y-%m-%d %H:%M:%S")
            except (KeyError, ValueError):
                continue
            if chat:
                out[(chat, t)] = r
                seen["strong_pass"] += 1
    return out, seen


def find_session(sessions, chat, when):
    for d in (0, 1, -1, 2, -2, 3, -3):
        r = sessions.get((chat, when + datetime.timedelta(seconds=d)))
        if r:
            return r
    return None


def segments(msgs):
    """Split a thread at user messages; a repeated identical request stays in one segment."""
    segs, cur = [], None
    for m in msgs:
        if m.get("kind") == "user":
            text = (m.get("content") or "").strip()
            if cur and cur["request"] == text:
                continue
            cur = {"request": text, "msgs": []}
            segs.append(cur)
        elif cur is not None:
            cur["msgs"].append(m)
    return segs


def accepted_reply(seg, allow_unrun=False):
    """The last reply with a full program that was saved and ran clean before anything changed it."""
    ms = seg["msgs"]
    for i in range(len(ms) - 1, -1, -1):
        m = ms[i]
        if m.get("kind") != "agent":
            continue
        blocks = PY_BLOCK.findall(m.get("content") or "")
        if not blocks or max(b.count("\n") for b in blocks) < MIN_CODE_LINES:
            continue
        saved = clean = False
        for later in ms[i + 1:]:
            c, author = later.get("content") or "", later.get("author") or ""
            if later.get("kind") == "agent" and PY_BLOCK.search(c):
                break
            if "write_code" in author or "edit_code" in author:
                if saved:
                    break
                saved = bool(SAVED.search(c) or ALREADY.search(c))
                continue
            if saved and later.get("kind") in ("result", "action"):
                if FAIL.search(c):
                    return None
                if CLEAN.search(c):
                    clean = True
        if saved and (clean or allow_unrun):
            return m
        if saved:
            return None
        # 12-03: this code post was never saved (a Critic or Coder re-post), so it changed nothing: look at the one before
    return None


def clean_reply(text):
    text = ACTION_BLOCK.sub("", text).replace("(action requested - result below)", "")
    return scrub(re.sub(r"\n{3,}", "\n\n", text).strip())


# 12-03: a reply's opening prose often talks about things the row does not contain (the arena's Runner or Critic,
# a file "already saved", a bug from an earlier attempt). Such an opening is cut; the program and what follows stay.
ARENA_WORDS = re.compile(r"\b(Runner|Critic|Checker|Coder|write_code|edit_code|read_file|run_python|run_file|checklist)\b|workspace/|\bitem \d")
PRIOR_WORDS = re.compile(r"(?i)\b(fix(ed|ing|es)?|still|again|already|re-?sav\w*|rewrit\w*|the (existing|current) (code|file|version|program)|"
                         r"the (error|issue|problem|crash|bug)|earlier|previous(ly)?|let me (first )?(read|check|look))\b")


def strip_lead(text, first):
    i = text.find("```python")
    if i <= 0:
        return text
    lead = text[:i]
    if ARENA_WORDS.search(lead) or (first and PRIOR_WORDS.search(lead)):
        return text[i:]
    return text


def parses(text):
    """Every python block in the reply is valid Python."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for block in PY_BLOCK.findall(text):
            try:
                ast.parse(block)
            except (SyntaxError, ValueError):
                return False
    return True


def code_key(turns):
    code = "".join(b for t in turns if t["role"] == "assistant" for b in PY_BLOCK.findall(t["content"]))
    return hashlib.sha1(re.sub(r"\s+", " ", code).encode("utf-8")).hexdigest()


DATAGEN_THINGS = set()
DATAGEN_PROBES = {}   # thing -> its own probe inputs (12-02: tasks the generic checker probes could not trip)


def load_datagen_fails(runs_dir):
    """(chat, datetime) -> datagen row that FAILED the live check, for things with their own probes only."""
    out = {}
    for f in glob.glob(os.path.join(runs_dir, "datagen", "sessions*.jsonl")):
        for line in open(f, encoding="utf-8", errors="ignore"):
            try:
                r = json.loads(line)
                t = datetime.datetime.strptime(r["t"], "%Y-%m-%d %H:%M:%S")
            except (ValueError, KeyError):
                continue
            if r.get("status") != "pass" and r.get("thing") in DATAGEN_PROBES and r.get("chat_id"):
                out[(r["chat_id"], t)] = r
    return out


def datagen_thing(t):
    return t in DATAGEN_THINGS


def main(runs_dir, arena_dir, out_dir):
    tf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "datagen_tasks", "all_tasks.jsonl")
    if os.path.exists(tf):
        for l in open(tf, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                if d.get("cat") == "old":
                    continue   # an old battery task re-run for more rows: not a datagen task (no new val split)
                DATAGEN_THINGS.add(d["thing"])
                if d.get("probes"):
                    DATAGEN_PROBES[d["thing"]] = d["probes"]
    sessions, why = load_sessions(runs_dir)
    dg_fails = load_datagen_fails(runs_dir)
    rows = []
    for chat_dir in sorted(glob.glob(os.path.join(arena_dir, "chat_workspaces", "*", "transcript_archive"))):
        chat = os.path.basename(os.path.dirname(chat_dir))
        for f in sorted(glob.glob(os.path.join(chat_dir, "transcript-*.json"))):
            m = re.search(r"transcript-(\d{8}-\d{6})\.json$", f)
            if not m:
                continue
            why["transcripts"] += 1
            when = datetime.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
            sess = find_session(sessions, chat, when)
            live_failed = False
            if not sess:
                sess = find_session(dg_fails, chat, when)
                live_failed = sess is not None
            if not sess:
                why["no_passing_session"] += 1
                continue
            try:
                data = json.load(open(f, encoding="utf-8"))
            except (ValueError, OSError):
                why["unreadable"] += 1
                continue
            msgs = data["messages"] if isinstance(data, dict) else data
            turns, offline = [], False
            for seg in segments(msgs):
                reply = None if live_failed else accepted_reply(seg)
                if reply is None and datagen_thing(sess.get("thing")):
                    # saved but never run in the thread: run it ourselves with the checker's inputs (verify_offline)
                    cand = accepted_reply(seg, allow_unrun=True)
                    if cand is not None:
                        blocks = PY_BLOCK.findall(cand.get("content") or "")
                        if blocks and verify_offline.verify(max(blocks, key=len), sess.get("thing"),
                                                                   DATAGEN_PROBES.get(sess.get("thing"), ())):
                            reply, offline = cand, True
                            why["verified_offline_turns"] += 1
                if reply is None:
                    break
                text = clean_reply(reply.get("content") or "")
                cut = strip_lead(text, first=not turns)
                why["lead_cut"] += cut != text
                text = cut
                if REPEAT.search(text) or not PY_BLOCK.search(text):
                    why["degenerate_reply"] += 1
                    break
                if not parses(text):
                    why["reply_code_does_not_parse"] += 1
                    break
                turns += [{"role": "user", "content": scrub(seg["request"])},
                          {"role": "assistant", "content": text}]
            if not turns:
                why["no_clean_first_turn"] += 1
                continue
            while turns and sum(len(t["content"]) for t in turns) > MAX_ROW_CHARS:
                turns = turns[:-2]
                why["trimmed_long"] += 1
            if not turns:
                why["first_turn_too_long"] += 1
                continue
            if offline:
                why["verified_offline_rows"] += 1
                if live_failed:
                    why["verified_offline_from_live_fail"] += 1
            rows.append({"thing": sess.get("thing"), "chat": chat, "src": os.path.basename(f),
                         "check_strength": "verified-offline" if offline else sess.get("check_strength"),
                         "model": (sess.get("served_by") or {}).get("model"), "messages": turns})
    verify_offline.save_cache()
    # 12-03: a reviewer model read every row (judge_chunks.py / judge_arena.py); rows it marked "bad" are dropped.
    jp = os.path.join(out_dir, "arena_judged.json")
    if os.path.exists(jp):
        from judge_arena import row_key
        judged = json.load(open(jp, encoding="utf-8"))
        # arena_code_only.json remembers which rows had their prose removed, after a second review overwrites the verdict
        cp = os.path.join(out_dir, "arena_code_only.json")
        code_only = set(json.load(open(cp, encoding="utf-8"))) if os.path.exists(cp) else set()
        keep, unread = [], []
        for r in rows:
            v = judged.get(row_key(r), {}).get("verdict")
            why["judged_" + (v or "none")] += 1
            if v == "bad":
                continue
            if v in (None, "prose_bad") and REQUIRE_JUDGED:   # prose_bad = not yet re-read as code only
                if v == "prose_bad":
                    code_only.add(r["thing"] + "\n" + code_key(r["messages"]))
                    for t in r["messages"]:
                        if t["role"] == "assistant":
                            t["content"] = "\n\n".join("```python\n" + b + "```" for b in PY_BLOCK.findall(t["content"]))
                unread.append(r)
                continue
            if v == "prose_bad" or r["thing"] + "\n" + code_key(r["messages"]) in code_only:
                # the program was fine but the prose around it talked about things not in the row: keep the code only
                code_only.add(r["thing"] + "\n" + code_key(r["messages"]))
                for t in r["messages"]:
                    if t["role"] == "assistant":
                        t["content"] = "\n\n".join("```python\n" + b + "```" for b in PY_BLOCK.findall(t["content"]))
                why["kept_code_only"] += 1
            keep.append(r)
        json.dump(sorted(code_only), open(cp, "w", encoding="utf-8"))
        with open(os.path.join(out_dir, "arena_unjudged_with_meta.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
            for r in unread:   # judge_chunks.py split offers these to the reviewers too
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        rows = keep
    why["rows_before_dedupe"] = len(rows)

    rng = random.Random(SEED)
    rng.shuffle(rows)
    seen, per_task, kept = set(), collections.Counter(), []
    for r in rows:
        k = (r["thing"], code_key(r["messages"]))
        if k in seen:
            why["duplicate_program"] += 1
            continue
        seen.add(k)
        if per_task[r["thing"]] >= MAX_PER_TASK:
            why["over_task_cap"] += 1
            continue
        per_task[r["thing"]] += 1
        kept.append(r)

    things = sorted(per_task, key=lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
    old_things = [t for t in things if not datagen_thing(t)]
    new_things = [t for t in things if datagen_thing(t)]
    val_things = {t for t in old_things if t in FIXED_VAL}
    if new_things:
        val_things |= set(new_things[:max(1, round(len(new_things) * VAL_FRACTION))])
    train = [r for r in kept if r["thing"] not in val_things]
    val = [r for r in kept if r["thing"] in val_things]

    os.makedirs(out_dir, exist_ok=True)
    for name, data, with_meta in (("arena_train.jsonl", train, False), ("arena_val.jsonl", val, False),
                                  ("arena_all_with_meta.jsonl", kept, True)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="\n") as fh:
            for r in data:
                fh.write(json.dumps(r if with_meta else {"messages": r["messages"]}, ensure_ascii=False) + "\n")

    chars = [sum(len(t["content"]) for t in r["messages"]) for r in kept] or [0]
    stats = {"counts": dict(why), "kept": len(kept), "train": len(train), "val": len(val),
             "tasks": len(things), "val_tasks": sorted(val_things),
             "turn_pairs": dict(collections.Counter(len(r["messages"]) // 2 for r in kept)),
             "by_model": dict(collections.Counter(str(r["model"]) for r in kept)),
             "per_task": dict(per_task.most_common()),
             "approx_tokens_total": sum(chars) // 4, "approx_tokens_max_row": max(chars) // 4,
             "rows_still_naming_owner": sum(bool(re.search(PRIVATE_NAMES, json.dumps(r["messages"]), re.I))
                                            for r in kept)}
    with open(os.path.join(out_dir, "build_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
