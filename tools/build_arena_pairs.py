"""Build preference pairs (Halo DPO/SMPO format) for Gemma from the live-battery logs of our multi-agent coding harness.

usage: python build_arena_pairs.py <arena_live_runs_dir> <harness_dir> <out_dir>
Run build_arena_sft.py first: this reads <out_dir>/build_stats.json for the validation tasks.

One row = one request where the arena first got a full program that failed when run, and later, for the
same request in the same thread, a full program that ran clean:
  prompt:   [user: the request]
  rejected: [assistant: the reply whose program crashed, timed out or exited non-zero]
  chosen:   [assistant: the reply whose program was saved and ran clean]

Both replies answer the identical request, so the pair differs only in the answer. Only threads joined to
a session that passed with check_strength "ran+output" are used; held-out runs are excluded.
"""
import os
PRIVATE_NAMES = os.environ.get("PRIVATE_NAMES", "a^")  # a regular expression for names and user folders that must not reach a row; the default matches nothing
import collections, datetime, glob, hashlib, json, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_arena_sft import (SEED, MIN_CODE_LINES, PY_BLOCK, SAVED, CLEAN, FAIL, REPEAT, load_sessions,  # noqa: E402
                             find_session, segments, clean_reply, parses)

MAX_PER_TASK = 40
MAX_REPLY_CHARS = 10000


def outcomes(seg):
    """[(message, 'good'|'bad'|None)] for every reply that carries a full program."""
    ms, out = seg["msgs"], []
    idx = [i for i, m in enumerate(ms) if m.get("kind") == "agent"
           and any(b.count("\n") >= MIN_CODE_LINES for b in PY_BLOCK.findall(m.get("content") or ""))]
    for n, i in enumerate(idx):
        end = idx[n + 1] if n + 1 < len(idx) else len(ms)
        saved, verdict = False, None
        for later in ms[i + 1:end]:
            c, author = later.get("content") or "", later.get("author") or ""
            if "write_code" in author:
                saved = saved or bool(SAVED.search(c))
            elif "edit_code" in author or "edit_lines" in author:
                break  # the file no longer matches the reply
            elif saved and later.get("kind") in ("result", "action"):
                if FAIL.search(c):
                    verdict = "bad"
                    break
                if CLEAN.search(c):
                    verdict = "good"
                    break
        out.append((ms[i], verdict))
    return out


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
            segs = segments(msgs)
            if not segs:
                continue
            why["first_requests_seen"] += 1
            seq = outcomes(segs[0])  # first request only: later ones depend on file state
            good = [k for k, (_, v) in enumerate(seq) if v == "good"]
            if not good:
                continue
            bad = [k for k, (_, v) in enumerate(seq[:good[-1]]) if v == "bad"]
            if not bad:
                why["no_earlier_failure"] += 1
                continue
            chosen, rejected = clean_reply(seq[good[-1]][0]["content"]), clean_reply(seq[bad[0]][0]["content"])
            if not parses(chosen) or REPEAT.search(chosen) or REPEAT.search(rejected):
                why["skip_bad_text"] += 1
                continue
            if max(len(chosen), len(rejected)) > MAX_REPLY_CHARS:
                why["skip_too_long"] += 1
                continue
            if re.sub(r"\s+", "", "".join(PY_BLOCK.findall(chosen))) == re.sub(r"\s+", "", "".join(PY_BLOCK.findall(rejected))):
                why["skip_same_code"] += 1
                continue
            rows.append({"thing": sess.get("thing"),
                         "prompt": [{"role": "user", "content": clean_reply(segs[0]["request"])}],
                         "chosen": [{"role": "assistant", "content": chosen}],
                         "rejected": [{"role": "assistant", "content": rejected}]})
    why["pairs_before_dedupe"] = len(rows)

    random.Random(SEED).shuffle(rows)
    seen, per_task, kept = set(), collections.Counter(), []
    for r in rows:
        k = hashlib.sha1((r["chosen"][0]["content"] + "\0" + r["rejected"][0]["content"]).encode("utf-8")).hexdigest()
        if k in seen or per_task[r["thing"]] >= MAX_PER_TASK:
            why["duplicate_or_over_cap"] += 1
            continue
        seen.add(k)
        per_task[r["thing"]] += 1
        kept.append(r)
    train = [r for r in kept if r["thing"] not in val_things]
    val = [r for r in kept if r["thing"] in val_things]
    for name, data in (("arena_pairs_train.jsonl", train), ("arena_pairs_val.jsonl", val)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="\n") as fh:
            for r in data:
                fh.write(json.dumps({k: r[k] for k in ("prompt", "chosen", "rejected")}, ensure_ascii=False) + "\n")
    stats = {"counts": dict(why), "kept": len(kept), "train": len(train), "val": len(val), "tasks": len(per_task),
             "per_task": dict(per_task.most_common()),
             "rows_still_naming_owner": sum(bool(re.search(PRIVATE_NAMES, json.dumps(r), re.I)) for r in kept)}
    with open(os.path.join(out_dir, "pairs_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
