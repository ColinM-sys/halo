"""Split the arena rows into readable chunk files for reviewer agents, and merge their verdicts back.

usage: python -I judge_chunks.py split <data_dir> [<rows_per_chunk>]
       python -I judge_chunks.py merge <data_dir>
split writes data/judge_chunks/chunk_NN.md (rows not yet judged in data/arena_judged.json).
merge reads data/judge_chunks/verdict_NN.json ({"<row id>": ["good"|"bad", "reason"]}) into data/arena_judged.json.
The row id is the first 12 characters of judge_arena.row_key.
"""
import glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_arena import row_key  # noqa: E402


def load(data):
    rows = [json.loads(l) for l in open(os.path.join(data, "arena_all_with_meta.jsonl"), encoding="utf-8")]
    u = os.path.join(data, "arena_unjudged_with_meta.jsonl")   # rows the builder left out because nobody had read them
    if os.path.exists(u):
        have = {row_key(r) for r in rows}
        rows += [r for r in (json.loads(l) for l in open(u, encoding="utf-8")) if row_key(r) not in have]
    p =os.path.join(data, "arena_judged.json")
    return rows, (json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}), p


def split(data, per=70):
    rows, done, _ = load(data)
    todo = [r for r in rows if done.get(row_key(r), {}).get("verdict") not in ("good", "bad")]
    d = os.path.join(data, "judge_chunks")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "chunk_*.md")):
        os.remove(f)
    n = 0
    for i in range(0, len(todo), int(per)):
        n += 1
        with open(os.path.join(d, "chunk_%02d.md" % n), "w", encoding="utf-8", newline="\n") as fh:
            for r in todo[i:i + int(per)]:
                fh.write("\n######## ROW %s  (task: %s)\n" % (row_key(r)[:12], r["thing"]))
                for m in r["messages"]:
                    fh.write(("\n[USER]\n" if m["role"] == "user" else "\n[ASSISTANT]\n") + m["content"] + "\n")
    print("rows to judge", len(todo), "chunks", n)


def merge(data):
    rows, done, p = load(data)
    by_id = {row_key(r)[:12]: r for r in rows}
    got = bad_files = 0
    for f in sorted(glob.glob(os.path.join(data, "judge_chunks", "verdict_*.json"))):
        try:
            v = json.load(open(f, encoding="utf-8"))
        except ValueError:
            bad_files += 1
            print("unreadable:", os.path.basename(f))
            continue
        for rid, x in v.items():
            r = by_id.get(rid.strip()[:12])
            if r is None or not isinstance(x, list) or not x or x[0] not in ("good", "bad"):
                continue
            done[row_key(r)] = {"verdict": x[0], "reason": str(x[1] if len(x) > 1 else "")[:200],
                                "thing": r["thing"], "check": r.get("check_strength")}
            got += 1
    json.dump(done, open(p, "w", encoding="utf-8"), indent=0)
    c = [done.get(row_key(r), {}).get("verdict", "none") for r in rows]
    print("verdicts read", got, "unreadable files", bad_files, {k: c.count(k) for k in sorted(set(c))})
    off = [done.get(row_key(r), {}).get("verdict", "none") for r in rows if r.get("check_strength") == "verified-offline"]
    print("verified-offline rows:", {k: off.count(k) for k in sorted(set(off))})


if __name__ == "__main__":
    {"split": split, "merge": merge}[sys.argv[1]](*sys.argv[2:])
