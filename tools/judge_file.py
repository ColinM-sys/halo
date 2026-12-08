"""Have reviewer agents read EVERY row of a row file, and record which rows they marked bad.

usage: python -I judge_file.py split <data_dir> <file.jsonl> [<rows_per_chunk>]
       python -I judge_file.py merge <data_dir> <file.jsonl>
split writes data/judge_file/<name>/chunk_NNN.md (rows with no verdict yet) and INSTRUCTIONS.md for the agents.
merge reads that folder's verdict_NNN.json into data/reviewed_keys.json:
    {mix key: {"v": "good"|"bad", "src": file, "reason": ...}}
make_mix.py and make_bench_mix.py leave out every row whose key is marked bad. The mix key is sha1 of the first
user message, lower-cased with punctuation collapsed (the same key the mixes use to drop repeats).
"""
import glob, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def key(ms):
    return hashlib.sha1(re.sub(r"[^a-z0-9]+", " ", ms[0]["content"].lower()).strip().encode("utf-8")).hexdigest()


def paths(data, name):
    return os.path.join(data, "judge_file", name.replace(".jsonl", "")), os.path.join(data, "reviewed_keys.json")


def split(data, name, per=70):
    d, rp = paths(data, name)
    os.makedirs(d, exist_ok=True)
    done = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else {}
    for f in glob.glob(os.path.join(d, "chunk_*.md")):
        os.remove(f)
    rows, seen = [], set()
    for l in open(os.path.join(data, name), encoding="utf-8"):
        if l.strip():
            ms = json.loads(l)["messages"]
            k = key(ms)
            if k not in done and k not in seen:
                seen.add(k)
                rows.append((k, ms))
    n = 0
    for i in range(0, len(rows), int(per)):
        n += 1
        with open(os.path.join(d, "chunk_%03d.md" % n), "w", encoding="utf-8", newline="\n") as fh:
            for k, ms in rows[i:i + int(per)]:
                fh.write("\n######## ROW %s  (from: %s)\n" % (k[:12], name))
                for m in ms:
                    fh.write(("\n[USER]\n" if m["role"] == "user" else "\n[ASSISTANT]\n") + m["content"] + "\n")
    ins = open(os.path.join(data, "judge_sample", "INSTRUCTIONS.md"), encoding="utf-8").read()
    ins = ins.replace("data\\judge_sample\\", "data\\judge_file\\%s\\" % name.replace(".jsonl", ""))
    ins = ins.replace("chunk_NN", "chunk_NNN").replace("verdict_NN", "verdict_NNN")
    open(os.path.join(d, "INSTRUCTIONS.md"), "w", encoding="utf-8").write(ins)
    print("rows to judge", len(rows), "chunks", n, "in", d)


def merge(data, name):
    d, rp = paths(data, name)
    done = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else {}
    full = {}
    for l in open(os.path.join(data, name), encoding="utf-8"):
        if l.strip():
            k = key(json.loads(l)["messages"])
            full[k[:12]] = k
    got = 0
    for f in sorted(glob.glob(os.path.join(d, "verdict_*.json"))):
        try:
            v = json.load(open(f, encoding="utf-8"))
        except ValueError:
            print("unreadable:", os.path.basename(f))
            continue
        for rid, x in v.items():
            k = full.get(rid.strip()[:12])
            if k and isinstance(x, list) and x and x[0] in ("good", "bad"):
                done[k] = {"v": x[0], "src": name, "reason": str(x[1] if len(x) > 1 else "")[:200]}
                got += 1
    json.dump(done, open(rp, "w", encoding="utf-8"), indent=0)
    mine = [done[k]["v"] for k in set(full.values()) if k in done]
    print(name, "verdicts read", got, "rows", len(set(full.values())), "good", mine.count("good"), "bad", mine.count("bad"),
          "unread", len(set(full.values())) - len(mine))


if __name__ == "__main__":
    {"split": split, "merge": merge}[sys.argv[1]](*sys.argv[2:])
