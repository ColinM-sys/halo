"""Draw a random sample from any row file for reviewer agents, and read their verdicts back as a bad-rate.

usage: python -I judge_sample.py split <data_dir> <rows_per_chunk> <file.jsonl>:<n> [<file.jsonl>:<n> ...]
       python -I judge_sample.py merge <data_dir>
split writes data/judge_sample/chunk_NN.md and index.json (row id -> file and line number).
merge reads data/judge_sample/verdict_NN.json and writes data/sample_judged.json: per file, rows read, rows bad,
and the reasons. It changes no training file; it is a measurement.
"""
import collections, glob, json, os, random, sys

SEED = 20261203


def split(data, per, *specs):
    d = os.path.join(data, "judge_sample")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "chunk_*.md")) + glob.glob(os.path.join(d, "verdict_*.json")):
        os.remove(f)
    picked, index = [], {}
    for spec in specs:
        name, n = spec.rsplit(":", 1)
        rows = [json.loads(l)["messages"] for l in open(os.path.join(data, name), encoding="utf-8") if l.strip()]
        idx = list(range(len(rows)))
        random.Random(SEED).shuffle(idx)
        for i in idx[:int(n)]:
            rid = "%s%05d" % (name[:3] + name[-9:-6], i)
            rid = "".join(c if c.isalnum() else "x" for c in rid)
            index[rid] = [name, i]
            picked.append((rid, name, rows[i]))
    n = 0
    for i in range(0, len(picked), int(per)):
        n += 1
        with open(os.path.join(d, "chunk_%02d.md" % n), "w", encoding="utf-8", newline="\n") as fh:
            for rid, name, ms in picked[i:i + int(per)]:
                fh.write("\n######## ROW %s  (from: %s)\n" % (rid, name))
                for m in ms:
                    fh.write(("\n[USER]\n" if m["role"] == "user" else "\n[ASSISTANT]\n") + m["content"] + "\n")
    json.dump(index, open(os.path.join(d, "index.json"), "w", encoding="utf-8"))
    print("rows", len(picked), "chunks", n)


def merge(data):
    d = os.path.join(data, "judge_sample")
    index = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
    out = collections.defaultdict(lambda: {"read": 0, "bad": 0, "reasons": []})
    for f in sorted(glob.glob(os.path.join(d, "verdict_*.json"))):
        for rid, x in json.load(open(f, encoding="utf-8")).items():
            if rid in index and isinstance(x, list) and x and x[0] in ("good", "bad"):
                o = out[index[rid][0]]
                o["read"] += 1
                if x[0] == "bad":
                    o["bad"] += 1
                    o["reasons"].append([index[rid][1], str(x[1] if len(x) > 1 else "")[:160]])
    json.dump(out, open(os.path.join(data, "sample_judged.json"), "w", encoding="utf-8"), indent=1)
    for name, o in out.items():
        print(name, "read", o["read"], "bad", o["bad"], "(%d%%)" % (100 * o["bad"] // max(1, o["read"])))


if __name__ == "__main__":
    {"split": split, "merge": merge}[sys.argv[1]](*sys.argv[2:])
