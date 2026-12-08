"""Compare models scored through tools/spark_eval.py: one line per tag, paired tests against a baseline tag, and
(with --templates) the reasoning test split by question template.

usage (from the project folder):
  python -I tools/spark_compare.py TAG [TAG ...] [--base TAG] [--templates] [--types [--osworld PARQUET]]

Reads eval/TAG/gauntlet.jsonl and eval/TAG/ground_t1120.jsonl (and arena2.jsonl when present). The paired test is the
exact sign test on the items where the two models differ. No model-written code is run.
"""
import argparse, ast, collections, json, os, sys
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from score_eval import gauntlet_ok  # noqa: E402
from screen_rule import hit as HIT  # noqa: E402  the stored verdicts used an earlier rule
from pyblocks import py_blocks  # noqa: E402


def L(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def parses(answer):
    for b in py_blocks(answer):
        try:
            ast.parse(b)
            return True
        except SyntaxError:
            pass
    return False


def load(tag):
    d, out = os.path.join("eval", tag), {}
    p = os.path.join(d, "gauntlet.jsonl")
    if os.path.isfile(p):
        rows = L(p)
        out["reasoning"] = {r["question"]: bool(gauntlet_ok(r["answer"], r["expected"])[1]) for r in rows}
        out["whole"] = sum(bool(gauntlet_ok(r["answer"], r["expected"])[0]) for r in rows)
        out["bare"] = sum(len(r["answer"].strip()) < 40 for r in rows)
        out["template"] = {r["question"]: (r.get("meta") or {}).get("template", "?") for r in rows}
        out["bare_by"] = {r["question"]: len(r["answer"].strip()) < 40 for r in rows}
    for name in ("ground_t1120.jsonl", "ground.jsonl"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            out["screen"] = {r["id"]: HIT(r) for r in L(p)}
            break
    p = os.path.join(d, "arena2.jsonl")
    if os.path.isfile(p):
        out["requests (parse only)"] = {r["question"]: parses(r["answer"]) for r in L(p)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--base", default="")
    ap.add_argument("--templates", action="store_true")
    ap.add_argument("--types", action="store_true", help="screen test by control type (types with 15 items or more)")
    ap.add_argument("--osworld", default="F:/halo-data/osworld-g/test.parquet")
    a = ap.parse_args()
    if not os.path.isdir("eval"):
        sys.exit("run from the project folder")
    data = {t: load(t) for t in a.tags}
    sets = [s for s in ("reasoning", "screen", "requests (parse only)") if any(s in d for d in data.values())]
    print("%-22s" % "tag" + "".join("%26s" % s for s in sets) + "   whole reply   bare replies")
    for t in a.tags:
        d = data[t]
        cells = ["%26s" % ("%d / %d (%.1f%%)" % (sum(d[s].values()), len(d[s]), 100 * sum(d[s].values()) / len(d[s])) if s in d else "-")
                 for s in sets]
        print("%-22s" % t + "".join(cells) + "%14s%15s" % (d.get("whole", "-"), d.get("bare", "-")))
    base = a.base or a.tags[0]
    if base in data:
        print("\npaired against %s (won = right here and wrong there):" % base)
        for t in a.tags:
            if t == base:
                continue
            parts = []
            for s in sets:
                x, y = data[t].get(s), data[base].get(s)
                if not x or not y:
                    continue
                keys = [k for k in x if k in y]
                w = sum(x[k] and not y[k] for k in keys)
                l = sum(y[k] and not x[k] for k in keys)
                parts.append("%s won %d lost %d (p %.3g)" % (s, w, l, sign_p(w, l)))
            print("  %-22s %s" % (t, " | ".join(parts)))
    if a.templates:
        have = [t for t in a.tags if "reasoning" in data[t]]
        if have:
            tmpl = data[have[0]]["template"]
            names = sorted(set(tmpl.values()))
            n = collections.Counter(tmpl.values())
            print("\nreasoning test by template: right answers, and (bare replies) in brackets")
            print("%-30s%5s" % ("template", "n") + "".join("%18s" % t[-16:] for t in have))
            for name in names:
                row = "%-30s%5d" % (name[:29], n[name])
                for t in have:
                    d = data[t]
                    ok = sum(v for k, v in d["reasoning"].items() if d["template"].get(k) == name)
                    bare = sum(v for k, v in d["bare_by"].items() if d["template"].get(k) == name)
                    row += "%18s" % ("%d (%d)" % (ok, bare))
                print(row)

    if a.types:
        import pandas as pd
        have = [t for t in a.tags if "screen" in data[t]]
        df = pd.read_parquet(a.osworld)
        tcol = next(c for c in df.columns if "type" in c.lower() and c != "box_type")
        by = collections.defaultdict(lambda: collections.Counter())
        for _, r in df.iterrows():
            ts = r[tcol]
            for ty in ([ts] if isinstance(ts, str) else list(ts)):
                by[ty]["n"] += 1
                for t in have:
                    by[ty][t] += data[t]["screen"].get(r["id"], False)
        print()
        print("screen test by control type (an item can carry several types): correct items")
        print("%-24s%5s" % ("type", "n") + "".join("%18s" % t[-16:] for t in have))
        for ty, d in sorted(by.items(), key=lambda kv: -kv[1]["n"]):
            if d["n"] >= 15:
                print("%-24s%5d" % (ty[:23], d["n"]) + "".join("%18s" % ("%d (%.0f%%)" % (d[t], 100 * d[t] / d["n"])) for t in have))


if __name__ == "__main__":
    main()
