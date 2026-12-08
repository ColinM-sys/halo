"""Every number of the paper's Section 5.8 (the adapter merged at reduced strength), recomputed from saved replies.

usage (from the project folder):
  python -I tools/strength_stats.py [--osworld F:/halo-data/osworld-g/test.parquet]

Reads eval/spark-*/ (second harness: tools/spark_eval.py), eval/base, eval/base-t1120, eval/base-a2, eval/mix4 (cloud path)
and, if present, eval/scorer-stock/replies.json (competition/eval_model.py on the first 100 items of the stock model) and
eval/scorer-stock-full/ and eval/scorer-half/ (the same scorer on all items, tools/spark_scorer.sh). No model-written code is run:
unit-test and program-run verdicts are read from the *_graded.jsonl and *_smoke.jsonl files written by hf_grade.py and
hf_smoke.py.
"""
import argparse, collections, json, os, re, sys
from math import comb

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from score_eval import gauntlet_ok  # noqa: E402
from screen_rule import hit as HIT  # noqa: E402  the stored verdicts used an earlier rule

STRENGTHS = [("0", "spark-stock"), ("0.25", "spark-mix4-s025"), ("0.5", "spark-mix4-s050"), ("0.75", "spark-mix4-s075"),
             ("1", "spark-mix4-s100")]


def L(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sign_p(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def pair(x, y, keys=None):
    keys = [k for k in (keys or x) if k in y]
    w = sum(bool(x[k]) and not y[k] for k in keys)
    l = sum(bool(y[k]) and not x[k] for k in keys)
    return "%d won, %d lost, p %.2g" % (w, l, sign_p(w, l))


def point(reply):
    v = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", reply or "")[:2]]
    return v if len(v) == 2 else None


def gauntlet(tag):
    out = collections.OrderedDict()
    for r in L(os.path.join("eval", tag, "gauntlet.jsonl")):
        a = r["answer"].strip()
        out[r["question"]] = {"ok": bool(gauntlet_ok(r["answer"], r["expected"])[1]), "bare": len(a) < 40,
                              "template": (r.get("meta") or {}).get("template", "?"), "answer": a}
    return out


def ground(tag, name="ground_t1120.jsonl"):
    return {r["id"]: r for r in L(os.path.join("eval", tag, name))}


def coding(tag):
    g = {(r["set"], r["task_id"]): r["result"] == "pass" for r in L(os.path.join("eval", tag, "public_graded.jsonl"))}
    return {(r["meta"]["set"], r["meta"]["task_id"]): g[(r["meta"]["set"], r["meta"]["task_id"])]
            for r in L(os.path.join("eval", tag, "public.jsonl"))}


def requests(tag):
    a, s = L(os.path.join("eval", tag, "arena2.jsonl")), L(os.path.join("eval", tag, "arena2_smoke.jsonl"))
    assert len(a) == len(s)
    return a, [x["result"] in ("ok", "timeout") for x in s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osworld", default="F:/halo-data/osworld-g/test.parquet")
    a = ap.parse_args()
    if not os.path.isdir("eval"):
        sys.exit("run from the project folder")
    G = {s: gauntlet(t) for s, t in STRENGTHS}
    S = {s: ground(t) for s, t in STRENGTHS}
    qs, ids = list(G["0"]), list(S["0"])
    ok = {s: {q: G[s][q]["ok"] for q in qs} for s in G}
    hit = {s: {i: HIT(S[s][i]) for i in ids} for s in S}

    print("== the two harnesses on the same model (cloud path, then second harness)")
    for label, ctag, gtag, s in (("stock", "base", "base-t1120", "0"), ("C as trained", "mix4", "mix4", "1")):
        cg = gauntlet(ctag)
        cs = ground(gtag, "ground.jsonl" if gtag.endswith("t1120") else "ground_t1120.jsonl")
        same = sum(cg[q]["answer"] == G[s][q]["answer"] for q in qs)
        chit = {i: HIT(cs[i]) for i in ids}
        d = sorted(((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 for p, q in
                   ((point(cs[i]["reply"]), point(S[s][i]["reply"])) for i in ids) if p and q)
        print("  %-13s Gauntlet %d and %d, %d of %d replies identical | OSWorld-G %d and %d; second harness against cloud: %s | "
              "median distance between points %.1f, same point on %d, over 100 apart on %d"
              % (label, sum(v["ok"] for v in cg.values()), sum(ok[s].values()), same, len(qs), sum(chit.values()),
                 sum(hit[s].values()), pair(hit[s], chit), d[len(d) // 2], sum(x == 0 for x in d), sum(x > 100 for x in d)))

    print("\n== Table 11: strength, Gauntlet, against stock, OSWorld-G, against stock")
    for s, _ in STRENGTHS:
        print("  s=%-5s Gauntlet %d (%.1f%%) | %-28s | OSWorld-G %d (%.1f%%) | %s" % (
            s, sum(ok[s].values()), 100 * sum(ok[s].values()) / len(qs), pair(ok[s], ok["0"]) if s != "0" else "",
            sum(hit[s].values()), 100 * sum(hit[s].values()) / len(ids), pair(hit[s], hit["0"]) if s != "0" else ""))
    avg_g, avg_s = gauntlet("spark-avg"), ground("spark-avg")
    aok, ahit = {q: avg_g[q]["ok"] for q in qs}, {i: HIT(avg_s[i]) for i in ids}
    print("  A+C avg Gauntlet %d | %s | OSWorld-G %d (%.1f%%) | %s" % (sum(aok.values()), pair(aok, ok["0"]), sum(ahit.values()),
                                                                 100 * sum(ahit.values()) / len(ids), pair(ahit, hit["0"])))
    print("  A+C average against C at 0.5: Gauntlet %s | OSWorld-G %s" % (pair(aok, ok["0.5"]), pair(ahit, hit["0.5"])))

    print("\n== against C as trained (s = 1), and 0.5 against 0.25")
    for s in ("0.25", "0.5", "0.75"):
        print("  s=%-5s Gauntlet %s | OSWorld-G %s" % (s, pair(ok[s], ok["1"]), pair(hit[s], hit["1"])))
    print("  0.5 against 0.25: Gauntlet %s | OSWorld-G %s" % (pair(ok["0.5"], ok["0.25"]), pair(hit["0.5"], hit["0.25"])))
    print("  OSWorld-G: items on which 0.5 and 1 disagree: %d" % sum(hit["0.5"][i] != hit["1"][i] for i in ids))

    gained = [i for i in ids if hit["1"][i] and not hit["0"][i]]
    lost = [q for q in qs if ok["0"][q] and not ok["1"][q]]
    print("\n== item by item")
    print("  OSWorld-G items full strength gains over stock: %d; already gained at 0.25 / 0.5 / 0.75: %s" % (
        len(gained), [sum(hit[s][i] for i in gained) for s in ("0.25", "0.5", "0.75")]))
    print("  Gauntlet questions full strength loses: %d; still right at 0.25 / 0.5 / 0.75: %s" % (
        len(lost), [sum(ok[s][q] for q in lost) for s in ("0.25", "0.5", "0.75")]))
    print("  net OSWorld-G gain over stock at 0.25 / 0.5 / 0.75 / 1: %s; net Gauntlet loss: %s" % (
        [sum(hit[s].values()) - sum(hit["0"].values()) for s in ("0.25", "0.5", "0.75", "1")],
        [sum(ok["0"].values()) - sum(ok[s].values()) for s in ("0.25", "0.5", "0.75", "1")]))

    if os.path.isfile(a.osworld):
        import pandas as pd
        df = pd.read_parquet(a.osworld)
        tcol = next(c for c in df.columns if "type" in c.lower() and c != "box_type")
        by = collections.defaultdict(collections.Counter)
        for _, r in df.iterrows():
            ts = r[tcol]
            for ty in ([ts] if isinstance(ts, str) else list(ts)):
                by[ty]["n"] += 1
                for s in ("0", "0.5", "1"):
                    by[ty][s] += hit[s].get(r["id"], False)
        print("\n== OSWorld-G by control type (stock / 0.5 / 1 of n), types with 70 items or more")
        for ty, d in sorted(by.items(), key=lambda kv: -kv[1]["n"]):
            if d["n"] >= 70:
                print("  %-16s %d / %d / %d of %d" % (ty, d["0"], d["0.5"], d["1"], d["n"]))

    print("\n== bare replies (under 40 characters)")
    for s, _ in STRENGTHS:
        bare = [q for q in qs if G[s][q]["bare"]]
        work = [q for q in qs if not G[s][q]["bare"]]
        print("  s=%-5s bare %d, of which right %d (%.0f%%) | worked %d, of which right %d" % (
            s, len(bare), sum(ok[s][q] for q in bare), 100 * sum(ok[s][q] for q in bare) / len(bare), len(work), sum(ok[s][q] for q in work)))
    sb = [q for q in qs if G["0"][q]["bare"]]
    print("  questions the stock model answers bare: %d; worked by a scaled model at 0.25 / 0.5 / 0.75 / 1: %s" % (
        len(sb), [sum(not G[s][q]["bare"] for q in sb) for s in ("0.25", "0.5", "0.75", "1")]))
    b25 = [q for q in qs if G["0.25"][q]["bare"]]
    print("  bare at 0.25: %d; still bare at 0.5 / 0.75 / 1: %s; right at 0.25 / 0.5 / 0.75 / 1: %s; 0.25 against 1 on them: %s" % (
        len(b25), [sum(G[s][q]["bare"] for q in b25) for s in ("0.5", "0.75", "1")], [sum(ok[s][q] for q in b25) for s in ("0.25", "0.5", "0.75", "1")],
        pair(ok["0.25"], ok["1"], b25)))
    sw = [q for q in qs if not G["0"][q]["bare"]]
    for s in ("0.25", "0.5", "0.75", "1"):
        t = [q for q in sw if G[s][q]["bare"]]
        print("  s=%-5s questions the stock model works through that are now bare: %d, right %d (stock right on the same: %d)" % (
            s, len(t), sum(ok[s][q] for q in t), sum(ok["0"][q] for q in t)))
    ex = [q for q in qs if "10 July 2026 to 23 January 2027" in q]
    if ex:
        print("  example question: " + " | ".join("s=%s: %s" % (s, G[s][ex[0]]["answer"][-12:].replace("\n", " ")) for s, _ in STRENGTHS))

    print("\n== Table 12: right answers (bare replies) by template; templates where no count moves by more than one are pooled")
    names = collections.Counter(G["0"][q]["template"] for q in qs)
    pooled = collections.Counter()
    for name in sorted(names):
        ks = [q for q in qs if G["0"][q]["template"] == name]
        cells = [(sum(ok[s][q] for q in ks), sum(G[s][q]["bare"] for q in ks)) for s, _ in STRENGTHS]
        if max(c[0] for c in cells) - min(c[0] for c in cells) <= 1 and max(c[1] for c in cells) - min(c[1] for c in cells) <= 1 and name != "order-total":
            pooled["templates"] += 1
            pooled["n"] += len(ks)
            for (s, _), c in zip(STRENGTHS, cells):
                pooled[s + "ok"] += c[0]
                pooled[s + "bare"] += c[1]
        else:
            print("  %-18s n %2d | %s" % (name, len(ks), " | ".join("%d (%d)" % c for c in cells)))
    print("  %d other templates  n %d | %s" % (pooled["templates"], pooled["n"], " | ".join("%d (%d)" % (pooled[s + "ok"], pooled[s + "bare"]) for s, _ in STRENGTHS)))

    print("\n== guard tests at half strength")
    C = {"half, 2nd harness": coding("spark-mix4-s050"), "stock, 2nd harness": coding("spark-stock"), "stock, cloud": coding("base"),
         "C, cloud": coding("mix4")}
    for name, d in C.items():
        print("  %-19s HumanEval %d of %d | MBPP %d of %d" % (name, sum(v for k, v in d.items() if k[0] == "humaneval"),
              sum(k[0] == "humaneval" for k in d), sum(v for k, v in d.items() if k[0] == "mbpp"), sum(k[0] == "mbpp" for k in d)))
    for x, y in (("half, 2nd harness", "stock, 2nd harness"), ("stock, 2nd harness", "stock, cloud"), ("half, 2nd harness", "C, cloud")):
        for st in ("humaneval", "mbpp"):
            print("  %s against %s, %s: %s" % (x, y, st, pair(C[x], C[y], [k for k in C[x] if k[0] == st])))
    R = {"half, 2nd harness": requests("spark-mix4-s050"), "stock, cloud": requests("base-a2"), "C, cloud": requests("mix4")}
    for name, (rows, run) in R.items():
        print("  %-19s program requests that run: %d of %d | replies opening with Since: %d" % (
            name, sum(run), len(run), sum(r["answer"].lstrip().startswith("Since") for r in rows)))
    h = dict(enumerate(R["half, 2nd harness"][1]))
    for name in ("stock, cloud", "C, cloud"):
        print("  half against %s: %s" % (name, pair(h, dict(enumerate(R[name][1])))))

    p = os.path.join("eval", "scorer-stock", "replies.json")
    if os.path.isfile(p):
        rep = json.load(open(p, encoding="utf-8"))
        print("\n== one-command scorer (competition/eval_model.py) on the stock model, first items of each set")
        mine = rep["osworld"]
        cs = ground("base-t1120", "ground.jsonl")
        mh = {m["id"]: HIT(m) for m in mine}
        d = sorted(((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5 for p1, p2 in
                   ((point(m["reply"]), point(cs[m["id"]]["reply"])) for m in mine) if p1 and p2)
        print("  OSWorld-G: %d of %d (cloud path on the same items: %d, second harness: %d) | same reply as the cloud on %d | median distance %.1f | %s"
              % (sum(mh.values()), len(mine), sum(HIT(cs[i]) for i in mh), sum(hit["0"][i] for i in mh),
                 sum(m["reply"].strip() == cs[m["id"]]["reply"].strip() for m in mine), d[len(d) // 2],
                 pair(mh, {i: HIT(cs[i]) for i in mh})))
        mine = rep["reasoning"]
        cg = list(gauntlet("base").values())[:len(mine)]
        print("  Gauntlet: %d of %d (cloud path on the same items: %d, second harness: %d) | same reply as the cloud on %d" % (
            sum(bool(m["mark"]) for m in mine), len(mine), sum(c["ok"] for c in cg), sum(ok["0"][q] for q in qs[:len(mine)]),
            sum(m["answer"].strip() == c["answer"] for m, c in zip(mine, cg))))

    full = [(name, os.path.join("eval", tag, "replies.json")) for name, tag in (("stock", "scorer-stock-full"), ("half", "scorer-half"))]
    if all(os.path.isfile(path) for _, path in full):
        print("\n== one-command scorer on all OSWorld-G items, our own machine (half = the folder merged by tools/merge_adapter.py)")
        R = {name: {m["id"]: m for m in json.load(open(path, encoding="utf-8"))["osworld"]} for name, path in full}
        H = {name: {i: HIT(m) for i, m in d.items()} for name, d in R.items()}
        for name in ("stock", "half"):
            print("  %-5s %d of %d (%.1f%%)" % (name, sum(H[name].values()), len(H[name]), 100.0 * sum(H[name].values()) / len(H[name])))
        print("  half against stock: %s" % pair(H["half"], H["stock"]))
        others = {"stock": [("second harness", S["0"]), ("cloud path", ground("base-t1120", "ground.jsonl"))],
                  "half": [("second harness", S["0.5"])]}
        for name in ("stock", "half"):
            for label, other in others[name]:
                oh = {i: HIT(other[i]) for i in H[name]}
                d = sorted(((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5 for p1, p2 in
                           ((point(R[name][i]["reply"]), point(other[i]["reply"])) for i in H[name]) if p1 and p2)
                print("  %-5s scorer %d, %s %d: scorer against it %s | same reply on %d | median distance between points %.1f, "
                      "over 100 apart on %d" % (name, sum(H[name].values()), label, sum(oh.values()), pair(H[name], oh),
                                                sum(R[name][i]["reply"].strip() == other[i]["reply"].strip() for i in H[name]),
                                                d[len(d) // 2], sum(x > 100 for x in d)))
        if os.path.isfile(p):  # the earlier 100-item run of the scorer on the stock model is a repeat on the same machine
            old = json.load(open(p, encoding="utf-8"))["osworld"]
            print("  stock, the %d items of the earlier run: same reply in both runs on %d, same verdict on %d" % (
                len(old), sum(m["reply"] == R["stock"][m["id"]]["reply"] for m in old),
                sum(HIT(m) == H["stock"][m["id"]] for m in old)))


if __name__ == "__main__":
    main()
