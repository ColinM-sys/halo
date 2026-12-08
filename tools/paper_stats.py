"""Every number in the writeup, recomputed from the saved answer files in eval/ with one rule per test.
usage (from the project folder): python -I tools/paper_stats.py  -> prints a report and writes writeup/paper_stats.json
Nothing here runs model-written code: programs were run and graded on Hugging Face CPU jobs, and this reads the results."""
import collections, io, json, math, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from score_eval import gauntlet_ok  # noqa: E402
from screen_rule import hit as HIT  # noqa: E402  the stored verdicts used an earlier rule

E = "eval/"
OUT = {}


def L(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sign_p(w, l):
    """Two-sided exact sign test on discordant pairs."""
    n, k = w + l, min(w, l)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a, b):
    """a = baseline booleans, b = model booleans, same order. Returns won, lost, p."""
    won = sum((not x) and y for x, y in zip(a, b))
    lost = sum(x and (not y) for x, y in zip(a, b))
    return {"won": won, "lost": lost, "p": sign_p(won, lost)}


def show(title, d):
    print("\n== " + title)
    for k, v in d.items():
        print("  %-28s %s" % (k, json.dumps(v, ensure_ascii=False)))


# ---------- 1. HumanEval and MBPP ----------
pub = {}
for tag in ("base", "mix1", "mix3", "mix4", "pass6"):
    p = E + tag + "/public_graded.jsonl"
    if os.path.exists(p):
        pub[tag] = {(r["set"], r["task_id"]): r["result"] == "pass" for r in L(p)}
res = {}
for tag, d in pub.items():
    row = {}
    for s in ("humaneval", "mbpp"):
        keys = sorted(k for k in pub["base"] if k[0] == s)
        row[s] = sum(d[k] for k in keys)
        row[s + "_n"] = len(keys)
        if tag != "base":
            row[s + "_vs_base"] = paired([pub["base"][k] for k in keys], [d[k] for k in keys])
    res[tag] = row
OUT["public"] = res
show("HumanEval / MBPP (768-token cap)", res)

# ---------- 2. Gauntlet ----------
g = {}
grows = {}
for tag in ("base", "mix1", "mix3", "mix4"):
    rows = L(E + tag + "/gauntlet.jsonl")
    grows[tag] = rows
    sl = [gauntlet_ok(r["answer"], r["expected"]) for r in rows]
    lens = sorted(len(r["answer"].strip()) for r in rows)
    g[tag] = {"n": len(rows), "strict": sum(s for s, _ in sl), "lenient": sum(l for _, l in sl),
              "median_reply_chars": lens[len(lens) // 2], "replies_under_40_chars": sum(x < 40 for x in lens),
              "wrong_and_under_40": sum((not l) and len(r["answer"].strip()) < 40 for (s, l), r in zip(sl, rows)),
              "wrong_and_40_or_more": sum((not l) and len(r["answer"].strip()) >= 40 for (s, l), r in zip(sl, rows))}
    g[tag]["_len"] = [l for _, l in sl]
for tag in ("mix1", "mix3", "mix4"):
    g[tag]["lenient_vs_base"] = paired(g["base"]["_len"], g[tag]["_len"])
    lost = [i for i, (a, b) in enumerate(zip(g["base"]["_len"], g[tag]["_len"])) if a and not b]
    g[tag]["lost_items_reply_under_40"] = sum(len(grows[tag][i]["answer"].strip()) < 40 for i in lost)
    g[tag]["lost_items_base_reply_median_chars"] = (sorted(len(grows["base"][i]["answer"].strip()) for i in lost) or [0])[len(lost) // 2]
only = sum(bool(re.search(r"(?i)\bonly\b", r["question"])) for r in grows["base"])
g["questions_with_the_word_only"] = only
# does a short reply help or hurt? accuracy of each model split by reply length
for tag in ("base", "mix1", "mix3", "mix4"):
    sh = [(len(r["answer"].strip()) < 40, ok) for r, ok in zip(grows[tag], g[tag]["_len"])]
    g[tag]["short_replies_correct"] = "%d/%d" % (sum(ok for s, ok in sh if s), sum(s for s, _ in sh))
    g[tag]["long_replies_correct"] = "%d/%d" % (sum(ok for s, ok in sh if not s), sum(not s for s, _ in sh))
# template families: which need arithmetic or date work
tm = collections.defaultdict(lambda: collections.defaultdict(int))
for tag in ("base", "mix1", "mix3", "mix4"):
    for r, ok in zip(grows[tag], g[tag]["_len"]):
        t = (r.get("meta") or {}).get("template") or "?"
        tm[t]["n" if tag == "base" else "_"] += 1
        tm[t][tag] += ok
        tm[t][tag + "_short"] += len(r["answer"].strip()) < 40
g["by_template"] = {t: {k: v for k, v in d.items() if k != "_"} for t, d in sorted(tm.items())}
for tag in ("base", "mix1", "mix3", "mix4"):
    del g[tag]["_len"]
OUT["gauntlet"] = g
show("Gauntlet (172)", {k: v for k, v in g.items() if k != "by_template"})
print("  by template (n, correct per model, short replies per model):")
for t, d in g["by_template"].items():
    print("   %-24s n=%2d  correct base %2d mix1 %2d mix3 %2d mix4 %2d | short base %2d mix1 %2d mix3 %2d mix4 %2d" % (
        t, d["n"], d["base"], d["mix1"], d["mix3"], d["mix4"], d["base_short"], d["mix1_short"], d["mix3_short"], d["mix4_short"]))

# ---------- 3. OSWorld-G ----------
gfiles = {"base": "base-t1120/ground.jsonl", "screen3": "screen3-t1120/ground.jsonl", "mix1": "mix1-t1120/ground.jsonl",
          "mix3": "mix3/ground_t1120.jsonl", "mix4": "mix4/ground_t1120.jsonl"}
gr = {t: {r["id"]: HIT(r) for r in L(E + p)} for t, p in gfiles.items() if os.path.exists(E + p)}
ids = sorted(gr["base"])
osw = {}
for t, d in gr.items():
    assert sorted(d) == ids, t
    osw[t] = {"n": len(ids), "correct": sum(d.values()), "pct": round(100 * sum(d.values()) / len(ids), 1)}
    if t != "base":
        osw[t]["vs_base"] = paired([gr["base"][i] for i in ids], [d[i] for i in ids])
osw["mix4"]["vs_mix3"] = paired([gr["mix3"][i] for i in ids], [gr["mix4"][i] for i in ids])
osw["mix4"]["vs_mix1"] = paired([gr["mix1"][i] for i in ids], [gr["mix4"][i] for i in ids])
if os.path.exists(E + "mix3/ground_t280.jsonl"):
    osw["mix3_at_280_tokens"] = sum(HIT(r) for r in L(E + "mix3/ground_t280.jsonl"))
OUT["osworld_g"] = osw
show("OSWorld-G at 1,120 image tokens (510 items)", osw)
try:
    import pandas as pd
    df = pd.read_parquet("F:/halo-data/osworld-g/test.parquet", columns=None)
    cols = [c for c in df.columns if c != "image"]
    print("  parquet columns:", cols)
    tcol = next((c for c in cols if "type" in c.lower() and c != "box_type"), None)
    print("  type column:", tcol, "| sample:", df[tcol].iloc[0] if tcol else None)
    print("  box types:", dict(collections.Counter(str(x) for x in df["box_type"])), "| distinct screenshots:",
          len({hash(bytes(x["bytes"])) for x in df["image"]}))
    if tcol:
        by = collections.defaultdict(lambda: collections.defaultdict(int))
        for _, r in df.iterrows():
            if r["id"] not in gr["base"]:
                continue
            ts = r[tcol]
            ts = list(ts) if not isinstance(ts, str) else [ts]
            for ty in ts:
                by[ty]["n"] += 1
                for t in gr:
                    by[ty][t] += gr[t][r["id"]]
        tab = {ty: dict(d) for ty, d in sorted(by.items(), key=lambda kv: -kv[1]["n"])}
        OUT["osworld_g_by_type"] = tab
        print("  by type (n, then percent correct):")
        for ty, d in tab.items():
            if d["n"] >= 15:
                print("   %-22s n=%3d  " % (ty, d["n"]) + "  ".join("%s %3.0f%%" % (t, 100 * d.get(t, 0) / d["n"]) for t in gr))
except Exception as e:  # the parquet lives outside the project
    print("  per-type breakdown skipped:", repr(e)[:200])

# ---------- 4. One-shot program requests ----------
def wording(q):
    q = q.lower()
    if "python" in q:
        return "names Python"
    if "terminal" in q or "command line" in q or "stdin" in q:
        return "names the terminal"
    if "script" in q or "program" in q or "code" in q:
        return "says script, program or code"
    return "names no medium"


def kind(ans, res):
    if res in ("ok", "timeout"):
        return "runs"
    if res != "no_code":
        return res
    low = ans.lower()
    if "```html" in low or "<!doctype" in low or "<html" in low:
        return "web page"
    langs = [x for x in re.findall(r"```([a-z+#]*)", low) if x and x not in ("python", "py", "text", "markdown", "json")]
    if langs:
        return "another language"
    if ans.rstrip().endswith("?"):
        return "prose ending in a question"
    return "prose"


shot = {}
for setname, fname, tags in (("original", "arena", {"base": "base", "mix1": "mix1", "mix3": "mix3", "mix4": "mix4"}),
                             ("wider", "arena2", {"base": "base-a2", "mix1": "mix1-a2", "mix3": "mix3", "mix4": "mix4"})):
    val = L("data/%s_val.jsonl" % fname)
    qs = [r["messages"][0]["content"] for r in val]
    S = {"n": len(qs)}
    runs, ans = {}, {}
    for t, d in tags.items():
        a = L(E + "%s/%s.jsonl" % (d, fname))
        s = L(E + "%s/%s_smoke.jsonl" % (d, fname))
        assert [x["question"] for x in a] == qs and len(s) == len(qs), (setname, t)
        ans[t] = [x["answer"] for x in a]
        resl = [x["result"] for x in s]
        runs[t] = [r in ("ok", "timeout") for r in resl]
        c = collections.Counter(resl)
        S[t] = {"runs": sum(runs[t]), "pct": round(100 * sum(runs[t]) / len(qs), 1), "ok": c["ok"], "timeout": c["timeout"],
                "no_code": c["no_code"], "missing_package": c["missing_package"],
                "error": c["code_error"] + c["syntax_error"] + c["bad_input"],
                "kinds": dict(collections.Counter(kind(x, r) for x, r in zip(ans[t], resl)).most_common()),
                "opens_with_Since": sum(x.lstrip().startswith("Since") for x in ans[t]),
                "opens_with_code_fence": sum(x.lstrip().startswith("```") for x in ans[t])}
    for t in tags:
        if t != "base":
            S[t]["vs_base"] = paired(runs["base"], runs[t])
    S["mix4"]["vs_mix3"] = paired(runs["mix3"], runs["mix4"])
    S["mix4"]["vs_mix1"] = paired(runs["mix1"], runs["mix4"])
    w = collections.defaultdict(lambda: collections.defaultdict(int))
    for i, q in enumerate(qs):
        k = wording(q)
        w[k]["n"] += 1
        for t in tags:
            w[k][t] += runs[t][i]
            w[k][t + "_since"] += ans[t][i].lstrip().startswith("Since")
    S["by_wording"] = {k: dict(v) for k, v in w.items()}
    # how often a tuned model's reply opens exactly as the stock reply does (first 60 characters)
    S["same_first_60_chars_as_stock"] = {t: sum(a[:60] == b[:60] for a, b in zip(ans["base"], ans[t])) for t in tags if t != "base"}
    S["same_first_60_chars_as_stock_no_medium"] = {t: sum(a[:60] == b[:60] for a, b, q in zip(ans["base"], ans[t], qs) if wording(q) == "names no medium") for t in tags if t != "base"}
    if setname == "wider":
        S["apps"] = len({r.get("app") for r in val})
    shot[setname] = S
OUT["one_shot"] = shot
for k, S in shot.items():
    show("One-shot, %s set (%d requests)" % (k, S["n"]), S)

# training-side exposure to the test apps
def users(r):
    return [m["content"] for m in r["messages"] if m["role"] == "user" and isinstance(m["content"], str)]


val2 = L("data/arena2_val.jsonl")
apps2 = sorted({r["app"] for r in val2})
tr = {"pass8b": L("data/pass8b.jsonl"), "pass8c": L("data/pass8c.jsonl"), "apps_sft": L("data/apps_sft.jsonl"),
      "apps2_sft": L("data/apps2_sft.jsonl")}
exp = {}
for name, rows in tr.items():
    turns = [u.lower() for r in rows for u in users(r) if len(u) < 400]
    hit = {a: sum(a.lower() in u for u in turns) for a in apps2}
    exp[name] = {"rows": len(rows), "wider_test_apps_named_in_a_user_turn": sum(v > 0 for v in hit.values()),
                 "examples": {a: v for a, v in hit.items() if v > 0}}
    vq = {q.strip().lower() for q in [r["messages"][0]["content"] for r in val2]}
    exp[name]["user_turns_equal_to_a_wider_test_request"] = sum(u.strip() in vq for u in turns)
OUT["wider_set_exposure"] = exp
show("Training exposure to the wider set's 111 apps", exp)
first = collections.Counter(a.lstrip().split(" ")[0] for r in tr["apps_sft"] for a in [r["messages"][1]["content"]])
OUT["apps_sft_first_words"] = dict(first.most_common(6))
print("  apps_sft (479) first word of the answer:", first.most_common(6))
f2 = sum(r["messages"][1]["content"].lstrip().startswith("```") for r in tr["apps2_sft"])
print("  apps2_sft (%d) answers that open with a code fence: %d" % (len(tr["apps2_sft"]), f2))
OUT["apps2_sft_open_with_fence"] = [f2, len(tr["apps2_sft"])]

# ---------- 5. Tests-decide ----------
try:
    ask = L("data/testswin_ask.jsonl")
    print("\n== Tests-decide: fields", [k for k in ask[0].keys()], {k: str(v)[:60] for k, v in ask[0].items() if k != "messages"})
    tw = {}
    for tag in ("base", "mix1"):
        gd = L(E + tag + "-tw/public_graded.jsonl")
        print("  graded fields", list(gd[0].keys()), "rows", len(gd))
        tw[tag] = gd
    OUT["tests_decide_raw"] = {t: collections.Counter(r["result"] for r in d) for t, d in tw.items()}
    print("  ", OUT["tests_decide_raw"])
except Exception as e:
    print("tests-decide skipped:", repr(e)[:300])

# ---------- 6. GSM8K ----------
def gsm_ok(ans, exp, rule):
    exp = float(str(exp).replace(",", ""))
    if rule == "answer_line":
        m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", ans or "")
    else:
        m = re.findall(r"-?\d[\d,]*\.?\d*", (ans or "").replace("$", ""))
    if not m:
        return False
    try:
        return abs(float(m[-1].replace(",", "").rstrip(".")) - exp) < 1e-6
    except ValueError:
        return False


try:
    gs = {}
    for tag in ("base", "mix1"):
        rows = L(E + tag + "-gsm/gsm8k.jsonl")
        gs[tag] = {"n": len(rows), "answer_line_rule": sum(gsm_ok(r["answer"], r["expected"], "answer_line") for r in rows),
                   "last_number_rule": sum(gsm_ok(r["answer"], r["expected"], "last") for r in rows)}
    OUT["gsm8k"] = gs
    show("GSM8K test (1,319)", gs)
    print("  sample question tail:", repr(L(E + "base-gsm/gsm8k.jsonl")[0]["question"][-120:]))
except Exception as e:
    print("gsm8k skipped:", repr(e)[:300])

# ---------- 7. Wider one-shot set without the four apps a training row names ----------
named = set(exp["pass8b"]["examples"]) | set(exp["pass8c"]["examples"])
keep = [i for i, r in enumerate(val2) if r["app"] not in named]
r7 = {"requests": len(keep), "apps": len({val2[i]["app"] for i in keep})}
for t, d in (("base", "base-a2"), ("mix1", "mix1-a2"), ("mix3", "mix3"), ("mix4", "mix4")):
    s = L(E + "%s/arena2_smoke.jsonl" % d)
    r7[t] = sum(s[i]["result"] in ("ok", "timeout") for i in keep)
OUT["wider_unseen_apps_only"] = r7
show("Wider set, only apps never named in a training row", r7)

# ---------- 8. Tests-decide, held-out part ----------
part = {r["task_id"]: r["part"] for r in ask}
td = {}
for tag in ("base", "mix1"):
    gd = {r["task_id"]: r["result"] == "pass" for r in L(E + tag + "-tw/public_graded.jsonl")}
    td[tag] = {"all": "%d/%d" % (sum(gd.values()), len(gd))}
    for p in sorted(set(part.values())):
        ks = [k for k in gd if part.get(k) == p]
        td[tag][p] = "%d/%d" % (sum(gd[k] for k in ks), len(ks))
    td[tag]["_"] = gd
ks = sorted(td["base"]["_"])
td["mix1"]["vs_base_all"] = paired([td["base"]["_"][k] for k in ks], [td["mix1"]["_"][k] for k in ks])
hk = [k for k in ks if part.get(k) != "train"]
td["mix1"]["vs_base_held_out"] = paired([td["base"]["_"][k] for k in hk], [td["mix1"]["_"][k] for k in hk])
for t in td:
    del td[t]["_"]
OUT["tests_decide"] = td
show("Tests-decide (390; parts)", td)

# ---------- 9. GSM8K paired ----------
ga = [gsm_ok(r["answer"], r["expected"], "answer_line") for r in L(E + "base-gsm/gsm8k.jsonl")]
gb = [gsm_ok(r["answer"], r["expected"], "answer_line") for r in L(E + "mix1-gsm/gsm8k.jsonl")]
OUT["gsm8k"]["mix1_vs_base"] = paired(ga, gb)
print("\n== GSM8K paired, Answer-line rule:", OUT["gsm8k"]["mix1_vs_base"])

# ---------- 10. Gauntlet: how each template ends its question, and one example ----------
print("\n== Gauntlet question endings by template")
ends = {}
for r in grows["base"]:
    t = (r.get("meta") or {}).get("template") or "?"
    ends.setdefault(t, r["question"].strip().split("\n")[-1][-170:])
for t, e in sorted(ends.items()):
    print("   %-24s ...%s" % (t, e))
OUT["gauntlet_question_endings"] = ends
shown = 0
for i, r in enumerate(grows["base"]):
    t = (r.get("meta") or {}).get("template")
    b_ok = gauntlet_ok(r["answer"], r["expected"])[1]
    c = grows["mix4"][i]
    c_ok = gauntlet_ok(c["answer"], c["expected"])[1]
    if t in ("recurring-date", "days-between") and b_ok and not c_ok and len(r["answer"]) < 700 and shown < 3:
        shown += 1
        print("\n  EXAMPLE [%s] expected %r" % (t, r["expected"]))
        print("  QUESTION:", r["question"])
        print("  STOCK:", r["answer"])
        print("  MIX4:", c["answer"])

# ---------- 11. OSWorld-G: how far off are the misses ----------
try:
    box = {}
    for _, r in df.iterrows():
        c = [float(v) for v in r["box_coordinates"]]
        if str(r["box_type"]) == "bbox":
            box[r["id"]] = (c[0], c[1], c[0] + c[2], c[1] + c[3])
        else:
            xs, ys = c[0::2], c[1::2]
            box[r["id"]] = (min(xs), min(ys), max(xs), max(ys))
    md = {}
    for t, p in gfiles.items():
        ds, bad = [], 0
        for r in L(E + p):
            if HIT(r):
                continue
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", r["reply"])[:2]]
            if len(nums) != 2:
                bad += 1
                continue
            w, h = r["size"]
            x, y = nums[0] / 1000 * w, nums[1] / 1000 * h
            x0, y0, x1, y1 = box[r["id"]]
            dx, dy = max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)
            ds.append(math.hypot(dx, dy))
        ds.sort()
        md[t] = {"misses": len(ds) + bad, "no_point_in_reply": bad, "within_10_px": sum(d <= 10 for d in ds),
                 "within_25_px": sum(d <= 25 for d in ds), "median_px": round(ds[len(ds) // 2]) if ds else None}
    OUT["osworld_g_miss_distance"] = md
    show("OSWorld-G misses: distance from the clicked point to the target's box", md)
except Exception as e:
    print("miss distance skipped:", repr(e)[:200])

# ---------- 12. Are the templates that turn bare the ones whose training self-answers include bare answers? ----------
TEMPLATES = [("buses-lcm", "Two buses leave the depot"), ("compare-sites", "which recorded"), ("days-between", "How many days are there from"),
             ("discount-total", "A shop sells a"), ("duration-sum", "Answer format: H:MM"), ("duty-rota-job", "What is the job of the person"),
             ("failed-batch-supplier", "Which supplier delivered the batch"), ("gift-sets", "gift sets"), ("mean", "What is the mean of these numbers"),
             ("next-in-sequence", "next number in this sequence"), ("order-total", "total cost in dollars of order"), ("overtime-pay", "A worker earns"),
             ("policy-class", "Which class does"), ("ratio-share", "are shared between two people in the ratio"), ("rectangle", "A rectangular"),
             ("recurring-date", "is held every"), ("refit-seats", "How many seats does"), ("superseded-year", "In what year did"),
             ("tank-flow", "A tank starts with"), ("timetable", "What is the last bus"), ("trip-minutes", "How many minutes does the trip take"),
             ("weekday-later", "What day of the week is it")]


def template_of(q):
    for name, pat in TEMPLATES:
        if pat in q:
            return name
    return "other"


agree = sum(template_of(r["question"]) == (r.get("meta") or {}).get("template") for r in grows["base"])
print("\n== Template classifier agrees with the test's own labels on %d of %d questions" % (agree, len(grows["base"])))
selfrows = L("data/selfexact_base.jsonl")
tr_t = collections.defaultdict(lambda: [0, 0])
for r in selfrows:
    t = template_of(r["messages"][0]["content"])
    tr_t[t][0] += 1
    tr_t[t][1] += len(r["messages"][1]["content"].strip()) < 40
share = {}
print("  %-24s %11s | test items, bare replies by model (stock, mix1, mix3, mix4), correct by model" % ("template", "train bare"))
for t, d in g["by_template"].items():
    n, b = tr_t.get(t, [0, 0])
    share[t] = {"train_rows": n, "train_bare": b, "test_items": d["n"],
                "test_bare": [d["base_short"], d["mix1_short"], d["mix3_short"], d["mix4_short"]],
                "test_correct": [d["base"], d["mix1"], d["mix3"], d["mix4"]]}
    print("  %-24s %4d of %4d | n=%2d  bare %s  correct %s" % (t, b, n, d["n"], share[t]["test_bare"], share[t]["test_correct"]))
print("  other training kinds: %d rows, %d bare" % tuple(tr_t.get("other", [0, 0])))
OUT["gauntlet_training_bare_share"] = share
OUT["gauntlet_training_totals"] = {"rows": len(selfrows), "bare": sum(v[1] for v in tr_t.values())}

# ---------- 13. The retired five-app test repeats requests: count each distinct request once ----------
v1 = [r["messages"][0]["content"] for r in L("data/arena_val.jsonl")]
d13 = {"rows": len(v1), "distinct_requests": len(set(v1))}
for t in ("base", "mix1", "mix3", "mix4"):
    by = collections.defaultdict(list)
    for q, x in zip(v1, L(E + t + "/arena_smoke.jsonl")):
        by[q].append(x["result"] in ("ok", "timeout"))
    d13[t] = {"every_copy_runs": sum(all(x) for x in by.values()), "some_copy_runs": sum(any(x) for x in by.values())}
OUT["retired_test_distinct"] = d13
show("Retired five-app test, each distinct request counted once", d13)

os.makedirs("writeup", exist_ok=True)
json.dump(OUT, open("writeup/paper_stats.json", "w", encoding="utf-8"), indent=1, default=str)
print("\nwrote writeup/paper_stats.json")
