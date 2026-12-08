"""data/mix5.jsonl: the next mixture to train. It is mix4 with two groups of self-answer rows taken out.

  1. The 479 plain program-request self-answers (data/apps_sft.jsonl): the stock model's own replies to casual
     requests. mix3 and mix4, which contain them, open such replies the way the stock model does and write fewer
     programs than mix1, which does not (writeup section 5.4.2).
  2. The bare reasoning self-answers on computed templates (from data/selfexact_base.jsonl): replies under 40
     characters to the five templates whose rows mix bare and worked replies (recurring-date, days-between, mean,
     rectangle, trip-minutes) and to the two always-bare templates where a bare answer is usually wrong
     (weekday-later, order-total). Look-up templates keep their bare rows (writeup section 5.5).

Nothing is added, so the leak checks that mix4 passed still hold; the script re-checks the test sets anyway.
usage (from the project folder): python -I tools/build_mix5.py
"""
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DROP_TEMPLATES = {"recurring-date": "is held every", "days-between": "How many days are there from",
                  "mean": "What is the mean of these numbers", "rectangle": "A rectangular",
                  "trip-minutes": "How many minutes does the trip take",
                  "weekday-later": "What day of the week is it", "order-total": "total cost in dollars of order"}


def L(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def txt(c):
    """Message text whether the content is a string or a list of parts."""
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")


def has_image(r):
    return any(isinstance(m["content"], list) and any(isinstance(p, dict) and p.get("type") == "image" for p in m["content"])
               for m in r["messages"])


def key(r):
    return json.dumps([[m["role"], txt(m["content"])] for m in r["messages"]], ensure_ascii=False)


mix4 = L("data/mix4.jsonl")
apps = {key(r) for r in L("data/apps_sft.jsonl")}
bare = {}
for r in L("data/selfexact_base.jsonl"):
    q, a = txt(r["messages"][0]["content"]), txt(r["messages"][1]["content"])
    for name, pat in DROP_TEMPLATES.items():
        if pat in q and len(a.strip()) < 40:
            bare[key(r)] = name
out, dropped = [], collections.Counter()
for r in mix4:
    if has_image(r):
        out.append(r)
        continue
    k = key(r)
    if k in apps:
        dropped["plain program-request self-answers"] += 1
    elif k in bare:
        dropped["bare reasoning self-answers: " + bare[k]] += 1
    else:
        out.append(r)

# the held-out sets must still be absent (exact user-turn match)
tests = {}
for f in ("eval_public.jsonl", "gauntlet_answers_val.jsonl", "arena_val.jsonl", "arena2_val.jsonl", "gsm8k_test.jsonl"):
    p = "data/" + f
    if os.path.exists(p):
        tests[f] = {re.sub(r"\s+", " ", txt(r["messages"][0]["content"])).strip().lower() for r in L(p)}
ask = "data/testswin_ask.jsonl"
if os.path.exists(ask):
    tests["testswin held-out part"] = {re.sub(r"\s+", " ", txt(r["messages"][0]["content"])).strip().lower()
                                       for r in L(ask) if r.get("part") != "train"}
hits = collections.Counter()
for r in out:
    for m in r["messages"]:
        if m["role"] == "user":
            u = re.sub(r"\s+", " ", txt(m["content"])).strip().lower()
            for f, s in tests.items():
                if u in s:
                    hits[f] += 1

with open("data/mix5.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("mix4 rows", len(mix4), "-> mix5 rows", len(out), "| image rows", sum(has_image(r) for r in out))
for k, v in sorted(dropped.items()):
    print("  dropped %4d  %s" % (v, k))
print("  dropped in all:", sum(dropped.values()))
print("user turns equal to a held-out test question:", dict(hits) or "none", "| sets checked:", {k: len(v) for k, v in tests.items()})
