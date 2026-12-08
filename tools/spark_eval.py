"""Answer the test sets through an OpenAI-compatible server (vLLM on the local 121 GB box) and write the same files
as hf_eval.py, so tools/paper_stats.py and the grading jobs read them unchanged.

Same prompts and settings as the cloud harness: the model's own chat template, greedy decoding (temperature 0), the
same caps on new tokens, the same click prompt and the same point-in-box test. The server must be started with
--mm-processor-kwargs '{"max_soft_tokens": 1120}' for the screen test (see tools/spark_serve.sh).

Sets: gauntlet (172), ground (OSWorld-G, 510), arena2 (wider program requests, 333), public (HumanEval + MBPP, 664),
      arena (retired five-app test, 292), gsm8k (1,319).
Scored here without running any model-written code: gauntlet (final line / whole reply / bare replies), ground (hits),
arena2 and arena (share of replies holding a Python block that parses: a proxy only; the real count is hf_smoke.py).
public and gsm8k are only saved (grading: hf_grade.py, tools/paper_stats.py).

usage (from the project folder):
  python -I tools/spark_eval.py --url http://HOST:8001/v1 --model NAME --tag spark-base --sets gauntlet,ground
                                [--ref base] [--workers 12] [--limit 0]
--ref TAG prints, for each set, how often the reply equals the saved cloud reply of TAG and the paired won/lost.
"""
import argparse, ast, base64, collections, concurrent.futures, io, json, os, re, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from score_eval import gauntlet_ok  # noqa: E402
from pyblocks import py_blocks  # noqa: E402

SETS = {  # name: (data file, output name, cap on new tokens)
    "gauntlet": ("gauntlet_answers_val.jsonl", "gauntlet", 256),
    "public": ("eval_public.jsonl", "public", 768),
    "arena": ("arena_val.jsonl", "arena", 1536),
    "arena2": ("arena2_val.jsonl", "arena2", 1536),
    "gsm8k": ("gsm8k_test.jsonl", "gsm8k", 512),
}
REF = {  # where the cloud answers of each model are kept
    "gauntlet": {t: t + "/gauntlet.jsonl" for t in ("base", "mix1", "mix3", "mix4")},
    "public": {t: t + "/public.jsonl" for t in ("base", "mix1", "mix3", "mix4")},
    "arena": {t: t + "/arena.jsonl" for t in ("base", "mix1", "mix3", "mix4")},
    "arena2": {"base": "base-a2/arena2.jsonl", "mix1": "mix1-a2/arena2.jsonl", "mix3": "mix3/arena2.jsonl", "mix4": "mix4/arena2.jsonl"},
    "gsm8k": {"base": "base-gsm/gsm8k.jsonl", "mix1": "mix1-gsm/gsm8k.jsonl"},
    "ground": {"base": "base-t1120/ground.jsonl", "mix1": "mix1-t1120/ground.jsonl", "mix3": "mix3/ground_t1120.jsonl",
               "mix4": "mix4/ground_t1120.jsonl"},
}
CLICK = ("Task: %s\nReply with only the point to click, as JSON {\"x\": <0-1000>, \"y\": <0-1000>}, where x runs "
         "left to right and y top to bottom across the screenshot.")


def L(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sign_p(w, l):
    from math import comb
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


class Client:
    def __init__(self, url, model, retries=4, timeout=1200):
        self.url, self.model, self.retries, self.timeout = url.rstrip("/"), model, retries, timeout
        self.failed = 0

    def chat(self, messages, max_tokens):
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                           "stream": False}).encode("utf-8")
        err = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url + "/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.loads(r.read().decode("utf-8"))
                ch = d["choices"][0]
                return {"text": ch["message"].get("content") or "", "finish": ch.get("finish_reason"),
                        "prompt_tokens": (d.get("usage") or {}).get("prompt_tokens")}
            except urllib.error.HTTPError as e:
                err = "HTTP %s %s" % (e.code, e.read()[:300].decode("utf-8", "replace"))
                if e.code == 400:
                    break
            except Exception as e:  # timeouts, resets
                err = repr(e)[:300]
            time.sleep(3 * (attempt + 1))
        self.failed += 1
        print("  request failed:", err, flush=True)
        return {"text": "", "finish": "failed", "prompt_tokens": None}


def run_all(jobs, fn, workers, label):
    out, t0 = [None] * len(jobs), time.time()
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, j): i for i, j in enumerate(jobs)}
        for n, f in enumerate(concurrent.futures.as_completed(futs), 1):
            out[futs[f]] = f.result()
            if n % 50 == 0 or n == len(jobs):
                print("  %s %d / %d  %.0f s" % (label, n, len(jobs), time.time() - t0), flush=True)
    return out


def inside(x, y, kind, c):
    if kind == "bbox":
        return c[0] <= x <= c[0] + c[2] and c[1] <= y <= c[1] + c[3]
    if len(c) == 4:  # the released file gives a polygon as two corners of its rectangle (the paper's numbers
        # are re-scored by tools/screen_rule.py against the benchmark's own outline; the two rules differ on at most one item)
        return min(c[0], c[2]) <= x <= max(c[0], c[2]) and min(c[1], c[3]) <= y <= max(c[1], c[3])
    pts = list(zip(c[0::2], c[1::2]))
    hit, j = False, len(pts) - 1
    for i in range(len(pts)):
        (xi, yi), (xj, yj) = pts[i], pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi:
            hit = not hit
        j = i
    return hit


def parses(answer):
    for b in py_blocks(answer):
        try:
            ast.parse(b)
            return True
        except SyntaxError:
            pass
    return False


def compare(name, mine, ref_tag, key, good):
    """mine / reference: lists of rows; key(row) identifies an item, good(row) is its pass mark (or None)."""
    p = os.path.join("eval", REF.get(name, {}).get(ref_tag, ""))
    if not ref_tag or not os.path.isfile(p):
        return
    ref = {key(r): r for r in L(p)}
    field = "reply" if name == "ground" else "answer"
    both = [(r, ref[key(r)]) for r in mine if key(r) in ref]
    same = sum(a[field].strip() == b[field].strip() for a, b in both)
    head = sum(a[field].strip()[:200] == b[field].strip()[:200] for a, b in both)
    line = "  vs cloud %s on %d shared items: same reply %d, same first 200 chars %d" % (ref_tag, len(both), same, head)
    if good:
        w = sum(bool(good(a)) and not good(b) for a, b in both)
        l = sum(bool(good(b)) and not good(a) for a, b in both)
        line += " | pass here %d, there %d | won %d lost %d (p %.3g)" % (
            sum(bool(good(a)) for a, _ in both), sum(bool(good(b)) for _, b in both), w, l, sign_p(w, l))
    print(line, flush=True)


def text_set(cl, name, a):
    fname, out, cap = SETS[name]
    rows = L(os.path.join("data", fname))
    if a.limit:
        rows = rows[:a.limit]
    sysmsg = [{"role": "system", "content": a.system}] if a.system else []
    res = run_all(rows, lambda r: cl.chat(sysmsg + [{"role": "user", "content": r["messages"][0]["content"]}], cap),
                  a.workers, out)
    saved = [{"question": r["messages"][0]["content"], "expected": r["messages"][1]["content"], "answer": o["text"],
              "meta": {k: v for k, v in r.items() if k != "messages"}, "finish": o["finish"]} for r, o in zip(rows, res)]
    write(a.tag, out, saved)
    cut = sum(o["finish"] == "length" for o in res)
    good = None
    if name == "gauntlet":
        sl = [gauntlet_ok(s["answer"], s["expected"]) for s in saved]
        bare = sum(len(s["answer"].strip()) < 40 for s in saved)
        print("GAUNTLET %s: final line %d / %d, whole reply %d, bare replies (under 40 chars) %d, cut at the cap %d"
              % (a.tag, sum(x[1] for x in sl), len(saved), sum(x[0] for x in sl), bare, cut), flush=True)
        good = lambda s: gauntlet_ok(s["answer"], s["expected"])[1]  # noqa: E731
    elif name in ("arena", "arena2"):
        print("%s %s: replies with a Python block that parses %d / %d (proxy; not run), open with 'Since' %d, cut at the cap %d"
              % (name.upper(), a.tag, sum(parses(s["answer"]) for s in saved), len(saved),
                 sum(s["answer"].lstrip().startswith("Since") for s in saved), cut), flush=True)
        good = lambda s: parses(s["answer"])  # noqa: E731
    else:
        print("%s %s: saved %d answers (graded elsewhere), cut at the cap %d" % (name.upper(), a.tag, len(saved), cut), flush=True)
    compare(name, saved, a.ref, lambda s: s["question"], good)


def ground(cl, a):
    import pandas as pd
    from PIL import Image
    df = pd.read_parquet(a.osworld)
    items = []
    for _, r in df.iterrows():
        kind = str(r["box_type"])
        if kind in ("bbox", "polygon"):
            items.append(r)
    if a.limit:
        items = items[:a.limit]

    def one(r):
        raw = bytes(r["image"]["bytes"])
        w, h = Image.open(io.BytesIO(raw)).size
        mime = "image/png" if raw[:4] == b"\x89PNG" else "image/jpeg"
        url = "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii"))
        o = cl.chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                  {"type": "text", "text": CLICK % r["instruction"]}]}], 48)
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", o["text"])[:2]]
        c = [float(v) for v in r["box_coordinates"]]
        ok = len(nums) == 2 and inside(nums[0] / 1000 * w, nums[1] / 1000 * h, str(r["box_type"]), c)
        return {"id": r["id"], "instruction": r["instruction"], "size": [w, h], "reply": o["text"], "norm1000": bool(ok),
                "prompt_tokens": o["prompt_tokens"], "finish": o["finish"]}

    saved = run_all(items, one, a.workers, "ground")
    write(a.tag, "ground_t%d" % a.image_tokens, saved)
    pt = sorted(s["prompt_tokens"] for s in saved if s["prompt_tokens"])
    print("GROUND %s: %d / %d inside the target | prompt tokens min %s median %s max %s (cloud prompts at 1120: about 1,150)"
          % (a.tag, sum(s["norm1000"] for s in saved), len(saved), pt[0] if pt else "-", pt[len(pt) // 2] if pt else "-",
             pt[-1] if pt else "-"), flush=True)
    compare("ground", saved, a.ref, lambda s: s["id"], lambda s: s["norm1000"])


def write(tag, out, rows):
    d = os.path.join("eval", tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, out + ".jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", default="gauntlet,ground")
    ap.add_argument("--ref", default="")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--system", default="")
    ap.add_argument("--image-tokens", type=int, default=1120)
    ap.add_argument("--osworld", default="F:/halo-data/osworld-g/test.parquet")
    a = ap.parse_args()
    if not os.path.isdir("data") or not os.path.isdir("eval"):
        sys.exit("run from the project folder")
    if os.path.isdir(os.path.join("eval", a.tag)) and a.tag in ("base", "mix1", "mix3", "mix4"):
        sys.exit("tag %s holds cloud answers; pick another tag" % a.tag)
    cl = Client(a.url, a.model)
    t0 = time.time()
    for name in [s for s in a.sets.split(",") if s]:
        if name == "ground":
            ground(cl, a)
        elif name in SETS:
            text_set(cl, name, a)
        else:
            sys.exit("unknown set " + name)
    print("DONE %s in %.0f s | failed requests: %d" % (a.tag, time.time() - t0, cl.failed), flush=True)
    sys.exit(2 if cl.failed else 0)


if __name__ == "__main__":
    main()
