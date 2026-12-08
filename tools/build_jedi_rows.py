"""Real-desktop click rows from the Jedi os_layout set (xlangai/Jedi, Apache-2.0).

Each source row is one screenshot with about thirty question/answer turns; the answers are boxes
"(x, y, w, h)" in the Qwen-resized frame (factor 28, max_pixels 2700*28*28). Here every distinct box
becomes at most one row: a short description of the element as the task, and the box centre on the
0-1000 grid as the answer, in the same prompt format as the generated screen rows.

Screenshots that look like any OSWorld-G test screenshot are dropped first (near_test.json, made by
comparing 32x32 grey thumbnails: mean absolute difference under DROP_BELOW means dropped).
"""
import json, math, os, random, re, shutil, sys, collections

SRC = "F:/halo-data/jedi/os_layout_v1_grounding.jsonl"
IMG = "F:/halo-data/jedi/images"
OUT_IMG = "F:/halo-data/jedi/keep"
OUT = "data/jedi_sft.jsonl"
DROP_BELOW = 10.0
PER_IMAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 8
TAIL = ("\nReply with only the point to click, as JSON {\"x\": <0-1000>, \"y\": <0-1000>}, "
        "where x runs left to right and y top to bottom across the screenshot.")
WEAK = re.compile(r"\b(icon|toolbar|slider|sidebar|side bar|panel|cell|column|row|tab|checkbox|dropdown|menu)\b", re.I)


def smart(h, w, f=28, mx=2700 * 28 * 28):
    hb, wb = max(f, round(h / f) * f), max(f, round(w / f) * f)
    if hb * wb > mx:
        b = math.sqrt(h * w / mx)
        hb, wb = math.floor(h / b / f) * f, math.floor(w / b / f) * f
    return hb, wb


def body(text):
    """The description itself: drop the '<image>' tag and the templated lead-in line."""
    t = text.replace("<image>", "").strip()
    parts = [p.strip() for p in t.split("\n") if p.strip()]
    if len(parts) < 2:
        return None
    t = " ".join(parts[1:])
    t = re.sub(r"^(Visual Description|Position|Functionality|Function|Location|Element Type)\s*:\s*", "", t)
    if re.search(r"(Visual Description|Position Information|Functional Description|Element Type)\s*:", t):
        return None  # several descriptions packed in one turn
    sents = re.split(r"(?<=[.!?])\s+", t)
    out = sents[0]
    if len(out) < 90 and len(sents) > 1:
        out += " " + sents[1]
    return out if 25 <= len(out) <= 320 else None


def main():
    from PIL import Image
    random.seed(11)
    near = {f: d for d, f, _ in json.load(open("F:/halo-data/jedi/near_test.json"))}
    per = collections.defaultdict(dict)  # image -> box key -> [descriptions]
    for line in open(SRC, encoding="utf-8"):
        r = json.loads(line)
        if near.get(r["image"], 0) < DROP_BELOW:
            continue
        conv = r["conversations"]
        for q, a in zip(conv, conv[1:]):
            if q["from"] != "human" or a["from"] != "gpt":
                continue
            v = [float(t) for t in re.findall(r"-?\d+\.?\d*", a["value"])]
            d = body(q["value"])
            if len(v) != 4 or d is None:
                continue
            per[r["image"]].setdefault(tuple(round(x) for x in v), []).append(d)
    os.makedirs(OUT_IMG, exist_ok=True)
    rows, kinds = [], collections.Counter()
    for im, boxes in sorted(per.items()):
        w, h = Image.open(os.path.join(IMG, im)).size
        hb, wb = smart(h, w)
        cand = []
        for (x, y, bw, bh), descs in boxes.items():
            if bw < 5 or bh < 5 or bw * bh > 0.25 * wb * hb or x + bw > wb + 2 or y + bh > hb + 2:
                continue
            d = random.choice(descs)
            cand.append((3.0 if WEAK.search(d) else 1.0, x, y, bw, bh, d))
        picked = []
        while cand and len(picked) < PER_IMAGE:
            i = random.choices(range(len(cand)), weights=[c[0] for c in cand])[0]
            picked.append(cand.pop(i))
        if not picked:
            continue
        name = "j%05d.png" % len(os.listdir(OUT_IMG)) if not os.path.exists(os.path.join(OUT_IMG, im)) else None
        dest = re.sub(r"[^A-Za-z0-9_.]", "_", im)
        if not os.path.exists(os.path.join(OUT_IMG, dest)):
            shutil.copyfile(os.path.join(IMG, im), os.path.join(OUT_IMG, dest))
        for wgt, x, y, bw, bh, d in picked:
            cx = min(1000, max(0, round((x + bw / 2) / wb * 1000)))
            cy = min(1000, max(0, round((y + bh / 2) / hb * 1000)))
            kinds["weak-type" if wgt > 1 else "other"] += 1
            rows.append({"messages": [
                {"role": "user", "content": [{"type": "image", "image": "/job/jedi/" + dest},
                                             {"type": "text", "text": "Task: Click this element: " + d + TAIL}]},
                {"role": "assistant", "content": [{"type": "text", "text": json.dumps({"x": cx, "y": cy})}]}]})
    random.shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("images kept", len(os.listdir(OUT_IMG)), "of", len(near), "| rows", len(rows), dict(kinds))
    for r in rows[:6]:
        print(r["messages"][0]["content"][1]["text"].split("\n")[0][:230], "->", r["messages"][1]["content"][0]["text"])


main()
