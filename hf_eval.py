"""Answer test sets on a Hugging Face Job (same generation settings as modal_eval.py::answer: greedy, batched,
longest prompts last, saved as it goes). Run by hf_eval.sh.
env: MODEL (path), TAG, OUT_REPO, DATA_REPO, RUNS = "file|outname|max_new|only_set|system" joined by ";;"
     (only_set keeps rows whose "set" field equals it; empty keeps all; system may be empty)."""
import json, os, time
import torch, transformers
from transformers import AutoTokenizer
from huggingface_hub import HfApi, hf_hub_download

model, tag = os.environ["MODEL"], os.environ["TAG"]
batch = int(os.environ.get("BATCH", "32"))
tok = AutoTokenizer.from_pretrained(model)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = "<pad>"
last = None
for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
    try:
        mdl = getattr(transformers, cls).from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
        print("LOADED with", cls, flush=True)
        break
    except Exception as e:
        last = e
        print("loader", cls, "failed:", repr(e)[:300], flush=True)
else:
    raise last
mdl.eval()
api = HfApi()
os.makedirs("/job/eval", exist_ok=True)


def ground_all():
    """OSWorld-G screen clicks, same code path as modal_eval.py::ground with --style norm. env GROUND = "1120,280"
    (image detail settings). Saves evals/<tag>/ground_t<tokens>.jsonl and prints GROUND counts."""
    import collections, io, re
    import pandas as pd
    from PIL import Image
    # the public benchmark file (the copy this script first read from our data repo was byte-identical to it)
    df = pd.read_parquet(hf_hub_download(os.environ.get("OSWORLD_REPO", "MMInstruction/OSWorld-G"),
                                         "data/test-00000-of-00001.parquet", repo_type="dataset"))
    try:
        proc = transformers.AutoProcessor.from_pretrained(model)
    except Exception as e:
        print("processor from merged dir failed, using the base one:", repr(e)[:200], flush=True)
        proc = transformers.AutoProcessor.from_pretrained("/job/model")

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

    for tokens in [int(t) for t in os.environ["GROUND"].split(",")]:
        for obj in (proc, getattr(proc, "image_processor", None)):
            for name in ("max_soft_tokens", "image_seq_length"):
                if obj is not None and hasattr(obj, name):
                    setattr(obj, name, tokens)
        out, counts = [], collections.Counter()
        for n, (_, r) in enumerate(df.iterrows()):
            kind = str(r["box_type"])
            if kind not in ("bbox", "polygon"):
                continue
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
            w, h = img.size
            text = ("Task: %s\nReply with only the point to click, as JSON {\"x\": <0-1000>, \"y\": <0-1000>}, where x runs "
                    "left to right and y top to bottom across the screenshot." % r["instruction"])
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]
            enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = mdl.generate(**enc, max_new_tokens=48, do_sample=False)
            reply = proc.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", reply)[:2]]
            c = [float(v) for v in r["box_coordinates"]]
            nm = len(nums) == 2 and inside(nums[0] / 1000 * w, nums[1] / 1000 * h, kind, c)
            counts["items"] += 1
            counts["norm1000"] += bool(nm)
            out.append({"id": r["id"], "instruction": r["instruction"], "size": [w, h], "reply": reply, "norm1000": bool(nm)})
            if n % 50 == 0:
                print("ground", tokens, n, dict(counts), "| image tokens in prompt:", int(enc["input_ids"].shape[1]), flush=True)
        p = "/job/eval/ground_t%d.jsonl" % tokens
        with open(p, "w", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + chr(10))
        api.upload_file(path_or_fileobj=p, path_in_repo="evals/%s/ground_t%d.jsonl" % (tag, tokens), repo_id=os.environ["OUT_REPO"])
        print("GROUND", tag, tokens, json.dumps(counts), flush=True)


if os.environ.get("GROUND"):
    ground_all()

for spec in [x for x in os.environ.get("RUNS", "").split(";;") if x]:
    fname, out, max_new, only, system = (spec.split("|") + ["", ""])[:5]
    max_new = int(max_new)
    path = hf_hub_download(os.environ["DATA_REPO"], fname, repo_type="dataset")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if only:
        rows = [r for r in rows if r.get("set") == only]
    if int(os.environ.get("LIMIT", "0")):
        rows = rows[:int(os.environ["LIMIT"])]
    sysmsg = [{"role": "system", "content": system}] if system else []
    prompts = [tok.apply_chat_template(sysmsg + [{"role": "user", "content": r["messages"][0]["content"]}], tokenize=False,
                                       add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    outs, t0 = [None] * len(rows), time.time()

    def run_batch(idx):
        try:
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = mdl.generate(**enc, max_new_tokens=max_new, do_sample=False)
        except RuntimeError:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            if len(idx) == 1:
                outs[idx[0]] = ""
                return
            run_batch(idx[:len(idx) // 2])
            run_batch(idx[len(idx) // 2:])
            return
        for j, i in enumerate(idx):
            outs[i] = tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        del enc, gen

    def save():
        p = "/job/eval/%s.jsonl" % out
        with open(p, "w", encoding="utf-8") as f:
            for r, o in zip(rows, outs):
                f.write(json.dumps({"question": r["messages"][0]["content"], "expected": r["messages"][1]["content"],
                                    "answer": o or "", "meta": {k: v for k, v in r.items() if k != "messages"}},
                                   ensure_ascii=False) + chr(10))
        api.upload_file(path_or_fileobj=p, path_in_repo="evals/%s/%s.jsonl" % (tag, out), repo_id=os.environ["OUT_REPO"])

    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        step = batch if b < 0.8 * len(order) else max(1, batch // 4)
        for c in range(0, len(idx), step):
            run_batch(idx[c:c + step])
        print(out, min(b + batch, len(order)), "/", len(order), "%.0fs" % (time.time() - t0), flush=True)
    save()
    print("SAVED", tag, out, len(rows), "rows in %.0fs" % (time.time() - t0), flush=True)
print("EVAL DONE", flush=True)
