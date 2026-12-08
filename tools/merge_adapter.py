"""Fold one or more Halo LoRA adapters into Gemma 4 26B-A4B at any strength, without loading the model.

Each adapted weight becomes  bf16(stock + sum_i weight_i * scale_i * delta_i)  with
    delta    = B @ A               attention projections (q, k, v, o)
    delta[e] = (A[e] @ B[e]).T     expert projections (gate_up, down), for each expert e
    scale    = lora_alpha / r      from each adapter's config
With one adapter at weight 1.0 this is what Halo's scripts/after_training/merge_peft_adapters.py writes. Checked on
a whole model (--check below, pass-1 adapter): 982 of 1,013 tensors byte-identical; in the other 31, 233 of 25.8
billion values differ, 219 of them by one unit in the last place (the order of float32 additions differs between
machines). tools/verify_merge.py checks the rule on single tensors against stock weights read from the Hub.
Every other tensor is copied byte for byte, and so are the small files (config, tokenizer, chat template).

The stock files are streamed tensor by tensor, so a few GB of memory are enough and no GPU is used.
Weights below 1.0 weaken an adapter; two adapters with weights 0.5 and 0.5 give the average of two tuned models.
A weight can be split by kind and limited to layers:
    DIR@0.75          every adapted tensor at 0.75
    DIR@1.0/0.5       attention projections at 1.0, expert projections at 0.5
    DIR@1.0:0-19      only layers 0 to 19 (give the same folder again with another range for the rest)

usage (from the project folder):
  python -I tools/merge_adapter.py --stock STOCK_DIR --out OUT_DIR --adapter ADAPTER_DIR[@WEIGHT[/EXPERT_WEIGHT][:FIRST-LAST]]
                                   [--adapter ...] [--image-tokens 1120] [--threads 8]
  python -I tools/merge_adapter.py --check DIR_A DIR_B        (tensor-by-tensor comparison of two model folders)
"""
import argparse, glob, hashlib, json, os, re, shutil, struct, sys, time

import torch

PREFIX = "base_model.model."
CHUNK = 64 << 20
SMALL = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
         "processor_config.json", "preprocessor_config.json", "special_tokens_map.json", "model.safetensors.index.json")


def header(f):
    f.seek(0)
    n = struct.unpack("<Q", f.read(8))[0]
    raw = f.read(n)
    return json.loads(raw), raw, 8 + n


def as_f32(buf, dtype, shape):
    t = torch.frombuffer(bytearray(buf), dtype={"BF16": torch.bfloat16, "F32": torch.float32}[dtype])
    return t.reshape(shape).float()


class Adapter:
    def __init__(self, spec):
        folder, _, rest = spec.rpartition("@") if "@" in spec else (spec, "", "")
        w, _, layers = rest.partition(":")
        wa, _, we = w.partition("/")
        self.w = {"attention": float(wa) if wa else 1.0}
        self.w["expert"] = float(we) if we else self.w["attention"]
        self.layers = None
        if layers:
            lo, _, hi = layers.partition("-")
            self.layers = (int(lo), int(hi or lo))
        cfg = json.load(open(os.path.join(folder, "adapter_config.json"), encoding="utf-8"))
        ex = cfg.get("ep_expert_lora") or {}
        if cfg.get("use_rslora") or ex.get("use_rslora") or cfg.get("use_dora"):
            sys.exit("rsLoRA / DoRA scaling is not handled: " + folder)
        self.folder = folder
        self.scale = cfg["lora_alpha"] / cfg["r"]
        self.ex_scale = ex.get("lora_alpha", cfg["lora_alpha"]) / ex.get("r", cfg["r"])
        self.f = open(os.path.join(folder, "adapter_model.safetensors"), "rb")
        self.h, _, self.base = header(self.f)
        self.map, used = {}, set()
        for k in self.h:
            if k.endswith(".lora_A.weight"):
                kb = k[:-len(".lora_A.weight")] + ".lora_B.weight"
                name, kind = k[len(PREFIX):-len(".lora_A.weight")] + ".weight", "attention"
            elif k.endswith(".lora_A"):
                kb = k[:-len(".lora_A")] + ".lora_B"
                name, kind = k[len(PREFIX):-len(".lora_A")].replace(".experts.experts.", ".experts."), "expert"
            else:
                continue
            used |= {k, kb}
            layer = re.search(r"\.layers\.(\d+)\.", name)
            if self.layers is not None and not (layer and self.layers[0] <= int(layer.group(1)) <= self.layers[1]):
                continue  # outside the layer range asked for
            if self.w[kind] != 0.0:
                self.map[name] = (kind, k, kb)
        left = [k for k in self.h if k != "__metadata__" and k not in used]
        if left or any(kb not in self.h for _, _, kb in self.map.values()):
            sys.exit("adapter tensors this script does not understand: %s" % left[:5])

    def read(self, key, index=None):
        m = self.h[key]
        shape, start = list(m["shape"]), m["data_offsets"][0]
        width = {"BF16": 2, "F32": 4}[m["dtype"]]
        if index is not None:  # one expert
            per = 1
            for s in shape[1:]:
                per *= s
            start, shape = start + index * per * width, shape[1:]
        n = width
        for s in shape:
            n *= s
        self.f.seek(self.base + start)
        return as_f32(self.f.read(n), m["dtype"], shape)


def to_bytes(t32):
    return t32.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def merge_shard(src, dst, adapters, done):
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        h, raw, base = header(fi)
        fo.write(struct.pack("<Q", len(raw)))
        fo.write(raw)
        items = sorted((v["data_offsets"][0], v["data_offsets"][1], k, v) for k, v in h.items() if k != "__metadata__")
        pos = 0

        def copy(a, b):
            fi.seek(base + a)
            left = b - a
            while left > 0:
                buf = fi.read(min(CHUNK, left))
                if not buf:
                    sys.exit("unexpected end of " + src)
                fo.write(buf)
                left -= len(buf)

        for start, end, name, meta in items:
            if start > pos:
                copy(pos, start)
            hits = [(a,) + a.map[name] for a in adapters if name in a.map]
            if not hits:
                copy(start, end)
            else:
                if meta["dtype"] != "BF16":
                    sys.exit("adapted tensor is not BF16: " + name)
                shape = list(meta["shape"])
                kinds = {k for _, k, _, _ in hits}
                if kinds == {"attention"}:
                    fi.seek(base + start)
                    w = as_f32(fi.read(end - start), "BF16", shape)
                    for a, _, ka, kb in hits:
                        A, B = a.read(ka), a.read(kb)
                        if [B.shape[0], A.shape[1]] != shape:
                            sys.exit("shape mismatch for " + name)
                        w = w + (a.w["attention"] * a.scale) * (B @ A)
                    fo.write(to_bytes(w))
                elif kinds == {"expert"}:
                    per = (end - start) // shape[0]
                    for e in range(shape[0]):
                        fi.seek(base + start + e * per)
                        w = as_f32(fi.read(per), "BF16", shape[1:])
                        for a, _, ka, kb in hits:
                            A, B = a.read(ka, e), a.read(kb, e)
                            if [B.shape[1], A.shape[0]] != shape[1:]:
                                sys.exit("shape mismatch for " + name)
                            w = w + (a.w["expert"] * a.ex_scale) * (A @ B).T
                        fo.write(to_bytes(w))
                else:
                    sys.exit("mixed adapter kinds for " + name)
                for a, _, _, _ in hits:
                    done[id(a)].add(name)
            pos = end
        fi.seek(0, 2)
        if base + pos < fi.tell():
            copy(pos, fi.tell() - base)
        if fo.tell() != fi.tell():
            sys.exit("size differs after writing " + dst)


def tensor_hashes(folder):
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        with open(p, "rb") as f:
            h, _, base = header(f)
            for k, v in h.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                f.seek(base + a)
                d, left = hashlib.sha256(), b - a
                while left > 0:
                    buf = f.read(min(CHUNK, left))
                    d.update(buf)
                    left -= len(buf)
                out[k] = (v["dtype"], tuple(v["shape"]), d.hexdigest())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock")
    ap.add_argument("--out")
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--image-tokens", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--check", nargs=2)
    a = ap.parse_args()
    if a.check:
        t0 = time.time()
        x, y = tensor_hashes(a.check[0]), tensor_hashes(a.check[1])
        only = sorted(set(x) ^ set(y))
        diff = sorted(k for k in set(x) & set(y) if x[k] != y[k])
        print("tensors: %d and %d | in only one folder: %d | different: %d | identical: %d | %.0f s"
              % (len(x), len(y), len(only), len(diff), len(set(x) & set(y)) - len(diff), time.time() - t0))
        for k in (only + diff)[:10]:
            print("  ", k, x.get(k, "-")[:2], y.get(k, "-")[:2])
        sys.exit(1 if only or diff else 0)
    torch.set_num_threads(a.threads)
    adapters = []
    for spec in a.adapter:
        adapters.append(Adapter(spec))
    if not adapters or not a.stock or not a.out:
        ap.error("--stock, --out and at least one --adapter are needed")
    os.makedirs(a.out, exist_ok=True)
    done = {id(x): set() for x in adapters}
    t0 = time.time()
    for name in SMALL:
        p = os.path.join(a.stock, name)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(a.out, name))
    for src in sorted(glob.glob(os.path.join(a.stock, "*.safetensors"))):
        merge_shard(src, os.path.join(a.out, os.path.basename(src)), adapters, done)
        print("wrote", os.path.basename(src), "%.0f s" % (time.time() - t0), flush=True)
    for x in adapters:
        missing = sorted(set(x.map) - done[id(x)])
        if missing:
            sys.exit("adapter weights with no matching model tensor: %s" % missing[:5])
        print("adapter %s attention weight %.3f, expert weight %.3f, layers %s: %d tensors folded in (attention scale %.2f, expert scale %.2f)"
              % (x.folder, x.w["attention"], x.w["expert"], "all" if x.layers is None else "%d-%d" % x.layers,
                 len(done[id(x)]), x.scale, x.ex_scale))
    if a.image_tokens:
        p = os.path.join(a.out, "processor_config.json")
        c = json.load(open(p, encoding="utf-8"))
        c["image_seq_length"] = a.image_tokens
        c.setdefault("image_processor", {})["max_soft_tokens"] = a.image_tokens
        c["image_processor"]["image_seq_length"] = a.image_tokens
        json.dump(c, open(p, "w", encoding="utf-8"), indent=2)
        print("processor_config.json: image tokens set to", a.image_tokens)
    json.dump({"stock": a.stock, "adapters": [{"folder": x.folder, "attention_weight": x.w["attention"],
                                               "expert_weight": x.w["expert"], "layers": x.layers} for x in adapters],
               "image_tokens": a.image_tokens}, open(os.path.join(a.out, "merge_recipe.json"), "w", encoding="utf-8"), indent=2)
    print("MERGED into", a.out, "in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
